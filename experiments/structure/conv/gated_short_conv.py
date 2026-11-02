# Gated short convolution (LFM2/LFM3 family) — reference torch implementation.
#
# Semantics and parameter names follow HF transformers `Lfm2ShortConv`
# (models/lfm2/modeling_lfm2.py, slow_forward path) exactly, so tests can share
# weights and compare bit-level against the HF reference:
#
#   BCx = in_proj(x)                    # (B, T, 3H) -> chunks B, C, xg
#   Bx  = B * xg                        # elementwise gate
#   c   = causal_depthwise_conv1d(Bx)   # k = kernel_size, pads k-1 left, keeps :T
#   y   = out_proj(C * c)
#
# Decode path keeps an explicit conv state (B, H, k-1); prefill-then-step is
# guaranteed consistent with one-shot prefill (tested).
#
# NOTE (precision policy): this module is the accuracy ground truth for the
# AscendC/triton-ascend fast kernels. fp32 must match HF to ~1e-6; any fast
# kernel must pass the same test suite within bf16 tolerance.
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedShortConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 4, bias: bool = False,
                 dtype=None, device=None):
        super().__init__()
        assert kernel_size >= 2, "kernel_size must be >= 2"
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        # param names identical to HF Lfm2ShortConv for weight sharing in tests
        self.conv = nn.Conv1d(hidden_size, hidden_size, kernel_size,
                              groups=hidden_size, bias=bias, padding=kernel_size - 1,
                              dtype=dtype, device=device)
        self.in_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=bias,
                                 dtype=dtype, device=device)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias,
                                  dtype=dtype, device=device)

    # ---- core math, shared by prefill/decode (single source of truth) ----
    def _conv_causal(self, bx: torch.Tensor) -> torch.Tensor:
        # bx: (B, H, T) -> causal depthwise conv, output (B, H, T)
        return self.conv(bx)[..., : bx.shape[-1]]

    def _split_gate(self, x: torch.Tensor):
        # x: (B, T, H) -> BCx chunked along last dim, then transposed to (B, H, T)
        bcx = self.in_proj(x).transpose(-1, -2)          # (B, 3H, T)
        b, c, xg = bcx.chunk(3, dim=-2)                  # each (B, H, T)
        return b, c, xg

    # ---- prefill (T >= 1), optionally continuing from a conv state ----
    def prefill(self, x: torch.Tensor, conv_state: torch.Tensor | None = None):
        # x: (B, T, H); conv_state: (B, H, k-1) or None
        b, c, xg = self._split_gate(x)
        bx = b * xg
        if conv_state is not None:
            bx = torch.cat([conv_state.to(bx.dtype), bx], dim=-1)
            conv_out = self._conv_causal(bx)[..., self.kernel_size - 1:]
        else:
            conv_out = self._conv_causal(bx)
        new_state = bx[..., -(self.kernel_size - 1):] if self.kernel_size > 1 else None
        y = (c * conv_out).transpose(-1, -2).contiguous()
        return self.out_proj(y), new_state

    # ---- single-step decode with explicit state ----
    def step(self, x: torch.Tensor, conv_state: torch.Tensor):
        # x: (B, 1, H); conv_state: (B, H, k-1)
        b, c, xg = self._split_gate(x)
        bx = b * xg                                            # (B, H, 1)
        window = torch.cat([conv_state.to(bx.dtype), bx], dim=-1)   # (B, H, k)
        conv_out = torch.sum(window * self.conv.weight[:, 0, :], dim=-1, keepdim=True)
        if self.conv.bias is not None:
            conv_out = conv_out + self.conv.bias.view(1, -1, 1)
        new_state = window[..., 1:]
        y = (c * conv_out).transpose(-1, -2).contiguous()
        return self.out_proj(y), new_state

    def forward(self, x: torch.Tensor, conv_state: torch.Tensor | None = None):
        if x.shape[1] == 1 and conv_state is not None:
            return self.step(x, conv_state)
        return self.prefill(x, conv_state)
