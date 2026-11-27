# Cascade gated short convolution (k4∘k4) — structure-variant arm, reference torch
# implementation.
#
# Same block as gated_short_conv.py (HF Lfm2ShortConv semantics) with ONE
# change: the causal depthwise conv is a cascade of two k=4 stages,
#
#     u  = causal_dwconv1d_k4(Bx, w1)
#     c2 = causal_dwconv1d_k4(u,  w2)
#
# effective kernel length 4+4-1 = 7, but 8H params per conv layer instead of
# 7H (+19.5K over d1 = 0.003%, inside the iso-param band).
#
# Math: composing the two stages into one kernel wf[j] = sum_i w1[i]*w2[j-i]
# (polynomial/product of FIRs) reproduces a single k=7 conv pointwise —
# verified fp64 1e-12 (bench_flanpu_k7_npu.py [0]). The reachable function
# class of k4∘k4 STRICTLY CONTAINS the k7 class (any real 7-tap FIR factors
# into real 3+4-tap FIRs; the factored parameterization also reaches kernels
# k7 cannot). Training trajectories differ -> loss is NOT directly comparable
# to a0; this arm is a structure variant, not an engineering swap.
#
# Init policy: w1/w2 each get the standard nn.Conv1d init (the structure's own
# standard init). We deliberately do NOT factor a k7 init: the arm compares
# structures under their own initialization, iso-param, same seed/data.
#
# Decode keeps TWO conv states (B,H,3)+(B,H,3): stage-1 sees bx, stage-2 sees
# u. prefill-then-step consistency is tested like the single-k case.
#
# Precision policy: this module is the accuracy ground truth for the
# production cascade path (aclnn F.conv1d k4 x2, or fla-npu k4 kernels under
# the isolated env); fp32 vs the composed single-k7 reference ~1e-5.
import torch
import torch.nn as nn
import torch.nn.functional as F


def compose_k4k4(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """(H,1,4)+(H,1,4) -> (H,1,7) per-channel FIR product wf[j]=sum_i w1[i]w2[j-i]."""
    H = w1.shape[0]
    wf = torch.zeros(H, 1, 7, dtype=w1.dtype, device=w1.device)
    for j in range(7):
        for i in range(4):
            if 0 <= j - i < 4:
                wf[:, 0, j:j + 1] += w1[:, 0, i:i + 1] * w2[:, 0, j - i:j - i + 1]
    return wf


class CascadeShortConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 4, bias: bool = False,
                 dtype=None, device=None):
        # kernel_size kept for signature parity; stages are fixed k=4 (k4∘k4=7)
        super().__init__()
        self.hidden_size = hidden_size
        self.stage_k = 4
        self.effective_k = 7
        # param names mirror GatedShortConv so tests can share in/out_proj
        self.conv1 = nn.Conv1d(hidden_size, hidden_size, 4, groups=hidden_size,
                               bias=bias, padding=3, dtype=dtype, device=device)
        self.conv2 = nn.Conv1d(hidden_size, hidden_size, 4, groups=hidden_size,
                               bias=bias, padding=3, dtype=dtype, device=device)
        self.in_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=bias,
                                 dtype=dtype, device=device)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias,
                                  dtype=dtype, device=device)

    def _split_gate(self, x: torch.Tensor):
        bcx = self.in_proj(x).transpose(-1, -2)          # (B, 3H, T)
        b, c, xg = bcx.chunk(3, dim=-2)                  # each (B, H, T)
        return b, c, xg

    def _stage(self, u: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        # u: (B,H,T) -> causal k4 stage, output (B,H,T)
        out = conv(u)[..., : u.shape[-1]]
        if conv.bias is not None:
            out = out + conv.bias.view(1, -1, 1)
        return out

    # ---- prefill; conv_state = (s1, s2), each (B, H, 3) or None ----
    def prefill(self, x: torch.Tensor, conv_state=None):
        b, c, xg = self._split_gate(x)
        bx = b * xg                                       # (B, H, T)
        if conv_state is not None:
            s1, s2 = conv_state
            u = self._stage(torch.cat([s1.to(bx.dtype), bx], dim=-1), self.conv1)[..., 3:]
        else:
            u = self._stage(bx, self.conv1)
        if conv_state is not None:
            c2 = self._stage(torch.cat([s2.to(u.dtype), u], dim=-1), self.conv2)[..., 3:]
        else:
            c2 = self._stage(u, self.conv2)
        new_state = (bx[..., -3:], u[..., -3:])
        y = (c * c2).transpose(-1, -2).contiguous()
        return self.out_proj(y), new_state

    # ---- single-step decode; conv_state = (s1, s2) ----
    def step(self, x: torch.Tensor, conv_state):
        s1, s2 = conv_state
        b, c, xg = self._split_gate(x)
        bx = b * xg                                           # (B, H, 1)
        win1 = torch.cat([s1.to(bx.dtype), bx], dim=-1)       # (B, H, 4)
        u = torch.sum(win1 * self.conv1.weight[:, 0, :], dim=-1, keepdim=True)
        if self.conv1.bias is not None:
            u = u + self.conv1.bias.view(1, -1, 1)
        win2 = torch.cat([s2.to(u.dtype), u], dim=-1)         # (B, H, 4)
        c2 = torch.sum(win2 * self.conv2.weight[:, 0, :], dim=-1, keepdim=True)
        if self.conv2.bias is not None:
            c2 = c2 + self.conv2.bias.view(1, -1, 1)
        new_state = (win1[..., 1:], win2[..., 1:])
        y = (c * c2).transpose(-1, -2).contiguous()
        return self.out_proj(y), new_state

    def forward(self, x: torch.Tensor, conv_state=None):
        if x.shape[1] == 1 and conv_state is not None:
            return self.step(x, conv_state)
        return self.prefill(x, conv_state)
