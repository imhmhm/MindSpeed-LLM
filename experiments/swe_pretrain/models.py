"""Single-pass published SWE backbone and the iso-size AILab d2 experiment, TP=PP=CP=1."""

import hashlib
import importlib.util
import math
import os
from pathlib import Path
from functools import lru_cache, partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from d2_layout import DEFAULT, init_order, init_source, model_code, restore_layout, rope_bases
from swe_arch import LEGACY_FFN, checked_width, checkpoint_width

COPY = os.environ.get("SWE_TOKENIZER", "ailab") == "copy"
VOCAB, BOS, EOS, EOT = (32768, 32754, 32755, 32758) if COPY else (64509, 1, 2, 340)


@lru_cache
def reference():
    path = Path(os.environ["SWE_UPSTREAM"]) / "swe_pretrain/models/swarm_recipe.py"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "b3757dc9adc7074249cd86038d90fdd26a36410568beb600db05f6521722ef3b"
    ):
        raise ValueError("Unexpected public backbone revision")
    spec = importlib.util.spec_from_file_location("swe_public_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weighted_ce(hidden, head, targets, weights, tile=512, conjugates=None, beta=0.0):
    # Return the numerator. Normalize once across the actual global batch in train.py.
    def part(h, w, t, a, other):
        logits = F.linear(h, w).float()
        ce = F.cross_entropy(logits, t, reduction="none")
        if other is not None:
            # Same partition function for both targets. Limit smoothing to valid conjugates.
            base = logits.gather(1, t[:, None]).squeeze(1)
            alt = logits.gather(1, other.clamp_min(0)[:, None]).squeeze(1)
            ce = ce + beta * (base - alt) * (other >= 0)
        return (ce * a).sum()

    values = []
    for start in range(0, len(targets), tile):
        sl = slice(start, start + tile)
        args = (
            hidden[sl],
            head,
            targets[sl],
            weights[sl],
            None if conjugates is None else conjugates[sl],
        )
        values.append(
            checkpoint(part, *args, use_reentrant=False) if torch.is_grad_enabled() else part(*args)
        )
    return torch.stack(values).sum()


def relative_tile(q, k, v, rel, projection, sink, doc_start, *, q0, k0, window):
    # True document-relative causal bias and one zero-value sink in the same softmax.
    ix = torch.arange(q0, q0 + len(q), device=q.device)
    jx = torch.arange(k0, k0 + len(k), device=q.device)
    lag = ix[:, None] - jx
    qh = q.transpose(0, 1)
    kh = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1).transpose(0, 1)
    vh = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1).transpose(0, 1)
    scores = (qh @ kh.transpose(1, 2)).float() * (q.shape[-1] ** -0.5)
    table = F.linear(rel.float(), projection.float())
    extent = table.shape[-1]
    index = lag.clamp(0, extent - 1)[:, None, :].expand(-1, q.shape[1], -1)
    bias = table.gather(-1, index).masked_fill((lag >= extent)[:, None, :], 0)
    allowed = (lag >= 0) & (jx[None, :] >= doc_start[:, None])
    if window:
        allowed = allowed & (lag < window)
    scores = (scores + bias.transpose(0, 1)).masked_fill(~allowed[None, :, :], float("-inf"))
    p = torch.cat((scores, sink.T[:, :, None].float()), dim=-1).softmax(-1)[:, :, :-1]
    return (p.to(vh.dtype) @ vh).transpose(0, 1).to(q.dtype)


def tiled_attention(
    q,
    k,
    v,
    rel_states,
    rel_proj_w,
    sinks,
    doc_start,
    doc_end,
    is_sliding,
    window,
    rel_ext,
    use_fast_kernels=True,
):
    size = 256
    out = []
    for a in range(0, len(q), size):
        b = min(a + size, len(q))
        lo = max(0, a - window + 1) if is_sliding else 0
        fn = partial(relative_tile, q0=a, k0=lo, window=window if is_sliding else 0)
        tensors = (q[a:b], k[lo:b], v[lo:b], rel_states[a:b], rel_proj_w, sinks[a:b], doc_start[a:b])
        out.append(
            checkpoint(fn, *tensors, use_reentrant=False)
            if len(q) > 1024 and torch.is_grad_enabled()
            else fn(*tensors)
        )
    return torch.cat(out)


def shifted(x, taps, positions, identity=False):
    out = x if identity else torch.zeros_like(x)
    for lag, coef in enumerate(taps.unbind(0)):
        if lag == 0:
            out = out + x * coef
        elif lag < len(x):
            out = out + F.pad(x[:-lag], (0, 0, lag, 0)) * coef * (positions >= lag)[:, None]
    return out


def norm(x, weight):
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), 1e-6).to(x.dtype)


def rotate(x, pos, log_base):
    angle = pos.float()[:, None] * torch.exp(
        -torch.arange(0, 64, 2, device=x.device).float() * (log_base / 64)
    )
    a, b = x.float().chunk(2, dim=-1)
    cs, sn = angle.cos()[:, None], angle.sin()[:, None]
    return torch.cat([a * cs - b * sn, b * cs + a * sn], -1).to(x.dtype)


def gqa(q, k, v, ends, window, fast):
    if fast:
        import torch_npu

        mask = torch.ones((2048, 2048), device=q.device, dtype=torch.bool).triu(1)
        return torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            8,
            "TND",
            atten_mask=mask,
            scale=0.125,
            keep_prob=1.0,
            pre_tockens=window - 1 if window else 2147483647,
            next_tockens=0,
            sparse_mode=4,
            actual_seq_qlen=ends,
            actual_seq_kvlen=ends,
        )[0]
    parts = []
    left = 0
    for right in ends:
        ix = torch.arange(right - left, device=q.device)
        lag = ix[:, None] - ix[None, :]
        mask = lag >= 0
        if window:
            mask = mask & (lag < window)
        qh = q[left:right].transpose(0, 1)
        kh = k[left:right].repeat_interleave(4, dim=1).transpose(0, 1)
        vh = v[left:right].repeat_interleave(4, dim=1).transpose(0, 1)
        prob = (
            ((qh.float() @ kh.float().transpose(-1, -2)) * 0.125)
            .masked_fill(~mask, float("-inf"))
            .softmax(-1)
        )
        parts.append((prob @ vh.float()).transpose(0, 1).to(q.dtype))
        left = right
    return torch.cat(parts)


class HybridBlock(nn.Module):
    def __init__(self, kind, ffn_hidden_size=LEGACY_FFN["d2"]):
        super().__init__()
        self.kind = kind
        self.pre = nn.Parameter(torch.ones(512))
        self.post = nn.Parameter(torch.ones(512))
        self.mix = nn.Linear(512, 1536 if kind == "c" else 768, bias=False)
        self.out = nn.Linear(512, 512, bias=False)
        width = checked_width(ffn_hidden_size)
        self.ff = nn.Linear(512, 2 * width, bias=False)
        self.down = nn.Linear(width, 512, bias=False)
        if kind == "c":
            self.taps = nn.Parameter(torch.empty(7, 512))
            nn.init.uniform_(self.taps, -(7**-0.5), 7**-0.5)
        else:
            self.rope_log_base = math.log(rope_bases()[kind])
            self.qnorm = nn.Parameter(torch.ones(64))
            self.knorm = nn.Parameter(torch.ones(64))
            self.ktaps = nn.Parameter(torch.zeros(4, 128))
            self.vtaps = nn.Parameter(torch.zeros(4, 128))

    def forward(self, x, pos, ends, fast):
        z = self.mix(norm(x, self.pre))
        if self.kind == "c":
            b, c, h = z.chunk(3, -1)
            m = c * shifted(b * h, self.taps, pos)
        else:
            q, k, v = z.split((512, 128, 128), dim=-1)
            q = rotate(norm(q.reshape(-1, 8, 64), self.qnorm), pos, self.rope_log_base)
            k = norm(k.reshape(-1, 2, 64), self.knorm).flatten(1)
            k = rotate(shifted(k, self.ktaps, pos, True).view(-1, 2, 64), pos, self.rope_log_base)
            v = shifted(v, self.vtaps, pos, True).view(-1, 2, 64)
            m = gqa(q, k, v, ends, 256 if self.kind == "s" else 0, fast).flatten(1)
        x = x + self.out(m)
        a, b = self.ff(norm(x, self.post)).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


class Hybrid(nn.Module):
    def __init__(self, ffn_hidden_size=LEGACY_FFN["d2"]):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 512)
        # Draw all weights in the historical order, including the convolution taps.
        self.pattern = os.environ.get("SWE_D2_PATTERN", DEFAULT)
        self.model_code = model_code("d2", self.pattern)
        self.init_order = init_order(self.pattern)
        layers = [HybridBlock(k, ffn_hidden_size) for k in init_source(self.pattern)]
        self.layers = nn.ModuleList(layers[i] for i in self.init_order)
        self.norm = nn.Parameter(torch.ones(512))
        self.lm_head = nn.Linear(512, VOCAB, bias=False)

    def hidden(self, ids, cu, use_fast_kernels=True):
        ends = tuple(cu[1:].tolist())
        ix = torch.arange(len(ids), device=ids.device)
        pos = ix - cu[torch.searchsorted(cu[1:], ix.to(cu.dtype), right=True)].long()
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, pos, ends, use_fast_kernels and x.device.type != "cpu")
        return norm(x, self.norm)


def backbone(name, *, optimized=True, published_config=None, ffn_hidden_size=None):
    if name not in LEGACY_FFN:
        raise ValueError(name)
    if published_config is not None and (name != "inkling" or ffn_hidden_size is not None):
        raise ValueError("The published Inkling checkpoint supplies its own architecture")
    width = LEGACY_FFN[name] if ffn_hidden_size is None else checked_width(ffn_hidden_size)
    if name == "d2":
        return Hybrid(width)
    public = reference()
    if optimized:
        # Separate module namespace so the pristine published implementation is available for parity.
        impl = importlib.util.module_from_spec(public.__spec__)
        source = Path(public.__file__).read_text()
        for tensor in ("ids", "hidden_states"):
            source = source.replace(
                f"if {tensor}.is_cuda else torch.float32",
                f'if {tensor}.device.type in ("npu","cuda") else torch.float32',
            )
        exec(compile(source, public.__file__, "exec"), impl.__dict__)
        # The published Triton sconv/norm/residual kernels are inference-only.
        # MindSpeed aliases is_cuda to is_npu, which could silently detach the trunk.
        impl._HAS_TRITON = False
        if os.environ.get("SWE_ATTENTION", "tiled") == "split":
            from split_attention import split_attention

            impl.inkling_attn_fast = split_attention
        else:
            impl.inkling_attn_fast = tiled_attention
    else:
        impl = public
    config = published_config or dict(
        hidden=512,
        inter=width,
        layers=12,
        heads=8,
        kv_heads=2,
        head_dim=64,
        vocab=VOCAB,
        bos_id=BOS,
        eos_id=EOS,
        eot_id=EOT,
        loop_num_passes=1,
    )
    model = impl.Inkling2Mini(config)
    return model


def checkpoint_backbone(checkpoint, recipe):
    """Recreate the trained shape, sharing policy and positional encoding for scoring."""
    arm = recipe["arm"]
    settings = recipe.get("ablation", {})
    width = checkpoint_width(checkpoint, recipe)
    if arm == "d2":
        restore_layout(settings)
    model = backbone(arm, ffn_hidden_size=width)
    if settings.get("tied"):
        from r3_recipe import share
        share(model, settings["input_scale"])
    model.load_state_dict({
        k.removeprefix("backbone."): v
        for k, v in checkpoint["model"].items() if k.startswith("backbone.")
    })
    return model


@torch.no_grad()
def initialize(model, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def init(w, std, g=gen):
        nn.init.trunc_normal_(w, 0.0, std, -3 * std, 3 * std, generator=g)

    if isinstance(model, Hybrid):
        init(model.embed.weight, 0.02)
        init(model.lm_head.weight, 512**-0.5, torch.Generator().manual_seed(seed + 10007))
        # init_order maps runtime indices to the original draws. Iterate its inverse.
        for idx in sorted(range(len(model.layers)), key=model.init_order.__getitem__):
            layer = model.layers[idx]
            for m in layer.modules():
                if isinstance(m, nn.Linear):
                    init(m.weight, 0.02 / (24**0.5) if m in (layer.down, layer.out) else 0.02)
        return
    init(model.embed.weight, 1 / 512)
    init(model.lm_head.weight, 512**-0.5, torch.Generator().manual_seed(seed + 10007))
    for layer in model.layers:
        for m in layer.modules():
            if isinstance(m, nn.Linear):
                init(m.weight, m.weight.shape[-1] ** -0.5)
        if hasattr(layer, "post_attn_sconv"):
            for w in (layer.post_attn_sconv, layer.post_mlp_sconv):
                init(w, 0.02)
            if layer.is_sliding:
                init(layer.k_sconv, 0.02)
                init(layer.v_sconv, 0.02)
            layer.post_attn_scale.fill_(2.0)
            layer.post_mlp_scale.fill_(0.5)
    if hasattr(model, "smear_bias"):
        model.smear_bias.fill_(-2.0)
