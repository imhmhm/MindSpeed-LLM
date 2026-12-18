"""Detached output/teacher-embedding multi-horizon loss for tool calls."""

import torch
from torch import nn
from torch.nn import functional as F
from models import weighted_ce


class Horizon(nn.Module):
    def __init__(self, dim, offset, generator):
        super().__init__()
        self.offset = offset
        self.input_norm = nn.Parameter(torch.ones(dim))
        self.output_norm = nn.Parameter(torch.ones(dim))
        self.gate = nn.Linear(dim * offset, dim, bias=False)
        self.candidate = nn.Linear(dim * offset, dim, bias=False)
        self.project = nn.Linear(dim, dim, bias=False)
        for op, gain in ((self.gate, 0.68), (self.candidate, 0.68), (self.project, 0.34)):
            std = gain / op.in_features**0.5
            nn.init.trunc_normal_(op.weight, 0.0, std, -3 * std, 3 * std, generator=generator)

    def forward(self, h, targets, cats, embeddings, head, input_scale=1.0):
        delta = self.offset - 1
        valid = (cats != 9).unfold(0, self.offset, 1).all(-1)
        target_cats = cats[delta:]
        w = ((target_cats == 6) | (target_cats == 7)).float() + 0.5 * (target_cats == 5).float()
        w = w * valid
        keys = w + torch.rand_like(w) * (1.0e-4 * (w > 0))
        ix = torch.topk(keys, min(3072, len(keys)), sorted=False).indices
        w = w[ix]
        hidden = h[ix]
        dims = (hidden.shape[-1],)
        parts = [F.rms_norm(hidden.float(), dims, self.input_norm.float(), 1.0e-6).to(h.dtype)]
        for k in range(delta):
            e = embeddings.detach()[targets[ix + k]]
            if input_scale != 1.0:
                e = e * input_scale
            parts.append(F.rms_norm(e.float(), dims, eps=1.0e-6).to(h.dtype))
        inputs = torch.cat(parts, -1)
        z = hidden + self.project(F.silu(self.gate(inputs)) * self.candidate(inputs))
        z = F.rms_norm(z.float(), dims, self.output_norm.float(), 1.0e-6).to(h.dtype)
        return weighted_ce(z, head.detach(), targets[ix + delta], w), w.sum()
