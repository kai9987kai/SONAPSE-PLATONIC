"""Platonic neural grafts: donor representation -> alignment -> compression -> confidence gate
-> injection into a recipient ConnectomeNet, with causal-contribution recording.

Modes
  direct : aligned signal projected onto all recipient neurons
  local  : aligned signal enters only `n_ports` port neurons, then spreads through the
           recipient's own bounded recurrence
  hybrid : half the budget direct, half via ports
  linear : control - ordinary trainable linear projection from raw donor features,
           parameter-matched, no alignment
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .alignment import AlignmentMap


class FixedAffine(nn.Module):
    def __init__(self, m: AlignmentMap):
        super().__init__()
        self.register_buffer("W", torch.tensor(m.W, dtype=torch.float32))
        self.register_buffer("ma", torch.tensor(m.mean_a, dtype=torch.float32))
        self.register_buffer("mb", torch.tensor(m.mean_b, dtype=torch.float32))
        self.version = m.version()

    def forward(self, z):
        return (z - self.ma) @ self.W.T + self.mb


class PlatonicGraft(nn.Module):
    def __init__(self, donor_dim: int, recipient_n: int, mode: str = "direct",
                 amap: Optional[AlignmentMap] = None, bottleneck: int = 8, n_ports: int = 6, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.mode = mode
        self.align = FixedAffine(amap) if (amap is not None and mode != "linear") else None
        d = amap.d_out if self.align is not None else donor_dim
        self.compress = nn.Linear(d, bottleneck)
        self.norm = nn.LayerNorm(bottleneck)
        self.n = recipient_n
        ports = torch.zeros(recipient_n)
        ports[torch.randperm(recipient_n)[:n_ports]] = 1.0
        self.register_buffer("ports", ports)
        self.expand = nn.Linear(bottleneck, recipient_n, bias=False)
        self.gate = nn.Linear(2, 1)                   # [confidence, recipient drive norm]
        nn.init.constant_(self.gate.bias, 1.0)
        self.enabled = True
        self.last_gate = None

    def forward(self, z_donor, confidence: torch.Tensor, recipient_drive: torch.Tensor):
        if not self.enabled:
            return torch.zeros(z_donor.shape[0], self.n)
        z = self.align(z_donor) if self.align is not None else z_donor
        c = self.norm(self.compress(z))
        sig = torch.tanh(self.expand(c))              # bounded injection
        if self.mode == "local":
            sig = sig * self.ports
        elif self.mode == "hybrid":
            sig = 0.5 * sig + 0.5 * sig * self.ports
        g = torch.sigmoid(self.gate(torch.stack([confidence, recipient_drive.norm(dim=1) / np.sqrt(self.n)], 1)))
        self.last_gate = g.detach()
        return g * sig


class GraftedConnectome(nn.Module):
    """Recipient connectome (frozen core) + graft + new task head."""

    def __init__(self, recipient, graft: PlatonicGraft, n_out: int = 4):
        super().__init__()
        self.r = recipient
        for p in self.r.parameters():
            p.requires_grad_(False)
        self.graft = graft
        self.new_head = nn.Linear(recipient.n, n_out)

    def forward(self, x, z_donor, confidence):
        drive = self.r.inp(x)
        inj = self.graft(z_donor, confidence, drive)
        h = self.r.encode(x, inject=inj)
        return self.new_head(h)

    def causal_contribution(self, x, z, conf, y) -> float:
        """Accuracy drop when the graft is ablated (do(graft=0))."""
        with torch.no_grad():
            on = (self(x, z, conf).argmax(-1) == y).float().mean().item()
            self.graft.enabled = False
            off = (self(x, z, conf).argmax(-1) == y).float().mean().item()
            self.graft.enabled = True
        return on - off

    def trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
