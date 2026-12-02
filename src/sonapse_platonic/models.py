"""Small CPU architectures exposing a common  encode(x) -> h ; head(h) -> logits  split
so representations can be extracted at, and injected into, a named intervention point."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedLinear(nn.Linear):
    """Linear layer with a reversible weight mask (synapses) and output mask (neurons)."""

    def __init__(self, i: int, o: int, bias: bool = True):
        super().__init__(i, o, bias)
        self.register_buffer("wmask", torch.ones(o, i))
        self.register_buffer("omask", torch.ones(o))

    def forward(self, x):
        y = F.linear(x, self.weight * self.wmask, self.bias)
        return y * self.omask


class SplitModel(nn.Module):
    arch = "base"
    rep_dim: int

    def encode(self, x):  # -> h
        raise NotImplementedError

    def head(self, h):    # -> logits
        raise NotImplementedError

    def forward(self, x):
        return self.head(self.encode(x))


class MLP(SplitModel):
    arch = "mlp"

    def __init__(self, d_in=16, hidden=64, n_out=4):
        super().__init__()
        self.l1 = MaskedLinear(d_in, hidden)
        self.l2 = MaskedLinear(hidden, hidden)
        self.out = MaskedLinear(hidden, n_out)
        self.rep_dim = hidden

    def encode(self, x):
        return F.relu(self.l2(F.relu(self.l1(x))))

    def head(self, h):
        return self.out(h)


class GRUReader(SplitModel):
    """Reads the 16-d input as 4 tokens of 4 features."""
    arch = "gru"

    def __init__(self, d_in=16, hidden=48, n_out=4, tok=4):
        super().__init__()
        self.tok = tok
        self.gru = nn.GRU(tok, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_out)
        self.rep_dim = hidden

    def encode(self, x):
        seq = x.view(x.shape[0], -1, self.tok)
        _, hN = self.gru(seq)
        return hN[-1]

    def head(self, h):
        return self.out(h)


class TinyTransformer(SplitModel):
    arch = "transformer"

    def __init__(self, d_in=16, d=32, n_out=4, tok=4, heads=4):
        super().__init__()
        self.tok = tok
        n_tok = d_in // tok
        self.emb = nn.Linear(tok, d)
        self.pos = nn.Parameter(torch.randn(n_tok, d) * 0.1)
        self.block = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True)
        self.out = nn.Linear(d, n_out)
        self.rep_dim = d

    def encode(self, x):
        t = self.emb(x.view(x.shape[0], -1, self.tok)) + self.pos
        return self.block(t).mean(1)

    def head(self, h):
        return self.out(h)


class ConnectomeNet(SplitModel):
    """Bounded recurrent connectome with dual-soma (dendritic) state.

    Topology mask and initial weights come from a SONAPSE-CONNECTOME structural_weights
    artifact when provided (34x34 CSR). Dynamics follow the SONAPSE-central reference
    adapter: dendrite <- 0.7 dendrite + 0.3 tanh(drive); soma = f(drive + 0.35 dendrite).
    tanh soma + spectral-norm clamp keep the recurrence bounded."""
    arch = "connectome"

    def __init__(self, d_in=16, n_out=4, adjacency: Optional[np.ndarray] = None, n=34, steps=4,
                 dual_soma=True, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        if adjacency is None:
            adjacency = (torch.rand(n, n, generator=g) < 0.27).float().numpy() * 0.5
        A = torch.tensor(np.asarray(adjacency, dtype=np.float32))
        n = A.shape[0]
        self.n, self.steps, self.dual = n, steps, dual_soma
        self.register_buffer("topology", (A != 0).float())
        sign = torch.where(torch.rand(n, n, generator=g) < 0.8, 1.0, -1.0)  # 80/20 E/I as in reference adapter
        self.W = nn.Parameter(A * sign * 0.3)
        self.register_buffer("wmask", torch.ones(n, n))
        self.register_buffer("omask", torch.ones(n))
        self.inp = nn.Linear(d_in, n)
        self.out = nn.Linear(n, n_out)
        self.rep_dim = n
        self.last_states = None

    def effective_W(self):
        W = self.W * self.topology * self.wmask
        s = torch.linalg.matrix_norm(W, 2)
        return W / torch.clamp(s, min=1.0) * 0.95      # contraction -> bounded recurrence

    def encode(self, x, inject: Optional[torch.Tensor] = None, record=False):
        drive_in = self.inp(x)
        if inject is not None:
            drive_in = drive_in + inject
        W = self.effective_W()
        s = torch.zeros(x.shape[0], self.n)
        d = torch.zeros_like(s)
        states = []
        for _ in range(self.steps):
            drive = drive_in + s @ W.T
            if self.dual:
                d = 0.7 * d + 0.3 * torch.tanh(drive)
                s = torch.tanh(drive + 0.35 * d)
            else:
                s = torch.tanh(drive)
            s = s * self.omask
            if record:
                states.append(s.detach())
        if record:
            self.last_states = torch.stack(states, 1)
        return s

    def head(self, h):
        return self.out(h)


class CentralTinyMoE(SplitModel):
    """Exact re-implementation of nexus_research SupermixMoEAdapter.TinyMoE so genuine
    SUPERMIX-central checkpoints load bit-for-bit. Representation = [g_i * relu_hidden_i ..., g]
    which reproduces the mixture output exactly through a linear head."""
    arch = "central_moe"

    def __init__(self, in_dim=16, hid_dim=32, n_exp=4):
        super().__init__()
        self.router = nn.Linear(in_dim, n_exp)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, 4)) for _ in range(n_exp)])
        self.n_exp, self.hid = n_exp, hid_dim
        self.rep_dim = n_exp * hid_dim + n_exp

    def encode(self, x):
        g = torch.softmax(self.router(x), -1)
        hs = [g[:, i:i + 1] * e[1](e[0](x)) for i, e in enumerate(self.experts)]
        return torch.cat(hs + [g], 1)

    def head(self, h):
        out = 0
        for i, e in enumerate(self.experts):
            hi = h[:, i * self.hid:(i + 1) * self.hid]
            gi = h[:, self.n_exp * self.hid + i:self.n_exp * self.hid + i + 1]
            out = out + F.linear(hi, e[2].weight) + gi * e[2].bias
        return out

    def forward_reference(self, x):
        gates = torch.softmax(self.router(x), dim=-1)
        expert_outs = torch.stack([e(x) for e in self.experts], dim=1)
        return torch.sum(gates.unsqueeze(-1) * expert_outs, dim=1)


ARCHS = {"mlp": MLP, "gru": GRUReader, "transformer": TinyTransformer, "connectome": ConnectomeNet}


def build(arch: str, **kw) -> SplitModel:
    return ARCHS[arch](**kw)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def active_params(m: nn.Module) -> int:
    tot = 0
    for mod in m.modules():
        if isinstance(mod, MaskedLinear):
            eff = mod.wmask * mod.omask[:, None]
            tot += int(eff.sum().item()) + int(mod.omask.sum().item())
    return tot


def train_classifier(model: nn.Module, X, y, epochs=200, lr=1e-2, wd=1e-4, batch=256, seed=0,
                     params=None, extra_loss=None):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(params if params is not None else model.parameters(), lr=lr, weight_decay=wd)
    n = X.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(X[idx]), y[idx])
            if extra_loss is not None:
                loss = loss + extra_loss(X[idx], y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def accuracy(model, X, y) -> float:
    model.eval()
    return float((model(X).argmax(-1) == y).float().mean())


@torch.no_grad()
def head_accuracy(model, H, y) -> float:
    model.eval()
    return float((model.head(H).argmax(-1) == y).float().mean())
