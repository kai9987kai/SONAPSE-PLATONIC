"""Reversible structural pruning: lifecycle state machine, importance estimators (random,
magnitude, Taylor, activity, causal intervention, composite), commit protocol with rollback,
and RigL-style regrowth."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .models import MaskedLinear


class State(str, Enum):
    ACTIVE = "ACTIVE"
    WEAKENING = "WEAKENING"
    DORMANT = "DORMANT"
    PRUNED = "PRUNED"
    REGROWING = "REGROWING"
    PROTECTED = "PROTECTED"


ALLOWED = {
    State.ACTIVE: {State.WEAKENING, State.DORMANT, State.PROTECTED},
    State.WEAKENING: {State.ACTIVE, State.DORMANT},
    State.DORMANT: {State.ACTIVE, State.PRUNED, State.REGROWING},
    State.PRUNED: {State.REGROWING},
    State.REGROWING: {State.ACTIVE, State.DORMANT},
    State.PROTECTED: {State.ACTIVE},
}


@dataclass
class Unit:
    layer: str
    index: int
    state: State = State.ACTIVE
    age: int = 0                       # cycles since last transition (hysteresis)
    history: List[Tuple[int, str]] = field(default_factory=list)


class Lifecycle:
    """Neuron-level lifecycle over MaskedLinear output units of named layers."""

    def __init__(self, model, layers: Sequence[str], min_lifetime: int = 2):
        self.model = model
        self.layers = list(layers)
        self.min_lifetime = min_lifetime
        self.cycle = 0
        self.units: Dict[Tuple[str, int], Unit] = {}
        for ln in self.layers:
            for i in range(self._layer(ln).out_features):
                self.units[(ln, i)] = Unit(ln, i)

    def _layer(self, name) -> MaskedLinear:
        return dict(self.model.named_modules())[name]

    def transition(self, key, new: State, force=False):
        u = self.units[key]
        if new not in ALLOWED[u.state]:
            raise ValueError(f"illegal transition {u.state}->{new} for {key}")
        if not force and u.age < self.min_lifetime and new in (State.DORMANT, State.REGROWING) \
                and u.state != State.WEAKENING:
            return False                         # hysteresis: too young to change again
        u.history.append((self.cycle, f"{u.state.value}->{new.value}"))
        u.state, u.age = new, 0
        mask_val = 1.0 if new in (State.ACTIVE, State.PROTECTED, State.REGROWING, State.WEAKENING) else 0.0
        self._layer(u.layer).omask[u.index] = mask_val
        return True

    def protect(self, keys):
        for k in keys:
            self.transition(k, State.PROTECTED, force=True)

    def tick(self):
        self.cycle += 1
        for u in self.units.values():
            u.age += 1

    def counts(self):
        c: Dict[str, int] = {}
        for u in self.units.values():
            c[u.state.value] = c.get(u.state.value, 0) + 1
        return c


# ----------------------------- importance ---------------------------------------
def neuron_scores(model, layer: str, method: str, X=None, y=None, seed=0, eval_fn=None) -> np.ndarray:
    L: MaskedLinear = dict(model.named_modules())[layer]
    n = L.out_features
    if method == "random":
        return np.random.default_rng(seed).random(n)
    if method == "magnitude":
        return (L.weight * L.wmask).norm(dim=1).detach().numpy()
    acts = {}

    def hook(m, i, o):
        o.retain_grad()
        acts["o"] = o
    h = L.register_forward_hook(hook)
    model.zero_grad()
    out = model(X)
    loss = F.cross_entropy(out, y)
    loss.backward()
    h.remove()
    o = acts["o"]
    if method == "activity":
        return F.relu(o).detach().abs().mean(0).numpy()
    if method == "taylor":                               # |a * dL/da| first-order Taylor
        return (o * o.grad).detach().abs().mean(0).numpy()
    if method == "causal":                               # ablate each unit, measure loss increase
        base = float(F.cross_entropy(model(X), y)) if eval_fn is None else eval_fn()
        sc = np.zeros(n)
        with torch.no_grad():
            for i in range(n):
                if L.omask[i] == 0:
                    continue
                old = L.omask[i].item()
                L.omask[i] = 0.0
                v = float(F.cross_entropy(model(X), y)) if eval_fn is None else eval_fn()
                L.omask[i] = old
                sc[i] = v - base
        return sc
    raise KeyError(method)


def composite_importance(C, U, H, R, K, a=1.0, b=1.0, g=1.0, d=0.5, lam=0.1) -> np.ndarray:
    """Importance(i) = a*C + b*U + g*H - d*R - lam*K  (each term z-normalised)."""
    z = lambda v: (np.asarray(v, float) - np.mean(v)) / (np.std(v) + 1e-12)
    return a * z(C) + b * z(U) + g * z(H) - d * z(R) - lam * z(K)


def redundancy(model, layer, X) -> np.ndarray:
    """Max |corr| of each unit's activation with any other active unit."""
    L = dict(model.named_modules())[layer]
    store = {}
    h = L.register_forward_hook(lambda m, i, o: store.__setitem__("o", o.detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    A = store["o"].numpy()
    A = A - A.mean(0)
    sd = A.std(0) + 1e-9
    Cm = (A.T @ A) / A.shape[0] / np.outer(sd, sd)
    np.fill_diagonal(Cm, 0)
    return np.abs(Cm).max(1)


def prune_neurons(model, layer: str, scores: np.ndarray, fraction: float, protected=()):
    L = dict(model.named_modules())[layer]
    alive = [i for i in range(L.out_features) if L.omask[i] > 0 and i not in protected]
    k = int(round(fraction * L.out_features))
    order = sorted(alive, key=lambda i: scores[i])[:k]
    with torch.no_grad():
        for i in order:
            L.omask[i] = 0.0
    return order


def prune_synapses_magnitude(model, layers: Sequence[str], fraction: float):
    """Global unstructured magnitude pruning over the given layers' weight masks."""
    mods = dict(model.named_modules())
    allw = torch.cat([(mods[l].weight * mods[l].wmask).abs().flatten() for l in layers])
    k = int(fraction * allw.numel())
    if k == 0:
        return 0
    thr = allw.kthvalue(k).values
    with torch.no_grad():
        for l in layers:
            m = mods[l]
            m.wmask[(m.weight.abs() <= thr)] = 0.0
    return k


def rigl_regrow(model, layer: str, X, y, n_grow: int):
    """RigL: regrow the n zero-masked synapses with the largest |dense gradient| (init 0)."""
    L = dict(model.named_modules())[layer]
    # dL/dW_eff = (dL/d preact)^T @ input  -- the dense gradient, defined even where mask==0
    store = {}

    def hook(m, i, o):
        o.retain_grad()
        store["i"], store["o"] = i[0], o
    hi = L.register_forward_hook(hook)
    model.zero_grad()
    F.cross_entropy(model(X), y).backward()
    hi.remove()
    g_out = store["o"].grad * L.omask           # output was multiplied by omask after linear
    g = (g_out.T @ store["i"]).abs() * (L.wmask == 0) * (L.omask[:, None] > 0)
    flat = g.flatten()
    k = min(n_grow, int((flat > 0).sum()))
    if k == 0:
        return 0
    idx = flat.topk(k).indices
    with torch.no_grad():
        L.weight.view(-1)[idx] = 0.0
        L.wmask.view(-1)[idx] = 1.0
    model.zero_grad()
    return k


# ----------------------------- commit protocol ----------------------------------
@dataclass
class Decision:
    accepted: bool
    baseline: Dict[str, float]
    candidate: Dict[str, float]
    reason: str


def reversible_commit(model, apply_change: Callable[[], object], evaluate: Callable[[], Dict[str, float]],
                      tolerance: Dict[str, float]) -> Decision:
    """Save -> baseline -> mask -> test current/historical/rare -> accept or restore.
    tolerance: metric -> max allowed absolute drop."""
    snapshot = copy.deepcopy(model.state_dict())
    base = evaluate()
    apply_change()
    cand = evaluate()
    bad = [m for m, tol in tolerance.items() if base[m] - cand[m] > tol]
    if bad:
        model.load_state_dict(snapshot)
        return Decision(False, base, cand, f"rejected: degradation on {bad}")
    return Decision(True, base, cand, "accepted")


def structurally_compact_mlp(model):
    """Physically remove masked hidden neurons -> smaller dense MLP (real wall-clock savings)."""
    from .models import MLP
    keep1 = model.l1.omask.nonzero().flatten()
    keep2 = model.l2.omask.nonzero().flatten()
    m = MLP(model.l1.in_features, 1, model.out.out_features)
    import torch.nn as nn
    def ml(i, o):
        return MaskedLinear(i, o)
    m.l1, m.l2, m.out = ml(model.l1.in_features, len(keep1)), ml(len(keep1), len(keep2)), ml(len(keep2), model.out.out_features)
    with torch.no_grad():
        W1 = (model.l1.weight * model.l1.wmask)[keep1]
        m.l1.weight.copy_(W1); m.l1.bias.copy_(model.l1.bias[keep1])
        W2 = (model.l2.weight * model.l2.wmask)[keep2][:, keep1]
        m.l2.weight.copy_(W2); m.l2.bias.copy_(model.l2.bias[keep2])
        W3 = (model.out.weight * model.out.wmask)[:, keep2]
        m.out.weight.copy_(W3); m.out.bias.copy_(model.out.bias)
    m.rep_dim = len(keep2)
    return m
