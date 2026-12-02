"""Shared, frozen experimental setup (data pool, splits, model zoo training)."""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from sonapse_platonic import integration as I
from sonapse_platonic.models import MLP, GRUReader, TinyTransformer, ConnectomeNet, accuracy
from sonapse_platonic import learning as L

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
SEEDS = [11, 29, 101, 202, 303]
TASKS = [42, 137, 2026]                      # the three SUPERMIX-central MoE task seeds
POOL_SEED = 999

DATASET_ID = ("nexus_research.SupermixMoEAdapter task rule w_true(seed+100) for seeds 42/137/2026; "
              "common N(0,I_16) pool seed 999 (6000) labelled by each rule; frozen central val split = samples 220:320")


@lru_cache(None)
def pool():
    X = torch.randn(6000, 16, generator=torch.Generator().manual_seed(POOL_SEED))
    Y = {t: I.labels_for(t, X) for t in TASKS}
    groups = I.region_groups(X)
    idx = {"train": np.arange(0, 3000), "val": np.arange(3000, 4000), "test": np.arange(4000, 6000)}
    return X, Y, groups, idx


def split(name, task):
    X, Y, _, idx = pool()
    i = idx[name]
    return X[i], Y[task][i]


def central_val(task):
    X, y, _ = I.central_task(task)
    return X[220:320], y[220:320]


def calib_eval_groups(n_cal=500):
    """Grouped split: calibrate on train samples from region groups 0-4, evaluate on test groups 5-7."""
    X, Y, g, idx = pool()
    tr = idx["train"][np.isin(g[idx["train"]], [0, 1, 2, 3, 4])][:n_cal]
    te = idx["test"][np.isin(g[idx["test"]], [5, 6, 7])]
    return tr, te


_ADJ = {}


def adjacency(seed):
    if seed not in _ADJ:
        _ADJ[seed] = I.connectome_topology(seed)
    return _ADJ[seed]


def make(arch, seed, task=42, epochs=60, hidden=64, X=None, y=None):
    torch.manual_seed(seed)
    if arch == "mlp":
        m = MLP(16, hidden, 4)
    elif arch == "gru":
        m = GRUReader(16, 48, 4)
    elif arch == "transformer":
        m = TinyTransformer(16, 32, 4)
    elif arch == "connectome":
        m = ConnectomeNet(16, 4, adjacency=adjacency(42)[0], seed=seed)
    elif arch == "connectome137":
        m = ConnectomeNet(16, 4, adjacency=adjacency(137)[0], seed=seed)
    else:
        raise KeyError(arch)
    if X is None:
        X, y = split("train", task)
    lr = 3e-3 if arch in ("mlp", "connectome", "connectome137") else 2e-3
    L.fit(m, X, y, epochs=epochs, lr=lr, batch=128, seed=seed)
    return m


@lru_cache(None)
def genuine_teachers(task):
    """Genuine SUPERMIX-central MoE checkpoints for a task seed, checksum-verified."""
    out = []
    for r in I.central_moe_teachers():
        if r.seed == task:
            out.append((r, I.load_central_moe(r)))
    return out


def save(name, obj):
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    return p


class Timer:
    def __enter__(self):
        self.t = time.perf_counter(); return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
