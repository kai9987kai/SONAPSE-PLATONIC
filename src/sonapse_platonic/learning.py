"""Distillation + fine-tuning engine: KD, aligned representation distillation, relational
distillation, evidence-weighted multi-teacher KD, LoRA, freezing, preservation losses and
the configurable composite objective (each term logged separately)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------- losses ------------------------------------------
def kd_loss(student_logits, teacher_logits, T: float = 2.0):
    """L_KD = T^2 * KL(p_teacher(T) || p_student(T))."""
    return T * T * F.kl_div(F.log_softmax(student_logits / T, -1), F.softmax(teacher_logits / T, -1),
                            reduction="batchmean")


def repr_loss(h_student, h_teacher_aligned):
    """MSE after alignment, normalised by teacher variance so scale cannot dominate."""
    var = h_teacher_aligned.var(0).sum().clamp(min=1e-8)
    return ((h_student - h_teacher_aligned) ** 2).sum(1).mean() / var


def relational_loss(h_student, h_teacher):
    """RKD-distance style: match normalised pairwise distance matrices (no neuron correspondence)."""
    def nd(h):
        d = torch.cdist(h, h)
        return d / d[d > 0].mean().clamp(min=1e-8)
    return F.smooth_l1_loss(nd(h_student), nd(h_teacher))


def evidence_weights(val_accs: Sequence[float], temp: float = 0.05) -> np.ndarray:
    """Task-dependent teacher weights from held-out validation accuracy (softmax)."""
    a = np.asarray(val_accs, dtype=np.float64)
    w = np.exp((a - a.max()) / temp)
    return w / w.sum()


def multi_teacher_targets(teacher_logits: List[torch.Tensor], weights: np.ndarray, T: float = 2.0,
                          y: Optional[torch.Tensor] = None, mode: str = "weighted"):
    """Combine teacher soft targets in probability space.
    mode='weighted': evidence-weighted mixture; 'correct_only': per-sample mixture restricted to
    teachers whose argmax matches ground truth y (falls back to weighted when none is correct)."""
    P = torch.stack([F.softmax(l / T, -1) for l in teacher_logits])            # (k,n,c)
    w = torch.tensor(weights, dtype=P.dtype)[:, None, None]
    if mode == "correct_only" and y is not None:
        correct = torch.stack([(l.argmax(-1) == y) for l in teacher_logits]).to(P.dtype)[..., None]
        wc = w * correct
        denom = wc.sum(0)
        mixed_c = (wc * P).sum(0) / denom.clamp(min=1e-8)
        mixed_w = (w * P).sum(0)
        return torch.where(denom > 0, mixed_c, mixed_w)
    return (w * P).sum(0)


def kd_from_probs(student_logits, p_teacher, T=2.0):
    return T * T * F.kl_div(F.log_softmax(student_logits / T, -1), p_teacher, reduction="batchmean")


# ----------------------------- composite objective ------------------------------
@dataclass
class Objective:
    """L_total = sum_k lambda_k * L_k / running_scale_k  (scale normalisation optional)."""
    lambdas: Dict[str, float]
    normalise: bool = True
    scales: Dict[str, float] = field(default_factory=dict)
    log: List[Dict[str, float]] = field(default_factory=list)

    def __call__(self, terms: Dict[str, torch.Tensor]) -> torch.Tensor:
        total = 0.0
        rec = {}
        for k, v in terms.items():
            lam = self.lambdas.get(k, 0.0)
            if lam == 0.0:
                continue
            val = float(v.detach())
            if self.normalise:
                s = self.scales.get(k, val if val > 0 else 1.0)
                s = 0.99 * s + 0.01 * val
                self.scales[k] = s
                total = total + lam * v / max(s, 1e-8)
            else:
                total = total + lam * v
            rec[k] = val
        self.log.append(rec)
        return total


# ----------------------------- fine-tuning --------------------------------------
class LoRALinear(nn.Module):
    """Wraps a frozen Linear (or MaskedLinear) with a low-rank update  W + (alpha/r) B A."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merge(self) -> nn.Linear:
        with torch.no_grad():
            self.base.weight += self.scale * self.B @ self.A
        for p in self.base.parameters():
            p.requires_grad_(True)
        return self.base


def apply_lora(model: nn.Module, names: Sequence[str], r=4, alpha=8.0):
    for n in names:
        setattr(model, n, LoRALinear(getattr(model, n), r, alpha))
    return model


def freeze_all_but(model: nn.Module, trainable_prefixes: Sequence[str]):
    for n, p in model.named_parameters():
        p.requires_grad_(any(n.startswith(t) for t in trainable_prefixes))
    return [p for p in model.parameters() if p.requires_grad]


def param_groups(model: nn.Module, lr_map: Dict[str, float], default_lr: float):
    """Separate learning rates per component prefix (core, grafts, router, new neurons...)."""
    groups: Dict[float, list] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = next((v for k, v in lr_map.items() if n.startswith(k)), default_lr)
        groups.setdefault(lr, []).append(p)
    return [{"params": ps, "lr": lr} for lr, ps in groups.items()]


def preservation_loss(model, reference, X_replay, T=2.0):
    """KD from a frozen reference copy on historical replay samples (LwF-style)."""
    with torch.no_grad():
        ref = reference(X_replay)
    return kd_loss(model(X_replay), ref, T)


class EWC:
    def __init__(self, model, X, y, samples=256):
        self.params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.fisher = {n: torch.zeros_like(p) for n, p in self.params.items()}
        model.eval()
        idx = torch.randperm(X.shape[0])[:samples]
        for i in idx:
            model.zero_grad()
            F.cross_entropy(model(X[i:i + 1]), y[i:i + 1]).backward()
            for n, p in model.named_parameters():
                if n in self.fisher and p.grad is not None:
                    self.fisher[n] += p.grad.detach() ** 2 / len(idx)
        model.zero_grad()

    def penalty(self, model):
        return sum((self.fisher[n] * (p - self.params[n]) ** 2).sum()
                   for n, p in model.named_parameters() if n in self.fisher)


def fit(model, X, y, *, epochs=100, lr=1e-2, batch=128, seed=0, params=None, extra: Optional[Callable] = None,
        objective: Optional[Objective] = None, teacher_probs=None, T=2.0, lam_kd=0.0):
    """Generic training loop: CE (+ optional KD to provided soft targets) (+ extra(xb, yb, idx))."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(params if params is not None else [p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=1e-4)
    n = X.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            logits = model(X[idx])
            terms = {"task": F.cross_entropy(logits, y[idx])}
            if teacher_probs is not None and lam_kd > 0:
                terms["kd"] = kd_from_probs(logits, teacher_probs[idx], T)
            if extra is not None:
                terms.update(extra(X[idx], y[idx], idx))
            if objective is not None:
                loss = objective(terms)
            else:
                loss = terms["task"] + lam_kd * terms.get("kd", 0.0) + sum(v for k, v in terms.items() if k not in ("task", "kd"))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model
