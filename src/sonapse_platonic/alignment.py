"""Representation alignment library (Plato's Key-style Procrustes and alternatives).

Convention: public API takes activations as ROWS (n_samples x dim). Internally the
Plato's Key formulation uses columns (dim x n). All fits are done in float64.

Procrustes (spec section 6):
    M = ZB_c @ ZA_c.T = U S V^T ;  R = U V^T  (dB x dA, semi-orthogonal if dA != dB)
    scale = ||ZB_c||_F / ||ZA_c||_F       ("frobenius", default, as specified)
          or trace(S) / ||ZA_c||_F^2      ("optimal" least-squares scale)
    zB_hat = meanB + scale * R @ (zA - meanA)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

EPS = 1e-12


def _clean(ZA: np.ndarray, ZB: np.ndarray):
    """Drop paired rows containing non-finite values. Returns float64 copies + kept count."""
    ZA = np.asarray(ZA, dtype=np.float64)
    ZB = np.asarray(ZB, dtype=np.float64)
    if ZA.ndim != 2 or ZB.ndim != 2 or ZA.shape[0] != ZB.shape[0]:
        raise ValueError(f"paired activations must be (n,dA),(n,dB); got {ZA.shape},{ZB.shape}")
    ok = np.isfinite(ZA).all(1) & np.isfinite(ZB).all(1)
    if ok.sum() < 2:
        raise ValueError("fewer than 2 finite paired samples")
    return ZA[ok], ZB[ok], int((~ok).sum())


@dataclass
class AlignmentMap:
    """A fitted affine map  z_B = mean_B + W (z_A - mean_A)  (W is dB x dA)."""
    method: str
    mean_a: np.ndarray
    mean_b: np.ndarray
    W: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return self.W.shape[1]

    @property
    def d_out(self) -> int:
        return self.W.shape[0]

    def transform(self, ZA: np.ndarray) -> np.ndarray:
        ZA = np.asarray(ZA, dtype=np.float64)
        out = (ZA - self.mean_a) @ self.W.T + self.mean_b
        return out

    def compose(self, other: "AlignmentMap") -> "AlignmentMap":
        """self: A->B, other: B->C  =>  A->C."""
        W = other.W @ self.W
        mean_b_shift = other.W @ (self.mean_b - other.mean_a)
        return AlignmentMap(f"{self.method}+{other.method}", self.mean_a.copy(),
                            other.mean_b + mean_b_shift, W,
                            {"composed": [self.version(), other.version()]})

    def flops_per_sample(self) -> int:
        return 2 * self.W.size + self.d_in + self.d_out

    def version(self) -> str:
        h = hashlib.sha256()
        for a in (self.mean_a, self.mean_b, self.W):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        h.update(self.method.encode())
        return h.hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "mean_a": self.mean_a.tolist(), "mean_b": self.mean_b.tolist(),
                "W": self.W.tolist(), "meta": self.meta, "version": self.version()}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "AlignmentMap":
        m = AlignmentMap(d["method"], np.array(d["mean_a"]), np.array(d["mean_b"]), np.array(d["W"]), d.get("meta", {}))
        if "version" in d and m.version() != d["version"]:
            raise ValueError("alignment map integrity check failed")
        return m


def procrustes(ZA, ZB, scale: str = "frobenius") -> AlignmentMap:
    ZA, ZB, dropped = _clean(ZA, ZB)
    ma, mb = ZA.mean(0), ZB.mean(0)
    A, B = (ZA - ma).T, (ZB - mb).T              # (dA,n), (dB,n)
    M = B @ A.T                                   # (dB,dA)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt                                    # semi-orthogonal (dB x dA)
    na, nb = np.linalg.norm(A), np.linalg.norm(B)
    if na < EPS:                                  # zero-variance donor: map to recipient mean
        s = 0.0
    elif scale == "optimal":
        s = float(S.sum() / (na ** 2))
    else:
        s = float(nb / na)
    rank = int((S > S.max() * 1e-10).sum()) if S.size and S.max() > 0 else 0
    return AlignmentMap("procrustes", ma, mb, s * R,
                        {"scale": s, "scale_mode": scale, "rank": rank, "n": ZA.shape[0], "dropped_nonfinite": dropped,
                         "cond": float(S.max() / max(S.min(), EPS)) if S.size else None})


def _pca_basis(Z: np.ndarray, k: int):
    mu = Z.mean(0)
    U, S, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    k = max(1, min(k, Vt.shape[0]))
    return mu, Vt[:k]                             # (k,d)


def pca_procrustes(ZA, ZB, k: int = 16, scale: str = "frobenius") -> AlignmentMap:
    """Project both sides to top-k PCs, Procrustes in reduced space, lift back."""
    ZA, ZB, dropped = _clean(ZA, ZB)
    ma, Pa = _pca_basis(ZA, k)
    mb, Pb = _pca_basis(ZB, k)
    inner = procrustes((ZA - ma) @ Pa.T, (ZB - mb) @ Pb.T, scale)
    W = Pb.T @ inner.W @ Pa                       # projected inputs are centred, so means are ma/mb
    return AlignmentMap("pca_procrustes", ma, mb, W,
                        {"k": int(Pa.shape[0]), "inner": inner.meta, "dropped_nonfinite": dropped})


def ridge(ZA, ZB, lam: float = 1e-2) -> AlignmentMap:
    ZA, ZB, dropped = _clean(ZA, ZB)
    ma, mb = ZA.mean(0), ZB.mean(0)
    A, B = ZA - ma, ZB - mb
    lam_eff = lam * np.trace(A.T @ A) / max(A.shape[1], 1)
    W = np.linalg.solve(A.T @ A + lam_eff * np.eye(A.shape[1]), A.T @ B).T
    return AlignmentMap("ridge", ma, mb, W, {"lambda": lam, "n": ZA.shape[0], "dropped_nonfinite": dropped})


def _inv_sqrt(C: np.ndarray, reg: float) -> np.ndarray:
    w, V = np.linalg.eigh(C + reg * np.trace(C) / C.shape[0] * np.eye(C.shape[0]))
    w = np.clip(w, EPS, None)
    return V @ np.diag(w ** -0.5) @ V.T


def _sqrt(C: np.ndarray, reg: float) -> np.ndarray:
    w, V = np.linalg.eigh(C + reg * np.trace(C) / C.shape[0] * np.eye(C.shape[0]))
    return V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T


def whitened_procrustes(ZA, ZB, reg: float = 1e-3) -> AlignmentMap:
    """Whiten both sides, orthogonal Procrustes between whitened spaces, re-colour into B."""
    ZA, ZB, dropped = _clean(ZA, ZB)
    ma, mb = ZA.mean(0), ZB.mean(0)
    A, B = ZA - ma, ZB - mb
    n = A.shape[0]
    Wa = _inv_sqrt(A.T @ A / n, reg)
    Cb_sqrt = _sqrt(B.T @ B / n, reg)
    Wb = _inv_sqrt(B.T @ B / n, reg)
    inner = procrustes(A @ Wa, B @ Wb, scale="frobenius")
    W = Cb_sqrt @ (inner.W / max(inner.meta["scale"], EPS)) @ Wa
    return AlignmentMap("whitened_procrustes", ma, mb, W, {"reg": reg, "dropped_nonfinite": dropped})


def cca_map(ZA, ZB, k: int = 16, reg: float = 1e-3) -> AlignmentMap:
    """CCA: map A into the shared canonical space, then back into B's coordinates
    (B-side via pseudo-inverse of B's canonical projection)."""
    ZA, ZB, dropped = _clean(ZA, ZB)
    ma, mb = ZA.mean(0), ZB.mean(0)
    A, B = ZA - ma, ZB - mb
    n = A.shape[0]
    Wa = _inv_sqrt(A.T @ A / n, reg)
    Wb = _inv_sqrt(B.T @ B / n, reg)
    U, S, Vt = np.linalg.svd(Wa @ (A.T @ B / n) @ Wb, full_matrices=False)
    k = max(1, min(k, S.size))
    Pa = Wa @ U[:, :k]                       # dA x k
    Pb = Wb @ Vt[:k].T                       # dB x k
    # canonical B coords c = B Pb ; reconstruct B ~ c @ pinv(Pb)
    W = (Pa * S[:k]) @ np.linalg.pinv(Pb)    # dA x dB  (scale by canonical correlations)
    return AlignmentMap("cca", ma, mb, W.T, {"k": k, "corrs": S[:k].tolist(), "dropped_nonfinite": dropped})


def generalized_procrustes(Zs, k: Optional[int] = None, iters: int = 20, tol: float = 1e-8):
    """Fit maps A_i: native_i -> shared (k dims) for several models sharing the same n samples.
    Returns (to_shared maps, from_shared maps, consensus)."""
    clean = [np.asarray(Z, dtype=np.float64) for Z in Zs]
    n = clean[0].shape[0]
    ok = np.ones(n, bool)
    for Z in clean:
        ok &= np.isfinite(Z).all(1)
    clean = [Z[ok] for Z in clean]
    k = k or min(Z.shape[1] for Z in clean)
    # init consensus from PCA of first model
    mu0, P0 = _pca_basis(clean[0], k)
    G = (clean[0] - mu0) @ P0.T
    G = G / max(np.linalg.norm(G), EPS) * np.sqrt(G.shape[0])
    prev = np.inf
    for _ in range(iters):
        maps = [procrustes(Z, G, scale="optimal") for Z in clean]
        Y = [m.transform(Z) for m, Z in zip(maps, clean)]
        Gn = np.mean(Y, 0)
        Gn = Gn - Gn.mean(0)
        Gn = Gn / max(np.linalg.norm(Gn), EPS) * np.sqrt(Gn.shape[0])
        err = float(np.mean([np.mean((y - Gn) ** 2) for y in Y]))
        G = Gn
        if abs(prev - err) < tol:
            break
        prev = err
    to_shared = [procrustes(Z, G, scale="optimal") for Z in clean]
    from_shared = [procrustes(G, Z, scale="optimal") for Z in clean]
    for m in to_shared + from_shared:
        m.method = "gpa"
    return to_shared, from_shared, G


def random_orthogonal_like(m: AlignmentMap, seed: int = 0) -> AlignmentMap:
    """Control: same means/scale, random semi-orthogonal rotation."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(max(m.d_out, m.d_in), max(m.d_out, m.d_in))))
    R = Q[: m.d_out, : m.d_in]
    s = np.linalg.norm(m.W, 2)
    return AlignmentMap("random_orthogonal", m.mean_a, m.mean_b, s * R, {"control": True, "seed": seed})


METHODS = {
    "procrustes": procrustes,
    "pca_procrustes": pca_procrustes,
    "ridge": ridge,
    "whitened_procrustes": whitened_procrustes,
    "cca": cca_map,
}


def fit(method: str, ZA, ZB, **kw) -> AlignmentMap:
    if method not in METHODS:
        raise KeyError(f"unknown alignment method {method}; have {list(METHODS)}")
    return METHODS[method](ZA, ZB, **kw)


# ---------------- similarity measures (geometry only; NOT functional evidence) -------------
def linear_cka(X, Y) -> float:
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    d = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(hsic / max(d, EPS))


def rsa(X, Y) -> float:
    from scipy.stats import spearmanr
    from scipy.spatial.distance import pdist
    return float(spearmanr(pdist(X, "correlation"), pdist(Y, "correlation")).statistic)


def relative_alignment_error(m: AlignmentMap, ZA, ZB) -> float:
    pred = m.transform(ZA)
    ZB = np.asarray(ZB, np.float64)
    return float(np.linalg.norm(pred - ZB) / max(np.linalg.norm(ZB - ZB.mean(0)), EPS))


def save_map(m: AlignmentMap, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m.to_dict(), f)


def load_map(path) -> AlignmentMap:
    with open(path, encoding="utf-8") as f:
        return AlignmentMap.from_dict(json.load(f))
