"""Statistics: bootstrap CIs, paired tests, effect sizes, Holm correction, non-inferiority."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats as ss


def mean_ci(x: Sequence[float], n_boot=5000, alpha=0.05, seed=0) -> Dict[str, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if len(x) < 2:
        return {"mean": float(x.mean()), "lo": float("nan"), "hi": float("nan"), "n": len(x)}
    bs = rng.choice(x, (n_boot, len(x))).mean(1)
    return {"mean": float(x.mean()), "lo": float(np.quantile(bs, alpha / 2)),
            "hi": float(np.quantile(bs, 1 - alpha / 2)), "sd": float(x.std(ddof=1)), "n": int(len(x))}


def paired(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """a - b paired: t-test p, Cohen's dz, mean diff + bootstrap CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    sd = d.std(ddof=1) if len(d) > 1 else 0.0
    if len(d) < 2 or sd == 0:
        p = float("nan") if sd == 0 and np.all(d == 0) else (0.0 if sd == 0 else float("nan"))
    else:
        p = float(ss.ttest_rel(a, b).pvalue)
    ci = mean_ci(d)
    return {"diff": float(d.mean()), "diff_lo": ci["lo"], "diff_hi": ci["hi"], "p": p,
            "dz": float(d.mean() / sd) if sd > 0 else float("inf") * np.sign(d.mean()) if d.mean() else 0.0,
            "n": int(len(d))}


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted([(k, v) for k, v in pvals.items() if v == v], key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def non_inferior(diff_lo: float, margin: float) -> bool:
    """Candidate - baseline lower CI bound above -margin."""
    return diff_lo > -margin
