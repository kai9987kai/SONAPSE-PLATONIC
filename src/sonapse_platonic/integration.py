"""Research-integration layer: reads the NEXUS central evidence store (read-only), builds a
source inventory, verifies checkpoint checksums and loads genuine central artifacts.

Distinguishes: model artifacts (checkpoints), training data (reconstructed tasks),
scientific evidence (experiment manifests/failures) and hypotheses. Evidence is never
used as training labels."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .models import CentralTinyMoE

KJK_ROOT = Path(os.environ.get("NEXUS_ROOT", r"C:\Users\kai99\Desktop\kjk"))
DB = KJK_ROOT / "data" / "nexus.db"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _db():
    return sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def git_head(repo: Path) -> Optional[str]:
    head = repo / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            return (repo / ".git" / ref.split()[1]).read_text().strip()
        return ref
    except OSError:
        return None


@dataclass
class CheckpointRef:
    checkpoint_id: str
    experiment_id: str
    project: str
    path: Path
    sha256: str
    fmt: str
    tier: Optional[str] = None
    seed: Optional[int] = None

    def verify(self) -> bool:
        return self.path.exists() and sha256_file(self.path) == self.sha256


def list_checkpoints(project_suffix: Optional[str] = None) -> List[CheckpointRef]:
    c = _db()
    out = []
    q = "select checkpoint_id, experiment_id, project_id, payload from checkpoints"
    for cid, eid, pid, pl in c.execute(q):
        if project_suffix and not pid.endswith("/" + project_suffix):
            continue
        p = json.loads(pl)
        e = c.execute("select payload from experiments where experiment_id=?", (eid,)).fetchone()
        ep = json.loads(e[0]) if e else {}
        out.append(CheckpointRef(cid, eid, pid.split("/")[-1], Path(p["file_path"]), p["sha256"], p.get("format", ""),
                                 ep.get("runtime_tier"), ep.get("random_seed")))
    return out


def central_moe_teachers() -> List[CheckpointRef]:
    refs = list_checkpoints("SUPERMIX-central")
    for r in refs:  # seed is encoded in experiment id: exp_supermix_<seed>_<hash>
        if r.seed is None:
            try:
                r.seed = int(r.experiment_id.split("_")[2])
            except (IndexError, ValueError):
                pass
    return refs


def load_central_moe(ref: CheckpointRef, verify=True) -> CentralTinyMoE:
    if verify and not ref.verify():
        raise RuntimeError(f"checksum mismatch for {ref.path}")
    st = torch.load(ref.path, map_location="cpu", weights_only=True)
    m = CentralTinyMoE()
    m.load_state_dict(st["model"])
    m.eval()
    return m


def connectome_topology(seed: int = 42) -> tuple[np.ndarray, CheckpointRef]:
    """Dense 34x34 structural weights from a SONAPSE-CONNECTOME artifact (verified)."""
    for r in list_checkpoints("SONAPSE-CONNECTOME"):
        if r.path.name.endswith(f"seed{seed}.npz"):
            if not r.verify():
                raise RuntimeError("checksum mismatch")
            from scipy.sparse import csr_matrix
            z = np.load(r.path, allow_pickle=False)
            M = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])).toarray()
            return M.astype(np.float32), r
    raise FileNotFoundError(f"no SONAPSE-CONNECTOME seed{seed}")


# ------------------------------- tasks -----------------------------------------
def central_task(seed: int, n_extra: int = 0, extra_seed_offset: int = 10_000):
    """Exact reconstruction of the SupermixMoEAdapter task for `seed` (first 320 samples,
    train=0:220, val=220:320) plus optional extra samples from the same distribution,
    labelled by the same hidden rule (lineage recorded by caller)."""
    gen = torch.Generator().manual_seed(seed + 100)
    x_all = torch.randn(320, 16, generator=gen)
    w_true = torch.randn(16, 4, generator=gen)
    if n_extra:
        g2 = torch.Generator().manual_seed(seed + extra_seed_offset)
        x_all = torch.cat([x_all, torch.randn(n_extra, 16, generator=g2)])
    y = torch.argmax(x_all @ w_true, -1)
    return x_all, y, w_true


def labels_for(seed: int, X: torch.Tensor) -> torch.Tensor:
    _, _, w = central_task(seed)
    return torch.argmax(X @ w, -1)


def region_groups(X: torch.Tensor, n_groups=8, seed=7) -> np.ndarray:
    """Semantic-ish grouping of inputs (direction sectors) for grouped calibration/eval splits."""
    G = torch.randn(X.shape[1], n_groups, generator=torch.Generator().manual_seed(seed))
    return (X @ G).argmax(-1).numpy()


def inventory() -> Dict:
    """Source inventory across both central banks (read-only)."""
    c = _db()
    projects = {}
    for pid, pl in c.execute("select project_id, payload from projects"):
        p = json.loads(pl)
        projects[pid] = {"name": p.get("name"), "programme": p.get("programme"), "disposition": p.get("disposition"),
                         "head_sha": p.get("head_sha"), "adapter": p.get("adapter_name"),
                         "description": (p.get("description") or "")[:160],
                         "n_checkpoints": 0, "n_experiments": 0, "n_failures": 0, "statuses": {}}
    for (pid,) in c.execute("select project_id from checkpoints"):
        projects.setdefault(pid, {"name": pid.split('/')[-1], "n_checkpoints": 0, "n_experiments": 0, "n_failures": 0, "statuses": {}})
        projects[pid]["n_checkpoints"] += 1
    for pid, st in c.execute("select project_id, status from experiments"):
        if pid in projects:
            projects[pid]["n_experiments"] += 1
            projects[pid]["statuses"][st] = projects[pid]["statuses"].get(st, 0) + 1
    try:
        for (pl,) in c.execute("select payload from failures"):
            f = json.loads(pl)
            pid = f.get("project_id")
            if pid in projects:
                projects[pid]["n_failures"] += 1
    except sqlite3.Error:
        pass
    return {"root": str(KJK_ROOT),
            "commits": {r: git_head(KJK_ROOT / r) for r in ("SONAPSE-central", "SUPERMIX-central", "nexus_research")},
            "projects": projects}
