"""Evidence receipts compatible with nexus_research.schemas.ExperimentManifest, plus an
append-only lineage log. Writes ONLY to this repo's evidence_export/ directory; syncing into
the central nexus.db / Hugging Face is left to the existing authorised nexus workflows."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
EXPORT = ROOT / "evidence_export"


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_receipt(exp_id: str, *, hypothesis: str, architecture: str, dataset: str, config: Dict[str, Any],
                  seeds: List[int], metrics: Dict[str, float], stats: Dict[str, Any], parents: List[str],
                  artifact_refs: List[str], limitations: List[str], failures: List[str], tier: str,
                  command: str, quality: str = "exploratory") -> Path:
    EXPORT.mkdir(parents=True, exist_ok=True)
    from nexus_research.schemas import ExperimentManifest, Programme, RuntimeTier, ExperimentStatus
    tier_enum = {"smoke": RuntimeTier.SMOKE, "pilot": RuntimeTier.PILOT}.get(tier, RuntimeTier.PILOT)
    flat_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.floating)) and np.isfinite(v)}
    m = ExperimentManifest(
        experiment_id=exp_id, parent_experiment_ids=parents,
        project_id="local:SONAPSE-PLATONIC", programme=Programme.SHARED,
        repository_url="local://SONAPSE-PLATONIC", protocol=tier, hypothesis=hypothesis,
        architecture_identity=architecture, dataset_identity=dataset,
        training_config=config, random_seed=seeds[0] if seeds else None,
        hardware_info={"platform": platform.platform(), "cpu": platform.processor(), "torch_threads": torch.get_num_threads()},
        dependency_versions={"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()},
        status=ExperimentStatus.COMPLETED if hasattr(ExperimentStatus, "COMPLETED") else list(ExperimentStatus)[0],
        runtime_tier=tier_enum, evaluation_metrics=flat_metrics,
        raw_artifact_refs=artifact_refs, statistical_results=json.loads(json.dumps(stats, default=_jsonable)),
        failure_classifications=failures, known_limitations=limitations,
    )
    d = json.loads(m.model_dump_json())
    d["seeds"] = seeds
    d["reproduction_command"] = command
    d["evidence_label"] = quality
    body = json.dumps(d, sort_keys=True, default=_jsonable)
    d["receipt_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    p = EXPORT / f"{exp_id}.json"
    p.write_text(json.dumps(d, indent=1, default=_jsonable), encoding="utf-8")
    with open(EXPORT / "lineage.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "experiment_id": exp_id, "parents": parents,
                            "receipt_sha256": d["receipt_sha256"], "artifacts": artifact_refs}) + "\n")
    return p
