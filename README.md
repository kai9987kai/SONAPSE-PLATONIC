# SONAPSE-PLATONIC / SUPERMIX-PLATONIC

Representation alignment (Plato's Key–style Procrustes and alternatives), latent packets,
multi-teacher distillation, selective fine-tuning (LoRA, preservation losses), reversible
structural pruning with a lifecycle state machine, causal importance, Platonic pruning,
neurogenesis, neural grafts into SONAPSE-topology connectomes, continual learning and a
gridworld agent. CPU-first, using **genuine artifacts from the local NEXUS central banks**.

## What the pilot found

This five-seed exploratory pilot used synthetic 16-dimensional, four-class tasks. Ridge alignment scored 92.2%, versus 90.5% for Procrustes and 26.3% with a random map. Conventional distillation helped the label-scarce student; the best single teacher beat the weighted mixture. Reusing another specialist's encoder missed the non-inferiority target by a wide margin, and a same-width dense model trained from scratch matched or beat the pruned variants. These results do not establish factual transfer, language or multimodal capability, and they have not had a preregistered confirmatory rerun. See the [scientific report](reports/SCIENTIFIC_REPORT.md) for the comparisons and controls.

## What is real here

| Input | Source | How it is used |
|---|---|---|
| 7 TinyMoE checkpoints | SUPERMIX-central (nexus.db, SHA-256 verified) | teachers (E05), donors (E01–E04), graft donor (E11) |
| Task rules for seeds 42/137/2026 | reconstructed exactly from `nexus_research.adapters.SupermixMoEAdapter` | training/eval data; frozen central val split = samples 220:320 |
| 34×34 structural weights (seeds 42/137) | SONAPSE-CONNECTOME | ConnectomeNet topology |
| Dual-soma dynamics constants | SONAPSE-central reference adapter | ConnectomeNet dynamics |
| ExperimentManifest schema | nexus_research | evidence receipts in `evidence_export/` |

The central banks are read **read-only**. Nothing is written to `nexus.db` or Hugging Face;
`evidence_export/` holds receipts ready for the existing authorised sync workflow.

## Read the results or run the lab

**Just browsing?** Start with the [scientific report](reports/SCIENTIFIC_REPORT.md) and [results tables](reports/RESULTS_TABLES.md). You do not need a local evidence bank to read those files.

**Reproducing the pilot?** This is a maintainer-workspace workflow, not a clone-and-run benchmark. You need a local checkout of `nexus_research` plus an existing NEXUS workspace with `data/nexus.db` and the checkpoint files referenced by it. Set `NEXUS_ROOT` to the workspace root. Paths below are placeholders; from this repository in PowerShell:

```powershell
$env:NEXUS_ROOT = "C:\path\to\nexus-workspace"
python -m pip install -e "C:\path\to\nexus_research"
python -m pip install -e .
python -m sonapse_platonic.cli validate
python -m sonapse_platonic.cli test
python -m sonapse_platonic.cli run alignment smoke
```

After validation, use `run alignment pilot`, `run distil pilot` or `run structure pilot` with the same CLI for the five-seed suites. The `report`, `observatory` and `chat` commands expose the reporting, visualization and routing demos. **The chat demo routes among specialists; it is not a generative chatbot.**

## Layout

```
src/sonapse_platonic/
  alignment.py   Procrustes (rectangular, rank-deficient, non-finite safe), PCA-Procrustes, ridge,
                 whitened, CCA, generalized Procrustes (shared space), composition, CKA/RSA, controls
  packets.py     versioned latent packets: checksum, alignment version, staleness, confidence
  models.py      MLP / GRU / Transformer / ConnectomeNet / exact CentralTinyMoE with encode/head split
  integration.py nexus.db inventory, checksum verification, genuine artifact loaders, task reconstruction
  learning.py    KD, aligned/FitNet repr loss, relational KD, evidence-weighted multi-teacher, LoRA,
                 freezing, param groups, LwF preservation, EWC, composite objective
  pruning.py     lifecycle (ACTIVE/WEAKENING/DORMANT/PRUNED/REGROWING/PROTECTED, hysteresis),
                 random/magnitude/activity/Taylor/causal scores, composite importance, reversible
                 commit with rollback, RigL regrow, physical compaction
  grafts.py      PlatonicGraft (direct/local/hybrid/linear) + GraftedConnectome + causal contribution
  stats.py       bootstrap CIs, paired tests, Cohen's dz, Holm, non-inferiority
  evidence.py    nexus ExperimentManifest receipts + append-only lineage.jsonl
  chat.py        specialist-routing chat demonstrator (non-generative; see blockers)
experiments/     inventory.py, e01_e04_alignment.py, e05_e09_distil_prune.py, e10_e15_structure.py, tables.py
reports/         SCIENTIFIC_REPORT.md, RESULTS_TABLES.md, RESEARCH_MATRIX.md, SOURCE_INVENTORY.json, results/*.json
observatory/     build.py -> index.html (static, from recorded results + real connectome states)
evidence_export/ receipts (*.json) + lineage.jsonl
```

See `reports/SCIENTIFIC_REPORT.md` for findings, limitations, blockers and the roadmap.
