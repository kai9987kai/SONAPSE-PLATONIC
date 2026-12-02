# SONAPSE-PLATONIC / SUPERMIX-PLATONIC

Representation alignment (Plato's Key–style Procrustes and alternatives), latent packets,
multi-teacher distillation, selective fine-tuning (LoRA, preservation losses), reversible
structural pruning with a lifecycle state machine, causal importance, Platonic pruning,
neurogenesis, neural grafts into SONAPSE-topology connectomes, continual learning and a
gridworld agent. CPU-first, using **genuine artifacts from the local NEXUS central banks**.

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

## Install / run (Windows, PowerShell)

```powershell
pip install -e C:\Users\kai99\Desktop\kjk\nexus_research
```
```powershell
pip install -e .
```
```powershell
python -m sonapse_platonic.cli validate
```
```powershell
python -m sonapse_platonic.cli test
```
```powershell
python -m sonapse_platonic.cli run alignment pilot
```
```powershell
python -m sonapse_platonic.cli run distil pilot
```
```powershell
python -m sonapse_platonic.cli run structure pilot
```
```powershell
python -m sonapse_platonic.cli report
```
```powershell
python -m sonapse_platonic.cli observatory
```
```powershell
python -m sonapse_platonic.cli chat
```

Set `NEXUS_ROOT` if the central workspace is not at `C:\Users\kai99\Desktop\kjk`.
Tiers: `smoke` (2 seeds) and `pilot` (5 seeds: 11, 29, 101, 202, 303).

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
