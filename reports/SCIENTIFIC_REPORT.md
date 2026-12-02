# SONAPSE-PLATONIC — Stage 0–7 scientific report (pilot tier)

**Date:** 2026-12-02 · **Evidence label:** exploratory pilot (5 seeds: 11, 29, 101, 202, 303; paired tests, bootstrap 95% CIs, Holm correction within each experiment family).
Every number below comes from `reports/RESULTS_TABLES.md`, which `experiments/tables.py` renders from `reports/results/*.json`. Receipts are in `evidence_export/` (nexus `ExperimentManifest` schema, plus an append-only `lineage.jsonl`).

## 0. Scope and what is real

- **Central banks were used as live inputs, read-only.** `nexus.db` indexes 544 checkpoints and 2,179 experiments. The research matrix is in `reports/RESEARCH_MATRIX.md` and the source inventory in `SOURCE_INVENTORY.json`.
- **Genuine artifacts integrated:**
  - 7 SUPERMIX-central TinyMoE checkpoints, all SHA-256 verified. Their task rules for seeds 42, 137 and 2026 were reconstructed exactly from `nexus_research.SupermixMoEAdapter`. My encode/head split reproduces their reference forward pass to within 1e-5.
  - SONAPSE-CONNECTOME 34×34 structural topologies (seeds 42 and 137).
  - SONAPSE-central dual-soma dynamics constants.
- **Main limitation:** all supervised experiments use synthetic 16-dimensional, 4-class linear rules. These are the tasks the central checkpoints were actually trained on. **Nothing here tests language, factual recall or multimodal transfer.** The results say nothing about Plato's Key itself, which concerns factual transfer between frozen LMs. They test only its Procrustes mechanism on small networks.
- **Not done: no confirmatory stage.** All selections were made on validation data and test data was used only for reporting, but no pre-registered confirmatory rerun has happened yet.

## 1. Established vs reproduced vs new

| Category | Finding | Evidence |
|---|---|---|
| Reproduced (known) | Knowledge distillation with an unlabeled transfer set strongly helps a label-starved student. | E05: +0.144 [+0.132, +0.154] over supervised-only, Holm p=0.0002 |
| Reproduced (known) | Experience replay beats naive sequential training; EWC helps only a little in this setting. | E12: replay +0.312, EWC +0.036 vs naive |
| Reproduced (known) | Recovery fine-tuning restores pruned networks. | E07/E09: every method returns to 0.94–0.96 after 10 epochs, even at 75% neuron sparsity |
| Reproduced (known) | Linear stitching between independently trained networks works and is far above controls. | E01/E02 below |
| New (in this ecosystem) | Genuine SUPERMIX-central checkpoints are interoperable with locally trained MLP, GRU, Transformer and connectome models through an orthogonal map. | E02 per-pair table |
| **Negative** | Platonic pruning (replacing a specialist's encoder with an aligned representation from a co-deployed specialist) **failed** non-inferiority by about 30 points. | E08 |
| **Negative** | Aligned grafts did **not** beat a plain linear graft. Local/port propagation was *worse*. | E11 |
| **Negative / null** | Plateau-triggered neurogenesis did not beat random-time growth or a fixed net of the same final width. | E10 |
| **Null** | "Sleep-like" consolidation (replay + KD from a snapshot) was not better than plain replay at equal epochs. | E12: −0.005 [−0.017, +0.010] |
| **Negative** | The ConnectomeNet policy gave no advantage over an MLP in the world agent. | E15: −0.010, n.s. |

## 2. Answers to the report questions

**Does functional alignment work across architecture classes?**
Yes, on this task.
- Calibration used 500 samples from input regions 0–4; evaluation used disjoint regions 5–7.
- Cross-model Procrustes transfer reached **0.905 [0.892, 0.918]**. The recipients' own accuracy is 0.928, and same-model transfer is 0.928.
- Controls:
  - random orthogonal map: 0.263
  - shuffled calibration pairs: 0.285
  - off-task donor (an encoder trained on rule 137): 0.337 with Procrustes, 0.579 with ridge
  - Paired difference against the random map: +0.64, Holm p≈1e-4.
- Ranking of map types: ridge (0.922) > whitened Procrustes (0.911) > Procrustes (0.905) > CCA (0.719).
- **Geometry is not function.** Spearman correlation between CKA and transfer accuracy was only 0.57 across 150 pairs.
- The genuine central MoE as donor gives 0.72–0.75 with Procrustes and 0.86–0.89 with ridge. Ridge exceeds the donor's *own* 0.817 accuracy, so its 132-d representation carries more information than its head uses.
- The ridge off-task control at 0.579 shows that part of the "transfer" is plain information preservation in wide ReLU layers, not shared semantics.

**Latent width (E03).**
- Transfer saturates at **k=4** dimensions (16 bytes per sample) for MLP→Transformer and MLP→Connectome: 0.958 at k=4 vs 0.960 at k=32.
- With k=1 it collapses to about 0.41.
- This fits a 4-class rule, which has a 3-dimensional decision subspace.

**Shared latent space (E04).**
- Generalised-Procrustes shared space (k=16): 0.904. Pairwise: 0.905. Chained through a third model: 0.906. **No measurable loss.**
- Adding a new model (including the genuine MoE) by fitting it only to the frozen consensus gave 0.880 vs pairwise 0.882. So **model addition without global refit works here.**

**Does alignment improve distillation? Does aligned distillation beat conventional KD?**
No, there was no measurable gain.
- FitNet representation loss: +0.001 [−0.001, +0.003].
- Relational KD: +0.002 [−0.000, +0.005].
- Both were measured on top of best-teacher KD, which was already at 0.970.
- Evidence-weighted multi-teacher KD (0.963) was **slightly worse than the single best teacher** (−0.007, p=0.029) but clearly better than uniform averaging (+0.034). The weighting matters; mixing in weaker teachers costs a little.
- The genuine central teachers (0.82) are weak on this task. Distilling only from them gave +0.016, which was not significant after Holm correction.

**Fine-tuning (E06).**
- LoRA r=4 learned the new rule best: 0.932 vs 0.916 for full fine-tuning. But it **forgot the most** (0.434 vs 0.170), because it alters the encoder that the old head relies on.
- A preservation (LwF) loss on 200 replay samples cut forgetting from 0.170 to **0.032** at no significant new-task cost.
- **Practical rule from this evidence:** low-rank does not mean low-interference; pair adaptation with a preservation loss.

**Pruning (E07/E09).**
- *Before* recovery, causal-ablation and Taylor scores were **much worse** than magnitude pruning (at 75% sparsity: causal 0.363 vs magnitude 0.805).
  - Greedy single-unit causal scores ignore group interactions: removing many individually "unimportant" units together is catastrophic.
  - This confirms the brief's warning, which turned out to apply strongly.
- After recovery fine-tuning, all methods converge (0.94–0.96).
- **A small dense network trained from scratch matches or beats every pruned network** at equal width (0.962 at 25% width vs causal 0.958).
- Structured neuron pruning gives real batch-1024 latency gains (1377 → about 520 µs at 75%). Unstructured masking gives none (1287 µs), as expected without sparse kernels.

**Does Platonic pruning reduce real cost? (E08)**
- Removing specialist B's encoder and driving its head from aligned A features:
  - Procrustes: B accuracy 0.386
  - ridge: 0.643
  - ridge + label-free head distillation: 0.656
  - B's native accuracy: 0.960
  - **Not non-inferior at the 2-point margin in any arm.**
- A's encoder, trained only on rule 42, discards information that rule 137 needs. Even a labelled new head on A's encoder only reaches 0.479.
- Cost: folding the map into B's head would save about 24% of wall-clock at batch 1024 (1085 → 833 µs). **That saving is worthless at this accuracy loss.**
- Consolidation is only viable when the donor representation already contains the recipient's task information. In this experiment it did not.

**Neural grafting vs ordinary adapters (E11).**
- Setup: grafts into a frozen SONAPSE-CONNECTOME-topology recipient, absorbing rule 42 from 300 labels.
- Grafts do transfer the capability: +0.26 to +0.35 over a new head on the recipient alone.
- The direct aligned graft equals the linear graft (Δ≈0.000). Local port propagation is worse (−0.06, p≈0.015).
- **Caveat:** for the central-MoE donor the linear graft had more trainable parameters (1495 vs 711). The parameter match only holds for the connectome donor.
- The recipient's original task is fully retained by construction (frozen core), while full fine-tuning lost 0.681 on it.
- Transplanting a trained connectome circuit (seed-42 topology) as the donor gave 0.902. That is below the donor alone (0.965), so the donor still has to run at inference. **This is grafting, not consolidation.**

**Neurogenesis (E10).**
- Function-preserving growth from width 4 to about 8.8 gave a large gain over staying at width 4 (+0.268).
- It was no better than random-time growth (+0.009, n.s.) or a fixed network of the same final width (−0.001).
- **The trigger rule contributed nothing measurable.**

**Continual learning (E12).** Covered above. Consolidation slightly lowers forgetting (0.130 vs 0.154; the CIs barely overlap) but not average final accuracy. Treat as inconclusive.

**World agent (E15).**
- Behavioural cloning from a BFS planner: 0.83 success on unseen 9×9 layouts, 0.70 with denser walls, 0.81 on 13×13 maps.
- DAgger added nothing. The connectome policy ≈ the MLP.
- Silencing 30% of hidden neurons dropped success to 0.794. Replay fine-tuning recovered it to 0.864, above the undamaged agent, because it is extra training. Regrowth added nothing beyond replay.

**Does the integrated system beat existing SUPERMIX/SONAPSE baselines?**
- On the central rule tasks, a 644-parameter distilled student (0.970) far exceeds the genuine 2,820-parameter central MoE checkpoints (0.82). That is mostly a training-budget effect, not an architectural one.
- **No evidence was found that connectome components add computation beyond conventional models of similar size.**

**Best capability-to-compute ratio:** a small dense MLP trained (or distilled) directly. Pruned, grown and grafted variants never beat it at equal cost.

**Robust findings:**
- Alignment far exceeds controls.
- Shared-space and chained routes are equivalent to pairwise maps.
- KD gains with scarce labels.
- Replay is essential.
- A preservation loss is needed with LoRA or full fine-tuning.
- Greedy causal pruning fails before recovery.

**Inconclusive:** consolidation vs replay; hybrid graft vs linear; damage recovery (small effect, wide CI).

**Most useful next experiment:** repeat E01/E08 on a task where specialists genuinely share latent structure. Candidates: two small LMs sharing a tokenizer (Plato's Key's actual regime), or two vision heads on one backbone. Pre-register non-inferiority margins and run a separate confirmatory seed set.

## 3. Deliverable status and actual blockers

| Deliverable | Status |
|---|---|
| Alignment library, packets, shared space | Done; unit tested (rectangular, rank-deficient, NaN, zero-variance, composition, GPA) |
| Distillation, fine-tuning, pruning lifecycle, regrowth, grafts | Done and exercised in E05–E12 |
| Trained student checkpoints | Deterministically re-creatable from seed + command; **not saved as release files** (disk at 92%, 15 GiB floor) |
| Conversational demonstrator | **Partial.** `cli chat` routes between an exact math evaluator, evidence retrieval over the central reports, the genuine MoE and session memory. **It is not generative.** Blocker: no local LM with a located tokenizer/vocabulary (Omega-Chat, SUPERMIX-ANTIPODE checkpoints exist but their vocabularies were not found). |
| World agent | Done on a procedural gridworld. Poseidon/GenesisEngine were not reused: `.genrun` and `.scx` need unpickling, which I did not do without a trust review. |
| Observatory | Static `observatory/index.html`: the real connectome topology with recorded recurrent states, plus all result tables and lineage. Not a live training-control UI. |
| E13 recursion, E14 multimodal, E16–E18 | **Not run.** No compatible models or paired multimodal data were found locally. |
| Central sync | Receipts prepared in `evidence_export/`. **Nothing was pushed** to nexus.db or Hugging Face. That needs your go-ahead and the existing authorised workflow. |

## 4. Roadmap (prioritised)
1. **Confirmatory rerun** of E01, E05 and E06 on 5 fresh seeds with frozen hypotheses.
2. **Real Plato's-Key regime:** locate the ANTIPODE/Omega-Chat tokenizers, then do factual-transfer stitching between two char-level LMs.
3. **E08 redo** with specialists sharing a pretrained backbone (where consolidation is plausible). Add group-aware (beam or iterative) causal pruning.
4. **Trust-reviewed loader** for `.scx`, `.genrun` and `.npz` object arrays, to unlock SONAPSE-SCX transplantation and the GenesisEngine environments.
5. **Live observatory** (local server reading checkpoints during training).
