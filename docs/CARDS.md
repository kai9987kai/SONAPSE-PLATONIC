# Model and dataset cards

## Dataset: NEXUS central rule tasks (R42, R137, R2026)
- **Origin:** `nexus_research.adapters.SupermixMoEAdapter.run` — `gen = Generator().manual_seed(seed+100); x = randn(320,16); w_true = randn(16,4); y = argmax(x @ w_true)`.
- **Frozen central split:** samples 220:320 of each seed's original 320 (the split the genuine checkpoints were validated on). Used only for reporting, never for selection.
- **Extended pool:** 6000 × N(0, I₁₆) inputs (generator seed 999) labelled by each rule. train 0:3000 / val 3000:4000 / test 4000:6000. Alignment calibration uses train samples from input-region groups 0–4; alignment evaluation uses test samples from groups 5–7 (grouped split).
- **Limitations:** synthetic, linear-separable 4-class rules with soft margins; the three rules share the input distribution. Not language, vision or factual knowledge. Results do **not** establish anything about LLM factual transfer.

## Dataset: procedural gridworld (E15)
- 9×9 (or 13×13) grid, wall density 0.15 (0.25 for the shift test), one food target; observation = 5×5 egocentric wall + food window and food direction (54-d).
- Expert = BFS shortest-path planner. Train layouts seeded `10000·(seed+1)+e`; test layouts `900000+1000·seed+e` (disjoint).

## Models
| Model | Params | Origin | Notes |
|---|---:|---|---|
| CentralTinyMoE ×7 | 2,820 | genuine SUPERMIX-central checkpoints | 4 experts 16→32→4, softmax router. Encoded split `[g_i·relu(h_i)…, g]` reproduces the reference forward exactly (tested). Val acc 0.81–0.90 on the frozen split. |
| MLP (16→H→H→4) | H=64: 5,508 | trained here | MaskedLinear layers (weight + neuron masks) |
| GRUReader | 7,972 | trained here | input read as 4 tokens × 4 features |
| TinyTransformer | 9,124 | trained here | 1 encoder layer, d=32, 4 heads |
| ConnectomeNet | 34² + I/O | trained here on SONAPSE-CONNECTOME topology | 4 recurrent steps, dual-soma dendrite state, tanh soma, spectral-norm contraction (bounded) |
| Distilled student MLP16 | 644 | E05 | not saved as a release checkpoint (re-creatable deterministically from seed + command) |

**Intended use:** research on alignment/distillation/pruning mechanics. **Not** for deployment.
