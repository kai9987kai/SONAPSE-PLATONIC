# Results tables (auto-generated from reports/results/*.json)

## E01/E02 functional transfer (seeds [11, 29, 101, 202, 303], tier pilot; eval on held-out input regions; chance 0.25)

| Method (cross-model pairs) | Transfer accuracy |
|---|---|
| procrustes | 0.905 [0.892, 0.918] |
| ridge | 0.922 [0.916, 0.927] |
| pca_procrustes | 0.905 [0.892, 0.917] |
| whitened_procrustes | 0.911 [0.904, 0.917] |
| cca | 0.719 [0.689, 0.748] |
| ctrl_random_map | 0.263 [0.240, 0.287] |
| ctrl_shuffled_calib | 0.285 [0.260, 0.312] |
| ctrl_offtask_donor_procrustes | 0.337 [0.332, 0.343] |
| ctrl_offtask_donor_ridge | 0.579 [0.573, 0.584] |
| within-model Procrustes | 0.928 [0.907, 0.946] |
| recipient native accuracy | 0.928 [0.918, 0.936] |

| Comparison | Δ mean | 95% CI | p (Holm) | dz |
|---|---:|---|---:|---:|
| procrustes_vs_random | +0.643 | [+0.594, +0.685] | 0.0001 | 10.78 |
| procrustes_vs_shuffled | +0.620 | [+0.586, +0.654] | 0.0000 | 13.65 |
| ridge_vs_procrustes | +0.016 | [+0.014, +0.019] | 0.0009 | 4.81 |
| cca_vs_procrustes | -0.187 | [-0.213, -0.158] | 0.0009 | -5.28 |
| whitened_vs_procrustes | +0.005 | [+0.003, +0.008] | 0.0251 | 1.56 |
| procrustes_vs_offtask | +0.613 | [+0.608, +0.618] | 0.0000 | 101.91 |

Geometry vs function: Spearman(CKA, Procrustes transfer) = 0.573 over 150 pairs

### Per-pair (mean over seeds)

| donor→recipient | procrustes | ridge | cca | random | shuffled |
|---|---:|---:|---:|---:|---:|
| central_moe->connectome | 0.740 | 0.855 | 0.806 | 0.268 | 0.204 |
| central_moe->gru | 0.754 | 0.858 | 0.768 | 0.286 | 0.334 |
| central_moe->mlpA | 0.726 | 0.888 | 0.572 | 0.308 | 0.268 |
| central_moe->mlpB | 0.723 | 0.887 | 0.528 | 0.271 | 0.274 |
| central_moe->transformer | 0.729 | 0.858 | 0.670 | 0.237 | 0.236 |
| connectome->central_moe | 0.939 | 0.905 | 0.568 | 0.252 | 0.206 |
| connectome->gru | 0.960 | 0.955 | 0.935 | 0.282 | 0.368 |
| connectome->mlpA | 0.966 | 0.958 | 0.511 | 0.200 | 0.318 |
| connectome->mlpB | 0.962 | 0.952 | 0.477 | 0.263 | 0.341 |
| connectome->transformer | 0.960 | 0.960 | 0.869 | 0.142 | 0.340 |
| gru->central_moe | 0.880 | 0.856 | 0.567 | 0.200 | 0.360 |
| gru->connectome | 0.896 | 0.900 | 0.883 | 0.381 | 0.295 |
| gru->mlpA | 0.907 | 0.895 | 0.590 | 0.234 | 0.279 |
| gru->mlpB | 0.901 | 0.898 | 0.472 | 0.347 | 0.234 |
| gru->transformer | 0.900 | 0.899 | 0.828 | 0.344 | 0.294 |
| mlpA->central_moe | 0.932 | 0.917 | 0.727 | 0.224 | 0.244 |
| mlpA->connectome | 0.957 | 0.954 | 0.874 | 0.281 | 0.268 |
| mlpA->gru | 0.957 | 0.946 | 0.909 | 0.365 | 0.255 |
| mlpA->mlpB | 0.954 | 0.957 | 0.867 | 0.203 | 0.477 |
| mlpA->transformer | 0.955 | 0.945 | 0.758 | 0.348 | 0.222 |
| mlpB->central_moe | 0.941 | 0.920 | 0.711 | 0.322 | 0.265 |
| mlpB->connectome | 0.961 | 0.962 | 0.892 | 0.245 | 0.238 |
| mlpB->gru | 0.959 | 0.959 | 0.917 | 0.265 | 0.133 |
| mlpB->mlpA | 0.960 | 0.961 | 0.879 | 0.236 | 0.243 |
| mlpB->transformer | 0.954 | 0.950 | 0.748 | 0.288 | 0.230 |
| transformer->central_moe | 0.918 | 0.908 | 0.470 | 0.420 | 0.178 |
| transformer->connectome | 0.943 | 0.944 | 0.914 | 0.115 | 0.201 |
| transformer->gru | 0.943 | 0.932 | 0.915 | 0.148 | 0.490 |
| transformer->mlpA | 0.942 | 0.940 | 0.469 | 0.180 | 0.408 |
| transformer->mlpB | 0.941 | 0.935 | 0.467 | 0.231 | 0.361 |

## E03 latent width (PCA-k Procrustes)

| pair | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 |
|---|---:|---:|---:|---:|---:|---:|
| central_moe->mlpA | 0.436 | 0.608 | 0.646 | 0.718 | 0.726 | 0.722 |
| gru->mlpB | 0.384 | 0.756 | 0.899 | 0.904 | 0.900 | 0.899 |
| mlpA->connectome | 0.466 | 0.775 | 0.956 | 0.958 | 0.956 | 0.957 |
| mlpA->transformer | 0.405 | 0.768 | 0.954 | 0.954 | 0.955 | 0.956 |

## E04 shared latent space vs pairwise vs chained

| route | accuracy |
|---|---|
| pairwise | 0.905 [0.892, 0.918] |
| shared_k4 | 0.902 [0.888, 0.915] |
| shared_k8 | 0.903 [0.890, 0.916] |
| shared_k16 | 0.904 [0.891, 0.917] |
| shared_k32 | 0.904 [0.891, 0.916] |
| chained | 0.906 [0.893, 0.919] |
| shared_k16_newcomer_pairs | 0.880 [0.860, 0.898] |
| pairwise_newcomer_pairs | 0.882 [0.862, 0.901] |

## E05 distillation into MLP16 (150 labels + 3000 unlabeled transfer set; seeds [11, 29, 101, 202, 303])

| Arm | pool test | frozen central val (100) |
|---|---|---|
| kd_best+fitnet_repr | 0.971 [0.970, 0.972] | 0.960 [0.952, 0.968] |
| kd_best+relational | 0.972 [0.969, 0.976] | 0.964 [0.956, 0.974] |
| kd_best_genuine_central | 0.842 [0.837, 0.848] | 0.868 [0.848, 0.896] |
| kd_best_teacher | 0.970 [0.967, 0.972] | 0.962 [0.946, 0.974] |
| kd_multi_evidence | 0.963 [0.960, 0.965] | 0.958 [0.948, 0.968] |
| kd_multi_uniform | 0.928 [0.925, 0.932] | 0.938 [0.928, 0.948] |
| supervised_only | 0.826 [0.816, 0.838] | 0.838 [0.804, 0.868] |

| Teacher | test |
|---|---|
| teacher:central_extended | 0.817 [0.817, 0.817] |
| teacher:central_pilot | 0.820 [0.820, 0.820] |
| teacher:central_smoke | 0.828 [0.828, 0.828] |
| teacher:gru | 0.916 [0.913, 0.920] |
| teacher:mlp128 | 0.955 [0.953, 0.956] |
| teacher:transformer | 0.930 [0.921, 0.939] |

| Comparison | Δ mean | 95% CI | p (Holm) | dz |
|---|---:|---|---:|---:|
| kd_multi_evidence_vs_supervised_only | +0.137 | [+0.123, +0.149] | 0.0003 | 8.30 |
| kd_best_teacher_vs_supervised_only | +0.144 | [+0.132, +0.154] | 0.0002 | 9.91 |
| kd_best_genuine_central_vs_supervised_only | +0.016 | [+0.005, +0.026] | 0.1814 | 1.16 |
| kd_multi_evidence_vs_kd_best_teacher | -0.007 | [-0.010, -0.005] | 0.0291 | -2.25 |
| kd_multi_evidence_vs_kd_multi_uniform | +0.034 | [+0.029, +0.040] | 0.0021 | 4.83 |
| kd_best+fitnet_repr_vs_kd_best_teacher | +0.001 | [-0.001, +0.003] | 0.3751 | 0.46 |
| kd_best+relational_vs_kd_best_teacher | +0.002 | [-0.000, +0.005] | 0.3751 | 0.71 |

## E06 fine-tuning to rule 137 (600 samples) with rule-42 retention

| Arm | new task | forgetting (old task) | trainable params |
|---|---|---|---:|
| frozen_new_head | 0.494 [0.466, 0.526] | 0.000 [0.000, 0.000] | 260 |
| lora_r4 | 0.932 [0.930, 0.935] | 0.434 [0.410, 0.458] | 1352 |
| partial_l2 | 0.822 [0.815, 0.828] | 0.029 [0.014, 0.047] | 4420 |
| full_ft | 0.916 [0.911, 0.922] | 0.170 [0.160, 0.181] | 5768 |
| full_ft+preserve | 0.911 [0.907, 0.914] | 0.032 [0.024, 0.040] | 5768 |
| scratch_new_task | 0.921 [0.920, 0.923] | - | 5508 |

| Comparison | Δ mean | 95% CI | p (Holm) | dz |
|---|---:|---|---:|---:|
| lora_r4_vs_full_ft | +0.016 | [+0.009, +0.023] | 0.0299 | 1.83 |
| full_ft+preserve_vs_full_ft | -0.005 | [-0.010, +0.001] | 0.2108 | -0.67 |
| frozen_new_head_vs_scratch_new_task | -0.427 | [-0.456, -0.395] | 0.0001 | -10.51 |

| Comparison | Δ mean | 95% CI | p (Holm) | dz |
|---|---:|---|---:|---:|
| full_ft+preserve_vs_full_ft | -0.138 | [-0.156, -0.121] | 0.0002 | -5.90 |
| lora_r4_vs_full_ft | +0.264 | [+0.241, +0.288] | 0.0001 | 8.56 |

## E07/E09 pruning MLP128 (pre-recovery → post 10-epoch recovery fine-tune)

Dense: 0.951 [0.947, 0.956], latency b=1 172µs, b=1024 1377µs, params 19204

### sparsity 0.25

| method | pre | post-recovery | active params | lat b=1 µs | lat b=1024 µs |
|---|---:|---|---:|---:|---:|
| random | 0.894 | 0.950 [0.947, 0.953] | 14532 | 183 | 1162 |
| magnitude | 0.917 | 0.950 [0.945, 0.954] | 14532 | 246 | 1102 |
| activity | 0.899 | 0.953 [0.949, 0.957] | 14532 | 167 | 1021 |
| taylor | 0.886 | 0.952 [0.947, 0.956] | 14532 | 177 | 1024 |
| causal | 0.825 | 0.953 [0.950, 0.955] | 14532 | 166 | 1049 |
| unstructured_magnitude | 0.952 | 0.951 [0.946, 0.956] | 14468 | 175 | 1413 |
| rigl_regrow | - | 0.951 [0.947, 0.954] | 14548 | - | - |
| small_dense_scratch | 0.952 | 0.952 [0.949, 0.955] | 11332 | 169 | 980 |
| static_sparse_scratch | 0.954 | 0.954 [0.952, 0.955] | 14448 | - | - |

### sparsity 0.5

| method | pre | post-recovery | active params | lat b=1 µs | lat b=1024 µs |
|---|---:|---|---:|---:|---:|
| random | 0.806 | 0.946 [0.943, 0.950] | 9860 | 163 | 844 |
| magnitude | 0.869 | 0.946 [0.943, 0.948] | 9860 | 155 | 787 |
| activity | 0.797 | 0.953 [0.951, 0.955] | 9860 | 156 | 854 |
| taylor | 0.697 | 0.952 [0.947, 0.957] | 9860 | 133 | 1197 |
| causal | 0.577 | 0.953 [0.950, 0.956] | 9860 | 159 | 794 |
| unstructured_magnitude | 0.945 | 0.951 [0.948, 0.953] | 9732 | 168 | 1477 |
| rigl_regrow | - | 0.950 [0.948, 0.953] | 9812 | - | - |
| small_dense_scratch | 0.955 | 0.955 [0.953, 0.957] | 5508 | 160 | 801 |
| static_sparse_scratch | 0.954 | 0.954 [0.952, 0.956] | 9743 | - | - |

### sparsity 0.75

| method | pre | post-recovery | active params | lat b=1 µs | lat b=1024 µs |
|---|---:|---|---:|---:|---:|
| random | 0.720 | 0.947 [0.941, 0.951] | 5188 | 163 | 551 |
| magnitude | 0.805 | 0.947 [0.943, 0.952] | 5188 | 161 | 561 |
| activity | 0.455 | 0.943 [0.939, 0.948] | 5188 | 167 | 571 |
| taylor | 0.404 | 0.940 [0.931, 0.946] | 5188 | 153 | 521 |
| causal | 0.363 | 0.958 [0.954, 0.962] | 5188 | 153 | 518 |
| unstructured_magnitude | 0.912 | 0.949 [0.946, 0.952] | 4996 | 175 | 1287 |
| rigl_regrow | - | 0.949 [0.946, 0.952] | 5076 | - | - |
| small_dense_scratch | 0.962 | 0.962 [0.961, 0.964] | 1732 | 158 | 546 |
| static_sparse_scratch | 0.954 | 0.954 [0.952, 0.956] | 4994 | - | - |

| Comparison | Δ mean | 95% CI | p (Holm) | dz |
|---|---:|---|---:|---:|
| causal_vs_magnitude@0.5 | -0.293 | [-0.395, -0.189] | 0.0391 | -2.21 |
| causal_vs_random@0.5 | -0.230 | [-0.341, -0.118] | 0.0708 | -1.59 |
| taylor_vs_magnitude@0.5 | -0.172 | [-0.251, -0.124] | 0.0506 | -1.92 |
| causal_vs_small_dense_scratch@0.5 | -0.002 | [-0.006, +0.001] | 0.3182 | -0.57 |
| causal_vs_magnitude@0.75 | -0.441 | [-0.493, -0.364] | 0.0025 | -5.20 |
| causal_vs_random@0.75 | -0.357 | [-0.446, -0.267] | 0.0186 | -2.97 |
| taylor_vs_magnitude@0.75 | -0.401 | [-0.524, -0.267] | 0.0272 | -2.57 |
| causal_vs_small_dense_scratch@0.75 | -0.004 | [-0.009, -0.000] | 0.3182 | -0.77 |

## E08 Platonic pruning (remove specialist B's encoder; feed B's head with aligned A representation)

B native accuracy: 0.960 [0.957, 0.964]; non-inferiority margin 0.02

| Arm | B accuracy | Δ vs native [95% CI] | non-inferior |
|---|---|---|---|
| shared_encoder_new_head_labels | 0.479 [0.467, 0.499] | -0.481 [-0.496, -0.460] | False |
| substitute_procrustes | 0.386 [0.383, 0.388] | -0.575 [-0.577, -0.574] | False |
| substitute_random_map | 0.304 [0.274, 0.331] | -0.657 [-0.686, -0.627] | False |
| substitute_ridge | 0.643 [0.624, 0.668] | -0.317 [-0.336, -0.289] | False |
| substitute_ridge+head_distil | 0.656 [0.632, 0.686] | -0.304 [-0.329, -0.272] | False |

Cost accounting: original_system_macs=10752, substitute_macs=9728, substitute+adapter_macs=13824, shared_new_head_macs=5632, original_params=11016, substitute_params=9928, note: map can be folded into B's head (W_head @ W_map) at zero extra inference cost once fixed, lat1024_orig_us=1085, lat1024_folded_us=833, lat1_orig_us=140, lat1_folded_us=78

## E10 neurogenesis (3-task conditioned, width 4→≤32)

| Arm | test | final width | train-cost proxy |
|---|---|---:|---:|
| fixed_small | 0.642 [0.632, 0.651] | 4.0 | 12960 |
| fixed_budget | 0.944 [0.941, 0.947] | 32.0 | 211200 |
| growth_on_plateau | 0.910 [0.893, 0.936] | 8.8 | 23588 |
| random_growth | 0.901 [0.856, 0.943] | 8.8 | 25060 |
| fixed_matched_final | 0.911 [0.891, 0.937] | 8.8 | 33888 |

| Comparison | Δ mean | 95% CI | p (Holm) | dz |
|---|---:|---|---:|---:|
| growth_on_plateau_vs_fixed_small | +0.268 | [+0.251, +0.301] | 0.0003 | 7.38 |
| growth_on_plateau_vs_random_growth | +0.009 | [-0.012, +0.044] | 1.0000 | 0.24 |
| growth_on_plateau_vs_fixed_matched_final | -0.001 | [-0.014, +0.012] | 1.0000 | -0.06 |
| growth_on_plateau_vs_fixed_budget | -0.034 | [-0.050, -0.008] | 0.1850 | -1.15 |

## E11 grafts into frozen SONAPSE-CONNECTOME(seed137) recipient: absorb rule 42 from 300 labels

| Arm | rule-42 acc | causal contribution | Δ rule-137 retention | trainable |
|---|---|---:|---:|---:|
| central_moe:direct | 0.809 [0.799, 0.818] | 0.431 | 0.000 | 711 |
| central_moe:hybrid | 0.789 [0.780, 0.798] | 0.388 | 0.000 | 711 |
| central_moe:linear | 0.808 [0.804, 0.812] | 0.452 | 0.000 | 1495 |
| central_moe:local | 0.742 [0.725, 0.759] | 0.351 | 0.000 | 711 |
| connectome42_transplant:direct | 0.902 [0.893, 0.909] | 0.536 | 0.000 | 711 |
| connectome42_transplant:hybrid | 0.890 [0.881, 0.900] | 0.509 | 0.000 | 711 |
| connectome42_transplant:linear | 0.902 [0.888, 0.916] | 0.541 | 0.000 | 711 |
| connectome42_transplant:local | 0.846 [0.830, 0.866] | 0.454 | 0.000 | 711 |
| donor_alone:central_moe | 0.817 [0.817, 0.817] | nan | nan | 0 |
| donor_alone:connectome42 | 0.965 [0.961, 0.969] | nan | nan | 0 |
| no_donor_new_head | 0.551 [0.517, 0.577] | 0.000 | 0.000 | 140 |
| recipient_full_finetune | 0.873 [0.865, 0.881] | 0.000 | -0.681 | 1874 |

| Comparison | Δ mean | 95% CI | p (Holm) | dz |
|---|---:|---|---:|---:|
| central_moe:direct_vs_central_moe:linear | +0.002 | [-0.007, +0.010] | 1.0000 | 0.16 |
| central_moe:local_vs_central_moe:linear | -0.066 | [-0.082, -0.048] | 0.0143 | -3.06 |
| central_moe:hybrid_vs_central_moe:linear | -0.019 | [-0.026, -0.009] | 0.0753 | -1.71 |
| central_moe:direct_vs_no_donor_new_head | +0.258 | [+0.233, +0.295] | 0.0012 | 6.02 |
| connectome42_transplant:direct_vs_connectome42_transplant:linear | -0.000 | [-0.008, +0.011] | 1.0000 | -0.02 |
| connectome42_transplant:local_vs_connectome42_transplant:linear | -0.056 | [-0.071, -0.041] | 0.0162 | -2.82 |
| connectome42_transplant:hybrid_vs_connectome42_transplant:linear | -0.012 | [-0.019, -0.006] | 0.1158 | -1.36 |
| connectome42_transplant:direct_vs_no_donor_new_head | +0.350 | [+0.321, +0.386] | 0.0005 | 7.95 |

## E12 continual learning 42→137→2026

| Arm | avg final acc | forgetting | BWT |
|---|---|---|---|
| naive | 0.529 [0.526, 0.533] | 0.642 [0.636, 0.647] | -0.642 [-0.647, -0.636] |
| replay | 0.841 [0.835, 0.847] | 0.154 [0.142, 0.165] | -0.154 [-0.165, -0.142] |
| ewc | 0.566 [0.554, 0.578] | 0.543 [0.518, 0.563] | -0.543 [-0.563, -0.518] |
| replay+consolidation | 0.837 [0.829, 0.846] | 0.130 [0.115, 0.143] | -0.130 [-0.143, -0.115] |
| joint_upper_bound | 0.931 [0.924, 0.937] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

| Comparison | Δ mean | 95% CI | p (Holm) | dz |
|---|---:|---|---:|---:|
| replay_vs_naive | +0.312 | [+0.304, +0.320] | 0.0000 | 27.09 |
| ewc_vs_naive | +0.036 | [+0.027, +0.048] | 0.0080 | 2.66 |
| replay+consolidation_vs_replay | -0.005 | [-0.017, +0.010] | 0.6082 | -0.25 |

## E15 world agent (gridworld, success within 40 steps, 100 unseen layouts × seed)

| Agent | iid layouts | dense walls | sensor noise | larger world |
|---|---|---|---|---|
| bc_mlp | 0.834 [0.792, 0.880] | 0.700 [0.654, 0.744] | 0.940 [0.932, 0.948] | 0.806 [0.762, 0.842] |
| bc_connectome | 0.824 [0.784, 0.872] | 0.680 [0.640, 0.722] | 0.928 [0.906, 0.952] | 0.776 [0.738, 0.808] |
| dagger_mlp | 0.834 [0.772, 0.880] | 0.704 [0.672, 0.736] | 0.950 [0.942, 0.958] | 0.754 [0.728, 0.786] |
| damaged | 0.794 [0.714, 0.874] | - | - | - |
| damaged+replay_finetune | 0.864 [0.832, 0.890] | - | - | - |
| damaged+regrow+replay | 0.862 [0.830, 0.886] | - | - | - |

| Comparison | Δ mean | 95% CI | p (Holm) | dz |
|---|---:|---|---:|---:|
| dagger_mlp_vs_bc_mlp | -0.000 | [-0.052, +0.052] | 1.0000 | -0.00 |
| bc_connectome_vs_bc_mlp | -0.010 | [-0.036, +0.018] | 1.0000 | -0.29 |
| damaged+replay_finetune_vs_damaged | +0.070 | [+0.014, +0.130] | 0.4185 | 0.94 |
| damaged+regrow+replay_vs_damaged+replay_finetune | -0.002 | [-0.006, +0.000] | 1.0000 | -0.45 |
