"""Render reports/RESULTS_TABLES.md from recorded result JSON (no numbers typed by hand)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports" / "results"


def ci(c):
    if not c or c.get("mean") is None:
        return "-"
    lo, hi = c.get("lo"), c.get("hi")
    return f"{c['mean']:.3f} [{lo:.3f}, {hi:.3f}]" if lo == lo and lo is not None else f"{c['mean']:.3f}"


def tests(t):
    out = ["| Comparison | Δ mean | 95% CI | p (Holm) | dz |", "|---|---:|---|---:|---:|"]
    for k, v in t.items():
        ph = v.get("p_holm")
        out.append(f"| {k} | {v['diff']:+.3f} | [{v['diff_lo']:+.3f}, {v['diff_hi']:+.3f}] | {ph if ph is None else f'{ph:.4f}'} | {v['dz']:.2f} |")
    return out


def load(n):
    p = R / f"{n}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


L = ["# Results tables (auto-generated from reports/results/*.json)", ""]
d = load("E01_E04_alignment")
if d:
    s = d["summary"]
    L += [f"## E01/E02 functional transfer (seeds {d['seeds']}, tier {d['tier']}; eval on held-out input regions; chance 0.25)", "",
          "| Method (cross-model pairs) | Transfer accuracy |", "|---|---|"]
    L += [f"| {k} | {ci(v)} |" for k, v in s["methods"].items()]
    L += [f"| within-model Procrustes | {ci(s['within_model_procrustes'])} |", f"| recipient native accuracy | {ci(s['native_recipient'])} |", ""]
    L += tests(s["tests"]) + ["", f"Geometry vs function: Spearman(CKA, Procrustes transfer) = {s['geometry_vs_function']['spearman_cka_vs_transfer']:.3f} over {s['geometry_vs_function']['n_pairs']} pairs", ""]
    L += ["### Per-pair (mean over seeds)", "", "| donor→recipient | procrustes | ridge | cca | random | shuffled |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in s["cross_arch"].items():
        L.append(f"| {k} | {v['procrustes']:.3f} | {v['ridge']:.3f} | {v['cca']:.3f} | {v['ctrl_random_map']:.3f} | {v['ctrl_shuffled_calib']:.3f} |")
    L += ["", "## E03 latent width (PCA-k Procrustes)", "", "| pair | " + " | ".join(f"k={k}" for k in [1, 2, 4, 8, 16, 32]) + " |", "|---|" + "---:|" * 6]
    for k, v in s["e03"].items():
        L.append(f"| {k} | " + " | ".join(f"{v[str(x)] if str(x) in v else v[x]:.3f}" for x in [1, 2, 4, 8, 16, 32]) + " |")
    L += ["", "## E04 shared latent space vs pairwise vs chained", "", "| route | accuracy |", "|---|---|"]
    L += [f"| {k} | {ci(v)} |" for k, v in s["e04"].items()] + [""]
d = load("E05_distillation")
if d:
    s = d["summary"]
    L += [f"## E05 distillation into MLP16 (150 labels + 3000 unlabeled transfer set; seeds {d['seeds']})", "", "| Arm | pool test | frozen central val (100) |", "|---|---|---|"]
    L += [f"| {k} | {ci(v)} | {ci(s['central_val'][k])} |" for k, v in s["test"].items()]
    L += ["", "| Teacher | test |", "|---|---|"] + [f"| {k} | {ci(v)} |" for k, v in s["teachers"].items()] + [""] + tests(s["tests"]) + [""]
d = load("E06_finetuning")
if d:
    s = d["summary"]
    L += ["## E06 fine-tuning to rule 137 (600 samples) with rule-42 retention", "", "| Arm | new task | forgetting (old task) | trainable params |", "|---|---|---|---:|"]
    L += [f"| {k} | {ci(v)} | {ci(s['forgetting'].get(k))} | {s['trainable'][k]} |" for k, v in s["new_task"].items()]
    L += [""] + tests(s["tests"]) + [""] + tests(s["tests_forgetting"]) + [""]
d = load("E07_E09_pruning")
if d:
    s = d["summary"]
    L += ["## E07/E09 pruning MLP128 (pre-recovery → post 10-epoch recovery fine-tune)", "",
          f"Dense: {ci(s['dense']['test'])}, latency b=1 {s['dense']['lat1_us']:.0f}µs, b=1024 {s['dense']['lat1024_us']:.0f}µs, params {s['dense']['active']}", ""]
    for f in ["0.25", "0.5", "0.75"]:
        L += [f"### sparsity {f}", "", "| method | pre | post-recovery | active params | lat b=1 µs | lat b=1024 µs |", "|---|---:|---|---:|---:|---:|"]
        for a, v in s[f"frac_{f}"].items():
            pre = "-" if v["pre_recovery"] is None else f"{v['pre_recovery']:.3f}"
            l1 = "-" if v["lat1_us"] is None else f"{v['lat1_us']:.0f}"
            l2 = "-" if v["lat1024_us"] is None else f"{v['lat1024_us']:.0f}"
            L.append(f"| {a} | {pre} | {ci(v['post_recovery'])} | {v['active_params']:.0f} | {l1} | {l2} |")
        L.append("")
    L += tests(s["tests"]) + [""]
d = load("E08_platonic_pruning")
if d:
    s = d["summary"]
    L += ["## E08 Platonic pruning (remove specialist B's encoder; feed B's head with aligned A representation)", "",
          f"B native accuracy: {ci(s['b_native'])}; non-inferiority margin {s['margin']}", "", "| Arm | B accuracy | Δ vs native [95% CI] | non-inferior |", "|---|---|---|---|"]
    for k, v in s["b_acc"].items():
        t = s["vs_native_B"][k]
        L.append(f"| {k} | {ci(v)} | {t['diff']:+.3f} [{t['diff_lo']:+.3f}, {t['diff_hi']:+.3f}] | {t['non_inferior_at_margin']} |")
    L += ["", "Cost accounting: " + ", ".join(f"{k}={v:.0f}" if isinstance(v, (int, float)) else f"{k}: {v}" for k, v in s["cost"].items()), ""]
d = load("E10_growth")
if d:
    s = d["summary"]
    L += ["## E10 neurogenesis (3-task conditioned, width 4→≤32)", "", "| Arm | test | final width | train-cost proxy |", "|---|---|---:|---:|"]
    L += [f"| {k} | {ci(v['test'])} | {v['width']:.1f} | {v['train_cost_proxy']:.0f} |" for k, v in s.items() if k != "tests"]
    L += [""] + tests(s["tests"]) + [""]
d = load("E11_grafts")
if d:
    s = d["summary"]
    L += ["## E11 grafts into frozen SONAPSE-CONNECTOME(seed137) recipient: absorb rule 42 from 300 labels", "",
          "| Arm | rule-42 acc | causal contribution | Δ rule-137 retention | trainable |", "|---|---|---:|---:|---:|"]
    L += [f"| {k} | {ci(v['test42'])} | {v['causal']:.3f} | {v['retention137_delta']:.3f} | {v['trainable']} |" for k, v in s.items() if k != "tests"]
    L += [""] + tests(s["tests"]) + [""]
d = load("E12_continual")
if d:
    s = d["summary"]
    L += ["## E12 continual learning 42→137→2026", "", "| Arm | avg final acc | forgetting | BWT |", "|---|---|---|---|"]
    L += [f"| {k} | {ci(v['avg_final'])} | {ci(v['forgetting'])} | {ci(v['bwt'])} |" for k, v in s.items() if k != "tests"]
    L += [""] + tests(s["tests"]) + [""]
d = load("E15_world_agent")
if d:
    s = d["summary"]
    L += ["## E15 world agent (gridworld, success within 40 steps, 100 unseen layouts × seed)", "",
          "| Agent | iid layouts | dense walls | sensor noise | larger world |", "|---|---|---|---|---|"]
    for k, v in s.items():
        if k == "tests":
            continue
        L.append(f"| {k} | " + " | ".join(ci(v.get(c)) for c in ["iid_layouts", "dense_walls", "sensor_noise", "larger_world"]) + " |")
    L += [""] + tests(s["tests"]) + [""]
(ROOT / "reports" / "RESULTS_TABLES.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
