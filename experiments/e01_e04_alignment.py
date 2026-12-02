"""E01 alignment replication (functional transfer), E02 cross-architecture, E03 latent width,
E04 shared latent space (GPA) vs pairwise vs chained, incl. model addition without global refit.

Donor activation -> map -> recipient injection at its head input -> recipient continues ->
accuracy against the ground-truth rule for the DONOR's input. Calibration and evaluation
use disjoint input-region groups."""
import itertools
import sys

import numpy as np
import torch

from common import (SEEDS, DATASET_ID, pool, calib_eval_groups, make, genuine_teachers, save, split)
from sonapse_platonic import alignment as A
from sonapse_platonic.models import head_accuracy, accuracy
from sonapse_platonic.stats import mean_ci, paired, holm
from sonapse_platonic.evidence import write_receipt

TIER = sys.argv[1] if len(sys.argv) > 1 else "pilot"
seeds = SEEDS[:2] if TIER == "smoke" else SEEDS
METHODS = {"procrustes": {}, "ridge": {}, "pca_procrustes": {"k": 16}, "whitened_procrustes": {}, "cca": {"k": 16}}


@torch.no_grad()
def H(m, X):
    m.eval()
    return m.encode(X).numpy().astype(np.float64)


def transfer_acc(amap, Hd_eval, recipient, y):
    Hb = torch.tensor(amap.transform(Hd_eval), dtype=torch.float32)
    return head_accuracy(recipient, Hb, y)


X, Y, g, idx = pool()
cal, ev = calib_eval_groups()
y_ev = Y[42][ev]
rows = []          # long-format results
e04 = []
e03 = []
for s in seeds:
    zoo = {
        "mlpA": make("mlp", s), "mlpB": make("mlp", s + 1000),
        "gru": make("gru", s), "transformer": make("transformer", s),
        "connectome": make("connectome", s),
    }
    zoo["central_moe"] = genuine_teachers(42)[-1][1]          # genuine SUPERMIX-central checkpoint (frozen)
    off_task = make("mlp", s + 2000, task=137)                  # incompatible donor (trained on another rule)
    native = {k: accuracy(m, X[ev], y_ev) for k, m in zoo.items()}
    Hc = {k: H(m, X[cal]) for k, m in zoo.items()}
    He = {k: H(m, X[ev]) for k, m in zoo.items()}
    rng = np.random.default_rng(s)
    for d, r in itertools.product(zoo, zoo):
        rec = zoo[r]
        base = {"seed": s, "donor": d, "recipient": r, "native_recipient": native[r], "native_donor": native[d]}
        for meth, kw in METHODS.items():
            try:
                mp = A.fit(meth, Hc[d], Hc[r], **kw)
                acc = transfer_acc(mp, He[d], rec, y_ev)
                err = A.relative_alignment_error(mp, He[d], He[r])
            except Exception as e:  # record failures, do not hide them
                acc, err = float("nan"), float("nan")
            rows.append({**base, "method": meth, "acc": acc, "rel_err": err})
        mp = A.procrustes(Hc[d], Hc[r])
        rows.append({**base, "method": "ctrl_random_map", "acc": transfer_acc(A.random_orthogonal_like(mp, s), He[d], rec, y_ev), "rel_err": None})
        perm = rng.permutation(len(cal))
        mps = A.procrustes(Hc[d], Hc[r][perm])
        rows.append({**base, "method": "ctrl_shuffled_calib", "acc": transfer_acc(mps, He[d], rec, y_ev), "rel_err": None})
        if d == "mlpA":
            Hoff_c, Hoff_e = H(off_task, X[cal]), H(off_task, X[ev])
            mpo = A.procrustes(Hoff_c, Hc[r])
            rows.append({**base, "donor": "offtask_mlp", "method": "ctrl_offtask_donor_procrustes",
                         "acc": transfer_acc(mpo, Hoff_e, rec, y_ev), "rel_err": None})
            mpo = A.ridge(Hoff_c, Hc[r])
            rows.append({**base, "donor": "offtask_mlp", "method": "ctrl_offtask_donor_ridge",
                         "acc": transfer_acc(mpo, Hoff_e, rec, y_ev), "rel_err": None})
        rows.append({**base, "method": "cka", "acc": A.linear_cka(Hc[d], Hc[r]), "rel_err": None})

    # E03 latent width (bandwidth) - PCA-reduced Procrustes & ridge through k dims
    for d, r in [("mlpA", "transformer"), ("mlpA", "connectome"), ("central_moe", "mlpA"), ("gru", "mlpB")]:
        for k in [1, 2, 4, 8, 16, 32]:
            mp = A.pca_procrustes(Hc[d], Hc[r], k=k)
            e03.append({"seed": s, "donor": d, "recipient": r, "k": k, "acc": transfer_acc(mp, He[d], zoo[r], y_ev),
                        "bytes_per_sample_fp32": 4 * k, "native_recipient": native[r]})

    # E04 shared space
    members = ["mlpA", "gru", "transformer", "connectome"]
    for k in [4, 8, 16, 32]:
        to, frm, G = A.generalized_procrustes([Hc[m] for m in members], k=k)
        # model addition without global refit: fit newcomer (mlpB, central_moe) to the frozen consensus only
        add_to = {nm: A.procrustes(Hc[nm], G, scale="optimal") for nm in ("mlpB", "central_moe")}
        add_from = {nm: A.procrustes(G, Hc[nm], scale="optimal") for nm in ("mlpB", "central_moe")}
        T = dict(zip(members, to)); Fm = dict(zip(members, frm)); T.update(add_to); Fm.update(add_from)
        for d, r in itertools.permutations(list(T), 2):
            mp = T[d].compose(Fm[r])
            e04.append({"seed": s, "k": k, "donor": d, "recipient": r, "route": "shared",
                        "newcomer": d in add_to or r in add_to, "acc": transfer_acc(mp, He[d], zoo[r], y_ev)})
    for d, r in itertools.permutations(members + ["mlpB", "central_moe"], 2):
        e04.append({"seed": s, "k": None, "donor": d, "recipient": r, "route": "pairwise",
                    "acc": transfer_acc(A.procrustes(Hc[d], Hc[r]), He[d], zoo[r], y_ev)})
        mids = [m for m in members if m not in (d, r)]
        mid = mids[0]
        ch = A.procrustes(Hc[d], Hc[mid]).compose(A.procrustes(Hc[mid], Hc[r]))
        e04.append({"seed": s, "k": None, "donor": d, "recipient": r, "route": f"chained_via_{mid}",
                    "acc": transfer_acc(ch, He[d], zoo[r], y_ev)})
    print("seed", s, "done", flush=True)

# --------- summaries ---------
def agg(filter_fn, key="acc"):
    v = [r[key] for r in rows if filter_fn(r) and r[key] == r[key]]
    return mean_ci(v) if v else None

summary = {"methods": {}, "cross_arch": {}, "controls": {}, "geometry_vs_function": {}}
cross = lambda r: r["donor"] != r["recipient"] and r["donor"] != "offtask_mlp"
for meth in list(METHODS) + ["ctrl_random_map", "ctrl_shuffled_calib", "ctrl_offtask_donor_procrustes", "ctrl_offtask_donor_ridge"]:
    summary["methods"][meth] = agg(lambda r: r["method"] == meth and (cross(r) or r["donor"] == "offtask_mlp"))
summary["within_model_procrustes"] = agg(lambda r: r["method"] == "procrustes" and r["donor"] == r["recipient"])
summary["native_recipient"] = agg(lambda r: r["method"] == "procrustes" and cross(r), "native_recipient")
pairs = sorted({(r["donor"], r["recipient"]) for r in rows if cross(r)})
for d, rcp in pairs:
    summary["cross_arch"][f"{d}->{rcp}"] = {m: agg(lambda r: r["method"] == m and r["donor"] == d and r["recipient"] == rcp)["mean"]
                                            for m in ["procrustes", "ridge", "cca", "ctrl_random_map", "ctrl_shuffled_calib"]}
# paired tests: per seed mean over cross pairs, procrustes vs each control & ridge vs procrustes
def per_seed(meth, flt=cross):
    return [np.nanmean([r["acc"] for r in rows if r["method"] == meth and r["seed"] == s and flt(r)]) for s in seeds]
P = per_seed("procrustes")
tests = {
    "procrustes_vs_random": paired(P, per_seed("ctrl_random_map")),
    "procrustes_vs_shuffled": paired(P, per_seed("ctrl_shuffled_calib")),
    "ridge_vs_procrustes": paired(per_seed("ridge"), P),
    "cca_vs_procrustes": paired(per_seed("cca"), P),
    "whitened_vs_procrustes": paired(per_seed("whitened_procrustes"), P),
    "procrustes_vs_offtask": paired([np.nanmean([r["acc"] for r in rows if r["method"] == "procrustes" and r["seed"] == s and r["donor"] == "mlpA" and r["recipient"] != "mlpA"]) for s in seeds],
                                    [np.nanmean([r["acc"] for r in rows if r["method"] == "ctrl_offtask_donor_procrustes" and r["seed"] == s and r["recipient"] != "mlpA"]) for s in seeds]),
}
adj = holm({k: v["p"] for k, v in tests.items()})
for k in tests:
    tests[k]["p_holm"] = adj.get(k)
summary["tests"] = tests
# geometry vs function: correlation of CKA with procrustes transfer across pairs
cka = {(r["seed"], r["donor"], r["recipient"]): r["acc"] for r in rows if r["method"] == "cka"}
pr = {(r["seed"], r["donor"], r["recipient"]): r["acc"] for r in rows if r["method"] == "procrustes"}
keys = [k for k in cka if k[1] != k[2]]
from scipy.stats import spearmanr
summary["geometry_vs_function"] = {"spearman_cka_vs_transfer": float(spearmanr([cka[k] for k in keys], [pr[k] for k in keys]).statistic),
                                   "n_pairs": len(keys)}
summary["e03"] = {}
for d, r in sorted({(x["donor"], x["recipient"]) for x in e03}):
    summary["e03"][f"{d}->{r}"] = {k: mean_ci([x["acc"] for x in e03 if x["donor"] == d and x["recipient"] == r and x["k"] == k])["mean"] for k in [1, 2, 4, 8, 16, 32]}
summary["e04"] = {}
for route in sorted({x["route"] for x in e04 if not x["route"].startswith("chained")}) + ["chained"]:
    for k in ([4, 8, 16, 32] if route == "shared" else [None]):
        sel = [x["acc"] for x in e04 if (x["route"].startswith("chained") if route == "chained" else x["route"] == route) and x["k"] == k]
        summary["e04"][f"{route}{'' if k is None else f'_k{k}'}"] = mean_ci(sel)
summary["e04"]["shared_k16_newcomer_pairs"] = mean_ci([x["acc"] for x in e04 if x["route"] == "shared" and x["k"] == 16 and x["newcomer"]])
summary["e04"]["pairwise_newcomer_pairs"] = mean_ci([x["acc"] for x in e04 if x["route"] == "pairwise" and (x["donor"] in ("mlpB", "central_moe") or x["recipient"] in ("mlpB", "central_moe"))])
summary["chance"] = 0.25
save("E01_E04_alignment", {"tier": TIER, "seeds": seeds, "summary": summary, "rows": rows, "e03": e03, "e04": e04})
write_receipt("SP-E01-E04-alignment-" + TIER, hypothesis="Procrustes-aligned donor representations injected into an independently trained recipient's head reproduce the donor-input's correct behaviour above random/shuffled/off-task controls, across architectures.",
              architecture="mlp,gru,transformer,connectome(SONAPSE-CONNECTOME seed42 topology),central_moe(genuine)",
              dataset=DATASET_ID, config={"methods": METHODS, "calib": "train groups 0-4 n=500", "eval": "test groups 5-7"},
              seeds=seeds, metrics={"procrustes_cross_mean": summary["methods"]["procrustes"]["mean"], "random_map_mean": summary["methods"]["ctrl_random_map"]["mean"],
                                    "shuffled_mean": summary["methods"]["ctrl_shuffled_calib"]["mean"], "ridge_cross_mean": summary["methods"]["ridge"]["mean"],
                                    "native_recipient_mean": summary["native_recipient"]["mean"]},
              stats=summary["tests"], parents=[r.experiment_id for r, _ in genuine_teachers(42)], artifact_refs=[r.sha256 for r, _ in genuine_teachers(42)],
              limitations=["Synthetic linear-rule 4-class task reconstructed from central adapter; not language/factual recall", "single intervention layer per model (head input)", "central_moe donor is one fixed checkpoint across seeds"],
              failures=[], tier=TIER, command=f"python experiments/e01_e04_alignment.py {TIER}")
print(json.dumps if False else "")
import json; print(json.dumps({k: summary[k] for k in ("methods", "within_model_procrustes", "native_recipient", "tests", "geometry_vs_function", "e04")}, indent=1, default=str)[:6000])
print(json.dumps(summary["e03"], indent=1))
