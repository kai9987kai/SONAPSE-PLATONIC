"""E05 distillation, E06 fine-tuning, E07 pruning, E08 Platonic pruning, E09 recovery fine-tuning."""
import copy
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import SEEDS, DATASET_ID, pool, split, central_val, make, genuine_teachers, save, Timer
from sonapse_platonic import alignment as A
from sonapse_platonic import learning as L
from sonapse_platonic import pruning as PR
from sonapse_platonic.models import MLP, accuracy, n_params, active_params, head_accuracy
from sonapse_platonic.stats import mean_ci, paired, holm, non_inferior
from sonapse_platonic.evidence import write_receipt

TIER = sys.argv[1] if len(sys.argv) > 1 else "pilot"
WHICH = sys.argv[2].split(",") if len(sys.argv) > 2 else ["e05", "e06", "e07", "e08"]
seeds = SEEDS[:2] if TIER == "smoke" else SEEDS
X, Y, g, idx = pool()
Xte, yte = split("test", 42)
Xva, yva = split("val", 42)
Xcv, ycv = central_val(42)
teacher_refs = [r.experiment_id for r, _ in genuine_teachers(42)]
teacher_shas = [r.sha256 for r, _ in genuine_teachers(42)]


def summarise(res, arms, key="test"):
    return {a: mean_ci([r[key] for r in res if r["arm"] == a]) for a in arms}


def ptests(res, pairs, key="test"):
    t = {}
    for a, b in pairs:
        A_ = [next(r[key] for r in res if r["arm"] == a and r["seed"] == s) for s in seeds]
        B_ = [next(r[key] for r in res if r["arm"] == b and r["seed"] == s) for s in seeds]
        t[f"{a}_vs_{b}"] = paired(A_, B_)
    adj = holm({k: v["p"] for k, v in t.items()})
    for k in t:
        t[k]["p_holm"] = adj.get(k)
    return t


# ============================== E05 distillation ===================================
def e05():
    res = []
    n_lab = 150                                      # scarce labels make teacher knowledge matter
    Xtr_all, ytr_all = split("train", 42)
    for s in seeds:
        rng = np.random.default_rng(s)
        lab = torch.tensor(rng.choice(3000, n_lab, replace=False))
        Xl, yl = Xtr_all[lab], ytr_all[lab]
        Xu = Xtr_all                                  # unlabeled transfer set (teacher-labelled)
        # teachers: genuine central checkpoints + locally trained specialists (trained on full labels: teacher regime)
        genu = [m for _, m in genuine_teachers(42)]
        local = [make("mlp", s + 7, hidden=128), make("gru", s + 7), make("transformer", s + 7)]
        teachers = genu + local
        names = [f"central_{r.runtime_tier if hasattr(r,'runtime_tier') else r.tier}" for r, _ in genuine_teachers(42)] + ["mlp128", "gru", "transformer"]
        vacc = [accuracy(t, Xva, yva) for t in teachers]
        with torch.no_grad():
            tlog = [t(Xu) for t in teachers]
        w = L.evidence_weights(vacc)
        best = int(np.argmax(vacc))
        best_genuine = int(np.argmax(vacc[:len(genu)]))
        T = 2.0
        p_best = F.softmax(tlog[best] / T, -1)
        p_genu = F.softmax(tlog[best_genuine] / T, -1)
        p_multi = L.multi_teacher_targets(tlog, w, T)
        p_uniform = L.multi_teacher_targets(tlog, np.ones(len(teachers)) / len(teachers), T)
        with torch.no_grad():
            Ht = teachers[best].encode(Xu) if hasattr(teachers[best], "encode") else None

        def student():
            torch.manual_seed(s)
            return MLP(16, 16, 4)

        def train_kd(p_soft, extra=None):
            m = student()
            opt = torch.optim.AdamW([p for p in m.parameters()] + (list(extra[0].parameters()) if extra else []), lr=3e-3, weight_decay=1e-4)
            for ep in range(80):
                perm = torch.randperm(3000)
                for i in range(0, 3000, 128):
                    bi = perm[i:i + 128]
                    lab_b = torch.tensor(rng.choice(n_lab, 32))
                    loss = F.cross_entropy(m(Xl[lab_b]), yl[lab_b])
                    if p_soft is not None:
                        loss = loss + L.kd_from_probs(m(Xu[bi]), p_soft[bi], T)
                    if extra is not None:
                        proj, kind = extra
                        hs = m.encode(Xu[bi])
                        if kind == "fitnet":
                            loss = loss + L.repr_loss(proj(hs), Ht[bi])
                        elif kind == "relational":
                            loss = loss + L.relational_loss(hs, Ht[bi])
                    opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            return m

        arms = {
            "supervised_only": lambda: L.fit(student(), Xl, yl, epochs=300, lr=3e-3, batch=32, seed=s),
            "kd_best_genuine_central": lambda: train_kd(p_genu),
            "kd_best_teacher": lambda: train_kd(p_best),
            "kd_multi_uniform": lambda: train_kd(p_uniform),
            "kd_multi_evidence": lambda: train_kd(p_multi),
            "kd_best+fitnet_repr": lambda: train_kd(p_best, (nn.Linear(16, Ht.shape[1]), "fitnet")),
            "kd_best+relational": lambda: train_kd(p_best, (nn.Identity(), "relational")),
        }
        for a, fn in arms.items():
            m = fn()
            res.append({"seed": s, "arm": a, "test": accuracy(m, Xte, yte), "central_val": accuracy(m, Xcv, ycv), "params": n_params(m)})
        res.append({"seed": s, "arm": "teacher_best(" + names[best] + ")", "test": accuracy(teachers[best], Xte, yte),
                    "central_val": accuracy(teachers[best], Xcv, ycv), "params": n_params(teachers[best])})
        for nm, t, va in zip(names, teachers, vacc):
            res.append({"seed": s, "arm": "teacher:" + nm, "test": accuracy(t, Xte, yte), "central_val": accuracy(t, Xcv, ycv), "params": n_params(t), "val": va})
        print("e05 seed", s, flush=True)
    arms = sorted({r["arm"] for r in res if not r["arm"].startswith("teacher")})
    summ = {"test": summarise(res, arms), "central_val": summarise(res, arms, "central_val"),
            "teachers": summarise(res, sorted({r["arm"] for r in res if r["arm"].startswith("teacher:")}))}
    summ["tests"] = ptests(res, [("kd_multi_evidence", "supervised_only"), ("kd_best_teacher", "supervised_only"),
                                 ("kd_best_genuine_central", "supervised_only"),
                                 ("kd_multi_evidence", "kd_best_teacher"), ("kd_multi_evidence", "kd_multi_uniform"),
                                 ("kd_best+fitnet_repr", "kd_best_teacher"), ("kd_best+relational", "kd_best_teacher")])
    save("E05_distillation", {"tier": TIER, "seeds": seeds, "summary": summ, "rows": res})
    write_receipt("SP-E05-distillation-" + TIER, hypothesis="Evidence-weighted multi-teacher KD (genuine SUPERMIX-central MoE + local specialists) into a 16-unit student beats supervised training on 150 labels and single-teacher KD.",
                  architecture="student MLP16; teachers central_moe x3 (genuine), MLP128, GRU48, Transformer32", dataset=DATASET_ID,
                  config={"n_labels": 150, "transfer_set": 3000, "T": 2.0, "epochs": 80}, seeds=seeds,
                  metrics={a: v["mean"] for a, v in summ["test"].items()}, stats=summ["tests"], parents=teacher_refs, artifact_refs=teacher_shas,
                  limitations=["local teachers trained on 3000 labels (more than student)", "synthetic task"], failures=[], tier=TIER,
                  command=f"python experiments/e05_e09_distil_prune.py {TIER} e05")
    return summ


# ============================== E06 fine-tuning ====================================
class TwoHead(nn.Module):
    def __init__(self, base: MLP):
        super().__init__()
        self.base = base
        self.h2 = nn.Linear(base.rep_dim, 4)

    def old(self, x):
        return self.base(x)

    def new(self, x):
        return self.h2(self.base.encode(x))


def e06():
    res = []
    Xa, ya = split("train", 42)
    Xb, yb = split("train", 137)
    Xbt, ybt = split("test", 137)
    for s in seeds:
        base = make("mlp", s, hidden=64)
        old_acc = accuracy(base, Xte, yte)
        rng = np.random.default_rng(s)
        sub = torch.tensor(rng.choice(3000, 600, replace=False))      # limited new-task data
        Xn, yn = Xb[sub], yb[sub]
        replay = Xa[torch.tensor(rng.choice(3000, 200, replace=False))]
        ref = copy.deepcopy(base).eval()

        def run(arm):
            m = TwoHead(copy.deepcopy(base))
            if arm == "frozen_new_head":
                params = list(m.h2.parameters())
                for p in m.base.parameters(): p.requires_grad_(False)
            elif arm == "lora_r4":
                L.apply_lora(m.base, ["l1", "l2"], r=4)
                params = [p for p in m.parameters() if p.requires_grad]
            elif arm == "partial_l2":
                for n, p in m.base.named_parameters(): p.requires_grad_(n.startswith("l2"))
                params = [p for p in m.parameters() if p.requires_grad]
            else:
                params = list(m.parameters())
            opt = torch.optim.AdamW(L.param_groups(m, {"h2": 3e-3}, 1e-3) if arm.startswith("full") else params, lr=3e-3, weight_decay=1e-4)
            for ep in range(60):
                perm = torch.randperm(600)
                for i in range(0, 600, 64):
                    bi = perm[i:i + 64]
                    loss = F.cross_entropy(m.new(Xn[bi]), yn[bi])
                    if arm == "full_ft+preserve":
                        rb = replay[torch.randint(0, 200, (64,))]
                        with torch.no_grad():
                            t = ref(rb)
                        loss = loss + L.kd_loss(m.old(rb), t)
                    opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                new_acc = float((m.new(Xbt).argmax(-1) == ybt).float().mean())
                old_after = float((m.old(Xte).argmax(-1) == yte).float().mean())
                drift = float(((m.base.encode(Xte) - ref.encode(Xte)) ** 2).mean() / ref.encode(Xte).var(0).sum())
            return {"seed": s, "arm": arm, "new_task": new_acc, "old_task_after": old_after, "forgetting": old_acc - old_after,
                    "trainable": sum(p.numel() for p in params), "repr_drift": drift}

        for arm in ["frozen_new_head", "lora_r4", "partial_l2", "full_ft", "full_ft+preserve"]:
            res.append(run(arm))
        # scratch control for the new task with the same data
        sc = L.fit(MLP(16, 64, 4), Xn, yn, epochs=60, lr=3e-3, batch=64, seed=s)
        res.append({"seed": s, "arm": "scratch_new_task", "new_task": accuracy(sc, Xbt, ybt), "old_task_after": None, "forgetting": None, "trainable": n_params(sc)})
        print("e06 seed", s, flush=True)
    arms = ["frozen_new_head", "lora_r4", "partial_l2", "full_ft", "full_ft+preserve", "scratch_new_task"]
    summ = {"new_task": summarise(res, arms, "new_task"),
            "forgetting": {a: mean_ci([r["forgetting"] for r in res if r["arm"] == a]) for a in arms[:-1]},
            "trainable": {a: next(r["trainable"] for r in res if r["arm"] == a) for a in arms}}
    summ["tests"] = ptests(res, [("lora_r4", "full_ft"), ("full_ft+preserve", "full_ft"), ("frozen_new_head", "scratch_new_task")], "new_task")
    summ["tests_forgetting"] = ptests([r for r in res if r["forgetting"] is not None], [("full_ft+preserve", "full_ft"), ("lora_r4", "full_ft")], "forgetting")
    save("E06_finetuning", {"tier": TIER, "seeds": seeds, "summary": summ, "rows": res})
    write_receipt("SP-E06-finetune-" + TIER, hypothesis="Selective fine-tuning (LoRA / preservation loss) adapts to a new rule with less forgetting than full fine-tuning.",
                  architecture="MLP64 two-head", dataset=DATASET_ID, config={"new_task_samples": 600, "replay": 200, "epochs": 60}, seeds=seeds,
                  metrics={**{f"new_{a}": v["mean"] for a, v in summ["new_task"].items()}, **{f"forget_{a}": v["mean"] for a, v in summ["forgetting"].items()}},
                  stats={**summ["tests"], **summ["tests_forgetting"]}, parents=[], artifact_refs=[], limitations=["synthetic task"], failures=[], tier=TIER,
                  command=f"python experiments/e05_e09_distil_prune.py {TIER} e06")
    return summ


# ============================== E07 + E09 pruning ==================================
def latency(m, Xb, reps=200):
    with torch.no_grad():
        for _ in range(10): m(Xb)
        t = time.perf_counter()
        for _ in range(reps): m(Xb)
    return (time.perf_counter() - t) / reps * 1e6        # microseconds


def e07():
    res = []
    Xtr, ytr = split("train", 42)
    Xc, yc = Xva[:500], yva[:500]
    for s in seeds:
        dense = make("mlp", s, hidden=128)
        dacc = accuracy(dense, Xte, yte)
        x1, xb = Xte[:1], Xte[:1024]
        res.append({"seed": s, "arm": "dense", "frac": 0.0, "test": dacc, "test_recovered": dacc, "active": active_params(dense),
                    "lat1_us": latency(dense, x1), "lat1024_us": latency(dense, xb)})
        for frac in [0.25, 0.5, 0.75]:
            for method in ["random", "magnitude", "activity", "taylor", "causal"]:
                m = copy.deepcopy(dense)
                for layer in ["l1", "l2"]:
                    sc = PR.neuron_scores(m, layer, method, Xc, yc, seed=s)
                    PR.prune_neurons(m, layer, sc, frac)
                acc0 = accuracy(m, Xte, yte)
                rec = copy.deepcopy(m)
                L.fit(rec, Xtr, ytr, epochs=10, lr=1e-3, batch=128, seed=s)       # E09 recovery fine-tune
                comp = PR.structurally_compact_mlp(rec)
                res.append({"seed": s, "arm": method, "frac": frac, "test": acc0, "test_recovered": accuracy(rec, Xte, yte),
                            "compact_matches": bool(torch.allclose(comp(Xte), rec(Xte), atol=1e-4)), "active": active_params(rec),
                            "params_compact": n_params(comp), "lat1_us": latency(comp, x1), "lat1024_us": latency(comp, xb)})
            # unstructured magnitude (synapse) pruning: same param reduction, no real dense speed-up
            m = copy.deepcopy(dense)
            PR.prune_synapses_magnitude(m, ["l1", "l2", "out"], frac)
            a0 = accuracy(m, Xte, yte)
            L.fit(m, Xtr, ytr, epochs=10, lr=1e-3, batch=128, seed=s)
            res.append({"seed": s, "arm": "unstructured_magnitude", "frac": frac, "test": a0, "test_recovered": accuracy(m, Xte, yte),
                        "active": active_params(m), "lat1_us": latency(m, x1), "lat1024_us": latency(m, xb)})
            # RigL-style: unstructured prune + gradient regrow 10% of pruned during recovery
            m2 = copy.deepcopy(dense)
            PR.prune_synapses_magnitude(m2, ["l1", "l2", "out"], frac)
            for _ in range(5):
                L.fit(m2, Xtr, ytr, epochs=2, lr=1e-3, batch=128, seed=s)
                for layer in ["l1", "l2"]:
                    PR.rigl_regrow(m2, layer, Xc, yc, n_grow=8)
                    PR.prune_synapses_magnitude(m2, [layer], 0.0)
            res.append({"seed": s, "arm": "rigl_regrow", "frac": frac, "test": None, "test_recovered": accuracy(m2, Xte, yte), "active": active_params(m2)})
            # parameter-matched small dense network trained from scratch (same epochs as dense + recovery)
            h = int(round(128 * (1 - frac)))
            sm = make("mlp", s, hidden=h)
            L.fit(sm, Xtr, ytr, epochs=10, lr=1e-3, batch=128, seed=s)
            res.append({"seed": s, "arm": "small_dense_scratch", "frac": frac, "test": accuracy(sm, Xte, yte), "test_recovered": accuracy(sm, Xte, yte),
                        "active": n_params(sm), "lat1_us": latency(sm, x1), "lat1024_us": latency(sm, xb)})
            # static random sparse mask from init, trained from scratch
            torch.manual_seed(s)
            ss_ = MLP(16, 128, 4)
            for l in [ss_.l1, ss_.l2, ss_.out]:
                l.wmask.copy_((torch.rand_like(l.wmask) > frac).float())
            L.fit(ss_, Xtr, ytr, epochs=70, lr=3e-3, batch=128, seed=s)
            res.append({"seed": s, "arm": "static_sparse_scratch", "frac": frac, "test": accuracy(ss_, Xte, yte), "test_recovered": accuracy(ss_, Xte, yte), "active": active_params(ss_)})
        print("e07 seed", s, flush=True)
    summ = {}
    for frac in [0.25, 0.5, 0.75]:
        d = {}
        for a in ["random", "magnitude", "activity", "taylor", "causal", "unstructured_magnitude", "rigl_regrow", "small_dense_scratch", "static_sparse_scratch"]:
            sel = [r for r in res if r["arm"] == a and r["frac"] == frac]
            d[a] = {"pre_recovery": mean_ci([r["test"] for r in sel if r["test"] is not None])["mean"] if any(r["test"] is not None for r in sel) else None,
                    "post_recovery": mean_ci([r["test_recovered"] for r in sel]),
                    "lat1_us": float(np.mean([r["lat1_us"] for r in sel])) if "lat1_us" in sel[0] else None,
                    "lat1024_us": float(np.mean([r["lat1024_us"] for r in sel])) if "lat1024_us" in sel[0] else None,
                    "active_params": float(np.mean([r["active"] for r in sel]))}
        summ[f"frac_{frac}"] = d
    dn = [r for r in res if r["arm"] == "dense"]
    summ["dense"] = {"test": mean_ci([r["test"] for r in dn]), "lat1_us": float(np.mean([r["lat1_us"] for r in dn])),
                     "lat1024_us": float(np.mean([r["lat1024_us"] for r in dn])), "active": dn[0]["active"]}
    # causal vs magnitude pre-recovery at 50% and 75%
    tests = {}
    for frac in [0.5, 0.75]:
        for a, b in [("causal", "magnitude"), ("causal", "random"), ("taylor", "magnitude"), ("causal", "small_dense_scratch")]:
            key = "test" if b != "small_dense_scratch" else "test_recovered"
            A_ = [next(r[key if a != 'causal' or b != 'small_dense_scratch' else 'test_recovered'] for r in res if r["arm"] == a and r["frac"] == frac and r["seed"] == s) for s in seeds]
            B_ = [next(r[key] for r in res if r["arm"] == b and r["frac"] == frac and r["seed"] == s) for s in seeds]
            tests[f"{a}_vs_{b}@{frac}"] = paired(A_, B_)
    adj = holm({k: v["p"] for k, v in tests.items()})
    for k in tests: tests[k]["p_holm"] = adj.get(k)
    summ["tests"] = tests
    save("E07_E09_pruning", {"tier": TIER, "seeds": seeds, "summary": summ, "rows": res})
    write_receipt("SP-E07-E09-pruning-" + TIER, hypothesis="Causal-intervention neuron pruning preserves accuracy better than magnitude/random at 50-75% sparsity; recovery fine-tuning restores accuracy; structured pruning yields measured latency gains.",
                  architecture="MLP128 -> compacted MLP", dataset=DATASET_ID, config={"fracs": [0.25, 0.5, 0.75], "recovery_epochs": 10, "causal_set": "val[:500]"}, seeds=seeds,
                  metrics={f"{a}@{f}": summ[f"frac_{f}"][a]["post_recovery"]["mean"] for f in [0.25, 0.5, 0.75] for a in ["causal", "magnitude", "random", "small_dense_scratch"]},
                  stats=tests, parents=[], artifact_refs=[], limitations=["CPU wall-clock micro-benchmarks are noisy; tiny networks are overhead-dominated"], failures=[], tier=TIER,
                  command=f"python experiments/e05_e09_distil_prune.py {TIER} e07")
    return summ


# ============================== E08 Platonic pruning ===============================
def e08():
    """Two co-deployed specialists on the same input: A (rule 42) and B (rule 137).
    Consolidation removes B's encoder and feeds B's head with align(A.encode(x))."""
    res = []
    Xb_tr, yb_tr = split("train", 137)
    Xbt, ybt = split("test", 137)
    Xcal = split("train", 42)[0][:1000]
    margin = 0.02
    for s in seeds:
        mA = make("mlp", s, task=42)
        mB = make("mlp", s + 500, task=137)
        with torch.no_grad():
            HA, HB = mA.encode(Xcal).numpy(), mB.encode(Xcal).numpy()
            soft_B = F.softmax(mB(Xcal) / 2.0, -1)
        b_native = accuracy(mB, Xbt, ybt)

        def eval_sub(fn):
            with torch.no_grad():
                return float((fn(Xbt).argmax(-1) == ybt).float().mean())

        maps = {"procrustes": A.procrustes(HA, HB), "ridge": A.ridge(HA, HB)}
        maps["random_map"] = A.random_orthogonal_like(maps["procrustes"], s)
        for nm, mp in maps.items():
            W = torch.tensor(mp.W, dtype=torch.float32); ma = torch.tensor(mp.mean_a, dtype=torch.float32); mb = torch.tensor(mp.mean_b, dtype=torch.float32)
            fn = lambda x, W=W, ma=ma, mb=mb: mB.head((mA.encode(x) - ma) @ W.T + mb)
            res.append({"seed": s, "arm": f"substitute_{nm}", "b_acc": eval_sub(fn), "b_native": b_native, "label_free": True})
        # substitution + head distillation (label-free: B's own soft outputs on calibration inputs)
        head = copy.deepcopy(mB.out)
        mp = maps["ridge"]
        W = torch.tensor(mp.W, dtype=torch.float32); ma = torch.tensor(mp.mean_a, dtype=torch.float32); mb = torch.tensor(mp.mean_b, dtype=torch.float32)
        adapter = nn.Linear(64, 64); nn.init.zeros_(adapter.weight); nn.init.zeros_(adapter.bias)
        opt = torch.optim.AdamW(list(head.parameters()) + list(adapter.parameters()), lr=2e-3)
        with torch.no_grad():
            HAc = mA.encode(Xcal)
        for ep in range(150):
            z = (HAc - ma) @ W.T + mb
            loss = L.kd_from_probs(head(z + adapter(z)), soft_B)
            opt.zero_grad(); loss.backward(); opt.step()
        fn = lambda x: head(((mA.encode(x) - ma) @ W.T + mb) + adapter(((mA.encode(x) - ma) @ W.T + mb)))
        res.append({"seed": s, "arm": "substitute_ridge+head_distil", "b_acc": eval_sub(fn), "b_native": b_native, "label_free": True})
        # standard multi-head baseline: new head on A's encoder trained WITH labels
        nh = nn.Linear(64, 4); opt = torch.optim.AdamW(nh.parameters(), lr=3e-3)
        with torch.no_grad():
            HAt = mA.encode(Xb_tr)
        for ep in range(150):
            loss = F.cross_entropy(nh(HAt), yb_tr); opt.zero_grad(); loss.backward(); opt.step()
        res.append({"seed": s, "arm": "shared_encoder_new_head_labels", "b_acc": eval_sub(lambda x: nh(mA.encode(x))), "b_native": b_native, "label_free": False})
        print("e08 seed", s, flush=True)

    # cost accounting (per sample MACs; measured wall-clock for the full two-task system)
    mA = make("mlp", 1, task=42); mB = make("mlp", 2, task=137)
    enc_macs = 16 * 64 + 64 * 64
    head_macs = 64 * 4
    map_macs = 64 * 64
    adapter_macs = 64 * 64
    cost = {"original_system_macs": 2 * enc_macs + 2 * head_macs,
            "substitute_macs": enc_macs + 2 * head_macs + map_macs,
            "substitute+adapter_macs": enc_macs + 2 * head_macs + map_macs + adapter_macs,
            "shared_new_head_macs": enc_macs + 2 * head_macs,
            "original_params": n_params(mA) + n_params(mB),
            "substitute_params": n_params(mA) + 64 * 4 + 4 + 64 * 64 + 64,
            "note": "map can be folded into B's head (W_head @ W_map) at zero extra inference cost once fixed"}
    xb = Xbt[:1024]
    Wf = torch.tensor(A.ridge(mA.encode(Xcal).detach().numpy(), mB.encode(Xcal).detach().numpy()).W, dtype=torch.float32)
    folded = nn.Linear(64, 4)
    with torch.no_grad():
        folded.weight.copy_(mB.out.weight @ Wf)
    def sys_orig(x):
        return mA(x), mB(x)
    def sys_folded(x):
        h = mA.encode(x); return mA.head(h), folded(h)
    cost["lat1024_orig_us"] = latency(lambda x: sys_orig(x), xb)
    cost["lat1024_folded_us"] = latency(lambda x: sys_folded(x), xb)
    cost["lat1_orig_us"] = latency(lambda x: sys_orig(x), xb[:1])
    cost["lat1_folded_us"] = latency(lambda x: sys_folded(x), xb[:1])
    arms = sorted({r["arm"] for r in res})
    summ = {"b_acc": summarise(res, arms, "b_acc"), "b_native": mean_ci([r["b_native"] for r in res if r["arm"] == arms[0]]), "cost": cost, "margin": margin}
    ni = {}
    for a in arms:
        d = paired([r["b_acc"] for r in res if r["arm"] == a], [r["b_native"] for r in res if r["arm"] == a])
        d["non_inferior_at_margin"] = non_inferior(d["diff_lo"], margin)
        ni[a] = d
    summ["vs_native_B"] = ni
    save("E08_platonic_pruning", {"tier": TIER, "seeds": seeds, "summary": summ, "rows": res})
    write_receipt("SP-E08-platonic-pruning-" + TIER, hypothesis="B's encoder can be removed and replaced by an aligned map from co-deployed A's representation without losing more than 2 points of B accuracy (non-inferiority), reducing MACs.",
                  architecture="2x MLP64 specialists -> 1 encoder + map", dataset=DATASET_ID, config={"margin": margin, "calib_n": 1000}, seeds=seeds,
                  metrics={**{a: v["mean"] for a, v in summ["b_acc"].items()}, "b_native": summ["b_native"]["mean"]},
                  stats={**ni, "cost": cost}, parents=[], artifact_refs=[], limitations=["A and B see identical inputs; consolidation of different-input modules untested", "synthetic linear rules share input information"],
                  failures=[a for a, d in ni.items() if not d["non_inferior_at_margin"]], tier=TIER,
                  command=f"python experiments/e05_e09_distil_prune.py {TIER} e08")
    return summ


out = {}
for w in WHICH:
    out[w] = globals()[w]()
print(json.dumps(out, indent=1, default=str)[:12000])
