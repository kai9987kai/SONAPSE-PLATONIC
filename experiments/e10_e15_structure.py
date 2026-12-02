"""E10 growth, E11 graft/transplant into a SONAPSE-CONNECTOME recipient, E12 continual learning,
E15 world-agent (gridworld) with policy distillation, damage and recovery."""
import copy
import json
import sys
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import SEEDS, DATASET_ID, pool, split, make, genuine_teachers, adjacency, save, TASKS
from sonapse_platonic import alignment as A
from sonapse_platonic import learning as L
from sonapse_platonic import pruning as PR
from sonapse_platonic.grafts import PlatonicGraft, GraftedConnectome
from sonapse_platonic.models import MLP, ConnectomeNet, MaskedLinear, accuracy, n_params
from sonapse_platonic.stats import mean_ci, paired, holm
from sonapse_platonic.evidence import write_receipt

TIER = sys.argv[1] if len(sys.argv) > 1 else "pilot"
WHICH = sys.argv[2].split(",") if len(sys.argv) > 2 else ["e10", "e11", "e12", "e15"]
seeds = SEEDS[:2] if TIER == "smoke" else SEEDS


def tests_for(res, pairs, key, arm="arm"):
    t = {}
    for a, b in pairs:
        t[f"{a}_vs_{b}"] = paired([next(r[key] for r in res if r[arm] == a and r["seed"] == s) for s in seeds],
                                  [next(r[key] for r in res if r[arm] == b and r["seed"] == s) for s in seeds])
    adj = holm({k: v["p"] for k, v in t.items()})
    for k in t: t[k]["p_holm"] = adj.get(k)
    return t


# ---------------------------- multi-task conditioned data ------------------------
def mt_data(name):
    X, Y, _, idx = pool()
    i = idx[name]
    xs, ys, ts = [], [], []
    for k, t in enumerate(TASKS):
        oh = torch.zeros(len(i), 3); oh[:, k] = 1
        xs.append(torch.cat([X[i], oh], 1)); ys.append(Y[t][i]); ts.append(torch.full((len(i),), k))
    return torch.cat(xs), torch.cat(ys), torch.cat(ts)


# ================================ E10 growth ======================================
def widen(m: MLP, add: int, seed=0) -> MLP:
    """Function-preserving growth of l1/l2 hidden width (new units: small in, zero out)."""
    g = torch.Generator().manual_seed(seed)
    h = m.l1.out_features
    n = MLP(m.l1.in_features, h + add, m.out.out_features)
    with torch.no_grad():
        for new, old, grow_in, grow_out in [(n.l1, m.l1, False, True), (n.l2, m.l2, True, True), (n.out, m.out, True, False)]:
            new.weight.zero_(); new.bias.zero_()
            oi, oo = old.in_features, old.out_features
            new.weight[:oo, :oi] = old.weight * old.wmask
            new.bias[:oo] = old.bias
            if grow_out and new is not n.out:
                new.weight[oo:, :] = torch.randn(new.out_features - oo, new.in_features, generator=g) * 0.05
                if new is n.l2:
                    new.weight[:oo, oi:] = 0.0          # old units ignore new units -> function preserved
    return n


def e10():
    Xtr, ytr, _ = mt_data("train"); Xva, yva, _ = mt_data("val"); Xte, yte, _ = mt_data("test")
    res = []
    EPOCHS, START, BUDGET, STEP = 120, 4, 32, 4

    def train_epochs(m, ep, seed):
        return L.fit(m, Xtr, ytr, epochs=ep, lr=3e-3, batch=256, seed=seed)

    def cost(h):  # params proxy for per-epoch training cost
        return 19 * h + h * h + h * 4

    for s in seeds:
        rng = np.random.default_rng(s)
        for arm in ["fixed_small", "fixed_budget", "growth_on_plateau", "random_growth", "fixed_matched_final"]:
            torch.manual_seed(s)
            if arm == "fixed_budget":
                m, sched = MLP(19, BUDGET, 4), []
            elif arm == "fixed_small":
                m, sched = MLP(19, START, 4), []
            elif arm == "fixed_matched_final":
                h = next((r["final_width"] for r in res if r["seed"] == s and r["arm"] == "growth_on_plateau"), START)
                m, sched = MLP(19, h, 4), []
            else:
                m, sched = MLP(19, START, 4), []
            hist, flops, events = [], 0, []
            n_growth = next((r["growth_events"] for r in res if r["seed"] == s and r["arm"] == "growth_on_plateau"), 0)
            rand_epochs = set(rng.choice(np.arange(10, EPOCHS - 10), n_growth, replace=False).tolist()) if arm == "random_growth" else set()
            for ep in range(0, EPOCHS, 5):
                train_epochs(m, 5, s + ep)
                flops += 5 * cost(m.l1.out_features)
                with torch.no_grad():
                    vl = float(F.cross_entropy(m(Xva), yva))
                hist.append(vl)
                trigger = False
                if arm == "growth_on_plateau" and len(hist) >= 3 and m.l1.out_features < BUDGET:
                    trigger = (hist[-3] - hist[-1]) / hist[-3] < 0.02          # persistent prediction error plateau
                if arm == "random_growth" and any(e in rand_epochs for e in range(ep, ep + 5)) and m.l1.out_features < BUDGET:
                    trigger = True
                if trigger:
                    m = widen(m, STEP, seed=s + ep); events.append(ep); hist = []
            res.append({"seed": s, "arm": arm, "test": accuracy(m, Xte, yte), "final_width": m.l1.out_features,
                        "growth_events": len(events), "train_cost_proxy": flops, "params": n_params(m)})
        print("e10 seed", s, flush=True)
    arms = ["fixed_small", "fixed_budget", "growth_on_plateau", "random_growth", "fixed_matched_final"]
    summ = {a: {"test": mean_ci([r["test"] for r in res if r["arm"] == a]),
                "width": float(np.mean([r["final_width"] for r in res if r["arm"] == a])),
                "train_cost_proxy": float(np.mean([r["train_cost_proxy"] for r in res if r["arm"] == a]))} for a in arms}
    summ["tests"] = tests_for(res, [("growth_on_plateau", "fixed_small"), ("growth_on_plateau", "random_growth"),
                                    ("growth_on_plateau", "fixed_matched_final"), ("growth_on_plateau", "fixed_budget")], "test")
    save("E10_growth", {"tier": TIER, "seeds": seeds, "summary": summ, "rows": res})
    write_receipt("SP-E10-growth-" + TIER, hypothesis="Plateau-triggered function-preserving neurogenesis beats random-time growth and a fixed network of the same final size.",
                  architecture="MLP widen 4->32", dataset=DATASET_ID + "; 3-task conditioned", config={"epochs": 120, "step": 4, "budget": 32}, seeds=seeds,
                  metrics={a: summ[a]["test"]["mean"] for a in arms}, stats=summ["tests"], parents=[], artifact_refs=[], limitations=["tiny budget; single trigger rule"],
                  failures=[], tier=TIER, command=f"python experiments/e10_e15_structure.py {TIER} e10")
    return summ


# =========================== E11 graft / transplantation ==========================
def e11():
    """Recipient: connectome on SONAPSE-CONNECTOME seed137 topology trained on rule 137 (core frozen).
    Goal: absorb rule-42 capability through a graft from (a) the genuine SUPERMIX-central MoE
    checkpoint, (b) a donor connectome (seed42 topology) trained on rule 42 (circuit transplant)."""
    Xtr, ytr = split("train", 42); Xte, yte = split("test", 42)
    X137te, y137te = split("test", 137)
    rows = []
    moe_ref, moe = genuine_teachers(42)[-1]
    for s in seeds:
        rec = make("connectome137", s, task=137)
        r137_before = accuracy(rec, X137te, y137te)
        donorC = make("connectome", s + 3, task=42)
        rng = np.random.default_rng(s)
        sub = torch.tensor(rng.choice(3000, 300, replace=False))       # few labels for the new capability
        Xs, ys = Xtr[sub], ytr[sub]
        with torch.no_grad():
            Hrec_cal = rec.encode(Xtr[:800]).numpy()
        for donor_name, donor in [("central_moe", moe), ("connectome42_transplant", donorC)]:
            with torch.no_grad():
                Zs, Zte, Zcal = donor.encode(Xs), donor.encode(Xte), donor.encode(Xtr[:800]).numpy()
                conf_s = F.softmax(donor(Xs), -1).max(-1).values
                conf_te = F.softmax(donor(Xte), -1).max(-1).values
            amap = A.procrustes(Zcal, Hrec_cal)
            for mode in ["direct", "local", "hybrid", "linear"]:
                torch.manual_seed(s)
                gm = GraftedConnectome(copy.deepcopy(rec), PlatonicGraft(Zs.shape[1], rec.n, mode, amap=amap, seed=s))
                opt = torch.optim.AdamW([p for p in gm.parameters() if p.requires_grad], lr=5e-3)
                for ep in range(150):
                    perm = torch.randperm(300)
                    for i in range(0, 300, 64):
                        bi = perm[i:i + 64]
                        loss = F.cross_entropy(gm(Xs[bi], Zs[bi], conf_s[bi]), ys[bi])
                        opt.zero_grad(); loss.backward(); opt.step()
                gm.eval()
                with torch.no_grad():
                    acc = float((gm(Xte, Zte, conf_te).argmax(-1) == yte).float().mean())
                rows.append({"seed": s, "donor": donor_name, "arm": f"{donor_name}:{mode}", "mode": mode, "test42": acc,
                             "causal_contribution": gm.causal_contribution(Xte, Zte, conf_te, yte),
                             "retention137": accuracy(gm.r, X137te, y137te) - r137_before, "trainable": gm.trainable_params()})
        # controls: no donor (new head on frozen recipient only); recipient fully fine-tuned on the 300 labels; donor alone
        hd = copy.deepcopy(rec);
        for p in hd.parameters(): p.requires_grad_(False)
        nh = nn.Linear(rec.n, 4); opt = torch.optim.AdamW(nh.parameters(), lr=5e-3)
        with torch.no_grad():
            Hs = hd.encode(Xs)
        for ep in range(300):
            loss = F.cross_entropy(nh(Hs), ys); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            rows.append({"seed": s, "donor": "none", "arm": "no_donor_new_head", "mode": None, "test42": float((nh(hd.encode(Xte)).argmax(-1) == yte).float().mean()),
                         "causal_contribution": 0.0, "retention137": 0.0, "trainable": n_params(nh)})
        ft = copy.deepcopy(rec); L.fit(ft, Xs, ys, epochs=150, lr=3e-3, batch=64, seed=s)
        rows.append({"seed": s, "donor": "none", "arm": "recipient_full_finetune", "mode": None, "test42": accuracy(ft, Xte, yte),
                     "causal_contribution": 0.0, "retention137": accuracy(ft, X137te, y137te) - r137_before, "trainable": n_params(ft)})
        rows.append({"seed": s, "donor": "central_moe", "arm": "donor_alone:central_moe", "mode": None, "test42": accuracy(moe, Xte, yte),
                     "causal_contribution": None, "retention137": None, "trainable": 0})
        rows.append({"seed": s, "donor": "connectome42", "arm": "donor_alone:connectome42", "mode": None, "test42": accuracy(donorC, Xte, yte),
                     "causal_contribution": None, "retention137": None, "trainable": 0})
        print("e11 seed", s, flush=True)
    arms = sorted({r["arm"] for r in rows})
    summ = {a: {"test42": mean_ci([r["test42"] for r in rows if r["arm"] == a]),
                "causal": float(np.mean([r["causal_contribution"] for r in rows if r["arm"] == a and r["causal_contribution"] is not None] or [np.nan])),
                "retention137_delta": float(np.mean([r["retention137"] for r in rows if r["arm"] == a and r["retention137"] is not None] or [np.nan])),
                "trainable": next(r["trainable"] for r in rows if r["arm"] == a)} for a in arms}
    pairs = []
    for d in ["central_moe", "connectome42_transplant"]:
        pairs += [(f"{d}:direct", f"{d}:linear"), (f"{d}:local", f"{d}:linear"), (f"{d}:hybrid", f"{d}:linear"), (f"{d}:direct", "no_donor_new_head")]
    summ["tests"] = tests_for(rows, pairs, "test42")
    save("E11_grafts", {"tier": TIER, "seeds": seeds, "summary": summ, "rows": rows})
    write_receipt("SP-E11-grafts-" + TIER, hypothesis="Aligned Platonic grafts transfer a capability into a frozen SONAPSE-CONNECTOME-topology recipient better than a parameter-matched linear graft and without disturbing the recipient's original task.",
                  architecture="ConnectomeNet(seed137 topology) + PlatonicGraft{direct,local,hybrid,linear}; donors genuine central_moe / ConnectomeNet(seed42)",
                  dataset=DATASET_ID, config={"labels": 300, "epochs": 150}, seeds=seeds, metrics={a: v["test42"]["mean"] for a, v in summ.items() if a != "tests"},
                  stats=summ["tests"], parents=[moe_ref.experiment_id], artifact_refs=[moe_ref.sha256, adjacency(42)[1].sha256, adjacency(137)[1].sha256],
                  limitations=["donor must still run at inference (graft is not consolidation)", "retention is structurally guaranteed since core frozen and graft only on new path"],
                  failures=[], tier=TIER, command=f"python experiments/e10_e15_structure.py {TIER} e11")
    return summ


# =========================== E12 continual learning ===============================
def e12():
    Xtr, ytr, ttr = mt_data("train"); Xte, yte, tte = mt_data("test")
    res = []
    EP = 30
    for s in seeds:
        for arm in ["naive", "replay", "ewc", "replay+consolidation", "joint_upper_bound"]:
            torch.manual_seed(s)
            m = MLP(19, 64, 4)
            acc_mat = np.zeros((3, 3))
            buf_x, buf_y = [], []
            ewcs = []
            if arm == "joint_upper_bound":
                L.fit(m, Xtr, ytr, epochs=EP, lr=3e-3, batch=128, seed=s)
                for j in range(3):
                    acc_mat[2, j] = accuracy(m, Xte[tte == j], yte[tte == j])
                res.append({"seed": s, "arm": arm, "avg_final": acc_mat[2].mean(), "forgetting": 0.0, "bwt": 0.0}); continue
            for k in range(3):
                Xk, yk = Xtr[ttr == k], ytr[ttr == k]
                snap = copy.deepcopy(m).eval()
                main_ep = EP - 5 if arm == "replay+consolidation" else EP         # equal total epochs
                def extra(xb, yb, idx, k=k):
                    out = {}
                    if arm in ("replay", "replay+consolidation") and buf_x:
                        bx, by = torch.cat(buf_x), torch.cat(buf_y)
                        j = torch.randint(0, len(bx), (len(xb),))
                        out["replay"] = F.cross_entropy(m(bx[j]), by[j])
                    if arm == "ewc" and ewcs:
                        out["ewc"] = 50.0 * sum(e.penalty(m) for e in ewcs)
                    return out
                L.fit(m, Xk, yk, epochs=main_ep, lr=3e-3, batch=128, seed=s + k, extra=extra)
                if arm == "replay+consolidation" and buf_x:
                    # bounded offline consolidation: replay buffer + new-task sample, KD from pre-task snapshot on old data
                    bx, by = torch.cat(buf_x), torch.cat(buf_y)
                    sel = torch.randperm(len(Xk))[:200]
                    cx, cy = torch.cat([bx, Xk[sel]]), torch.cat([by, yk[sel]])
                    old = torch.cat([torch.zeros(len(bx), dtype=torch.bool), torch.ones(len(sel), dtype=torch.bool)])
                    def kd_extra(xb, yb, idx):
                        mask = ~old[idx]
                        if mask.sum() == 0:
                            return {}
                        with torch.no_grad():
                            t = snap(xb[mask])
                        return {"kd": L.kd_loss(m(xb[mask]), t)}
                    L.fit(m, cx, cy, epochs=5 * max(1, len(Xk) // len(cx)), lr=1e-3, batch=128, seed=s + 50 + k, extra=kd_extra)
                elif arm == "replay+consolidation":
                    L.fit(m, Xk, yk, epochs=5, lr=3e-3, batch=128, seed=s + 99)
                if arm == "ewc":
                    ewcs.append(L.EWC(m, Xk, yk, samples=128))
                sel = torch.randperm(len(Xk))[:200]
                buf_x.append(Xk[sel]); buf_y.append(yk[sel])
                for j in range(3):
                    acc_mat[k, j] = accuracy(m, Xte[tte == j], yte[tte == j])
            forgetting = np.mean([acc_mat[:2, j].max() - acc_mat[2, j] for j in range(2)])
            bwt = np.mean([acc_mat[2, j] - acc_mat[j, j] for j in range(2)])
            res.append({"seed": s, "arm": arm, "avg_final": float(acc_mat[2].mean()), "forgetting": float(forgetting), "bwt": float(bwt),
                        "acc_matrix": acc_mat.tolist()})
        print("e12 seed", s, flush=True)
    arms = ["naive", "replay", "ewc", "replay+consolidation", "joint_upper_bound"]
    summ = {a: {k: mean_ci([r[k] for r in res if r["arm"] == a]) for k in ["avg_final", "forgetting", "bwt"]} for a in arms}
    summ["tests"] = tests_for(res, [("replay", "naive"), ("ewc", "naive"), ("replay+consolidation", "replay")], "avg_final")
    save("E12_continual", {"tier": TIER, "seeds": seeds, "summary": summ, "rows": res})
    write_receipt("SP-E12-continual-" + TIER, hypothesis="Offline consolidation (replay + KD from pre-task snapshot) retains historical rules better than ordinary replay at equal epoch budget.",
                  architecture="MLP64 task-conditioned", dataset=DATASET_ID + "; sequence 42->137->2026", config={"epochs_per_task": EP, "buffer_per_task": 200}, seeds=seeds,
                  metrics={f"{a}_avg_final": summ[a]["avg_final"]["mean"] for a in arms}, stats=summ["tests"], parents=[], artifact_refs=[], limitations=["consolidation is an engineering mechanism, not a model of sleep"],
                  failures=[], tier=TIER, command=f"python experiments/e10_e15_structure.py {TIER} e12")
    return summ


# =========================== E15 world agent ======================================
ACTS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Grid:
    """Gridworld: reach food; walls block. Observation = 5x5 egocentric wall/food window + food direction sign."""
    def __init__(self, size=9, wall_p=0.15, seed=0, noise=0.0):
        self.rng = np.random.default_rng(seed)
        self.size, self.noise = size, noise
        while True:
            self.walls = self.rng.random((size, size)) < wall_p
            free = np.argwhere(~self.walls)
            a, f = free[self.rng.choice(len(free), 2, replace=False)]
            self.pos, self.food = tuple(a), tuple(f)
            if self.dist(self.pos) is not None:
                break

    def wall(self, p):
        r, c = p
        return not (0 <= r < self.size and 0 <= c < self.size) or self.walls[r, c]

    def dist(self, start):
        q, seen = deque([(start, 0)]), {start}
        while q:
            p, d = q.popleft()
            if p == self.food:
                return d
            for dr, dc in ACTS:
                n = (p[0] + dr, p[1] + dc)
                if n not in seen and not self.wall(n):
                    seen.add(n); q.append((n, d + 1))
        return None

    def expert(self):
        best, ba = None, 0
        for a, (dr, dc) in enumerate(ACTS):
            n = (self.pos[0] + dr, self.pos[1] + dc)
            if not self.wall(n):
                d = self.dist(n)
                if d is not None and (best is None or d < best):
                    best, ba = d, a
        return ba

    def obs(self):
        r, c = self.pos
        win = np.array([[1.0 if self.wall((r + i, c + j)) else 0.0 for j in range(-2, 3)] for i in range(-2, 3)]).flatten()
        foodw = np.array([[1.0 if (r + i, c + j) == self.food else 0.0 for j in range(-2, 3)] for i in range(-2, 3)]).flatten()
        dvec = np.array([np.sign(self.food[0] - r), np.sign(self.food[1] - c), (self.food[0] - r) / self.size, (self.food[1] - c) / self.size])
        o = np.concatenate([win, foodw, dvec]).astype(np.float32)
        if self.noise:
            flip = self.rng.random(50) < self.noise
            o[:50] = np.where(flip, 1 - o[:50], o[:50])
        return o

    def step(self, a):
        n = (self.pos[0] + ACTS[a][0], self.pos[1] + ACTS[a][1])
        if not self.wall(n):
            self.pos = n
        return self.pos == self.food


def collect(n_eps, seed0, **kw):
    O, Aa = [], []
    for e in range(n_eps):
        g = Grid(seed=seed0 + e, **kw)
        for _ in range(40):
            O.append(g.obs()); a = g.expert(); Aa.append(a)
            if g.step(a):
                break
    return torch.tensor(np.array(O)), torch.tensor(Aa)


@torch.no_grad()
def success(policy, n_eps, seed0, max_steps=40, **kw):
    ok, steps = 0, []
    for e in range(n_eps):
        g = Grid(seed=seed0 + e, **kw)
        for t in range(max_steps):
            if g.step(int(policy(torch.tensor(g.obs())[None]).argmax(-1))):
                ok += 1; steps.append(t + 1); break
    return ok / n_eps


def e15():
    res = []
    for s in seeds:
        O, Aa = collect(300, 10_000 * (s + 1))                       # expert demonstrations (BFS planner)
        conds = {"iid_layouts": dict(), "dense_walls": dict(wall_p=0.25), "sensor_noise": dict(noise=0.05), "larger_world": dict(size=13)}
        agents = {}
        torch.manual_seed(s)
        agents["bc_mlp"] = L.fit(MLP(54, 64, 4), O, Aa, epochs=60, lr=3e-3, batch=128, seed=s)
        torch.manual_seed(s)
        agents["bc_connectome"] = L.fit(ConnectomeNet(54, 4, adjacency=adjacency(42)[0], seed=s), O, Aa, epochs=60, lr=3e-3, batch=128, seed=s)
        # DAgger: roll out the BC MLP, relabel visited states with the expert, aggregate
        dag = copy.deepcopy(agents["bc_mlp"]); Od, Ad = [O], [Aa]
        for it in range(3):
            Oi, Ai = [], []
            for e in range(100):
                g = Grid(seed=777_000 + 1000 * s + 100 * it + e)
                for _ in range(40):
                    o = g.obs(); Oi.append(o); Ai.append(g.expert())
                    with torch.no_grad():
                        a = int(dag(torch.tensor(o)[None]).argmax(-1))
                    if g.step(a): break
            Od.append(torch.tensor(np.array(Oi))); Ad.append(torch.tensor(Ai))
            L.fit(dag, torch.cat(Od), torch.cat(Ad), epochs=15, lr=2e-3, batch=128, seed=s + it)
        agents["dagger_mlp"] = dag
        for name, ag in agents.items():
            row = {"seed": s, "agent": name}
            for cn, kw in conds.items():
                row[cn] = success(ag, 100, 900_000 + 1000 * s, **kw)
            res.append(row)
        # damage + recovery on the DAgger agent (30% of hidden l2 neurons silenced)
        base = agents["dagger_mlp"]
        dmg = copy.deepcopy(base)
        killed = PR.prune_neurons(dmg, "l2", PR.neuron_scores(dmg, "l2", "random", seed=s), 0.3)
        row = {"seed": s, "agent": "damaged", "iid_layouts": success(dmg, 100, 900_000 + 1000 * s)}
        res.append(row)
        rep_idx = torch.randperm(len(O))[:1500]
        rec = copy.deepcopy(dmg); L.fit(rec, O[rep_idx], Aa[rep_idx], epochs=10, lr=2e-3, batch=128, seed=s)
        res.append({"seed": s, "agent": "damaged+replay_finetune", "iid_layouts": success(rec, 100, 900_000 + 1000 * s)})
        rg = copy.deepcopy(dmg)
        with torch.no_grad():
            for i in killed:
                rg.l2.omask[i] = 1.0
                rg.l2.weight[i].normal_(0, 0.05); rg.l2.bias[i] = 0; rg.out.weight[:, i] = 0
        L.fit(rg, O[rep_idx], Aa[rep_idx], epochs=10, lr=2e-3, batch=128, seed=s)
        res.append({"seed": s, "agent": "damaged+regrow+replay", "iid_layouts": success(rg, 100, 900_000 + 1000 * s)})
        print("e15 seed", s, flush=True)
    agents = ["bc_mlp", "bc_connectome", "dagger_mlp"]
    conds = ["iid_layouts", "dense_walls", "sensor_noise", "larger_world"]
    summ = {a: {c: mean_ci([r[c] for r in res if r["agent"] == a]) for c in conds} for a in agents}
    for a in ["damaged", "damaged+replay_finetune", "damaged+regrow+replay"]:
        summ[a] = {"iid_layouts": mean_ci([r["iid_layouts"] for r in res if r["agent"] == a])}
    summ["tests"] = tests_for(res, [("dagger_mlp", "bc_mlp"), ("bc_connectome", "bc_mlp"), ("damaged+replay_finetune", "damaged"),
                                    ("damaged+regrow+replay", "damaged+replay_finetune")], "iid_layouts", arm="agent")
    save("E15_world_agent", {"tier": TIER, "seeds": seeds, "summary": summ, "rows": res})
    write_receipt("SP-E15-world-agent-" + TIER, hypothesis="Policy distillation from a planner yields a gridworld agent that generalises to unseen layouts; replay/regrowth recovers from pathway damage.",
                  architecture="MLP64 / ConnectomeNet(seed42 topology) policies", dataset="procedural gridworld (seeds disjoint train/test)", config={"demos": 300, "dagger_iters": 3},
                  seeds=seeds, metrics={f"{a}_{c}": summ[a][c]["mean"] for a in agents for c in conds}, stats=summ["tests"], parents=[], artifact_refs=[adjacency(42)[1].sha256],
                  limitations=["Original Poseidon/GenesisEngine environments not reused (no compatible automated entrypoint located); small procedural gridworld instead"],
                  failures=[], tier=TIER, command=f"python experiments/e10_e15_structure.py {TIER} e15")
    return summ


out = {}
for w in WHICH:
    out[w] = globals()[w]()
print(json.dumps(out, indent=1, default=str)[:10000])
