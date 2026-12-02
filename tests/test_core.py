"""Unit tests on synthetic fixtures (NOT scientific results)."""
import copy
import time

import numpy as np
import pytest
import torch

from sonapse_platonic import alignment as A
from sonapse_platonic import packets as P
from sonapse_platonic import pruning as PR
from sonapse_platonic import learning as L
from sonapse_platonic.models import MLP, ConnectomeNet, accuracy, active_params
from sonapse_platonic.grafts import PlatonicGraft, GraftedConnectome


def _rot(d, seed=0):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q


def test_procrustes_recovers_known_rotation_scale_shift():
    rng = np.random.default_rng(0)
    ZA = rng.normal(size=(200, 8))
    R = _rot(8)
    ZB = 3.0 * ZA @ R.T + 5.0
    m = A.procrustes(ZA, ZB)
    assert np.allclose(m.transform(ZA), ZB, atol=1e-8)
    assert np.allclose(m.W / m.meta["scale"], R, atol=1e-8)


def test_rectangular_semi_orthogonal():
    rng = np.random.default_rng(1)
    ZA = rng.normal(size=(300, 6))
    Q = np.linalg.qr(rng.normal(size=(10, 6)))[0]          # 10x6 orthonormal columns
    ZB = ZA @ Q.T
    m = A.procrustes(ZA, ZB)
    assert m.W.shape == (10, 6)
    R = m.W / m.meta["scale"]
    assert np.allclose(R.T @ R, np.eye(6), atol=1e-8)
    assert A.relative_alignment_error(m, ZA, ZB) < 1e-6
    m2 = A.procrustes(ZB, ZA)                               # wide -> narrow
    assert m2.W.shape == (6, 10)


def test_rank_deficient_and_nonfinite_and_zero_variance():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(50, 2))
    ZA = np.c_[base, base @ rng.normal(size=(2, 6))]        # rank 2 in 8 dims
    ZB = ZA[:, :5] * 2
    ZA[3, 0] = np.nan
    m = A.procrustes(ZA, ZB)
    assert m.meta["dropped_nonfinite"] == 1 and m.meta["rank"] <= 2
    assert np.isfinite(m.W).all()
    z = A.procrustes(np.ones((10, 4)), rng.normal(size=(10, 3)))
    assert z.meta["scale"] == 0.0 and np.isfinite(z.transform(np.ones((2, 4)))).all()
    with pytest.raises(ValueError):
        A.procrustes(np.full((3, 2), np.nan), np.ones((3, 2)))


@pytest.mark.parametrize("method", ["procrustes", "pca_procrustes", "ridge", "whitened_procrustes", "cca"])
def test_all_methods_fit_linear_relation(method):
    rng = np.random.default_rng(3)
    ZA = rng.normal(size=(400, 8))
    ZB = ZA @ rng.normal(size=(8, 8)) * 0.5 + 1
    kw = {"k": 8} if method in ("pca_procrustes", "cca") else {}
    m = A.fit(method, ZA, ZB, **kw)
    err = A.relative_alignment_error(m, ZA, ZB)
    # orthogonal methods cannot fit a general linear map exactly; others should
    assert err < (1.0 if method in ("procrustes", "pca_procrustes") else 0.1)


def test_compose_and_serialise(tmp_path):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 5))
    m1 = A.procrustes(X, X @ _rot(5, 1).T)
    m2 = A.procrustes(X @ _rot(5, 1).T, X @ _rot(5, 2).T + 1)
    c = m1.compose(m2)
    assert np.allclose(c.transform(X), m2.transform(m1.transform(X)))
    A.save_map(c, tmp_path / "m.json")
    assert np.allclose(A.load_map(tmp_path / "m.json").W, c.W)


def test_gpa_shared_space():
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(200, 6))
    Zs = [Z @ _rot(6, s).T * (s + 1) for s in range(3)]
    to, frm, G = A.generalized_procrustes(Zs)
    y = frm[2].transform(to[0].transform(Zs[0]))
    assert A.relative_alignment_error(to[0].compose(frm[2]), Zs[0], Zs[2]) < 1e-6
    assert np.allclose(y, Zs[2], atol=1e-6)


def test_packets_validate_and_reject():
    m = A.procrustes(np.random.randn(20, 4), np.random.randn(20, 4))
    p = P.make_packet(np.ones((2, 4)), source_model="a", source_version="1", target="b", layer="h",
                      amap=m, task_type="cls")
    assert P.validate_packet(p, expected_target="b", expected_alignment=m.version(), expected_dims=4).shape == (2, 4)
    bad = copy.deepcopy(p); bad.payload[0][0] = 9
    with pytest.raises(P.PacketRejected):
        P.validate_packet(bad, expected_target="b", expected_alignment=m.version(), expected_dims=4)
    with pytest.raises(P.PacketRejected):
        P.validate_packet(p, expected_target="c", expected_alignment=m.version(), expected_dims=4)
    with pytest.raises(P.PacketRejected):
        P.validate_packet(p, expected_target="b", expected_alignment="zzz", expected_dims=4)
    with pytest.raises(P.PacketRejected):
        P.validate_packet(p, expected_target="b", expected_alignment=m.version(), expected_dims=4, now=time.time() + 1e5)


def test_kd_loss_zero_when_equal_and_multi_teacher():
    l = torch.randn(5, 4)
    assert L.kd_loss(l, l).abs() < 1e-6
    y = torch.tensor([0, 1, 2, 3, 0])
    good = torch.nn.functional.one_hot(y, 4).float() * 10
    bad = torch.roll(good, 1, 1)
    p = L.multi_teacher_targets([good, bad], np.array([0.5, 0.5]), y=y, mode="correct_only")
    assert (p.argmax(-1) == y).all()
    w = L.evidence_weights([0.9, 0.6])
    assert w[0] > w[1] and abs(w.sum() - 1) < 1e-9


def test_lora_and_freezing():
    m = MLP(16, 8, 4)
    before = m.l2.weight.clone()
    L.apply_lora(m, ["l2"], r=2)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert "l2.base.weight" not in trainable and "l2.A" in trainable
    X, y = torch.randn(64, 16), torch.randint(0, 4, (64,))
    L.fit(m, X, y, epochs=3)
    assert torch.equal(m.l2.base.weight, before)
    ps = L.freeze_all_but(m, ["out"])
    assert all(p.requires_grad for p in ps) and not m.l1.weight.requires_grad


def test_reversible_pruning_and_restore():
    torch.manual_seed(0)
    m = MLP(16, 16, 4)
    X, y = torch.randn(256, 16), torch.randint(0, 4, (256,))
    L.fit(m, X, y, epochs=20)
    sd = copy.deepcopy(m.state_dict())
    ev = lambda: {"acc": accuracy(m, X, y)}
    d = PR.reversible_commit(m, lambda: m.l2.omask.zero_(), ev, {"acc": 0.01})
    assert not d.accepted
    for k, v in sd.items():
        assert torch.equal(m.state_dict()[k], v)            # exact restore
    d2 = PR.reversible_commit(m, lambda: None, ev, {"acc": 0.01})
    assert d2.accepted


def test_masks_and_active_params_and_compaction():
    m = MLP(16, 16, 4)
    full = active_params(m)
    sc = PR.neuron_scores(m, "l2", "magnitude")
    PR.prune_neurons(m, "l2", sc, 0.5)
    assert int(m.l2.omask.sum()) == 8 and active_params(m) < full
    X = torch.randn(10, 16)
    c = PR.structurally_compact_mlp(m)
    assert torch.allclose(c(X), m(X), atol=1e-5) and c.l2.out_features == 8


def test_lifecycle_transitions_and_hysteresis():
    m = MLP(16, 4, 4)
    lc = PR.Lifecycle(m, ["l2"], min_lifetime=2)
    k = ("l2", 0)
    assert lc.transition(k, PR.State.WEAKENING)
    assert lc.transition(k, PR.State.DORMANT)
    assert m.l2.omask[0] == 0
    assert not lc.transition(k, PR.State.REGROWING)           # too young
    lc.tick(); lc.tick()
    assert lc.transition(k, PR.State.REGROWING) and m.l2.omask[0] == 1
    with pytest.raises(ValueError):
        lc.transition(k, PR.State.PRUNED)                     # REGROWING -> PRUNED illegal
    lc.protect([("l2", 1)])
    assert lc.units[("l2", 1)].state == PR.State.PROTECTED


def test_rigl_regrow_restores_masked_synapses():
    torch.manual_seed(0)
    m = MLP(16, 16, 4)
    X, y = torch.randn(128, 16), torch.randint(0, 4, (128,))
    PR.prune_synapses_magnitude(m, ["l2"], 0.5)
    z0 = int((m.l2.wmask == 0).sum())
    g = PR.rigl_regrow(m, "l2", X, y, 10)
    assert g == 10 and int((m.l2.wmask == 0).sum()) == z0 - 10


def test_connectome_bounded_and_graft_causal():
    adj = (np.random.default_rng(0).random((34, 34)) < 0.3).astype(np.float32)
    c = ConnectomeNet(adjacency=adj, steps=50)
    x = torch.randn(8, 16) * 100
    h = c.encode(x)
    assert torch.isfinite(h).all() and h.abs().max() <= 1.0
    gm = GraftedConnectome(c, PlatonicGraft(10, 34, "hybrid"))
    z = torch.randn(8, 10)
    out = gm(x, z, torch.ones(8))
    assert out.shape == (8, 4)
    assert gm.trainable_params() < sum(p.numel() for p in gm.parameters())
    gm.causal_contribution(x, z, torch.ones(8), torch.zeros(8, dtype=torch.long))
    assert gm.graft.enabled
