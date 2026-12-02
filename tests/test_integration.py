"""Integration tests against GENUINE central artifacts (skipped if the banks are absent)."""
import pytest
import torch

from sonapse_platonic import integration as I

pytestmark = pytest.mark.skipif(not I.DB.exists(), reason="central nexus.db not available")


def test_central_moe_checksums_and_exact_split():
    refs = I.central_moe_teachers()
    assert len(refs) >= 3
    for r in refs:
        m = I.load_central_moe(r)                    # verifies sha256
        X, y, _ = I.central_task(r.seed)
        assert torch.allclose(m.forward_reference(X), m(X), atol=1e-5)
        acc = (m(X[220:]).argmax(-1) == y[220:]).float().mean()
        assert acc > 0.6                              # genuine trained teacher, well above chance


def test_connectome_topology_artifact():
    A, ref = I.connectome_topology(42)
    assert A.shape == (34, 34) and (A != 0).sum() == 314 and ref.verify()


def test_end_to_end_platonic_transfer_real_donor():
    """Genuine central MoE donor -> Procrustes -> locally trained MLP recipient head > controls."""
    from sonapse_platonic import alignment as A
    from sonapse_platonic.models import MLP, head_accuracy
    from sonapse_platonic.learning import fit
    ref = [r for r in I.central_moe_teachers() if r.seed == 42][-1]
    donor = I.load_central_moe(ref)
    X = torch.randn(2000, 16, generator=torch.Generator().manual_seed(5))
    y = I.labels_for(42, X)
    rec = fit(MLP(16, 32, 4), X[:1000], y[:1000], epochs=30, lr=3e-3)
    with torch.no_grad():
        Hd, Hr = donor.encode(X).numpy(), rec.encode(X).numpy()
    m = A.ridge(Hd[:1000], Hr[:1000])
    acc = head_accuracy(rec, torch.tensor(m.transform(Hd[1000:]), dtype=torch.float32), y[1000:])
    rnd = head_accuracy(rec, torch.tensor(A.random_orthogonal_like(m).transform(Hd[1000:]), dtype=torch.float32), y[1000:])
    assert acc > 0.75 and acc - rnd > 0.3


def test_chat_routes():
    from sonapse_platonic.chat import ChatAgent, safe_eval
    assert safe_eval("2*(3+4)") == 14
    with pytest.raises(ValueError):
        safe_eval("__import__('os')")
    a = ChatAgent()
    assert a.respond("what is 12*12?")[1] == "math"
    ans, route, conf = a.respond(" ".join(["0.5"] * 16))
    assert route == "collective" and 0 <= conf <= 1
    assert a.respond("what did I say earlier?")[1] == "memory"
    assert a.respond("dual soma dendrite mechanism evidence")[1] in ("evidence", "fallback")
