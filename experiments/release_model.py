"""Train and export the release student: MLP16 distilled (E05 'kd_best_teacher' arm, seed 11).
Writes release/ : model.safetensors, model_card.json (metrics, lineage, sha256)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from common import split, central_val, make, genuine_teachers, DATASET_ID
from sonapse_platonic import learning as L
from sonapse_platonic.models import MLP, accuracy, n_params

SEED, N_LAB, T = 11, 150, 2.0
OUT = Path(__file__).resolve().parents[1] / "release"
OUT.mkdir(exist_ok=True)
Xtr, ytr = split("train", 42); Xva, yva = split("val", 42); Xte, yte = split("test", 42); Xcv, ycv = central_val(42)
rng = np.random.default_rng(SEED)
lab = torch.tensor(rng.choice(3000, N_LAB, replace=False))
teachers = [m for _, m in genuine_teachers(42)] + [make("mlp", SEED + 7, hidden=128), make("gru", SEED + 7), make("transformer", SEED + 7)]
vacc = [accuracy(t, Xva, yva) for t in teachers]
best = int(np.argmax(vacc))
with torch.no_grad():
    p = F.softmax(teachers[best](Xtr) / T, -1)
torch.manual_seed(SEED)
m = MLP(16, 16, 4)
opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
for ep in range(80):
    perm = torch.randperm(3000)
    for i in range(0, 3000, 128):
        bi = perm[i:i + 128]; lb = torch.tensor(rng.choice(N_LAB, 32))
        loss = F.cross_entropy(m(Xtr[lab][lb]), ytr[lab][lb]) + L.kd_from_probs(m(Xtr[bi]), p[bi], T)
        opt.zero_grad(); loss.backward(); opt.step()
m.eval()
sd = {k: v.contiguous() for k, v in m.state_dict().items()}
path = OUT / "sonapse_platonic_student_mlp16_r42.safetensors"
save_file(sd, str(path), metadata={"arch": "sonapse_platonic.models.MLP(16,16,4)", "task": "nexus central rule seed 42"})
sha = hashlib.sha256(path.read_bytes()).hexdigest()
card = {"name": path.name, "sha256": sha, "architecture": "MLP 16->16->16->4 (MaskedLinear; masks all ones)", "params": n_params(m),
        "task": "4-class linear rule from nexus_research SupermixMoEAdapter seed 42 (synthetic)", "dataset": DATASET_ID,
        "training": {"labels": N_LAB, "transfer_set": 3000, "T": T, "epochs": 80, "seed": SEED,
                     "teacher": ["central_smoke", "central_pilot", "central_extended", "mlp128", "gru", "transformer"][best] if best < 6 else best,
                     "teacher_val_accs": vacc},
        "metrics": {"pool_test_acc": accuracy(m, Xte, yte), "frozen_central_val_acc": accuracy(m, Xcv, ycv),
                    "genuine_central_moe_test_acc": [accuracy(t, Xte, yte) for t in teachers[:3]]},
        "lineage": [r.experiment_id for r, _ in genuine_teachers(42)],
        "load": "from safetensors.torch import load_file; from sonapse_platonic.models import MLP; m=MLP(16,16,4); m.load_state_dict(load_file(path))",
        "limitations": "Research artifact on a synthetic task; exploratory single-seed release of the E05 arm (5-seed result: 0.970 [0.967,0.972])."}
(OUT / "model_card.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
print(json.dumps(card["metrics"]), sha)
