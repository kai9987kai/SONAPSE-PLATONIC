"""Build a self-contained local research observatory (observatory/index.html) from RECORDED
results and REAL runtime state: connectome topology from the SONAPSE-CONNECTOME artifact,
live recurrent states of a trained ConnectomeNet, transfer matrices, lineage. No simulated metrics."""
import html
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
from sonapse_platonic import integration as I  # noqa
from sonapse_platonic.models import ConnectomeNet  # noqa
from sonapse_platonic import learning as L  # noqa

R = ROOT / "reports" / "results"
res = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in R.glob("*.json")}
A, ref = I.connectome_topology(42)

# real runtime: train a connectome briefly on rule 42 and record its states on 1 input
torch.manual_seed(0)
X = torch.randn(1500, 16, generator=torch.Generator().manual_seed(1)); y = I.labels_for(42, X)
cn = L.fit(ConnectomeNet(16, 4, adjacency=A, seed=0), X, y, epochs=25, lr=3e-3)
with torch.no_grad():
    cn.encode(X[:1], record=True)
states = cn.last_states[0].numpy()                       # (steps, n)
W = cn.effective_W().detach().numpy()

n = A.shape[0]
ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
xy = np.c_[np.cos(ang), np.sin(ang)] * 190 + 220
edges = []
for i, j in zip(*np.nonzero(W)):
    w = W[i, j]
    edges.append(f'<line x1="{xy[j,0]:.1f}" y1="{xy[j,1]:.1f}" x2="{xy[i,0]:.1f}" y2="{xy[i,1]:.1f}" class="{"e" if w>0 else "i"}" stroke-width="{0.3+3*abs(w)/abs(W).max():.2f}"/>')
nodes = "".join(f'<circle cx="{xy[k,0]:.1f}" cy="{xy[k,1]:.1f}" r="7" data-k="{k}"><title>neuron {k}</title></circle>' for k in range(n))

def tbl(rows, head):
    return "<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows) + "</table>"

sections = []
al = res.get("E01_E04_alignment")
if al:
    s = al["summary"]
    names = sorted({k.split("->")[0] for k in s["cross_arch"]})
    grid = [[d] + [f"{s['cross_arch'].get(f'{d}->{r}', {}).get('procrustes', float('nan')):.2f}" if d != r else "—" for r in names] for d in names]
    sections.append(("Cross-architecture functional transfer (Procrustes, recorded)", tbl(grid, ["donor \\ recipient"] + names)
                     + tbl([[k, f"{v['mean']:.3f}"] for k, v in s["methods"].items()], ["method", "mean acc"])))
for key, title in [("E05_distillation", "Teacher → student distillation"), ("E07_E09_pruning", "Pruning"), ("E08_platonic_pruning", "Platonic pruning"),
                   ("E11_grafts", "Grafts"), ("E12_continual", "Continual learning"), ("E15_world_agent", "World agent"), ("E10_growth", "Neurogenesis")]:
    d = res.get(key)
    if not d:
        continue
    s = d["summary"]
    flat = []
    def walk(pfx, o):
        if isinstance(o, dict) and "mean" in o and isinstance(o["mean"], (int, float)):
            flat.append([pfx, f"{o['mean']:.3f}", f"[{o.get('lo', float('nan')):.3f}, {o.get('hi', float('nan')):.3f}]"])
        elif isinstance(o, dict):
            for k, v in o.items():
                if k not in ("tests", "tests_forgetting", "vs_native_B", "cost"):
                    walk(f"{pfx}/{k}" if pfx else k, v)
    walk("", s)
    sections.append((title + f" — seeds {d['seeds']}", tbl(flat, ["metric", "mean", "95% CI"])))
lineage = (ROOT / "evidence_export" / "lineage.jsonl")
lin = [json.loads(l) for l in lineage.read_text(encoding="utf-8").splitlines()] if lineage.exists() else []
sections.append(("Evidence lineage (append-only)", tbl([[l["experiment_id"], l["receipt_sha256"][:16], len(l["artifacts"])] for l in lin[-30:]], ["experiment", "receipt sha256", "#artifacts"])))

body = "".join(f"<section><h2>{html.escape(t)}</h2>{h}</section>" for t, h in sections)
page = f"""<!doctype html><html><head><meta charset="utf-8"><title>SONAPSE-PLATONIC Observatory</title>
<style>
:root{{--bg:#0f1115;--fg:#e6e6e6;--mut:#9aa3ad;--ac:#5fb3ff;--in:#ff7a6b;--card:#171a21}}
@media (prefers-color-scheme:light){{:root{{--bg:#fafafa;--fg:#1b1d22;--mut:#5b6470;--ac:#1565c0;--in:#c62828;--card:#fff}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,Segoe UI,sans-serif;max-width:1100px;margin:auto;padding:24px}}
section{{background:var(--card);border-radius:10px;padding:14px 18px;margin:14px 0;overflow:auto}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums;margin:6px 0}} td,th{{padding:3px 10px;border-bottom:1px solid #8883;text-align:left}}
.e{{stroke:var(--ac);opacity:.5}} .i{{stroke:var(--in);opacity:.6}} circle{{stroke:var(--fg);stroke-width:1}}
small{{color:var(--mut)}} input{{width:300px}}
</style></head><body>
<h1>SONAPSE-PLATONIC observatory</h1>
<small>Static snapshot built from recorded results (reports/results) and real runtime state. Rebuild: <code>python -m sonapse_platonic.cli observatory</code>.</small>
<section><h2>Connectome (SONAPSE-CONNECTOME seed42 artifact sha {ref.sha256[:12]}, trained 25 epochs on rule 42)</h2>
<small>Blue = excitatory, red = inhibitory effective weights. Node fill = recorded soma state at recurrent step <span id="st">0</span>. Circular layout, not anatomical.</small><br>
<input type="range" min="0" max="{states.shape[0]-1}" value="0" id="sl">
<svg viewBox="0 0 440 440" width="440" height="440">{''.join(edges)}{nodes}</svg></section>
{body}
<script>
const S={json.dumps(np.round(states,4).tolist())};
const C=document.querySelectorAll('circle');
function draw(t){{document.getElementById('st').textContent=t;C.forEach(c=>{{const v=S[t][+c.dataset.k];c.style.fill=v>=0?`rgba(95,179,255,${{Math.abs(v)}})`:`rgba(255,122,107,${{Math.abs(v)}})`;c.querySelector('title').textContent=`neuron ${{c.dataset.k}} state ${{v}}`}})}}
document.getElementById('sl').oninput=e=>draw(+e.target.value);draw(0);
</script></body></html>"""
(ROOT / "observatory" / "index.html").write_text(page, encoding="utf-8")
print("wrote observatory/index.html", len(page), "bytes")
