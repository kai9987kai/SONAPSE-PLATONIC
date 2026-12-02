"""sonapse-platonic CLI."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPS = {"alignment": "e01_e04_alignment.py", "distil": "e05_e09_distil_prune.py", "structure": "e10_e15_structure.py",
        "inventory": "inventory.py"}


def _run(script, *args):
    env_py = [sys.executable, "-X", "utf8", "-W", "ignore", str(ROOT / "experiments" / script), *args]
    return subprocess.call(env_py, cwd=ROOT / "experiments", env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})


def main(argv=None):
    p = argparse.ArgumentParser("sonapse-platonic")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover", help="build source inventory + research matrix from central banks")
    sub.add_parser("validate", help="verify checksums of every central checkpoint used here")
    r = sub.add_parser("run", help="run an experiment campaign")
    r.add_argument("campaign", choices=[k for k in EXPS if k != "inventory"])
    r.add_argument("tier", nargs="?", default="smoke", choices=["smoke", "pilot"])
    r.add_argument("parts", nargs="?", default=None, help="comma list e.g. e05,e07")
    sub.add_parser("test")
    sub.add_parser("chat")
    g = sub.add_parser("gui", help="launch local GUI on 127.0.0.1")
    g.add_argument("--port", type=int, default=8777)
    sub.add_parser("observatory", help="rebuild observatory/index.html from recorded results")
    sub.add_parser("report", help="regenerate reports/RESULTS_TABLES.md")
    a = p.parse_args(argv)
    if a.cmd == "discover":
        return _run(EXPS["inventory"])
    if a.cmd == "validate":
        from . import integration as I
        from .integration import connectome_topology
        bad = 0
        for ref in I.central_moe_teachers():
            ok = ref.verify(); bad += not ok
            print(("OK  " if ok else "BAD ") + f"{ref.project} {ref.path.name}")
        for s in (42, 137):
            print("OK   SONAPSE-CONNECTOME seed", s, connectome_topology(s)[1].sha256[:16])
        return int(bad > 0)
    if a.cmd == "run":
        return _run(EXPS[a.campaign], a.tier, *([a.parts] if a.parts else []))
    if a.cmd == "test":
        return subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=ROOT)
    if a.cmd == "gui":
        from .gui import main as gm
        return gm(a.port)
    if a.cmd == "chat":
        from .chat import repl
        return repl()
    if a.cmd == "observatory":
        return subprocess.call([sys.executable, str(ROOT / "observatory" / "build.py")], cwd=ROOT, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    if a.cmd == "report":
        return subprocess.call([sys.executable, str(ROOT / "experiments" / "tables.py")], cwd=ROOT, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})


if __name__ == "__main__":
    sys.exit(main())
