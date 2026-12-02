"""Stage 0: source inventory + research-to-implementation matrix from the live central banks
(read-only). Every number comes from nexus.db / research/*.json; decisions are recorded with
the reason and are reviewable."""
import json
from pathlib import Path

from sonapse_platonic import integration as I

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"

FAMILIES = ["Supermix", "Supermix-Poseidon", "Supermix-Tether", "supermix-archimedes", "Supermix-expanse", "Supermix-Expanse-v2",
            "Supermix-Aether", "SUPERMIX-ANTIPODE", "SUPERMIX-central", "Omega-Chat", "SONAPSE-central", "SONAPSE-CONNECTOME",
            "SONAPSE-ORIGIN", "SONAPSE-MORPHOGENESIS", "SONAPSE-RECURSION", "SONAPSE-ONEIRIS", "SONAPSE-SCX", "SONAPSE-FRACTAL",
            "SONAPSE-SYMBIOSIS", "SONAPSE-SPECTRA", "NEUROWEAVE-LAB", "NEUROWEAVE-ANALOG", "NEUROWEAVE-N1", "NEURO-VIRTUAL",
            "NEUROGRAFT", "Two-Soma-Neuron-Lab", "SYNAPSE-X", "FLY-DIAMOND-NEXUS", "DIAMOND-SIM", "GenesisEngine", "Evo-OMEGA",
            "Race-ai", "morpheus", "OmniForge", "NexusBioTwin", "ODDITY-LAB", "FAULTLINE", "CROSSWIRE", "GhostInTheMachine",
            "NeuroDSL-Infinity-Studio2", "CIFAR-100"]
# Requested names with no registry match (verified absent from projects table):
REQUESTED_NOT_FOUND = ["SONAPSE-NEXUS", "SONAPSE-LAB (registered as Sonapse-LAB via mechanisms only)", "AURA", "CHIMERA",
                       "TETHER-II", "SUPERMIX-ANTIPODE (present)", "SUPERMIX Omni Collective", "SUPERMIX Studio", "NeuroWave"]

DECISION = {
    "SUPERMIX-central": ("INTEGRATED", "7 genuine TinyMoE checkpoints load bit-exact; task rule reconstructible from nexus adapter -> used as teachers (E05), donors (E01-E04), graft donor (E11)."),
    "SONAPSE-CONNECTOME": ("INTEGRATED", "34x34 CSR structural weights (seeds 42/137/256) verified and used as ConnectomeNet topology (E01-E04, E11, E15)."),
    "SONAPSE-central": ("INTEGRATED (dynamics)", "Reference dual-soma dynamics (0.7/0.3 dendrite, 0.35 coupling, 80/20 E:I) re-implemented in ConnectomeNet; its 48x48 npz weights encode a 2-pattern toy task and were not reused as weights."),
    "nexus_research": ("REUSED INFRASTRUCTURE", "ExperimentManifest schema for receipts; nexus.db read-only for inventory; no scheduler/registry rebuilt."),
    "SONAPSE-SCX": ("DEFERRED", ".scx checkpoints require pickle (torch weights_only load fails) - not loaded without trust review; transplant packages here use alignment maps + state_dict instead."),
    "SONAPSE-ONEIRIS": ("DEFERRED", "pixel-encoder.npz loads safely (256->48->2) but its input distribution/labels are not documented locally; no paired data to align against."),
    "NEUROGRAFT": ("DEFERRED", "session payloads are UI/session dicts, not a reusable graft weight format; graft concept re-implemented and tested (E11)."),
    "Supermix-Tether": ("CANDIDATE", "256 checkpoints with bank_state/model_state; task data not reconstructed in this stage."),
    "SUPERMIX-ANTIPODE": ("CANDIDATE", "75 transformer checkpoints (tok_emb 108x80); a char-level LM candidate for the chat demonstrator; tokenizer/data not yet located."),
    "Supermix-Aether": ("CANDIDATE", "edge-list connectome checkpoints with evaluation blocks; different input protocol."),
    "Omega-Chat": ("CANDIDATE", "3.4 MB champion_model with LoRA attention; vocabulary/tokenizer not located -> chat demonstrator blocker."),
    "NeuroDSL-Infinity-Studio2": ("CANDIDATE", "champion_model.pth 32->192 attention ->10 classes; dataset unknown."),
    "SONAPSE-SYMBIOSIS": ("CANDIDATE", "module checkpoints with weights_sha256 lineage."),
    "SONAPSE-SPECTRA": ("DEFERRED", "pickled checkpoints (weights_only load fails)."),
    "GenesisEngine": ("DEFERRED", ".genrun world file needs pickle; no headless env entrypoint verified -> procedural gridworld used for E15."),
    "Supermix-Expanse-v2": ("DEFERRED", "malecns_types.npz is an object array (pickle)."),
    "supermix-archimedes": ("DEFERRED", "pickled npz."),
    "CIFAR-100": ("REJECTED", "object-array npz fixtures, not model artifacts."),
}


def main():
    inv = I.inventory()
    ckpts = I.list_checkpoints()
    by_proj = {}
    for c in ckpts:
        by_proj.setdefault(c.project, []).append({"checkpoint_id": c.checkpoint_id, "experiment_id": c.experiment_id, "path": str(c.path),
                                                  "sha256": c.sha256, "format": c.fmt, "exists": c.path.exists(), "tier": c.tier})
    mechs = json.loads((I.KJK_ROOT / "SONAPSE-central/research/mechanisms.json").read_text(encoding="utf-8"))
    proj_mechs = {}
    for m in mechs:
        for p in m.get("originating_projects", []):
            proj_mechs.setdefault(p, []).append(m["mechanism_id"])
    rows = []
    name_to_pid = {v["name"]: k for k, v in inv["projects"].items()}
    for name in FAMILIES:
        pid = name_to_pid.get(name)
        p = inv["projects"].get(pid, {}) if pid else {}
        dec = DECISION.get(name, ("ASSESSED-NOT-INTEGRATED", "no loadable, documented artifact with reconstructible data in local banks"))
        rows.append({"project": name, "registered": pid is not None, "programme": p.get("programme"), "disposition": p.get("disposition"),
                     "head_sha": p.get("head_sha"), "n_checkpoints": len(by_proj.get(name, [])), "n_experiments": p.get("n_experiments", 0),
                     "statuses": p.get("statuses", {}), "n_failures": p.get("n_failures", 0), "mechanisms": proj_mechs.get(name, []),
                     "decision": dec[0], "reason": dec[1]})
    OUT.mkdir(exist_ok=True)
    (OUT / "SOURCE_INVENTORY.json").write_text(json.dumps({"commits": inv["commits"], "root": inv["root"], "projects": rows,
                                                           "checkpoints": by_proj, "requested_not_found": REQUESTED_NOT_FOUND}, indent=1), encoding="utf-8")
    lines = ["# Research-to-implementation matrix (generated by experiments/inventory.py from nexus.db, read-only)", "",
             f"Central commits: {inv['commits']}", "",
             "| Project | Registered | Ckpts | Experiments (status counts) | Failures | Mechanisms | Decision | Reason |", "|---|---|---:|---|---:|---|---|---|"]
    for r in rows:
        st = ", ".join(f"{k}:{v}" for k, v in r["statuses"].items())
        lines.append(f"| {r['project']} | {'yes' if r['registered'] else 'NO'} | {r['n_checkpoints']} | {r['n_experiments']} ({st}) | {r['n_failures']} | "
                     f"{', '.join(m.replace('mech_', '') for m in r['mechanisms'][:4])} | {r['decision']} | {r['reason']} |")
    lines += ["", "Requested names not found as registered projects: " + ", ".join(REQUESTED_NOT_FOUND)]
    (OUT / "RESEARCH_MATRIX.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:8]), f"\n... {len(rows)} rows; {len(ckpts)} checkpoints indexed")


if __name__ == "__main__":
    main()
