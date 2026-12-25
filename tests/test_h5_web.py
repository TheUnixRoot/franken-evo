"""H5 tests: FastAPI console endpoints, empty archive handling, killed_g0, export, and playground."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from franken_evo.config import load_config
from franken_evo.evolution.engine import run_evolution
from franken_evo.virtual_model import load_parent_models
from franken_evo.web.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mini_run(tmp_path: Path):
    cfg = load_config(REPO_ROOT / "configs" / "ci_tiny.yaml")
    from franken_evo.gates.runner import load_evolution_suite

    full_suite = load_evolution_suite("default")
    mini_suite = {
        "suite_name": "ci_web_suite",
        "version": "1.0",
        "g0_ppl_text": full_suite["g0_ppl_text"][:160],
        "g0_gen_prompt": "def add(a, b):",
        "cases": [c for c in full_suite["cases"] if c["category"] == "json"][:2],
    }
    sp = tmp_path / "mini.json"
    sp.write_text(json.dumps(mini_suite), encoding="utf-8")
    cfg.gates.evolution_suite = str(sp)
    parents, tok = load_parent_models(cfg)
    run_dir = tmp_path / "run_web"
    summary = run_evolution(
        parents, tok, cfg, output_dir=run_dir, max_mutants_override=3, runtime_mode="cpu_fp32"
    )
    return run_dir, parents, tok, cfg, summary


def test_web_api_empty_archive_graceful(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_run"
    empty_dir.mkdir()
    app = create_app(empty_dir)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    st = client.get("/api/status").json()
    assert st["empty"] is True
    assert st["total_records"] == 0
    assert client.get("/api/archive").json()["records"] == []
    assert client.get("/api/pareto").json()["points"] == []
    assert client.get("/api/elites").json()["occupied_count"] == 0
    assert client.get("/api/genome/missing").status_code == 404


def test_web_api_full_flow_with_killed_g0(tmp_path: Path) -> None:
    run_dir, parents, tok, cfg, summary = _make_mini_run(tmp_path)

    # Inject a synthetic killed_g0 record with very long mutation_op to verify robustness
    archive_path = run_dir / "archive.jsonl"
    first_rec = json.loads(archive_path.read_text(encoding="utf-8").splitlines()[0])
    killed_rec = {
        "genome_id": "dead_g0_0001",
        "role_tag": "mutant",
        "status": "killed_g0",
        "num_layers": 6,
        "mutation_op": "very_long_operator_name_" + ("x" * 60),
        "parent_ids": [first_rec["genome_id"]],
        "mode": "cpu_fp32",
        "layer_locations": ["cpu_fp32"] * 6,
        "score": 0.0,
        "fim_score": 0.0,
        "json_score": 0.0,
        "formal_score": 0.0,
        "json_formal_score": 0.0,
        "tok_per_sec": 0.0,
        "peak_vram_mib": 0.0,
        "wall_ms": 12.3,
        "g0": {"passed": False, "reason": "ngram_collapse", "ppl": 999.0, "repeated_ngram_ratio": 0.9},
        "g1": None,
        "g2": None,
        "case_outcomes": {},
        "genome": first_rec["genome"],
    }
    with archive_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(killed_rec) + "\n")

    app = create_app(
        run_dir,
        export_root=tmp_path / "web_exports",
        model_loader=lambda: (parents, tok, cfg),
    )
    client = TestClient(app)

    assert client.get("/").status_code == 200
    st = client.get("/api/status")
    assert st.status_code == 200
    assert st.json()["status_counts"]["killed_g0"] >= 1

    arch = client.get("/api/archive").json()
    assert len(arch["records"]) == summary["total_records"] + 1

    pareto = client.get("/api/pareto").json()
    assert pareto["frontier_ids"]

    elites = client.get("/api/elites").json()
    assert elites["occupied_count"] >= 1

    # Detail endpoint works for both evaluated and killed_g0 genomes
    gid = pareto["frontier_ids"][0]
    det = client.get(f"/api/genome/{gid}")
    assert det.status_code == 200
    assert det.json()["genome"]["steps"]
    det_dead = client.get("/api/genome/dead_g0_0001")
    assert det_dead.status_code == 200
    assert det_dead.json()["gate_cases"] == []

    # Export endpoint
    exp = client.post("/api/export", json={"genome_id": gid, "save_dtype": "float32"})
    assert exp.status_code == 200
    assert (Path(exp.json()["export_dir"]) / "model.safetensors").exists()
    assert "tabAutocompleteModel" in exp.json()["continue_dev_config"]

    # Playground endpoint
    pg = client.post(
        "/api/playground",
        json={
            "genome_id": gid,
            "task_type": "fim",
            "prefix": "def f(x):",
            "suffix": "",
            "max_new_tokens": 8,
        },
    )
    assert pg.status_code == 200
    assert "baseline" in pg.json() and "champion" in pg.json()
