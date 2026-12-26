"""H10 tests: G1-lite stratified pre-filter, exact case reuse, 4 niche-safe rules, Gen-0 seeds, --resume, and web UI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from franken_evo.config import G1LiteConfig, load_config
from franken_evo.evolution.engine import read_archive, run_evolution
from franken_evo.evolution.mutations import build_gen0_seeds
from franken_evo.gates.g0_sanity import G0Result
from franken_evo.gates.g1_fim_json import CaseVerdict, G1Result
from franken_evo.gates.g2_formal import G2Result
from franken_evo.gates.runner import (
    check_g1_lite_survival,
    evaluate_genome_cascaded,
    load_evolution_suite,
    select_g1_lite_cases,
)
from franken_evo.genome import make_base_genome, validate_genome
from franken_evo.virtual_model import load_parent_models
from franken_evo.web.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_select_g1_lite_cases_stratified_and_deterministic() -> None:
    suite = load_evolution_suite("default")
    lite_g1, lite_g2 = select_g1_lite_cases(suite["cases"], fim_count=6, json_count=6, formal_count=4)
    assert len(lite_g1) == 12
    assert len(lite_g2) == 4
    fim = [c for c in lite_g1 if c["category"] == "fim"]
    js = [c for c in lite_g1 if c["category"] == "json"]
    assert len(fim) == 6 and len(js) == 6
    # All 4 FIM languages represented
    assert {c["language"] for c in fim} == {"bash", "python", "sql", "typescript"}
    # All 4 formal domains represented
    assert {c["category"] for c in lite_g2} == {
        "formal_python",
        "formal_sqlite",
        "formal_regex",
        "formal_parametric",
    }
    # Strictly deterministic
    assert select_g1_lite_cases(suite["cases"], 6, 6, 4) == (lite_g1, lite_g2)


def test_check_g1_lite_survival_all_4_niche_safe_rules() -> None:
    cfg = G1LiteConfig()

    # Rule 1: FIM+JSON synergy (2+2=4/16 < 37.5%, still survives!)
    ok, why = check_g1_lite_survival(2, 6, 2, 6, 0, 4, num_layers=24, base_layers=24, lite_cfg=cfg)
    assert ok is True and "synergy" in why

    # Rule 2a: FIM specialist (3/6 = 50% < 37.5% total, still survives!)
    ok, why = check_g1_lite_survival(3, 6, 0, 6, 0, 4, num_layers=24, base_layers=24, lite_cfg=cfg)
    assert ok is True and "fim_specialist" in why

    # Rule 2b: JSON specialist (3/6 = 50% < 37.5% total, still survives!)
    ok, why = check_g1_lite_survival(0, 6, 3, 6, 0, 4, num_layers=24, base_layers=24, lite_cfg=cfg)
    assert ok is True and "json_specialist" in why

    # Rule 3: Decent total score (6/16 = 37.5% via 1+1+4)
    ok, why = check_g1_lite_survival(1, 6, 1, 6, 4, 4, num_layers=24, base_layers=24, lite_cfg=cfg)
    assert ok is True and "total_ok" in why

    # Rule 4: pruned_fast escape hatch (L=20 < 24-2, 4/16 = 25% without synergy/specialist)
    ok_fast, why_fast = check_g1_lite_survival(1, 6, 0, 6, 3, 4, num_layers=20, base_layers=24, lite_cfg=cfg)
    assert ok_fast is True and "pruned_fast_escape" in why_fast
    # Same score at standard depth MUST be killed
    ok_std, why_std = check_g1_lite_survival(1, 6, 0, 6, 3, 4, num_layers=24, base_layers=24, lite_cfg=cfg)
    assert ok_std is False and "below_thresholds" in why_std

    # Below even pruned_fast floor (3/16 = 18.75%) -> killed
    ok_dead, _ = check_g1_lite_survival(1, 6, 0, 6, 2, 4, num_layers=20, base_layers=24, lite_cfg=cfg)
    assert ok_dead is False


def test_g1_lite_exact_case_reuse_and_early_stop() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "ci_tiny.yaml")
    cfg.evaluation.g1_lite.enabled = True
    cfg.evaluation.g1_lite.fim_cases = 6
    cfg.evaluation.g1_lite.json_cases = 6
    cfg.evaluation.g1_lite.formal_cases = 4
    suite = load_evolution_suite("default")
    parents, tok = load_parent_models(cfg)
    g = make_base_genome(0, 6, protected_head=1, protected_tail=1)

    seen_ids: list[str] = []

    def make_fake_g1(passing_ids: set[str]):
        def _fake_g1(_vm, _tok, cases, **_kw):
            verdicts = []
            fp = ft = jp = jt = 0
            for c in cases:
                seen_ids.append(c["id"])
                ok = c["id"] in passing_ids
                if c["category"] == "fim":
                    ft += 1
                    fp += int(ok)
                else:
                    jt += 1
                    jp += int(ok)
                verdicts.append(CaseVerdict(c["id"], c["category"], ok, "ok" if ok else "fail", "x", 10.0, 4))
            return G1Result(fp, ft, jp, jt, verdicts, total_decode_ms=100.0, total_tokens=len(cases) * 4)
        return _fake_g1

    def make_fake_g2(passing_ids: set[str]):
        def _fake_g2(_vm, _tok, cases, **_kw):
            verdicts = []
            p = 0
            by_cat: dict[str, dict[str, int]] = {}
            for c in cases:
                seen_ids.append(c["id"])
                ok = c["id"] in passing_ids
                p += int(ok)
                d = by_cat.setdefault(c["category"], {"passed": 0, "total": 0})
                d["total"] += 1
                d["passed"] += int(ok)
                verdicts.append(CaseVerdict(c["id"], c["category"], ok, "ok" if ok else "fail", "x", 10.0, 4))
            return G2Result(p, len(cases), by_cat, verdicts, total_decode_ms=100.0, total_tokens=len(cases) * 4)
        return _fake_g2

    fake_g0 = G0Result(True, "ok", 5.0, 1.0, 0.0, False, "ok", 20.0, 0.0, 10.0)
    lite_g1, lite_g2 = select_g1_lite_cases(suite["cases"], 6, 6, 4)
    # Pass 2 FIM + 2 JSON in lite -> survives via synergy + 10 extra cases later
    passing = {c["id"] for c in lite_g1[:2]} | {c["id"] for c in lite_g1[6:8]} | {suite["cases"][-1]["id"]}

    with (
        patch("franken_evo.gates.runner.evaluate_g0", return_value=fake_g0),
        patch("franken_evo.gates.runner.evaluate_g1", side_effect=make_fake_g1(passing)),
        patch("franken_evo.gates.runner.evaluate_g2", side_effect=make_fake_g2(passing)),
    ):
        rec_lite = evaluate_genome_cascaded(parents, tok, g, cfg, suite=suite, runtime_mode="cpu_fp32", role_tag="mutant")

    assert rec_lite["status"] == "evaluated"
    assert rec_lite["g1_lite"]["passed"] is True
    # ZERO duplicate evaluations across all 84 cases!
    assert len(seen_ids) == 84
    assert len(set(seen_ids)) == 84

    # Compare against direct full bypass evaluation -> exact parity!
    with (
        patch("franken_evo.gates.runner.evaluate_g0", return_value=fake_g0),
        patch("franken_evo.gates.runner.evaluate_g1", side_effect=make_fake_g1(passing)),
        patch("franken_evo.gates.runner.evaluate_g2", side_effect=make_fake_g2(passing)),
    ):
        rec_full = evaluate_genome_cascaded(
            parents, tok, g, cfg, suite=suite, runtime_mode="cpu_fp32", role_tag="mutant", bypass_g1_lite=True
        )
    assert rec_lite["score"] == rec_full["score"]
    assert rec_lite["passed_cases"] == rec_full["passed_cases"]
    assert rec_lite["case_outcomes"] == rec_full["case_outcomes"]

    # Now verify early stop when passing set is empty -> only 16 cases evaluated!
    seen_ids.clear()
    with (
        patch("franken_evo.gates.runner.evaluate_g0", return_value=fake_g0),
        patch("franken_evo.gates.runner.evaluate_g1", side_effect=make_fake_g1(set())),
        patch("franken_evo.gates.runner.evaluate_g2", side_effect=make_fake_g2(set())),
    ):
        rec_kill = evaluate_genome_cascaded(parents, tok, g, cfg, suite=suite, runtime_mode="cpu_fp32", role_tag="mutant")
    assert rec_kill["status"] == "killed_g1_lite"
    assert len(seen_ids) == 16
    assert rec_kill["g1_lite"]["hits"] == 0
    assert rec_kill["g1_lite"]["total"] == 16


def test_build_gen0_seeds_n24_and_n4() -> None:
    seeds_24 = build_gen0_seeds(
        base_num_layers=24,
        instruct_idx=0,
        coder_idx=1,
        instruct_genome_id="inst",
        coder_genome_id="cod",
        protected_head=2,
        protected_tail=1,
        min_layers=16,
    )
    assert len(seeds_24) == 6
    ops_24 = [s.mutation_op for s in seeds_24]
    assert ops_24 == [
        "seed_slerp_50",
        "seed_ties_50",
        "seed_coder_low_instruct_high",
        "seed_instruct_low_coder_high",
        "seed_coder_slerp_upper",
        "seed_pruned_fast_coder",
    ]
    for s in seeds_24:
        assert validate_genome(s, [24, 24], min_layers=16, max_layers=34) == []
    # Pruned fast coder should be < 22 layers (24 - 4 = 20)
    assert seeds_24[-1].num_layers == 20

    # N=4 omits seed_pruned_fast_coder automatically
    seeds_4 = build_gen0_seeds(
        base_num_layers=4,
        instruct_idx=0,
        coder_idx=1,
        instruct_genome_id="inst",
        coder_genome_id="cod",
        protected_head=1,
        protected_tail=1,
        min_layers=2,
    )
    assert len(seeds_4) == 5
    assert all(s.mutation_op != "seed_pruned_fast_coder" for s in seeds_4)
    for s in seeds_4:
        assert validate_genome(s, [4, 4], min_layers=2, max_layers=10) == []


def test_engine_seeds_resume_and_web_killed_g1_lite(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "ci_tiny.yaml")
    suite = load_evolution_suite("default")
    mini_cases = (
        [c for c in suite["cases"] if c["category"] == "fim"][:2]
        + [c for c in suite["cases"] if c["category"] == "json"][:2]
        + [c for c in suite["cases"] if c["category"] == "formal_parametric"][:2]
    )
    sp = tmp_path / "mini.json"
    sp.write_text(
        json.dumps(
            {
                "suite_name": "mini_h10",
                "version": "1.0",
                "g0_ppl_text": suite["g0_ppl_text"][:160],
                "g0_gen_prompt": "def f(x):",
                "cases": mini_cases,
            }
        ),
        encoding="utf-8",
    )
    cfg.gates.evolution_suite = str(sp)
    parents, tok = load_parent_models(cfg)
    run_dir = tmp_path / "run_h10"

    # Run 3 seeds first (out of 5 in N=6)
    s1 = run_evolution(parents, tok, cfg, output_dir=run_dir, resume=False, max_mutants_override=3, runtime_mode="cpu_fp32")
    arch1 = read_archive(run_dir / "archive.jsonl")
    assert len(arch1) == 5  # 2 bases + 3 seeds
    assert sum(1 for r in arch1 if r.get("role") == "seed") == 3
    seed_ids_first = [r["genome_id"] for r in arch1 if r.get("role") == "seed"]

    # Resume up to 7 (remaining 2 seeds + 2 mutants) -> no seed re-evaluated!
    s2 = run_evolution(parents, tok, cfg, output_dir=run_dir, resume=True, max_mutants_override=7, runtime_mode="cpu_fp32")
    arch2 = read_archive(run_dir / "archive.jsonl")
    assert len(arch2) == 9  # 2 bases + 5 seeds + 2 mutants
    assert s2["mutants_done"] == 7
    assert sum(1 for r in arch2 if r.get("role") == "seed") == 5
    assert [r["genome_id"] for r in arch2 if r.get("role") == "seed"][:3] == seed_ids_first
    assert len({r["genome_id"] for r in arch2}) == len(arch2)
    assert s1["mutants_done"] == 3

    # Verify web console reports killed_g1_lite counter & serves HTML/CSS badges cleanly
    app = create_app(run_dir)
    client = TestClient(app)
    html = client.get("/").text
    assert "kpiKilledLite" in html
    assert "Killed G1-Lite" in html
    st = client.get("/api/status").json()
    assert "killed_g1_lite" in st["status_counts"]
    assert st["status_counts"]["killed_g1_lite"] >= 1
    lite_rec = next(r for r in arch2 if r["status"] == "killed_g1_lite")
    det = client.get(f"/api/genome/{lite_rec['genome_id']}").json()
    assert det["g1_lite"] is not None
    assert det["summary"]["status"] == "killed_g1_lite"
