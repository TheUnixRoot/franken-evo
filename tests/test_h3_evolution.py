"""H3 integration tests: MAP-Elites, all mutation operators, and resumable evolution engine."""

from __future__ import annotations

import random
from pathlib import Path

from franken_evo.config import load_config
from franken_evo.evolution.engine import read_archive, run_evolution
from franken_evo.evolution.map_elites import MapElitesGrid, compute_pareto_frontier
from franken_evo.evolution.mutations import (
    op_blend_slerp_or_ties,
    op_continuous_refine,
    op_crossover,
    op_insert_loop,
    op_prune_layer,
    op_prune_sublayer,
    op_splice_sibling,
)
from franken_evo.genome import make_base_genome, validate_genome
from franken_evo.virtual_model import load_parent_models

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_mutation_operators_preserve_invariants() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "ci_tiny.yaml")
    rng = random.Random(123)
    layer_counts = [6, 6]
    g0 = make_base_genome(0, 6, protected_head=1, protected_tail=1)
    g1 = make_base_genome(1, 6, protected_head=1, protected_tail=1)

    looped = op_insert_loop(g0, rng, cfg, layer_counts)
    assert looped is not None and looped.num_layers > g0.num_layers
    assert any(s.loop_tag for s in looped.steps)
    # Zero-init birth rule check
    for s in looped.steps:
        if s.loop_tag:
            assert cfg.genome.zero_init_alpha_min <= s.alpha_attn <= cfg.genome.zero_init_alpha_max
            assert cfg.genome.zero_init_alpha_min <= s.alpha_mlp <= cfg.genome.zero_init_alpha_max
    assert validate_genome(looped, layer_counts, min_layers=3, max_layers=10) == []

    pruned = op_prune_layer(g0, rng, cfg, layer_counts)
    assert pruned is not None and pruned.num_layers == g0.num_layers - 1
    assert validate_genome(pruned, layer_counts, min_layers=3, max_layers=10) == []

    sub = op_prune_sublayer(g0, rng, cfg, layer_counts)
    assert sub is not None
    assert any(s.alpha_attn == 0.0 or s.alpha_mlp == 0.0 for s in sub.steps)
    assert validate_genome(sub, layer_counts, min_layers=3, max_layers=10) == []

    spliced = op_splice_sibling(g0, rng, cfg, layer_counts)
    assert spliced is not None and any(s.src_a[0] == 1 for s in spliced.steps)

    blended = op_blend_slerp_or_ties(g0, rng, cfg, layer_counts)
    assert blended is not None and any(s.op in ("slerp", "linear", "ties") for s in blended.steps)

    crossed = op_crossover(g0, g1, rng, cfg)
    assert crossed is not None and len(crossed.parent_ids) == 2

    refined = op_continuous_refine(blended, rng, cfg)
    assert refined.genome_id != blended.genome_id
    assert validate_genome(refined, layer_counts, min_layers=3, max_layers=10) == []


def test_map_elites_and_pareto_frontier() -> None:
    g = make_base_genome(0, 6, protected_head=1, protected_tail=1).canonical_dict()
    grid = MapElitesGrid(base_num_layers=6, pruned_fast_delta=-1, standard_delta=1)
    r_fast = {
        "genome_id": "a",
        "status": "evaluated",
        "num_layers": 4,
        "fim_score": 0.6,
        "json_formal_score": 0.3,
        "score": 0.45,
        "tok_per_sec": 30.0,
        "genome": g,
    }
    r_deep = {
        "genome_id": "b",
        "status": "evaluated",
        "num_layers": 8,
        "fim_score": 0.5,
        "json_formal_score": 0.8,
        "score": 0.65,
        "tok_per_sec": 15.0,
        "genome": g,
    }
    r_dom = {
        "genome_id": "c",
        "status": "evaluated",
        "num_layers": 6,
        "fim_score": 0.4,
        "json_formal_score": 0.4,
        "score": 0.40,
        "tok_per_sec": 20.0,
        "genome": g,
    }
    assert grid.try_insert(r_fast) == (True, "pruned_fast:fim_specialist")
    assert grid.try_insert(r_deep) == (True, "recurrent_deep:json_formal_specialist")
    assert grid.try_insert(r_dom) == (True, "standard:balanced")
    front = compute_pareto_frontier([r_fast, r_deep, r_dom])
    ids = {x["genome_id"] for x in front}
    assert ids == {"a", "b"}


def test_evolution_engine_and_resume_consistency(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "ci_tiny.yaml")
    # Limit to a small slice of suite cases via temporary JSON so test completes quickly (<15s)
    import json

    from franken_evo.gates.runner import load_evolution_suite

    full_suite = load_evolution_suite("default")
    mini_cases = (
        [c for c in full_suite["cases"] if c["category"] == "fim"][:2]
        + [c for c in full_suite["cases"] if c["category"] == "json"][:2]
        + [c for c in full_suite["cases"] if c["category"] == "formal_parametric"][:2]
    )
    mini_suite = {
        "suite_name": "ci_mini_suite",
        "version": "1.0",
        "g0_ppl_text": full_suite["g0_ppl_text"][:200],
        "g0_gen_prompt": "def f(x):",
        "cases": mini_cases,
    }
    mini_path = tmp_path / "mini_suite.json"
    mini_path.write_text(json.dumps(mini_suite), encoding="utf-8")
    cfg.gates.evolution_suite = str(mini_path)

    parents, tok = load_parent_models(cfg)
    run_dir = tmp_path / "evo_run"

    # Run first 5 mutants
    s1 = run_evolution(
        parents,
        tok,
        cfg,
        output_dir=run_dir,
        resume=False,
        max_mutants_override=5,
        runtime_mode="cpu_fp32",
    )
    assert s1["mutants_done"] == 5
    archive_1 = read_archive(run_dir / "archive.jsonl")
    assert len(archive_1) == 7  # 2 baselines + 5 mutants
    first_ids = [r["genome_id"] for r in archive_1]

    # Resume up to 12 mutants
    s2 = run_evolution(
        parents,
        tok,
        cfg,
        output_dir=run_dir,
        resume=True,
        max_mutants_override=12,
        runtime_mode="cpu_fp32",
    )
    assert s2["mutants_done"] == 12
    archive_2 = read_archive(run_dir / "archive.jsonl")
    assert len(archive_2) == 14  # 2 baselines + 12 mutants (no duplicates!)
    assert [r["genome_id"] for r in archive_2[:7]] == first_ids
    assert len({r["genome_id"] for r in archive_2}) == 14
    assert s2["map_elites"]["occupied_count"] >= 1
    assert s2["pareto_count"] >= 1
