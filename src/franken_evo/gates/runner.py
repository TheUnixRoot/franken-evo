"""Cascaded gate evaluator (G0 -> G1-lite -> G1/G2) with exact case reuse, telemetry, and OOM guards."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from franken_evo.config import FrankenConfig, G1LiteConfig
from franken_evo.gates.g0_sanity import evaluate_g0
from franken_evo.gates.g1_fim_json import G1Result, evaluate_g1
from franken_evo.gates.g2_formal import G2Result, evaluate_g2
from franken_evo.genome import Genome
from franken_evo.hardware import (
    get_cuda_memory_stats_mib,
    maybe_release_vram,
    reset_cuda_peak_stats,
)
from franken_evo.virtual_model import ParentModelStore, VirtualFrankenModel

_EVOLUTION_SUITE_PATH = Path(__file__).resolve().parent / "datasets" / "evolution_suite.json"


def load_evolution_suite(suite_ref: str = "default") -> dict[str, Any]:
    path = _EVOLUTION_SUITE_PATH if suite_ref == "default" else Path(suite_ref)
    return json.loads(path.read_text(encoding="utf-8"))


def _round_robin_by_key(items: list[dict[str, Any]], key: str, limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or not items:
        return []
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        buckets.setdefault(str(item.get(key, "default")), []).append(item)
    keys = sorted(buckets.keys())
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added_any = False
        for k in keys:
            bucket = buckets[k]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def _evenly_spaced(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or not items:
        return []
    if len(items) <= limit:
        return list(items)
    if limit == 1:
        return [items[0]]
    step = (len(items) - 1) / float(limit - 1)
    indices: list[int] = []
    seen: set[int] = set()
    for i in range(limit):
        pos = round(i * step)
        while pos in seen and pos + 1 < len(items):
            pos += 1
        seen.add(pos)
        indices.append(pos)
    return [items[i] for i in sorted(indices)]


def select_g1_lite_cases(
    cases: list[dict[str, Any]],
    fim_count: int = 6,
    json_count: int = 6,
    formal_count: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically select a stratified G1-lite subset across languages, JSON schemas, and formal domains."""
    fim_all = [c for c in cases if c.get("gate") == "g1" and c.get("category") == "fim"]
    json_all = [c for c in cases if c.get("gate") == "g1" and c.get("category") == "json"]
    formal_all = [c for c in cases if c.get("gate") == "g2"]

    # Round-robin across FIM languages (bash/python/sql/typescript) and formal categories.
    lite_fim = _round_robin_by_key(fim_all, "language", min(fim_count, len(fim_all)))
    lite_json = _evenly_spaced(json_all, min(json_count, len(json_all)))
    lite_formal = _round_robin_by_key(formal_all, "category", min(formal_count, len(formal_all)))
    return lite_fim + lite_json, lite_formal


def check_g1_lite_survival(
    fim_hits: int,
    fim_total: int,
    json_hits: int,
    json_total: int,
    formal_hits: int,
    formal_total: int,
    num_layers: int,
    base_layers: int,
    lite_cfg: G1LiteConfig,
    pruned_fast_delta: int = -2,
) -> tuple[bool, str]:
    """Apply the 4 niche-safe survival rules for G1-lite pre-filtering."""
    total_cases = fim_total + json_total + formal_total
    if total_cases == 0:
        return True, "empty_lite_bypass"

    total_hits = fim_hits + json_hits + formal_hits
    lite_rate = total_hits / float(total_cases)
    fim_rate = (fim_hits / float(fim_total)) if fim_total > 0 else 0.0
    json_rate = (json_hits / float(json_total)) if json_total > 0 else 0.0

    # 1) Direct FIM+JSON synergy between orthogonal parents
    if (
        fim_total > 0
        and json_total > 0
        and fim_hits >= lite_cfg.synergy_min_fim_hits
        and json_hits >= lite_cfg.synergy_min_json_hits
    ):
        return True, f"synergy (FIM={fim_hits}/{fim_total}, JSON={json_hits}/{json_total})"

    # 2) Strong single-skill specialist
    if fim_total > 0 and fim_rate >= lite_cfg.specialist_min_rate:
        return True, f"fim_specialist ({fim_hits}/{fim_total}={fim_rate:.2f})"
    if json_total > 0 and json_rate >= lite_cfg.specialist_min_rate:
        return True, f"json_specialist ({json_hits}/{json_total}={json_rate:.2f})"

    # 3) Decent global score
    if lite_rate >= lite_cfg.min_total_rate:
        return True, f"total_ok ({total_hits}/{total_cases}={lite_rate:.3f})"

    # 4) Escape hatch for pruned_fast niche
    if num_layers < base_layers + pruned_fast_delta and lite_rate >= lite_cfg.pruned_fast_min_rate:
        return True, f"pruned_fast_escape (L={num_layers}, {total_hits}/{total_cases}={lite_rate:.3f})"

    return False, (
        f"below_thresholds (total={total_hits}/{total_cases}={lite_rate:.3f}, "
        f"FIM={fim_hits}/{fim_total}, JSON={json_hits}/{json_total}, F={formal_hits}/{formal_total})"
    )


def _merge_g1_results(
    lite: G1Result,
    rest: G1Result,
    order_map: dict[str, int],
) -> G1Result:
    cases = sorted(lite.cases + rest.cases, key=lambda c: order_map.get(c.case_id, 10**6))
    return G1Result(
        fim_passed=lite.fim_passed + rest.fim_passed,
        fim_total=lite.fim_total + rest.fim_total,
        json_passed=lite.json_passed + rest.json_passed,
        json_total=lite.json_total + rest.json_total,
        cases=cases,
        total_decode_ms=lite.total_decode_ms + rest.total_decode_ms,
        total_tokens=lite.total_tokens + rest.total_tokens,
    )


def _merge_g2_results(
    lite: G2Result,
    rest: G2Result,
    order_map: dict[str, int],
) -> G2Result:
    by_cat: dict[str, dict[str, int]] = {}
    for src in (lite.by_category, rest.by_category):
        for cat, counts in src.items():
            entry = by_cat.setdefault(cat, {"passed": 0, "total": 0})
            entry["passed"] += counts["passed"]
            entry["total"] += counts["total"]
    cases = sorted(lite.cases + rest.cases, key=lambda c: order_map.get(c.case_id, 10**6))
    return G2Result(
        passed=lite.passed + rest.passed,
        total=lite.total + rest.total,
        by_category=by_cat,
        cases=cases,
        total_decode_ms=lite.total_decode_ms + rest.total_decode_ms,
        total_tokens=lite.total_tokens + rest.total_tokens,
    )


def evaluate_genome_cascaded(
    parents: list[ParentModelStore],
    tokenizer: Any,
    genome: Genome,
    cfg: FrankenConfig,
    baseline_max_ppl: float | None = None,
    suite: dict[str, Any] | None = None,
    runtime_mode: str | None = None,
    role_tag: str = "mutant",
    bypass_g1_lite: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a genome through G0 -> G1-lite -> full G1/G2 with exact case reuse and OOM guards."""
    t_start = time.perf_counter()
    active_suite = suite if suite is not None else load_evolution_suite(cfg.gates.evolution_suite)
    cases = active_suite["cases"]
    order_map = {c["id"]: i for i, c in enumerate(cases)}
    g1_cases = [c for c in cases if c.get("gate") == "g1"]
    g2_cases = [c for c in cases if c.get("gate") == "g2"]

    role = (
        "base"
        if role_tag.startswith("base_")
        else "seed"
        if role_tag == "seed"
        else role_tag
    )
    should_bypass_lite = (
        bool(bypass_g1_lite)
        if bypass_g1_lite is not None
        else (not cfg.evaluation.g1_lite.enabled or role in ("base", "seed"))
    )

    reset_cuda_peak_stats()
    mode = runtime_mode or cfg.runtime.mode
    vm: VirtualFrankenModel | None = None

    try:
        vm = VirtualFrankenModel(
            parents=parents,
            genome=genome,
            mode=mode,
            vram_budget_mib=cfg.runtime.vram_budget_mib,
            vram_gc_threshold_mib=cfg.runtime.vram_gc_threshold_mib,
            layer_cache_budget_mib=cfg.runtime.layer_cache_budget_mib,
            pin_offloaded_layers=cfg.runtime.pin_offloaded_layers,
            allow_cpu_fallback=cfg.runtime.allow_cpu_fallback,
        )

        # G0: sanity check
        g0 = evaluate_g0(
            vm,
            tokenizer,
            ppl_text=active_suite["g0_ppl_text"],
            gen_prompt=active_suite["g0_gen_prompt"],
            baseline_max_ppl=baseline_max_ppl,
            ppl_max_ratio=cfg.gates.ppl_max_ratio,
            ngram_size=cfg.gates.ngram_size,
            max_repeated_ngram_ratio=cfg.gates.max_repeated_ngram_ratio,
            max_new_tokens=cfg.gates.max_new_tokens_g0,
            max_ppl_chars=cfg.gates.g0_only_chars,
        )

        if not g0.passed:
            mem = get_cuda_memory_stats_mib()
            return {
                "genome_id": genome.genome_id,
                "role": role,
                "role_tag": role_tag,
                "status": "killed_g0",
                "num_layers": genome.num_layers,
                "mutation_op": genome.mutation_op,
                "parent_ids": genome.parent_ids,
                "mode": vm.mode,
                "layer_locations": vm.layer_locations,
                "score": 0.0,
                "fim_score": 0.0,
                "json_score": 0.0,
                "formal_score": 0.0,
                "json_formal_score": 0.0,
                "tok_per_sec": round(g0.tok_per_sec, 2),
                "peak_vram_mib": max(mem["peak_reserved_mib"], g0.peak_vram_mib),
                "wall_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                "g0": g0.to_dict(),
                "g1_lite": None,
                "g1": None,
                "g2": None,
                "case_outcomes": {},
                "genome": genome.canonical_dict(),
            }

        g1_lite_summary: dict[str, Any] | None = None
        if not should_bypass_lite:
            lite_cfg = cfg.evaluation.g1_lite
            lite_g1_cases, lite_g2_cases = select_g1_lite_cases(
                cases,
                fim_count=lite_cfg.fim_cases,
                json_count=lite_cfg.json_cases,
                formal_count=lite_cfg.formal_cases,
            )
            lite_ids = {c["id"] for c in lite_g1_cases} | {c["id"] for c in lite_g2_cases}

            t_lite = time.perf_counter()
            lite_g1 = evaluate_g1(
                vm,
                tokenizer,
                lite_g1_cases,
                max_new_tokens_fim=cfg.gates.max_new_tokens_g1_fim,
                max_new_tokens_json=cfg.gates.max_new_tokens_g1_json,
                sandbox_timeout_s=cfg.gates.sandbox_timeout_s,
                batch_size=cfg.runtime.eval_batch_size,
            )
            lite_g2 = evaluate_g2(
                vm,
                tokenizer,
                lite_g2_cases,
                seed=cfg.seed,
                max_new_tokens=cfg.gates.max_new_tokens_g2,
                sandbox_timeout_s=cfg.gates.sandbox_timeout_s,
                batch_size=cfg.runtime.eval_batch_size,
            )
            lite_wall_ms = round((time.perf_counter() - t_lite) * 1000.0, 2)

            survived, lite_reason = check_g1_lite_survival(
                fim_hits=lite_g1.fim_passed,
                fim_total=lite_g1.fim_total,
                json_hits=lite_g1.json_passed,
                json_total=lite_g1.json_total,
                formal_hits=lite_g2.passed,
                formal_total=lite_g2.total,
                num_layers=genome.num_layers,
                base_layers=genome.base_num_layers,
                lite_cfg=lite_cfg,
                pruned_fast_delta=cfg.evolution.min_layers_pruned_fast_delta,
            )
            lite_total = lite_g1.fim_total + lite_g1.json_total + lite_g2.total
            lite_hits = lite_g1.fim_passed + lite_g1.json_passed + lite_g2.passed
            g1_lite_summary = {
                "passed": survived,
                "reason": lite_reason,
                "hits": lite_hits,
                "total": lite_total,
                "score": round(lite_hits / lite_total, 4) if lite_total else 0.0,
                "fim_hits": lite_g1.fim_passed,
                "fim_total": lite_g1.fim_total,
                "json_hits": lite_g1.json_passed,
                "json_total": lite_g1.json_total,
                "formal_hits": lite_g2.passed,
                "formal_total": lite_g2.total,
                "wall_ms": lite_wall_ms,
                "case_ids": sorted(lite_ids),
            }

            if not survived:
                lite_outcomes = {c.case_id: c.passed for c in (lite_g1.cases + lite_g2.cases)}
                lite_tokens = lite_g1.total_tokens + lite_g2.total_tokens
                lite_dec_ms = lite_g1.total_decode_ms + lite_g2.total_decode_ms
                lite_tps = (
                    lite_tokens / (lite_dec_ms / 1000.0)
                    if lite_dec_ms > 0.0 and lite_tokens > 0
                    else g0.tok_per_sec
                )
                mem = get_cuda_memory_stats_mib()
                return {
                    "genome_id": genome.genome_id,
                    "role": role,
                    "role_tag": role_tag,
                    "status": "killed_g1_lite",
                    "num_layers": genome.num_layers,
                    "mutation_op": genome.mutation_op,
                    "parent_ids": genome.parent_ids,
                    "mode": vm.mode,
                    "layer_locations": vm.layer_locations,
                    "score": 0.0,
                    "passed_cases": lite_hits,
                    "total_cases": lite_total,
                    "fim_score": round(lite_g1.fim_score, 4),
                    "json_score": round(lite_g1.json_score, 4),
                    "formal_score": round(lite_g2.score, 4),
                    "json_formal_score": 0.0,
                    "tok_per_sec": round(lite_tps, 2),
                    "peak_vram_mib": mem["peak_reserved_mib"],
                    "wall_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    "g0": g0.to_dict(),
                    "g1_lite": g1_lite_summary,
                    "g1": lite_g1.to_dict(),
                    "g2": lite_g2.to_dict(),
                    "case_outcomes": lite_outcomes,
                    "genome": genome.canonical_dict(),
                }

            # Survived G1-lite: evaluate ONLY the remaining cases and merge (zero duplicate eval!)
            rem_g1_cases = [c for c in g1_cases if c["id"] not in lite_ids]
            rem_g2_cases = [c for c in g2_cases if c["id"] not in lite_ids]
            rest_g1 = evaluate_g1(
                vm,
                tokenizer,
                rem_g1_cases,
                max_new_tokens_fim=cfg.gates.max_new_tokens_g1_fim,
                max_new_tokens_json=cfg.gates.max_new_tokens_g1_json,
                sandbox_timeout_s=cfg.gates.sandbox_timeout_s,
                batch_size=cfg.runtime.eval_batch_size,
            )
            rest_g2 = evaluate_g2(
                vm,
                tokenizer,
                rem_g2_cases,
                seed=cfg.seed,
                max_new_tokens=cfg.gates.max_new_tokens_g2,
                sandbox_timeout_s=cfg.gates.sandbox_timeout_s,
                batch_size=cfg.runtime.eval_batch_size,
            )
            g1 = _merge_g1_results(lite_g1, rest_g1, order_map)
            g2 = _merge_g2_results(lite_g2, rest_g2, order_map)
        else:
            # Full evaluation bypass (baselines, Gen-0 seeds, or G1-lite disabled)
            g1 = evaluate_g1(
                vm,
                tokenizer,
                g1_cases,
                max_new_tokens_fim=cfg.gates.max_new_tokens_g1_fim,
                max_new_tokens_json=cfg.gates.max_new_tokens_g1_json,
                sandbox_timeout_s=cfg.gates.sandbox_timeout_s,
                batch_size=cfg.runtime.eval_batch_size,
            )
            g2 = evaluate_g2(
                vm,
                tokenizer,
                g2_cases,
                seed=cfg.seed,
                max_new_tokens=cfg.gates.max_new_tokens_g2,
                sandbox_timeout_s=cfg.gates.sandbox_timeout_s,
                batch_size=cfg.runtime.eval_batch_size,
            )

        total_passed = g1.fim_passed + g1.json_passed + g2.passed
        total_cases = g1.fim_total + g1.json_total + g2.total
        total_score = (total_passed / total_cases) if total_cases else 0.0

        jf_passed = g1.json_passed + g2.passed
        jf_total = g1.json_total + g2.total
        jf_score = (jf_passed / jf_total) if jf_total else 0.0

        total_tokens = g1.total_tokens + g2.total_tokens
        total_decode_ms = g1.total_decode_ms + g2.total_decode_ms
        tok_per_sec = (
            total_tokens / (total_decode_ms / 1000.0)
            if total_decode_ms > 0.0 and total_tokens > 0
            else g0.tok_per_sec
        )

        outcomes: dict[str, bool] = {}
        for c in g1.cases:
            outcomes[c.case_id] = c.passed
        for c in g2.cases:
            outcomes[c.case_id] = c.passed

        mem = get_cuda_memory_stats_mib()
        return {
            "genome_id": genome.genome_id,
            "role": role,
            "role_tag": role_tag,
            "status": "evaluated",
            "num_layers": genome.num_layers,
            "mutation_op": genome.mutation_op,
            "parent_ids": genome.parent_ids,
            "mode": vm.mode,
            "layer_locations": vm.layer_locations,
            "score": round(total_score, 4),
            "passed_cases": total_passed,
            "total_cases": total_cases,
            "fim_score": round(g1.fim_score, 4),
            "json_score": round(g1.json_score, 4),
            "formal_score": round(g2.score, 4),
            "json_formal_score": round(jf_score, 4),
            "tok_per_sec": round(tok_per_sec, 2),
            "peak_vram_mib": mem["peak_reserved_mib"],
            "wall_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "g0": g0.to_dict(),
            "g1_lite": g1_lite_summary,
            "g1": g1.to_dict(),
            "g2": g2.to_dict(),
            "case_outcomes": outcomes,
            "genome": genome.canonical_dict(),
        }
    except torch.cuda.OutOfMemoryError as exc:
        if vm is not None:
            vm.close(force_gc=True)
            vm = None
        maybe_release_vram(threshold_mib=0.0, force=True)
        mem = get_cuda_memory_stats_mib()
        return {
            "genome_id": genome.genome_id,
            "role": role,
            "role_tag": role_tag,
            "status": "oom_skipped",
            "error": str(exc)[:300],
            "num_layers": genome.num_layers,
            "mutation_op": genome.mutation_op,
            "parent_ids": genome.parent_ids,
            "mode": mode,
            "layer_locations": [],
            "score": 0.0,
            "fim_score": 0.0,
            "json_score": 0.0,
            "formal_score": 0.0,
            "json_formal_score": 0.0,
            "tok_per_sec": 0.0,
            "peak_vram_mib": mem["peak_reserved_mib"],
            "wall_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "g0": None,
            "g1_lite": None,
            "g1": None,
            "g2": None,
            "case_outcomes": {},
            "genome": genome.canonical_dict(),
        }
    finally:
        if vm is not None:
            vm.close(force_gc=False)
        maybe_release_vram(threshold_mib=cfg.runtime.vram_gc_threshold_mib, force=False)
