"""Cascaded gate evaluator (G0 -> G1 -> G2) with early stopping, telemetry, and OOM guards."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from franken_evo.config import FrankenConfig
from franken_evo.gates.g0_sanity import evaluate_g0
from franken_evo.gates.g1_fim_json import evaluate_g1
from franken_evo.gates.g2_formal import evaluate_g2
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


def evaluate_genome_cascaded(
    parents: list[ParentModelStore],
    tokenizer: Any,
    genome: Genome,
    cfg: FrankenConfig,
    baseline_max_ppl: float | None = None,
    suite: dict[str, Any] | None = None,
    runtime_mode: str | None = None,
    role_tag: str = "mutant",
) -> dict[str, Any]:
    """Evaluate a genome through G0 -> G1 -> G2 and return a JSON-serializable archive record."""
    t_start = time.perf_counter()
    active_suite = suite if suite is not None else load_evolution_suite(cfg.gates.evolution_suite)
    cases = active_suite["cases"]
    g1_cases = [c for c in cases if c.get("gate") == "g1"]
    g2_cases = [c for c in cases if c.get("gate") == "g2"]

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
                "g1": None,
                "g2": None,
                "case_outcomes": {},
                "genome": genome.canonical_dict(),
            }

        # G1: FIM + strict JSON/Tool-Calling
        g1 = evaluate_g1(
            vm,
            tokenizer,
            g1_cases,
            max_new_tokens_fim=cfg.gates.max_new_tokens_g1_fim,
            max_new_tokens_json=cfg.gates.max_new_tokens_g1_json,
            sandbox_timeout_s=cfg.gates.sandbox_timeout_s,
            batch_size=cfg.runtime.eval_batch_size,
        )

        # G2: Formal domains (Python, SQLite, Regex, Parametric)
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
            "g1": None,
            "g2": None,
            "case_outcomes": {},
            "genome": genome.canonical_dict(),
        }
    finally:
        if vm is not None:
            vm.close(force_gc=False)
        maybe_release_vram(threshold_mib=cfg.runtime.vram_gc_threshold_mib, force=False)
