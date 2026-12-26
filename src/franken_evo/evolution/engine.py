"""Resumable MAP-Elites evolutionary engine with atomic JSONL archive and hard budgets."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

from franken_evo.config import FrankenConfig
from franken_evo.evolution.map_elites import MapElitesGrid, compute_pareto_frontier
from franken_evo.evolution.mutations import (
    apply_mutation,
    build_gen0_seeds,
    op_continuous_refine,
    sample_operator_name,
)
from franken_evo.gates.runner import evaluate_genome_cascaded, load_evolution_suite
from franken_evo.genome import Genome, make_base_genome
from franken_evo.virtual_model import ParentModelStore


def _append_jsonl_atomic(path: Path, record: dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_archive(archive_path: Path) -> list[dict[str, Any]]:
    if not archive_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in archive_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _serialize_rng_state(rng: random.Random) -> Any:
    ver, internal, gauss = rng.getstate()
    return [ver, list(internal), gauss]


def _deserialize_rng_state(state: Any) -> tuple[Any, tuple[Any, ...], Any]:
    return (state[0], tuple(state[1]), state[2])


def run_evolution(
    parents: list[ParentModelStore],
    tokenizer: Any,
    cfg: FrankenConfig,
    output_dir: str | Path | None = None,
    resume: bool | None = None,
    max_mutants_override: int | None = None,
    max_wall_minutes_override: float | None = None,
    runtime_mode: str | None = None,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Execute or resume a bounded MAP-Elites evolutionary campaign."""
    out_dir = Path(output_dir or cfg.evolution.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / "archive.jsonl"
    checkpoint_path = out_dir / "checkpoint.json"
    summary_path = out_dir / "summary.json"

    do_resume = cfg.evolution.resume if resume is None else bool(resume)
    max_mutants = max_mutants_override if max_mutants_override is not None else cfg.evolution.max_mutants
    max_wall_s = (
        (max_wall_minutes_override if max_wall_minutes_override is not None else cfg.evolution.max_wall_minutes)
        * 60.0
    )

    layer_counts = [p.num_layers for p in parents]
    base_n = layer_counts[0]
    suite = load_evolution_suite(cfg.gates.evolution_suite)
    rng = random.Random(cfg.seed)

    grid = MapElitesGrid(
        base_num_layers=base_n,
        pruned_fast_delta=cfg.evolution.min_layers_pruned_fast_delta,
        standard_delta=cfg.evolution.max_layers_standard_delta,
        specialty_margin=cfg.evolution.specialty_margin,
    )
    seen_ids: set[str] = set()
    baseline_records: list[dict[str, Any]] = []
    baseline_max_ppl: float | None = None
    mutants_done = 0
    prior_elapsed_s = 0.0

    if do_resume and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        grid = MapElitesGrid.from_dict(ckpt["map_elites"])
        seen_ids = set(ckpt.get("seen_ids", []))
        baseline_max_ppl = ckpt.get("baseline_max_ppl")
        mutants_done = int(ckpt.get("mutants_done", 0))
        prior_elapsed_s = float(ckpt.get("elapsed_wall_s", 0.0))
        if ckpt.get("rng_state") is not None:
            rng.setstate(_deserialize_rng_state(ckpt["rng_state"]))
        existing = read_archive(archive_path)
        for rec in existing:
            seen_ids.add(rec["genome_id"])
            if rec.get("role_tag", "").startswith("base_"):
                baseline_records.append(rec)
    else:
        if archive_path.exists():
            archive_path.unlink()
        if checkpoint_path.exists():
            checkpoint_path.unlink()

    t_session_start = time.perf_counter()

    def _save_checkpoint() -> None:
        elapsed = prior_elapsed_s + (time.perf_counter() - t_session_start)
        _write_json_atomic(
            checkpoint_path,
            {
                "config_name": cfg.name,
                "seed": cfg.seed,
                "models": [m.model_dump() for m in cfg.models],
                "baseline_max_ppl": baseline_max_ppl,
                "mutants_done": mutants_done,
                "max_mutants": max_mutants,
                "elapsed_wall_s": round(elapsed, 2),
                "seen_ids": sorted(seen_ids),
                "map_elites": grid.to_dict(),
                "rng_state": _serialize_rng_state(rng),
            },
        )

    # Step 1: evaluate baselines if not already present
    base_genomes = [
        make_base_genome(
            idx,
            num_layers=p.num_layers,
            protected_head=cfg.genome.protected_head_layers,
            protected_tail=cfg.genome.protected_tail_layers,
            label=f"base_{p.role}",
        )
        for idx, p in enumerate(parents)
    ]

    if not baseline_records:
        ppls: list[float] = []
        for idx, bg in enumerate(base_genomes):
            role_tag = f"base_{parents[idx].role}"
            rec = evaluate_genome_cascaded(
                parents=parents,
                tokenizer=tokenizer,
                genome=bg,
                cfg=cfg,
                baseline_max_ppl=None,  # never kill baselines in G0 by ratio
                suite=suite,
                runtime_mode=runtime_mode,
                role_tag=role_tag,
            )
            inserted, cell = grid.try_insert(rec)
            rec["cell"] = cell
            rec["inserted_elite"] = inserted
            seen_ids.add(bg.genome_id)
            baseline_records.append(rec)
            _append_jsonl_atomic(archive_path, rec)
            ppl_val = (rec.get("g0") or {}).get("ppl")
            if ppl_val is not None:
                ppls.append(float(ppl_val))
            if progress_cb:
                progress_cb(f"[base {idx + 1}/{len(base_genomes)}] {role_tag}", rec)
        if ppls:
            baseline_max_ppl = max(ppls)
        _save_checkpoint()

    # Step 1.5: evaluate deterministic Gen-0 cross-model seeds (bypass G1-lite, skip already archived on --resume)
    instruct_idx = next((i for i, p in enumerate(parents) if p.role == "instruct"), 0)
    coder_idx = next((i for i, p in enumerate(parents) if p.role == "coder"), min(1, len(parents) - 1))
    seed_genomes = build_gen0_seeds(
        base_num_layers=min(p.num_layers for p in parents),
        instruct_idx=instruct_idx,
        coder_idx=coder_idx,
        instruct_genome_id=base_genomes[instruct_idx].genome_id,
        coder_genome_id=base_genomes[coder_idx].genome_id,
        protected_head=cfg.genome.protected_head_layers,
        protected_tail=cfg.genome.protected_tail_layers,
        min_layers=cfg.genome.min_layers,
    )

    stop_reason = "completed"
    for s_idx, sg in enumerate(seed_genomes):
        if sg.genome_id in seen_ids:
            continue
        if mutants_done >= max_mutants:
            break
        session_elapsed = time.perf_counter() - t_session_start
        if session_elapsed >= max_wall_s:
            stop_reason = "max_wall_minutes_reached"
            break
        rec = evaluate_genome_cascaded(
            parents=parents,
            tokenizer=tokenizer,
            genome=sg,
            cfg=cfg,
            baseline_max_ppl=baseline_max_ppl,
            suite=suite,
            runtime_mode=runtime_mode,
            role_tag="seed",
            bypass_g1_lite=True,
        )
        inserted, cell = grid.try_insert(rec)
        rec["cell"] = cell
        rec["inserted_elite"] = inserted
        seen_ids.add(sg.genome_id)
        mutants_done += 1
        _append_jsonl_atomic(archive_path, rec)
        _save_checkpoint()
        if progress_cb:
            progress_cb(f"[seed {s_idx + 1}/{len(seed_genomes)}] {sg.mutation_op}", rec)

    # Maintain parent genome pool from elites + base genomes
    def _pick_parents() -> tuple[Genome, Genome | None]:
        elite_genomes = [Genome.model_validate(e["genome"]) for e in grid.elites()]
        pool = elite_genomes if elite_genomes else base_genomes
        primary = rng.choice(pool)
        secondary_pool = [g for g in (elite_genomes + base_genomes) if g.genome_id != primary.genome_id]
        secondary = rng.choice(secondary_pool) if secondary_pool else None
        return primary, secondary

    # Step 2: evolutionary loop within strict mutant & wall-clock budgets
    while stop_reason == "completed" and mutants_done < max_mutants:
        session_elapsed = time.perf_counter() - t_session_start
        if session_elapsed >= max_wall_s:
            stop_reason = "max_wall_minutes_reached"
            break

        # Periodic continuous refinement around best elite
        use_periodic_refine = (
            mutants_done > 0
            and cfg.evolution.refine_every_n_mutants > 0
            and (mutants_done % cfg.evolution.refine_every_n_mutants == 0)
            and grid.best() is not None
        )

        primary, secondary = _pick_parents()
        candidate: Genome | None = None
        if use_periodic_refine:
            best_elite = grid.best()
            assert best_elite is not None
            base_g = Genome.model_validate(best_elite["genome"])
            for _ in range(8):
                cand = op_continuous_refine(base_g, rng, cfg)
                if cand.genome_id not in seen_ids:
                    candidate = cand
                    break

        if candidate is None:
            for _ in range(12):
                op_name = sample_operator_name(rng, cfg)
                cand = apply_mutation(op_name, primary, secondary, rng, cfg, layer_counts)
                if cand.genome_id not in seen_ids:
                    candidate = cand
                    break

        if candidate is None:
            # Last resort: wider continuous perturbation to escape duplicate hash
            candidate = op_continuous_refine(
                primary, rng, cfg, sigma=min(0.25, cfg.evolution.refine_sigma * 2.5)
            )
            if candidate.genome_id in seen_ids:
                # Deterministic tie-break skip to prevent infinite loop
                stop_reason = "search_exhausted"
                break

        rec = evaluate_genome_cascaded(
            parents=parents,
            tokenizer=tokenizer,
            genome=candidate,
            cfg=cfg,
            baseline_max_ppl=baseline_max_ppl,
            suite=suite,
            runtime_mode=runtime_mode,
            role_tag="mutant",
        )
        inserted, cell = grid.try_insert(rec)
        rec["cell"] = cell
        rec["inserted_elite"] = inserted
        seen_ids.add(candidate.genome_id)
        mutants_done += 1
        _append_jsonl_atomic(archive_path, rec)
        _save_checkpoint()

        if progress_cb:
            progress_cb(f"[mut {mutants_done}/{max_mutants}] {candidate.mutation_op}", rec)

    all_records = read_archive(archive_path)
    pareto = compute_pareto_frontier(all_records)
    status_counts: dict[str, int] = {}
    op_counts: dict[str, int] = {}
    for rec in all_records:
        st = rec.get("status", "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1
        if rec.get("role_tag") in ("mutant", "seed"):
            op = rec.get("mutation_op", "unknown")
            op_counts[op] = op_counts.get(op, 0) + 1

    total_elapsed_s = prior_elapsed_s + (time.perf_counter() - t_session_start)
    summary: dict[str, Any] = {
        "config_name": cfg.name,
        "seed": cfg.seed,
        "stop_reason": stop_reason,
        "output_dir": str(out_dir),
        "baseline_max_ppl": round(baseline_max_ppl, 4) if baseline_max_ppl is not None else None,
        "baselines": [
            {
                "genome_id": r["genome_id"],
                "role_tag": r["role_tag"],
                "score": r["score"],
                "fim_score": r["fim_score"],
                "json_score": r["json_score"],
                "formal_score": r["formal_score"],
                "tok_per_sec": r["tok_per_sec"],
                "peak_vram_mib": r["peak_vram_mib"],
                "ppl": (r.get("g0") or {}).get("ppl"),
            }
            for r in all_records
            if r.get("role_tag", "").startswith("base_")
        ],
        "mutants_done": mutants_done,
        "total_records": len(all_records),
        "status_counts": status_counts,
        "operator_counts": op_counts,
        "map_elites": grid.to_matrix(),
        "best_elite": grid.best(),
        "pareto_frontier_ids": [r["genome_id"] for r in pareto],
        "pareto_count": len(pareto),
        "elapsed_wall_s": round(total_elapsed_s, 2),
    }
    _write_json_atomic(summary_path, summary)
    return summary
