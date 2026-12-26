"""FastAPI local web console server for franken-evo (zero Node/npm build, zero CDN deps)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from franken_evo.config import FrankenConfig, load_config
from franken_evo.evolution.engine import read_archive
from franken_evo.evolution.map_elites import MapElitesGrid, compute_pareto_frontier
from franken_evo.exporter import build_gguf_and_continue_snippets, export_genome_hf
from franken_evo.gates.g1_fim_json import (
    FIM_STOP_STRINGS,
    JSON_STOP_STRINGS,
    STRICT_JSON_SYSTEM_PROMPT,
    build_fim_prompt,
    format_instruct_prompt,
    verify_json_case,
)
from franken_evo.genome import Genome
from franken_evo.hardware import probe_hardware
from franken_evo.virtual_model import (
    ParentModelStore,
    VirtualFrankenModel,
    load_parent_models,
    resolve_stop_token_ids,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ExportRequest(BaseModel):
    genome_id: str = Field(min_length=1)
    save_dtype: str = Field(default="float32", pattern="^(float16|float32)$")


class PlaygroundRequest(BaseModel):
    genome_id: str = Field(min_length=1)
    baseline_id: str | None = None
    task_type: str = Field(default="fim", pattern="^(fim|json|raw)$")
    prompt: str = ""
    prefix: str = ""
    suffix: str = ""
    max_new_tokens: int = Field(default=64, ge=4, le=256)


def _compact_record(rec: dict[str, Any]) -> dict[str, Any]:
    g0 = rec.get("g0") or {}
    g1_lite = rec.get("g1_lite")
    role_tag = rec.get("role_tag", "mutant")
    role = rec.get("role") or ("base" if str(role_tag).startswith("base_") else role_tag)
    return {
        "genome_id": rec.get("genome_id", ""),
        "role": role,
        "role_tag": role_tag,
        "status": rec.get("status", "unknown"),
        "num_layers": rec.get("num_layers", 0),
        "mutation_op": rec.get("mutation_op", ""),
        "parent_ids": rec.get("parent_ids", []),
        "mode": rec.get("mode", ""),
        "cell": rec.get("cell", ""),
        "inserted_elite": bool(rec.get("inserted_elite", False)),
        "score": float(rec.get("score", 0.0)),
        "fim_score": float(rec.get("fim_score", 0.0)),
        "json_score": float(rec.get("json_score", 0.0)),
        "formal_score": float(rec.get("formal_score", 0.0)),
        "json_formal_score": float(rec.get("json_formal_score", 0.0)),
        "tok_per_sec": float(rec.get("tok_per_sec", 0.0)),
        "peak_vram_mib": float(rec.get("peak_vram_mib", 0.0)),
        "wall_ms": float(rec.get("wall_ms", 0.0)),
        "ppl": g0.get("ppl"),
        "g0_reason": g0.get("reason", ""),
        "g1_lite": g1_lite,
        "repeated_ngram_ratio": g0.get("repeated_ngram_ratio", 0.0),
        "error": rec.get("error", ""),
    }


def _collect_lineage(genome_id: str, by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    visited: set[str] = set()
    chain: list[dict[str, Any]] = []
    stack = [genome_id]
    while stack:
        cur = stack.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        rec = by_id.get(cur)
        if not rec:
            continue
        role_tag = rec.get("role_tag", "mutant")
        chain.append(
            {
                "genome_id": rec["genome_id"],
                "role": rec.get("role") or ("base" if str(role_tag).startswith("base_") else role_tag),
                "role_tag": role_tag,
                "mutation_op": rec.get("mutation_op", ""),
                "parent_ids": rec.get("parent_ids", []),
                "num_layers": rec.get("num_layers", 0),
                "score": float(rec.get("score", 0.0)),
                "status": rec.get("status", "unknown"),
            }
        )
        for pid in rec.get("parent_ids", []):
            if pid not in visited:
                stack.append(pid)
    return chain


def create_app(
    run_dir: str | Path,
    config_path: str | Path | None = None,
    export_root: str | Path | None = None,
    hf_cache_dir: str | None = None,
    model_loader: Callable[[], tuple[list[ParentModelStore], Any, FrankenConfig | None]] | None = None,
) -> FastAPI:
    """Create the FastAPI application serving REST API + static SPA."""
    run_path = Path(run_dir)
    exp_root = Path(export_root) if export_root is not None else run_path / "exports"
    cfg_path = Path(config_path) if config_path is not None else None

    app = FastAPI(title="franken-evo Console", version="0.1.0")
    model_lock = threading.Lock()
    cached_state: dict[str, Any] = {"loaded": False, "parents": None, "tokenizer": None, "cfg": None}

    def _get_records() -> list[dict[str, Any]]:
        return read_archive(run_path / "archive.jsonl")

    def _get_summary() -> dict[str, Any]:
        sp = run_path / "summary.json"
        if sp.exists():
            try:
                return json.loads(sp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _ensure_models() -> tuple[list[ParentModelStore], Any, FrankenConfig | None]:
        with model_lock:
            if cached_state["loaded"]:
                return cached_state["parents"], cached_state["tokenizer"], cached_state["cfg"]
            if model_loader is not None:
                parents, tok, cfg = model_loader()
            else:
                if cfg_path is None or not cfg_path.exists():
                    raise HTTPException(
                        status_code=400,
                        detail="No config path configured for live inference/export.",
                    )
                cfg = load_config(cfg_path)
                parents, tok = load_parent_models(cfg, hf_cache_dir=hf_cache_dir)
            cached_state.update({"loaded": True, "parents": parents, "tokenizer": tok, "cfg": cfg})
            return parents, tok, cfg

    def _build_grid(records: list[dict[str, Any]], summary: dict[str, Any]) -> MapElitesGrid:
        base_n = 24
        if records:
            first_genome = records[0].get("genome") or {}
            base_n = int(first_genome.get("base_num_layers", records[0].get("num_layers", 24)))
        pruned_delta = -2
        std_delta = 2
        margin = 0.05
        if cfg_path is not None and cfg_path.exists():
            try:
                c = load_config(cfg_path)
                pruned_delta = c.evolution.min_layers_pruned_fast_delta
                std_delta = c.evolution.max_layers_standard_delta
                margin = c.evolution.specialty_margin
            except Exception:
                pass
        grid = MapElitesGrid(
            base_num_layers=base_n,
            pruned_fast_delta=pruned_delta,
            standard_delta=std_delta,
            specialty_margin=margin,
        )
        for rec in records:
            grid.try_insert(rec)
        return grid

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/status")
    def api_status() -> JSONResponse:
        records = _get_records()
        summary = _get_summary()
        hw = probe_hardware()
        status_counts = {"evaluated": 0, "killed_g0": 0, "killed_g1_lite": 0, "oom_skipped": 0}
        peak_vram = 0.0
        for rec in records:
            st = rec.get("status", "unknown")
            status_counts[st] = status_counts.get(st, 0) + 1
            peak_vram = max(peak_vram, float(rec.get("peak_vram_mib", 0.0)))
        grid = _build_grid(records, summary)
        best = grid.best()
        return JSONResponse(
            {
                "run_dir": str(run_path),
                "config_name": summary.get("config_name", run_path.name),
                "empty": len(records) == 0,
                "total_records": len(records),
                "status_counts": status_counts,
                "peak_vram_mib": round(peak_vram, 2),
                "stop_reason": summary.get("stop_reason", "live" if records else "empty"),
                "elapsed_wall_s": summary.get("elapsed_wall_s", 0.0),
                "best_elite": best,
                "baselines": summary.get("baselines", []),
                "models_loaded": cached_state["loaded"],
                "hardware": {
                    "gpu_name": hw.gpu_name,
                    "compute_capability": hw.compute_capability,
                    "vram_total_mib": hw.vram_total_mib,
                    "vram_budget_mib": hw.vram_budget_mib,
                    "recommended_mode": hw.recommended_mode,
                    "cuda_available": hw.cuda_available,
                },
            }
        )

    @app.get("/api/archive")
    def api_archive() -> JSONResponse:
        records = _get_records()
        return JSONResponse({"records": [_compact_record(r) for r in records]})

    @app.get("/api/pareto")
    def api_pareto() -> JSONResponse:
        records = _get_records()
        frontier = compute_pareto_frontier(records)
        frontier_ids = {r["genome_id"] for r in frontier}
        points = []
        for rec in records:
            c = _compact_record(rec)
            c["on_pareto"] = rec["genome_id"] in frontier_ids
            points.append(c)
        return JSONResponse(
            {
                "points": points,
                "frontier_ids": [r["genome_id"] for r in frontier],
                "frontier": [_compact_record(r) for r in frontier],
            }
        )

    @app.get("/api/elites")
    def api_elites() -> JSONResponse:
        records = _get_records()
        summary = _get_summary()
        grid = _build_grid(records, summary)
        return JSONResponse(grid.to_matrix())

    @app.get("/api/genome/{genome_id}")
    def api_genome(genome_id: str) -> JSONResponse:
        records = _get_records()
        by_id = {r["genome_id"]: r for r in records if "genome_id" in r}
        rec = by_id.get(genome_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Genome '{genome_id}' not found")

        baselines = [r for r in records if r.get("role_tag", "").startswith("base_")]
        rec_outcomes: dict[str, bool] = rec.get("case_outcomes") or {}
        diffs_vs_baselines: dict[str, dict[str, Any]] = {}
        for base in baselines:
            base_outcomes: dict[str, bool] = base.get("case_outcomes") or {}
            all_ids = sorted(set(rec_outcomes) | set(base_outcomes))
            gains = [cid for cid in all_ids if rec_outcomes.get(cid) and not base_outcomes.get(cid)]
            losses = [cid for cid in all_ids if not rec_outcomes.get(cid) and base_outcomes.get(cid)]
            both_pass = [cid for cid in all_ids if rec_outcomes.get(cid) and base_outcomes.get(cid)]
            diffs_vs_baselines[base["role_tag"]] = {
                "baseline_id": base["genome_id"],
                "gains": gains,
                "losses": losses,
                "both_pass_count": len(both_pass),
                "score_delta": round(float(rec.get("score", 0.0)) - float(base.get("score", 0.0)), 4),
            }

        gate_cases = []
        for g_name in ("g1", "g2"):
            g_data = rec.get(g_name) or {}
            for c in g_data.get("cases") or []:
                gate_cases.append({"gate": g_name.upper(), **c})

        return JSONResponse(
            {
                "summary": _compact_record(rec),
                "genome": rec.get("genome"),
                "layer_locations": rec.get("layer_locations", []),
                "g0": rec.get("g0"),
                "g1_lite": rec.get("g1_lite"),
                "lineage": _collect_lineage(genome_id, by_id),
                "diffs_vs_baselines": diffs_vs_baselines,
                "gate_cases": gate_cases,
            }
        )

    @app.post("/api/export")
    def api_export(req: ExportRequest) -> JSONResponse:
        records = _get_records()
        rec = next((r for r in records if r.get("genome_id") == req.genome_id), None)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Genome '{req.genome_id}' not found")
        genome = Genome.model_validate(rec["genome"])
        target_dir = exp_root / f"franken_{genome.genome_id}"
        parents, tok, cfg = _ensure_models()
        gguf_quant = cfg.export.gguf_quant if cfg else "Q4_K_M"
        continue_port = cfg.export.continue_port if cfg else 8080
        out = export_genome_hf(
            parents=parents,
            tokenizer=tok,
            genome=genome,
            output_dir=target_dir,
            save_dtype=req.save_dtype,
            metrics=_compact_record(rec),
            gguf_quant=gguf_quant,
            continue_port=continue_port,
        )
        snippets = build_gguf_and_continue_snippets(
            out,
            model_name=f"franken-evo-{genome.genome_id}",
            gguf_quant=gguf_quant,
            continue_port=continue_port,
        )
        return JSONResponse(
            {
                "genome_id": genome.genome_id,
                "export_dir": str(out),
                "save_dtype": req.save_dtype,
                **snippets,
            }
        )

    @app.post("/api/playground")
    def api_playground(req: PlaygroundRequest) -> JSONResponse:
        records = _get_records()
        by_id = {r["genome_id"]: r for r in records if "genome_id" in r}
        champ_rec = by_id.get(req.genome_id)
        if champ_rec is None:
            raise HTTPException(status_code=404, detail=f"Genome '{req.genome_id}' not found")
        base_rec = by_id.get(req.baseline_id) if req.baseline_id else None
        if base_rec is None:
            base_rec = next((r for r in records if r.get("role_tag", "").startswith("base_")), champ_rec)

        parents, tok, cfg = _ensure_models()
        mode = cfg.runtime.mode if cfg else "cpu_fp32"
        vram_budget = cfg.runtime.vram_budget_mib if cfg else 1600
        gc_thr = cfg.runtime.vram_gc_threshold_mib if cfg else 1350
        cache_budget = cfg.runtime.layer_cache_budget_mib if cfg else 650

        if req.task_type == "fim":
            full_prompt = build_fim_prompt({"prefix": req.prefix, "suffix": req.suffix})
            stops = FIM_STOP_STRINGS
        elif req.task_type == "json":
            full_prompt = format_instruct_prompt(tok, req.prompt, system_prompt=STRICT_JSON_SYSTEM_PROMPT)
            stops = JSON_STOP_STRINGS
        else:
            full_prompt = req.prompt
            stops = JSON_STOP_STRINGS
        stop_ids = resolve_stop_token_ids(tok)

        def _run_one(rec: dict[str, Any]) -> dict[str, Any]:
            g = Genome.model_validate(rec["genome"])
            with VirtualFrankenModel(
                parents=parents,
                genome=g,
                mode=mode,
                vram_budget_mib=vram_budget,
                vram_gc_threshold_mib=gc_thr,
                layer_cache_budget_mib=cache_budget,
            ) as vm:
                res = vm.generate_greedy(
                    tok,
                    full_prompt,
                    max_new_tokens=req.max_new_tokens,
                    stop_strings=stops,
                    stop_token_ids=stop_ids,
                    reset_peak_mem=True,
                )
            valid: bool | None = None
            reason = "raw_output"
            if req.task_type == "json":
                valid, reason = verify_json_case({"schema": {"type": ["object", "array"]}}, res.text)
            elif req.task_type == "fim":
                valid = bool(res.text.strip())
                reason = "non_empty" if valid else "empty_completion"
            return {
                "genome_id": rec["genome_id"],
                "role_tag": rec.get("role_tag", "mutant"),
                "output": res.text,
                "num_tokens": res.num_generated_tokens,
                "prefill_ms": res.prefill_ms,
                "decode_ms": res.decode_ms,
                "tok_per_sec": res.tok_per_sec,
                "peak_vram_mib": res.peak_vram_mib,
                "valid": valid,
                "validation_reason": reason,
            }

        base_out = _run_one(base_rec)
        champ_out = _run_one(champ_rec)
        return JSONResponse(
            {
                "task_type": req.task_type,
                "baseline": base_out,
                "champion": champ_out,
            }
        )

    return app
