"""Command-line interface for franken-evo."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from franken_evo.config import load_config
from franken_evo.evolution.engine import read_archive, run_evolution
from franken_evo.evolution.map_elites import compute_pareto_frontier
from franken_evo.exporter import export_genome_hf, verify_export_parity
from franken_evo.gates.runner import evaluate_genome_cascaded
from franken_evo.genome import Genome, make_base_genome
from franken_evo.hardware import format_hardware_report, probe_hardware
from franken_evo.virtual_model import VirtualFrankenModel, load_parent_models


def _cmd_probe(args: argparse.Namespace) -> int:
    report = probe_hardware(vram_budget_mib=args.vram_budget_mib)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_hardware_report(report))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = probe_hardware()
    checks: list[tuple[str, bool, str]] = [
        (
            "python>=3.11",
            sys.version_info >= (3, 11),
            f"{sys.version_info.major}.{sys.version_info.minor}",
        ),
        ("torch_imported", not report.torch_version.startswith("unavailable"), report.torch_version),
        ("ram>=4GiB", report.ram_total_mib >= 4096.0, f"{report.ram_total_mib:.0f} MiB"),
    ]
    if args.config:
        cfg = load_config(args.config)
        checks.append(("config_valid", True, f"{cfg.name} ({len(cfg.models)} models)"))
    for mod in (
        "transformers",
        "safetensors",
        "pydantic",
        "yaml",
        "jsonschema",
        "fastapi",
        "uvicorn",
        "numpy",
    ):
        try:
            __import__(mod)
            checks.append((f"pkg:{mod}", True, "ok"))
        except Exception as exc:
            checks.append((f"pkg:{mod}", False, str(exc)))
    if report.cuda_available:
        checks.append(("cuda_device", True, f"{report.gpu_name} ({report.compute_capability})"))
        if report.is_pascal_or_older:
            checks.append(
                (
                    "pascal_fp32_policy",
                    True,
                    "FP32 compute enforced, bf16/fp16_autocast/triton/compile disabled",
                )
            )
    else:
        checks.append(("cuda_device", False, "unavailable (CPU fallback active)"))

    failed = False
    for name, ok, detail in checks:
        mark = "PASS" if ok else "WARN" if name == "cuda_device" else "FAIL"
        print(f"[{mark}] {name}: {detail}")
        if mark == "FAIL":
            failed = True
    return 1 if failed else 0


def _print_record_line(label: str, rec: dict[str, Any]) -> None:
    ppl = (rec.get("g0") or {}).get("ppl")
    ppl_str = f"{ppl:.2f}" if ppl is not None else "n/a"
    if rec.get("status") == "killed_g1_lite":
        gl = rec.get("g1_lite") or {}
        print(
            f"{label} | id={rec['genome_id']} | status=killed_g1_lite | L={rec['num_layers']} | "
            f"lite={gl.get('hits', 0)}/{gl.get('total', 0)} "
            f"(FIM={gl.get('fim_hits', 0)}/{gl.get('fim_total', 0)} "
            f"JSON={gl.get('json_hits', 0)}/{gl.get('json_total', 0)} "
            f"F={gl.get('formal_hits', 0)}/{gl.get('formal_total', 0)}) | "
            f"ppl={ppl_str} | {rec['tok_per_sec']:.1f} tok/s | vram={rec['peak_vram_mib']:.0f} MiB | "
            f"{rec['wall_ms'] / 1000.0:.1f}s | {gl.get('reason', '')}",
            flush=True,
        )
        return
    print(
        f"{label} | id={rec['genome_id']} | status={rec['status']} | L={rec['num_layers']} | "
        f"score={rec['score'] * 100:.1f}% (FIM={rec['fim_score'] * 100:.1f}% "
        f"JSON={rec['json_score'] * 100:.1f}% F={rec['formal_score'] * 100:.1f}%) | "
        f"ppl={ppl_str} | {rec['tok_per_sec']:.1f} tok/s | vram={rec['peak_vram_mib']:.0f} MiB | "
        f"{rec['wall_ms'] / 1000.0:.1f}s",
        flush=True,
    )


def _cmd_eval_base(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    parents, tok = load_parent_models(cfg, hf_cache_dir=args.hf_cache_dir)
    results = []
    for idx, p in enumerate(parents):
        bg = make_base_genome(
            idx,
            p.num_layers,
            cfg.genome.protected_head_layers,
            cfg.genome.protected_tail_layers,
            label=f"base_{p.role}",
        )
        rec = evaluate_genome_cascaded(
            parents,
            tok,
            bg,
            cfg,
            baseline_max_ppl=None,
            runtime_mode=args.mode,
            role_tag=f"base_{p.role}",
        )
        _print_record_line(f"[base {p.role}]", rec)
        results.append(rec)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved baseline evaluation to {out_path}")
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    parents, tok = load_parent_models(cfg, hf_cache_dir=args.hf_cache_dir)
    summary = run_evolution(
        parents,
        tok,
        cfg,
        output_dir=args.output_dir,
        resume=args.resume,
        max_mutants_override=args.max_mutants,
        max_wall_minutes_override=args.max_wall_minutes,
        runtime_mode=args.mode,
        progress_cb=_print_record_line,
    )
    print(json.dumps(
        {
            "stop_reason": summary["stop_reason"],
            "mutants_done": summary["mutants_done"],
            "total_records": summary["total_records"],
            "status_counts": summary["status_counts"],
            "pareto_count": summary["pareto_count"],
            "occupied_niches": summary["map_elites"]["occupied_count"],
            "best_elite": (
                {
                    "genome_id": summary["best_elite"]["genome_id"],
                    "score": summary["best_elite"]["score"],
                    "num_layers": summary["best_elite"]["num_layers"],
                    "tok_per_sec": summary["best_elite"]["tok_per_sec"],
                }
                if summary["best_elite"]
                else None
            ),
            "elapsed_wall_s": summary["elapsed_wall_s"],
        },
        indent=2,
    ))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    # Lazy import keeps g3_holdout strictly isolated from evolution/ and g0-g2.
    from franken_evo.gates.g3_holdout import evaluate_g3_holdout

    cfg = load_config(args.config)
    run_dir = Path(args.run_dir or cfg.evolution.output_dir)
    records = read_archive(run_dir / "archive.jsonl")
    if not records:
        print(f"No archive records found in {run_dir}", file=sys.stderr)
        return 1

    baselines = [r for r in records if r.get("role_tag", "").startswith("base_")]
    frontier = compute_pareto_frontier(records)
    base_ids = {r["genome_id"] for r in baselines}
    top_champions = [r for r in frontier if r["genome_id"] not in base_ids][: args.top_k]
    targets = baselines + top_champions

    parents, tok = load_parent_models(cfg, hf_cache_dir=args.hf_cache_dir)
    audit_results = []
    for rec in targets:
        g = Genome.model_validate(rec["genome"])
        with VirtualFrankenModel(
            parents=parents,
            genome=g,
            mode=args.mode or cfg.runtime.mode,
            vram_budget_mib=cfg.runtime.vram_budget_mib,
            vram_gc_threshold_mib=cfg.runtime.vram_gc_threshold_mib,
            layer_cache_budget_mib=cfg.runtime.layer_cache_budget_mib,
            pin_offloaded_layers=cfg.runtime.pin_offloaded_layers,
            allow_cpu_fallback=cfg.runtime.allow_cpu_fallback,
        ) as vm:
            g3 = evaluate_g3_holdout(
                vm,
                tok,
                seed=args.seed,
                max_new_tokens_fim=cfg.gates.max_new_tokens_g1_fim,
                max_new_tokens_json=cfg.gates.max_new_tokens_g1_json,
                max_new_tokens_formal=cfg.gates.max_new_tokens_g2,
                sandbox_timeout_s=cfg.gates.sandbox_timeout_s,
                batch_size=cfg.runtime.eval_batch_size,
            )
        entry = {
            "genome_id": rec["genome_id"],
            "role_tag": rec.get("role_tag", "mutant"),
            "mutation_op": rec.get("mutation_op", ""),
            "num_layers": rec["num_layers"],
            "evo_score": rec["score"],
            "evo_tok_per_sec": rec["tok_per_sec"],
            "g3_holdout": g3,
        }
        print(
            f"[G3 audit] {entry['role_tag']} id={entry['genome_id']} L={entry['num_layers']} | "
            f"evo={entry['evo_score'] * 100:.1f}% | holdout={g3['holdout_score'] * 100:.1f}% "
            f"(FIM={g3['fim_score'] * 100:.1f}% JSON={g3['json_score'] * 100:.1f}% "
            f"F={g3['formal_score'] * 100:.1f}%) | {g3['tok_per_sec']:.1f} tok/s",
            flush=True,
        )
        audit_results.append(entry)

    out_path = Path(args.output or (run_dir / "g3_audit.json"))
    out_path.write_text(json.dumps(audit_results, indent=2), encoding="utf-8")
    print(f"Saved G3 audit report to {out_path}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    run_dir = Path(args.run_dir or cfg.evolution.output_dir)
    records = read_archive(run_dir / "archive.jsonl")
    if args.genome_id:
        rec = next((r for r in records if r.get("genome_id") == args.genome_id), None)
        if rec is None:
            print(f"Genome '{args.genome_id}' not found in {run_dir}", file=sys.stderr)
            return 1
    else:
        evals = [r for r in records if r.get("status") == "evaluated"]
        if not evals:
            print(f"No evaluated genomes found in {run_dir}", file=sys.stderr)
            return 1
        rec = max(evals, key=lambda r: (float(r["score"]), float(r["tok_per_sec"])))

    genome = Genome.model_validate(rec["genome"])
    parents, tok = load_parent_models(cfg, hf_cache_dir=args.hf_cache_dir)
    out_dir = Path(args.output_dir or cfg.export.output_dir)
    export_genome_hf(
        parents=parents,
        tokenizer=tok,
        genome=genome,
        output_dir=out_dir,
        save_dtype=args.save_dtype,
        metrics=rec,
        gguf_quant=cfg.export.gguf_quant,
        continue_port=cfg.export.continue_port,
    )
    print(f"Exported genome {genome.genome_id} to {out_dir}")
    if args.verify:
        parity = verify_export_parity(parents, tok, genome, out_dir, atol=1e-4)
        print(json.dumps(parity, indent=2))
        if not parity["passed"]:
            return 1
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from franken_evo.web.server import create_app

    app = create_app(
        run_dir=args.run_dir,
        config_path=args.config,
        export_root=args.export_dir,
        hf_cache_dir=args.hf_cache_dir,
    )
    print(f"Serving franken-evo console on http://{args.host}:{args.port} (run_dir={args.run_dir})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="franken-evo",
        description="Zero-gradient evolutionary engine for Franken-models and recurrent depth",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Inspect GPU, CUDA, RAM, CPU, and Pascal sm_61 policies")
    p_probe.add_argument("--json", action="store_true", help="Output JSON instead of text")
    p_probe.add_argument("--vram-budget-mib", type=int, default=1600)
    p_probe.set_defaults(func=_cmd_probe)

    p_doc = sub.add_parser("doctor", help="Run environment and dependency checks")
    p_doc.add_argument("--config", type=str, default=None)
    p_doc.set_defaults(func=_cmd_doctor)

    p_base = sub.add_parser("eval-base", help="Evaluate baseline parent models on G0-G2")
    p_base.add_argument("--config", type=str, default="configs/gtx1050_qwen05b.yaml")
    p_base.add_argument("--mode", type=str, default=None)
    p_base.add_argument("--hf-cache-dir", type=str, default=None)
    p_base.add_argument("--output", type=str, default=None)
    p_base.set_defaults(func=_cmd_eval_base)

    p_evo = sub.add_parser("evolve", help="Run resumable MAP-Elites evolutionary campaign")
    p_evo.add_argument("--config", type=str, default="configs/gtx1050_qwen05b.yaml")
    p_evo.add_argument("--output-dir", "--run-dir", dest="output_dir", type=str, default=None)
    p_evo.add_argument("--resume", action="store_true", default=False)
    p_evo.add_argument("--max-mutants", type=int, default=None)
    p_evo.add_argument("--max-wall-minutes", type=float, default=None)
    p_evo.add_argument("--mode", type=str, default=None)
    p_evo.add_argument("--hf-cache-dir", type=str, default=None)
    p_evo.set_defaults(func=_cmd_evolve)

    p_aud = sub.add_parser("audit", help="Run blind G3 holdout audit on baselines and top elites")
    p_aud.add_argument("--config", type=str, default="configs/gtx1050_qwen05b.yaml")
    p_aud.add_argument("--run-dir", type=str, default=None)
    p_aud.add_argument("--top-k", type=int, default=5)
    p_aud.add_argument("--seed", type=int, default=2026)
    p_aud.add_argument("--mode", type=str, default=None)
    p_aud.add_argument("--hf-cache-dir", type=str, default=None)
    p_aud.add_argument("--output", type=str, default=None)
    p_aud.set_defaults(func=_cmd_audit)

    p_exp = sub.add_parser("export", help="Export genome to standard HF safetensors with alpha folding")
    p_exp.add_argument("--config", type=str, default="configs/gtx1050_qwen05b.yaml")
    p_exp.add_argument("--run-dir", type=str, default=None)
    p_exp.add_argument("--genome-id", type=str, default=None)
    p_exp.add_argument("--output-dir", type=str, default=None)
    p_exp.add_argument("--save-dtype", choices=["float32", "float16"], default="float32")
    p_exp.add_argument("--hf-cache-dir", type=str, default=None)
    p_exp.add_argument("--verify", action="store_true", default=False)
    p_exp.set_defaults(func=_cmd_export)

    p_srv = sub.add_parser("serve", help="Launch local FastAPI web console")
    p_srv.add_argument("--run-dir", type=str, default="runs/gtx1050_qwen05b")
    p_srv.add_argument("--config", type=str, default="configs/gtx1050_qwen05b.yaml")
    p_srv.add_argument("--export-dir", type=str, default=None)
    p_srv.add_argument("--hf-cache-dir", type=str, default=None)
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
