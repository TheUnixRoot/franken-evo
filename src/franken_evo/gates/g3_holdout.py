"""G3 · Blind holdout audit module. STRICTLY ISOLATED from evolution/ and g0/g1/g2."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from franken_evo.gates.g1_fim_json import evaluate_g1
from franken_evo.gates.g2_formal import evaluate_g2
from franken_evo.virtual_model import VirtualFrankenModel

_HOLDOUT_PATH = Path(__file__).resolve().parent / "datasets" / "holdout_suite.json"


def load_holdout_suite(path: Path | None = None) -> dict[str, Any]:
    target = path or _HOLDOUT_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def evaluate_g3_holdout(
    model: VirtualFrankenModel,
    tokenizer: Any,
    seed: int = 2026,
    max_new_tokens_fim: int = 96,
    max_new_tokens_json: int = 160,
    max_new_tokens_formal: int = 128,
    sandbox_timeout_s: float = 3.0,
    suite_path: Path | None = None,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Run blind holdout evaluation across FIM, JSON/Tools, and Formal categories."""
    t0 = time.perf_counter()
    suite = load_holdout_suite(suite_path)
    cases = suite["cases"]

    g1_cases = [c for c in cases if c["category"] in ("fim", "json")]
    g2_cases = [c for c in cases if c["category"].startswith("formal_")]

    g1_res = evaluate_g1(
        model,
        tokenizer,
        g1_cases,
        max_new_tokens_fim=max_new_tokens_fim,
        max_new_tokens_json=max_new_tokens_json,
        sandbox_timeout_s=sandbox_timeout_s,
        batch_size=batch_size,
    )
    g2_res = evaluate_g2(
        model,
        tokenizer,
        g2_cases,
        seed=seed,
        max_new_tokens=max_new_tokens_formal,
        sandbox_timeout_s=sandbox_timeout_s,
        batch_size=batch_size,
    )

    total_passed = g1_res.fim_passed + g1_res.json_passed + g2_res.passed
    total_cases = g1_res.fim_total + g1_res.json_total + g2_res.total
    total_tokens = g1_res.total_tokens + g2_res.total_tokens
    total_decode_ms = g1_res.total_decode_ms + g2_res.total_decode_ms
    tok_per_sec = (total_tokens / (total_decode_ms / 1000.0)) if total_decode_ms > 0 else 0.0

    return {
        "suite_name": suite["suite_name"],
        "total_passed": total_passed,
        "total_cases": total_cases,
        "holdout_score": round(total_passed / total_cases, 4) if total_cases else 0.0,
        "fim_passed": g1_res.fim_passed,
        "fim_total": g1_res.fim_total,
        "fim_score": round(g1_res.fim_score, 4),
        "json_passed": g1_res.json_passed,
        "json_total": g1_res.json_total,
        "json_score": round(g1_res.json_score, 4),
        "formal_passed": g2_res.passed,
        "formal_total": g2_res.total,
        "formal_score": round(g2_res.score, 4),
        "formal_by_category": g2_res.by_category,
        "tok_per_sec": round(tok_per_sec, 2),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "cases": [c.to_dict() for c in g1_res.cases] + [c.to_dict() for c in g2_res.cases],
    }
