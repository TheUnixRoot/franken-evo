"""G0 · Fast sanity gate: NaN/Inf check, perplexity ceiling, and n-gram repetition collapse."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from franken_evo.virtual_model import VirtualFrankenModel, resolve_stop_token_ids


@dataclass
class G0Result:
    passed: bool
    reason: str
    ppl: float
    ppl_ratio: float | None
    repeated_ngram_ratio: float
    has_nonfinite: bool
    sample_output: str
    tok_per_sec: float
    peak_vram_mib: float
    wall_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "ppl": round(self.ppl, 4) if math.isfinite(self.ppl) else None,
            "ppl_ratio": round(self.ppl_ratio, 4) if self.ppl_ratio is not None and math.isfinite(self.ppl_ratio) else None,
            "repeated_ngram_ratio": round(self.repeated_ngram_ratio, 4),
            "has_nonfinite": self.has_nonfinite,
            "sample_output": self.sample_output[:300],
            "tok_per_sec": round(self.tok_per_sec, 2),
            "peak_vram_mib": round(self.peak_vram_mib, 2),
            "wall_ms": round(self.wall_ms, 2),
        }


def compute_repeated_ngram_ratio(tokens: list[int], n: int = 4) -> float:
    """Fraction of n-grams that are duplicates of an earlier n-gram."""
    if n <= 0 or len(tokens) < n:
        return 0.0
    total = len(tokens) - n + 1
    seen: set[tuple[int, ...]] = set()
    repeats = 0
    for i in range(total):
        gram = tuple(tokens[i : i + n])
        if gram in seen:
            repeats += 1
        else:
            seen.add(gram)
    return repeats / float(total)


def evaluate_g0(
    model: VirtualFrankenModel,
    tokenizer: Any,
    ppl_text: str,
    gen_prompt: str,
    baseline_max_ppl: float | None = None,
    ppl_max_ratio: float = 1.45,
    ngram_size: int = 4,
    max_repeated_ngram_ratio: float = 0.35,
    max_new_tokens: int = 48,
    max_ppl_chars: int = 1200,
) -> G0Result:
    """Run G0 sanity checks on a materialized VirtualFrankenModel."""
    import time

    t0 = time.perf_counter()
    clipped_text = ppl_text[:max_ppl_chars]
    ppl_ids = tokenizer.encode(clipped_text, add_special_tokens=False)
    if len(ppl_ids) < 2:
        ppl_ids = [1, 2, 3, 4]
    ids_tensor = torch.tensor([ppl_ids], dtype=torch.long)

    try:
        ppl = model.compute_perplexity(ids_tensor, chunk_tokens=64)
    except FloatingPointError:
        return G0Result(
            passed=False,
            reason="nonfinite_logits_ppl",
            ppl=float("inf"),
            ppl_ratio=None,
            repeated_ngram_ratio=0.0,
            has_nonfinite=True,
            sample_output="",
            tok_per_sec=0.0,
            peak_vram_mib=0.0,
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    if not math.isfinite(ppl):
        return G0Result(
            passed=False,
            reason="nonfinite_ppl",
            ppl=ppl,
            ppl_ratio=None,
            repeated_ngram_ratio=0.0,
            has_nonfinite=True,
            sample_output="",
            tok_per_sec=0.0,
            peak_vram_mib=0.0,
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    ppl_ratio: float | None = None
    if baseline_max_ppl is not None and baseline_max_ppl > 0.0 and math.isfinite(baseline_max_ppl):
        ppl_ratio = ppl / baseline_max_ppl
        if ppl_ratio > ppl_max_ratio:
            return G0Result(
                passed=False,
                reason=f"ppl_exceeded ({ppl:.2f} > {baseline_max_ppl * ppl_max_ratio:.2f})",
                ppl=ppl,
                ppl_ratio=ppl_ratio,
                repeated_ngram_ratio=0.0,
                has_nonfinite=False,
                sample_output="",
                tok_per_sec=0.0,
                peak_vram_mib=0.0,
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

    try:
        gen = model.generate_greedy(
            tokenizer,
            gen_prompt,
            max_new_tokens=max_new_tokens,
            stop_strings=["<|endoftext|>", "<|im_end|>", "<|file_sep|>", "<|fim_pad|>"],
            stop_token_ids=resolve_stop_token_ids(tokenizer),
        )
    except FloatingPointError:
        return G0Result(
            passed=False,
            reason="nonfinite_logits_gen",
            ppl=ppl,
            ppl_ratio=ppl_ratio,
            repeated_ngram_ratio=0.0,
            has_nonfinite=True,
            sample_output="",
            tok_per_sec=0.0,
            peak_vram_mib=0.0,
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    rep_ratio = compute_repeated_ngram_ratio(gen.token_ids, n=ngram_size)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if rep_ratio > max_repeated_ngram_ratio:
        return G0Result(
            passed=False,
            reason=f"ngram_collapse ({rep_ratio:.3f} > {max_repeated_ngram_ratio:.3f})",
            ppl=ppl,
            ppl_ratio=ppl_ratio,
            repeated_ngram_ratio=rep_ratio,
            has_nonfinite=False,
            sample_output=gen.text,
            tok_per_sec=gen.tok_per_sec,
            peak_vram_mib=gen.peak_vram_mib,
            wall_ms=round(wall_ms, 2),
        )

    return G0Result(
        passed=True,
        reason="ok",
        ppl=ppl,
        ppl_ratio=ppl_ratio,
        repeated_ngram_ratio=rep_ratio,
        has_nonfinite=False,
        sample_output=gen.text,
        tok_per_sec=gen.tok_per_sec,
        peak_vram_mib=gen.peak_vram_mib,
        wall_ms=round(wall_ms, 2),
    )
