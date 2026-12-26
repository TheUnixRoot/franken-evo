"""G2 · Verifiable formal domains gate: Python unit tests, SQLite, Regex, and seeded parametric logic."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

from franken_evo.gates.g1_fim_json import CaseVerdict, _extra_eos_ids, format_instruct_prompt
from franken_evo.gates.sandbox import (
    run_python_sandbox,
    run_regex_sandbox,
    run_sqlite_sandbox,
)
from franken_evo.virtual_model import VirtualFrankenModel

FORMAL_STOP_STRINGS = ["<|endoftext|>", "<|im_end|>", "<|file_sep|>", "<|fim_pad|>"]


@dataclass
class G2Result:
    passed: int
    total: int
    by_category: dict[str, dict[str, int]] = field(default_factory=dict)
    cases: list[CaseVerdict] = field(default_factory=list)
    total_decode_ms: float = 0.0
    total_tokens: int = 0

    @property
    def score(self) -> float:
        return (self.passed / self.total) if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total": self.total,
            "score": round(self.score, 4),
            "by_category": self.by_category,
            "cases": [c.to_dict() for c in self.cases],
        }


def _strip_single_fence(text: str) -> str:
    raw = text.strip()
    m = re.match(r"^```[a-zA-Z0-9_+-]*\s*\n(.*?)\n```$", raw, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return raw


def materialize_parametric_case(case: dict[str, Any], seed: int) -> dict[str, Any]:
    """Deterministically instantiate a parametric arithmetic/logic task from a seed."""
    rng = random.Random(f"{seed}:{case['id']}:{case['template']}")
    tpl = case["template"]
    if tpl == "linear_arith":
        a = rng.randint(3, 19)
        b = rng.randint(4, 17)
        c = rng.randint(1, 25)
        ans = str((a * b) + c)
        prompt = f"Compute ({a} * {b}) + {c}. Return ONLY the integer, nothing else."
    elif tpl == "modulo_sum":
        a = rng.randint(20, 99)
        b = rng.randint(15, 89)
        m = rng.randint(5, 13)
        ans = str((a + b) % m)
        prompt = f"Compute ({a} + {b}) mod {m}. Return ONLY the integer, nothing else."
    elif tpl == "bool_logic":
        x = rng.choice([True, False])
        y = rng.choice([True, False])
        z = rng.choice([True, False])
        ans = str((x and (not y)) or z)
        prompt = (
            f"Evaluate Python expression `({x} and (not {y})) or {z}`. "
            "Return ONLY True or False."
        )
    elif tpl == "diff_squares":
        a = rng.randint(6, 20)
        b = rng.randint(1, a - 1)
        ans = str(a * a - b * b)
        prompt = f"Compute ({a}^2 - {b}^2). Return ONLY the integer, nothing else."
    elif tpl == "integer_div_rem":
        b = rng.randint(3, 12)
        a = rng.randint(25, 110)
        ans = str((a // b) + (a % b))
        prompt = f"Compute ({a} // {b}) + ({a} % {b}) in Python. Return ONLY the integer."
    else:
        raise ValueError(f"Unknown parametric template: {tpl!r}")

    out = dict(case)
    out["prompt"] = prompt
    out["expected_exact"] = ans
    out["reference_answer"] = ans
    return out


def verify_formal_case(
    case: dict[str, Any],
    output: str,
    timeout_s: float = 3.0,
) -> tuple[bool, str]:
    """Verify a G2 formal case deterministically."""
    cleaned = output
    for stop in FORMAL_STOP_STRINGS:
        pos = cleaned.find(stop)
        if pos != -1:
            cleaned = cleaned[:pos]
    cat = case["category"]

    if cat == "formal_python":
        code = _strip_single_fence(cleaned)
        if not code:
            return False, "empty_code"
        res = run_python_sandbox(code, case["tests"], timeout_s=timeout_s)
        return res.ok, "ok" if res.ok else res.error

    if cat == "formal_sqlite":
        sql = _strip_single_fence(cleaned)
        if not sql:
            return False, "empty_sql"
        res = run_sqlite_sandbox(
            case["setup_sql"],
            sql,
            case["expected_rows"],
            timeout_s=timeout_s,
        )
        return res.ok, "ok" if res.ok else res.error

    if cat == "formal_regex":
        pat = cleaned.strip()
        if not pat or "```" in pat or "\n" in pat:
            return False, "invalid_regex_format"
        res = run_regex_sandbox(
            pat,
            case["positives"],
            case["negatives"],
            timeout_s=min(timeout_s, 1.5),
        )
        return res.ok, "ok" if res.ok else res.error

    if cat == "formal_parametric":
        ans = cleaned.strip()
        if not ans:
            return False, "empty_answer"
        expected = str(case["expected_exact"]).strip()
        if ans == expected:
            return True, "ok"
        return False, f"expected={expected!r}, got={ans!r}"

    return False, f"unknown_category:{cat}"


def evaluate_g2(
    model: VirtualFrankenModel,
    tokenizer: Any,
    cases: list[dict[str, Any]],
    seed: int = 42,
    max_new_tokens: int = 128,
    sandbox_timeout_s: float = 3.0,
    batch_size: int = 1,
) -> G2Result:
    """Evaluate all G2 formal cases using greedy decode (optionally batched)."""
    eos_ids = _extra_eos_ids(tokenizer)
    verdicts: list[CaseVerdict] = []
    by_cat: dict[str, dict[str, int]] = {}
    passed = 0
    total = 0
    total_decode_ms = 0.0
    total_tokens = 0
    bsz = max(1, int(batch_size))

    # Split parametric (16 tokens) from longer formal tasks so batching stays tight.
    short_cases: list[tuple[str, dict[str, Any]]] = []
    long_cases: list[tuple[str, dict[str, Any]]] = []
    for raw_case in cases:
        cat = raw_case["category"]
        if not cat.startswith("formal_"):
            continue
        case = (
            materialize_parametric_case(raw_case, seed=seed)
            if cat == "formal_parametric"
            else raw_case
        )
        prompt = format_instruct_prompt(tokenizer, case["prompt"])
        if cat == "formal_parametric":
            short_cases.append((prompt, case))
        else:
            long_cases.append((prompt, case))

    for group, tok_limit in ((long_cases, max_new_tokens), (short_cases, 16)):
        group.sort(key=lambda x: len(x[0]))
        for start in range(0, len(group), bsz):
            chunk = group[start : start + bsz]
            gens = model.generate_greedy_batch(
                tokenizer,
                [p for p, _ in chunk],
                max_new_tokens=tok_limit,
                stop_strings=FORMAL_STOP_STRINGS,
                stop_token_ids=eos_ids,
            )
            for (_p, case), gen in zip(chunk, gens, strict=True):
                cat = case["category"]
                total += 1
                by_cat.setdefault(cat, {"passed": 0, "total": 0})
                by_cat[cat]["total"] += 1
                ok, reason = verify_formal_case(case, gen.text, timeout_s=sandbox_timeout_s)
                if ok:
                    passed += 1
                    by_cat[cat]["passed"] += 1
                total_decode_ms += gen.decode_ms
                total_tokens += gen.num_generated_tokens
                verdicts.append(
                    CaseVerdict(
                        case_id=case["id"],
                        category=cat,
                        passed=ok,
                        reason=reason,
                        output=gen.text,
                        tok_per_sec=gen.tok_per_sec,
                        num_tokens=gen.num_generated_tokens,
                    )
                )

    return G2Result(
        passed=passed,
        total=total,
        by_category=by_cat,
        cases=verdicts,
        total_decode_ms=total_decode_ms,
        total_tokens=total_tokens,
    )
