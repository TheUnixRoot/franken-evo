"""G1 · Native Qwen2.5 FIM autocomplete + strict JSON Schema / tool-calling gate."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from franken_evo.gates.sandbox import run_python_sandbox, run_sqlite_sandbox
from franken_evo.virtual_model import VirtualFrankenModel, resolve_stop_token_ids

FIM_STOP_STRINGS = [
    "<|endoftext|>",
    "<|file_sep|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
    "<|fim_pad|>",
    "<|im_end|>",
]

JSON_STOP_STRINGS = ["<|endoftext|>", "<|im_end|>", "<|file_sep|>", "<|fim_pad|>"]

DEFAULT_FORMAL_SYSTEM_PROMPT = (
    "You are a precise coding assistant. "
    "Follow output format instructions strictly with no extra prose."
)

STRICT_JSON_SYSTEM_PROMPT = (
    "You are a raw JSON generator API. Output ONLY valid JSON starting "
    "immediately with { or [. Do NOT use markdown code fences (```) or any text."
)


@dataclass
class CaseVerdict:
    case_id: str
    category: str
    passed: bool
    reason: str
    output: str
    tok_per_sec: float = 0.0
    num_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case_id,
            "category": self.category,
            "passed": self.passed,
            "reason": self.reason,
            "output": self.output[:400],
            "tok_per_sec": round(self.tok_per_sec, 2),
            "num_tokens": self.num_tokens,
        }


@dataclass
class G1Result:
    fim_passed: int
    fim_total: int
    json_passed: int
    json_total: int
    cases: list[CaseVerdict] = field(default_factory=list)
    total_decode_ms: float = 0.0
    total_tokens: int = 0

    @property
    def fim_score(self) -> float:
        return (self.fim_passed / self.fim_total) if self.fim_total else 0.0

    @property
    def json_score(self) -> float:
        return (self.json_passed / self.json_total) if self.json_total else 0.0

    @property
    def score(self) -> float:
        total = self.fim_total + self.json_total
        return ((self.fim_passed + self.json_passed) / total) if total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "fim_passed": self.fim_passed,
            "fim_total": self.fim_total,
            "fim_score": round(self.fim_score, 4),
            "json_passed": self.json_passed,
            "json_total": self.json_total,
            "json_score": round(self.json_score, 4),
            "score": round(self.score, 4),
            "cases": [c.to_dict() for c in self.cases],
        }


def format_instruct_prompt(
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str = DEFAULT_FORMAL_SYSTEM_PROMPT,
) -> str:
    """Apply tokenizer chat template for instruct models; fall back to raw prompt in CI.

    For Qwen3 templates that expose `enable_thinking`, disables `<think>...</think>` blocks
    so strict JSON/code/formal gates start directly with the answer.
    """
    chat_tpl = getattr(tokenizer, "chat_template", None)
    if hasattr(tokenizer, "apply_chat_template") and chat_tpl:
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if "enable_thinking" in str(chat_tpl):
            kwargs["enable_thinking"] = False
        return str(
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                **kwargs,
            )
        )
    return user_prompt


def build_fim_prompt(case: dict[str, Any]) -> str:
    return f"<|fim_prefix|>{case['prefix']}<|fim_suffix|>{case['suffix']}<|fim_middle|>"


def trim_fim_completion(
    completion: str,
    prefix: str = "",
    suffix: str = "",
    language: str = "",
) -> str:
    """Deterministically trim FIM control tokens, duplicated prefix indent, and literal suffix overlap."""
    cleaned = completion
    for stop in FIM_STOP_STRINGS:
        pos = cleaned.find(stop)
        if pos != -1:
            cleaned = cleaned[:pos]

    if not cleaned:
        return ""

    # 1) Strip single duplicated trailing horizontal indent from prefix (e.g. "\n    " + "    return").
    if prefix:
        last_nl = prefix.rfind("\n")
        trailing = prefix[last_nl + 1 :] if last_nl != -1 else ""
        if trailing and set(trailing) <= {" ", "\t"} and cleaned.startswith(trailing):
            rest = cleaned[len(trailing) :]
            if rest and rest[0] not in (" ", "\t", "\r", "\n"):
                cleaned = rest

    # 2) Trim literal reproduction of the start of `suffix` (classic FIM duplication bug).
    if suffix:
        # 2a) Inline suffix anchor on the first line (e.g. " AS total_sal FROM...", " ORDER BY...", " build/output").
        suf_lines = suffix.splitlines()
        if suf_lines:
            first_raw = suf_lines[0]
            first_anchor = first_raw.strip()
            if len(first_anchor) >= 3:
                # Prefer matching with leading whitespace if present, else stripped anchor.
                match_idx = cleaned.find(first_raw.rstrip()) if first_raw.rstrip().strip() else -1
                if match_idx == -1:
                    match_idx = cleaned.find(first_anchor)
                if match_idx != -1:
                    cleaned = cleaned[:match_idx]

        # 2b) Multiline suffix start: cut before any generated line repeating the first non-empty suffix line.
        first_nonempty = next((ln for ln in suf_lines if ln.strip()), None)
        if first_nonempty is not None:
            target = first_nonempty.strip()
            lines = cleaned.splitlines(keepends=True)
            acc: list[str] = []
            for idx, ln in enumerate(lines):
                if idx > 0 and ln.strip() == target:
                    break
                if idx == 0 and target == ln.strip() and len(target) >= 3:
                    break
                acc.append(ln)
            cleaned = "".join(acc)

    # 3) For SQL clause FIM where suffix ends the statement with ';', stop cleanly at the first ';'.
    if language == "sql" and ";" in suffix and ";" in cleaned:
        cleaned = cleaned[: cleaned.find(";")]

    # Strip trailing newlines only; preserve meaningful leading indentation for Python.
    return cleaned.rstrip("\r\n")


def _balanced_delimiters(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    in_str: str | None = None
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
        elif ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return not stack


def verify_fim_case(
    case: dict[str, Any],
    completion: str,
    timeout_s: float = 3.0,
) -> tuple[bool, str]:
    """Verify a FIM completion by reconstructing prefix + trimmed_completion + suffix."""
    cleaned = trim_fim_completion(
        completion,
        prefix=case.get("prefix", ""),
        suffix=case.get("suffix", ""),
        language=case.get("language", ""),
    )
    if not cleaned.strip():
        return False, "empty_completion"
    reconstructed = f"{case['prefix']}{cleaned}{case['suffix']}"
    verifier = case["verifier"]

    if verifier == "exec_python":
        res = run_python_sandbox(reconstructed, case["tests"], timeout_s=timeout_s)
        return res.ok, "ok" if res.ok else res.error

    if verifier == "exec_sqlite":
        res = run_sqlite_sandbox(
            case["setup_sql"],
            reconstructed,
            case["expected_rows"],
            timeout_s=timeout_s,
        )
        return res.ok, "ok" if res.ok else res.error

    if verifier == "syntax_assert":
        for pat in case.get("must_not_match", []):
            if re.search(pat, cleaned, flags=re.MULTILINE):
                return False, f"forbidden_pattern:{pat}"
        for pat in case.get("must_match_all", []):
            if not re.search(pat, cleaned, flags=re.MULTILINE):
                return False, f"missing_pattern:{pat}"
        if case.get("require_balanced_braces", False) and not _balanced_delimiters(reconstructed):
            return False, "unbalanced_delimiters"
        return True, "ok"

    return False, f"unknown_verifier:{verifier}"


def verify_json_case(case: dict[str, Any], output: str) -> tuple[bool, str]:
    """Strictly validate raw JSON output against schema with zero markdown/prose tolerance."""
    raw = output
    for stop in JSON_STOP_STRINGS:
        pos = raw.find(stop)
        if pos != -1:
            raw = raw[:pos]
    raw = raw.strip()
    if not raw:
        return False, "empty_output"
    if "```" in raw:
        return False, "markdown_fence_forbidden"
    if raw[0] not in "{[":
        return False, "leading_prose_forbidden"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f"invalid_json:{exc.msg}"

    schema = case["schema"]
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
    if errors:
        return False, f"schema_error:{errors[0].message}"
    return True, "ok"


def _extra_eos_ids(tokenizer: Any) -> list[int]:
    return resolve_stop_token_ids(tokenizer)


def evaluate_g1(
    model: VirtualFrankenModel,
    tokenizer: Any,
    cases: list[dict[str, Any]],
    max_new_tokens_fim: int = 96,
    max_new_tokens_json: int = 160,
    sandbox_timeout_s: float = 3.0,
    batch_size: int = 1,
) -> G1Result:
    """Evaluate all G1 FIM and JSON/Tool-Calling cases using greedy decode (optionally batched)."""
    eos_ids = _extra_eos_ids(tokenizer)
    verdicts: list[CaseVerdict] = []
    fim_passed = fim_total = json_passed = json_total = 0
    total_decode_ms = 0.0
    total_tokens = 0
    bsz = max(1, int(batch_size))

    fim_cases = [c for c in cases if c["category"] == "fim"]
    json_cases = [c for c in cases if c["category"] == "json"]

    # Sort by prompt length within each category to minimize left padding.
    fim_pairs = sorted(
        [(build_fim_prompt(c), c) for c in fim_cases],
        key=lambda x: len(x[0]),
    )
    for start in range(0, len(fim_pairs), bsz):
        chunk = fim_pairs[start : start + bsz]
        prompts = [p for p, _ in chunk]
        gens = model.generate_greedy_batch(
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens_fim,
            stop_strings=FIM_STOP_STRINGS,
            stop_token_ids=eos_ids,
        )
        # Note: decode_ms returned per row in batched mode is batch_decode_ms / len(chunk),
        # so summing across rows accurately equals total batch wall decode time.
        for (_p, case), gen in zip(chunk, gens, strict=True):
            fim_total += 1
            ok, reason = verify_fim_case(case, gen.text, timeout_s=sandbox_timeout_s)
            if ok:
                fim_passed += 1
            total_decode_ms += gen.decode_ms
            total_tokens += gen.num_generated_tokens
            verdicts.append(
                CaseVerdict(
                    case_id=case["id"],
                    category="fim",
                    passed=ok,
                    reason=reason,
                    output=gen.text,
                    tok_per_sec=gen.tok_per_sec,
                    num_tokens=gen.num_generated_tokens,
                )
            )

    json_pairs = sorted(
        [
            (
                format_instruct_prompt(
                    tokenizer,
                    c["prompt"],
                    system_prompt=STRICT_JSON_SYSTEM_PROMPT,
                ),
                c,
            )
            for c in json_cases
        ],
        key=lambda x: len(x[0]),
    )
    for start in range(0, len(json_pairs), bsz):
        chunk = json_pairs[start : start + bsz]
        prompts = [p for p, _ in chunk]
        gens = model.generate_greedy_batch(
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens_json,
            stop_strings=JSON_STOP_STRINGS,
            stop_token_ids=eos_ids,
        )
        for (_p, case), gen in zip(chunk, gens, strict=True):
            json_total += 1
            ok, reason = verify_json_case(case, gen.text)
            if ok:
                json_passed += 1
            total_decode_ms += gen.decode_ms
            total_tokens += gen.num_generated_tokens
            verdicts.append(
                CaseVerdict(
                    case_id=case["id"],
                    category="json",
                    passed=ok,
                    reason=reason,
                    output=gen.text,
                    tok_per_sec=gen.tok_per_sec,
                    num_tokens=gen.num_generated_tokens,
                )
            )

    return G1Result(
        fim_passed=fim_passed,
        fim_total=fim_total,
        json_passed=json_passed,
        json_total=json_total,
        cases=verdicts,
        total_decode_ms=total_decode_ms,
        total_tokens=total_tokens,
    )
