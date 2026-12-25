"""H2 tests: 100% reference answers pass, garbage gets 0%, sandbox security, and G3 AST isolation."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from franken_evo.gates.g0_sanity import compute_repeated_ngram_ratio
from franken_evo.gates.g1_fim_json import verify_fim_case, verify_json_case
from franken_evo.gates.g2_formal import materialize_parametric_case, verify_formal_case
from franken_evo.gates.g3_holdout import load_holdout_suite
from franken_evo.gates.runner import load_evolution_suite
from franken_evo.gates.sandbox import run_python_sandbox, run_regex_sandbox, run_sqlite_sandbox

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "franken_evo"


def _verify_case(case: dict, answer: str) -> tuple[bool, str]:
    cat = case["category"]
    if cat == "fim":
        return verify_fim_case(case, answer, timeout_s=3.0)
    if cat == "json":
        return verify_json_case(case, answer)
    if cat.startswith("formal_"):
        if cat == "formal_parametric":
            case = materialize_parametric_case(case, seed=42)
            if answer == "PARAMETRIC":
                answer = case["reference_answer"]
        return verify_formal_case(case, answer, timeout_s=3.0)
    raise AssertionError(f"Unknown category: {cat}")


def test_evolution_suite_size_and_reference_answers() -> None:
    suite = load_evolution_suite("default")
    cases = suite["cases"]
    fim_count = sum(1 for c in cases if c["category"] == "fim")
    json_count = sum(1 for c in cases if c["category"] == "json")
    formal_count = sum(1 for c in cases if c["category"].startswith("formal_"))
    assert len(cases) >= 80
    assert fim_count >= 35
    assert json_count >= 25
    assert formal_count >= 20

    failures = []
    for case in cases:
        ok, reason = _verify_case(case, case["reference_answer"])
        if not ok:
            failures.append((case["id"], reason))
        # Empty and garbage must score 0%
        ok_empty, _ = _verify_case(case, "")
        ok_junk, _ = _verify_case(case, "```junk``` hello world 9999999")
        assert not ok_empty, f"{case['id']} accepted empty output!"
        assert not ok_junk, f"{case['id']} accepted garbage output!"

    assert not failures, f"Evolution suite reference failures: {failures}"


def test_holdout_suite_size_disjoint_and_reference_answers() -> None:
    evo = load_evolution_suite("default")
    ho = load_holdout_suite()
    assert len(ho["cases"]) >= 40

    evo_ids = {c["id"] for c in evo["cases"]}
    ho_ids = {c["id"] for c in ho["cases"]}
    assert evo_ids.isdisjoint(ho_ids)

    def _key(c: dict) -> str:
        if "prompt" in c:
            return c["prompt"]
        if "template" in c:
            return f"template:{c['template']}"
        return c.get("prefix", "") + "|" + c.get("suffix", "")

    evo_prompts = {_key(c) for c in evo["cases"]}
    ho_prompts = {_key(c) for c in ho["cases"]}
    assert evo_prompts.isdisjoint(ho_prompts)

    failures = []
    for case in ho["cases"]:
        ok, reason = _verify_case(case, case["reference_answer"])
        if not ok:
            failures.append((case["id"], reason))
        ok_empty, _ = _verify_case(case, "")
        ok_junk, _ = _verify_case(case, "not valid at all {{{}}}")
        assert not ok_empty, f"{case['id']} accepted empty output!"
        assert not ok_junk, f"{case['id']} accepted garbage output!"

    assert not failures, f"Holdout suite reference failures: {failures}"


def test_json_gate_forbids_markdown_fences_and_extra_prose() -> None:
    case = {
        "id": "t_json",
        "category": "json",
        "schema": {
            "type": "object",
            "required": ["a"],
            "additionalProperties": False,
            "properties": {"a": {"type": "integer", "const": 1}},
        },
    }
    assert verify_json_case(case, '{"a": 1}')[0] is True
    assert verify_json_case(case, '```json\n{"a": 1}\n```')[0] is False
    assert verify_json_case(case, 'Here is the JSON: {"a": 1}')[0] is False
    assert verify_json_case(case, '{"a": true}')[0] is False
    assert verify_json_case(case, '{"a": 1, "b": 2}')[0] is False


def test_sandbox_timeout_syntax_exception_and_safety() -> None:
    # Infinite loop timeout
    r_timeout = run_python_sandbox("while True:\n    pass\n", "", timeout_s=0.4)
    assert r_timeout.ok is False and r_timeout.timed_out is True

    # Syntax error
    r_syn = run_python_sandbox("def bad(:", "", timeout_s=1.0)
    assert r_syn.ok is False and "SyntaxError" in r_syn.error

    # Runtime exception
    r_exc = run_python_sandbox("def f(): return 1 / 0", "f()", timeout_s=1.0)
    assert r_exc.ok is False and not r_exc.timed_out

    # Dangerous import blocked before execution
    r_sec = run_python_sandbox("import os\nos.listdir('.')", "", timeout_s=1.0)
    assert r_sec.ok is False and "Forbidden import" in r_sec.error

    # SQLite rejects multi-statement / write queries
    r_sql_bad = run_sqlite_sandbox(
        "CREATE TABLE t (x INT);",
        "DROP TABLE t;",
        [],
        timeout_s=1.0,
    )
    assert r_sql_bad.ok is False

    # Regex rejects bad pattern cleanly
    r_rx = run_regex_sandbox("[unclosed", ["a"], ["b"], timeout_s=1.0)
    assert r_rx.ok is False


def test_ast_isolation_of_g3_holdout() -> None:
    forbidden_targets: list[Path] = []
    evo_dir = SRC_ROOT / "evolution"
    if evo_dir.exists():
        forbidden_targets.extend(evo_dir.rglob("*.py"))
    for gate_file in ("g0_sanity.py", "g1_fim_json.py", "g2_formal.py", "runner.py"):
        p = SRC_ROOT / "gates" / gate_file
        if p.exists():
            forbidden_targets.append(p)

    violations: list[str] = []
    for path in forbidden_targets:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "g3_holdout" in alias.name:
                        violations.append(f"{path.name}: imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and "g3_holdout" in node.module:
                    violations.append(f"{path.name}: from {node.module} import ...")
                for alias in node.names:
                    if "g3_holdout" in alias.name:
                        violations.append(f"{path.name}: imports {alias.name}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "holdout_suite.json" in node.value or "g3_holdout" in node.value:
                    violations.append(f"{path.name}: references literal {node.value!r}")

    assert not violations, f"G3 holdout isolation violated: {violations}"


def test_ngram_repetition_detector() -> None:
    assert compute_repeated_ngram_ratio([1, 2, 3, 4, 5, 6, 7, 8], n=4) == 0.0
    rep = compute_repeated_ngram_ratio([1, 2, 3, 4] * 6, n=4)
    assert rep > 0.7
    # Ensure evolution suite JSON parses cleanly
    raw = json.dumps(load_evolution_suite("default"))
    assert "evolution_suite" in raw
