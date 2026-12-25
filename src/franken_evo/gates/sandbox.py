"""Isolated subprocess sandbox for executing untrusted Python, SQLite, and Regex tests."""

from __future__ import annotations

import ast
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_OUTPUT_BYTES = 8192

FORBIDDEN_PYTHON_IMPORTS = frozenset(
    {
        "builtins",
        "codecs",
        "ctypes",
        "fcntl",
        "gc",
        "http",
        "importlib",
        "inspect",
        "marshal",
        "multiprocessing",
        "os",
        "pathlib",
        "pickle",
        "pty",
        "resource",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "urllib",
        "webbrowser",
    }
)

FORBIDDEN_PYTHON_CALLS = frozenset({"eval", "exec", "open", "__import__", "compile", "input"})


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    timed_out: bool
    exit_code: int
    stdout: str
    stderr: str
    elapsed_ms: float
    error: str = ""


def check_python_safety(code: str) -> str | None:
    """Static AST screening against dangerous imports/calls before running in subprocess."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_PYTHON_IMPORTS:
                    return f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_PYTHON_IMPORTS:
                    return f"Forbidden import from: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_PYTHON_CALLS:
                return f"Forbidden call: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in {
                "system",
                "popen",
                "remove",
                "unlink",
                "rmdir",
                "rmtree",
            }:
                return f"Forbidden attribute call: {node.func.attr}"
    return None


def _truncate(text: str, limit: int = MAX_OUTPUT_BYTES) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def run_python_sandbox(
    candidate_code: str,
    test_code: str,
    timeout_s: float = 3.0,
) -> SandboxResult:
    """Execute candidate Python code plus hidden unit tests in an isolated subprocess."""
    t0 = time.perf_counter()
    safety_err = check_python_safety(candidate_code)
    if safety_err is not None:
        return SandboxResult(
            ok=False,
            timed_out=False,
            exit_code=-1,
            stdout="",
            stderr=safety_err,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error=safety_err,
        )

    full_source = f"{candidate_code.rstrip()}\n\n# --- verification tests ---\n{test_code}\n"
    try:
        ast.parse(full_source)
    except SyntaxError as exc:
        msg = f"SyntaxError: {exc.msg} (line {exc.lineno})"
        return SandboxResult(
            ok=False,
            timed_out=False,
            exit_code=-1,
            stdout="",
            stderr=msg,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error=msg,
        )

    effective_timeout = max(0.1, min(float(timeout_s), 3.0))
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    with tempfile.TemporaryDirectory(prefix="franken_sb_") as tmpdir:
        script_path = Path(tmpdir) / "run_case.py"
        script_path.write_text(full_source, encoding="utf-8")
        env = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TEMP": tmpdir,
            "TMP": tmpdir,
        }
        if os.name == "nt" and "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        proc = subprocess.Popen(
            [sys.executable, "-I", str(script_path)],
            cwd=tmpdir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        try:
            stdout, stderr = proc.communicate(timeout=effective_timeout)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ok = proc.returncode == 0
            return SandboxResult(
                ok=ok,
                timed_out=False,
                exit_code=int(proc.returncode),
                stdout=_truncate(stdout),
                stderr=_truncate(stderr),
                elapsed_ms=round(elapsed_ms, 2),
                error="" if ok else _truncate(stderr.strip() or f"exit_code={proc.returncode}"),
            )
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                stdout, stderr = proc.communicate(timeout=1.0)
            except Exception:
                stdout, stderr = "", ""
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SandboxResult(
                ok=False,
                timed_out=True,
                exit_code=-9,
                stdout=_truncate(stdout),
                stderr=_truncate(stderr),
                elapsed_ms=round(elapsed_ms, 2),
                error=f"Timeout after {effective_timeout:.2f}s",
            )


def _rows_equal(actual: list[list[Any]], expected: list[list[Any]]) -> bool:
    if len(actual) != len(expected):
        return False
    for r_act, r_exp in zip(actual, expected, strict=True):
        if len(r_act) != len(r_exp):
            return False
        for a, e in zip(r_act, r_exp, strict=True):
            if isinstance(a, (int, float)) and isinstance(e, (int, float)) and not isinstance(a, bool):
                if abs(float(a) - float(e)) > 1e-6:
                    return False
            elif a != e:
                return False
    return True


def run_sqlite_sandbox(
    setup_sql: str,
    candidate_sql: str,
    expected_rows: list[list[Any]],
    timeout_s: float = 2.0,
) -> SandboxResult:
    """Execute a read-only SQLite query in an isolated subprocess against an in-memory DB."""
    t0 = time.perf_counter()
    cleaned = candidate_sql.strip()
    if not cleaned:
        return SandboxResult(False, False, -1, "", "Empty SQL", 0.0, "Empty SQL")
    upper = cleaned.upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        return SandboxResult(
            False, False, -1, "", "Only SELECT/WITH queries allowed", 0.0, "Non-SELECT SQL"
        )
    if "LOAD_EXTENSION" in upper:
        return SandboxResult(
            False, False, -1, "", "load_extension is forbidden", 0.0, "Forbidden SQL function"
        )
    # Disallow multiple statements beyond optional trailing semicolon.
    stripped_semi = cleaned.rstrip(";").strip()
    if ";" in stripped_semi:
        return SandboxResult(
            False, False, -1, "", "Multiple SQL statements forbidden", 0.0, "Multiple statements"
        )

    worker = (
        "import json, sqlite3, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "con = sqlite3.connect(':memory:')\n"
        "con.executescript(payload['setup_sql'])\n"
        "cur = con.execute(payload['query'])\n"
        "rows = [list(r) for r in cur.fetchall()]\n"
        "con.close()\n"
        "print(json.dumps(rows))\n"
    )
    payload = json.dumps({"setup_sql": setup_sql, "query": stripped_semi})
    effective_timeout = max(0.1, min(float(timeout_s), 3.0))
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with tempfile.TemporaryDirectory(prefix="franken_sql_") as tmpdir:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", worker],
            cwd=tmpdir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        try:
            stdout, stderr = proc.communicate(input=payload, timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.communicate(timeout=1.0)
            except Exception:
                pass
            return SandboxResult(
                False,
                True,
                -9,
                "",
                "SQLite timeout",
                round((time.perf_counter() - t0) * 1000.0, 2),
                f"Timeout after {effective_timeout:.2f}s",
            )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0:
        return SandboxResult(
            False, False, int(proc.returncode), _truncate(stdout), _truncate(stderr), elapsed_ms, _truncate(stderr.strip())
        )
    try:
        actual = json.loads(stdout.strip())
    except json.JSONDecodeError as exc:
        return SandboxResult(False, False, 1, _truncate(stdout), str(exc), elapsed_ms, f"Bad JSON output: {exc}")

    ok = _rows_equal(actual, expected_rows)
    return SandboxResult(
        ok=ok,
        timed_out=False,
        exit_code=0 if ok else 1,
        stdout=_truncate(stdout),
        stderr="" if ok else f"Expected {expected_rows}, got {actual}",
        elapsed_ms=elapsed_ms,
        error="" if ok else f"Row mismatch: expected {expected_rows}, got {actual}",
    )


def run_regex_sandbox(
    pattern: str,
    positives: list[str],
    negatives: list[str],
    timeout_s: float = 1.0,
) -> SandboxResult:
    """Evaluate a regex pattern with fullmatch inside an isolated subprocess (ReDoS safe)."""
    t0 = time.perf_counter()
    pat = pattern.strip()
    if not pat:
        return SandboxResult(False, False, -1, "", "Empty regex", 0.0, "Empty regex")
    try:
        re.compile(pat)
    except re.error as exc:
        return SandboxResult(False, False, -1, "", str(exc), 0.0, f"Invalid regex: {exc}")

    worker = (
        "import json, re, sys\n"
        "p = json.loads(sys.stdin.read())\n"
        "rx = re.compile(p['pattern'])\n"
        "bad_pos = [s for s in p['positives'] if rx.fullmatch(s) is None]\n"
        "bad_neg = [s for s in p['negatives'] if rx.fullmatch(s) is not None]\n"
        "print(json.dumps({'ok': not bad_pos and not bad_neg, 'bad_pos': bad_pos, 'bad_neg': bad_neg}))\n"
    )
    payload = json.dumps({"pattern": pat, "positives": positives, "negatives": negatives})
    effective_timeout = max(0.1, min(float(timeout_s), 2.0))
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with tempfile.TemporaryDirectory(prefix="franken_rx_") as tmpdir:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", worker],
            cwd=tmpdir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        try:
            stdout, stderr = proc.communicate(input=payload, timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.communicate(timeout=1.0)
            except Exception:
                pass
            return SandboxResult(
                False, True, -9, "", "Regex timeout", round((time.perf_counter() - t0) * 1000.0, 2), "Timeout"
            )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0:
        return SandboxResult(False, False, int(proc.returncode), stdout, stderr, elapsed_ms, stderr.strip())
    data = json.loads(stdout.strip())
    ok = bool(data["ok"])
    err = "" if ok else f"bad_pos={data['bad_pos']} bad_neg={data['bad_neg']}"
    return SandboxResult(ok, False, 0 if ok else 1, stdout.strip(), err, elapsed_ms, err)


def check_sqlite_direct_available() -> bool:
    return sqlite3.sqlite_version != ""
