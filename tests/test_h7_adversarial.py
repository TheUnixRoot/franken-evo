"""H7 adversarial and regression tests: SLERP/TIES extremes, sandbox hardening, genome bounds, web edge cases, and CUDA leak/36L stress."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError
from transformers import Qwen2Config, Qwen2ForCausalLM

from franken_evo.gates.sandbox import run_python_sandbox, run_regex_sandbox, run_sqlite_sandbox
from franken_evo.genome import Genome, LayerStep, make_base_genome, validate_genome
from franken_evo.hardware import get_cuda_memory_stats_mib, maybe_release_vram
from franken_evo.merge_ops import slerp_merge, ties_light_merge
from franken_evo.virtual_model import VirtualFrankenModel, _extract_parent_store
from franken_evo.web.server import create_app


def _tiny_stores(num_layers: int = 4, hidden_size: int = 64):
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    stores = []
    for i in range(2):
        torch.manual_seed(500 + i * 77)
        m = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)
        m.eval()
        stores.append(_extract_parent_store(m, f"m{i}", f"synthetic://m{i}", "instruct", torch.float32))
    return stores


def test_slerp_and_ties_adversarial_edge_cases() -> None:
    torch.manual_seed(9)
    a = torch.randn(16, 16)
    # Exact opposite vectors
    res_opp = slerp_merge(a, -a, 0.5)
    assert torch.isfinite(res_opp).all()
    # Almost opposite
    res_near_opp = slerp_merge(a, -a * 0.9999 + 1e-6, 0.5)
    assert torch.isfinite(res_near_opp).all()
    # Identical and almost identical
    assert torch.isfinite(slerp_merge(a, a, 0.3)).all()
    assert torch.isfinite(slerp_merge(a, a * 1.0001 + 1e-7, 0.7)).all()
    # FP16 inputs + scalar tensor + zero tensor
    assert torch.isfinite(slerp_merge(a.half(), (-a).half(), 0.5)).all()
    assert torch.isfinite(slerp_merge(torch.tensor([3.0]), torch.tensor([-3.0]), 0.5)).all()
    assert torch.isfinite(slerp_merge(torch.zeros(4, 4), torch.zeros(4, 4), 0.5)).all()
    # TIES extremes
    assert torch.isfinite(ties_light_merge(a, a, 0.5, density=0.001)).all()
    assert torch.isfinite(ties_light_merge(torch.tensor([1.0]), torch.tensor([2.0]), 0.5, density=0.1)).all()
    assert torch.isfinite(ties_light_merge(a, -a, 0.5, density=0.5, anchor=torch.zeros_like(a))).all()


def test_genome_rejects_empty_nonfinite_and_oob() -> None:
    with pytest.raises(ValidationError):
        Genome(base_num_layers=4, steps=[])
    with pytest.raises(ValidationError):
        LayerStep(op="slerp", src_a=(0, 0), src_b=None)
    with pytest.raises(ValidationError):
        LayerStep(op="single", src_a=(0, 0), alpha_attn=float("nan"))
    with pytest.raises(ValidationError):
        LayerStep(op="single", src_a=(0, 0), alpha_mlp=float("inf"))
    with pytest.raises(ValidationError):
        LayerStep(op="single", src_a=(-1, 0))
    g = make_base_genome(0, 4, protected_head=1, protected_tail=1)
    bad = g.with_steps(
        [LayerStep(op="single", src_a=(5, 0))] + list(g.steps[1:]),
        mutation_op="oob_model",
    )
    assert validate_genome(bad, [4, 4])


def test_sandbox_hardening_no_orphan_tmp_dirs() -> None:
    tmp_root = Path(tempfile.gettempdir())
    before = {p.name for p in tmp_root.glob("franken_sb_*")}

    assert run_python_sandbox("import builtins\nbuiltins.open('x')", "", 1.0).ok is False
    assert run_python_sandbox("import pickle", "", 1.0).ok is False
    assert run_python_sandbox("import subprocess", "", 1.0).ok is False
    assert run_python_sandbox("from os import system", "", 1.0).ok is False
    assert run_python_sandbox("eval('1+1')", "", 1.0).ok is False
    # Infinite stdout spam stops cleanly at timeout
    r_spam = run_python_sandbox("while True:\n    print('x' * 500)", "", timeout_s=0.4)
    assert r_spam.ok is False and r_spam.timed_out is True

    # SQLite blocks load_extension and multiple statements
    assert run_sqlite_sandbox("CREATE TABLE t(x INT);", "SELECT load_extension('foo');", [], 1.0).ok is False
    assert run_sqlite_sandbox("CREATE TABLE t(x INT);", "SELECT 1; DROP TABLE t;", [[1]], 1.0).ok is False

    # Catastrophic backtracking regex times out safely
    r_redos = run_regex_sandbox(r"^(a+)+$", ["a" * 28 + "!"], [], timeout_s=0.4)
    assert r_redos.ok is False

    after = {p.name for p in tmp_root.glob("franken_sb_*")}
    assert after == before


def test_web_console_edge_cases_xss_traversal_and_oom(tmp_path: Path) -> None:
    run_dir = tmp_path / "adv_run"
    run_dir.mkdir()
    base_g = make_base_genome(0, 4, protected_head=1, protected_tail=1).canonical_dict()
    records = [
        {
            "genome_id": "oom_0001",
            "role_tag": "mutant",
            "status": "oom_skipped",
            "error": "<script>alert(1)</script> CUDA OOM",
            "num_layers": 36,
            "mutation_op": "insert_loop_" + ("Z" * 120),
            "parent_ids": [],
            "mode": "gtx1050_hybrid_fp32",
            "layer_locations": [],
            "score": 0.0,
            "fim_score": 0.0,
            "json_score": 0.0,
            "formal_score": 0.0,
            "json_formal_score": 0.0,
            "tok_per_sec": 0.0,
            "peak_vram_mib": 1590.0,
            "wall_ms": 200.0,
            "g0": None,
            "g1": None,
            "g2": None,
            "case_outcomes": {},
            "genome": base_g,
        },
        {
            "genome_id": "dead_0002",
            "role_tag": "mutant",
            "status": "killed_g0",
            "num_layers": 4,
            "mutation_op": "bad_op_<b>html</b>",
            "parent_ids": ["missing_parent"],
            "mode": "cpu_fp32",
            "layer_locations": ["cpu_fp32"] * 4,
            "score": 0.0,
            "fim_score": 0.0,
            "json_score": 0.0,
            "formal_score": 0.0,
            "json_formal_score": 0.0,
            "tok_per_sec": 0.0,
            "peak_vram_mib": 0.0,
            "wall_ms": 5.0,
            "g0": {"passed": False, "reason": "nonfinite_ppl", "ppl": None, "repeated_ngram_ratio": 0.0},
            "g1": None,
            "g2": None,
            "case_outcomes": {},
            "genome": base_g,
        },
    ]
    (run_dir / "archive.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    app = create_app(run_dir)
    client = TestClient(app)

    st = client.get("/api/status").json()
    assert st["status_counts"]["oom_skipped"] == 1
    assert st["status_counts"]["killed_g0"] == 1
    assert client.get("/api/genome/oom_0001").status_code == 200
    assert client.get("/api/genome/dead_0002").status_code == 200
    # Path traversal rejected strictly
    assert client.post("/api/export", json={"genome_id": "../../etc/passwd"}).status_code == 404
    assert client.get("/api/pareto").json()["frontier_ids"] == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_no_vram_leak_and_extreme_36_layer_genome() -> None:
    stores = _tiny_stores(num_layers=4, hidden_size=64)
    g4 = make_base_genome(0, 4, protected_head=1, protected_tail=1)
    input_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)

    # 1) Warm up CUDA/cuBLAS workspace (allocates ~8.12 MiB persistent handle on sm_61),
    # then verify 12 consecutive evals leak ZERO allocated or reserved VRAM.
    with VirtualFrankenModel(stores, g4, mode="gtx1050_hybrid_fp32", vram_budget_mib=1600) as vm:
        logits, _ = vm.forward_logits(input_ids, use_cache=False)
        del logits
    baseline_mem = maybe_release_vram(threshold_mib=0.0, force=True)
    reserved_samples: list[float] = []
    for _ in range(12):
        with VirtualFrankenModel(stores, g4, mode="gtx1050_hybrid_fp32", vram_budget_mib=1600) as vm:
            logits, _ = vm.forward_logits(input_ids, use_cache=False)
            assert torch.isfinite(logits).all()
            del logits
        mem = maybe_release_vram(threshold_mib=0.0, force=True)
        delta_alloc = mem["allocated_mib"] - baseline_mem["allocated_mib"]
        assert delta_alloc < 0.5, f"Allocated VRAM leaked: base={baseline_mem} now={mem}"
        reserved_samples.append(mem["reserved_mib"])

    # Reserved VRAM after GC must stay flat (zero monotonic growth across 12 evals)
    assert reserved_samples[-1] <= reserved_samples[0] + 2.0, (
        f"Reserved VRAM grew: {reserved_samples}"
    )

    # 2) Extreme 36-layer recurrent genome must spill cleanly and stay <= 1600 MiB
    steps_36 = [
        LayerStep(op="single", src_a=(0, i % 4), alpha_attn=0.8, alpha_mlp=0.8)
        for i in range(36)
    ]
    g36 = Genome(
        parent_ids=["p0"],
        mutation_op="extreme_36L",
        base_num_layers=4,
        protected_layers=[0, 3],
        steps=steps_36,
    )
    with VirtualFrankenModel(
        stores,
        g36,
        mode="gtx1050_hybrid_fp32",
        vram_budget_mib=1600,
        layer_cache_budget_mib=1,  # force CPU pinned offload path explicitly!
    ) as vm36:
        assert "cpu_pinned_fp16" in vm36.layer_locations
        logits36, _ = vm36.forward_logits(input_ids, use_cache=False)
        assert torch.isfinite(logits36).all()
        mem36 = get_cuda_memory_stats_mib()
        assert mem36["peak_reserved_mib"] <= 1600.0


def test_batched_greedy_matches_single_stream_exact() -> None:
    from franken_evo.virtual_model import ByteTokenizer

    stores = _tiny_stores(num_layers=4, hidden_size=64)
    g = make_base_genome(0, 4, protected_head=1, protected_tail=1)
    tok = ByteTokenizer(vocab_size=256)
    prompts = [
        "def a(x):",
        "SELECT * FROM users WHERE active = 1;",
        "x = 42",
    ]
    with VirtualFrankenModel(stores, g, mode="cpu_fp32") as vm:
        singles = [vm.generate_greedy(tok, p, max_new_tokens=10) for p in prompts]
        batched = vm.generate_greedy_batch(tok, prompts, max_new_tokens=10)
        for s, b in zip(singles, batched, strict=True):
            assert b.token_ids == s.token_ids
