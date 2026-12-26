"""Qwen3ForCausalLM support tests: parity, batching, alpha=0 skip, export round-trip, and thinking toggle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from transformers import Qwen3ForCausalLM

from franken_evo.config import FrankenConfig, load_config
from franken_evo.exporter import export_genome_hf, verify_export_parity
from franken_evo.gates.g1_fim_json import format_instruct_prompt
from franken_evo.genome import Genome, LayerStep
from franken_evo.virtual_model import (
    ByteTokenizer,
    VirtualFrankenModel,
    _extract_parent_store,
    build_synthetic_qwen3_config,
    load_parent_models,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_qwen3_tiny_cfg() -> FrankenConfig:
    base = load_config(REPO_ROOT / "configs" / "ci_tiny.yaml")
    data = base.model_dump()
    data["synthetic_tiny"]["model_type"] = "qwen3"
    data["synthetic_tiny"]["hidden_size"] = 128
    data["synthetic_tiny"]["intermediate_size"] = 256
    data["synthetic_tiny"]["num_hidden_layers"] = 4
    data["synthetic_tiny"]["num_attention_heads"] = 4
    data["synthetic_tiny"]["num_key_value_heads"] = 2
    return FrankenConfig.model_validate(data)


def test_qwen3_config_yaml_loads_cleanly() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "gtx1050_qwen3_06b.yaml")
    assert len(cfg.models) == 2
    assert cfg.models[0].model_id == "Qwen/Qwen3-0.6B"
    assert cfg.models[1].model_id == "suayptalha/Qwen3-0.6B-Code-Expert"
    assert cfg.runtime.dtype_compute == "float32"
    assert cfg.runtime.vram_budget_mib <= 1600


def test_qwen3_identity_and_batch_parity() -> None:
    cfg = _make_qwen3_tiny_cfg()
    assert cfg.synthetic_tiny is not None
    q3_cfg = build_synthetic_qwen3_config(cfg.synthetic_tiny)
    torch.manual_seed(123)
    ref = Qwen3ForCausalLM(q3_cfg).to(dtype=torch.float32)
    ref.eval()

    parent = _extract_parent_store(ref, "q3", "synthetic/q3", "instruct", torch.float32)
    assert "self_attn.q_norm.weight" in parent.layers[0]
    assert "self_attn.k_norm.weight" in parent.layers[0]

    tok = ByteTokenizer(vocab_size=cfg.synthetic_tiny.vocab_size)
    prompt = "def hello(x):"
    input_ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], dtype=torch.long)

    with torch.no_grad():
        ref_logits = ref(input_ids=input_ids, use_cache=False).logits
        ref_gen = ref.generate(
            input_ids,
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )[0, input_ids.shape[1] :].tolist()

    genome = Genome(
        parent_ids=["base"],
        mutation_op="identity",
        base_num_layers=4,
        protected_layers=[0, 3],
        steps=[LayerStep(op="single", src_a=(0, i), alpha_attn=1.0, alpha_mlp=1.0) for i in range(4)],
    )
    with VirtualFrankenModel([parent], genome, mode="cpu_fp32") as vm:
        vm_logits, _ = vm.forward_logits(input_ids, use_cache=False)
        max_diff = float((ref_logits - vm_logits).abs().max().item())
        assert max_diff < 1e-4, f"Qwen3 logits diff too large: {max_diff}"

        single = vm.generate_greedy(tok, prompt, max_new_tokens=10)
        ref_trim = ref_gen[: ref_gen.index(tok.eos_token_id)] if tok.eos_token_id in ref_gen else ref_gen
        assert single.token_ids == ref_trim

        prompts = [prompt, "return 42"]
        batch = vm.generate_greedy_batch(tok, prompts, max_new_tokens=10)
        for p, b_res in zip(prompts, batch, strict=True):
            s_res = vm.generate_greedy(tok, p, max_new_tokens=10)
            assert b_res.token_ids == s_res.token_ids


def test_qwen3_export_complex_genome_roundtrip(tmp_path: Path) -> None:
    cfg = _make_qwen3_tiny_cfg()
    parents, tok = load_parent_models(cfg)

    steps = [
        LayerStep(op="single", src_a=(0, 0), alpha_attn=1.0, alpha_mlp=1.0),
        LayerStep(op="slerp", src_a=(0, 1), src_b=(1, 1), blend_t=0.45, alpha_attn=0.35, alpha_mlp=0.72),
        LayerStep(op="ties", src_a=(0, 2), src_b=(1, 2), blend_t=0.55, density=0.5, alpha_attn=0.0, alpha_mlp=0.8),
        LayerStep(op="linear", src_a=(0, 2), src_b=(1, 2), blend_t=0.5, alpha_attn=0.1, alpha_mlp=0.12, loop_tag="loop_1"),
        LayerStep(op="single", src_a=(1, 3), alpha_attn=1.0, alpha_mlp=1.0),
    ]
    genome = Genome(
        parent_ids=["q3_0", "q3_1"],
        mutation_op="qwen3_complex_test",
        base_num_layers=4,
        protected_layers=[0, 3],
        steps=steps,
    )
    out = export_genome_hf(parents, tok, genome, tmp_path / "q3_hf", save_dtype="float32")
    saved_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["model_type"] == "qwen3"
    assert saved_cfg["num_hidden_layers"] == 5
    card = (out / "FRANKEN_CARD.md").read_text(encoding="utf-8")
    assert "Qwen3ForCausalLM" in card

    parity = verify_export_parity(parents, tok, genome, out, prompt="def f(n):", max_new_tokens=10, atol=1e-4)
    assert parity["passed"] is True, f"Qwen3 export parity failed: {parity}"

    tensors = load_file(str(out / "model.safetensors"))
    assert torch.count_nonzero(tensors["model.layers.2.self_attn.o_proj.weight"]).item() == 0


def test_qwen3_rejects_mismatched_parent_architectures() -> None:
    q2_cfg = load_config(REPO_ROOT / "configs" / "ci_tiny.yaml")
    q3_cfg = _make_qwen3_tiny_cfg()
    q2_parents, _ = load_parent_models(q2_cfg)
    q3_parents, _ = load_parent_models(q3_cfg)
    n_layers = q2_parents[0].num_layers
    genome = Genome(
        parent_ids=["base"],
        mutation_op="identity",
        base_num_layers=n_layers,
        protected_layers=[0],
        steps=[LayerStep(op="single", src_a=(0, i), alpha_attn=1.0, alpha_mlp=1.0) for i in range(n_layers)],
    )
    with pytest.raises(ValueError, match="architecture mismatch"):
        VirtualFrankenModel([q2_parents[0], q3_parents[0]], genome, mode="cpu_fp32")


def test_format_instruct_prompt_disables_qwen3_thinking() -> None:
    captured: list[dict[str, Any]] = []

    class DummyTok:
        def __init__(self, template: str) -> None:
            self.chat_template = template

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            captured.append(dict(kwargs))
            return "rendered"

    q3_tok = DummyTok("{% if enable_thinking is defined %}<think>{% endif %}")
    format_instruct_prompt(q3_tok, "hi", "sys")
    assert captured[-1].get("enable_thinking") is False

    q2_tok = DummyTok("{{ messages[0].content }}")
    format_instruct_prompt(q2_tok, "hi", "sys")
    assert "enable_thinking" not in captured[-1]
