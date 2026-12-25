"""H1 unit and numerical parity tests: Genome IR, merge ops, and VirtualFrankenModel."""

from __future__ import annotations

import math

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from franken_evo.genome import (
    Genome,
    LayerStep,
    default_protected_layers,
    make_base_genome,
    validate_genome,
)
from franken_evo.merge_ops import (
    fold_residual_scales_into_state_dict,
    linear_merge,
    slerp_merge,
    ties_light_merge,
)
from franken_evo.virtual_model import (
    ByteTokenizer,
    VirtualFrankenModel,
    _extract_parent_store,
)


def _make_tiny_pair(
    num_layers: int = 4,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    seed_a: int = 101,
    seed_b: int = 202,
):
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_dropout=0.0,
        attn_implementation="eager",
    )
    torch.manual_seed(seed_a)
    model_a = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)
    model_a.eval()
    torch.manual_seed(seed_b)
    model_b = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)
    model_b.eval()
    store_a = _extract_parent_store(model_a, "m0", "synthetic://m0", "instruct", torch.float32)
    store_b = _extract_parent_store(model_b, "m1", "synthetic://m1", "coder", torch.float32)
    return model_a, model_b, [store_a, store_b]


def test_genome_hash_deterministic_and_json_roundtrip() -> None:
    g1 = make_base_genome(0, num_layers=6, protected_head=2, protected_tail=1)
    g2 = make_base_genome(0, num_layers=6, protected_head=2, protected_tail=1, label="other")
    assert g1.genome_id == g2.genome_id
    assert g1.protected_layers == [0, 1, 5]
    raw = g1.to_json()
    assert len(raw) < 4096
    g3 = Genome.from_json(raw)
    assert g3.genome_id == g1.genome_id
    assert g3.steps == g1.steps


def test_validate_genome_checks_bounds_and_protected() -> None:
    g = make_base_genome(0, num_layers=4, protected_head=2, protected_tail=1)
    assert validate_genome(g, [4, 4], min_layers=2, max_layers=8) == []

    # Out-of-range layer reference
    bad_steps = list(g.steps)
    bad_steps[2] = LayerStep(op="single", src_a=(0, 99))
    g_bad = g.with_steps(bad_steps, mutation_op="test_oob")
    assert any("out of range" in e for e in validate_genome(g_bad, [4, 4]))

    # Zeroed protected layer alpha should fail protection check
    prot_steps = list(g.steps)
    prot_steps[0] = LayerStep(op="single", src_a=(0, 0), alpha_attn=0.0, alpha_mlp=1.0)
    g_prot = g.with_steps(prot_steps, mutation_op="test_prot")
    assert any("Protected" in e for e in validate_genome(g_prot, [4, 4], enforce_protected_alive=True))
    assert default_protected_layers(24, 2, 1) == [0, 1, 23]


def test_slerp_and_merge_ops_edge_cases() -> None:
    torch.manual_seed(0)
    a = torch.randn(32, 16)
    b = torch.randn(32, 16)

    # Endpoints
    assert torch.allclose(slerp_merge(a, b, 0.0), a, atol=1e-6)
    assert torch.allclose(slerp_merge(a, b, 1.0), b, atol=1e-6)
    mid = slerp_merge(a, b, 0.5)
    assert torch.isfinite(mid).all()
    expected_norm = 0.5 * (torch.linalg.vector_norm(a) + torch.linalg.vector_norm(b))
    assert math.isclose(float(torch.linalg.vector_norm(mid)), float(expected_norm), rel_tol=1e-4)

    # Identical / collinear vectors -> zero NaNs
    same = slerp_merge(a, a, 0.5)
    assert torch.isfinite(same).all()
    assert torch.allclose(same, a, atol=1e-5)

    # Opposite vectors -> zero NaNs (graceful linear fallback)
    opp = slerp_merge(a, -a, 0.5)
    assert torch.isfinite(opp).all()

    # Zero-norm vector -> zero NaNs
    z = torch.zeros_like(a)
    assert torch.isfinite(slerp_merge(z, b, 0.4)).all()
    assert torch.allclose(slerp_merge(z, b, 0.4), linear_merge(z, b, 0.4), atol=1e-6)

    # TIES-light bounds & sparsity
    assert torch.allclose(ties_light_merge(a, b, 0.0, density=0.3), a, atol=1e-6)
    assert torch.allclose(ties_light_merge(a, b, 1.0, density=1.0), b, atol=1e-6)
    sparse = ties_light_merge(a, b, 1.0, density=0.25)
    assert torch.isfinite(sparse).all()
    unchanged_frac = float((sparse == a).float().mean().item())
    assert unchanged_frac >= 0.70

    # 3-way TIES with anchor
    anc = torch.zeros_like(a)
    t3 = ties_light_merge(a, b, 0.5, density=0.5, anchor=anc)
    assert torch.isfinite(t3).all()


def test_identity_numerical_parity_against_hf_qwen2() -> None:
    model_a, _model_b, stores = _make_tiny_pair(num_layers=4, hidden_size=128, intermediate_size=256)
    genome = make_base_genome(0, num_layers=4, protected_head=1, protected_tail=1)

    tok = ByteTokenizer(vocab_size=256)
    prompt = "def foo(x): return x + 1"
    input_ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model_a(input_ids=input_ids, use_cache=False).logits

    with VirtualFrankenModel(stores, genome, mode="cpu_fp32") as vm:
        vm_logits, _ = vm.forward_logits(input_ids, use_cache=False)
        max_diff = float((ref_logits - vm_logits).abs().max().item())
        assert max_diff < 1e-4, f"Expected max_abs_diff < 1e-4, got {max_diff}"

        # Compare greedy generation token-by-token (KV-cache decode parity)
        with torch.no_grad():
            ref_gen = model_a.generate(
                input_ids,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=0,
                eos_token_id=1,
            )[0, input_ids.shape[1] :].tolist()
        vm_res = vm.generate_greedy(tok, prompt, max_new_tokens=16, eos_token_ids=[1])
        assert tok.encode(prompt) == input_ids[0].tolist()
        assert vm_res.token_ids == ref_gen or (
            len(vm_res.token_ids) <= len(ref_gen)
            and vm_res.token_ids == ref_gen[: len(vm_res.token_ids)]
        )


def test_alpha_zero_skips_sublayer_identically() -> None:
    _model_a, _model_b, stores = _make_tiny_pair(num_layers=4, hidden_size=64, intermediate_size=128)
    g = make_base_genome(0, num_layers=4, protected_head=1, protected_tail=1)
    steps = list(g.steps)
    steps[2] = LayerStep(op="single", src_a=(0, 2), alpha_attn=0.0, alpha_mlp=0.0)
    g_zero = g.with_steps(steps, mutation_op="zero_layer_2")

    input_ids = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long)
    with VirtualFrankenModel(stores, g_zero, mode="cpu_fp32", skip_zero_alpha=True) as vm_skip:
        logits_skip, _ = vm_skip.forward_logits(input_ids, use_cache=True)
    with VirtualFrankenModel(stores, g_zero, mode="cpu_fp32", skip_zero_alpha=False) as vm_fold:
        logits_fold, _ = vm_fold.forward_logits(input_ids, use_cache=True)

    diff = float((logits_skip - logits_fold).abs().max().item())
    assert diff < 1e-5, f"skip_zero_alpha diff={diff}"

    # Verify folding helper zeroes o_proj/down_proj strictly
    sd = {
        "self_attn.o_proj.weight": torch.ones(8, 8),
        "mlp.down_proj.weight": torch.ones(8, 8) * 2.0,
    }
    fold_residual_scales_into_state_dict(sd, alpha_attn=0.0, alpha_mlp=0.5)
    assert torch.count_nonzero(sd["self_attn.o_proj.weight"]).item() == 0
    assert torch.allclose(sd["mlp.down_proj.weight"], torch.ones(8, 8))


def test_loop_insertion_and_slerp_forward_with_kv_cache() -> None:
    _ma, _mb, stores = _make_tiny_pair(num_layers=4, hidden_size=64, intermediate_size=128)
    steps = [
        LayerStep(op="single", src_a=(0, 0)),
        LayerStep(op="slerp", src_a=(0, 1), src_b=(1, 1), blend_t=0.45),
        LayerStep(op="ties", src_a=(0, 2), src_b=(1, 2), blend_t=0.5, density=0.6),
        LayerStep(
            op="single",
            src_a=(1, 2),
            alpha_attn=0.1,
            alpha_mlp=0.12,
            loop_tag="loop_1",
        ),
        LayerStep(op="single", src_a=(0, 3)),
    ]
    g = Genome(
        parent_ids=["p0", "p1"],
        mutation_op="test_combo",
        base_num_layers=4,
        protected_layers=[0, 3],
        steps=steps,
    )
    tok = ByteTokenizer(vocab_size=256)
    with VirtualFrankenModel(stores, g, mode="cpu_fp32") as vm:
        res = vm.generate_greedy(tok, "def foo():", max_new_tokens=10)
        assert res.num_generated_tokens > 0
        ppl = vm.compute_perplexity(torch.tensor([tok.encode("def foo(): return 1")]), chunk_tokens=6)
        assert math.isfinite(ppl) and ppl > 0.0
        # Ensure chunked PPL matches unchunked PPL
        ppl_full = vm.compute_perplexity(
            torch.tensor([tok.encode("def foo(): return 1")]), chunk_tokens=128
        )
        assert abs(ppl - ppl_full) / max(ppl_full, 1e-6) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_hybrid_fp32_smoke_and_vram_ceiling() -> None:
    _ma, _mb, stores = _make_tiny_pair(num_layers=4, hidden_size=64, intermediate_size=128)
    g = make_base_genome(0, num_layers=4, protected_head=1, protected_tail=1)
    tok = ByteTokenizer(vocab_size=256)
    with VirtualFrankenModel(
        stores, g, mode="gtx1050_hybrid_fp32", vram_budget_mib=1600, layer_cache_budget_mib=650
    ) as vm:
        res = vm.generate_greedy(tok, "hello world", max_new_tokens=8, reset_peak_mem=True)
        assert res.peak_vram_mib < 1600.0
        assert vm.mode == "gtx1050_hybrid_fp32"
        assert res.num_generated_tokens > 0
