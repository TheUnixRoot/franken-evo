"""H4 tests: standard Hugging Face safetensors export with exact alpha folding and round-trip parity."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from franken_evo.config import load_config
from franken_evo.exporter import export_genome_hf, verify_export_parity
from franken_evo.genome import Genome, LayerStep
from franken_evo.virtual_model import load_parent_models

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_export_complex_genome_roundtrip_parity(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "ci_tiny.yaml")
    parents, tok = load_parent_models(cfg)

    # Complex genome: pruned layer + recurrent loop + SLERP + TIES + custom alphas + zeroed sublayer
    steps = [
        LayerStep(op="single", src_a=(0, 0), alpha_attn=1.0, alpha_mlp=1.0),
        LayerStep(
            op="slerp",
            src_a=(0, 1),
            src_b=(1, 1),
            blend_t=0.42,
            alpha_attn=0.35,
            alpha_mlp=0.72,
        ),
        LayerStep(
            op="ties",
            src_a=(0, 2),
            src_b=(1, 2),
            blend_t=0.6,
            density=0.5,
            alpha_attn=0.0,
            alpha_mlp=0.85,
        ),
        LayerStep(
            op="linear",
            src_a=(0, 3),
            src_b=(1, 3),
            blend_t=0.5,
            alpha_attn=0.11,
            alpha_mlp=0.14,
            loop_tag="loop_1",
        ),
        LayerStep(op="single", src_a=(1, 5), alpha_attn=1.0, alpha_mlp=1.0),
    ]
    genome = Genome(
        parent_ids=["base0", "base1"],
        mutation_op="complex_test",
        base_num_layers=6,
        protected_layers=[0, 5],
        steps=steps,
    )
    export_dir = tmp_path / "exported_hf"
    out = export_genome_hf(
        parents,
        tok,
        genome,
        export_dir,
        save_dtype="float32",
        metrics={"score": 0.5, "tok_per_sec": 42.0},
    )
    assert (out / "config.json").exists()
    assert (out / "model.safetensors").exists()
    assert (out / "FRANKEN_CARD.md").exists()
    assert (out / "export_manifest.json").exists()
    assert (out / "genome.json").exists()

    saved_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["num_hidden_layers"] == len(steps)

    manifest = json.loads((out / "export_manifest.json").read_text(encoding="utf-8"))
    assert "convert_hf_to_gguf.py" in manifest["gguf_commands"]["convert_f16"]
    assert "tabAutocompleteModel" in manifest["continue_dev_config"]

    parity = verify_export_parity(
        parents,
        tok,
        genome,
        out,
        prompt="def test_fn(x):",
        max_new_tokens=14,
        atol=1e-4,
    )
    assert parity["max_abs_diff"] < 1e-4, f"Export parity diff too large: {parity}"
    assert parity["tokens_match"] is True, f"Tokens mismatch: {parity}"
    assert parity["passed"] is True

    # Ensure layer 2 o_proj weights are exact zeros due to alpha_attn=0.0
    from safetensors.torch import load_file

    tensors = load_file(str(out / "model.safetensors"))
    o_proj_key = "model.layers.2.self_attn.o_proj.weight"
    assert o_proj_key in tensors
    assert torch.count_nonzero(tensors[o_proj_key]).item() == 0
