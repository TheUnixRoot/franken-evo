"""Standard Hugging Face safetensors exporter with exact residual alpha folding."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from franken_evo.genome import Genome, assert_valid_genome
from franken_evo.merge_ops import materialize_step_state_dict
from franken_evo.virtual_model import ParentModelStore, VirtualFrankenModel, get_arch_spec


def build_gguf_and_continue_snippets(
    hf_dir: Path,
    model_name: str = "franken-evo-champion",
    gguf_quant: str = "Q4_K_M",
    continue_port: int = 8080,
) -> dict[str, Any]:
    """Generate exact llama.cpp conversion commands and Continue.dev JSON config."""
    hf_str = hf_dir.as_posix()
    f16_gguf = (hf_dir.parent / f"{model_name}-f16.gguf").as_posix()
    quant_gguf = (hf_dir.parent / f"{model_name}-{gguf_quant}.gguf").as_posix()
    commands = {
        "convert_f16": f"python convert_hf_to_gguf.py {hf_str} --outtype f16 --outfile {f16_gguf}",
        "quantize": f"llama-quantize {f16_gguf} {quant_gguf} {gguf_quant}",
        "serve_llama_cpp": (
            f"llama-server -m {quant_gguf} --host 127.0.0.1 --port {continue_port} "
            "--ctx-size 4096 --n-gpu-layers 20"
        ),
    }
    continue_config = {
        "models": [
            {
                "title": f"{model_name} (local GGUF)",
                "provider": "openai",
                "model": model_name,
                "apiBase": f"http://127.0.0.1:{continue_port}/v1",
                "apiKey": "local-zero-cost",
            }
        ],
        "tabAutocompleteModel": {
            "title": f"{model_name} FIM",
            "provider": "openai",
            "model": model_name,
            "apiBase": f"http://127.0.0.1:{continue_port}/v1",
            "apiKey": "local-zero-cost",
            "promptTemplates": {
                "autocomplete": "<|fim_prefix|>{{{prefix}}}<|fim_suffix|>{{{suffix}}}<|fim_middle|>"
            },
        },
    }
    return {
        "gguf_commands": commands,
        "continue_dev_config": continue_config,
    }


def _render_franken_card(
    genome: Genome,
    parents: list[ParentModelStore],
    save_dtype_str: str,
    metrics: dict[str, Any] | None,
    snippets: dict[str, Any],
    arch_name: str = "Qwen2ForCausalLM",
) -> str:
    lines = [
        f"# Franken-Model Card · `{genome.genome_id}`",
        "",
        f"- **Format:** Standard `{arch_name}` (`safetensors`, `trust_remote_code=False`)",
        f"- **Hidden layers:** `{genome.num_layers}` (base `{genome.base_num_layers}`)",
        f"- **Storage dtype:** `{save_dtype_str}`",
        f"- **Mutation op:** `{genome.mutation_op}`",
        f"- **Parent genomes:** `{genome.parent_ids}`",
        f"- **Protected layers (sink shield):** `{genome.protected_layers}`",
        "",
        "## Parent Models",
        "",
    ]
    for i, p in enumerate(parents):
        lines.append(f"- `model_{i}` ({p.role}): `{p.model_id}` ({p.num_layers} layers)")

    if metrics:
        lines.extend(["", "## Evaluation Metrics", ""])
        for k in ("score", "fim_score", "json_score", "formal_score", "tok_per_sec", "peak_vram_mib"):
            if k in metrics and metrics[k] is not None:
                lines.append(f"- **{k}:** `{metrics[k]}`")

    lines.extend(
        [
            "",
            "## llama.cpp GGUF Conversion",
            "",
            "```bash",
            snippets["gguf_commands"]["convert_f16"],
            snippets["gguf_commands"]["quantize"],
            snippets["gguf_commands"]["serve_llama_cpp"],
            "```",
            "",
            "## Continue.dev Config Snippet (`~/.continue/config.json`)",
            "",
            "```json",
            json.dumps(snippets["continue_dev_config"], indent=2),
            "```",
            "",
            "## Layer Recipe",
            "",
            "| # | Op | src_a | src_b | t | density | alpha_attn | alpha_mlp | loop |",
            "|---:|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for i, s in enumerate(genome.steps):
        lines.append(
            f"| {i} | `{s.op}` | `{s.src_a}` | `{s.src_b}` | {s.blend_t:.3f} | "
            f"{s.density:.3f} | {s.alpha_attn:.3f} | {s.alpha_mlp:.3f} | `{s.loop_tag or ''}` |"
        )
    lines.append("")
    return "\n".join(lines)


def export_genome_hf(
    parents: list[ParentModelStore],
    tokenizer: Any,
    genome: Genome,
    output_dir: str | Path,
    save_dtype: str = "float32",
    metrics: dict[str, Any] | None = None,
    gguf_quant: str = "Q4_K_M",
    continue_port: int = 8080,
) -> Path:
    """Export a genome to a standard Hugging Face safetensors directory with alpha folding."""
    layer_counts = [p.num_layers for p in parents]
    assert_valid_genome(genome, layer_counts, min_layers=1, max_layers=128)

    dtype = torch.float16 if save_dtype == "float16" else torch.float32
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    embed_parent = parents[genome.embed_src]
    arch = get_arch_spec(embed_parent.config)
    export_cfg = arch.config_cls.from_dict(embed_parent.config.to_dict())
    export_cfg.num_hidden_layers = genome.num_layers
    export_cfg.layer_types = ["full_attention"] * genome.num_layers
    export_cfg.torch_dtype = save_dtype
    export_cfg._attn_implementation = "eager"

    model = arch.causal_lm_cls(export_cfg).to(device="cpu", dtype=dtype)
    model.eval()

    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(embed_parent.embed_tokens.to(device="cpu", dtype=dtype))
        model.model.norm.weight.copy_(embed_parent.norm_weight.to(device="cpu", dtype=dtype))
        if not bool(getattr(export_cfg, "tie_word_embeddings", True)):
            model.lm_head.weight.copy_(embed_parent.get_lm_head().to(device="cpu", dtype=dtype))
        else:
            model.tie_weights()

        for idx, step in enumerate(genome.steps):
            sd_a = parents[step.src_a[0]].layers[step.src_a[1]]
            sd_b = (
                parents[step.src_b[0]].layers[step.src_b[1]]
                if step.src_b is not None
                else None
            )
            folded_sd = materialize_step_state_dict(
                step,
                sd_a,
                sd_b,
                storage_dtype=dtype,
                apply_alpha_folding=True,
            )
            missing, unexpected = model.model.layers[idx].load_state_dict(folded_sd, strict=True)
            if missing or unexpected:
                raise RuntimeError(
                    f"Layer {idx} state_dict mismatch: missing={missing}, unexpected={unexpected}"
                )

    model.save_pretrained(str(out_dir), safe_serialization=True)
    del model
    gc.collect()

    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "genome.json").write_text(genome.to_json(indent=2), encoding="utf-8")

    model_name = f"franken-evo-{genome.genome_id}"
    snippets = build_gguf_and_continue_snippets(
        out_dir, model_name=model_name, gguf_quant=gguf_quant, continue_port=continue_port
    )
    manifest = {
        "genome_id": genome.genome_id,
        "num_layers": genome.num_layers,
        "save_dtype": save_dtype,
        "metrics": metrics or {},
        **snippets,
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    card = _render_franken_card(
        genome,
        parents,
        save_dtype,
        metrics,
        snippets,
        arch_name=arch.causal_lm_cls.__name__,
    )
    (out_dir / "FRANKEN_CARD.md").write_text(card, encoding="utf-8")
    return out_dir


@torch.no_grad()
def verify_export_parity(
    parents: list[ParentModelStore],
    tokenizer: Any,
    genome: Genome,
    export_dir: str | Path,
    prompt: str = "def hello(name: str) -> str:\n    return ",
    max_new_tokens: int = 12,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Reload exported HF safetensors model with trust_remote_code=False and verify parity."""
    export_path = Path(export_dir)
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(export_path),
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=False,
    )
    hf_model.eval()

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    ref_logits = hf_model(input_ids=input_ids, use_cache=False).logits
    eos_id = getattr(tokenizer, "eos_token_id", 1)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id
    ref_gen = hf_model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )[0, input_ids.shape[1] :].tolist()
    del hf_model
    gc.collect()

    with VirtualFrankenModel(parents, genome, mode="cpu_fp32") as vm:
        vm_logits, _ = vm.forward_logits(input_ids, use_cache=False)
        max_abs_diff = float((ref_logits - vm_logits).abs().max().item())
        vm_gen = vm.generate_greedy(
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            eos_token_ids=[int(eos_id)] if eos_id is not None else [],
        ).token_ids

    # Strip trailing EOS from HF generate if our loop breaks before appending EOS
    ref_trimmed = [t for t in ref_gen if t != eos_id]
    if eos_id in ref_gen:
        ref_trimmed = ref_gen[: ref_gen.index(eos_id)]
    tokens_match = (vm_gen == ref_trimmed)
    passed = (max_abs_diff < atol) and tokens_match
    return {
        "passed": passed,
        "max_abs_diff": max_abs_diff,
        "atol": atol,
        "tokens_match": tokens_match,
        "vm_tokens": vm_gen,
        "hf_tokens": ref_trimmed,
    }
