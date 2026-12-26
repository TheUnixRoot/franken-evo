"""Strict Pydantic v2 configuration models for franken-evo."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    role: Literal["instruct", "coder", "base", "specialist"] = "instruct"


class SyntheticTinyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_type: Literal["qwen2", "qwen3"] = "qwen2"
    vocab_size: int = Field(default=256, ge=64)
    hidden_size: int = Field(default=64, ge=32)
    intermediate_size: int = Field(default=128, ge=64)
    num_hidden_layers: int = Field(default=6, ge=3)
    num_attention_heads: int = Field(default=4, ge=2)
    num_key_value_heads: int = Field(default=2, ge=1)
    max_position_embeddings: int = Field(default=256, ge=64)
    tie_word_embeddings: bool = True

    @model_validator(mode="after")
    def _validate_heads(self) -> SyntheticTinyConfig:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        return self


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["auto", "gtx1050_hybrid_fp32", "gpu_resident_fp32", "cpu_fp32"] = "auto"
    vram_budget_mib: int = Field(default=1600, ge=256)
    vram_gc_threshold_mib: int = Field(default=1350, ge=128)
    layer_cache_budget_mib: int = Field(default=650, ge=0)
    allow_cpu_fallback: bool = True
    max_seq_len: int = Field(default=1024, ge=32)
    dtype_storage: Literal["float16", "float32"] = "float16"
    dtype_compute: Literal["float32"] = "float32"
    pin_offloaded_layers: bool = True
    eval_batch_size: int = Field(default=1, ge=1, le=32)

    @model_validator(mode="after")
    def _check_gc_threshold(self) -> RuntimeConfig:
        if self.vram_gc_threshold_mib > self.vram_budget_mib:
            raise ValueError("vram_gc_threshold_mib cannot exceed vram_budget_mib")
        return self


class GenomeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protected_head_layers: int = Field(default=2, ge=0)
    protected_tail_layers: int = Field(default=1, ge=0)
    min_layers: int = Field(default=16, ge=1)
    max_layers: int = Field(default=34, ge=1)
    zero_init_alpha_min: float = Field(default=0.05, ge=0.0, le=1.5)
    zero_init_alpha_max: float = Field(default=0.15, ge=0.0, le=1.5)

    @model_validator(mode="after")
    def _validate_bounds(self) -> GenomeConfig:
        if self.min_layers > self.max_layers:
            raise ValueError("min_layers cannot exceed max_layers")
        if self.zero_init_alpha_min > self.zero_init_alpha_max:
            raise ValueError("zero_init_alpha_min cannot exceed zero_init_alpha_max")
        return self


class G1LiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    fim_cases: int = Field(default=6, ge=0)
    json_cases: int = Field(default=6, ge=0)
    formal_cases: int = Field(default=4, ge=0)
    synergy_min_fim_hits: int = Field(default=2, ge=0)
    synergy_min_json_hits: int = Field(default=2, ge=0)
    specialist_min_rate: float = Field(default=0.50, ge=0.0, le=1.0)
    min_total_rate: float = Field(default=0.375, ge=0.0, le=1.0)
    pruned_fast_min_rate: float = Field(default=0.25, ge=0.0, le=1.0)


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    g1_lite: G1LiteConfig = Field(default_factory=G1LiteConfig)


class GatesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evolution_suite: str = "default"
    ppl_max_ratio: float = Field(default=1.45, gt=1.0)
    ngram_size: int = Field(default=4, ge=2, le=8)
    max_repeated_ngram_ratio: float = Field(default=0.35, gt=0.0, le=1.0)
    max_new_tokens_g0: int = Field(default=48, ge=4, le=256)
    max_new_tokens_g1_fim: int = Field(default=96, ge=4, le=512)
    max_new_tokens_g1_json: int = Field(default=160, ge=4, le=512)
    max_new_tokens_g2: int = Field(default=128, ge=4, le=512)
    sandbox_timeout_s: float = Field(default=3.0, gt=0.1, le=15.0)
    g0_only_chars: int = Field(default=1200, ge=64)


class OperatorWeights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    insert_loop: float = Field(default=0.20, ge=0.0)
    prune_layer: float = Field(default=0.14, ge=0.0)
    prune_sublayer: float = Field(default=0.12, ge=0.0)
    splice_sibling: float = Field(default=0.18, ge=0.0)
    blend_slerp_or_ties: float = Field(default=0.20, ge=0.0)
    crossover: float = Field(default=0.10, ge=0.0)
    continuous_refine: float = Field(default=0.06, ge=0.0)

    @model_validator(mode="after")
    def _nonzero_sum(self) -> OperatorWeights:
        total = (
            self.insert_loop
            + self.prune_layer
            + self.prune_sublayer
            + self.splice_sibling
            + self.blend_slerp_or_ties
            + self.crossover
            + self.continuous_refine
        )
        if total <= 0.0:
            raise ValueError("At least one operator weight must be positive")
        return self


class EvolutionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_mutants: int = Field(default=60, ge=1)
    max_wall_minutes: float = Field(default=45.0, gt=0.0)
    initial_seeds_per_parent: int = Field(default=2, ge=0)
    refine_every_n_mutants: int = Field(default=8, ge=1)
    refine_candidates: int = Field(default=4, ge=1, le=32)
    refine_sigma: float = Field(default=0.08, gt=0.0, le=0.5)
    min_layers_pruned_fast_delta: int = -2
    max_layers_standard_delta: int = 2
    specialty_margin: float = Field(default=0.05, ge=0.0, le=0.5)
    output_dir: str = "runs/gtx1050_qwen05b"
    resume: bool = False
    operator_weights: OperatorWeights = Field(default_factory=OperatorWeights)


class ExportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_dir: str = "exports/champion_qwen05b_hf"
    gguf_quant: str = "Q4_K_M"
    continue_port: int = Field(default=8080, ge=1024, le=65535)


class FrankenConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = ""
    seed: int = 42
    synthetic_tiny: SyntheticTinyConfig | None = None
    models: list[ModelSpec] = Field(min_length=2, max_length=2)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    genome: GenomeConfig = Field(default_factory=GenomeConfig)
    gates: GatesConfig = Field(default_factory=GatesConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)

    @field_validator("models")
    @classmethod
    def _unique_names(cls, value: list[ModelSpec]) -> list[ModelSpec]:
        names = [m.name for m in value]
        if len(set(names)) != len(names):
            raise ValueError("Model names must be unique")
        return value


def load_config(path: str | Path) -> FrankenConfig:
    """Load and strictly validate a YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {cfg_path}")
    return FrankenConfig.model_validate(raw)
