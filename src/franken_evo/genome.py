"""Declarative Genome IR, deterministic hashing, lineage, and invariant validation."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MergeOp = Literal["single", "slerp", "linear", "ties"]
LayerRef = tuple[int, int]  # (model_idx, layer_idx)


def _round6(value: float) -> float:
    return round(float(value), 6)


class LayerStep(BaseModel):
    """Single virtual decoder layer step in a Franken-model genome."""

    model_config = ConfigDict(extra="forbid")

    op: MergeOp = "single"
    src_a: LayerRef
    src_b: LayerRef | None = None
    blend_t: float = Field(default=0.0, ge=0.0, le=1.0)
    density: float = Field(default=0.5, gt=0.0, le=1.0)
    alpha_attn: float = Field(default=1.0, ge=0.0, le=1.5)
    alpha_mlp: float = Field(default=1.0, ge=0.0, le=1.5)
    loop_tag: str | None = None

    @field_validator("src_a", "src_b", mode="before")
    @classmethod
    def _coerce_ref(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return (int(value[0]), int(value[1]))
        raise ValueError(f"Layer reference must be a 2-tuple (model_idx, layer_idx), got {value!r}")

    @field_validator("blend_t", "density", "alpha_attn", "alpha_mlp")
    @classmethod
    def _must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"Parameter must be finite, got {value}")
        return float(value)

    @model_validator(mode="after")
    def _validate_op_arity(self) -> LayerStep:
        if self.src_a[0] < 0 or self.src_a[1] < 0:
            raise ValueError(f"src_a indices must be non-negative: {self.src_a}")
        if self.op == "single":
            self.src_b = None
            self.blend_t = 0.0
        else:
            if self.src_b is None:
                raise ValueError(f"op='{self.op}' requires src_b to be set")
            if self.src_b[0] < 0 or self.src_b[1] < 0:
                raise ValueError(f"src_b indices must be non-negative: {self.src_b}")
        return self

    def normalized_dict(self) -> dict[str, Any]:
        """Canonical representation used for deterministic genome hashing."""
        data: dict[str, Any] = {
            "op": self.op,
            "src_a": list(self.src_a),
            "src_b": list(self.src_b) if self.src_b is not None else None,
            "blend_t": _round6(self.blend_t) if self.op != "single" else 0.0,
            "density": _round6(self.density) if self.op == "ties" else 1.0,
            "alpha_attn": _round6(self.alpha_attn),
            "alpha_mlp": _round6(self.alpha_mlp),
        }
        return data


def compute_genome_id(
    steps: list[LayerStep],
    embed_src: int = 0,
    protected_layers: list[int] | None = None,
) -> str:
    """Compute a deterministic short SHA-256 hash of the normalized computation graph."""
    payload = {
        "schema_version": "1.0",
        "embed_src": int(embed_src),
        "protected_layers": sorted(set(protected_layers or [])),
        "steps": [s.normalized_dict() for s in steps],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


class Genome(BaseModel):
    """Lightweight JSON IR (~2 KB) describing a virtual Franken-model without storing weights."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    genome_id: str = ""
    parent_ids: list[str] = Field(default_factory=list)
    mutation_op: str = "init"
    base_num_layers: int = Field(ge=1)
    embed_src: int = Field(default=0, ge=0)
    protected_layers: list[int] = Field(default_factory=list)
    steps: list[LayerStep] = Field(min_length=1)

    @model_validator(mode="after")
    def _finalize_fields(self) -> Genome:
        if not self.protected_layers:
            self.protected_layers = default_protected_layers(self.base_num_layers)
        else:
            self.protected_layers = sorted(set(int(i) for i in self.protected_layers))
        self.genome_id = compute_genome_id(self.steps, self.embed_src, self.protected_layers)
        return self

    def canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.canonical_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_json(cls, text: str) -> Genome:
        return cls.model_validate_json(text)

    @property
    def num_layers(self) -> int:
        return len(self.steps)

    @property
    def protected_step_positions(self) -> set[int]:
        """Step indices in `self.steps` corresponding to protected head/tail positions."""
        n = len(self.steps)
        head_count = sum(1 for idx in self.protected_layers if idx < max(1, self.base_num_layers // 2))
        tail_count = len(self.protected_layers) - head_count
        protected: set[int] = set()
        for i in range(min(head_count, n)):
            protected.add(i)
        for i in range(max(0, n - tail_count), n):
            protected.add(i)
        return protected

    def with_steps(
        self,
        steps: list[LayerStep],
        mutation_op: str,
        parent_ids: list[str] | None = None,
        embed_src: int | None = None,
    ) -> Genome:
        """Create a derived genome with updated steps and lineage."""
        parents = parent_ids if parent_ids is not None else [self.genome_id]
        return Genome(
            schema_version=self.schema_version,
            parent_ids=parents,
            mutation_op=mutation_op,
            base_num_layers=self.base_num_layers,
            embed_src=self.embed_src if embed_src is None else embed_src,
            protected_layers=list(self.protected_layers),
            steps=steps,
        )


def default_protected_layers(
    num_layers: int,
    head_layers: int = 2,
    tail_layers: int = 1,
) -> list[int]:
    """Return default protected layer indices (attention sink shield: [0, 1, N-1])."""
    if num_layers <= 0:
        return []
    protected: set[int] = set()
    for i in range(min(head_layers, num_layers)):
        protected.add(i)
    for i in range(max(0, num_layers - tail_layers), num_layers):
        protected.add(i)
    return sorted(protected)


def make_base_genome(
    model_idx: int,
    num_layers: int,
    protected_head: int = 2,
    protected_tail: int = 1,
    label: str | None = None,
) -> Genome:
    """Create the identity genome representing an unmodified parent model."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if model_idx < 0:
        raise ValueError(f"model_idx must be >= 0, got {model_idx}")
    steps = [
        LayerStep(op="single", src_a=(model_idx, i), alpha_attn=1.0, alpha_mlp=1.0)
        for i in range(num_layers)
    ]
    return Genome(
        parent_ids=[],
        mutation_op=label or f"base_model_{model_idx}",
        base_num_layers=num_layers,
        embed_src=model_idx,
        protected_layers=default_protected_layers(num_layers, protected_head, protected_tail),
        steps=steps,
    )


def validate_genome(
    genome: Genome,
    layer_counts: list[int],
    min_layers: int = 1,
    max_layers: int = 64,
    enforce_protected_alive: bool = True,
) -> list[str]:
    """Validate structural invariants against available parent models.

    Returns a list of error strings (empty means valid).
    """
    errors: list[str] = []
    if not layer_counts:
        return ["No parent models provided"]
    if not genome.steps:
        errors.append("Genome has zero steps")
        return errors
    if len(genome.steps) < min_layers:
        errors.append(f"Genome has {len(genome.steps)} layers < min_layers={min_layers}")
    if len(genome.steps) > max_layers:
        errors.append(f"Genome has {len(genome.steps)} layers > max_layers={max_layers}")
    if not (0 <= genome.embed_src < len(layer_counts)):
        errors.append(f"embed_src={genome.embed_src} out of range [0, {len(layer_counts) - 1}]")

    for idx, step in enumerate(genome.steps):
        ma, la = step.src_a
        if not (0 <= ma < len(layer_counts)) or not (0 <= la < layer_counts[ma]):
            errors.append(f"step[{idx}].src_a={step.src_a} out of range")
        if step.op != "single":
            if step.src_b is None:
                errors.append(f"step[{idx}] op={step.op} missing src_b")
            else:
                mb, lb = step.src_b
                if not (0 <= mb < len(layer_counts)) or not (0 <= lb < layer_counts[mb]):
                    errors.append(f"step[{idx}].src_b={step.src_b} out of range")
        if not (0.0 <= step.alpha_attn <= 1.5) or not math.isfinite(step.alpha_attn):
            errors.append(f"step[{idx}].alpha_attn={step.alpha_attn} invalid")
        if not (0.0 <= step.alpha_mlp <= 1.5) or not math.isfinite(step.alpha_mlp):
            errors.append(f"step[{idx}].alpha_mlp={step.alpha_mlp} invalid")

    if enforce_protected_alive:
        for p_idx in genome.protected_step_positions:
            step = genome.steps[p_idx]
            if step.alpha_attn <= 0.0 or step.alpha_mlp <= 0.0:
                errors.append(
                    f"Protected step[{p_idx}] cannot have zeroed alpha "
                    f"(attn={step.alpha_attn}, mlp={step.alpha_mlp})"
                )

    return errors


def assert_valid_genome(
    genome: Genome,
    layer_counts: list[int],
    min_layers: int = 1,
    max_layers: int = 64,
    enforce_protected_alive: bool = True,
) -> None:
    errors = validate_genome(
        genome,
        layer_counts,
        min_layers=min_layers,
        max_layers=max_layers,
        enforce_protected_alive=enforce_protected_alive,
    )
    if errors:
        raise ValueError("Invalid genome: " + "; ".join(errors))
