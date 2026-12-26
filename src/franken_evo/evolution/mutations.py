"""Structural and continuous evolutionary operators with attention-sink protection."""

from __future__ import annotations

import random

import numpy as np

from franken_evo.config import FrankenConfig
from franken_evo.genome import Genome, LayerStep, default_protected_layers

ALL_OPERATORS = (
    "insert_loop",
    "prune_layer",
    "prune_sublayer",
    "splice_sibling",
    "blend_slerp_or_ties",
    "crossover",
    "continuous_refine",
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _mutable_indices(genome: Genome) -> list[int]:
    protected = genome.protected_step_positions
    return [i for i in range(len(genome.steps)) if i not in protected]


def op_insert_loop(
    genome: Genome,
    rng: random.Random,
    cfg: FrankenConfig,
    _layer_counts: list[int],
) -> Genome | None:
    """Duplicate 1-3 intermediate contiguous layers with zero-init residual alpha."""
    headroom = cfg.genome.max_layers - len(genome.steps)
    if headroom <= 0:
        return None
    mutable = _mutable_indices(genome)
    if not mutable:
        return None

    max_block = min(3, headroom, len(mutable))
    block_len = rng.randint(1, max_block)
    start_choices = [i for i in mutable if i + block_len - 1 in mutable]
    if not start_choices:
        block_len = 1
        start = rng.choice(mutable)
    else:
        start = rng.choice(start_choices)

    existing_loops = sum(1 for s in genome.steps if s.loop_tag)
    tag = f"loop_{existing_loops + 1}"
    a_min = cfg.genome.zero_init_alpha_min
    a_max = cfg.genome.zero_init_alpha_max

    cloned: list[LayerStep] = []
    for src in genome.steps[start : start + block_len]:
        cloned.append(
            src.model_copy(
                update={
                    "alpha_attn": round(rng.uniform(a_min, a_max), 4),
                    "alpha_mlp": round(rng.uniform(a_min, a_max), 4),
                    "loop_tag": tag,
                }
            )
        )

    new_steps = list(genome.steps[: start + block_len]) + cloned + list(genome.steps[start + block_len :])
    return genome.with_steps(new_steps, mutation_op="insert_loop")


def op_prune_layer(
    genome: Genome,
    rng: random.Random,
    cfg: FrankenConfig,
    _layer_counts: list[int],
) -> Genome | None:
    """Delete one non-protected intermediate layer."""
    if len(genome.steps) <= cfg.genome.min_layers:
        return None
    mutable = _mutable_indices(genome)
    if not mutable:
        return None
    victim = rng.choice(mutable)
    new_steps = [s.model_copy() for i, s in enumerate(genome.steps) if i != victim]
    return genome.with_steps(new_steps, mutation_op="prune_layer")


def op_prune_sublayer(
    genome: Genome,
    rng: random.Random,
    _cfg: FrankenConfig,
    _layer_counts: list[int],
) -> Genome | None:
    """Zero either alpha_attn or alpha_mlp on one non-protected layer (residual bypass)."""
    mutable = _mutable_indices(genome)
    candidates = [
        i
        for i in mutable
        if genome.steps[i].alpha_attn > 0.0 or genome.steps[i].alpha_mlp > 0.0
    ]
    if not candidates:
        return None
    idx = rng.choice(candidates)
    step = genome.steps[idx]
    choices: list[str] = []
    if step.alpha_attn > 0.0:
        choices.append("alpha_attn")
    if step.alpha_mlp > 0.0:
        choices.append("alpha_mlp")
    branch = rng.choice(choices)
    new_steps = [s.model_copy() for s in genome.steps]
    new_steps[idx] = step.model_copy(update={branch: 0.0})
    return genome.with_steps(new_steps, mutation_op="prune_sublayer")


def op_splice_sibling(
    genome: Genome,
    rng: random.Random,
    _cfg: FrankenConfig,
    layer_counts: list[int],
) -> Genome | None:
    """Replace 1-4 contiguous non-protected layers with corresponding sibling layers."""
    if len(layer_counts) < 2:
        return None
    mutable = _mutable_indices(genome)
    if not mutable:
        return None
    block_len = rng.randint(1, min(4, len(mutable)))
    start_choices = [i for i in mutable if i + block_len - 1 in mutable]
    start = rng.choice(start_choices) if start_choices else rng.choice(mutable)
    if not start_choices:
        block_len = 1

    new_steps = [s.model_copy() for s in genome.steps]
    for i in range(start, start + block_len):
        cur = new_steps[i]
        other_model = 1 if cur.src_a[0] == 0 else 0
        other_layer = min(cur.src_a[1], layer_counts[other_model] - 1)
        new_steps[i] = LayerStep(
            op="single",
            src_a=(other_model, other_layer),
            alpha_attn=cur.alpha_attn,
            alpha_mlp=cur.alpha_mlp,
            loop_tag=cur.loop_tag,
        )
    return genome.with_steps(new_steps, mutation_op="splice_sibling")


def op_blend_slerp_or_ties(
    genome: Genome,
    rng: random.Random,
    _cfg: FrankenConfig,
    layer_counts: list[int],
) -> Genome | None:
    """Blend 1-4 contiguous non-protected layers between parent 0 and parent 1."""
    if len(layer_counts) < 2:
        return None
    mutable = _mutable_indices(genome)
    if not mutable:
        return None
    block_len = rng.randint(1, min(4, len(mutable)))
    start_choices = [i for i in mutable if i + block_len - 1 in mutable]
    start = rng.choice(start_choices) if start_choices else rng.choice(mutable)
    if not start_choices:
        block_len = 1

    merge_op = rng.choice(["slerp", "linear", "ties"])
    blend_t = round(rng.uniform(0.15, 0.85), 4)
    density = round(rng.uniform(0.3, 0.8), 4) if merge_op == "ties" else 0.5

    new_steps = [s.model_copy() for s in genome.steps]
    for i in range(start, start + block_len):
        cur = new_steps[i]
        base_layer = min(cur.src_a[1], layer_counts[0] - 1, layer_counts[1] - 1)
        new_steps[i] = LayerStep(
            op=merge_op,  # type: ignore[arg-type]
            src_a=(0, base_layer),
            src_b=(1, base_layer),
            blend_t=blend_t,
            density=density,
            alpha_attn=cur.alpha_attn,
            alpha_mlp=cur.alpha_mlp,
            loop_tag=cur.loop_tag,
        )
    return genome.with_steps(new_steps, mutation_op=f"blend_{merge_op}")


def op_crossover(
    parent_a: Genome,
    parent_b: Genome,
    rng: random.Random,
    cfg: FrankenConfig,
) -> Genome | None:
    """Combine prefix/suffix of parent_a with middle plateau of parent_b."""
    na, nb = len(parent_a.steps), len(parent_b.steps)
    head_p = cfg.genome.protected_head_layers
    tail_p = cfg.genome.protected_tail_layers
    if na <= head_p + tail_p + 1 or nb <= head_p + tail_p + 1:
        return None

    cut1 = rng.randint(head_p, max(head_p, na - tail_p - 2))
    cut2 = rng.randint(cut1 + 1, na - tail_p)

    b_start = min(cut1, nb - tail_p - 1)
    b_end = min(max(b_start + 1, cut2), nb - tail_p)

    new_steps = (
        [s.model_copy() for s in parent_a.steps[:cut1]]
        + [s.model_copy() for s in parent_b.steps[b_start:b_end]]
        + [s.model_copy() for s in parent_a.steps[cut2:]]
    )
    if len(new_steps) > cfg.genome.max_layers:
        overflow = len(new_steps) - cfg.genome.max_layers
        mid = max(head_p, len(new_steps) // 2 - overflow // 2)
        del new_steps[mid : mid + overflow]
    if len(new_steps) < cfg.genome.min_layers:
        return None

    return parent_a.with_steps(
        new_steps,
        mutation_op="crossover",
        parent_ids=[parent_a.genome_id, parent_b.genome_id],
    )


def op_continuous_refine(
    genome: Genome,
    rng: random.Random,
    cfg: FrankenConfig,
    sigma: float | None = None,
) -> Genome:
    """Gradient-free (1+lambda) ES perturbation of alpha_attn, alpha_mlp, and blend_t."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    step_sigma = sigma if sigma is not None else cfg.evolution.refine_sigma
    protected = genome.protected_step_positions

    new_steps: list[LayerStep] = []
    # Sparse mask so refinement nudges a focused subset of parameters cleanly
    mut_prob = 0.55 if len(genome.steps) > 8 else 1.0
    changed = False

    for i, s in enumerate(genome.steps):
        if i in protected:
            # Keep attention sinks alive (tiny safe jitter optional, floor 0.75)
            new_steps.append(s.model_copy())
            continue

        aa = s.alpha_attn
        am = s.alpha_mlp
        bt = s.blend_t
        if float(np_rng.random()) < mut_prob:
            # Gently amplify or decay residual branch scales
            aa = _clamp(aa + float(np_rng.normal(0.0, step_sigma)), 0.0, 1.5)
            am = _clamp(am + float(np_rng.normal(0.0, step_sigma)), 0.0, 1.5)
            changed = True
        if s.op != "single" and float(np_rng.random()) < mut_prob:
            bt = _clamp(bt + float(np_rng.normal(0.0, step_sigma)), 0.0, 1.0)
            changed = True

        new_steps.append(
            s.model_copy(
                update={
                    "alpha_attn": round(aa, 4),
                    "alpha_mlp": round(am, 4),
                    "blend_t": round(bt, 4) if s.op != "single" else 0.0,
                }
            )
        )

    if not changed:
        mutable = _mutable_indices(genome)
        if mutable:
            idx = rng.choice(mutable)
            cur = new_steps[idx]
            new_steps[idx] = cur.model_copy(
                update={"alpha_attn": round(_clamp(cur.alpha_attn + float(np_rng.normal(0.0, step_sigma)), 0.0, 1.5), 4)}
            )

    return genome.with_steps(new_steps, mutation_op="continuous_refine")


def sample_operator_name(rng: random.Random, cfg: FrankenConfig) -> str:
    w = cfg.evolution.operator_weights
    names = list(ALL_OPERATORS)
    weights = [float(getattr(w, n)) for n in names]
    return rng.choices(names, weights=weights, k=1)[0]


def apply_mutation(
    op_name: str,
    primary: Genome,
    secondary: Genome | None,
    rng: random.Random,
    cfg: FrankenConfig,
    layer_counts: list[int],
) -> Genome:
    """Apply requested operator with safe fallback if topological bounds block it."""
    order = [op_name] + [op for op in ("blend_slerp_or_ties", "splice_sibling", "continuous_refine", "insert_loop", "prune_sublayer", "prune_layer") if op != op_name]

    for candidate_op in order:
        res: Genome | None = None
        if candidate_op == "insert_loop":
            res = op_insert_loop(primary, rng, cfg, layer_counts)
        elif candidate_op == "prune_layer":
            res = op_prune_layer(primary, rng, cfg, layer_counts)
        elif candidate_op == "prune_sublayer":
            res = op_prune_sublayer(primary, rng, cfg, layer_counts)
        elif candidate_op == "splice_sibling":
            res = op_splice_sibling(primary, rng, cfg, layer_counts)
        elif candidate_op == "blend_slerp_or_ties":
            res = op_blend_slerp_or_ties(primary, rng, cfg, layer_counts)
        elif candidate_op == "crossover" and secondary is not None and secondary.genome_id != primary.genome_id:
            res = op_crossover(primary, secondary, rng, cfg)
        elif candidate_op == "continuous_refine":
            res = op_continuous_refine(primary, rng, cfg)

        if res is not None and res.genome_id != primary.genome_id:
            return res

    return op_continuous_refine(primary, rng, cfg, sigma=max(0.05, cfg.evolution.refine_sigma))


def build_gen0_seeds(
    base_num_layers: int,
    instruct_idx: int,
    coder_idx: int,
    instruct_genome_id: str,
    coder_genome_id: str,
    protected_head: int = 2,
    protected_tail: int = 1,
    min_layers: int = 1,
) -> list[Genome]:
    """Build up to 6 deterministic cross-model Gen-0 seed genomes parameterized by N."""
    n = int(base_num_layers)
    protected = default_protected_layers(n, protected_head, protected_tail)
    prot_set = set(protected)
    both_parents = [coder_genome_id, instruct_genome_id]
    half = n // 2
    upper_start = (2 * n) // 3
    seeds: list[Genome] = []

    def _make(op: str, steps: list[LayerStep], embed_src: int, parents: list[str]) -> Genome:
        return Genome(
            parent_ids=parents,
            mutation_op=op,
            base_num_layers=n,
            embed_src=embed_src,
            protected_layers=list(protected),
            steps=steps,
        )

    # 1) seed_slerp_50: SLERP(t=0.50) across all non-protected layers (Coder extremes)
    steps_slerp50 = [
        LayerStep(op="single", src_a=(coder_idx, i))
        if i in prot_set
        else LayerStep(op="slerp", src_a=(coder_idx, i), src_b=(instruct_idx, i), blend_t=0.50)
        for i in range(n)
    ]
    seeds.append(_make("seed_slerp_50", steps_slerp50, coder_idx, both_parents))

    # 2) seed_ties_50: TIES(t=0.50, density=0.60) on intermediate non-protected layers
    steps_ties50 = [
        LayerStep(op="single", src_a=(coder_idx, i))
        if i in prot_set
        else LayerStep(
            op="ties",
            src_a=(coder_idx, i),
            src_b=(instruct_idx, i),
            blend_t=0.50,
            density=0.60,
        )
        for i in range(n)
    ]
    seeds.append(_make("seed_ties_50", steps_ties50, coder_idx, both_parents))

    # 3) seed_coder_low_instruct_high: 0..N//2-1 Coder, N//2..N-1 Instruct
    steps_cl_ih = [
        LayerStep(op="single", src_a=(coder_idx, i))
        if i < half
        else LayerStep(op="single", src_a=(instruct_idx, i))
        for i in range(n)
    ]
    seeds.append(_make("seed_coder_low_instruct_high", steps_cl_ih, coder_idx, both_parents))

    # 4) seed_instruct_low_coder_high: 0..N//2-1 Instruct, N//2..N-1 Coder
    steps_il_ch = [
        LayerStep(op="single", src_a=(instruct_idx, i))
        if i < half
        else LayerStep(op="single", src_a=(coder_idx, i))
        for i in range(n)
    ]
    seeds.append(_make("seed_instruct_low_coder_high", steps_il_ch, instruct_idx, both_parents))

    # 5) seed_coder_slerp_upper: Coder base + SLERP(t=0.35) with Instruct on upper third non-protected
    steps_upper = [
        LayerStep(op="slerp", src_a=(coder_idx, i), src_b=(instruct_idx, i), blend_t=0.35)
        if (i >= upper_start and i not in prot_set)
        else LayerStep(op="single", src_a=(coder_idx, i))
        for i in range(n)
    ]
    seeds.append(_make("seed_coder_slerp_upper", steps_upper, coder_idx, both_parents))

    # 6) seed_pruned_fast_coder: prune ~15-20% evenly spaced non-protected layers (only if N > 6)
    if n > 6:
        mutable = [i for i in range(n) if i not in prot_set]
        target_drop = max(3, min(4, round(n * 0.167)))
        max_drop = max(0, min(len(mutable), n - max(1, min_layers)))
        drop_count = min(target_drop, max_drop)
        if drop_count > 0:
            drop_set: set[int] = set()
            if drop_count == 1:
                drop_set.add(mutable[len(mutable) // 2])
            else:
                step_f = (len(mutable) - 1) / float(drop_count - 1)
                for k in range(drop_count):
                    pos = round(k * step_f)
                    while mutable[pos] in drop_set and pos + 1 < len(mutable):
                        pos += 1
                    drop_set.add(mutable[pos])
            steps_pruned = [
                LayerStep(op="single", src_a=(coder_idx, i))
                for i in range(n)
                if i not in drop_set
            ]
            seeds.append(_make("seed_pruned_fast_coder", steps_pruned, coder_idx, [coder_genome_id]))

    return seeds
