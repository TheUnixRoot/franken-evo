"""Layer-wise FP32 merge operators (Linear, safe SLERP, TIES-light) and residual alpha folding."""

from __future__ import annotations

import math

import torch

from franken_evo.genome import LayerStep


def linear_merge(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    """Linear interpolation in FP32: (1 - t) * a + t * b."""
    t_f = float(t)
    if t_f <= 0.0:
        return a.to(torch.float32).clone()
    if t_f >= 1.0:
        return b.to(torch.float32).clone()
    af = a.to(torch.float32)
    bf = b.to(torch.float32)
    return torch.lerp(af, bf, t_f)


def slerp_merge(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float,
    dot_threshold: float = 0.9995,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Safe spherical linear interpolation in FP32.

    Falls back gracefully to linear interpolation when tensors are zero-norm,
    nearly collinear, or nearly opposite (guaranteed zero NaNs/Infs).
    """
    t_f = float(t)
    af = a.to(torch.float32)
    bf = b.to(torch.float32)
    if t_f <= 0.0:
        return af.clone()
    if t_f >= 1.0:
        return bf.clone()
    if af.shape != bf.shape:
        raise ValueError(f"SLERP shape mismatch: {tuple(af.shape)} vs {tuple(bf.shape)}")

    norm_a = torch.linalg.vector_norm(af)
    norm_b = torch.linalg.vector_norm(bf)
    if float(norm_a.item()) < eps or float(norm_b.item()) < eps:
        return torch.lerp(af, bf, t_f)

    # Compute cosine similarity in float64 to avoid precision loss on large layers.
    dot = torch.sum((af.reshape(-1) / norm_a) * (bf.reshape(-1) / norm_b)).clamp(-1.0, 1.0)
    dot_val = float(dot.item())
    if not math.isfinite(dot_val) or abs(dot_val) >= dot_threshold:
        return torch.lerp(af, bf, t_f)

    theta_0 = math.acos(dot_val)
    sin_theta_0 = math.sin(theta_0)
    if abs(sin_theta_0) < eps:
        return torch.lerp(af, bf, t_f)

    theta_t = theta_0 * t_f
    coeff_a = math.sin(theta_0 - theta_t) / sin_theta_0
    coeff_b = math.sin(theta_t) / sin_theta_0

    ua = af / norm_a
    ub = bf / norm_b
    dir_interp = ua * coeff_a + ub * coeff_b
    dir_norm = torch.linalg.vector_norm(dir_interp)
    target_norm = (1.0 - t_f) * norm_a + t_f * norm_b
    if float(dir_norm.item()) < eps:
        return torch.lerp(af, bf, t_f)
    out = dir_interp * (target_norm / dir_norm)
    if not torch.isfinite(out).all():
        return torch.lerp(af, bf, t_f)
    return out


def ties_light_merge(
    a: torch.Tensor,
    b: torch.Tensor,
    t: float,
    density: float = 0.5,
    anchor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lightweight TIES-inspired merge in FP32.

    - Without explicit `anchor`: trims the delta `b - a` to its top-`density` fraction
      by magnitude and applies `a + t * trimmed_delta`.
    - With explicit `anchor`: computes task vectors `da = a - anchor`, `db = b - anchor`,
      trims each to top-`density`, elects dominant sign by weighted magnitude sum, and
      computes the disjoint mean along the elected sign.
    """
    t_f = float(t)
    d_f = max(min(float(density), 1.0), 1e-6)
    af = a.to(torch.float32)
    bf = b.to(torch.float32)
    if t_f <= 0.0:
        return af.clone()
    if t_f >= 1.0 and d_f >= 1.0:
        return bf.clone()
    if af.shape != bf.shape:
        raise ValueError(f"TIES shape mismatch: {tuple(af.shape)} vs {tuple(bf.shape)}")

    if anchor is None:
        delta = bf - af
        if d_f < 1.0 and delta.numel() > 1:
            k = max(1, int(math.ceil(delta.numel() * d_f)))
            flat_abs = delta.abs().reshape(-1)
            threshold = torch.kthvalue(flat_abs, flat_abs.numel() - k + 1).values
            mask = delta.abs() >= threshold
            delta = torch.where(mask, delta, torch.zeros_like(delta))
        return af + t_f * delta

    anc = anchor.to(torch.float32)
    da = af - anc
    db = bf - anc

    def _trim(x: torch.Tensor) -> torch.Tensor:
        if d_f >= 1.0 or x.numel() <= 1:
            return x
        k = max(1, int(math.ceil(x.numel() * d_f)))
        flat_abs = x.abs().reshape(-1)
        thr = torch.kthvalue(flat_abs, flat_abs.numel() - k + 1).values
        return torch.where(x.abs() >= thr, x, torch.zeros_like(x))

    ta = _trim(da)
    tb = _trim(db)
    wa = 1.0 - t_f
    wb = t_f
    elected_sign = torch.sign(wa * ta + wb * tb)
    keep_a = (torch.sign(ta) == elected_sign) & (ta != 0)
    keep_b = (torch.sign(tb) == elected_sign) & (tb != 0)
    num = torch.where(keep_a, wa * ta, torch.zeros_like(ta)) + torch.where(
        keep_b, wb * tb, torch.zeros_like(tb)
    )
    den = torch.where(keep_a, torch.full_like(ta, wa), torch.zeros_like(ta)) + torch.where(
        keep_b, torch.full_like(tb, wb), torch.zeros_like(tb)
    )
    merged_delta = torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros_like(num))
    return anc + merged_delta


def merge_tensor(
    a: torch.Tensor,
    b: torch.Tensor,
    op: str,
    blend_t: float,
    density: float = 0.5,
) -> torch.Tensor:
    if op == "linear":
        return linear_merge(a, b, blend_t)
    if op == "slerp":
        return slerp_merge(a, b, blend_t)
    if op == "ties":
        return ties_light_merge(a, b, blend_t, density=density)
    raise ValueError(f"Unsupported merge op: {op!r}")


def fold_residual_scales_into_state_dict(
    state_dict: dict[str, torch.Tensor],
    alpha_attn: float,
    alpha_mlp: float,
) -> dict[str, torch.Tensor]:
    """Fold residual branch scales exactly into Qwen2 o_proj and down_proj tensors (FP32)."""
    aa = float(alpha_attn)
    am = float(alpha_mlp)
    for key in list(state_dict.keys()):
        if key.endswith("self_attn.o_proj.weight") or key.endswith("self_attn.o_proj.bias"):
            if aa == 0.0:
                state_dict[key] = torch.zeros_like(state_dict[key], dtype=torch.float32)
            elif aa != 1.0:
                state_dict[key] = state_dict[key].to(torch.float32) * aa
        elif key.endswith("mlp.down_proj.weight") or key.endswith("mlp.down_proj.bias"):
            if am == 0.0:
                state_dict[key] = torch.zeros_like(state_dict[key], dtype=torch.float32)
            elif am != 1.0:
                state_dict[key] = state_dict[key].to(torch.float32) * am
    return state_dict


def materialize_step_state_dict(
    step: LayerStep,
    sd_a: dict[str, torch.Tensor],
    sd_b: dict[str, torch.Tensor] | None = None,
    storage_dtype: torch.dtype = torch.float32,
    apply_alpha_folding: bool = True,
) -> dict[str, torch.Tensor]:
    """Materialize a single LayerStep's weights in FP32, fold alphas, and cast to storage_dtype."""
    out: dict[str, torch.Tensor] = {}
    if step.op == "single":
        for k, va in sd_a.items():
            out[k] = va.to(device="cpu", dtype=torch.float32).clone()
    else:
        if sd_b is None:
            raise ValueError(f"op='{step.op}' requires sd_b")
        keys_a = set(sd_a.keys())
        keys_b = set(sd_b.keys())
        if keys_a != keys_b:
            missing = sorted(keys_a ^ keys_b)
            raise ValueError(f"Layer state_dict keys mismatch between parents: {missing[:6]}")
        for k in sd_a:
            out[k] = merge_tensor(
                sd_a[k].to(device="cpu"),
                sd_b[k].to(device="cpu"),
                op=step.op,
                blend_t=step.blend_t,
                density=step.density,
            )

    if apply_alpha_folding:
        fold_residual_scales_into_state_dict(out, step.alpha_attn, step.alpha_mlp)

    if storage_dtype != torch.float32:
        for k in list(out.keys()):
            out[k] = out[k].to(dtype=storage_dtype)
    return out
