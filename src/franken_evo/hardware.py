"""Hardware probe and Pascal sm_61 memory safety guards."""

from __future__ import annotations

import gc
import os
import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any

import psutil

MIB = 1024 * 1024
DEFAULT_GTX1050_VRAM_BUDGET_MIB = 1600
DEFAULT_GTX1050_GC_THRESHOLD_MIB = 1350


@dataclass(frozen=True)
class HardwareReport:
    python_version: str
    platform: str
    cpu_count_physical: int
    cpu_count_logical: int
    ram_total_mib: float
    ram_available_mib: float
    torch_version: str
    cuda_available: bool
    cuda_version: str | None
    gpu_name: str | None
    compute_capability: str | None
    is_pascal_or_older: bool
    vram_total_mib: float
    vram_free_mib: float
    recommended_mode: str
    vram_budget_mib: int
    bf16_allowed: bool
    fp16_autocast_allowed: bool
    triton_allowed: bool
    torch_compile_allowed: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_execution_mode(
    requested_mode: str,
    cuda_available: bool,
    vram_total_mib: float,
    allow_cpu_fallback: bool = True,
) -> str:
    """Resolve the active execution mode according to VRAM budget rules."""
    if requested_mode != "auto":
        if requested_mode in ("gtx1050_hybrid_fp32", "gpu_resident_fp32") and not cuda_available:
            if allow_cpu_fallback:
                return "cpu_fp32"
            raise RuntimeError(f"Mode '{requested_mode}' requires CUDA, but CUDA is unavailable.")
        return requested_mode

    if not cuda_available:
        if allow_cpu_fallback:
            return "cpu_fp32"
        raise RuntimeError("No CUDA device detected and allow_cpu_fallback=False.")
    if vram_total_mib <= 4096.0:
        return "gtx1050_hybrid_fp32"
    if vram_total_mib >= 8192.0:
        return "gpu_resident_fp32"
    # Between 4 GiB and 8 GiB, default conservatively to hybrid FP32.
    return "gtx1050_hybrid_fp32"


def assert_pascal_safe_settings(
    dtype_compute: str = "float32",
    use_bf16: bool = False,
    use_fp16_autocast: bool = False,
    use_triton: bool = False,
    use_torch_compile: bool = False,
) -> None:
    """Enforce the non-negotiable FP32 compute and Pascal sm_61 safety rules."""
    if dtype_compute != "float32":
        raise ValueError(f"Forbidden compute dtype '{dtype_compute}'; compute must always be float32.")
    if use_bf16:
        raise ValueError("bfloat16 is strictly forbidden by hardware policy (Pascal sm_61).")
    if use_fp16_autocast:
        raise ValueError("CUDA float16 autocast is strictly forbidden (NaN/overflow risk on sm_61).")
    if use_triton:
        raise ValueError("Triton is strictly forbidden (requires sm_70+).")
    if use_torch_compile:
        raise ValueError("torch.compile is strictly forbidden on Pascal sm_61.")


def probe_hardware(vram_budget_mib: int = DEFAULT_GTX1050_VRAM_BUDGET_MIB) -> HardwareReport:
    """Inspect CPU, RAM, Python, PyTorch, and CUDA device capabilities."""
    vm = psutil.virtual_memory()
    warnings: list[str] = []

    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = torch.version.cuda
    except Exception as exc:  # pragma: no cover - defensive when torch missing
        return HardwareReport(
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            cpu_count_physical=psutil.cpu_count(logical=False) or 1,
            cpu_count_logical=os.cpu_count() or 1,
            ram_total_mib=round(vm.total / MIB, 1),
            ram_available_mib=round(vm.available / MIB, 1),
            torch_version=f"unavailable ({exc})",
            cuda_available=False,
            cuda_version=None,
            gpu_name=None,
            compute_capability=None,
            is_pascal_or_older=True,
            vram_total_mib=0.0,
            vram_free_mib=0.0,
            recommended_mode="cpu_fp32",
            vram_budget_mib=vram_budget_mib,
            bf16_allowed=False,
            fp16_autocast_allowed=False,
            triton_allowed=False,
            torch_compile_allowed=False,
            warnings=[f"PyTorch import failed: {exc}"],
        )

    gpu_name: str | None = None
    compute_capability: str | None = None
    is_pascal_or_older = False
    vram_total_mib = 0.0
    vram_free_mib = 0.0

    if cuda_available:
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            compute_capability = f"sm_{props.major}{props.minor}"
            is_pascal_or_older = (props.major, props.minor) < (7, 0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_free_mib = round(free_b / MIB, 1)
            vram_total_mib = round(total_b / MIB, 1)
            if is_pascal_or_older:
                warnings.append(
                    f"Detected {gpu_name} ({compute_capability}): Pascal/older architecture. "
                    "FP32 compute enforced; bf16, FP16 autocast, Triton, and torch.compile disabled."
                )
            if vram_total_mib <= 4096.0 and vram_budget_mib > 1600:
                warnings.append(
                    f"Clamping effective VRAM budget recommendation to 1600 MiB for {vram_total_mib:.0f} MiB GPU."
                )
        except Exception as exc:
            warnings.append(f"CUDA available but device query failed: {exc}")
            cuda_available = False
    else:
        warnings.append("CUDA is not available; falling back to cpu_fp32 mode.")

    recommended_mode = select_execution_mode("auto", cuda_available, vram_total_mib)
    effective_budget = (
        min(vram_budget_mib, DEFAULT_GTX1050_VRAM_BUDGET_MIB)
        if cuda_available and vram_total_mib <= 4096.0
        else vram_budget_mib
    )

    return HardwareReport(
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        cpu_count_physical=psutil.cpu_count(logical=False) or 1,
        cpu_count_logical=os.cpu_count() or 1,
        ram_total_mib=round(vm.total / MIB, 1),
        ram_available_mib=round(vm.available / MIB, 1),
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_name=gpu_name,
        compute_capability=compute_capability,
        is_pascal_or_older=is_pascal_or_older,
        vram_total_mib=vram_total_mib,
        vram_free_mib=vram_free_mib,
        recommended_mode=recommended_mode,
        vram_budget_mib=effective_budget,
        bf16_allowed=False,
        fp16_autocast_allowed=False,
        triton_allowed=False,
        torch_compile_allowed=False,
        warnings=warnings,
    )


def get_cuda_memory_stats_mib(device_index: int = 0) -> dict[str, float]:
    """Return current CUDA allocated, reserved, peak allocated, and peak reserved MiB."""
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return {
            "allocated_mib": 0.0,
            "reserved_mib": 0.0,
            "peak_allocated_mib": 0.0,
            "peak_reserved_mib": 0.0,
        }
    return {
        "allocated_mib": round(torch.cuda.memory_allocated(device_index) / MIB, 2),
        "reserved_mib": round(torch.cuda.memory_reserved(device_index) / MIB, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device_index) / MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device_index) / MIB, 2),
    }


def reset_cuda_peak_stats(device_index: int = 0) -> None:
    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            torch.cuda.reset_peak_memory_stats(device_index)
        except RuntimeError:
            pass


def maybe_release_vram(
    threshold_mib: float = DEFAULT_GTX1050_GC_THRESHOLD_MIB,
    force: bool = False,
    device_index: int = 0,
) -> dict[str, float]:
    """Trigger GC and torch.cuda.empty_cache() when forced or reserved VRAM exceeds threshold."""
    import torch

    if not torch.cuda.is_available():
        if force:
            gc.collect()
        return get_cuda_memory_stats_mib(device_index)

    reserved_mib = torch.cuda.memory_reserved(device_index) / MIB
    if force or reserved_mib >= threshold_mib:
        gc.collect()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    return get_cuda_memory_stats_mib(device_index)


def format_hardware_report(report: HardwareReport) -> str:
    """Render a concise human-readable hardware summary."""
    lines = [
        "franken-evo hardware probe",
        f"  Python      : {report.python_version} ({report.platform})",
        f"  CPU         : {report.cpu_count_physical}C / {report.cpu_count_logical}T",
        f"  RAM         : {report.ram_available_mib:.0f} / {report.ram_total_mib:.0f} MiB free",
        f"  PyTorch     : {report.torch_version}",
        f"  CUDA        : {report.cuda_available} (version={report.cuda_version or 'n/a'})",
    ]
    if report.gpu_name:
        lines.append(
            f"  GPU         : {report.gpu_name} ({report.compute_capability}, "
            f"{report.vram_free_mib:.0f} / {report.vram_total_mib:.0f} MiB free)"
        )
    lines.extend(
        [
            f"  Mode        : {report.recommended_mode}",
            f"  VRAM budget : {report.vram_budget_mib} MiB (hard ceiling)",
            "  Policies    : compute=fp32 | bf16=off | fp16_autocast=off | triton=off | compile=off",
        ]
    )
    for w in report.warnings:
        lines.append(f"  [WARN] {w}")
    return "\n".join(lines)
