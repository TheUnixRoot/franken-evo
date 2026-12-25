"""H0 unit tests: hardware probe, Pascal sm_61 safety guards, and config validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from franken_evo.cli import main as cli_main
from franken_evo.config import load_config
from franken_evo.hardware import (
    assert_pascal_safe_settings,
    probe_hardware,
    select_execution_mode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_select_execution_mode_rules() -> None:
    assert select_execution_mode("auto", cuda_available=False, vram_total_mib=0) == "cpu_fp32"
    assert (
        select_execution_mode("auto", cuda_available=True, vram_total_mib=2048)
        == "gtx1050_hybrid_fp32"
    )
    assert (
        select_execution_mode("auto", cuda_available=True, vram_total_mib=4096)
        == "gtx1050_hybrid_fp32"
    )
    assert (
        select_execution_mode("auto", cuda_available=True, vram_total_mib=16384)
        == "gpu_resident_fp32"
    )
    assert (
        select_execution_mode(
            "gpu_resident_fp32", cuda_available=False, vram_total_mib=0, allow_cpu_fallback=True
        )
        == "cpu_fp32"
    )
    with pytest.raises(RuntimeError):
        select_execution_mode(
            "gpu_resident_fp32", cuda_available=False, vram_total_mib=0, allow_cpu_fallback=False
        )


def test_pascal_safety_guards() -> None:
    assert_pascal_safe_settings()
    with pytest.raises(ValueError):
        assert_pascal_safe_settings(dtype_compute="float16")
    with pytest.raises(ValueError):
        assert_pascal_safe_settings(use_bf16=True)
    with pytest.raises(ValueError):
        assert_pascal_safe_settings(use_fp16_autocast=True)
    with pytest.raises(ValueError):
        assert_pascal_safe_settings(use_triton=True)
    with pytest.raises(ValueError):
        assert_pascal_safe_settings(use_torch_compile=True)


def test_all_configs_valid() -> None:
    for cfg_name in ("gtx1050_qwen05b.yaml", "cloud_qwen3b.yaml", "ci_tiny.yaml"):
        cfg = load_config(REPO_ROOT / "configs" / cfg_name)
        assert len(cfg.models) == 2
        assert cfg.runtime.dtype_compute == "float32"


def test_cli_probe_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["probe", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bf16_allowed"] is False
    assert payload["fp16_autocast_allowed"] is False
    assert payload["triton_allowed"] is False
    assert payload["torch_compile_allowed"] is False
    assert payload["recommended_mode"] in ("gtx1050_hybrid_fp32", "gpu_resident_fp32", "cpu_fp32")


def test_probe_hardware_respects_gtx1050_budget() -> None:
    report = probe_hardware(vram_budget_mib=1600)
    assert report.ram_total_mib > 0
    if report.cuda_available and report.vram_total_mib <= 4096.0:
        assert report.vram_budget_mib <= 1600
        assert report.recommended_mode == "gtx1050_hybrid_fp32"
