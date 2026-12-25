# STATE.md · Bitácora viva de `franken-evo`

## Hardware real medido (`franken-evo probe --json`)

- **OS:** `Windows-10-10.0.19045-SP0`
- **Python:** `3.11.0` (en `.venv` aislado dentro del repo)
- **CPU:** `Intel Core i7-7700HQ` (`4C / 8T`)
- **RAM:** `16304.7 MiB` total (`5313.4 MiB` libre al momento de la sonda)
- **GPU:** `NVIDIA GeForce GTX 1050` · Pascal **`sm_61`**
- **VRAM:** `2047.9 MiB` total (`1627.8 MiB` libre con WDDM/escritorio activo)
- **PyTorch / CUDA:** `torch 2.5.1+cu124` · CUDA `12.4` (seleccionado `cu124` porque `cu128`/`torch 2.8+` eliminó `sm_61`)
- **Modo recomendado:** `gtx1050_hybrid_fp32` · Techo duro: `1600 MiB`
- **Políticas bloqueadas:** `compute=fp32`, `bf16=false`, `fp16_autocast=false`, `triton=false`, `torch_compile=false`
- **Nota de disco:** `C:` solo tenía ~1.9 GiB libres al iniciar (`D:` ~41.5 GiB libres), por lo que `.venv`, caché pip/tmp y caché HF local (`.cache/hf`) viven aislados dentro de `d:\APPS\franken-evo`.

## Estado por hitos

- **H0 · Inicialización, sonda de hardware y entorno:** COMPLETADO
  - `franken-evo probe --json`: PASS (`sm_61`, `cuda_available=true`, `gtx1050_hybrid_fp32`)
  - `franken-evo doctor --config configs/gtx1050_qwen05b.yaml`: 14/14 PASS
  - `tests/test_h0_hardware.py`: 5/5 PASS
- **H1 · Genoma IR + VirtualFrankenModel + Híbrido Pascal:** PENDIENTE DE VERIFICACIÓN
- **H2 · Gates Deterministas + Sandbox + Aislamiento AST G3:** PENDIENTE DE VERIFICACIÓN
- **H3 · Motor Evolutivo MAP-Elites + Mutaciones + `--resume`:** PENDIENTE DE VERIFICACIÓN
- **H4 · Exportador Hugging Face (`alpha` folding) + GGUF/Continue.dev:** PENDIENTE DE VERIFICACIÓN
- **H5 · Consola Web Local + Verificación en Navegador:** PENDIENTE DE VERIFICACIÓN
- **H6 · Campaña Evolutiva Real GTX 1050 + Auditoría Holdout G3:** PENDIENTE
- **H7 · Revisión Adversarial y Tests de Regresión:** PENDIENTE
- **H8 · Documentación Final, CI y `DONE.flag`:** PENDIENTE
