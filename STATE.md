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

- **H0 · Inicialización, sonda de hardware y entorno:** COMPLETADO (`6bb263b`)
  - `franken-evo probe --json`: PASS (`sm_61`, `cuda_available=true`, `gtx1050_hybrid_fp32`)
  - `franken-evo doctor --config configs/gtx1050_qwen05b.yaml`: 14/14 PASS
  - `tests/test_h0_hardware.py`: 5/5 PASS
- **H1 · Genoma IR + VirtualFrankenModel + Híbrido Pascal:** COMPLETADO
  - `tests/test_h1_virtual_model.py`: 7/7 PASS (paridad numérica `< 1e-4` vs `Qwen2ForCausalLM`, KV-cache greedy, SLERP edge cases, `alpha=0` skip, smoke CUDA `gtx1050_hybrid_fp32` en GTX 1050 `< 1600 MiB`)
  - Nota técnica: `transformers 4.57.6` devuelve `hidden_states` directo en `Qwen2DecoderLayer.forward` (no tupla) y exige sincronizar `config.layer_types` con `num_hidden_layers`.
- **H2 · Gates Deterministas + Sandbox + Aislamiento AST G3:** COMPLETADO
  - `evolution_suite.json`: 84 casos (36 FIM + 26 JSON/Tools + 22 Formal/Paramétricos) — 100% referencias PASS, vacío/basura 0%
  - `holdout_suite.json`: 44 casos disjuntos (18 FIM + 12 JSON/Tools + 14 Formal/Paramétricos) — 100% referencias PASS, vacío/basura 0%
  - `tests/test_h2_gates.py`: 6/6 PASS (incluye aislamiento AST de `g3_holdout` y seguridad/timeout de `sandbox.py`)
- **H3 · Motor Evolutivo MAP-Elites + Mutaciones + `--resume`:** COMPLETADO
  - `tests/test_h3_evolution.py`: 3/3 PASS (7 operadores respetan invariantes + zero-init loop, MAP-Elites + Pareto, corte y `--resume` sin duplicados: 2 baselines + 12 mutantes = 14)
- **H4 · Exportador Hugging Face (`alpha` folding) + GGUF/Continue.dev:** COMPLETADO
  - `tests/test_h4_exporter.py`: 1/1 PASS (genoma complejo podado + loop + SLERP + TIES + `alpha_attn=0.35/0.0` + `alpha_mlp=0.72`: recarga con `trust_remote_code=False`, `max_abs_diff < 1e-4`, tokens exactos, `o_proj` exactamente 0 donde `alpha_attn=0.0`)
- **H5 · Consola Web Local + Verificación en Navegador:** COMPLETADO CON NOTA HONESTA
  - `tests/test_h5_web.py`: 2/2 PASS (archivo vacío, `killed_g0`, nombres largos, export, playground)
  - `node --check src/franken_evo/web/static/app.js`: RC=0 (cero errores de sintaxis JS)
  - Servidor real `franken-evo serve` en `http://127.0.0.1:8765` contra `runs/ci_tiny_preview`: 10/10 rutas HTTP 200 (`/`, CSS, JS, `/api/status`, `/api/archive`, `/api/pareto`, `/api/elites`, `/api/genome/{id}`, `/api/playground`, `/api/export`)
  - **Bloqueo honesto en automatización Chrome:** El subagente `browser` reportó `ENOENT` en `DevToolsActivePort` (depuración remota no habilitada en `chrome://inspect/#remote-debugging`). La inspección interactiva en Chrome queda pendiente de habilitar ese flag en el equipo del usuario; no se inventa ninguna verificación visual no ejecutada.
- **H6 · Campaña Evolutiva Real GTX 1050 + Auditoría Holdout G3:** EN CURSO
- **H7 · Revisión Adversarial y Tests de Regresión:** PENDIENTE
- **H8 · Documentación Final, CI y `DONE.flag`:** PENDIENTE
