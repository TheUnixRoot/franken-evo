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
- **H6 · Campaña Evolutiva Real GTX 1050 + Auditoría Holdout G3:** COMPLETADO
  - Campaña real (`configs/gtx1050_qwen05b.yaml`, `eval_batch_size=8`, `FP32` compute): `15/15` evaluaciones válidas en `2768.88 s` (`2` baselines + `13` mutantes, `0` OOM, `0` crashes, pico VRAM máximo `1372.0 MiB` ≤ `1600 MiB`).
  - Baselines (evo 84 / G3 44): `base_instruct` `15.5%` / `18.2%`, `base_coder` `23.8%` / `20.4%`.
  - Campeón exportado `5bbf3eb3299716b0` (`prune_sublayer` sobre `insert_loop`, `L=25`): evo `23/84 (27.4%)` → G3 ciego `10/44 (22.7%)`, `21.43 tok/s` en G3 (`89.1 s`), `1370.0 MiB` pico VRAM.
  - Exportación real `exports/champion_qwen05b_hf/`: `max_abs_diff = 0.0` (`< 1e-4`), `tokens_match = true`, `trust_remote_code = false`.
  - Nota honesta: automatización Chrome sigue limitada por ausencia de `DevToolsActivePort` en este host; todos los endpoints FastAPI sobre `runs/gtx1050_qwen05b` verificados con HTTP 200. Ver `REPORT.md` completo.
- **H7 · Revisión Adversarial y Tests de Regresión:** COMPLETADO
  - `tests/test_h7_adversarial.py`: 6/6 PASS (extremos SLERP/TIES opuestos/colineales/zero-norm/FP16, genomas vacíos/NaN/OOB, endurecimiento de `sandbox.py` contra `builtins`/`pickle`/`load_extension`/stdout spam/ReDoS sin huérfanos `franken_sb_*`, XSS/traversal/OOM en consola web, paridad exacta `generate_greedy_batch` vs `generate_greedy`, **0.00 MiB de fuga VRAM tras 12 evals consecutivas en GTX 1050** sobre baseline cuBLAS `8.12 MiB`, y genoma extremo **36 capas** con offload *pinned* CPU `<= 1600 MiB`).
- **H8 · Documentación Final, CI y `DONE.flag`:** COMPLETADO
  - `README.md` técnico completo en español con cifras reales verificadas de H6, guía Continue.dev / `llama.cpp` y plantilla de escalado 3B/7B.
  - `.github/workflows/ci.yml` añadido (`ruff check .` + `pytest -q` en CPU).
  - Pasada final completa (`ruff check .`, `pytest -q` 30 tests H0–H7, CLI smoke `probe`/`doctor`/`--help` y API web sobre campaña real) verificada.
  - `DONE.flag` creado.

## Resumen de commits atómicos

- H0 (`6bb263b`) → H1 (`532f23b`) → H2 (`e5047d7`) → H3 (`9f84fdf`) → H4 (`e6ee17f`) → H5 (`7841f4b`) → H6 (`b91b06a`) → H7 (`2cb8de5`) → H8 (`df8ac23`) → H9 (`24c21fc`) → H10 (`eb0a6ee`) → H11 (`3d4999a`) → H12 (`0743531`) → H13 (`505f68f`) → **H14 (soporte `Qwen3ForCausalLM`)**

## H14 · Soporte `Qwen3ForCausalLM`, `enable_thinking=False` y baseline real `Qwen3-0.6B`

- **Cambios:** `ArchSpec` / `get_arch_spec` en `virtual_model.py` (`qwen2` y `qwen3`, guard contra mezcla de arquitecturas), exportador dinámico en `exporter.py`, `model_type` opcional en `SyntheticTinyConfig` (`config.py`), `enable_thinking=False` automático en `format_instruct_prompt` (`g1_fim_json.py`), `configs/gtx1050_qwen3_06b.yaml` (`Qwen/Qwen3-0.6B` + `suayptalha/Qwen3-0.6B-Code-Expert`, Apache-2.0, `28L`, `hidden=1024`, `head_dim=128`, `16/8` GQA).
- **Verificación:** `ruff check .` limpio, **`45/45` pytest PASS** (incluye `tests/test_qwen3.py`: paridad logits `< 1e-4`, paridad batch, export round-trip `AutoModelForCausalLM(..., trust_remote_code=False)` con `o_proj=0`, rechazo `qwen2+qwen3` y toggle `enable_thinking=False`), `doctor` `14/14 PASS`.
- **`eval-base` real GTX 1050 (`runs/gtx1050_qwen3_06b/baselines_qwen3.json`, `0` OOM, `≤ 1448 MiB` VRAM):**
  - `Qwen/Qwen3-0.6B` (`f365dfbbabd70df2`, `L=28`): Evo **`27.4%`** (`FIM=0.0%`, `JSON=42.3%`, `Formal=54.5%`), `ppl=6.29`, `14.6 tok/s`, VRAM **`1448 MiB`**, `264.6 s` *(0 `<think>` en JSON/Formal; 13 fallos JSON por `markdown_fence_forbidden`)*.
  - `suayptalha/Qwen3-0.6B-Code-Expert` (`9466a8247aabd16b`, `L=28`): Evo **`26.2%`** (`FIM=19.4%`, `JSON=7.7%`, **`Formal=59.1%`**), `ppl=5.72`, `11.9 tok/s`, VRAM **`1420 MiB`**, `280.5 s` *(24 fallos JSON por `markdown_fence_forbidden`)*.
- **Nota honesta:** ambos padres son muy fuertes en `Formal` (`54.5–59.1%`, superando a `Qwen2.5-0.5B`) y ortogonales en JSON crudo (`42.3%` vs `7.7%`), pero `Qwen3-0.6B` pierde FIM nativo por el post-entrenamiento de razonamiento (`</think>` en FIM SQL). Para maximizar FIM en Qwen3 también se puede probar `Qwen/Qwen3-0.6B-Base` cambiando una sola línea del YAML.

## H13 · Publicación unificada en Hugging Face (`Theunixroot`)

- Repos consolidados (`BF16` `safetensors` + `GGUF` `BF16`/`Q8_0`/`Q4_K_M` juntos; antiguos `-GGUF` eliminados):
  - `Theunixroot/Qwen2.5-0.5B-FrankenEvo-CoderInstruct-Hybrid-30L` (`10f9e1eb174d3038`, `16` archivos, `finite=true`, `top1_match=true`)
  - `Theunixroot/Qwen2.5-0.5B-FrankenEvo-FastFIM-25L` (`fd19b71f449c701d`, `16` archivos, `finite=true`, `top1_match=true`)
- Colección actualizada (`2` modelos): `https://huggingface.co/collections/Theunixroot/qwen25-05b-frankenevo-zero-gradient-evolutionary-merges-6b301dd4cafd9fb2b2b6ad54`
- `.cache/hf_staging/` limpiado tras verificación remota (`D:` libre: `24.67 GB`, `C:` libre: `7653.2 MB`).

## H12 · Saneamiento seguro, GGUF (`Q8_0`/`Q4_K_M`), benchmark `llama.cpp` y push

- **Fase 1 · Saneamiento seguro de disco (antes → después):**
  - **`C:`:** `4007.8 MB` → **`7699.1 MB`** libres (**`+3691.3 MB`** recuperados; eliminados duplicados HF `Qwen2.5-0.5B-Instruct` `953.3 MB` y `Qwen2.5-Coder-0.5B-Instruct` `942.3 MB` tras verificar copias íntegras en `D:`, y temporales `%LOCALAPPDATA%\Temp` `>24h` `~1836.9 MB`; `uv\cache` `132 MB < 200 MB` intacto; `C:` > `1 GB`, no hizo falta listado Top-10).
  - **`D:`:** `26.28 GB` → **`27.63 GB`** libres (eliminado export histórico H6 `exports/champion_qwen05b_hf/` `1956.7 MB`, conservados ambos ganadores `v2`).
- **Fase 2 · Conversión GGUF (`llama.cpp b13723`, `win-cuda-12.4-x64`, detecta `NVIDIA GeForce GTX 1050 sm_61`):**
  - `gguf-0.19.0`, `sentencepiece-0.2.3` y `protobuf-7.37.1` instalados en `.venv` (caché en `D:\APPS\franken-evo\.cache`).
  - `exports/gguf/franken-qwen05b-hybrid-10f9e1eb-30L-q8_0.gguf`: `597.19 MiB` | `sha256=8d4da538c66d82e7777d7f2c28d884590634213ae4529cd633af221c9939ad0e`
  - `exports/gguf/franken-qwen05b-hybrid-10f9e1eb-30L-q4_k_m.gguf`: `437.22 MiB` | `sha256=9c0d7bff0b3cbe13e353311f609f0af0b728e6883c6435ce258ff31661ef6c6e`
  - `exports/gguf/franken-qwen05b-fastfim-fd19b71f-25L-q8_0.gguf`: `521.59 MiB` | `sha256=18bb8ca79845263fa5d8bdc385b0ddefcd73172ba204c93ebeb81f3666090ce0`
  - `exports/gguf/franken-qwen05b-fastfim-fd19b71f-25L-q4_k_m.gguf`: `389.76 MiB` | `sha256=2d27577eda1688fc033ae6afe3dc5267d862c4714fe85be9e8bb1f062f7c17ec`
  - Intermedios `f16.gguf` borrados tras cuantizar; registrado en `exports/gguf/MANIFEST.json`.
- **Fase 3 · Smoke FIM/JSON y `llama-bench` (`-ngl 99`, GTX 1050 CUDA 12.4):**
  - `10f9e1eb 30L Q8_0`: `pp512=2395.72 ± 2.32`, `tg128=71.48 ± 0.33 tok/s` | FIM `FAIL (AssertionError, range(2, n))` | JSON **`PASS`**.
  - `10f9e1eb 30L Q4_K_M`: `pp512=2170.45 ± 13.61`, `tg128=90.34 ± 0.24 tok/s` | FIM `FAIL (AssertionError, range(2, n))` | JSON **`PASS`**.
  - `fd19b71f 25L Q8_0`: `pp512=2845.88 ± 26.01`, `tg128=81.64 ± 0.40 tok/s` | FIM **`PASS`** | JSON `FAIL (markdown_fence_forbidden)`.
  - `fd19b71f 25L Q4_K_M`: `pp512=2591.59 ± 22.69`, `tg128=102.65 ± 0.31 tok/s` | FIM `FAIL (AssertionError, range(2, n))` | JSON `FAIL (markdown_fence_forbidden)`.
  - Verificación empírica `25L` vs `30L`: **`1.14×`** en `tg128` (`1.19×` en `pp512`), confirmando la nota de `H11` frente al `1.49×` en `VirtualFrankenModel`.
  - Kits creados en `exports/gguf/`: `llama_cpp_smoke.json`, `continue_config_snippet.{yaml,json}`, `HF_MODEL_CARD_hybrid_10f9e1eb.md`, `HF_MODEL_CARD_fastfim_fd19b71f.md` (sin subir nada a Hugging Face).
- **Fase 4 · Higiene Git:** `.gitignore` reforzado explícitamente con `*.safetensors`, `*.gguf`, `*.bin`, `*.pt`.

## H10 · Pre-filtro estratificado `G1-lite` y 6 semillas Gen 0

- **Configuración:** `evaluation.g1_lite` (`enabled: true`, `6` FIM + `6` JSON + `4` Formal = `16` casos estratificados deterministas) con 4 reglas *niche-safe* y reutilización exacta (0 doble evaluación); 6 semillas Gen 0 parametrizadas por `N`; alias `--run-dir` en `franken-evo evolve`; contador `Killed G1-Lite` y badges `killed_g1_lite`/`seed` en consola web.
- **Verificación:** `node --check app.js` RC=0, `ruff check .` limpio, **`40/40` tests PASS** (incluyendo `tests/test_h10_g1lite_seeds.py` y aislamiento AST de `g3_holdout.py`; con `--basetemp` en `D:` porque `C:` llegó a `0 MB` libres).
- **Verificación corta GTX 1050 (`runs/gtx1050_qwen05b_v2`, sin G3 audit, sin tocar histórico `runs/gtx1050_qwen05b/`):**
  - `14` registros (`2` bases + `6` semillas + `6` mutantes) en `1962.47 s` (`max_wall_minutes_reached`), `0` OOM, pico VRAM `1372.0 MiB` ≤ `1600 MiB`.
  - `evaluated`: `10` (promedio `191.9 s`), `killed_g0`: `3` (`1.3–1.4 s`), **`killed_g1_lite`: `1`** (`37.8 s`, **5.1× más rápido** que la media completa).
  - API web verificada sobre `v2`: `{'evaluated': 10, 'killed_g0': 3, 'killed_g1_lite': 1, 'oom_skipped': 0}`, `best=67ac0298cdd98ce8`.

## H11 · Campaña diurna `v2` (6.55 h), auditoría ciega G3 y exports verificados

- **Campaña `runs/gtx1050_qwen05b_v2`:** `144` registros (`99` `evaluated`, `33` `killed_g1_lite` en `55.8 s` medios vs `218.8 s` completos = **`3.92×`**, `12` `killed_g0` en `1.64 s`, `0` OOM), pico VRAM **`1410.0 MiB` ≤ `1600 MiB`**, `6/9` nichos MAP-Elites, `5` Pareto, ahorro estimado `133.1 min`.
- **Auditoría ciega G3 (`44` casos):** **5/5 campeones de Pareto superaron a ambos bases** (`base_instruct`: `17/44 = 38.6%`, `base_coder`: `16/44 = 36.4%`).
  - Campeón híbrido G3 `10f9e1eb174d3038` (`L=30`): Evo `42/84 (50.0%)` → **G3 `21/44 (47.7%)`** (`FIM=7/18`, `JSON=9/12`, `F=5/14`, brecha `−2.3 pts`). Exportado y verificado en `exports/champion_v2_g3_hybrid_10f9e1eb_hf/` (`2241.1 MB`, **`max_abs_diff = 0.0`**, **`tokens_match = true`**).
  - Campeón rápido/equilibrado `fd19b71f449c701d` (`L=25`): Evo `34/84 (40.5%)` → **G3 `19/44 (43.2%)`** (`FIM=9/18`, `JSON=3/12`, `F=7/14`, `18.9 tok/s` en `VirtualFrankenModel`, brecha `+2.7 pts`). Exportado y verificado en `exports/champion_v2_g3_fastfim_fd19b71f_hf/` (`1956.7 MB`, **`max_abs_diff = 0.0`**, **`tokens_match = true`**).
- **Documentación y disco:** `REPORT.md` y `README.md` actualizados (`v2` principal, `H6` histórico). Espacio libre restante en `D:`: **`26.28 GB`** (`C:` en `0 MB`, sin escrituras a `C:`).
- **Pendiente de decisión del usuario:** `git push` no ejecutado por instrucción explícita.

## H9 · Diagnóstico real, multi-EOS FIM, prompt JSON estricto y contraste web

- **Tokenización especial verificada:** tanto `Qwen2.5-Coder-0.5B-Instruct` como `Qwen2.5-0.5B-Instruct` codifican `<|fim_prefix|>` (`151659`), `<|fim_suffix|>` (`151661`), `<|fim_middle|>` (`151660`), `<|fim_pad|>` (`151662`), `<|file_sep|>` (`151664`), `<|endoftext|>` (`151643`) y `<|im_end|>` (`151645`) como tokens únicos.
- **Parches aplicados:** `resolve_stop_token_ids` + `stop_token_ids` en `generate_greedy` / `generate_greedy_batch`; `trim_fim_completion` determinista (sangría duplicada del final de `prefix`, reproducción literal del inicio de `suffix`, corte en `;` SQL) sin relajar `sandbox`/`must_not_match`; `STRICT_JSON_SYSTEM_PROMPT` manteniendo `markdown_fence_forbidden` + `jsonschema` 100 % estrictos; contraste `.lineage-node` (`color: var(--text)`) y scroll horizontal visible / ajuste compacto en `#gateTable`.
- **`eval-base` real GTX 1050 (`runs/gtx1050_qwen05b/baselines_h9.json`, Evo 84):**
  - `base_instruct`: `13/84 (15.5%)` → **`30/84 (35.7%)`** (`FIM: 1→0/36`, **`JSON: 1→19/26 (73.1%)`**, `Formal: 11→11/22`)
  - `base_coder`: `20/84 (23.8%)` → **`33/84 (39.3%)`** (**`FIM: 10→23/36 (63.9%)`**, `JSON: 0→0/26`, `Formal: 10→10/22`)
  - `Multiple statements` en SQL FIM de `base_coder`: `7 → 0`.
  - Tests H9: `tests/test_h9_fixes.py` 5/5 PASS (suite completa: 35/35 PASS).
