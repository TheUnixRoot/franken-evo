# REPORT.md · Informe Empírico (`v2` Principal + Histórico `H6`)

**Fecha:** 2026-12-26  
**Presupuesto de API:** **0 tokens / 0 €** (100 % local y determinista)

---

## 1. Hardware y Configuración

- **GPU:** `NVIDIA GeForce GTX 1050` · Pascal `sm_61` · `2047.9 MiB` VRAM total (`1627.8 MiB` libre al inicio con WDDM activo)
- **CPU / RAM:** `Intel Core i7-7700HQ` (`4C/8T`) · `16304.7 MiB` RAM
- **Stack:** `Python 3.11.0`, `torch 2.5.1+cu124`, `CUDA 12.4`, `transformers 4.57.6`
- **Modo:** `gtx1050_hybrid_fp32` (pesos base en CPU RAM FP16: `942.29 + 942.29 = 1884.58 MiB`; caché de capas GPU FP16 hasta `760 MiB`, exceso a RAM *pinned*; cómputo **siempre FP32**; `bf16`, `fp16_autocast`, `Triton` y `torch.compile` bloqueados)
- **Modelos base:**
  - `model_0` (`instruct`): `Qwen/Qwen2.5-0.5B-Instruct` (24 capas)
  - `model_1` (`coder`): `Qwen/Qwen2.5-Coder-0.5B-Instruct` (24 capas)
- **Baterías deterministas (post-H9, sin relajar `jsonschema` ni *sandboxes*):**
  - Evolución (`evolution_suite.json`): `84` casos (`36` FIM nativo + `26` JSON/Tools estricto sin *markdown fences* + `22` Formal/Paramétricos)
  - Holdout ciego (`holdout_suite.json`, jamás tocado durante la evolución): `44` casos (`18` FIM + `12` JSON/Tools + `14` Formal/Paramétricos)
  - Prompts: `<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>` crudo en FIM (con parada multi-EOS + recorte determinista de *suffix*/sangría duplicada); `chat_template` nativo con `STRICT_JSON_SYSTEM_PROMPT` en JSON y `DEFAULT_FORMAL_SYSTEM_PROMPT` en Formal.

---

## 2. Campaña Principal `v2` (`runs/gtx1050_qwen05b_v2`, H9+H10)

- **Presupuesto:** `--resume --max-mutants 250 --max-wall-minutes 360` · parada limpia por `max_wall_minutes_reached` en **`23566.49 s` (`6.55 h`)**
- **Volumen:** **`144` registros totales** (`2` baselines + `6` semillas Gen 0 + `136` mutantes = `mutants_done: 142`)
- **Estados:** **`99` `evaluated`**, **`33` `killed_g1_lite`**, **`12` `killed_g0`**, **`0` `oom_skipped`**
- **Eficiencia real de `G1-lite` y `G0`:**
  - Media evaluación completa (`n=99`): **`218.8 s`**
  - Media `killed_g1_lite` (`n=33`): **`55.8 s`** (**`3.92×` más rápido**)
  - Media `killed_g0` (`n=12`): **`1.64 s`**
  - Ahorro total estimado: **`133.1 min` (~2.2 h)**
- **VRAM máxima PyTorch:** **`1410.0 MiB`** (`190 MiB` bajo el techo duro de `1600 MiB`, `0` OOM en 6.55 h)
- **Nichos MAP-Elites ocupados:** `6 / 9` (`standard:fim_specialist`, `recurrent_deep:fim_specialist`, `standard:balanced`, `recurrent_deep:balanced`, `standard:json_formal_specialist`, `recurrent_deep:json_formal_specialist`)

### Tabla completa `v2`: Evolución (`N=84`) vs. Holdout ciego G3 (`N=44`)

| Genoma | Rol / Operador | L | Evo (84) | Evo FIM (36) | Evo JSON (26) | Evo Formal (22) | PPL | tok/s Evo | VRAM (MiB) | **G3 (44)** | G3 FIM (18) | G3 JSON (12) | G3 Formal (14) | tok/s G3 | Wall G3 (s) | Brecha Evo→G3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `234b01397c2d23b7` | `base_instruct` | 24 | 30/84 (35.7%) | 0/36 (0.0%) | 19/26 (73.1%) | 11/22 (50.0%) | 5.89 | 18.7 | 1330 | 17/44 (38.6%) | 2/18 (11.1%) | **9/12 (75.0%)** | 6/14 (42.9%) | 17.4 | 126.2 | +2.9 pts |
| `e3212a4ce64fe0a1` | `base_coder` | 24 | 33/84 (39.3%) | **23/36 (63.9%)** | 0/26 (0.0%) | 10/22 (45.5%) | 6.29 | 23.3 | 1330 | 16/44 (36.4%) | 8/18 (44.4%) | 0/12 (0.0%) | **8/14 (57.1%)** | 17.6 | 132.0 | −2.9 pts |
| **`10f9e1eb174d3038`** | **`continuous_refine` (#1 G3)** | **30** | 42/84 (50.0%) | 18/36 (50.0%) | 18/26 (69.2%) | 6/22 (27.3%) | 6.97 | 20.7 | 1402 | **21/44 (47.7%)** | 7/18 (38.9%) | **9/12 (75.0%)** | 5/14 (35.7%) | 12.7 | 161.1 | **−2.3 pts** |
| `3fda2bff118d7bc2` | `continuous_refine` | 32 | 43/84 (51.2%) | 15/36 (41.7%) | 20/26 (76.9%) | 8/22 (36.4%) | 6.99 | 17.5 | 1406 | 20/44 (45.5%) | 7/18 (38.9%) | **9/12 (75.0%)** | 4/14 (28.6%) | 14.3 | 172.8 | −5.7 pts |
| **`fd19b71f449c701d`** | **`prune_sublayer` (rápido)** | **25** | 34/84 (40.5%) | 14/36 (38.9%) | 12/26 (46.2%) | 8/22 (36.4%) | 6.58 | **34.6** | 1372 | **19/44 (43.2%)** | **9/18 (50.0%)** | 3/12 (25.0%) | 7/14 (50.0%) | **18.9** | **117.3** | **+2.7 pts** |
| `e482f617b3baacd6` | `insert_loop` (#1 Evo) | 32 | **46/84 (54.8%)** | 18/36 (50.0%) | 19/26 (73.1%) | 9/22 (40.9%) | 6.99 | 17.0 | 1406 | 19/44 (43.2%) | 7/18 (38.9%) | **9/12 (75.0%)** | 3/14 (21.4%) | 10.7 | 202.6 | −11.6 pts |
| `76286d61c0ee6887` | `blend_linear` | 26 | 38/84 (45.2%) | 6/36 (16.7%) | **23/26 (88.5%)** | 9/22 (40.9%) | 6.95 | 21.9 | 1392 | 18/44 (40.9%) | 3/18 (16.7%) | **9/12 (75.0%)** | 6/14 (42.9%) | 16.0 | 118.7 | −4.3 pts |

**5/5 campeones de Pareto superaron a ambos modelos base en el holdout ciego G3.**  
Con `N=44`, 1 caso equivale a `2.27 pts`; en el ganador global **`10f9e1eb174d3038`**, la mejora real es **+4 casos (+9.1 pts)** sobre `base_instruct` y **+5 casos (+11.3 pts)** sobre `base_coder`, con una brecha mínima de generalización (`−2.3 pts`), mientras que el #1 en Evo (`e482f617b3baacd6`, `54.8%`) sufrió sobreajuste parcial en `Formal` (`40.9% → 21.4%`, brecha `−11.6 pts`).

---

## 3. Desglose Anatómico Exacto de los Dos Ganadores Exportados

### A) Campeón híbrido G3: `10f9e1eb174d3038` (`L=30`, `embed_src=Coder`, `protected=[0, 1, 23]`)

- **Resumen estructural:** `27` capas puras `Coder`, `0` capas puras `Instruct`, **`3` mezclas `LINEAR(Instruct, Coder)`**, **`7` pasos en bucle**, **`1` rama de atención podada** (`alpha_attn=0.0`), **`1` rama MLP podada** (`alpha_mlp=0.0`), y capa **`Coder:L18` eliminada por completo** (`step[24]=L17 → step[25]=L19`).
- **Hallazgo arquitectónico:** la evolución inyectó un micro-circuito recurrente en `L4–L5` mezclando **~66–70 % `Instruct` + ~30–34 % `Coder`** (`t=0.302` y `t=0.344`, donde `0=Instruct` y `1=Coder`) con escalas residuales bajas (`0.0000–0.2027`), preservando `FIM=7/18 (38.9%)` mientras recupera el techo completo `JSON=9/12 (75.0%)` de `Instruct`.
- **Linaje:** `e3212a4ce64fe0a1` (`base_coder`, 24L, 39.3%) → `67ac0298cdd98ce8` (`insert_loop`, 25L, 39.3%) → `ced0602e90884afc` (`continuous_refine`, 25L, 39.3%) → `87537909a14406b5` (`insert_loop`, 27L, 39.3%) → `6827df6917cf5262` (`prune_layer`, 26L, 39.3%) → `1f0385c3bbca0e55` (`insert_loop`, 28L, 35.7%) → `923f3a876b7bdf12` (`blend_linear`, 28L, 41.7%) → `35d6cce327bdef39` (`continuous_refine`, 28L, 50.0%) → `f7b8ed99da884baf` (`insert_loop`, 31L, 50.0%) → `c3c690ac8aebe6a4` (`prune_layer`, 30L, 51.2%) → **`10f9e1eb174d3038` (`continuous_refine`, 30L, 50.0% Evo / 47.7% G3)**.

| Step | Origen / Operación | `alpha_attn` | `alpha_mlp` | Etiquetas |
|---:|---|---:|---:|---|
| 0 | `Coder:L0` | 1.0000 | 1.0000 | `SINK` |
| 1 | `Coder:L1` | 1.0000 | 1.0000 | `SINK` |
| 2 | `Coder:L2` | 0.7465 | 1.1840 | |
| 3 | `Coder:L3` | 0.8469 | 0.8609 | |
| 4 | `Coder:L4` | 0.8919 | 0.8059 | |
| 5 | `Coder:L5` | 1.0894 | 0.9436 | |
| 6 | `Coder:L4` | 0.1478 | 0.1033 | `loop_2` |
| 7 | `Coder:L5` | 0.0676 | **0.0000** | `loop_2`, `PRUNE_MLP` |
| 8 | `LINEAR(Instruct:L4, Coder:L4, t=0.302)` | **0.0000** | 0.2027 | `loop_4`, `PRUNE_ATTN` |
| 9 | `Coder:L5` | 0.1083 | 0.0648 | `loop_6` |
| 10 | `LINEAR(Instruct:L4, Coder:L4, t=0.302)` | 0.0013 | 0.0315 | `loop_6` |
| 11 | `LINEAR(Instruct:L5, Coder:L5, t=0.344)` | 0.0623 | 0.1999 | `loop_4` |
| 12 | `Coder:L6` | 1.3561 | 1.1185 | |
| 13 | `Coder:L7` | 1.0902 | 0.9355 | |
| 14 | `Coder:L8` | 1.0084 | 1.0853 | |
| 15 | `Coder:L8` | 0.0733 | 0.1102 | `loop_1` |
| 16 | `Coder:L9` | 1.0000 | 1.0000 | |
| 17 | `Coder:L10` | 0.9773 | 0.9514 | |
| 18 | `Coder:L11` | 1.1046 | 1.0866 | |
| 19 | `Coder:L12` | 0.9438 | 1.0789 | |
| 20 | `Coder:L13` | 1.0493 | 1.1073 | |
| 21 | `Coder:L14` | 1.1039 | 1.1427 | |
| 22 | `Coder:L15` | 1.0715 | 1.0085 | |
| 23 | `Coder:L16` | 1.0732 | 0.9792 | |
| 24 | `Coder:L17` | 1.0478 | 0.7264 | |
| 25 | `Coder:L19` *(L18 eliminada)* | 0.9144 | 1.0968 | |
| 26 | `Coder:L20` | 1.0717 | 1.0112 | |
| 27 | `Coder:L21` | 0.9300 | 1.2473 | |
| 28 | `Coder:L22` | 1.1112 | 0.9837 | |
| 29 | `Coder:L23` | 1.0000 | 1.0000 | `SINK` |

### B) Campeón rápido/equilibrado FIM: `fd19b71f449c701d` (`L=25`, `embed_src=Coder`, `protected=[0, 1, 23]`)

- **Resumen estructural:** `21` capas puras `Coder`, `0` capas puras `Instruct`, **`4` mezclas `LINEAR(Instruct, Coder, t=0.778)`** en `L18–L21` (`22.2 % Instruct + 77.8 % Coder`), **`1` paso en bucle** (`loop_1` en `step[9]`), y **`1` rama MLP podada** (`step[19].alpha_mlp=0.0`).
- **Linaje:** `e3212a4ce64fe0a1` (`base_coder`, 24L, 39.3%) → `67ac0298cdd98ce8` (`insert_loop`, 25L, 39.3%) → `ced0602e90884afc` (`continuous_refine`, 25L, 39.3%) → `08e9e190ce4e2771` (`blend_linear`, 25L, 39.3%) → **`fd19b71f449c701d` (`prune_sublayer`, 25L, 40.5% Evo / 43.2% G3)**.

| Step | Origen / Operación | `alpha_attn` | `alpha_mlp` | Etiquetas |
|---:|---|---:|---:|---|
| 0 | `Coder:L0` | 1.0000 | 1.0000 | `SINK` |
| 1 | `Coder:L1` | 1.0000 | 1.0000 | `SINK` |
| 2 | `Coder:L2` | 0.7907 | 1.0795 | |
| 3 | `Coder:L3` | 1.0000 | 1.0000 | |
| 4 | `Coder:L4` | 0.9778 | 0.9128 | |
| 5 | `Coder:L5` | 1.0000 | 1.0000 | |
| 6 | `Coder:L6` | 1.1104 | 1.0660 | |
| 7 | `Coder:L7` | 1.0739 | 0.9000 | |
| 8 | `Coder:L8` | 1.0000 | 1.0000 | |
| 9 | `Coder:L8` | 0.0733 | 0.1102 | `loop_1` |
| 10 | `Coder:L9` | 1.0000 | 1.0000 | |
| 11 | `Coder:L10` | 0.9773 | 0.9514 | |
| 12 | `Coder:L11` | 1.0395 | 1.0386 | |
| 13 | `Coder:L12` | 1.1435 | 0.9530 | |
| 14 | `Coder:L13` | 1.0079 | 1.0326 | |
| 15 | `Coder:L14` | 0.9533 | 0.9721 | |
| 16 | `Coder:L15` | 1.0265 | 1.0157 | |
| 17 | `Coder:L16` | 1.0000 | 1.0000 | |
| 18 | `Coder:L17` | 0.8487 | 0.8897 | |
| 19 | `LINEAR(Instruct:L18, Coder:L18, t=0.778)` | 0.9300 | **0.0000** | `PRUNE_MLP` |
| 20 | `LINEAR(Instruct:L19, Coder:L19, t=0.778)` | 0.9144 | 1.0968 | |
| 21 | `LINEAR(Instruct:L20, Coder:L20, t=0.778)` | 1.0719 | 1.0637 | |
| 22 | `LINEAR(Instruct:L21, Coder:L21, t=0.778)` | 1.1005 | 1.1072 | |
| 23 | `Coder:L22` | 0.9154 | 0.9408 | |
| 24 | `Coder:L23` | 1.0000 | 1.0000 | `SINK` |

> **Nota técnica honesta sobre velocidad (`18.9 tok/s` en G3 / `34.6 tok/s` en Evo):** la ventaja de velocidad medida para `fd19b71f449c701d` aplica dentro de `VirtualFrankenModel`, donde `skip_zero_alpha=True` omite ejecutar la subcapa cuya escala es `alpha = 0.0` (ahorrando el paso MLP de `step[19]`). En los exports estándar de `Qwen2ForCausalLM` / `llama.cpp` (`convert_hf_to_gguf.py`), las proyecciones plegadas a cero (`o_proj` / `down_proj`) **siguen almacenadas como matrices completas en cero y se ejecutan con el coste estándar de todas las capas** (`30` en `10f9e1eb174d3038`, `25` en `fd19b71f449c701d`).

---

## 4. Exportaciones Hugging Face Verificadas (`trust_remote_code=False`)

| Directorio exportado | Genoma | L | Tamaño en `D:` | `max_abs_diff` FP32 | `tokens_match` |
|---|---|---:|---:|---:|---|
| `exports/champion_v2_g3_hybrid_10f9e1eb_hf/` | `10f9e1eb174d3038` | 30 | `2241.1 MB` | **`0.0`** | **`true`** |
| `exports/champion_v2_g3_fastfim_fd19b71f_hf/` | `fd19b71f449c701d` | 25 | `1956.7 MB` | **`0.0`** | **`true`** |

*(El export histórico de H6 `exports/champion_qwen05b_hf/` fue eliminado en `H12` para liberar espacio en `D:`; sus métricas siguen registradas en la sección 6.)*

---

## 5. Artefactos GGUF y Benchmark Real en `llama.cpp` (`H12`)

Conversión y cuantización realizadas localmente con `llama.cpp b13723` (`convert_hf_to_gguf.py` + `llama-quantize.exe`, `win-cuda-12.4-x64`) en `exports/gguf/` (intermedios `f16` eliminados inmediatamente). Smoke tests y `llama-bench` ejecutados en la **NVIDIA GeForce GTX 1050 (`sm_61`, CUDA 12.4, `-ngl 99`)**.

| Artefacto `.gguf` | Genoma | L | Quant | MiB | `pp512` (tok/s) | `tg128` (tok/s) | Smoke FIM (`fibonacci`) | Smoke JSON estricto | SHA256 |
|---|---|---:|---|---:|---:|---:|---|---|---|
| `franken-qwen05b-hybrid-10f9e1eb-30L-q8_0.gguf` | `10f9e1eb174d3038` | 30 | `Q8_0` | 597.19 | 2395.72 ± 2.32 | 71.48 ± 0.33 | FAIL (`AssertionError`, `range(2, n)`) | **PASS** | `8d4da538c66d82e7777d7f2c28d884590634213ae4529cd633af221c9939ad0e` |
| `franken-qwen05b-hybrid-10f9e1eb-30L-q4_k_m.gguf` | `10f9e1eb174d3038` | 30 | `Q4_K_M` | 437.22 | 2170.45 ± 13.61 | 90.34 ± 0.24 | FAIL (`AssertionError`, `range(2, n)`) | **PASS** | `9c0d7bff0b3cbe13e353311f609f0af0b728e6883c6435ce258ff31661ef6c6e` |
| `franken-qwen05b-fastfim-fd19b71f-25L-q8_0.gguf` | `fd19b71f449c701d` | 25 | `Q8_0` | 521.59 | 2845.88 ± 26.01 | 81.64 ± 0.40 | **PASS** | FAIL (`markdown_fence_forbidden`) | `18bb8ca79845263fa5d8bdc385b0ddefcd73172ba204c93ebeb81f3666090ce0` |
| `franken-qwen05b-fastfim-fd19b71f-25L-q4_k_m.gguf` | `fd19b71f449c701d` | 25 | `Q4_K_M` | 389.76 | 2591.59 ± 22.69 | 102.65 ± 0.31 | FAIL (`AssertionError`, `range(2, n)`) | FAIL (`markdown_fence_forbidden`) | `2d27577eda1688fc033ae6afe3dc5267d862c4714fe85be9e8bb1f062f7c17ec` |

### Verificación empírica `25L` vs `30L` (`llama.cpp` frente a `VirtualFrankenModel`)

| Entorno | `fd19b71f` (`25L`) | `10f9e1eb` (`30L`) | Ratio `25L / 30L` |
|---|---:|---:|---:|
| `VirtualFrankenModel` G3 (salta `alpha=0.0`) | `18.9 tok/s` | `12.7 tok/s` | **`1.49×`** |
| `llama.cpp` `Q8_0` (`tg128`, `-ngl 99`) | `81.64 tok/s` | `71.48 tok/s` | **`1.14×`** (`pp512`: `1.19×`) |
| `llama.cpp` `Q4_K_M` (`tg128`, `-ngl 99`) | `102.65 tok/s` | `90.34 tok/s` | **`1.14×`** (`pp512`: `1.19×`) |

Esto confirma empíricamente la nota técnica de `H11`: `llama.cpp` ejecuta las proyecciones plegadas a cero al coste completo de sus capas, por lo que la ventaja real de `25L` frente a `30L` en `llama.cpp` es **`~1.14×`** en generación (`~1.19×` en *prompt eval*), no el `1.49×` observado en `VirtualFrankenModel`. Además, a escala `0.5B`, `Q8_0` conserva mejor la precisión FIM (`fd19b71f Q8_0` pasa `fibonacci` mientras `Q4_K_M` introduce un *off-by-one* `range(2, n)`).

*(Kits listos en `exports/gguf/`: `MANIFEST.json`, `llama_cpp_smoke.json`, `continue_config_snippet.{yaml,json}`, `HF_MODEL_CARD_hybrid_10f9e1eb.md` y `HF_MODEL_CARD_fastfim_fd19b71f.md`.)*

### Repositorios públicos en Hugging Face (`H13`)

| Campeón | `safetensors` (`BF16`) | `GGUF` (`BF16` / `Q8_0` / `Q4_K_M`) |
|---|---|---|
| `10f9e1eb174d3038` (`30L`) | [`Theunixroot/franken-qwen05b-hybrid-10f9e1eb-30L`](https://huggingface.co/Theunixroot/franken-qwen05b-hybrid-10f9e1eb-30L) (`1112.99 MiB`) | [`Theunixroot/franken-qwen05b-hybrid-10f9e1eb-30L-GGUF`](https://huggingface.co/Theunixroot/franken-qwen05b-hybrid-10f9e1eb-30L-GGUF) (`1118.80` / `597.19` / `437.22 MiB`) |
| `fd19b71f449c701d` (`25L`) | [`Theunixroot/franken-qwen05b-fastfim-fd19b71f-25L`](https://huggingface.co/Theunixroot/franken-qwen05b-fastfim-fd19b71f-25L) (`970.77 MiB`) | [`Theunixroot/franken-qwen05b-fastfim-fd19b71f-25L-GGUF`](https://huggingface.co/Theunixroot/franken-qwen05b-fastfim-fd19b71f-25L-GGUF) (`976.55` / `521.59` / `389.76 MiB`) |

*(Recarga `BF16` vs `FP32` verificada en CPU: `finite=true`, `top1_match=true`; `mean_abs_diff = 0.07807` en `30L` y `0.05990` en `25L`.)*

---

## 6. Histórico: Campaña Inicial `H6` (`runs/gtx1050_qwen05b`, pre-H9/H10)

Ejecutada antes del prompt estricto de JSON (`STRICT_JSON_SYSTEM_PROMPT`), del recorte determinista de *suffix* FIM y de `G1-lite` / semillas Gen 0 (`15/15` evaluaciones en `2768.88 s`, pico VRAM `1372.0 MiB`):

| Genoma | Rol / Operador | L | Evo (84) | G3 (44) | G3 FIM (18) | G3 JSON (12) | G3 Formal (14) | tok/s G3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `234b01397c2d23b7` | `base_instruct` | 24 | 13/84 (15.5%) | 8/44 (18.2%) | 2/18 (11.1%) | 0/12 (0.0%) | 6/14 (42.9%) | 17.5 |
| `e3212a4ce64fe0a1` | `base_coder` | 24 | 20/84 (23.8%) | 9/44 (20.4%) | 1/18 (5.6%) | 0/12 (0.0%) | 8/14 (57.1%) | 21.4 |
| `5bbf3eb3299716b0` | `prune_sublayer` | 25 | 23/84 (27.4%) | 10/44 (22.7%) | 2/18 (11.1%) | 0/12 (0.0%) | 8/14 (57.1%) | 21.4 |
| `c5628ad3152d13ea` | `continuous_refine` | 25 | 22/84 (26.2%) | 10/44 (22.7%) | 2/18 (11.1%) | 0/12 (0.0%) | 8/14 (57.1%) | 20.2 |
| `634f76a5a766d167` | `blend_ties` | 25 | 21/84 (25.0%) | 10/44 (22.7%) | 4/18 (22.2%) | 1/12 (8.3%) | 5/14 (35.7%) | 19.0 |
| `67ac0298cdd98ce8` | `insert_loop` | 25 | 21/84 (25.0%) | 9/44 (20.4%) | 1/18 (5.6%) | 0/12 (0.0%) | 8/14 (57.1%) | 20.4 |
| `e3c2411ff8262bbe` | `blend_slerp` | 25 | 18/84 (21.4%) | 6/44 (13.6%) | 1/18 (5.6%) | 3/12 (25.0%) | 2/14 (14.3%) | 21.7 |
