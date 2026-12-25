# REPORT.md · Informe Empírico de Campaña H6 y Auditoría Ciega G3

**Fecha:** 2026-12-25  
**Presupuesto de API:** **0 tokens / 0 €** (100 % local y determinista)

## 1. Configuración y Hardware Real

- **GPU:** `NVIDIA GeForce GTX 1050` · Pascal `sm_61` · `2047.9 MiB` VRAM total (`1627.8 MiB` libre al inicio con WDDM activo)
- **CPU / RAM:** `Intel Core i7-7700HQ` (`4C/8T`) · `16304.7 MiB` RAM
- **Stack:** `Python 3.11.0`, `torch 2.5.1+cu124`, `CUDA 12.4`, `transformers 4.57.6`
- **Modo de ejecución:** `gtx1050_hybrid_fp32` (pesos base en CPU RAM FP16: `942.29 + 942.29 = 1884.58 MiB`; caché de capas en GPU FP16 hasta `760 MiB`, capas sobrantes a RAM *pinned*; cómputo **siempre en FP32**; `bf16`, `fp16_autocast`, `Triton` y `torch.compile` deshabilitados)
- **Modelos base:**
  - `model_0` (`instruct`): `Qwen/Qwen2.5-0.5B-Instruct` (24 capas)
  - `model_1` (`coder`): `Qwen/Qwen2.5-Coder-0.5B-Instruct` (24 capas)
- **Baterías deterministas:**
  - Evolución (`evolution_suite.json`): `84` casos (`36` FIM nativo + `26` JSON/Tool-Calling estricto sin *markdown fences* + `22` Formal/Paramétricos)
  - Holdout ciego (`holdout_suite.json`, jamás tocado en evolución): `44` casos (`18` FIM + `12` JSON/Tools + `14` Formal/Paramétricos)
- **Presupuesto campaña:** `--max-mutants 60 --max-wall-minutes 45` (`eval_batch_size: 8`, `seed: 42`, chat template nativo en JSON/Formal, `<|fim_prefix|>...<|fim_middle|>` crudo en FIM)
- **Parada:** `max_wall_minutes_reached` tras **`2768.88 s` (~46m09s)** · **`15/15` evaluaciones válidas** (`2` baselines + `13` mutantes, `0` OOM, `0` crashes, `0` `killed_g0`)

## 2. Resultados Completos en Suite de Evolución (`N = 84`)

| Genoma | Rol | Operador | L | Total | FIM (36) | JSON (26) | Formal (22) | PPL G0 | tok/s | Pico VRAM (MiB) | Tiempo (s) | Padres |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `234b01397c2d23b7` | `base_instruct` | `base_instruct` | 24 | 13/84 (15.5%) | 1/36 (2.8%) | 1/26 (3.8%) | 11/22 (50.0%) | 5.891 | 20.97 | 1330.0 | 185.9 | — |
| `e3212a4ce64fe0a1` | `base_coder` | `base_coder` | 24 | 20/84 (23.8%) | 10/36 (27.8%) | 0/26 (0.0%) | 10/22 (45.5%) | 6.293 | 24.96 | 1330.0 | 171.2 | — |
| `9dd9769872d896f9` | `mutant` | `blend_slerp` | 24 | 18/84 (21.4%) | 9/36 (25.0%) | 0/26 (0.0%) | 9/22 (40.9%) | 6.299 | 23.56 | 1330.0 | 187.7 | `e3212a4ce64fe0a1` |
| `67ac0298cdd98ce8` | `mutant` | `insert_loop` | 25 | 21/84 (25.0%) | **11/36 (30.6%)** | 0/26 (0.0%) | 10/22 (45.5%) | 6.295 | 23.82 | 1352.0 | 178.6 | `e3212a4ce64fe0a1` |
| `b1f32b9ca7a5e432` | `mutant` | `blend_linear` | 25 | 15/84 (17.9%) | 8/36 (22.2%) | 1/26 (3.8%) | 6/22 (27.3%) | 6.357 | 23.58 | 1372.0 | 201.4 | `67ac0298cdd98ce8` |
| `9f59dc66ab7ac768` | `mutant` | `blend_slerp` | 25 | 10/84 (11.9%) | 7/36 (19.4%) | 0/26 (0.0%) | 3/22 (13.6%) | 6.371 | 24.52 | 1372.0 | 195.2 | `67ac0298cdd98ce8` |
| `f0c413fd92524b9b` | `mutant` | `insert_loop` | 25 | 14/84 (16.7%) | 1/36 (2.8%) | 1/26 (3.8%) | 12/22 (54.5%) | **5.889** | 18.61 | 1372.0 | 195.7 | `234b01397c2d23b7` |
| `5bbf3eb3299716b0` | `mutant` | `prune_sublayer` | 25 | **23/84 (27.4%)** | 8/36 (22.2%) | 2/26 (7.7%) | **13/22 (59.1%)** | 6.422 | 23.16 | 1370.0 | 176.9 | `67ac0298cdd98ce8` |
| `5f0dc37ea6fee495` | `mutant` | `prune_layer` | 24 | 15/84 (17.9%) | 6/36 (16.7%) | 0/26 (0.0%) | 9/22 (40.9%) | 6.621 | 22.49 | 1330.0 | 189.4 | `5bbf3eb3299716b0` |
| `d27e64b91685e4e9` | `mutant` | `splice_sibling` | 24 | 8/84 (9.5%) | 1/36 (2.8%) | 2/26 (7.7%) | 5/22 (22.7%) | 7.540 | 14.51 | 1330.0 | 183.2 | `5f0dc37ea6fee495` |
| `c5628ad3152d13ea` | `mutant` | `continuous_refine` | 25 | 22/84 (26.2%) | 8/36 (22.2%) | 2/26 (7.7%) | 12/22 (54.5%) | 6.231 | 24.36 | 1350.0 | **159.4** | `5bbf3eb3299716b0` |
| `e3c2411ff8262bbe` | `mutant` | `blend_slerp` | 25 | 18/84 (21.4%) | 4/36 (11.1%) | **10/26 (38.5%)** | 4/22 (18.2%) | 6.213 | 22.62 | 1372.0 | 204.0 | `5bbf3eb3299716b0` |
| `634f76a5a766d167` | `mutant` | `blend_ties` | 25 | 21/84 (25.0%) | 8/36 (22.2%) | 2/26 (7.7%) | 11/22 (50.0%) | 6.304 | 21.41 | 1356.0 | 173.0 | `5bbf3eb3299716b0` |
| `97563720cd7382b8` | `mutant` | `prune_sublayer` | 25 | 18/84 (21.4%) | 8/36 (22.2%) | 1/26 (3.8%) | 9/22 (40.9%) | 6.244 | 21.58 | 1370.0 | 182.1 | `5bbf3eb3299716b0` |
| `21ed433f073ef8aa` | `mutant` | `crossover` | 25 | 8/84 (9.5%) | 1/36 (2.8%) | 2/26 (7.7%) | 5/22 (22.7%) | 6.993 | 23.31 | 1372.0 | 179.4 | `634f76a5a766d167`, `234b01397c2d23b7` |

- **Techo VRAM respetado al 100 %:** máximo absoluto `1372.0 MiB` (**228 MiB** por debajo del límite duro de `1600 MiB`). Al podar de `L=25` a `L=24`, la memoria reservada regresó exactamente a `1330.0 MiB`.
- **Frontera de Pareto (evolución):** `5bbf3eb3299716b0` (`27.4%`, `23.16 tok/s`), `c5628ad3152d13ea` (`26.2%`, `24.36 tok/s`), `e3212a4ce64fe0a1` (`23.8%`, `24.96 tok/s`).
- **Nichos MAP-Elites ocupados (3/9):**
  - `standard:fim_specialist` → `67ac0298cdd98ce8` (`insert_loop`, `25.0%`, FIM `30.6%`)
  - `standard:balanced` → `634f76a5a766d167` (`blend_ties`, `25.0%`)
  - `standard:json_formal_specialist` → `5bbf3eb3299716b0` (`prune_sublayer`, `27.4%`, Formal `59.1%`)

## 3. Auditoría Ciega G3 Holdout (`N = 44`, primera y única ejecución)

| Genoma | Rol / Operador | L | Evo (84) | G3 Total (44) | G3 FIM (18) | G3 JSON (12) | G3 Formal (14) | tok/s G3 | Tiempo (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `234b01397c2d23b7` | `base_instruct` | 24 | 13/84 (15.5%) | 8/44 (18.2%) | 2/18 (11.1%) | 0/12 (0.0%) | 6/14 (42.9%) | 17.52 | 124.6 |
| `e3212a4ce64fe0a1` | `base_coder` | 24 | 20/84 (23.8%) | 9/44 (20.4%) | 1/18 (5.6%) | 0/12 (0.0%) | 8/14 (57.1%) | 21.37 | 107.6 |
| `5bbf3eb3299716b0` | `prune_sublayer` | 25 | **23/84 (27.4%)** | **10/44 (22.7%)** | 2/18 (11.1%) | 0/12 (0.0%) | **8/14 (57.1%)** | **21.43** | **89.1** |
| `c5628ad3152d13ea` | `continuous_refine` | 25 | 22/84 (26.2%) | **10/44 (22.7%)** | 2/18 (11.1%) | 0/12 (0.0%) | **8/14 (57.1%)** | 20.20 | 94.6 |
| `634f76a5a766d167` | `blend_ties` | 25 | 21/84 (25.0%) | **10/44 (22.7%)** | **4/18 (22.2%)** | 1/12 (8.3%) | 5/14 (35.7%) | 19.03 | 109.5 |
| `67ac0298cdd98ce8` | `insert_loop` | 25 | 21/84 (25.0%) | 9/44 (20.4%) | 1/18 (5.6%) | 0/12 (0.0%) | **8/14 (57.1%)** | 20.43 | 110.4 |
| `e3c2411ff8262bbe` | `blend_slerp` | 25 | 18/84 (21.4%) | 6/44 (13.6%) | 1/18 (5.6%) | **3/12 (25.0%)** | 2/14 (14.3%) | 21.66 | 108.2 |

### Lectura científica honesta (sin humo)

1. **Mejora real y generalizada, pero modesta en tamaño muestral:** los tres mejores mutantes (`5bbf3eb3299716b0`, `c5628ad3152d13ea`, `634f76a5a766d167`) empatan en **`10/44 (22.7%)`** en el holdout ciego G3, frente a `9/44 (20.4%)` de `base_coder` (**+1 caso / +2.3 pts**) y `8/44 (18.2%)` de `base_instruct` (**+2 casos / +4.5 pts**). Con `N=44`, 1 caso equivale a `2.27 pts`, por lo que la evidencia es **prometedora y consistente con la mejora de evolución**, no una afirmación estadística de significación extrema.
2. **Complementariedad estructural:** `5bbf3eb3299716b0` y `c5628ad3152d13ea` combinan simultáneamente el mejor `FIM` de `base_instruct` (`2/18`) y el mejor `Formal` de `base_coder` (`8/14`), además de reducir el tiempo total de auditoría (`89.1 s` vs `107.6 s` de `Coder` y `124.6 s` de `Instruct`).
3. **Valor anti-Goodhart de G3:** `e3c2411ff8262bbe` (`blend_slerp`) disparó `JSON` estricto sin *markdown fences* (`10/26 = 38.5%` en evo y `3/12 = 25.0%` en G3 frente a `0/12` en ambos bases), pero **colapsó en `Formal` (`2/14 = 14.3%`)** y quedó último global en G3 (`6/44 = 13.6%`). Sin una auditoría multidimensional + G3 ciego, un criterio miope habría sobreestimado ese mutante.
4. **Anatomía del campeón exportado (`5bbf3eb3299716b0`):**
   - Linaje: `e3212a4ce64fe0a1` (`base_coder`, 24L) → `67ac0298cdd98ce8` (`insert_loop` de capa 8 en `step[9]` con *zero-init* `alpha_attn=0.0733`, `alpha_mlp=0.1102`) → `5bbf3eb3299716b0` (`prune_sublayer` anulando `step[5].alpha_mlp = 0.0`, `alpha_attn = 1.0`).

## 4. Exportación Hugging Face Estándar y Paridad Real (`exports/champion_qwen05b_hf/`)

- Exportado en `safetensors` (`float32`, `num_hidden_layers=25`, `trust_remote_code=False`, 0 código custom) con *alpha folding* exacto en `o_proj` y `down_proj`.
- Verificación de recarga con `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=False)`:
  - **`passed`: `true`**
  - **`max_abs_diff` en logits FP32:** **`0.0`** (tolerancia `< 1e-4`)
  - **`tokens_match`: `true`** (`[282, 1, 9707, 11, 314, 606, 92, 17199, 2, 13383, 10431, 198]` idénticos)
- Incluye `config.json`, `model.safetensors`, tokenizador intacto, `genome.json`, `export_manifest.json` y `FRANKEN_CARD.md` con comandos `llama.cpp` y snippet `Continue.dev`.
