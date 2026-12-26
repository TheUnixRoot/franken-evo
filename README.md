# `franken-evo`

**Motor evolutivo *zero-gradient* de Franken-modelos y profundidad recurrente con *gates* deterministas y presupuesto 0 €.**

> *Inteligencia en tiempo de compilación, búsqueda evolutiva a 0 € en tiempo de ejecución.*  
> No usa APIs de pago, no usa *LLM-as-a-judge*, no guarda copias de pesos por mutante y no entrena gradientes. Cada candidato es un grafo JSON declarativo de **~2 KB** evaluado en local con *sandboxes* deterministas y exportable como un modelo estándar de Hugging Face (`safetensors`, `trust_remote_code=False`).

---

## Arquitectura

- **Runtime *zero-copy* híbrido Pascal (`src/franken_evo/virtual_model.py`):**
  - Los modelos base residen en **CPU RAM en FP16** (`Qwen2.5-0.5B-Instruct` + `Qwen2.5-Coder-0.5B-Instruct` = **1884.6 MiB** totales en RAM).
  - En modo `gtx1050_hybrid_fp32` (automático si VRAM ≤ 4096 MiB), materializa capas activas en FP16 en GPU hasta el presupuesto (`layer_cache_budget_mib`), vuelca el resto a RAM *pinned* y castea **capa a capa a FP32** con `param.data.copy_` sobre un único *scratch layer* reutilizable + `lm_head` FP32 en *chunks* (`56 MiB` buffer).
  - Cómputo **siempre FP32**: `bf16`, `torch.autocast("cuda", float16)`, Triton y `torch.compile` están bloqueados por política (`hardware.py`).
  - Incluye `generate_greedy_batch` (*left-padding* exacto FP32 con `attention_mask` y `position_ids`), que aceleró la evaluación real en GTX 1050 de `5.9 tok/s` a **`21–25 tok/s`** con paridad token-a-token exacta.
- **Genoma IR y *sink shield* (`src/franken_evo/genome.py`):**
  - Cada mutante es un JSON (~2 KB) con `genome_id` SHA-256 determinista, linaje (`parent_ids`, `mutation_op`), capas protegidas (`[0, 1, N-1]` por defecto) y pasos `LayerStep` (`single`, `slerp`, `linear`, `ties`, `alpha_attn`, `alpha_mlp`, `loop_tag`).
  - **Regla de nacimiento vivo (*Zero-Init Loop Insertion*):** los bloques recurrentes insertados nacen con `alpha_attn`, `alpha_mlp ∈ [0.05, 0.15]` para no destruir el *residual stream*.
- **Operadores de mezcla seguros (`src/franken_evo/merge_ops.py`):**
  - `Linear`, `SLERP` (con *fallback* lineal ante vectores colineales, opuestos o de norma nula → cero NaNs) y `TIES-light` por capa.
- **Batería determinista anti-Goodhart (`src/franken_evo/gates/`):**
  - **G0 (`g0_sanity.py`):** NaN/Inf, techo de PPL relativo a los padres (`1.45×`) y colapso de n-gramas repetidos.
  - **G1 (`g1_fim_json.py`):** `36` casos nativos FIM (`<|fim_prefix|><|fim_suffix|><|fim_middle|>`) en Python/SQL/TypeScript/Bash + `26` casos JSON Schema / Tool-Calling estrictos (sin *markdown fences* ni prosa extra).
  - **G2 (`g2_formal.py`):** `22` casos formales (micro-Python ejecutado en subproceso aislado con tests ocultos, SQLite en memoria, regex con *fullmatch* anti-ReDoS y lógica/aritmética paramétrica por semilla).
  - **G3 (`g3_holdout.py`):** `44` casos ciegos completamente disjuntos (`18` FIM + `12` JSON + `14` Formal). Aislamiento verificado mediante análisis estático AST en `tests/test_h2_gates.py`.
- **Motor evolutivo MAP-Elites (`src/franken_evo/evolution/`):**
  - Parrilla 2D (`pruned_fast` / `standard` / `recurrent_deep` × `fim_specialist` / `balanced` / `json_formal_specialist`).
  - 7 operadores: `insert_loop`, `prune_layer`, `prune_sublayer`, `splice_sibling`, `blend_slerp_or_ties`, `crossover` y `continuous_refine` `(1+λ)` con NumPy.
  - Persistencia atómica en `archive.jsonl` + `checkpoint.json` con soporte completo de `--resume`.
- **Exportador estándar con *alpha folding* exacto (`src/franken_evo/exporter.py`):**
  - Pliega `alpha_attn` en `self_attn.o_proj` y `alpha_mlp` en `mlp.down_proj` (ceros exactos si `alpha == 0.0`).
  - Ajusta `num_hidden_layers` y `layer_types`, guarda `safetensors` (`trust_remote_code=False`), `FRANKEN_CARD.md`, `genome.json` y `export_manifest.json` con comandos `llama.cpp` y snippet para `Continue.dev`.
- **Consola web local (`src/franken_evo/web/`):**
  - FastAPI + HTML/CSS/JS puro (sin Node/npm ni CDNs): frontera de Pareto SVG interactiva, mapa MAP-Elites clicable, rayos X anatómico de capas (`SINK`, `LOOP`, barras `alpha_attn`/`alpha_mlp`), árbol genealógico, matriz de *gates*, *playground* Base vs Campeón y panel de exportación.

---

## Resultados Reales Medidos — Campaña Principal `v2` (GTX 1050 · 2 GB VRAM · `sm_61` · 0 €)

Campaña ejecutada en local (`runs/gtx1050_qwen05b_v2`) tras los arreglos de parada multi-EOS/prompt estricto JSON (**H9**) y el pre-filtro `G1-lite` + semillas Gen 0 (**H10**): **`6.55 h`**, **`144` registros** (`99` `evaluated`, `33` `killed_g1_lite`, `12` `killed_g0`, **`0` OOM**), pico máximo VRAM **`1410.0 MiB` ≤ `1600 MiB`**, ahorro estimado de `G1-lite`/`G0`: **`133.1 min`**. Todos los conteos brutos, linajes y anatomías capa a capa están en [REPORT.md](REPORT.md).

| Genoma | Rol / Operador | L | Evo (84) | **G3 Ciego (44)** | G3 FIM (18) | G3 JSON (12) | G3 Formal (14) | tok/s G3 | Brecha |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `234b01397c2d23b7` | `base_instruct` | 24 | 30/84 (35.7%) | 17/44 (38.6%) | 2/18 (11.1%) | **9/12 (75.0%)** | 6/14 (42.9%) | 17.4 | +2.9 |
| `e3212a4ce64fe0a1` | `base_coder` | 24 | 33/84 (39.3%) | 16/44 (36.4%) | 8/18 (44.4%) | 0/12 (0.0%) | **8/14 (57.1%)** | 17.6 | −2.9 |
| **`10f9e1eb174d3038`** | **`continuous_refine` (#1 G3)** | **30** | 42/84 (50.0%) | **21/44 (47.7%)** | 7/18 (38.9%) | **9/12 (75.0%)** | 5/14 (35.7%) | 12.7 | **−2.3** |
| `3fda2bff118d7bc2` | `continuous_refine` | 32 | 43/84 (51.2%) | 20/44 (45.5%) | 7/18 (38.9%) | **9/12 (75.0%)** | 4/14 (28.6%) | 14.3 | −5.7 |
| **`fd19b71f449c701d`** | **`prune_sublayer` (rápido)** | **25** | 34/84 (40.5%) | **19/44 (43.2%)** | **9/18 (50.0%)** | 3/12 (25.0%) | 7/14 (50.0%) | **18.9** | **+2.7** |
| `e482f617b3baacd6` | `insert_loop` (#1 Evo) | 32 | **46/84 (54.8%)** | 19/44 (43.2%) | 7/18 (38.9%) | **9/12 (75.0%)** | 3/14 (21.4%) | 10.7 | −11.6 |
| `76286d61c0ee6887` | `blend_linear` | 26 | 38/84 (45.2%) | 18/44 (40.9%) | 3/18 (16.7%) | **9/12 (75.0%)** | 6/14 (42.9%) | 16.0 | −4.3 |

**Hallazgos honestos (`v2` + histórico `H6`):**
- **5/5 campeones de Pareto superaron a ambos modelos base en G3 ciego (`N=44`, 1 caso = `2.27 pts`).**
- **Campeón híbrido G3 (`10f9e1eb174d3038`, `L=30`):** **`+9.1 pts` (+4 casos)** sobre `base_instruct` y **`+11.3 pts` (+5 casos)** sobre `base_coder`, combinando un micro-circuito recurrente `L4–L5` (~66–70 % `Instruct` + 30–34 % `Coder`) y eliminando `Coder:L18`. Exportado y verificado en `exports/champion_v2_g3_hybrid_10f9e1eb_hf/` (`2241.1 MB`, **`max_abs_diff = 0.0`**, **`tokens_match = true`**).
- **Campeón rápido/equilibrado (`fd19b71f449c701d`, `L=25`):** supera a `Coder` en `FIM` (`9/18`) y a `Instruct` en `Formal` (`7/14`) con **`18.9 tok/s`** en `VirtualFrankenModel` *(nota: esa ventaja aplica gracias al salto de subcapas `alpha=0.0` en `VirtualFrankenModel`; en `Qwen2ForCausalLM` / `llama.cpp` estándar las proyecciones en cero siguen ejecutándose al coste de 25 capas)*. Exportado y verificado en `exports/champion_v2_g3_fastfim_fd19b71f_hf/` (`1956.7 MB`, **`max_abs_diff = 0.0`**, **`tokens_match = true`**).
- **G3 evitó sobreajuste:** el #1 en Evo (`e482f617b3baacd6`, `54.8%`) cayó a `43.2%` en G3 (`Formal 40.9% → 21.4%`), promoviendo limpiamente a `10f9e1eb174d3038`.
- **Histórico `H6` (`runs/gtx1050_qwen05b`, pre-H9/H10):** `base_instruct` `18.2%` G3, `base_coder` `20.4%` G3, mejor mutante `5bbf3eb3299716b0` `22.7%` G3 (`exports/champion_qwen05b_hf/`, `max_abs_diff = 0.0`). Detalle completo en [REPORT.md](REPORT.md).

---

## Instalación y Uso Rápido

```bash
# 1. Crear venv con Python 3.11+ (para GTX 1050 Pascal sm_61 usar cu124; cu128 elimina sm_61)
python -m venv .venv
.venv\Scripts\activate  # Linux/macOS: source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"

# 2. Verificar hardware y políticas Pascal FP32
franken-evo probe --json
franken-evo doctor --config configs/gtx1050_qwen05b.yaml

# 3. Evaluar modelos base (opcional)
franken-evo eval-base --config configs/gtx1050_qwen05b.yaml

# 4. Lanzar o reanudar evolución
franken-evo evolve --config configs/gtx1050_qwen05b.yaml --max-mutants 60 --max-wall-minutes 45
franken-evo evolve --config configs/gtx1050_qwen05b.yaml --resume

# 5. Auditoría ciega G3 Holdout (ejecutar al final de la campaña)
franken-evo audit --config configs/gtx1050_qwen05b.yaml --run-dir runs/gtx1050_qwen05b_v2 --top-k 5

# 6. Exportar campeón híbrido G3 a Hugging Face safetensors y verificar paridad (< 1e-4)
franken-evo export --config configs/gtx1050_qwen05b.yaml --run-dir runs/gtx1050_qwen05b_v2 --genome-id 10f9e1eb174d3038 --output-dir exports/champion_v2_g3_hybrid_10f9e1eb_hf --verify

# 7. Abrir consola web local
franken-evo serve --run-dir runs/gtx1050_qwen05b_v2 --config configs/gtx1050_qwen05b.yaml --port 8765
```

---

## Modelos Publicados en Hugging Face (`Theunixroot`)

Colección: [`franken-evo · Qwen2.5-0.5B Evolutionary Champions`](https://huggingface.co/collections/Theunixroot/franken-evo-qwen25-05b-evolutionary-champions-6b301dd4cafd9fb2b2b6ad54)

| Campeón | `safetensors` (`BF16`, `trust_remote_code=False`) | `GGUF` (`BF16` + `Q8_0` + `Q4_K_M`) |
|---|---|---|
| **Híbrido G3 #1 (`10f9e1eb174d3038`, `30L`)** | [`Theunixroot/franken-qwen05b-hybrid-10f9e1eb-30L`](https://huggingface.co/Theunixroot/franken-qwen05b-hybrid-10f9e1eb-30L) | [`Theunixroot/franken-qwen05b-hybrid-10f9e1eb-30L-GGUF`](https://huggingface.co/Theunixroot/franken-qwen05b-hybrid-10f9e1eb-30L-GGUF) |
| **Rápido FIM (`fd19b71f449c701d`, `25L`)** | [`Theunixroot/franken-qwen05b-fastfim-fd19b71f-25L`](https://huggingface.co/Theunixroot/franken-qwen05b-fastfim-fd19b71f-25L) | [`Theunixroot/franken-qwen05b-fastfim-fd19b71f-25L-GGUF`](https://huggingface.co/Theunixroot/franken-qwen05b-fastfim-fd19b71f-25L-GGUF) |

## Conectar los Campeones GGUF a Continue.dev (`H12`)

Los dos campeones `v2` ya fueron convertidos y cuantizados localmente con `llama.cpp b13723` CUDA 12.4 en `exports/gguf/` (gitignored):

| Artefacto `.gguf` | Rol recomendado | MiB | `tg128` GTX 1050 | Smoke FIM / JSON | SHA256 |
|---|---|---:|---:|---|---|
| `franken-qwen05b-fastfim-fd19b71f-25L-q8_0.gguf` | Tab-Autocomplete FIM | 521.59 | **81.64 tok/s** | **PASS** / FAIL (fence) | `18bb8ca79845263fa5d8bdc385b0ddefcd73172ba204c93ebeb81f3666090ce0` |
| `franken-qwen05b-fastfim-fd19b71f-25L-q4_k_m.gguf` | Tab-Autocomplete ultra-rápido | 389.76 | **102.65 tok/s** | FAIL (off-by-one) / FAIL (fence) | `2d27577eda1688fc033ae6afe3dc5267d862c4714fe85be9e8bb1f062f7c17ec` |
| `franken-qwen05b-hybrid-10f9e1eb-30L-q8_0.gguf` | Híbrido G3 #1 (FIM+JSON) | 597.19 | 71.48 tok/s | FAIL (off-by-one) / **PASS** | `8d4da538c66d82e7777d7f2c28d884590634213ae4529cd633af221c9939ad0e` |
| `franken-qwen05b-hybrid-10f9e1eb-30L-q4_k_m.gguf` | Híbrido compacto | 437.22 | 90.34 tok/s | FAIL (off-by-one) / **PASS** | `9c0d7bff0b3cbe13e353311f609f0af0b728e6883c6435ce258ff31661ef6c6e` |

*(Verificación empírica en `llama.cpp`: `25L` es **`1.14×`** más rápido en `tg128` y **`1.19×`** en `pp512` frente a `30L`, frente al `1.49×` en `VirtualFrankenModel` porque `llama.cpp` ejecuta las proyecciones en cero.)*

1. Arranca `llama-server` en local (`0 €`, 100 % offline):
   ```powershell
   # Campeón Tab-Autocomplete (fd19b71f, 25L, Q8_0 recomendado por precisión FIM)
   .\.cache\llama-bin\llama-server.exe -m exports\gguf\franken-qwen05b-fastfim-fd19b71f-25L-q8_0.gguf --host 127.0.0.1 --port 8080 -c 4096 -ngl 99

   # Campeón híbrido FIM+JSON (10f9e1eb, 30L, Q4_K_M o Q8_0)
   .\.cache\llama-bin\llama-server.exe -m exports\gguf\franken-qwen05b-hybrid-10f9e1eb-30L-q4_k_m.gguf --host 127.0.0.1 --port 8081 -c 4096 -ngl 99
   ```
2. Pega el snippet de `exports/gguf/continue_config_snippet.yaml` (o `.json`) en `~/.continue/config.yaml` / `~/.continue/config.json`.
   ```json
   {
     "tabAutocompleteModel": {
       "title": "franken-qwen05b-fastfim-fd19b71f-25L (Tab-Autocomplete)",
       "provider": "openai",
       "model": "franken-qwen05b-fastfim-fd19b71f-25L-q8_0",
       "apiBase": "http://127.0.0.1:8080/v1",
       "apiKey": "local-zero-cost",
       "promptTemplates": {
         "autocomplete": "<|fim_prefix|>{{{prefix}}}<|fim_suffix|>{{{suffix}}}<|fim_middle|>"
       }
     }
   }
   ```

---

## Escalar a 3B / 7B sin Tocar Código

Cambia únicamente el archivo YAML. El repositorio incluye [`configs/cloud_qwen3b.yaml`](configs/cloud_qwen3b.yaml) listo para GPUs ≥ 16 GB VRAM con `mode: gpu_resident_fp32`:

```bash
franken-evo evolve --config configs/cloud_qwen3b.yaml
```

Para modelos 7B en GPUs de 24–48 GB VRAM, duplica el YAML y ajusta `models`, `vram_budget_mib`, `layer_cache_budget_mib`, `min_layers`/`max_layers` y `eval_batch_size`.

---

## Tests y CI

```bash
ruff check .
pytest -q
```

El workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) ejecuta `ruff check .` y `pytest -q` en CPU con el modelo sintético `configs/ci_tiny.yaml`.

---

## Licencia

MIT — ver [LICENSE](LICENSE).
