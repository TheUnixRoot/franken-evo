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

## Resultados Reales Medidos (GTX 1050 · 2 GB VRAM · Pascal `sm_61` · 0 €)

Campaña ejecutada en local con `Qwen/Qwen2.5-0.5B-Instruct` + `Qwen/Qwen2.5-Coder-0.5B-Instruct` (`--max-mutants 60 --max-wall-minutes 45`, parada por tiempo en **`46m09s`**, **`15/15`** evaluaciones válidas, **`0` OOM**, pico máximo VRAM **`1372.0 MiB` ≤ `1600 MiB`**). Todos los conteos brutos y detalles completos están en [REPORT.md](REPORT.md).

| Genoma | Rol / Operador | L | Evo (84) | G3 Ciego (44) | G3 FIM (18) | G3 JSON (12) | G3 Formal (14) | tok/s (Evo / G3) | VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `234b01397c2d23b7` | `base_instruct` | 24 | 13/84 (15.5%) | 8/44 (18.2%) | 2/18 (11.1%) | 0/12 (0.0%) | 6/14 (42.9%) | 21.0 / 17.5 | 1330 |
| `e3212a4ce64fe0a1` | `base_coder` | 24 | 20/84 (23.8%) | 9/44 (20.4%) | 1/18 (5.6%) | 0/12 (0.0%) | 8/14 (57.1%) | 25.0 / 21.4 | 1330 |
| **`5bbf3eb3299716b0`** | **`prune_sublayer` (campeón)** | 25 | **23/84 (27.4%)** | **10/44 (22.7%)** | 2/18 (11.1%) | 0/12 (0.0%) | **8/14 (57.1%)** | 23.2 / **21.4** | 1370 |
| `c5628ad3152d13ea` | `continuous_refine` | 25 | 22/84 (26.2%) | **10/44 (22.7%)** | 2/18 (11.1%) | 0/12 (0.0%) | **8/14 (57.1%)** | 24.4 / 20.2 | 1350 |
| `634f76a5a766d167` | `blend_ties` | 25 | 21/84 (25.0%) | **10/44 (22.7%)** | **4/18 (22.2%)** | 1/12 (8.3%) | 5/14 (35.7%) | 21.4 / 19.0 | 1356 |
| `67ac0298cdd98ce8` | `insert_loop` | 25 | 21/84 (25.0%) | 9/44 (20.4%) | 1/18 (5.6%) | 0/12 (0.0%) | **8/14 (57.1%)** | 23.8 / 20.4 | 1352 |
| `e3c2411ff8262bbe` | `blend_slerp` | 25 | 18/84 (21.4%) | 6/44 (13.6%) | 1/18 (5.6%) | **3/12 (25.0%)** | 2/14 (14.3%) | 22.6 / 21.7 | 1372 |

**Hallazgos honestos:**
- La ganancia en el holdout ciego G3 es real pero modesta en tamaño muestral (**+1 caso / +2.3 pts** sobre `base_coder`, **+2 casos / +4.5 pts** sobre `base_instruct` con `N=44`).
- El campeón exportado **`5bbf3eb3299716b0`** duplica la capa 8 de Coder con *zero-init* (`α_attn=0.0733, α_mlp=0.1102`) y poda a cero el MLP de la capa 5 (`α_mlp=0.0`), combinando el `FIM` de `Instruct` y el `Formal` de `Coder`.
- **Verificación de exportación real (`exports/champion_qwen05b_hf/`):** recargado con `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=False)` → **`max_abs_diff = 0.0`** en logits FP32 y **`tokens_match = true`**.
- **Anti-Goodhart en acción:** `e3c2411ff8262bbe` (`blend_slerp`) disparó `JSON` estricto (`38.5%` en evo, `25.0%` en G3), pero colapsó en `Formal` (`14.3%`) y quedó último global en G3 (`13.6%`).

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
franken-evo audit --config configs/gtx1050_qwen05b.yaml --run-dir runs/gtx1050_qwen05b --top-k 5

# 6. Exportar campeón a Hugging Face safetensors y verificar paridad (< 1e-4)
franken-evo export --config configs/gtx1050_qwen05b.yaml --run-dir runs/gtx1050_qwen05b --genome-id 5bbf3eb3299716b0 --verify

# 7. Abrir consola web local
franken-evo serve --run-dir runs/gtx1050_qwen05b --config configs/gtx1050_qwen05b.yaml --port 8765
```

---

## Conectar el Campeón GGUF a Continue.dev

1. Convierte y cuantiza el directorio exportado con `llama.cpp`:
   ```bash
   python convert_hf_to_gguf.py exports/champion_qwen05b_hf --outtype f16 --outfile exports/franken-evo-5bbf3eb3299716b0-f16.gguf
   llama-quantize exports/franken-evo-5bbf3eb3299716b0-f16.gguf exports/franken-evo-5bbf3eb3299716b0-Q4_K_M.gguf Q4_K_M
   llama-server -m exports/franken-evo-5bbf3eb3299716b0-Q4_K_M.gguf --host 127.0.0.1 --port 8080 --ctx-size 4096 --n-gpu-layers 20
   ```
2. Añade el snippet generado en `exports/champion_qwen05b_hf/export_manifest.json` a `~/.continue/config.json`:
   ```json
   {
     "tabAutocompleteModel": {
       "title": "franken-evo-5bbf3eb3299716b0 FIM",
       "provider": "openai",
       "model": "franken-evo-5bbf3eb3299716b0",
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
