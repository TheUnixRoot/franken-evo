"""Zero-copy VirtualFrankenModel runtime for Qwen2/Qwen3 with Pascal sm_61 hybrid FP32 execution."""

from __future__ import annotations

import gc
import inspect
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)

from franken_evo.config import FrankenConfig, SyntheticTinyConfig
from franken_evo.genome import Genome, LayerStep, assert_valid_genome
from franken_evo.hardware import (
    MIB,
    assert_pascal_safe_settings,
    get_cuda_memory_stats_mib,
    maybe_release_vram,
    probe_hardware,
    reset_cuda_peak_stats,
    select_execution_mode,
)
from franken_evo.merge_ops import materialize_step_state_dict


class ByteTokenizer:
    """Deterministic byte-level tokenizer with Qwen2.5 FIM and control tokens for CI/synthetic tests."""

    PAD_TOKEN = "<|endoftext|>"
    EOS_TOKEN = "<|endoftext|>"
    IM_START = "<|im_start|>"
    IM_END = "<|im_end|>"
    FIM_PREFIX = "<|fim_prefix|>"
    FIM_SUFFIX = "<|fim_suffix|>"
    FIM_MIDDLE = "<|fim_middle|>"
    FIM_PAD = "<|fim_pad|>"

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = max(vocab_size, 256)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        # Reserve byte ids 8..255 (shifted by +8 mod range) when vocab_size >= 264, else direct mod.
        self._special_map = {
            self.PAD_TOKEN: 0,
            self.EOS_TOKEN: 1,
            self.IM_START: 2,
            self.IM_END: 3,
            self.FIM_PREFIX: 4,
            self.FIM_SUFFIX: 5,
            self.FIM_MIDDLE: 6,
            self.FIM_PAD: 7,
        }
        self._id_to_special = {v: k for k, v in self._special_map.items()}
        self.pad_token = self.PAD_TOKEN
        self.eos_token = self.EOS_TOKEN

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            if text[i] == "<":
                for tok, tid in self._special_map.items():
                    if text.startswith(tok, i):
                        ids.append(tid)
                        i += len(tok)
                        matched = True
                        break
            if not matched:
                b = text[i].encode("utf-8")
                for byte in b:
                    tid = 8 + (byte % (self.vocab_size - 8))
                    ids.append(tid)
                i += 1
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out_bytes = bytearray()
        parts: list[str] = []
        for tid in token_ids:
            tid_i = int(tid)
            if tid_i in self._id_to_special:
                if out_bytes:
                    parts.append(out_bytes.decode("utf-8", errors="replace"))
                    out_bytes.clear()
                if not skip_special_tokens:
                    parts.append(self._id_to_special[tid_i])
            elif 8 <= tid_i < self.vocab_size:
                out_bytes.append((tid_i - 8) % 256)
        if out_bytes:
            parts.append(out_bytes.decode("utf-8", errors="replace"))
        return "".join(parts)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special_map.get(token, self.eos_token_id)

    def save_pretrained(self, output_dir: str) -> None:
        import json
        from pathlib import Path

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "byte_tokenizer.json").write_text(
            json.dumps({"vocab_size": self.vocab_size, "special_tokens": self._special_map}, indent=2),
            encoding="utf-8",
        )


@dataclass(frozen=True)
class ArchSpec:
    model_type: str
    config_cls: type[Any]
    causal_lm_cls: type[Any]
    decoder_layer_cls: type[Any]
    attention_cls: type[Any]
    rmsnorm_cls: type[Any]
    rotary_cls: type[Any]


def get_arch_spec(model_type_or_cfg: str | Any) -> ArchSpec:
    """Resolve Qwen2 or Qwen3 transformer classes from a config object or model_type string."""
    if isinstance(model_type_or_cfg, str):
        model_type = model_type_or_cfg.lower()
    else:
        model_type = str(getattr(model_type_or_cfg, "model_type", "")).lower()

    if model_type == "qwen2":
        from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention

        return ArchSpec(
            model_type="qwen2",
            config_cls=Qwen2Config,
            causal_lm_cls=Qwen2ForCausalLM,
            decoder_layer_cls=Qwen2DecoderLayer,
            attention_cls=Qwen2Attention,
            rmsnorm_cls=Qwen2RMSNorm,
            rotary_cls=Qwen2RotaryEmbedding,
        )
    if model_type == "qwen3":
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from transformers.models.qwen3.modeling_qwen3 import (
            Qwen3Attention,
            Qwen3DecoderLayer,
            Qwen3RMSNorm,
            Qwen3RotaryEmbedding,
        )

        return ArchSpec(
            model_type="qwen3",
            config_cls=Qwen3Config,
            causal_lm_cls=Qwen3ForCausalLM,
            decoder_layer_cls=Qwen3DecoderLayer,
            attention_cls=Qwen3Attention,
            rmsnorm_cls=Qwen3RMSNorm,
            rotary_cls=Qwen3RotaryEmbedding,
        )
    raise ValueError(f"Unsupported model_type {model_type!r}; supported: 'qwen2', 'qwen3'")


def supported_causal_lm_types() -> tuple[type[Any], ...]:
    from transformers import Qwen3ForCausalLM

    return (Qwen2ForCausalLM, Qwen3ForCausalLM)


@dataclass
class ParentModelStore:
    """In-RAM parent model weights partitioned per decoder layer (FP16 or FP32 on CPU)."""

    name: str
    model_id: str
    role: str
    config: Any
    embed_tokens: torch.Tensor
    norm_weight: torch.Tensor
    lm_head_weight: torch.Tensor | None  # None when tied to embed_tokens
    layers: list[dict[str, torch.Tensor]]
    storage_dtype: torch.dtype

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def ram_mib(self) -> float:
        total = self.embed_tokens.numel() * self.embed_tokens.element_size()
        total += self.norm_weight.numel() * self.norm_weight.element_size()
        if self.lm_head_weight is not None:
            total += self.lm_head_weight.numel() * self.lm_head_weight.element_size()
        for layer_sd in self.layers:
            for t in layer_sd.values():
                total += t.numel() * t.element_size()
        return round(total / MIB, 2)

    def get_lm_head(self) -> torch.Tensor:
        return self.embed_tokens if self.lm_head_weight is None else self.lm_head_weight


def _extract_parent_store(
    model: Any,
    name: str,
    model_id: str,
    role: str,
    storage_dtype: torch.dtype,
) -> ParentModelStore:
    cfg = model.config
    cfg._attn_implementation = "eager"
    tie_emb = bool(getattr(cfg, "tie_word_embeddings", True))

    with torch.no_grad():
        embed_w = model.model.embed_tokens.weight.detach().to(device="cpu", dtype=storage_dtype).contiguous().clone()
        norm_w = model.model.norm.weight.detach().to(device="cpu", dtype=storage_dtype).contiguous().clone()
        if tie_emb:
            lm_head_w = None
        else:
            lm_head_w = model.lm_head.weight.detach().to(device="cpu", dtype=storage_dtype).contiguous().clone()

        layers: list[dict[str, torch.Tensor]] = []
        for layer in model.model.layers:
            layer_sd = {
                k: v.detach().to(device="cpu", dtype=storage_dtype).contiguous().clone()
                for k, v in layer.state_dict().items()
            }
            layers.append(layer_sd)

    return ParentModelStore(
        name=name,
        model_id=model_id,
        role=role,
        config=cfg,
        embed_tokens=embed_w,
        norm_weight=norm_w,
        lm_head_weight=lm_head_w,
        layers=layers,
        storage_dtype=storage_dtype,
    )


def build_synthetic_qwen2_config(tiny: SyntheticTinyConfig) -> Qwen2Config:
    return Qwen2Config(
        vocab_size=tiny.vocab_size,
        hidden_size=tiny.hidden_size,
        intermediate_size=tiny.intermediate_size,
        num_hidden_layers=tiny.num_hidden_layers,
        num_attention_heads=tiny.num_attention_heads,
        num_key_value_heads=tiny.num_key_value_heads,
        max_position_embeddings=tiny.max_position_embeddings,
        tie_word_embeddings=tiny.tie_word_embeddings,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_dropout=0.0,
        attn_implementation="eager",
    )


def build_synthetic_qwen3_config(tiny: SyntheticTinyConfig) -> Any:
    from transformers import Qwen3Config

    head_dim = tiny.hidden_size // tiny.num_attention_heads
    return Qwen3Config(
        vocab_size=tiny.vocab_size,
        hidden_size=tiny.hidden_size,
        intermediate_size=tiny.intermediate_size,
        num_hidden_layers=tiny.num_hidden_layers,
        num_attention_heads=tiny.num_attention_heads,
        num_key_value_heads=tiny.num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=tiny.max_position_embeddings,
        tie_word_embeddings=tiny.tie_word_embeddings,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        attention_bias=False,
        attention_dropout=0.0,
        attn_implementation="eager",
    )


def load_parent_models(
    cfg: FrankenConfig,
    hf_cache_dir: str | None = None,
) -> tuple[list[ParentModelStore], Any]:
    """Load both parent models into CPU RAM storage dtype and return (parents, tokenizer)."""
    assert_pascal_safe_settings(dtype_compute=cfg.runtime.dtype_compute)
    storage_dtype = torch.float16 if cfg.runtime.dtype_storage == "float16" else torch.float32

    if cfg.synthetic_tiny is not None:
        arch = get_arch_spec(cfg.synthetic_tiny.model_type)
        tiny_cfg = (
            build_synthetic_qwen3_config(cfg.synthetic_tiny)
            if arch.model_type == "qwen3"
            else build_synthetic_qwen2_config(cfg.synthetic_tiny)
        )
        parents: list[ParentModelStore] = []
        for idx, m_spec in enumerate(cfg.models):
            torch.manual_seed(cfg.seed + idx * 1009)
            model = arch.causal_lm_cls(tiny_cfg).to(dtype=storage_dtype)
            model.eval()
            parents.append(
                _extract_parent_store(model, m_spec.name, m_spec.model_id, m_spec.role, storage_dtype)
            )
            del model
        gc.collect()
        tokenizer = ByteTokenizer(vocab_size=cfg.synthetic_tiny.vocab_size)
        return parents, tokenizer

    supported = supported_causal_lm_types()
    parents = []
    tokenizer: Any = None
    expected_model_type: str | None = None
    for _idx, m_spec in enumerate(cfg.models):
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(
                m_spec.model_id,
                cache_dir=hf_cache_dir,
                trust_remote_code=False,
            )
        model = AutoModelForCausalLM.from_pretrained(
            m_spec.model_id,
            cache_dir=hf_cache_dir,
            dtype=storage_dtype,
            attn_implementation="eager",
            trust_remote_code=False,
        )
        if not isinstance(model, supported):
            raise TypeError(
                f"Expected Qwen2ForCausalLM or Qwen3ForCausalLM for '{m_spec.model_id}', "
                f"got {type(model).__name__}"
            )
        cur_type = str(getattr(model.config, "model_type", "")).lower()
        if expected_model_type is None:
            expected_model_type = cur_type
        elif cur_type != expected_model_type:
            raise ValueError(
                f"Parent architecture mismatch: '{parents[0].model_id}' is {expected_model_type!r}, "
                f"but '{m_spec.model_id}' is {cur_type!r}"
            )
        model.eval()
        parents.append(
            _extract_parent_store(model, m_spec.name, m_spec.model_id, m_spec.role, storage_dtype)
        )
        del model
        gc.collect()

    return parents, tokenizer


def _decoder_layer_call_supports_position_embeddings(layer_cls: type[Any] = Qwen2DecoderLayer) -> bool:
    sig = inspect.signature(layer_cls.forward)
    return "position_embeddings" in sig.parameters


def _build_causal_mask(
    seq_len: int,
    past_seen: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Construct additive 4D causal mask compatible with eager Qwen2 attention."""
    if seq_len == 1 and past_seen == 0:
        return None
    total_len = past_seen + seq_len
    if seq_len == 1:
        # Decode step attends to all past keys plus itself.
        return torch.zeros((1, 1, 1, total_len), device=device, dtype=dtype)
    min_val = torch.finfo(dtype).min
    mask = torch.full((seq_len, total_len), min_val, device=device, dtype=dtype)
    # Allow key positions <= past_seen + query_pos
    cond = torch.arange(total_len, device=device)[None, :] <= (
        torch.arange(seq_len, device=device)[:, None] + past_seen
    )
    mask.masked_fill_(cond, 0.0)
    return mask.unsqueeze(0).unsqueeze(0)


def _layer_bytes(layer_sd: dict[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in layer_sd.values())


def _copy_state_dict_to_module_fp32(
    module: torch.nn.Module,
    layer_sd: dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    """Copy a stored (FP16 or FP32) layer state dict into an FP32 decoder layer in-place.

    `param.data.copy_(src)` performs device transfer and FP16->FP32 cast directly into the
    destination buffer without allocating an extra intermediate FP32 copy.
    """
    with torch.no_grad():
        for name, param in module.named_parameters():
            param.data.copy_(layer_sd[name])


DEFAULT_QWEN_STOP_TOKENS = (
    "<|endoftext|>",
    "<|im_end|>",
    "<|file_sep|>",
    "<|fim_pad|>",
)


def resolve_stop_token_ids(
    tokenizer: Any,
    extra_tokens: tuple[str, ...] | list[str] = DEFAULT_QWEN_STOP_TOKENS,
) -> list[int]:
    """Dynamically resolve single-token stop IDs (EOS + Qwen2.5 chat/FIM control tokens)."""
    ids: set[int] = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and eos_id >= 0:
        ids.add(int(eos_id))
    elif isinstance(eos_id, (list, tuple)):
        for x in eos_id:
            if isinstance(x, int) and x >= 0:
                ids.add(int(x))

    for tok in extra_tokens:
        try:
            enc = tokenizer.encode(tok, add_special_tokens=False)
            if isinstance(enc, list) and len(enc) == 1 and isinstance(enc[0], int) and enc[0] >= 0:
                ids.add(int(enc[0]))
                continue
        except Exception:
            pass
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
            unk_id = getattr(tokenizer, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                ids.add(int(tid))
        except Exception:
            pass
    return sorted(ids)


def _merge_stop_token_ids(
    tokenizer: Any,
    stop_token_ids: list[int] | set[int] | None,
    eos_token_ids: list[int] | set[int] | None,
) -> set[int]:
    stop_ids: set[int] = set()
    if stop_token_ids:
        stop_ids.update(int(x) for x in stop_token_ids)
    if eos_token_ids:
        stop_ids.update(int(x) for x in eos_token_ids)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and eos_id >= 0:
        stop_ids.add(int(eos_id))
    return stop_ids


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    num_generated_tokens: int
    prefill_ms: float
    decode_ms: float
    tok_per_sec: float
    peak_vram_mib: float


class VirtualFrankenModel:
    """Zero-copy Franken-model executor with exact FP32 compute and real KV-cache decode.

    Modes:
      - `gtx1050_hybrid_fp32`: keeps merged layers in FP16 up to VRAM cache budget (overflow
        in pinned CPU RAM) and casts layer-by-layer to FP32 inside forward, freeing scratch
        buffers immediately.
      - `gpu_resident_fp32`: keeps the entire materialized genome resident on CUDA in FP32.
      - `cpu_fp32`: runs entirely on CPU in FP32.
    """

    def __init__(
        self,
        parents: list[ParentModelStore],
        genome: Genome,
        mode: str = "auto",
        vram_budget_mib: int = 1600,
        vram_gc_threshold_mib: int = 1350,
        layer_cache_budget_mib: int = 650,
        pin_offloaded_layers: bool = True,
        allow_cpu_fallback: bool = True,
        skip_zero_alpha: bool = True,
    ) -> None:
        assert_pascal_safe_settings(dtype_compute="float32")
        if not parents:
            raise ValueError("VirtualFrankenModel requires at least one parent model")

        layer_counts = [p.num_layers for p in parents]
        assert_valid_genome(genome, layer_counts, min_layers=1, max_layers=128)

        self.parents = parents
        self.genome = genome
        self.vram_budget_mib = int(vram_budget_mib)
        self.vram_gc_threshold_mib = int(vram_gc_threshold_mib)
        self.layer_cache_budget_mib = int(layer_cache_budget_mib)
        self.pin_offloaded_layers = bool(pin_offloaded_layers)
        self.skip_zero_alpha = bool(skip_zero_alpha)

        cuda_ok = torch.cuda.is_available()
        vram_total_mib = 0.0
        if cuda_ok:
            _, total_b = torch.cuda.mem_get_info(0)
            vram_total_mib = total_b / MIB
        self.mode = select_execution_mode(
            mode,
            cuda_available=cuda_ok,
            vram_total_mib=vram_total_mib,
            allow_cpu_fallback=allow_cpu_fallback,
        )
        self.device = torch.device("cuda:0" if self.mode != "cpu_fp32" else "cpu")
        self._storage_dtype = (
            torch.float16 if self.mode == "gtx1050_hybrid_fp32" else torch.float32
        )
        base_cfg = parents[genome.embed_src].config
        base_arch = str(getattr(base_cfg, "model_type", "")).lower()
        for p in parents:
            p_arch = str(getattr(p.config, "model_type", "")).lower()
            if p_arch != base_arch:
                raise ValueError(
                    f"Parent architecture mismatch: '{parents[genome.embed_src].model_id}' is "
                    f"{base_arch!r}, but '{p.model_id}' is {p_arch!r}"
                )
        self._arch = get_arch_spec(base_arch)
        self._has_pos_emb_arg = _decoder_layer_call_supports_position_embeddings(
            self._arch.decoder_layer_cls
        )
        layer_params = inspect.signature(self._arch.decoder_layer_cls.forward).parameters
        self._layer_cache_kw = (
            "past_key_values" if "past_key_values" in layer_params else "past_key_value"
        )
        attn_params = inspect.signature(self._arch.attention_cls.forward).parameters
        self._attn_cache_kw = (
            "past_key_values" if "past_key_values" in attn_params else "past_key_value"
        )

        self.config = self._arch.config_cls.from_dict(base_cfg.to_dict())
        self.config.num_hidden_layers = genome.num_layers
        self.config.layer_types = ["full_attention"] * genome.num_layers
        self.config._attn_implementation = "eager"

        embed_parent = parents[genome.embed_src]
        self._embed_cpu = embed_parent.embed_tokens
        self._lm_head_cpu = embed_parent.get_lm_head()
        self._embed_gpu: torch.Tensor | None = None
        self._lm_head_gpu_fp16: torch.Tensor | None = None
        self._lm_head_gpu_fp32: torch.Tensor | None = None
        self._lm_head_on_gpu_mode: str = "cpu_stream"

        self.norm = self._arch.rmsnorm_cls(self.config.hidden_size, eps=self.config.rms_norm_eps).to(
            device=self.device, dtype=torch.float32
        )
        with torch.no_grad():
            self.norm.weight.copy_(embed_parent.norm_weight.to(device=self.device, dtype=torch.float32))

        self.rotary_emb = self._arch.rotary_cls(config=self.config).to(
            device=self.device, dtype=torch.float32
        )

        self._layer_slots: list[dict[str, torch.Tensor]] = []
        self._layer_locations: list[str] = []  # "cuda_fp16", "cpu_pinned_fp16", "cpu_fp32", "cuda_fp32"
        self._scratch_layer: torch.nn.Module | None = None
        self._resident_layers: list[torch.nn.Module] = []
        self._lm_head_chunk_size = 16384
        self._lm_head_chunk_buf: torch.Tensor | None = None
        self._closed = False

        self._materialize()

    def _materialize(self) -> None:
        if self.mode == "gpu_resident_fp32":
            self._embed_gpu = self._embed_cpu.to(device=self.device, dtype=torch.float32)
            self._lm_head_gpu_fp32 = self._lm_head_cpu.to(device=self.device, dtype=torch.float32)
            self._lm_head_on_gpu_mode = "gpu_fp32"
            for idx, step in enumerate(self.genome.steps):
                sd_a = self.parents[step.src_a[0]].layers[step.src_a[1]]
                sd_b = (
                    self.parents[step.src_b[0]].layers[step.src_b[1]]
                    if step.src_b is not None
                    else None
                )
                merged = materialize_step_state_dict(
                    step, sd_a, sd_b, storage_dtype=torch.float32, apply_alpha_folding=True
                )
                layer = self._arch.decoder_layer_cls(self.config, layer_idx=idx).to(
                    device=self.device, dtype=torch.float32
                )
                _copy_state_dict_to_module_fp32(layer, merged, self.device)
                layer.eval()
                self._resident_layers.append(layer)
                self._layer_locations.append("cuda_fp32")
            return

        if self.mode == "cpu_fp32":
            for idx, step in enumerate(self.genome.steps):
                sd_a = self.parents[step.src_a[0]].layers[step.src_a[1]]
                sd_b = (
                    self.parents[step.src_b[0]].layers[step.src_b[1]]
                    if step.src_b is not None
                    else None
                )
                merged = materialize_step_state_dict(
                    step, sd_a, sd_b, storage_dtype=torch.float32, apply_alpha_folding=True
                )
                layer = self._arch.decoder_layer_cls(self.config, layer_idx=idx).to(
                    device=self.device, dtype=torch.float32
                )
                _copy_state_dict_to_module_fp32(layer, merged, self.device)
                layer.eval()
                self._resident_layers.append(layer)
                self._layer_locations.append("cpu_fp32")
            return

        # gtx1050_hybrid_fp32:
        # 1) Reuse a single FP32 scratch decoder layer on CUDA.
        self._scratch_layer = self._arch.decoder_layer_cls(self.config, layer_idx=0).to(
            device=self.device, dtype=torch.float32
        )
        self._scratch_layer.eval()
        scratch_mib = sum(p.numel() * 4 for p in self._scratch_layer.parameters()) / MIB

        # 2) Decide lm_head placement (FP16 on GPU with chunked FP32 matmul when it fits comfortably).
        lm_head_fp16_mib = (self._lm_head_cpu.numel() * 2) / MIB
        chunk_rows = min(self._lm_head_chunk_size, self._lm_head_cpu.shape[0])
        chunk_buf_mib = (chunk_rows * self._lm_head_cpu.shape[1] * 4) / MIB
        if lm_head_fp16_mib <= 0.30 * self.vram_budget_mib:
            self._lm_head_gpu_fp16 = self._lm_head_cpu.to(
                device=self.device, dtype=torch.float16
            ).contiguous()
            self._lm_head_on_gpu_mode = "gpu_fp16_chunked"
            lm_head_reserve_mib = lm_head_fp16_mib + chunk_buf_mib + 64.0
        else:
            self._lm_head_on_gpu_mode = "cpu_stream"
            lm_head_reserve_mib = chunk_buf_mib + 96.0
        self._lm_head_chunk_buf = torch.empty(
            (chunk_rows, self._lm_head_cpu.shape[1]),
            device=self.device,
            dtype=torch.float32,
        )

        # 3) Compute safe GPU FP16 layer cache budget staying well under vram_budget_mib.
        safe_cache_cap = max(
            0.0,
            min(
                float(self.layer_cache_budget_mib),
                float(self.vram_budget_mib) - scratch_mib - lm_head_reserve_mib - 260.0,
            ),
        )
        used_cache_mib = 0.0
        for step in self.genome.steps:
            sd_a = self.parents[step.src_a[0]].layers[step.src_a[1]]
            sd_b = (
                self.parents[step.src_b[0]].layers[step.src_b[1]]
                if step.src_b is not None
                else None
            )
            merged_fp16 = materialize_step_state_dict(
                step, sd_a, sd_b, storage_dtype=torch.float16, apply_alpha_folding=True
            )
            size_mib = _layer_bytes(merged_fp16) / MIB
            if used_cache_mib + size_mib <= safe_cache_cap:
                gpu_sd = {
                    k: v.to(device=self.device, dtype=torch.float16).contiguous()
                    for k, v in merged_fp16.items()
                }
                self._layer_slots.append(gpu_sd)
                self._layer_locations.append("cuda_fp16")
                used_cache_mib += size_mib
            else:
                if self.pin_offloaded_layers and torch.cuda.is_available():
                    cpu_sd = {k: v.contiguous().pin_memory() for k, v in merged_fp16.items()}
                    self._layer_locations.append("cpu_pinned_fp16")
                else:
                    cpu_sd = {k: v.contiguous() for k, v in merged_fp16.items()}
                    self._layer_locations.append("cpu_fp16")
                self._layer_slots.append(cpu_sd)

    @property
    def layer_locations(self) -> list[str]:
        return list(self._layer_locations)

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._embed_gpu is not None:
            return F.embedding(input_ids.to(self.device), self._embed_gpu)
        cpu_ids = input_ids.to("cpu")
        emb_fp32 = F.embedding(cpu_ids, self._embed_cpu.to(dtype=torch.float32)) if self._embed_cpu.dtype != torch.float32 else F.embedding(cpu_ids, self._embed_cpu)
        return emb_fp32.to(device=self.device, dtype=torch.float32)

    def _project_lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._lm_head_gpu_fp32 is not None:
            return F.linear(hidden_states, self._lm_head_gpu_fp32)

        if self.mode == "cpu_fp32":
            w = self._lm_head_cpu
            if w.dtype != torch.float32:
                w = w.to(torch.float32)
            return F.linear(hidden_states, w)

        # Chunked exact FP32 matmul reusing a single bounded FP32 buffer on GTX 1050.
        src = self._lm_head_gpu_fp16 if self._lm_head_gpu_fp16 is not None else self._lm_head_cpu
        vocab_size = src.shape[0]
        chunks: list[torch.Tensor] = []
        chunk_sz = self._lm_head_chunk_size
        buf = self._lm_head_chunk_buf
        for start in range(0, vocab_size, chunk_sz):
            end = min(start + chunk_sz, vocab_size)
            n_rows = end - start
            if buf is not None and n_rows <= buf.shape[0]:
                w_chunk = buf[:n_rows]
                w_chunk.copy_(src[start:end])
                chunks.append(F.linear(hidden_states, w_chunk))
            else:
                w_chunk = src[start:end].to(device=self.device, dtype=torch.float32)
                chunks.append(F.linear(hidden_states, w_chunk))
                del w_chunk
        logits = torch.cat(chunks, dim=-1)
        return logits

    def _run_layer(
        self,
        layer_idx: int,
        step: LayerStep,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_value: DynamicCache | None,
        cache_position: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if self.skip_zero_alpha and step.alpha_attn == 0.0 and step.alpha_mlp == 0.0:
            return hidden_states

        if self._scratch_layer is not None:
            layer = self._scratch_layer
            layer.self_attn.layer_idx = layer_idx
            _copy_state_dict_to_module_fp32(layer, self._layer_slots[layer_idx], self.device)
        else:
            layer = self._resident_layers[layer_idx]

        # Skip disabled sublayers cleanly (mathematically identical to zeroed o_proj/down_proj).
        if self.skip_zero_alpha and (step.alpha_attn == 0.0 or step.alpha_mlp == 0.0):
            h = hidden_states
            if step.alpha_attn != 0.0:
                residual = h
                h_norm = layer.input_layernorm(h)
                attn_kwargs: dict[str, Any] = {
                    "hidden_states": h_norm,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                    self._attn_cache_kw: past_key_value,
                    "output_attentions": False,
                    "use_cache": past_key_value is not None,
                    "cache_position": cache_position,
                }
                if self._has_pos_emb_arg:
                    attn_kwargs["position_embeddings"] = position_embeddings
                attn_out = layer.self_attn(**attn_kwargs)
                attn_tensor = attn_out[0] if isinstance(attn_out, tuple) else attn_out
                h = residual + attn_tensor
            if step.alpha_mlp != 0.0:
                residual = h
                h_norm = layer.post_attention_layernorm(h)
                h = residual + layer.mlp(h_norm)
            return h

        layer_kwargs: dict[str, Any] = {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            self._layer_cache_kw: past_key_value,
            "output_attentions": False,
            "use_cache": past_key_value is not None,
            "cache_position": cache_position,
        }
        if self._has_pos_emb_arg:
            layer_kwargs["position_embeddings"] = position_embeddings
        outputs = layer(hidden_states, **layer_kwargs)
        return outputs[0] if isinstance(outputs, tuple) else outputs

    def _build_batched_causal_mask(
        self,
        padding_mask: torch.Tensor,
        seq_len: int,
        past_seen: int,
    ) -> torch.Tensor:
        """Build 4D additive causal + left-padding mask (B, 1, S, past_seen + S) in FP32."""
        total_len = past_seen + seq_len
        batch_size = padding_mask.shape[0]
        min_val = torch.finfo(torch.float32).min
        # Base causal mask (1, 1, S, total_len)
        if seq_len == 1:
            causal = torch.zeros((1, 1, 1, total_len), device=self.device, dtype=torch.float32)
        else:
            c2d = torch.full((seq_len, total_len), min_val, device=self.device, dtype=torch.float32)
            cond = torch.arange(total_len, device=self.device)[None, :] <= (
                torch.arange(seq_len, device=self.device)[:, None] + past_seen
            )
            c2d.masked_fill_(cond, 0.0)
            causal = c2d.unsqueeze(0).unsqueeze(0)
        # Mask out padded key positions (padding_mask: 1=valid, 0=pad)
        pad_4d = padding_mask.to(device=self.device, dtype=torch.float32).view(batch_size, 1, 1, total_len)
        pad_bias = (1.0 - pad_4d) * min_val
        return causal + pad_bias

    @torch.no_grad()
    def forward_logits(
        self,
        input_ids: torch.Tensor,
        past_key_values: DynamicCache | None = None,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, DynamicCache | None]:
        """Run exact FP32 forward pass and return (logits, past_key_values)."""
        if self._closed:
            raise RuntimeError("VirtualFrankenModel has already been closed")

        batch_size, seq_len = input_ids.shape
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        # If an earlier layer was skipped due to alpha_attn=0.0, get_seq_length() on cache
        # might report 0; use explicit tracked counter.
        if past_key_values is not None and hasattr(past_key_values, "_franken_seen"):
            past_seen = int(past_key_values._franken_seen)

        cache_position = torch.arange(
            past_seen, past_seen + seq_len, device=self.device, dtype=torch.long
        )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)
        else:
            position_ids = position_ids.to(device=self.device, dtype=torch.long)

        hidden_states = self._embed(input_ids)
        if attention_mask is not None:
            causal_mask: torch.Tensor | None = self._build_batched_causal_mask(
                attention_mask, seq_len, past_seen
            )
        else:
            causal_mask = _build_causal_mask(seq_len, past_seen, self.device, torch.float32)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for idx, step in enumerate(self.genome.steps):
            hidden_states = self._run_layer(
                layer_idx=idx,
                step=step,
                hidden_states=hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values if use_cache else None,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        if past_key_values is not None:
            past_key_values._franken_seen = past_seen + seq_len  # type: ignore[attr-defined]

        hidden_states = self.norm(hidden_states)
        if logits_to_keep is not None and logits_to_keep > 0:
            hidden_states = hidden_states[:, -logits_to_keep:, :]
        logits = self._project_lm_head(hidden_states)
        return logits, past_key_values

    @torch.no_grad()
    def compute_perplexity(self, input_ids: torch.Tensor, chunk_tokens: int = 64) -> float:
        """Compute exact FP32 perplexity in bounded memory (returns inf on NaN/Inf logits)."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        seq_len = input_ids.shape[1]
        if seq_len < 2:
            return float("inf")

        cache = DynamicCache()
        total_nll = 0.0
        total_count = 0
        pos = 0
        while pos < seq_len:
            end = min(pos + chunk_tokens, seq_len)
            chunk = input_ids[:, pos:end]
            logits, cache = self.forward_logits(chunk, past_key_values=cache, use_cache=True)
            if not torch.isfinite(logits).all():
                return float("inf")
            # Next-token targets: align chunk[:-1] -> chunk[1:] and bridge across chunk boundaries.
            if end - pos > 1:
                shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
                shift_labels = chunk[:, 1:].to(self.device).reshape(-1)
                nll = F.cross_entropy(shift_logits, shift_labels, reduction="sum")
                total_nll += float(nll.item())
                total_count += int(shift_labels.numel())
            if end < seq_len:
                last_logit = logits[:, -1:, :].reshape(-1, logits.shape[-1])
                next_label = input_ids[:, end : end + 1].to(self.device).reshape(-1)
                nll = F.cross_entropy(last_logit, next_label, reduction="sum")
                total_nll += float(nll.item())
                total_count += 1
            pos = end

        if total_count == 0:
            return float("inf")
        avg_nll = total_nll / total_count
        if avg_nll > 80.0:
            return float("inf")
        return float(torch.exp(torch.tensor(avg_nll)).item())

    @torch.no_grad()
    def generate_greedy(
        self,
        tokenizer: Any,
        prompt: str,
        max_new_tokens: int = 96,
        stop_strings: list[str] | None = None,
        eos_token_ids: list[int] | None = None,
        stop_token_ids: list[int] | set[int] | None = None,
        reset_peak_mem: bool = False,
    ) -> GenerationResult:
        """Deterministic greedy decode (do_sample=False) with real KV-cache."""
        if reset_peak_mem:
            reset_cuda_peak_stats()

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [getattr(tokenizer, "bos_token_id", None) or getattr(tokenizer, "eos_token_id", 1)]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long)

        stop_ids = _merge_stop_token_ids(tokenizer, stop_token_ids, eos_token_ids)

        t0 = time.perf_counter()
        logits, cache = self.forward_logits(input_ids, use_cache=True, logits_to_keep=1)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        generated: list[int] = []
        t1 = time.perf_counter()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("NaN or Inf encountered in logits during prefill")
        next_token = int(torch.argmax(logits[0, -1, :]).item())

        for _ in range(max_new_tokens):
            if next_token in stop_ids:
                break
            generated.append(next_token)
            if stop_strings:
                cur_text = tokenizer.decode(generated, skip_special_tokens=False)
                if any(s in cur_text for s in stop_strings):
                    break
            if len(generated) >= max_new_tokens:
                break
            step_in = torch.tensor([[next_token]], dtype=torch.long)
            logits, cache = self.forward_logits(
                step_in, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            if not torch.isfinite(logits).all():
                raise FloatingPointError("NaN or Inf encountered in logits during decode")
            next_token = int(torch.argmax(logits[0, -1, :]).item())

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t1) * 1000.0
        text = tokenizer.decode(generated, skip_special_tokens=True)
        if stop_strings:
            for s in stop_strings:
                pos = text.find(s)
                if pos != -1:
                    text = text[:pos]

        n_tok = len(generated)
        tok_per_sec = (n_tok / (decode_ms / 1000.0)) if decode_ms > 0 and n_tok > 0 else 0.0
        mem = get_cuda_memory_stats_mib()
        return GenerationResult(
            text=text,
            token_ids=generated,
            num_generated_tokens=n_tok,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            tok_per_sec=round(tok_per_sec, 2),
            peak_vram_mib=mem["peak_reserved_mib"],
        )

    @torch.no_grad()
    def generate_greedy_batch(
        self,
        tokenizer: Any,
        prompts: list[str],
        max_new_tokens: int = 96,
        stop_strings: list[str] | None = None,
        eos_token_ids: list[int] | None = None,
        stop_token_ids: list[int] | set[int] | None = None,
        reset_peak_mem: bool = False,
    ) -> list[GenerationResult]:
        """Exact left-padded batched greedy decode amortizing weight casts across prompts."""
        if not prompts:
            return []
        if len(prompts) == 1:
            return [
                self.generate_greedy(
                    tokenizer,
                    prompts[0],
                    max_new_tokens=max_new_tokens,
                    stop_strings=stop_strings,
                    eos_token_ids=eos_token_ids,
                    stop_token_ids=stop_token_ids,
                    reset_peak_mem=reset_peak_mem,
                )
            ]

        if reset_peak_mem:
            reset_cuda_peak_stats()

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
        fallback_bos = getattr(tokenizer, "bos_token_id", None) or getattr(tokenizer, "eos_token_id", 1) or 1

        encoded = [tokenizer.encode(p, add_special_tokens=False) or [int(fallback_bos)] for p in prompts]
        bsz = len(encoded)
        max_p = max(len(seq) for seq in encoded)

        input_ids = torch.full((bsz, max_p), int(pad_id), dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_p), dtype=torch.long)
        for i, seq in enumerate(encoded):
            start = max_p - len(seq)
            input_ids[i, start:] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, start:] = 1

        # Exact position_ids for left-padded sequences (real tokens start at 0).
        pos_ids = (attn_mask.cumsum(dim=1) - 1).clamp_min(0)

        stop_ids = _merge_stop_token_ids(tokenizer, stop_token_ids, eos_token_ids)

        t0 = time.perf_counter()
        logits, cache = self.forward_logits(
            input_ids,
            use_cache=True,
            logits_to_keep=1,
            attention_mask=attn_mask,
            position_ids=pos_ids,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        if not torch.isfinite(logits).all():
            raise FloatingPointError("NaN or Inf encountered in logits during batched prefill")

        next_tokens = torch.argmax(logits[:, -1, :], dim=-1).tolist()
        cur_pos = pos_ids[:, -1]  # last real prompt position per row
        finished = [False] * bsz
        gen_lists: list[list[int]] = [[] for _ in range(bsz)]

        t1 = time.perf_counter()
        for _ in range(max_new_tokens):
            all_done = True
            step_ids: list[int] = []
            for i in range(bsz):
                if finished[i]:
                    step_ids.append(int(pad_id))
                    continue
                tok_i = int(next_tokens[i])
                if tok_i in stop_ids:
                    finished[i] = True
                    step_ids.append(int(pad_id))
                    continue
                gen_lists[i].append(tok_i)
                if stop_strings:
                    cur_txt = tokenizer.decode(gen_lists[i], skip_special_tokens=False)
                    if any(s in cur_txt for s in stop_strings):
                        finished[i] = True
                        step_ids.append(int(pad_id))
                        continue
                if len(gen_lists[i]) >= max_new_tokens:
                    finished[i] = True
                    step_ids.append(int(pad_id))
                    continue
                all_done = False
                step_ids.append(tok_i)

            if all_done:
                break

            step_in = torch.tensor(step_ids, dtype=torch.long).unsqueeze(1)
            new_col = torch.ones((bsz, 1), dtype=torch.long)
            attn_mask = torch.cat([attn_mask, new_col], dim=1)
            cur_pos = cur_pos + 1
            logits, cache = self.forward_logits(
                step_in,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                attention_mask=attn_mask,
                position_ids=cur_pos.unsqueeze(1),
            )
            if not torch.isfinite(logits).all():
                raise FloatingPointError("NaN or Inf encountered in logits during batched decode")
            next_tokens = torch.argmax(logits[:, -1, :], dim=-1).tolist()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t1) * 1000.0
        mem = get_cuda_memory_stats_mib()

        total_gen_tokens = sum(len(x) for x in gen_lists)
        batch_tps = (total_gen_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and total_gen_tokens > 0 else 0.0
        per_row_prefill = round(prefill_ms / bsz, 2)
        per_row_decode = round(decode_ms / bsz, 2)

        results: list[GenerationResult] = []
        for toks in gen_lists:
            text = tokenizer.decode(toks, skip_special_tokens=True)
            if stop_strings:
                for s in stop_strings:
                    pos = text.find(s)
                    if pos != -1:
                        text = text[:pos]
            results.append(
                GenerationResult(
                    text=text,
                    token_ids=toks,
                    num_generated_tokens=len(toks),
                    prefill_ms=per_row_prefill,
                    decode_ms=per_row_decode,
                    tok_per_sec=round(batch_tps, 2),
                    peak_vram_mib=mem["peak_reserved_mib"],
                )
            )
        return results

    def close(self, force_gc: bool = False) -> None:
        """Explicitly release all GPU tensors, scratch buffers, and cached layers."""
        if self._closed:
            return
        self._closed = True
        self._layer_slots.clear()
        self._resident_layers.clear()
        self._scratch_layer = None
        self._embed_gpu = None
        self._lm_head_gpu_fp16 = None
        self._lm_head_gpu_fp32 = None
        self._lm_head_chunk_buf = None
        if hasattr(self, "norm"):
            del self.norm
        if hasattr(self, "rotary_emb"):
            del self.rotary_emb
        maybe_release_vram(threshold_mib=self.vram_gc_threshold_mib, force=force_gc)

    def __enter__(self) -> VirtualFrankenModel:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(force_gc=False)


def describe_runtime_mode(cfg: FrankenConfig) -> str:
    hw = probe_hardware(cfg.runtime.vram_budget_mib)
    return select_execution_mode(
        cfg.runtime.mode,
        cuda_available=hw.cuda_available,
        vram_total_mib=hw.vram_total_mib,
        allow_cpu_fallback=cfg.runtime.allow_cpu_fallback,
    )
