"""H9 regression tests: multi-EOS stopping, FIM special tokenization & suffix trimming, instruct prompts, and web CSS contrast."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from franken_evo.gates.g1_fim_json import (
    STRICT_JSON_SYSTEM_PROMPT,
    build_fim_prompt,
    format_instruct_prompt,
    trim_fim_completion,
    verify_fim_case,
)
from franken_evo.genome import make_base_genome
from franken_evo.virtual_model import (
    ByteTokenizer,
    VirtualFrankenModel,
    _extract_parent_store,
    resolve_stop_token_ids,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_CACHE = REPO_ROOT / ".cache" / "hf" / "hub"


def _make_tiny_store():
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    torch.manual_seed(17)
    m = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)
    m.eval()
    return _extract_parent_store(m, "m0", "synthetic://m0", "coder", torch.float32)


def test_resolve_stop_token_ids_byte_tokenizer() -> None:
    tok = ByteTokenizer(vocab_size=256)
    ids = resolve_stop_token_ids(tok)
    # ByteTokenizer maps <|endoftext|>/eos=1, <|im_end|>=3, <|fim_pad|>=7
    assert {1, 3, 7}.issubset(set(ids))


@pytest.mark.skipif(
    not (HF_CACHE / "models--Qwen--Qwen2.5-Coder-0.5B-Instruct").exists(),
    reason="Local Qwen2.5-Coder-0.5B cache not present",
)
def test_real_qwen_fim_special_tokenization_and_stops() -> None:
    tok = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        cache_dir=str(HF_CACHE),
        local_files_only=True,
        trust_remote_code=False,
    )
    for sp in ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>", "<|file_sep|>", "<|endoftext|>", "<|im_end|>"):
        enc = tok.encode(sp, add_special_tokens=False)
        assert len(enc) == 1, f"Special token {sp} split into {enc}"

    stop_ids = resolve_stop_token_ids(tok)
    assert {151643, 151645, 151662, 151664}.issubset(set(stop_ids))

    # FIM prompt keeps exact special tokens without chat template wrapping
    p = build_fim_prompt({"prefix": "def f():\n    ", "suffix": "\n"})
    p_ids = tok.encode(p, add_special_tokens=False)
    assert p_ids[0] == 151659
    assert 151661 in p_ids
    assert p_ids[-1] == 151660
    assert 151644 not in p_ids  # no <|im_start|>

    # JSON prompt uses chat_template with strict raw-JSON system prompt
    jp = format_instruct_prompt(tok, "Return JSON.", system_prompt=STRICT_JSON_SYSTEM_PROMPT)
    assert "<|im_start|>system" in jp
    assert "raw JSON generator API" in jp
    assert "<|im_start|>assistant\n" in jp


def test_generate_greedy_batch_stops_on_each_multi_eos_token() -> None:
    store = _make_tiny_store()
    g = make_base_genome(0, 2, protected_head=1, protected_tail=1)
    tok = ByteTokenizer(vocab_size=256)
    stop_ids = resolve_stop_token_ids(tok)
    # Also simulate <|file_sep|> mapped to token id 42
    all_stops = sorted(set(stop_ids) | {42})

    # Stub forward_logits so row 0 emits token 10 then <|im_end|>=3,
    # row 1 emits token 11, 12 then <|fim_pad|>=7,
    # row 2 emits token 13 then simulated <|file_sep|>=42.
    seq_plan = [
        [10, 3, 20, 21],
        [11, 12, 7, 22],
        [13, 42, 23, 24],
    ]
    step_counter = {"n": 0}

    def fake_forward(input_ids, past_key_values=None, use_cache=False, logits_to_keep=None, attention_mask=None, position_ids=None):
        bsz = input_ids.shape[0]
        logits = torch.full((bsz, 1, 256), -10.0, dtype=torch.float32)
        idx = min(step_counter["n"], 3)
        for row in range(bsz):
            logits[row, 0, seq_plan[row][idx]] = 10.0
        step_counter["n"] += 1
        return logits, past_key_values

    with VirtualFrankenModel([store], g, mode="cpu_fp32") as vm:
        with patch.object(vm, "forward_logits", side_effect=fake_forward):
            res = vm.generate_greedy_batch(
                tok,
                ["a", "bb", "ccc"],
                max_new_tokens=6,
                stop_token_ids=all_stops,
            )
    assert res[0].token_ids == [10]
    assert res[1].token_ids == [11, 12]
    assert res[2].token_ids == [13]
    for r in res:
        assert not (set(r.token_ids) & set(all_stops))


def test_trim_fim_completion_suffix_overlap_indent_and_sql() -> None:
    # 1) Multiline suffix duplication (Python)
    c_py = "if n % 2 == 0:\n            total += n\n    return total\n\n# Example usage:\nx = 1"
    out_py = trim_fim_completion(c_py, prefix="    for n in nums:\n        ", suffix="\n    return total\n", language="python")
    assert out_py == "if n % 2 == 0:\n            total += n"

    # 2) Bash suffix duplication (`\ndone\n```prose`)
    c_sh = 'echo "Processing file: $f"\ndone\n```\n\nExplanation...'
    out_sh = trim_fim_completion(c_sh, prefix="for f in *.txt; do\n  ", suffix="\ndone\n", language="bash")
    assert out_sh == 'echo "Processing file: $f"'

    # 3) Bash with ``` directly inside completion (before suffix) STILL fails strict gate!
    bad_sh_case = {
        "prefix": "for f in *.txt; do\n  ",
        "suffix": "\ndone\n",
        "language": "bash",
        "verifier": "syntax_assert",
        "must_match_all": [r"\becho\b.*\$f"],
        "must_not_match": ["```"],
    }
    ok_bad, why_bad = verify_fim_case(bad_sh_case, 'echo "$f"\n```bash')
    assert ok_bad is False and "forbidden_pattern" in why_bad

    # 4) Inline SQL suffix overlap + stop at ';'
    c_sql = "SUM(salary) AS total_sal FROM emp GROUP BY dept ORDER BY dept ASC;\nSELECT 1;"
    out_sql = trim_fim_completion(
        c_sql,
        prefix="SELECT dept, ",
        suffix=" AS total_sal FROM emp GROUP BY dept ORDER BY dept ASC;",
        language="sql",
    )
    assert out_sql == "SUM(salary)"

    # 5) SQL statement cutoff at ';'
    out_sql2 = trim_fim_completion(
        "LIMIT 2;\n\nSELECT name FROM products;",
        prefix="SELECT name FROM products ORDER BY price DESC ",
        suffix=";",
        language="sql",
    )
    assert out_sql2 == "LIMIT 2"

    # 6) Duplicate leading indent from prefix
    out_ind = trim_fim_completion(
        "    return sum(values) / len(values)",
        prefix="def mean(values):\n    ",
        suffix="\n",
        language="python",
    )
    assert out_ind == "return sum(values) / len(values)"


def test_web_css_lineage_contrast_and_gate_table_scroll() -> None:
    css = (REPO_ROOT / "src" / "franken_evo" / "web" / "static" / "styles.css").read_text(
        encoding="utf-8"
    )
    # .lineage-node must explicitly declare light foreground color
    lineage_block = css.split(".lineage-node {")[1].split("}")[0]
    assert "color:" in lineage_block
    assert "overflow-x: auto" in css
    assert "#gateTable" in css
