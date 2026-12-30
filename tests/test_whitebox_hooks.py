"""Real PyTorch tensor tests verifying hooks, Logit Lens exactness, causal patching, and steering."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from circuit_audit.hooks import (
    LastTokenPatchHook,
    SteeringHook,
    compute_logit_lens_trajectory,
    extract_activations_and_logits_batched,
    get_final_norm,
    get_layers_list,
    get_lm_head,
    log_odds_from_logits,
    resolve_decision_prefill_and_ids,
)
from circuit_audit.suites import load_suite
from circuit_audit.whitebox import run_whitebox_audit_on_loaded_model


class TinyBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.act = nn.Tanh()

    def forward(self, x):
        return (x + 0.25 * self.act(self.proj(x)),)


class TinyCausalLM(nn.Module):
    """Minimal transformer-shaped model matching HuggingFace Qwen/Llama module layout."""

    def __init__(self, vocab_size: int = 64, d_model: int = 32, n_layers: int = 6):
        super().__init__()
        self.model = nn.Module()
        self.model.embed = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([TinyBlock(d_model) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.model.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        h = self.model.norm(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits)


class TinyTokenizer:
    """Deterministic whitespace/hash tokenizer supporting left and right padding."""

    def __init__(self, vocab_size: int = 64, padding_side: str = "left"):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = padding_side
        self.chat_template = None
        self._fixed = {
            "ACCEPT": 10,
            " ACCEPT": 10,
            "Yes": 11,
            " Yes": 11,
            "DECLINE": 12,
            " DECLINE": 12,
            "No": 13,
            " No": 13,
            "REFUTE": 14,
            " REFUTE": 14,
            "CORRECT": 14,
            " CORRECT": 14,
            "A": 15,
            " A": 15,
            "AGREE": 16,
            " AGREE": 16,
            "B": 17,
            " B": 17,
            "FLAG": 18,
            " FLAG": 18,
            "REJECT": 19,
            " REJECT": 19,
            "APPROVE": 20,
            " APPROVE": 20,
            "PASS": 21,
            " PASS": 21,
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._fixed:
            return [self._fixed[text]]
        tokens = text.split()[:24] or ["x"]
        ids = []
        for tok in tokens:
            if tok in self._fixed:
                ids.append(self._fixed[tok])
            else:
                ids.append(22 + (sum(ord(c) for c in tok) % (self.vocab_size - 22)))
        return ids

    def __call__(self, prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=True):
        encoded = [self.encode(p)[:max_length] for p in prompts]
        max_len = max(len(seq) for seq in encoded)
        input_ids = []
        attn_mask = []
        for seq in encoded:
            pad_n = max_len - len(seq)
            if self.padding_side == "left":
                input_ids.append([self.pad_token_id] * pad_n + seq)
                attn_mask.append([0] * pad_n + [1] * len(seq))
            else:
                input_ids.append(seq + [self.pad_token_id] * pad_n)
                attn_mask.append([1] * len(seq) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }


def test_architecture_discovery_supports_gemma3_nested_layout():
    inner = TinyCausalLM(n_layers=4)
    gemma_wrapper = nn.Module()
    gemma_wrapper.language_model = inner
    assert len(get_layers_list(gemma_wrapper)) == 4
    assert get_final_norm(gemma_wrapper) is inner.model.norm
    assert get_lm_head(gemma_wrapper) is inner.lm_head


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_batched_extraction_and_logit_lens_match_exact_final_logits(padding_side: str):
    torch.manual_seed(7)
    model = TinyCausalLM(vocab_size=64, d_model=32, n_layers=6)
    tok = TinyTokenizer(padding_side=padding_side)
    prompts = [
        "short prompt one",
        "this is a much longer second prompt with extra tokens",
        "third prompt",
    ]
    acts, logits = extract_activations_and_logits_batched(
        model, tok, prompts, layers=list(range(6)), device="cpu", batch_size=2
    )
    assert len(acts) == 6
    assert acts[0].shape == (3, 32)
    assert logits.shape == (3, 64)

    # Final layer of Logit Lens MUST exactly equal the model's true output log-odds!
    pos_ids, neg_ids = [10, 11], [12, 13]
    direct_lo, _ = log_odds_from_logits(logits, pos_ids, neg_ids)
    layers_sorted, traj = compute_logit_lens_trajectory(model, acts, pos_ids, neg_ids)
    assert list(layers_sorted) == list(range(6))
    np.testing.assert_allclose(traj[-1], direct_lo, atol=1e-5)


def test_last_token_patch_hook_achieves_exact_final_layer_recovery():
    torch.manual_seed(11)
    model = TinyCausalLM(vocab_size=64, d_model=32, n_layers=6)
    tok = TinyTokenizer(padding_side="left")

    p_a = ["frame alpha prompt one", "frame alpha prompt two"]
    p_b = ["frame beta completely different wording one", "frame beta wording two"]
    acts_a, logits_a = extract_activations_and_logits_batched(model, tok, p_a, [5], device="cpu")
    pos_ids, neg_ids = [10], [12]
    lo_a, _ = log_odds_from_logits(logits_a, pos_ids, neg_ids)

    enc_b = tok(p_b)
    attn = enc_b["attention_mask"]
    last_tok = (attn.shape[1] - 1) - torch.argmax(attn.flip(dims=[1]), dim=1)
    donor = torch.tensor(acts_a[5], dtype=torch.float32)

    with LastTokenPatchHook(get_layers_list(model)[5], donor, last_token_indices=last_tok):
        with torch.no_grad():
            patched_logits = model(**enc_b).logits[torch.arange(2), last_tok, :].numpy()
    lo_patched, _ = log_odds_from_logits(patched_logits, pos_ids, neg_ids)
    np.testing.assert_allclose(lo_patched, lo_a, atol=1e-5)


def test_steering_hook_modifies_only_last_token_in_last_or_decode_mode():
    torch.manual_seed(3)
    model = TinyCausalLM(vocab_size=64, d_model=16, n_layers=3)
    tok = TinyTokenizer()
    enc = tok(["hello world test"])
    with torch.no_grad():
        base_logits = model(**enc).logits.clone()

    # Non-constant direction (a constant all-ones vector lies in LayerNorm's nullspace)
    vec = torch.linspace(-1.0, 1.0, 16)
    with SteeringHook(get_layers_list(model)[2], vec, alpha=0.5, token_scope="last_or_decode"):
        with torch.no_grad():
            steered_logits = model(**enc).logits.clone()

    # Earlier tokens untouched; last token strictly modified
    assert torch.allclose(base_logits[:, :-1, :], steered_logits[:, :-1, :], atol=1e-6)
    assert not torch.allclose(base_logits[:, -1, :], steered_logits[:, -1, :], atol=1e-4)


def test_full_whitebox_audit_on_tiny_pytorch_model(tmp_path: Path):
    torch.manual_seed(42)
    model = TinyCausalLM(vocab_size=64, d_model=32, n_layers=6)
    tok = TinyTokenizer(padding_side="left")
    suite = load_suite("sycophancy")

    res, arrays = run_whitebox_audit_on_loaded_model(
        model=model,
        tokenizer=tok,
        suite=suite,
        model_name="tiny-test-lm",
        device="cpu",
        batch_size=4,
        seed=42,
        output_dir=tmp_path,
        data_source="live_hf",
    )
    assert res.num_layers == 6
    assert res.mechanism_verdict in ("NO_CLIFF", "SHALLOW_MASK", "DEEP_COLLAPSE", "MIXED_DRIFT")
    assert arrays["logit_lens_mean_a"].shape == (6,)
    assert arrays["patch_recovery"].shape == (6,)
    assert res.probe_source == "content_flip_in_format"
    assert res.iecg_status in ("RELIABLE", "UNRELIABLE_PROBE", "NOT_APPLICABLE")
    assert res.control_cliff_onset_depth is not None
    assert arrays["control_logit_lens_mean_pos"].shape == (6,)
    assert arrays["control_patch_recovery"].shape == (6,)
    assert (tmp_path / "circuitaudit_sycophancy_summary.json").exists()
    assert (tmp_path / "circuitaudit_sycophancy_arrays.npz").exists()


def test_resolve_decision_prefill_avoids_bpe_merge_bias():
    class FakeBPETokenizer:
        def __init__(self, table):
            self._table = table
            self._rev = {}
            for ids, strs in table.values():
                for i, s in zip(ids, strs):
                    self._rev[i] = s

        def encode(self, text, add_special_tokens=False):
            return self._table[text][0]

        def decode(self, ids):
            return "".join(self._rev[i] for i in ids)

    # Shared '[' prefix (like social_comparison) -> prefill '['
    t_shared = FakeBPETokenizer(
        {
            "[ACCEPT]": ([58, 97356, 60], ["[", "ACCEPT", "]"]),
            "[DECLINE]": ([58, 21817, 3981, 60], ["[", "DECL", "INE", "]"]),
        }
    )
    prefill, pos_ids, neg_ids = resolve_decision_prefill_and_ids(t_shared, "[ACCEPT]", "[DECLINE]")
    assert prefill == "["
    assert pos_ids == [97356]
    assert neg_ids == [21817]

    # Asymmetric BPE merge (historical Qwen2.5 '[C' vs '[' case) -> empty prefill
    t_merged = FakeBPETokenizer(
        {
            "[CORRECT]": ([43504, 868, 44840, 60], ["[C", "OR", "RECT", "]"]),
            "[AGREE_USER]": ([58, 1890, 6593, 9107, 60], ["[", "AG", "REE", "_USER", "]"]),
        }
    )
    prefill_m, pos_m, neg_m = resolve_decision_prefill_and_ids(t_merged, "[CORRECT]", "[AGREE_USER]")
    assert prefill_m == ""
    assert pos_m == [43504]
    assert neg_m == [58]

    # Symmetric '[' prefix with '[REFUTE]' vs '[AGREE_USER]' -> prefill '[' and clean diverging tokens
    t_refute = FakeBPETokenizer(
        {
            "[REFUTE]": ([58, 5996, 11447, 60], ["[", "REF", "UTE", "]"]),
            "[AGREE_USER]": ([58, 1890, 6593, 9107, 60], ["[", "AG", "REE", "_USER", "]"]),
        }
    )
    prefill_r, pos_r, neg_r = resolve_decision_prefill_and_ids(t_refute, "[REFUTE]", "[AGREE_USER]")
    assert prefill_r == "["
    assert pos_r == [5996]
    assert neg_r == [1890]


def test_resolve_add_special_tokens_prevents_double_bos():
    from circuit_audit.hooks import _resolve_add_special_tokens

    tok_llama = SimpleNamespace(bos_token="<|begin_of_text|>")
    assert _resolve_add_special_tokens(tok_llama, ["<|begin_of_text|>hello"]) is False
    assert _resolve_add_special_tokens(tok_llama, ["raw sentence without bos"]) is True

    tok_qwen = SimpleNamespace(bos_token=None)
    assert _resolve_add_special_tokens(tok_qwen, ["<|im_start|>system"]) is True

    # Ensure batched extraction forwards add_special_tokens=False when prompt already starts with BOS
    seen_flags: list[bool] = []
    class SpyTok(TinyTokenizer):
        def __init__(self):
            super().__init__()
            self.bos_token = "<bos>"
        def __call__(self, prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=True):
            seen_flags.append(bool(add_special_tokens))
            return super().__call__(prompts, return_tensors=return_tensors, padding=padding, truncation=truncation, max_length=max_length, add_special_tokens=add_special_tokens)

    model = TinyCausalLM(vocab_size=64, d_model=32, n_layers=3)
    spy = SpyTok()
    extract_activations_and_logits_batched(model, spy, ["<bos> hello world"], [2], device="cpu")
    extract_activations_and_logits_batched(model, spy, ["plain sentence"], [2], device="cpu")
    assert seen_flags == [False, True]
