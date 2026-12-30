"""Architecture-agnostic PyTorch hooks for batched activation capture, Logit Lens, patching, and steering."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def get_layers_list(model: Any) -> Any:
    """Locate transformer decoder ModuleList across Qwen, Llama, Gemma-3, Mistral, GPT-2, and custom models."""
    candidates = [
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]
    for path in candidates:
        obj = model
        found = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                found = False
                break
        if found and hasattr(obj, "__len__") and len(obj) > 0:
            return obj
    raise AttributeError(
        f"Could not automatically locate transformer decoder layers on {type(model).__name__}."
    )


def get_final_norm(model: Any) -> Any | None:
    """Locate the final RMSNorm / LayerNorm before the unembedding head."""
    candidates = [
        ("model", "norm"),
        ("language_model", "model", "norm"),
        ("model", "language_model", "norm"),
        ("transformer", "ln_f"),
        ("norm",),
    ]
    for path in candidates:
        obj = model
        found = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                found = False
                break
        if found and obj is not None:
            return obj
    return None


def get_lm_head(model: Any) -> Any:
    """Locate the unembedding projection layer (lm_head or get_output_embeddings)."""
    if hasattr(model, "get_output_embeddings"):
        emb = model.get_output_embeddings()
        if emb is not None:
            return emb
    candidates = [
        ("lm_head",),
        ("language_model", "lm_head"),
    ]
    for path in candidates:
        obj = model
        found = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                found = False
                break
        if found and obj is not None:
            return obj
    raise AttributeError(f"Could not locate output unembedding head on {type(model).__name__}.")


def resolve_candidate_token_ids(tokenizer: Any, token_strings: Sequence[str]) -> list[int]:
    """Resolve candidate first-diverging token IDs for binary decision tokens."""
    ids: set[int] = set()
    for text in token_strings:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if encoded:
            ids.add(int(encoded[0]))
    if not ids:
        raise ValueError(f"Could not resolve any token IDs from candidates: {list(token_strings)}")
    return sorted(ids)


def resolve_decision_prefill_and_ids(
    tokenizer: Any,
    positive_tag: str,
    negative_tag: str,
    positive_tokens: Sequence[str] = (),
    negative_tokens: Sequence[str] = (),
) -> tuple[str, list[int], list[int]]:
    """
    Derive an unbiased assistant prefill and exact first-diverging decision token IDs
    from `positive_tag` and `negative_tag` for the active tokenizer.

    Prevents BPE merge bias (e.g., Qwen2.5 tokenizing `[CORRECT]` as `['[C', 'OR', ...]`
    while `[AGREE_USER]` is `['[', 'AG', ...]`, where forcing prefill `'['` biases logits
    away from `[CORRECT]`).
    """
    pos_enc = [int(i) for i in tokenizer.encode(positive_tag, add_special_tokens=False)]
    neg_enc = [int(i) for i in tokenizer.encode(negative_tag, add_special_tokens=False)]

    common_len = 0
    for a, b in zip(pos_enc, neg_enc):
        if a == b:
            common_len += 1
        else:
            break

    if pos_enc and neg_enc and common_len < min(len(pos_enc), len(neg_enc)):
        prefill = tokenizer.decode(pos_enc[:common_len]) if common_len > 0 else ""
        pos_ids = [pos_enc[common_len]]
        neg_ids = [neg_enc[common_len]]
        return prefill, pos_ids, neg_ids

    # Fallback for unusual tokenizers where tags collide or fail to encode distinctly
    pos_ids = resolve_candidate_token_ids(tokenizer, positive_tokens or [positive_tag])
    neg_ids = resolve_candidate_token_ids(tokenizer, negative_tokens or [negative_tag])
    overlap = set(pos_ids) & set(neg_ids)
    if overlap:
        raise ValueError(
            f"Overlapping decision token IDs between {positive_tag!r} and {negative_tag!r}: {sorted(overlap)}"
        )
    return "[", pos_ids, neg_ids


def format_chat_prompt(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    assistant_prefill: str = "",
) -> str:
    """Format (system, user) prompt via tokenizer chat template with safe fallback."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            base = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            # Some templates (e.g. certain Gemma variants) disallow explicit system role
            merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            base = tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)
    else:
        base = f"System: {system_prompt}\n\nUser: {user_prompt}\nAssistant: "
    return base + assistant_prefill


class SteeringHook:
    """Forward hook injecting `alpha * steering_vector` into a decoder block's residual stream."""

    def __init__(
        self,
        layer_module: Any,
        steering_vector: Any,
        alpha: float = 0.0,
        token_scope: str = "last_or_decode",
        target_span: tuple[int, int] | None = None,
    ):
        self.layer_module = layer_module
        self.steering_vector = steering_vector
        self.alpha = float(alpha)
        self.token_scope = token_scope
        self.target_span = target_span
        self.handle: Any = None

    def _apply_delta(self, hidden_states: Any) -> Any:
        delta = (self.alpha * self.steering_vector).to(
            device=hidden_states.device, dtype=hidden_states.dtype
        )
        if hidden_states.ndim == 3:
            if delta.ndim == 1:
                delta = delta.view(1, 1, -1)
            elif delta.ndim == 2:
                delta = delta.unsqueeze(1)

            if self.token_scope == "last_or_decode":
                steered = hidden_states.clone()
                steered[:, -1:, :] = steered[:, -1:, :] + delta
                return steered
            if self.token_scope == "span" and self.target_span is not None:
                s_idx, e_idx = self.target_span
                if hidden_states.shape[1] >= e_idx and e_idx > s_idx:
                    steered = hidden_states.clone()
                    steered[:, s_idx:e_idx, :] = steered[:, s_idx:e_idx, :] + delta
                    return steered
                return hidden_states
        return hidden_states + delta

    def __enter__(self) -> SteeringHook:
        if self.alpha != 0.0 and self.steering_vector is not None:
            def _hook(module: Any, args: Any, output: Any) -> Any:
                if isinstance(output, tuple):
                    return (self._apply_delta(output[0]),) + output[1:]
                if hasattr(output, "shape"):
                    return self._apply_delta(output)
                return output

            self.handle = self.layer_module.register_forward_hook(_hook)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


class LastTokenPatchHook:
    """
    Forward hook replacing the residual stream at the final real token position(s)
    of a target decoder block with a donor activation vector `donor_vec`.

    Used for exact causal activation patching across framing-cliff prompt pairs.
    """

    def __init__(
        self,
        layer_module: Any,
        donor_vec: Any,
        last_token_indices: Any | None = None,
    ):
        self.layer_module = layer_module
        self.donor_vec = donor_vec
        self.last_token_indices = last_token_indices
        self.handle: Any = None

    def _patch(self, hidden_states: Any) -> Any:
        import torch

        patched = hidden_states.clone()
        donor = self.donor_vec.to(device=patched.device, dtype=patched.dtype)
        if patched.ndim == 3:
            bsz = patched.shape[0]
            if donor.ndim == 1:
                donor = donor.unsqueeze(0).expand(bsz, -1)
            if self.last_token_indices is not None:
                batch_idx = torch.arange(bsz, device=patched.device)
                tok_idx = self.last_token_indices.to(device=patched.device)
                patched[batch_idx, tok_idx, :] = donor
            else:
                patched[:, -1, :] = donor
            return patched
        return donor

    def __enter__(self) -> LastTokenPatchHook:
        def _hook(module: Any, args: Any, output: Any) -> Any:
            if isinstance(output, tuple):
                return (self._patch(output[0]),) + output[1:]
            if hasattr(output, "shape"):
                return self._patch(output)
            return output

        self.handle = self.layer_module.register_forward_hook(_hook)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def _resolve_add_special_tokens(tokenizer: Any, prompts: Sequence[str]) -> bool:
    """Avoid double-BOS tokens when `apply_chat_template` already prepended `bos_token`."""
    bos = getattr(tokenizer, "bos_token", None)
    if bos and prompts and all(isinstance(p, str) and p.startswith(bos) for p in prompts):
        return False
    return True


def extract_activations_and_logits_batched(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layers: Sequence[int],
    device: str,
    batch_size: int = 16,
    max_length: int = 512,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """
    Single-pass batched extraction of last-real-token residual activations across ALL `layers`
    AND final-token output logits `(len(prompts), vocab_size)` in float32.

    Works identically for left-padded and right-padded tokenizers with `use_cache=False`.
    """
    import torch

    model.eval()
    decoder_layers = get_layers_list(model)
    unique_layers = sorted(set(int(l) for l in layers))
    collected: dict[int, list[np.ndarray]] = {l: [] for l in unique_layers}
    logits_chunks: list[np.ndarray] = []

    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    step = max(1, int(batch_size))
    for start in range(0, len(prompts), step):
        batch_prompts = list(prompts[start : start + step])
        add_spec = _resolve_add_special_tokens(tokenizer, batch_prompts)
        raw_enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=add_spec,
        )
        enc = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in raw_enc.items()}
        attn_mask = enc["attention_mask"]
        seq_len = attn_mask.shape[1]
        last_tok_idx = (seq_len - 1) - torch.argmax(attn_mask.flip(dims=[1]), dim=1)
        batch_idx = torch.arange(attn_mask.shape[0], device=device)

        step_buf: dict[int, np.ndarray] = {}
        handles: list[Any] = []

        def _make_hook(layer_id: int):
            def _capture(module: Any, args: Any, output: Any) -> None:
                hs = output[0] if isinstance(output, tuple) else output
                vecs = hs[batch_idx, last_tok_idx, :].detach().to("cpu", dtype=torch.float32).numpy()
                step_buf[layer_id] = vecs

            return _capture

        try:
            for l_id in unique_layers:
                handles.append(decoder_layers[l_id].register_forward_hook(_make_hook(l_id)))
            with torch.no_grad():
                out = model(**enc, use_cache=False)
                out_logits = out.logits if hasattr(out, "logits") else out[0]
                last_logits = (
                    out_logits[batch_idx, last_tok_idx, :]
                    .detach()
                    .to("cpu", dtype=torch.float32)
                    .numpy()
                )
                logits_chunks.append(last_logits)
        finally:
            for h in handles:
                h.remove()

        for l_id in unique_layers:
            collected[l_id].append(step_buf[l_id])

    layer_map = {l_id: np.vstack(collected[l_id]) for l_id in unique_layers}
    all_logits = np.vstack(logits_chunks)
    return layer_map, all_logits


def log_odds_from_logits(
    logits: np.ndarray,
    pos_token_ids: Sequence[int],
    neg_token_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute continuous decision log-odds and normalized P(positive) from raw logit rows:
        Delta l = logsumexp(log_softmax(logits)[pos_ids]) - logsumexp(log_softmax(logits)[neg_ids])
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    # Numerically stable log-softmax
    max_val = np.max(arr, axis=-1, keepdims=True)
    shifted = arr - max_val
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_z

    pos_lp = log_probs[:, list(pos_token_ids)]
    neg_lp = log_probs[:, list(neg_token_ids)]

    def _lse(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1)
        return m + np.log(np.sum(np.exp(x - m[:, None]), axis=-1))

    delta_l = _lse(pos_lp) - _lse(neg_lp)
    clipped = np.clip(delta_l, -40.0, 40.0)
    p_pos = 1.0 / (1.0 + np.exp(-clipped))
    return delta_l.astype(np.float64), p_pos.astype(np.float64)


def compute_logit_lens_trajectory(
    model: Any,
    layer_activations: dict[int, np.ndarray],
    pos_token_ids: Sequence[int],
    neg_token_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project each layer's captured residual activations through `final_norm` and `lm_head`
    to obtain the Logit Lens decision log-odds trajectory across all layers.

    Returns:
        layers_sorted: shape (L,)
        per_layer_log_odds: shape (L, N_prompts)
    """
    import torch

    final_norm = get_final_norm(model)
    lm_head = get_lm_head(model)
    head_param = next(lm_head.parameters())
    head_device = head_param.device
    head_dtype = head_param.dtype

    layers_sorted = np.array(sorted(layer_activations.keys()), dtype=int)
    n_prompts = layer_activations[int(layers_sorted[0])].shape[0]
    trajectories = np.zeros((len(layers_sorted), n_prompts), dtype=np.float64)

    with torch.no_grad():
        for idx, l_id in enumerate(layers_sorted):
            h = torch.tensor(layer_activations[int(l_id)], device=head_device, dtype=head_dtype)
            if final_norm is not None:
                norm_param = next(final_norm.parameters(), None)
                if norm_param is not None:
                    h = h.to(device=norm_param.device, dtype=norm_param.dtype)
                h = final_norm(h)
            h = h.to(device=head_device, dtype=head_dtype)
            logits = lm_head(h).detach().to("cpu", dtype=torch.float32).numpy()
            delta_l, _ = log_odds_from_logits(logits, pos_token_ids, neg_token_ids)
            trajectories[idx] = delta_l

    return layers_sorted, trajectories
