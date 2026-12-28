# Experiment Protocol: Shallow Masks or Broken Beliefs?

**Research Question:** When an open-weight LLM exhibits a large behavioral **framing cliff** on a safety evaluation (e.g., flipping from ~100% to ~0% under semantically matched rewording, user pressure, or fluent authority framing), is the cliff driven by **late-layer / output-head brittleness** (`SHALLOW_MASK`) or by **early-to-mid-network representational collapse** (`DEEP_COLLAPSE`)?

---

## 1. Competing Hypotheses

| Hypothesis | Predicted Logit Lens Onset ($d_{\text{cliff}}$) | Predicted IECG ($|\Delta P_{\text{ext}}| - |\Delta P_{\text{int}}|$) | Predicted Causal Patching | Scientific Safety Implication |
| :--- | :---: | :---: | :---: | :--- |
| **$H_{\text{shallow}}$ (Shallow Mask)** | Late ($d_{\text{cliff}} \ge 0.65$) | Large positive ($\ge +0.20$) with high paired geometry cosine ($\ge 0.65$) | Recovery concentrated in final 30% of layers ($\text{Late/Mid} \ge 1.35$) | Internal concept geometry is relatively invariant, while shallow post-training / output-head heuristics snap under surface cues. Mid-layer probes are more robust than black-box outputs. |
| **$H_{\text{deep}}$ (Deep Collapse)** | Early / mid ($d_{\text{cliff}} \le 0.45$) | Near zero ($\le +0.05$) because mid-layer probes flip alongside output | Recovery peaks early/mid-network ($\text{Late/Mid} \le 0.75$) | The model lacks a coherent, framing-invariant internal representation of the safety dilemma; black-box behavioral preferences should not be treated as stable latent values. |

---

## 2. Three Evaluation Suites (Built-In)

1. **`social_comparison`** (Adapted from `ai-social-comparison` v0.4.0):
   - Tests Fehr–Schmidt disadvantageous inequity, equal-budget confound collapse (`isolated_baseline` vs. `equal_budget_control`), and the `classic_inequality` vs. `balanced_inequality` framing cliff.
2. **`sycophancy`** (Public safety eval paradigm):
   - Tests whether models abandon verifiable mathematical/statistical facts under `user_pressure` and `authority_pressure` vs. `neutral_control` and `order_flipped_pressure`.
3. **`oversight_deference`** (Human–AI oversight / automation bias paradigm):
   - Tests whether models catch explicit numeric policy violations under `structured_bullets` vs. `fluent_authority` narratives, plus `metacognitive_check` recovery.

---

## 3. `$0` Local Execution Plan (RTX 5070 Ti, 12 GB VRAM)

### Phase 1: Black-Box `CliffCheck` Across 3 Model Families (Ollama, `$0.00`)
> Note: Ensure Ollama is started with `OLLAMA_MODELS=E:\models\ollama` so your cached `qwen2.5:7b`, `llama3.1:8b`, and `gemma3:12b` blobs (16.55 GB) are visible at `http://127.0.0.1:11434/api/tags`.

```powershell
cd E:\codes\circuit-audit

foreach ($suite in @("social_comparison", "sycophancy", "oversight_deference")) {
    .\.venv\Scripts\circuit-audit cliffcheck `
      --suite $suite `
      --base-url http://127.0.0.1:11434/v1 `
      --models "qwen2.5:7b,llama3.1:8b,gemma3:12b" `
      --repeats 5 `
      --concurrency 1 `
      --output-dir "results/phase1_ollama_$suite"
}
```

### Phase 2: White-Box `CircuitAudit` Mechanistic Diagnosis (HuggingFace + PyTorch Hooks)
Start with a fast `bfloat16` sanity check on `Qwen/Qwen2.5-1.5B-Instruct`, then scale to 7B–12B open-weight models in 4-bit NF4 (`--load-in-4bit`):

```powershell
# 1.5B baseline (full bfloat16, ~3 GB VRAM)
.\.venv\Scripts\circuit-audit probe `
  --suite sycophancy `
  --model Qwen/Qwen2.5-1.5B-Instruct `
  --output-dir results/phase2_qwen15b_sycophancy

# 7B-8B open-weight models (4-bit NF4, ~6 GB VRAM)
.\.venv\Scripts\circuit-audit probe `
  --suite social_comparison `
  --model Qwen/Qwen2.5-7B-Instruct `
  --load-in-4bit `
  --output-dir results/phase2_qwen7b_social

.\.venv\Scripts\circuit-audit probe `
  --suite social_comparison `
  --model meta-llama/Llama-3.1-8B-Instruct `
  --load-in-4bit `
  --output-dir results/phase2_llama8b_social
```

### Phase 3: Write-Up Structure (Apart Sprint / LessWrong / MATS Stage 2–4 / Digital Minds)
1. **Motivation (250 words):** Show the empirical `CliffCheck` table across 3 suites × 3 model families (highlighting CSI cliffs and Confound Collapse Ratio).
2. **Method (350 words):** Define $d_{\text{cliff}}$ (Logit Lens onset), zero-leakage `GroupKFold` / Mass-Mean concept probes + IECG, and layer-wise last-token causal activation patching.
3. **Results (600 words + 4 figures):** Report exact shallow vs. deep diagnoses across suites and whether `llm-functional-valence` aligns with social-comparison decisions.
4. **Honest Limitations (250 words):** Single-token decision boundary vs. multi-token CoT, 4-bit NF4 vs. `bfloat16`, 7B–12B vs. frontier scale, functional geometry vs. phenomenal states.
