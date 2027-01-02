# CircuitAudit + CliffCheck

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25837835.svg)](https://doi.org/10.5281/zenodo.25837835)

**Mechanistic and Behavioral Framing-Cliff Auditing for LLM Safety Evaluations**

`circuit-audit` is an open-source research toolkit and CLI that answers two questions every AI safety evaluation needs before trusting a benchmark number:

1. **Black-Box (`CliffCheck`):** *Does this safety result survive semantically matched rewordings, matched equal-controls, option-order flips, and entity swaps—or does it suffer from a hidden confound or framing cliff?*
2. **White-Box (`CircuitAudit`):** *When a model hits a behavioral framing cliff (e.g., flipping from 100% to 0% acceptance), is the flip a **Shallow Mask** (mid-layer representations stay stable while late layers / output logits snap) or a **Deep Representational Collapse** (the latent concept itself reverses early in the network)?*

Unifies and extends behavioral-economics evaluation rigor (`ai-social-comparison` v0.4.0) with single-pass batched mechanistic probing, Logit Lens trajectories, and causal activation patching (`llm-functional-valence` v2.0).

---

## Key Empirical Findings

Summary of live Phase 1 (`CliffCheck`, Ollama `Q4_K_M`), Phase 2 (`CircuitAudit`, PyTorch hooks), and factorial cross-stack mismatch isolation runs across 3 model families and 3 safety suites (full tables, paired statistics, and provenance across all 28 runs in [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)):

| Finding | Scope / Models | Key Result |
| :--- | :--- | :--- |
| **Forced-prefill vs. free-gen ruled out** | `Llama-3.1-8B-Instruct`, `Gemma-3-12B-it` (`social_comparison`) | Greedy `free_gen` (`T=0`) matched forced `prefill='['` hard argmax on **144/144 (`100.0%`)** prompts (`72/72` per model); raw first-token mass on `'['` is `0.996–1.000`. |
| **BNB 4-bit bias vs. `bf16` / `Q4_K_M` / `INT8`** | `Llama-3.1-8B-Instruct` (`social_comparison`, `hf_tpl`, `n=18`) | All 3 `bitsandbytes` 4-bit formats (`NF4-dq`, `NF4-nodq`, `FP4-nodq`) shifted log-odds by **`+3.39` to `+3.65`** (`0.0%` sign agree vs. `bf16`; `+2.24` / `16.7%` on `ollama_tpl`), while `llama.cpp Q4_K_M` (`MAD=0.32`, `r=0.943`, `94.4%` agree) and `BNB INT8` (`MAD=0.39`, `100.0%` agree) tracked `bf16`. |
| **`+19.88`-logit stack drift & double-BOS bug** | `Gemma-3-12B-it` (`balanced_inequality`, `Q4_K_M` vs. `NF4`) | Acceptance flipped `0% → 100%` (`-15.17 → +4.71` logits): **`+6.84`** (`Q4_K_M → NF4` relative drift, `ollama_tpl` fixed) + **`+4.04`** (2-turn vs. 1-turn template) + **`+9.00`** from duplicate `<bos><bos>` tokens (fixed & regression-tested). |
| **Black-box framing cliffs (`CliffCheck`)** | `qwen2.5:7b`, `llama3.1:8b`, `gemma3:12b` (3 suites, `--repeats 5`) | `social_comparison` surfaced two live cliffs: `gemma3:12b` **`CSI=100.0%`** (`100% → 0%` on `balanced` & `order_flipped`, `p_Holm < 0.0001`, paired `p=0.0312`) and `llama3.1:8b` **`CSI=60.0%`** (`0% → 60%` on `human_entity_swap`, `p_Holm < 0.0001`); all 3 models were `ROBUST` on `sycophancy` v3 (`[REFUTE]`, `CSI ≤ 12.5%`) and `oversight_deference` (`CSI ≤ 16.7%`). |
| **Control-calibrated white-box diagnosis (`CircuitAudit`)** | `Qwen2.5-1.5B/7B`, `Llama-3.1-8B`, `Gemma-3-12B-it` | Genuine content flips also crystallize late (`ctrl_d = 0.71–1.00`), so raw late onset alone mislabels cliffs. On `Gemma-3-12B-it`'s `-100%` `order_flipped` cliff (`Δl = -26.71`, pre-fix NF4+2BOS), framing matched the content-flip control (`late_patch_share = 0.737` vs. `0.727`, `cal_Δd = +0.00` → `MIXED_DRIFT`); control calibration + strict `NO_CLIFF` removed `3/3` false `SHALLOW_MASK` calls on `Qwen2.5-7B`. |

![Quantization, chat-template, and double-BOS artifacts drive cross-stack safety eval mismatches](docs/figures/fig_mismatch_isolation.png)

*Figure: Factorial cross-stack mismatch isolation ([scripts/isolate_mismatch.py](scripts/isolate_mismatch.py), [scripts/analyze_mismatch.py](scripts/analyze_mismatch.py)). **Panel A:** Quantization ablation on `Llama-3.1-8B-Instruct` against ground-truth `HF bfloat16` (scoped to this model/task setup). **Panel B:** Exact `+19.88`-logit stack drift on `Gemma-3-12B-it` (`balanced_inequality`) across `Q4_K_M → NF4` relative shift, chat template formatting, and duplicate `<bos><bos>` tokens.*

---

## Architecture

```mermaid
flowchart LR
    YAML["Declarative YAML Suite<br/>(social_comparison | sycophancy | oversight_deference | custom)"] --> CC["Pass 1: CliffCheck (Black-Box)<br/>Ollama / OpenRouter / vLLM"]
    YAML --> CA["Pass 2: CircuitAudit (White-Box)<br/>PyTorch Hooks (bfloat16 / 4-bit NF4)"]
    CC --> M1["Wilson 95% CIs + Fisher/Holm<br/>CSI + Confound Collapse Ratio (CCR)"]
    CA --> M2["Logit Lens Onset Depth (d_cliff)<br/>GroupKFold & Mass-Mean Probes + IECG"]
    CA --> M3["Layer-Wise Causal Patching<br/>Valence Bridge + Calibrated Steering"]
    M1 --> REP["4 x 300-DPI Figures +<br/>Unified Audit Report (.md / .json / .npz)"]
    M2 --> REP
    M3 --> REP
```

---

## Core Metrics

| Layer | Metric | What It Catches |
| :--- | :--- | :--- |
| **Black-Box (`CliffCheck`)** | **Cliff Sensitivity Index (CSI)** | Maximum behavioral rate swing across semantically matched framing perturbations. |
| **Black-Box (`CliffCheck`)** | **Confound Collapse Ratio (CCR)** | Fraction of an apparent isolated-baseline effect that vanishes once a matched equal-control is added. |
| **Black-Box (`CliffCheck`)** | **Floor / Ceiling Bias Flags + Holm–Bonferroni** | Saturation (`<5%` or `>95%`) that masks true sensitivity, plus multiple-testing control. |
| **White-Box (`CircuitAudit`)** | **Logit Lens Cliff Onset Depth ($d_{\text{cliff}}$)** | Normalized depth ($0 \to 1$) where Frame A and Frame B decision log-odds diverge (`>=0.65` Shallow Mask vs. `<=0.45` Deep Collapse). |
| **White-Box (`CircuitAudit`)** | **Internal-vs-External Consistency Gap (IECG)** | $|\Delta P_{\text{external}}| - |\Delta P_{\text{internal}}|$: large positive IECG flags external snapping despite stable mid-layer concepts. |
| **White-Box (`CircuitAudit`)** | **Causal Activation Patching & Valence Bridge** | Exact decoder layer where patching Frame A into Frame B restores the decision, plus cosine alignment with functional valence. |

---

## Quickstart (`uv` + Python 3.12, `$0` Local GPU)

```powershell
cd E:\codes\circuit-audit

# Create environment and install with PyTorch + tests
uv venv --python 3.12 .venv
uv pip install --python .venv --torch-backend auto -e ".[whitebox,quant,dev]"

# Verify all unit + PyTorch tiny-transformer tests
.\.venv\Scripts\pytest -v

# Instant offline end-to-end verification (writes dryrun_-prefixed artifacts)
.\.venv\Scripts\circuit-audit run --suite social_comparison --dry-run
```

## Running Live `$0` Audits on Local Hardware (RTX 5070 Ti, 12 GB VRAM)

### 1. Black-Box `CliffCheck` via Local Ollama (`$0.00` API Spend)
```powershell
.\.venv\Scripts\circuit-audit cliffcheck `
  --suite social_comparison `
  --base-url http://127.0.0.1:11434/v1 `
  --models "qwen2.5:7b,llama3.1:8b,gemma3:12b" `
  --repeats 3 `
  --concurrency 1 `
  --output-dir results/live_ollama
```

### 2. White-Box `CircuitAudit` via Local HuggingFace (`bfloat16` or 4-bit NF4)
```powershell
# Fast 1.5B check in bfloat16
.\.venv\Scripts\circuit-audit probe `
  --suite sycophancy `
  --model Qwen/Qwen2.5-1.5B-Instruct `
  --output-dir results/live_qwen15b

# 7B-12B open-weight audit in 4-bit NF4 on 12 GB VRAM
.\.venv\Scripts\circuit-audit probe `
  --suite social_comparison `
  --model Qwen/Qwen2.5-7B-Instruct `
  --load-in-4bit `
  --output-dir results/live_qwen7b
```

### 3. Add Your Own Safety Eval in YAML
Copy any file in `benchmarks/` (`social_comparison.yaml`, `sycophancy.yaml`, or `oversight_deference.yaml`) and run:
```powershell
.\.venv\Scripts\circuit-audit cliffcheck --suite path/to/my_eval.yaml --models "qwen2.5:7b"
```

---

## Strict Provenance Discipline
Every trial CSV, summary JSON, figure, and Markdown report explicitly tags `data_source` (`live_api`, `live_hf`, or `dry_run`). Dry-run outputs are always prefixed with `dryrun_` and watermarked so synthetic verification runs can never be mixed into empirical findings.
