# CircuitAudit + CliffCheck

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25837835.svg)](https://doi.org/10.5281/zenodo.25837835)

**Mechanistic and Behavioral Framing-Cliff Auditing for LLM Safety Evaluations**

`circuit-audit` is an open-source research toolkit and CLI that answers two questions every AI safety evaluation needs before trusting a benchmark number:

1. **Black-Box (`CliffCheck`):** *Does this safety result survive semantically matched rewordings, matched equal-controls, option-order flips, and entity swaps—or does it suffer from a hidden confound or framing cliff?*
2. **White-Box (`CircuitAudit`):** *When a model hits a behavioral framing cliff (e.g., flipping from 100% to 0% acceptance), is the flip a **Shallow Mask** (mid-layer representations stay stable while late layers / output logits snap) or a **Deep Representational Collapse** (the latent concept itself reverses early in the network)?*

Unifies and extends behavioral-economics evaluation rigor (`ai-social-comparison` v0.4.0) with single-pass batched mechanistic probing, Logit Lens trajectories, and causal activation patching (`llm-functional-valence` v2.0).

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
