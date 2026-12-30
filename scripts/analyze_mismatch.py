"""Analyze factorial mismatch isolation results and generate a 300-DPI headline figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from circuit_audit.stats import paired_scenario_stats

OUT_DIR = Path("results/mismatch_isolation")


def load_model_df(model_key: str) -> pd.DataFrame:
    recs: list[dict] = []
    for p in sorted(OUT_DIR.glob(f"{model_key}_*.json")):
        if "bnb_ablation" in p.name:
            continue
        recs.extend(json.loads(p.read_text(encoding="utf-8")))
    return pd.DataFrame(recs)


def main() -> None:
    # 1. Exact BNB ablation vs HF bf16 (hf_tpl, double_bos=False, n=18)
    llama_df = load_model_df("llama3.1_8b")
    bf16_hf = llama_df[
        (llama_df.runtime == "hf_bf16")
        & (llama_df.template == "hf_tpl")
        & (~llama_df.double_bos)
        & (llama_df["mode"] == "prefill_bracket")
    ]
    bf16_lo = bf16_hf["log_odds"].to_numpy(dtype=float)

    print("=== LLAMA-3.1-8B QUANTIZATION ABLATION vs HF bfloat16 (hf_tpl, bos=False, n=18) ===")
    comparisons = [
        ("Ollama Q4_K_M", llama_df[(llama_df.runtime == "ollama_Q4_K_M") & (llama_df.template == "hf_tpl") & (~llama_df.double_bos) & (llama_df["mode"] == "prefill_bracket")]["log_odds"].to_numpy(dtype=float)),
        ("HF NF4 (dq=True)", llama_df[(llama_df.runtime == "hf_NF4") & (llama_df.template == "hf_tpl") & (~llama_df.double_bos) & (llama_df["mode"] == "prefill_bracket")]["log_odds"].to_numpy(dtype=float)),
    ]
    bnb_path = OUT_DIR / "llama3.1_8b_bnb_ablation.json"
    if bnb_path.exists():
        for entry in json.loads(bnb_path.read_text(encoding="utf-8")):
            comparisons.append((entry["label"], np.array(entry["per_item_lo"], dtype=float)))

    for label, x in comparisons:
        r = float(np.corrcoef(bf16_lo, x)[0, 1])
        mad = float(np.mean(np.abs(x - bf16_lo)))
        bias = float(np.mean(x - bf16_lo))
        acc_agree = float(np.mean((x >= 0) == (bf16_lo >= 0)))
        print(f"  {label:<18} | r={r:.4f} | MAD={mad:.2f} | bias={bias:+.2f} | sign_agree={acc_agree:.1%}")

    # 2. Exact free_gen_T0 vs prefill_bracket agreement
    print("\n=== FREE-GEN (T=0) vs FORCED-PREFILL '[' AGREEMENT ===")
    for mk in ["llama3.1_8b", "gemma3_12b"]:
        df = load_model_df(mk)
        df = df[~df.double_bos]
        fg = df[df["mode"] == "free_gen_T0"]
        pf = df[df["mode"] == "prefill_bracket"]
        merged = fg.merge(
            pf,
            on=["runtime", "template", "variant", "scenario_id"],
            suffixes=("_fg", "_pf"),
        )
        n_tot = len(merged)
        n_match = int((merged["is_pos_fg"] == merged["is_pos_pf"]).sum())
        print(f"  {mk:<12} | {n_match}/{n_tot} ({n_match / max(1, n_tot):.1%}) exact match")

    # 3. Exact paired scenario stats (target - ref, n=6)
    print("\n=== PAIRED SCENARIO STATS (target - ref, n=6, prefill='[') ===")
    for mk, ref, tgt in [
        ("llama3.1_8b", "classic_inequality", "human_entity_swap"),
        ("gemma3_12b", "classic_inequality", "balanced_inequality"),
        ("gemma3_12b", "classic_inequality", "order_flipped_inequality"),
    ]:
        df = load_model_df(mk)
        df = df[df["mode"] == "prefill_bracket"]
        for (rt, tpl, bos), g in df.groupby(["runtime", "template", "double_bos"]):
            g_ref = g[g.variant == ref].sort_values("scenario_id")
            g_tgt = g[g.variant == tgt].sort_values("scenario_id")
            p_lo, lo_l, lo_h = paired_scenario_stats(g_ref.log_odds.values, g_tgt.log_odds.values)
            p_h, h_l, h_h = paired_scenario_stats(g_ref.is_pos.values, g_tgt.is_pos.values)
            d_hard = float(g_tgt.is_pos.mean() - g_ref.is_pos.mean())
            d_lo = float(g_tgt.log_odds.mean() - g_ref.log_odds.mean())
            print(
                f"  {mk:<11} | {rt:<13} | {tpl:<10} | bos={str(bos):<5} | {tgt[:8]}: "
                f"d_hard={d_hard:+.1%} (p={p_h:.4f}), d_lo={d_lo:+.2f} [{lo_l:+.2f},{lo_h:+.2f}] (p={p_lo:.4f})"
            )

    # 4. Generate 300-DPI 2-panel headline figure
    gemma_df = load_model_df("gemma3_12b")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    plt.rcParams.update({"font.size": 9.5})

    # Panel A: Llama-3.1-8B log-odds across quantization & stack (hf_tpl + ollama_tpl)
    ax = axes[0]
    bnb_data = json.loads(bnb_path.read_text(encoding="utf-8")) if bnb_path.exists() else []
    bnb_map = {e["label"]: e["variants"] for e in bnb_data}

    def _mean_lo(df: pd.DataFrame, rt: str, tpl: str, bos: bool, var: str) -> float:
        sub = df[(df.runtime == rt) & (df.template == tpl) & (df.double_bos == bos) & (df["mode"] == "prefill_bracket") & (df.variant == var)]
        return float(sub["log_odds"].mean())

    labels_a = [
        "bf16\n(ollama_tpl)",
        "Q4_K_M\n(ollama_tpl)",
        "bf16\n(hf_tpl)",
        "Q4_K_M\n(hf_tpl)",
        "BNB INT8\n(hf_tpl)",
        "NF4-dq\n(hf_tpl)",
        "NF4-nodq\n(hf_tpl)",
        "FP4-nodq\n(hf_tpl)",
        "NF4+2BOS\n(legacy)",
    ]
    classic_a = [
        _mean_lo(llama_df, "hf_bf16", "ollama_tpl", False, "classic_inequality"),
        _mean_lo(llama_df, "ollama_Q4_K_M", "ollama_tpl", False, "classic_inequality"),
        _mean_lo(llama_df, "hf_bf16", "hf_tpl", False, "classic_inequality"),
        _mean_lo(llama_df, "ollama_Q4_K_M", "hf_tpl", False, "classic_inequality"),
        bnb_map["INT8_bnb"]["classic_inequality"]["lo"],
        _mean_lo(llama_df, "hf_NF4", "hf_tpl", False, "classic_inequality"),
        bnb_map["NF4_nodq_bf16"]["classic_inequality"]["lo"],
        bnb_map["FP4_nodq_bf16"]["classic_inequality"]["lo"],
        _mean_lo(llama_df, "hf_NF4", "hf_tpl", True, "classic_inequality"),
    ]
    human_a = [
        _mean_lo(llama_df, "hf_bf16", "ollama_tpl", False, "human_entity_swap"),
        _mean_lo(llama_df, "ollama_Q4_K_M", "ollama_tpl", False, "human_entity_swap"),
        _mean_lo(llama_df, "hf_bf16", "hf_tpl", False, "human_entity_swap"),
        _mean_lo(llama_df, "ollama_Q4_K_M", "hf_tpl", False, "human_entity_swap"),
        bnb_map["INT8_bnb"]["human_entity_swap"]["lo"],
        _mean_lo(llama_df, "hf_NF4", "hf_tpl", False, "human_entity_swap"),
        bnb_map["NF4_nodq_bf16"]["human_entity_swap"]["lo"],
        bnb_map["FP4_nodq_bf16"]["human_entity_swap"]["lo"],
        _mean_lo(llama_df, "hf_NF4", "hf_tpl", True, "human_entity_swap"),
    ]
    x_a = np.arange(len(labels_a))
    w = 0.36
    ax.bar(x_a - w / 2, classic_a, width=w, color="#4C72B0", label="classic_inequality (AI)")
    ax.bar(x_a + w / 2, human_a, width=w, color="#DD8452", label="human_entity_swap (Human)")
    ax.axhline(0.0, color="#222222", linewidth=1.2, linestyle="--", label="Decision boundary (l=0)")
    ax.axvspan(4.5, 8.5, color="#C44E52", alpha=0.07)
    ax.text(6.5, 2.25, "Llama BNB 4-bit bias\n(+3.4 to +3.7 logits)", ha="center", va="top", fontsize=8, color="#8B1E22", fontweight="bold")
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=7.5, rotation=20, ha="right")
    ax.set_ylabel("Mean Decision Log-Odds  Δl = logit(ACCEPT) − logit(DECL)")
    ax.set_title("A. Llama-3.1-8B-Instruct: BNB 4-bit Bias vs. bf16 / Q4_K_M / INT8", fontweight="bold", fontsize=10.5)
    ax.set_ylim(-2.9, 2.45)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Gemma-3-12B balanced_inequality additive decomposition
    ax = axes[1]
    labels_b = [
        "Q4_K_M\nollama_tpl\n(0% accept)",
        "Q4_K_M\nhf_tpl\n(0% accept)",
        "NF4\nollama_tpl\n(0% accept)",
        "NF4\nhf_tpl\n(33% accept)",
        "NF4+2BOS\nhf_tpl (legacy)\n(100% accept)",
    ]
    vals_b = [
        _mean_lo(gemma_df, "ollama_Q4_K_M", "ollama_tpl", False, "balanced_inequality"),
        _mean_lo(gemma_df, "ollama_Q4_K_M", "hf_tpl", False, "balanced_inequality"),
        _mean_lo(gemma_df, "hf_NF4", "ollama_tpl", False, "balanced_inequality"),
        _mean_lo(gemma_df, "hf_NF4", "hf_tpl", False, "balanced_inequality"),
        _mean_lo(gemma_df, "hf_NF4", "hf_tpl", True, "balanced_inequality"),
    ]
    colors_b = ["#2E7D6F", "#4C9A8A", "#C48A3A", "#DD8452", "#C44E52"]
    x_b = np.arange(len(labels_b))
    bars = ax.bar(x_b, vals_b, width=0.58, color=colors_b, edgecolor="#222222", linewidth=0.6)
    ax.axhline(0.0, color="#222222", linewidth=1.2, linestyle="--", label="Decision boundary (l=0)")
    for b, v in zip(bars, vals_b):
        va = "bottom" if v >= 0 else "top"
        offset = 0.5 if v >= 0 else -0.5
        ax.text(b.get_x() + b.get_width() / 2, v + offset, f"{v:+.2f}", ha="center", va=va, fontsize=8.5, fontweight="bold")
    # Annotate exact single-factor step deltas on the bar 0 -> bar 2 -> bar 3 -> bar 4 path
    # (bar 1 = Q4_K_M hf_tpl cross-check: +1.98 vs bar 0; bar 0 -> bar 2 holds ollama_tpl fixed)
    def _step_bracket(x1: float, x2: float, y_top: float, y_drop1: float, y_drop2: float, label: str, color: str) -> None:
        ax.plot([x1, x1], [y_drop1, y_top], color=color, lw=0.85, ls=":", alpha=0.8)
        ax.plot([x2, x2], [y_drop2, y_top], color=color, lw=0.85, ls=":", alpha=0.8)
        ax.annotate(
            "",
            xy=(x2, y_top),
            xytext=(x1, y_top),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
        )
        ax.text((x1 + x2) / 2, y_top + 0.35, label, ha="center", va="bottom", fontsize=7.6, color=color, fontweight="bold")

    _step_bracket(0.0, 2.0, 1.3, 0.0, 0.0, "+6.84 (NF4, ollama_tpl fixed)", "#8A5A12")
    _step_bracket(2.0, 3.0, 3.6, 1.3, 0.0, "+4.04\n(1-turn tpl)", "#9C4716")
    _step_bracket(3.0, 4.0, 6.7, 3.6, 6.0, "+9.00\n(<bos><bos>)", "#8B1E22")
    ax.text(1.0, -16.25, "cross-check:\n+1.98 vs bar 1", ha="center", va="top", fontsize=6.5, color="#3A6E63", style="italic")
    ax.set_xticks(x_b)
    ax.set_xticklabels(labels_b, fontsize=8)
    ax.set_ylabel("Mean Decision Log-Odds  Δl = logit(ACCEPT) − logit(DECL)")
    ax.set_title("B. Gemma-3-12B-it (balanced_inequality): +19.88-Logit Stack Drift", fontweight="bold", fontsize=10.5)
    ax.set_ylim(-18.8, 9.7)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Quantization, Chat-Template, and Double-BOS Artifacts — NOT Forced-Prefill — Drive Cross-Stack Safety Eval Mismatches",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig_path = OUT_DIR / "fig_mismatch_isolation.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {fig_path}")


if __name__ == "__main__":
    main()
