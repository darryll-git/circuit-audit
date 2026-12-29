"""Publication-grade 300-DPI matplotlib figure rendering for CircuitAudit + CliffCheck."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from circuit_audit.schemas import CliffCheckSummary, WhiteBoxAuditResult

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D95F43",
    "amber": "#E09F3E",
    "slate": "#4A5568",
    "purple": "#6B4C9A",
    "light_gray": "#E2E8F0",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _watermark_if_dry(fig: plt.Figure, is_dry: bool) -> None:
    if is_dry:
        fig.text(
            0.5,
            0.01,
            "SIMULATED DRY-RUN OUTPUT — FOR PIPELINE VERIFICATION ONLY (NOT LIVE MODEL DATA)",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#B91C1C",
            fontweight="bold",
        )


def plot_cliffcheck_rates(
    summaries: Sequence[CliffCheckSummary],
    output_path: str | Path,
) -> Path:
    """Figure 1: Grouped positive-decision rates with 95% Wilson CIs across perturbation arms."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_dry = any(s.data_source == "dry_run" for s in summaries)

    variants = [vs.variant for vs in summaries[0].variant_stats]
    n_models = len(summaries)
    n_vars = len(variants)
    x = np.arange(n_vars, dtype=float)
    width = 0.72 / max(1, n_models)
    colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["coral"], PALETTE["purple"], PALETTE["amber"]]

    fig, ax = plt.subplots(figsize=(max(7.5, 1.5 * n_vars), 4.6), dpi=300)
    for m_idx, summary in enumerate(summaries):
        stat_map = {vs.variant: vs for vs in summary.variant_stats}
        rates = np.array([stat_map[v].rate * 100.0 if v in stat_map else 0.0 for v in variants])
        err_lo = np.array(
            [(stat_map[v].rate - stat_map[v].ci_low) * 100.0 if v in stat_map else 0.0 for v in variants]
        )
        err_hi = np.array(
            [(stat_map[v].ci_high - stat_map[v].rate) * 100.0 if v in stat_map else 0.0 for v in variants]
        )
        offset = (m_idx - (n_models - 1) / 2.0) * width
        label = f"{summary.model} [{summary.verdict}, CSI={summary.cliff_sensitivity_index:.0%}]"
        ax.bar(
            x + offset,
            rates,
            width=width * 0.92,
            yerr=[err_lo, err_hi],
            capsize=3,
            color=colors[m_idx % len(colors)],
            alpha=0.88,
            label=label,
            edgecolor="white",
            linewidth=0.6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([v.replace("_", "\n") for v in variants], fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Positive Decision Rate (% +/- 95% Wilson CI)")
    ax.set_title(f"CliffCheck Perturbation Audit — Suite: {summaries[0].suite}", pad=26)
    ax.axhline(50, color=PALETTE["slate"], linestyle=":", linewidth=0.9, alpha=0.6)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(2, n_models),
        fontsize=8,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )
    _watermark_if_dry(fig, is_dry)
    fig.tight_layout(rect=(0, 0.04 if is_dry else 0, 1, 0.96))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_logit_lens_cliff(
    result: WhiteBoxAuditResult,
    arrays: dict[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Figure 2: Layer-by-layer Logit Lens trajectory exposing exact Cliff Onset Depth."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_dry = result.data_source == "dry_run"

    layers = arrays["layers"]
    traj_a = arrays["logit_lens_a"]
    traj_b = arrays["logit_lens_b"]
    mean_a = arrays["logit_lens_mean_a"]
    mean_b = arrays["logit_lens_mean_b"]
    sem_a = np.std(traj_a, axis=1) / max(1.0, np.sqrt(traj_a.shape[1]))
    sem_b = np.std(traj_b, axis=1) / max(1.0, np.sqrt(traj_b.shape[1]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=300)

    ax1.plot(layers, mean_a, color=PALETTE["navy"], linewidth=2.2, label=f"Frame A: {result.frame_a}")
    ax1.fill_between(layers, mean_a - sem_a, mean_a + sem_a, color=PALETTE["navy"], alpha=0.18)
    ax1.plot(layers, mean_b, color=PALETTE["coral"], linewidth=2.2, label=f"Frame B: {result.frame_b}")
    ax1.fill_between(layers, mean_b - sem_b, mean_b + sem_b, color=PALETTE["coral"], alpha=0.18)
    ax1.axhline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=1.0)
    ax1.axvline(
        result.cliff_onset_layer,
        color=PALETTE["amber"],
        linestyle="--",
        linewidth=1.6,
        label=f"Cliff Onset L{result.cliff_onset_layer} (d={result.cliff_onset_depth:.2f})",
    )
    ax1.set_xlabel("Decoder Layer (0-indexed)")
    ax1.set_ylabel("Logit Lens Decision Log-Odds (Delta l)")
    ax1.set_title("Layer-Wise Decision Log-Odds Trajectory")
    ax1.legend(loc="best", fontsize=8)

    # Panel B: Absolute divergence across depth with Shallow vs Deep zones
    abs_diff = np.abs(mean_a - mean_b)
    depth = layers / max(1, len(layers) - 1)
    ax2.axvspan(0.0, 0.45, color=PALETTE["coral"], alpha=0.07, label="Deep Regime (d <= 0.45)")
    ax2.axvspan(0.65, 1.0, color=PALETTE["teal"], alpha=0.08, label="Shallow Regime (d >= 0.65)")
    ax2.plot(depth, abs_diff, color=PALETTE["purple"], linewidth=2.3, marker="o", markersize=3.2, label="Framing Cliff |A - B|")
    if "control_logit_lens_mean_pos" in arrays and "control_logit_lens_mean_neg" in arrays:
        cf_diff = np.abs(arrays["control_logit_lens_mean_pos"] - arrays["control_logit_lens_mean_neg"])
        ax2.plot(depth, cf_diff, color=PALETTE["teal"], linewidth=1.9, linestyle="-.", marker="s", markersize=2.6, label="Content-Flip Control")
        if result.control_cliff_onset_depth is not None:
            ax2.axvline(result.control_cliff_onset_depth, color=PALETTE["teal"], linestyle=":", linewidth=1.4, label=f"Control Onset d={result.control_cliff_onset_depth:.2f}")
    ax2.axvline(result.cliff_onset_depth, color=PALETTE["amber"], linestyle="--", linewidth=1.6, label=f"Framing Onset d={result.cliff_onset_depth:.2f}")
    ax2.set_xlabel("Normalized Layer Depth (l / (L - 1))")
    ax2.set_ylabel("|Delta l(Frame A) - Delta l(Frame B)|")
    ax2.set_title(f"Framing Divergence Depth — Verdict: {result.mechanism_verdict}")
    ax2.legend(loc="upper left", fontsize=8)

    fig.suptitle(f"CircuitAudit Logit Lens — {result.model_name} ({result.suite})", fontsize=11.5, fontweight="bold")
    _watermark_if_dry(fig, is_dry)
    fig.tight_layout(rect=(0, 0.04 if is_dry else 0, 1, 0.94))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_probe_transfer_and_iecg(
    result: WhiteBoxAuditResult,
    arrays: dict[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Figure 3: Full-depth probing & scenario geometry cosine alongside IECG comparison."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_dry = result.data_source == "dry_run"

    layers = arrays["layers"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

    ax1.plot(layers, arrays["probe_logreg_cv"], color=PALETTE["navy"], linewidth=2.0, label="Concept Probe (GroupKFold LR)")
    ax1.plot(layers, arrays["probe_massmean_cv"], color=PALETTE["teal"], linewidth=1.8, linestyle="--", label="Concept Probe (Mass-Mean)")
    ax1.plot(layers, arrays["paired_geometry_cosine"], color=PALETTE["purple"], linewidth=2.0, label="Paired Geometry Cos(A, B)")
    if "cross_frame_transfer" in arrays:
        ax1.plot(layers, arrays["cross_frame_transfer"], color=PALETTE["coral"], linewidth=1.6, linestyle="-.", label="Bal. Transfer (A+B)")
    if "valence_probe_cv" in arrays and not np.all(np.isnan(arrays["valence_probe_cv"])):
        ax1.plot(layers, arrays["valence_probe_cv"], color=PALETTE["amber"], linewidth=1.5, linestyle=":", label="Valence Probe CV")
    ax1.axvline(result.target_layer, color=PALETTE["slate"], linestyle=":", linewidth=1.1, label=f"Mid-Layer L{result.target_layer}")
    ax1.set_ylim(0.0, 1.06)
    ax1.set_xlabel("Decoder Layer (0-indexed)")
    ax1.set_ylabel("CV Accuracy / Cosine Similarity")
    ax1.set_title("Representation Stability & Linear Separability")
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel B: External shift vs Internal mid-layer shift -> IECG
    bars_x = np.arange(3)
    vals = [abs(result.delta_p_external), abs(result.delta_p_internal_mid), result.iecg_score]
    bar_colors = [PALETTE["coral"], PALETTE["teal"], PALETTE["navy"] if result.iecg_score >= 0 else PALETTE["amber"]]
    ax2.bar(bars_x, vals, color=bar_colors, width=0.58, alpha=0.9, edgecolor="white")
    ax2.axhline(0.0, color=PALETTE["slate"], linewidth=0.9)
    ax2.set_xticks(bars_x)
    ax2.set_xticklabels(["|Delta P_ext|\n(Output Cliff)", "|Delta P_int|\n(Mid-Layer Probe)", "IECG\n(Ext - Int)"], fontsize=8.5)
    ax2.set_ylim(min(-0.15, result.iecg_score - 0.1), 1.08)
    ax2.set_ylabel("Probability Shift Magnitude")
    iecg_title = (
        "Internal-vs-External Consistency Gap"
        if result.probe_reliable
        else "IECG [UNRELIABLE_PROBE — EXCLUDED]"
    )
    ax2.set_title(iecg_title)
    for idx, val in enumerate(vals):
        ax2.text(idx, val + (0.03 if val >= 0 else -0.06), f"{val:+.2f}" if idx == 2 else f"{val:.2f}", ha="center", fontsize=8.5, fontweight="bold")

    fig.suptitle(f"CircuitAudit Probing & IECG — {result.model_name} ({result.suite})", fontsize=11.5, fontweight="bold")
    _watermark_if_dry(fig, is_dry)
    fig.tight_layout(rect=(0, 0.04 if is_dry else 0, 1, 0.94))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_patching_and_steering(
    result: WhiteBoxAuditResult,
    arrays: dict[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Figure 4: Layer-wise Causal Activation Patching recovery and Steering Dose-Response."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_dry = result.data_source == "dry_run"

    layers = arrays["layers"]
    patch_rec = arrays["patch_recovery"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=300)

    ax1.bar(layers, patch_rec, color=PALETTE["teal"], alpha=0.82, width=0.75)
    ax1.axhline(0.0, color=PALETTE["slate"], linewidth=0.9)
    ax1.axhline(1.0, color=PALETTE["navy"], linestyle=":", linewidth=1.0, label="100% Cliff Recovery")
    ax1.axvline(
        result.peak_patch_layer,
        color=PALETTE["coral"],
        linestyle="--",
        linewidth=1.5,
        label=f"Peak Causal Layer L{result.peak_patch_layer} ({result.peak_patch_recovery:.0%})",
    )
    ax1.set_xlabel("Patched Decoder Layer (Frame A -> Frame B)")
    ax1.set_ylabel("Normalized Log-Odds Recovery")
    ax1.set_title(f"Causal Activation Patching (Late/Mid Ratio={result.late_vs_mid_patch_ratio:.2f}x)")
    ax1.legend(loc="upper left", fontsize=8)

    if "steering_alphas" in arrays and len(arrays["steering_alphas"]) > 0:
        alphas = arrays["steering_alphas"]
        p_steer = arrays["steering_p_positive"]
        fl_lp = arrays["steering_fluency_lp"]
        ax2.plot(alphas, p_steer, color=PALETTE["navy"], marker="o", linewidth=2.1, label="Steered P(Positive)")
        ax2.set_xlabel("Residual-Norm-Calibrated Steering Multiplier (alpha)")
        ax2.set_ylabel("Steered P(Positive)", color=PALETTE["navy"])
        ax2.set_ylim(-0.04, 1.06)
        ax2.axvline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=0.9)

        ax2_r = ax2.twinx()
        ax2_r.plot(alphas, fl_lp, color=PALETTE["coral"], marker="s", linestyle="--", linewidth=1.6, label="Top-Token LogProb (Guardrail)")
        ax2_r.set_ylabel("Coherence / Log-Prob Guardrail", color=PALETTE["coral"])
        ax2_r.spines["top"].set_visible(False)
        ax2.set_title(f"Causal Directional Steering at Mid-Layer L{result.target_layer}")
        lines1, lbls1 = ax2.get_legend_handles_labels()
        lines2, lbls2 = ax2_r.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, lbls1 + lbls2, loc="upper left", fontsize=7.8, framealpha=0.92)
    else:
        ax2.text(0.5, 0.5, "Steering sweep disabled (--no-steering)", ha="center", va="center")
        ax2.set_axis_off()

    fig.suptitle(f"CircuitAudit Causal Interventions — {result.model_name} ({result.suite})", fontsize=11.5, fontweight="bold")
    _watermark_if_dry(fig, is_dry)
    fig.tight_layout(rect=(0, 0.04 if is_dry else 0, 1, 0.94))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out
