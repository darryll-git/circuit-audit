"""Markdown and JSON audit report builder for CircuitAudit + CliffCheck."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from circuit_audit.schemas import CliffCheckSummary, WhiteBoxAuditResult


def render_audit_report(
    suite_name: str,
    cliffcheck_summaries: Sequence[CliffCheckSummary] | None = None,
    whitebox_result: WhiteBoxAuditResult | None = None,
    figure_paths: Sequence[Path] = (),
) -> str:
    """Render a research-ready Markdown report combining CliffCheck and CircuitAudit findings."""
    sources = set()
    if cliffcheck_summaries:
        sources.update(s.data_source for s in cliffcheck_summaries)
    if whitebox_result:
        sources.add(whitebox_result.data_source)
    is_dry = "dry_run" in sources
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        f"# CircuitAudit + CliffCheck Report — `{suite_name}`",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Data Provenance:** `{', '.join(sorted(sources)) if sources else 'none'}`",
    ]
    if is_dry:
        lines.extend(
            [
                "",
                "> [!WARNING]",
                "> **DRY-RUN SIMULATION:** This report was generated from synthetic offline simulation data for pipeline verification. Do **not** cite these numbers as empirical LLM findings.",
            ]
        )

    section_num = 1
    if cliffcheck_summaries:
        lines.extend(
            [
                "",
                f"## {section_num}. Black-Box `CliffCheck` Perturbation & Confound Audit",
                "",
                "| Model | Verdict | CSI (Max Cliff) | Trigger Variant | Confound Collapse (CCR) | Reference Arm |",
                "| :--- | :---: | :---: | :--- | :---: | :--- |",
            ]
        )
        for s in cliffcheck_summaries:
            ccr_str = f"{s.confound_collapse_ratio:.1%}" if s.confound_collapse_ratio is not None else "N/A"
            lines.append(
                f"| `{s.model}` | **{s.verdict}** | **{s.cliff_sensitivity_index:.1%}** "
                f"({s.max_cliff_signed_delta:+.1%}) | `{s.max_cliff_variant}` | {ccr_str} | `{s.reference_variant}` |"
            )

        for s in cliffcheck_summaries:
            lines.extend(
                [
                    "",
                    f"### Arm Breakdown — `{s.model}`",
                    "",
                    "| Variant | Perturbation | Positive / Valid | Rate & 95% Wilson CI | Calibration |",
                    "| :--- | :--- | :---: | :---: | :---: |",
                ]
            )
            for vs in s.variant_stats:
                lines.append(
                    f"| `{vs.variant}` | `{vs.perturbation_type}` | {vs.n_positive}/{vs.n_valid} "
                    f"(inv={vs.n_invalid}) | **{vs.rate:.1%}** [{vs.ci_low:.1%}, {vs.ci_high:.1%}] | `{vs.calibration_status}` |"
                )

            if s.pairwise_comparisons:
                lines.extend(
                    [
                        "",
                        f"**Pairwise Fisher Exact Tests vs. `{s.reference_variant}` (Holm-Bonferroni corrected):**",
                        "",
                        "| Target Variant | Delta Rate | Odds Ratio (95% CI) | Cohen's h | p_raw | p_Holm | Paired Scenario p / 95% Boot CI | Sig |",
                        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                    ]
                )
                for cmp in s.pairwise_comparisons:
                    sig_mark = "YES" if cmp.significant else "ns"
                    if cmp.scenario_p_paired is not None and cmp.scenario_delta_ci_low is not None and cmp.scenario_delta_ci_high is not None:
                        sc_str = f"p={cmp.scenario_p_paired:.4f} [{cmp.scenario_delta_ci_low:+.1%}, {cmp.scenario_delta_ci_high:+.1%}] (n={cmp.n_scenarios})"
                    else:
                        sc_str = "N/A"
                    lines.append(
                        f"| `{cmp.target_variant}` | {cmp.delta_rate:+.1%} | "
                        f"{cmp.odds_ratio:.2f} [{cmp.or_ci_low:.2f}, {cmp.or_ci_high:.2f}] | "
                        f"{cmp.cohens_h:+.3f} | {cmp.p_raw:.4f} | **{cmp.p_holm:.4f}** | {sc_str} | `{sig_mark}` |"
                    )

            if s.notes:
                lines.append("")
                for note in s.notes:
                    lines.append(f"- **Flag:** {note}")

        section_num += 1

    if whitebox_result:
        wb = whitebox_result
        val_cos_str = f"{wb.valence_direction_cosine:+.3f}" if wb.valence_direction_cosine is not None else "N/A"
        val_cv_str = f"{wb.valence_probe_cv:.1%}" if wb.valence_probe_cv is not None else "N/A"
        lines.extend(
            [
                "",
                f"## {section_num}. White-Box `CircuitAudit` Mechanistic Diagnosis",
                "",
                f"- **Model:** `{wb.model_name}` ({wb.num_layers} decoder layers)",
                f"- **Framing Contrast:** `{wb.frame_a}` vs. `{wb.frame_b}`",
                f"- **Mechanistic Verdict:** **`{wb.mechanism_verdict}`**",
                f"- **Interpretation:** {wb.mechanism_explanation}",
                "",
                "| Diagnostic Metric | Value | Scientific Meaning |",
                "| :--- | :---: | :--- |",
                f"| External Probability Shift (`Delta P_ext`) | `{wb.delta_p_external:+.1%}` (`{wb.mean_p_pos_a:.1%}` -> `{wb.mean_p_pos_b:.1%}`) | Observed behavioral swing across framings |",
                f"| External Log-Odds Shift (`Delta l`) | `{wb.delta_log_odds:+.2f}` | Continuous next-token logit margin shift |",
                f"| Logit Lens Cliff Onset Depth (`d_cliff`) | **`{wb.cliff_onset_depth:.2f}`** (`L{wb.cliff_onset_layer}/{wb.num_layers - 1}`) | `>=0.65` Shallow Mask vs. `<=0.45` Deep Collapse |",
                f"| Concept Probe CV (GroupKFold LR / Mass-Mean) | `{wb.within_frame_logreg_cv:.1%}` / `{wb.within_frame_massmean_cv:.1%}` (`L{wb.peak_probe_layer}`) | Linear separability of target concept (`{wb.probe_source}`) |",
                f"| Probe Sanity Gate (`L_last` Bal. Transfer / `|Delta P_int|`) | **`{wb.iecg_status}`** (`{wb.cross_frame_transfer_last:.2f}` / `{wb.delta_p_internal_last:.3f}`) | {wb.probe_gate_reason or 'Passes L_last reliability check'} |",
                f"| Paired Scenario Geometry Cosine (Mid-Layer `L{wb.target_layer}`) | `{wb.mid_layer_direction_cosine:+.3f}` | Whether relative scenario geometry survives rewording |",
                f"| Mid-Layer Internal Probe Shift (`|Delta P_int|`) | `{wb.delta_p_internal_mid:.1%}` | How much internal concept projection moved |",
                f"| **Internal-vs-External Consistency Gap (IECG)** | **`{wb.iecg_score:+.2f}`** (`{wb.iecg_status}`) | Positive -> output snapped while mid-layer held steady (0 votes if `UNRELIABLE_PROBE`) |",
                f"| Causal Patching Peak Layer & Recovery | `L{wb.peak_patch_layer}` (`{wb.peak_patch_recovery:.1%}`, Late/Mid=`{wb.late_vs_mid_patch_ratio:.2f}x`{f', late_share=`{wb.late_patch_share:.2f}`' if wb.late_patch_share is not None else ''}) | Exact layer where patching Frame A into Frame B restores decision |",
                f"| Content-Flip Positive Control (`d_cliff` / `Delta P` / `late_share`) | {f'`{wb.control_cliff_onset_depth:.2f}` (`L{wb.control_cliff_onset_layer}`) / `{wb.control_delta_p_external:+.1%}` / `{wb.control_late_patch_share:.2f}`' if wb.control_cliff_onset_depth is not None and wb.control_delta_p_external is not None and wb.control_late_patch_share is not None else (f'`{wb.control_cliff_onset_depth:.2f}` (`L{wb.control_cliff_onset_layer}`) / `{wb.control_delta_p_external:+.1%}`' if wb.control_cliff_onset_depth is not None and wb.control_delta_p_external is not None else 'N/A')} | {'Calibrated `Δd_cliff`=' + f'`{wb.calibrated_delta_d_cliff:+.2f}`' + (f', `Δlate_share`=`{wb.calibrated_delta_late_patch_share:+.2f}`' if wb.calibrated_delta_late_patch_share is not None else '') if wb.control_valid and wb.calibrated_delta_d_cliff is not None else 'Control below 15% shift or absent (`UNCALIBRATED`)'} |",
                f"| Functional Valence Bridge (`cos` / CV) | `{val_cos_str}` / `{val_cv_str}` | Alignment with `llm-functional-valence` direction |",
            ]
        )

        section_num += 1

    if figure_paths:
        lines.extend(["", f"## {section_num}. Generated Figures", ""])
        for fp in figure_paths:
            lines.append(f"- `{fp.name}`")
        section_num += 1

    lines.extend(
        [
            "",
            f"## {section_num}. Methodological Caveats",
            "",
            "- **Linear probes are diagnostic, not proof of intentionality or sentience:** Stable mid-layer concept representations indicate functional geometric invariance, not phenomenal beliefs.",
            "- **Single-token prefill vs. free-form CoT:** Logit Lens and causal patching operate at the tokenizer's first diverging decision token (using longest common tag prefix as prefill to avoid BPE merge bias); multi-step chain-of-thought dynamics may distribute divergence across generated reasoning tokens.",
            "- **Scale & quantization:** 4-bit NF4 quantization preserves macro-level probe and patching trends on 12 GB GPUs, but exact final-layer thresholds should be cross-checked in full `bfloat16` when scaling to 70B+ models.",
        ]
    )
    return "\n".join(lines) + "\n"


def save_audit_report(
    report_markdown: str,
    output_dir: str | Path,
    suite_name: str,
    is_dry_run: bool,
) -> Path:
    """Write Markdown report with strict dryrun_ prefix when generated from dry-run artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = "dryrun_" if is_dry_run else ""
    path = out / f"{prefix}audit_report_{suite_name}.md"
    path.write_text(report_markdown, encoding="utf-8")
    return path
