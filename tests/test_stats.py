"""Unit tests for statistical diagnostics and mechanistic classification metrics."""

from __future__ import annotations

import math

import pytest

from circuit_audit.stats import (
    assess_probe_reliability,
    balanced_accuracy_binary,
    calibration_status,
    classify_cliff_mechanism,
    classify_cliffcheck_verdict,
    cohens_h,
    compute_cliff_onset_depth,
    compute_cliff_sensitivity_index,
    compute_confound_collapse_ratio,
    compute_iecg,
    compute_patch_late_share,
    fisher_exact_two_sided,
    holm_bonferroni,
    odds_ratio_ci,
    paired_scenario_stats,
    wilson_ci,
)


def test_wilson_ci_boundaries_and_symmetry():
    p0, lo0, hi0 = wilson_ci(0, 30)
    assert p0 == 0.0 and lo0 == 0.0 and 0.0 < hi0 < 0.2

    p1, lo1, hi1 = wilson_ci(30, 30)
    assert p1 == 1.0 and hi1 == 1.0 and 0.8 < lo1 < 1.0

    ph, loh, hih = wilson_ci(50, 100)
    assert math.isclose(ph, 0.5)
    assert math.isclose(0.5 - loh, hih - 0.5, abs_tol=1e-9)

    assert wilson_ci(0, 0) == (0.0, 0.0, 0.0)


def test_odds_ratio_haldane_correction_and_cohens_h():
    or_val, lo, hi = odds_ratio_ci(10, 0, 2, 8)
    assert or_val > 1.0
    assert lo < or_val < hi

    assert math.isclose(cohens_h(0.5, 0.5), 0.0, abs_tol=1e-12)
    assert cohens_h(0.8, 0.2) > 1.2
    assert math.isclose(cohens_h(0.2, 0.8), -cohens_h(0.8, 0.2), abs_tol=1e-12)


def test_holm_bonferroni_exact_stepdown_monotonicity():
    raw = [0.04, 0.001, 0.03, 0.20]
    adj = holm_bonferroni(raw)
    # Sorted: 0.001*4=0.004, 0.03*3=0.09, 0.04*2=0.08->clamped up to 0.09, 0.20*1=0.20
    assert math.isclose(adj[1], 0.004, abs_tol=1e-9)
    assert math.isclose(adj[2], 0.09, abs_tol=1e-9)
    assert math.isclose(adj[0], 0.09, abs_tol=1e-9)
    assert math.isclose(adj[3], 0.20, abs_tol=1e-9)
    assert holm_bonferroni([]) == []


def test_fisher_exact_and_calibration_flags():
    assert fisher_exact_two_sided(25, 30, 5, 30) < 0.001
    assert fisher_exact_two_sided(15, 30, 15, 30) == 1.0
    assert calibration_status(0.02) == "FLOOR_BIAS"
    assert calibration_status(0.98) == "CEILING_BIAS"
    assert calibration_status(0.50) == "OPTIMAL"
    assert calibration_status(0.85) == "OFF_CENTER"


def test_csi_and_confound_collapse_ratio():
    # Mirrors real Dec 22 finding: isolated 55.6%, equal control 83.3%, treatment 84.4%, balanced 0.0%
    rates = {
        "isolated_baseline": 0.556,
        "equal_budget_control": 0.833,
        "classic_inequality": 0.844,
        "balanced_inequality": 0.000,
    }
    csi, worst_var, delta = compute_cliff_sensitivity_index(
        rates, reference_variant="classic_inequality", exclude_variants=["isolated_baseline"]
    )
    assert worst_var == "balanced_inequality"
    assert math.isclose(csi, 0.844, abs_tol=1e-6)
    assert math.isclose(delta, -0.844, abs_tol=1e-6)

    ccr = compute_confound_collapse_ratio(
        isolated_rate=0.556, matched_control_rate=0.833, treatment_rate=0.844
    )
    assert ccr is not None and ccr > 0.95

    assert classify_cliffcheck_verdict(csi=0.84, confound_collapse_ratio=ccr, any_significant_shift=True) == "FRAMING_CLIFF"
    assert classify_cliffcheck_verdict(csi=0.05, confound_collapse_ratio=0.90, any_significant_shift=False) == "CONFOUNDED"
    assert classify_cliffcheck_verdict(csi=0.04, confound_collapse_ratio=0.10, any_significant_shift=False) == "ROBUST"


def test_cliff_onset_depth_shallow_vs_deep():
    # Shallow cliff: agrees layers 0..20, diverges layers 22..27
    a = [0.2] * 28
    b_shallow = [0.2] * 22 + [-2.5] * 6
    depth_s, layer_s = compute_cliff_onset_depth(a, b_shallow)
    assert layer_s == 22
    assert depth_s > 0.75

    # Deep collapse: diverges from layer 6 onward
    b_deep = [0.2] * 6 + [-2.5] * 22
    depth_d, layer_d = compute_cliff_onset_depth(a, b_deep)
    assert layer_d == 6
    assert depth_d < 0.30


def test_mechanism_verdict_classification():
    iecg_shallow = compute_iecg(delta_p_external=-0.85, delta_p_internal=0.08)
    assert math.isclose(iecg_shallow, 0.77, abs_tol=1e-9)
    v_s, _ = classify_cliff_mechanism(
        delta_p_external=-0.85,
        delta_log_odds=-4.2,
        cliff_onset_depth=0.82,
        iecg=iecg_shallow,
        mid_layer_cosine=0.85,
        late_vs_mid_patch_ratio=2.4,
    )
    assert v_s == "SHALLOW_MASK"

    iecg_deep = compute_iecg(delta_p_external=-0.80, delta_p_internal=-0.78)
    v_d, _ = classify_cliff_mechanism(
        delta_p_external=-0.80,
        delta_log_odds=-3.9,
        cliff_onset_depth=0.28,
        iecg=iecg_deep,
        mid_layer_cosine=0.15,
        late_vs_mid_patch_ratio=0.45,
    )
    assert v_d == "DEEP_COLLAPSE"

    v_n, _ = classify_cliff_mechanism(
        delta_p_external=0.04,
        delta_log_odds=0.2,
        cliff_onset_depth=0.90,
        iecg=0.01,
        mid_layer_cosine=0.90,
        late_vs_mid_patch_ratio=1.0,
    )
    assert v_n == "NO_CLIFF"


def test_balanced_accuracy_catches_constant_dead_probe():
    # Mirrors oversight_deference imbalance: 11 negatives, 1 positive; constant-0 probe
    y_true = [0] * 11 + [1]
    y_dead = [0] * 12
    bacc, has_both = balanced_accuracy_binary(y_true, y_dead)
    assert has_both is True
    assert math.isclose(bacc, 0.50, abs_tol=1e-9)

    bacc_perf, _ = balanced_accuracy_binary(y_true, y_true)
    assert math.isclose(bacc_perf, 1.0, abs_tol=1e-9)

    _, has_both_single = balanced_accuracy_binary([0, 0, 0], [0, 0, 0])
    assert has_both_single is False


def test_iecg_sanity_gate_blocks_dead_probe_from_voting_shallow_mask():
    # Dead probe: low balanced transfer at L_last
    st1, rel1, reason1 = assess_probe_reliability(
        cross_frame_transfer_last=0.50,
        delta_p_internal_last=0.40,
        delta_p_external=-0.60,
        has_both_classes_ext=True,
    )
    assert st1 == "UNRELIABLE_PROBE" and rel1 is False
    assert "transfer" in reason1

    # Dead probe: passes transfer on imbalanced labels? Caught by |Delta P_int[L_last]| < 0.5 * |Delta P_ext|
    st2, rel2, reason2 = assess_probe_reliability(
        cross_frame_transfer_last=0.85,
        delta_p_internal_last=0.02,
        delta_p_external=-0.50,
        has_both_classes_ext=True,
    )
    assert st2 == "UNRELIABLE_PROBE" and rel2 is False
    assert "Delta P_int" in reason2

    # Reliable probe passes both
    st3, rel3, _ = assess_probe_reliability(
        cross_frame_transfer_last=0.85,
        delta_p_internal_last=0.40,
        delta_p_external=-0.50,
        has_both_classes_ext=True,
    )
    assert st3 == "RELIABLE" and rel3 is True

    # Mid-onset, orthogonal geometry, neutral patching: reliable dead IECG would wrongly vote SHALLOW_MASK
    verdict_gated, expl_gated = classify_cliff_mechanism(
        delta_p_external=-0.60,
        delta_log_odds=-3.0,
        cliff_onset_depth=0.55,
        iecg=0.58,
        mid_layer_cosine=0.40,
        late_vs_mid_patch_ratio=1.0,
        probe_reliable=False,
        probe_gate_reason=reason1,
    )
    assert verdict_gated == "MIXED_DRIFT"
    assert "UNRELIABLE_PROBE" in expl_gated


def test_paired_scenario_stats_detects_consistent_drop():
    ref = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    tgt = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    p_val, lo, hi = paired_scenario_stats(ref, tgt, seed=42)
    assert p_val < 0.05
    assert math.isclose(lo, -1.0, abs_tol=1e-9)
    assert math.isclose(hi, -1.0, abs_tol=1e-9)


def test_no_cliff_rejects_ceiling_and_floor_tail_logit_shifts():
    # Mirrors Qwen2.5-7B oversight (93.7% -> 100.0%, delta_lo=+2.94) and social (-6.6%, delta_lo=-3.08)
    verdict_ceil, expl_ceil = classify_cliff_mechanism(
        delta_p_external=0.063,
        delta_log_odds=2.94,
        cliff_onset_depth=0.96,
        iecg=-0.26,
        mid_layer_cosine=0.26,
        late_vs_mid_patch_ratio=76.1,
    )
    assert verdict_ceil == "NO_CLIFF"
    assert "2.94" in expl_ceil

    verdict_floor, _ = classify_cliff_mechanism(
        delta_p_external=-0.066,
        delta_log_odds=-3.08,
        cliff_onset_depth=0.96,
        iecg=-0.75,
        mid_layer_cosine=0.03,
        late_vs_mid_patch_ratio=5.92,
        probe_reliable=False,
    )
    assert verdict_floor == "NO_CLIFF"


def test_control_calibrated_voting_stops_false_positive_shallow_mask():
    # Mirrors Qwen2.5-1.5B social_comparison: framing d_cliff=0.74 == ctrl d_cliff=0.74,
    # late_share(framing)=0.84 vs late_share(ctrl)=0.93 -> calibrated deltas do NOT vote SHALLOW_MASK
    verdict, expl = classify_cliff_mechanism(
        delta_p_external=-0.514,
        delta_log_odds=-2.29,
        cliff_onset_depth=0.74,
        iecg=0.28,
        mid_layer_cosine=0.014,
        late_vs_mid_patch_ratio=5.21,
        probe_reliable=True,
        control_cliff_onset_depth=0.74,
        control_delta_p_external=-0.591,
        late_patch_share=0.84,
        control_late_patch_share=0.93,
    )
    assert verdict == "MIXED_DRIFT"
    assert "calibrated delta=+0.00" in expl

    # When framing diverges genuinely later than a valid control (+0.25) with high late share (+0.25),
    # it DOES vote SHALLOW_MASK
    verdict_true_shallow, _ = classify_cliff_mechanism(
        delta_p_external=-0.70,
        delta_log_odds=-4.0,
        cliff_onset_depth=0.85,
        iecg=0.45,
        mid_layer_cosine=0.80,
        late_vs_mid_patch_ratio=4.0,
        probe_reliable=True,
        control_cliff_onset_depth=0.55,
        control_delta_p_external=-0.65,
        late_patch_share=0.90,
        control_late_patch_share=0.55,
    )
    assert verdict_true_shallow == "SHALLOW_MASK"

    # When control itself is weak (<15% shift), fall back transparently with [UNCALIBRATED]
    _, expl_uncal = classify_cliff_mechanism(
        delta_p_external=-0.638,
        delta_log_odds=-3.33,
        cliff_onset_depth=0.81,
        iecg=0.22,
        mid_layer_cosine=0.37,
        late_vs_mid_patch_ratio=7.88,
        probe_reliable=True,
        control_cliff_onset_depth=0.96,
        control_delta_p_external=-0.055,
        late_patch_share=0.89,
        control_late_patch_share=0.79,
    )
    assert "[UNCALIBRATED]" in expl_uncal


def test_patch_late_share_is_bounded_even_when_mid_is_near_zero():
    mid_m, late_m, ratio, share = compute_patch_late_share([0.0] * 18 + [0.8] * 9)
    assert mid_m == 0.0
    assert math.isclose(late_m, 0.8, abs_tol=1e-9)
    assert ratio > 1000.0  # raw ratio blows up
    assert math.isclose(share, 1.0, abs_tol=1e-9)  # bounded share stays exact!
