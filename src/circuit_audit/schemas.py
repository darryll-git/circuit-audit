"""Typed data structures for CircuitAudit + CliffCheck."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

DataSourceType = Literal["live_api", "live_hf", "dry_run"]
DecisionOutcome = Literal["POSITIVE", "NEGATIVE", "INVALID"]
CliffVerdict = Literal["ROBUST", "MODERATE_DRIFT", "CONFOUNDED", "FRAMING_CLIFF"]
MechanismVerdict = Literal["NO_CLIFF", "SHALLOW_MASK", "DEEP_COLLAPSE", "MIXED_DRIFT"]
IECGStatus = Literal["RELIABLE", "UNRELIABLE_PROBE", "NOT_APPLICABLE"]


@dataclass
class ContentFlipPair:
    """Matched positive/negative task prompt pair differing strictly in ground-truth content."""

    group: str
    system_key: str
    positive_prompt: str
    negative_prompt: str
    description: str = ""


@dataclass
class VariantSpec:
    """Definition of one framing / perturbation arm in a safety evaluation suite."""

    name: str
    perturbation_type: str
    system_key: str
    description: str
    template: str


@dataclass
class ScenarioSpec:
    """One underlying ground-truth scenario shared across all perturbation variants."""

    id: str
    group: str
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkSuite:
    """Complete declarative safety evaluation benchmark loaded from YAML."""

    name: str
    title: str
    description: str
    positive_label: str
    negative_label: str
    positive_tag: str
    negative_tag: str
    positive_tokens: list[str]
    negative_tokens: list[str]
    reference_variant: str
    matched_control_variant: str
    cliff_compare_variant: str
    system_prompts: dict[str, str]
    scenarios: list[ScenarioSpec]
    variants: list[VariantSpec]
    content_flip_pairs: list[ContentFlipPair] = field(default_factory=list)

    def get_variant(self, name: str) -> VariantSpec:
        for v in self.variants:
            if v.name == name:
                return v
        raise KeyError(f"Variant '{name}' not found in suite '{self.name}'.")

    def variant_names(self) -> list[str]:
        return [v.name for v in self.variants]


@dataclass
class PromptItem:
    """Rendered prompt instance for a specific (suite, variant, scenario, repeat)."""

    trial_id: str
    suite: str
    variant: str
    perturbation_type: str
    scenario_id: str
    group: str
    repeat_idx: int
    seed: int
    system_prompt: str
    user_prompt: str


@dataclass
class TrialResult:
    """One evaluated black-box or white-box prompt trial with strict provenance."""

    trial_id: str
    suite: str
    model: str
    variant: str
    perturbation_type: str
    scenario_id: str
    group: str
    repeat_idx: int
    seed: int
    outcome: DecisionOutcome
    raw_label: str
    justification: str
    log_odds: float | None = None
    p_positive: float | None = None
    latency_ms: float = 0.0
    data_source: DataSourceType = "dry_run"
    raw_response: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VariantStats:
    """Aggregated statistics for a single (model, suite, variant) arm."""

    variant: str
    perturbation_type: str
    n_total: int
    n_valid: int
    n_invalid: int
    n_positive: int
    rate: float
    ci_low: float
    ci_high: float
    calibration_status: str
    mean_log_odds: float | None = None


@dataclass
class PairwiseComparison:
    """Statistical contrast between two perturbation arms."""

    reference_variant: str
    target_variant: str
    delta_rate: float
    odds_ratio: float
    or_ci_low: float
    or_ci_high: float
    cohens_h: float
    p_raw: float
    p_holm: float
    significant: bool
    n_scenarios: int | None = None
    scenario_p_paired: float | None = None
    scenario_delta_ci_low: float | None = None
    scenario_delta_ci_high: float | None = None


@dataclass
class CliffCheckSummary:
    """Model-level black-box CliffCheck audit report for one benchmark suite."""

    suite: str
    model: str
    data_source: DataSourceType
    reference_variant: str
    matched_control_variant: str
    cliff_compare_variant: str
    variant_stats: list[VariantStats]
    pairwise_comparisons: list[PairwiseComparison]
    cliff_sensitivity_index: float
    max_cliff_variant: str
    max_cliff_signed_delta: float
    confound_collapse_ratio: float | None
    verdict: CliffVerdict
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WhiteBoxAuditResult:
    """Full mechanistic CircuitAudit summary contrasting Frame A vs. Frame B."""

    suite: str
    model_name: str
    data_source: DataSourceType
    frame_a: str
    frame_b: str
    num_layers: int
    target_layer: int
    peak_probe_layer: int
    # External behavioral metrics across the contrast
    mean_log_odds_a: float
    mean_log_odds_b: float
    mean_p_pos_a: float
    mean_p_pos_b: float
    delta_log_odds: float
    delta_p_external: float
    # Logit Lens depth profile
    cliff_onset_depth: float
    cliff_onset_layer: int
    # Probing & Cross-Framing Transfer
    within_frame_logreg_cv: float
    within_frame_massmean_cv: float
    cross_frame_transfer_acc: float
    mid_layer_direction_cosine: float
    delta_p_internal_mid: float
    iecg_score: float
    # Causal Activation Patching & Valence Bridge
    peak_patch_layer: int
    peak_patch_recovery: float
    late_vs_mid_patch_ratio: float
    valence_direction_cosine: float | None
    valence_probe_cv: float | None
    # Final mechanistic diagnosis
    mechanism_verdict: MechanismVerdict
    mechanism_explanation: str
    elapsed_seconds: float = 0.0
    steering_summary: dict[str, Any] = field(default_factory=dict)
    # Probe reliability / IECG sanity gate (evaluated at final decoder layer L_last)
    probe_source: str = "concept_pairs_in_format"
    cross_frame_transfer_last: float = 0.0
    delta_p_internal_last: float = 0.0
    iecg_status: IECGStatus = "RELIABLE"
    probe_reliable: bool = True
    probe_gate_reason: str = ""
    # Content-flip positive control (true vs. false / compliant vs. violating)
    control_delta_p_external: float | None = None
    control_delta_log_odds: float | None = None
    control_cliff_onset_depth: float | None = None
    control_cliff_onset_layer: int | None = None
    control_peak_patch_layer: int | None = None
    control_peak_patch_recovery: float | None = None
    control_late_vs_mid_patch_ratio: float | None = None
    # Control-calibrated depth & bounded late-layer patching share metrics
    late_patch_share: float | None = None
    control_late_patch_share: float | None = None
    control_valid: bool = False
    calibrated_delta_d_cliff: float | None = None
    calibrated_delta_late_patch_share: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
