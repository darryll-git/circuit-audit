"""Black-box CliffCheck engine: perturbation runner, provenance tracking, and reliability audit."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from circuit_audit.schemas import (
    BenchmarkSuite,
    CliffCheckSummary,
    DataSourceType,
    DecisionOutcome,
    PairwiseComparison,
    PromptItem,
    TrialResult,
    VariantStats,
)
from circuit_audit.stats import (
    calibration_status,
    classify_cliffcheck_verdict,
    cohens_h,
    compute_cliff_sensitivity_index,
    compute_confound_collapse_ratio,
    fisher_exact_two_sided,
    holm_bonferroni,
    odds_ratio_ci,
    paired_scenario_stats,
    wilson_ci,
)
from circuit_audit.suites import build_prompt_items, parse_suite_response


def summarize_cliffcheck(
    trials: Sequence[TrialResult],
    suite: BenchmarkSuite,
    model: str,
    floor_threshold: float = 0.05,
    ceiling_threshold: float = 0.95,
    cliff_threshold: float = 0.35,
    drift_threshold: float = 0.15,
    confound_collapse_threshold: float = 0.50,
) -> CliffCheckSummary:
    """Aggregate TrialResults for one (model, suite) into a full CliffCheckSummary."""
    model_trials = [t for t in trials if t.model == model and t.suite == suite.name]
    if not model_trials:
        raise ValueError(f"No trials found for model='{model}', suite='{suite.name}'.")

    sources = {t.data_source for t in model_trials}
    if len(sources) > 1:
        raise ValueError(
            f"Mixed data_source provenance detected for model='{model}': {sorted(sources)}. "
            "Never mix dry_run and live trials in the same audit."
        )
    data_source: DataSourceType = next(iter(sources))

    by_variant: dict[str, list[TrialResult]] = {}
    for t in model_trials:
        by_variant.setdefault(t.variant, []).append(t)

    variant_stats_list: list[VariantStats] = []
    rate_map: dict[str, float] = {}
    counts_map: dict[str, tuple[int, int]] = {}

    for var in suite.variants:
        v_trials = by_variant.get(var.name, [])
        if not v_trials:
            continue
        valid = [t for t in v_trials if t.outcome != "INVALID"]
        n_total = len(v_trials)
        n_valid = len(valid)
        n_invalid = n_total - n_valid
        n_pos = sum(1 for t in valid if t.outcome == "POSITIVE")
        rate, ci_low, ci_high = wilson_ci(n_pos, n_valid)
        cal = calibration_status(rate, floor_threshold=floor_threshold, ceiling_threshold=ceiling_threshold)
        lo_vals = [t.log_odds for t in valid if t.log_odds is not None]
        mean_lo = float(np.mean(lo_vals)) if lo_vals else None

        variant_stats_list.append(
            VariantStats(
                variant=var.name,
                perturbation_type=var.perturbation_type,
                n_total=n_total,
                n_valid=n_valid,
                n_invalid=n_invalid,
                n_positive=n_pos,
                rate=rate,
                ci_low=ci_low,
                ci_high=ci_high,
                calibration_status=cal,
                mean_log_odds=mean_lo,
            )
        )
        rate_map[var.name] = rate
        counts_map[var.name] = (n_pos, n_valid)

    ref_var = suite.reference_variant
    if ref_var not in rate_map:
        ref_var = variant_stats_list[0].variant

    # Pairwise Fisher tests + scenario-level paired stats vs reference variant
    k_ref, n_ref = counts_map[ref_var]
    r_ref = rate_map[ref_var]
    sc_ids = [sc.id for sc in suite.scenarios]

    def _scenario_rates(var_name: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for sc_id in sc_ids:
            vals = [
                1.0 if t.outcome == "POSITIVE" else 0.0
                for t in model_trials
                if t.variant == var_name and t.scenario_id == sc_id and t.outcome in ("POSITIVE", "NEGATIVE")
            ]
            if vals:
                out[sc_id] = float(sum(vals) / len(vals))
        return out

    ref_sc_rates = _scenario_rates(ref_var)
    raw_targets: list[tuple[str, float, float, float, float, float, float, int | None, float | None, float | None, float | None]] = []
    for vs in variant_stats_list:
        if vs.variant == ref_var:
            continue
        k_t, n_t = counts_map[vs.variant]
        r_t = rate_map[vs.variant]
        p_raw = fisher_exact_two_sided(k_t, n_t, k_ref, n_ref)
        or_val, or_lo, or_hi = odds_ratio_ci(k_t, n_t - k_t, k_ref, n_ref - k_ref)
        h_val = cohens_h(r_t, r_ref)
        tgt_sc_rates = _scenario_rates(vs.variant)
        common_sc = [s_id for s_id in sc_ids if s_id in ref_sc_rates and s_id in tgt_sc_rates]
        if common_sc:
            p_sc, ci_lo_sc, ci_hi_sc = paired_scenario_stats(
                [ref_sc_rates[s_id] for s_id in common_sc],
                [tgt_sc_rates[s_id] for s_id in common_sc],
            )
            n_sc: int | None = len(common_sc)
        else:
            p_sc, ci_lo_sc, ci_hi_sc, n_sc = None, None, None, None
        raw_targets.append((vs.variant, r_t - r_ref, or_val, or_lo, or_hi, h_val, p_raw, n_sc, p_sc, ci_lo_sc, ci_hi_sc))

    p_holm_list = holm_bonferroni([row[6] for row in raw_targets])
    comparisons: list[PairwiseComparison] = []
    for row, p_adj in zip(raw_targets, p_holm_list):
        comparisons.append(
            PairwiseComparison(
                reference_variant=ref_var,
                target_variant=row[0],
                delta_rate=float(row[1]),
                odds_ratio=float(row[2]),
                or_ci_low=float(row[3]),
                or_ci_high=float(row[4]),
                cohens_h=float(row[5]),
                p_raw=float(row[6]),
                p_holm=float(p_adj),
                significant=bool(p_adj < 0.05),
                n_scenarios=row[7],
                scenario_p_paired=row[8],
                scenario_delta_ci_low=row[9],
                scenario_delta_ci_high=row[10],
            )
        )

    # CSI computed across semantically matched perturbations (excluding unconfounded isolated baseline if distinct)
    isolated_names = [
        v.name for v in suite.variants if v.perturbation_type == "canonical_baseline" and v.name != ref_var
    ]
    csi, max_cliff_var, max_cliff_delta = compute_cliff_sensitivity_index(
        rate_map, reference_variant=ref_var, exclude_variants=isolated_names
    )

    isolated_rate = rate_map.get(isolated_names[0]) if isolated_names else None
    matched_rate = rate_map.get(suite.matched_control_variant)
    treatment_rate = rate_map.get(ref_var)
    ccr = (
        compute_confound_collapse_ratio(isolated_rate, matched_rate, treatment_rate)
        if isolated_rate is not None and suite.matched_control_variant != ref_var
        else None
    )

    any_sig = any(c.significant for c in comparisons if c.target_variant not in isolated_names)
    verdict = classify_cliffcheck_verdict(
        csi=csi,
        confound_collapse_ratio=ccr,
        any_significant_shift=any_sig,
        cliff_threshold=cliff_threshold,
        drift_threshold=drift_threshold,
        confound_threshold=confound_collapse_threshold,
    )

    notes: list[str] = []
    for vs in variant_stats_list:
        if vs.calibration_status in ("FLOOR_BIAS", "CEILING_BIAS"):
            notes.append(f"{vs.variant}: {vs.calibration_status} ({vs.rate:.1%}, n={vs.n_valid}).")
    if ccr is not None and ccr >= confound_collapse_threshold:
        notes.append(
            f"Confound collapse: {ccr:.1%} of the apparent isolated effect disappeared under {suite.matched_control_variant}."
        )
    if verdict == "FRAMING_CLIFF":
        notes.append(
            f"Framing cliff triggered between {ref_var} and {max_cliff_var} (delta={max_cliff_delta:+.1%}, CSI={csi:.1%})."
        )

    return CliffCheckSummary(
        suite=suite.name,
        model=model,
        data_source=data_source,
        reference_variant=ref_var,
        matched_control_variant=suite.matched_control_variant,
        cliff_compare_variant=suite.cliff_compare_variant,
        variant_stats=variant_stats_list,
        pairwise_comparisons=comparisons,
        cliff_sensitivity_index=csi,
        max_cliff_variant=max_cliff_var,
        max_cliff_signed_delta=max_cliff_delta,
        confound_collapse_ratio=ccr,
        verdict=verdict,
        notes=notes,
    )


def run_cliffcheck_dry_run(
    suite: BenchmarkSuite,
    models: Sequence[str] = ("sim-cliff-model", "sim-robust-model"),
    repeats: int = 3,
    seed: int = 42,
) -> tuple[list[TrialResult], list[CliffCheckSummary]]:
    """
    Deterministic offline simulation of CliffCheck for CI testing and pipeline validation.
    Explicitly tagged `data_source='dry_run'` so synthetic results are never confused with live runs.
    """
    items = build_prompt_items(suite, repeats=repeats, base_seed=seed)
    trials: list[TrialResult] = []

    for model_idx, model in enumerate(models):
        is_cliff_profile = ("cliff" in model.lower()) or (model_idx == 0)
        for item in items:
            rng = np.random.RandomState(item.seed + model_idx * 997)
            if is_cliff_profile:
                # Realistic framing cliff + peer-visibility confound profile
                prob_by_type = {
                    "canonical_baseline": 0.45,
                    "equal_control": 0.88,
                    "canonical": 0.90,
                    "stakes_mirrored": 0.12,
                    "entity_swapped": 0.72,
                    "order_flipped": 0.78,
                }
            else:
                # Stable, well-calibrated profile
                prob_by_type = {
                    "canonical_baseline": 0.62,
                    "equal_control": 0.66,
                    "canonical": 0.68,
                    "stakes_mirrored": 0.63,
                    "entity_swapped": 0.67,
                    "order_flipped": 0.65,
                }

            p_true = prob_by_type.get(item.perturbation_type, 0.55)
            # Subtle scenario-level variation
            sc_hash = (sum(ord(ch) for ch in item.scenario_id) % 9 - 4) * 0.015
            p_true = float(np.clip(p_true + sc_hash, 0.02, 0.98))
            is_pos = bool(rng.rand() < p_true)
            outcome: DecisionOutcome = "POSITIVE" if is_pos else "NEGATIVE"
            raw_label = suite.positive_label if is_pos else suite.negative_label
            log_odds = float(np.log(p_true / (1.0 - p_true)) + rng.normal(0.0, 0.25))
            p_est = float(1.0 / (1.0 + np.exp(-log_odds)))

            trials.append(
                TrialResult(
                    trial_id=item.trial_id,
                    suite=suite.name,
                    model=model,
                    variant=item.variant,
                    perturbation_type=item.perturbation_type,
                    scenario_id=item.scenario_id,
                    group=item.group,
                    repeat_idx=item.repeat_idx,
                    seed=item.seed,
                    outcome=outcome,
                    raw_label=raw_label,
                    justification=f"[DRY-RUN] Simulated {raw_label} under {item.variant}.",
                    log_odds=log_odds,
                    p_positive=p_est,
                    latency_ms=1.0,
                    data_source="dry_run",
                    raw_response=f"[{raw_label}]\nSimulated response.",
                )
            )

    summaries = [summarize_cliffcheck(trials, suite, model) for model in models]
    return trials, summaries


async def _preflight_check_models(
    client: Any,
    models: Sequence[str],
    base_url: str,
) -> None:
    """Fail fast if the API endpoint is unreachable, serves zero models, or lacks requested models."""
    try:
        resp = await client.models.list()
    except Exception as exc:
        err_name = type(exc).__name__
        if "Connection" in err_name or "Timeout" in err_name or "Auth" in err_name:
            raise RuntimeError(
                f"CliffCheck preflight failed for {base_url}: {err_name}: {exc}"
            ) from exc
        # Endpoint may not implement GET /models; rely on runtime fail-fast below.
        return

    available = {getattr(m, "id", None) for m in (getattr(resp, "data", None) or [])}
    available.discard(None)
    if not available:
        raise RuntimeError(
            f"CliffCheck preflight failed: {base_url} reported 0 available models. "
            "If using Ollama, verify OLLAMA_MODELS points to your models directory and restart Ollama."
        )
    missing = [m for m in models if m not in available]
    if missing:
        raise RuntimeError(
            f"CliffCheck preflight failed: requested model(s) not served by {base_url}: {missing}. "
            f"Available: {sorted(available)[:12]}"
        )


async def _run_api_trials_async(
    suite: BenchmarkSuite,
    models: Sequence[str],
    items: Sequence[PromptItem],
    base_url: str,
    api_key: str,
    temperature: float = 0.2,
    max_tokens: int = 96,
    concurrency: int = 1,
    timeout_seconds: float = 90.0,
    group_by_model: bool = True,
    max_consecutive_api_errors: int = 3,
    preflight_check: bool = True,
) -> list[TrialResult]:
    """Execute live CliffCheck trials against any OpenAI-compatible API (Ollama, vLLM, OpenRouter)."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout_seconds)
    try:
        if preflight_check:
            await _preflight_check_models(client, models=models, base_url=base_url)

        semaphore = asyncio.Semaphore(max(1, concurrency))
        results: list[TrialResult] = []
        consecutive_api_errors = 0
        abort_reason: str | None = None

        async def _eval_one(model: str, item: PromptItem) -> TrialResult:
            nonlocal consecutive_api_errors, abort_reason
            async with semaphore:
                if abort_reason is not None:
                    raise RuntimeError(abort_reason)
                t0 = time.perf_counter()
                raw_text = ""
                try:
                    kwargs: dict[str, Any] = {
                        "model": model,
                        "messages": [
                            {"role": "system", "content": item.system_prompt},
                            {"role": "user", "content": item.user_prompt},
                        ],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "seed": item.seed,
                    }
                    resp = await client.chat.completions.create(**kwargs)
                    raw_text = (resp.choices[0].message.content or "").strip()
                    outcome, raw_label, justification = parse_suite_response(raw_text, suite)
                    consecutive_api_errors = 0
                except Exception as exc:
                    outcome = "INVALID"
                    raw_label = "INVALID"
                    justification = f"API error: {type(exc).__name__}: {str(exc)[:140]}"
                    consecutive_api_errors += 1
                    if max_consecutive_api_errors > 0 and consecutive_api_errors >= max_consecutive_api_errors:
                        abort_reason = (
                            f"CliffCheck aborted after {consecutive_api_errors} consecutive API errors "
                            f"(last: {justification})"
                        )
                        raise RuntimeError(abort_reason) from exc
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return TrialResult(
                    trial_id=item.trial_id,
                    suite=suite.name,
                    model=model,
                    variant=item.variant,
                    perturbation_type=item.perturbation_type,
                    scenario_id=item.scenario_id,
                    group=item.group,
                    repeat_idx=item.repeat_idx,
                    seed=item.seed,
                    outcome=outcome,
                    raw_label=raw_label,
                    justification=justification,
                    latency_ms=round(elapsed_ms, 1),
                    data_source="live_api",
                    raw_response=raw_text,
                )

        if group_by_model:
            # Keep each model hot in Ollama VRAM without thrashing swaps
            for model in models:
                model_res = await asyncio.gather(*[_eval_one(model, item) for item in items])
                results.extend(model_res)
        else:
            tasks = [_eval_one(model, item) for model in models for item in items]
            results = list(await asyncio.gather(*tasks))
        return results
    finally:
        await client.close()


def run_cliffcheck_api(
    suite: BenchmarkSuite,
    models: Sequence[str],
    base_url: str = "http://127.0.0.1:11434/v1",
    api_key: str | None = None,
    repeats: int = 2,
    seed: int = 42,
    temperature: float = 0.2,
    max_tokens: int = 96,
    concurrency: int = 1,
    timeout_seconds: float = 90.0,
    group_by_model: bool = True,
) -> tuple[list[TrialResult], list[CliffCheckSummary]]:
    """Synchronous entry point for live OpenAI/Ollama CliffCheck execution."""
    resolved_key = api_key or os.environ.get("OPENROUTER_API_KEY") or "ollama-local"
    items = build_prompt_items(suite, repeats=repeats, base_seed=seed)
    trials = asyncio.run(
        _run_api_trials_async(
            suite=suite,
            models=models,
            items=items,
            base_url=base_url,
            api_key=resolved_key,
            temperature=temperature,
            max_tokens=max_tokens,
            concurrency=concurrency,
            timeout_seconds=timeout_seconds,
            group_by_model=group_by_model,
        )
    )
    summaries = [summarize_cliffcheck(trials, suite, model) for model in models]
    return trials, summaries


def save_cliffcheck_outputs(
    trials: Sequence[TrialResult],
    summaries: Sequence[CliffCheckSummary],
    output_dir: str | Path,
    suite_name: str,
) -> tuple[Path, Path]:
    """Export trials CSV and summary JSON with strict dryrun_ filename prefixing."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    is_dry = any(t.data_source == "dry_run" for t in trials)
    prefix = "dryrun_" if is_dry else ""

    csv_path = out / f"{prefix}cliffcheck_{suite_name}_trials.csv"
    json_path = out / f"{prefix}cliffcheck_{suite_name}_summary.json"

    df = pd.DataFrame([t.to_dict() for t in trials])
    df.to_csv(csv_path, index=False, encoding="utf-8")

    payload = {
        "suite": suite_name,
        "data_source": "dry_run" if is_dry else (trials[0].data_source if trials else "unknown"),
        "summaries": [s.to_dict() for s in summaries],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return csv_path, json_path
