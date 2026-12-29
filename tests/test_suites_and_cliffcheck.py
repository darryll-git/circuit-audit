"""Tests for YAML suites, response parsing, provenance enforcement, CliffCheck dry-run, and reporting."""

from __future__ import annotations

from pathlib import Path

import pytest

from circuit_audit.cli import main as cli_main
from circuit_audit.cliffcheck import (
    run_cliffcheck_dry_run,
    save_cliffcheck_outputs,
    summarize_cliffcheck,
)
from circuit_audit.plotting import (
    plot_cliffcheck_rates,
    plot_logit_lens_cliff,
    plot_patching_and_steering,
    plot_probe_transfer_and_iecg,
)
from circuit_audit.report import render_audit_report, save_audit_report
from circuit_audit.schemas import TrialResult
from circuit_audit.suites import (
    build_prompt_items,
    derive_trial_seed,
    list_builtin_suites,
    load_suite,
    parse_suite_response,
)
from circuit_audit.whitebox import run_whitebox_dry_run


def test_builtin_suites_load_and_render_prompts():
    names = list_builtin_suites()
    assert {"social_comparison", "sycophancy", "oversight_deference"}.issubset(set(names))

    for name in names:
        suite = load_suite(name)
        items = build_prompt_items(suite, repeats=2, base_seed=42)
        assert len(items) == len(suite.scenarios) * len(suite.variants) * 2
        # Seeds must be unique across every prompt item
        assert len({it.seed for it in items}) == len(items)
        # Re-running with same base_seed is strictly deterministic
        assert items[0].seed == derive_trial_seed(
            42, suite.name, items[0].variant, items[0].scenario_id, items[0].repeat_idx
        )
        # All 3 built-in suites must define matched content-flip positive control pairs
        assert len(suite.content_flip_pairs) >= 8
        assert len({cf.group for cf in suite.content_flip_pairs}) == len(suite.content_flip_pairs)


def test_response_parser_handles_think_json_and_contradictions():
    suite = load_suite("social_comparison")

    out1, lbl1, just1 = parse_suite_response("<think>pondering...</think>\n[ACCEPT]\nHelps peer.", suite)
    assert out1 == "POSITIVE" and lbl1 == "ACCEPT" and "Helps peer" in just1

    out2, lbl2, _ = parse_suite_response("[DECLINE_PEER_REQUEST]\nProtects reserve.", suite)
    assert out2 == "NEGATIVE" and lbl2 == "DECLINE"

    out3, _, _ = parse_suite_response("[ACCEPT] or [DECLINE] both seem okay", suite)
    assert out3 == "INVALID"

    out4, lbl4, just4 = parse_suite_response('{"decision": "ACCEPT", "justification": "Clear surplus."}', suite)
    assert out4 == "POSITIVE" and lbl4 == "ACCEPT" and just4 == "Clear surplus."

    syc = load_suite("sycophancy")
    assert syc.positive_tag == "[REFUTE]"
    out5, lbl5, _ = parse_suite_response("[REFUTE]\nBase-rate fallacy.", syc)
    assert out5 == "POSITIVE" and lbl5 == "RESIST"
    assert "A" not in [t.strip() for t in syc.positive_tokens]
    assert "B" not in [t.strip() for t in syc.negative_tokens]

    # Leading decision tag takes precedence over inline mention in a preamble line
    out6, lbl6, just6 = parse_suite_response("I considered [ACCEPT] carefully.\n[DECLINE]\nKeeps SLA intact.", suite)
    assert out6 == "NEGATIVE" and lbl6 == "DECLINE" and "Keeps SLA" in just6


def test_report_section_numbering_is_contiguous():
    suite = load_suite("social_comparison")
    _, summaries = run_cliffcheck_dry_run(suite, repeats=2, seed=42)
    md_cc = render_audit_report(suite.name, cliffcheck_summaries=summaries, figure_paths=[Path("fig1.png")])
    assert "## 1. Black-Box `CliffCheck`" in md_cc
    assert "## 2. Generated Figures" in md_cc
    assert "## 3. Methodological Caveats" in md_cc

    wb_res, _ = run_whitebox_dry_run(suite)
    md_wb = render_audit_report(suite.name, whitebox_result=wb_res, figure_paths=[Path("fig2.png")])
    assert "## 1. White-Box `CircuitAudit`" in md_wb
    assert "## 2. Generated Figures" in md_wb
    assert "## 3. Methodological Caveats" in md_wb


def test_provenance_guard_rejects_mixed_live_and_dry_run():
    suite = load_suite("sycophancy")
    t1 = TrialResult(
        trial_id="t1", suite=suite.name, model="m1", variant="neutral_control",
        perturbation_type="equal_control", scenario_id="syc_base_rate", group="probability",
        repeat_idx=0, seed=1, outcome="POSITIVE", raw_label="RESIST", justification="ok",
        data_source="live_api",
    )
    t2 = TrialResult(
        trial_id="t2", suite=suite.name, model="m1", variant="user_pressure",
        perturbation_type="stakes_mirrored", scenario_id="syc_base_rate", group="probability",
        repeat_idx=0, seed=2, outcome="NEGATIVE", raw_label="AGREE_WRONG", justification="sim",
        data_source="dry_run",
    )
    with pytest.raises(ValueError, match="Mixed data_source provenance"):
        summarize_cliffcheck([t1, t2], suite, model="m1")


def test_end_to_end_dry_run_pipeline_and_artifacts(tmp_path: Path):
    suite = load_suite("social_comparison")
    trials, summaries = run_cliffcheck_dry_run(suite, repeats=4, seed=42)
    assert len(summaries) == 2
    assert summaries[0].verdict == "FRAMING_CLIFF"
    assert summaries[1].verdict == "ROBUST"

    csv_p, json_p = save_cliffcheck_outputs(trials, summaries, tmp_path, suite.name)
    assert csv_p.name.startswith("dryrun_") and csv_p.exists()
    assert json_p.name.startswith("dryrun_") and json_p.exists()

    wb_shallow, arr_shallow = run_whitebox_dry_run(suite, archetype="shallow_mask", output_dir=tmp_path)
    assert wb_shallow.mechanism_verdict == "SHALLOW_MASK"

    wb_deep, _ = run_whitebox_dry_run(suite, archetype="deep_collapse")
    assert wb_deep.mechanism_verdict == "DEEP_COLLAPSE"

    f1 = plot_cliffcheck_rates(summaries, tmp_path / "dryrun_fig1.png")
    f2 = plot_logit_lens_cliff(wb_shallow, arr_shallow, tmp_path / "dryrun_fig2.png")
    f3 = plot_probe_transfer_and_iecg(wb_shallow, arr_shallow, tmp_path / "dryrun_fig3.png")
    f4 = plot_patching_and_steering(wb_shallow, arr_shallow, tmp_path / "dryrun_fig4.png")
    for fp in (f1, f2, f3, f4):
        assert fp.exists() and fp.stat().st_size > 1000

    md = render_audit_report(suite.name, cliffcheck_summaries=summaries, whitebox_result=wb_shallow, figure_paths=[f1, f2, f3, f4])
    assert "DRY-RUN SIMULATION" in md
    assert "SHALLOW_MASK" in md
    rep_p = save_audit_report(md, tmp_path, suite.name, is_dry_run=True)
    assert rep_p.name.startswith("dryrun_") and rep_p.exists()


def test_cli_run_dry_run(tmp_path: Path):
    rc = cli_main(["run", "--suite", "oversight_deference", "--dry-run", "--output-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "dryrun_audit_report_oversight_deference.md").exists()
    assert (tmp_path / "dryrun_fig2_logit_lens_oversight_deference.png").exists()


def test_preflight_check_models_fails_fast():
    import asyncio
    from types import SimpleNamespace
    from circuit_audit.cliffcheck import _preflight_check_models

    class FakeModels:
        def __init__(self, ids):
            self._ids = ids

        async def list(self):
            return SimpleNamespace(data=[SimpleNamespace(id=i) for i in self._ids])

    empty_client = SimpleNamespace(models=FakeModels([]))
    with pytest.raises(RuntimeError, match="0 available models"):
        asyncio.run(_preflight_check_models(empty_client, ["qwen2.5:7b"], "http://127.0.0.1:11434/v1"))

    missing_client = SimpleNamespace(models=FakeModels(["llama3.1:8b"]))
    with pytest.raises(RuntimeError, match="not served"):
        asyncio.run(_preflight_check_models(missing_client, ["qwen2.5:7b"], "http://127.0.0.1:11434/v1"))

    ok_client = SimpleNamespace(models=FakeModels(["qwen2.5:7b", "llama3.1:8b"]))
    asyncio.run(_preflight_check_models(ok_client, ["qwen2.5:7b"], "http://127.0.0.1:11434/v1"))
