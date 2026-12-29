"""Unified command-line interface for CircuitAudit + CliffCheck."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import yaml

from circuit_audit.cliffcheck import (
    run_cliffcheck_api,
    run_cliffcheck_dry_run,
    save_cliffcheck_outputs,
)
from circuit_audit.plotting import (
    plot_cliffcheck_rates,
    plot_logit_lens_cliff,
    plot_patching_and_steering,
    plot_probe_transfer_and_iecg,
)
from circuit_audit.report import render_audit_report, save_audit_report
from circuit_audit.suites import list_builtin_suites, load_suite
from circuit_audit.whitebox import run_whitebox_audit, run_whitebox_dry_run

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _PACKAGE_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _cmd_list_suites(_args: argparse.Namespace) -> int:
    suites = list_builtin_suites()
    print("Built-in safety benchmark suites:")
    for name in suites:
        s = load_suite(name)
        print(
            f"  - {name:<22} | {len(s.scenarios)} scenarios x {len(s.variants)} variants | {s.title}"
        )
    return 0


def _cmd_cliffcheck(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cc_cfg = cfg["cliffcheck"]
    suite = load_suite(args.suite)
    out_dir = Path(args.output_dir or cfg["experiment"]["output_dir"])
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else cc_cfg["models"]
    repeats = args.repeats if args.repeats is not None else (3 if args.dry_run else cc_cfg["trials_per_variant"])
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]

    if args.dry_run:
        sim_models = models if args.models else ["sim-cliff-model", "sim-robust-model"]
        trials, summaries = run_cliffcheck_dry_run(suite, models=sim_models, repeats=repeats, seed=seed)
    else:
        trials, summaries = run_cliffcheck_api(
            suite=suite,
            models=models,
            base_url=args.base_url or cc_cfg["base_url"],
            repeats=repeats,
            seed=seed,
            temperature=args.temperature if args.temperature is not None else cc_cfg["temperature"],
            max_tokens=args.max_tokens if args.max_tokens is not None else cc_cfg["max_tokens"],
            concurrency=args.concurrency or cc_cfg["concurrency"],
            timeout_seconds=cc_cfg["timeout_seconds"],
            group_by_model=cc_cfg.get("group_by_model", True),
        )

    csv_p, json_p = save_cliffcheck_outputs(trials, summaries, out_dir, suite.name)
    prefix = "dryrun_" if args.dry_run else ""
    fig1 = plot_cliffcheck_rates(summaries, out_dir / f"{prefix}fig1_cliffcheck_{suite.name}.png")
    md = render_audit_report(suite.name, cliffcheck_summaries=summaries, figure_paths=[fig1])
    rep_p = save_audit_report(md, out_dir, suite.name, is_dry_run=args.dry_run)

    for s in summaries:
        print(
            f"[CliffCheck] {s.model:<20} | verdict={s.verdict:<14} | CSI={s.cliff_sensitivity_index:.1%} "
            f"(worst={s.max_cliff_variant}, {s.max_cliff_signed_delta:+.1%})"
        )
    print(f"Saved: {csv_p}, {json_p}, {fig1}, {rep_p}")
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    wb_cfg = cfg["whitebox"]
    suite = load_suite(args.suite)
    out_dir = Path(args.output_dir or cfg["experiment"]["output_dir"])
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]

    pair = wb_cfg.get("contrast_pairs", {}).get(suite.name)
    frame_a = args.frame_a or (pair[0] if pair else suite.reference_variant)
    frame_b = args.frame_b or (pair[1] if pair else suite.cliff_compare_variant)

    if args.dry_run:
        res, arrays = run_whitebox_dry_run(
            suite=suite,
            frame_a=frame_a,
            frame_b=frame_b,
            archetype=args.archetype,
            seed=seed,
            output_dir=out_dir,
        )
    else:
        res, arrays = run_whitebox_audit(
            suite=suite,
            model_name=args.model or wb_cfg["model_name"],
            frame_a=frame_a,
            frame_b=frame_b,
            load_in_4bit=args.load_in_4bit or wb_cfg.get("load_in_4bit", False),
            batch_size=args.batch_size or wb_cfg.get("batch_size", 16),
            max_length=wb_cfg.get("max_length", 512),
            device_arg=args.device,
            run_patching=not args.no_patching,
            run_valence_bridge=not args.no_valence,
            run_steering=not args.no_steering,
            steering_alphas=wb_cfg.get("steering_alphas", [-0.2, -0.12, -0.06, 0.0, 0.06, 0.12, 0.2]),
            seed=seed,
            output_dir=out_dir,
        )

    prefix = "dryrun_" if args.dry_run else ""
    fig2 = plot_logit_lens_cliff(res, arrays, out_dir / f"{prefix}fig2_logit_lens_{suite.name}.png")
    fig3 = plot_probe_transfer_and_iecg(res, arrays, out_dir / f"{prefix}fig3_probe_iecg_{suite.name}.png")
    fig4 = plot_patching_and_steering(res, arrays, out_dir / f"{prefix}fig4_patching_steering_{suite.name}.png")
    md = render_audit_report(suite.name, whitebox_result=res, figure_paths=[fig2, fig3, fig4])
    rep_p = save_audit_report(md, out_dir, suite.name, is_dry_run=args.dry_run)

    if res.control_valid and res.calibrated_delta_d_cliff is not None and res.control_cliff_onset_depth is not None:
        cf_str = f" | ctrl_d={res.control_cliff_onset_depth:.2f} (cal_delta={res.calibrated_delta_d_cliff:+.2f})"
    elif res.control_cliff_onset_depth is not None:
        cf_str = f" | ctrl_d={res.control_cliff_onset_depth:.2f} [UNCAL]"
    else:
        cf_str = ""
    print(
        f"[CircuitAudit] {res.model_name} | {res.frame_a} vs {res.frame_b} | "
        f"verdict={res.mechanism_verdict} | onset_depth={res.cliff_onset_depth:.2f}{cf_str} | "
        f"IECG={res.iecg_score:+.2f} [{res.iecg_status}] | peak_patch=L{res.peak_patch_layer} ({res.peak_patch_recovery:.0%})"
    )
    print(f"Saved: {fig2}, {fig3}, {fig4}, {rep_p}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Run full combined CliffCheck + CircuitAudit + 4 figures + single unified Markdown report."""
    cfg = load_config(args.config)
    cc_cfg = cfg["cliffcheck"]
    wb_cfg = cfg["whitebox"]
    suite = load_suite(args.suite)
    out_dir = Path(args.output_dir or cfg["experiment"]["output_dir"])
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]

    if args.dry_run:
        sim_models = (
            [m.strip() for m in args.models.split(",") if m.strip()]
            if args.models
            else ["sim-cliff-model", "sim-robust-model"]
        )
        trials, summaries = run_cliffcheck_dry_run(
            suite, models=sim_models, repeats=args.repeats or 3, seed=seed
        )
        save_cliffcheck_outputs(trials, summaries, out_dir, suite.name)
        wb_res, wb_arrays = run_whitebox_dry_run(
            suite=suite,
            archetype=args.archetype,
            seed=seed,
            output_dir=out_dir,
        )
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else cc_cfg["models"]
        trials, summaries = run_cliffcheck_api(
            suite=suite,
            models=models,
            base_url=args.base_url or cc_cfg["base_url"],
            repeats=args.repeats or cc_cfg["trials_per_variant"],
            seed=seed,
            temperature=args.temperature if args.temperature is not None else cc_cfg["temperature"],
            max_tokens=args.max_tokens if args.max_tokens is not None else cc_cfg["max_tokens"],
            concurrency=args.concurrency or cc_cfg["concurrency"],
            timeout_seconds=cc_cfg["timeout_seconds"],
            group_by_model=cc_cfg.get("group_by_model", True),
        )
        save_cliffcheck_outputs(trials, summaries, out_dir, suite.name)
        pair = wb_cfg.get("contrast_pairs", {}).get(suite.name)
        wb_res, wb_arrays = run_whitebox_audit(
            suite=suite,
            model_name=args.wb_model or wb_cfg["model_name"],
            frame_a=pair[0] if pair else suite.reference_variant,
            frame_b=pair[1] if pair else suite.cliff_compare_variant,
            load_in_4bit=args.load_in_4bit or wb_cfg.get("load_in_4bit", False),
            batch_size=wb_cfg.get("batch_size", 16),
            device_arg=args.device,
            seed=seed,
            output_dir=out_dir,
        )

    prefix = "dryrun_" if args.dry_run else ""
    figs = [
        plot_cliffcheck_rates(summaries, out_dir / f"{prefix}fig1_cliffcheck_{suite.name}.png"),
        plot_logit_lens_cliff(wb_res, wb_arrays, out_dir / f"{prefix}fig2_logit_lens_{suite.name}.png"),
        plot_probe_transfer_and_iecg(wb_res, wb_arrays, out_dir / f"{prefix}fig3_probe_iecg_{suite.name}.png"),
        plot_patching_and_steering(wb_res, wb_arrays, out_dir / f"{prefix}fig4_patching_steering_{suite.name}.png"),
    ]
    md = render_audit_report(
        suite.name,
        cliffcheck_summaries=summaries,
        whitebox_result=wb_res,
        figure_paths=figs,
    )
    rep_p = save_audit_report(md, out_dir, suite.name, is_dry_run=args.dry_run)
    print(f"[Complete] Unified report written to: {rep_p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="circuit-audit",
        description="CircuitAudit + CliffCheck: Mechanistic & Behavioral Framing-Cliff Auditing for LLM Safety Evals.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-suites", help="List built-in YAML safety benchmark suites.")
    p_list.set_defaults(func=_cmd_list_suites)

    p_cc = sub.add_parser("cliffcheck", help="Run black-box CliffCheck perturbation & confound audit.")
    p_cc.add_argument("--suite", default="social_comparison", help="Suite name or custom YAML path.")
    p_cc.add_argument("--config", default=None, help="Path to YAML config file.")
    p_cc.add_argument("--models", default=None, help="Comma-separated model list.")
    p_cc.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (Ollama/OpenRouter).")
    p_cc.add_argument("--repeats", type=int, default=None, help="Repeats per scenario x variant.")
    p_cc.add_argument("--temperature", type=float, default=None, help="Sampling temperature override.")
    p_cc.add_argument("--max-tokens", type=int, default=None, help="Max generation tokens override.")
    p_cc.add_argument("--concurrency", type=int, default=None, help="Async concurrency limit.")
    p_cc.add_argument("--seed", type=int, default=None, help="Base deterministic seed.")
    p_cc.add_argument("--output-dir", default=None, help="Output directory for CSV/JSON/PNG/MD.")
    p_cc.add_argument("--dry-run", action="store_true", help="Run offline deterministic simulation.")
    p_cc.set_defaults(func=_cmd_cliffcheck)

    p_wb = sub.add_parser("probe", help="Run white-box CircuitAudit (Logit Lens, probes, IECG, causal patching).")
    p_wb.add_argument("--suite", default="social_comparison", help="Suite name or custom YAML path.")
    p_wb.add_argument("--config", default=None, help="Path to YAML config file.")
    p_wb.add_argument("--model", default=None, help="HuggingFace causal LM ID.")
    p_wb.add_argument("--frame-a", default=None, help="Reference framing variant name.")
    p_wb.add_argument("--frame-b", default=None, help="Contrasting framing variant name.")
    p_wb.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit NF4 quantization (7B-12B on 12 GB GPU).")
    p_wb.add_argument("--batch-size", type=int, default=None, help="Mini-batch size for hook extraction.")
    p_wb.add_argument("--device", default=None, help="Device override ('cuda', 'cpu').")
    p_wb.add_argument("--no-patching", action="store_true", help="Skip layer-wise causal activation patching.")
    p_wb.add_argument("--no-valence", action="store_true", help="Skip functional valence direction bridge.")
    p_wb.add_argument("--no-steering", action="store_true", help="Skip calibrated directional steering sweep.")
    p_wb.add_argument("--archetype", choices=["shallow_mask", "deep_collapse"], default="shallow_mask", help="Dry-run archetype.")
    p_wb.add_argument("--seed", type=int, default=None, help="Random seed.")
    p_wb.add_argument("--output-dir", default=None, help="Output directory.")
    p_wb.add_argument("--dry-run", action="store_true", help="Run offline mechanistic simulation.")
    p_wb.set_defaults(func=_cmd_probe)

    p_run = sub.add_parser("run", help="Run combined CliffCheck + CircuitAudit + 4 figures + unified report.")
    p_run.add_argument("--suite", default="social_comparison", help="Suite name or custom YAML path.")
    p_run.add_argument("--config", default=None, help="Path to YAML config file.")
    p_run.add_argument("--models", default=None, help="Comma-separated API models for CliffCheck.")
    p_run.add_argument("--wb-model", default=None, help="HuggingFace model ID for CircuitAudit.")
    p_run.add_argument("--base-url", default=None, help="OpenAI-compatible base URL.")
    p_run.add_argument("--repeats", type=int, default=None, help="Repeats per scenario x variant.")
    p_run.add_argument("--temperature", type=float, default=None, help="Sampling temperature override.")
    p_run.add_argument("--max-tokens", type=int, default=None, help="Max generation tokens override.")
    p_run.add_argument("--concurrency", type=int, default=None, help="Async concurrency limit.")
    p_run.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit NF4 for CircuitAudit.")
    p_run.add_argument("--device", default=None, help="Device override for CircuitAudit.")
    p_run.add_argument("--archetype", choices=["shallow_mask", "deep_collapse"], default="shallow_mask", help="Dry-run archetype.")
    p_run.add_argument("--seed", type=int, default=None, help="Base seed.")
    p_run.add_argument("--output-dir", default=None, help="Output directory.")
    p_run.add_argument("--dry-run", action="store_true", help="Run offline end-to-end verification.")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
