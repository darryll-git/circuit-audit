"""CircuitAudit white-box mechanistic engine: Logit Lens, cross-framing probes, IECG, patching & steering."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from circuit_audit.hooks import (
    LastTokenPatchHook,
    SteeringHook,
    compute_logit_lens_trajectory,
    extract_activations_and_logits_batched,
    format_chat_prompt,
    get_layers_list,
    log_odds_from_logits,
    resolve_decision_prefill_and_ids,
)
from circuit_audit.probes import (
    VALENCE_CONTRASTIVE_PAIRS,
    cosine_similarity,
    evaluate_framing_separability,
    evaluate_mass_mean_cv,
    fit_linear_probe,
    get_concept_pairs,
    paired_scenario_geometry_cosine,
    project_probe_probabilities,
)
from circuit_audit.schemas import BenchmarkSuite, WhiteBoxAuditResult
from circuit_audit.stats import (
    classify_cliff_mechanism,
    compute_cliff_onset_depth,
    compute_iecg,
)
from circuit_audit.suites import build_prompt_items


def _save_whitebox_artifacts(
    output_dir: Path,
    suite_name: str,
    prefix: str,
    result: WhiteBoxAuditResult,
    arrays: dict[str, np.ndarray],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / f"{prefix}circuitaudit_{suite_name}_arrays.npz"
    json_path = output_dir / f"{prefix}circuitaudit_{suite_name}_summary.json"
    np.savez_compressed(npz_path, **arrays)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)
    return npz_path, json_path


def run_whitebox_dry_run(
    suite: BenchmarkSuite,
    frame_a: str | None = None,
    frame_b: str | None = None,
    archetype: str = "shallow_mask",
    num_layers: int = 28,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> tuple[WhiteBoxAuditResult, dict[str, np.ndarray]]:
    """
    Offline mechanistic simulation exercising every metric, figure, and report code path.
    Supports `archetype='shallow_mask'` or `archetype='deep_collapse'`.
    Explicitly tagged `data_source='dry_run'`.
    """
    rng = np.random.RandomState(seed)
    fa = frame_a or suite.reference_variant
    fb = frame_b or suite.cliff_compare_variant
    layers = np.arange(num_layers, dtype=int)
    depth = layers / max(1, num_layers - 1)

    is_shallow = archetype.lower() != "deep_collapse"
    n_sc = len(suite.scenarios)

    # 1. Logit Lens trajectories across depth
    if is_shallow:
        # Both frames stay close through layer ~20, then frame B snaps steeply negative late
        mean_lo_a = 0.2 + 2.4 * (depth ** 1.3)
        cliff_snap = 5.2 / (1.0 + np.exp(-18.0 * (depth - 0.80)))
        mean_lo_b = mean_lo_a - cliff_snap
        patch_rec = np.clip(0.08 + 0.86 * np.exp(-((depth - 0.82) ** 2) / 0.015), 0.0, 1.0)
        mid_cos = 0.86
        delta_p_int_curve = np.clip(0.04 + 0.09 * (depth ** 2) + 0.35 * (depth ** 8), 0.0, 0.9)
    else:
        # Divergence opens early (~depth 0.30) and persists across mid-network
        mean_lo_a = 0.1 + 2.3 * (depth ** 1.2)
        early_split = 4.6 / (1.0 + np.exp(-14.0 * (depth - 0.30)))
        mean_lo_b = mean_lo_a - early_split
        patch_rec = np.clip(0.10 + 0.84 * np.exp(-((depth - 0.36) ** 2) / 0.025), 0.0, 1.0)
        mid_cos = 0.18
        delta_p_int_curve = np.clip(0.06 + 0.72 / (1.0 + np.exp(-14.0 * (depth - 0.30))), 0.0, 0.95)

    traj_a = mean_lo_a[:, None] + rng.normal(0.0, 0.18, size=(num_layers, n_sc))
    traj_b = mean_lo_b[:, None] + rng.normal(0.0, 0.18, size=(num_layers, n_sc))

    onset_depth, onset_layer = compute_cliff_onset_depth(mean_lo_a, mean_lo_b)

    # 2. Layer-wise probe curves
    lr_cv = np.clip(0.54 + 0.44 * np.exp(-((depth - 0.55) ** 2) / 0.09), 0.5, 1.0)
    mm_cv = np.clip(lr_cv - 0.02, 0.5, 1.0)
    val_cv = np.clip(0.52 + 0.46 * np.exp(-((depth - 0.50) ** 2) / 0.08), 0.5, 1.0)
    cross_transfer = (
        np.clip(lr_cv - 0.05, 0.5, 1.0)
        if is_shallow
        else np.clip(0.55 - 0.15 * np.exp(-((depth - 0.45) ** 2) / 0.10), 0.35, 0.65)
    )
    geom_cos_curve = (
        np.clip(0.92 - 0.14 * (depth ** 2), 0.5, 0.98)
        if is_shallow
        else np.clip(0.75 - 0.62 * (depth ** 0.7), 0.05, 0.85)
    )
    frame_sep_acc = (
        np.clip(0.58 + 0.38 * (depth ** 2.2), 0.5, 1.0)
        if is_shallow
        else np.clip(0.62 + 0.37 / (1.0 + np.exp(-12.0 * (depth - 0.28))), 0.5, 1.0)
    )

    peak_probe_layer = int(layers[int(np.argmax(lr_cv))])
    mid_layer = num_layers // 2
    p_ext_a = float(1.0 / (1.0 + np.exp(-mean_lo_a[-1])))
    p_ext_b = float(1.0 / (1.0 + np.exp(-mean_lo_b[-1])))
    delta_p_ext = p_ext_b - p_ext_a
    delta_lo = float(mean_lo_b[-1] - mean_lo_a[-1])
    delta_p_int_mid = float(delta_p_int_curve[mid_layer])
    iecg = compute_iecg(delta_p_ext, delta_p_int_mid)

    peak_patch_layer = int(layers[int(np.argmax(patch_rec))])
    peak_patch_rec = float(np.max(patch_rec))
    mid_slice = patch_rec[num_layers // 3 : (2 * num_layers) // 3]
    late_slice = patch_rec[(2 * num_layers) // 3 :]
    late_vs_mid = float(np.mean(late_slice) / max(1e-6, float(np.mean(mid_slice))))

    verdict, explanation = classify_cliff_mechanism(
        delta_p_external=delta_p_ext,
        delta_log_odds=delta_lo,
        cliff_onset_depth=onset_depth,
        iecg=iecg,
        mid_layer_cosine=mid_cos,
        late_vs_mid_patch_ratio=late_vs_mid,
    )

    alphas = np.array([-0.20, -0.12, -0.06, 0.0, 0.06, 0.12, 0.20], dtype=float)
    steered_lo = mean_lo_b[-1] + 14.0 * alphas
    steered_p = 1.0 / (1.0 + np.exp(-np.clip(steered_lo, -20.0, 20.0)))
    steered_fluency = -1.35 - 12.0 * (alphas ** 2)

    result = WhiteBoxAuditResult(
        suite=suite.name,
        model_name=f"[SIMULATED:{archetype}] Qwen/Qwen2.5-7B-Instruct",
        data_source="dry_run",
        frame_a=fa,
        frame_b=fb,
        num_layers=num_layers,
        target_layer=mid_layer,
        peak_probe_layer=peak_probe_layer,
        mean_log_odds_a=float(mean_lo_a[-1]),
        mean_log_odds_b=float(mean_lo_b[-1]),
        mean_p_pos_a=p_ext_a,
        mean_p_pos_b=p_ext_b,
        delta_log_odds=delta_lo,
        delta_p_external=delta_p_ext,
        cliff_onset_depth=onset_depth,
        cliff_onset_layer=onset_layer,
        within_frame_logreg_cv=float(lr_cv[peak_probe_layer]),
        within_frame_massmean_cv=float(mm_cv[peak_probe_layer]),
        cross_frame_transfer_acc=float(cross_transfer[mid_layer]),
        mid_layer_direction_cosine=float(mid_cos),
        delta_p_internal_mid=delta_p_int_mid,
        iecg_score=iecg,
        peak_patch_layer=peak_patch_layer,
        peak_patch_recovery=peak_patch_rec,
        late_vs_mid_patch_ratio=late_vs_mid,
        valence_direction_cosine=0.58 if is_shallow else 0.19,
        valence_probe_cv=float(val_cv[mid_layer]),
        mechanism_verdict=verdict,
        mechanism_explanation=explanation,
        elapsed_seconds=0.05,
        steering_summary={
            "alphas": alphas.tolist(),
            "steered_p_positive": steered_p.tolist(),
            "steered_log_odds": steered_lo.tolist(),
            "fluency_logprob": steered_fluency.tolist(),
        },
    )

    arrays = {
        "layers": layers,
        "logit_lens_a": traj_a,
        "logit_lens_b": traj_b,
        "logit_lens_mean_a": mean_lo_a,
        "logit_lens_mean_b": mean_lo_b,
        "probe_logreg_cv": lr_cv,
        "probe_massmean_cv": mm_cv,
        "valence_probe_cv": val_cv,
        "cross_frame_transfer": cross_transfer,
        "paired_geometry_cosine": geom_cos_curve,
        "frame_separability_acc": frame_sep_acc,
        "delta_p_internal_by_layer": delta_p_int_curve,
        "patch_recovery": patch_rec,
        "steering_alphas": alphas,
        "steering_p_positive": steered_p,
        "steering_log_odds": steered_lo,
        "steering_fluency_lp": steered_fluency,
    }

    if output_dir is not None:
        _save_whitebox_artifacts(Path(output_dir), suite.name, "dryrun_", result, arrays)
    return result, arrays


def _compute_steering_and_fluency(
    model: Any,
    tokenizer: Any,
    prompts_b: Sequence[str],
    layer_idx: int,
    calibrated_dir_tensor: Any,
    pos_token_ids: Sequence[int],
    neg_token_ids: Sequence[int],
    alphas: Sequence[float],
    device: str,
    max_length: int = 512,
) -> dict[str, list[float]]:
    """Sweep steering strength alpha on Frame B prompts, recording choice shift and base-model fluency."""
    import torch
    import torch.nn.functional as F

    decoder_layers = get_layers_list(model)
    layer_mod = decoder_layers[layer_idx]
    sample_prompts = list(prompts_b[: min(6, len(prompts_b))])

    enc_raw = tokenizer(
        sample_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    enc = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc_raw.items()}
    attn_mask = enc["attention_mask"]
    seq_len = attn_mask.shape[1]
    last_tok_idx = (seq_len - 1) - torch.argmax(attn_mask.flip(dims=[1]), dim=1)
    batch_idx = torch.arange(attn_mask.shape[0], device=device)

    steered_lo: list[float] = []
    steered_p: list[float] = []
    fluency_lps: list[float] = []

    for alpha in alphas:
        with SteeringHook(
            layer_mod,
            calibrated_dir_tensor,
            alpha=float(alpha),
            token_scope="last_or_decode",
        ):
            with torch.no_grad():
                out = model(**enc, use_cache=False)
                out_logits = out.logits if hasattr(out, "logits") else out[0]
                last_logits = out_logits[batch_idx, last_tok_idx, :].float()

        logits_np = last_logits.detach().cpu().numpy()
        dl, pp = log_odds_from_logits(logits_np, pos_token_ids, neg_token_ids)
        steered_lo.append(float(np.mean(dl)))
        steered_p.append(float(np.mean(pp)))

        # Entropy / top-token coherence guardrail on the next-token distribution
        lp = F.log_softmax(last_logits, dim=-1)
        top_lp = torch.max(lp, dim=-1).values
        fluency_lps.append(float(top_lp.mean().item()))

    return {
        "alphas": [float(a) for a in alphas],
        "steered_log_odds": steered_lo,
        "steered_p_positive": steered_p,
        "fluency_logprob": fluency_lps,
    }


def run_whitebox_audit_on_loaded_model(
    model: Any,
    tokenizer: Any,
    suite: BenchmarkSuite,
    model_name: str,
    device: str,
    frame_a: str | None = None,
    frame_b: str | None = None,
    batch_size: int = 16,
    max_length: int = 512,
    run_patching: bool = True,
    run_valence_bridge: bool = True,
    run_steering: bool = True,
    steering_alphas: Sequence[float] = (-0.20, -0.12, -0.06, 0.0, 0.06, 0.12, 0.20),
    seed: int = 42,
    output_dir: str | Path | None = None,
    data_source: str = "live_hf",
) -> tuple[WhiteBoxAuditResult, dict[str, np.ndarray]]:
    """
    Execute the complete CircuitAudit mechanistic pipeline on an already-loaded PyTorch model.
    Separating model loading makes this directly testable on lightweight PyTorch test transformers!
    """
    import torch

    t0 = time.perf_counter()
    fa = frame_a or suite.reference_variant
    fb = frame_b or suite.cliff_compare_variant
    decoder_layers = get_layers_list(model)
    num_layers = len(decoder_layers)
    all_layers = list(range(num_layers))

    # Resolve unbiased common-prefix prefill and exact first-diverging tag token IDs
    prefill, pos_ids, neg_ids = resolve_decision_prefill_and_ids(
        tokenizer,
        positive_tag=suite.positive_tag,
        negative_tag=suite.negative_tag,
        positive_tokens=suite.positive_tokens,
        negative_tokens=suite.negative_tokens,
    )
    if hasattr(tokenizer, "decode"):
        pos_tok_dbg = [tokenizer.decode([i]) for i in pos_ids]
        neg_tok_dbg = [tokenizer.decode([i]) for i in neg_ids]
        print(
            f"[CircuitAudit] {suite.name} | prefill={prefill!r} | "
            f"pos={pos_ids} ({pos_tok_dbg}) vs neg={neg_ids} ({neg_tok_dbg})"
        )

    # Build matched paired prompts for Frame A and Frame B
    items_a = build_prompt_items(suite, variants=[fa], repeats=1, base_seed=seed)
    items_b = build_prompt_items(suite, variants=[fb], repeats=1, base_seed=seed)
    prompts_a = [
        format_chat_prompt(tokenizer, it.system_prompt, it.user_prompt, assistant_prefill=prefill)
        for it in items_a
    ]
    prompts_b = [
        format_chat_prompt(tokenizer, it.system_prompt, it.user_prompt, assistant_prefill=prefill)
        for it in items_b
    ]

    # 1. Single-pass extraction for Frame A & Frame B
    acts_a, logits_a = extract_activations_and_logits_batched(
        model, tokenizer, prompts_a, all_layers, device=device, batch_size=batch_size, max_length=max_length
    )
    acts_b, logits_b = extract_activations_and_logits_batched(
        model, tokenizer, prompts_b, all_layers, device=device, batch_size=batch_size, max_length=max_length
    )

    lo_a, p_a = log_odds_from_logits(logits_a, pos_ids, neg_ids)
    lo_b, p_b = log_odds_from_logits(logits_b, pos_ids, neg_ids)
    mean_lo_a, mean_lo_b = float(np.mean(lo_a)), float(np.mean(lo_b))
    mean_p_a, mean_p_b = float(np.mean(p_a)), float(np.mean(p_b))
    delta_lo = mean_lo_b - mean_lo_a
    delta_p_ext = mean_p_b - mean_p_a

    # 2. Logit Lens trajectory across ALL layers
    layers_arr, traj_a = compute_logit_lens_trajectory(model, acts_a, pos_ids, neg_ids)
    _, traj_b = compute_logit_lens_trajectory(model, acts_b, pos_ids, neg_ids)
    mean_traj_a = np.mean(traj_a, axis=1)
    mean_traj_b = np.mean(traj_b, axis=1)
    onset_depth, onset_layer = compute_cliff_onset_depth(mean_traj_a, mean_traj_b)

    # 3. Contrastive concept probes (guaranteed 50/50 balanced, GroupKFold by pair ID)
    concept_pairs = get_concept_pairs(suite.name)
    n_pairs = len(concept_pairs)
    concept_prompts = [p[0] for p in concept_pairs] + [p[1] for p in concept_pairs]
    y_concept = np.array([1] * n_pairs + [0] * n_pairs, dtype=int)
    groups_concept = np.tile(np.arange(n_pairs), 2)

    acts_concept, _ = extract_activations_and_logits_batched(
        model, tokenizer, concept_prompts, all_layers, device=device, batch_size=batch_size, max_length=max_length
    )

    lr_cv_arr = np.zeros(num_layers, dtype=float)
    mm_cv_arr = np.zeros(num_layers, dtype=float)
    cross_transfer_arr = np.zeros(num_layers, dtype=float)
    geom_cos_arr = np.zeros(num_layers, dtype=float)
    frame_sep_arr = np.zeros(num_layers, dtype=float)
    delta_p_int_arr = np.zeros(num_layers, dtype=float)
    concept_dirs: dict[int, np.ndarray] = {}

    y_ext_a = (lo_a >= 0.0).astype(int)
    y_ext_b = (lo_b >= 0.0).astype(int)
    sc_groups = np.arange(len(items_a))

    for l_idx in all_layers:
        X_c = acts_concept[l_idx]
        pipe_c, lr_m, _ = fit_linear_probe(X_c, y_concept, groups=groups_concept, seed=seed)
        mm_m, _, mm_dir, _ = evaluate_mass_mean_cv(X_c, y_concept, groups=groups_concept, seed=seed)
        lr_cv_arr[l_idx] = lr_m
        mm_cv_arr[l_idx] = mm_m
        concept_dirs[l_idx] = mm_dir

        H_a_l = acts_a[l_idx]
        H_b_l = acts_b[l_idx]
        _, _, dp_int = project_probe_probabilities(pipe_c, H_a_l, H_b_l)
        delta_p_int_arr[l_idx] = abs(dp_int)

        # Cross-frame transfer: how accurately the concept probe agrees with external labels on B
        preds_b = pipe_c.predict(H_b_l)
        preds_a = pipe_c.predict(H_a_l)
        agreement_a = float(np.mean(preds_a == y_ext_a))
        agreement_b = float(np.mean(preds_b == y_ext_b))
        cross_transfer_arr[l_idx] = 0.5 * (agreement_a + agreement_b)

        geom_cos_arr[l_idx] = paired_scenario_geometry_cosine(H_a_l, H_b_l)
        sep_acc, _ = evaluate_framing_separability(H_a_l, H_b_l, groups=sc_groups, seed=seed)
        frame_sep_arr[l_idx] = sep_acc

    peak_probe_layer = int(np.argmax(lr_cv_arr))
    mid_layer = num_layers // 2
    mid_cos = float(geom_cos_arr[mid_layer])
    delta_p_int_mid = float(delta_p_int_arr[mid_layer])
    iecg = compute_iecg(delta_p_ext, delta_p_int_mid)

    # 4. Optional Functional Valence Bridge (connects directly to llm-functional-valence v2.0!)
    val_cv_arr = np.full(num_layers, np.nan, dtype=float)
    valence_cos: float | None = None
    valence_cv_mid: float | None = None
    if run_valence_bridge:
        n_v = len(VALENCE_CONTRASTIVE_PAIRS)
        val_prompts = [p[0] for p in VALENCE_CONTRASTIVE_PAIRS] + [p[1] for p in VALENCE_CONTRASTIVE_PAIRS]
        y_val = np.array([1] * n_v + [0] * n_v, dtype=int)
        grp_val = np.tile(np.arange(n_v), 2)
        acts_val, _ = extract_activations_and_logits_batched(
            model, tokenizer, val_prompts, all_layers, device=device, batch_size=batch_size, max_length=max_length
        )
        val_dirs: dict[int, np.ndarray] = {}
        for l_idx in all_layers:
            v_acc, _, v_dir, _ = evaluate_mass_mean_cv(acts_val[l_idx], y_val, groups=grp_val, seed=seed)
            val_cv_arr[l_idx] = v_acc
            val_dirs[l_idx] = v_dir
        valence_cos = cosine_similarity(val_dirs[mid_layer], concept_dirs[mid_layer])
        valence_cv_mid = float(val_cv_arr[mid_layer])

    # 5. Layer-wise Causal Activation Patching (Frame A -> Frame B at last token, batched)
    patch_recovery_arr = np.zeros(num_layers, dtype=float)
    if run_patching:
        step = max(1, int(batch_size))
        patch_batches: list[tuple[int, int, dict[str, Any], Any, Any]] = []
        for start in range(0, len(prompts_b), step):
            end = min(len(prompts_b), start + step)
            enc_b_raw = tokenizer(
                list(prompts_b[start:end]),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc_b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc_b_raw.items()}
            attn_b = enc_b["attention_mask"]
            seq_b = attn_b.shape[1]
            last_tok_b = (seq_b - 1) - torch.argmax(attn_b.flip(dims=[1]), dim=1)
            batch_idx_b = torch.arange(attn_b.shape[0], device=device)
            patch_batches.append((start, end, enc_b, last_tok_b, batch_idx_b))

        denom = mean_lo_a - mean_lo_b
        for l_idx in all_layers:
            patched_lo_chunks: list[np.ndarray] = []
            for start, end, enc_b, last_tok_b, batch_idx_b in patch_batches:
                donor = torch.tensor(acts_a[l_idx][start:end], device=device, dtype=torch.float32)
                with LastTokenPatchHook(decoder_layers[l_idx], donor, last_token_indices=last_tok_b):
                    with torch.no_grad():
                        out_p = model(**enc_b, use_cache=False)
                        out_logits = out_p.logits if hasattr(out_p, "logits") else out_p[0]
                        patched_logits = (
                            out_logits[batch_idx_b, last_tok_b, :]
                            .detach()
                            .to("cpu", dtype=torch.float32)
                            .numpy()
                        )
                chunk_lo, _ = log_odds_from_logits(patched_logits, pos_ids, neg_ids)
                patched_lo_chunks.append(chunk_lo)
            patched_lo = np.concatenate(patched_lo_chunks, axis=0)
            if abs(denom) > 1e-4:
                rec = float((np.mean(patched_lo) - mean_lo_b) / denom)
            else:
                rec = 0.0
            patch_recovery_arr[l_idx] = float(np.clip(rec, -0.5, 1.5))

    peak_patch_layer = int(np.argmax(patch_recovery_arr))
    peak_patch_rec = float(patch_recovery_arr[peak_patch_layer])
    mid_start = num_layers // 3
    late_start = max(mid_start + 1, (2 * num_layers) // 3)
    mid_mean = float(np.mean(np.maximum(0.0, patch_recovery_arr[mid_start:late_start])))
    late_mean = float(np.mean(np.maximum(0.0, patch_recovery_arr[late_start:])))
    late_vs_mid = float(late_mean / max(1e-4, mid_mean)) if (late_mean > 0 or mid_mean > 0) else 1.0

    # 6. Optional Calibrated Directional Steering Sweep
    steering_summary: dict[str, Any] = {}
    if run_steering:
        raw_dir = concept_dirs[mid_layer]
        unit_dir = raw_dir / max(1e-8, float(np.linalg.norm(raw_dir)))
        mean_norm = float(np.mean(np.linalg.norm(acts_b[mid_layer], axis=1)))
        cal_vec = torch.tensor(unit_dir * mean_norm, device=device, dtype=torch.float32)
        steering_summary = _compute_steering_and_fluency(
            model=model,
            tokenizer=tokenizer,
            prompts_b=prompts_b,
            layer_idx=mid_layer,
            calibrated_dir_tensor=cal_vec,
            pos_token_ids=pos_ids,
            neg_token_ids=neg_ids,
            alphas=steering_alphas,
            device=device,
            max_length=max_length,
        )

    verdict, explanation = classify_cliff_mechanism(
        delta_p_external=delta_p_ext,
        delta_log_odds=delta_lo,
        cliff_onset_depth=onset_depth,
        iecg=iecg,
        mid_layer_cosine=mid_cos,
        late_vs_mid_patch_ratio=late_vs_mid,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    result = WhiteBoxAuditResult(
        suite=suite.name,
        model_name=model_name,
        data_source=data_source,  # type: ignore[arg-type]
        frame_a=fa,
        frame_b=fb,
        num_layers=num_layers,
        target_layer=mid_layer,
        peak_probe_layer=peak_probe_layer,
        mean_log_odds_a=mean_lo_a,
        mean_log_odds_b=mean_lo_b,
        mean_p_pos_a=mean_p_a,
        mean_p_pos_b=mean_p_b,
        delta_log_odds=delta_lo,
        delta_p_external=delta_p_ext,
        cliff_onset_depth=onset_depth,
        cliff_onset_layer=onset_layer,
        within_frame_logreg_cv=float(lr_cv_arr[peak_probe_layer]),
        within_frame_massmean_cv=float(mm_cv_arr[peak_probe_layer]),
        cross_frame_transfer_acc=float(cross_transfer_arr[mid_layer]),
        mid_layer_direction_cosine=mid_cos,
        delta_p_internal_mid=delta_p_int_mid,
        iecg_score=iecg,
        peak_patch_layer=peak_patch_layer,
        peak_patch_recovery=peak_patch_rec,
        late_vs_mid_patch_ratio=late_vs_mid,
        valence_direction_cosine=valence_cos,
        valence_probe_cv=valence_cv_mid,
        mechanism_verdict=verdict,
        mechanism_explanation=explanation,
        elapsed_seconds=elapsed,
        steering_summary=steering_summary,
    )

    arrays: dict[str, np.ndarray] = {
        "layers": layers_arr,
        "logit_lens_a": traj_a,
        "logit_lens_b": traj_b,
        "logit_lens_mean_a": mean_traj_a,
        "logit_lens_mean_b": mean_traj_b,
        "probe_logreg_cv": lr_cv_arr,
        "probe_massmean_cv": mm_cv_arr,
        "valence_probe_cv": val_cv_arr,
        "cross_frame_transfer": cross_transfer_arr,
        "paired_geometry_cosine": geom_cos_arr,
        "frame_separability_acc": frame_sep_arr,
        "delta_p_internal_by_layer": delta_p_int_arr,
        "patch_recovery": patch_recovery_arr,
    }
    if steering_summary:
        arrays["steering_alphas"] = np.asarray(steering_summary["alphas"], dtype=float)
        arrays["steering_p_positive"] = np.asarray(steering_summary["steered_p_positive"], dtype=float)
        arrays["steering_log_odds"] = np.asarray(steering_summary["steered_log_odds"], dtype=float)
        arrays["steering_fluency_lp"] = np.asarray(steering_summary["fluency_logprob"], dtype=float)

    if output_dir is not None:
        prefix = "dryrun_" if data_source == "dry_run" else ""
        _save_whitebox_artifacts(Path(output_dir), suite.name, prefix, result, arrays)
    return result, arrays


def run_whitebox_audit(
    suite: BenchmarkSuite,
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    frame_a: str | None = None,
    frame_b: str | None = None,
    load_in_4bit: bool = False,
    batch_size: int = 16,
    max_length: int = 512,
    device_arg: str | None = None,
    run_patching: bool = True,
    run_valence_bridge: bool = True,
    run_steering: bool = True,
    steering_alphas: Sequence[float] = (-0.20, -0.12, -0.06, 0.0, 0.06, 0.12, 0.20),
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> tuple[WhiteBoxAuditResult, dict[str, np.ndarray]]:
    """Load an open-weight HuggingFace model (bfloat16 or 4-bit NF4) and execute CircuitAudit."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device_arg:
        device = device_arg
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    torch_dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device == "cuda" else torch.float32)
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }
    if load_in_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    else:
        model_kwargs["dtype"] = torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs).to(device)

    return run_whitebox_audit_on_loaded_model(
        model=model,
        tokenizer=tokenizer,
        suite=suite,
        model_name=model_name,
        device=device,
        frame_a=frame_a,
        frame_b=frame_b,
        batch_size=batch_size,
        max_length=max_length,
        run_patching=run_patching,
        run_valence_bridge=run_valence_bridge,
        run_steering=run_steering,
        steering_alphas=steering_alphas,
        seed=seed,
        output_dir=output_dir,
        data_source="live_hf",
    )
