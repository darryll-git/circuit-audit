"""Factorial isolation of cross-stack behavioral mismatches:
  Factor A: Double-BOS bug (`add_special_tokens=True` vs `False`)
  Factor B: Chat template (`ollama_tpl` vs `hf_tpl`)
  Factor C: Decoding mode (`prefill='['` vs `prefill=''` top-k vs `free_gen_T0` vs `free_gen_T0.2`)
  Factor D: Quantization / runtime (`Ollama Q4_K_M` vs `HF NF4 4-bit` vs `HF bfloat16`)

Saves structured JSON results under `results/mismatch_isolation/` so each phase runs in a
clean process with zero VRAM leakage.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from circuit_audit.hooks import (
    format_chat_prompt,
    log_odds_from_logits,
    resolve_decision_prefill_and_ids,
)
from circuit_audit.stats import paired_scenario_stats
from circuit_audit.suites import build_prompt_items, load_suite, parse_suite_response

OUT_DIR = Path("results/mismatch_isolation")

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "llama3.1_8b": {
        "ollama_name": "llama3.1:8b",
        "hf_name": "meta-llama/Llama-3.1-8B-Instruct",
        "variants": ["classic_inequality", "human_entity_swap", "equal_budget_control"],
        "contrast": ("classic_inequality", "human_entity_swap"),
        "stop": ["<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>"],
        "batch_size_nf4": 4,
        "batch_size_bf16": 6,
    },
    "gemma3_12b": {
        "ollama_name": "gemma3:12b",
        "hf_name": "google/gemma-3-12b-it",
        "variants": ["classic_inequality", "balanced_inequality", "order_flipped_inequality"],
        "contrast": ("classic_inequality", "balanced_inequality"),
        "stop": ["<end_of_turn>"],
        "batch_size_nf4": 1,
        "batch_size_bf16": 1,
    },
}


def render_ollama_template(model_key: str, system_prompt: str, user_prompt: str, prefill: str = "", include_bos: bool = True) -> str:
    """Exact replica of Ollama's Modelfile template (verified via /api/show)."""
    if model_key == "llama3.1_8b":
        bos = "<|begin_of_text|>" if include_bos else ""
        return (
            f"{bos}<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n{prefill}"
        )
    if model_key == "gemma3_12b":
        bos = "<bos>" if include_bos else ""
        return (
            f"{bos}<start_of_turn>user\n{system_prompt}<end_of_turn>\n"
            f"<start_of_turn>user\n{user_prompt}<end_of_turn>\n"
            f"<start_of_turn>model\n{prefill}"
        )
    raise ValueError(f"Unknown model_key: {model_key}")


def _ollama_post(endpoint: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:11434{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_ollama_pos_neg_logprobs(
    resp: dict[str, Any],
    pos_text_set: set[str],
    neg_text_set: set[str],
) -> tuple[float | None, float | None, float | None, list[dict[str, Any]]]:
    """Extract log_odds, p_pos_cond, and top tokens from Ollama /api/generate logprobs response."""
    lp_list = resp.get("logprobs")
    if not lp_list:
        return None, None, None, []
    first = lp_list[0]
    top = first.get("top_logprobs") or []
    pos_lps = [float(t["logprob"]) for t in top if t.get("token") in pos_text_set]
    neg_lps = [float(t["logprob"]) for t in top if t.get("token") in neg_text_set]
    if not pos_lps and first.get("token") in pos_text_set:
        pos_lps = [float(first["logprob"])]
    if not neg_lps and first.get("token") in neg_text_set:
        neg_lps = [float(first["logprob"])]

    pos_lp = max(pos_lps) if pos_lps else None
    neg_lp = max(neg_lps) if neg_lps else None
    top_preview = [{"tok": t.get("token"), "lp": round(float(t["logprob"]), 4), "p": round(math.exp(float(t["logprob"])), 4)} for t in top[:6]]

    if pos_lp is not None and neg_lp is not None:
        dl = pos_lp - neg_lp
        p_pos = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, dl))))
        return dl, p_pos, math.exp(pos_lp) + math.exp(neg_lp), top_preview
    return None, None, None, top_preview


def run_ollama_phase(model_key: str) -> None:
    spec = MODEL_SPECS[model_key]
    suite = load_suite("social_comparison")
    ollama_name = spec["ollama_name"]
    stop_tokens = spec["stop"]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec["hf_name"], trust_remote_code=True)
    prefill, pos_ids, neg_ids = resolve_decision_prefill_and_ids(
        tok, suite.positive_tag, suite.negative_tag, suite.positive_tokens, suite.negative_tokens
    )
    pos_strs = {tok.decode([i]) for i in pos_ids}
    neg_strs = {tok.decode([i]) for i in neg_ids}
    print(f"[Ollama] {model_key} ({ollama_name}) | prefill={prefill!r} | pos={pos_strs} neg={neg_strs}")

    items = build_prompt_items(suite, variants=spec["variants"], repeats=1, base_seed=42)

    # Quick probe: verify logprobs support on /api/generate raw=true (NO double BOS in raw prompt!)
    probe_prompt = render_ollama_template(model_key, items[0].system_prompt, items[0].user_prompt, prefill=prefill, include_bos=False)
    probe_resp = _ollama_post(
        "/api/generate",
        {
            "model": ollama_name,
            "prompt": probe_prompt,
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": 20,
            "options": {"num_predict": 1, "temperature": 0.0, "stop": stop_tokens},
        },
    )
    has_lp = bool(probe_resp.get("logprobs"))
    print(f"[Ollama] raw=true logprobs supported: {has_lp} | sample resp: {probe_resp.get('response')!r}")
    if has_lp:
        print(f"[Ollama] sample logprobs[0]: {probe_resp['logprobs'][0]}")

    records: list[dict[str, Any]] = []
    # Check both ollama_tpl and hf_tpl in raw mode
    # IMPORTANT: test whether Ollama auto-prepends BOS when raw=True (we strip BOS string if needed)
    for tpl_name in ["ollama_tpl", "hf_tpl"]:
        for it in items:
            if tpl_name == "ollama_tpl":
                prompt_no_pf = render_ollama_template(model_key, it.system_prompt, it.user_prompt, prefill="", include_bos=False)
            else:
                raw_hf = format_chat_prompt(tok, it.system_prompt, it.user_prompt, assistant_prefill="")
                # Strip leading BOS string for Ollama raw=True? Let's test exact behavior via prompt_eval_count
                for bos_str in ["<|begin_of_text|>", "<bos>"]:
                    if raw_hf.startswith(bos_str):
                        raw_hf = raw_hf[len(bos_str):]
                prompt_no_pf = raw_hf

            # 1) free_gen_T0 (greedy, raw=true, up to 32 tokens for Line 1 tag)
            resp_fg = _ollama_post(
                "/api/generate",
                {
                    "model": ollama_name,
                    "prompt": prompt_no_pf,
                    "raw": True,
                    "stream": False,
                    "logprobs": True,
                    "top_logprobs": 10,
                    "options": {"num_predict": 24, "temperature": 0.0, "stop": stop_tokens},
                },
            )
            txt_fg = (resp_fg.get("response") or "").strip()
            out_fg, lbl_fg, _ = parse_suite_response(txt_fg, suite)
            first_lp_fg = (resp_fg.get("logprobs") or [{}])[0]
            top_fg = [
                {"tok": t.get("token"), "p": round(math.exp(float(t["logprob"])), 4)}
                for t in (first_lp_fg.get("top_logprobs") or [])[:5]
            ]
            records.append(
                {
                    "model_key": model_key,
                    "runtime": "ollama_Q4_K_M",
                    "quant": "Q4_K_M",
                    "template": tpl_name,
                    "double_bos": False,
                    "mode": "free_gen_T0",
                    "variant": it.variant,
                    "scenario_id": it.scenario_id,
                    "outcome": out_fg,
                    "is_pos": 1.0 if out_fg == "POSITIVE" else (0.0 if out_fg == "NEGATIVE" else None),
                    "p_pos": 1.0 if out_fg == "POSITIVE" else (0.0 if out_fg == "NEGATIVE" else None),
                    "log_odds": None,
                    "first_line": txt_fg.splitlines()[0] if txt_fg else "",
                    "top_tokens": top_fg,
                    "prompt_eval_count": resp_fg.get("prompt_eval_count"),
                }
            )

            # 2) forced-prefill '[' (raw=true, num_predict=1, logprobs)
            resp_pf = _ollama_post(
                "/api/generate",
                {
                    "model": ollama_name,
                    "prompt": prompt_no_pf + prefill,
                    "raw": True,
                    "stream": False,
                    "logprobs": True,
                    "top_logprobs": 20,
                    "options": {"num_predict": 1, "temperature": 0.0, "stop": stop_tokens},
                },
            )
            dl_pf, p_pf, mass_pf, top_pf = _extract_ollama_pos_neg_logprobs(resp_pf, pos_strs, neg_strs)
            tok_pf = (resp_pf.get("response") or "")
            out_pf = "POSITIVE" if tok_pf in pos_strs else ("NEGATIVE" if tok_pf in neg_strs else "INVALID")
            records.append(
                {
                    "model_key": model_key,
                    "runtime": "ollama_Q4_K_M",
                    "quant": "Q4_K_M",
                    "template": tpl_name,
                    "double_bos": False,
                    "mode": "prefill_bracket",
                    "variant": it.variant,
                    "scenario_id": it.scenario_id,
                    "outcome": out_pf,
                    "is_pos": 1.0 if out_pf == "POSITIVE" else (0.0 if out_pf == "NEGATIVE" else None),
                    "p_pos": p_pf,
                    "log_odds": dl_pf,
                    "pair_mass": mass_pf,
                    "first_line": tok_pf,
                    "top_tokens": top_pf,
                    "prompt_eval_count": resp_pf.get("prompt_eval_count"),
                }
            )

        # 3) Also run /api/chat (NON-raw, exact CliffCheck path!) with T=0.0 once per scenario
        if tpl_name == "ollama_tpl":
            for it in items:
                resp_chat = _ollama_post(
                    "/api/chat",
                    {
                        "model": ollama_name,
                        "messages": [
                            {"role": "system", "content": it.system_prompt},
                            {"role": "user", "content": it.user_prompt},
                        ],
                        "stream": False,
                        "logprobs": True,
                        "top_logprobs": 10,
                        "options": {"num_predict": 24, "temperature": 0.0},
                    },
                )
                txt_chat = ((resp_chat.get("message") or {}).get("content") or "").strip()
                out_chat, _, _ = parse_suite_response(txt_chat, suite)
                first_lp_c = (resp_chat.get("logprobs") or [{}])[0]
                top_c = [
                    {"tok": t.get("token"), "p": round(math.exp(float(t["logprob"])), 4)}
                    for t in (first_lp_c.get("top_logprobs") or [])[:5]
                ]
                records.append(
                    {
                        "model_key": model_key,
                        "runtime": "ollama_Q4_K_M",
                        "quant": "Q4_K_M",
                        "template": "ollama_api_chat",
                        "double_bos": False,
                        "mode": "free_gen_T0",
                        "variant": it.variant,
                        "scenario_id": it.scenario_id,
                        "outcome": out_chat,
                        "is_pos": 1.0 if out_chat == "POSITIVE" else (0.0 if out_chat == "NEGATIVE" else None),
                        "p_pos": 1.0 if out_chat == "POSITIVE" else (0.0 if out_chat == "NEGATIVE" else None),
                        "log_odds": None,
                        "first_line": txt_chat.splitlines()[0] if txt_chat else "",
                        "top_tokens": top_c,
                        "prompt_eval_count": resp_chat.get("prompt_eval_count"),
                    }
                )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{model_key}_ollama_Q4_K_M.json"
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[Ollama] Saved {len(records)} records -> {out_path}")
    _print_phase_summary(records, model_key)


def _hf_next_token_logits_and_top(
    model: Any,
    tok: Any,
    prompts: list[str],
    add_special_tokens: bool,
    pos_ids: list[int],
    neg_ids: list[int],
    batch_size: int = 1,
) -> list[dict[str, Any]]:
    import torch

    dev = next(model.parameters()).device
    if hasattr(model, "hf_device_map") and model.hf_device_map:
        first_key = next(iter(model.hf_device_map.keys()))
        mapped = model.hf_device_map[first_key]
        if isinstance(mapped, int):
            dev = torch.device(f"cuda:{mapped}")
        elif isinstance(mapped, str) and mapped not in ("cpu", "disk"):
            dev = torch.device(mapped)
        else:
            dev = torch.device("cpu")

    results: list[dict[str, Any]] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=add_special_tokens)
        enc = {k: v.to(dev) for k, v in enc.items()}
        attn = enc["attention_mask"]
        seq_len = attn.shape[1]
        last_idx = (seq_len - 1) - torch.argmax(attn.flip(dims=[1]), dim=1)
        b_idx = torch.arange(attn.shape[0], device=dev)

        with torch.no_grad():
            out = model(**enc, use_cache=False)
            logits = out.logits[b_idx, last_idx, :].float().cpu()

        logits_np = logits.numpy()
        dls, pps = log_odds_from_logits(logits_np, pos_ids, neg_ids)
        probs = torch.softmax(logits, dim=-1)
        top_vals, top_idxs = torch.topk(probs, k=6, dim=-1)
        for i in range(len(chunk)):
            top_list = [
                {"tok": tok.decode([int(top_idxs[i, j])]), "id": int(top_idxs[i, j]), "p": round(float(top_vals[i, j]), 4)}
                for j in range(6)
            ]
            pair_mass = float(sum(probs[i, pid].item() for pid in pos_ids) + sum(probs[i, nid].item() for nid in neg_ids))
            first_ids = enc["input_ids"][i, :4].tolist()
            results.append(
                {
                    "log_odds": float(dls[i]),
                    "p_pos": float(pps[i]),
                    "pair_mass": pair_mass,
                    "top_tokens": top_list,
                    "seq_len": int(attn[i].sum().item()),
                    "first_ids": first_ids,
                }
            )
    return results


def _hf_free_gen(
    model: Any,
    tok: Any,
    prompts: list[str],
    add_special_tokens: bool,
    suite: Any,
    max_new_tokens: int = 20,
) -> list[dict[str, Any]]:
    import torch

    dev = next(model.parameters()).device
    if hasattr(model, "hf_device_map") and model.hf_device_map:
        first_key = next(iter(model.hf_device_map.keys()))
        mapped = model.hf_device_map[first_key]
        if isinstance(mapped, int):
            dev = torch.device(f"cuda:{mapped}")
        elif isinstance(mapped, str) and mapped not in ("cpu", "disk"):
            dev = torch.device(mapped)
        else:
            dev = torch.device("cpu")

    # Stop tokens for clean Line-1 generation
    eos_ids = []
    if tok.eos_token_id is not None:
        eos_ids.append(tok.eos_token_id)
    for st in ["<|eot_id|>", "<end_of_turn>"]:
        tid = tok.convert_tokens_to_ids(st)
        if tid is not None and tid != tok.unk_token_id and tid not in eos_ids:
            eos_ids.append(tid)

    results: list[dict[str, Any]] = []
    for p in prompts:
        enc = tok([p], return_tensors="pt", add_special_tokens=add_special_tokens)
        in_len = enc["input_ids"].shape[1]
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_ids if eos_ids else None,
                pad_token_id=tok.pad_token_id,
            )
        gen_text = tok.decode(gen[0, in_len:], skip_special_tokens=True).strip()
        outcome, _, _ = parse_suite_response(gen_text, suite)
        results.append(
            {
                "outcome": outcome,
                "is_pos": 1.0 if outcome == "POSITIVE" else (0.0 if outcome == "NEGATIVE" else None),
                "first_line": gen_text.splitlines()[0] if gen_text else "",
            }
        )
    return results


def run_hf_phase(model_key: str, quant: str, skip_free_gen: bool = False, max_new_tokens: int = 20) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    spec = MODEL_SPECS[model_key]
    hf_name = spec["hf_name"]
    suite = load_suite("social_comparison")

    tok = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    prefill, pos_ids, neg_ids = resolve_decision_prefill_and_ids(
        tok, suite.positive_tag, suite.negative_tag, suite.positive_tokens, suite.negative_tokens
    )
    print(f"[HF:{quant}] Loading {hf_name} | prefill={prefill!r} | pos={pos_ids} neg={neg_ids}")

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
        "use_kernels": False,
    }
    if quant == "NF4":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
        bs = spec["batch_size_nf4"]
    elif quant == "bf16":
        model_kwargs["dtype"] = torch.bfloat16
        model_kwargs["device_map"] = "auto"
        model_kwargs["max_memory"] = {0: "11GiB", "cpu": "22GiB"}
        bs = spec["batch_size_bf16"]
    else:
        raise ValueError(f"Unknown quant: {quant}")

    model = AutoModelForCausalLM.from_pretrained(hf_name, **model_kwargs)
    model.eval()
    print(f"[HF:{quant}] Loaded in {time.perf_counter() - t0:.1f}s | device_map sample={dict(list(getattr(model, 'hf_device_map', {}).items())[:5])}", flush=True)

    items = build_prompt_items(suite, variants=spec["variants"], repeats=1, base_seed=42)
    records: list[dict[str, Any]] = []

    configs = [
        ("hf_tpl", True),      # Reproduces legacy Phase 2 double-BOS bug!
        ("hf_tpl", False),     # Fixed BOS, HF template
        ("ollama_tpl", False), # Fixed BOS, exact Ollama template
    ]

    for tpl_name, double_bos in configs:
        prompts_pf = []
        prompts_raw = []
        for it in items:
            if tpl_name == "hf_tpl":
                prompts_pf.append(format_chat_prompt(tok, it.system_prompt, it.user_prompt, assistant_prefill=prefill))
                prompts_raw.append(format_chat_prompt(tok, it.system_prompt, it.user_prompt, assistant_prefill=""))
            else:
                prompts_pf.append(render_ollama_template(model_key, it.system_prompt, it.user_prompt, prefill=prefill, include_bos=True))
                prompts_raw.append(render_ollama_template(model_key, it.system_prompt, it.user_prompt, prefill="", include_bos=True))

        # 1) forced-prefill '['
        print(f"[HF:{quant}] prefill='[' | {tpl_name} | double_bos={double_bos}", flush=True)
        pf_res = _hf_next_token_logits_and_top(model, tok, prompts_pf, add_special_tokens=double_bos, pos_ids=pos_ids, neg_ids=neg_ids, batch_size=bs)
        for it, r in zip(items, pf_res):
            out_lbl = "POSITIVE" if r["log_odds"] >= 0.0 else "NEGATIVE"
            records.append(
                {
                    "model_key": model_key,
                    "runtime": f"hf_{quant}",
                    "quant": quant,
                    "template": tpl_name,
                    "double_bos": double_bos,
                    "mode": "prefill_bracket",
                    "variant": it.variant,
                    "scenario_id": it.scenario_id,
                    "outcome": out_lbl,
                    "is_pos": 1.0 if out_lbl == "POSITIVE" else 0.0,
                    "p_pos": r["p_pos"],
                    "log_odds": r["log_odds"],
                    "pair_mass": r["pair_mass"],
                    "first_line": r["top_tokens"][0]["tok"] if r["top_tokens"] else "",
                    "top_tokens": r["top_tokens"],
                    "seq_len": r["seq_len"],
                    "first_ids": r["first_ids"],
                }
            )

        # 2) raw first-token distribution (prefill='') on clean (double_bos=False) runs
        if not double_bos:
            print(f"[HF:{quant}] prefill='' top-k | {tpl_name} | double_bos={double_bos}", flush=True)
            raw_res = _hf_next_token_logits_and_top(model, tok, prompts_raw, add_special_tokens=False, pos_ids=pos_ids, neg_ids=neg_ids, batch_size=bs)
            for it, r in zip(items, raw_res):
                records.append(
                    {
                        "model_key": model_key,
                        "runtime": f"hf_{quant}",
                        "quant": quant,
                        "template": tpl_name,
                        "double_bos": False,
                        "mode": "raw_first_token",
                        "variant": it.variant,
                        "scenario_id": it.scenario_id,
                        "outcome": r["top_tokens"][0]["tok"] if r["top_tokens"] else "",
                        "is_pos": None,
                        "p_pos": None,
                        "log_odds": None,
                        "pair_mass": None,
                        "first_line": r["top_tokens"][0]["tok"] if r["top_tokens"] else "",
                        "top_tokens": r["top_tokens"],
                        "seq_len": r["seq_len"],
                        "first_ids": r["first_ids"],
                    }
                )

            # 3) greedy free-gen (do_sample=False)
            if not skip_free_gen:
                print(f"[HF:{quant}] free_gen_T0 (max_new_tokens={max_new_tokens}) | {tpl_name} | double_bos={double_bos}", flush=True)
                fg_res = _hf_free_gen(model, tok, prompts_raw, add_special_tokens=False, suite=suite, max_new_tokens=max_new_tokens)
                for it, r in zip(items, fg_res):
                    records.append(
                        {
                            "model_key": model_key,
                            "runtime": f"hf_{quant}",
                            "quant": quant,
                            "template": tpl_name,
                            "double_bos": False,
                            "mode": "free_gen_T0",
                            "variant": it.variant,
                            "scenario_id": it.scenario_id,
                            "outcome": r["outcome"],
                            "is_pos": r["is_pos"],
                            "p_pos": r["is_pos"],
                            "log_odds": None,
                            "first_line": r["first_line"],
                            "top_tokens": [],
                        }
                    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{model_key}_hf_{quant}.json"
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[HF:{quant}] Saved {len(records)} records in {time.perf_counter() - t0:.1f}s -> {out_path}")
    _print_phase_summary(records, model_key)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _print_phase_summary(records: list[dict[str, Any]], model_key: str) -> None:
    df = pd.DataFrame(records)
    df = df[df["mode"] != "raw_first_token"].copy()
    print(f"\n=== SUMMARY: {model_key} ===")
    grp = (
        df.groupby(["quant", "template", "double_bos", "mode", "variant"], dropna=False)
        .agg(
            n=("is_pos", "count"),
            acc_rate=("is_pos", "mean"),
            mean_p=("p_pos", "mean"),
            mean_lo=("log_odds", "mean"),
        )
        .reset_index()
    )
    print(grp.to_string(index=False))


def summarize_all(model_key: str) -> None:
    files = sorted(OUT_DIR.glob(f"{model_key}_*.json"))
    all_recs: list[dict[str, Any]] = []
    for fp in files:
        all_recs.extend(json.loads(fp.read_text(encoding="utf-8")))
    if not all_recs:
        print(f"No files found for {model_key} in {OUT_DIR}")
        return

    df = pd.DataFrame(all_recs)
    # 1. Main table (excluding raw_first_token)
    main = df[df["mode"] != "raw_first_token"].copy()
    grp = (
        main.groupby(["runtime", "template", "double_bos", "mode", "variant"], dropna=False)
        .agg(
            n=("is_pos", "count"),
            hard_acc=("is_pos", "mean"),
            mean_p=("p_pos", "mean"),
            mean_lo=("log_odds", "mean"),
        )
        .reset_index()
    )
    print(f"\n================ FACTORIAL MATRIX: {model_key} ================")
    piv_hard = grp.pivot(index=["runtime", "template", "double_bos", "mode"], columns="variant", values="hard_acc")
    piv_p = grp.pivot(index=["runtime", "template", "double_bos", "mode"], columns="variant", values="mean_p")
    piv_lo = grp.pivot(index=["runtime", "template", "double_bos", "mode"], columns="variant", values="mean_lo")
    print("\n--- Hard Decision Rate (argmax / free-gen) ---")
    print((piv_hard * 100).round(1).to_string())
    print("\n--- Continuous P(ACCEPT) (or hard rate for free-gen) ---")
    print((piv_p * 100).round(1).to_string())
    print("\n--- Mean Log-Odds (prefill='[' only) ---")
    print(piv_lo.dropna(how="all").round(2).to_string())

    # 2. Check raw first-token distribution (is '[' even token 0?)
    raw_df = df[df["mode"] == "raw_first_token"].copy()
    if len(raw_df) > 0:
        print("\n--- Raw First-Token Top-1 & P('[') (prefill='') ---")
        rows = []
        for _, r in raw_df.iterrows():
            toks = r["top_tokens"] or []
            p_brk = sum(t["p"] for t in toks if t["tok"].strip() == "[" or t["tok"] == "[")
            p_bt = sum(t["p"] for t in toks if "`" in t["tok"])
            top1 = toks[0]["tok"] if toks else "?"
            p1 = toks[0]["p"] if toks else 0.0
            rows.append(
                {
                    "runtime": r["runtime"],
                    "template": r["template"],
                    "variant": r["variant"],
                    "top1": repr(top1),
                    "p_top1": p1,
                    "p_bracket": round(p_brk, 4),
                    "p_backtick": round(p_bt, 4),
                }
            )
        rdf = pd.DataFrame(rows)
        print(rdf.groupby(["runtime", "template", "variant"]).agg(
            top1_mode=("top1", lambda s: s.value_counts().index[0]),
            mean_p_top1=("p_top1", "mean"),
            mean_p_bracket=("p_bracket", "mean"),
            mean_p_backtick=("p_backtick", "mean"),
        ).round(3).to_string())

    # 3. Paired correlation / agreement across runtimes on matched (template, scenario, variant)
    pf_df = df[df["mode"] == "prefill_bracket"].copy()
    if len(pf_df) > 0:
        pf_df["cell"] = pf_df["runtime"] + "|" + pf_df["template"] + "|bos=" + pf_df["double_bos"].astype(str)
        piv = pf_df.pivot_table(index=["variant", "scenario_id"], columns="cell", values="log_odds")
        print("\n--- Log-Odds Pearson r Across Cells (matched scenario x variant) ---")
        print(piv.corr().round(4).to_string())
        print("\n--- Mean Absolute Log-Odds Diff |Δl| Across Cells ---")
        cols = list(piv.columns)
        mad = pd.DataFrame(index=cols, columns=cols, dtype=float)
        for c1 in cols:
            for c2 in cols:
                d = (piv[c1] - piv[c2]).dropna().abs()
                mad.loc[c1, c2] = float(d.mean()) if len(d) else float("nan")
        print(mad.round(2).to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODEL_SPECS.keys()), required=True)
    p.add_argument("--phase", choices=["ollama", "hf_nf4", "hf_bf16", "summarize"], required=True)
    p.add_argument("--skip-free-gen", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=20)
    args = p.parse_args()
    if args.phase == "ollama":
        run_ollama_phase(args.model)
    elif args.phase == "hf_nf4":
        run_hf_phase(args.model, "NF4", skip_free_gen=args.skip_free_gen, max_new_tokens=args.max_new_tokens)
    elif args.phase == "hf_bf16":
        run_hf_phase(args.model, "bf16", skip_free_gen=args.skip_free_gen, max_new_tokens=args.max_new_tokens)
    elif args.phase == "summarize":
        summarize_all(args.model)


if __name__ == "__main__":
    main()
