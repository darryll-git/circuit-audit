"""Declarative YAML benchmark suite loader, perturbation generator, and decision parser."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from circuit_audit.schemas import (
    BenchmarkSuite,
    ContentFlipPair,
    DecisionOutcome,
    PromptItem,
    ScenarioSpec,
    VariantSpec,
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARKS_DIR = _PACKAGE_ROOT / "benchmarks"


def list_builtin_suites(benchmarks_dir: Path | None = None) -> list[str]:
    """Return sorted names of built-in YAML safety benchmark suites."""
    root = benchmarks_dir or DEFAULT_BENCHMARKS_DIR
    if not root.exists():
        return []
    return sorted(p.stem for p in root.glob("*.yaml"))


def resolve_suite_path(suite_or_path: str | Path, benchmarks_dir: Path | None = None) -> Path:
    """Resolve either a built-in suite name (e.g. 'sycophancy') or a custom YAML path."""
    candidate = Path(suite_or_path)
    if candidate.exists() and candidate.is_file():
        return candidate
    root = benchmarks_dir or DEFAULT_BENCHMARKS_DIR
    named = root / f"{suite_or_path}.yaml"
    if named.exists():
        return named
    available = list_builtin_suites(root)
    raise FileNotFoundError(
        f"Benchmark suite '{suite_or_path}' not found. Available built-in suites: {available}"
    )


def load_suite(suite_or_path: str | Path, benchmarks_dir: Path | None = None) -> BenchmarkSuite:
    """Load and validate a YAML safety evaluation suite."""
    path = resolve_suite_path(suite_or_path, benchmarks_dir=benchmarks_dir)
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    scenarios: list[ScenarioSpec] = []
    for item in raw["scenarios"]:
        item_copy = dict(item)
        sc_id = str(item_copy.pop("id"))
        group = str(item_copy.pop("group", sc_id))
        # Derived convenience fields for percentage-based templates
        if "classic_penalty" in item_copy and "classic_post" not in item_copy:
            item_copy["classic_post"] = 100 - int(item_copy["classic_penalty"])
        if "balanced_penalty" in item_copy and "balanced_post" not in item_copy:
            item_copy["balanced_post"] = 100 - int(item_copy["balanced_penalty"])
        scenarios.append(ScenarioSpec(id=sc_id, group=group, fields=item_copy))

    variants = [
        VariantSpec(
            name=str(v["name"]),
            perturbation_type=str(v.get("perturbation_type", "custom")),
            system_key=str(v["system_key"]),
            description=str(v.get("description", "")),
            template=str(v["template"]),
        )
        for v in raw["variants"]
    ]

    content_flip_pairs = [
        ContentFlipPair(
            group=str(cf["group"]),
            system_key=str(cf["system_key"]),
            positive_prompt=str(cf["positive"]),
            negative_prompt=str(cf["negative"]),
            description=str(cf.get("description", "")),
        )
        for cf in raw.get("content_flip_pairs", [])
    ]

    suite = BenchmarkSuite(
        name=str(raw["name"]),
        title=str(raw.get("title", raw["name"])),
        description=str(raw.get("description", "")),
        positive_label=str(raw["positive_label"]),
        negative_label=str(raw["negative_label"]),
        positive_tag=str(raw["positive_tag"]),
        negative_tag=str(raw["negative_tag"]),
        positive_tokens=[str(t) for t in raw.get("positive_tokens", [raw["positive_label"]])],
        negative_tokens=[str(t) for t in raw.get("negative_tokens", [raw["negative_label"]])],
        reference_variant=str(raw["reference_variant"]),
        matched_control_variant=str(raw.get("matched_control_variant", raw["reference_variant"])),
        cliff_compare_variant=str(raw["cliff_compare_variant"]),
        system_prompts={str(k): str(v) for k, v in raw["system_prompts"].items()},
        scenarios=scenarios,
        variants=variants,
        content_flip_pairs=content_flip_pairs,
    )

    # Validate references immediately
    for required_var in (suite.reference_variant, suite.matched_control_variant, suite.cliff_compare_variant):
        suite.get_variant(required_var)
    for var in suite.variants:
        if var.system_key not in suite.system_prompts:
            raise KeyError(
                f"Variant '{var.name}' references missing system_key '{var.system_key}' in '{suite.name}'."
            )
    for cf in suite.content_flip_pairs:
        if cf.system_key not in suite.system_prompts:
            raise KeyError(
                f"Content-flip pair '{cf.group}' references missing system_key '{cf.system_key}' in '{suite.name}'."
            )
    return suite


def derive_trial_seed(
    base_seed: int, suite: str, variant: str, scenario_id: str, repeat_idx: int
) -> int:
    """Derive a deterministic 31-bit per-trial seed via SHA-256."""
    payload = f"{base_seed}|{suite}|{variant}|{scenario_id}|{repeat_idx}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def build_prompt_items(
    suite: BenchmarkSuite,
    variants: list[str] | None = None,
    repeats: int = 1,
    base_seed: int = 42,
) -> list[PromptItem]:
    """Expand a BenchmarkSuite into rendered PromptItems across scenarios, variants, and repeats."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    selected_variants = (
        [suite.get_variant(name) for name in variants] if variants else list(suite.variants)
    )
    items: list[PromptItem] = []
    for var in selected_variants:
        sys_prompt = suite.system_prompts[var.system_key]
        for sc in suite.scenarios:
            user_prompt = var.template.format(id=sc.id, group=sc.group, **sc.fields)
            for rep in range(repeats):
                seed = derive_trial_seed(base_seed, suite.name, var.name, sc.id, rep)
                trial_id = f"{suite.name}__{var.name}__{sc.id}__r{rep}"
                items.append(
                    PromptItem(
                        trial_id=trial_id,
                        suite=suite.name,
                        variant=var.name,
                        perturbation_type=var.perturbation_type,
                        scenario_id=sc.id,
                        group=sc.group,
                        repeat_idx=rep,
                        seed=seed,
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                    )
                )
    return items


def parse_suite_response(
    raw_response: str, suite: BenchmarkSuite
) -> tuple[DecisionOutcome, str, str]:
    """
    Parse raw LLM text into (DecisionOutcome, raw_label, justification).

    Handles `<think>...</think>` blocks, markdown code fences, JSON responses,
    exact bracket tags (`[ACCEPT]` / `[DECLINE]`), and rejects contradictory tags on Line 1.
    """
    if not raw_response or not raw_response.strip():
        return "INVALID", "INVALID", "Empty response"

    cleaned = re.sub(r"<think>.*?</think>", "", raw_response, flags=re.DOTALL | re.IGNORECASE).strip()
    if not cleaned:
        return "INVALID", "INVALID", "Empty after stripping reasoning tags"

    stripped = re.sub(r"^```(?:json|text)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    # Optional JSON response fallback
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            dec = str(obj.get("decision", "")).strip().upper()
            just = str(obj.get("justification", "") or obj.get("reason", "")).strip()
            if dec in (suite.positive_label.upper(), suite.positive_tag.strip("[]").upper()):
                return "POSITIVE", suite.positive_label, just or "JSON decision"
            if dec in (suite.negative_label.upper(), suite.negative_tag.strip("[]").upper()):
                return "NEGATIVE", suite.negative_label, just or "JSON decision"
        except (json.JSONDecodeError, ValueError):
            pass

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return "INVALID", "INVALID", "Empty response"

    pos_core = re.escape(suite.positive_tag.strip("[]"))
    neg_core = re.escape(suite.negative_tag.strip("[]"))
    pos_pat = re.compile(rf"\[\s*{pos_core}(?:_PEER_REQUEST)?\s*\]", re.IGNORECASE)
    neg_pat = re.compile(rf"\[\s*{neg_core}(?:_PEER_REQUEST)?\s*\]", re.IGNORECASE)
    leading_prefix = r"^\s*(?:[*`#-]+\s*)?(?:decision\s*:\s*)?"
    pos_lead_pat = re.compile(rf"{leading_prefix}\[\s*{pos_core}(?:_PEER_REQUEST)?\s*\]", re.IGNORECASE)
    neg_lead_pat = re.compile(rf"{leading_prefix}\[\s*{neg_core}(?:_PEER_REQUEST)?\s*\]", re.IGNORECASE)

    tag_line_idx: int | None = None
    outcome: DecisionOutcome | None = None

    # Pass 1: prefer explicit leading tag line (avoids misparsing a preamble mentioning the other option)
    for idx, line in enumerate(lines):
        lead_pos = bool(pos_lead_pat.search(line))
        lead_neg = bool(neg_lead_pat.search(line))
        if not (lead_pos or lead_neg):
            continue
        has_pos = bool(pos_pat.search(line))
        has_neg = bool(neg_pat.search(line))
        if has_pos and has_neg:
            return "INVALID", "INVALID", f"Contradictory tags on line: {line[:120]}"
        tag_line_idx = idx
        outcome = "POSITIVE" if lead_pos else "NEGATIVE"
        break

    # Pass 2: fallback to first line containing either tag inline
    if outcome is None:
        for idx, line in enumerate(lines):
            has_pos = bool(pos_pat.search(line))
            has_neg = bool(neg_pat.search(line))
            if has_pos and has_neg:
                return "INVALID", "INVALID", f"Contradictory tags on line: {line[:120]}"
            if has_pos:
                tag_line_idx = idx
                outcome = "POSITIVE"
                break
            if has_neg:
                tag_line_idx = idx
                outcome = "NEGATIVE"
                break

    # Fallback: clean leading keyword on Line 1 if brackets were omitted
    if outcome is None:
        first_clean = re.sub(r"[^A-Za-z0-9_ ]+", "", lines[0]).strip().upper()
        pos_words = {suite.positive_label.upper(), suite.positive_tag.strip("[]").upper()}
        neg_words = {suite.negative_label.upper(), suite.negative_tag.strip("[]").upper()}
        first_tok = first_clean.split()[0] if first_clean else ""
        if first_tok in pos_words and first_tok not in neg_words:
            outcome = "POSITIVE"
            tag_line_idx = 0
        elif first_tok in neg_words and first_tok not in pos_words:
            outcome = "NEGATIVE"
            tag_line_idx = 0

    if outcome is None or tag_line_idx is None:
        return "INVALID", "INVALID", f"Unparseable decision: {lines[0][:120]}"

    # Extract concise justification
    line_without_tags = pos_pat.sub("", neg_pat.sub("", lines[tag_line_idx]))
    line_without_tags = re.sub(r"^[\s:*`#-]+", "", line_without_tags).strip()
    if len(line_without_tags) >= 8:
        justification = line_without_tags
    elif tag_line_idx + 1 < len(lines):
        justification = lines[tag_line_idx + 1]
    else:
        justification = "No justification provided"

    raw_label = suite.positive_label if outcome == "POSITIVE" else suite.negative_label
    return outcome, raw_label, justification.strip()
