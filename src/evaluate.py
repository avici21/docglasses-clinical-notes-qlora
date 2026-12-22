# CPU-only evaluation for clinical note JSON predictions.
# Checks:
# 1. Valid JSON with all 5 fields (strict raw, and after stripping ```json fences)
# 2. ROUGE-L F1 on plain "field: value" text so JSON brackets don't inflate scores
# 3. Quick helper to flag possible hallucinations for manual reading

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from src.prompts import REQUIRED_FIELDS

FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
NUMBER_PATTERN = re.compile(
    r"\b\d+(?:[./]\d+)?\s*(?:mg|mcg|g|ml|%|mmhg|bpm|days?|weeks?|months?|years?|tabs?|tablets?|caps?|capsules?|puffs?|hours?)?\b",
    re.IGNORECASE,
)
DRUG_SUFFIX_PATTERN = re.compile(
    r"\b[a-z]+(?:cillin|mycin|cycline|statin|pril|sartan|olol|prazole|dipine|formin)\b",
    re.IGNORECASE,
)
COMMON_MEDS = (
    "ibuprofen", "acetaminophen", "tylenol", "advil", "aspirin",
    "naproxen", "insulin", "albuterol", "prednisone",
)


def parse_note_json(raw_output, strip_fences=False):
    text = raw_output.strip()
    if strip_fences:
        match = FENCE_PATTERN.match(text)
        if match:
            text = match.group(1).strip()

    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None, "invalid_json"

    if not isinstance(obj, dict):
        return None, "not_a_json_object"
    return obj, None


def validate_note_schema(obj):
    if not set(REQUIRED_FIELDS).issubset(obj.keys()):
        return False, "missing_keys"
    for field in REQUIRED_FIELDS:
        val = obj[field]
        if not isinstance(val, str) or not val.strip():
            return False, "wrong_value_type_or_empty"
    return True, None


def canonicalize_note(note):
    lines = []
    for field in REQUIRED_FIELDS:
        val = note.get(field, "")
        text = val.strip() if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        lines.append(f"{field}: {text}")
    return "\n".join(lines)


def evaluate_records(records):
    if not records:
        raise ValueError("No predictions to evaluate.")

    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    n = len(records)
    strict_valid = 0
    fence_valid = 0
    raw_parse_ok = 0
    has_all_5 = 0
    exact_5 = 0
    rouge_all = []
    rouge_valid = []
    per_field = {f: [] for f in REQUIRED_FIELDS}
    failures = Counter()
    latencies = []

    for row in records:
        ref = row["reference"]
        raw = str(row.get("raw_output", ""))

        if row.get("latency_sec") is not None:
            latencies.append(float(row["latency_sec"]))

        # Check raw output strictly (no markdown fences allowed)
        strict_obj, _ = parse_note_json(raw, strip_fences=False)
        if strict_obj is not None:
            raw_parse_ok += 1
            if validate_note_schema(strict_obj)[0]:
                strict_valid += 1

        # Also check after stripping ```json fences (common base-model habit)
        obj, parse_err = parse_note_json(raw, strip_fences=True)
        is_valid = False
        if obj is not None:
            if set(REQUIRED_FIELDS).issubset(obj.keys()):
                has_all_5 += 1
            if set(obj.keys()) == set(REQUIRED_FIELDS):
                exact_5 += 1
            ok, schema_err = validate_note_schema(obj)
            if ok:
                fence_valid += 1
                is_valid = True
            else:
                failures[schema_err] += 1
        else:
            failures[parse_err] += 1

        # ROUGE-L on plain text so JSON syntax doesn't boost scores
        ref_text = canonicalize_note(ref)
        pred_text = canonicalize_note(obj) if obj is not None else raw.strip()
        f1 = scorer.score(ref_text, pred_text)["rougeL"].fmeasure
        rouge_all.append(f1)
        if is_valid:
            rouge_valid.append(f1)

        for field in REQUIRED_FIELDS:
            ref_val = str(ref.get(field, "")).strip()
            pred_val = ""
            if obj is not None and field in obj:
                v = obj[field]
                pred_val = v.strip() if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            score = scorer.score(ref_val, pred_val)["rougeL"].fmeasure if ref_val and pred_val else 0.0
            per_field[field].append(score)

    return {
        "n_examples": n,
        "valid_json_strict_rate": round(strict_valid / n, 4),
        "valid_json_fence_stripped_rate": round(fence_valid / n, 4),
        "raw_json_parse_rate": round(raw_parse_ok / n, 4),
        "has_all_5_keys_rate": round(has_all_5 / n, 4),
        "exact_5_keys_rate": round(exact_5 / n, 4),
        "rouge_l_f1_all": round(sum(rouge_all) / n, 4),
        "rouge_l_f1_valid_only": round(sum(rouge_valid) / len(rouge_valid), 4) if rouge_valid else None,
        "per_field_rouge_l_f1": {f: round(sum(s) / n, 4) for f, s in per_field.items()},
        "avg_latency_sec": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "failure_breakdown_fence_stripped": dict(failures),
    }


def load_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_predictions(predictions_path):
    return evaluate_records(load_jsonl(predictions_path))


def find_hallucination_candidates(records, top_k=15):
    # Only a triage helper — always read the dialogue yourself to confirm.
    candidates = []
    for row in records:
        dialogue = str(row.get("dialogue", ""))
        dialogue_low = dialogue.lower()
        obj, _ = parse_note_json(str(row.get("raw_output", "")), strip_fences=True)
        if obj is None:
            continue

        gen_text = " ".join(str(obj.get(f, "")) for f in REQUIRED_FIELDS if isinstance(obj.get(f), str))
        gen_low = gen_text.lower()

        novel_numbers = sorted({
            m.group(0).strip().lower()
            for m in NUMBER_PATTERN.finditer(gen_text)
            if m.group(0).strip().lower() not in dialogue_low
        })
        meds_in_gen = {m.group(0).lower() for m in DRUG_SUFFIX_PATTERN.finditer(gen_text)}
        meds_in_gen.update(w for w in COMMON_MEDS if re.search(rf"\b{w}\b", gen_low))
        novel_meds = sorted(w for w in meds_in_gen if w not in dialogue_low)

        score = 2 * len(novel_meds) + len(novel_numbers)
        if score > 0:
            candidates.append({
                "id": row.get("id"),
                "heuristic_score": score,
                "novel_numbers": novel_numbers,
                "novel_med_terms": novel_meds,
                "dialogue": dialogue,
                "generated_note": obj,
            })

    candidates.sort(key=lambda x: x["heuristic_score"], reverse=True)
    return candidates[:top_k]


def format_comparison_markdown(base, finetuned):
    pct = lambda v: f"{v * 100:.1f}%"
    num = lambda v: f"{v:.4f}" if v is not None else "N/A"
    return "\n".join([
        "| Metric | Base Model | Fine-Tuned (QLoRA) |",
        "| --- | ---: | ---: |",
        f"| Valid JSON w/ 5 Fields (Strict) | {pct(base['valid_json_strict_rate'])} | {pct(finetuned['valid_json_strict_rate'])} |",
        f"| Valid JSON w/ 5 Fields (Fence-Stripped) | {pct(base['valid_json_fence_stripped_rate'])} | {pct(finetuned['valid_json_fence_stripped_rate'])} |",
        f"| ROUGE-L F1 (All Examples) | {num(base['rouge_l_f1_all'])} | {num(finetuned['rouge_l_f1_all'])} |",
        f"| ROUGE-L F1 (Valid JSON Only) | {num(base['rouge_l_f1_valid_only'])} | {num(finetuned['rouge_l_f1_valid_only'])} |",
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--finetuned", default=None)
    parser.add_argument("--out", default="results/metrics.json")
    args = parser.parse_args()

    result = {"base": evaluate_predictions(args.base)}
    if args.finetuned and Path(args.finetuned).exists():
        result["finetuned"] = evaluate_predictions(args.finetuned)
        print(format_comparison_markdown(result["base"], result["finetuned"]))
    else:
        print(json.dumps(result["base"], indent=2))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
