# Prepares har1/MTS_Dialogue-Clinical_Note for 5-field JSON fine-tuning.
#
# Note: this dataset only has 4 headers (Symptoms, History of Patient,
# Diagnosis, Plan of Action) and no separate Medications header.
# For medications, we pull matching sentences from history/plan with simple
# keyword + dosage rules (rule-based approximation, noted in README).

import argparse
import json
import random
import re
from pathlib import Path

from src.prompts import MISSING_VALUE, REQUIRED_FIELDS

HEADER_TO_FIELD = {
    "symptoms": "chief_complaint",
    "chief complaint": "chief_complaint",
    "history of patient": "history",
    "patient history": "history",
    "history": "history",
    "medications": "medications",
    "medication": "medications",
    "diagnosis": "assessment",
    "assessment": "assessment",
    "plan of action": "plan",
    "plan": "plan",
}

# Sort longest header first so "history of patient" matches before "history"
header_names = "|".join(re.escape(k) for k in sorted(HEADER_TO_FIELD, key=len, reverse=True))
HEADER_PATTERN = re.compile(rf"(?im)^\s*(?:[-*#]+\s*)?({header_names})\s*:\s*")

EMPTY_VALUES = {"", "n/a", "na", "none", "none.", "nil", "null", "not mentioned", "unknown"}

# Simple checks for medication sentences (dosage units, action words, common drugs/endings)
DOSAGE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|tablets?|tabs?|capsules?|caps?|puffs?|drops?)\b",
    re.IGNORECASE,
)
MED_WORDS = (
    "prescrib", "prescription", "rx ", "medication", "medicine", "antibiotic",
    "inhaler", "ointment", "cream", "refill", "started on",
    "start taking", "continue taking", "twice daily", "once daily",
    "as needed", "prn", "bid", "tid", "qid",
    "ibuprofen", "acetaminophen", "tylenol", "advil", "aspirin",
    "naproxen", "insulin", "albuterol", "prednisone",
    "morphine", "opioid", "lasix", "steroid", "nsaid", "analgesic", "diuretic",
)
# Common drug class endings (avoids vague endings like "-ine" that match "urine"/"routine")
DRUG_SUFFIX_PATTERN = re.compile(
    r"\b[a-z]+(?:cillin|mycin|cycline|statin|pril|sartan|olol|prazole|dipine|formin)\b",
    re.IGNORECASE,
)
NEGATION_STARTS = (
    "no ", "none", "denies ", "denied ", "without ",
    "negative for ", "not taking ", "nkda", "no known ",
)


def clean_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    # Strip trailing punctuation so values like "N/A," or "None." match EMPTY_VALUES
    if text.lower().strip(" ,.;:-") in EMPTY_VALUES:
        return MISSING_VALUE
    return text


def extract_medications(*sections):
    found = []
    seen = set()

    for block in sections:
        if not block or block == MISSING_VALUE:
            continue
        # Split into short phrases (MTS-Dialog often uses comma-separated lists)
        for phrase in re.split(r"(?<=[.!?])\s+|\n+|;\s*|,\s*", block):
            phrase = phrase.strip().strip(".,;")
            low = phrase.lower()
            if not phrase or low in EMPTY_VALUES:
                continue
            if low.startswith(NEGATION_STARTS):
                continue

            has_dosage = DOSAGE_PATTERN.search(phrase) is not None
            has_keyword = any(w in low for w in MED_WORDS)
            has_drug_suffix = DRUG_SUFFIX_PATTERN.search(phrase) is not None

            if (has_dosage or has_keyword or has_drug_suffix) and low not in seen:
                seen.add(low)
                found.append(phrase)

    return ", ".join(found) if found else MISSING_VALUE


def parse_section_text(section_text):
    note = {field: MISSING_VALUE for field in REQUIRED_FIELDS}
    if not section_text or not section_text.strip():
        return note, False

    matches = list(HEADER_PATTERN.finditer(section_text))
    if not matches:
        return note, False

    parts = {}
    for i, match in enumerate(matches):
        header = match.group(1).strip().lower()
        field = HEADER_TO_FIELD[header]
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(section_text)
        value = clean_text(section_text[start:end])
        if value != MISSING_VALUE:
            parts.setdefault(field, []).append(value)

    for field, values in parts.items():
        note[field] = " ".join(values)

    if note["medications"] == MISSING_VALUE:
        note["medications"] = extract_medications(note["history"], note["plan"])

    return note, True


def normalize_dialogue(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def load_raw_rows(dataset_name):
    from datasets import load_dataset

    ds_dict = load_dataset(dataset_name)
    rows = []
    for split in ds_dict.keys():
        for row in ds_dict[split]:
            rows.append(dict(row))
    return ds_dict, rows


def prepare_records(rows):
    dropped_empty = 0
    dropped_no_header = 0
    dropped_all_missing = 0
    duplicates = 0

    seen = set()
    records = []

    for i, row in enumerate(rows):
        dialogue = str(row.get("dialogue") or "").strip()
        section_text = str(row.get("section_text") or "").strip()

        if not dialogue:
            dropped_empty += 1
            continue

        key = normalize_dialogue(dialogue)
        if key in seen:
            duplicates += 1
            continue

        note, matched = parse_section_text(section_text)
        if not matched:
            dropped_no_header += 1
            continue

        if all(note[f] == MISSING_VALUE for f in REQUIRED_FIELDS):
            dropped_all_missing += 1
            continue

        seen.add(key)
        records.append({
            "id": f"mts_{i:04d}",
            "dialogue": dialogue,
            "raw_section_text": section_text,
            "note": note,
        })

    total = len(records)
    non_missing_pct = {}
    for f in REQUIRED_FIELDS:
        count = sum(1 for r in records if r["note"][f] != MISSING_VALUE)
        non_missing_pct[f] = round(100.0 * count / total, 2) if total else 0.0

    stats = {
        "raw_rows": len(rows),
        "dropped_empty_dialogue": dropped_empty,
        "dropped_unparsed_header": dropped_no_header,
        "dropped_all_missing": dropped_all_missing,
        "duplicates_removed": duplicates,
        "kept_records": total,
        "non_missing_pct_by_field": non_missing_pct,
    }
    return records, stats


def split_records(records, val_size, test_count, seed):
    if test_count < 50:
        raise ValueError("Hold out at least 50 test examples.")
    if len(records) <= test_count + 10:
        raise ValueError(f"Not enough rows ({len(records)}) for test_count={test_count}.")

    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)

    test_records = shuffled[:test_count]
    rest = shuffled[test_count:]
    val_count = max(1, int(round(len(rest) * val_size)))
    val_records = rest[:val_count]
    train_records = rest[val_count:]
    return train_records, val_records, test_records


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_and_save_splits(config_path="configs/config.yaml"):
    import yaml

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    ds_name = cfg["dataset"]["name"]
    ds_dict, raw_rows = load_raw_rows(ds_name)

    first_split = next(iter(ds_dict.keys()))
    print(f"Loaded {ds_name}: splits = { {k: len(v) for k, v in ds_dict.items()} }")
    print(f"Columns: {list(ds_dict[first_split].column_names)}")

    records, stats = prepare_records(raw_rows)
    train_r, val_r, test_r = split_records(
        records,
        val_size=float(cfg["dataset"]["val_size"]),
        test_count=int(cfg["dataset"]["test_count"]),
        seed=int(cfg["seed"]),
    )

    # Make sure no dialogue leaked across splits
    train_keys = {normalize_dialogue(r["dialogue"]) for r in train_r}
    val_keys = {normalize_dialogue(r["dialogue"]) for r in val_r}
    test_keys = {normalize_dialogue(r["dialogue"]) for r in test_r}
    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)

    stats.update({
        "dataset_name": ds_name,
        "seed": int(cfg["seed"]),
        "split_counts": {"train": len(train_r), "val": len(val_r), "test": len(test_r)},
        "medications_note": (
            "har1/MTS_Dialogue-Clinical_Note has no native Medications header; "
            "values were pulled from History/Plan with simple keyword + dosage rules."
        ),
    })

    paths = cfg["paths"]
    write_jsonl(paths["train_file"], train_r)
    write_jsonl(paths["val_file"], val_r)
    write_jsonl(paths["test_file"], test_r)
    Path(paths["data_stats_file"]).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    print(json.dumps(build_and_save_splits(args.config), indent=2))
