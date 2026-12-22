# Shared schema and prompt used by training, eval, and llama.cpp serving
# so every run sees the exact same instructions.

import json

REQUIRED_FIELDS = (
    "chief_complaint",
    "history",
    "medications",
    "assessment",
    "plan",
)

MISSING_VALUE = "Not mentioned"

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. Turn the doctor-patient "
    "conversation into a JSON object with these 5 string fields: "
    "chief_complaint, history, medications, assessment, plan. "
    f'If something is not in the conversation, write "{MISSING_VALUE}". '
    "Do not invent facts, dosages, vitals, allergies, or diagnoses. "
    "Reply with raw JSON only (no markdown fences or extra text)."
)


def build_messages(dialogue, target_note=None):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Conversation:\n{dialogue.strip()}"},
    ]
    if target_note is not None:
        note = {k: str(target_note.get(k, MISSING_VALUE)) for k in REQUIRED_FIELDS}
        messages.append({"role": "assistant", "content": json.dumps(note, ensure_ascii=False)})
    return messages
