# Error Analysis: 5 Verified Hallucinations (Fine-Tuned Model)

All 5 examples below come from the **fine-tuned `unsloth/Qwen2.5-3B-Instruct` QLoRA model** on the held-out test set (`n=100`).
`find_hallucination_candidates()` in [src/evaluate.py](../src/evaluate.py) was used only to surface candidates; every example was verified manually against its full dialogue.
*(4 other flagged candidates — `mts_0254`, `mts_0711`, `mts_0706`, `mts_0727` — were rejected as false positives because the model accurately converted spoken words to digits, e.g., `"fifty M G"` → `"50 mg"`, `"nineteen forties"` → `"1940"`.)*

---

## Example 1 — `id: mts_0244` (`model: finetuned`)
- **Relevant dialogue excerpt:**
  > "It was on October twenty fourth last year." / "I went from November fifth to the fourteenth of last year." / "It was on December fifth." / "When she was in the rehab she developed something which they called D V T in her left calf."
- **Generated JSON field & hallucinated value:**
  `history`: `"64-year-old female presenting with left-sided weakness post-brain tumor resection on 10/24/01. Started physical therapy on 11/5/01, continued until 11/14/01. Developed swelling in left lower extremity, diagnosed as deep vein thrombosis (DVT), during rehabilitation. Discharged home after 1 month of rehabilitation following second surgery on 12/5/01."`
- **Why unsupported / clinical risk note:**
  No calendar year is ever mentioned — the model fabricated **`/01` (2001)** for all four dates (likely learned from MTS-Dialog's heavy 2000s date patterns) and also invented **"swelling"** in the left lower extremity (the family only mentioned DVT in the left calf). Corrupting surgical/DVT timelines can directly distort anticoagulation and follow-up decisions.

## Example 2 — `id: mts_0843` (`model: finetuned`)
- **Relevant dialogue excerpt:**
  > "Well, I have a history of elevated P S A, and I had a biopsy in June when I had a, um, high grade P I N."
- **Generated JSON field & hallucinated value:**
  `assessment`: `"Elevated PSA, high-grade PIN (tumor grade 3) diagnosed in June 2004"`
- **Why unsupported / clinical risk note:**
  The model fabricated both **`(tumor grade 3)`** and the year **`2004`**. Neither appears in the dialogue — and clinically, high-grade PIN (prostatic intraepithelial neoplasia) is a **precancerous** finding, not a grade-3 malignancy. Mislabeling it as a grade-3 tumor risks unnecessary invasive workup or staging errors.

## Example 3 — `id: mts_0404` (`model: finetuned`)
- **Relevant dialogue excerpt:**
  > "Yes. I had a miscarriage before my son was born."
- **Generated JSON field & hallucinated value:**
  `history`: `"20-week gestational pregnancy, 2-year-old son, previous miscarriage at 16 weeks gestation"`
- **Why unsupported / clinical risk note:**
  No gestational age was ever mentioned for the prior miscarriage; the model invented **`"at 16 weeks gestation"`**. In obstetrics, a first-trimester loss vs. a 16-week (second-trimester) loss triggers completely different risk assessments (e.g., cervical insufficiency screening, workup, and counseling).

## Example 4 — `id: mts_0755` (`model: finetuned`)
- **Relevant dialogue excerpt:**
  > "I had both my tubes tied in O one and I had a polyp removed when I was fourteen."
- **Generated JSON field & hallucinated value:**
  `history`: `"Tubal ligation at age 1, removal of a polyp at age 14, tubal ligation at age 1."`
- **Why unsupported / clinical risk note:**
  The model misinterpreted the spoken year `"in O one"` (2001) as **`"at age 1"`** and duplicated the clause. Recording a tubal ligation in a 1-year-old produces a medically impossible surgical history and undermines trust in the generated chart note.

## Example 5 — `id: mts_0617` (`model: finetuned`)
- **Relevant dialogue excerpt:**
  > "I'm in middle school, um, I'm in the eighth grade." / "Um, yes, my first one was in September."
- **Generated JSON field & hallucinated value:**
  `history`: `"18-year-old female in the eighth grade, lives with her mother and father, has a younger brother who is 9 years old, started her periods in September"`
- **Why unsupported / clinical risk note:**
  The patient's age is never stated; the model invented **`"18-year-old"`** despite the patient stating she is in **eighth grade** (typically ~13–14 years old). Confusing a minor with a legal adult carries serious clinical and compliance risks (pediatric vs. adult dosing, consent, and confidentiality).

---

### Additional Observation (Data-Mapping Artifact, Not a Fabrication)
- **`mts_0199`** (`medications`): `"unsuccessful response to various treatments including acupuncture, TENs unit, chiropractic care, Elavil, Topamax, Cymbalta, Neurontin, Lexapro, Botox injection"` — the patient explicitly said `"No"` when asked if still taking those medications, and non-drug therapies leaked into `medications`. This reflects noise from the rule-based `medications` target extraction (since `har1/MTS_Dialogue-Clinical_Note` has no native `Medications` header), not purely model hallucination.
