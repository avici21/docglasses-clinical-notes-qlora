# DocGlasses AI — Clinical Notes Fine-Tuning (QLoRA)

Fine-tuning `unsloth/Qwen2.5-3B-Instruct` with 4-bit QLoRA (Unsloth) on `har1/MTS_Dialogue-Clinical_Note` to turn short doctor–patient dialogues into structured 5-field JSON clinical notes (`chief_complaint`, `history`, `medications`, `assessment`, `plan`), exported to `Q4_K_M` GGUF and served with `llama.cpp` (`llama-server`).

---

## Links
- **LoRA Adapter (Hugging Face Hub):** [workwork12345/qwen2.5-3b-clinical-notes-qlora](https://huggingface.co/workwork12345/qwen2.5-3b-clinical-notes-qlora)
- **Executed Notebook:** [notebooks/clinical_notes_qlora.ipynb](notebooks/clinical_notes_qlora.ipynb)
- **Error Analysis (5 Verified Hallucinations):** [results/error_analysis.md](results/error_analysis.md)
- **Raw Saved Outputs:** [metrics.json](results/metrics.json) · [training_stats.json](results/training_stats.json) · [serving_example.json](results/serving_example.json) · [data_stats.json](data/data_stats.json)

## Hardware Used
- **Training / Evaluation / GGUF Export / `llama.cpp` Serving:** Google Colab free **Tesla T4 GPU** (14.56 GB VRAM, `bf16 = False`, `fp16` used)
- **Local Development:** Windows (VS Code), **no NVIDIA GPU**

## Setup & Reproduction
1. Open [notebooks/clinical_notes_qlora.ipynb](notebooks/clinical_notes_qlora.ipynb) in Google Colab and set **`Runtime → Change runtime type → T4 GPU`**.
2. Add a Hugging Face **Write** token in **Colab Secrets** as `HF_TOKEN` (toggle notebook access ON) to push the LoRA adapter in Cell 6. *(No tokens are stored in this repo.)*
3. Run Cells 1 → 9 top to bottom.
   - Note for Cell 9 on Colab: Unsloth places prebuilt `llama.cpp` binaries at `/root/.unsloth/llama.cpp/`; set `LD_LIBRARY_PATH=/root/.unsloth/llama.cpp:$LD_LIBRARY_PATH` and use a non-8080 port (e.g. `8089`) to avoid colliding with Colab's proxy.
4. *(Optional, CPU-only)* Re-score the committed prediction files locally:
   ```bash
   pip install -r requirements.txt
   python -m src.evaluate --base results/base_predictions.jsonl --finetuned results/finetuned_predictions.jsonl --out results/metrics.json
   ```

## Dataset & 5-Field Mapping
- **Source:** `har1/MTS_Dialogue-Clinical_Note` (public MTS-Dialog derivative, **1,301** raw rows, no real patient data).
- **Mapping rules & limitation:**
  - `Symptoms` → `chief_complaint`, `History of Patient` → `history`, `Diagnosis` → `assessment`, `Plan of Action` → `plan`.
  - **`medications`:** This dataset has **no native Medications header**. Values are extracted deterministically from `history` and `plan` using dosage, keyword, and drug-suffix rules with sentence-level negation filtering ([src/data_prep.py](src/data_prep.py)). This is a rule-based approximation, not clinician-labeled ground truth.
  - Missing fields and `N/A` variants are standardized to `"Not mentioned"`.
- **Data-cleaning catch during inspection:** Early inspection of Cell 2 caught literal `"N/A,"` (with trailing comma) leaking past exact `"n/a"` filtering and comma-separated medication phrases being missed. Stripping punctuation before checking `EMPTY_VALUES` and splitting on commas cleaned **74** hidden empty rows:
  - Raw rows: `1,301` → dropped `3` unparsed headers, `190` all-missing (up from `116`), `2` duplicate normalized dialogues → **`1,106` kept records**.
  - Splits (`seed=42`, disjointness asserted): **train = `905`** (1 truncated outlier `2579 > 2048` auto-dropped by Unsloth during masking → **`904` trained**), **val = `101`**, **held-out test = `100`**.
  - Non-missing field rates: `chief_complaint` `38.61%`, `history` `74.50%`, `medications` `15.28%`, `assessment` `32.28%`, `plan` `22.78%`.
  - Token lengths (`train+test`, `n=1,005`): `min=147`, `p50=263`, `p95=730`, `max=2,579` (`1` row `> 2,048`).

## Hyperparameters & Training Stats
| Setting | Value |
| --- | --- |
| Base model | `unsloth/Qwen2.5-3B-Instruct` |
| Quantization | 4-bit QLoRA (`load_in_4bit=True`, `adamw_8bit`, `fp16`) |
| LoRA rank (`r`) / alpha / dropout | `16` / `16` / `0` (`29,933,568 / 3,115,872,256` = **`0.96%`** trainable) |
| Target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Learning rate / scheduler | `2e-4` (cosine, `warmup_ratio=0.05`, `weight_decay=0.01`) |
| Epochs | `3` (**best checkpoint auto-reloaded at Epoch 2**) |
| Effective batch size | `8` (`2 × 4` gradient accumulation) |
| Loss masking | Assistant JSON tokens only (`train_on_responses_only`, verified `42/159` unmasked on sample 0) |
| Training time | **`1,149.0 s`** (~19.2 min total; `18:03` Trainer loop) |
| Peak VRAM | **`10.67 GB`** allocated / **`10.98 GB`** reserved (Tesla T4, 14.56 GB) |

| Epoch | Train Loss | Val Loss |
| ---: | ---: | ---: |
| 1 | `0.7163` | `0.6347` |
| **2** | `0.5305` | **`0.6211`** *(best — reloaded)* |
| 3 | `0.4001` | `0.6679` *(overfitting)* |

## Results (Base vs. Fine-Tuned on Held-Out Test Set, `n=100`)
Both models were evaluated with the exact same prompt ([src/prompts.py](src/prompts.py)) and deterministic decoding (`do_sample=False`, `max_new_tokens=512`). ROUGE-L F1 is computed on plain `field: value` text so JSON braces and quotes do not inflate scores.

| Metric | Base Model | Fine-Tuned (QLoRA) |
| --- | ---: | ---: |
| Valid JSON w/ 5 Non-Empty Strings (Strict) | 36.0% | **100.0%** |
| Valid JSON w/ 5 Non-Empty Strings (Fence-Stripped) | 36.0% | **100.0%** |
| Raw JSON Parse w/ All 5 Exact Keys *(allows `""`)* | 57.0% | **100.0%** |
| ROUGE-L F1 (All Examples) | 0.3709 | **0.6206** |
| ROUGE-L F1 (Valid JSON Only) | 0.3527 | **0.6206** |
| Avg Inference Latency (PyTorch, T4) | 2.064 s | **1.699 s** |

**Per-Field ROUGE-L F1:**
| Field | Base Model | Fine-Tuned (QLoRA) |
| --- | ---: | ---: |
| `chief_complaint` | 0.1028 | **0.7967** |
| `history` | 0.1631 | **0.4228** |
| `medications`* | 0.2405 | **0.8804** |
| `assessment` | 0.0411 | **0.7391** |
| `plan` | 0.1001 | **0.7855** |

*\*Note on honesty:* `medications` is `"Not mentioned"` in ~85% of rows, so part of its `0.8804` ROUGE-L reflects correctly abstaining rather than solely extracting drug regimens. Similarly, inspecting `results/base_predictions.jsonl` showed the base model's 64 strict failures were mostly **(a)** echoing a literal `"raw JSON:\n"` prefix before `{` (~41 rows, triggered by our prompt wording `"Reply with raw JSON only"`) and **(b)** emitting empty strings `""` instead of `"Not mentioned"` (20/21 schema errors; 1 empty list `[]`).

## Error Analysis (5 Verified Hallucinations)
Full quotes and clinical risk notes are in [results/error_analysis.md](results/error_analysis.md). Summary of 5 hand-audited examples from the **fine-tuned** model (after filtering out 4 spoken-word → digit false positives like `"fifty M G"` → `"50 mg"`):
1. **`mts_0244`** — Fabricated year `"/01"` (`10/24/01`, `11/5/01`, `11/14/01`, `12/5/01`) when only `"last year"` was said; also invented `"swelling in left lower extremity"`.
2. **`mts_0843`** — Invented **`(tumor grade 3)`** and year **`2004`** for `"high grade P I N"` in `"June"` (high-grade PIN is precancerous, not a grade-3 malignancy).
3. **`mts_0404`** — Invented **`"at 16 weeks gestation"`** for a prior miscarriage when no gestational age was stated.
4. **`mts_0755`** — Misread spoken year `"in O one"` (2001) as **`"tubal ligation at age 1"`** (medically impossible) and duplicated the clause.
5. **`mts_0617`** — Invented **`"18-year-old female"`** for an eighth-grade middle schooler (minor vs. adult risk for dosing, consent, and confidentiality).

## GGUF Export (`Q4_K_M`) & Serving (`llama.cpp`)
- **Quantized file:** `Qwen2.5-3B-Instruct.Q4_K_M.gguf` — **`1,840.5 MiB`** (~1.93 GB decimal, ~3.2× smaller than the 6.17 GB 16-bit model)
- **Backend:** `llama.cpp` (`llama-server`, `-ngl 99`, `-c 2048`, `temperature: 0.0`)
- **Measured performance:** **`0.834 s`** wall-clock latency (`prompt`: `605.8 tok/s` for 161 tokens; `generation`: **`81.6 tok/s`** for 47 tokens)
- **Example request (`mts_0053`, `POST /v1/chat/completions`):**
  ```text
  Doctor: How have you been feeling? Is the Wellbutrin keeping your mood stabilized?
  Patient: I have been feeling good. The Wellbutrin is working well for me.
  Doctor: It is important to not consume any alcohol or recreational drugs while taking Wellbutrin.
  Patient: I don't drink or do drugs.
  ```
- **Example response:**
  ```json
  {"chief_complaint": "Not mentioned", "history": "Not mentioned", "medications": "Wellbutrin is working well for the patient", "assessment": "Not mentioned", "plan": "Not mentioned"}
  ```
  *(Full request/response payload and timings are in [results/serving_example.json](results/serving_example.json).)*

## What I Would Change With a Week and a Larger GPU
With a week and a larger GPU, I would replace the regex-derived `medications` labels with clinician-verified multi-specialty dialogues (combining datasets like ACI-Bench with spoken-number/date normalization so errors like `"O one"` → `"age 1"` disappear) and evaluate a second baseline without `"raw JSON"` phrasing so base vs. fine-tuned comparisons stay strictly fair. After SFT, I would add a faithfulness alignment stage (DPO or GRPO) that penalizes fabricated facts, dates, and grades rather than optimizing token overlap alone. For serving, I would enable grammar-constrained decoding (`--json-schema` in `llama.cpp`) to guarantee valid JSON structurally and free model capacity for clinical accuracy. Finally, I would move beyond ROUGE-L to entity-level and NLI faithfulness metrics alongside latency, memory, and thermal profiling on target smart-glasses hardware.

## Time Spent
hours - 5hrs 45 minutes

## AI Tools & Documentation Used
- **Antigravity (AI coding assistant in VS Code):** used to scaffold the repository layout, helper scripts (`src/`), Colab notebook structure, visual walkthrough artifact, and README draft; all data-cleaning decisions, real Colab runs, and error-analysis verifications were reviewed with actual outputs.
- **Documentation & references:** Unsloth documentation & Colab guides, Hugging Face `transformers`/`trl`/`datasets` docs, `har1/MTS_Dialogue-Clinical_Note` dataset card, and `llama.cpp` server docs.
