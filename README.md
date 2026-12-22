# DocGlasses AI — Clinical Notes Fine-Tuning (QLoRA)

Fine-tuning `unsloth/Qwen2.5-3B-Instruct` with QLoRA + Unsloth on `har1/MTS_Dialogue-Clinical_Note` to convert doctor–patient dialogues into structured 5-field JSON clinical notes (`chief_complaint`, `history`, `medications`, `assessment`, `plan`), exported to `Q4_K_M` GGUF and served with `llama.cpp`.

> **Status:** Code complete — ready to run on Google Colab T4. Replace all `TODO` values with real logged outputs after your run.

---

## Links
- **LoRA Adapter (Hugging Face Hub):** `TODO`
- **Notebook:** [clinical_notes_qlora.ipynb](notebooks/clinical_notes_qlora.ipynb)
- **Error Analysis:** [error_analysis.md](results/error_analysis.md)

## Hardware Used
- **Training / Eval / Export / Serving:** Google Colab free T4 GPU (15 GB VRAM)
- **Local Dev:** Windows (VS Code), no NVIDIA GPU

## Setup & Reproduction
1. Push this repository to GitHub.
2. Open [notebooks/clinical_notes_qlora.ipynb](notebooks/clinical_notes_qlora.ipynb) in Google Colab with a **T4 GPU** runtime (`Runtime -> Change runtime type -> T4 GPU`).
3. Add `HF_TOKEN` (Write permission) in **Colab Secrets** and set `REPO_URL` in Cell 1 + `hf_adapter_repo` in [config.yaml](configs/config.yaml).
4. Run all cells from top to bottom.
5. Commit the generated small outputs (`results/base_predictions.jsonl`, `results/finetuned_predictions.jsonl`, `results/training_stats.json`, `results/metrics.json`, `results/serving_example.json`) back into this repo.
6. *(Optional, CPU-only)* Re-score saved prediction files locally:
   ```bash
   pip install -r requirements.txt
   python -m src.evaluate --base results/base_predictions.jsonl --finetuned results/finetuned_predictions.jsonl --out results/metrics.json
   ```

## Dataset & 5-Field Mapping
- **Source:** `har1/MTS_Dialogue-Clinical_Note` (public MTS-Dialog derivative; no real patient data)
- **Splits (`seed=42`, deduplicated on normalized dialogue, zero overlap asserted):** train = `TODO`, val = `TODO`, held-out test = `100`
- **Mapping rules & honest limitation:**
  - `Symptoms` → `chief_complaint`
  - `History of Patient` → `history`
  - `Diagnosis` → `assessment`
  - `Plan of Action` → `plan`
  - **`medications`:** `har1/MTS_Dialogue-Clinical_Note` has **no native Medications header**. Values are extracted deterministically via regex from `history`/`plan` (see [src/data_prep.py](src/data_prep.py)); missing fields and `N/A` are standardized to `"Not mentioned"`.

## Hyperparameters & Training Stats
| Setting | Value |
| --- | --- |
| Base model | `unsloth/Qwen2.5-3B-Instruct` |
| Quantization | 4-bit QLoRA (`load_in_4bit=True`) |
| LoRA rank (`r`) / alpha / dropout | `16` / `16` / `0` |
| Target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Learning rate | `2e-4` (cosine, `warmup_ratio=0.05`, `adamw_8bit`) |
| Epochs | `3` (best checkpoint by `eval_loss`) |
| Effective batch size | `8` (`2 x 4` grad accum) |
| Loss masking | Assistant JSON response tokens only (`train_on_responses_only`) |
| Training time | `TODO` |
| Peak VRAM | `TODO` |

## Results (Base vs. Fine-Tuned on Held-Out Test Set)
| Metric | Base Model | Fine-Tuned (QLoRA) |
| --- | ---: | ---: |
| Valid JSON w/ 5 Fields (Strict) | `TODO` | `TODO` |
| Valid JSON w/ 5 Fields (Fence-Stripped) | `TODO` | `TODO` |
| ROUGE-L F1 (All Examples) | `TODO` | `TODO` |
| ROUGE-L F1 (Valid JSON Only) | `TODO` | `TODO` |

## Error Analysis
See [results/error_analysis.md](results/error_analysis.md) for 5 hand-picked examples where the model invented a fact not present in the dialogue, with a short note on each.

## GGUF Export (`Q4_K_M`) & Serving
- **Backend:** `llama.cpp` (`llama-server`)
- **GGUF file size:** `TODO`
- **Example request:**
  ```text
  TODO
  ```
- **Example response:**
  ```json
  {}
  ```

## What I Would Change With a Week and a Larger GPU
`TODO` (3–5 sentences)

## Time Spent
`TODO` hours

## AI Tools & Documentation Used
- `TODO` (e.g., Antigravity AI coding assistant in VS Code, Unsloth docs, Hugging Face dataset card for `har1/MTS_Dialogue-Clinical_Note`, `llama.cpp` docs)
