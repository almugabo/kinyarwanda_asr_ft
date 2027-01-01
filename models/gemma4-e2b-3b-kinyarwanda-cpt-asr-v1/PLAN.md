# Iteration 06 Plan — `almugabo/gemma4-e2b-3b-kinyarwanda-cpt-asr-v1`

Controlled A/B experiment testing whether starting full ASR fine-tuning from our
**vocabulary-compacted + Kinyarwanda-CPT'd** base model
(`gemma4-e2b-3b-kinyarwanda-cpt-v1`, `3.04B` total / `1.99B` effective text,
`64k` `▁` Metaspace vocab) beats **`almugabo/gemma-4-E2B-kinyarwanda-asr`**
(`ft_v1`, trained from `google/gemma-4-E2B-it`, `5.12B` total, `262k` vocab).

---

## 1. Baseline to Beat (`07_kinyarwanda_asr_iteration_05_full_finetune`, `ft_v1`)

| Test Set | Clips | WER norm | WER raw | CER norm | punct F1 | loops |
|---|---:|---:|---:|---:|---:|---:|
| `du_test_balanced` | 1,342 | **0.0931** | 0.1646 | **0.0253** | 0.6748 | 0 |
| `du_test600` | 599 | **0.0828** | 0.1537 | **0.0223** | 0.6817 | 0 |
| `cv_test` | 2,000 | **0.2405** | 0.2832 | **0.0937** | 0.8796 | 0 |

*(Reference `ft_v1` training stats: 20h 01m, `16.7 GiB` peak VRAM, final `eval_du_loss=0.1798`, `eval_cv_loss=0.2838`, `train_loss=0.3495`.)*

**Exact experimental caveat (for honest reporting):**
Two variables differ between `ft_v1` and `cpt_asr_v1`:
1. Pre-training origin: `google/gemma-4-E2B-it` (instruct) vs `google/gemma-4-E2B` + **1 epoch Kinyarwanda CPT (`KIN ppl 18.14`, `EN ppl 11.16`)**.
2. Vocabulary: `262,144` tokens vs **`64,000` Kinyarwanda-adapted tokens** (**−41.1%** tokens/word: `2.641 → 1.555`).

---

## 2. What Stays **Identical** to `ft_v1` (Apples-to-Apples Recipe)

| Setting | Value (copied verbatim from iteration 05) |
|---|---|
| Dataset | `almugabo/kinyarwanda_asr_clean_v1` (a local copy was used, so no extra download) |
| Train split | Full `train` split (~476k clips, 1,393 h, `<= 30 s`, no per-speaker cap) |
| Dev sets | `splits/dev.json` (`398` DU clips) + `300` random CV dev clips (`SEED=3407`) |
| Test sets | `du_test_balanced` (`1,342`), `du_test600` (`599`), `cv_test` (`2,000`) |
| Prompt | `"Transcribe this Kinyarwanda audio with correct punctuation and capitalization."` |
| Augmentation | Same `augment.py` (speed, gain, noise, telephone band) |
| Optimizer | `torchao` `AdamW8bit` with `bf16_stochastic_round=True`, `weight_decay=0.01` on 2D+ |
| Hyperparameters | `lr=1e-5`, cosine, `warmup_steps=0.02`, `max_grad_norm=1.0`, `batch=4 × grad_accum=4 = 16`, 1 epoch |
| Trained / Frozen | Train **2.18B** (`35` text decoder layers + `12` audio encoder layers + `embed_audio` projector); freeze `embed_tokens`, `embed_tokens_per_layer`, `vision_tower`, `embed_vision` |
| Decoding & Metrics | Greedy, `repetition_penalty=1.05`, `metrics.py` (`wer_norm`, `wer_raw`, `cer_norm`, `punct_f1`, `loops`) |
| Best checkpoint | Lowest `eval_du_loss`, early-stopping patience `5`, `eval_steps=1000` |

---

## 3. Exact 4 Adaptations Required for `gemma4-e2b-3b-kinyarwanda-cpt-v1`

1. **Point `BASE_MODEL` to the local CPT release checkpoint**
   - `almugabo/gemma4-e2b-3b-kinyarwanda-cpt-v1` (Hugging Face)
2. **Restore `chat_template.jinja` on the processor/tokenizer (critical!)**
   - `gemma4-e2b-3b-kinyarwanda-cpt-v1` came from `google/gemma-4-E2B` (base), which has no `chat_template.jinja`, while all **24 special tokens** (`<|turn>`, `<turn|>`, `<|audio>`, `<|audio|>`, `<audio|>`) are already preserved.
   - We will copy `chat_template.jinja` from `07_kinyarwanda_asr_iteration_05_full_finetune/release/gemma-4-E2B-kinyarwanda-asr/chat_template.jinja` (without mutating the CPT release folder; attach it inside this ASR iteration's processor setup and final saved model).
   - Smoke-verify that `response_header = tok("<|turn>model\n", add_special_tokens=False)["input_ids"]` matches cleanly and completion-only masking masks 100% of audio + prompt tokens!
3. **Check special-token IDs & `processor_config.json`**
   - Because `config.json` already remapped `audio_token_id=20`, `boa_token_id=18`, `eoa_token_id=22`, `image_token_id=19`, `video_token_id=23`, verify `processor(text=..., audio=...)` produces exact audio placeholder token ID `20` matching `config.audio_token_id`.
4. **Update `compare.py` & add live Trackio logging**
   - Include iteration 04 (`iter03`), iteration 05 (`ft_v1`, `ft_v1_4bit`), and this iteration (`cpt_asr_v1`, `cpt_asr_v1_4bit`) side-by-side.
   - Optionally report directly to Trackio (`project="kinyarwanda-asr"`, `run_name="iter06_cpt_asr_v1"`) so it sits right next to your earlier ASR curves!

---

## 4. Expected Efficiency & Disk Benefits vs `ft_v1`

- **Final released model size:** **`6.09 GB` BF16** (vs `9.6–10.25 GB` for `ft_v1` — **−40.6% smaller!**).
- **Checkpoints on disk:** `2 × ~8–9 GB + 6.1 GB final ≈ ~24 GB` (vs ~40 GB in `ft_v1`).
- **Faster logits & decoding:** `64k` vocab makes `TranscriptLossTrainer` cross-entropy **4.1× smaller**, and **−41.1%** fewer tokens/word speeds up autoregressive ASR decoding in `evaluate.py`.
- **Expected training time:** **~15–19 h** (same or slightly faster than `ft_v1`'s 20h 01m).
- **VRAM:** `<= 16 GiB` (even lower than `ft_v1`'s `16.7 GiB` due to smaller `embed_tokens` + logits).

---

## 5. Step-by-Step Execution Plan

| Phase | Action | Gate / Success Check |
|---|---|---|
| **1. Scaffold scripts** | Copy `common.py`, `augment.py`, `metrics.py`, `train_full_ft.py`, `evaluate.py`, `compare.py`, `run_full_ft.sh`, `splits/` from iteration 05; patch `BASE_MODEL`, `chat_template.jinja`, `compare.py`, and optional `--tracker trackio` | `py_compile` + `processor(text, audio)` token-ID check |
| **2. Smoke test** | Run `--run-name smoke --max-steps 35 --eval-steps 15 --max-train 2000` (~2 min) | Zero NaN/shape errors, loss drops cleanly, masking verified, checkpoint save + resume + `evaluate.py` on `du_test600` pass |
| **3. Check LR sensitivity (optional)** | Inspect smoke `eval_du_loss` slope; keep `lr=1e-5` for exact A/B match *(note: since `embed_audio` + decoder need to re-align after text-only CPT, consider checking if `lr=1e-5` descends as fast as `ft_v1` at step 1,000!)* | `eval_du_loss` dropping cleanly at step 1,000 |
| **4. Full 1-epoch run** | `nohup bash run_full_ft.sh > logs/run_cpt_asr_v1.log 2>&1 &` (~15–19 h) | Auto-resumes if interrupted; best `eval_du_loss` saved to `runs/cpt_asr_v1/model` |
| **5. Evaluate & compare** | `evaluate.py` in BF16 & Unsloth 4-bit on `du_test_balanced`, `du_test600`, `cv_test`; run `compare.py` | Side-by-side table vs `ft_v1` (focus on `WER norm`, `CER norm`, `punct F1`, `loops`, **plus** RTF speed!) |
| **6. Package & release** | Hard-link into `release/gemma4-e2b-3b-kinyarwanda-cpt-asr-v1/`, set greedy `generation_config.json`, write model card comparing directly vs `gemma-4-E2B-kinyarwanda-asr`, test with `test_release.py`, upload to `almugabo/gemma4-e2b-3b-kinyarwanda-cpt-asr-v1` | Hub reload test passes (GPU BF16, Unsloth 4-bit, CPU) |
