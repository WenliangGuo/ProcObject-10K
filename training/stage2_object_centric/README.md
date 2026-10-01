# Stage 2 — object-centric fine-tuning

Continues the Stage-1 LoRA with pseudo object-level supervision and two auxiliary constraints:

```
L = L_gen + λ_spl · L_spl + λ_tmp · L_tmp
     │          │               │
answer +    per-patch BCE:   per-frame BCE: is the frame
evidence    is the patch     inside the evidence
tokens      on a supporting  (the supporting object state
            object?          is visible)?
```

- **Pseudo object labels.** For every training QA, `object_phrases.json` lists up to five
  supporting-object phrases (extracted from the question and answer by Qwen3.5-9B). Grounding DINO
  detects them in each of the 48 frames the model sees; the boxes become a soft patch mask
  (spatial target) and per-frame detection confidences (reliability weights).
- **Heads.** A spatial head scores every visual patch and a temporal head every frame against the
  question embedding. Both are deliberately weak (one linear layer on `[v; q; v⊙q]`), so the
  backbone has to make the visual tokens object-aware.
- **What trains.** The Stage-1 language LoRA, a new vision LoRA on the attention layers (`qkv`,
  `proj`) of the top 8 of 24 vision blocks, the vision-language merger (`visual.merger`), and the two
  heads. The merger and heads are kept in bf16, as in the reported run; at their 2e-6 learning rate
  most bf16 updates round away (in the released run only 1–7% of their weights changed), so in
  practice the auxiliary losses act mainly through the vision LoRA.
- **Inference.** The heads are training-only. `merge_stage2.py` folds LoRA and aligner into a
  standard Qwen3-VL checkpoint; inference cost equals the base model's.

## Run

From the repo root, after Stage 1 (`training/stage1_sft/data/*.jsonl`, `evidence_pred_output/`):

```bash
# 1) pseudo supervision — Grounding DINO over the released phrases (eval environment)
SPLIT=train GPUS=0,1,2,3,4,5,6,7 bash training/stage2_object_centric/scripts/extract_supervision.sh
SPLIT=val   GPUS=0,1,2,3,4,5,6,7 bash training/stage2_object_centric/scripts/extract_supervision.sh

# 2) train (training environment, 8 GPUs; ~11 s per sample per GPU, i.e. ~10 h for 3 epochs)
setsid bash training/stage2_object_centric/scripts/train_stage2.sh < /dev/null >> stage2.log 2>&1 & disown

# 3) merge the best checkpoint for serving (eval environment)
python training/stage2_object_centric/merge_stage2.py \
    --ckpt training/stage2_object_centric/runs/stage2_object_centric/best \
    --output_dir training/stage2_object_centric/runs/stage2_object_centric/final_merged
```

Extraction takes 6–9 s per sample per GPU and is resumable; `LIMIT=20` makes a quick smoke
test. Training validates every 20 steps and keeps the lowest validation `L_gen` in `best/`
(reported run: step 420 of 421); it checkpoints every 50 steps and resumes automatically when
restarted. `USE_WANDB=true` logs to Weights & Biases. With fewer than 8 GPUs pass
`NUM_GPUS=<n>` and `--grad_accum <64/n>`.

## Files

| file | role |
|---|---|
| `object_phrases.json` | supporting-object phrases of the 9,472 training QA, exactly as used for the released model |
| `extract_supervision.py` | frames → Grounding DINO → one `.npz` per sample + `manifest*.jsonl` |
| `train_stage2.py` | the trainer (DDP, per-group learning rates, λ schedule, validation, checkpoints) |
| `model_wrapper.py` | Qwen3-VL + Stage-2 LoRA; `L_gen` pass and the auxiliary pass |
| `aux_heads.py`, `losses.py` | the two heads and their losses |
| `dataset.py` | pairs each Stage-1 jsonl sample with its `.npz` |
| `frame_sampler.py` | the shared frame sampling (2 FPS, ≤ 48 frames, uniform over the clip) |
| `grounding_dino.py`, `label_builder.py` | detection and the stored proposal set |
| `merge_stage2.py` | LoRA + aligner → standalone model |
| `config.py` | every default (the reported configuration) |
| `llm_object_extractor.py`, `scripts/extract_phrases.py` | how `object_phrases.json` was produced (optional) |

## Supervision format

One `.npz` per sample (T = number of frames, ≤ 48):

| array | shape | meaning |
|---|---|---|
| `frame_idx` | `(T,)` | frame indices into the clip — the same frames `L_gen` sees |
| `proposals` | `(T, 32, 4)` | normalized xyxy boxes: the detections first, then padding |
| `y_obj` | `(T, 32)` | 1 for detections, 0 for padding |
| `frame_conf` | `(T,)` | mean detection score per frame |
| `video_fps` | `()` | `frame_idx / video_fps` = seconds into the clip |

The trainer rasterizes the detected boxes into the soft patch mask at the vision tower's own grid.

## Configuration

| | |
|---|---|
| λ_spl / λ_tmp | 0.05 / 0.10, linear warm-up over the first 10% of steps, linear decay to 50% over the last 25% |
| spatial loss | positives weighted by N_neg / N_pos (clamped to [1, 20]); patches weighted by their frame's detection confidence; the sample's mean confidence scales the loss |
| temporal target | frame inside a ground-truth evidence span (20 training QA without a valid span fall back to "objects detected in the frame", scaled by confidence) |
| learning rates | language LoRA 3e-6, vision LoRA 3e-6, aligner 2e-6, heads 2e-6; AdamW (β 0.9/0.95, wd 0.01), cosine, 5% warm-up |
| schedule | 3 epochs, batch 1 × 8 GPUs × 8 accumulation = 64, seed 42 |
| video | 2 FPS, ≤ 48 frames, `VIDEO_MAX_TOKEN_NUM=448` per temporal patch (2 frames), max length 16,384 |
| Grounding DINO | `IDEA-Research/grounding-dino-base`, box / text threshold 0.30 / 0.25 |

`FPS` / `FPS_MAX_FRAMES` must be identical for extraction and training (both scripts set them):
the `.npz` frame indices refer to exactly those frames. The visual budget is 448 tokens per 2-frame
temporal patch, lower than Stage 1's `VIDEO_MAX_TOKEN_NUM=1024`, so that every 48-frame sample
fits in 16,384 tokens; clips shorter than 24 s have fewer than 48 frames in both stages.

Two practical notes: the Stage-1 jsonl and the supervision manifests store absolute clip paths, so
keep `data/clips/` where it was when you ran `convert_data.sh` (or re-run both steps after moving
it); and Stage 2 starts from the highest-step `checkpoint-*` found under
`training/stage1_sft/evidence_pred_output/` — pass `--stage1_adapter_root <checkpoint dir>` if that
folder holds more than one run.

**Relation to the paper (Sec. 4).** The paper describes the temporal target as a detection-based
presence indicator; the released configuration — the one behind the reported checkpoint — uses the
annotated evidence spans of the training QA instead, a cleaner signal of *when* the supporting
object state is visible. The spatial target is the detection-based soft mask in both.

**Regenerating the phrases.** `scripts/extract_phrases.py` re-runs the extractor (needs vLLM and a
GPU). It samples (temperature 1.0), so new phrases — and the resulting model — will differ
slightly from the released ones.
