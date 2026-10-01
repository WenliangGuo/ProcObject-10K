# Stage 1 — evidence-prediction SFT

LoRA fine-tuning of `Qwen/Qwen3-VL-4B-Instruct` with [ms-swift](https://github.com/modelscope/ms-swift)
on the 9,472 training QA. The target is the full structured answer,

```json
{"answer": "...", "evidence": [[start, end], ...]}
```

so the model learns to answer and to localize its evidence. Stage 2 continues this adapter.

## Run

From the repo root, after `preprocess/prepare_videos.py` has built `data/clips/`:

```bash
bash training/stage1_sft/scripts/convert_data.sh   # -> training/stage1_sft/data/{train,val}.jsonl
bash training/stage1_sft/scripts/train.sh 8        # -> training/stage1_sft/evidence_pred_output/
```

| file | role |
|---|---|
| `convert_data.py` | QA → ms-swift JSONL: `<video>` + question → JSON target, video = `data/clips/<clip_id>.mp4` |
| `val_ids.json` | the 474 QA held out for validation (train 8,998 / val 474) |
| `scripts/train.sh` | `swift sft` with the reported hyperparameters; resumes from the newest checkpoint |

The conversion is deterministic and reproduces the reported `train.jsonl` / `val.jsonl` exactly,
sample order included. If some clips are missing, those QA are skipped and nothing else moves
between train and val.

## Hyperparameters

| | |
|---|---|
| LoRA | rank 16, alpha 32, all linear layers of the language model (vision tower and aligner frozen) |
| optimization | lr 5e-5, cosine, 5% warm-up, weight decay 0.01, 3 epochs |
| batch | 1 per GPU × 8 GPUs × 8 accumulation steps = 64 |
| video | 2 FPS, at most 48 frames, `VIDEO_MAX_TOKEN_NUM=1024`, max length 16,384 tokens |
| precision | bf16, FlashAttention-2, gradient checkpointing, Liger kernel |

`train.sh N` sets gradient accumulation to 64 / N, so the effective batch stays 64 on 1, 2, 4 or 8
GPUs. Rank and alpha must stay at 16 / 32: Stage 2 loads this adapter as is. The 474 validation QA
are a random 5% of the training QA (not clip-disjoint) and serve only to monitor training.
