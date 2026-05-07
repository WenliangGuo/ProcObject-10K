# ProcObject-10K Benchmark

Evaluation suite for object-centric video question answering on the **ProcObject-10K** test split (614 easy + 436 hard questions across multiple domains).

This package provides:
- A unified inference entry point for open-source VLMs (served via vLLM) and closed-source APIs (GPT, Gemini, Claude).
- Evaluation pipelines for **answering** (NLG metrics, BERTScore, LLM-as-Judge) and **grounding** (temporal evidence localization).

---

## 1. Installation

```bash
conda create -n object10k python=3.10 -y
conda activate object10k

# Core
pip install vllm transformers accelerate
pip install openai anthropic google-genai
pip install bert-score nltk pycocoevalcap
pip install opencv-python decord pillow tqdm
```

Set API keys for closed-source models / GPT judge:

```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export GOOGLE_API_KEY=...
```

---

## 2. Data

### 2.1 QA file

`data/testing.json` ships with the repo. It is a dict with two keys (`easy`: 614 items, `hard`: 436 items); each item looks like:

```json
{
  "id": 481,
  "domain": "Cooking & Food",
  "task": "Pinwheels",
  "source": "CaptainCook4D",
  "video_path": "videos/captaincook4d/resolution_360p/10_48_360p.mp4",
  "clip_start": 260.687,
  "clip_end": 412.152,
  "qa_type": "forward",
  "question": "...",
  "answer": "..."
}
```

### 2.2 Source videos — download

ProcObject-10K reuses clips from four public instructional-video datasets. Download each from its original source and place the videos under a single `videos/` root, mirroring the prefixes used in `video_path`:

| `video_path` prefix          | Source dataset  | Where to obtain                                              |
|------------------------------|-----------------|--------------------------------------------------------------|
| `videos/captaincook4d/...`   | CaptainCook4D   | https://captaincook4d.github.io/captain-cook/                |
| `videos/coin/...`            | COIN            | https://coin-dataset.github.io/                              |
| `videos/egoper/...`          | EgoPER          | https://github.com/robert80203/EgoPER_official               |
| `videos/holoassist/...`      | HoloAssist      | https://holoassist.github.io/                                |

Each source has its own license / access form — follow their instructions to get the raw `.mp4` files.

### 2.3 Folder layout

After downloading, organize like this (the `videos/` root can live anywhere on disk):

```
<VIDEO_ROOT>/
└── videos/
    ├── captaincook4d/resolution_360p/<video_id>.mp4   # 301 clips
    ├── coin/<video_id>.mp4                            # 66  clips
    ├── egoper/<task>/<video_id>.mp4                   # 227 clips
    └── holoassist/<video_id>.mp4                      # 456 clips
```

The exact subfolder layout under each source must match the `video_path` strings in `data/testing.json`. After downloading, you can list the expected paths to verify your local layout:

```bash
python -c "
import json
d = json.load(open('data/testing.json'))
for split in d.values():
    for it in split[:3]: print(it['video_path'])
"
```

### 2.4 Point the QA file at your videos

`video_path` entries in `data/testing.json` are **relative** to your `<VIDEO_ROOT>` (e.g. `videos/captaincook4d/resolution_360p/10_48_360p.mp4`). The model runners resolve `video_path` as-is, so before running inference, rewrite the field to point at your local copy:

```bash
python -c "
import json
ROOT = '/path/to/VIDEO_ROOT'    # the directory that contains the 'videos/' folder
d = json.load(open('data/testing.json'))
for split in d.values():
    for it in split:
        if not it['video_path'].startswith('/'):
            it['video_path'] = f\"{ROOT}/{it['video_path']}\"
json.dump(d, open('data/testing.json','w'), indent=2)
"
```

Run this **once**. Re-running it on already-absolute paths is a no-op (the `startswith('/')` guard skips them).

### 2.5 Sanity check

```bash
python -c "
import json, os
d = json.load(open('data/testing.json'))
missing = [it['video_path'] for s in d.values() for it in s if not os.path.exists(it['video_path'])]
print(f'missing videos: {len(missing)}')
print('\n'.join(missing[:5]))
"
```

---

## 3. Running inference

### 3.1 Open-source models (vLLM)

Start a vLLM server, then call `run_inference.py`:

```bash
# Terminal 1 — serve the model
bash scripts/serve_vllm.sh Qwen/Qwen3-VL-8B-Instruct 8000 0,1,2,3

# Terminal 2 — run inference
python run_inference.py \
    --model_type qwen3_vl \
    --model_name Qwen/Qwen3-VL-8B-Instruct \
    --data_file data/testing.json \
    --output_dir pred_results \
    --num_frames 64 \
    --api_base http://localhost:8000/v1
```

Supported `--model_type` values: `qwen3_vl`, `internvl3_5`, `llava_ov`, `gpt`, `gemini`, `claude`, `text_llm`.

### 3.2 Closed-source APIs

```bash
python run_inference.py --model_type gpt    --model_name gpt-5.4-mini             --data_file data/testing.json --output_dir pred_results
python run_inference.py --model_type claude --model_name claude-sonnet-4-6        --data_file data/testing.json --output_dir pred_results
python run_inference.py --model_type gemini --model_name gemini-3.1-flash-lite-preview --data_file data/testing.json --output_dir pred_results
```

### 3.3 Batch all open-source models

```bash
bash scripts/run_all.sh                       # all 8 GPUs, defaults
bash scripts/run_all.sh 0,1,2,3               # 4 GPUs
bash scripts/run_all.sh 0,1,2,3 data/testing.json 64 8000 32768
```

Predictions are saved as `pred_results/<model_name>_predictions.json`.

### 3.4 Sharded inference (optional)

For long runs, split the test set across processes:

```bash
python scripts/shard_data.py --input data/testing.json --output_prefix data/test --num_shards 4
# … run inference on each shard with a different --data_file …
python scripts/merge_shards.py --shards pred_results/<m>_s0.json pred_results/<m>_s1.json ... --output pred_results/<m>_predictions.json
```

---

## 4. Evaluation

### 4.1 Grounding + answering metrics (no LLM)

```bash
bash scripts/run_eval_all.sh
```

Iterates over every `pred_results/*_predictions.json` and writes:
- `eval_results/<model>_grounding.json` + `_summary.json`
- `eval_results/<model>_answering.json` + `_summary.json`

Or run a single file:

```bash
python evaluation/evaluate_grounding.py --pred_file pred_results/qwen3_vl_predictions.json --output_dir eval_results
python evaluation/evaluate_answering.py --pred_file pred_results/qwen3_vl_predictions.json --output_dir eval_results
```

### 4.2 BERTScore

```bash
python evaluation/bertscore_eval.py --pred_file pred_results/qwen3_vl_predictions.json --output_dir eval_results
```

### 4.3 LLM-as-Judge

**GPT judge (OpenAI API):**
```bash
bash scripts/run_gpt_judge.sh                 # all preds, gpt-4o-mini, 8 workers
bash scripts/run_gpt_judge.sh gpt-4o-mini 16  # 16 concurrent workers
bash scripts/run_gpt_judge.sh gpt-4o-mini 16 single pred_results/qwen3_vl_predictions.json
```

**Local judge (vLLM-served Qwen / Llama):**
```bash
bash scripts/llama_judge.sh 0 8001                                          # all preds
bash scripts/llama_judge.sh 0 8001 pred_results/qwen3_vl_predictions.json   # single file
```

Judge outputs go to `eval_results/<judge_name>_as_judge/<model>_llm_judge.json` plus a `_summary.json`.

---

## 5. End-to-end recipe

```bash
# 1. Inference
bash scripts/serve_vllm.sh Qwen/Qwen3-VL-8B-Instruct 8000 0,1,2,3
python run_inference.py --model_type qwen3_vl --data_file data/testing.json --output_dir pred_results

# 2. Metrics
bash scripts/run_eval_all.sh

# 3. LLM judge (optional)
bash scripts/run_gpt_judge.sh
```

Final per-model scores are in `eval_results/*_summary.json`.
