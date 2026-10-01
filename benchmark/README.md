# Benchmark

Evaluates a model on the 1,050 test QA. One inference pass produces a prediction file; it is scored
on two independent axes:

- **answering** — Sentence Similarity (S.), BERTScore-F1 (B.), LLM-as-Judge 0–5 (J.)
- **grounding** — mIoU / mIoP / mIoG over the predicted evidence intervals, and Recall@IoU>0.3

overall and per temporal-search pattern (Multi-hop Reasoning / Needle-in-a-Haystack).

```bash
conda activate procobject-eval

# 1. inference -> benchmark/pred_results/<name>_predictions.json
MODEL=Qwen/Qwen3-VL-4B-Instruct bash benchmark/scripts/run_sharded.sh 0,1,2,3     # one vLLM server per GPU
python benchmark/run_inference.py --model_type gpt --model_name gpt-5.4-mini          # API model

# 2. scoring + table (needs 1-2 GPUs for the two local judges)
bash benchmark/scripts/evaluate.sh benchmark/pred_results/Qwen3-VL-4B-Instruct_predictions.json
```

`evaluate.sh` prints the table and writes everything to `benchmark/eval_results/`;
`python benchmark/summarize.py <name> ...` prints it again later and warns if any question is
missing, failed or unjudged. The local judges need Hugging Face access to the gated
`meta-llama/Llama-3.2-3B-Instruct`.

Everything resumes: re-running `run_inference.py` / `run_sharded.sh` retries failed answers (a
missing video or an API error is stored as `ERROR: ...`), and the judge re-scores only answers that
changed.

## Models

| `--model_type` | for | notes |
|---|---|---|
| `vllm` | any open-source VLM served by vLLM (Qwen3-VL, InternVL3.5, our fine-tuned model) | `--api_base` of the server; `scripts/run_sharded.sh` starts one server per GPU |
| `gpt` | OpenAI API | `OPENAI_API_KEY`; images sent with `detail="low"` |
| `claude` | Anthropic API | `ANTHROPIC_API_KEY` |
| `gemini` | Google Gemini API | `GOOGLE_API_KEY` |
| `text_llm` | text-only LLM served by vLLM | blind baseline: question only |

`--blind` turns any model into a question-only baseline (blind system prompt, `_blind` output
name). `scripts/run_baselines.sh [gpu_ids]` serves and runs all open-source models of the paper's
Table 1 in turn (tensor parallel over the given GPUs).

## Protocol

These settings produce the reported numbers; keep them when comparing against the paper.

- **Frames**: N frames uniformly sampled over the clip, resized to 512×512, each sent as an image
  preceded by `[Timestamp: <t>s]` (seconds from the clip start), then the question.
  **64** frames for the baselines, **48** for our fine-tuned model (its training budget). The
  fine-tuned model is trained on native video input (2 FPS, no system prompt) but evaluated with
  this same image-sequence protocol as every baseline; feeding it video instead gives different
  numbers.
- **Prompt**: `prompts/system_prompt.txt` (blind runs: `prompts/system_prompt_blind.txt`). The model
  must return `{"answer": "...", "evidence": [[start, end], ...]}`; text that is not valid JSON is
  kept as the answer with no evidence.
- **Decoding**: greedy (temperature 0).
- **Grounding**: interval sets are merged before scoring, so several disjoint predicted spans are
  compared with the union of the ground truth. mIoU / mIoP / mIoG average over answers that contain
  evidence; Recall@0.3 counts over all questions. Intervals are taken as given — a reversed
  `[s, e]` with `e < s` is not swapped — exactly as for the paper tables.
- **J.**: four 0–5 dimensions (correctness, detail, context, temporal; prompts in
  `evaluation/prompts.py`), averaged; `evaluate.sh` averages two local judges, Qwen3-4B and
  Llama-3.2-3B. An OpenAI judge can be added with
  `python benchmark/evaluation/llm_judge.py --judge_model gpt-4o-mini --judge_api_base https://api.openai.com/v1 --max_tokens 16 --pred_file ...`;
  `summarize.py` averages every judge it finds. J. values from different judge sets are not
  comparable, and a single judge varies run-to-run about 10× more than the two-judge mean.

## Videos

The harness reads the clips `data/clips/<clip_id>.mp4` built by `preprocess/prepare_videos.py`
(`--clip_dir` / `$PROCOBJECT_CLIP_DIR` to move them). `--video_root DIR` (or
`$PROCOBJECT_VIDEO_ROOT`) reads the full source videos instead — laid out like the QA
`video_path`, i.e. `DIR/<source>/...` — and seeks to each clip window; this is how the paper
tables were produced. On our fine-tuned model both give the same result within run-to-run noise.

## Files

| path | role |
|---|---|
| `run_inference.py` | the inference entry point (resumable; questions about one clip share one frame extraction) |
| `models/` | `base.py` (clip grouping, threading, resume) and `runners.py` (one class per API family) |
| `evaluation/evaluate_grounding.py` | mIoU / mIoP / mIoG / R@0.3 |
| `evaluation/evaluate_answering.py` | Sentence Similarity + BERTScore-F1 |
| `evaluation/llm_judge.py`, `prompts.py` | the 0–5 judge (any OpenAI-compatible endpoint) |
| `summarize.py` | the result table (+ completeness check) |
| `utils.py` | frame extraction, response parsing, QA / prediction I/O |
| `scripts/run_sharded.sh` | data-parallel inference with one vLLM server per GPU (`shard_data.py`, `merge_shards.py`) |
| `scripts/run_baselines.sh` | the paper's open-source baselines, one after another |
| `scripts/evaluate.sh` | grounding + answering + both local judges + table |
| `prompts/` | the frozen system prompts |

## Notes

- Two runs using the same vLLM ports interfere silently. Defaults: `run_sharded.sh` 8200+,
  judges 8300+, `run_baselines.sh` 8000; give concurrent runs different ports
  (`run_sharded.sh <gpus> <port>`, `JUDGE_PORT=`, `PORT=`).
- API baselines were run with their default reasoning settings (the paper's GPT row is
  `gpt-5.4-mini`; models that reject `temperature=0` are not supported as is).
- `EVAL_DIR=` keeps a re-evaluation from overwriting earlier results.
- Merge fine-tuned checkpoints in this environment: a model saved under transformers 5.x has a
  config vLLM 0.17 cannot load.
