<div align="center">

# Benchmarking and Learning Object-Centric Procedural Understanding in Instructional Videos

[Wenliang Guo](https://github.com/WenliangGuo) · [Yu Kong](https://www.egr.msu.edu/~yukong/)<br>
Michigan State University

**NeurIPS 2026 · Evaluations & Datasets Track**

[![Project Page](https://img.shields.io/badge/Project-Page-1e66d0.svg)](https://wenliangguo.github.io/ProcObject-10K-Page/)
[![arXiv](https://img.shields.io/badge/arXiv-2512.03479-b31b1b.svg)](https://arxiv.org/abs/2512.03479)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-ProcObject--10K-ffd21e)](https://huggingface.co/datasets/BrightGuo/ProcObject-10K)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-ProcObject--Qwen3--VL--4B-ffd21e)](https://huggingface.co/BrightGuo/ProcObject-Qwen3-VL-4B)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Video%20QA-ffd21e)](https://huggingface.co/spaces/hugging-apps/procobject-video-qa)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY-NC 4.0](https://img.shields.io/badge/data-CC%20BY--NC%204.0-lightgrey.svg)](data/LICENSE)

</div>

<p align="center"><img src="assets/teaser_qa_types.png" width="100%" alt="An action-focused QA from earlier benchmarks next to one example of each of the five object-centric QA types in ProcObject-10K"></p>

## Abstract

Procedural activities are fundamentally driven by object state transitions, yet existing instructional
video benchmarks remain action-centric and cannot evaluate whether models reason about how objects
evolve toward task completion. In this work, we introduce **ProcObject-10K**, the first benchmark that
jointly evaluates object-centric reasoning and temporal evidence grounding in instructional videos,
across both egocentric and exocentric views. It comprises 10,522 open-ended VideoQA pairs grounded in
1,799 videos, spanning 137 tasks across 9 domains and five reasoning types covering preconditions,
state evolution, counterfactuals, mistakes, and readiness. Benchmarking 13 leading MLLMs reveals a
substantial answering-grounding gap: models produce plausible answers while failing to localize the
supporting evidence (mIoU < 45%), exposing their reliance on linguistic priors rather than recognizing
and reasoning about the object dynamics. As a step toward closing this gap, we further provide an
object-centric supervised fine-tuning baseline with pseudo object-level supervision and
spatial-temporal constraints. Models fine-tuned on ProcObject-10K not only improve on the benchmark
itself, but also transfer effectively to other grounded VideoQA and embodied planning tasks.

<p align="center"><img src="assets/data_overview.png" width="100%" alt="ProcObject-10K data generation pipeline and dataset statistics"></p>

## Installation

```bash
# evaluation: inference (vLLM / APIs), metrics, judges, Stage-2 pseudo labels, merging
conda create -n procobject-eval python=3.10 -y && conda activate procobject-eval
pip install -r requirements/eval.txt

# training: Stage 1 (ms-swift) and Stage 2
conda create -n procobject-train python=3.11 -y && conda activate procobject-train
pip install -r requirements/train.txt && pip install flash-attn==2.8.3 --no-build-isolation
```

Also needed: `ffmpeg`, `curl`, and Hugging Face access to `meta-llama/Llama-3.2-3B-Instruct` (a judge).

## Data

[`data/training.json`](data/training.json) (9,472) and [`data/testing.json`](data/testing.json) (1,050),
video-disjoint; `evidence` is in seconds relative to `clip_start`. Fields: [`data/README.md`](data/README.md).

```json
{
  "id": 440,
  "clip_id": "4afee2fd12de",
  "source": "CaptainCook4D", "domain": "Cooking & Food", "task": "Pinwheels",
  "video_path": "captaincook4d/resolution_360p/10_26_360p.mp4",
  "clip_start": 171.001, "clip_end": 258,
  "qa_type": "Object State Evolution",
  "reasoning": "Multi-hop Reasoning",
  "question": "How does the state of the tortilla roll change from the start of the sequence until the end?",
  "answer": "The tortilla roll starts as a single rolled tortilla on a plate. Toothpicks are inserted ...",
  "evidence": [[0, 36], [43, 53], [77, 87]]
}
```

Videos are not redistributed. Get them from the source datasets, then cut the clips:

| Dataset | Access |
|---|---|
| [CaptainCook4D](https://captaincook4d.github.io/captain-cook/) | [downloader](https://github.com/CaptainCook4D/downloader) (GoPro 360p) |
| [COIN](https://coin-dataset.github.io/) | `preprocess/download_coin.py`, or the authors' copy |
| [EgoPER](https://github.com/robert80203/EgoPER_official) | request from the authors |
| [HoloAssist](https://holoassist.github.io/) | `video_pitch_shifted.tar` |

```bash
python preprocess/prepare_videos.py \
    --captaincook4d /data/captain_cook_4d --coin /data/COIN/videos \
    --egoper /data/EgoPER --holoassist /data/HoloAssist/video_pitch_shifted
# -> data/clips/<clip_id>.mp4  (3,338 clips, ~43 GB; --qa data/testing.json for the 294 test clips only)
```

## Evaluation

```bash
conda activate procobject-eval

# 1. inference on the 1,050 test QA: an open-source model via vLLM (one server per GPU) ...
MODEL=Qwen/Qwen3-VL-4B-Instruct bash benchmark/scripts/run_sharded.sh 0,1,2,3
#    ... or an API model
python benchmark/run_inference.py --model_type gpt --model_name gpt-5.4-mini

# 2. grounding, answering and the 0-5 LLM judge (Qwen3-4B + Llama-3.2-3B, served locally), then the table
bash benchmark/scripts/evaluate.sh benchmark/pred_results/Qwen3-VL-4B-Instruct_predictions.json

# our fine-tuned model
MODEL=BrightGuo/ProcObject-Qwen3-VL-4B NAME=procobject_ft NUM_FRAMES=48 bash benchmark/scripts/run_sharded.sh 0,1,2,3
bash benchmark/scripts/evaluate.sh benchmark/pred_results/procobject_ft_predictions.json
```

`--model_type`: `vllm`, `gpt`, `claude`, `gemini`, `text_llm`; `--blind` for question-only.
Details: [`benchmark/README.md`](benchmark/README.md).

## Object-centric fine-tuning

<p align="center"><img src="assets/object_sft.png" width="90%" alt="Object-centric SFT: pseudo object labels from Qwen3.5 and Grounding DINO supervise training-only temporal and spatial heads"></p>

```bash
# Stage 1 — LoRA SFT of Qwen3-VL-4B on answer + evidence (procobject-train, 8 GPUs)
bash training/stage1_sft/scripts/convert_data.sh
bash training/stage1_sft/scripts/train.sh 8

# Stage 2 — pseudo object labels: Grounding DINO on the released object phrases (procobject-eval)
SPLIT=train GPUS=0,1,2,3,4,5,6,7 bash training/stage2_object_centric/scripts/extract_supervision.sh
SPLIT=val   GPUS=0,1,2,3,4,5,6,7 bash training/stage2_object_centric/scripts/extract_supervision.sh
#         — object-centric training (procobject-train, 8 GPUs)
bash training/stage2_object_centric/scripts/train_stage2.sh

# merge (procobject-eval) and evaluate like any other model, with 48 frames (the training frame budget)
python training/stage2_object_centric/merge_stage2.py \
    --ckpt training/stage2_object_centric/runs/stage2_object_centric/best \
    --output_dir training/stage2_object_centric/runs/stage2_object_centric/final_merged
MODEL=training/stage2_object_centric/runs/stage2_object_centric/final_merged \
NAME=procobject_ft NUM_FRAMES=48 bash benchmark/scripts/run_sharded.sh 0,1,2,3,4,5,6,7
bash benchmark/scripts/evaluate.sh benchmark/pred_results/procobject_ft_predictions.json
```

Details: [`training/stage1_sft/README.md`](training/stage1_sft/README.md) ·
[`training/stage2_object_centric/README.md`](training/stage2_object_centric/README.md).

## Citation

```bibtex
@inproceedings{guo2026procobject,
  title     = {Benchmarking and Learning Object-Centric Procedural Understanding in Instructional Videos},
  author    = {Guo, Wenliang and Kong, Yu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Evaluations and Datasets Track},
  year      = {2026},
  url       = {https://arxiv.org/abs/2512.03479}
}
```

Please also cite CaptainCook4D, EgoPER, HoloAssist and COIN.

## License

Code: MIT ([`LICENSE`](LICENSE)). Annotations: CC BY-NC 4.0 ([`data/LICENSE`](data/LICENSE)).
Videos are not included and remain under their source datasets' licenses.
