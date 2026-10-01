<div align="center">

# ProcObject-10K

### Benchmarking Object-Centric Procedural Understanding in Instructional Videos

[Wenliang Guo](https://github.com/WenliangGuo) · [Yu Kong](https://www.egr.msu.edu/~yukong/)<br>
Michigan State University

**NeurIPS 2026 · Evaluations & Datasets Track**

[![arXiv](https://img.shields.io/badge/arXiv-2512.03479-b31b1b.svg)](https://arxiv.org/abs/2512.03479)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-ProcObject--10K-ffd21e)](https://huggingface.co/datasets/BrightGuo/ProcObject-10K)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-ProcObject--Qwen3--VL--4B-ffd21e)](https://huggingface.co/BrightGuo/ProcObject-Qwen3-VL-4B)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY-NC 4.0](https://img.shields.io/badge/data-CC%20BY--NC%204.0-lightgrey.svg)](data/LICENSE)

</div>

**ProcObject-10K** is a grounded VideoQA benchmark for object-centric procedural reasoning: a model
watches an instructional video clip, answers an open-ended question about how an object's state
evolves, and localizes the time intervals that support its answer.

This repository contains everything needed to use the benchmark and reproduce our results:

- 📦 **the annotations** — 10,522 QA in [`data/`](data/) (train 9,472 / test 1,050)
- 🎬 **video preprocessing** — scripts that turn the four source datasets into the exact clips the QA refer to
- 📊 **the evaluation harness** — inference for vLLM-served and API models, grounding + answering metrics, LLM-as-Judge
- 🔧 **object-centric SFT** — the two-stage fine-tuning recipe for Qwen3-VL behind our best model

## Contents

- [The benchmark](#the-benchmark)
- [Installation](#installation)
- [Data and videos](#data-and-videos)
- [Evaluate a model](#evaluate-a-model)
- [Object-centric fine-tuning](#object-centric-fine-tuning)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Citation](#citation) · [License](#license)

## The benchmark
<p align="center"><img src="assets/data_statistics.png" width="55%" alt="Dataset statistics"></p>

| | |
|---|---|
| **QA pairs** | 10,522 open-ended, each with temporal evidence (1.74 intervals on average) |
| **Videos** | 1,799 source videos · 3,338 clips (64 h; 72 s per question on average) · ego- and exocentric |
| **Coverage** | 137 tasks in 9 domains, from CaptainCook4D, EgoPER, HoloAssist and COIN |
| **Split** | video-disjoint: 9,472 train / 1,050 test (210 per QA type) |
| **Metrics** | answering: Sentence Sim. · BERTScore · LLM-as-Judge — grounding: mIoU · mIoP · mIoG |

## Installation

Two environments (pinned versions in [`requirements/`](requirements/)):

```bash
# evaluation: inference (vLLM / APIs), metrics, judges, Stage-2 pseudo labels, merging
conda create -n procobject-eval python=3.10 -y && conda activate procobject-eval
pip install -r requirements/eval.txt

# training: Stage 1 (ms-swift) and Stage 2
conda create -n procobject-train python=3.11 -y && conda activate procobject-train
pip install -r requirements/train.txt && pip install flash-attn==2.8.3 --no-build-isolation
```

Also needed: `ffmpeg` for video preprocessing (`conda install -c conda-forge ffmpeg`), `curl`, and a
Hugging Face login with access to the gated `meta-llama/Llama-3.2-3B-Instruct` (one of the two
judges). The fine-tuning recipe was run on 8 GPUs with 48 GB or more each; the clips take ~43 GB.

## Data and videos

**Annotations** are in [`data/training.json`](data/training.json) and
[`data/testing.json`](data/testing.json). Each record:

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

`evidence` is in seconds relative to `clip_start`. Field reference, per-split counts and notes for
users of the earlier Hugging Face release: [`data/README.md`](data/README.md).

**Videos are not redistributed** — please obtain each source dataset from its authors (some require
a short access request), then build the clips:

| Dataset | Access |
|---|---|
| [CaptainCook4D](https://captaincook4d.github.io/captain-cook/) | public [downloader](https://github.com/CaptainCook4D/downloader) (GoPro 360p) |
| [COIN](https://coin-dataset.github.io/) | YouTube — `preprocess/download_coin.py` fetches the 627 videos we use; or request the authors' copy |
| [EgoPER](https://github.com/robert80203/EgoPER_official) | request by email to the authors |
| [HoloAssist](https://holoassist.github.io/) | public download (`video_pitch_shifted.tar`) |

```bash
python preprocess/prepare_videos.py \
    --captaincook4d /data/captain_cook_4d --coin /data/COIN/videos \
    --egoper /data/EgoPER --holoassist /data/HoloAssist/video_pitch_shifted
# -> data/clips/<clip_id>.mp4  (3,338 clips, ~43 GB; --qa data/testing.json for the 294 test clips only)
```

The script finds each video by name wherever it sits under the folder you pass, cuts every QA
window with the same ffmpeg command we used (with our ffmpeg 6.1.1 the clips are byte-identical to
our training clips), and checks every clip's duration. Details: [`preprocess/README.md`](preprocess/README.md).

## Evaluate a model

```bash
conda activate procobject-eval

# 1. inference on the 1,050 test QA: an open-source model via vLLM (one server per GPU) ...
MODEL=Qwen/Qwen3-VL-4B-Instruct bash benchmark/scripts/run_sharded.sh 0,1,2,3
#    ... or an API model
python benchmark/run_inference.py --model_type gpt --model_name gpt-5.4-mini

# 2. grounding, answering and the 0-5 LLM judge (Qwen3-4B + Llama-3.2-3B, served locally), then the table
bash benchmark/scripts/evaluate.sh benchmark/pred_results/Qwen3-VL-4B-Instruct_predictions.json
```

`--model_type` is `vllm` (any vLLM-served VLM), `gpt`, `claude`, `gemini` or `text_llm`; `--blind`
gives the question-only baseline. To evaluate our fine-tuned model directly:

```bash
MODEL=BrightGuo/ProcObject-Qwen3-VL-4B NAME=procobject_ft NUM_FRAMES=48 bash benchmark/scripts/run_sharded.sh 0,1,2,3
bash benchmark/scripts/evaluate.sh benchmark/pred_results/procobject_ft_predictions.json
```

Protocol, metrics and judges: [`benchmark/README.md`](benchmark/README.md).

## Object-centric fine-tuning

<p align="center">
<b>Stage 1</b> — evidence-prediction SFT &nbsp;➜&nbsp;
<b>Stage 2</b> — the same LoRA + spatial/temporal auxiliary heads on pseudo object labels &nbsp;➜&nbsp;
<b>merge</b> — heads removed, plain generative inference
</p>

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

Hyperparameters, the pseudo-label format and every config knob:
[`training/stage1_sft/README.md`](training/stage1_sft/README.md) ·
[`training/stage2_object_centric/README.md`](training/stage2_object_centric/README.md).

## Results

<p align="center"><img src="assets/results_radar.png" width="88%" alt="Per-QA-type results"></p>

## Repository layout

```
data/                       QA annotations (training.json, testing.json) + data card
preprocess/                 source videos -> data/clips/<clip_id>.mp4 (prepare_videos.py, download_coin.py)
benchmark/                  inference (vLLM / API models), metrics, LLM-as-Judge, result table
training/
  stage1_sft/               Stage 1: evidence-prediction LoRA SFT (ms-swift)
  stage2_object_centric/    Stage 2: pseudo object supervision + spatial/temporal auxiliary heads
requirements/               pinned environments: eval / train
assets/                     figures for this README
```

## Citation

```bibtex
@inproceedings{guo2026procobject,
  title     = {{ProcObject-10K}: Benchmarking Object-Centric Procedural Understanding in Instructional Videos},
  author    = {Guo, Wenliang and Kong, Yu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Evaluations and Datasets Track},
  year      = {2026},
  url       = {https://arxiv.org/abs/2512.03479}
}
```

Please also cite the source datasets: CaptainCook4D (Peddi et al., NeurIPS 2024), EgoPER (Lee et
al., CVPR 2024), HoloAssist (Wang et al., ICCV 2023) and COIN (Tang et al., CVPR 2019).

## License

- **Code**: MIT — [`LICENSE`](LICENSE).
- **Annotations** (`data/`): CC BY-NC 4.0 — [`data/LICENSE`](data/LICENSE).
- **Videos**: not included; they remain under the licenses of CaptainCook4D, COIN, EgoPER and
  HoloAssist. Please review and follow each license.

## Acknowledgements

ProcObject-10K is built on [CaptainCook4D](https://captaincook4d.github.io/captain-cook/),
[EgoPER](https://github.com/robert80203/EgoPER_official), [HoloAssist](https://holoassist.github.io/)
and [COIN](https://coin-dataset.github.io/) — we thank their authors. Fine-tuning uses
[ms-swift](https://github.com/modelscope/ms-swift), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)
and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO); serving uses
[vLLM](https://github.com/vllm-project/vllm).
