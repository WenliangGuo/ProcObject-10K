"""Configuration for Stage 2 (object-centric fine-tuning).

The defaults are the configuration behind the released checkpoint. Paths are
derived from the repository root (override with ``PROCOBJECT_ROOT``) and can be
overridden on the command line.
"""
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROCOBJECT_ROOT", Path(__file__).resolve().parents[2]))
STAGE1_DIR = PROJECT_ROOT / "training/stage1_sft"
STAGE2_DIR = PROJECT_ROOT / "training/stage2_object_centric"


@dataclass
class SupervisionConfig:
    train_jsonl: Path = STAGE1_DIR / "data/train.jsonl"
    val_jsonl: Path = STAGE1_DIR / "data/val.jsonl"
    output_dir: Path = STAGE2_DIR / "supervision_out"
    # Supporting-object phrases of every training QA (released; regenerate with
    # scripts/extract_phrases.py).
    phrases_file: Path = STAGE2_DIR / "object_phrases.json"

    grounding_model: str = "IDEA-Research/grounding-dino-base"
    grounding_box_threshold: float = 0.30
    grounding_text_threshold: float = 0.25
    grounding_device: str = os.environ.get("GROUNDING_DEVICE", "cuda:0")
    num_proposals: int = 32  # boxes stored per frame (detections first, then padding)


@dataclass
class TrainConfig:
    # Stage-1 ms-swift output dir; Stage 2 continues its newest checkpoint.
    stage1_adapter_root: Path = STAGE1_DIR / "evidence_pred_output"
    train_jsonl: Path = STAGE1_DIR / "data/train.jsonl"
    val_jsonl: Path = STAGE1_DIR / "data/val.jsonl"
    supervision_dir: Path = STAGE2_DIR / "supervision_out"
    output_dir: Path = STAGE2_DIR / "runs/stage2_object_centric"

    model_name: str = "Qwen/Qwen3-VL-4B-Instruct"
    # Must match Stage 1 so Stage 2 continues the same adapter.
    lora_rank: int = 16
    lora_alpha: int = 32
    # Vision LoRA on the top third of the vision blocks (8 of 24).
    vision_lora_top_ratio: float = 0.33

    # Per-group learning rates (the aligner is tuned as well).
    lr_lora_lang: float = 3e-6
    lr_lora_vision: float = 3e-6
    lr_aux: float = 2e-6
    lr_aligner: float = 2e-6
    weight_decay: float = 0.01
    epochs: int = 3
    grad_accum: int = 8          # x 8 GPUs, batch 1 per GPU
    warmup_ratio: float = 0.05
    max_length: int = 16384

    # L = L_gen + lambda_spatial * L_spl + lambda_temporal * L_tmp; both lambdas
    # warm up over the first 10% of steps and decay to 50% over the last 25%.
    lambda_spatial: float = 0.05
    lambda_temporal: float = 0.1

    num_workers: int = 2
    seed: int = 42
    val_every_steps: int = 20    # best checkpoint = lowest validation L_gen
    val_max_samples: int = 0     # 0 = whole validation set

    wandb_project: str = "procobject_stage2"
