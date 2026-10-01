"""Merge a Stage-2 checkpoint into a standalone Qwen3-VL model for serving.

    python training/stage2_object_centric/merge_stage2.py \
        --ckpt training/stage2_object_centric/runs/stage2_object_centric/best \
        --output_dir training/stage2_object_centric/runs/stage2_object_centric/final_merged

Merges the LoRA (`<ckpt>/lora/`) and the tuned aligner (`<ckpt>/extras.pt`) into
the base model. The auxiliary heads are training-only and are not included.
Run it in the evaluation environment (transformers 4.57): a model saved under
transformers 5.x has a config that vLLM 0.17 cannot load.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def _load_extras_into_model(model, extras_path: Path) -> tuple[int, int]:
    """Load non-LoRA parameters saved by train_stage2.py into the PEFT model."""
    extras = torch.load(extras_path, map_location="cpu", weights_only=False)
    state = model.state_dict()
    loaded = 0
    skipped = 0
    for key, value in extras.items():
        target = state.get(key)
        if target is None or target.shape != value.shape:
            skipped += 1
            continue
        target.copy_(value.to(device=target.device, dtype=target.dtype))
        loaded += 1
    return loaded, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Checkpoint dir containing lora/")
    ap.add_argument("--base_model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = ap.parse_args()

    ckpt = Path(args.ckpt).resolve()
    adapter_dir = ckpt / "lora"
    if not adapter_dir.exists():
        raise FileNotFoundError(f"{adapter_dir} not found")

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    print(f"[merge] base   = {args.base_model}")
    print(f"[merge] lora   = {adapter_dir}")
    print(f"[merge] output = {out_dir}")
    print(f"[merge] dtype  = {args.dtype}")

    print("[merge] loading base model...")
    base = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    print("[merge] applying LoRA adapter...")
    model = PeftModel.from_pretrained(base, str(adapter_dir))

    extras_path = ckpt / "extras.pt"
    if extras_path.exists():
        print(f"[merge] loading extras = {extras_path}")
        loaded, skipped = _load_extras_into_model(model, extras_path)
        print(f"[merge] extras loaded={loaded}, skipped={skipped}")
        if skipped:
            raise RuntimeError(f"{skipped} tensors of {extras_path} do not match the base model")
    else:
        print("[merge] no extras.pt found; only LoRA weights will be merged")

    print("[merge] merging and unloading...")
    merged = model.merge_and_unload()

    print("[merge] saving merged model...")
    merged.save_pretrained(out_dir, safe_serialization=True)

    print("[merge] saving processor/tokenizer from base...")
    proc = AutoProcessor.from_pretrained(args.base_model)
    proc.save_pretrained(out_dir)

    print(f"[merge] done -> {out_dir}")


if __name__ == "__main__":
    main()
