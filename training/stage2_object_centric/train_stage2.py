"""Stage 2: object-centric fine-tuning.

    L = L_gen + lambda_spatial(t) * L_spl + lambda_temporal(t) * L_tmp

Continues the Stage-1 LoRA, adds vision LoRA on the top vision blocks, tunes
the aligner and trains the two auxiliary heads. Launch with torchrun (see
scripts/train_stage2.sh). Checkpoints every 50 steps (auto-resumed), validates
every `val_every_steps`, and keeps the lowest validation L_gen in `best/`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config import TrainConfig
from dataset import ObjectCentricDataset, collate_single
from losses import spatial_loss, temporal_loss
from model_wrapper import ALIGNER_KEYS, VISION_KEYS, Qwen3VLObjectCentric


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lambda_schedule(base: float, step: int, total: int) -> float:
    """Linear warm-up over the first 10% of steps, linear decay to 50% over the last 25%."""
    warmup_end = max(1, int(total * 0.10))
    if step < warmup_end:
        return base * (step / warmup_end)
    cutoff = int(total * 0.75)
    if step <= cutoff:
        return base
    return base * (1.0 - 0.5 * (step - cutoff) / max(1, total - cutoff))


def latest_checkpoint(root: Path, marker: str) -> Path | None:
    """`root` itself if it contains `marker`, else its newest `checkpoint-<step>` that does."""
    if (root / marker).exists():
        return root
    cks = [p for p in root.glob("**/checkpoint-*") if (p / marker).exists()] if root.exists() else []
    return max(cks, key=lambda p: (int(p.name.split("-")[-1]), str(p))) if cks else None


def load_lora(peft_model, lora_dir: Path) -> None:
    """Load LoRA weights from a PEFT / ms-swift adapter dir (keys with or without the adapter name)."""
    from safetensors.torch import load_file
    state = load_file(str(lora_dir / "adapter_model.safetensors"))
    state = {re.sub(r"(\.lora_[AB])\.weight$", r"\1.default.weight", k): v for k, v in state.items()}
    _, unexpected = peft_model.load_state_dict(state, strict=False)
    unexpected = [k for k in unexpected if "lora_" in k]
    if unexpected:
        raise RuntimeError(f"adapter in {lora_dir} has unmatched LoRA keys, e.g. {unexpected[:3]}")


def save_checkpoint(ckpt_dir: Path, model, optim=None, scheduler=None, state: dict | None = None) -> None:
    """LoRA + aux heads + the aligner (`extras.pt`; PEFT does not save non-LoRA params) [+ trainer state]."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.base.save_pretrained(ckpt_dir / "lora")
    torch.save({"spatial_head": model.spatial_head.state_dict(),
                "temporal_head": model.temporal_head.state_dict()}, ckpt_dir / "aux_heads.pt")
    torch.save({n: p.detach().cpu() for n, p in model.base.named_parameters()
                if p.requires_grad and "lora_" not in n}, ckpt_dir / "extras.pt")
    if optim is not None:
        torch.save({
            "optimizer": optim.state_dict(), "scheduler": scheduler.state_dict(), **state,
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
        }, ckpt_dir / "trainer_state.pt")


def load_checkpoint(ckpt_dir: Path, model, optim, scheduler, device) -> dict:
    load_lora(model.base, ckpt_dir / "lora")
    heads = torch.load(ckpt_dir / "aux_heads.pt", map_location=device, weights_only=False)
    model.spatial_head.load_state_dict(heads["spatial_head"])
    model.temporal_head.load_state_dict(heads["temporal_head"])
    base_state = model.base.state_dict()
    for k, v in torch.load(ckpt_dir / "extras.pt", map_location=device, weights_only=False).items():
        base_state[k].copy_(v.to(base_state[k].dtype))
    ts = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    optim.load_state_dict(ts["optimizer"])
    scheduler.load_state_dict(ts["scheduler"])
    torch.set_rng_state(ts["torch_rng"]); torch.cuda.set_rng_state_all(ts["cuda_rng"])
    np.random.set_state(ts["numpy_rng"]); random.setstate(ts["python_rng"])
    return ts


def compute_aux_loss(model, batch):
    """Confidence-weighted auxiliary losses.

    L_spl is masked per patch by its frame's detection confidence and scaled by
    the sample confidence. L_tmp on ground-truth evidence labels is not scaled
    (no detector involved); on the detection fallback it is.
    """
    out = model(mode="aux", batch=batch)
    conf = float(batch["sample_confidence"])
    logits = out["spatial_logits"]
    frame_conf = batch["frame_conf"].to(device=logits.device, dtype=logits.dtype)
    mask = torch.cat([frame_conf[fi].expand(n) for fi, n in enumerate(out["spatial_patches_per_frame"])])
    l_spatial = spatial_loss(logits.reshape(-1), out["spatial_targets"].to(logits.dtype).reshape(-1),
                             mask=mask) * conf
    t_logits = out["temporal_logits"]
    l_temporal = temporal_loss(t_logits, out["temporal_targets"].to(t_logits.dtype))
    if not out["temporal_is_gt"]:
        l_temporal = l_temporal * conf
    return l_spatial, l_temporal, conf


def build_param_groups(model, cfg: TrainConfig, is_main: bool):
    groups = {"lora_lang": [], "lora_vision": [], "aux": [], "aligner": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:
            groups["lora_vision" if any(k in name for k in VISION_KEYS) else "lora_lang"].append(p)
        elif name.startswith(("spatial_head.", "temporal_head.")):
            groups["aux"].append(p)
        elif any(k in name for k in ALIGNER_KEYS):
            groups["aligner"].append(p)
        else:
            raise RuntimeError(f"unexpected trainable parameter {name}")
    lrs = {"lora_lang": cfg.lr_lora_lang, "lora_vision": cfg.lr_lora_vision,
           "aux": cfg.lr_aux, "aligner": cfg.lr_aligner}
    if is_main:
        for g, ps in groups.items():
            print(f"[optim] {g}: lr={lrs[g]}, tensors={len(ps)}, params={sum(p.numel() for p in ps)}")
    return [{"params": ps, "lr": lrs[g], "name": g} for g, ps in groups.items()]


@torch.no_grad()
def evaluate(model, loader, cfg: TrainConfig, world_size: int) -> dict:
    """Mean validation L_gen / L_spl / L_tmp (all-reduced across ranks)."""
    model.eval()
    sums = torch.zeros(5, dtype=torch.float64, device=next(model.parameters()).device)
    for batch in loader:
        try:
            sums[0] += float(model(mode="generative", messages=batch["messages"],
                                   video_path=batch["video"], max_length=cfg.max_length))
            sums[3] += 1
        except Exception:
            continue
        try:
            l_spatial, l_temporal, _ = compute_aux_loss(model, batch)
            sums[1] += float(l_spatial); sums[2] += float(l_temporal); sums[4] += 1
        except Exception:
            pass
    if world_size > 1:
        torch.distributed.all_reduce(sums)
    model.train()
    l_gen, l_spl, l_tmp, n_gen, n_aux = sums.tolist()
    return {"l_gen": l_gen / max(1, n_gen), "l_spatial": l_spl / max(1, n_aux),
            "l_temporal": l_tmp / max(1, n_aux), "n_samples": int(n_gen)}


def train(cfg: TrainConfig, resume: bool = True):
    rank, world_size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    distributed = world_size > 1
    if distributed:
        torch.distributed.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    is_main = rank == 0
    set_seed(cfg.seed)
    if is_main:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ObjectCentricDataset(cfg.train_jsonl, cfg.supervision_dir, split="train")
    val_ds = ObjectCentricDataset(cfg.val_jsonl, cfg.supervision_dir, split="val")
    if 0 < cfg.val_max_samples < len(val_ds):
        val_ds.rows = val_ds.rows[:cfg.val_max_samples]
    if is_main:
        print(f"[data] train {len(train_ds)} / val {len(val_ds)} samples with supervision, "
              f"world_size={world_size}")
    sampler = DistributedSampler(train_ds, shuffle=True) if distributed else None
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=sampler is None, sampler=sampler,
                              num_workers=cfg.num_workers, collate_fn=collate_single)
    val_sampler = DistributedSampler(val_ds, shuffle=False) if distributed else None
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, sampler=val_sampler,
                            num_workers=cfg.num_workers, collate_fn=collate_single)

    core = Qwen3VLObjectCentric(cfg.model_name, cfg.lora_rank, cfg.lora_alpha,
                                cfg.vision_lora_top_ratio).to(device)
    stage1 = latest_checkpoint(cfg.stage1_adapter_root, "adapter_model.safetensors")
    if stage1 is None:
        raise FileNotFoundError(f"no Stage-1 checkpoint under {cfg.stage1_adapter_root}")
    if is_main:
        print(f"[init] Stage-1 adapter: {stage1}")
    load_lora(core.base, stage1)

    model = (torch.nn.parallel.DistributedDataParallel(
        core, device_ids=[local_rank], output_device=local_rank, static_graph=True)
        if distributed else core)
    optim = torch.optim.AdamW(build_param_groups(core, cfg, is_main),
                              weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    total_steps = math.ceil(len(train_loader) / cfg.grad_accum) * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: (
        s / max(1, warmup_steps) if s < warmup_steps else
        0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))))

    global_step, start_epoch, start_batch = 0, 0, 0
    ckpt = latest_checkpoint(cfg.output_dir, "trainer_state.pt") if resume else None
    if ckpt is not None:
        ts = load_checkpoint(ckpt, core, optim, scheduler, device)
        global_step, start_epoch, start_batch = ts["global_step"], ts["epoch"], ts["batch_idx"]
        if is_main:
            print(f"[resume] {ckpt} (step {global_step})")

    log_f = (cfg.output_dir / "train_log.jsonl").open("a") if is_main else None
    wandb = None
    if is_main and os.environ.get("USE_WANDB", "").lower() in ("1", "true", "yes"):
        import wandb
        wandb.init(project=cfg.wandb_project, name=cfg.output_dir.name, id=cfg.output_dir.name,
                   dir=str(cfg.output_dir), resume="allow",
                   config={k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()})

    def log(rec: dict) -> None:
        if is_main:
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()

    def all_ranks_skip(local_skip: bool) -> bool:
        if not distributed:
            return local_skip
        flag = torch.tensor([float(local_skip)], device=device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        return bool(flag.item() > 0)

    best_val, best_step = float("inf"), -1
    best_info = cfg.output_dir / "best" / "best_info.json"
    if ckpt is not None and best_info.exists():  # keep the best of the run so far across restarts
        info = json.loads(best_info.read_text())
        best_val, best_step = info["val_l_gen"], info["step"]

    def validate(final: bool = False) -> dict:
        nonlocal best_val, best_step
        if val_sampler is not None:
            val_sampler.set_epoch(global_step)
        metrics = evaluate(model, val_loader, cfg, world_size)
        rec = {"step": global_step, **{f"val_{k}": v for k, v in metrics.items() if k != "n_samples"},
               "val_n": metrics["n_samples"], "best_val": min(best_val, metrics["l_gen"])}
        if final:
            rec["final"] = True
        if is_main:
            print(f"[val] {rec}")
            log(rec)
        if metrics["l_gen"] < best_val:
            best_val, best_step = metrics["l_gen"], global_step
            if is_main:
                save_checkpoint(cfg.output_dir / "best", core)
                (cfg.output_dir / "best" / "best_info.json").write_text(json.dumps(
                    {"step": best_step, "val_l_gen": best_val, "val_metrics": metrics}, indent=2))
                print(f"[best] step {best_step}: val l_gen = {best_val:.4f}")
        return rec

    model.train()
    accum = 0
    for epoch in range(start_epoch, cfg.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch_idx, batch in enumerate(train_loader):
            if epoch == start_epoch and batch_idx < start_batch:
                continue
            skip = False
            try:
                l_gen = model(mode="generative", messages=batch["messages"],
                              video_path=batch["video"], max_length=cfg.max_length)
                l_spatial, l_temporal, conf = compute_aux_loss(model, batch)
            except Exception as e:
                skip = True
                print(f"[skip] rank {rank}, step {global_step}: {e}")
            if all_ranks_skip(skip):
                continue

            lam_spatial = lambda_schedule(cfg.lambda_spatial, global_step, total_steps)
            lam_temporal = lambda_schedule(cfg.lambda_temporal, global_step, total_steps)
            loss = (l_gen + lam_spatial * l_spatial + lam_temporal * l_temporal) / cfg.grad_accum
            loss.backward()
            accum += 1
            if accum < cfg.grad_accum:
                continue

            torch.nn.utils.clip_grad_norm_(core.trainable_parameters(), 1.0)
            optim.step()
            scheduler.step()
            optim.zero_grad(set_to_none=True)
            global_step += 1
            accum = 0

            rec = {"step": global_step, "epoch": epoch, "l_gen": float(l_gen),
                   "l_spatial": float(l_spatial), "l_temporal": float(l_temporal),
                   "lam_spatial": lam_spatial, "lam_temporal": lam_temporal,
                   "conf": conf, "lr": scheduler.get_last_lr()[0]}
            log(rec)
            if is_main and global_step % 10 == 0:
                print(rec)
            if is_main and global_step % 50 == 0:
                save_checkpoint(cfg.output_dir / f"checkpoint-{global_step}", core, optim, scheduler,
                                {"global_step": global_step, "epoch": epoch, "batch_idx": batch_idx + 1})
            val_rec = validate() if global_step % cfg.val_every_steps == 0 else {}
            if wandb is not None:
                wandb.log({**rec, **val_rec}, step=global_step)

    # the last step is always validated so `best/` covers the whole run
    if global_step > 0:
        rec = validate(final=True)
        if wandb is not None:
            wandb.log(rec, step=global_step)
    if is_main:
        log_f.close()
        save_checkpoint(cfg.output_dir / "final", core)
        print(f"[done] final -> {cfg.output_dir / 'final'}; best (step {best_step}, "
              f"val l_gen {best_val:.4f}) -> {cfg.output_dir / 'best'}")
        if wandb is not None:
            wandb.finish()
    if distributed:
        torch.distributed.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--stage1_adapter_root", default=None, help="ms-swift output dir of Stage 1")
    ap.add_argument("--train_jsonl", default=None)
    ap.add_argument("--val_jsonl", default=None)
    ap.add_argument("--supervision_dir", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=None,
                    help="keep (#GPUs x grad_accum) = 64 to match the reported run")
    ap.add_argument("--val_every_steps", type=int, default=None)
    ap.add_argument("--val_max_samples", type=int, default=None, help="cap the validation set (smoke tests)")
    ap.add_argument("--no_resume", action="store_true", help="ignore existing checkpoints in output_dir")
    args = ap.parse_args()

    cfg = TrainConfig()
    for key in ("output_dir", "stage1_adapter_root", "train_jsonl", "val_jsonl", "supervision_dir"):
        if getattr(args, key) is not None:
            setattr(cfg, key, Path(getattr(args, key)))
    for key in ("epochs", "grad_accum", "val_every_steps", "val_max_samples"):
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))
    train(cfg, resume=not args.no_resume)


if __name__ == "__main__":
    main()
