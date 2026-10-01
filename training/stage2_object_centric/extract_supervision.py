"""Build the Stage-2 pseudo object supervision.

For every sample of the Stage-1 jsonl:
  1. sample the frames L_gen sees (2 FPS, <= 48, uniform over the clip);
  2. look up the sample's supporting-object phrases (object_phrases.json);
  3. detect those phrases in every frame with Grounding DINO;
  4. write one .npz per sample + a manifest line:

     frame_idx   (T,)        frame indices into the clip
     proposals   (T, 32, 4)  normalized xyxy boxes: detections first, then padding
     y_obj       (T, 32)     1 for detections, 0 for padding
     frame_conf  (T,)        mean detection score per frame
     video_fps   ()          frame_idx / video_fps = seconds into the clip

The trainer rasterizes the positive boxes into the soft patch mask at the
vision tower's own grid (spatial target), and uses the evidence spans for the
temporal target. Resumable; `--shard i/N` splits the work across processes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from tqdm import tqdm

from config import SupervisionConfig
from frame_sampler import sample_gen_aligned_frames
from grounding_dino import GroundingDINO
from label_builder import select_proposals


def parse_sample(raw: dict):
    msgs = raw["messages"]
    question = next(m["content"] for m in msgs if m["role"] == "user")
    question = re.sub(r"<video>\s*", "", question).strip()
    target = json.loads(next(m["content"] for m in msgs if m["role"] == "assistant"))
    return question, target["answer"], target["evidence"], raw["videos"][0]


def sample_id(video_path: str, question: str) -> str:
    h = hashlib.sha1((video_path + "||" + question).encode()).hexdigest()[:16]
    return f"{Path(video_path).stem}_{h}"


def load_phrases(path: Path) -> dict:
    return {(r["question"], r["answer"]): r["objects"] for r in json.load(open(path))}


def run(cfg: SupervisionConfig, jsonl: Path, split: str, limit: int | None, shard_i: int, shard_n: int):
    out_dir = cfg.output_dir / split
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    # one manifest per shard (concurrent appends to one file are not safe on NFS);
    # the trainer reads all manifest*.jsonl of a split
    manifest_path = out_dir / ("manifest.jsonl" if shard_n == 1 else f"manifest.shard{shard_i}of{shard_n}.jsonl")
    done = set()
    for mp in out_dir.glob("manifest*.jsonl"):
        done.update(json.loads(line)["sample_id"] for line in mp.open())

    raws = [json.loads(line) for line in jsonl.open()][shard_i::shard_n]
    if limit:
        raws = raws[:limit]
    phrases_of = load_phrases(cfg.phrases_file)

    pending, missing = [], 0
    for raw in raws:
        question, answer, evidence, video = parse_sample(raw)
        sid = sample_id(video, question)
        if sid in done:
            continue
        if not Path(video).exists():
            missing += 1
            continue
        if (question, answer) not in phrases_of:
            print(f"[phrases] no entry for {sid}; it gets no spatial supervision")
        pending.append((sid, video, question, answer, evidence, phrases_of.get((question, answer), [])))
    if missing:
        print(f"WARNING: {missing} samples skipped because their clip does not exist")
    if not pending:
        print(f"[done] {split}: nothing to do ({len(done)} samples already extracted)")
        return

    gdino = GroundingDINO(cfg.grounding_model, cfg.grounding_box_threshold,
                          cfg.grounding_text_threshold, cfg.grounding_device)
    with manifest_path.open("a") as manifest:
        for sid, video, question, answer, evidence, phrases in tqdm(pending, desc=f"extract[{split}]"):
            try:
                frames, frame_idx, video_fps = sample_gen_aligned_frames(video)
            except Exception as e:
                print(f"[skip] {sid}: cannot decode {video}: {e}")
                continue
            if not frames:
                continue
            n, m = len(frames), cfg.num_proposals
            proposals = np.zeros((n, m, 4), dtype=np.float32)
            y_obj = np.zeros((n, m), dtype=np.float32)
            frame_conf = np.zeros((n,), dtype=np.float32)
            for fi, dets in enumerate(gdino.detect_batch(frames, phrases)):
                proposals[fi] = np.asarray(select_proposals(dets, m), dtype=np.float32)
                y_obj[fi, :min(len(dets), m)] = 1.0
                frame_conf[fi] = float(np.mean([d["score"] for d in dets])) if dets else 0.0

            np.savez_compressed(
                out_dir / "samples" / f"{sid}.npz",
                frame_idx=np.asarray(frame_idx, dtype=np.int64), proposals=proposals,
                y_obj=y_obj, frame_conf=frame_conf, video_fps=np.float64(video_fps),
            )
            manifest.write(json.dumps({
                "sample_id": sid, "video": video, "question": question, "answer": answer,
                "evidence": evidence, "phrases": phrases,
                "sample_confidence": float(frame_conf.mean()), "npz": f"samples/{sid}.npz",
            }) + "\n")
            manifest.flush()
    print(f"[done] {split} -> {manifest_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--shard", default="0/1", help="i/N: process samples i, i+N, i+2N, ...")
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples (smoke test)")
    ap.add_argument("--train_jsonl", default=None)
    ap.add_argument("--val_jsonl", default=None)
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()

    cfg = SupervisionConfig()
    if args.train_jsonl:
        cfg.train_jsonl = Path(args.train_jsonl)
    if args.val_jsonl:
        cfg.val_jsonl = Path(args.val_jsonl)
    if args.output_dir:
        cfg.output_dir = Path(args.output_dir)
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    jsonl = cfg.train_jsonl if args.split == "train" else cfg.val_jsonl
    run(cfg, jsonl, args.split, args.limit, shard_i, shard_n)


if __name__ == "__main__":
    main()
