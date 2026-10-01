"""
Convert the ProcObject-10K training QA into ms-swift JSONL for Stage 1.

One conversation per QA: the user turn is `<video>` + question, the assistant
turn is the JSON the benchmark expects,

    {"answer": "...", "evidence": [[start, end], ...]}

and the video is the QA's clip `<clip_dir>/<clip_id>.mp4` (preprocess/prepare_videos.py).
`evidence` is relative to the clip start, i.e. already on the clip timeline.

The train/val split is fixed by val_ids.json. QA are shuffled (seed 42, file
order) before anything is dropped, which reproduces the reported train.jsonl /
val.jsonl exactly when every clip is present; QA whose clip is missing are
skipped without moving any other sample between train and val.
"""

import argparse
import json
import os
import random
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
REPO_DIR = MODULE_DIR.parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(REPO_DIR / "data/training.json"))
    ap.add_argument("--clip_dir", default=str(REPO_DIR / "data/clips"))
    ap.add_argument("--output_dir", default=str(MODULE_DIR / "data"))
    ap.add_argument("--val_ids", default=str(MODULE_DIR / "val_ids.json"))
    args = ap.parse_args()

    qa = json.load(open(args.input, encoding="utf-8"))
    val_ids = set(json.load(open(args.val_ids)))
    random.seed(42)
    random.shuffle(qa)

    clip_dir = os.path.abspath(args.clip_dir)
    splits = {"train": [], "val": []}
    missing = 0
    for r in qa:
        video = os.path.join(clip_dir, f"{r['clip_id']}.mp4")
        if not os.path.exists(video):
            missing += 1
            continue
        target = json.dumps({"answer": r["answer"].strip(), "evidence": r["evidence"]}, ensure_ascii=False)
        splits["val" if r["id"] in val_ids else "train"].append({
            "messages": [{"role": "user", "content": f"<video>{r['question'].strip()}"},
                         {"role": "assistant", "content": target}],
            "videos": [video],
        })

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(f"{name}: {len(rows)} -> {out / f'{name}.jsonl'}")
    if missing:
        print(f"WARNING: skipped {missing} QA whose clip is not in {clip_dir} — run preprocess/prepare_videos.py")


if __name__ == "__main__":
    main()
