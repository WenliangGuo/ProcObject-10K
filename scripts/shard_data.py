"""Split a testing.json (easy/hard keyed) into N shards balanced by clip.

Clips are kept intact (all questions for one clip go to the same shard) so
that per-clip frame-extraction caching in run_inference.py works correctly.
Difficulty (easy/hard) keys are preserved per-shard.
"""
import argparse
import json
import os
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output_prefix", required=True, help="Output prefix; shards saved as <prefix>_s{i}.json")
    ap.add_argument("--num_shards", type=int, default=4)
    args = ap.parse_args()

    with open(args.input) as f:
        data = json.load(f)
    assert isinstance(data, dict), "expected dict with easy/hard keys"

    # Collect all (difficulty, item) flattened
    flat = []
    for diff, items in data.items():
        for it in items:
            flat.append((diff, it))

    # Group by clip
    groups = defaultdict(list)
    for diff, it in flat:
        key = (it["video_path"], it.get("clip_start", 0), it.get("clip_end", 0))
        groups[key].append((diff, it))

    # Sort groups by descending size for balanced greedy packing
    ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    shards = [defaultdict(list) for _ in range(args.num_shards)]
    loads = [0] * args.num_shards
    for _, items in ordered:
        si = loads.index(min(loads))
        for diff, it in items:
            shards[si][diff].append(it)
        loads[si] += len(items)

    total_q = sum(loads)
    print(f"Total {total_q} questions across {len(groups)} clips")
    for i, sh in enumerate(shards):
        path = f"{args.output_prefix}_s{i}.json"
        # Ensure easy/hard keys both exist for consistency
        out = {k: sh.get(k, []) for k in ("easy", "hard")}
        with open(path, "w") as f:
            json.dump(out, f)
        print(f"  shard {i}: {loads[i]} qs -> {path}")


if __name__ == "__main__":
    main()
