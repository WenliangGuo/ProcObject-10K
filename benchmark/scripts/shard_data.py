"""Split a QA file into N clip-balanced shards (all questions about one clip stay together)."""
import argparse
import json
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output_prefix", required=True, help="shards are written to <prefix>_s{i}.json")
    ap.add_argument("--num_shards", type=int, default=4)
    args = ap.parse_args()

    by_clip = defaultdict(list)
    for q in json.load(open(args.input)):
        by_clip[q["clip_id"]].append(q)
    shards = [[] for _ in range(args.num_shards)]
    for items in sorted(by_clip.values(), key=len, reverse=True):  # greedy, largest clips first
        min(shards, key=len).extend(items)
    for i, sh in enumerate(shards):
        with open(f"{args.output_prefix}_s{i}.json", "w") as f:
            json.dump(sh, f)
        print(f"shard {i}: {len(sh)} questions")


if __name__ == "__main__":
    main()
