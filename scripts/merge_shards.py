"""Merge N shard prediction files into a single easy/hard-keyed JSON."""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    merged = {"easy": [], "hard": []}
    seen = set()
    for p in args.shards:
        with open(p) as f:
            d = json.load(f)
        if isinstance(d, list):
            # Flat list — bucket by difficulty key if present
            for it in d:
                diff = it.get("difficulty", "easy")
                key = it.get("id")
                if key in seen:
                    continue
                seen.add(key)
                merged.setdefault(diff, []).append(it)
        else:
            for k, items in d.items():
                for it in items:
                    key = it.get("id")
                    if key in seen:
                        continue
                    seen.add(key)
                    merged.setdefault(k, []).append(it)

    total = sum(len(v) for v in merged.values())
    print(f"Merged {total} predictions from {len(args.shards)} shards -> {args.output}")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(merged, f)


if __name__ == "__main__":
    main()
