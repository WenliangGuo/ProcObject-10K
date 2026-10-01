"""Merge shard prediction files into one list; with --expected, check it is complete."""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--expected", default=None, help="QA file the predictions must cover")
    args = ap.parse_args()

    merged = {}
    for path in args.shards:
        if not os.path.exists(path):
            sys.exit(f"missing shard predictions: {path}")
        for r in json.load(open(path)):
            merged.setdefault(r["id"], r)
    preds = list(merged.values())
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(preds, f, indent=2, ensure_ascii=False)
    print(f"merged {len(preds)} predictions from {len(args.shards)} shards -> {args.output}")

    if args.expected:
        expected = {q["id"] for q in json.load(open(args.expected))}
        missing = expected - set(merged)
        errors = sum(str(r["predicted_answer"]).startswith("ERROR:") for r in preds)
        if missing or errors:
            sys.exit(f"INCOMPLETE: {len(missing)} questions missing, {errors} answered with ERROR — "
                     f"re-run the same command to resume")


if __name__ == "__main__":
    main()
