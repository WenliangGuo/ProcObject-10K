"""Regenerate object_phrases.json with the LLM object extractor (optional).

The released object_phrases.json holds the exact phrases behind the reported
model; regenerating samples new ones (temperature 1.0), so the pseudo labels —
and the trained model — will differ slightly. Needs vLLM and one GPU.

    python training/stage2_object_centric/scripts/extract_phrases.py \
        --output training/stage2_object_centric/object_phrases_regenerated.json
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from llm_object_extractor import LLMObjectExtractor  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qa", default=str(HERE.parents[1] / "data/training.json"))
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    args = ap.parse_args()

    qa = sorted(json.load(open(args.qa)), key=lambda r: r["id"])
    items = [{"question": r["question"].strip(), "answer": r["answer"].strip(), "evidence": r["evidence"]}
             for r in qa]
    phrases = LLMObjectExtractor(args.model, tensor_parallel_size=args.tensor_parallel_size).extract_batch(items)
    records = [{"id": r["id"], "question": it["question"], "answer": it["answer"], "objects": p}
               for r, it, p in zip(qa, items, phrases)]
    with open(args.output, "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n]\n")
    print(f"wrote {len(records)} records to {args.output} "
          f"({sum(not r['objects'] for r in records)} with no objects)")


if __name__ == "__main__":
    main()
