"""
Temporal grounding: mIoU / mIoP / mIoG and Recall@IoU>0.3.

Predicted and ground-truth evidence are sets of [start, end] intervals; each set
is merged first, so several disjoint spans are scored against the union of the
ground truth rather than pairwise:

    IoU = |P ∩ G| / |P ∪ G|     IoP = |P ∩ G| / |P|     IoG = |P ∩ G| / |G|

mIoU / mIoP / mIoG average over predictions that contain evidence; Recall@0.3
is the fraction of *all* questions with IoU > 0.3. Intervals are scored as
given (a reversed [s, e] with e < s is not swapped), as for the paper tables;
entries that are not two numbers are ignored.

    python benchmark/evaluation/evaluate_grounding.py --pred_file benchmark/pred_results/<model>_predictions.json
"""

import argparse
import json
import os
from collections import defaultdict
from typing import List, Tuple

import numpy as np

Interval = Tuple[float, float]
RECALL_IOU = 0.3


def _merge(intervals) -> List[Interval]:
    if not intervals:
        return []
    if isinstance(intervals[0], (int, float)):  # a single [start, end]
        intervals = [intervals]
    iv = []
    for x in intervals:
        try:
            iv.append((float(x[0]), float(x[1])))
        except (TypeError, ValueError, IndexError, KeyError):
            pass  # malformed entry in a model's output
    iv.sort()
    merged = [iv[0]] if iv else []
    for s, e in iv[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _intersection(a: List[Interval], b: List[Interval]) -> float:
    i = j = 0
    inter = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            inter += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return inter


def grounding_scores(pred, gt) -> Tuple[float, float, float]:
    """(IoU, IoP, IoG) of two interval sets; 0 if either is empty."""
    p, g = _merge(pred), _merge(gt)
    if not p or not g:
        return 0.0, 0.0, 0.0
    inter = _intersection(p, g)
    len_p, len_g = sum(e - s for s, e in p), sum(e - s for s, e in g)
    union = len_p + len_g - inter
    return (inter / union if union > 0 else 0.0, inter / len_p if len_p > 0 else 0.0,
            inter / len_g if len_g > 0 else 0.0)


def summarize(rows: List[dict]) -> dict:
    """rows: one entry per question, None for a prediction without evidence."""
    valid = [r for r in rows if r is not None]
    out = {"count": len(rows)}
    for k, name in (("iou", "mIoU"), ("iop", "mIoP"), ("iog", "mIoG")):
        out[name] = round(float(np.mean([r[k] for r in valid])), 4) if valid else 0.0
    out[f"recall@IoU>{RECALL_IOU}"] = round(sum(r["iou"] > RECALL_IOU for r in valid) / len(rows), 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred_file", required=True)
    ap.add_argument("--output_dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_results"))
    args = ap.parse_args()

    preds = json.load(open(args.pred_file))
    name = os.path.basename(args.pred_file).replace("_predictions.json", "")
    per_item, groups = [], defaultdict(list)
    for p in preds:
        row = None
        if p.get("predicted_evidence") and p.get("evidence"):
            iou, iop, iog = grounding_scores(p["predicted_evidence"], p["evidence"])
            row = {"iou": iou, "iop": iop, "iog": iog}
            per_item.append({"id": p["id"], "qa_type": p["qa_type"], "reasoning": p["reasoning"],
                             "true_evidence": p["evidence"], "pred_evidence": p["predicted_evidence"],
                             **{k: round(v, 4) for k, v in row.items()}})
        groups["overall", ""].append(row)
        groups["by_qa_type", p["qa_type"]].append(row)
        groups["by_reasoning", p["reasoning"]].append(row)

    summary = {"by_qa_type": {}, "by_reasoning": {}, "overall": {}}
    for (level, key), rows in sorted(groups.items()):
        s = summarize(rows)
        if level == "overall":
            n_valid = sum(r is not None for r in rows)
            s = {"count": s.pop("count"), "num_valid": n_valid, "num_failed": len(rows) - n_valid, **s}
            summary["overall"] = s
        else:
            summary[level][key] = s

    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(per_item, open(os.path.join(args.output_dir, f"{name}_grounding.json"), "w"), indent=2)
    json.dump(summary, open(os.path.join(args.output_dir, f"{name}_grounding_summary.json"), "w"), indent=2)
    o = summary["overall"]
    print(f"[grounding] {name}: mIoU {100 * o['mIoU']:.1f} | mIoP {100 * o['mIoP']:.1f} | "
          f"mIoG {100 * o['mIoG']:.1f} | R@0.3 {100 * o[f'recall@IoU>{RECALL_IOU}']:.1f} "
          f"({o['num_failed']}/{o['count']} without evidence)")
    for key, s in summary["by_reasoning"].items():
        print(f"    {key:<22} mIoU {100 * s['mIoU']:.1f} (n={s['count']})")


if __name__ == "__main__":
    main()
