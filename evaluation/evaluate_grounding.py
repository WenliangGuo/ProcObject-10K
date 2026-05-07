"""
Evidence grounding evaluation for Object10k benchmark.

Computes IoU, IoP (intersection over predicted), and IoG (intersection over
ground truth) for temporal evidence predictions. Results are aggregated by
qa_type and difficulty.

Uses merge-based interval arithmetic to correctly handle overlapping intervals.

Usage:
    python evaluate_grounding.py \
        --pred_file ../pred_results/qwen3vl_4b_evidence_pred_predictions.json \
        --output_dir ../eval_results
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils import load_predictions


# ── Interval metrics ────────────────────────────────────────────────────────

Interval = Tuple[float, float]

THRESHOLD = 0.3


def _merge_intervals(intervals: List[Interval]) -> List[Interval]:
    """Sort and merge overlapping intervals."""
    if not intervals:
        return []
    iv = sorted((float(s), float(e)) for s, e in intervals)
    merged: List[Interval] = []
    cs, ce = iv[0]
    for s, e in iv[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            merged.append((cs, ce))
            cs, ce = s, e
    merged.append((cs, ce))
    return merged


def _intervals_intersection(A: List[Interval], B: List[Interval]) -> float:
    """Compute total intersection length between two sorted, non-overlapping interval lists."""
    i = j = 0
    inter = 0.0
    while i < len(A) and j < len(B):
        s = max(A[i][0], B[j][0])
        e = min(A[i][1], B[j][1])
        if e > s:
            inter += e - s
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return inter


def _total_length(intervals: List[Interval]) -> float:
    return sum(e - s for s, e in intervals)


def _parse_intervals(raw) -> List[Interval]:
    """Parse raw evidence into list of (start, end) tuples."""
    if not raw:
        return []
    if isinstance(raw[0], (int, float)):
        raw = [raw]
    return [(float(iv[0]), float(iv[1])) for iv in raw if len(iv) >= 2]


def IoU(pred_raw, gt_raw) -> float:
    """Compute intersection over union with interval merging."""
    A = _merge_intervals(_parse_intervals(pred_raw))
    B = _merge_intervals(_parse_intervals(gt_raw))
    if not A or not B:
        return 0.0
    inter = _intervals_intersection(A, B)
    union = _total_length(A) + _total_length(B) - inter
    return inter / union if union > 0 else 0.0


def IoP(pred_raw, gt_raw) -> float:
    """Compute intersection over predicted intervals with interval merging."""
    A = _merge_intervals(_parse_intervals(pred_raw))
    B = _merge_intervals(_parse_intervals(gt_raw))
    if not A or not B:
        return 0.0
    inter = _intervals_intersection(A, B)
    lenA = _total_length(A)
    return inter / lenA if lenA > 0 else 0.0


def IoG(pred_raw, gt_raw) -> float:
    """Compute intersection over ground truth intervals with interval merging."""
    A = _merge_intervals(_parse_intervals(pred_raw))
    B = _merge_intervals(_parse_intervals(gt_raw))
    if not A or not B:
        return 0.0
    inter = _intervals_intersection(A, B)
    lenB = _total_length(B)
    return inter / lenB if lenB > 0 else 0.0


# ── Main evaluation ─────────────────────────────────────────────────────────

def evaluate(args):
    predictions = load_predictions(args.pred_file)

    model_name = os.path.basename(args.pred_file).replace("_predictions.json", "")
    output_path = os.path.join(args.output_dir, f"{model_name}_grounding.json")
    summary_path = os.path.join(args.output_dir, f"{model_name}_grounding_summary.json")

    # Per-type and per-difficulty aggregation
    type_iou = defaultdict(list)
    type_iop = defaultdict(list)
    type_iog = defaultdict(list)
    diff_iou = defaultdict(list)
    diff_iop = defaultdict(list)
    diff_iog = defaultdict(list)
    overall_iou = []
    overall_iop = []
    overall_iog = []

    # Recall@IoU counters
    type_recall = defaultdict(int)
    diff_recall = defaultdict(int)
    type_count = defaultdict(int)
    diff_count = defaultdict(int)

    eval_results = []
    num_failed = 0

    for item in predictions:
        pred_intervals = item.get("predicted_evidence", [])
        true_intervals = item.get("evidence", [])
        qa_type = item.get("qa_type", "unknown")
        difficulty = item.get("difficulty", "unknown")
        question = item.get("question", "")

        type_count[qa_type] += 1
        diff_count[difficulty] += 1

        if not pred_intervals or not true_intervals:
            num_failed += 1
            continue

        iou = IoU(pred_intervals, true_intervals)
        iop = IoP(pred_intervals, true_intervals)
        iog = IoG(pred_intervals, true_intervals)

        type_iou[qa_type].append(iou)
        type_iop[qa_type].append(iop)
        type_iog[qa_type].append(iog)
        diff_iou[difficulty].append(iou)
        diff_iop[difficulty].append(iop)
        diff_iog[difficulty].append(iog)
        overall_iou.append(iou)
        overall_iop.append(iop)
        overall_iog.append(iog)

        if iou > THRESHOLD:
            type_recall[qa_type] += 1
            diff_recall[difficulty] += 1

        eval_results.append({
            "id": item.get("id", ""),
            "qa_type": qa_type,
            "difficulty": difficulty,
            "question": question,
            "true_evidence": true_intervals,
            "pred_evidence": pred_intervals,
            "iou": round(iou, 4),
            "iop": round(iop, 4),
            "iog": round(iog, 4),
        })

    # ── Print results ───────────────────────────────────────────────────────
    total = len(predictions)
    print(f"\n{'=' * 60}")
    print(f"GROUNDING EVALUATION: {model_name}")
    print(f"{'=' * 60}")
    print(f"  #(Failed/No evidence): {num_failed} / {total}")

    print(f"\n  Overall mIoU: {np.mean(overall_iou):.1%}" if overall_iou else "")
    print(f"  Overall mIoP: {np.mean(overall_iop):.1%}" if overall_iop else "")
    print(f"  Overall mIoG: {np.mean(overall_iog):.1%}" if overall_iog else "")
    overall_recall = sum(type_recall.values()) / total if total else 0
    print(f"  Overall Recall@IoU>{THRESHOLD}: {overall_recall:.1%}")

    print(f"\nBy qa_type:")
    for qt in sorted(type_iou.keys()):
        mIoU = np.mean(type_iou[qt])
        mIoP = np.mean(type_iop[qt])
        mIoG = np.mean(type_iog[qt])
        recall = type_recall[qt] / type_count[qt] if type_count[qt] else 0
        print(f"  [{qt}] (n={type_count[qt]})  mIoU={mIoU:.1%}  mIoP={mIoP:.1%}  mIoG={mIoG:.1%}  R@{THRESHOLD}={recall:.1%}")

    print(f"\nBy difficulty:")
    for diff in sorted(diff_iou.keys()):
        mIoU = np.mean(diff_iou[diff])
        mIoP = np.mean(diff_iop[diff])
        mIoG = np.mean(diff_iog[diff])
        recall = diff_recall[diff] / diff_count[diff] if diff_count[diff] else 0
        print(f"  [{diff}] (n={diff_count[diff]})  mIoU={mIoU:.1%}  mIoP={mIoP:.1%}  mIoG={mIoG:.1%}  R@{THRESHOLD}={recall:.1%}")

    print(f"{'=' * 60}")

    # ── Summary ─────────────────────────────────────────────────────────────
    summary = {
        "by_qa_type": {},
        "by_difficulty": {},
        "overall": {
            "count": total,
            "num_valid": len(overall_iou),
            "num_failed": num_failed,
            "mIoU": round(np.mean(overall_iou), 4) if overall_iou else 0.0,
            "mIoP": round(np.mean(overall_iop), 4) if overall_iop else 0.0,
            "mIoG": round(np.mean(overall_iog), 4) if overall_iog else 0.0,
            f"recall@IoU>{THRESHOLD}": round(overall_recall, 4),
        },
    }

    for qt in sorted(type_iou.keys()):
        summary["by_qa_type"][qt] = {
            "count": type_count[qt],
            "mIoU": round(np.mean(type_iou[qt]), 4),
            "mIoP": round(np.mean(type_iop[qt]), 4),
            "mIoG": round(np.mean(type_iog[qt]), 4),
            f"recall@IoU>{THRESHOLD}": round(type_recall[qt] / type_count[qt], 4) if type_count[qt] else 0.0,
        }

    for diff in sorted(diff_iou.keys()):
        summary["by_difficulty"][diff] = {
            "count": diff_count[diff],
            "mIoU": round(np.mean(diff_iou[diff]), 4),
            "mIoP": round(np.mean(diff_iop[diff]), 4),
            "mIoG": round(np.mean(diff_iog[diff]), 4),
            f"recall@IoU>{THRESHOLD}": round(diff_recall[diff] / diff_count[diff], 4) if diff_count[diff] else 0.0,
        }

    # ── Save ────────────────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nDetailed results: {output_path}")
    print(f"Summary: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Evidence grounding evaluation for Object10k")
    parser.add_argument("--pred_file", type=str, required=True,
                        help="Path to model predictions JSON")
    parser.add_argument("--output_dir", type=str, default="eval_results",
                        help="Directory to save evaluation results")
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="IoU threshold for recall metric (default: 0.3)")
    args = parser.parse_args()

    global THRESHOLD
    THRESHOLD = args.threshold

    evaluate(args)


if __name__ == "__main__":
    main()
