"""
BERTScore-F1 evaluation for predicted answers.

Computes BERTScore-F1 between predicted and ground-truth answers,
aggregated by qa_type.

Usage:
    python bertscore_eval.py \
        --pred_file ../results/Qwen_Qwen3-VL-8B-Instruct_predictions.json \
        --output_dir ../results \
        --bert_model roberta-large
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List

from bert_score import score as bert_score

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils import load_predictions


def evaluate_bertscore(
    pred_path: str,
    output_dir: str,
    bert_model: str = "roberta-large",
    batch_size: int = 64,
):
    predictions = load_predictions(pred_path)

    model_name = os.path.basename(pred_path).replace("_predictions.json", "")
    output_path = os.path.join(output_dir, f"{model_name}_bertscore.json")
    summary_path = os.path.join(output_dir, f"{model_name}_bertscore_summary.json")

    # Collect references and hypotheses
    references = []
    hypotheses = []
    qa_types = []
    valid_indices = []

    for idx, item in enumerate(predictions):
        answer = item.get("answer", "")
        pred = item.get("predicted_answer", "")
        if not answer or not pred or pred.startswith("ERROR:"):
            continue
        references.append(answer)
        hypotheses.append(pred)
        qa_types.append(item.get("qa_type", "unknown"))
        valid_indices.append(idx)

    print(f"Computing BERTScore for {len(references)} predictions using {bert_model}...")

    # Compute BERTScore
    P, R, F1 = bert_score(
        cands=hypotheses,
        refs=references,
        model_type=bert_model,
        batch_size=batch_size,
        verbose=True,
    )

    # Build per-item results
    results = []
    for i, orig_idx in enumerate(valid_indices):
        item = predictions[orig_idx]
        results.append({
            "id": item.get("id", ""),
            "difficulty": item.get("difficulty", "unknown"),
            "qa_type": item.get("qa_type", "unknown"),
            "question": item.get("question", ""),
            "answer": item.get("answer", ""),
            "predicted_answer": item.get("predicted_answer", ""),
            "bertscore_precision": round(P[i].item(), 4),
            "bertscore_recall": round(R[i].item(), 4),
            "bertscore_f1": round(F1[i].item(), 4),
        })

    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ── Summary statistics ───────────────────────────────────────────────────
    summary = compute_summary(results)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print_summary(summary, model_name)
    print(f"\nDetailed results: {output_path}")
    print(f"Summary: {summary_path}")


def compute_summary(results: List[Dict]) -> Dict:
    """Aggregate BERTScore by difficulty and qa_type."""
    diff_f1 = defaultdict(list)
    diff_precision = defaultdict(list)
    diff_recall = defaultdict(list)
    type_f1 = defaultdict(list)
    type_precision = defaultdict(list)
    type_recall = defaultdict(list)
    global_f1 = []
    global_precision = []
    global_recall = []

    for item in results:
        qt = item.get("qa_type", "unknown")
        difficulty = item.get("difficulty", "unknown")
        f1 = item["bertscore_f1"]
        p = item["bertscore_precision"]
        r = item["bertscore_recall"]
        diff_f1[difficulty].append(f1)
        diff_precision[difficulty].append(p)
        diff_recall[difficulty].append(r)
        type_f1[qt].append(f1)
        type_precision[qt].append(p)
        type_recall[qt].append(r)
        global_f1.append(f1)
        global_precision.append(p)
        global_recall.append(r)

    def avg(lst):
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    summary = {"by_difficulty": {}, "by_qa_type": {}, "overall": {}}

    for diff in ("easy", "hard", "unknown"):
        if diff not in diff_f1:
            continue
        summary["by_difficulty"][diff] = {
            "count": len(diff_f1[diff]),
            "avg_f1": avg(diff_f1[diff]),
            "avg_precision": avg(diff_precision[diff]),
            "avg_recall": avg(diff_recall[diff]),
        }

    for qt in sorted(type_f1.keys()):
        summary["by_qa_type"][qt] = {
            "count": len(type_f1[qt]),
            "avg_f1": avg(type_f1[qt]),
            "avg_precision": avg(type_precision[qt]),
            "avg_recall": avg(type_recall[qt]),
        }

    summary["overall"] = {
        "count": len(global_f1),
        "avg_f1": avg(global_f1),
        "avg_precision": avg(global_precision),
        "avg_recall": avg(global_recall),
    }

    return summary


def print_summary(summary: Dict, model_name: str):
    print(f"\n{'=' * 60}")
    print(f"BERTSCORE SUMMARY: {model_name}")
    print(f"{'=' * 60}")
    if summary.get("by_difficulty"):
        print("\nBy difficulty:")
        for diff, stats in summary["by_difficulty"].items():
            print(f"\n  [{diff}] (n={stats['count']})")
            print(f"    F1:        {stats['avg_f1']:.4f}")
            print(f"    Precision: {stats['avg_precision']:.4f}")
            print(f"    Recall:    {stats['avg_recall']:.4f}")

    print("\nBy qa_type:")
    for qt, stats in summary["by_qa_type"].items():
        print(f"\n  [{qt}] (n={stats['count']})")
        print(f"    F1:        {stats['avg_f1']:.4f}")
        print(f"    Precision: {stats['avg_precision']:.4f}")
        print(f"    Recall:    {stats['avg_recall']:.4f}")
    overall = summary["overall"]
    print(f"\n  [Overall] (n={overall['count']})")
    print(f"    F1:        {overall['avg_f1']:.4f}")
    print(f"    Precision: {overall['avg_precision']:.4f}")
    print(f"    Recall:    {overall['avg_recall']:.4f}")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(description="BERTScore-F1 evaluation")
    parser.add_argument("--pred_file", type=str, required=True,
                        help="Path to model predictions JSON")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory to save evaluation results")
    parser.add_argument("--bert_model", type=str, default="roberta-large",
                        help="BERTScore model (default: roberta-large)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for BERTScore computation")
    args = parser.parse_args()

    evaluate_bertscore(args.pred_file, args.output_dir, args.bert_model, args.batch_size)


if __name__ == "__main__":
    main()
