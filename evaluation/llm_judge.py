"""
LLM-as-Judge evaluation.

Scores each (question, gt_answer, predicted_answer) on 4 dimensions (0-5)
using a judge LLM. Also computes evidence IoU for temporal grounding.

Results are aggregated by qa_type and dimension.

Usage:
    # Use vLLM-served judge model (recommended)
    python llm_judge.py \
        --pred_file ../results/Qwen_Qwen3-VL-8B-Instruct_predictions.json \
        --judge_api_base http://localhost:8001/v1 \
        --judge_model Qwen/Qwen3-4B

    # Use OpenAI as judge
    python llm_judge.py \
        --pred_file ../results/Qwen_Qwen3-VL-8B-Instruct_predictions.json \
        --judge_api_base https://api.openai.com/v1 \
        --judge_model gpt-4o-mini \
        --judge_api_key $OPENAI_API_KEY
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Dict, List

from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from evaluation.prompts import JUDGE_DIMENSIONS, USER_TEMPLATE
from utils import load_predictions


# ── Judge scoring ────────────────────────────────────────────────────────────

def judge_score(
    client: OpenAI,
    model: str,
    system_prompt: str,
    question: str,
    answer: str,
    pred: str,
) -> int:
    """Score a single (question, answer, pred) triple on one dimension. Returns 0-5."""
    user_msg = USER_TEMPLATE.format(question=question, answer=answer, pred=pred)
    # Qwen3 models default to thinking mode; disable it so the score token
    # fits within max_tokens.
    extra_kwargs = {}
    if "qwen3" in model.lower():
        extra_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=512,
            temperature=0,
            **extra_kwargs,
        )
        text = resp.choices[0].message.content
        if not text:
            print(f"    Judge warning: empty response")
            return -1
        text = text.strip()
        # Strip thinking tags if present (fallback when enable_thinking didn't take effect)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        match = re.search(r"[0-5]", text)
        return int(match.group()) if match else -1
    except Exception as e:
        print(f"    Judge error: {e}")
        return -1


# ── Main evaluation ──────────────────────────────────────────────────────────

def evaluate(pred_path: str, client: OpenAI, judge_model: str, output_dir: str):
    predictions = load_predictions(pred_path)

    model_name = os.path.basename(pred_path).replace("_predictions.json", "")
    output_path = os.path.join(output_dir, f"{model_name}_llm_judge.json")
    summary_path = os.path.join(output_dir, f"{model_name}_llm_judge_summary.json")

    # Resume support
    results = []
    done_keys = set()
    if os.path.exists(output_path):
        with open(output_path) as f:
            results = json.load(f)
        done_keys = {r["id"] for r in results}
        print(f"Resuming: {len(done_keys)} items already evaluated.")

    total = len(predictions)
    for idx, item in enumerate(predictions):
        item_id = item.get("id", "")
        if item_id in done_keys:
            continue

        question = item["question"]
        answer = item["answer"]
        pred = item.get("predicted_answer", "")
        qa_type = item.get("qa_type", "unknown")
        difficulty = item.get("difficulty", "unknown")

        print(f"[{idx + 1}/{total}] Judging: {question[:60]}...")

        # Score across all dimensions
        scores = {}
        failed = False
        for dim_name, dim_info in JUDGE_DIMENSIONS.items():
            s = judge_score(client, judge_model, dim_info["system"], question, answer, pred)
            if s == -1:
                failed = True
                break
            scores[dim_name] = s

        if failed:
            print(f"    Skipping id={item_id} due to judge failure (will retry next run).")
            continue

        results.append({
            "id": item.get("id", ""),
            "difficulty": difficulty,
            "qa_type": qa_type,
            "question": question,
            "answer": answer,
            "predicted_answer": pred,
            "scores": scores,
        })

        # Periodic save
        if len(results) % 50 == 0:
            os.makedirs(output_dir, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    # Final save
    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ── Compute summary statistics ───────────────────────────────────────────
    summary = compute_summary(results)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print_summary(summary, model_name)
    print(f"\nDetailed results: {output_path}")
    print(f"Summary: {summary_path}")


def compute_summary(results: List[Dict]) -> Dict:
    """Aggregate scores by difficulty and qa_type."""
    diff_scores = defaultdict(lambda: defaultdict(list))
    type_scores = defaultdict(lambda: defaultdict(list))
    global_scores = defaultdict(list)
    diff_counts = defaultdict(int)
    type_counts = defaultdict(int)

    for item in results:
        qt = item.get("qa_type", "unknown")
        difficulty = item.get("difficulty", "unknown")
        for dim, score in item.get("scores", {}).items():
            diff_scores[difficulty][dim].append(score)
            type_scores[qt][dim].append(score)
            global_scores[dim].append(score)
        diff_counts[difficulty] += 1
        type_counts[qt] += 1

    summary = {"by_difficulty": {}, "by_qa_type": {}, "overall": {}}

    for diff in ("easy", "hard", "unknown"):
        if diff not in diff_scores:
            continue
        dim_avgs = {d: round(sum(v) / len(v), 4) for d, v in diff_scores[diff].items()}
        avg_all = round(sum(dim_avgs.values()) / len(dim_avgs), 4) if dim_avgs else 0.0
        summary["by_difficulty"][diff] = {
            "count": diff_counts[diff],
            "scores_by_dimension": dim_avgs,
            "avg_score": avg_all,
        }

    for qt in sorted(type_scores.keys()):
        dim_avgs = {d: round(sum(v) / len(v), 4) for d, v in type_scores[qt].items()}
        avg_all = round(sum(dim_avgs.values()) / len(dim_avgs), 4) if dim_avgs else 0.0
        summary["by_qa_type"][qt] = {
            "count": type_counts[qt],
            "scores_by_dimension": dim_avgs,
            "avg_score": avg_all,
        }

    global_dim_avgs = {d: round(sum(v) / len(v), 4) for d, v in global_scores.items()}
    avg_all_global = round(sum(global_dim_avgs.values()) / len(global_dim_avgs), 4) if global_dim_avgs else 0.0
    summary["overall"] = {
        "count": len(results),
        "scores_by_dimension": global_dim_avgs,
        "avg_score": avg_all_global,
    }

    return summary


def print_summary(summary: Dict, model_name: str):
    print(f"\n{'=' * 60}")
    print(f"LLM-AS-JUDGE SUMMARY: {model_name}")
    print(f"{'=' * 60}")
    if summary.get("by_difficulty"):
        print("\nBy difficulty:")
        for diff, stats in summary["by_difficulty"].items():
            print(f"\n  [{diff}] (n={stats['count']})")
            for dim, avg in stats["scores_by_dimension"].items():
                print(f"    {dim}: {avg:.4f}")
            print(f"    avg_score: {stats['avg_score']:.4f}")

    print("\nBy qa_type:")
    for qt, stats in summary["by_qa_type"].items():
        print(f"\n  [{qt}] (n={stats['count']})")
        for dim, avg in stats["scores_by_dimension"].items():
            print(f"    {dim}: {avg:.4f}")
        print(f"    avg_score: {stats['avg_score']:.4f}")
    overall = summary["overall"]
    print(f"\n  [Overall] (n={overall['count']})")
    for dim, avg in overall["scores_by_dimension"].items():
        print(f"    {dim}: {avg:.4f}")
    print(f"    avg_score: {overall['avg_score']:.4f}")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(description="LLM-as-Judge evaluation")
    parser.add_argument("--pred_file", type=str, required=True, help="Path to model predictions JSON")
    parser.add_argument("--judge_model", type=str, default="Qwen/Qwen3-4B",
                        help="Judge model name")
    parser.add_argument("--judge_api_base", type=str, default="http://localhost:8001/v1",
                        help="Judge model API base URL")
    parser.add_argument("--judge_api_key", type=str, default="EMPTY",
                        help="API key for judge model (EMPTY for local vLLM)")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory to save evaluation results")
    args = parser.parse_args()

    client = OpenAI(base_url=args.judge_api_base, api_key=args.judge_api_key)
    evaluate(args.pred_file, client, args.judge_model, args.output_dir)


if __name__ == "__main__":
    main()
