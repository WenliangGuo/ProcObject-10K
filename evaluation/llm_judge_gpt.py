"""
LLM-as-Judge evaluation using GPT-4o-mini via OpenAI API.

Uses the updated anti-verbosity prompts from prompts.py.
Supports concurrent requests for faster evaluation.

Usage:
    # Evaluate a single prediction file
    python llm_judge_gpt.py \
        --pred_file ../pred_results/qwen3vl_4b_evidence_pred_predictions.json

    # Evaluate all prediction files in a directory
    python llm_judge_gpt.py \
        --pred_dir ../pred_results

    # Use a different model or concurrency
    python llm_judge_gpt.py \
        --pred_file ../pred_results/qwen3vl_4b_evidence_pred_predictions.json \
        --judge_model gpt-4o-mini \
        --max_workers 16

Requires: OPENAI_API_KEY environment variable.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from openai import OpenAI, RateLimitError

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
    max_retries: int = 5,
) -> int:
    """Score a single (question, answer, pred) triple on one dimension. Returns 0-5."""
    user_msg = USER_TEMPLATE.format(question=question, answer=answer, pred=pred)
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=16,
                temperature=0,
            )
            text = resp.choices[0].message.content
            if not text:
                return -1
            text = text.strip()
            match = re.search(r"[0-5]", text)
            return int(match.group()) if match else -1
        except RateLimitError:
            wait = 2 ** attempt
            time.sleep(wait)
        except Exception as e:
            print(f"    Judge error: {e}")
            return -1
    print(f"    Max retries exceeded")
    return -1


def judge_item(
    client: OpenAI,
    model: str,
    item: Dict,
) -> Dict:
    """Score a single prediction across all judge dimensions."""
    question = item["question"]
    answer = item["answer"]
    pred = item.get("predicted_answer", "")

    scores = {}
    for dim_name, dim_info in JUDGE_DIMENSIONS.items():
        s = judge_score(client, model, dim_info["system"], question, answer, pred)
        if s == -1:
            return None  # skip this item
        scores[dim_name] = s

    return {
        "id": item.get("id", ""),
        "difficulty": item.get("difficulty", "unknown"),
        "qa_type": item.get("qa_type", "unknown"),
        "question": question,
        "answer": answer,
        "predicted_answer": pred,
        "scores": scores,
    }


# ── Main evaluation ──────────────────────────────────────────────────────────

def evaluate(pred_path: str, client: OpenAI, judge_model: str, output_dir: str,
             max_workers: int = 8):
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

    # Filter to items that still need evaluation
    pending = [item for item in predictions if item.get("id", "") not in done_keys]
    total = len(predictions)
    print(f"Total: {total}, pending: {len(pending)}, using {max_workers} workers")

    # Concurrent evaluation
    completed = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(judge_item, client, judge_model, item): item
            for item in pending
        }
        for future in as_completed(futures):
            completed += 1
            result = future.result()
            if result is None:
                failed += 1
                item = futures[future]
                print(f"  [{completed}/{len(pending)}] FAILED id={item.get('id', '?')}")
                continue

            results.append(result)

            if completed % 50 == 0:
                print(f"  [{completed}/{len(pending)}] evaluated (failed={failed})")
                # Periodic save
                os.makedirs(output_dir, exist_ok=True)
                with open(output_path, "w") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)

    # Final save
    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Evaluated {len(results)}/{total} items ({failed} failed)")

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
    print(f"LLM-AS-JUDGE (GPT) SUMMARY: {model_name}")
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
    parser = argparse.ArgumentParser(description="LLM-as-Judge evaluation using GPT-4o-mini")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pred_file", type=str, help="Single prediction file to evaluate")
    group.add_argument("--pred_dir", type=str, help="Directory of prediction files to evaluate")
    parser.add_argument("--judge_model", type=str, default="gpt-4o-mini",
                        help="OpenAI judge model (default: gpt-4o-mini)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save results (default: eval_results/gpt4o_mini_as_judge/)")
    parser.add_argument("--max_workers", type=int, default=8,
                        help="Number of concurrent API requests (default: 8)")
    args = parser.parse_args()

    # Default output dir based on judge model name
    if args.output_dir is None:
        judge_dir_name = args.judge_model.replace("/", "_").replace("-", "_") + "_as_judge"
        args.output_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "eval_results",
            judge_dir_name,
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable is not set.")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # Collect prediction files
    if args.pred_file:
        pred_files = [args.pred_file]
    else:
        import glob
        pred_files = sorted(glob.glob(os.path.join(args.pred_dir, "*_predictions.json")))
        if not pred_files:
            print(f"No prediction files found in {args.pred_dir}")
            return

    print(f"Judge model: {args.judge_model}")
    print(f"Output dir:  {args.output_dir}")
    print(f"Files to evaluate: {len(pred_files)}")

    for pred_file in pred_files:
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {os.path.basename(pred_file)}")
        print(f"{'=' * 60}")
        evaluate(pred_file, client, args.judge_model, args.output_dir, args.max_workers)

    print(f"\nAll evaluations complete. Results in: {args.output_dir}/")


if __name__ == "__main__":
    main()
