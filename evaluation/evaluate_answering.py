"""
Answer evaluation for Object10k benchmark.

Computes BLEU-4, METEOR, ROUGE-L, CIDEr, SentenceTransformerSimilarity,
and GPT-4 judge scores. Results are aggregated by qa_type and difficulty.

Adapted from MultiHop-EgoQA/benchmark/metrics/evaluate_answering.py

Usage:
    python evaluate_answering.py \
        --pred_file ../pred_results/qwen3vl_4b_evidence_pred_predictions.json \
        --output_dir ../eval_results

    # With GPT-4 judge (optional)
    python evaluate_answering.py \
        --pred_file ../pred_results/qwen3vl_4b_evidence_pred_predictions.json \
        --output_dir ../eval_results \
        --use_judge \
        --judge_api_base https://api.openai.com/v1 \
        --judge_model gpt-4o-2024-05-13 \
        --judge_api_key $OPENAI_API_KEY
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np
from openai import OpenAI
from tqdm import tqdm

from answering_metrics import (Bleu, Cider, Meteor, Rouge, SentenceTransformerSimilarity)

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils import load_predictions


# ── GPT-4 Judge ─────────────────────────────────────────────────────────────

JUDGE_PROMPT = """As the instructor of a video understanding course, you have assigned your students to watch a first-person perspective video and answer a question related to its content. Your task is to grade students' answer based on the question and reference answer. Your score should be between 1 and 10, with a higher score indicating a closer match between the student's answer and the reference answer. When grading, consider the following aspects of the student's answer: helpfulness, relevance, accuracy, and level of detail. Provide a brief rationale for your score.

Ensure your response is a dict with 'score' and 'rationale' as keys. For example, {eg}.

###Question
{question}

###Reference Answer
{ref}

###Student Answer
{pred}
"""


def get_response_gpt4(client, model, question, ref_answer, pred_answer):
    full_prompt = JUDGE_PROMPT.format(
        eg="{'score': 5, 'rationale': '<rationale>'}",
        question=question,
        ref=ref_answer,
        pred=pred_answer,
    )
    message = [
        {"role": "system", "content": "You are a helpful assistant designed to output JSON."},
        {"role": "user", "content": full_prompt},
    ]
    response = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=message,
        max_tokens=256,
        temperature=0.2,
    )
    response = eval(response.choices[0].message.content)
    if 'messages' in response:
        response = eval(response['messages'][0]['content'])
    return response


def parse_response(response):
    score = response['score']
    rationale = response['rationale']
    return score, rationale


# ── Main evaluation ─────────────────────────────────────────────────────────

def evaluate(args):
    predictions = load_predictions(args.pred_file)

    model_name = os.path.basename(args.pred_file).replace("_predictions.json", "")
    output_path = os.path.join(args.output_dir, f"{model_name}_answering.json")
    summary_path = os.path.join(args.output_dir, f"{model_name}_answering_summary.json")

    # Initialize scorers
    bleu4_scorer = Bleu(4)
    meteor_scorer = Meteor()
    rouge_scorer = Rouge()
    cider_scorer = Cider()
    similarity_scorer = SentenceTransformerSimilarity()

    # Build prediction/reference dicts keyed by id
    all_pred_answers, all_gt_answers, id2idx = {}, {}, {}
    valid_items = []
    for item in predictions:
        item_id = str(item.get("id", ""))
        pred_answer = item.get("predicted_answer", "")
        ref_answer = item.get("answer", "")
        if not pred_answer or not ref_answer or pred_answer.startswith("ERROR:"):
            continue
        all_pred_answers[item_id] = [pred_answer.replace("\n", "")]
        all_gt_answers[item_id] = [ref_answer]
        id2idx[item_id] = len(valid_items)
        valid_items.append(item)

    print(f"Evaluating {len(valid_items)} predictions...")

    # Compute corpus-level metrics
    bleu4_score, bleu4_scores = bleu4_scorer.compute_score(all_gt_answers, all_pred_answers)
    meteor_score, meteor_scores = meteor_scorer.compute_score(all_gt_answers, all_pred_answers)
    rouge_l_score, rouge_l_scores = rouge_scorer.compute_score(all_gt_answers, all_pred_answers)
    cider_score, cider_scores = cider_scorer.compute_score(all_gt_answers, all_pred_answers)
    similarity_score, similarity_scores = similarity_scorer.compute_score(all_gt_answers, all_pred_answers)

    # Optional GPT judge
    judge_client = None
    if args.use_judge:
        judge_client = OpenAI(base_url=args.judge_api_base, api_key=args.judge_api_key)

    # Build per-item results
    eval_results = []
    type_scores = defaultdict(lambda: defaultdict(list))
    diff_scores = defaultdict(lambda: defaultdict(list))
    global_scores = defaultdict(list)
    num_judge_failed = 0

    for item in tqdm(valid_items, desc="Evaluating"):
        item_id = str(item.get("id", ""))
        idx = id2idx[item_id]
        qa_type = item.get("qa_type", "unknown")
        difficulty = item.get("difficulty", "unknown")
        question = item.get("question", "")
        pred_answer = item.get("predicted_answer", "")
        ref_answer = item.get("answer", "")

        result = {
            "id": item.get("id", ""),
            "qa_type": qa_type,
            "difficulty": difficulty,
            "question": question,
            "answer": ref_answer,
            "predicted_answer": pred_answer,
            "BLEU-4": bleu4_scores[3][idx],
            "METEOR": meteor_scores[idx],
            "ROUGE-L": rouge_l_scores[idx],
            "CIDEr": cider_scores[idx],
            "Similarity": similarity_scores[idx],
        }

        # Aggregate NLG metrics
        for metric in ("BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "Similarity"):
            type_scores[qa_type][metric].append(result[metric])
            diff_scores[difficulty][metric].append(result[metric])
            global_scores[metric].append(result[metric])

        # GPT judge
        if judge_client is not None:
            try:
                response = get_response_gpt4(
                    judge_client, args.judge_model, question, ref_answer, pred_answer
                )
                score, rationale = parse_response(response)
                result["GPT-score"] = score
                result["rationale"] = rationale
                type_scores[qa_type]["GPT-score"].append(score)
                diff_scores[difficulty]["GPT-score"].append(score)
                global_scores["GPT-score"].append(score)
            except Exception as e:
                num_judge_failed += 1
                result["GPT-score"] = None
                result["rationale"] = f"ERROR: {e}"

        eval_results.append(result)

    # ── Print corpus-level metrics ──────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"ANSWERING EVALUATION: {model_name}")
    print(f"{'=' * 60}")
    print(f"  BLEU-4:      {bleu4_score[3]*100:.1f}")
    print(f"  METEOR:      {meteor_score*100:.1f}")
    print(f"  ROUGE-L:     {rouge_l_score*100:.1f}")
    print(f"  CIDEr:       {cider_score*100:.1f}")
    print(f"  Similarity:  {similarity_score*100:.1f}")
    if judge_client is not None:
        gpt_avg = np.mean(global_scores["GPT-score"]) if global_scores["GPT-score"] else 0
        print(f"  GPT-score:   {gpt_avg:.2f}")
        print(f"  #(Judge failed): {num_judge_failed}")
    print(f"  #(Evaluated): {len(valid_items)}")

    # ── Summary ─────────────────────────────────────────────────────────────
    summary = _build_summary(type_scores, diff_scores, global_scores, len(valid_items))
    summary["corpus"] = {
        "BLEU-4": round(bleu4_score[3] * 100, 2),
        "METEOR": round(meteor_score * 100, 2),
        "ROUGE-L": round(rouge_l_score * 100, 2),
        "CIDEr": round(cider_score * 100, 2),
        "Similarity": round(similarity_score * 100, 2),
    }

    # Print per-type and per-difficulty
    _print_breakdown("By qa_type", summary.get("by_qa_type", {}))
    _print_breakdown("By difficulty", summary.get("by_difficulty", {}))
    print(f"{'=' * 60}")

    # ── Save ────────────────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nDetailed results: {output_path}")
    print(f"Summary: {summary_path}")


def _build_summary(type_scores, diff_scores, global_scores, total_count):
    def avg_dict(score_dict):
        return {
            metric: round(np.mean(vals) * (100 if metric != "GPT-score" else 1), 2)
            for metric, vals in score_dict.items()
        }

    summary = {"by_qa_type": {}, "by_difficulty": {}, "overall": {}}

    for qt in sorted(type_scores.keys()):
        summary["by_qa_type"][qt] = {
            "count": len(next(iter(type_scores[qt].values()))),
            "scores": avg_dict(type_scores[qt]),
        }

    for diff in sorted(diff_scores.keys()):
        summary["by_difficulty"][diff] = {
            "count": len(next(iter(diff_scores[diff].values()))),
            "scores": avg_dict(diff_scores[diff]),
        }

    summary["overall"] = {
        "count": total_count,
        "scores": avg_dict(global_scores),
    }

    return summary


def _print_breakdown(title, breakdown):
    if not breakdown:
        return
    print(f"\n{title}:")
    for key, stats in breakdown.items():
        print(f"\n  [{key}] (n={stats['count']})")
        for metric, val in stats["scores"].items():
            print(f"    {metric}: {val:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Answer evaluation for Object10k")
    parser.add_argument("--pred_file", type=str, required=True,
                        help="Path to model predictions JSON")
    parser.add_argument("--output_dir", type=str, default="eval_results",
                        help="Directory to save evaluation results")
    parser.add_argument("--use_judge", action="store_true",
                        help="Enable GPT-4 judge scoring")
    parser.add_argument("--judge_model", type=str, default="gpt-4o-2024-05-13",
                        help="Judge model name")
    parser.add_argument("--judge_api_base", type=str, default="https://api.openai.com/v1",
                        help="Judge model API base URL")
    parser.add_argument("--judge_api_key", type=str, default=None,
                        help="API key for judge model (defaults to OPENAI_API_KEY env var)")
    args = parser.parse_args()

    if args.judge_api_key is None:
        args.judge_api_key = os.getenv("OPENAI_API_KEY", "EMPTY")

    evaluate(args)


if __name__ == "__main__":
    main()
