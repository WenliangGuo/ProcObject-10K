"""
LLM-as-Judge (J.): four dimensions — correctness, detail, context, temporal —
each scored 0-5 by a judge LLM; J. is their mean (the reported J. further
averages several judge models, see benchmark/summarize.py).

The judge is any OpenAI-compatible endpoint: a local vLLM server (Qwen3-4B,
Llama-3.2-3B — scripts/evaluate.sh launches both) or the OpenAI API. Questions
whose four scores could not all be parsed are retried on the next run (resume).

    python benchmark/evaluation/llm_judge.py --pred_file <preds> \
        --judge_model Qwen/Qwen3-4B --judge_api_base http://localhost:8202/v1
    python benchmark/evaluation/llm_judge.py --pred_file <preds> \
        --judge_model gpt-4o-mini --judge_api_base https://api.openai.com/v1 --max_tokens 16
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import JUDGE_DIMENSIONS, USER_TEMPLATE  # noqa: E402

JUDGE_DIRS = {"Qwen/Qwen3-4B": "qwen3-4b", "meta-llama/Llama-3.2-3B-Instruct": "llama3.2-3b"}


def judge_name(model: str) -> str:
    """Output sub-directory for a judge model, e.g. eval_results/qwen3-4b_as_judge/."""
    return JUDGE_DIRS.get(model, model.split("/")[-1].lower()) + "_as_judge"


def score_one(client, model: str, system: str, user: str, max_tokens: int) -> int:
    """0-5, or -1 if the judge's reply holds no score."""
    from openai import APIConnectionError, RateLimitError
    extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}} if "qwen3" in model.lower() else {}
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=model, max_tokens=max_tokens, temperature=0, **extra,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            text = re.sub(r"<think>.*?</think>", "", resp.choices[0].message.content or "", flags=re.DOTALL)
            m = re.search(r"[0-5]", text.strip())
            return int(m.group()) if m else -1
        except (RateLimitError, APIConnectionError):
            time.sleep(2 ** attempt)
        except Exception as e:
            print(f"    judge error: {e}")
            return -1
    return -1


def judge_item(client, model: str, item: dict, max_tokens: int):
    user = USER_TEMPLATE.format(question=item["question"], answer=item["answer"],
                                pred=item.get("predicted_answer", ""))
    scores = {}
    for dim, info in JUDGE_DIMENSIONS.items():
        s = score_one(client, model, info["system"], user, max_tokens)
        if s < 0:
            return None
        scores[dim] = s
    return {"id": item["id"], "qa_type": item["qa_type"], "reasoning": item["reasoning"],
            "predicted_answer": item.get("predicted_answer", ""), "scores": scores}


def summarize(results) -> dict:
    groups = defaultdict(list)
    for r in results:
        for g in (("overall", ""), ("by_qa_type", r["qa_type"]), ("by_reasoning", r["reasoning"])):
            groups[g].append(r)
    summary = {"by_qa_type": {}, "by_reasoning": {}, "overall": {}}
    for (level, key), rows in sorted(groups.items()):
        dims = {d: round(sum(r["scores"][d] for r in rows) / len(rows), 4) for d in JUDGE_DIMENSIONS}
        s = {"count": len(rows), "scores_by_dimension": dims,
             "avg_score": round(sum(dims.values()) / len(dims), 4)}
        if level == "overall":
            summary["overall"] = s
        else:
            summary[level][key] = s
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred_file", required=True)
    ap.add_argument("--judge_model", required=True)
    ap.add_argument("--judge_api_base", required=True)
    ap.add_argument("--judge_api_key", default=None, help="default: $OPENAI_API_KEY, or EMPTY for vLLM")
    ap.add_argument("--max_tokens", type=int, default=512, help="local judges 512, OpenAI judge 16")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output_dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_results"))
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(base_url=args.judge_api_base,
                    api_key=args.judge_api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"))
    out_dir = os.path.join(args.output_dir, judge_name(args.judge_model))
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(args.pred_file).replace("_predictions.json", "")
    out_path = os.path.join(out_dir, f"{name}_llm_judge.json")

    preds = json.load(open(args.pred_file))
    # reuse earlier scores only for answers that are unchanged (the prediction file may be regenerated)
    current = {p["id"]: p.get("predicted_answer", "") for p in preds}
    results = [r for r in (json.load(open(out_path)) if os.path.exists(out_path) else [])
               if current.get(r["id"]) == r.get("predicted_answer")]
    done = {r["id"] for r in results}
    pending = [p for p in preds if p["id"] not in done]
    print(f"[judge {args.judge_model}] {name}: {len(pending)} to score ({len(done)} done)")
    with ThreadPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(lambda p: judge_item(client, args.judge_model, p, args.max_tokens),
                                       pending), 1):
            if r is not None:
                results.append(r)
            if i % 50 == 0:
                json.dump(results, open(out_path, "w"), indent=2)
    json.dump(results, open(out_path, "w"), indent=2)

    summary = summarize(results)
    json.dump(summary, open(os.path.join(out_dir, f"{name}_llm_judge_summary.json"), "w"), indent=2)
    failed = len(preds) - len(results)
    print(f"[judge {args.judge_model}] {name}: J = {summary['overall']['avg_score']:.3f} "
          f"over {len(results)} questions{f' ({failed} failed, re-run to retry)' if failed else ''}")


if __name__ == "__main__":
    main()
