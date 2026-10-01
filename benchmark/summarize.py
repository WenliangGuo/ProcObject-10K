"""
Print the result table (overall and per temporal-search pattern) of evaluated models.

    S.  Sentence Similarity        <model>_answering_summary.json
    B.  BERTScore-F1               <model>_answering_summary.json
    J.  LLM-as-Judge, 0-5          mean over the judges in <judge>_as_judge/<model>_llm_judge_summary.json
    mIoU / mIoP / mIoG / R@0.3     <model>_grounding_summary.json

    python benchmark/summarize.py <model> [<model> ...]      # model = prediction file name without _predictions.json
"""

import argparse
import glob
import json
import os

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
SPLITS = ("All", "Multi-hop Reasoning", "Needle-in-a-Haystack")
COLS = ("S.", "B.", "J.", "mIoU", "mIoP", "mIoG", "R@0.3")


def _part(path, split):
    if not os.path.exists(path):
        return None
    summary = json.load(open(path))
    return summary["overall"] if split == "All" else summary["by_reasoning"].get(split)


def row(eval_dir: str, model: str, split: str):
    out = {}
    a = _part(os.path.join(eval_dir, f"{model}_answering_summary.json"), split)
    if a:
        out["S."], out["B."] = a["similarity"], a["bertscore_f1"]
    judges = sorted(glob.glob(os.path.join(eval_dir, "*_as_judge", f"{model}_llm_judge_summary.json")))
    scores = [p["avg_score"] for p in (_part(j, split) for j in judges) if p]
    if scores:
        out["J."] = sum(scores) / len(scores)
    g = _part(os.path.join(eval_dir, f"{model}_grounding_summary.json"), split)
    if g:
        out.update({"mIoU": 100 * g["mIoU"], "mIoP": 100 * g["mIoP"], "mIoG": 100 * g["mIoG"],
                    "R@0.3": 100 * g["recall@IoU>0.3"]})
    return out, [os.path.basename(os.path.dirname(j)).replace("_as_judge", "") for j in judges]


def coverage(eval_dir: str, model: str, n_test: int) -> str:
    """Empty if every test question was predicted, answered and judged; else a description."""
    g = os.path.join(eval_dir, f"{model}_grounding_summary.json")
    if not os.path.exists(g):
        return "no grounding summary"
    n = json.load(open(g))["overall"]["count"]
    issues = [f"{n}/{n_test} questions in the prediction file"] if n < n_test else []
    a = os.path.join(eval_dir, f"{model}_answering_summary.json")
    if os.path.exists(a) and json.load(open(a))["overall"]["count"] < n:
        issues.append(f"{n - json.load(open(a))['overall']['count']}/{n} without an answer (ERROR or empty)")
    for j in glob.glob(os.path.join(eval_dir, "*_as_judge", f"{model}_llm_judge_summary.json")):
        k = json.load(open(j))["overall"]["count"]
        if k < n:
            issues.append(f"{os.path.basename(os.path.dirname(j))}: {n - k}/{n} not judged")
    return "; ".join(issues)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--eval_dir", default=os.path.join(BENCH_DIR, "eval_results"))
    args = ap.parse_args()
    n_test = len(json.load(open(os.path.join(os.path.dirname(BENCH_DIR), "data", "testing.json"))))

    print(f"{'model':<34}{'split':<22}" + "".join(f"{c:>7}" for c in COLS))
    for model in args.models:
        for split in SPLITS:
            r, judges = row(args.eval_dir, model, split)
            cells = "".join(f"{r[c]:>7.2f}" if c == "J." and c in r else f"{r[c]:>7.1f}" if c in r else f"{'-':>7}"
                            for c in COLS)
            print(f"{model:<34}{split:<22}{cells}")
        print(f"{'':<34}J. judges: {', '.join(judges) or 'none'}")
        cov = coverage(args.eval_dir, model, n_test)
        if cov:
            print(f"{'':<34}WARNING: incomplete — {cov}")


if __name__ == "__main__":
    main()
