"""
Answering metrics without an LLM: Sentence Similarity (S.) and BERTScore-F1 (B.).

S. = dot product of normalized all-MiniLM-L6-v2 embeddings of prediction and
reference; B. = BERTScore-F1 with roberta-large. Both x100, averaged over
answered questions (errors and empty answers excluded).

    python benchmark/evaluation/evaluate_answering.py --pred_file benchmark/pred_results/<model>_predictions.json
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred_file", required=True)
    ap.add_argument("--output_dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_results"))
    ap.add_argument("--batch_size", type=int, default=64, help="BERTScore batch size")
    args = ap.parse_args()

    import sentence_transformers
    import torch
    from bert_score import score as bert_score

    preds = json.load(open(args.pred_file))
    name = os.path.basename(args.pred_file).replace("_predictions.json", "")
    items = [p for p in preds if p.get("predicted_answer") and p.get("answer")
             and not p["predicted_answer"].startswith("ERROR:")]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = sentence_transformers.SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)
    sim = [float(sentence_transformers.util.dot_score(
        st.encode([p["predicted_answer"].replace("\n", "")]), st.encode([p["answer"]]))[0, 0].cpu())
        for p in items]
    _, _, f1 = bert_score(cands=[p["predicted_answer"] for p in items], refs=[p["answer"] for p in items],
                          model_type="roberta-large", batch_size=args.batch_size, device=device, verbose=False)
    f1 = [round(x, 4) for x in f1.tolist()]

    per_item = [{"id": p["id"], "qa_type": p["qa_type"], "reasoning": p["reasoning"],
                 "similarity": s, "bertscore_f1": b} for p, s, b in zip(items, sim, f1)]
    groups = defaultdict(list)
    for r in per_item:
        for g in (("overall", ""), ("by_qa_type", r["qa_type"]), ("by_reasoning", r["reasoning"])):
            groups[g].append(r)

    summary = {"by_qa_type": {}, "by_reasoning": {}, "overall": {}}
    for (level, key), rows in sorted(groups.items()):
        s = {"count": len(rows),
             "similarity": round(float(np.mean([r["similarity"] for r in rows])) * 100, 2),
             "bertscore_f1": round(float(np.mean([r["bertscore_f1"] for r in rows])) * 100, 2)}
        if level == "overall":
            summary["overall"] = s
        else:
            summary[level][key] = s

    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(per_item, open(os.path.join(args.output_dir, f"{name}_answering.json"), "w"), indent=2)
    json.dump(summary, open(os.path.join(args.output_dir, f"{name}_answering_summary.json"), "w"), indent=2)
    o = summary["overall"]
    print(f"[answering] {name}: S. {o['similarity']:.1f} | B. {o['bertscore_f1']:.1f} "
          f"({o['count']}/{len(preds)} answered)")


if __name__ == "__main__":
    main()
