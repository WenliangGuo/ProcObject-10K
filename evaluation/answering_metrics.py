"""
Answer evaluation metrics: BLEU-4, METEOR, ROUGE-L, CIDEr, SentenceTransformerSimilarity.

Adapted from MultiHop-EgoQA/benchmark/metrics/answering_metrics.py
"""

import shutil

import numpy as np
import sentence_transformers
from pycocoevalcap.bleu.bleu import Bleu as Bleuold
from pycocoevalcap.bleu.bleu_scorer import BleuScorer
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

# METEOR requires Java; provide a no-op fallback if unavailable
if shutil.which("java"):
    from pycocoevalcap.meteor.meteor import Meteor
else:
    import warnings
    warnings.warn("Java not found — METEOR scorer is disabled.")

    class Meteor:
        def compute_score(self, gts, res):
            n = len(gts)
            return 0.0, [0.0] * n


class Bleu(Bleuold):

    def compute_score(self, gts, res):
        assert (gts.keys() == res.keys())
        imgIds = gts.keys()

        bleu_scorer = BleuScorer(n=self._n)
        for id in imgIds:
            hypo = res[id]
            ref = gts[id]
            assert (type(hypo) is list)
            assert (len(hypo) == 1)
            assert (type(ref) is list)
            assert (len(ref) >= 1)
            bleu_scorer += (hypo[0], ref)
        score, scores = bleu_scorer.compute_score(option='closest', verbose=0)

        return score, scores


class SentenceTransformerSimilarity:

    def __init__(self, device='cuda'):
        self.model = sentence_transformers.SentenceTransformer(
            'sentence-transformers/all-MiniLM-L6-v2'
        ).to(device)

    def compute_score(self, gts, res):
        scores = []
        assert (gts.keys() == res.keys())
        imgIds = gts.keys()

        for id in imgIds:
            hypo = res[id]
            ref = gts[id]
            pred_emb = self.model.encode(hypo)
            gts_emb = self.model.encode(ref)
            score = sentence_transformers.util.dot_score(pred_emb, gts_emb)[0, 0].cpu()
            scores.append(float(score))

        score = np.mean(scores)
        return score, scores
