"""Aggregation rules and diagnostics for a crowd of persona agents.

Aggregators take only what a deployed system would have (answers, confidences,
meta-predictions). Diagnostics are split into two kinds:

* label-free - computable on a new population without ground truth, so they can
  be reported before anyone trusts the simulated crowd;
* labelled - need ground truth, used here to check that the label-free ones
  point in the right direction.
"""
from __future__ import annotations

import numpy as np
from .population import CrowdResponses


def shares(answers: np.ndarray, K: int, weights: np.ndarray | None = None) -> np.ndarray:
    w = np.ones_like(answers, float) if weights is None else weights
    out = np.stack([((answers == k) * w).sum(1) for k in range(K)], 1)
    return out / out.sum(1, keepdims=True)


def majority(r: CrowdResponses) -> np.ndarray:
    return shares(r.answers, r.meta.shape[-1]).argmax(1)


def confidence_weighted(r: CrowdResponses) -> np.ndarray:
    return shares(r.answers, r.meta.shape[-1], r.confidence).argmax(1)


def surprisingly_popular(r: CrowdResponses) -> np.ndarray:
    """Pick the answer whose actual share most exceeds its predicted share."""
    actual = shares(r.answers, r.meta.shape[-1])
    predicted = r.meta.mean(1)
    return (actual / predicted).argmax(1)


AGGREGATORS = {"majority": majority, "confidence_weighted": confidence_weighted,
               "surprisingly_popular": surprisingly_popular}


# --------------------------------------------------------------------------- labelled
def accuracy(pred: np.ndarray, r: CrowdResponses) -> float:
    return float((pred == r.truth).mean())


def error_correlation(r: CrowdResponses) -> float:
    """Mean pairwise correlation of agents' error indicators across questions."""
    e = (r.answers != r.truth[:, None]).astype(float)
    e = e - e.mean(0, keepdims=True)
    sd = e.std(0)
    keep = sd > 0
    c = np.corrcoef(e[:, keep].T)
    n = c.shape[0]
    return float((c.sum() - n) / (n * (n - 1)))


def effective_crowd_size(rho: float, n: int) -> float:
    """Independent agents the crowd is worth: n / (1 + (n - 1) * rho) (design-effect form)."""
    return float(n / (1 + (n - 1) * max(rho, 0.0)))


def metacognitive_auroc(r: CrowdResponses) -> float:
    """P(confidence of a correct answer > confidence of a wrong one), pooled over agents."""
    ok = (r.answers == r.truth[:, None]).ravel(); c = r.confidence.ravel()
    pos, neg = c[ok], c[~ok]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def confident_consensus_errors(r: CrowdResponses, agree: float = 0.7) -> float:
    """Share of questions where at least ``agree`` of the crowd gives the same wrong answer."""
    s = shares(r.answers, r.meta.shape[-1])
    top = s.argmax(1)
    return float(((s.max(1) >= agree) & (top != r.truth)).mean())


def risk_coverage(pred: np.ndarray, score: np.ndarray, r: CrowdResponses, grid=None):
    """Answer only the questions with the highest ``score``; return (coverage, error rate) pairs."""
    grid = np.linspace(0.1, 1.0, 10) if grid is None else grid
    order = np.argsort(-score); wrong = (pred != r.truth)[order]
    out = []
    for cov in grid:
        k = max(1, int(round(cov * len(order))))
        out.append((float(cov), float(wrong[:k].mean())))
    return out


# --------------------------------------------------------------------------- label-free
def label_free_report(r: CrowdResponses) -> dict:
    """Signals available without ground truth.

    * agreement - mean share of the top answer. High agreement is not evidence of truth.
    * answer_homogeneity - mean pairwise agreement between agents beyond chance; a proxy
      for persona collapse.
    * sp_disagreement - share of questions where surprisingly-popular and majority differ;
      near zero means meta-predictions carry no information beyond the votes.
    * surprise - mean |actual - predicted| share for the top answer.
    """
    K = r.meta.shape[-1]
    s = shares(r.answers, K)
    pairwise = float((s ** 2).sum(1).mean())
    chance = 1 / K
    actual = s; predicted = r.meta.mean(1)
    maj, sp = majority(r), surprisingly_popular(r)
    return {"agreement": float(s.max(1).mean()),
            "answer_homogeneity": (pairwise - chance) / (1 - chance),
            "sp_disagreement": float((maj != sp).mean()),
            "surprise": float(np.abs(actual - predicted)[np.arange(len(maj)), maj].mean())}


def collective_confidence(r: CrowdResponses) -> np.ndarray:
    """Per-question score for selective answering: top-answer share x mean confidence of its voters."""
    K = r.meta.shape[-1]; s = shares(r.answers, K); top = s.argmax(1)
    voters = r.answers == top[:, None]
    mc = (r.confidence * voters).sum(1) / voters.sum(1)
    return s.max(1) * mc
