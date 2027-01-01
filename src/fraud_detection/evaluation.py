"""Threshold selection and metrics for delayed-label transaction replay."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class ReviewPolicy:
    budget: float = 0.15
    review_cost: float = 1.0
    missed_fraud_cost: float = 20.0

    def __post_init__(self) -> None:
        if not 0 < self.budget < 1:
            raise ValueError("review budget must be between zero and one")

    def select_threshold(self, labels: NDArray, scores: NDArray) -> float:
        """Minimize validation cost while honoring budget, grouping equal scores."""
        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        cumulative_hits = np.cumsum(labels[order])
        budget_count = int(self.budget * labels.size)
        tie_endpoints = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
        endpoints = tie_endpoints[tie_endpoints < budget_count]
        if endpoints.size == 0:
            return 1.0  # Serving probabilities are strictly below one.
        cost_delta = (
            self.review_cost * (endpoints + 1) - self.missed_fraud_cost * cumulative_hits[endpoints]
        )
        best = int(np.argmin(cost_delta))
        return float(sorted_scores[endpoints[best]]) if cost_delta[best] < 0 else 1.0

    def measure(self, labels: NDArray, scores: NDArray, threshold: float) -> dict:
        reviews = scores >= threshold
        tp = int(np.count_nonzero(reviews & (labels == 1)))
        fp = int(np.count_nonzero(reviews & (labels == 0)))
        positives = int(labels.sum())
        fn = positives - tp
        reviewed = tp + fp
        has_both_classes = 0 < positives < labels.size
        return {
            "events": int(labels.size),
            "fraud": positives,
            "average_precision": float(average_precision_score(labels, scores))
            if has_both_classes
            else None,
            "roc_auc": float(roc_auc_score(labels, scores)) if has_both_classes else None,
            "brier": float(np.mean(np.square(scores - labels))) if labels.size else None,
            "review_rate": reviewed / labels.size if labels.size else None,
            "precision": tp / reviewed if reviewed else None,
            "recall": tp / positives if positives else None,
            "cost_per_1000": (reviewed * self.review_cost + fn * self.missed_fraud_cost)
            * 1000
            / labels.size
            if labels.size
            else None,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": int(labels.size) - positives - fp},
        }


def paired_average_precision_interval(
    labels: NDArray,
    champion_scores: NDArray,
    candidate_scores: NDArray,
    *,
    seed: int,
    block_size: int = 100,
    replicates: int = 250,
) -> dict:
    """95% paired percentile interval resampling fixed event-order blocks."""
    blocks = [
        np.arange(start, min(start + block_size, labels.size))
        for start in range(0, labels.size, block_size)
    ]
    if len(blocks) < 4:
        return {"interval": None, "replicates_used": 0, "block_size": block_size}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(replicates):
        rows = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        target = labels[rows]
        if target.min() != target.max():
            deltas.append(
                average_precision_score(target, candidate_scores[rows])
                - average_precision_score(target, champion_scores[rows])
            )
    return {
        "interval": np.quantile(deltas, [0.025, 0.975]).tolist() if deltas else None,
        "replicates_used": len(deltas),
        "block_size": block_size,
    }


def offline_gates(champion: dict, candidate: dict, policy: ReviewPolicy) -> dict[str, bool]:
    """Predeclared shadow-entry checks on the held-out replay metrics."""
    ap_baseline, ap_candidate = champion["average_precision"], candidate["average_precision"]
    return {
        "average_precision_at_least_champion": (
            ap_baseline is not None and ap_candidate is not None and ap_candidate >= ap_baseline
        ),
        "cost_within_5_percent_of_champion": candidate["cost_per_1000"]
        <= 1.05 * champion["cost_per_1000"],
        "brier_within_0_01_of_champion": candidate["brier"] <= champion["brier"] + 0.01,
        "held_out_review_rate_within_3pp_of_budget": candidate["review_rate"]
        <= policy.budget + 0.03,
    }
