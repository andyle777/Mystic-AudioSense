"""
Downstream evaluation for AudioSense predictions.

Why this module exists
----------------------
AudioSense's only quality signal used to be the fused confidence score
itself — a proxy. Two results from the Google Research 2026 notes say
that is the wrong place to stop:

- MSEB (auditory benchmark) finding 2 and the Speech-to-Retrieval (S2R)
  diagnostic: a front end's proxy metric (there, word error rate) does
  NOT predict downstream task quality — "WER does not predict retrieval
  quality... the KIND of error matters". A pipeline is capped by the
  objective of its first stage. So this module scores predictions
  against ground truth with DOWNSTREAM measures: top-1 / top-k hit,
  taxonomy-category hit (a wrong label in the right category is a
  different kind of error than a wrong category), and mean reciprocal
  rank (MRR — the metric the S2R diagnostic itself used).

- Adaptive Precise Boolean Rubrics (npj Digital Medicine): decompose a
  coarse judgement ("was this prediction good?") into many narrow
  yes/no questions, keep only the questions relevant to the case at
  hand (the adaptive filter), and score by the fraction answered yes.
  Coarse scales average disagreement and incremental quality away;
  boolean granularity detects failures they miss — e.g. a prediction
  that is top-1 wrong but category-right and cross-model-agreed is a
  partial success a top-1 accuracy of 0 cannot express.

- The S2R diagnostic experiment: before building anything, the S2R
  team ran the SAME downstream retriever twice — once fed real ASR
  output, once fed perfect human transcripts — and read the MRR gap
  as the prize for fixing the front end. ``headroom_report`` is that
  experiment for this library: the same metric suite scores the
  model's ranked labels and an oracle ranking (the expected label
  placed first, the model's other predictions kept in order), and
  the per-metric gap is what the front end costs downstream. MSEB
  scores its semantic tasks against the same kind of ceiling.

Everything here is pure Python/NumPy over prediction lists — no model
is loaded — so evaluation runs anywhere the package imports.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .labels.taxonomy import get_category_for_label
from .switcher.router import Switcher

Prediction = Tuple[str, float]


def rank_metrics(
    predicted: Sequence[Prediction],
    expected_label: str,
    k: int = 5,
) -> Dict[str, float]:
    """
    Downstream metrics for one ranked prediction list against one
    expected label.

    Returns reciprocal_rank (0.0 when the label is absent), top1_hit,
    topk_hit (within the first ``k``) and category_hit (the top-1
    label's taxonomy category equals the expected label's category).
    """
    labels = [lbl for lbl, _ in predicted]
    if expected_label in labels:
        rank = labels.index(expected_label) + 1
        rr = 1.0 / rank
    else:
        rank = 0
        rr = 0.0
    category_hit = 0.0
    if labels:
        category_hit = float(
            get_category_for_label(labels[0]) == get_category_for_label(expected_label)
        )
    return {
        "reciprocal_rank": rr,
        "top1_hit": float(rank == 1),
        "topk_hit": float(0 < rank <= k),
        "category_hit": category_hit,
    }


def classification_report(
    cases: Sequence[Tuple[Sequence[Prediction], str]],
    k: int = 5,
) -> Dict[str, float]:
    """
    Aggregate downstream metrics over ``(predicted, expected_label)``
    cases: top-1 accuracy, top-k accuracy, category accuracy and MRR.

    Raises ValueError on an empty case list — an evaluation over no
    cases is missing data, not a perfect score.
    """
    if not cases:
        raise ValueError("classification_report requires at least one case")
    rows = [rank_metrics(pred, exp, k=k) for pred, exp in cases]
    n = float(len(rows))
    return {
        "n": int(n),
        "top1_accuracy": sum(r["top1_hit"] for r in rows) / n,
        "topk_accuracy": sum(r["topk_hit"] for r in rows) / n,
        "category_accuracy": sum(r["category_hit"] for r in rows) / n,
        "mrr": sum(r["reciprocal_rank"] for r in rows) / n,
    }


def _oracle_prediction(
    predicted: Sequence[Prediction], expected_label: str
) -> List[Prediction]:
    """
    The perfect-front-end version of one prediction list: the expected
    label ranked first (carrying the model's own top-1 confidence, or
    1.0 when the model predicted nothing), followed by the model's
    other predictions in their original order. Only the front end's
    ranking of the true label changes — everything downstream of it
    is held fixed, which is what makes the comparison a diagnostic of
    the front end rather than of the metric.
    """
    top_conf = float(predicted[0][1]) if predicted else 1.0
    rest = [(lbl, conf) for lbl, conf in predicted if lbl != expected_label]
    return [(expected_label, top_conf)] + rest


def headroom_report(
    cases: Sequence[Tuple[Sequence[Prediction], str]],
    k: int = 5,
) -> Dict[str, Any]:
    """
    The S2R headroom diagnostic over ``(predicted, expected_label)``
    cases: score the model's actual predictions and the oracle
    predictions (see ``_oracle_prediction``) with the SAME downstream
    metrics, and report the gap per metric.

    Returns ``{"n", "actual", "ceiling", "headroom"}`` where ``actual``
    and ``ceiling`` are ``classification_report`` dicts and
    ``headroom`` maps each metric (top1_accuracy, topk_accuracy,
    category_accuracy, mrr) to ceiling − actual: how much downstream
    quality the front end leaves on the table. A perfect front end
    has zero headroom on every metric; headroom concentrated in
    top-1/MRR but absent at top-k says the label is being found and
    mis-ranked, while top-k headroom says it is not being found at
    all — different defects, different fixes.

    Raises ValueError on an empty case list, like
    ``classification_report``.
    """
    if not cases:
        raise ValueError("headroom_report requires at least one case")
    actual = classification_report(cases, k=k)
    ceiling = classification_report(
        [(_oracle_prediction(pred, exp), exp) for pred, exp in cases], k=k
    )
    metrics = ("top1_accuracy", "topk_accuracy", "category_accuracy", "mrr")
    return {
        "n": actual["n"],
        "actual": actual,
        "ceiling": ceiling,
        "headroom": {m: ceiling[m] - actual[m] for m in metrics},
    }


# --- Precise Boolean Rubric -------------------------------------------------
#
# Each question is narrow enough to answer yes/no without interpretation.
# A question is only ASKED when the inputs it needs were supplied — that
# is the adaptive relevance filter. The score is the fraction of asked
# questions answered yes; unasked questions are absent from the result,
# never silently counted as passes or failures.

QUESTION_TOP1_EXACT = "top1_exact"
QUESTION_IN_TOPK = "expected_in_topk"
QUESTION_CATEGORY_MATCH = "category_match"
QUESTION_CONFIDENCE = "confidence_meets_threshold"
QUESTION_AGREEMENT = "cross_model_agreement"
QUESTION_ROUTE = "route_matches_expectation"

ALL_QUESTIONS = (
    QUESTION_TOP1_EXACT,
    QUESTION_IN_TOPK,
    QUESTION_CATEGORY_MATCH,
    QUESTION_CONFIDENCE,
    QUESTION_AGREEMENT,
    QUESTION_ROUTE,
)


@dataclass
class RubricResult:
    """Boolean answers to the questions that applied to one prediction."""

    answers: Dict[str, bool] = field(default_factory=dict)

    @property
    def applicable(self) -> int:
        return len(self.answers)

    @property
    def score(self) -> float:
        """Fraction of applicable questions answered yes (0.0 if none applied)."""
        if not self.answers:
            return 0.0
        return sum(self.answers.values()) / len(self.answers)


def score_prediction(
    predicted: Sequence[Prediction],
    expected_label: Optional[str] = None,
    all_predictions: Optional[Dict[str, Sequence[Prediction]]] = None,
    expected_route: Optional[str] = None,
    k: int = 5,
    min_confidence: float = 0.2,
    switcher: Optional[Switcher] = None,
) -> RubricResult:
    """
    Score one fused prediction against the boolean rubric.

    Questions asked, and when they apply:

    - ``top1_exact`` / ``expected_in_topk`` / ``category_match`` —
      only when ``expected_label`` is given.
    - ``confidence_meets_threshold`` — always (top-1 fused score
      >= ``min_confidence``; default 0.2 mirrors ``get_label``).
    - ``cross_model_agreement`` — only when ``all_predictions`` (the
      per-model lists, as in ``AudioSenseResult.all_predictions``) is
      given: at least two models independently placed the fused top-1
      label in their own lists.
    - ``route_matches_expectation`` — only when ``expected_route`` is
      given: the Switcher routes these labels to that route.
    """
    answers: Dict[str, bool] = {}
    labels = [lbl for lbl, _ in predicted]
    top1 = labels[0] if labels else None
    top1_score = float(predicted[0][1]) if predicted else 0.0

    if expected_label is not None:
        answers[QUESTION_TOP1_EXACT] = top1 == expected_label
        answers[QUESTION_IN_TOPK] = expected_label in labels[:k]
        answers[QUESTION_CATEGORY_MATCH] = bool(
            top1 is not None
            and get_category_for_label(top1) == get_category_for_label(expected_label)
        )

    answers[QUESTION_CONFIDENCE] = top1_score >= min_confidence

    if all_predictions is not None:
        if top1 is None:
            answers[QUESTION_AGREEMENT] = False
        else:
            votes = sum(
                1
                for preds in all_predictions.values()
                if any(lbl == top1 for lbl, _ in preds)
            )
            answers[QUESTION_AGREEMENT] = votes >= 2

    if expected_route is not None:
        router = switcher if switcher is not None else Switcher()
        decision = router.route(list(predicted))
        answers[QUESTION_ROUTE] = decision["route"] == expected_route

    return RubricResult(answers=answers)


def rubric_report(results: Sequence[RubricResult]) -> Dict[str, Any]:
    """
    Aggregate rubric results: mean score plus the pass rate of each
    question over the cases where that question applied. The
    per-question rates are the point of the method — they show WHICH
    narrow criterion is failing, where a single mean cannot.

    Raises ValueError on an empty result list.
    """
    if not results:
        raise ValueError("rubric_report requires at least one result")
    per_question: Dict[str, float] = {}
    for q in ALL_QUESTIONS:
        asked = [r.answers[q] for r in results if q in r.answers]
        if asked:
            per_question[q] = sum(asked) / len(asked)
    return {
        "n": len(results),
        "mean_score": float(np.mean([r.score for r in results])),
        "per_question": per_question,
    }
