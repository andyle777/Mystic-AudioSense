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


# --- Transcript evaluation: WER beside meaning preservation -----------------
#
# Extension pass (estate article upgrade, 29 Dec 2026), from the ASR
# Meaning Preservation note: WER counts every word error alike — a
# dropped article and a flipped negation are each one error — while a
# meaning-preservation judge separates the two. The note's judge is a
# prompt-tuned LLM (AUC 0.90); this module takes the judge as an
# injected callable so the metric is testable and the judge swappable,
# and ships a deterministic heuristic stand-in (no severe error AND
# WER <= 0.5). The stand-in is NOT the note's judge and makes no AUC
# claim. The note's adjudication also warns that severe errors — a
# changed negation, number or name in an otherwise fluent transcript —
# are exactly where a judge is likeliest to be fooled, so they are
# broken out as their own reported figure, never folded into the mean.

import re as _re

_NEGATIONS = {
    "not", "no", "never", "cannot", "can't", "won't", "don't",
    "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "shouldn't", "couldn't", "wouldn't", "n't",
}

_NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
    "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million",
}

_NUMBER_RE = _re.compile(r"\d+(?:[.,]\d+)?")


def _tokens(text: str) -> List[str]:
    return _re.findall(r"[A-Za-z']+|\d+(?:[.,]\d+)?", text)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """
    Word error rate: Levenshtein distance over word tokens, divided
    by the reference token count. An empty reference scores 0.0 when
    the hypothesis is also empty and 1.0 otherwise.
    """
    ref = [t.lower() for t in _tokens(reference)]
    hyp = [t.lower() for t in _tokens(hypothesis)]
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[len(hyp)] / len(ref)


def _numbers(text: str) -> List[str]:
    toks = [t.lower() for t in _tokens(text)]
    return sorted(_NUMBER_RE.findall(text) + [t for t in toks if t in _NUMBER_WORDS])


def _names(text: str) -> List[str]:
    # Heuristic: capitalised tokens that are not sentence-initial.
    toks = _tokens(text)
    return sorted(
        t for i, t in enumerate(toks) if i > 0 and t[:1].isupper() and t.isalpha()
    )


def detect_severe_errors(reference: str, hypothesis: str) -> List[str]:
    """
    Detect the severe-error subclasses the meaning-preservation note
    names: a changed negation, number or name between reference and
    hypothesis. Returns a sublist of ["negation_changed",
    "number_changed", "name_changed"] (empty when none fire).

    Detection is set-based and deliberately conservative: it compares
    the multiset of negations / numbers / capitalised non-initial
    names on each side. It will miss a swapped name of the same
    capitalisation class only when the name sets coincide — the
    breakout exists so these cases are counted, not hidden in a mean.
    """
    errors: List[str] = []
    ref_neg = sorted(t.lower() for t in _tokens(reference) if t.lower() in _NEGATIONS)
    hyp_neg = sorted(t.lower() for t in _tokens(hypothesis) if t.lower() in _NEGATIONS)
    if ref_neg != hyp_neg:
        errors.append("negation_changed")
    if _numbers(reference) != _numbers(hypothesis):
        errors.append("number_changed")
    if _names(reference) != _names(hypothesis):
        errors.append("name_changed")
    return errors


def heuristic_meaning_judge(reference: str, hypothesis: str) -> bool:
    """
    Deterministic stand-in judge: meaning is preserved when no severe
    error fired and WER <= 0.5. This is a testable placeholder for the
    note's prompt-tuned LLM judge, not a reproduction of it.
    """
    return not detect_severe_errors(reference, hypothesis) and (
        word_error_rate(reference, hypothesis) <= 0.5
    )


def transcript_report(
    cases: Sequence[Tuple[str, str]],
    judge=None,
) -> Dict[str, Any]:
    """
    Score ``(reference, hypothesis)`` transcript pairs the way the
    meaning-preservation note prescribes: WER reported BESIDE a
    yes/no meaning-preserved rate, with the severe-error subclass
    broken out as its own figures (count, rate, and per-subclass
    counts). ``judge`` is a callable ``(reference, hypothesis) ->
    bool``; the default is :func:`heuristic_meaning_judge`.

    Raises ValueError on an empty case list.
    """
    if not cases:
        raise ValueError("transcript_report requires at least one case")
    judge = judge if judge is not None else heuristic_meaning_judge
    rows: List[Dict[str, Any]] = []
    breakdown: Dict[str, int] = {
        "negation_changed": 0,
        "number_changed": 0,
        "name_changed": 0,
    }
    for ref, hyp in cases:
        severe = detect_severe_errors(ref, hyp)
        for kind in severe:
            breakdown[kind] += 1
        rows.append(
            {
                "reference": ref,
                "hypothesis": hyp,
                "wer": word_error_rate(ref, hyp),
                "meaning_preserved": bool(judge(ref, hyp)),
                "severe_errors": severe,
            }
        )
    n = float(len(rows))
    severe_cases = sum(1 for r in rows if r["severe_errors"])
    return {
        "n": len(rows),
        "wer": sum(r["wer"] for r in rows) / n,
        "meaning_preserved_rate": sum(r["meaning_preserved"] for r in rows) / n,
        "severe_error_count": severe_cases,
        "severe_error_rate": severe_cases / n,
        "severe_breakdown": breakdown,
        "cases": rows,
    }


# --- Inter-rater agreement: Kappa as the ceiling ----------------------------
#
# Extension pass, from the Active Learning / High-Fidelity Labels note:
# where classification is ambiguous even for experts there is no
# ground truth to be accurate against — the metric is ALIGNMENT
# (Cohen's Kappa), expert-to-expert agreement is the ceiling on any
# accuracy figure, and re-labelling effort belongs on the most
# confusable class pairs, not spread uniformly. AudioSense's
# audio->emotion labels are contested in exactly this way (the DOVE
# record), so the suite gains the instruments: pairwise Kappa, and
# the confusion-pair ranking that says where re-labelling pays.

def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """
    Cohen's Kappa between two raters' label sequences. Returns 1.0
    for perfect agreement, ~0.0 for chance-level agreement. Raises
    ValueError on empty or mismatched inputs; two raters who both use
    a single identical label throughout score 1.0 (no chance term).
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("kappa inputs must have equal length")
    if not labels_a:
        raise ValueError("cohens_kappa requires at least one item")
    n = len(labels_a)
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    cats = set(labels_a) | set(labels_b)
    pe = sum(
        (sum(1 for a in labels_a if a == c) / n)
        * (sum(1 for b in labels_b if b == c) / n)
        for c in cats
    )
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def kappa_report(ratings: Dict[str, Sequence[str]]) -> Dict[str, Any]:
    """
    Pairwise Cohen's Kappa over ``{rater: labels}`` plus the mean —
    the agreement ceiling any accuracy figure for these labels must
    be read against. Raises ValueError with fewer than two raters.
    """
    if len(ratings) < 2:
        raise ValueError("kappa_report requires at least two raters")
    names = sorted(ratings)
    pairs: Dict[str, float] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs[f"{a}|{b}"] = cohens_kappa(ratings[a], ratings[b])
    return {
        "pairs": pairs,
        "mean_kappa": float(np.mean(list(pairs.values()))),
        "ceiling_note": (
            "mean pairwise Kappa is the ceiling on any accuracy "
            "reported for these labels"
        ),
    }


def confusable_pairs(
    labels_a: Sequence[str], labels_b: Sequence[str]
) -> List[Tuple[Tuple[str, str], int]]:
    """
    Ranked disagreement pairs between two label sequences:
    ``[((label_a, label_b), count), ...]``, most-confused first.
    This is where targeted re-labelling is spent, per the note,
    instead of uniform re-labelling.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("confusable_pairs inputs must have equal length")
    counts: Dict[Tuple[str, str], int] = {}
    for a, b in zip(labels_a, labels_b):
        if a != b:
            counts[(a, b)] = counts.get((a, b), 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


# --- Per-subgroup reporting (disparity cannot ship unnoticed) ---------------
#
# Extension pass, from the CTG Fetal Wellbeing note: adding metadata
# improved that study's headline metric while WIDENING subgroup
# disparities, reported against the authors' own intervention. The
# transferable rule for this suite: whenever a change raises the
# headline score, per-subgroup performance is reported in the same
# run. subgroup_report is that instrument. (The note's other half —
# prefer the objective signal-derived label where one exists — is a
# labelling policy, recorded as a proposal in the branch file; it has
# no code surface here.)

def subgroup_report(
    cases: Sequence[Tuple[Sequence[Prediction], str, str]],
) -> Dict[str, Any]:
    """
    Per-subgroup top-1 accuracy over ``(predicted, expected, group)``
    cases, with the overall figure and the disparity (best minus
    worst group). Raises ValueError on an empty case list.
    """
    if not cases:
        raise ValueError("subgroup_report requires at least one case")
    by_group: Dict[str, List[float]] = {}
    for pred, exp, group in cases:
        by_group.setdefault(group, []).append(rank_metrics(pred, exp)["top1_hit"])
    per_group = {
        g: {"n": len(v), "top1_accuracy": sum(v) / len(v)}
        for g, v in sorted(by_group.items())
    }
    accs = [v["top1_accuracy"] for v in per_group.values()]
    total_n = sum(v["n"] for v in per_group.values())
    overall = sum(
        v["top1_accuracy"] * v["n"] for v in per_group.values()
    ) / total_n
    return {
        "n": total_n,
        "overall_top1_accuracy": overall,
        "per_group": per_group,
        "disparity": (max(accs) - min(accs)) if len(accs) > 1 else 0.0,
    }


# --- Per-class metrics and the split gap (held-out-source evaluation) -------
#
# Extension pass, from the Whale Vocalizations note's adjudication: a
# random split of pooled recordings puts test clips in the same
# recordings and conditions as training clips, so autocorrelated
# audio makes such splits optimistic. The suite therefore reports
# per-class metrics on a held-out-source split (see probe.py's
# held_out_source_split) BESIDE the random-split figures, and the gap
# between the two splits is itself a reported number.

def per_class_report(
    cases: Sequence[Tuple[Sequence[Prediction], str]],
) -> Dict[str, Any]:
    """
    Per-expected-class top-1 / category accuracy over
    ``(predicted, expected_label)`` cases. Raises ValueError on an
    empty case list.
    """
    if not cases:
        raise ValueError("per_class_report requires at least one case")
    by_class: Dict[str, List[Dict[str, float]]] = {}
    for pred, exp in cases:
        by_class.setdefault(exp, []).append(rank_metrics(pred, exp))
    per_class = {
        c: {
            "n": len(rows),
            "top1_accuracy": sum(r["top1_hit"] for r in rows) / len(rows),
            "category_accuracy": sum(r["category_hit"] for r in rows) / len(rows),
        }
        for c, rows in sorted(by_class.items())
    }
    return {"n": len(cases), "per_class": per_class}


def split_gap_report(
    random_metrics: Dict[str, float],
    heldout_metrics: Dict[str, float],
) -> Dict[str, float]:
    """
    The optimism gap between a random split and a held-out-source
    split: for every metric present in both, ``random - heldout``.
    A positive gap is the amount the random split overstated.
    """
    return {
        key: float(random_metrics[key]) - float(heldout_metrics[key])
        for key in random_metrics
        if key in heldout_metrics and isinstance(random_metrics[key], (int, float))
    }
