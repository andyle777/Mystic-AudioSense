"""Downstream evaluation + boolean rubric (audiosense/evaluation.py).

Motivation pinned by the Google-150 notes: MSEB finding 2 and the S2R
diagnostic show a front end's proxy metric does not predict downstream
quality — so these metrics score predictions against ground truth
(top-1 / top-k / category / MRR). The rubric tests pin the Adaptive
Precise Boolean Rubrics method: narrow yes/no questions, an adaptive
relevance filter (a question is only asked when its inputs exist), and
granularity a coarse accuracy cannot express.
"""
import pytest

from audiosense.evaluation import (
    classification_report,
    rank_metrics,
    rubric_report,
    score_prediction,
)


# --- rank metrics: the kind of error matters ---

def test_rank_metrics_exact_top1():
    m = rank_metrics([("Dog", 0.9), ("Cat", 0.5)], "Dog")
    assert m == {
        "reciprocal_rank": 1.0,
        "top1_hit": 1.0,
        "topk_hit": 1.0,
        "category_hit": 1.0,
    }


def test_rank_metrics_second_place():
    m = rank_metrics([("Bark", 0.9), ("Dog", 0.5)], "Dog", k=5)
    assert m["reciprocal_rank"] == 0.5
    assert m["top1_hit"] == 0.0
    assert m["topk_hit"] == 1.0
    # Wrong label, same taxonomy category ("Animal sounds"): a
    # different KIND of error than a wrong category, and it shows here.
    assert m["category_hit"] == 1.0


def test_rank_metrics_absent_label():
    m = rank_metrics([("Music", 0.9)], "Dog")
    assert m["reciprocal_rank"] == 0.0
    assert m["top1_hit"] == 0.0
    assert m["topk_hit"] == 0.0
    assert m["category_hit"] == 0.0


def test_rank_metrics_topk_window():
    preds = [("a", 0.9), ("b", 0.8), ("Dog", 0.7)]
    assert rank_metrics(preds, "Dog", k=2)["topk_hit"] == 0.0
    assert rank_metrics(preds, "Dog", k=3)["topk_hit"] == 1.0


def test_classification_report_aggregates():
    cases = [
        ([("Dog", 0.9)], "Dog"),
        ([("Bark", 0.9), ("Dog", 0.4)], "Dog"),
        ([("Music", 0.9)], "Dog"),
    ]
    rep = classification_report(cases, k=5)
    assert rep["n"] == 3
    assert rep["top1_accuracy"] == pytest.approx(1 / 3)
    assert rep["topk_accuracy"] == pytest.approx(2 / 3)
    assert rep["category_accuracy"] == pytest.approx(2 / 3)
    assert rep["mrr"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)


def test_classification_report_empty_cases_raise():
    with pytest.raises(ValueError):
        classification_report([])


# --- boolean rubric: adaptive filter + granularity ---

def test_rubric_perfect_prediction_scores_one():
    r = score_prediction([("Dog", 0.9)], expected_label="Dog")
    assert r.answers == {
        "top1_exact": True,
        "expected_in_topk": True,
        "category_match": True,
        "confidence_meets_threshold": True,
    }
    assert r.score == 1.0


def test_rubric_adaptive_filter_skips_unanswerable_questions():
    # No expected label, no per-model lists, no expected route: only
    # the always-applicable confidence question may be asked.
    r = score_prediction([("Dog", 0.9)])
    assert set(r.answers) == {"confidence_meets_threshold"}
    assert r.applicable == 1


def test_rubric_granularity_partial_credit():
    # Top-1 wrong but the right category and in top-k: coarse top-1
    # accuracy calls this 0; the rubric separates the failures.
    r = score_prediction(
        [("Bark", 0.9), ("Dog", 0.4)], expected_label="Dog", k=5
    )
    assert r.answers["top1_exact"] is False
    assert r.answers["expected_in_topk"] is True
    assert r.answers["category_match"] is True
    assert r.answers["confidence_meets_threshold"] is True
    assert r.score == 0.75


def test_rubric_low_confidence_fails_threshold_question():
    r = score_prediction([("Dog", 0.1)], expected_label="Dog")
    assert r.answers["confidence_meets_threshold"] is False
    assert r.score == 0.75


def test_rubric_cross_model_agreement_question():
    all_preds = {
        "ast": [("Dog", 0.8)],
        "pann": [("Dog", 0.6)],
        "yamnet": [("Cat", 0.7)],
    }
    r = score_prediction(
        [("Dog", 0.7)], expected_label="Dog", all_predictions=all_preds
    )
    assert r.answers["cross_model_agreement"] is True

    solo = {
        "ast": [("Dog", 0.8)],
        "pann": [("Cat", 0.6)],
        "yamnet": [("Bird", 0.7)],
    }
    r2 = score_prediction(
        [("Dog", 0.7)], expected_label="Dog", all_predictions=solo
    )
    assert r2.answers["cross_model_agreement"] is False


def test_rubric_route_question():
    r = score_prediction(
        [("Speech", 0.9)], expected_route="transcription"
    )
    assert r.answers["route_matches_expectation"] is True
    r2 = score_prediction([("Speech", 0.9)], expected_route="rag")
    assert r2.answers["route_matches_expectation"] is False


def test_rubric_empty_prediction_is_all_no():
    r = score_prediction([], expected_label="Dog")
    assert r.answers["top1_exact"] is False
    assert r.answers["confidence_meets_threshold"] is False
    assert r.score == 0.0


def test_rubric_report_per_question_rates():
    results = [
        score_prediction([("Dog", 0.9)], expected_label="Dog"),
        score_prediction([("Bark", 0.9)], expected_label="Dog"),
        score_prediction([("Dog", 0.9)]),  # confidence question only
    ]
    rep = rubric_report(results)
    assert rep["n"] == 3
    # top1_exact was asked twice, passed once — the rate is over the
    # cases where the question applied, not over all cases.
    assert rep["per_question"]["top1_exact"] == 0.5
    assert rep["per_question"]["confidence_meets_threshold"] == 1.0
    # Case 2 (Bark for Dog) still earns category_match + confidence:
    # its rubric score is 0.5 where top-1 accuracy sees only a miss.
    assert rep["mean_score"] == pytest.approx((1.0 + 0.5 + 1.0) / 3)


def test_rubric_report_empty_raises():
    with pytest.raises(ValueError):
        rubric_report([])
