"""S2R headroom diagnostic (audiosense/evaluation.py headroom_report).

Pins the diagnostic experiment from the Speech-to-Retrieval note:
run the SAME downstream scorer on the real front-end output and on
the perfect front-end output, and read the gap as the headroom. Here
the front end's output is the ranked label list and the perfect
version is the oracle ranking — expected label first, the model's
other predictions kept in order. The tests pin where the gap lands:
a label found but mis-ranked costs top-1/MRR and nothing at top-k;
a label not found at all costs everything.
"""
import pytest

from audiosense.evaluation import classification_report, headroom_report


def test_headroom_zero_for_perfect_model():
    cases = [
        ([("Dog", 0.9), ("Cat", 0.5)], "Dog"),
        ([("Music", 0.8)], "Music"),
    ]
    rep = headroom_report(cases, k=5)
    assert rep["n"] == 2
    assert rep["actual"] == rep["ceiling"]
    assert rep["headroom"] == {
        "top1_accuracy": 0.0,
        "topk_accuracy": 0.0,
        "category_accuracy": 0.0,
        "mrr": 0.0,
    }


def test_headroom_misranked_label_costs_rank_not_recall():
    # "Dog" is found, at rank 2 behind a same-category label: the
    # diagnostic separates mis-ranking from not-finding.
    rep = headroom_report([([("Bark", 0.9), ("Dog", 0.4)], "Dog")], k=5)
    assert rep["headroom"]["top1_accuracy"] == 1.0
    assert rep["headroom"]["mrr"] == 0.5
    assert rep["headroom"]["topk_accuracy"] == 0.0
    assert rep["headroom"]["category_accuracy"] == 0.0


def test_headroom_absent_label_costs_everything():
    rep = headroom_report([([("Music", 0.9)], "Dog")], k=5)
    assert rep["actual"]["top1_accuracy"] == 0.0
    assert rep["ceiling"]["top1_accuracy"] == 1.0
    assert rep["headroom"] == {
        "top1_accuracy": 1.0,
        "topk_accuracy": 1.0,
        "category_accuracy": 1.0,
        "mrr": 1.0,
    }


def test_headroom_empty_prediction_still_has_a_ceiling():
    # A model that predicted nothing is compared against the oracle
    # ranking of the same case, not dropped from the evaluation.
    rep = headroom_report([([], "Dog")], k=5)
    assert rep["actual"]["mrr"] == 0.0
    assert rep["ceiling"]["mrr"] == 1.0
    assert rep["headroom"]["top1_accuracy"] == 1.0


def test_headroom_aggregates_and_matches_classification_report():
    cases = [
        ([("Dog", 0.9)], "Dog"),
        ([("Bark", 0.9), ("Dog", 0.4)], "Dog"),
        ([("Music", 0.9)], "Dog"),
    ]
    rep = headroom_report(cases, k=5)
    assert rep["actual"] == classification_report(cases, k=5)
    assert rep["ceiling"]["top1_accuracy"] == 1.0
    assert rep["headroom"]["top1_accuracy"] == pytest.approx(2 / 3)
    assert rep["headroom"]["mrr"] == pytest.approx((0.0 + 0.5 + 1.0) / 3)


def test_headroom_empty_cases_raise():
    with pytest.raises(ValueError):
        headroom_report([])
