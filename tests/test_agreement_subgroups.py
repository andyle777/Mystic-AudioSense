"""Inter-rater agreement (Kappa ceiling + confusable pairs) and
per-subgroup reporting (estate extension pass; Active Learning /
High-Fidelity Labels note and CTG Fetal Wellbeing note).

Label -> category mappings used here were verified empirically against
the live taxonomy before writing these tests ("Bark" and "Dog" both
map to "Animal sounds"; the fuzzy matcher maps "Cat" to "Human
sounds" via "mastication", so "Cat" is deliberately NOT used).
"""
import pytest

from audiosense.evaluation import (
    cohens_kappa,
    confusable_pairs,
    kappa_report,
    subgroup_report,
)


def test_kappa_perfect_agreement():
    assert cohens_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0


def test_kappa_known_value():
    # po = 0.75, pe = 0.5 -> kappa = 0.5
    a = ["x", "x", "y", "y"]
    b = ["x", "y", "y", "y"]
    assert cohens_kappa(a, b) == pytest.approx(0.5)


def test_kappa_single_label_throughout_is_one():
    assert cohens_kappa(["x", "x"], ["x", "x"]) == 1.0


def test_kappa_rejects_mismatch_and_empty():
    with pytest.raises(ValueError):
        cohens_kappa(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        cohens_kappa([], [])


def test_kappa_report_mean_and_pairs():
    rep = kappa_report(
        {
            "rater1": ["calm", "tense", "calm", "tense"],
            "rater2": ["calm", "tense", "calm", "calm"],
            "rater3": ["calm", "tense", "calm", "tense"],
        }
    )
    assert rep["pairs"]["rater1|rater3"] == 1.0
    assert 0.0 < rep["mean_kappa"] < 1.0
    assert "ceiling" in rep["ceiling_note"]


def test_kappa_report_needs_two_raters():
    with pytest.raises(ValueError):
        kappa_report({"only": ["a"]})


def test_confusable_pairs_ranked():
    a = ["calm", "calm", "tense", "calm", "happy"]
    b = ["tense", "tense", "tense", "calm", "sad"]
    pairs = confusable_pairs(a, b)
    assert pairs[0] == (("calm", "tense"), 2)
    assert (("happy", "sad"), 1) in pairs
    assert len(pairs) == 2


def test_subgroup_report_disparity():
    hit = ([("Bark", 0.9)], "Bark")
    miss = ([("Bark", 0.9)], "Dog")  # right category, wrong label: top-1 miss
    cases = [
        (hit[0], hit[1], "studio"),
        (hit[0], hit[1], "studio"),
        (miss[0], miss[1], "field"),
        (miss[0], miss[1], "field"),
    ]
    rep = subgroup_report(cases)
    assert rep["per_group"]["studio"]["top1_accuracy"] == 1.0
    assert rep["per_group"]["field"]["top1_accuracy"] == 0.0
    assert rep["overall_top1_accuracy"] == 0.5
    assert rep["disparity"] == 1.0


def test_subgroup_report_empty_raises():
    with pytest.raises(ValueError):
        subgroup_report([])
