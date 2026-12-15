"""Метрики: macro-F1 и accuracy@k с CI, Recall@k / MRR, entity P/R/F1 strict и partial, согласие."""
import pytest

from src import metrics as M


def test_classification_point_and_ci():
    y, p = ["a", "a", "b", "c"], ["a", "b", "b", "c"]
    top = [["a", "b"], ["b", "a"], ["b", "c"], ["c", "a"]]
    r = M.classification(y, p, top, ks=(2,), n_boot=50)
    assert r["accuracy"][0] == pytest.approx(0.75)
    assert r["macro_f1"][0] == pytest.approx(M.macro_f1(y, p))
    assert r["acc@2"][0] == pytest.approx(1.0)
    assert r["macro_f1"][1] <= r["macro_f1"][0] <= r["macro_f1"][2]


def test_ranking_zero_means_not_found():
    r = M.ranking([1, 3, 0, 2], ks=(1, 3), n_boot=20)
    assert r["R@1"][0] == pytest.approx(0.25)
    assert r["R@3"][0] == pytest.approx(0.75)
    assert r["MRR"][0] == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)


def e(s, t, typ):
    return {"start": s, "end": t, "type": typ}


def test_entity_strict_and_partial():
    gold = [e(0, 16, "DEVICE"), e(30, 38, "SERVICE")]
    pred = [e(0, 10, "DEVICE"), e(30, 38, "SERVICE"), e(30, 38, "PLAN")]
    assert M.match(gold, pred, "strict") == (1, 3, 2)
    assert M.match(gold, pred, "partial") == (2, 3, 2)
    s = M.entity_scores([gold], [pred], "strict", ["DEVICE", "SERVICE"], n_boot=10)
    assert s["precision"][0] == pytest.approx(0.5) and s["recall"][0] == pytest.approx(0.5)
    assert s["by_type"]["SERVICE"]["f1"][0] == pytest.approx(1.0)


def test_agreement():
    r = M.agreement(["a", "b", "a", "b"], ["a", "b", "a", "a"], n_boot=20)
    assert r["accuracy"][0] == pytest.approx(0.75)
    assert -1 <= r["kappa"][0] <= 1


def test_paired_diff_sign():
    y = ["a", "b", "c", "a", "b", "c"]
    worse, better = ["a", "a", "a", "a", "a", "a"], ["a", "b", "c", "a", "b", "a"]
    r = M.paired_diff(y, worse, better, n_boot=50)
    assert r["diff"][0] > 0 and r["p_b_better"] > 0.5
