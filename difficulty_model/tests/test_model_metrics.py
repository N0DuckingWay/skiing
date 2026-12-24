"""Tests for model_metrics.py: every metric against a library or a hand calculation, and the group bootstrap.

Run with:  python -m pytest difficulty_model/tests
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.stats
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import model_metrics as mm  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")    # an undefined metric is NaN, without a warning either


def graded_runs(n=5000, classes=4, seed=3):
    """Ratings drawn from the very probabilities that are returned with them: a perfectly calibrated model."""
    rng = np.random.default_rng(seed)
    level = rng.random(n)
    top = classes - 1
    return rng.binomial(top, level), scipy.stats.binom.pmf(np.arange(classes), top, level[:, None])


def kappa_by_hand(y, hard, power):
    """Weighted kappa from its definition: 1 - observed / expected disagreement, distances taken between classes."""
    observed = np.mean(np.abs(y - hard) ** power)
    return 1 - observed / np.mean(np.abs(y[:, None] - hard[None, :]) ** power)


def test_accuracy_ratio_matches_somers_d_and_gini():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 500)
    s = y + rng.normal(0, 1.2, 500)
    assert mm.accuracy_ratio(y, s) == pytest.approx(scipy.stats.somersd(y, s).statistic, abs=1e-9)
    yb = (y >= 2).astype(int)
    assert mm.accuracy_ratio(yb, s) == pytest.approx(2 * roc_auc_score(yb, s) - 1)
    assert mm.accuracy_ratio(y, y.astype(float)) == 1 and mm.accuracy_ratio(y, -y.astype(float)) == -1


def test_accuracy_ratio_with_ties_and_missing_classes():
    rng = np.random.default_rng(1)
    y = rng.choice([0, 1, 3], 400, p=[0.6, 0.3, 0.1])           # uneven classes, so the pair weights matter
    s = np.round(y + rng.normal(0, 1.5, 400))                   # many equal scores
    assert mm.accuracy_ratio(y, s) == pytest.approx(scipy.stats.somersd(y, s).statistic, abs=1e-9)
    assert mm.accuracy_ratio(y, np.ones(400)) == 0
    assert np.isnan(mm.accuracy_ratio(np.ones(5, dtype=int), np.arange(5.0)))
    assert np.isnan(mm.accuracy_ratio(np.array([0, 1, 2]), np.array([0.1, np.nan, 0.3])))


def test_rps_mse_by_hand():
    y = np.array([0, 3])
    p = np.array([[1, 0, 0, 0], [0.25, 0.25, 0.25, 0.25]])
    assert mm.rps(y, p) == pytest.approx(((0) + (0.25**2 + 0.5**2 + 0.75**2) / 3) / 2)
    assert mm.rps_per_row(y, p) == pytest.approx([0, (0.25**2 + 0.5**2 + 0.75**2) / 3])
    assert mm.mse_score(y, p) == pytest.approx((0 + (3 - 1.5) ** 2) / 2)
    assert mm.rmse_score(y, p) == pytest.approx(np.sqrt(mm.mse_score(y, p)))
    assert mm.expected_score(p) == pytest.approx([0, 1.5]) and mm.hard_class(np.eye(4)[[2, 0]]).tolist() == [2, 0]


def test_rps_punishes_distance():
    y = np.array([0])
    assert mm.rps(y, np.eye(4)[[1]]) == pytest.approx(1 / 3) and mm.rps(y, np.eye(4)[[3]]) == pytest.approx(1)


def test_nadeau_bengio_by_hand():
    d = np.array([0.001, 0.003, 0.002, 0.002])        # var(ddof=1) = 6.667e-7
    by_hand = np.sqrt((1 / 4 + 0.25) * 6.6667e-7)
    assert mm.nadeau_bengio_se(d, n_train=800, n_test=200) == pytest.approx(by_hand, rel=1e-3)
    assert np.isnan(mm.nadeau_bengio_se(d[:1], n_train=800, n_test=200))      # one fold has no spread


def test_perfect_and_prior_predictions():
    y = np.repeat([0, 1, 2, 3], 25)
    perfect = np.eye(4)[y]
    m = mm.all_metrics(y, perfect)
    assert m["accuracy"] == m["within_one"] == m["qwk"] == 1 and m["rps"] == 0 and m["rmse_score"] == 0
    assert mm.all_metrics(y, np.full((100, 4), 0.25))["rps_skill"] == pytest.approx(0)
    assert set(m) == set(mm.METRIC_KEYS)
    assert m["n"] == 100 and m["ar"] == m["ks_1"] == m["rps_skill"] == m["r2_score"] == m["auc_ovr_macro"] == 1
    assert m["gross_error"] == m["ece_0"] == m["brier"] == 0 and m["log_loss"] == pytest.approx(0)


def test_all_metrics_by_hand():
    y = np.array([0, 1, 2, 3, 3, 1])
    hard = np.array([0, 2, 2, 1, 3, 0])                 # off by 0, 1, 0, -2, 0, -1
    proba = 0.2 + 0.2 * np.eye(4)[hard]                 # 0.4 on the class picked and 0.2 on the others
    score = 1.2 + 0.2 * hard
    m = mm.all_metrics(y, proba)
    assert m["accuracy"] == pytest.approx(3 / 6) and m["balanced_accuracy"] == pytest.approx((1 + 0 + 1 + 0.5) / 4)
    assert m["within_one"] == pytest.approx(5 / 6) and m["gross_error"] == pytest.approx(1 / 6)
    assert m["within_two"] == 1
    far = mm.all_metrics(np.array([0, 0, 3, 3]), 0.2 + 0.2 * np.eye(4)[[3, 3, 1, 1]])      # two runs off by 3, two by 2
    assert far["within_two"] == pytest.approx(0.5) and far["within_one"] == 0
    assert m["over_rate"] == pytest.approx(1 / 6)       # run 2: called harder than it is rated
    assert m["under_rate"] == pytest.approx(2 / 6)      # runs 4 and 6: called easier
    f1 = np.array([2 / 3, 0, 2 / 3, 2 / 3])
    assert m["f1_macro"] == pytest.approx(f1.mean()) and m["f1_weighted"] == pytest.approx(f1 @ [1, 2, 1, 2] / 6)
    assert m["mse_class"] == pytest.approx(1) and m["rmse_class"] == pytest.approx(1)
    assert m["mae_class"] == pytest.approx(4 / 6) and m["mae_score"] == pytest.approx(np.abs(y - score).mean())
    assert m["mse_score"] == pytest.approx(((y - score) ** 2).mean())
    assert m["r2_score"] == pytest.approx(1 - m["mse_score"] / np.var(y))
    assert m["qwk"] == pytest.approx(kappa_by_hand(y, hard, 2)) and m["lwk"] == pytest.approx(kappa_by_hand(y, hard, 1))
    assert m["kendall_tau"] == pytest.approx(scipy.stats.kendalltau(y, score).statistic)
    assert m["log_loss"] == pytest.approx(-(3 * np.log(0.4) + 3 * np.log(0.2)) / 6)
    assert m["brier"] == pytest.approx((3 * (0.6**2 + 3 * 0.2**2) + 3 * (0.8**2 + 0.4**2 + 2 * 0.2**2)) / 6)
    shares = np.tile(np.array([1, 2, 1, 2]) / 6, (6, 1))
    assert m["rps_skill"] == pytest.approx(1 - mm.rps(y, proba) / mm.rps(y, shares))
    assert m["ar_threshold_1"] == pytest.approx(2 * roc_auc_score(y > 1, proba[:, 2:].sum(axis=1)) - 1)
    assert m["auc_ovr_macro"] == pytest.approx(np.mean([roc_auc_score(y == k, proba[:, k]) for k in range(4)]))
    assert mm.threshold_ar(y, proba) == pytest.approx([m[f"ar_threshold_{k}"] for k in range(3)])


def test_missing_class_gives_nan_not_an_error():
    y = np.array([0, 0, 1, 1])
    p = np.full((4, 4), 0.25)
    m = mm.all_metrics(y, p)
    assert np.isnan(m["ar_threshold_2"]) and np.isfinite(m["accuracy"])
    assert np.isnan(m["ks_2"]) and np.isnan(m["auc_ovr_macro"]) and np.isfinite(m["ar_threshold_0"])


def test_kappa_measures_distance_between_classes_when_one_is_missing():
    y, hard = np.array([0, 1, 3, 3, 0, 1]), np.array([0, 0, 3, 1, 1, 3])      # class 2 is neither rated nor predicted
    m = mm.all_metrics(y, np.eye(4)[hard])
    assert m["qwk"] == pytest.approx(kappa_by_hand(y, hard, 2)) and m["lwk"] == pytest.approx(kappa_by_hand(y, hard, 1))


def test_one_class_no_rows_and_missing_probabilities():
    y, proba = graded_runs(50)
    one = mm.all_metrics(np.ones(50, dtype=int), proba)
    undefined = {"qwk", "lwk", "mcc", "kendall_tau", "ar", "ar_threshold_0", "ar_threshold_1", "ar_threshold_2",
                 "ks_0", "ks_1", "ks_2", "r2_score", "rps_skill", "auc_ovr_macro"}
    assert {k for k, v in one.items() if np.isnan(v)} == undefined
    proba[7] = np.nan                                       # what a failed fit leaves behind
    for y_, p_ in ((y, proba), (y[:0], proba[:0])):
        m = mm.all_metrics(y_, p_)
        assert m.pop("n") == len(y_) and set(m) == set(mm.METRIC_KEYS) - {"n"} and np.isnan(list(m.values())).all()
        assert np.isnan(list(mm.headline_metrics(y_, p_).values())).all()


@pytest.mark.parametrize("name", ["hard_class", "confusion", "per_class_table", "decile_table"])
def test_tables_and_the_hard_class_refuse_missing_probabilities(name):
    """A failed prediction must never be counted, or written to a file, as an easy run."""
    y, proba = graded_runs(40)
    args = (proba,) if name == "hard_class" else (y, proba)
    assert len(getattr(mm, name)(*args))
    proba[3, 1] = proba[7] = np.nan                         # one probability missing, and all of them
    with pytest.raises(ValueError, match="2 of 40 .* missing probability"):
        getattr(mm, name)(*args)


def test_every_metric_is_nan_with_a_missing_probability():
    y, proba = graded_runs(40)
    proba[3] = np.nan
    assert np.isnan([mm.weighted_kappa(y, proba, "quadratic"), mm.weighted_kappa(y, proba, "linear"), mm.rps(y, proba),
                     mm.mse_score(y, proba), mm.rmse_score(y, proba), *mm.threshold_ar(y, proba),
                     mm.accuracy_ratio(y, mm.expected_score(proba))]).all()


def test_match_shares_by_hand():
    counts = np.array([[2, 1, 0, 1], [1, 3, 0, 0], [0, 2, 4, 0], [0, 0, 1, 5]])      # row = official, column = model
    got = mm.match_shares(counts)
    assert got["n"] == 20
    assert [got[k] for k in ("same", "harder", "easier")] == pytest.approx([0.7, 0.1, 0.2])
    assert got["within_one"] == pytest.approx(0.95) and got["within_two"] == pytest.approx(0.95)    # one easy run called expert
    easy = mm.match_shares(np.where(np.arange(4)[:, None] == 0, counts, 0))
    assert easy["n"] == 4 and easy["easier"] == 0 and easy["same"] == pytest.approx(0.5)
    nothing = mm.match_shares(np.zeros((4, 4), int))
    assert nothing.pop("n") == 0 and len(nothing) == 5 and np.isnan(list(nothing.values())).all()


def test_match_shares_agree_with_all_metrics():
    rng = np.random.default_rng(0)
    y, proba = rng.integers(0, 4, 200), rng.dirichlet(np.ones(4), 200)
    m, s = mm.all_metrics(y, proba), mm.match_shares(mm.confusion(y, proba))
    for share, key in {"n": "n", "same": "accuracy", "harder": "over_rate", "easier": "under_rate",
                       "within_one": "within_one", "within_two": "within_two"}.items():
        assert s[share] == pytest.approx(m[key])
    assert s["same"] + s["harder"] + s["easier"] == pytest.approx(1)


def test_tables_of_no_runs_are_empty():
    y, proba = np.array([], dtype=int), np.empty((0, 4))
    counts = mm.confusion(y, proba)
    assert counts.tolist() == [[0] * 4] * 4 and counts.dtype == mm.confusion(np.array([1]), np.eye(4)[[1]]).dtype
    table, usual = mm.per_class_table(y, proba), mm.per_class_table(np.array([1]), np.eye(4)[[1]])
    assert table["support"].tolist() == [0] * 4 and table[["precision", "recall", "f1"]].isna().all(axis=None)
    assert table.columns.equals(usual.columns) and table.index.equals(usual.index) and table.dtypes.equals(usual.dtypes)


def test_metrics_of_no_runs_are_nan_without_a_warning():
    y, proba = np.array([], dtype=int), np.empty((0, 4))
    assert np.isnan([mm.rps(y, proba), mm.mse_score(y, proba), mm.rmse_score(y, proba)]).all()
    x, captured = mm.cap_curve(y > 1, proba[:, 1])
    assert np.isnan(x).tolist() == np.isnan(captured).tolist() == [True]


def test_same_prediction_for_every_run_ranks_nothing():
    y, _ = graded_runs(1001)
    m = mm.all_metrics(y, np.tile([0.231, 0.361, 0.299, 0.109], (1001, 1)))   # the class-prior baseline
    assert m["ar"] == m["ar_threshold_0"] == m["ks_0"] == m["qwk"] == m["mcc"] == 0 and np.isnan(m["kendall_tau"])


def test_probabilities_that_sum_to_one_only_roughly():
    y, proba = graded_runs(200)
    rounded = mm.all_metrics(y, proba.astype("float32").astype(float))      # as XGBoost returns them
    assert rounded == pytest.approx(mm.all_metrics(y, proba), abs=1e-6)


@pytest.mark.parametrize("classes", [2, 6])
def test_other_numbers_of_classes(classes):
    y, proba = graded_runs(3000, classes)
    m = mm.all_metrics(y, proba)
    ars = mm.threshold_ar(y, proba)
    assert list(m) == list(mm.METRIC_KEYS) and len(ars) == classes - 1
    assert m["ar_threshold_0"] == ars[0] and np.isnan(m["ar_threshold_2"]) == (classes == 2)
    assert mm.confusion(y, proba).shape == (classes, classes) and len(mm.per_class_table(y, proba)) == classes
    if classes == 2:
        assert m["ar"] == pytest.approx(ars[0]) and m["rps"] == pytest.approx(np.mean((proba[:, 1] - y) ** 2))


def test_headline_metrics_are_part_of_all_metrics():
    y, proba = graded_runs(300)
    m = mm.all_metrics(y, proba)
    headline = mm.headline_metrics(y, proba)
    assert mm.HEADLINE_METRICS == ("accuracy", "within_one", "ar", "rmse_score", "mse_score", "qwk", "rps")
    assert tuple(headline) == mm.HEADLINE_METRICS and headline == {k: m[k] for k in mm.HEADLINE_METRICS}


def test_ks_statistic():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert mm.ks_statistic(y, np.array([1, 2, 3, 5, 4, 6, 7, 8.0])) == pytest.approx(0.75)    # at 3: 3/4 against none
    assert np.isnan(mm.ks_statistic(y[:4], np.arange(4.0)))


def test_per_class_table_and_confusion():
    y = np.array([0, 0, 1, 1, 1, 3])
    proba = np.eye(4)[[0, 1, 1, 1, 0, 1]]                               # 2 and 3 are never predicted, 2 never rated
    table = mm.per_class_table(y, proba)
    assert list(table.columns) == ["precision", "recall", "f1", "support"] and table["support"].tolist() == [2, 3, 0, 1]
    assert table.loc[0].tolist() == pytest.approx([1 / 2, 1 / 2, 1 / 2, 2])
    assert table.loc[1].tolist() == pytest.approx([2 / 4, 2 / 3, 4 / 7, 3])
    assert table.loc[2, ["precision", "recall", "f1"]].isna().all()
    assert np.isnan(table.loc[3, "precision"]) and table.loc[3, "recall"] == table.loc[3, "f1"] == 0
    assert mm.confusion(y, proba).tolist() == [[1, 1, 0, 0], [1, 2, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]]     # rows: rated


def test_psi_ece_and_deciles():
    a = np.random.default_rng(1).normal(size=5000)
    assert mm.psi(a, a) == pytest.approx(0, abs=1e-9) and mm.psi(a, a + 1) > 0.25
    assert mm.ece(np.array([0, 1] * 500), np.full(1000, 0.5)) == pytest.approx(0)
    y, p = graded_runs()
    t = mm.decile_table(y, p)
    assert len(t) == 10 and t["mean_true_class"].is_monotonic_increasing
    assert t["n"].tolist() == [500] * 10 and t["mean_score"].is_monotonic_increasing and t.attrs["monotone"] is True
    shares = t[["share_0", "share_1", "share_2", "share_3"]]
    assert shares.sum(axis=1).to_numpy() == pytest.approx(1)
    assert (shares @ np.arange(4)).to_numpy() == pytest.approx(t["mean_true_class"].to_numpy())
    assert (t["mean_score"] - t["mean_true_class"]).abs().max() < 0.15      # calibrated by construction
    assert mm.decile_table(3 - y, p).attrs["monotone"] is False


def test_equal_scores_share_a_decile():
    y = np.array([0, 1, 2, 3] * 25)
    one = mm.decile_table(y, np.full((100, 4), 0.25))
    assert one["n"].tolist() == [100] and one["mean_true_class"].tolist() == [1.5]
    two = mm.decile_table(y, np.eye(4)[np.repeat([1, 2], [5, 95])])
    assert two["n"].tolist() == [5, 95]


def test_psi_by_hand():
    def term(actual, expected):
        return (actual - expected) * np.log(actual / expected)

    def yes_no(no, yes):
        return np.repeat([0, 1], [no, yes])

    # Two-valued predictors: the rare value has a bin of its own, whichever side it is on.
    assert mm.psi(yes_no(5, 95), yes_no(50, 50)) == pytest.approx(term(0.5, 0.05) + term(0.5, 0.95))
    assert mm.psi(yes_no(95, 5), yes_no(50, 50)) == pytest.approx(term(0.5, 0.05) + term(0.5, 0.95))
    # An empty bin counts as a share of 1e-4. Values outside the reference range fall in the end bins.
    assert mm.psi(np.arange(10), np.full(20, -3)) == pytest.approx(term(1, 0.1) + 9 * term(1e-4, 0.1))
    assert np.isnan(mm.psi(np.arange(10), np.array([]))) and np.isnan(mm.psi(np.arange(3.0), np.array([1, np.nan])))


def test_psi_of_shares_holds_the_formula_and_the_floor():
    rng = np.random.default_rng(2)
    before, after = rng.dirichlet(np.ones(10), size=2)
    assert mm.psi_of_shares(before, after) == pytest.approx(((after - before) * np.log(after / before)).sum(), abs=1e-12)
    empty = (1e-4 - 0.4) * np.log(1e-4 / 0.4) + (1 - 0.6) * np.log(1 / 0.6)         # an empty bin counts as a share of 1e-4
    assert mm.psi_of_shares([0.4, 0.6], [0, 1]) == pytest.approx(empty, abs=1e-12)
    # psi is that of the shares of its bins: tenths here.
    values = rng.normal(size=1000)
    share = np.bincount(np.searchsorted(np.sort(values)[99:900:100], values + 0.3), minlength=10) / 1000
    assert mm.psi(values, values + 0.3) == pytest.approx(mm.psi_of_shares(np.full(10, 0.1), share), abs=1e-12)


def test_ece_by_hand():
    p = np.repeat([0.1, 0.9], 10)
    y = np.repeat([1, 0, 1, 0], [3, 7, 8, 2])
    assert mm.ece(y, p) == pytest.approx(0.5 * 0.2 + 0.5 * 0.1)
    # The errors of a small and a large bin must not cancel each other: 5 x -0.9 and 95 x +0.047.
    p = np.repeat([0.1, 0.9], [5, 95])
    y = np.repeat([1, 0], [5 + 81, 14])
    assert mm.ece(y, p) == pytest.approx((4.5 + 4.5) / 100)
    assert np.isnan(mm.ece(y[:0], p[:0])) and np.isnan(mm.ece(np.array([0, 1]), np.array([0.5, np.nan])))


def test_calibration_slope_and_intercept():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.02, 0.98, 20_000)
    y = (rng.random(20_000) < p).astype(int)
    slope, intercept = mm.calibration_slope_intercept(y, p)
    assert slope == pytest.approx(1, abs=0.05) and intercept == pytest.approx(0, abs=0.05)
    # Overconfident and too high: logit(q) = 2 * logit(p) + 0.5, so the fit must undo exactly that.
    slope_q, intercept_q = mm.calibration_slope_intercept(y, expit(2 * logit(p) + 0.5))
    assert slope_q == pytest.approx(slope / 2, rel=1e-4)
    assert intercept_q == pytest.approx(intercept - slope / 4, abs=1e-4)
    p[:2], y[:2] = (0, 1), (1, 0)                           # certain and wrong: no infinite logit
    assert np.isfinite(mm.calibration_slope_intercept(y, p)).all()


@pytest.mark.parametrize("y, p", [
    ([0, 1, 0, 1], [0.3, 0.3, 0.3, 0.3]),                   # the same probability everywhere
    ([0, 0, 1, 1], [0.1, 0.4, 0.4, 0.9]),                   # the outcomes do not overlap: no finite slope fits best
    ([1, 1, 0, 0], [0.1, 0.4, 0.6, 0.9]),
    ([1, 1, 1, 1], [0.1, 0.4, 0.6, 0.9]),
    ([0, 1, 0, 1], [0.1, 0.4, np.nan, 0.9]),
])
def test_calibration_line_is_nan_when_none_fits(y, p):
    assert np.isnan(mm.calibration_slope_intercept(np.array(y), np.array(p))).all()


def test_curves_are_thinned():
    y, p = graded_runs(5000)
    above = p[:, 2:].sum(axis=1)
    x, yv = mm.roc_points(y > 1, above)
    assert len(x) <= 500 and x[0] == 0 and x[-1] == 1
    assert len(x) == len(yv) == 500 and yv[0] == 0 and yv[-1] == 1
    assert (np.diff(x) >= 0).all() and (np.diff(yv) >= 0).all()
    assert np.trapezoid(yv, x) == pytest.approx(roc_auc_score(y > 1, above), abs=1e-3)
    cx, cy = mm.cap_curve(y > 1, above, max_points=50)
    assert len(cx) == len(cy) == 50 and cx[0] == cy[0] == 0 and cx[-1] == cy[-1] == 1


def test_cap_curve_by_hand_and_against_the_accuracy_ratio():
    x, captured = mm.cap_curve(np.array([1, 0, 1, 0]), np.array([0.9, 0.5, 0.5, 0.1]))    # the two at 0.5 come together
    assert x.tolist() == [0, 0.25, 0.75, 1] and captured.tolist() == [0, 0.5, 1, 1]
    y, p = graded_runs(400)
    x, captured = mm.cap_curve(y > 1, p[:, 2:].sum(axis=1))
    perfect = (1 - np.mean(y > 1)) / 2                      # area between a perfect curve and the diagonal
    assert (np.trapezoid(captured, x) - 0.5) / perfect == pytest.approx(mm.threshold_ar(y, p)[1])


def test_curves_of_one_class_are_nan():
    for curve in (mm.roc_points, mm.cap_curve):
        x, yv = curve(np.ones(4, dtype=int), np.arange(4.0))
        assert np.isnan(x).all() and np.isnan(yv).all()


def test_group_bootstrap_resamples_whole_groups_with_shared_draws():
    y, pa = graded_runs(60)
    _, pb = graded_runs(60, seed=4)
    g = np.repeat(list("abcdef"), 10)
    b = mm.group_bootstrap(y, {"a": pa, "b": pb}, g, draws=50, seed=7)
    assert len(b) == 100 and set(b["model"]) == {"a", "b"}
    assert b.equals(mm.group_bootstrap(y, {"a": pa, "b": pb}, g, draws=50, seed=7))
    assert list(b.columns) == ["draw", "model", *mm.HEADLINE_METRICS] and (b.groupby("draw").size() == 2).all()
    assert not b.equals(mm.group_bootstrap(y, {"a": pa, "b": pb}, g, draws=50, seed=8))

    # Every model gets the same draws: the same predictions under two names never differ.
    twins = mm.group_bootstrap(y, {"a": pa, "b": pa.copy()}, g, draws=50, seed=7)
    first, second = (twins[twins["model"] == name].drop(columns="model").reset_index(drop=True) for name in "ab")
    pd.testing.assert_frame_equal(first, second)
    assert first["accuracy"].nunique() > 10


def test_group_bootstrap_never_splits_a_group():
    size, right = np.array([7, 20, 33]), np.array([1, 0, 1])        # all runs of a group are right, or all are wrong
    g = np.repeat([4, 9, 2], size)
    y = np.arange(60) % 4
    order = np.random.default_rng(2).permutation(60)                # the runs of a group need not follow each other
    proba = np.eye(4)[np.where(np.repeat(right, size) == 1, y, (y + 1) % 4)]
    b = mm.group_bootstrap(y[order], {"m": proba[order]}, g[order], draws=200, seed=1)
    times = np.array([t for t in itertools.product(range(4), repeat=3) if sum(t) == 3])     # how often each is drawn
    reachable = np.unique((times @ (size * right)) / (times @ size))
    distance = np.abs(b["accuracy"].to_numpy()[:, None] - reachable).min(axis=1)
    assert distance.max() < 1e-12 and b["accuracy"].nunique() == len(reachable)
