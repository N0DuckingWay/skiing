"""Tests for ordinal_models.py: the estimators, the preprocessing and the pipeline of every model family.

Run with:  python -m pytest difficulty_model/tests
"""

import io
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning as SklearnConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.tools.sm_exceptions import ConvergenceWarning, HessianInversionWarning
from xgboost import XGBClassifier

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import model_config as mc  # noqa: E402
import ordinal_models as om  # noqa: E402
from conftest import BASE, SPEC  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")    # no family may warn about a fit that went well

FAMILIES = ("B0", "B1", "B2", "F1", "F2", "F3", "F4", "F5", "F6")
NUMBERS = ["a", "b", "noise"]
FEW_TREES = {"F3": {"n_estimators": 20}, "F4": {"n_estimators": 40, "early_stopping_rounds": 5},
             "F5": {"n_estimators": 40, "early_stopping_rounds": 5}}     # enough where the quality does not matter


@pytest.fixture
def ordinal_data():
    """1,200 rows in 40 groups whose class rises with a and falls with b: a (X, y, groups) tuple."""
    rng = np.random.default_rng(0)
    n = 1200
    x = rng.normal(size=(n, 3))
    y = np.digitize(1.5 * x[:, 0] - 0.5 * x[:, 1] + rng.logistic(size=n), [-1.5, 0, 1.5])
    X = pd.DataFrame(x, columns=["a", "b", "noise"])
    X["cat"] = rng.choice(list("vwxyz"), n)
    X["gappy"] = np.where(rng.random(n) < 0.1, np.nan, x[:, 2])
    X["slope_p90_deg"] = 20 + 6 * x[:, 0]
    X["slope_p90_grp_rank"] = np.where(rng.random(n) < 0.05, np.nan, rng.random(n))
    return X, y, rng.integers(0, 40, n)


class Recorder(BaseEstimator):
    """A stand-in for XGBoost that only notes what it is fitted with."""

    def __init__(self, n_estimators=100, early_stopping_rounds=10):
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, X, y, eval_set=None, verbose=True):
        self.classes_, self.rows_, self.y_ = np.unique(y), X.index, y
        self.valid_rows_ = eval_set[0][0].index if eval_set else None
        self.valid_y_ = eval_set[0][1] if eval_set else None
        self.best_iteration = 7
        return self


# ---------------------------------------------------------------- baseline and ordered logit

def test_prior_classifier_gives_everyone_the_class_shares(ordinal_data):
    X, y, _ = ordinal_data
    m = clone(om.PriorClassifier()).fit(X, y)
    assert np.allclose(m.predict_proba(X), np.bincount(y) / len(y)) and m.predict_proba(X[:3]).shape == (3, 4)
    assert list(m.classes_) == [0, 1, 2, 3] and set(m.predict(X)) == {np.bincount(y).argmax()}


def test_ordered_logit_recovers_signs_and_gives_probabilities(ordinal_data):
    X, y, g = ordinal_data
    m = om.OrderedLogit(prob_floor=0).fit(X[["a", "b"]], y)
    p = m.predict_proba(X[["a", "b"]])
    assert om.OrderedLogit().fit(X[["a", "b"]], y).predict_proba(X[["a", "b"]]) == pytest.approx((p + 0.001) / 1.004)
    assert p.shape == (1200, 4) and np.allclose(p.sum(1), 1) and (p >= 0).all()
    assert m.coef_[0] > 1 and m.coef_[1] < 0 and list(m.classes_) == [0, 1, 2, 3] and m.converged_
    assert {"coef", "se_cluster", "p", "odds_ratio"} <= set(m.summary_frame(g).columns)
    assert m.coef_ == pytest.approx([1.5, -0.5], abs=0.15) and m.thresholds_ == pytest.approx([-1.5, 0, 1.5], abs=0.2)
    easier_or_equal = expit(m.thresholds_ - (X[["a", "b"]].to_numpy() @ m.coef_)[:, None])      # the model's formula
    assert p.cumsum(axis=1)[:, :3] == pytest.approx(easier_or_equal) and (m.predict(X[["a", "b"]]) == p.argmax(1)).all()


def test_ordered_logit_summary_uses_whole_groups(ordinal_data):
    X, y, _ = ordinal_data
    twice = pd.concat([X[NUMBERS]] * 2, ignore_index=True)          # every run twice: no more evidence than once
    y2, groups = np.tile(y, 2), np.tile([f"g{i}" for i in range(1200)], 2)
    table = om.OrderedLogit().fit(twice, y2).summary_frame(groups)
    once = om.OrderedLogit().fit(X[NUMBERS], y).summary_frame(np.arange(1200))
    assert list(table.index) == NUMBERS and table["se_cluster"].to_numpy() == pytest.approx(once["se_cluster"], rel=0.01)
    by_library = OrderedModel(y2, twice, distr="logit").fit(
        method="bfgs", disp=0, cov_type="cluster", cov_kwds={"groups": np.tile(np.arange(1200), 2)})
    assert table["se_cluster"].to_numpy() == pytest.approx(by_library.bse[:3], rel=1e-4)
    assert table["z"].to_numpy() == pytest.approx(by_library.tvalues[:3], rel=1e-3)
    assert table["p"].to_numpy() == pytest.approx(by_library.pvalues[:3], rel=1e-2)
    assert 0.05 < table.loc["noise", "p"] < 0.95                    # so the p-values were not all compared at 0
    assert table["odds_ratio"].to_numpy() == pytest.approx(np.exp(table["coef"]))


def test_ordered_logit_reports_a_fit_without_standard_errors(ordinal_data):
    X, y, g = ordinal_data
    with pytest.warns(HessianInversionWarning):
        m = om.OrderedLogit().fit(X[["a"]].assign(same=X["a"]), y)      # two equal columns: no unique solution
    assert not m.converged_ and np.isfinite(m.predict_proba(X[["a"]].assign(same=X["a"]))).all()
    assert m.summary_frame(g)["se_cluster"].isna().all()


def test_ordered_logit_reports_a_search_that_stopped_early(ordinal_data, monkeypatch):
    X, y, _ = ordinal_data
    monkeypatch.setattr(mc, "LOGIT_MAX_ITER", 1)
    with pytest.warns(ConvergenceWarning):
        assert not om.OrderedLogit().fit(X[["a", "b"]], y).converged_


# ---------------------------------------------------------------- cumulative classifier

def test_cumulative_classifier_is_a_valid_distribution_and_monotone(ordinal_data):
    X, y, g = ordinal_data
    m = om.CumulativeOrdinalClassifier(XGBClassifier(n_estimators=40, max_depth=2), monotone_columns=["a"]).fit(X[NUMBERS], y)
    p = m.predict_proba(X[NUMBERS])
    assert np.allclose(p.sum(1), 1) and (p >= -1e-12).all()

    def score(frame):
        return m.predict_proba(frame) @ np.arange(4)

    assert (score(X[NUMBERS].assign(a=2.0)) >= score(X[NUMBERS].assign(a=-2.0)) - 1e-9).all()
    steps = np.array([score(X[NUMBERS].assign(a=a)) for a in np.linspace(-3, 3, 25)])
    assert (np.diff(steps, axis=0) >= -1e-9).all() and np.ptp(steps, axis=0).min() > 0.5      # rises at every step
    free = om.CumulativeOrdinalClassifier(XGBClassifier(n_estimators=40, max_depth=2)).fit(X[NUMBERS], y)
    steps = np.array([free.predict_proba(X[NUMBERS].assign(a=a)) @ np.arange(4) for a in np.linspace(-3, 3, 25)])
    assert (np.diff(steps, axis=0) < -1e-3).any()               # without the constraint it does not


def test_cumulative_classifier_never_gives_a_negative_probability():
    class Backwards(DummyClassifier):
        """Gives yes the probability of no, so P(y > k) rises with k."""
        def predict_proba(self, X):
            return super().predict_proba(X)[:, ::-1]

    y = np.repeat([0, 1, 2, 3], [40, 30, 20, 10])               # P(y > k) = 0.6, 0.3, 0.1, so backwards 0.4, 0.7, 0.9
    X, repaired = np.zeros((100, 1)), np.array([[0.6, 0, 0, 0.4]] * 2)
    m = om.CumulativeOrdinalClassifier(Backwards(strategy="prior"), prob_floor=0).fit(X, y)
    assert m.predict_proba(X[:2]) == pytest.approx(repaired)
    p = om.CumulativeOrdinalClassifier(Backwards(strategy="prior")).fit(X, y).predict_proba(X[:2])      # with the floor
    assert p == pytest.approx((repaired + 0.001) / 1.004) and p.sum(axis=1) == pytest.approx([1, 1])


class Given(BaseEstimator):
    """A yes/no classifier that reads its answers from X: the k-th one fitted gives those of column k."""

    fitted = 0

    def fit(self, X, y):
        self.column_ = Given.fitted
        Given.fitted += 1
        return self

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, self.column_], X[:, self.column_]])


def test_cumulative_classifier_gives_every_class_a_little():
    """Where the thresholds cross, a class would get exactly 0, which makes the log loss infinite if it is the right one."""
    answers = np.random.default_rng(0).random((2000, 3))                    # P(y > k) of each run: they cross in most
    Given.fitted = 0
    m = om.CumulativeOrdinalClassifier(Given()).fit(answers, np.resize([0, 1, 2, 3], 2000))
    p, repaired = m.predict_proba(answers), np.minimum.accumulate(answers, axis=1)
    lowest = mc.PROB_FLOOR / (1 + 4 * mc.PROB_FLOOR)                        # what a class with probability 0 gets
    assert p.min() == pytest.approx(lowest) and (p > 0.99 * mc.PROB_FLOOR).all() and np.allclose(p.sum(axis=1), 1)
    harder = 1 - p.cumsum(axis=1)[:, :3]
    assert (np.diff(harder, axis=1) < 0).all()                              # P(y > k) falls with k ...
    for k in range(3):                                                      # ... and ranks the runs as before
        order = np.argsort(repaired[:, k])
        assert (np.diff(harder[order, k]) >= -1e-12).all() and np.abs(harder[:, k] - repaired[:, k]).max() < 0.004


@pytest.mark.parametrize("family", ["B1", "B2", "F1", "F3", "F5"])
def test_floor_is_part_of_the_fitted_model(ordinal_data, monkeypatch, family):
    """A later change of the setting must not change what a frozen model predicts."""
    X, y, g = ordinal_data
    model = om.fit_model(om.build_model(family, FEW_TREES.get(family, {}), SPEC, n_trees=5), X, y, g)
    before, file = model.predict_proba(X), io.BytesIO()
    joblib.dump(model, file)
    monkeypatch.setattr(mc, "PROB_FLOOR", 0.1)
    file.seek(0)
    assert np.array_equal(joblib.load(file).predict_proba(X), before)
    # A new model takes the setting of now: what is left of the probabilities without a floor is 1 / 1.4 of them.
    new = om.fit_model(om.build_model(family, FEW_TREES.get(family, {}), SPEC, n_trees=5), X, y, g).predict_proba(X)
    assert new == pytest.approx((before * 1.004 - 0.001 + 0.1) / 1.4)


def test_cumulative_classifier_fits_one_model_per_threshold():
    X = pd.DataFrame({"a": range(6)})
    y = np.array([0.0, 0, 1, 2, 3, 3])                          # float classes, as pandas reads them beside missing ones
    m = om.CumulativeOrdinalClassifier(Recorder()).fit(X, y, n_trees=[5, 6, 7])
    assert [e.y_.tolist() for e in m.estimators_] == [[0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1]]
    assert [e.n_estimators for e in m.estimators_] == [5, 6, 7] and m.estimators_[0].early_stopping_rounds is None
    assert [e.n_estimators for e in clone(m).fit(X, y, n_trees=9).estimators_] == [9, 9, 9]
    assert [e.n_estimators for e in clone(m).fit(X, y).estimators_] == [100, 100, 100]
    with pytest.raises(ValueError):
        clone(m).fit(X, y, n_trees=[5, 6])                      # one count too few


# ---------------------------------------------------------------- early stopping

def test_grouped_early_stopping_modes(ordinal_data):
    X, y, g = ordinal_data
    es, patient = (om.GroupedEarlyStopping(XGBClassifier(n_estimators=300, early_stopping_rounds=patience, max_depth=2)).fit(
        X[NUMBERS], y, groups=g) for patience in (10, 300))
    # It grows 10 more trees after the best one and stops. When it waits for as many trees as it may grow, it never stops.
    grown = es.estimator_.get_booster().num_boosted_rounds()
    assert 0 < es.best_iteration_ and grown == es.best_iteration_ + 1 + 10 and grown < 100
    assert patient.estimator_.get_booster().num_boosted_rounds() == 300
    fixed = om.GroupedEarlyStopping(XGBClassifier(n_estimators=300, max_depth=2), n_trees_fixed=25).fit(X[NUMBERS], y)
    assert fixed.predict_proba(X[NUMBERS]).shape == (1200, 4)
    assert fixed.estimator_.get_booster().num_boosted_rounds() == 25 and not hasattr(fixed, "best_iteration_")
    assert np.abs(fixed.predict_proba(X[NUMBERS]).sum(1) - 1).max() < 1e-12     # XGBoost's own are 32-bit floats
    with pytest.raises(ValueError, match="groups"):
        om.GroupedEarlyStopping(XGBClassifier()).fit(X[NUMBERS], y)


def test_early_stopping_holds_out_whole_groups():
    groups = np.array([f"g{i}" for i in np.random.default_rng(1).integers(0, 40, 1000)])
    X, y = pd.DataFrame({"a": range(1000)}), np.arange(1000) % 4
    es = om.GroupedEarlyStopping(Recorder()).fit(X, y, groups=pd.Series(groups, index=range(5, 1005)))
    train, valid = es.estimator_.rows_, es.estimator_.valid_rows_
    assert not set(groups[train]) & set(groups[valid]) and len(train) + len(valid) == 1000
    assert len(set(groups[valid])) == 6 and (es.estimator_.valid_y_ == y[valid]).all()     # 15% of 40 groups
    again = clone(es).fit(X, y, groups=groups)
    assert again.estimator_.valid_rows_.equals(valid)
    assert not clone(es).set_params(seed=1).fit(X, y, groups=groups).estimator_.valid_rows_.equals(valid)


def test_early_stopping_of_the_cumulative_classifier(ordinal_data):
    X, y, g = ordinal_data
    es = om.GroupedEarlyStopping(om.CumulativeOrdinalClassifier(Recorder())).fit(X, y, groups=g)
    assert es.best_iteration_ == [7, 7, 7]
    for k, model in enumerate(es.estimator_.estimators_):
        assert (model.valid_y_ == (y[model.valid_rows_] > k)).all()         # each threshold is judged on its own question
    fixed = om.GroupedEarlyStopping(om.CumulativeOrdinalClassifier(Recorder()), n_trees_fixed=[3, 4, 5]).fit(X, y, groups=g)
    models = fixed.estimator_.estimators_
    assert [m.n_estimators for m in models] == [3, 4, 5] and all(len(m.rows_) == 1200 for m in models)     # no row held out
    assert all(m.valid_rows_ is None for m in models)


@pytest.mark.parametrize("estimator", [Recorder(), om.CumulativeOrdinalClassifier(Recorder())])     # as in F4 and F5
def test_early_stopping_names_a_class_that_is_only_in_the_held_out_groups(estimator):
    groups = np.arange(400) // 10
    X, y = pd.DataFrame({"a": range(400)}), np.arange(400) % 3.0         # float classes, as in the dataset
    held_out = om.GroupedEarlyStopping(Recorder()).fit(X, y, groups=groups).estimator_.valid_rows_
    y[held_out[:5]] = 3
    with pytest.raises(ValueError, match="class 3 "):
        om.GroupedEarlyStopping(estimator).fit(X, y, groups=groups)
    assert om.GroupedEarlyStopping(estimator, n_trees_fixed=5).fit(X, y).classes_.tolist() == [0, 1, 2, 3]    # none held out
    y[np.setdiff1d(np.arange(400), held_out)[0]] = 3                    # one run of it to learn from is enough
    assert om.GroupedEarlyStopping(estimator).fit(X, y, groups=groups).classes_.tolist() == [0, 1, 2, 3]


# ---------------------------------------------------------------- clipping and temperature

def test_clipper_and_temperature():
    c = om.Clipper(1, 99).fit(np.arange(101.0).reshape(-1, 1))
    assert c.transform([[500.0], [-5.0]]).ravel().tolist() == [99, 1]
    rng = np.random.default_rng(0)
    level = rng.normal(size=(3000, 4))
    honest = np.exp(level) / np.exp(level).sum(axis=1, keepdims=True)
    y = (honest.cumsum(axis=1) < rng.random((3000, 1))).sum(axis=1)         # drawn from the honest probabilities
    p = honest ** 3 / (honest ** 3).sum(axis=1, keepdims=True)              # overconfident: temperature 3 undoes it
    t = om.TemperatureScaler().fit(p, y)
    assert t.temperature_ > 1 and log_loss(y, t.transform(p)) < log_loss(y, p)
    assert t.temperature_ == pytest.approx(3, rel=0.1) and t.transform(p) == pytest.approx(honest, abs=0.03)
    unsure = honest ** 0.5 / (honest ** 0.5).sum(1, keepdims=True)
    assert om.TemperatureScaler().fit(unsure, y).temperature_ == pytest.approx(0.5, rel=0.1)


def test_clipper_ignores_missing_values_and_keeps_names():
    X = pd.DataFrame({"a": [*range(101), np.nan], "b": 1.0})
    out = om.Clipper(10, 90).set_output(transform="pandas").fit_transform(X)
    assert list(out.columns) == ["a", "b"] and out["a"].min() == 10 and out["a"].max() == 90
    assert out["a"].isna().tolist() == X["a"].isna().tolist() and (out["b"] == 1).all()


def test_temperature_copes_with_zero_probabilities():
    p = np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.5, 0.5], [0.2, 0.8, 0, 0]] * 5)
    t = om.TemperatureScaler().fit(p, np.array([1.0, 1, 2, 0] * 5))         # the first run's class had probability 0
    out = t.transform(p)
    assert np.isfinite(t.temperature_) and np.isfinite(out).all() and np.allclose(out.sum(axis=1), 1)
    assert (out.argmax(axis=1) == p.argmax(axis=1)).all()


# ---------------------------------------------------------------- preprocessing

@pytest.fixture
def raw():
    """A small table with every kind of predictor."""
    rng = np.random.default_rng(2)
    return pd.DataFrame({"deg": rng.normal(20, 5, 400), "size_m": np.exp(rng.normal(6, 1, 400)),
                         "part_pct": rng.uniform(0, 100, 400), "rare_pct": np.where(np.arange(400) % 20 == 0, 30.0, 0),
                         "both_m": np.where(np.arange(400) % 10 == 0, 50.0, 0), "bent_m": rng.exponential(5, 400),
                         "kind": np.resize(["x", "y", "z"], 400), "unused": "text"})


ENTRY = BASE | {"columns": ["deg", "size_m", "kind", "part_pct", "rare_pct", "both_m", "bent_m"], "categorical": ["kind"],
                "log": ["size_m", "both_m", "bent_m"], "share": ["part_pct", "rare_pct"], "indicator": ["rare_pct", "both_m"],
                "spline": ["bent_m"]}


def test_linear_preprocessor_applies_the_steps_of_each_column(raw):
    pre = om.linear_preprocessor(ENTRY).fit(raw)
    out = pre.transform(raw)
    assert isinstance(out, pd.DataFrame) and set(out.columns) == {
        "deg", "size_m", "part_pct", "rare_pct", "both_m", "kind_y", "kind_z", *(f"bent_m_sp_{i}" for i in range(5))}

    def scaled(x):
        return (x - x.mean()) / x.std(ddof=0)

    def clipped(x):
        return x.clip(*np.percentile(x, [0.5, 99.5]))

    assert out["deg"].to_numpy() == pytest.approx(scaled(clipped(raw["deg"])))
    assert out["size_m"].to_numpy() == pytest.approx(scaled(np.log1p(clipped(raw["size_m"]))))
    assert out["part_pct"].to_numpy() == pytest.approx(scaled(clipped(raw["part_pct"])))
    assert out["rare_pct"].to_numpy() == pytest.approx(scaled((raw["rare_pct"] > 0).astype(float)))     # share and indicator
    assert out["both_m"].to_numpy() == pytest.approx(scaled((raw["both_m"] > 0).astype(float)))         # log and indicator
    assert out["kind_y"].tolist() == (raw["kind"] == "y").astype(float).tolist()
    assert not np.linalg.matrix_rank(np.column_stack([out, np.ones(400)])) < out.shape[1] + 1   # no hidden constant (F1)


def test_linear_preprocessor_learns_from_the_training_rows_only(raw):
    pre = om.linear_preprocessor(ENTRY).fit(raw)
    new = raw[:3].assign(deg=[1e6, np.nan, -1e6], bent_m=np.nan)
    out = pre.transform(new)
    known = pre.transform(raw)
    assert out["deg"].iloc[[0, 2]].to_numpy() == pytest.approx([known["deg"].max(), known["deg"].min()])   # training caps
    centre = pre.transform(raw[:1].assign(deg=raw["deg"].median(), bent_m=raw["bent_m"].median()))
    assert out["deg"].iloc[1] == pytest.approx(centre["deg"].iloc[0])                                      # training median
    assert out.filter(like="bent_m").iloc[0].to_numpy() == pytest.approx(centre.filter(like="bent_m").iloc[0])
    assert out.notna().all(axis=None) and out.index.equals(new.index)


def test_indicator_columns_are_not_clipped(ordinal_data):
    """Above zero in 0.4% of the training rows: the caps would make the column all zeros, and F1 could not be fitted."""
    X, y, g = ordinal_data
    rows = np.r_[[np.flatnonzero(y == k)[0] for k in range(4)], np.flatnonzero(y == 3)[1]]      # in every class
    X["rare_pct"] = 0.0
    X.loc[rows, "rare_pct"] = [5, 20, 0.1, 60, 100]
    assert np.percentile(X["rare_pct"], mc.CLIP_PERCENTILES[1]) == 0
    entry = BASE | {"columns": ["a", "b", "rare_pct"], "share": ["rare_pct"], "indicator": ["rare_pct"]}
    model = om.fit_model(om.build_model("F1", {}, {"linear": entry}), X, y, g)
    design = model[:-1].transform(X)
    assert design["rare_pct"].nunique() == 2 and (design["rare_pct"] > 0).to_numpy().nonzero()[0].tolist() == sorted(rows)
    assert model[-1].converged_ and model[-1].summary_frame(g).notna().all(axis=None)
    assert np.isfinite(om.proportional_odds_check(design, y, g).to_numpy(dtype=float)).all()


def test_a_gap_in_an_indicator_column_is_not_above_zero(raw):
    """As in variable_analysis, which judges these columns by is_positive alone."""
    pre = om.linear_preprocessor(ENTRY).fit(raw)
    out = pre.transform(raw[:3].assign(rare_pct=[np.nan, 0, 1], both_m=[np.nan, 0, 1]))
    for c in ("rare_pct", "both_m"):
        assert out[c].iloc[0] == out[c].iloc[1] < out[c].iloc[2]


def test_preprocessors_accept_an_empty_column_and_no_categories(raw):
    gone = raw.assign(deg=np.nan)
    entry = BASE | {"columns": ["deg", "size_m"]}
    with pytest.warns(RuntimeWarning, match="All-NaN"):
        out = om.linear_preprocessor(entry).fit_transform(gone)
    assert (out["deg"] == 0).all() and list(out.columns) == ["deg", "size_m"]
    assert list(om.tree_preprocessor(entry).fit_transform(gone).columns) == ["deg", "size_m"]


def test_unknown_categories_do_not_stop_a_prediction(raw):
    new = raw[:2].assign(kind=["never seen", "y"])
    with pytest.warns(UserWarning, match="unknown categories"):
        out = om.linear_preprocessor(ENTRY).fit(raw).transform(new)
    assert out[["kind_y", "kind_z"]].to_numpy().tolist() == [[0, 0], [1, 0]]        # counts as the left-out category
    codes = om.tree_preprocessor(ENTRY).fit(raw).transform(new)["kind"]
    assert np.isnan(codes.iloc[0]) and codes.iloc[1] == 1


def test_tree_preprocessor_keeps_names_values_and_gaps(ordinal_data):
    X, _, _ = ordinal_data
    out = om.tree_preprocessor(SPEC["tree"]).fit_transform(X)
    assert isinstance(out, pd.DataFrame) and sorted(out.columns) == sorted(SPEC["tree"]["columns"])
    pd.testing.assert_frame_equal(out[[*NUMBERS, "gappy"]], X[[*NUMBERS, "gappy"]])
    assert out["gappy"].isna().sum() == X["gappy"].isna().sum() > 0
    assert (out["cat"] == X["cat"].map({c: i for i, c in enumerate("vwxyz")})).all()


# ---------------------------------------------------------------- families

def test_every_family_fits_clones_and_predicts(ordinal_data):
    X, y, g = ordinal_data
    for fam in FAMILIES:
        m = om.fit_model(clone(om.build_model(fam, {}, SPEC)), X, y, g)
        p = m.predict_proba(X)
        assert p.shape == (1200, 4) and np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1), fam
        assert list(m.classes_) == [0, 1, 2, 3] and (m.predict(X) == p.argmax(axis=1)).all(), fam
    assert om.build_model("F1", {}, SPEC)[-1].__class__ is om.OrderedLogit     # F1 with a categorical, a spline and NaN fits
    assert om.fit_model(om.build_model("F1", {}, SPEC), X, y, g)[-1].converged_


def clear_cut_runs(seed):
    """A (X, y, groups) tuple like ordinal_data, but the class follows from the slope with hardly any chance in it."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1200, 3))
    y = np.digitize(40 * x[:, 0] - 0.5 * x[:, 1] + rng.logistic(size=1200), [-28, 0, 28])
    X = pd.DataFrame(x, columns=NUMBERS).assign(cat=rng.choice(list("vwxyz"), 1200), gappy=x[:, 2],
                                                slope_p90_deg=20 + 6 * x[:, 0], slope_p90_grp_rank=x[:, 0])
    return X, y, rng.integers(0, 40, 1200)


@pytest.mark.parametrize("family", FAMILIES)
def test_no_family_calls_a_class_impossible(family):
    """An exact 0 makes the log loss infinite if that class is the right one."""
    model = om.fit_model(om.build_model(family, FEW_TREES.get(family, {}), SPEC), *clear_cut_runs(seed=0))
    new, _, _ = clear_cut_runs(seed=1)
    numbers = [*NUMBERS, "gappy", "slope_p90_deg", "slope_p90_grp_rank"]
    new.loc[0, numbers], new.loc[1, numbers] = 1e6, -1e6            # beyond all it was fitted on
    p = model.predict_proba(new)
    assert (p > 0).all() and p.sum(axis=1) == pytest.approx(np.ones(1200))
    if family in ("B1", "B2", "F1", "F3"):      # these would give 0 without the floor; F5 would where its thresholds cross
        assert p.min() == pytest.approx(mc.PROB_FLOOR / (1 + 4 * mc.PROB_FLOOR), rel=1e-3)


def test_families_repeat_and_survive_saving(ordinal_data):
    X, y, g = ordinal_data
    g = pd.Series(g).map("g{}".format)                          # group ids are text in the dataset
    for fam in FAMILIES:
        model = om.build_model(fam, FEW_TREES.get(fam, {}), SPEC)
        p = om.fit_model(clone(model), X, y, g).predict_proba(X)
        file = io.BytesIO()
        joblib.dump(om.fit_model(clone(model), X, y, g), file)
        file.seek(0)
        loaded = joblib.load(file)
        assert np.array_equal(loaded.predict_proba(X), p), fam
        if fam == "F1":
            assert loaded[-1].summary_frame(g).notna().all(axis=None)       # the evaluation asks for it after loading


def test_build_model_picks_the_list_of_the_family(ordinal_data):
    X, y, g = ordinal_data
    assert not [step for step, _ in om.build_model("B0", {}, SPEC).steps if step != "model"]
    want = {"B1": {"slope_p90_deg"}, "B2": {"slope_p90_grp_rank"},
            "F1": {"a", "b", "cat_w", "cat_x", "cat_y", "cat_z", *(f"gappy_sp_{i}" for i in range(5))},
            "F2": {"a", "b", "noise", "gappy", "cat_w", "cat_x", "cat_y", "cat_z"},
            "F3": {"a", "b", "noise", "gappy", "cat"}}
    want |= {"F4": want["F3"], "F5": want["F3"], "F6": want["F2"]}
    for fam, columns in want.items():
        assert set(om.build_model(fam, {}, SPEC)[:-1].fit_transform(X, y).columns) == columns, fam
    om.build_model("B1", {}, {})                                # the baselines do not need a spec, whatever is in it
    with pytest.raises(KeyError):
        om.build_model("F7", {}, SPEC)


def test_build_model_passes_settings_on():
    forest = om.build_model("F3", {"n_estimators": 7, "max_depth": None}, SPEC)[-1]
    assert forest.n_estimators == 7 and forest.n_jobs == 1 and forest.random_state == mc.SEED
    assert om.build_model("F2", {"C": 0.1, "l1_ratio": 0.5}, SPEC)[-1].get_params()["l1_ratio"] == 0.5
    network = om.build_model("F6", {"hidden_layer_sizes": [8, 4]}, SPEC)[-1]        # JSON turns tuples into lists
    assert isinstance(network, MLPClassifier) and network.early_stopping is False and network.hidden_layer_sizes == [8, 4]
    for fam, booster in (("F4", "estimator"), ("F5", "estimator__base_estimator")):
        found = om.build_model(fam, {"max_depth": 3}, SPEC, n_trees=[1, 2, 3])[-1].get_params()
        assert found["n_trees_fixed"] == [1, 2, 3] and found[f"{booster}__max_depth"] == 3, fam
        assert found[f"{booster}__tree_method"] == "hist" and found[f"{booster}__n_jobs"] == 1, fam
        assert found[f"{booster}__learning_rate"] == mc.FAMILY_PARAMS[fam]["learning_rate"], fam
    assert om.build_model("F5", {}, SPEC)[-1].estimator.monotone_columns == ["a"]
    assert mc.FAMILY_PARAMS["F3"] == {"n_estimators": 500}      # not changed by the settings given above


def test_fit_model_stops_boosting_early_on_whole_groups(ordinal_data):
    X, y, g = ordinal_data
    f4 = om.fit_model(om.build_model("F4", {}, SPEC), X, y, g)[-1]
    f5 = om.fit_model(om.build_model("F5", {}, SPEC), X, y, g)[-1]
    assert 0 < f4.best_iteration_ < 799 and len(f5.best_iteration_) == 3 and all(0 < b < 799 for b in f5.best_iteration_)
    direct = om.fit_model(om.GroupedEarlyStopping(Recorder()), X, y, g)     # also outside a pipeline
    assert not set(g[direct.estimator_.rows_]) & set(g[direct.estimator_.valid_rows_])
    refit = om.fit_model(om.build_model("F5", {}, SPEC, n_trees=[3, 4, 5]), X, y, g)[-1]
    assert [m.get_booster().num_boosted_rounds() for m in refit.estimator_.estimators_] == [3, 4, 5]
    six = np.digitize(X["a"], [-1.5, -0.5, 0, 0.5, 1.5])                    # the six-level target: one count for all thresholds
    assert om.fit_model(om.build_model("F5", {}, SPEC, n_trees=4), X, six, g).predict_proba(X).shape == (1200, 6)


class FilterProbe(DummyClassifier):
    """Notes the warning filters that hold while it is fitted."""

    def fit(self, X, y):
        self.filters_ = list(warnings.filters)
        return super().fit(X, y)


def test_fit_model_does_not_touch_the_warning_filters(ordinal_data):
    """They belong to all threads: a change made around one fit reaches the fits beside it, and can stay for good."""
    X, y, g = ordinal_data
    before = list(warnings.filters)
    assert om.fit_model(FilterProbe(), X, y, g).filters_ == before
    om.fit_model(om.build_model("F6", {"max_iter": 2}, SPEC), X, y, g)
    assert warnings.filters == before


def test_networks_fitted_on_threads_give_no_warning(ordinal_data):
    X, y, g = ordinal_data
    network = om.build_model("F6", {"hidden_layer_sizes": (4,), "max_iter": 3}, SPEC)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        om.fit_model(clone(network), X, y, g)
        before = {f for f in warnings.filters if f[2] is SklearnConvergenceWarning}
        fits = joblib.Parallel(n_jobs=8, prefer="threads")(
            joblib.delayed(om.fit_model)(clone(network), X, y, g) for _ in range(60))
        # Only what is about the network: scikit-learn swaps the filters itself during a fit, which can leave traces.
        assert {f for f in warnings.filters if f[2] is SklearnConvergenceWarning} == before == set()
    assert not [w for w in caught if w.category is SklearnConvergenceWarning]
    assert all(m[-1].n_iter_ == 3 for m in fits)                        # all of them did reach the end


@pytest.mark.parametrize("settings", [{"max_iter": 5}, {"max_iter": 500, "tol": 0.01}])     # reaches the end; stops before
def test_silent_network_learns_what_scikit_learns_own_does(ordinal_data, settings):
    X, y, _ = ordinal_data
    own = MLPClassifier(hidden_layer_sizes=(5,), random_state=mc.SEED, **settings)
    if settings["max_iter"] == 5:
        with pytest.warns(SklearnConvergenceWarning, match="Maximum iterations"):
            own.fit(X[NUMBERS], y)
    else:
        assert own.fit(X[NUMBERS], y).n_iter_ < 500
    silent = om.SilentMLPClassifier(hidden_layer_sizes=(5,), random_state=mc.SEED, **settings).fit(X[NUMBERS], y)
    assert silent.n_iter_ == own.n_iter_ and np.array_equal(silent.predict_proba(X[NUMBERS]), own.predict_proba(X[NUMBERS]))


def test_every_family_fits_the_modeling_dataset(model_frame):
    dev = model_frame[model_frame["split"] == "dev"]
    tree = BASE | {"columns": mc.ALLOWLIST, "categorical": ["grooming_cat"], "monotone": mc.MONOTONE_UP,
                   "share": [c for c in mc.ALLOWLIST if c.endswith("_pct")], "log": ["length_m", "vertical_m"]}
    linear = BASE | {"columns": ["slope_p90_deg", "length_m", "forest_total_pct", "gladed", "grooming_cat"],
                     "categorical": ["grooming_cat"], "share": ["forest_total_pct"], "log": ["length_m"],
                     "spline": ["slope_p90_deg"]}
    spec = {"linear": linear, "linear_full": tree, "tree": tree}
    for fam in FAMILIES:            # y is a float column and the group ids are text, as in the CSV
        m = om.fit_model(om.build_model(fam, FEW_TREES.get(fam, {}), spec), dev, dev["y"], dev["group_id"])
        p = m.predict_proba(model_frame)
        assert p.shape == (len(model_frame), 4) and np.isfinite(p).all(), fam


# ---------------------------------------------------------------- proportional odds

def test_proportional_odds_check_flags_a_violating_predictor():
    rng = np.random.default_rng(3)
    n = 6000
    X = pd.DataFrame({"x": rng.normal(size=n), "v": rng.uniform(-1, 1, n)}, index=range(50, 50 + n))
    level = 1.2 * X["x"].to_numpy() + rng.logistic(size=n)
    effect = np.outer(X["v"], [0, 0, 1.5])                      # v matters only for being harder than class 2 ...
    y = (level[:, None] + effect > [-1.5, 0, 2]).sum(axis=1)    # ... and x equally at every threshold
    groups = np.array([f"g{i}" for i in rng.integers(0, 200, n)])
    table = om.proportional_odds_check(X, y, groups)
    assert table.loc["v", "violates"] and not table.loc["x", "violates"] and list(table.index) == ["x", "v"]
    assert table.loc["x", ["slope_0", "slope_1", "slope_2"]].tolist() == pytest.approx([1.2] * 3, abs=0.15)
    assert table.loc["v", ["slope_0", "slope_1", "slope_2"]].tolist() == pytest.approx([0, 0, 1.5], abs=0.2)
    v = table.loc["v"]
    gaps = [abs(v[f"slope_{a}"] - v[f"slope_{b}"]) / np.sqrt(v[f"se_{a}"] ** 2 + v[f"se_{b}"] ** 2)
            for a, b in ((0, 1), (0, 2), (1, 2))]
    assert v["max_gap_se"] == pytest.approx(max(gaps)) and (table["violates"] == (table["max_gap_se"] > 2)).all()


def test_proportional_odds_check_counts_groups_not_rows():
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x": rng.normal(size=600)})
    y = np.digitize(X["x"] + rng.logistic(size=600), [-1, 0, 1])
    once = om.proportional_odds_check(X, y, np.arange(600))
    tenfold = om.proportional_odds_check(pd.concat([X] * 10), np.tile(y, 10), np.tile(np.arange(600), 10))
    assert tenfold.filter(like="se_").to_numpy() == pytest.approx(once.filter(like="se_").to_numpy(), rel=0.01)


def by_glm(X, y, groups, k):
    """Slopes and clustered standard errors of "harder than class k?" from another fit of the same model."""
    fit = sm.GLM((y > k).astype(float), sm.add_constant(X), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    return fit.params.drop("const").to_numpy(), fit.bse.drop("const").to_numpy()


def test_proportional_odds_check_agrees_with_another_fit():
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"x": rng.normal(size=3000), "v": rng.uniform(-1, 1, 3000), "flag": rng.random(3000) < 0.2}).astype(float)
    resort = rng.normal(0, 0.7, 60)
    groups = rng.integers(0, 60, 3000)
    y = np.digitize(X["x"] - 0.5 * X["flag"] + resort[groups] + rng.logistic(size=3000), [-1.5, 0, 2])
    table = om.proportional_odds_check(X, y, groups)
    assert table["estimable"].tolist() == [True] * 3 and set(table["violates"]) <= {True, False}
    for k in range(3):
        slopes, errors = by_glm(X, y, groups, k)
        assert table[f"slope_{k}"].to_numpy() == pytest.approx(slopes, rel=1e-6)
        assert table[f"se_{k}"].to_numpy() == pytest.approx(errors, rel=1e-6)


def test_proportional_odds_check_copes_with_runs_it_is_certain_about():
    """Runs so steep that "harder than easy?" has probability 1 to the last digit. The slopes are sound all the same.

    Other fits then have no standard errors at that threshold, and the one violation is there.
    """
    rng = np.random.default_rng(3)
    n, far = 6000, 60
    X = pd.DataFrame({"x": rng.normal(size=n), "v": rng.uniform(-1, 1, n)})
    X.loc[:far - 1, "x"] = 30
    level = 1.2 * X["x"].to_numpy() + rng.logistic(size=n)
    y = (level[:, None] + np.outer(X["v"], [1.5, 0, 0]) > [-4, 1, 3]).sum(axis=1)
    groups = rng.integers(0, 200, n)
    with pytest.warns(RuntimeWarning):                      # it divides by zero
        slopes, errors = by_glm(X, y, groups, 0)
    assert np.isnan(errors).all()

    table = om.proportional_odds_check(X, y, groups)
    assert table["estimable"].tolist() == [True, True] and table["slope_0"].to_numpy() == pytest.approx(slopes, rel=1e-6)
    assert table["violates"].to_dict() == {"x": False, "v": True}
    _, errors = by_glm(X[far:], y[far:], groups[far:], 0)               # runs without any doubt say nothing about the slopes
    assert table["se_0"].to_numpy() == pytest.approx(errors, rel=1e-3)


@pytest.mark.parametrize("scaled", [False, True])           # as F1 sees a category, and a number that is above 0 or not
def test_proportional_odds_check_never_passes_what_it_cannot_estimate(scaled):
    """No run with the flag is easy, so its slope at threshold 0 has no end. The other thresholds are sound."""
    for seed in range(8):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame({"x": rng.normal(size=1500), "flag": (rng.random(1500) < 0.1).astype(float)})
        y = np.digitize(X["x"] + rng.logistic(size=1500), [-1.5, 0, 2])
        y = np.where((X["flag"] == 1) & (y == 0), 1, y)
        if scaled:
            X["flag"] = (X["flag"] - X["flag"].mean()) / X["flag"].std()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                 # the library says that the search did not end well
            table = om.proportional_odds_check(X, y, rng.integers(0, 50, 1500))
        assert table["estimable"].tolist() == [False, False] and table["violates"].tolist() == [None, None], seed
        assert table[["slope_0", "se_0", "max_gap_se"]].isna().all(axis=None), seed
        assert table[["slope_1", "se_1", "slope_2", "se_2"]].notna().all(axis=None), seed


def test_proportional_odds_check_does_not_use_a_search_cut_short(ordinal_data, monkeypatch):
    X, y, g = ordinal_data
    monkeypatch.setattr(mc, "LOGIT_MAX_ITER", 1)
    with pytest.warns(ConvergenceWarning):
        table = om.proportional_odds_check(X[NUMBERS], y, g)
    assert not table["estimable"].any() and table["violates"].tolist() == [None] * 3
