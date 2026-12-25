"""Tests for train_models.py: choosing predictors, cross-validation, the rules that choose between models, the test lock,
tuning, and a whole quick run from the command line.

Run with:  python -m pytest difficulty_model/tests
"""

import hashlib
import json
import logging
import math
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils._param_validation import InvalidParameterError
from statsmodels.tools.sm_exceptions import ConvergenceWarning as StatsmodelsConvergenceWarning

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import clean_dataset as cd  # noqa: E402
import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import ordinal_models as om  # noqa: E402
import train_models as tm  # noqa: E402
import variable_analysis as va  # noqa: E402
from conftest import CANDS, SPEC  # noqa: E402
from elevation import file_signature  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")

FEW_TREES = {"n_estimators": 40, "early_stopping_rounds": 5}    # enough where the quality does not matter
CV_RESULTS_COLUMNS = ["family", "setting_id", "params", "stage", "repeat", "fold", "rps", "log_loss", "ar", "accuracy",
                      "rmse_score", "fit_seconds", "best_iteration", "not_converged", "train_ar", "n_train",
                      "n_test"]     # what cv_results.csv must hold
MODELS = ["candidate_1", "candidate_2", "candidate_3", "B0", "B1", "B2"]    # the models of every table with one part per model
MODEL_FILES = ["candidate_1.joblib", "candidate_2.joblib", "candidate_3.joblib", "baseline_B0.joblib", "baseline_B1.joblib",
               "baseline_B2.joblib"]        # what the folder models/ must hold
DEVELOPMENT_KEYS = {
    "leaderboard", "pair_diff", "gates", "block_ablation", "permutation_importance", "transforms", "proportional_odds",
    "coefficient_stability", "selection_stability", "learning_curves", "calibration", "in_resort_cv", "covariate_shift_auc",
    "train_metrics", "converged", "recommended", "splits", "versions", "rules_hash", "script_md5", "inputs",
    "model_md5", "oof_md5"}         # what development.json must hold


@pytest.fixture(scope="module")
def dev(model_frame):
    """The development runs of the made-up dataset. Change only a copy."""
    return model_frame[model_frame["split"] == "dev"]


@pytest.fixture(scope="module")
def spec(dev):
    """Predictor lists for the made-up dataset."""
    entry = va.spec_entry(dev, ["slope_p90_deg", "length_m", "forest_total_pct", "grooming_cat"])
    return {"linear": entry, "linear_full": entry, "tree": entry}


def folds(values, repeat=2):
    """Per-fold rows of one setting or family with these RPS values."""
    return pd.DataFrame({"repeat": repeat, "fold": range(len(values)), "rps": values, "n_train": 800, "n_test": 200})


def pairs(rps, se):
    """Every ordered pair of families, with diff = rps[a] - rps[b] and the same se."""
    return pd.DataFrame([{"a": a, "b": b, "diff": rps[a] - rps[b], "se": se} for a in rps for b in rps if a != b])


# ---------------------------------------------------------------- cross-validation

def test_cv_predict_never_scores_a_group_it_trained_on(dev):
    seen = []

    class Spy(om.PriorClassifier):
        """Notes the groups it is fitted on and checks those it is asked about."""

        def fit(self, X, y, **k):
            seen.append(set(X["group_id"]))
            return super().fit(X, y)

        def predict_proba(self, X):         # the training rows themselves are scored once, for train_ar
            g = set(X["group_id"])
            assert g == seen[-1] or not g & seen[-1]
            return super().predict_proba(X)

    proba, rows = tm.cv_predict(Spy(), dev, dev["y"].to_numpy(), dev["group_id"], dev["cv_fold_r1"].to_numpy())
    assert proba.shape == (len(dev), 4) and len(rows) == 5 and {"rps", "rmse_score", "n_train"} <= set(rows[0])
    assert len(seen) == 5


def test_cv_predict_gives_each_run_the_prediction_of_the_model_that_did_not_see_it(dev):
    shuffled = dev.sample(frac=1, random_state=3)       # the row labels are neither in order nor 0, 1, ..
    fold, model = shuffled["cv_fold_r2"], om.build_model("B1", {}, {})
    proba, rows = tm.cv_predict(model, shuffled, shuffled["y"], shuffled["group_id"], fold)
    assert not hasattr(model[-1], "classes_")           # the model passed in stays unfitted
    assert [r["fold"] for r in rows] == [0, 1, 2, 3, 4]
    for r in rows:
        train, test = shuffled[fold != r["fold"]], shuffled[fold == r["fold"]]
        by_hand = clone(model).fit(train, train["y"])
        expected = by_hand.predict_proba(test)
        assert proba[(fold == r["fold"]).to_numpy()] == pytest.approx(expected)
        metrics = mm.all_metrics(test["y"].to_numpy(), expected)
        for name in ("rps", "log_loss", "ar", "accuracy", "rmse_score"):
            assert r[name] == pytest.approx(metrics[name]), name
        assert r["train_ar"] == pytest.approx(mm.all_metrics(train["y"].to_numpy(), by_hand.predict_proba(train))["ar"])
        assert (r["n_train"], r["n_test"]) == (len(train), len(test)) and r["fit_seconds"] > 0
        assert r["best_iteration"] is None


def test_cv_predict_hands_on_the_groups_for_early_stopping(dev, spec):
    fold = dev["cv_fold_r1"].to_numpy()
    for family, shape in (("F4", ()), ("F5", (3,))):
        model = om.build_model(family, FEW_TREES, spec)
        _, rows = tm.cv_predict(model, dev, dev["y"], dev["group_id"], fold)
        by_hand = om.fit_model(clone(model), dev[fold != 0], dev["y"][fold != 0], dev["group_id"][fold != 0])
        assert rows[0]["best_iteration"] == by_hand[-1].best_iteration_         # counted from 0, as XGBoost does
        assert all(np.shape(r["best_iteration"]) == shape for r in rows)


def test_cv_predict_can_fit_on_some_of_the_runs_only(dev):
    """For the learning curves: every run is still scored."""
    fold, some = dev["cv_fold_r2"], dev["group_id"].isin(dev["group_id"].unique()[::2])
    proba, rows = tm.cv_predict(om.build_model("B1", {}, {}), dev, dev["y"], dev["group_id"], fold, fit_on=some)
    train = dev[(fold != 3) & some]
    expected = om.build_model("B1", {}, {}).fit(train, train["y"]).predict_proba(dev[fold == 3])
    assert proba[(fold == 3).to_numpy()] == pytest.approx(expected) and not np.isnan(proba).any()
    assert (rows[3]["n_train"], rows[3]["n_test"]) == (len(train), (fold == 3).sum())


def test_cv_predict_refuses_runs_without_a_fold(model_frame):
    """Test runs have no fold: they must never slip into the cross-validation."""
    modelled = model_frame[model_frame["status"] == "model"]
    with pytest.raises(ValueError, match="without a fold"):
        tm.cv_predict(om.PriorClassifier(), modelled, modelled["y"], modelled["group_id"], modelled["cv_fold_r1"])


def test_cv_predict_keeps_a_column_for_a_class_missing_from_the_training_runs():
    y = np.array([0, 1, 3, 3, 0, 1, 2, 3])              # class 2 only in fold 1
    proba, rows = tm.cv_predict(om.PriorClassifier(), pd.DataFrame({"a": range(8)}), y, np.arange(8), np.repeat([0, 1], 4))
    assert proba[4:] == pytest.approx(np.array([[0.25, 0.25, 0, 0.5]] * 4))
    assert proba[:4] == pytest.approx(np.array([[0.25] * 4] * 4)) and all(math.isfinite(r["rps"]) for r in rows)


def test_cv_predict_marks_a_fold_whose_fit_failed(caplog):
    """So that the RPS of the family is NaN and it is left out, and no failed fit counts as an easy run."""
    class Fragile(DummyClassifier):
        def fit(self, X, y):
            if 0 not in set(X["a"]):
                raise ValueError("no luck")
            self.converged_ = 4 in set(X["a"])
            return super().fit(X, y)

    y = np.tile([0, 1, 2, 3], 3)
    X = pd.DataFrame({"a": range(12)})
    with caplog.at_level(logging.WARNING):
        proba, rows = tm.cv_predict(Fragile(strategy="prior"), X, y, np.arange(12), np.repeat([0, 1, 2], 4))
    assert np.isnan(proba[:8]).all() and proba[8:] == pytest.approx(0.25)       # fold 0 raised, fold 1 did not converge
    assert [math.isnan(r["rps"]) for r in rows] == [math.isnan(r["train_ar"]) for r in rows] == [True, True, False]
    assert all((r["n_train"], r["n_test"]) == (8, 4) for r in rows)
    assert [r["failure"] for r in rows] == ["no luck", "it did not converge", ""]
    assert math.isnan(rows[0]["not_converged"]) and [r["not_converged"] for r in rows[1:]] == [1, 0]
    assert "no luck" in caplog.text and "converge" in caplog.text and "Fragile" in caplog.text


def test_cv_predict_does_not_hide_mistakes_in_the_code(dev):
    class Broken(DummyClassifier):
        def fit(self, X, y):
            raise TypeError("wrong call")

    with pytest.raises(TypeError, match="wrong call"):
        tm.cv_predict(Broken(), dev, dev["y"], dev["group_id"], dev["cv_fold_r1"])


@pytest.mark.parametrize("family, params", [("F2", {"C": "typo"}), ("F3", {"max_depth": 3.0})])
def test_cv_predict_does_not_hide_a_setting_that_makes_no_sense(dev, spec, family, params):
    """scikit-learn's error for it is a ValueError too, like the one for data that allow no fit."""
    with pytest.raises(InvalidParameterError, match=next(iter(params))):
        tm.score_config(family, params, spec, dev, [1], jobs=1)


@pytest.mark.parametrize("family", ["F1", "F2", "F3", "F4"])
def test_cv_predict_does_not_hide_a_misspelled_predictor(dev, spec, family):
    typo = {name: entry | {"columns": [*entry["columns"], "slope_p09_deg"]} for name, entry in spec.items()}
    with pytest.raises(KeyError, match="slope_p09_deg") as raised:
        tm.score_config(family, {}, typo, dev, [1], jobs=1)
    assert "length_m" not in str(raised.value)          # only what is missing is named


def test_cv_predict_notices_an_error_without_a_message(dev):
    class Mute(DummyClassifier):
        def fit(self, X, y):
            raise ValueError

    _, rows = tm.cv_predict(Mute(), dev, dev["y"], dev["group_id"], dev["cv_fold_r1"])
    assert {r["failure"] for r in rows} == {"ValueError"} and all(math.isnan(r["rps"]) for r in rows)


def test_score_config_logs_which_fit_failed(dev, spec, monkeypatch, caplog):
    fit_model = om.fit_model

    def fragile(model, X, y, groups):
        if 3 not in set(X["cv_fold_r2"]):
            raise ValueError("no luck")
        return fit_model(model, X, y, groups)

    monkeypatch.setattr(om, "fit_model", fragile)
    with caplog.at_level(logging.WARNING):
        rows = tm.score_config("B1", {}, spec, dev, [1, 2], jobs=2)
    failed = rows["rps"].isna()
    assert rows.loc[failed, ["repeat", "fold"]].to_numpy().tolist() == [[2, 3]]
    assert rows.loc[failed, "failure"].tolist() == ["no luck"] and rows.loc[~failed, "failure"].eq("").all()
    assert rows.loc[failed, "not_converged"].isna().all() and rows.loc[~failed, "not_converged"].eq(0).all()
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert all(text in message for text in ("family B1", rows["setting_id"].iloc[0], "repeat 2", "fold 3", "no luck"))


def test_a_fit_that_did_not_settle_is_scored_and_marked(dev, spec):
    """F2 took all the steps it may take. For F6 the number of rounds is a setting, so that is no failure."""
    slow = {"C": 100, "l1_ratio": 0}
    with pytest.warns(ConvergenceWarning, match="max_iter was reached"):
        cut_short = tm.score_config("F2", slow | {"max_iter": 3}, spec, dev, [1], jobs=1)
    others = [tm.score_config(family, params, spec, dev, [1], jobs=1)
              for family, params in (("F2", slow), ("F6", {"hidden_layer_sizes": [4], "max_iter": 2}), ("B0", {}))]
    rows = pd.concat([cut_short, *others])
    assert rows["not_converged"].tolist() == [1] * 5 + [0] * 15 and rows["rps"].notna().all() and rows["failure"].eq("").all()


def test_an_ordered_logit_that_did_not_settle_is_marked_and_has_no_score(dev, spec, monkeypatch):
    monkeypatch.setattr(mc, "LOGIT_MAX_ITER", 1)
    with pytest.warns(StatsmodelsConvergenceWarning):
        rows = tm.score_config("F1", {}, spec, dev, [1], jobs=1)
    assert rows["not_converged"].eq(1).all() and rows["rps"].isna().all() and rows["failure"].eq("it did not converge").all()


def test_score_config_gives_rows_in_the_layout_of_cv_results(dev, spec):
    params = {"max_depth": np.int64(2), **FEW_TREES}    # a random draw gives numpy numbers
    rows = tm.score_config("F4", params, spec, dev, [2, 3], jobs=2, stage="final")
    assert list(rows.columns) == [*CV_RESULTS_COLUMNS, "failure"]       # develop leaves failure out of the file
    assert rows[["repeat", "fold"]].to_numpy().tolist() == [[r, k] for r in (2, 3) for k in range(5)]
    assert set(rows["family"]) == {"F4"} and set(rows["stage"]) == {"final"} and rows["setting_id"].nunique() == 1
    assert json.loads(rows["params"].iloc[0]) == {"max_depth": 2, **FEW_TREES}
    assert (rows["n_train"] + rows["n_test"] == len(dev)).all()
    _, direct = tm.cv_predict(om.build_model("F4", params, spec), dev, dev["y"], dev["group_id"], dev["cv_fold_r3"])
    assert rows.loc[rows["repeat"] == 3, "rps"].tolist() == [r["rps"] for r in direct]


def test_setting_ids_tell_settings_apart_and_stay_the_same(dev, spec):
    def setting_id(family, params, **k):
        ids = tm.score_config(family, params, spec, dev, [1], jobs=1, **k)["setting_id"].unique()
        assert len(ids) == 1
        return ids[0]

    first = setting_id("F2", {"C": 0.1, "l1_ratio": 0})
    assert first == setting_id("F2", {"l1_ratio": 0, "C": np.float64(0.1)}, stage="final")      # found again in stage 7
    assert len({first, setting_id("F2", {"C": 1, "l1_ratio": 0}), setting_id("B1", {}), setting_id("B0", {})}) == 4


def test_score_config_works_without_fold_0(dev, spec):
    """Quick mode leaves fold 0 of repeat 1 out."""
    rows = tm.score_config("B1", {}, spec, dev[dev["cv_fold_r1"] != 0], [1], jobs=1)
    assert rows["fold"].tolist() == [1, 2, 3, 4] and set(rows["stage"]) == {"tune"} and rows["rps"].notna().all()


# ---------------------------------------------------------------- comparing settings and families

def test_paired_difference_ignores_fold_difficulty():
    hard_and_easy = np.array([0.08, 0.12, 0.09, 0.11, 0.10])    # folds differ a lot; the models differ by a constant
    diff, se = tm.paired_difference(folds(hard_and_easy + 0.003), folds(hard_and_easy))
    assert diff == pytest.approx(0.003) and se == pytest.approx(0, abs=1e-12)


def test_paired_difference_matches_the_folds_of_the_repeats():
    a = pd.concat([folds([0.1, 0.2], repeat=1), folds([0.3, 0.5], repeat=2)])
    b = pd.concat([folds([0.31, 0.47], repeat=2).assign(n_train=700, n_test=300), folds([9, 9], repeat=3)])
    diff, se = tm.paired_difference(a, b.sample(frac=1, random_state=0))    # only repeat 2 is in both: -0.01 and 0.03
    assert diff == pytest.approx(0.01) and se == pytest.approx(math.sqrt((1 / 2 + 250 / 750) * 0.0008))
    assert tm.paired_difference(b, a) == pytest.approx((-diff, se))
    with pytest.raises(ValueError, match="no fold in common"):
        tm.paired_difference(folds([0.1], repeat=1), folds([0.1], repeat=2))
    with pytest.raises(ValueError):
        tm.paired_difference(pd.concat([a, a]), b)              # two rows for one fold: which one is meant?


def test_paired_difference_is_missing_when_a_fold_failed():
    assert np.isnan(tm.paired_difference(folds([0.1, np.nan, 0.1]), folds([0.1, 0.1, 0.1]))).all()


BASE_RPS = np.array([0.10, 0.11, 0.09, 0.10, 0.10])     # RPS of a model in each of five folds; the mean is 0.1
JITTER = np.array([0.001, -0.001, 0.001, -0.001, 0.0])  # added to BASE_RPS: the same mean, but a difference with an SE above 0


def test_one_se_pick_prefers_the_simpler_setting():
    settings = pd.DataFrame({"setting_id": ["a", "b", "c"], "max_depth": [6, 2, 1], "min_child_weight": [1, 1, 1]})
    rows = pd.concat([folds(BASE_RPS).assign(setting_id="a"), folds(BASE_RPS + 0.0002 + JITTER).assign(setting_id="b"),
                      folds(BASE_RPS + 0.02).assign(setting_id="c")])
    assert tm.one_se_pick(settings, rows, {"max_depth": 1, "min_child_weight": -1}) == "b"  # b is within one SE of a; c is not
    leaf = pd.DataFrame({"setting_id": ["a", "b"], "min_samples_leaf": [1, 20]})
    rows2 = pd.concat([folds(BASE_RPS).assign(setting_id="a"), folds(BASE_RPS + 0.0002 + JITTER).assign(setting_id="b")])
    assert tm.one_se_pick(leaf, rows2, {"min_samples_leaf": -1}) == "b"                     # larger leaf is simpler
    forest = pd.DataFrame({"setting_id": ["a", "b"], "max_depth": [None, 12], "max_features": ["sqrt", "sqrt"]})
    # None is unlimited depth, the most complex.
    assert tm.one_se_pick(forest, rows2, {"max_depth": 1, "max_features": 1}) == "b"


@pytest.mark.parametrize("values, simplest", [
    (["sqrt", 0.3, 0.5], 0), ([0.5, 0.3, "sqrt"], 2), ([(64, 32), (64,), (32,)], 2), ([[64, 32], [97], [100]], 0),
    ([20, None, 12], 2), ([1e-3, 1e2, 1], 0)])
def test_one_se_pick_orders_values_that_are_not_numbers(values, simplest):
    settings = pd.DataFrame({"setting_id": ["a", "b", "c"], "same": 1, "value": pd.Series(values, dtype=object)})
    rows = pd.concat([folds(BASE_RPS + shift).assign(setting_id=s) for s, shift in zip("abc", (0, JITTER, -JITTER))])
    assert tm.one_se_pick(settings, rows, {"same": -1, "value": 1}) == "abc"[simplest]


def test_one_se_pick_takes_the_better_of_equally_simple_settings():
    settings = pd.DataFrame({"setting_id": ["a", "b"], "max_depth": [3, 3], "subsample": [0.6, 1]})
    rows = pd.concat([folds(BASE_RPS + 0.0002 + JITTER).assign(setting_id="a"), folds(BASE_RPS).assign(setting_id="b")])
    assert tm.one_se_pick(settings, rows, {"max_depth": 1}) == "b" and tm.one_se_pick(settings, rows, {}) == "b"
    single = rows[rows["fold"] == 0].assign(rps=[0.1, 0.2])         # no SE with one fold: the best one is all there is
    assert tm.one_se_pick(settings.assign(max_depth=[9, 3]), single, {"max_depth": 1}) == "a"


@pytest.mark.parametrize("distance, pick", [(0.9, "simple"), (1.1, "best")])
def test_one_se_pick_stops_at_one_se(distance, pick):
    settings = pd.DataFrame({"setting_id": ["best", "simple"], "max_depth": [6, 2]})
    se = mm.nadeau_bengio_se(JITTER, 800, 200)
    rows = pd.concat([folds(BASE_RPS).assign(setting_id="best"),
                      folds(BASE_RPS + distance * se + JITTER).assign(setting_id="simple")])
    assert tm.one_se_pick(settings, rows, {"max_depth": 1}) == pick


def test_one_se_pick_never_takes_a_setting_that_failed_in_a_fold():
    settings = pd.DataFrame({"setting_id": ["a", "b"], "max_depth": [1, 5]})
    failed = np.where(np.arange(5) == 2, np.nan, 0.01)
    rows = pd.concat([folds(failed).assign(setting_id="a"), folds(BASE_RPS).assign(setting_id="b")])
    assert tm.one_se_pick(settings, rows, {"max_depth": 1}) == "b"
    with pytest.raises(ValueError, match="failed"):
        tm.one_se_pick(settings[:1], rows, {"max_depth": 1})


def test_one_se_pick_refuses_settings_scored_on_different_folds():
    """Such as tuning rows (repeat 1) beside final rows (repeats 2 and 3): some folds are easier than others."""
    settings = pd.DataFrame({"setting_id": ["a", "b"], "max_depth": [1, 5]})
    a, b = folds(BASE_RPS).assign(setting_id="a"), folds(BASE_RPS + JITTER).assign(setting_id="b")
    for other in (b.assign(repeat=1), b[:4], pd.concat([b, b.assign(repeat=3)]), b[:0]):
        for rows in (pd.concat([a, other]), pd.concat([other, a])):
            with pytest.raises(ValueError, match="same folds"):
                tm.one_se_pick(settings, rows, {"max_depth": 1})
    with pytest.raises(ValueError, match="every setting failed"):
        tm.one_se_pick(settings[:0], a, {"max_depth": 1})       # nothing to choose from
    for rows in (b, b[:0]):
        with pytest.raises(ValueError, match="setting a was not scored"):       # a, not b, is what is wrong
            tm.one_se_pick(settings, rows, {"max_depth": 1})
    unused = b.assign(setting_id="c", repeat=1)         # not one of the settings to choose from
    assert tm.one_se_pick(settings, pd.concat([a, b[::-1], unused]), {"max_depth": 1}) == "a"


# ---------------------------------------------------------------- the three candidates

RPS = {"F1": .130, "F2": .129, "F3": .120, "F4": .110, "F5": .1105, "F6": .125}     # RPS of each family on a leaderboard


def board(rps, **changes):
    """A leaderboard with these RPS values."""
    return pd.DataFrame({"family": list(rps), "rps": list(rps.values()), "valid": True, "n_predictors": 12}).assign(**changes)


def test_choose_candidates_follows_the_rule():
    lb = board(RPS)
    c = tm.choose_candidates(lb, pairs(RPS, 0.002), po_violated=False)
    assert [x["family"] for x in c] == ["F1", "F4", "F5"] and all(x["reason"] for x in c)
    assert [x["slot"] for x in c] == [1, 2, 3] and all(set(x) == {"slot", "family", "reason"} for x in c)
    # F2 is better by more than one SE.
    assert tm.choose_candidates(lb, pairs(RPS, 0.0004), po_violated=True)[0]["family"] == "F2"
    assert tm.choose_candidates(lb, pairs(RPS, 0.002), po_violated=True)[0]["family"] == "F1"       # within one SE: keep F1
    assert tm.choose_candidates(lb, pairs(RPS, 0.0004), po_violated=False)[0]["family"] == "F1"     # the assumption holds
    no_f1 = lb.assign(valid=lb["family"] != "F1")
    assert tm.choose_candidates(no_f1, pairs(RPS, 0.002), po_violated=False)[0]["family"] == "F2"
    with pytest.raises(SystemExit, match="three"):
        tm.choose_candidates(lb.assign(valid=lb["family"].isin(["F1", "F4"])), pairs(RPS, 0.002), False)


def test_choose_candidates_tells_a_violation_from_a_check_that_was_not_possible():
    """Both open the way for F2, but a threshold without a best fit says nothing against the assumption."""
    reasons = {}
    for se, family in ((0.0004, "F2"), (0.002, "F1")):
        for unknown in (False, True):
            first = tm.choose_candidates(board(RPS), pairs(RPS, se), po_violated=True, po_unknown=unknown)[0]
            assert first["family"] == family
            reasons[family, unknown] = first["reason"]
    assert len(set(reasons.values())) == 4
    assert all(("could not be checked" in reason) == unknown for (_, unknown), reason in reasons.items())
    assert all(("did not pass" in reason) != unknown for (_, unknown), reason in reasons.items())


@pytest.mark.parametrize("changes, se, challenger", [
    ({"F3": .1104}, 0.0002, "F5"),              # F3 is lowest, F5 within one SE of it: F5 goes first
    ({"F3": .1104}, 0.00005, "F3"),             # F5 further away
    ({"F5": .140, "F6": .119}, 0.002, "F3"),    # F6 is lowest, F3 within one SE and simpler
    ({"F5": .140, "F6": .119}, 0.0005, "F6"),
    ({"F4": .140, "F5": .110}, 0.0002, "F3"),   # F5 is the best performer already
    ({"F2": .111, "F5": .140}, 0.0002, "F2"),   # the other transparent model may be the challenger
])
def test_choose_candidates_picks_the_challenger(changes, se, challenger):
    rps = RPS | changes
    c = tm.choose_candidates(board(rps), pairs(rps, se), po_violated=False)
    assert c[2]["family"] == challenger and len({x["family"] for x in c}) == 3


def test_choose_candidates_keeps_the_second_slot_for_f3_to_f6():
    rps = RPS | {"F2": .100}                    # the best of all, but it is the challenger
    assert [x["family"] for x in tm.choose_candidates(board(rps), pairs(rps, 0.0002), po_violated=False)] == ["F1", "F4", "F2"]


def test_choose_candidates_counts_only_families_with_a_score():
    lb = board(RPS | {"B0": .2, "B1": .1})
    three = lb.assign(valid=lb["family"].isin(["F1", "F2", "F6", "B0", "B1"]))      # baselines are no candidates
    assert [x["family"] for x in tm.choose_candidates(three, pairs(RPS, 0.002), False)] == ["F1", "F6", "F2"]
    with pytest.raises(SystemExit, match="three"):
        tm.choose_candidates(three.assign(rps=three["rps"].mask(three["family"] == "F6")), pairs(RPS, 0.002), False)
    with pytest.raises(SystemExit, match="F1 nor F2"):
        tm.choose_candidates(lb.assign(valid=~lb["family"].isin(["F1", "F2"])), pairs(RPS, 0.002), False)


def test_pick_recommended_moves_to_a_simpler_candidate_within_one_se():
    rps = {"F1": .1108, "F4": .110, "F5": .1105}
    lb = pd.DataFrame({"family": list(rps), "rps": list(rps.values()), "valid": True})
    cands = [{"slot": 1, "family": "F1"}, {"slot": 2, "family": "F4"}, {"slot": 3, "family": "F5"}]
    assert tm.pick_recommended(cands, lb, pairs(rps, 0.002)) == 1       # F1 is within one SE of the best and is the simplest
    assert tm.pick_recommended(cands, lb, pairs(rps, 0.0006)) == 3      # F5 is, and is simpler than F4
    assert tm.pick_recommended(cands, lb, pairs(rps, 0.0001)) == 2      # nothing is within one SE of F4
    better = pd.concat([lb, pd.DataFrame({"family": ["F3"], "rps": [.1], "valid": True})])
    assert tm.pick_recommended(cands, better, pairs(rps | {"F3": .1}, 0.0001)) == 2     # F3 is no candidate


# ---------------------------------------------------------------- choosing the predictors (stages 1 to 5)

SELECTION_COLUMNS = ["list", "variable", "stage", "decision", "reason", "cluster", "vif"]  # columns of selection_log.csv
OPTIONAL = [c for block in mc.OPTIONAL_BLOCKS for c in mc.BLOCKS[block]]    # predictors that have to earn their place


@pytest.fixture(scope="module")
def chosen(dev):
    """Stages 1 to 5 in quick mode on the made-up dataset: a (spec, tables) tuple. Change only a copy."""
    return tm.build_feature_spec(dev, jobs=4, quick=True)


def signals(n=1500, seed=0, groups=60, **effects):
    """Development runs with these predictors, all plain random numbers, and a rating made from them.

    Args:
        n, seed, groups: Number of runs, seed, number of groups.
        **effects: For each predictor its effect on the difficulty: a number, or a function of it.
    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(effects))), columns=list(effects))
    hard = sum(effect(X[c]) if callable(effect) else effect * X[c] for c, effect in effects.items()) + rng.logistic(size=n)
    group = np.arange(n) % groups
    return X.assign(y=pd.qcut(hard, 4, labels=False), group_id=[f"g{g}" for g in group], split="dev", cv_fold_r1=group % 5)


def lists(data, columns):
    """Predictor lists that all hold these columns."""
    return dict.fromkeys(("linear", "linear_full", "tree"), va.spec_entry(data, list(columns)))


def pretend_scores(monkeypatch, rps):
    """Replace the cross-validation by made-up RPS values: rps(columns) for the list a model would get."""
    def score(family, params, spec, data, repeats, jobs, stage="tune"):
        return folds(rps(spec[mc.FAMILY_LISTS[family]]["columns"]), repeat=repeats[0])
    monkeypatch.setattr(tm, "score_config", score)


def test_model_matrix_holds_only_allowlisted_columns(chosen):
    spec, tables = chosen
    used = {c for entry in spec.values() for c in entry["columns"]}
    assert used <= set(mc.ALLOWLIST) and not used & mc.NEVER_COLUMNS
    assert set(spec) == {"linear", "linear_full", "tree"} and len(spec["linear"]["columns"]) <= 15
    assert set(spec["linear"]["columns"]) <= set(spec["linear_full"]["columns"]) | set(OPTIONAL)
    assert {"block_ablation", "permutation_importance", "transforms", "coefficient_stability",
            "selection_stability"} <= set(tables)
    assert {"variable_analysis", "binning", "binning_base", "correlation", "selection_log"} <= set(tables)
    for entry in spec.values():
        assert set(entry["columns"]) & set(mc.MONOTONE_UP)          # steepness, which the made-up rating depends on
        assert set(entry) == set(SPEC["tree"]) and all(set(entry[key]) <= set(entry["columns"]) for key in entry)


def test_train_never_reads_test_rows(chosen, model_frame, tmp_path):
    poisoned = model_frame.copy()
    held_out = poisoned["split"].isin(["test", "test_in"])
    poisoned.loc[held_out, mc.ALLOWLIST] = np.nan
    poisoned.loc[held_out, "y"] = 0
    (tmp_path / "model").mkdir()
    poisoned.to_csv(tmp_path / "model" / "difficulty_model_data.csv", index=False)
    dev, score_only = tm.load_training_rows(tmp_path)
    assert set(dev["split"]) == {"dev"} and set(score_only["status"]) == {"score_only"}
    assert set(dev["osm_key"]) == set(model_frame.loc[model_frame["split"] == "dev", "osm_key"])
    assert len(score_only) == (model_frame["status"] == "score_only").sum() and score_only["y"].isna().all()
    assert tm.build_feature_spec(dev, jobs=4, quick=True)[0] == chosen[0]


def test_load_training_rows_needs_the_cleaned_dataset(tmp_path):
    with pytest.raises(SystemExit, match="clean_dataset.py first"):
        tm.load_training_rows(tmp_path)


# ---------------- stage 2: blocks

def test_ablation_reports_what_the_band_columns_add(dev):
    cols = [c for c in mc.ALLOWLIST if c not in OPTIONAL]
    spec, _ = va.selection_funnel(dev, dev["y"], cols, allowed=set(cols), expected_sign=mc.EXPECTED_SIGN)
    t = tm.block_ablation(spec, dev, mc.BLOCKS, jobs=4, params=FEW_TREES)
    assert {"A", "B", "F", "G", "J", "X1", "X2", "B_alone"} <= set(t["block"]) and {"diff", "se", "joins"} <= set(t.columns)
    assert not t.loc[t["block"].isin(["X1", "X2"]), "joins"].any() and t["block"].is_unique
    assert t["se"].gt(0).all() and t["diff"].tolist() == pytest.approx((t["rps"] - t["rps_before"]).tolist())
    alone = t.set_index("block").loc["B_alone"]
    bands = va.spec_entry(dev, mc.BLOCKS["A"] + mc.BLOCKS["B"])
    by_hand = [tm.score_config("F4", FEW_TREES, {"tree": entry}, dev, [1], 1)
               for entry in (bands, va.spec_entry(dev, mc.BLOCKS["A"]))]
    assert (alone["diff"], alone["se"]) == pytest.approx(tm.paired_difference(*by_hand))


def test_ablation_removes_used_blocks_and_adds_the_others(dev, monkeypatch):
    """One predictor each: the RPS of a list is 0.2 less 0.01 for every one that says something."""
    useful = {"slope_p90_deg", "gladed", "lat"}
    pretend_scores(monkeypatch, lambda columns: 0.2 - 0.01 * len(useful & set(columns)) + JITTER * ("length_m" in columns))
    spec = lists(dev, ["slope_p90_deg", "length_m", "forest_total_pct"])
    t = tm.block_ablation(spec, dev, mc.BLOCKS, jobs=2).set_index("block")
    assert t["change"].to_dict() == {b: "added" if b in ("F", "G", "J", "X1", "X2", "B_alone") else "removed" for b in t.index}
    assert t.loc["A", "diff"] == pytest.approx(0.01) and t.loc["F", "diff"] == t.loc["X1", "diff"] == pytest.approx(-0.01)
    assert t.loc["D", "se"] == pytest.approx(mm.nadeau_bengio_se(JITTER, 800, 200)) and t.loc["E", "diff"] == 0
    assert t.loc[["A", "D", "H", "F"], "n_columns"].tolist() == [1, 1, 0, 5]
    assert t.index[t["joins"]].tolist() == ["F"]                    # geography helps as much, but may never join


@pytest.mark.parametrize("block, predictor", [("G", "ele_top_rel"), ("J", "is_area")])
@pytest.mark.parametrize("gain, joins", [(0.9, False), (1.1, True), (-5, False)])
def test_a_block_joins_when_it_helps_by_more_than_one_se(dev, monkeypatch, block, predictor, gain, joins):
    se = mm.nadeau_bengio_se(JITTER, 800, 200)
    pretend_scores(monkeypatch, lambda columns: BASE_RPS - (gain * se + JITTER) * (predictor in columns))
    t = tm.block_ablation(lists(dev, ["slope_p90_deg"]), dev, mc.BLOCKS, jobs=1).set_index("block")
    assert t.loc[block, "joins"] == joins and not t["joins"].drop(block).any()


@pytest.mark.parametrize("family", ["B0", "B1", "B2", "F1", "F2", "F3", "F4", "F5", "F6"])
def test_every_family_rates_run_areas_without_a_way_down(dev, family):
    """An area whose way down gets stuck lacks the predictors of the path (PATH_PREDICTORS). Every family is fitted on such runs
    and gives those it has not seen a rating."""
    stuck = dev[list(mc.PATH_PREDICTORS)].isna().all(axis=1)
    assert (dev.loc[stuck, "is_area"] == 1).all()
    assert dev.loc[stuck, "cv_fold_r1"].nunique() > 1           # so some are among the runs of every fit
    entry = va.spec_entry(dev, ["slope_p90_deg", "is_area", *mc.PATH_PREDICTORS])
    # The three steepest stretches say nearly the same, so the selection would never give them all to a linear model.
    short = va.spec_entry(dev, ["slope_p90_deg", "is_area", "sinuosity", "ascent_share", "len_over_30_m"])
    model = om.build_model(family, FEW_TREES if family in ("F4", "F5") else {},
                           {"linear": short, "linear_full": short, "tree": entry})
    proba, rows = tm.cv_predict(model, dev, dev["y"], dev["group_id"], dev["cv_fold_r1"])
    assert all(row["rps"] > 0 for row in rows)                  # missing for a fit that failed
    assert np.isfinite(proba[stuck]).all() and proba[stuck].sum(axis=1) == pytest.approx(1)


def test_joining_blocks_go_through_the_linear_rules_again(dev):
    spec, funnel = va.selection_funnel(dev, dev["y"], ["slope_p90_deg", "length_m"], {"slope_p90_deg", "length_m"},
                                       mc.EXPECTED_SIGN)
    ablation = pd.DataFrame({"block": ["A", "F", "G", "J", "X1"], "diff": [.1, .001, -.002, .001, -.1], "se": .0005,
                             "joins": [False, False, True, False, False]})
    both, log = tm.join_blocks(spec, dev, ablation, funnel)
    assert both["tree"]["columns"] == spec["tree"]["columns"] + mc.BLOCKS["G"]
    linear = both["linear_full"]["columns"]
    assert len({"slope_p90_grp_rank", "slope_p90_grp_z"} & set(linear)) <= 1        # they correlate at 0.99
    assert set(linear) <= {"slope_p90_deg", "length_m", *mc.BLOCKS["G"]}
    assert both["tree"]["monotone"] == [c for c in both["tree"]["columns"] if c in mc.MONOTONE_UP]
    assert list(log) == SELECTION_COLUMNS and not log.duplicated(["list", "variable", "stage"]).any()
    joined = log[log["list"] == "both"].set_index("variable")
    assert joined["decision"].to_dict() == dict.fromkeys(OPTIONAL, "dropped") | dict.fromkeys(mc.BLOCKS["G"], "kept")
    assert joined.loc["gladed", "reason"].startswith("block join: ") and "0.0020" in joined.loc["ctx_missing", "reason"]
    again = log[log["list"] == "linear"]
    assert set(again.loc[again["decision"] == "kept", "variable"]) == set(linear) and again["stage"].nunique() == 1
    assert again["stage"].iloc[0] != "redundancy" and again.loc[again["decision"] == "dropped", "reason"].ne("").all()


def test_no_block_joins_without_a_reason(dev):
    spec = {"linear_full": va.spec_entry(dev, ["slope_p90_deg"]), "tree": va.spec_entry(dev, ["slope_p90_deg"])}
    ablation = pd.DataFrame({"block": ["F", "G", "J"], "diff": [np.nan, .001, .001], "se": [np.nan, .1, .1], "joins": False})
    same, log = tm.join_blocks(spec, dev, ablation, pd.DataFrame())
    assert same == spec and set(log["variable"]) == set(OPTIONAL) and (log["decision"] == "dropped").all()


def test_clusters_found_later_keep_the_earlier_numbers():
    earlier = pd.Series({"a": 2, "b": 5, "c": 3, "gone": 5}, dtype="Int64")
    later = pd.Series({"a": 1, "new": 1, "b": 2, "c": 2, "other": 3, "last": 4, "text": pd.NA}, dtype="Int64")
    numbers = tm.keep_numbers(later, earlier)
    assert numbers.dropna().to_dict() == {"a": 2, "new": 2, "b": 3, "c": 3, "other": 6, "last": 7} and numbers.isna()["text"]


# ---------------- stage 3: the tree list

def test_pruning_drops_what_is_no_better_than_random_numbers():
    data = signals(length_m=2, slope_p90_deg=1.5, sinuosity=0, n_parts=0, lift_near_pct=0)
    before = data.copy()
    five = ["sinuosity", "length_m", "n_parts", "slope_p90_deg", "lift_near_pct"]
    kept, table = tm.prune_tree_list(lists(data, five), data, jobs=2,
                                     params=FEW_TREES)
    pd.testing.assert_frame_equal(data, before)
    assert {"length_m", "slope_p90_deg"} <= set(kept) and len(kept) < 5
    probes = table[table["is_probe"]]
    assert set(probes["variable"]) == set(mc.PROBE_COLUMNS) and len(probes) == 3
    assert not set(probes["variable"]) & set(mc.ALLOWLIST) and not set(probes["variable"]) & set(kept)
    own = table[~table["is_probe"]].set_index("variable")
    assert own["importance"].idxmax() == "length_m" and own["importance"].max() > 0.01     # a rise of the RPS
    limit = probes["importance"].max()
    assert (own["importance"] <= limit).equals(own["below_probe"]) and set(own.index[own["kept"]]) == set(kept)
    assert table["importance"].is_monotonic_decreasing and (own["kept"] == ~own["below_probe"]).all()


def test_pruning_keeps_the_full_list_when_the_short_one_is_worse(monkeypatch):
    data = signals(length_m=2, sinuosity=0, n_parts=0)
    spec, se = lists(data, ["length_m", "sinuosity", "n_parts"]), mm.nadeau_bengio_se(JITTER, 800, 200)
    for loss, full in ((1.1, True), (0.9, False)):
        pretend_scores(monkeypatch, lambda columns: BASE_RPS + (loss * se + JITTER) * (len(columns) < 3))
        kept, table = tm.prune_tree_list(spec, data, jobs=1, params=FEW_TREES)
        assert table["below_probe"].any() and (kept == ["length_m", "sinuosity", "n_parts"]) == full
        assert table.set_index("variable")["kept"][kept].all()


def test_pruning_never_empties_the_list():
    data = signals(length_m=0).assign(y=np.arange(1500) % 4)
    assert tm.prune_tree_list(lists(data, ["length_m"]), data, jobs=1, params=FEW_TREES)[0] == ["length_m"]


def test_folds_of_repeat_1_hold_out_whole_groups(dev, model_frame):
    seen = 0
    for fold, train, valid in tm.training_folds(dev):
        assert (train ^ valid).all() and (dev["cv_fold_r1"][valid] == fold).all()
        assert not set(dev["group_id"][train]) & set(dev["group_id"][valid])
        seen += valid.sum()
    assert seen == len(dev)
    with pytest.raises(ValueError, match="without a fold"):
        list(tm.training_folds(model_frame))


# ---------------- stage 4: the linear list

def test_refine_linear_drops_weak_predictors_and_wrong_signs():
    """slope_p90_deg must make a run harder, but here it makes it easier (a little)."""
    data = signals(length_m=1, vertical_m=-0.6, sinuosity=0, n_parts=0, slope_p90_deg=-0.2)
    spec = lists(data, ["sinuosity", "length_m", "slope_p90_deg", "vertical_m", "n_parts"])
    entry, steps = tm.refine_linear(spec, data, splines=False)
    assert entry["columns"] == ["length_m", "vertical_m"] and entry["monotone"] == [] and entry["spline"] == []
    assert spec["linear_full"]["columns"] == ["sinuosity", "length_m", "slope_p90_deg", "vertical_m", "n_parts"]
    first = steps.iloc[0]
    assert first["variable"] == "slope_p90_deg" and "sign" in first["reason"] and first["decision"] == "dropped"
    assert set(steps["variable"][1:]) == {"sinuosity", "n_parts"} and steps["reason"][1:].str.startswith("p ").all()
    assert steps["n_predictors"].tolist() == [4, 3, 2]
    scored = tm.score_config("F1", {}, {"linear": entry}, data, [1], 1)["rps"].mean()
    assert steps["rps"].iloc[-1] == pytest.approx(scored)


def test_refine_linear_keeps_a_wrong_sign_the_model_cannot_do_without():
    data = signals(length_m=1, slope_p90_deg=-1, sinuosity=0)
    entry, steps = tm.refine_linear(lists(data, ["length_m", "slope_p90_deg", "sinuosity"]), data, splines=False)
    assert entry["columns"] == ["length_m", "slope_p90_deg"]
    kept = steps[steps["decision"] == "kept"]
    assert kept["variable"].tolist() == ["slope_p90_deg"] and "RPS" in kept["reason"].iloc[0]


def test_refine_linear_limits_the_total_loss(monkeypatch):
    """Every drop costs 0.0004: two are within 0.001 of the full list, the third is not."""
    data = signals(length_m=1, sinuosity=0, n_parts=0, lift_near_pct=0, unmapped_pct=0)
    pretend_scores(monkeypatch, lambda columns: BASE_RPS + 0.0004 * (5 - len(columns)))
    entry, steps = tm.refine_linear(lists(data, data.columns[:5]), data, splines=False)
    assert (steps["decision"] == "dropped").sum() == 2 and len(entry["columns"]) == 3
    assert mc.MAX_RPS_LOSS == 0.001 and (steps["decision"] == "kept").sum() == 2


def test_refine_linear_says_what_each_step_costs(monkeypatch):
    """The RPS of the list before the step and after it; for a predictor that stays, what dropping it would cost."""
    data = signals(length_m=1, sinuosity=0, n_parts=0, lift_near_pct=0, unmapped_pct=0)
    pretend_scores(monkeypatch, lambda columns: BASE_RPS + 0.0004 * (5 - len(columns)))
    _, steps = tm.refine_linear(lists(data, data.columns[:5]), data, splines=False)
    assert steps["decision"].tolist() == ["dropped", "dropped", "kept", "kept"]
    costs = ["(RPS 0.1000 -> 0.1004)", "(RPS 0.1004 -> 0.1008)", "(RPS 0.1008 -> 0.1012)", "(RPS 0.1008 -> 0.1012)"]
    assert [cost in reason for cost, reason in zip(costs, steps["reason"])] == [True] * 4
    assert steps["reason"][2:].str.contains("limit of 0.1010", regex=False).all()


def test_refine_linear_keeps_at_most_fifteen():
    names = [c for c in mc.ALLOWLIST if mc.EXPECTED_SIGN[c] == 0 and c != "grooming_cat"][:17]
    data = signals(n=3000, **{c: 0.4 + 0.05 * i for i, c in enumerate(names)})
    entry, steps = tm.refine_linear(lists(data, names), data, splines=False)
    assert len(entry["columns"]) == mc.MAX_LINEAR_PREDICTORS == 15 and set(names) - set(entry["columns"]) <= set(names[:4])
    assert steps["reason"].str.contains("at most 15").all() and (steps["decision"] == "dropped").all()


def test_refine_linear_drops_doubtful_predictors_first_when_there_are_too_many():
    """slope_p90_deg has the wrong sign and is too useful to drop, but one of the 17 has to go."""
    names = [c for c in mc.ALLOWLIST if mc.EXPECTED_SIGN[c] == 0 and c != "grooming_cat"][:16]
    data = signals(n=3000, **{c: 0.45 + 0.03 * i for i, c in enumerate(names)}, slope_p90_deg=-0.4)
    entry, steps = tm.refine_linear(lists(data, [*names, "slope_p90_deg"]), data, splines=False)
    assert steps["variable"].tolist()[:2] == ["slope_p90_deg"] * 2
    assert steps["decision"].tolist() == ["kept", "dropped", "dropped"]
    assert "sign" in steps["reason"][1] and "at most 15" in steps["reason"][1] and "weakest" not in steps["reason"][1]
    weakest = tm.linear_facts(va.spec_entry(data, names), data)["strength"].idxmin()
    assert steps["variable"][2] == weakest and "the weakest of 16" in steps["reason"][2]
    assert set(entry["columns"]) == set(names) - {weakest}


def test_refine_linear_tries_doubtful_predictors_again_after_a_forced_drop(monkeypatch):
    """The first drop costs 0.002, more than allowed, and the next ones nothing: both wrong signs can go."""
    names = [c for c in mc.ALLOWLIST if mc.EXPECTED_SIGN[c] == 0 and c != "grooming_cat"][:14]
    data = signals(slope_p90_deg=-0.4, slope_mean_deg=-0.8, **dict.fromkeys(names, 0.8))
    pretend_scores(monkeypatch, lambda columns: BASE_RPS + 0.002 * (len(columns) < 16))
    entry, steps = tm.refine_linear(lists(data, ["slope_p90_deg", "slope_mean_deg", *names]), data, splines=False)
    assert entry["columns"] == names
    assert steps["variable"].tolist() == ["slope_p90_deg", "slope_mean_deg"] * 2
    assert steps["decision"].tolist() == ["kept", "kept", "dropped", "dropped"]
    assert steps["reason"].str.contains("at most 15").tolist() == [False, False, True, False]      # only one was forced


def test_refine_linear_shortens_a_list_where_every_predictor_is_doubtful(monkeypatch):
    """17 wrong signs, and each drop costs 0.002, more than allowed: the two weakest go, the rest stay."""
    names = [c for c in mc.ALLOWLIST if mc.EXPECTED_SIGN[c] == 1][:17]
    data = signals(n=3000, **{c: -0.4 - 0.05 * i for i, c in enumerate(names)})
    pretend_scores(monkeypatch, lambda columns: BASE_RPS + 0.002 * (17 - len(columns)))
    entry, steps = tm.refine_linear(lists(data, names), data, splines=False)
    gone = steps[steps["decision"] == "dropped"]
    assert len(entry["columns"]) == 15 and set(gone["variable"]) == set(names) - set(entry["columns"]) <= set(names[:4])
    assert gone["reason"].str.contains("at most 15").all() and gone["n_predictors"].tolist() == [16, 15]
    assert "RPS 0.1000 -> 0.1020" in gone["reason"].iloc[0] and "RPS 0.1020 -> 0.1040" in gone["reason"].iloc[1]
    assert set(steps["variable"][-15:]) == set(entry["columns"]) and (steps["decision"][-15:] == "kept").all()


def test_refine_linear_marks_a_curve_only_where_it_helps():
    data = signals(length_m=lambda x: x + 1.5 * x ** 2, vertical_m=1, n_parts=lambda x: 0.8 * (x > 1)).assign(
        n_parts=lambda d: (d["n_parts"] > 1).astype(int))
    spec = lists(data, ["vertical_m", "length_m", "n_parts"])
    entry, steps = tm.refine_linear(spec, data)
    assert entry["spline"] == ["length_m"] and set(entry["columns"]) == {"vertical_m", "length_m", "n_parts"}
    tested = steps[steps["stage"] == "spline"].set_index("variable")
    assert set(tested.index) == {"vertical_m", "length_m"} and (tested["decision"] == "kept").all()     # two values make no curve
    assert "lowers" in tested.loc["length_m", "reason"] and "does not lower" in tested.loc["vertical_m", "reason"]
    without, short = tm.refine_linear(spec, data, splines=False)
    assert without["spline"] == [] and not (short.get("stage") == "spline").any()


def test_refine_linear_survives_a_list_that_cannot_be_fitted(monkeypatch):
    """No fold can be fitted until sinuosity is gone: dropping it must count as better, not as worse."""
    data = signals(length_m=1, vertical_m=1, sinuosity=0, n_parts=0)
    pretend_scores(monkeypatch, lambda columns: BASE_RPS * (np.nan if "sinuosity" in columns else 1))
    entry, steps = tm.refine_linear(lists(data, data.columns[:4]), data, splines=False)
    assert entry["columns"] == ["length_m", "vertical_m"]
    assert "RPS missing -> 0.1000" in steps.set_index("variable").loc["sinuosity", "reason"]
    pretend_scores(monkeypatch, lambda columns: BASE_RPS * (1 if "sinuosity" in columns else np.nan))
    assert "sinuosity" in tm.refine_linear(lists(data, data.columns[:4]), data, splines=False)[0]["columns"]


def test_refine_linear_treats_a_category_as_one_predictor():
    data = signals(length_m=1, sinuosity=0).assign(
        grooming_cat=lambda d: np.where(d["y"] > 1, "mogul", np.where(d.index % 2, "classic", "other")))
    entry, _ = tm.refine_linear(lists(data, ["length_m", "grooming_cat", "sinuosity"]), data, splines=False)
    assert entry["columns"] == ["length_m", "grooming_cat"] and entry["categorical"] == ["grooming_cat"]
    facts = tm.linear_facts(entry, data)
    assert set(facts.index) == {"length_m", "grooming_cat"}
    table = om.fit_model(om.build_model("F1", {}, {"linear": entry}), data, data["y"], None)[-1].summary_frame(data["group_id"])
    assert facts.loc["grooming_cat", "p"] == table.filter(like="grooming_cat", axis=0)["p"].min()
    assert facts.loc["length_m", "coef"] == table.loc["length_m", "coef"]


# ---------------- stage 5: stability and the tables

def test_stability_counts_signs_and_survivals():
    data = signals(length_m=1, vertical_m=0.7, sinuosity=0)
    spec = lists(data, ["length_m", "vertical_m", "sinuosity"])
    others = [c for c in mc.ALLOWLIST if c not in data]
    data = data.assign(**dict.fromkeys(others, 1.0))                    # constants: the funnel drops them in every fold
    coefficients, survival = tm.stability(spec, data, [])
    own = coefficients.set_index("variable")
    assert own.index.tolist() == ["length_m", "vertical_m", "sinuosity"] and (own["n_folds"] == 5).all()
    assert own.loc[["length_m", "vertical_m"], "positive_folds"].tolist() == [5, 5]
    train = data[data["cv_fold_r1"] != 3]
    by_hand = om.fit_model(om.build_model("F1", {}, spec), train, train["y"], None)[-1]
    assert own.loc["length_m", "coef_fold_3"] == pytest.approx(by_hand.coef_[0])
    each = own.filter(regex="coef_fold_")
    assert each.shape == (3, 5) and own["coef_mean"].tolist() == pytest.approx(each.mean(axis=1).tolist())
    survival = survival.set_index("variable")
    assert survival.loc["length_m", ["tree_folds", "linear_full_folds", "n_folds"]].tolist() == [5, 5, 5]
    assert survival.loc["slope_p90_deg", "tree_folds"] == 0 and not set(survival.index) & set(OPTIONAL)
    # A block that joined is a candidate, also when none of it is left in the lists.
    survival = tm.stability(spec, data, ["G"])[1]
    assert set(survival["variable"]) == set(mc.ALLOWLIST) - set(mc.BLOCKS["F"] + mc.BLOCKS["J"])


def test_stability_adds_joined_blocks_as_the_real_choice_does():
    """Joined blocks skip the stages that would drop them: three figures that say the same, and a tag that says nothing."""
    data = signals(slope_p90_deg=1, slope_p90_grp_z=1, length_m=0.7, oneway=0)
    data["oneway"] = (data["oneway"] > 0).astype(int)
    rng = np.random.default_rng(1)
    for name, noise in (("slope_p90_grp_rank", 0.1), ("steepest_100m_grp_rank", 0.15)):
        data[name] = data["slope_p90_grp_z"] + rng.normal(0, noise, len(data))
    data = data.assign(**dict.fromkeys([c for c in mc.ALLOWLIST if c not in data], 1.0))
    stage_1 = [c for c in mc.ALLOWLIST if c not in OPTIONAL]
    ablation = pd.DataFrame({"block": ["F", "G", "J"], "diff": -0.01, "se": 0.001, "joins": True})

    def real_lists(runs):
        """The lists after stage 2 when they are made on these runs."""
        spec, log = va.selection_funnel(runs, runs["y"], stage_1, set(stage_1), mc.EXPECTED_SIGN)
        return tm.join_blocks(spec, runs, ablation, log)[0]

    survival = tm.stability(lists(data, ["slope_p90_deg", "length_m"]), data, ["F", "G", "J"])[1].set_index("variable")
    assert set(survival.index) == set(mc.ALLOWLIST) and (survival["n_folds"] == 5).all()
    assert (survival.loc[["slope_p90_grp_z", "slope_p90_grp_rank", "steepest_100m_grp_rank", "oneway"], "tree_folds"] == 5).all()
    assert survival.loc["oneway", "linear_full_folds"] == 5
    by_fold = [real_lists(data[data["cv_fold_r1"] != fold]) for fold in range(5)]
    for name in ("tree", "linear_full"):
        times = {c: sum(c in chosen[name]["columns"] for chosen in by_fold) for c in survival.index}
        assert survival[f"{name}_folds"].to_dict() == times
        assert (survival.loc[real_lists(data)[name]["columns"], f"{name}_folds"] > 0).all()
    alike = ["slope_p90_grp_z", "slope_p90_grp_rank", "steepest_100m_grp_rank"]
    assert survival.loc[alike, "linear_full_folds"].sum() == 5              # the linear list takes one of them in each fold


def test_stability_goes_on_when_a_fold_cannot_be_fitted(monkeypatch, caplog):
    data = signals(length_m=1, sinuosity=0)
    data = data.assign(**dict.fromkeys([c for c in mc.ALLOWLIST if c not in data], 1.0))
    fit_model = om.fit_model

    def fragile(model, X, y, groups):
        if 2 not in set(X["cv_fold_r1"]):
            raise ValueError("no luck")
        fitted = fit_model(model, X, y, groups)
        fitted[-1].converged_ = 4 in set(X["cv_fold_r1"])
        return fitted

    monkeypatch.setattr(om, "fit_model", fragile)
    with caplog.at_level(logging.WARNING):
        own = tm.stability(lists(data, ["length_m", "sinuosity"]), data, [])[0].set_index("variable")
    assert own[["coef_fold_2", "coef_fold_4"]].isna().all(axis=None)
    assert own[["coef_fold_0", "coef_fold_1", "coef_fold_3"]].notna().all(axis=None)
    assert (own["n_folds"] == 3).all() and own.loc["length_m", "positive_folds"] == 3
    assert "fold 2" in caplog.text and "no luck" in caplog.text and "fold 4" in caplog.text


def test_transforms_tell_what_is_done_to_each_predictor(dev):
    entry = va.spec_entry(dev, ["length_m", "slope_p90_deg", "rock_inside_pct", "forest_total_pct", "grooming_cat"],
                          ["rock_inside_pct"])
    t = tm.transforms_table({"linear": entry | {"spline": ["slope_p90_deg"]}, "tree": entry | {"indicator": []}}, dev)
    linear, tree = (t[t["list"] == name].set_index("variable") for name in ("linear", "tree"))
    assert linear.index.tolist() == tree.index.tolist() == entry["columns"]
    for c in ("length_m", "slope_p90_deg", "forest_total_pct"):
        caps = np.percentile(dev[c], mc.CLIP_PERCENTILES)
        assert linear.loc[c, ["lower_cap", "upper_cap"]].tolist() == pytest.approx(caps.tolist())
    assert linear.loc[["rock_inside_pct", "grooming_cat"], ["lower_cap", "upper_cap"]].isna().all(axis=None)
    assert "log(1 + x)" in linear.loc["length_m", "steps"] and "curve" in linear.loc["slope_p90_deg", "steps"]
    assert "above 0" in linear.loc["rock_inside_pct", "steps"] and "above 0" not in tree.loc["rock_inside_pct", "steps"]
    assert "/ 100" in linear.loc["forest_total_pct", "steps"] and "category" in linear.loc["grooming_cat", "steps"]


def test_variable_analysis_tells_the_whole_story_of_each_variable(chosen, dev):
    spec, tables = chosen
    t = tables["variable_analysis"].set_index("variable")
    assert t.index.tolist() == mc.ALLOWLIST and t.loc["gladed", "block"] == "F" and t.loc["slope_p90_deg", "block"] == "A"
    assert {*va.UNIVARIATE_COLUMNS, *va.BIVARIATE_COLUMNS} <= {*t.columns, "variable"}
    assert {"cluster_tree", "cluster_linear", "vif"} <= set(t.columns)
    for name, entry in spec.items():
        kept = t.index.isin(entry["columns"])
        assert ((t[f"decision_{name}"] == "kept") == kept).all()
        assert t.loc[kept, f"reason_{name}"].isna().all() and t.loc[~kept, f"reason_{name}"].str.len().gt(5).all()
    linear = [c for c in spec["linear_full"]["columns"] if c not in spec["linear_full"]["categorical"]]
    assert t.loc[linear, "vif"].between(1, mc.VIF_LIMIT).all() and t.loc[linear, "cluster_linear"].is_unique


def test_selection_log_covers_every_stage(chosen):
    spec, tables = chosen
    log = tables["selection_log"]
    assert list(log) == SELECTION_COLUMNS and not log.duplicated(["list", "variable", "stage"]).any()
    assert set(log["list"]) == {"both", "tree", "linear"} and set(log["decision"]) == {"kept", "dropped"}
    assert {"allowlist", "quality", "power", "redundancy", "block join", "pruning", "backward elimination"} <= set(log["stage"])
    assert log.loc[log["decision"] == "dropped", "reason"].str.len().gt(0).all()
    pruned = log[log["stage"] == "pruning"]
    assert pruned.loc[pruned["decision"] == "kept", "variable"].tolist() == spec["tree"]["columns"]
    last = log[log["stage"] == "backward elimination"]
    assert last["variable"].tolist() == spec["linear_full"]["columns"]
    assert last.loc[last["decision"] == "kept", "variable"].tolist() == spec["linear"]["columns"]
    assert last.loc[last["decision"] == "dropped", "reason"].str.contains(r"\(RPS \d\.\d{4} -> \d\.\d{4}\)$").all()
    assert "spline" not in set(log["stage"])                        # a quick run tries no curve


def test_selection_log_says_what_became_of_is_area(chosen):
    """Whether a run is mapped as an area joins only when it helps, and the reason must be on record either way."""
    spec, tables = chosen
    block = tables["block_ablation"].set_index("block").loc["J"]
    [row] = tables["selection_log"].query("variable == 'is_area' and stage == 'block join'").to_dict("records")
    assert (row["list"], row["decision"]) == ("both", "kept" if block["joins"] else "dropped")
    assert row["reason"].startswith("block join: ") and f"{abs(block['diff']):.4f}" in row["reason"]
    if not block["joins"]:
        assert not any("is_area" in entry["columns"] for entry in spec.values())
        story = tables["variable_analysis"].set_index("variable").loc["is_area"]
        assert (story[[f"decision_{name}" for name in spec]] == "dropped").all() and story["block"] == "J"


def test_build_feature_spec_takes_in_a_block_that_helps():
    """A full run (not a quick one) on runs whose rating depends on two OSM tags as well: block F joins, G and J do not."""
    data = signals(slope_p90_deg=1.5, length_m=1, sinuosity=0, gladed=1.5, lit=-1.5)
    data = data.assign(**{c: (data[c] > 0).astype(int) for c in ("gladed", "lit")})
    others = [c for columns in mc.BLOCKS.values() for c in columns if c not in data]
    data = data.join(pd.DataFrame(1.0, index=data.index, columns=others))       # constants, which say nothing
    spec, tables = tm.build_feature_spec(data, jobs=4, quick=False)
    ablation, log = tables["block_ablation"].set_index("block"), tables["selection_log"]
    assert ablation.index[ablation["joins"]].tolist() == ["F"]
    assert all({"slope_p90_deg", "length_m", "gladed", "lit"} <= set(entry["columns"]) for entry in spec.values())
    assert not log.duplicated(["list", "variable", "stage"]).any()
    again = log[log["stage"] == "redundancy with blocks"]
    assert set(mc.BLOCKS["F"]) <= set(again["variable"]) and not set(mc.BLOCKS["G"] + mc.BLOCKS["J"]) & set(again["variable"])
    assert again.loc[again["decision"] == "kept", "variable"].tolist() == spec["linear_full"]["columns"]
    assert log.loc[log["stage"] == "spline", "variable"].tolist() == spec["linear"]["columns"]
    survival = tables["selection_stability"].set_index("variable")
    assert set(survival.index) == set(mc.ALLOWLIST) - set(mc.BLOCKS["G"] + mc.BLOCKS["J"]) and survival.loc["gladed", "tree_folds"] == 5
    story = tables["variable_analysis"].set_index("variable")
    for name, entry in spec.items():
        gone = ~story.index.isin(entry["columns"])
        assert story.loc[gone, f"reason_{name}"].str.len().gt(5).all() and story.loc[~gone, f"reason_{name}"].isna().all()


def test_binning_shows_every_variable_before_and_after_pooling(chosen, dev):
    _, tables = chosen
    pooled, base = tables["binning"], tables["binning_base"]
    assert list(pooled) == list(base) == mc.ALLOWLIST
    for c in ("slope_p90_deg", "grooming_cat", "steepest_50m_deg"):
        assert [row["bin"] for row in base[c]] == list(va.base_bins(dev[c]).cat.categories)
        assert set(base[c][0]) == set(pooled[c][0]) and len(pooled[c]) <= len(base[c])
        assert sum(row["share"] for row in base[c]) == pytest.approx(1) == pytest.approx(sum(row["share"] for row in pooled[c]))


def test_selection_files_can_be_read_back(chosen, tmp_path):
    spec, tables = chosen
    tm.write_selection(spec, tables, tmp_path / "quick")
    folder = tmp_path / "quick"
    assert {f.name for f in folder.iterdir()} == {"variable_analysis.csv", "binning.json", "binning_base.json", "correlation.csv",
                                                  "selection_log.csv", "feature_spec.json"}
    def no_constant(name):
        raise AssertionError(f"{name} is not JSON")
    assert json.loads((folder / "feature_spec.json").read_text()) == spec
    for name in ("binning", "binning_base"):
        assert json.loads((folder / f"{name}.json").read_text(), parse_constant=no_constant) == tables[name]
    correlation = pd.read_csv(folder / "correlation.csv", index_col=0)
    assert correlation.index.tolist() == correlation.columns.tolist() == [c for c in mc.ALLOWLIST if c != "grooming_cat"]
    assert np.diag(correlation) == pytest.approx(1) and correlation.loc["slope_p90_deg", "slope_p95_deg"] > 0.9
    assert pd.read_csv(folder / "variable_analysis.csv")["variable"].tolist() == mc.ALLOWLIST
    assert list(pd.read_csv(folder / "selection_log.csv")) == SELECTION_COLUMNS


def test_tables_become_valid_json(chosen):
    """What goes into development.json: no NaN and no numpy numbers, which JSON does not have."""
    _, tables = chosen
    for name in ("block_ablation", "permutation_importance", "transforms", "coefficient_stability", "selection_stability"):
        rows = tm.records(tables[name])
        assert len(rows) == len(tables[name]) > 0 and json.loads(json.dumps(rows, allow_nan=False)) == rows
    assert tm.records(pd.DataFrame({"a": [1.5, np.nan], "b": pd.array([1, None], dtype="Int64"), "c": [True, False]})) == [
        {"a": 1.5, "b": 1, "c": True}, {"a": None, "b": None, "c": False}]


# ---------------------------------------------------------------- the test lock

@pytest.fixture
def frozen(tmp_path, model_frame):
    """A dataset and a candidates.json frozen on it: a (data path, candidates path) tuple."""
    data, path = tmp_path / "data.csv", tmp_path / "candidates.json"
    model_frame.to_csv(data, index=False)
    tm.freeze(CANDS, SPEC, path, data)
    return data, path


def open_once(path):
    """Note in the file that the test set was opened, as evaluate_models.py does."""
    content = json.loads(path.read_text())
    content["openings"].append({"candidates_md5": content["candidates_md5"], "opened_at": "2027-01-01",
                                "completed_at": "2027-01-01"})
    path.write_text(json.dumps(content))


def test_lock_refuses_then_refreeze_keeps_the_history(frozen):
    """The lock holds as well after a refreeze, although nobody has tested the new candidates yet."""
    data, p = frozen
    first = json.loads(p.read_text())
    open_once(p)
    with pytest.raises(SystemExit, match="test set has been opened"):
        tm.check_lock(p, refreeze=False, rules_changed_only=False)
    tm.check_lock(p, refreeze=True, rules_changed_only=False)
    tm.freeze(CANDS, SPEC, p, data, refreeze=True)
    f = json.loads(p.read_text())
    assert len(f["openings"]) == 1 and len(f["refreezes"]) == 1
    assert f["refreezes"][0]["replaced_md5"] == first["candidates_md5"]
    tm.freeze(CANDS[::-1], SPEC, p, data, refreeze=True)
    f = json.loads(p.read_text())
    assert len(f["openings"]) == 1 and len(f["refreezes"]) == 2 and f["candidates"] == CANDS[::-1]
    assert f["openings"][0]["candidates_md5"] != f["candidates_md5"]
    with pytest.raises(SystemExit, match="test set has been opened"):
        tm.check_lock(p, refreeze=False, rules_changed_only=False)
    with pytest.raises(SystemExit, match="test set has been opened"):
        tm.freeze(CANDS, SPEC, p, data)


def test_lock_stops_quietly_when_only_the_script_changed(frozen, caplog):
    _, p = frozen
    open_once(p)
    with caplog.at_level(logging.WARNING), pytest.raises(SystemExit) as stopped:
        tm.check_lock(p, refreeze=False, rules_changed_only=True)
    assert stopped.value.code == 0 and "test set has been opened" in caplog.text
    assert "Only train_models.py was edited" in caplog.text
    tm.check_lock(p, refreeze=True, rules_changed_only=True)


@pytest.mark.parametrize("rules_changed_only", [True, False])
def test_lock_lets_training_run_until_the_test_set_is_opened(frozen, rules_changed_only):
    _, p = frozen
    tm.check_lock(p, refreeze=False, rules_changed_only=rules_changed_only)
    tm.check_lock(p.with_name("missing.json"), refreeze=False, rules_changed_only=rules_changed_only)


def test_freeze_writes_what_it_froze(frozen):
    data, p = frozen
    f = json.loads(p.read_text())
    assert set(f) == {"candidates", "recommended", "config_hash", "data_signature", "candidates_md5", "git_commit", "frozen_at",
                      "refreezes", "openings"}
    assert f["candidates"] == CANDS and f["recommended"] == 1 and f["openings"] == f["refreezes"] == []
    assert f["config_hash"] == mc.config_hash() and f["data_signature"] == tm.data_signature(mc.read_table(data))
    assert f["candidates_md5"] == tm.candidates_md5(f["candidates"], SPEC, f["config_hash"], f["data_signature"])
    assert f["git_commit"] is None or len(f["git_commit"]) == 40
    tm.freeze(CANDS, SPEC, p, data, recommended=3)              # not opened yet: training may run again
    f = json.loads(p.read_text())
    assert f["recommended"] == 3 and f["openings"] == f["refreezes"] == []


@pytest.mark.parametrize("variable", ["PATH", "GIT_DIR"])
def test_git_commit_is_none_without_git(monkeypatch, tmp_path, variable):
    """Without the program (nothing on the PATH) and outside of a repository (GIT_DIR leads nowhere)."""
    monkeypatch.setenv(variable, str(tmp_path / "nothing"))
    assert tm.git_commit() is None


def test_freeze_does_not_erase_an_opening(frozen):
    """Also when check_lock was not asked before."""
    data, p = frozen
    open_once(p)
    before = p.read_text()
    with pytest.raises(SystemExit, match="test set has been opened"):
        tm.freeze(CANDS, SPEC, p, data)
    assert p.read_text() == before


def test_candidates_md5_covers_everything_that_was_frozen():
    frozen_with = {"candidates": CANDS, "spec": SPEC, "config_hash": "c", "data_signature": "d"}
    md5 = tm.candidates_md5(**frozen_with)
    assert md5 == tm.candidates_md5([dict(reversed(c.items())) for c in CANDS], dict(reversed(SPEC.items())), "c", "d")
    changed = {"candidates": [CANDS[0] | {"temperature": 1.2}, *CANDS[1:]], "spec": SPEC | {"tree": SPEC["linear"]},
               "config_hash": "x", "data_signature": "x"}
    assert len({md5, *(tm.candidates_md5(**frozen_with | {key: value}) for key, value in changed.items())}) == 5


def test_data_signature_changes_when_a_row_changes_split(model_frame):
    moved = model_frame.copy()
    moved.loc[moved.index[0], "split"] = "test" if moved["split"].iloc[0] == "dev" else "dev"
    assert tm.data_signature(model_frame) != tm.data_signature(moved)
    assert tm.data_signature(model_frame) == tm.data_signature(model_frame.sample(frac=1, random_state=1))


def test_data_signature_covers_ratings_and_predictors_of_the_modelled_runs(model_frame):
    before = tm.data_signature(model_frame)
    first, scored = model_frame.index[0], model_frame.index[model_frame["status"] == "score_only"][0]

    def changed(row, column, value):
        """Whether the signature notices a new value."""
        other = model_frame.copy()
        other.loc[row, column] = value
        return tm.data_signature(other) != before

    assert changed(first, "y", (model_frame.loc[first, "y"] + 1) % 4)
    assert all(changed(first, c, "other" if c == "grooming_cat" else -1)
               for c in ("grooming_cat", mc.ALLOWLIST[0], mc.ALLOWLIST[-1]))
    assert changed(first, "slope_p90_deg", np.nan) and changed(first, "status", "dropped")
    assert not changed(scored, "slope_p90_deg", -1) and not changed(first, "name", "New name")


# ---------------------------------------------------------------- quick mode

def test_quick_standins_never_touch_the_real_test_sets(model_frame):
    q = tm.quick_standins(model_frame)
    assert set(q) == {"out", "in", ""} and q.equals(tm.quick_standins(model_frame))
    assert (model_frame.loc[q != "", "split"] == "dev").all() and (model_frame.loc[q == "out", "cv_fold_r1"] == 0).all()
    dev = model_frame["split"] == "dev"
    # A trail is never half held out, half trained on.
    assert q[dev].groupby(model_frame.loc[dev, "trail_id"]).nunique().max() == 1


def test_quick_standins_ignore_test_runs_that_look_like_development_runs(model_frame):
    q = tm.quick_standins(model_frame)
    odd = model_frame.assign(cv_fold_r1=model_frame["cv_fold_r1"].fillna(0))
    odd.loc[odd["split"] == "test_in", ["cv_fold_r1", "trail_id"]] = 1, model_frame.loc[q == "in", "trail_id"].iloc[0]
    assert tm.quick_standins(odd).equals(q)


def test_quick_standins_are_like_the_real_test_sets(model_frame, dev):
    q = tm.quick_standins(model_frame)
    assert (q[dev.index][dev["cv_fold_r1"] == 0] == "out").all()
    known = dev[dev["cv_fold_r1"] != 0]
    held_out = known[q[known.index] == "in"]
    assert held_out["trail_id"].nunique() == pytest.approx(mc.IN_RESORT_SHARE * known["trail_id"].nunique(), abs=2)
    assert set(held_out["group_id"]) <= set(known[q[known.index] == ""]["group_id"])    # each at a resort that is trained on


def test_quick_standins_are_the_same_whichever_rows_come_along(model_frame, dev):
    """train_models.py marks development runs only, evaluate_models.py the whole dataset."""
    q = tm.quick_standins(model_frame)
    assert tm.quick_standins(dev).equals(q[dev.index])
    assert tm.quick_standins(model_frame.sample(frac=1, random_state=2)).sort_index().equals(q)


# ---------------------------------------------------------------- tuning (stage 6)

@pytest.mark.parametrize("family, full, quick", [("F2", 36, 9), ("F3", 14, 4), ("F4", 20, 5), ("F5", 20, 5), ("F6", 15, 4)])
def test_search_settings_keep_to_the_budget(family, full, quick):
    """Of the 15 draws of F3 two are the same, and only one of them is kept."""
    settings, few = tm.search_settings(family, quick=False), tm.search_settings(family, quick=True)
    texts = [tm.as_json(s) for s in settings]
    assert len(settings) == full and len(few) == quick and len(set(texts)) == full
    assert settings == tm.search_settings(family, quick=False) == [json.loads(text) for text in texts]      # plain Python values
    assert all(mc.QUICK_PARAMS.get(family, {}).items() <= s.items() for s in few)
    assert all(set(mc.COMPLEXITY[family]) <= set(s) for s in settings)                  # one_se_pick compares them by these


def test_search_settings_lie_in_the_ranges():
    def values(family, name):
        return [s[name] for s in tm.search_settings(family, quick=False)]

    assert sorted(set(values("F2", "C"))) == pytest.approx(np.geomspace(1e-3, 1e2, 12), rel=1e-4)
    assert set(values("F2", "l1_ratio")) == {0, 0.5, 1}
    assert set(values("F3", "max_features")) <= {"sqrt", 0.3, 0.5} and set(values("F3", "max_depth")) <= {None, 12, 20}
    for family, name, low, high in [("F3", "min_samples_leaf", 1, 50), ("F4", "max_depth", 2, 6), ("F5", "max_depth", 2, 6)]:
        assert all(isinstance(v, int) and low <= v <= high for v in values(family, name)), name
    for family in ("F4", "F5"):
        for name, low, high in [("min_child_weight", 1, 50), ("subsample", 0.6, 1), ("colsample_bytree", 0.5, 1),
                                ("reg_lambda", 0.1, 30), ("gamma", 0, 2)]:
            assert all(low <= v <= high for v in values(family, name)) and len(set(values(family, name))) == 20, name
    assert np.median(values("F4", "reg_lambda")) < 5            # on a log scale the middle is 1.7, on an even one 15
    assert {tuple(v) for v in values("F6", "hidden_layer_sizes")} <= {(32,), (64,), (64, 32)}
    assert all(1e-5 <= v <= 3 for v in values("F6", "alpha")) and set(values("F6", "max_iter")) <= {50, 100, 200}
    assert max(values("F6", "alpha")) > 0.5                     # in the first real run the best ones were near the old limit, 0.1


def test_search_settings_drop_repeated_draws(monkeypatch):
    monkeypatch.setitem(mc.SEARCH_SPACES, "F3", {"max_depth": [None], "min_samples_leaf": ("whole", 1, 2)})
    assert sorted(s["min_samples_leaf"] for s in tm.search_settings("F3", quick=False)) == [1, 2]


def test_tune_scores_every_setting_on_repeat_1(dev, monkeypatch):
    seen = []

    def score(family, params, spec, data, repeats, jobs, stage="tune"):
        seen.append((family, tm.as_json(params), tuple(repeats), stage))
        return folds(BASE_RPS, repeat=1).assign(family=family, setting_id="x", fit_seconds=1)

    monkeypatch.setattr(tm, "score_config", score)
    rows = tm.tune(SPEC, dev, jobs=2, quick=True)
    assert len(rows) == 5 * len(seen)
    assert pd.Series([s[0] for s in seen]).value_counts().to_dict() == {"F2": 9, "F3": 4, "F4": 5, "F5": 5, "F6": 4}
    assert len(set(seen)) == len(seen) and {s[2:] for s in seen} == {((1,), "tune")}


def test_best_settings_are_the_three_lowest_without_a_failed_fold():
    tried = [({"max_depth": None}, 0.03), ({"max_depth": 12}, 0.01), ({"max_depth": 20}, 0.02), ({"max_depth": 5}, 0.04)]
    rows = pd.concat([folds(BASE_RPS + shift).assign(params=tm.as_json(params)) for params, shift in tried]
                     + [folds(np.where(np.arange(5) == 1, np.nan, 0.001)).assign(params=tm.as_json({"max_depth": 1}))])
    best = tm.best_settings(rows)
    assert best == [{"max_depth": 12}, {"max_depth": 20}, {"max_depth": None}] and isinstance(best[0]["max_depth"], int)
    assert tm.best_settings(rows[rows["params"] == tm.as_json({"max_depth": 1})]) == []


def test_tree_count_is_the_median_and_adds_one_once():
    assert tm.tree_count(pd.Series([9, 19, 99])) == 20                                  # best_iteration counts from 0
    assert tm.tree_count(pd.Series([[0, 9, 29], [2, 19, 39], [7, 99, 59]])) == [3, 20, 40]
    assert isinstance(tm.tree_count(pd.Series([4, 5])), int) and tm.tree_count(pd.Series([None, None])) is None


# ---------------------------------------------------------------- the leaderboard (stage 7)

def final_rows(shifts):
    """Rows of cv_results.csv for repeats 2 and 3: shifts holds (family, params, what is added to BASE_RPS) of each setting."""
    figures = {"stage": "final", "log_loss": 1.0, "accuracy": 0.6, "rmse_score": 0.7, "train_ar": 0.9, "fit_seconds": 2.0,
               "not_converged": 0, "failure": ""}
    return pd.concat([folds(BASE_RPS + shift, repeat).assign(
        family=family, setting_id=tm.setting_name(family, params), params=tm.as_json(params),
        ar=[0.5, 0.6, 0.7, 0.8, 0.9], **figures)
        for family, params, shift in shifts for repeat in (2, 3)], ignore_index=True)


def test_leaderboard_takes_the_simplest_setting_within_one_se():
    deep, shallow, poor = ({"max_depth": d, "min_samples_leaf": 1, "max_features": 0.3} for d in (None, 12, 5))
    rows = final_rows([("F3", deep, 0), ("F3", shallow, 0.0002 + JITTER), ("F3", poor, 0.05), ("F1", {}, 0.01), ("B0", {}, 0.1)])
    board, pair_diff = tm.compare_families(rows, SPEC)
    board = board.set_index("family")
    assert board.index[:3].tolist() == ["F3", "F1", "B0"] and board["valid"].dtype == bool          # best first
    f3 = board.loc["F3"]
    assert f3["setting_id"] == tm.setting_name("F3", shallow) and f3["rps"] == pytest.approx(0.1002) and f3["n_predictors"] == 5
    assert (f3["ar"], f3["accuracy"], f3["train_ar"], f3["fit_seconds"]) == pytest.approx((0.7, 0.6, 0.9, 2.0))
    assert f3["ar_sd"] == pytest.approx(np.std([0.5, 0.6, 0.7, 0.8, 0.9] * 2, ddof=1))
    assert board.loc[["F1", "B0"], "n_predictors"].tolist() == [4, 0]
    gaps = pair_diff.set_index(["a", "b"])
    assert len(gaps) == 6 and gaps.loc[("F1", "F3"), "diff"] == pytest.approx(0.0098) == -gaps.loc[("F3", "F1"), "diff"]
    assert gaps.loc[("F1", "F3"), "se"] == pytest.approx(mm.nadeau_bengio_se(np.tile(JITTER, 2), 800, 200))


def test_leaderboard_counts_fits_that_did_not_settle_and_keeps_the_setting():
    chosen, other = {"C": 0.1, "l1_ratio": 0}, {"C": 1, "l1_ratio": 0}
    rows = final_rows([("F2", chosen, 0), ("F2", other, 0.05), ("F1", {}, 0.01)])
    own = rows["setting_id"] == tm.setting_name("F2", chosen)
    rows["not_converged"] = (own & (rows["fold"] < 2) | (rows["setting_id"] == tm.setting_name("F2", other))).astype(int)
    board = tm.compare_families(rows, SPEC)[0].set_index("family")
    assert board.loc["F2", ["setting_id", "valid"]].tolist() == [tm.setting_name("F2", chosen), True]
    assert board.loc[["F2", "F1"], "not_converged"].tolist() == [4, 0] and pd.isna(board.loc["F3", "not_converged"])


def test_leaderboard_also_counts_for_families_that_are_not_valid_and_in_whole_numbers(capsys):
    """F1 did not settle in two folds, F5 raised an error in two, and no setting of F4 got through the tuning."""
    failed = np.where(np.arange(5) == 2, np.nan, 0)
    rows = final_rows([("F1", {}, failed), ("F2", {"C": 1, "l1_ratio": 0}, 0),
                       ("F5", {"max_depth": 2, "min_child_weight": 1, "reg_lambda": 1, "gamma": 0}, failed)])
    counts = {("F1", True): 1, ("F5", True): pd.NA}
    rows["not_converged"] = pd.array([counts.get(key, 0) for key in zip(rows["family"], rows["rps"].isna())], dtype="Int64")
    board, _ = tm.compare_families(rows, SPEC)
    count = board.set_index("family")["not_converged"]
    assert not board.set_index("family").loc[["F1", "F5"], "valid"].any()
    assert count.dtype == "Int64" and count[["F1", "F2", "F5"]].tolist() == [2, 0, 0] and count[["F4"]].isna().all()

    stored = json.loads(json.dumps(tm.records(board)))
    found = {row["family"]: row["not_converged"] for row in stored}
    assert (found["F1"], found["F4"]) == (2, None) and isinstance(found["F1"], int)
    tm.print_summary({"leaderboard": stored, "gates": {"checks": [], "info": []}, "covariate_shift_auc": None,
                      "recommended": 1}, [])
    lines = {line.split()[0]: line for line in capsys.readouterr().out.splitlines()}
    assert "2" in lines["F1"].split() and "2.0000" not in lines["F1"] and "<NA>" not in lines["F4"]


def test_leaderboard_leaves_out_families_that_failed(caplog):
    """F4 has no setting that survived the tuning, F5 none that survived the final folds, and one of F6 did."""
    small, large = ({"hidden_layer_sizes": [n], "alpha": 0.1, "max_iter": 50} for n in (32, 64))
    failed = np.where(np.arange(5) == 2, np.nan, 0)
    rows = final_rows([("F1", {}, 0), ("F2", {"C": 1, "l1_ratio": 0}, 0.01),
                       ("F3", {"max_depth": 5, "min_samples_leaf": 1, "max_features": 0.3}, 0.02),
                       ("F5", {"max_depth": 2, "min_child_weight": 1, "reg_lambda": 1, "gamma": 0}, failed),
                       ("F6", small, failed), ("F6", large, 0.03),
                       ("B1", {}, 0.1)])
    with caplog.at_level(logging.WARNING):
        board, pair_diff = tm.compare_families(rows, SPEC)
    board = board.set_index("family")
    assert board["valid"].to_dict() == {"F1": True, "F2": True, "F3": True, "F6": True, "B1": True,
                                        "F4": False, "F5": False, "B0": False, "B2": False}
    assert "tuning" in board.loc["F4", "note"] and "final" in board.loc["F5", "note"]
    assert board.loc[["F1", "F6"], "note"].eq("").all()
    assert board.loc["F6", "setting_id"] == tm.setting_name("F6", large) and board.loc[["F4", "F5"], "rps"].isna().all()
    assert not {"F4", "F5"} & set(pair_diff["a"]) and pair_diff.notna().all(axis=None) and len(pair_diff) == 5 * 4
    assert "F4" in caplog.text and "F5" in caplog.text
    assert [c["family"] for c in tm.choose_candidates(board.reset_index(), pair_diff, False)] == ["F1", "F3", "F2"]


def test_finalists_are_scored_on_the_final_repeats_and_keep_the_predictions(dev, spec):
    rows, proba = tm.score_finalists({"B1": [{}], "F4": [FEW_TREES, FEW_TREES | {"max_depth": 2}]}, spec, dev, [2, 3], jobs=2)
    assert rows.groupby(["family", "setting_id", "repeat"], sort=False).size().tolist() == [5] * 6
    assert set(rows["stage"]) == {"final"}
    assert list(rows) == [*CV_RESULTS_COLUMNS, "failure"] and set(proba) == set(rows["setting_id"])
    by_hand, _ = tm.cv_predict(om.build_model("B1", {}, spec), dev, dev["y"], dev["group_id"], dev["cv_fold_r2"])
    assert proba[tm.setting_name("B1", {})] == pytest.approx(by_hand)           # of repeat 2, the first one given


# ---------------------------------------------------------------- failures that stop the training (stages 6 and 7)

@pytest.fixture
def short_search(monkeypatch, spec):
    """Leave out stages 1 to 5, and try two settings of F4 only."""
    no_tables = dict.fromkeys(tm.DEVELOPMENT_TABLES, pd.DataFrame())
    monkeypatch.setattr(tm, "build_feature_spec", lambda data, jobs, quick: (spec, no_tables))
    monkeypatch.setattr(mc, "SEARCH_BUDGETS", {"F4": 2})
    monkeypatch.setitem(mc.SEARCH_SPACES, "F4", {"max_depth": [2], "min_child_weight": [1, 5], "reg_lambda": [1], "gamma": [0],
                                                 "n_estimators": [5]})


def test_training_stops_when_no_fit_of_a_family_succeeds(dev, short_search, monkeypatch, caplog):
    """XGBoost's error for a senseless setting looks like one for data that allow no fit."""
    monkeypatch.setitem(mc.SEARCH_SPACES, "F4", {"max_depth": [3.0], "min_child_weight": [1, 5]})
    with caplog.at_level(logging.INFO), pytest.raises(SystemExit, match="F4.*max_depth"):
        tm.develop(dev, dev[:0], jobs=2, quick=False)
    assert "stage 6" in caplog.text and "stage 7" not in caplog.text


def test_training_goes_on_when_some_fits_of_a_family_succeed():
    """compare_families leaves such a family out."""
    one_left = np.where(np.arange(5) == 2, 0, np.nan)
    rows = final_rows([("F4", {"max_depth": 2}, np.nan), ("F4", {"max_depth": 3}, one_left), ("F1", {}, one_left), ("B1", {}, 0)])
    assert tm.stop_on_failed_fits(rows) is None
    never = rows.assign(rps=rows["rps"].mask(rows["family"] == "F1"), failure=np.where(rows["family"] == "F1", "no luck", ""))
    with pytest.raises(SystemExit, match="F1.*no luck") as stopped:         # F1 has no tuning: its final folds are all there is
        tm.stop_on_failed_fits(never)
    assert "F4" not in stopped.value.code


def test_f1_that_does_not_converge_never_stops_the_training():
    """A fit that raised an error is another matter: when that happens in every fold, there is a mistake somewhere."""
    rows = final_rows([("F1", {}, np.nan), ("F2", {"C": 1, "l1_ratio": 0}, 0), ("B1", {}, 0)])
    f1 = rows["family"] == "F1"
    unsettled = rows.assign(not_converged=f1.astype("Int64"), failure=np.where(f1, "it did not converge", ""))
    assert tm.stop_on_failed_fits(unsettled) is None
    first = rows.index == rows.index[f1][0]
    mixed = unsettled.assign(not_converged=unsettled["not_converged"].mask(first),
                             failure=unsettled["failure"].mask(first, "no luck"))
    assert tm.stop_on_failed_fits(mixed) is None
    raised = unsettled.assign(not_converged=unsettled["not_converged"].mask(f1), failure=np.where(f1, "no luck", ""))
    with pytest.raises(SystemExit, match="F1 could not be fitted a single time.*no luck"):
        tm.stop_on_failed_fits(raised)


def test_a_baseline_that_does_not_converge_stops_the_training():
    rows = final_rows([("F1", {}, 0), ("B1", {}, np.where(np.arange(5) == 2, np.nan, 0))])
    failed = rows["rps"].isna()
    rows = rows.assign(not_converged=failed.astype("Int64"), failure=np.where(failed, "it did not converge", ""))
    with pytest.raises(SystemExit, match="baseline B1.*repeat 2, fold 2.*did not converge"):
        tm.stop_on_failed_fits(rows)


def test_f2_takes_slot_1_when_f1_never_converges(dev, monkeypatch):
    boosted = {"max_depth": 2, "min_child_weight": 1, "reg_lambda": 1, "gamma": 0}
    rows = final_rows([("F1", {}, np.nan), ("F2", {"C": 1, "l1_ratio": 0}, 0.01), ("F4", boosted, 0), ("F5", boosted, 0.02),
                       *((baseline, {}, 0.1) for baseline in ("B0", "B1", "B2"))])
    f1 = rows["family"] == "F1"
    rows = rows.assign(not_converged=f1.astype("Int64"), failure=np.where(f1, "it did not converge", ""))
    monkeypatch.setattr(tm, "build_feature_spec", lambda *args: (SPEC, {}))
    monkeypatch.setattr(tm, "tune", lambda *args: rows[rows["family"].isin(["F2", "F4", "F5"])])
    monkeypatch.setattr(tm, "score_finalists", lambda *args: (rows, {}))
    choose, chosen = tm.choose_candidates, []

    def choose_and_stop(*args, **kwargs):
        chosen.extend(choose(*args, **kwargs))
        raise SystemExit("far enough")

    monkeypatch.setattr(tm, "choose_candidates", choose_and_stop)
    with pytest.raises(SystemExit, match="far enough"):
        tm.develop(dev, dev[:0], jobs=1, quick=False)
    assert [c["family"] for c in chosen] == ["F2", "F4", "F5"] and "F1 has no valid score" in chosen[0]["reason"]


def test_training_stops_after_stage_7_when_a_baseline_failed(dev, short_search, monkeypatch, caplog):
    fit_model = om.fit_model

    def fragile(model, X, y, groups):
        if tm.needed_columns(model) == [mc.BASELINE_COLUMNS["B1"]] and 3 not in set(X["cv_fold_r3"]):
            raise ValueError("no luck")
        return fit_model(model, X, y, groups)

    monkeypatch.setattr(om, "fit_model", fragile)
    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        tm.develop(dev, dev[:0], jobs=2, quick=False)
    assert all(text in stopped.value.code for text in ("B1", "repeat 3, fold 3", "no luck")) and "B2" not in stopped.value.code
    assert "stage 7" in caplog.text and "stage 8" not in caplog.text


def trees_of(saved):
    """The trees that a fitted XGBoost model grew: a number, or for F5 one per threshold."""
    fitted = saved["model"][-1].estimator_
    counts = [booster.get_booster().num_boosted_rounds() for booster in getattr(fitted, "estimators_", [fitted])]
    return counts if len(counts) > 1 else counts[0]


def test_the_two_final_repeats_are_used_where_they_should_be(dev, model_frame, short_search, monkeypatch):
    """Stages 6 to 12 with repeats 2 and 3, as in a full run. A quick run has one repeat, so it can't mix them up."""
    grow = {"max_depth": [2], "min_child_weight": [1, 5], "reg_lambda": [1], "gamma": [0], "learning_rate": [0.3],
            "n_estimators": [60], "early_stopping_rounds": [5]}
    monkeypatch.setattr(mc, "SEARCH_BUDGETS", {"F4": 2, "F5": 2})
    for family in ("F4", "F5"):
        monkeypatch.setitem(mc.SEARCH_SPACES, family, grow)
    monkeypatch.setattr(mc, "LEARNING_SHARES", (0.5, 1))
    assert mc.FINAL_REPEATS == (2, 3)
    found = tm.develop(dev, model_frame[model_frame["status"] == "score_only"], jobs=4, quick=False)

    y, final, spec = dev["y"].to_numpy(), found["cv_results"].query("stage == 'final'"), found["spec"]
    development = json.loads(json.dumps(found["development"], allow_nan=False))
    curves = pd.DataFrame(development["learning_curves"]).set_index(["slot", "share"])
    count_matters = False
    for candidate in found["candidates"]:
        name, own = f"candidate_{candidate['slot']}", tm.setting_name(candidate["family"], candidate["params"])
        rows = {repeat: final[(final["setting_id"] == own) & (final["repeat"] == repeat)] for repeat in (2, 3)}
        assert [len(r) for r in rows.values()] == [5, 5] and rows[2]["rps"].tolist() != rows[3]["rps"].tolist()

        # The out-of-fold predictions are those that were scored on repeat 2.
        raw = found["oof"].loc[found["oof"]["model"] == name, [f"raw_p{k}" for k in range(4)]].to_numpy()
        by_fold = [mm.rps(y[held_out], raw[held_out]) for held_out in ((dev["cv_fold_r2"] == k).to_numpy() for k in range(5))]
        assert by_fold == pytest.approx(rows[2].sort_values("fold")["rps"].tolist())

        # The temperature is judged on the folds from which these predictions come.
        facts = {repeat: tm.plain(tm.calibrate(raw, y, dev[f"cv_fold_r{repeat}"].to_numpy())[1]) for repeat in (2, 3)}
        assert development["calibration"][name] == facts[2] != facts[3]

        # The learning curves too, with the whole set as it was scored in stage 7.
        assert curves.loc[(candidate["slot"], 1), "rps"] == pytest.approx(rows[2]["rps"].mean())
        half = {repeat: tm.learning_curves([candidate], spec, dev, final, repeat, (0.5,), jobs=2)["rps"][0] for repeat in (2, 3)}
        assert curves.loc[(candidate["slot"], 0.5), "rps"] == pytest.approx(half[2]) and half[2] != pytest.approx(half[3])

        # The number of trees is the median over the folds of both repeats, and the final model has as many.
        if candidate["n_trees"]:
            best = {repeat: np.array(r["best_iteration"].tolist()) + 1 for repeat, r in rows.items()}
            both, first = (np.rint(np.median(trees, axis=0)).tolist() for trees in (np.concatenate([best[2], best[3]]), best[2]))
            assert candidate["n_trees"] == both == trees_of(found["models"][name])
            count_matters |= both != first
    assert count_matters                        # or the last check could not tell one repeat from two


# ---------------------------------------------------------------- the assumption of F1 (stage 8)

@pytest.mark.parametrize("violates, po_violated, po_unknown", [
    ([False, False], False, False), ([False, True], True, False), ([False, None], True, True), ([True, None], True, False),
    ([], False, False)])
def test_f1_passes_only_when_every_row_could_be_checked(dev, monkeypatch, violates, po_violated, po_unknown):
    """A row that could not be estimated has not passed. The last case has no rows: F1 had no valid score."""
    boosted = {"max_depth": 2, "min_child_weight": 1, "reg_lambda": 1, "gamma": 0}
    rows = final_rows([("F1", {}, 0 if violates else np.nan), ("F4", boosted, 0.01),
                       *((baseline, {}, 0.1) for baseline in ("B0", "B1", "B2"))])
    if not violates:            # some folds went well, so the run goes on
        rows.loc[(rows["family"] == "F1") & (rows["fold"] < 3), "rps"] = 0.1
    table = pd.DataFrame({"violates": pd.Series(violates, dtype=object), "estimable": [v is not None for v in violates]})
    monkeypatch.setattr(tm, "build_feature_spec", lambda *args: (SPEC, {}))
    monkeypatch.setattr(tm, "tune", lambda *args: rows[rows["family"] == "F4"])
    monkeypatch.setattr(tm, "score_finalists", lambda *args: (rows, {}))
    monkeypatch.setattr(tm, "odds_check", lambda *args: table)
    asked = []

    def choose(leaderboard, pair_diff, po_violated, po_unknown):
        asked.append((po_violated, po_unknown))
        raise SystemExit("far enough")

    monkeypatch.setattr(tm, "choose_candidates", choose)
    with pytest.raises(SystemExit, match="far enough"):
        tm.develop(dev, dev[:0], jobs=1, quick=False)
    assert asked == [(po_violated, po_unknown)]


def test_odds_check_judges_a_curve_or_category_as_a_whole(dev, spec, monkeypatch, caplog):
    """The table has a row per column of the design matrix; a predictor passes only when all its columns do."""
    seen = {}

    def check(X, y, groups):
        curve, category = (X.columns.str.startswith(f"{name}_") for name in ("slope_p90_deg", "grooming_cat"))
        verdicts = pd.Series(False, index=X.columns, dtype=object)
        verdicts[X.columns[curve][:2]] = [None, True]           # one column violates, another can't be estimated
        verdicts[X.columns[category][1]] = None                 # none violates, one can't be estimated
        seen["columns"] = list(X.columns)
        return pd.DataFrame({"max_gap_se": 1.0, "estimable": verdicts.notna(), "violates": verdicts}, index=X.columns)

    monkeypatch.setattr(om, "proportional_odds_check", check)
    curved = spec["linear"] | {"spline": ["slope_p90_deg"]}
    table = tm.odds_check({"linear": curved}, dev)
    assert table["column"].tolist() == seen["columns"] and list(table)[:2] == ["variable", "column"]
    n_columns = table.groupby("variable").size().to_dict()
    assert n_columns == {"slope_p90_deg": 5, "length_m": 1, "forest_total_pct": 1, "grooming_cat": 4}
    whole = {name: set(own) for name, own in table.groupby("variable")["predictor_violates"]}
    assert whole == {"slope_p90_deg": {True}, "length_m": {False}, "forest_total_pct": {False}, "grooming_cat": {None}}
    rows = json.loads(json.dumps(tm.records(table)))            # None stays apart from False in development.json
    assert [row["predictor_violates"] for row in rows] == table["predictor_violates"].tolist()
    assert [row["violates"] for row in rows].count(None) == 2 and [row["estimable"] for row in rows].count(False) == 2
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "slope_p90_deg, grooming_cat" in warning and "length_m" not in warning


def test_odds_check_is_quiet_when_every_threshold_has_a_best_fit(dev, spec, caplog):
    assert tm.odds_check(spec, dev)["estimable"].all() and not caplog.records


# ---------------------------------------------------------------- calibration (stage 9)

def made_up_probabilities(sharpen, n=4000):
    """Probabilities, the classes drawn from them, and folds. The probabilities are then made too sure by `sharpen`."""
    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(4), size=n)
    y = (rng.random(n)[:, None] > proba.cumsum(axis=1)).sum(axis=1)
    return om.apply_temperature(proba, 1 / sharpen), y, np.arange(n) % 5


def test_calibrate_corrects_a_model_that_is_too_sure():
    proba, y, fold = made_up_probabilities(sharpen=2)
    temperature, facts = tm.calibrate(proba, y, fold)
    assert temperature == pytest.approx(2, abs=0.15) == facts["temperature"] and facts["used"]
    assert max(facts["before"][f"ece_{k}"] for k in range(3)) > 0.03 > max(facts["after"][f"ece_{k}"] for k in range(3))
    assert facts["after"]["log_loss"] < facts["before"]["log_loss"] == pytest.approx(mm.all_metrics(y, proba)["log_loss"])


def test_calibrate_leaves_a_calibrated_model_alone():
    proba, y, fold = made_up_probabilities(sharpen=1)
    temperature, facts = tm.calibrate(proba, y, fold)
    assert temperature is None and not facts["used"] and facts["temperature"] == pytest.approx(1, abs=0.1)
    assert tm.with_temperature(proba, None) is proba
    assert tm.with_temperature(proba, 2.0) == pytest.approx(om.apply_temperature(proba, 2.0))


def test_calibrate_needs_a_gain_on_runs_the_temperature_was_not_fitted_on():
    """Every fold is off in another direction: one temperature for all cannot help, although the errors are large."""
    proba, y, fold = made_up_probabilities(sharpen=1)
    proba = np.where((fold % 2 == 0)[:, None], om.apply_temperature(proba, 0.4), om.apply_temperature(proba, 5))
    worst = max(mm.all_metrics(y, proba)[f"ece_{k}"] for k in range(3))
    temperature, facts = tm.calibrate(proba, y, np.where(fold % 2 == 0, 0, 1))
    assert worst > 0.03 and temperature is None and facts["after"]["log_loss"] > facts["before"]["log_loss"]


# ---------------------------------------------------------------- development figures (stages 10 and 11)

def test_learning_curves_fit_on_a_growing_share_of_the_groups(dev, spec, monkeypatch):
    fitted_on, fit_model = [], om.fit_model

    def spy(model, X, y, groups):
        fitted_on.append(set(X["group_id"]))
        return fit_model(model, X, y, groups)

    candidates = [{"slot": 1, "family": "B1", "params": {}}]
    full = tm.score_config("B1", {}, spec, dev, [2, 3], jobs=1, stage="final")
    monkeypatch.setattr(om, "fit_model", spy)
    curve = tm.learning_curves(candidates, spec, dev, full, repeat=2, shares=(0.25, 0.5, 1), jobs=1)
    assert curve["share"].tolist() == [0.25, 0.5, 1] and (curve["slot"] == 1).all() and (curve["family"] == "B1").all()
    n = dev["group_id"].nunique()
    assert curve["n_groups"].tolist() == [round(n / 4), round(n / 2), n] and curve["n_train"].is_monotonic_increasing
    assert len(fitted_on) == 10                                                 # the whole set was fitted in stage 7 already
    assert all(small <= large for small, large in zip(fitted_on[:5], fitted_on[5:]))
    assert len(set.union(*fitted_on[:5])) == curve["n_groups"][0]
    last = full[full["repeat"] == 2]
    assert curve.loc[2, ["rps", "ar", "train_ar"]].tolist() == pytest.approx(last[["rps", "ar", "train_ar"]].mean().tolist())


def test_fold_numbers_keep_groups_whole(dev):
    fold = tm.fold_numbers(dev["trail_id"], 202)
    assert set(fold) == set(range(5)) and pd.Series(fold).groupby(dev["trail_id"].to_numpy()).nunique().max() == 1
    assert (fold == tm.fold_numbers(dev["trail_id"], 202)).all() and (fold != tm.fold_numbers(dev["trail_id"], 203)).any()


def test_in_resort_cv_holds_out_trails_but_stops_early_on_groups(dev, spec, monkeypatch):
    calls, cv_predict = [], tm.cv_predict

    def spy(model, X, y, groups, folds, label="", fit_on=None):
        calls.append((label, np.asarray(groups), folds))
        return cv_predict(model, X, y, groups, folds, label, fit_on)

    monkeypatch.setattr(tm, "cv_predict", spy)
    entries = {"candidate_1": {"family": "F4", "params": FEW_TREES, "temperature": 1.5},
               "B1": {"family": "B1", "params": {}, "temperature": None}}
    grouped = {name: cv_predict(om.build_model(e["family"], e["params"], spec), dev, dev["y"], dev["group_id"],
                                dev["cv_fold_r2"])[0]
               for name, e in entries.items()}
    result = tm.in_resort_cv(entries, grouped, spec, dev, jobs=1)
    assert set(result) == set(entries) and set(result["B1"]) == {"accuracy", "ar", "rps", "rmse_score"}
    for _, groups, fold in calls:
        assert (groups == dev["group_id"]).all() and (fold == tm.fold_numbers(dev["trail_id"], 202)).all()
        shared = pd.Series(fold).groupby(dev["group_id"].to_numpy()).nunique()
        assert shared.max() == 5                                                # a resort is on both sides
    for name, entry in entries.items():
        proba, _ = cv_predict(om.build_model(entry["family"], entry["params"], spec), dev, dev["y"], dev["group_id"], calls[0][2])
        for metric, facts in result[name].items():
            both = [mm.all_metrics(dev["y"].to_numpy(), tm.with_temperature(p, entry["temperature"]))[metric]
                    for p in (grouped[name], proba)]
            expected = pytest.approx([*both, both[1] - both[0]])
            assert [facts["grouped"], facts["in_resort"], facts["gap"]] == expected, (name, metric)


def test_covariate_shift_tells_whether_the_unrated_runs_look_different(dev, spec):
    rng = np.random.default_rng(1)
    same = rng.random(len(dev)) < 0.3
    assert tm.covariate_shift(spec, dev[~same], dev[same].assign(y=np.nan), FEW_TREES) == pytest.approx(0.5, abs=0.12)
    longer = dev[same].assign(y=np.nan, length_m=lambda d: d["length_m"] + 20_000)
    assert tm.covariate_shift(spec, dev[~same], longer, FEW_TREES) > 0.95


def test_covariate_shift_is_missing_when_a_fold_has_no_unrated_run_to_fit_on(dev, spec, caplog):
    """No unrated run at all, or all of them in one group: the fold with that group is then fitted on rated runs only.

    The warning says which of the two it is.
    """
    one_group = dev["group_id"] == dev["group_id"].iloc[0]
    for score_only, reason in ((dev[:0], "there are no runs without a rating"),
                               (dev[one_group].assign(y=np.nan), f"all {one_group.sum()} runs without a rating are in one fold")):
        caplog.clear()
        assert math.isnan(tm.covariate_shift(spec, dev[~one_group], score_only, FEW_TREES))
        [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert warning.startswith(reason) and "(0)" not in warning


def test_gates_label_what_failed():
    rps = {"F1": 0.100, "F4": 0.080, "F5": 0.0952, "B1": 0.101}
    board_ = board(rps, accuracy=[0.6, 0.76, 0.75, 0.59], ar=[.7, .8, .8, .69], train_ar=[.71, .95, .85, .69],
                   ar_sd=[.01, .02, .03, .04])
    candidates = [{"slot": 1, "family": "F1"}, {"slot": 2, "family": "F4"}, {"slot": 3, "family": "F5"}]
    gates = tm.check_gates(candidates, board_, pairs(rps, 0.003))
    checks = pd.DataFrame(gates["checks"]).set_index(["gate", "slot"])
    slope, leak = (checks.loc[gate] for gate in ("better than the slope rule", "no sign of leakage"))
    assert slope["passed"].tolist() == [False, True, False]             # F5: just under two SE
    assert leak["passed"].tolist() == [True, False, True]
    assert slope.loc[1, "message"] == "no better than the slope rule"
    assert leak.loc[2, "message"] == "possible leakage, review before trusting"
    assert slope.loc[2, "message"] == leak.loc[1, "message"] == "" and leak["value"].tolist() == [0.6, 0.76, 0.75]
    info = pd.DataFrame(gates["info"]).set_index("slot")
    assert info["train_ar_gap"].tolist() == pytest.approx([.01, .15, .05]) and info["ar_sd"].tolist() == [.01, .02, .03]
    assert (info["b1_ar_sd"] == .04).all()


def test_plain_makes_valid_json():
    value = {"a": np.float64(1.5), "b": [np.int64(2), math.nan, (np.nan, True)],
             "c": {"d": None, "e": np.bool_(False), "f": "text"}}
    assert json.loads(json.dumps(tm.plain(value), allow_nan=False)) == {
        "a": 1.5, "b": [2, None, [None, True]], "c": {"d": None, "e": False, "f": "text"}}


# ---------------------------------------------------------------- the whole script

def read_results(folder):
    """development.json and candidates.json of a run. They must be valid JSON, which knows no NaN."""
    def no_constant(name):
        raise AssertionError(f"{name} is not JSON")
    return tuple(json.loads((folder / name).read_text(), parse_constant=no_constant)
                 for name in ("development.json", "candidates.json"))


def test_quick_run_end_to_end(quick_model_dir):
    q = quick_model_dir / "model" / "quick"
    assert (q / "candidates.json").exists() and not (quick_model_dir / "model" / "candidates.json").exists()
    c = json.loads((q / "candidates.json").read_text())
    assert len(c["candidates"]) == 3 and len({x["family"] for x in c["candidates"]}) == 3 and c["openings"] == []
    dev = json.loads((q / "development.json").read_text())
    assert DEVELOPMENT_KEYS <= set(dev)
    oof = pd.read_csv(q / "oof_predictions.csv")
    assert set(oof["model"]) == {"candidate_1", "candidate_2", "candidate_3", "B0", "B1", "B2"}
    assert {"p0", "p3", "raw_p0", "raw_p3", "y", "group_id"} <= set(oof.columns)
    assert sorted(p.name for p in (q / "models").iterdir()) == sorted(MODEL_FILES)
    for name in ("variable_analysis.csv", "binning.json", "correlation.csv", "selection_log.csv", "feature_spec.json",
                 "cv_results.csv"):
        assert (q / name).exists()
    assert dev["recommended"] == c["recommended"] and dev["recommended"] in (1, 2, 3)


def test_quick_run_leaves_out_its_stand_in_test_fold(quick_model_dir, model_frame):
    oof = pd.read_csv(quick_model_dir / "model" / "quick" / "oof_predictions.csv", dtype={"osm_key": str})
    held_out = (set(model_frame.loc[tm.quick_standins(model_frame) != "", "osm_key"])
                | set(model_frame.loc[model_frame["split"] != "dev", "osm_key"]))
    assert not held_out & set(oof["osm_key"])


def test_final_tree_count_comes_from_the_folds(quick_model_dir):
    """Which families are candidates depends on the made-up data; the test of the two final repeats always has boosted ones."""
    q = quick_model_dir / "model" / "quick"
    c = json.loads((q / "candidates.json").read_text())
    assert [x["n_trees"] is not None for x in c["candidates"]] == [x["family"] in ("F4", "F5") for x in c["candidates"]]
    rows = pd.read_csv(q / "cv_results.csv").query("stage == 'final'")
    for x in c["candidates"]:
        if x["n_trees"]:
            own = rows["setting_id"] == tm.setting_name(x["family"], x["params"])
            best = [json.loads(text) for text in rows.loc[own, "best_iteration"].astype(str)]
            assert np.shape(best)[0] == 4 and x["n_trees"] == np.rint(np.median(np.array(best) + 1, axis=0)).tolist()
            assert trees_of(joblib.load(q / "models" / f"candidate_{x['slot']}.joblib")) == x["n_trees"]


def test_quick_run_writes_nothing_outside_its_folder(quick_model_dir):
    model = quick_model_dir / "model"
    assert {f.name for f in quick_model_dir.iterdir()} == {"model"}
    assert {f.name for f in model.iterdir()} == {"quick", "difficulty_model_data.csv", "difficulty_cleaning.json",
                                                 "difficulty_dataset.json"}
    assert not list(model.rglob("tmp_*"))


def test_quick_run_tries_a_quarter_of_the_settings(quick_model_dir):
    rows = pd.read_csv(quick_model_dir / "model" / "quick" / "cv_results.csv")
    assert list(rows) == CV_RESULTS_COLUMNS and set(rows["repeat"]) == {1} and set(rows["fold"]) == {1, 2, 3, 4}
    tuned, final = (rows[rows["stage"] == stage] for stage in ("tune", "final"))
    assert tuned.groupby("family")["setting_id"].nunique().to_dict() == {"F2": 9, "F3": 4, "F4": 5, "F5": 5, "F6": 4}
    assert final.groupby("family")["setting_id"].nunique().to_dict() == (
        dict.fromkeys(["F2", "F3", "F4", "F5", "F6"], 3) | dict.fromkeys(["F1", "B0", "B1", "B2"], 1))
    assert not final.duplicated(["setting_id", "repeat", "fold"]).any() and final["rps"].notna().all()
    for family, own in tuned.groupby("family"):
        best = own.groupby("setting_id")["rps"].mean().nsmallest(3).index
        assert set(final.loc[final["family"] == family, "setting_id"]) == set(best), family
    unsettled = rows.groupby("family")["not_converged"].sum()
    assert unsettled["F2"] > 0 and unsettled.drop("F2").eq(0).all()             # the warning that quick_model_dir ignores
    leaders = pd.DataFrame(read_results(quick_model_dir / "model" / "quick")[0]["leaderboard"]).set_index("setting_id")
    assert final.groupby("setting_id")["not_converged"].sum()[leaders.index].tolist() == leaders["not_converged"].tolist()


def test_out_of_fold_predictions_hold_every_run_once_per_model(quick_model_dir, model_frame):
    q = quick_model_dir / "model" / "quick"
    development, frozen = read_results(q)
    oof = mc.read_table(q / "oof_predictions.csv")
    assert list(oof) == ["osm_key", "group_id", "y", "model", "p0", "p1", "p2", "p3", "raw_p0", "raw_p1", "raw_p2", "raw_p3"]
    train = model_frame[(model_frame["split"] == "dev") & (tm.quick_standins(model_frame) == "")]
    rows = pd.read_csv(q / "cv_results.csv").query("stage == 'final'").groupby("setting_id")["accuracy"].apply(list)
    settings = {f"candidate_{x['slot']}": (x["family"], x["params"], x["temperature"]) for x in frozen["candidates"]}
    settings |= {b: (b, {}, None) for b in ("B0", "B1", "B2")}
    for name, own in oof.groupby("model"):
        family, params, temperature = settings[name]
        assert own["osm_key"].tolist() == train["osm_key"].tolist() and own["y"].tolist() == train["y"].tolist()
        raw, scaled = own[[f"raw_p{k}" for k in range(4)]].to_numpy(), own[[f"p{k}" for k in range(4)]].to_numpy()
        assert raw.sum(axis=1) == pytest.approx(1) and scaled == pytest.approx(tm.with_temperature(raw, temperature))
        right = pd.Series(raw.argmax(axis=1) == train["y"].to_numpy()).groupby(train["cv_fold_r1"].to_numpy()).mean()
        # The very predictions that were scored.
        assert right.tolist() == pytest.approx(rows[tm.setting_name(family, params)])
        grouped = development["in_resort_cv"][name]["rps"]["grouped"]
        assert grouped == pytest.approx(mm.rps(train["y"].to_numpy(), scaled))


def test_saved_models_are_the_frozen_candidates(quick_model_dir, model_frame):
    q = quick_model_dir / "model" / "quick"
    development, frozen = read_results(q)
    spec = json.loads((q / "feature_spec.json").read_text())
    train = mc.read_table(quick_model_dir / "model" / "difficulty_model_data.csv")
    train = train[(train["split"] == "dev") & (tm.quick_standins(train) == "")]
    for name in MODELS:
        saved = joblib.load(q / "models" / (f"{name}.joblib" if name.startswith("c") else f"baseline_{name}.joblib"))
        assert set(saved) == {"model", "temperature", "family", "columns"}
        candidate = next((x for x in frozen["candidates"] if name == f"candidate_{x['slot']}"),
                         {"family": name, "temperature": None})
        assert (saved["family"], saved["temperature"]) == (candidate["family"], candidate["temperature"])
        columns = {"B1": ["slope_p90_deg"], "B2": ["slope_p90_grp_rank"]}.get(name, [])
        if name.startswith("c"):
            columns = spec[mc.FAMILY_LISTS[saved["family"]]]["columns"]
        assert sorted(saved["columns"]) == sorted(columns)
        proba = tm.with_temperature(saved["model"].predict_proba(train[saved["columns"]]), saved["temperature"])
        expected = development["train_metrics"][name]
        assert mm.all_metrics(train["y"].to_numpy(), proba)["rps"] == pytest.approx(expected["rps"], rel=1e-6)
        assert development["converged"][name] is tm.has_converged(saved["model"])
        assert set(expected) == set(mm.METRIC_KEYS) and expected["n"] == len(train)


def test_development_json_holds_the_md5_of_every_model_file(quick_model_dir):
    q = quick_model_dir / "model" / "quick"
    development, _ = read_results(q)
    assert development["model_md5"] == {name: hashlib.md5((q / "models" / name).read_bytes()).hexdigest() for name in MODEL_FILES}


def test_development_json_holds_the_md5_of_the_out_of_fold_predictions(quick_model_dir):
    q = quick_model_dir / "model" / "quick"
    assert read_results(q)[0]["oof_md5"] == hashlib.md5((q / "oof_predictions.csv").read_bytes()).hexdigest()


def test_development_figures_are_complete(quick_model_dir):
    development, frozen = read_results(quick_model_dir / "model" / "quick")
    leaders = pd.DataFrame(development["leaderboard"]).set_index("family")
    assert set(leaders.index) == {*mc.FAMILY_SIMPLICITY, "B0", "B1", "B2"}
    assert (leaders.drop("B0")["rps"].dropna() < leaders.loc["B0", "rps"]).all()            # everything beats the class shares
    n_valid = leaders["valid"].sum()
    assert len(development["pair_diff"]) == n_valid * (n_valid - 1)
    assert set(development["pair_diff"][0]) == {"a", "b", "diff", "se"}
    curves = pd.DataFrame(development["learning_curves"])
    assert curves.groupby("slot")["share"].apply(list).to_dict() == {slot: [0.5, 1] for slot in (1, 2, 3)}
    assert set(development["calibration"]) == {"candidate_1", "candidate_2", "candidate_3"}
    assert 0 <= development["covariate_shift_auc"] <= 1
    for x in frozen["candidates"]:
        used = development["calibration"][f"candidate_{x['slot']}"]
        assert x["temperature"] == (used["temperature"] if used["used"] else None)
        assert set(x) == {"slot", "family", "params", "n_trees", "temperature", "reason"}
        assert tm.setting_name(x["family"], x["params"]) == leaders.loc[x["family"], "setting_id"]
    assert set(development["in_resort_cv"]) == set(development["train_metrics"]) == set(development["converged"]) == set(MODELS)
    assert len(development["gates"]["checks"]) == 6 and len(development["gates"]["info"]) == 3
    po = pd.DataFrame(development["proportional_odds"])
    linear = json.loads((quick_model_dir / "model" / "quick" / "feature_spec.json").read_text())["linear"]
    assert {"variable", "column", "slope_0", "se_2", "max_gap_se", "estimable", "violates", "predictor_violates"} <= set(po)
    assert set(po["variable"]) == set(linear["columns"]) and (po["violates"].isna() == ~po["estimable"]).all()
    cleaning = json.loads((quick_model_dir / "model" / "difficulty_cleaning.json").read_text())
    assert development["splits"] == cleaning["splits"]
    assert {"python", "scikit-learn", "xgboost", "statsmodels"} <= set(development["versions"])
    data = quick_model_dir / "model" / "difficulty_model_data.csv"
    assert development["inputs"]["difficulty_model_data"] == file_signature(data) and development["rules_hash"] == tm.rules_hash()
    assert frozen["data_signature"] == tm.data_signature(mc.read_table(data))


@pytest.fixture
def finished(quick_model_dir, tmp_path):
    """A data folder with a finished run that is not a quick one: the results of the quick run, moved to the real place.

    Its development.json fits the copied dataset, so the run counts as up to date.
    """
    model = tmp_path / "model"
    shutil.copytree(quick_model_dir / "model" / "quick", model)
    for name in ("difficulty_model_data.csv", "difficulty_cleaning.json", "difficulty_dataset.json"):
        shutil.copy(quick_model_dir / "model" / name, model / name)
    edit_json(model / "development.json", inputs={name: file_signature(model / file) for name, file in (
        ("difficulty_model_data", "difficulty_model_data.csv"), ("difficulty_cleaning", "difficulty_cleaning.json"))})
    return tmp_path


def edit_json(path, **changes):
    """Replace some keys of a JSON file."""
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def contents(folder):
    """Every file under a folder with its bytes."""
    return {f.relative_to(folder): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


class Trained(Exception):
    """Raised in place of the training, to see whether it would have started and with what."""


@pytest.fixture
def no_training(monkeypatch):
    """Replace the training by an exception that holds its arguments."""
    def develop(*args):
        raise Trained(*args)
    monkeypatch.setattr(tm, "develop", develop)


def test_main_does_nothing_when_up_to_date(finished, no_training, caplog, capsys):
    before = contents(finished)
    with caplog.at_level(logging.INFO):
        tm.main(["--data-dir", str(finished)])
    assert "up to date" in caplog.text and contents(finished) == before and capsys.readouterr().out == ""
    open_once(finished / "model" / "candidates.json")           # freshness comes before the lock
    tm.main(["--data-dir", str(finished)])


def test_report_prints_the_stored_summary(finished, no_training, capsys):
    before = contents(finished)
    tm.main(["--data-dir", str(finished), "--report"])
    text = capsys.readouterr().out
    development, frozen = read_results(finished / "model")
    assert all(x["reason"] in text for x in frozen["candidates"]) and "B0" in text and contents(finished) == before
    assert f"recommended: candidate {development['recommended']}" in text
    for check in development["gates"]["checks"]:
        assert check["gate"] in text


@pytest.mark.parametrize("change", ["data", "cleaning", "code", "force", "missing model", "other model", "other predictions",
                                    "missing candidates", "other candidates"])
def test_main_trains_when_something_changed(finished, no_training, change):
    model = finished / "model"
    if change == "data":
        mc.read_table(model / "difficulty_model_data.csv")[:-1].to_csv(model / "difficulty_model_data.csv", index=False)
    elif change == "cleaning":
        edit_json(model / "difficulty_cleaning.json", rows=1)
    elif change == "code":
        edit_json(model / "development.json", rules_hash="other")
    elif change == "missing model":
        (model / "models" / "candidate_2.joblib").unlink()
    elif change == "other model":               # evaluate_models.py refuses such a file and says to train again
        shutil.copy(model / "models" / "candidate_2.joblib", model / "models" / "candidate_1.joblib")
    elif change == "other predictions":         # and such a file of out-of-fold predictions too
        pd.read_csv(model / "oof_predictions.csv")[:-1].to_csv(model / "oof_predictions.csv", index=False)
    elif change == "missing candidates":
        (model / "candidates.json").unlink()
    elif change == "other candidates":          # a run that stopped between development.json and the freeze
        edit_json(model / "candidates.json", candidates_md5="other")
    with pytest.raises(Trained):
        tm.main(["--data-dir", str(finished), *(["--force"] if change == "force" else [])])


@pytest.mark.parametrize("flags", [[], ["--force"], ["--quick"], ["--report"], ["--refreeze"]])
@pytest.mark.parametrize("results_fit", [True, False])
def test_main_refuses_a_dataset_cleaned_with_other_rules(finished, no_training, flags, results_fit):
    """Also when the results at hand were made from that very dataset, so that they look up to date."""
    model = finished / "model"
    edit_json(model / "difficulty_cleaning.json", rules_hash="other")
    if results_fit:
        inputs = json.loads((model / "development.json").read_text())["inputs"]
        signature = file_signature(model / "difficulty_cleaning.json")
        edit_json(model / "development.json", inputs=inputs | {"difficulty_cleaning": signature})
    before = contents(finished)
    with pytest.raises(SystemExit, match="Run difficulty_model/clean_dataset.py first"):
        tm.main(["--data-dir", str(finished), *flags])
    assert contents(finished) == before


def test_training_gets_development_runs_only(finished, no_training, model_frame):
    dev = model_frame[model_frame["split"] == "dev"]
    for flags, keys in (["--force"], set(dev["osm_key"])), (["--quick"], set(dev.loc[tm.quick_standins(dev) == "", "osm_key"])):
        with pytest.raises(Trained) as started:
            tm.main(["--data-dir", str(finished), "--jobs", "3", *flags])
        runs, score_only, jobs, quick = started.value.args
        assert set(runs["osm_key"]) == keys and set(score_only["status"]) == {"score_only"}
        assert (jobs, quick) == (3, flags == ["--quick"])
    assert set(runs["cv_fold_r1"]) == {1, 2, 3, 4}


def test_main_respects_the_lock(finished, no_training, monkeypatch, caplog):
    """After the test sets were opened: quiet when only this script changed, an error otherwise, on with --refreeze."""
    path, development = finished / "model" / "candidates.json", finished / "model" / "development.json"
    open_once(path)
    with pytest.raises(SystemExit, match="test set has been opened"):
        tm.main(["--data-dir", str(finished), "--force"])               # nothing changed: no reason to train again
    stored = json.loads(development.read_text())["rules"]
    edit_json(development, rules_hash="other", rules=stored | {"script_md5": "other"})
    before = contents(finished)
    with caplog.at_level(logging.WARNING), pytest.raises(SystemExit) as stopped:
        tm.main(["--data-dir", str(finished)])
    assert stopped.value.code == 0 and "test set has been opened" in caplog.text and contents(finished) == before
    with pytest.raises(Trained):
        tm.main(["--data-dir", str(finished), "--refreeze"])
    with pytest.raises(Trained):
        tm.main(["--data-dir", str(finished), "--quick"])               # has a lock of its own
    for rules in (stored | {"config_hash": "other"}, stored | {"script_md5": "other", "config_hash": "other"}):
        edit_json(development, rules=rules)
        with pytest.raises(SystemExit, match="test set has been opened"):
            tm.main(["--data-dir", str(finished)])
    edit_json(development, rules=stored | {"script_md5": "other"})
    with monkeypatch.context() as edited, pytest.raises(SystemExit, match="test set has been opened"):
        # A module that only the cleaning uses was edited too: no quiet end, and no advice to clean the data again.
        edited.setattr(cd, "rules_hash", lambda: "other")
        tm.main(["--data-dir", str(finished)])
    edit_json(finished / "model" / "difficulty_cleaning.json", rows=1)
    with pytest.raises(SystemExit, match="test set has been opened"):
        tm.main(["--data-dir", str(finished)])


@pytest.fixture
def results(quick_model_dir):
    """What the training of the quick run returned, put together again from its files. Change only a copy."""
    q = quick_model_dir / "model" / "quick"
    development, frozen = read_results(q)
    kept = set(development) - {"splits", "versions", "rules_hash", "rules", "script_md5", "inputs", "candidates_md5", "quick",
                               "started", "finished", "model_md5", "oof_md5"}
    tables = {name: pd.read_csv(q / f"{name}.csv", index_col=0 if name == "correlation" else None)
              for name in ("variable_analysis", "correlation", "selection_log")}
    return {"spec": json.loads((q / "feature_spec.json").read_text()), "cv_results": pd.read_csv(q / "cv_results.csv"),
            "tables": tables | {name: json.loads((q / f"{name}.json").read_text()) for name in ("binning", "binning_base")},
            "oof": mc.read_table(q / "oof_predictions.csv"), "candidates": frozen["candidates"],
            "models": {name: joblib.load(q / tm.model_file(name)) for name in MODELS},
            "development": {key: development[key] for key in kept}}


def test_a_real_run_writes_results_and_the_history(finished, monkeypatch, results, caplog):
    path = finished / "model" / "candidates.json"
    open_once(path)
    first = json.loads(path.read_text())
    swapped = [c | {"reason": "another"} for c in results["candidates"]]
    monkeypatch.setattr(tm, "self_checks", lambda *args: [])                # these are the results of the quick run
    monkeypatch.setattr(tm, "develop", lambda *args: results | {"candidates": swapped})
    before = contents(finished)
    tm.main(["--data-dir", str(finished), "--refreeze", "--force", "--report"])
    assert contents(finished) == before                                     # --report trains, but writes nothing
    tm.main(["--data-dir", str(finished), "--refreeze", "--force"])
    development, frozen = read_results(finished / "model")
    assert frozen["candidates"] == swapped and len(frozen["openings"]) == 1
    assert frozen["refreezes"][0]["replaced_md5"] == first["candidates_md5"]
    assert development["candidates_md5"] == frozen["candidates_md5"] != first["candidates_md5"] and not development["quick"]
    caplog.clear()
    with caplog.at_level(logging.INFO):
        tm.main(["--data-dir", str(finished)])
    assert "up to date" in caplog.text


def test_main_stops_when_the_data_change_while_it_trains(finished, monkeypatch, results):
    data = finished / "model" / "difficulty_model_data.csv"

    def develop(*args):
        mc.read_table(data).assign(length_m=1.0).to_csv(data, index=False)
        return results

    monkeypatch.setattr(tm, "develop", develop)
    monkeypatch.setattr(tm, "self_checks", lambda *args: [])
    before = contents(finished)
    with pytest.raises(SystemExit, match="changed while"):
        tm.main(["--data-dir", str(finished), "--force"])
    after = contents(finished)
    assert {name for name in before if before[name] != after[name]} == {Path("model/difficulty_model_data.csv")}
    assert set(after) == set(before)


def test_main_writes_nothing_when_the_test_sets_were_opened_while_it_trained(finished, monkeypatch, results):
    path, before = finished / "model" / "candidates.json", {}

    def develop(*args):
        open_once(path)
        before.update(contents(finished))
        return results | {"candidates": [c | {"reason": "another"} for c in results["candidates"]], "spec": SPEC}

    monkeypatch.setattr(tm, "develop", develop)
    monkeypatch.setattr(tm, "self_checks", lambda *args: [])
    with pytest.raises(SystemExit, match="test set has been opened"):
        tm.main(["--data-dir", str(finished), "--force"])
    assert contents(finished) == before and len(json.loads(path.read_text())["openings"]) == 1


@pytest.mark.parametrize("name", ["difficulty_model_data.csv", "difficulty_cleaning.json"])
def test_main_needs_the_cleaned_dataset(finished, no_training, name):
    (finished / "model" / name).unlink()
    with pytest.raises(SystemExit, match="clean_dataset.py first"):
        tm.main(["--data-dir", str(finished)])


def test_self_checks_find_what_must_not_be_written(finished, monkeypatch, results, model_frame, capsys):
    train = model_frame[(model_frame["split"] == "dev") & (tm.quick_standins(model_frame) == "")]
    assert tm.self_checks(results, train) == []
    oof, spec = results["oof"], results["spec"]
    stranger = oof.assign(osm_key=oof["osm_key"].mask(oof.index == 0, "w1"))
    unfinished = results["models"] | {
        "B1": results["models"]["B1"] | {"model": om.build_model("B1", {}, {}).fit(train, train["y"])}}
    unfinished["B1"]["model"][-1].converged_ = False
    leaking = spec | {"tree": spec["tree"] | {"columns": [*spec["tree"]["columns"], "lat"]}}
    for broken, message in [({"oof": oof[1:]}, "one prediction"), ({"oof": stranger}, "one prediction"),
                            ({"oof": oof.assign(p0=np.nan)}, "add up"),
                            ({"spec": leaking}, "lat"), ({"models": unfinished}, "B1")]:
        failures = tm.self_checks(results | broken, train)
        assert len(failures) == 1 and message in failures[0]
    monkeypatch.setattr(tm, "develop", lambda *args: results | {"oof": oof[1:]})
    before = contents(finished)
    with pytest.raises(SystemExit, match="nothing written"):
        tm.main(["--data-dir", str(finished), "--quick"])
    assert contents(finished) == before and "SELF-CHECK FAILED" in capsys.readouterr().out
