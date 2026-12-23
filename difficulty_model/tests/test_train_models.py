"""Tests for train_models.py: choosing predictors, cross-validation, the rules that choose between models, the test lock.

Run with:  python -m pytest difficulty_model/tests
"""

import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.utils._param_validation import InvalidParameterError

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import ordinal_models as om  # noqa: E402
import train_models as tm  # noqa: E402
import variable_analysis as va  # noqa: E402
from conftest import CANDS, SPEC  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")

FEW_TREES = {"n_estimators": 40, "early_stopping_rounds": 5}    # enough where the quality does not matter
CV_RESULTS_COLUMNS = ["family", "setting_id", "params", "stage", "repeat", "fold", "rps", "log_loss", "ar", "accuracy",
                      "rmse_score", "fit_seconds", "best_iteration", "train_ar", "n_train", "n_test"]  # what cv_results.csv must hold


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


def test_score_config_logs_which_fit_failed(dev, spec, monkeypatch, caplog):
    fit_model = om.fit_model

    def fragile(model, X, y, groups):
        if 3 not in set(X["cv_fold_r2"]):
            raise ValueError("no luck")
        return fit_model(model, X, y, groups)

    monkeypatch.setattr(om, "fit_model", fragile)
    with caplog.at_level(logging.WARNING):
        rows = tm.score_config("B1", {}, spec, dev, [1, 2], jobs=2)
    assert rows.loc[rows["rps"].isna(), ["repeat", "fold"]].to_numpy().tolist() == [[2, 3]]
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert all(text in message for text in ("family B1", rows["setting_id"].iloc[0], "repeat 2", "fold 3", "no luck"))


def test_score_config_gives_rows_in_the_layout_of_cv_results(dev, spec):
    params = {"max_depth": np.int64(2), **FEW_TREES}    # a random draw gives numpy numbers
    rows = tm.score_config("F4", params, spec, dev, [2, 3], jobs=2, stage="final")
    assert list(rows.columns) == CV_RESULTS_COLUMNS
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
    assert tm.one_se_pick(forest, rows2, {"max_depth": 1, "max_features": 1}) == "b"        # None is unlimited depth, the most complex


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
    assert tm.choose_candidates(lb, pairs(RPS, 0.0004), po_violated=True)[0]["family"] == "F2"      # F2 better by more than one SE
    assert tm.choose_candidates(lb, pairs(RPS, 0.002), po_violated=True)[0]["family"] == "F1"       # within one SE: keep F1
    assert tm.choose_candidates(lb, pairs(RPS, 0.0004), po_violated=False)[0]["family"] == "F1"     # the assumption holds
    no_f1 = lb.assign(valid=lb["family"] != "F1")
    assert tm.choose_candidates(no_f1, pairs(RPS, 0.002), po_violated=False)[0]["family"] == "F2"
    with pytest.raises(SystemExit, match="three"):
        tm.choose_candidates(lb.assign(valid=lb["family"].isin(["F1", "F4"])), pairs(RPS, 0.002), False)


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
OPTIONAL = mc.BLOCKS["F"] + mc.BLOCKS["G"]                      # predictors that have to earn their place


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
    assert set(spec["linear"]["columns"]) <= set(spec["linear_full"]["columns"]) | set(mc.BLOCKS["F"] + mc.BLOCKS["G"])
    assert {"block_ablation", "permutation_importance", "transforms", "coefficient_stability", "selection_stability"} <= set(tables)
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
    cols = [c for c in mc.ALLOWLIST if c not in mc.BLOCKS["F"] + mc.BLOCKS["G"]]
    spec, _ = va.selection_funnel(dev, dev["y"], cols, allowed=set(cols), expected_sign=mc.EXPECTED_SIGN)
    t = tm.block_ablation(spec, dev, mc.BLOCKS, jobs=4, params=FEW_TREES)
    assert {"A", "B", "F", "G", "X1", "X2", "B_alone"} <= set(t["block"]) and {"diff", "se", "joins"} <= set(t.columns)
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
    assert t["change"].to_dict() == {b: "added" if b in ("F", "G", "X1", "X2", "B_alone") else "removed" for b in t.index}
    assert t.loc["A", "diff"] == pytest.approx(0.01) and t.loc["F", "diff"] == t.loc["X1", "diff"] == pytest.approx(-0.01)
    assert t.loc["D", "se"] == pytest.approx(mm.nadeau_bengio_se(JITTER, 800, 200)) and t.loc["E", "diff"] == 0
    assert t.loc[["A", "D", "H", "F"], "n_columns"].tolist() == [1, 1, 0, 5]
    assert t.index[t["joins"]].tolist() == ["F"]                    # geography helps as much, but may never join


@pytest.mark.parametrize("gain, joins", [(0.9, False), (1.1, True), (-5, False)])
def test_a_block_joins_when_it_helps_by_more_than_one_se(dev, monkeypatch, gain, joins):
    se = mm.nadeau_bengio_se(JITTER, 800, 200)
    pretend_scores(monkeypatch, lambda columns: BASE_RPS - (gain * se + JITTER) * ("ele_top_rel" in columns))
    t = tm.block_ablation(lists(dev, ["slope_p90_deg"]), dev, mc.BLOCKS, jobs=1).set_index("block")
    assert t.loc["G", "joins"] == joins and not t.loc["F", "joins"]


def test_joining_blocks_go_through_the_linear_rules_again(dev):
    spec, funnel = va.selection_funnel(dev, dev["y"], ["slope_p90_deg", "length_m"], {"slope_p90_deg", "length_m"}, mc.EXPECTED_SIGN)
    ablation = pd.DataFrame({"block": ["A", "F", "G", "X1"], "diff": [.1, .001, -.002, -.1], "se": .0005,
                             "joins": [False, False, True, False]})
    both, log = tm.join_blocks(spec, dev, ablation, funnel)
    assert both["tree"]["columns"] == spec["tree"]["columns"] + mc.BLOCKS["G"]
    linear = both["linear_full"]["columns"]
    assert len({"slope_p90_grp_rank", "slope_p90_grp_z"} & set(linear)) <= 1        # they correlate at 0.99
    assert set(linear) <= {"slope_p90_deg", "length_m", *mc.BLOCKS["G"]}
    assert both["tree"]["monotone"] == [c for c in both["tree"]["columns"] if c in mc.MONOTONE_UP]
    assert list(log) == SELECTION_COLUMNS and not log.duplicated(["list", "variable", "stage"]).any()
    joined = log[log["list"] == "both"].set_index("variable")
    assert joined["decision"].to_dict() == dict.fromkeys(mc.BLOCKS["F"], "dropped") | dict.fromkeys(mc.BLOCKS["G"], "kept")
    assert joined.loc["gladed", "reason"].startswith("block join: ") and "0.0020" in joined.loc["ctx_missing", "reason"]
    again = log[log["list"] == "linear"]
    assert set(again.loc[again["decision"] == "kept", "variable"]) == set(linear) and again["stage"].nunique() == 1
    assert again["stage"].iloc[0] != "redundancy" and again.loc[again["decision"] == "dropped", "reason"].ne("").all()


def test_no_block_joins_without_a_reason(dev):
    spec = {"linear_full": va.spec_entry(dev, ["slope_p90_deg"]), "tree": va.spec_entry(dev, ["slope_p90_deg"])}
    ablation = pd.DataFrame({"block": ["F", "G"], "diff": [np.nan, .001], "se": [np.nan, .1], "joins": False})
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
    kept, table = tm.prune_tree_list(lists(data, ["sinuosity", "length_m", "n_parts", "slope_p90_deg", "lift_near_pct"]), data, jobs=2,
                                     params=FEW_TREES)
    pd.testing.assert_frame_equal(data, before)
    assert {"length_m", "slope_p90_deg"} <= set(kept) and len(kept) < 5
    probes = table[table["is_probe"]]
    assert set(probes["variable"]) == set(mc.PROBE_COLUMNS) and len(probes) == 3 and not set(probes["variable"]) & set(mc.ALLOWLIST) and not set(probes["variable"]) & set(kept)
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
    assert steps["variable"].tolist()[:2] == ["slope_p90_deg"] * 2 and steps["decision"].tolist() == ["kept", "dropped", "dropped"]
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
    data = signals(length_m=1, sinuosity=0).assign(grooming_cat=lambda d: np.where(d["y"] > 1, "mogul", np.where(d.index % 2, "classic", "other")))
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
    survival = tm.stability(spec, data, ["G"])[1]       # a block that joined is a candidate, also when none of it is left in the lists
    assert set(survival["variable"]) == set(mc.ALLOWLIST) - set(mc.BLOCKS["F"])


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
    assert own[["coef_fold_2", "coef_fold_4"]].isna().all(axis=None) and own[["coef_fold_0", "coef_fold_1", "coef_fold_3"]].notna().all(axis=None)
    assert (own["n_folds"] == 3).all() and own.loc["length_m", "positive_folds"] == 3
    assert "fold 2" in caplog.text and "no luck" in caplog.text and "fold 4" in caplog.text


def test_transforms_tell_what_is_done_to_each_predictor(dev):
    entry = va.spec_entry(dev, ["length_m", "slope_p90_deg", "rock_inside_pct", "forest_total_pct", "grooming_cat"], ["rock_inside_pct"])
    t = tm.transforms_table({"linear": entry | {"spline": ["slope_p90_deg"]}, "tree": entry | {"indicator": []}}, dev)
    linear, tree = (t[t["list"] == name].set_index("variable") for name in ("linear", "tree"))
    assert linear.index.tolist() == tree.index.tolist() == entry["columns"]
    for c in ("length_m", "slope_p90_deg", "forest_total_pct"):
        assert linear.loc[c, ["lower_cap", "upper_cap"]].tolist() == pytest.approx(np.percentile(dev[c], mc.CLIP_PERCENTILES).tolist())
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


def test_build_feature_spec_takes_in_a_block_that_helps():
    """A full run (not a quick one) on runs whose rating depends on two OSM tags as well: block F joins, G does not."""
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
    assert set(mc.BLOCKS["F"]) <= set(again["variable"]) and not set(mc.BLOCKS["G"]) & set(again["variable"])
    assert again.loc[again["decision"] == "kept", "variable"].tolist() == spec["linear_full"]["columns"]
    assert log.loc[log["stage"] == "spline", "variable"].tolist() == spec["linear"]["columns"]
    survival = tables["selection_stability"].set_index("variable")
    assert set(survival.index) == set(mc.ALLOWLIST) - set(mc.BLOCKS["G"]) and survival.loc["gladed", "tree_folds"] == 5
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
    content["openings"].append({"candidates_md5": content["candidates_md5"], "opened_at": "2027-01-01", "completed_at": "2027-01-01"})
    path.write_text(json.dumps(content))


def test_lock_refuses_then_refreeze_keeps_the_history(frozen):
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


def test_lock_stops_quietly_when_only_the_code_changed(frozen, caplog):
    _, p = frozen
    open_once(p)
    with caplog.at_level(logging.WARNING), pytest.raises(SystemExit) as stopped:
        tm.check_lock(p, refreeze=False, rules_changed_only=True)
    assert stopped.value.code == 0 and "test set has been opened" in caplog.text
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
    assert all(changed(first, c, "other" if c == "grooming_cat" else -1) for c in ("grooming_cat", mc.ALLOWLIST[0], mc.ALLOWLIST[-1]))
    assert changed(first, "slope_p90_deg", np.nan) and changed(first, "status", "dropped")
    assert not changed(scored, "slope_p90_deg", -1) and not changed(first, "name", "New name")


# ---------------------------------------------------------------- quick mode

def test_quick_standins_never_touch_the_real_test_sets(model_frame):
    q = tm.quick_standins(model_frame)
    assert set(q) == {"out", "in", ""} and q.equals(tm.quick_standins(model_frame))
    assert (model_frame.loc[q != "", "split"] == "dev").all() and (model_frame.loc[q == "out", "cv_fold_r1"] == 0).all()
    dev = model_frame["split"] == "dev"
    assert q[dev].groupby(model_frame.loc[dev, "trail_id"]).nunique().max() == 1    # a trail is never half held out, half trained on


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
