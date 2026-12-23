"""Tests for train_models.py: cross-validation, the rules that choose between models, and the test lock.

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
                      "rmse_score", "fit_seconds", "best_iteration", "train_ar", "n_train", "n_test"]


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


BASE_RPS = np.array([0.10, 0.11, 0.09, 0.10, 0.10])
JITTER = np.array([0.001, -0.001, 0.001, -0.001, 0.0])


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


# ---------------------------------------------------------------- the three candidates

RPS = {"F1": .130, "F2": .129, "F3": .120, "F4": .110, "F5": .1105, "F6": .125}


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
