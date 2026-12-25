"""Tests of evaluate_models.py: the test lock, scoring the test runs, what is worked out from the scores, and refits.

    python -m pytest difficulty_model/tests/test_evaluate_models.py
"""

import json
import logging
import re
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from scipy.special import softmax
from scipy.stats import binomtest, f_oneway
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import clean_dataset as cd  # noqa: E402
import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402
import ordinal_models as om  # noqa: E402
import train_models as tm  # noqa: E402
from conftest import BASE, CANDS, SPEC  # noqa: E402

MODELS = ["candidate_1", "candidate_2", "candidate_3", "B0", "B1", "B2"]    # the models of every table with one part per model
PROBA, RAW = [f"p{k}" for k in range(4)], [f"raw_p{k}" for k in range(4)]       # probability columns of the prediction files
PREDICTION_COLUMNS = ["osm_key", "group_id", "y", "model", "test_set", *PROBA, *RAW]    # columns of test_predictions.csv
CORE_KEYS = {"overall", "intervals", "per_class", "confusion", "deciles", "curves", "paired", "vs_baselines", "mcnemar",
             "agreement", "calibration", "in_vs_out"}                           # results of evaluate in metrics.json
METRICS_KEYS = CORE_KEYS | {"stability", "psi", "interpretation", "group_bias", "merge_check", "score_only",
                            "largest_group_effect", "rules_hash", "candidates_md5"}     # all the plan asks for
OUTPUTS = ["test_predictions.csv", "predictions_all_runs.csv", "metrics.json", "bootstrap.csv", "segments.csv", "sensitivity.csv",
           "difficulty_model_errors.csv", "difficulty_model_errors.html"]       # everything evaluate_models.py writes


def edit_json(path, **changes):
    """Replace some keys of a JSON file."""
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def read_metrics(folder):
    """metrics.json of a run. It must be valid JSON, which knows no NaN."""
    def no_constant(name):
        raise AssertionError(f"{name} is not JSON")
    return json.loads((folder / "metrics.json").read_text(), parse_constant=no_constant)


def contents(folder):
    """Every file under a folder with its bytes."""
    return {str(f.relative_to(folder)): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


# ---------------------------------------------------------------- the test lock

@pytest.fixture
def frozen(tmp_path, model_frame):
    """A dataset and a candidates.json frozen on it: a (data path, candidates path) tuple."""
    data, path = tmp_path / "data.csv", tmp_path / "candidates.json"
    model_frame.to_csv(data, index=False)
    tm.freeze(CANDS, SPEC, path, data)
    return data, path


def openings(path):
    """The looks at the test sets that candidates.json has on record."""
    return json.loads(path.read_text())["openings"]


def test_open_test_counts_reuses_and_checks(frozen):
    data, p = frozen
    assert ev.open_test(p, data)["test_evaluations"] == 1
    assert ev.open_test(p, data)["test_evaluations"] == 1           # crashed before completing: same opening reused
    ev.complete_opening(p)
    assert ev.open_test(p, data)["test_evaluations"] == 2           # a second real look is counted
    before = p.read_text()
    edit_json(p, config_hash="other")
    with pytest.raises(SystemExit, match="configuration changed"):
        ev.open_test(p, data)
    assert openings(p) == json.loads(before)["openings"]


def test_open_test_refuses_changed_data(frozen, model_frame):
    data, p = frozen
    moved = model_frame.copy()
    group = moved.loc[moved["split"] == "dev", "group_id"].iloc[0]
    moved.loc[(moved["group_id"] == group) & (moved["status"] == "model"), "split"] = "test"
    moved.to_csv(data, index=False)
    with pytest.raises(SystemExit, match="modeling data changed"):
        ev.open_test(p, data)
    assert openings(p) == []


def test_an_opening_is_recorded_in_full(frozen):
    data, p = frozen
    first = json.loads(p.read_text())
    returned = ev.open_test(p, data)
    stored = json.loads(p.read_text())
    assert stored == first | {"openings": [{"candidates_md5": first["candidates_md5"],
                                            "opened_at": stored["openings"][0]["opened_at"], "completed_at": None}]}
    assert returned == stored | {"test_evaluations": 1}
    ev.complete_opening(p)
    [opening] = openings(p)
    assert opening["completed_at"] >= opening["opened_at"] and opening["candidates_md5"] == first["candidates_md5"]


def test_new_candidates_never_reuse_an_unfinished_opening(frozen):
    data, p = frozen
    ev.open_test(p, data)
    tm.freeze(CANDS[::-1], SPEC, p, data, refreeze=True)
    assert ev.open_test(p, data)["test_evaluations"] == 2
    assert len({o["candidates_md5"] for o in openings(p)}) == 2


# ---------------------------------------------------------------- runs and predictions

def test_test_set_labels(model_frame):
    t = ev.test_set_labels(model_frame, quick=False)
    assert ((t == "out") == (model_frame["split"] == "test")).all() and ((t == "in") == (model_frame["split"] == "test_in")).all()
    assert set(t) == {"out", "in", ""}
    assert ev.test_set_labels(model_frame, quick=True).equals(tm.quick_standins(model_frame))


def test_load_runs_leaves_out_dropped_runs_and_in_a_quick_run_the_test_sets(tmp_path, model_frame):
    data = tmp_path / "data.csv"
    status = model_frame["status"].mask(model_frame.index < 5, "dropped")
    model_frame.assign(status=status, split=model_frame["split"].mask(status == "dropped")).to_csv(data, index=False)
    runs, quick = ev.load_runs(data, quick=False), ev.load_runs(data, quick=True)
    assert runs["osm_key"].tolist() == model_frame["osm_key"].tolist()[5:] and set(runs["test_set"]) == {"out", "in", ""}
    assert set(quick["split"].dropna()) == {"dev"} and set(quick["status"]) == {"model", "score_only"}
    assert set(quick["osm_key"]) == set(runs.loc[~runs["split"].isin(["test", "test_in"]), "osm_key"])


class Fixed:
    """A model that gives every run the probabilities in its columns q0 to q3."""

    classes_ = np.arange(4)

    def predict_proba(self, X):
        return X[["q0", "q1", "q2", "q3"]].to_numpy()


@pytest.fixture
def small():
    """A (frame, models) tuple: seven runs with their probabilities, and models that give just these."""
    proba = softmax(np.random.default_rng(0).normal(size=(7, 4)), axis=1)
    frame = pd.DataFrame({
        "osm_key": [f"w{i}" for i in range(7)], "feature_id": [f"f{i}" for i in range(7)], "group_id": list("aabbccd"),
        "status": ["model"] * 6 + ["score_only"], "split": ["dev", "dev", "test", "test_in", "test", "dev", np.nan],
        "test_set": ["", "", "out", "in", "out", "", ""], "y": [0, 1, 2, 3, 0, 1, np.nan],
        **{f"q{k}": proba[:, k] for k in range(4)}})
    return frame, {name: {"model": Fixed(), "temperature": 2.0 if name == "candidate_1" else None} for name in MODELS}


def test_score_models_gives_the_layout_of_test_predictions(small):
    frame, models = small
    table = ev.score_models(models, frame, frame["test_set"])
    assert list(table) == PREDICTION_COLUMNS and table["model"].tolist() == np.repeat(MODELS, 3).tolist()
    expected = frame.iloc[[2, 3, 4]]
    raw = expected[["q0", "q1", "q2", "q3"]].to_numpy()
    for name, own in table.groupby("model"):
        assert own["osm_key"].tolist() == ["w2", "w3", "w4"] and own["test_set"].tolist() == ["out", "in", "out"]
        assert own["y"].tolist() == [2, 3, 0] and own["y"].dtype == int and own["group_id"].tolist() == ["b", "b", "c"]
        assert own[RAW].to_numpy() == pytest.approx(raw)
        assert own[PROBA].to_numpy() == pytest.approx(tm.with_temperature(raw, 2.0 if name == "candidate_1" else None))


def test_all_runs_predictions_mix_out_of_fold_and_final_ones(small):
    frame, models = small
    dev = frame.iloc[[5, 1, 0]]             # another order than in the frame
    oof = pd.concat([dev[["osm_key"]].assign(model=name, **dict(zip(PROBA, (0.1, 0.2, 0.3, 0.4)))) for name in MODELS])
    table = ev.all_runs_predictions(frame, models, oof)
    assert list(table) == ["osm_key", "feature_id", "status", "split", "prediction_type",
                           *(f"candidate_{slot}_{what}" for slot in (1, 2, 3) for what in (*PROBA, "class", "score"))]
    assert table["osm_key"].tolist() == frame["osm_key"].tolist() and table["split"].equals(frame["split"])
    assert table["prediction_type"].tolist() == ["oof", "oof", "final", "final", "final", "oof", "final"]
    raw, final = frame[["q0", "q1", "q2", "q3"]].to_numpy(), (table["prediction_type"] == "final").to_numpy()
    for slot, temperature in ((1, 2.0), (2, None)):
        own = table[[f"candidate_{slot}_p{k}" for k in range(4)]].to_numpy()
        assert own[final] == pytest.approx(tm.with_temperature(raw, temperature)[final])
        assert own[~final] == pytest.approx(np.tile([0.1, 0.2, 0.3, 0.4], (3, 1)))
        assert table[f"candidate_{slot}_class"].tolist() == own.argmax(axis=1).tolist()
        assert table[f"candidate_{slot}_score"].to_numpy() == pytest.approx(own @ np.arange(4))


def test_a_development_run_without_out_of_fold_prediction_is_an_error(small):
    frame, models = small
    oof = pd.concat([frame.iloc[:2][["osm_key"]].assign(model=name, **dict.fromkeys(PROBA, 0.25)) for name in MODELS])
    with pytest.raises(ValueError, match="1 of 7 rows have a missing probability"):
        ev.all_runs_predictions(frame, models, oof)


def test_checks_find_predictions_that_do_not_fit_the_dataset(small):
    frame, models = small
    good = ev.score_models(models, frame, frame["test_set"])
    assert ev.prediction_checks(good, frame) == []
    first = good.index == 0
    other_order = pd.concat([good.iloc[[1, 0]], good.iloc[2:]])
    for broken, message in [(good[~first], "one prediction"),
                            (good.assign(osm_key=good["osm_key"].mask(first, "w0")), "one prediction"),
                            (good[good["model"] != "B2"], "B2"), (other_order, "same order"),
                            (good.assign(y=good["y"].mask(first, 3)), "ratings"), (good.assign(test_set="out"), "ratings"),
                            (good.assign(p1=good["p1"].mask(first)), "add up"), (good.assign(p1=good["p1"] + 0.1), "add up")]:
        failures = ev.prediction_checks(broken, frame)
        assert failures and any(message in failure for failure in failures), message


def test_checks_name_every_model_that_no_longer_gives_the_stored_predictions(small):
    frame, models = small
    oof = pd.concat([frame.iloc[[0, 1, 5]][["osm_key"]].assign(model=name, **dict.fromkeys(PROBA, 0.25)) for name in MODELS])
    stored, all_runs = ev.score_models(models, frame, frame["test_set"]), ev.all_runs_predictions(frame, models, oof)
    assert ev.all_runs_checks(all_runs, stored, models, frame, changed=True) == []
    for name in MODELS:                 # the baselines too, which are not in predictions_all_runs.csv
        own = stored["model"] == name
        other = stored.assign(p0=stored["p0"].mask(own, stored["p1"]), p1=stored["p1"].mask(own, stored["p0"]))
        [failure] = ev.all_runs_checks(all_runs, other, models, frame, changed=False)
        assert [m for m in MODELS if m in failure] == [name] and "Restore the model files" in failure
        assert "model_config.py" not in failure
        [failure] = ev.all_runs_checks(all_runs, other, models, frame, changed=True)
        assert "model_config.py" in failure and "LOGIT_CLIP" in failure


@pytest.mark.parametrize("gap, failures", [(9e-6, 1), (2e-6, 1), (5e-7, 0)])
def test_stored_predictions_may_be_off_by_a_millionth_however_large_they_are(small, gap, failures):
    """A tolerance that grows with the value would let 9e-6 pass at a probability of 0.9."""
    frame, _ = small
    frame = frame.assign(q0=0.9, q1=0.05, q2=0.03, q3=0.02)
    models = {name: {"model": Fixed(), "temperature": None} for name in MODELS}
    oof = pd.concat([frame.iloc[[0, 1, 5]][["osm_key"]].assign(model=name, **dict.fromkeys(PROBA, 0.25)) for name in MODELS])
    stored, all_runs = ev.score_models(models, frame, frame["test_set"]), ev.all_runs_predictions(frame, models, oof)
    assert ev.all_runs_checks(all_runs, stored, models, frame, changed=False) == []
    off = stored.assign(p0=stored["p0"].mask(stored["model"] == "candidate_2", stored["p0"] + gap))
    assert len(ev.all_runs_checks(all_runs, off, models, frame, changed=False)) == failures


# ---------------------------------------------------------------- what is worked out from the predictions

@pytest.fixture(scope="module")
def predictions():
    """A made-up test_predictions.csv: better and worse models, candidate_1 with a temperature, 24 groups."""
    rng = np.random.default_rng(1)
    y, tables = rng.integers(0, 4, 480), []
    runs = pd.DataFrame({"osm_key": [f"w{i}" for i in range(480)], "group_id": [f"g{i % 24}" for i in range(480)], "y": y})
    runs["test_set"] = np.where(np.arange(480) % 24 < 14, "out", "in")
    for name, noise in zip(MODELS, (0.6, 0.65, 0.9, None, 1.2, 2)):
        raw = np.tile([0.2, 0.3, 0.3, 0.2], (480, 1)) if noise is None else softmax(
            -(np.arange(4) - (y + rng.normal(0, noise, 480))[:, None]) ** 2, axis=1)
        own = runs.assign(model=name)
        own[PROBA], own[RAW] = tm.with_temperature(raw, 1.5 if name == "candidate_1" else None), raw
        tables.append(own)
    return pd.concat(tables, ignore_index=True)[PREDICTION_COLUMNS]


@pytest.fixture(scope="module")
def evaluated(predictions):
    """The (metrics, bootstrap) tuple of evaluate for these predictions."""
    return ev.evaluate(predictions, draws=60, jobs=2)


def bootstrap_frame(draws=200, **models):
    """A bootstrap table with one row per draw and model, from the RPS of each model."""
    return pd.concat([pd.DataFrame({"draw": range(draws), "model": name, "rps": rps}) for name, rps in models.items()],
                     ignore_index=True)


def test_paired_differences_use_shared_draws():
    rps = np.random.default_rng(0).normal(0.1, 0.02, 200)       # varies far more between draws than the models differ
    b = bootstrap_frame(a=rps, b=rps + 0.01).sample(frac=1, random_state=0)
    b = b.sort_values("model", kind="stable")
    d = ev.paired_differences(b, ["rps"]).iloc[0]
    assert d["mean_diff"] == pytest.approx(-0.01) and d["distinguishable"] and d["p_holm"] <= 0.05
    assert (d["a"], d["b"], d["metric"]) == ("a", "b", "rps") and d["low"] == pytest.approx(-0.01) == d["high"]


def test_paired_differences_give_p_values_and_correct_them():
    level = np.zeros(199)
    nine, twenty = (np.where(np.arange(199) < n, -1.0, 1.0) for n in (9, 20))       # draws in which the first model is lower
    table = ev.paired_differences(bootstrap_frame(199, a=level, b=-nine, c=-twenty), ["rps"]).set_index(["a", "b"])
    assert table.loc[("a", "b"), "p_value"] == pytest.approx(2 * 10 / 200)
    assert table.loc[("a", "c"), "p_value"] == pytest.approx(2 * 21 / 200)
    # b and c are equal in all draws but eleven.
    assert table.loc[("b", "c"), "p_value"] == pytest.approx(1)
    assert table["p_holm"].tolist() == pytest.approx([3 * 0.1, 2 * 0.21, 1])     # Holm: the smallest times 3, the next times 2
    assert not table["distinguishable"].any()


def test_p_values_are_corrected_within_each_metric():
    """The other metrics must not make the comparisons of the RPS stricter."""
    draws = bootstrap_frame(199, a=np.zeros(199), b=np.where(np.arange(199) < 9, 1.0, -1.0),
                            c=np.where(np.arange(199) < 20, 1.0, -1.0))
    alone = ev.paired_differences(draws, ["rps"])["p_holm"].tolist()
    table = ev.paired_differences(draws.assign(ar=draws["rps"], qwk=draws["rps"]), ["rps", "ar", "qwk"])
    assert alone == pytest.approx([0.3, 0.42, 1])
    assert table["metric"].tolist() == ["rps"] * 3 + ["ar"] * 3 + ["qwk"] * 3 and table["p_holm"].tolist() == alone * 3


def test_paired_differences_of_equal_models_and_missing_values():
    rps = np.linspace(0.1, 0.2, 200)
    same = ev.paired_differences(bootstrap_frame(a=rps, b=rps), ["rps"]).iloc[0]
    assert same["mean_diff"] == 0 and same["p_value"] == 1 and not same["distinguishable"]
    gappy = ev.paired_differences(bootstrap_frame(a=rps, b=rps + 0.01, c=np.nan), ["rps"])
    assert gappy["p_value"].notna().tolist() == [True, False, False] and gappy["distinguishable"].tolist() == [True, False, False]
    assert gappy["p_holm"].iloc[0] == gappy["p_value"].iloc[0]           # the two that say nothing are not counted


def test_in_vs_out_compares_the_two_test_sets():
    rng = np.random.default_rng(0)
    draws = pd.DataFrame({"draw": np.tile(np.arange(300), 2), "test_set": np.repeat(["out", "in"], 300), "model": "m"})
    draws[list(mm.HEADLINE_METRICS)] = rng.normal(size=(600, len(mm.HEADLINE_METRICS)))
    overall = {name: {"m": dict.fromkeys(mm.HEADLINE_METRICS, value) | {"mcc": 9}}
               for name, value in (("out", 0.6), ("in", 0.65))}
    found = ev.in_vs_out(draws.sample(frac=1, random_state=0), overall)
    assert set(found) == {"m"} and set(found["m"]) == set(mm.HEADLINE_METRICS)
    row = found["m"]["accuracy"]
    assert row["out"] == 0.6 and row["in"] == 0.65 and row["diff"] == pytest.approx(0.05)
    gaps = draws.loc[300:, "accuracy"].to_numpy() - draws.loc[:299, "accuracy"].to_numpy()
    assert (row["low"], row["high"]) == pytest.approx(tuple(np.percentile(gaps, [2.5, 97.5])))


def test_evaluate_works_out_both_test_sets(predictions, evaluated):
    metrics, bootstrap = evaluated
    assert CORE_KEYS <= set(metrics) and json.loads(json.dumps(metrics, allow_nan=False)) == metrics
    for key in CORE_KEYS - {"in_vs_out"}:
        assert set(metrics[key]) == {"out", "in"}, key
    assert list(bootstrap) == ["test_set", "draw", "model", *mm.HEADLINE_METRICS] and len(bootstrap) == 2 * 60 * 6
    for test_set, rows in predictions.groupby("test_set"):
        y = rows.loc[rows["model"] == "B0", "y"].to_numpy()
        for name in MODELS:
            proba = rows.loc[rows["model"] == name, PROBA].to_numpy()
            assert metrics["overall"][test_set][name] == pytest.approx(tm.plain(mm.all_metrics(y, proba)))
            assert metrics["confusion"][test_set][name] == mm.confusion(y, proba).tolist()
            support = [row["support"] for row in metrics["per_class"][test_set][name]]
            assert support == np.bincount(y, minlength=4).tolist()
            assert support == np.sum(metrics["confusion"][test_set][name], axis=1).tolist()
            for metric in mm.HEADLINE_METRICS:
                interval, value = metrics["intervals"][test_set][name][metric], metrics["overall"][test_set][name][metric]
                assert interval["low"] <= value <= interval["high"]
        assert [(r["a"], r["b"]) for r in metrics["paired"][test_set] if r["metric"] == "ar"] == [
            ("candidate_1", "candidate_2"), ("candidate_1", "candidate_3"), ("candidate_2", "candidate_3")]
        assert {r["metric"] for r in metrics["paired"][test_set]} == set(mm.HEADLINE_METRICS)


def test_paired_results_say_which_comparisons_count(evaluated):
    metrics, _ = evaluated
    for rows in metrics["paired"].values():
        for _, own in pd.DataFrame(rows).groupby("metric"):         # Holm: the smallest of three times 3
            assert len(own) == 3 and own["p_holm"].min() == pytest.approx(min(1, 3 * own["p_value"].min()))
    assert "RPS" in metrics["notes"]["paired"] and "descriptive" in metrics["notes"]["paired"]


def test_baseline_differences_by_hand():
    """Three draws in which the candidate is better than B1 by 0.10, 0.08 and 0.09, and as good as B2."""
    draws = {"candidate_1": [0.10, 0.12, 0.14], "candidate_2": [0.20, 0.20, 0.23], "candidate_3": [0.20, 0.20, 0.23],
             "B0": [9, 9, 9], "B1": [0.20, 0.20, 0.23], "B2": [0.10, 0.12, 0.14]}
    table = ev.baseline_differences(bootstrap_frame(3, **draws).sample(frac=1, random_state=0), ["rps"])
    assert list(table) == ["a", "b", "metric", "mean_diff", "low", "high"] and (table["metric"] == "rps").all()
    table = table.set_index(["a", "b"])
    assert set(table.index) == {(f"candidate_{i}", b) for i in (1, 2, 3) for b in ("B1", "B2")}
    # The interval runs from 2.5% to 97.5% of the way between the ordered differences -0.10, -0.09 and -0.08.
    assert table.loc[("candidate_1", "B1"), ["mean_diff", "low", "high"]].tolist() == pytest.approx([-0.09, -0.0995, -0.0805])
    assert table.loc[("candidate_1", "B2"), ["mean_diff", "low", "high"]].tolist() == pytest.approx([0, 0, 0])
    assert table.loc[("candidate_2", "B1"), "mean_diff"] == pytest.approx(0)


def test_candidates_are_compared_with_the_simple_rules_on_both_test_sets(evaluated):
    metrics, bootstrap = evaluated
    for test_set, rows in metrics["vs_baselines"].items():
        assert len(rows) == 3 * 2 * len(mm.HEADLINE_METRICS)
        draws = bootstrap[bootstrap["test_set"] == test_set].set_index(["model", "draw"])
        for row in rows:
            diffs = (draws.loc[row["a"], row["metric"]] - draws.loc[row["b"], row["metric"]]).to_numpy()
            expected = [diffs.mean(), *np.percentile(diffs, [2.5, 97.5])]
            assert [row["mean_diff"], row["low"], row["high"]] == pytest.approx(expected)
        [better] = [r for r in rows if (r["a"], r["b"], r["metric"]) == ("candidate_1", "B1", "rps")]
        assert better["high"] < 0
        assert {r["b"] for r in metrics["paired"][test_set]} <= set(MODELS[:3])         # they are not among the corrected ones
    note = metrics["notes"]["vs_baselines"]
    assert "not corrected" in note and "cross-validation" in note and f"{mc.GATE_SE} standard errors" in note


def test_the_two_test_sets_are_drawn_independently(predictions, evaluated):
    """With one seed for both, a draw of one set would go with the like draw of the other, and in_vs_out would be off."""
    _, bootstrap = evaluated
    for test_set, rows in predictions.groupby("test_set"):
        own = rows[rows["model"] == "B1"]
        expected = mm.group_bootstrap(own["y"].to_numpy(), {"B1": own[PROBA].to_numpy()}, own["group_id"], 60,
                                      mc.BOOTSTRAP_SEEDS[test_set])
        assert bootstrap.query("test_set == @test_set and model == 'B1'")["ar"].tolist() == expected["ar"].tolist()
    assert mc.BOOTSTRAP_SEEDS["out"] != mc.BOOTSTRAP_SEEDS["in"]


def test_deciles_keep_whether_they_rise(evaluated):
    metrics, _ = evaluated
    table = metrics["deciles"]["out"]["candidate_1"]
    means = [row["mean_true_class"] for row in table["rows"]]
    assert [row["decile"] for row in table["rows"]] == list(range(1, 11)) and sum(row["n"] for row in table["rows"]) == 280
    assert table["monotone"] is (means == sorted(means))
    assert len(metrics["deciles"]["out"]["B0"]["rows"]) == 1             # equal scores share a decile


def test_curves_have_a_point_list_per_threshold(predictions, evaluated):
    metrics, _ = evaluated
    rows = predictions.query("test_set == 'in' and model == 'candidate_2'")
    harder, score = rows["y"].to_numpy() > 1, mm.exceedance(rows[PROBA].to_numpy())[:, 1]
    curves = metrics["curves"]["in"]["candidate_2"]
    assert [c["threshold"] for c in curves] == [0, 1, 2]
    for kind, points in (("roc", mm.roc_points), ("cap", mm.cap_curve)):
        x, y = points(harder, score)
        assert curves[1][kind] == {"x": x.tolist(), "y": y.tolist()} and len(x) <= mc.CURVE_POINTS


def test_mcnemar_counts_the_runs_only_one_model_got_right(predictions, evaluated):
    metrics, _ = evaluated
    rows = predictions[predictions["test_set"] == "out"]
    by_model = {name: rows[rows["model"] == name] for name in MODELS[:3]}
    right = {name: own[PROBA].to_numpy().argmax(axis=1) == own["y"].to_numpy() for name, own in by_model.items()}
    table = {(r["a"], r["b"]): r for r in metrics["mcnemar"]["out"]}
    assert set(table) == {("candidate_1", "candidate_2"), ("candidate_1", "candidate_3"), ("candidate_2", "candidate_3")}
    r, a, b = table[("candidate_1", "candidate_3")], right["candidate_1"], right["candidate_3"]
    counts = tuple(r[key] for key in ("both_right", "only_a_right", "only_b_right", "both_wrong"))
    assert counts == ((a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum())
    assert r["p_value"] == pytest.approx(binomtest(int((a & ~b).sum()), int((a != b).sum())).pvalue)
    assert "alike" in metrics["notes"]["mcnemar"]


def test_agreement_is_the_share_of_runs_given_the_same_class(predictions, evaluated):
    metrics, _ = evaluated
    rows = predictions[predictions["test_set"] == "in"]
    hard = {name: rows.loc[rows["model"] == name, PROBA].to_numpy().argmax(axis=1) for name in MODELS[:3]}
    matrix = metrics["agreement"]["in"]
    assert list(matrix) == list(matrix["candidate_1"]) == MODELS[:3]
    for a in hard:
        for b in hard:
            assert matrix[a][b] == pytest.approx(np.mean(hard[a] == hard[b]))


def test_calibration_points_are_the_bins_behind_the_ece(predictions, evaluated):
    metrics, _ = evaluated
    rows = predictions.query("test_set == 'out' and model == 'candidate_1'")
    y = rows["y"].to_numpy()
    for kind, columns in (("scaled", PROBA), ("raw", RAW)):
        proba, found = rows[columns].to_numpy(), metrics["calibration"]["out"]["candidate_1"][kind]
        for k, part in enumerate(found["thresholds"]):
            points, above = part["points"], mm.exceedance(proba)[:, k]
            assert part["threshold"] == k and len(points) == mc.QUANTILE_BINS and sum(p["n"] for p in points) == len(y)
            assert part["ece"] == pytest.approx(sum(p["n"] * abs(p["mean_p"] - p["observed"]) for p in points) / len(y))
            assert part["ece"] == pytest.approx(mm.ece(y > k, above))
            assert (part["slope"], part["intercept"]) == pytest.approx(mm.calibration_slope_intercept(y > k, above))
        assert found["class_shares"]["predicted"] == pytest.approx(proba.mean(axis=0).tolist())
        assert found["class_shares"]["observed"] == pytest.approx((np.bincount(y, minlength=4) / len(y)).tolist())
    parts = metrics["calibration"]["out"]
    assert parts["candidate_1"]["scaled"] != parts["candidate_1"]["raw"]
    assert parts["candidate_2"]["scaled"] == parts["candidate_2"]["raw"]


def test_rps_skill_says_what_it_is_compared_with(evaluated):
    """B0 knows the class shares of the development runs only, so it can't beat those of the test runs."""
    metrics, _ = evaluated
    assert metrics["overall"]["out"]["B0"]["rps_skill"] < 0
    assert "B0" in metrics["notes"]["rps_skill"] and "under 0" in metrics["notes"]["rps_skill"]


def test_a_missing_probability_stops_the_evaluation(predictions):
    with pytest.raises(ValueError, match="missing probability"):
        ev.evaluate(predictions.assign(p0=predictions["p0"].mask(predictions.index == 0)), draws=2, jobs=1)


# ---------------------------------------------------------------- the analyses beyond the main results

@pytest.fixture(scope="module")
def rated(model_frame):
    """The made-up runs with a rating and probabilities that are right more often than not: a (df, proba) tuple."""
    df = model_frame[model_frame["status"] == "model"].astype({"y": int, "y6": int}).reset_index(drop=True)
    guess = df["y"] + np.random.default_rng(3).normal(0, 0.8, len(df))
    return df, softmax(-(np.arange(4) - guess.to_numpy()[:, None]) ** 2, axis=1)


def test_segment_table_handles_small_and_one_class_segments(rated):
    df, proba = rated
    country = df["country"].mask(df.index < 10, "tiny").mask(df.index.isin(df.index[df["y"] == 2][-40:]), "one class")
    t = ev.segment_table(df, {"m": proba}, {"country": country})
    assert np.isnan(t.query("value == 'tiny'")["ar"].iloc[0]) and np.isfinite(t.query("value == 'US'")["accuracy"].iloc[0])
    figures = ["accuracy", "ar", "rps", "rmse_score", "bias"]
    tiny, one_class = (t[t["value"] == value].iloc[0] for value in ("tiny", "one class"))
    assert tiny[figures].isna().all() and tiny["n"] == 10
    assert np.isnan(one_class["ar"]) and one_class["n"] == 40
    assert one_class[["accuracy", "rps", "rmse_score", "bias"]].notna().all()


def test_segment_table_measures_each_value_on_its_own_runs(rated):
    df, proba = rated
    other = np.tile([0.1, 0.2, 0.3, 0.4], (len(df), 1))
    shuffled = df["country"].where(df.index != 0)               # a run without a value is in no segment
    loop = df["closed_loop"].map({0: "no", 1: "yes"})
    t = ev.segment_table(df, {"m": proba, "flat": other}, {"country": shuffled, "loop": loop})
    assert list(t) == ["segment", "value", "model", "n", "accuracy", "ar", "rps", "rmse_score", "bias"]
    assert t[["segment", "value", "model"]].apply(tuple, axis=1).tolist() == [
        (segment, value, model) for segment, value in [("country", "CA"), ("country", "US"), ("loop", "no"), ("loop", "yes")]
        for model in ("m", "flat")]
    own = (shuffled == "US").to_numpy()
    row, expected = t.query("value == 'US' and model == 'm'").iloc[0], mm.all_metrics(df["y"].to_numpy()[own], proba[own])
    assert row["n"] == own.sum()
    assert all(row[name] == pytest.approx(expected[name]) for name in ("accuracy", "ar", "rps", "rmse_score"))
    assert row["bias"] == pytest.approx((proba[own] @ np.arange(4) - df["y"][own]).mean())  # above 0: rated easier than predicted
    assert t.query("model == 'flat' and value == 'US'")["bias"].iloc[0] == pytest.approx(2 - df["y"][own].mean())


def test_run_segments_name_every_kind_of_run(model_frame):
    runs = model_frame[model_frame["split"] == "test"]
    found = ev.run_segments(runs, model_frame["group_id"].value_counts())
    assert set(found) == {"mapped_as", "country", "longitude_band", "dem_class", "in_resort", "group_size", "length_band",
                          "gladed", "grooming_tagged", "ctx_missing", *cd.FLAGS}
    assert {"very_short", "flat", "label_conflict"} <= set(found)
    assert all(values.index.equals(runs.index) and values.notna().all() for values in found.values())
    for name, column in (("gladed", "gladed"), ("ctx_missing", "ctx_missing"), ("very_short", "very_short")):
        assert ((found[name] == "yes") == (runs[column] == 1)).all() and set(found[name]) <= {"yes", "no"}
    assert ((found["in_resort"] == "yes") == runs["resort"].notna()).all()
    assert ((found["grooming_tagged"] == "no") == (runs["grooming_cat"] == "untagged")).all()


def test_segments_tell_lines_and_the_two_kinds_of_areas_apart(model_frame):
    runs = model_frame.assign(is_area=[0, 1, 1] + [0] * (len(model_frame) - 3),
                              area_on_line=[0, 1, 0] + [0] * (len(model_frame) - 3))
    kind = ev.run_segments(runs, runs["group_id"].value_counts())["mapped_as"]
    assert kind[:4].tolist() == ["line", "area on a line", "area without a line", "line"]


def test_results_of_lines_and_areas_come_right_after_those_of_all_runs(rated, model_frame):
    """In this order whatever comes first in the data, and without figures for a kind with too few runs, as for all others."""
    df, proba = rated
    df = df.sort_values("is_area", ascending=False, kind="stable")
    t = ev.all_segments(df, {"m": proba}, model_frame["group_id"].value_counts())
    assert t["segment"][:6].tolist() == ["all runs"] * 2 + ["mapped_as"] * 3 + ["country"]
    rows = t[t["segment"] == "mapped_as"].set_index("value")
    on_line = df["area_on_line"] == 1
    assert rows["n"].to_dict() == {"line": (df["is_area"] == 0).sum(), "area on a line": on_line.sum(),
                                   "area without a line": ((df["is_area"] == 1) & ~on_line).sum()}
    assert rows.index.tolist() == ["line", "area on a line", "area without a line"]
    assert (rows["accuracy"].notna() == (rows["n"] >= mc.MIN_SEGMENT_RUNS)).all() and rows["n"].min() < mc.MIN_SEGMENT_RUNS


def test_run_segments_count_all_runs_of_a_group():
    """Not only those of the test set, and also where grp_n_runs is missing because the group is small."""
    runs = pd.DataFrame({"group_id": ["a", "b", "c", "d", "e"], "country": "US", "resort": None, "grooming_cat": "classic",
                         "lon": [-115.1, -115, -102, -82, -70], "dem_res_m": [0.91, 1.5, 5, 7, 30],
                         "length_m": [99.9, 100, 999, 1000, 2000], "is_area": 0, "area_on_line": 0, "gladed": 0,
                         "ctx_missing": 0, **dict.fromkeys(cd.FLAGS, 0)})
    sizes = pd.Series({"e": 900, "d": 57, "c": 56, "b": 12, "a": 11})
    found = {name: values.tolist() for name, values in ev.run_segments(runs, sizes).items()}
    assert found["group_size"] == ["under 12 runs", "12-56 runs", "12-56 runs", "over 56 runs", "over 56 runs"]
    assert found["longitude_band"] == ["west of -115", "-115 to -102", "-102 to -82", "east of -82", "east of -82"]
    assert found["dem_class"] == ["1 m", "2-5 m", "2-5 m", "10 m and coarser", "10 m and coarser"]
    assert found["length_band"] == ["under 100 m", "100-300 m", "300-1,000 m", "1,000-2,000 m", "over 2,000 m"]


def test_all_segments_add_resorts_and_averages(rated, model_frame):
    df, proba = rated
    t = ev.all_segments(df, {"m": proba}, model_frame["group_id"].value_counts())
    sizes = df["resort"].fillna(df["group_id"]).value_counts()
    resorts = t[t["segment"] == "resort"].set_index("value")
    assert set(resorts.index) == set(sizes.index[sizes >= mc.MIN_RESORT_RUNS]) and (sizes < mc.MIN_RESORT_RUNS).any()
    assert resorts["accuracy"].notna().all() and (resorts["n"] == sizes[resorts.index]).all()
    assert resorts["n"].min() < mc.MIN_SEGMENT_RUNS
    whole = t[t["segment"] == "all runs"].set_index("value")
    assert whole.index.tolist() == ["every run counts the same", "every group counts the same"] and (whole["n"] == len(df)).all()
    right = pd.Series(proba.argmax(axis=1) == df["y"])
    assert whole["accuracy"].tolist() == pytest.approx([right.mean(), right.groupby(df["group_id"]).mean().mean()])
    assert whole["accuracy"].iloc[0] != pytest.approx(whole["accuracy"].iloc[1])
    # Bands come in their own order, not in that of the alphabet.
    assert t.loc[t["segment"] == "length_band", "value"].tolist() == list(mc.SEGMENT_BANDS["length_band"])


def test_group_bias_uses_resort_names_and_gives_icc():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"resort": ["P"] * 40 + ["Q"] * 40 + [None] * 40, "group_id": ["g1"] * 80 + ["g2"] * 40,
                       "y": rng.integers(0, 4, 120)})
    residual = np.repeat([0.5, -0.5, 0], 40) + rng.normal(0, 0.05, 120)
    b = ev.group_bias(df, df["y"].to_numpy() - residual)
    assert set(b["unit"]) >= {"P", "Q"} and b.attrs["icc"] > 0.9
    b = b.set_index("unit")
    assert set(b.index) == {"P", "Q", "g2"} and (b["n"] == 40).all()
    assert b["mean_residual"][["P", "Q", "g2"]].tolist() == pytest.approx([0.5, -0.5, 0], abs=0.03)     # P rates harder
    noise = ev.group_bias(df, df["y"].to_numpy() - rng.normal(0, 0.5, 120))
    assert noise.attrs["icc"] < 0.1


def test_intraclass_correlation_is_that_of_the_analysis_of_variance():
    values, units = np.array([1.0, 2, 4, 7, 6, 9, 3]), np.array(list("aabbbcc"))
    f = f_oneway(*(values[units == u] for u in "abc")).statistic
    typical = (7 - (4 + 9 + 4) / 7) / 2                         # mean size of the units, corrected for their differences
    assert ev.intraclass_correlation(values, units) == pytest.approx((f - 1) / (f - 1 + typical))
    assert ev.intraclass_correlation(np.array([1.0, 1, 0, 0]), np.array(list("aabb"))) == 1
    # Two units of two: the mean squares are 16 between them and 2 within, so it is (16 - 2) / (16 + 2).
    assert ev.intraclass_correlation(np.array([1.0, 5, 3, 7]), np.array(list("abab"))) == pytest.approx(7 / 9, abs=1e-12)
    assert np.isnan(ev.intraclass_correlation(np.full(4, 0.1), np.array(list("aabb"))))
    assert np.isnan(ev.intraclass_correlation(values, np.arange(7))) and np.isnan(ev.intraclass_correlation(values, np.zeros(7)))


def test_two_resorts_of_one_name_are_kept_apart():
    df = pd.DataFrame({"resort": ["Snow", "Snow", "Hill", None], "group_id": ["g1", "g2", "g1", "g1"], "y": 0})
    assert ev.resort_names(df).tolist() == ["Snow (g1)", "Snow (g2)", "Hill", "g1"]


def test_error_rows_are_sorted_and_linked(rated):
    df, proba = rated
    rows = ev.error_rows(df, proba, top=5)
    assert len(rows) == 5 and rows[0]["abs_error"] >= rows[-1]["abs_error"]
    assert rows[0]["osm_link"].startswith("https://www.openstreetmap.org/way/") and rows[0]["map_link"].startswith("https://")
    error = df["y"] - proba @ np.arange(4)
    assert rows[0]["osm_key"] == df.loc[error.abs().idxmax(), "osm_key"] and rows[0]["osm_link"].endswith(rows[0]["osm_key"][1:])
    by_key = df.set_index("osm_key")
    for row in rows:
        i = df.index[df["osm_key"] == row["osm_key"]][0]
        assert row["error"] == pytest.approx(error[i], abs=1e-3) and row["abs_error"] == pytest.approx(abs(error[i]), abs=1e-3)
        assert (row["rating"], row["map_link"]) == tuple(by_key.loc[row["osm_key"], ["difficulty_raw", "map_link"]])
        assert row["rated"] == mc.CLASS_NAMES[df["y"][i]] and row["predicted"] == mc.CLASS_NAMES[proba[i].argmax()]
    assert len(ev.error_rows(df, proba)) == mc.TOP_ERRORS


def test_error_rows_link_every_way_a_run_was_merged_from(rated):
    df, _ = rated
    i = df.index[df["merged_ids"].notna()][0]
    row = ev.error_rows(df.loc[[i]], np.array([[0, 0, 0, 1.0]]), top=1)[0]
    ways = [key[1:] for key in df["merged_ids"][i].split(";")]
    assert row["member_links"].split() == [f"https://www.openstreetmap.org/way/{way}" for way in ways]


def test_error_rows_say_how_a_run_is_mapped(rated):
    """A run area can be a relation, and one merged from ways and relations. Each link must lead to the right kind of page."""
    df, proba = rated
    kinds = dict(zip(df["osm_key"], df["mapped_as"]))
    rows = ev.error_rows(df, proba)
    assert [row["mapped_as"] for row in rows] == [kinds[row["osm_key"]] for row in rows]
    area = df[df["is_area"] == 1].iloc[[0]].assign(osm_key="r12", merged_ids="r12;w7")
    [row] = ev.error_rows(area, np.array([[0, 0, 0, 1.0]]))
    assert (row["mapped_as"], row["osm_link"]) == ("area", "https://www.openstreetmap.org/relation/12")
    assert row["member_links"].split() == ["https://www.openstreetmap.org/relation/12", "https://www.openstreetmap.org/way/7"]


def test_error_page_shows_how_a_run_is_mapped():
    head, body = ev.ERRORS_HTML.split("<tbody", 1)
    assert "<th>Mapped as</th>" in head and "esc(r.mapped_as)" in body
    assert len(re.findall("<th[ >]", head)) == len(re.findall(r"<td>|\$\{number\(", body))          # a cell for each heading


def test_error_page_keeps_names_from_breaking_it(tmp_path):
    rows = [{"osm_key": "w1", "name": "</script><b>Zipfel & Sons", "abs_error": 2.0}]
    ev.write_errors(tmp_path, rows, "meta")
    page, table = (tmp_path / f"difficulty_model_errors.{kind}" for kind in ("html", "csv"))
    text = page.read_text(encoding="utf-8")
    assert text.count("</script>") == 2 and "Zipfel" in text and "__DATA__" not in text
    data = text.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(data) == {"meta": "meta", "rows": rows} and pd.read_csv(table)["name"].tolist() == [rows[0]["name"]]


def test_largest_group_effect(rated):
    df, proba = rated
    e = ev.largest_group_effect(df, {"m": proba})
    assert 0 < e["share"] < 1 and {"with", "without"} <= set(e["m"])
    size = df["group_id"].value_counts()
    assert (e["group_id"], e["n"], e["share"]) == (size.index[0], size.iloc[0], size.iloc[0] / len(df))
    y, rest = df["y"].to_numpy(), (df["group_id"] != size.index[0]).to_numpy()
    assert e["m"]["with"] == mm.headline_metrics(y, proba) and e["m"]["without"] == mm.headline_metrics(y[rest], proba[rest])


def test_merge_check_compares_the_ratings_that_share_a_class():
    df = pd.DataFrame({"y6": [0, 0, 1, 1, 2, 3, 4, 4, 5]})
    score = np.array([0.1, 0.5, 0.4, 0.6, 9, 9, 2.5, 2.7, 2.6])
    m = ev.merge_check(df, score)
    assert m["novice_vs_easy"] == {"auc": pytest.approx(3 / 4), "n_novice": 2, "n_easy": 2}
    assert m["expert_vs_extreme"] == {"auc": pytest.approx(1 / 2), "n_expert": 2, "n_extreme": 1}
    assert np.isnan(ev.merge_check(df[df["y6"] != 5], score[:-1])["expert_vs_extreme"]["auc"])


DRIFT_SPEC = {  # predictors whose drift is looked at
              "linear": BASE | {"columns": ["slope_p90_deg", "grooming_cat"], "categorical": ["grooming_cat"]},
              "linear_full": BASE | {"columns": ["slope_p90_deg"]},
              "tree": BASE | {"columns": ["slope_p90_deg", "dem_coarse", "slope_p90_grp_z"]}}


@pytest.fixture(scope="module")
def drift(model_frame):
    """What stability_tables and score_only_summary get: oof, test, all runs and train metrics from one made-up model.

    Harder runs get a higher score. The ratings are ignored, so runs without one have a score too.
    """
    frame = model_frame.assign(test_set=ev.test_set_labels(model_frame, quick=False))
    # Steeper runs in Canada, to have a shift.
    level = (frame["slope_p90_deg"] + 6 * (frame["country"] == "CA")) / 12
    proba = softmax(-(np.arange(4) - level.to_numpy()[:, None]) ** 2, axis=1)
    kept = ["osm_key", "group_id", "y", "test_set"]
    long = pd.concat([frame[kept].assign(model=name, **dict(zip(PROBA, proba.T))) for name in MODELS], ignore_index=True)
    rated_runs = long["y"].notna()
    oof, test = long[rated_runs & (long["test_set"] == "")], long[long["test_set"] != ""]
    wide = frame[["osm_key", "status", "difficulty_raw"]].copy()
    for name in MODELS[:3]:
        wide[[f"{name}_{c}" for c in PROBA]], wide[f"{name}_class"] = proba, proba.argmax(axis=1)
        wide[f"{name}_score"] = proba @ np.arange(4)
    development = {"train_metrics": {name: dict.fromkeys(mm.METRIC_KEYS, 0.5) for name in MODELS}, "covariate_shift_auc": 0.8}
    score = pd.Series(proba @ np.arange(4), index=frame.index)
    return frame, oof.astype({"y": int}), test.astype({"y": int}), wide, development, score


def test_stability_puts_the_four_kinds_of_results_side_by_side(drift):
    frame, oof, test, wide, development, _ = drift
    found = ev.stability_tables(oof, test, wide[wide["status"] == "score_only"], frame, DRIFT_SPEC, development)
    assert set(found) == {"stability", "psi"} and set(found["stability"]) == set(MODELS)
    row = found["stability"]["candidate_2"]
    assert set(row) == set(mm.HEADLINE_METRICS) and set(row["ar"]) == {"train", "oof", "out", "in"} and row["ar"]["train"] == 0.5
    for source, rows in (("oof", oof), ("out", test[test["test_set"] == "out"]), ("in", test[test["test_set"] == "in"])):
        own = rows[rows["model"] == "candidate_2"]
        assert row["rps"][source] == pytest.approx(mm.rps(own["y"].to_numpy(), own[PROBA].to_numpy()))


def test_psi_compares_scores_and_predictors_with_the_development_runs(drift):
    frame, oof, test, wide, development, score = drift
    psi = ev.stability_tables(oof, test, wide[wide["status"] == "score_only"], frame, DRIFT_SPEC, development)["psi"]
    dev, out = ((frame["test_set"] == name) & (frame["status"] == "model") for name in ("", "out"))
    freeride, unlabelled = frame["difficulty_raw"] == "freeride", frame["difficulty_raw"].isna()
    canada, coarse = frame["country"] == "CA", frame["dem_coarse"] == 1
    assert set(psi["scores"]) == set(MODELS[:3])
    assert psi["scores"]["candidate_1"] == pytest.approx({
        "out": mm.psi(score[dev], score[out]), "in": mm.psi(score[dev], score[frame["test_set"] == "in"]),
        "unlabelled": mm.psi(score[dev], score[unlabelled]), "freeride": mm.psi(score[dev], score[freeride]),
        "us_vs_canada": mm.psi(score[dev & ~canada], score[dev & canada]),
        "fine_vs_coarse_dem": mm.psi(score[dev & ~coarse], score[dev & coarse])})
    assert psi["scores"]["candidate_1"]["us_vs_canada"] > 0.25
    rows = {row["variable"]: row for row in psi["predictors"]}
    assert {name: row["lists"] for name, row in rows.items()} == {
        "slope_p90_deg": ["linear", "linear_full", "tree"], "grooming_cat": ["linear"], "dem_coarse": ["tree"],
        "slope_p90_grp_z": ["tree"]}
    slope = frame["slope_p90_deg"]
    assert rows["slope_p90_deg"]["psi"] == pytest.approx(mm.psi(slope[dev], slope[out]))
    # Missing values are left out of the PSI, and their share is given beside it.
    z = frame["slope_p90_grp_z"]
    assert z[dev | out].isna().any() and rows["slope_p90_grp_z"]["psi"] == pytest.approx(mm.psi(z[dev].dropna(), z[out].dropna()))
    assert rows["slope_p90_grp_z"]["missing_development"] == pytest.approx(z[dev].isna().mean())
    assert rows["slope_p90_grp_z"]["missing_out"] == pytest.approx(z[out].isna().mean())
    # Every category is a bin of its own.
    before, after = (frame.loc[where, "grooming_cat"].value_counts(normalize=True) for where in (dev, out))
    after = after.reindex(before.index, fill_value=0).clip(lower=mc.PSI_FLOOR)
    assert rows["grooming_cat"]["psi"] == pytest.approx(((after - before) * np.log(after / before)).sum())


def test_category_psi_is_that_of_the_shares():
    """As worked out by hand; a category that one side lacks counts as an empty bin."""
    before, after = pd.Series(list("aaabbbbbcc")), pd.Series(list("aabbbddddd"))
    old, new = np.array([0.3, 0.5, 0.2, 1e-4]), np.array([0.2, 0.3, 1e-4, 0.5])
    expected = ((new - old) * np.log(new / old)).sum()
    assert ev.category_psi(before, after) == pytest.approx(expected, abs=1e-12)
    assert np.isnan(ev.category_psi(before, after[:0])) and np.isnan(ev.category_psi(before[:0], after))


def test_score_only_summary(drift):
    _, oof, _, wide, development, score = drift
    found = ev.score_only_summary(wide, oof, development)
    assert found["covariate_shift_auc"] == 0.8 and found["n"] == {"development": 419, "unlabelled": 30, "freeride": 30}
    own = found["candidates"]["candidate_3"]
    freeride = wide["difficulty_raw"] == "freeride"
    shares = np.bincount(wide.loc[freeride, "candidate_3_class"], minlength=4) / 30
    assert set(own) == {"development", "unlabelled", "freeride"}
    assert own["freeride"]["class_shares"] == pytest.approx(shares.tolist())
    dev = wide["osm_key"].isin(oof["osm_key"])
    assert own["freeride"]["psi"] == pytest.approx(mm.psi(score[dev], score[freeride]))
    assert own["unlabelled"]["mean_score"] == pytest.approx(score[wide["difficulty_raw"].isna()].mean())
    assert "psi" not in own["development"] and sum(own["development"]["class_shares"]) == pytest.approx(1)


# ---------------------------------------------------------------- what the models go by

REAL_SPEC = {  # short lists of real predictors, for models that are fitted in a moment
    "linear": BASE | {"columns": ["slope_p90_deg", "length_m", "dem_coarse", "grooming_cat"], "log": ["length_m"],
                      "categorical": ["grooming_cat"]},
    "linear_full": BASE | {"columns": ["slope_p90_deg", "length_m", "dem_coarse", "grooming_cat"], "log": ["length_m"],
                           "categorical": ["grooming_cat"]},
    "tree": BASE | {"columns": ["slope_p90_deg", "length_m", "dem_coarse", "sinuosity", "lift_near_pct", "gladed", "n_parts",
                                "grooming_cat"], "categorical": ["grooming_cat"], "monotone": ["slope_p90_deg"]}}


def fitted(family, runs, trees=None, temperature=None, spec=REAL_SPEC):
    """What the file of a model holds, for a small model fitted on these runs."""
    model = om.fit_model(om.build_model(family, {}, spec, n_trees=trees), runs, runs["y"], runs["group_id"])
    return {"model": model, "temperature": temperature, "family": family, "columns": tm.needed_columns(model)}


@pytest.fixture(scope="module")
def explained(model_frame):
    """A (results, models, dev, test) tuple: interpretation of an F1, an F4 with a temperature and an F5."""
    dev, test = (model_frame[model_frame["split"] == split].astype({"y": int}) for split in ("dev", "test"))
    models = {"candidate_1": fitted("F1", dev), "candidate_2": fitted("F4", dev, 12, temperature=1.7),
              "candidate_3": fitted("F5", dev, [8, 9, 10]), "B1": fitted("B1", dev)}
    return ev.interpretation(models, test, REAL_SPEC, dev["group_id"]), models, dev, test


def test_interpretation_gives_the_coefficients_of_the_ordered_logit(explained):
    results, models, dev, _ = explained
    found, last = results["coefficients"], models["candidate_1"]["model"][-1]
    expected = last.summary_frame(dev["group_id"])
    rows = {row["column"]: row for row in found["rows"]}
    assert found["family"] == "F1" and found["thresholds"] == pytest.approx(last.thresholds_.tolist())
    assert list(rows) == expected.index.tolist() and rows["grooming_cat_mogul"]["variable"] == "grooming_cat"
    for name, row in rows.items():
        assert [row[c] for c in expected] == pytest.approx(expected.loc[name].tolist())
    assert rows["slope_p90_deg"]["odds_ratio"] > 1


def test_interpretation_gives_coefficients_per_class_for_the_multinomial_logit(model_frame):
    dev, test = (model_frame[model_frame["split"] == split].astype({"y": int}) for split in ("dev", "test"))
    saved = fitted("F2", dev, temperature=1.3)
    found = ev.coefficients(saved, test, REAL_SPEC["linear_full"], dev["group_id"])
    model, rows = saved["model"], pd.DataFrame(found["rows"]).set_index("column")
    design = model[:-1].transform(test)
    assert found["family"] == "F2" and rows.index.tolist() == list(design) and len(found["intercepts"]) == 4
    assert rows[[f"coef_{k}" for k in range(4)]].to_numpy() == pytest.approx(model[-1].coef_.T)
    assert not {"se_cluster", "p", "z"} & set(rows)

    def mean_score(shift):
        """Mean expected class of the test runs when their slope is a little higher or lower."""
        moved = design.assign(slope_p90_deg=design["slope_p90_deg"] + shift)
        return mm.expected_score(tm.with_temperature(model[-1].predict_proba(moved), 1.3)).mean()

    # The average effect on the expected class is the slope of that mean.
    assert rows.loc["slope_p90_deg", "mean_effect"] == pytest.approx((mean_score(1e-4) - mean_score(-1e-4)) / 2e-4, rel=1e-4)
    assert rows.loc["slope_p90_deg", "mean_effect"] > 0


def test_interpretation_measures_importance_on_the_test_runs(explained):
    results, models, _, test = explained
    assert set(results["importance"]) == set(MODELS[:3])
    for name, rows in results["importance"].items():
        assert {row["variable"] for row in rows} == set(models[name]["columns"]) and rows[0]["variable"] == "slope_p90_deg"
        assert [row["importance"] for row in rows] == sorted((row["importance"] for row in rows), reverse=True)
    saved, y = models["candidate_2"], test["y"].to_numpy()
    again = permutation_importance(
        saved["model"], test[saved["columns"]], y, n_repeats=mc.PERMUTATION_REPEATS, random_state=mc.SEED,
        scoring=lambda model, X, y: -mm.rps(y, tm.with_temperature(model.predict_proba(X), 1.7)))
    expected = dict(zip(saved["columns"], again.importances_mean))
    assert {row["variable"]: row["importance"] for row in results["importance"]["candidate_2"]} == pytest.approx(expected)


def test_partial_dependence_is_the_mean_score_when_all_runs_get_one_value(explained):
    results, models, _, test = explained
    for name in MODELS[:3]:
        curves, important = results["partial_dependence"][name], [row["variable"] for row in results["importance"][name]]
        assert [curve["variable"] for curve in curves] == important[:mc.PARTIAL_DEPENDENCE_PREDICTORS]
        saved = models[name]
        for curve in curves:
            assert 1 < len(curve["x"]) == len(curve["score"]) <= mc.PARTIAL_DEPENDENCE_POINTS
            assert curve["x"] == sorted(set(curve["x"])) and set(curve["x"]) <= set(test[curve["variable"]])
            i = len(curve["x"]) // 2
            moved = test.assign(**{curve["variable"]: curve["x"][i]})
            proba = tm.with_temperature(saved["model"].predict_proba(moved), saved["temperature"])
            assert curve["score"][i] == pytest.approx(mm.expected_score(proba).mean())
    steep = next(curve for curve in results["partial_dependence"]["candidate_3"] if curve["variable"] == "slope_p90_deg")
    assert steep["score"] == sorted(steep["score"])             # the expected score of F5 never falls on a steeper run


def test_partial_dependence_of_predictors_with_gaps_zeros_and_categories(explained):
    """sklearn's own choice of values fails for a predictor that is nearly always 0 or has gaps."""
    _, models, _, test = explained
    odd = test.assign(sinuosity=test["sinuosity"].mask(np.arange(len(test)) % 2 == 0),
                      lift_near_pct=np.where(np.arange(len(test)) < 2, 30.0, 0))
    curves = ev.partial_dependence_curves(models["candidate_2"], odd, ["sinuosity", "lift_near_pct", "n_parts", "grooming_cat"],
                                          ["grooming_cat"])
    values = {curve["variable"]: curve["x"] for curve in curves}
    assert not np.isnan(values["sinuosity"]).any() and values["lift_near_pct"] == [0, 30] and set(values["n_parts"]) <= {1, 2}
    assert values["grooming_cat"] == sorted(set(test["grooming_cat"]))
    assert all(np.isfinite(curve["score"]).all() for curve in curves)


def test_contributions_are_those_of_xgboost(explained):
    results, models, _, test = explained
    assert set(results["contributions"]) == {"candidate_2", "candidate_3"}              # F1 has none
    four, five = (pd.DataFrame(results["contributions"][name]).set_index("variable") for name in ("candidate_2", "candidate_3"))
    assert list(four) == ["class_0", "class_1", "class_2", "class_3", "mean"]
    assert list(five) == ["harder_than_0", "harder_than_1", "harder_than_2", "mean"]
    for table, name in ((four, "candidate_2"), (five, "candidate_3")):
        assert set(table.index) == set(models[name]["columns"]) and table.index[0] == "slope_p90_deg"
        assert table["mean"].is_monotonic_decreasing
        assert table["mean"].tolist() == pytest.approx(table.iloc[:, :-1].mean(axis=1).tolist())
    # Contributions and the bias add up to the margin of every run.
    model = models["candidate_3"]["model"]
    design = model[:-1].transform(test)
    booster = model[-1].estimator_.estimators_[1].get_booster()
    parts = booster.predict(xgb.DMatrix(design), pred_contribs=True)
    assert parts.sum(axis=1) == pytest.approx(booster.predict(xgb.DMatrix(design), output_margin=True), abs=1e-4)
    assert five.loc[list(design), "harder_than_1"].tolist() == pytest.approx(np.abs(parts).mean(axis=0)[:-1].tolist())


def test_a_decision_tree_as_candidate_gets_its_figures(model_frame):
    """F3 is no candidate on the data so far, but it can become one."""
    dev, test = (model_frame[model_frame["split"] == split].astype({"y": int}) for split in ("dev", "test"))
    others = {f"candidate_{slot}": fitted(family, dev, trees) for slot, family, trees in ((1, "F1", None), (2, "F4", 5))}
    saved = fitted("F3", dev, temperature=1.2)
    results = ev.interpretation(others | {"candidate_3": saved, "B1": fitted("B1", dev)}, test, REAL_SPEC, dev["group_id"])
    importance, curves = results["importance"]["candidate_3"], results["partial_dependence"]["candidate_3"]
    assert {row["variable"] for row in importance} == set(saved["columns"]) and importance[0]["importance"] > 0
    assert len(curves) == mc.PARTIAL_DEPENDENCE_PREDICTORS and all(np.isfinite(curve["score"]).all() for curve in curves)
    assert set(results["contributions"]) == {"candidate_2"}                             # only XGBoost has them
    frozen = {"slot": 3, "family": "F3", "params": {"max_depth": 3}, "n_trees": None, "temperature": 1.2}
    rows = ev.refit(frozen, REAL_SPEC, dev[dev["length_m"] >= 100], {"out": test, "in": test[:40]})
    assert [(row["model"], row["family"], row["test_set"]) for row in rows] == [("candidate_3", "F3", s) for s in ("out", "in")]
    assert all(np.isfinite(row[metric]) and row["note"] == "" for row in rows for metric in mm.HEADLINE_METRICS)


# ---------------------------------------------------------------- refits on other runs

REFIT = [{"slot": 1, "family": "F1", "params": {}, "n_trees": None, "temperature": None, "reason": "test"},
         {"slot": 2, "family": "F4", "params": {"max_depth": 2}, "n_trees": 6, "temperature": 2.5, "reason": "test"},
         {"slot": 3, "family": "F5", "params": {"max_depth": 2}, "n_trees": [3, 9, 5], "temperature": 2.5, "reason": "test"}]
CHECKS = ["lines_only", "fine_dem_only", "no_label_conflict", "no_short_flat", "min_length_100", "six_level",
          "leave_band_out"]                     # the refits, in the order in which they are fitted
AREA_SPEC = {name: entry | {"columns": [*entry["columns"], "is_area"]} for name, entry in REAL_SPEC.items()}    # with block J


def fits_of(fits, check, band=0):
    """What was fitted for a check: one entry of fits per candidate. leave_band_out has them for every band."""
    start = len(REFIT) * (CHECKS.index(check) + band)
    return fits[start:start + len(REFIT)]


@pytest.fixture(scope="module")
def sensitivity_run(model_frame):
    """A (table, fits, frame, stored) tuple: sensitivity on the made-up runs, what was fitted (a (model, runs, y) tuple
    each), the runs, and the made-up predictions of the frozen candidates."""
    frame, fits = model_frame.assign(test_set=ev.test_set_labels(model_frame, quick=False)), []
    stored, rng = frame[["osm_key"]].sample(frac=1, random_state=0), np.random.default_rng(4)
    for name in MODELS[:3]:
        stored[[f"{name}_{column}" for column in PROBA]] = rng.dirichlet([1.0] * 4, len(frame))
    fit_model = om.fit_model
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(om, "fit_model", lambda model, X, y, groups: fits.append((model, X, y)) or fit_model(model, X, y, groups))
        table = ev.sensitivity({"candidates": REFIT}, frame, AREA_SPEC, stored, jobs=1)
    return table, fits, frame, stored


@pytest.fixture(scope="module")
def refitted(sensitivity_run):
    """A (table, fits, frame) tuple: the rows of the refits, what was fitted, and the runs."""
    table, fits, frame, _ = sensitivity_run
    return table[table["fit"] == "refit"], fits, frame


def test_sensitivity_sets_the_frozen_candidate_beside_every_refit(sensitivity_run):
    """On the very same runs, from the stored predictions: nothing is fitted for it."""
    table, fits, frame, stored = sensitivity_run
    assert set(table["fit"]) == {"frozen", "refit"} and len(fits) == 3 * (6 + 4)
    same = ["check", "test_set", "left_out", "model", "family", "n_test"]
    frozen, refits = (table[table["fit"] == fit].sort_values(same, ignore_index=True) for fit in ("frozen", "refit"))
    assert frozen[same].equals(refits[same]) and not frozen.duplicated(same).any()
    assert (frozen["n_train"] == ((frame["status"] == "model") & (frame["test_set"] == "")).sum()).all()
    assert (frozen["constant_predictors"] == "").all() and (frozen["note"] == "").all()

    rated = frame[frame["status"] == "model"]
    band = pd.cut(rated["lon"], [-181, -115, -102, -82, 181], right=False, labels=list(mc.SEGMENT_BANDS["longitude_band"]))
    measured = {("lines_only", "out", ""): (rated["test_set"] == "out") & (rated["mapped_as"] == "line"),
                ("lines_only", "in", ""): (rated["test_set"] == "in") & (rated["mapped_as"] == "line"),
                ("fine_dem_only", "out", ""): (rated["test_set"] == "out") & (rated["dem_coarse"] == 0),
                ("min_length_100", "in", ""): (rated["test_set"] == "in") & (rated["length_m"] >= 100),
                ("six_level", "out", ""): rated["test_set"] == "out",
                ("leave_band_out", "pooled", band.cat.categories[1]): band == band.cat.categories[1]}
    for (check, test_set, left_out), own in measured.items():
        rows = frozen[(frozen["check"] == check) & (frozen["test_set"] == test_set) & (frozen["left_out"] == left_out)]
        assert rows["model"].tolist() == MODELS[:3] and (rows["n_test"] == own.sum()).all()
        for _, row in rows.iterrows():
            proba = stored.set_index("osm_key").loc[rated.loc[own, "osm_key"], [f"{row['model']}_{p}" for p in PROBA]]
            expected = mm.headline_metrics(rated.loc[own, "y"].to_numpy(int), proba.to_numpy())
            assert {metric: row[metric] for metric in expected} == pytest.approx(expected)


def test_sensitivity_has_a_row_per_refit_and_test_set(refitted):
    table, fits, _ = refitted
    assert list(table) == ["check", "fit", "test_set", "left_out", "model", "family", "n_train", "n_test", *mm.HEADLINE_METRICS,
                           "constant_predictors", "note"]
    assert table["check"].drop_duplicates().tolist() == CHECKS and len(fits) == 3 * (6 + 4)
    bands = table[table["check"] == "leave_band_out"]
    assert (bands["test_set"] == "pooled").all() and len(bands) == 3 * 4
    assert set(bands["left_out"]) == set(mc.SEGMENT_BANDS["longitude_band"])
    others = table[table["check"] != "leave_band_out"]
    assert len(others) == 3 * 6 * 2
    assert all(sorted(sets) == ["in", "out"] for _, sets in others.groupby(["check", "model"])["test_set"])
    assert table.groupby("model")["family"].first().to_dict() == {"candidate_1": "F1", "candidate_2": "F4", "candidate_3": "F5"}
    assert (table["note"] == "").all() and table[list(mm.HEADLINE_METRICS)].notna().all().all()


def test_sensitivity_uses_only_the_runs_that_qualify(refitted):
    table, fits, frame = refitted
    qualifies = {"lines_only": frame["mapped_as"] == "line", "fine_dem_only": frame["dem_coarse"] == 0,
                 "no_label_conflict": frame["label_conflict"] == 0,
                 "no_short_flat": (frame["very_short"] == 0) & (frame["flat"] == 0), "min_length_100": frame["length_m"] >= 100,
                 "six_level": frame["length_m"] > 0}
    for check, good in qualifies.items():
        rows = table[(table["check"] == check) & (table["model"] == "candidate_2")].set_index("test_set")
        assert rows["n_test"].to_dict() == {name: ((frame["test_set"] == name) & good).sum() for name in ("out", "in")}
        dev = frame.loc[(frame["split"] == "dev") & good, "osm_key"].tolist()
        assert all(runs["osm_key"].tolist() == dev for _, runs, _ in fits_of(fits, check))          # no test run is fitted on
        assert (rows["n_train"] == len(dev)).all() and (check == "six_level") == (len(dev) == 419)
    band = pd.cut(frame["lon"], [-181, -115, -102, -82, 181], right=False, labels=list(mc.SEGMENT_BANDS["longitude_band"]))
    model = frame["status"] == "model"
    for j, name in enumerate(mc.SEGMENT_BANDS["longitude_band"]):
        row = table[(table["left_out"] == name) & (table["model"] == "candidate_1")].iloc[0]
        assert row["n_test"] == (model & (band == name)).sum() and row["n_train"] == (model & (band != name)).sum()
        assert set(fits_of(fits, "leave_band_out", j)[0][1]["osm_key"]) == set(frame.loc[model & (band != name), "osm_key"])


def test_sensitivity_keeps_the_frozen_configuration(refitted):
    table, fits, frame = refitted
    normal, six = ([model for model, _, _ in fits_of(fits, check)] for check in ("fine_dem_only", "six_level"))
    assert normal[1][-1].n_trees_fixed == 6 and normal[1][-1].estimator_.max_depth == 2
    assert normal[2][-1].n_trees_fixed == [3, 9, 5] and six[1][-1].n_trees_fixed == 6
    assert six[2][-1].n_trees_fixed == 5 and len(six[2][-1].estimator_.estimators_) == 5       # the middle one of 3, 9 and 5
    assert all(set(y) == {0, 1, 2, 3} for _, _, y in fits_of(fits, "fine_dem_only"))
    assert all(set(y) == {0, 1, 2, 3, 4, 5} for _, _, y in fits_of(fits, "six_level"))
    test = frame[(frame["test_set"] == "out") & (frame["length_m"] >= 100)]
    row = table.query("check == 'min_length_100' and test_set == 'out' and model == 'candidate_2'").iloc[0]
    proba = fits_of(fits, "min_length_100")[1][0].predict_proba(test)
    expected = mm.headline_metrics(test["y"].to_numpy(int), tm.with_temperature(proba, 2.5))
    assert row["rps"] == pytest.approx(expected["rps"]) and row["rps"] != pytest.approx(mm.rps(test["y"].to_numpy(int), proba))
    # Six levels: measured on six, without a temperature.
    test = frame[frame["test_set"] == "out"]
    row = table.query("check == 'six_level' and test_set == 'out' and model == 'candidate_2'").iloc[0]
    assert row["rps"] == pytest.approx(mm.rps(test["y6"].to_numpy(int), six[1].predict_proba(test)))


def test_sensitivity_leaves_out_a_predictor_that_became_constant(refitted):
    """With fine heights only, dem_coarse is 0 for every run, and among lines is_area is. An ordered logit can't be fitted with
    such a column."""
    table, fits, _ = refitted
    lost = {"fine_dem_only": "dem_coarse", "lines_only": "is_area"}
    assert (table["constant_predictors"] == table["check"].map(lost).fillna("")).all()
    for check, column in lost.items():
        assert all(column not in tm.needed_columns(model) for model, _, _ in fits_of(fits, check))
        assert all(column in tm.needed_columns(model) for model, _, _ in fits_of(fits, "no_label_conflict"))


@pytest.mark.filterwarnings("ignore:Maximum Likelihood optimization failed")
def test_a_refit_that_fails_says_why_and_stops_nothing(model_frame, monkeypatch, caplog):
    frame = model_frame.assign(test_set=ev.test_set_labels(model_frame, quick=False))
    dev, tests = frame[frame["split"] == "dev"], {"out": frame[frame["test_set"] == "out"]}
    lost = dev[dev["y"] != 3]                   # three tree counts, but only two thresholds
    [row] = ev.refit(REFIT[2], REAL_SPEC, lost, tests)
    assert row["note"] and np.isnan(row["rps"]) and row["n_train"] == len(lost)
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert all(text in warning for text in ("candidate_3", "F5", row["note"]))
    caplog.clear()
    monkeypatch.setattr(mc, "LOGIT_MAX_ITER", 1)
    [row] = ev.refit(REFIT[0], REAL_SPEC, dev, tests)
    assert "converge" in row["note"] and np.isnan(row["accuracy"])
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert all(text in warning for text in ("candidate_1", "F1", "converge"))


@pytest.mark.parametrize("candidate, params", [
    (0, {"no_such_setting": 1}), (1, {"max_depth": 3.0}), (1, {"max_depth": "deep"}), (2, {"max_depth": 3.0}),
    (1, {"learning_rate": "fast"}), (1, {"max_bin": 2.5}), (2, {"max_bin": 2.5}), ("F2", {"C": "typo"}),
    ("F3", {"max_depth": 3.0})])
def test_a_refit_with_a_setting_of_the_wrong_kind_stops(model_frame, candidate, params):
    """That is a mistake in the code and no failed fit. For F4 and F5 XGBoost gives a plain ValueError."""
    dev = model_frame[model_frame["split"] == "dev"]
    wrong = REFIT[candidate] if isinstance(candidate, int) else {
        "slot": 1, "family": candidate, "n_trees": None, "temperature": None}
    with pytest.raises((TypeError, ValueError)):
        ev.refit(wrong | {"params": params}, REAL_SPEC, dev, {"out": dev[:50]})


def test_a_refit_of_the_multinomial_logit_that_does_not_settle_keeps_its_figures(model_frame, caplog):
    """It is only a little off, which is no failure. The note says so in the table."""
    dev = model_frame[model_frame["split"] == "dev"]
    f2 = {"slot": 1, "family": "F2", "params": {"max_iter": 1}, "n_trees": None, "temperature": None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        [row] = ev.refit(f2, REAL_SPEC, dev, {"out": dev[:50]})
    assert "converge" in row["note"] and np.isfinite(row["rps"]) and not caplog.records


# ---------------------------------------------------------------- the whole script, --quick

def test_dev_rows_carry_out_of_fold_predictions(quick_model_dir):
    q = quick_model_dir / "model" / "quick"
    allp = pd.read_csv(q / "predictions_all_runs.csv", dtype={"osm_key": str})
    oof = pd.read_csv(q / "oof_predictions.csv", dtype={"osm_key": str})
    row = allp[allp["prediction_type"] == "oof"].iloc[0]
    src = oof[(oof["osm_key"] == row["osm_key"]) & (oof["model"] == "candidate_1")].iloc[0]
    assert row["candidate_1_p0"] == pytest.approx(src["p0"]) and set(allp["prediction_type"]) == {"oof", "final"}
    assert not {"test", "test_in"} & set(allp["split"].dropna())


def test_quick_evaluation_writes_the_core_keys_and_no_lock(quick_model_dir):
    q = quick_model_dir / "model" / "quick"
    m = read_metrics(q)
    assert CORE_KEYS <= set(m)
    assert set(m["overall"]) == {"out", "in"}
    assert set(m["overall"]["out"]) == set(m["overall"]["in"]) == set(MODELS)
    assert set(pd.read_csv(q / "test_predictions.csv")["test_set"]) == {"out", "in"}
    assert json.loads((q / "candidates.json").read_text())["openings"] == []


def test_quick_evaluation_writes_every_key_and_file(quick_model_dir):
    q = quick_model_dir / "model" / "quick"
    m = read_metrics(q)
    assert METRICS_KEYS <= set(m)                                   # the key list in "Artifact schemas"
    for name in OUTPUTS:
        assert (q / name).exists()
    sensitivity, segments = pd.read_csv(q / "sensitivity.csv"), pd.read_csv(q / "segments.csv")
    assert set(sensitivity["check"]) == set(CHECKS) and {"out", "in", "pooled"} == set(sensitivity["test_set"])
    # On the runs of a check the frozen candidate has the figures that its stored predictions give.
    runs = mc.read_table(quick_model_dir / "model" / tm.DATA_NAME).set_index("osm_key")
    test = mc.read_table(q / "test_predictions.csv").query("test_set == 'out' and model == 'candidate_2'")
    test = test[(runs.loc[test["osm_key"], "length_m"] >= 100).to_numpy()]
    [row] = sensitivity.query("check == 'min_length_100' and fit == 'frozen' and test_set == 'out' and model == 'candidate_2'"
                              ).to_dict("records")
    assert row["n_test"] == len(test) and row["rps"] == pytest.approx(mm.rps(test["y"].to_numpy(int), test[PROBA].to_numpy()))
    assert {"out", "in"} == set(segments["test_set"]) and set(segments["model"]) == set(MODELS)
    # No resort has the 20 runs that the segment "resort" asks for: the largest has 19 stand-ins.
    assert {"mapped_as", "country", "all runs", "ctx_missing", *cd.FLAGS} <= set(segments["segment"])
    assert set(m["interpretation"]) == {"coefficients", "importance", "partial_dependence", "contributions"}
    assert set(m["interpretation"]["importance"]) == set(m["group_bias"]) == set(m["merge_check"]) == set(MODELS[:3])
    assert {"unit", "group_id", "n", "mean_residual"} == set(m["group_bias"]["candidate_1"]["rows"][0])
    assert m["group_bias"]["candidate_1"]["icc"] is not None and set(m["largest_group_effect"]) >= set(MODELS)
    for key in ("secondary", "group_bias", "sensitivity", "stability"):
        assert m["notes"][key]


def test_the_summary_says_how_often_the_official_rating_is_given(quick_model_dir, capsys):
    metrics = read_metrics(quick_model_dir / "model" / "quick")
    ev.print_summary(metrics)
    lines = capsys.readouterr().out.splitlines()
    heads = [i for i, line in enumerate(lines)
             if all(words in line for words in ("same", "harder", "easier", "within 1", "within 2"))]
    assert len(heads) == 2                                                          # one table per test set
    for head, by_model in zip(heads, metrics["overall"].values(), strict=True):
        for line, model in zip(lines[head + 1:head + 1 + len(MODELS)], MODELS, strict=True):        # one line per model
            shares = [by_model[model][key] for key in ("accuracy", "over_rate", "under_rate", "within_one", "within_two")]
            assert line.split() == [model, f"{by_model[model]['n']:,}", *(f"{100 * share:.1f}%" for share in shares)]


def test_quick_errors_cover_all_rated_runs_with_the_recommended_model(quick_model_dir):
    q = quick_model_dir / "model" / "quick"
    errors = pd.read_csv(q / "difficulty_model_errors.csv")
    runs = mc.read_table(q / "predictions_all_runs.csv").set_index("osm_key")
    recommended = json.loads((q / "candidates.json").read_text())["recommended"]
    own = runs.loc[errors["osm_key"]]
    data = mc.read_table(quick_model_dir / "model" / tm.DATA_NAME).set_index("osm_key")
    assert errors["mapped_as"].tolist() == data.loc[errors["osm_key"], "mapped_as"].tolist()
    assert len(errors) == mc.TOP_ERRORS and (own["status"] == "model").all()
    assert set(errors["prediction_type"]) == {"oof", "final"}
    assert errors["score"].tolist() == pytest.approx(own[f"candidate_{recommended}_score"].tolist(), abs=1e-3)
    page = (q / "difficulty_model_errors.html").read_text(encoding="utf-8")
    assert errors["osm_link"][0] in page and f"candidate {recommended}" in page


def test_quick_evaluation_uses_the_stand_ins_only(quick_model_dir, model_frame):
    q, stand_in = quick_model_dir / "model" / "quick", tm.quick_standins(model_frame)
    test, everything = mc.read_table(q / "test_predictions.csv"), mc.read_table(q / "predictions_all_runs.csv")
    assert list(test) == PREDICTION_COLUMNS and len(test) == 6 * (stand_in != "").sum()
    for test_set, own in test.groupby("test_set"):
        assert set(own["osm_key"]) == set(model_frame.loc[stand_in == test_set, "osm_key"])
    kind = everything.set_index("osm_key")["prediction_type"]
    allowed = model_frame[(model_frame["split"] == "dev") | (model_frame["status"] == "score_only")]
    assert kind.index.tolist() == allowed["osm_key"].tolist()
    assert (kind == "oof").tolist() == ((allowed["status"] == "model") & (stand_in[allowed.index] == "")).tolist()
    bootstrap, metrics = pd.read_csv(q / "bootstrap.csv"), read_metrics(q)
    frozen = json.loads((q / "candidates.json").read_text())
    assert bootstrap.groupby(["test_set", "model"])["draw"].nunique().eq(50).all() and metrics["quick"] is True
    assert metrics["candidates_md5"] == frozen["candidates_md5"] and metrics["rules_hash"] == ev.rules_hash()
    assert metrics["bootstrap"] == {"draws": 50, "seeds": mc.BOOTSTRAP_SEEDS} and metrics["config_hash"] == mc.config_hash()
    assert pd.Timestamp(metrics["started"]) <= pd.Timestamp(metrics["finished"])


@pytest.fixture
def quick_copy(quick_model_dir, tmp_path):
    """A copy of the quick run's data folder to change, whose results count as up to date."""
    shutil.copytree(quick_model_dir, tmp_path / "copy")
    q = tmp_path / "copy" / "model" / "quick"
    edit_json(q / "metrics.json", inputs=ev.input_signatures(q, tmp_path / "copy" / "model" / tm.DATA_NAME))
    return tmp_path / "copy"


@pytest.fixture
def fast(monkeypatch):
    """Five bootstrap draws instead of 1,000 (the setting itself would change config_hash()), and no slow analyses.

    interpretation and sensitivity have tests of their own, and quick_model_dir ran both as they are.
    """
    draw = mm.group_bootstrap
    monkeypatch.setattr(mm, "group_bootstrap", lambda y, proba, groups, draws, seed: draw(y, proba, groups, 5, seed))
    monkeypatch.setattr(ev, "interpretation", lambda *args: {})
    monkeypatch.setattr(ev, "sensitivity", lambda *args: pd.DataFrame([{"check": "made up"}], columns=ev.SENSITIVITY_COLUMNS))


def test_quick_evaluation_runs_again_only_when_needed(quick_copy, fast, monkeypatch, caplog, capsys):
    argv, before = ["--data-dir", str(quick_copy), "--quick", "--jobs", "1"], contents(quick_copy)
    evaluate, runs = ev.evaluate, []
    monkeypatch.setattr(ev, "evaluate", lambda *args: runs.append(args) or evaluate(*args))
    with caplog.at_level(logging.INFO):
        ev.main(argv)
        ev.main([*argv, "--report"])
    assert caplog.text.count("up to date") == 2 and contents(quick_copy) == before and not runs
    text = capsys.readouterr().out
    assert all(word in text for word in ("out-of-resort", "in-resort", "accuracy", "candidate_3", "B0"))
    ev.main([*argv, "--force", "--report"])
    assert contents(quick_copy) == before and "candidate_3" in capsys.readouterr().out and len(runs) == 1
    changes = [("bootstrap.csv", None), ("sensitivity.csv", None), ("metrics.json", {"rules_hash": "other"}),
               ("metrics.json", {"candidates_md5": "other"}), ("metrics.json", {"inputs": {}})]
    for count, (name, change) in enumerate(changes, start=2):
        path = quick_copy / "model" / "quick" / name
        path.unlink() if change is None else edit_json(path, **change)
        ev.main(argv)
        assert len(runs) == count and set(contents(quick_copy)) == set(before)
        ev.main(argv)
        assert len(runs) == count               # up to date again
    ev.main([*argv, "--force"])
    assert len(runs) == len(changes) + 2 and openings(quick_copy / "model" / "quick" / "candidates.json") == []


def test_results_are_up_to_date_only_with_every_file(quick_copy):
    folder = quick_copy / "model" / "quick"
    metrics = read_metrics(folder)
    facts = folder, metrics["candidates_md5"], metrics["inputs"], metrics["rules_hash"]
    assert ev.is_current(*facts) and set(OUTPUTS) == {*ev.RESULT_NAMES, "metrics.json"}
    for name in OUTPUTS:
        (folder / name).rename(folder / "away")
        assert not ev.is_current(*facts), name
        (folder / "away").rename(folder / name)
    assert ev.is_current(*facts)


def test_quick_and_final_test_exclude_each_other(quick_copy, capsys):
    before = contents(quick_copy)
    with pytest.raises(SystemExit):
        ev.main(["--data-dir", str(quick_copy), "--quick", "--final-test"])
    assert "--final-test" in capsys.readouterr().err and contents(quick_copy) == before


def test_quick_evaluation_asks_for_a_quick_training_when_the_settings_changed(quick_copy, monkeypatch):
    before = contents(quick_copy)
    monkeypatch.setattr(mc, "GATE_SE", mc.GATE_SE + 1)
    with pytest.raises(SystemExit, match="configuration changed.*; run train_models.py --quick again$"):
        ev.main(["--data-dir", str(quick_copy), "--quick"])
    assert contents(quick_copy) == before


# ---------------------------------------------------------------- the whole script, on the real test sets

@pytest.fixture
def trained(quick_model_dir, tmp_path, fast):
    """A data folder in which the candidates are frozen and the test sets were never opened.

    These are the models of the quick run at the real place, with a pretend prediction for every development run, because
    that of the quick run leaves out its stand-ins.
    """
    model = tmp_path / "model"
    shutil.copytree(quick_model_dir / "model" / "quick", model, ignore=shutil.ignore_patterns(*OUTPUTS))
    for name in ("difficulty_model_data.csv", "difficulty_cleaning.json", "difficulty_dataset.json"):
        shutil.copy(quick_model_dir / "model" / name, model / name)
    dev, _ = tm.load_training_rows(tmp_path)
    models = ev.load_models(model)
    raw = {name: tm.class_probabilities(saved["model"], dev) for name, saved in models.items()}
    tm.prediction_table(models, raw, dev).to_csv(model / "oof_predictions.csv", index=False)
    edit_json(model / "development.json", oof_md5=tm.oof_md5(model))
    return tmp_path


def test_without_final_test_nothing_is_scored(trained, capsys):
    before = contents(trained)
    for flags in ([], ["--force"], ["--report"], ["--report", "--final-test"]):
        ev.main(["--data-dir", str(trained), "--jobs", "1", *flags])
        assert "--final-test" in capsys.readouterr().out
    assert not (trained / "model" / "test_predictions.csv").exists() and contents(trained) == before
    assert openings(trained / "model" / "candidates.json") == []


def test_final_test_scores_both_test_sets_once(trained, model_frame, caplog, capsys):
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1"]
    ev.main([*argv, "--final-test"])
    [opening] = openings(model / "candidates.json")
    assert opening["completed_at"] and not list(model.glob("tmp_*"))
    test, everything = mc.read_table(model / "test_predictions.csv"), mc.read_table(model / "predictions_all_runs.csv")
    metrics = read_metrics(model)
    for test_set, split in (("out", "test"), ("in", "test_in")):
        for _, own in test[test["test_set"] == test_set].groupby("model"):
            assert own["osm_key"].tolist() == model_frame.loc[model_frame["split"] == split, "osm_key"].tolist()
        assert metrics["overall"][test_set]["B0"]["n"] == (model_frame["split"] == split).sum()
    assert everything["osm_key"].tolist() == model_frame["osm_key"].tolist() and not metrics["quick"]
    assert (everything["prediction_type"] == "oof").tolist() == (model_frame["split"] == "dev").tolist()
    assert "candidate_1" in capsys.readouterr().out

    before = contents(trained)
    with caplog.at_level(logging.INFO):
        for flags in ([], ["--final-test"], ["--force"], ["--report"], ["--final-test", "--force", "--report"]):
            ev.main([*argv, *flags])
    assert caplog.text.count("up to date") == 5 and contents(trained) == before
    assert "candidate_1" in capsys.readouterr().out                 # of --report


def test_analyses_are_repeated_without_another_look(trained, monkeypatch, capsys):
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1", "--final-test"]
    ev.main(argv)
    first, metrics = contents(model), read_metrics(model)

    def never(*args):
        raise AssertionError("the test runs were scored again")

    monkeypatch.setattr(ev, "score_models", never)
    monkeypatch.setattr(ev, "open_test", never)
    ev.main([*argv, "--force"])
    edit_json(model / "metrics.json", rules_hash="other")           # the code changed since
    capsys.readouterr()
    ev.main(argv[:-1])
    assert "without another look" in capsys.readouterr().out and read_metrics(model)["rules_hash"] == "other"
    ev.main(argv)
    again = read_metrics(model)
    assert {key: again[key] for key in METRICS_KEYS} == {key: metrics[key] for key in METRICS_KEYS}
    after = contents(model)
    assert {name for name in after if after[name] != first[name]} <= {"metrics.json"} and set(after) == set(first)


def test_refits_start_only_when_the_predictions_are_saved(trained, monkeypatch):
    """leave_band_out fits on test runs, so nothing may be scored after it."""
    model, seen = trained / "model", []

    def look(*args):
        frozen = json.loads((model / "candidates.json").read_text())
        seen.append((ev.was_scored(frozen), (model / "test_predictions.csv").exists()))
        raise RuntimeError("crash")

    monkeypatch.setattr(ev, "sensitivity", look)
    with pytest.raises(RuntimeError, match="crash"):
        ev.main(["--data-dir", str(trained), "--jobs", "1", "--final-test"])
    assert seen == [(True, True)] and not (model / "metrics.json").exists()


def test_a_crash_while_scoring_does_not_count_twice(trained, monkeypatch):
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1", "--final-test"]

    def crash(*args):
        raise RuntimeError("crash")

    for name, written in (("score_models", False), ("complete_opening", True), ("evaluate", True)):
        with monkeypatch.context() as broken, pytest.raises(RuntimeError):
            broken.setattr(ev, name, crash)
            ev.main(argv)
        assert (model / "test_predictions.csv").exists() is written and not (model / "metrics.json").exists()
        [opening] = openings(model / "candidates.json")
        assert (opening["completed_at"] is not None) is (name == "evaluate")
    scored = (model / "test_predictions.csv").read_bytes()
    ev.main(argv)
    assert len(openings(model / "candidates.json")) == 1 and (model / "test_predictions.csv").read_bytes() == scored


def test_other_candidates_need_a_look_of_their_own(trained):
    """Predictions of earlier candidates are ignored, also when a run that was to replace them did not finish."""
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1", "--final-test"]
    ev.main(argv)
    path = model / "test_predictions.csv"
    frozen, scored = json.loads((model / "candidates.json").read_text()), path.read_bytes()
    path.write_text("left by other candidates")
    edit_json(model / "candidates.json", openings=[frozen["openings"][0] | {"candidates_md5": "other"}])
    edit_json(model / "metrics.json", candidates_md5="other")
    ev.main(argv)
    assert len(openings(model / "candidates.json")) == 2 and path.read_bytes() == scored
    path.write_text("left by other candidates")
    unfinished = {"candidates_md5": "other", "opened_at": "2027-01-01", "completed_at": None}
    edit_json(model / "candidates.json", openings=[*frozen["openings"], unfinished])
    edit_json(model / "metrics.json", rules_hash="other")
    ev.main(argv)
    assert len(openings(model / "candidates.json")) == 3 and path.read_bytes() == scored


def assert_refused(data_dir, message, capsys):
    """Check that --final-test stops with this message, that a call without it announces just that, and that no file changes."""
    argv, before = ["--data-dir", str(data_dir), "--jobs", "1"], contents(data_dir)
    capsys.readouterr()
    for flags in ([], ["--report"]):
        ev.main([*argv, *flags])
        text = capsys.readouterr().out
        assert message in text and "would stop" in text and "without another look" not in text
    with pytest.raises(SystemExit) as stop:
        ev.main([*argv, "--final-test"])
    assert message in str(stop.value) and contents(data_dir) == before
    # Once the test sets were opened, train_models.py refuses to train again. So that is no way out then.
    opened = bool(openings(data_dir / "model" / "candidates.json"))
    assert ("; run train_models.py again" in str(stop.value)) is not opened
    assert ("restore" in str(stop.value) and "--refreeze" in str(stop.value)) is opened


def test_a_dataset_written_again_needs_no_training_and_no_second_look(trained, capsys):
    """The advice of the pages (model_dashboard.data_problem) for a file with other times but the same modelled runs."""
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1"]

    def advice():
        frozen, development, metrics = (ev.read_json(model / name) for name in (
            "candidates.json", "development.json", "metrics.json"))
        found = (model / tm.DATA_NAME).stat()
        return md.data_problem(frozen, development, metrics, [found.st_size, found.st_mtime_ns])

    def write_again():
        with (model / tm.DATA_NAME).open("a") as file:
            file.write("\n")

    edit_json(model / "development.json", quick=False)          # the models of the quick run stand for those of a full one
    write_again()
    assert "evaluate_models.py without --final-test: it opens nothing" in advice()
    before = contents(trained)
    ev.main(argv)
    assert "would stop" not in capsys.readouterr().out and contents(trained) == before      # the models can be tested as they are
    ev.main([*argv, "--final-test"])
    assert advice() == ""
    write_again()
    assert "evaluate_models.py --final-test again" in advice()
    scored = (model / "test_predictions.csv").read_bytes()
    ev.main([*argv, "--final-test"])
    assert advice() == "" and len(openings(model / "candidates.json")) == 1
    assert (model / "test_predictions.csv").read_bytes() == scored


def change_code(model, *names):
    """Make development.json say that these modules were others when the models were trained."""
    then = json.loads((model / "development.json").read_text())["rules"]
    edit_json(model / "development.json", rules=then | {"code_md5": then["code_md5"] | dict.fromkeys(names, "other")})


@pytest.mark.parametrize("opened, change, message", [
    *((opened, change, message) for opened in (False, True) for change, message in (
        ("data", "modeling data changed"), ("spec", "not all from the training"), ("development", "not all from the training"),
        ("models", "the model files are not those of this training"),
        ("oof", "oof_predictions.csv is not that of this training"))),
    (False, "code", "(model_metrics.py, variable_analysis.py); run train_models.py again")])
def test_final_test_refuses_what_was_not_frozen(trained, opened, change, message, capsys):
    model = trained / "model"
    if opened:
        ev.main(["--data-dir", str(trained), "--jobs", "1", "--final-test"])
        edit_json(model / "metrics.json", rules_hash="other")
    if change == "data":
        mc.read_table(model / tm.DATA_NAME).assign(length_m=1.0).to_csv(model / tm.DATA_NAME, index=False)
    elif change == "spec":
        edit_json(model / "feature_spec.json", tree=SPEC["tree"])
    elif change == "models":
        shutil.copy(model / "models" / "candidate_2.joblib", model / "models" / "candidate_1.joblib")
    elif change == "oof":
        mc.read_table(model / "oof_predictions.csv")[::-1].to_csv(model / "oof_predictions.csv", index=False)
    elif change == "code":
        change_code(model, "variable_analysis.py", "model_metrics.py")
    else:                                       # models of a training that stopped before the freeze
        edit_json(model / "development.json", candidates_md5="other")
    assert_refused(trained, message, capsys)
    assert len(openings(model / "candidates.json")) == opened           # no look, or no other than the one before


def test_changed_code_is_no_reason_to_stop_once_the_predictions_are_saved(trained, capsys):
    """And never when only train_models.py was edited, which check_lock forgives too."""
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1", "--final-test"]
    then = json.loads((model / "development.json").read_text())["rules"]
    assert "train_models.py" not in then["code_md5"]
    edit_json(model / "development.json", rules=then | {"script_md5": "other"})
    ev.main(argv)
    first = read_metrics(model)
    change_code(model, "model_metrics.py")
    edit_json(model / "metrics.json", rules_hash="other")
    capsys.readouterr()
    ev.main(argv[:-1])
    assert "without another look" in capsys.readouterr().out
    ev.main(argv)
    assert read_metrics(model)["overall"] == first["overall"] and len(openings(model / "candidates.json")) == 1


@pytest.mark.parametrize("state", ["never opened", "crashed while scoring", "predictions lost"])
def test_other_settings_are_refused_while_there_are_no_saved_predictions(trained, state, monkeypatch, capsys):
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1", "--final-test"]
    if state == "crashed while scoring":
        with monkeypatch.context() as broken, pytest.raises(ZeroDivisionError):
            broken.setattr(ev, "score_models", lambda *args: 1 / 0)
            ev.main(argv)
    elif state == "predictions lost":
        ev.main(argv)
        (model / "test_predictions.csv").unlink()
    monkeypatch.setattr(mc, "GATE_SE", mc.GATE_SE + 1)
    assert_refused(trained, "configuration changed", capsys)


def test_settings_may_change_once_the_predictions_are_saved(trained, monkeypatch, caplog, capsys):
    """An analysis can need another setting after the test. That must not cost a second look at the test runs."""
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1"]
    ev.main([*argv, "--final-test"])
    first, metrics, frozen = contents(model), read_metrics(model), json.loads((model / "candidates.json").read_text())
    assert metrics["config_hash"] == frozen["config_hash"] and "settings" not in caplog.text
    assert len(pd.read_csv(model / "sensitivity.csv")) == 1 and "left out" not in metrics["notes"]["sensitivity"]

    monkeypatch.setattr(mc, "INTERVAL_PERCENTILES", (25, 75))
    capsys.readouterr()
    ev.main(argv)
    text = capsys.readouterr().out
    assert "without another look" in text and "settings" in text and contents(model) == first
    ev.main([*argv, "--final-test"])
    again, after = read_metrics(model), contents(model)
    changed = {name for name in after if after[name] != first[name]}
    assert "settings" in caplog.text and changed == {"metrics.json", "sensitivity.csv"}
    assert again["overall"] == metrics["overall"] and again["candidates_md5"] == metrics["candidates_md5"]
    old, new = (m["intervals"]["out"]["candidate_1"]["rps"] for m in (metrics, again))
    assert old["low"] < new["low"] <= new["high"] < old["high"]         # worked out with the new setting
    assert again["config_hash"] == mc.config_hash() != frozen["config_hash"]
    # A refit with other settings than those of the freeze would say nothing about the frozen candidates.
    refits = pd.read_csv(model / "sensitivity.csv")
    assert refits.empty and list(refits) == ev.SENSITIVITY_COLUMNS and "left out" in again["notes"]["sensitivity"]
    ev.main([*argv, "--final-test"])
    assert contents(model) == after                                     # up to date again


def test_a_new_predictor_on_the_list_counts_as_changed_data(trained, monkeypatch, capsys):
    """The signature of the data covers the allowed predictors, so with a longer list it can't even be taken."""
    ev.main(["--data-dir", str(trained), "--jobs", "1", "--final-test"])
    monkeypatch.setattr(mc, "ALLOWLIST", [*mc.ALLOWLIST, "new_predictor"])
    assert_refused(trained, "modeling data changed", capsys)


def test_final_test_stops_before_writing_predictions_that_fail_the_checks(trained, monkeypatch, capsys):
    score = ev.score_models
    monkeypatch.setattr(ev, "score_models", lambda *args: score(*args).assign(p0=np.nan))
    with pytest.raises(SystemExit, match="[Ss]elf-checks failed"):
        ev.main(["--data-dir", str(trained), "--jobs", "1", "--final-test"])
    assert "add up" in capsys.readouterr().out and not any((trained / "model" / name).exists() for name in OUTPUTS)
    assert openings(trained / "model" / "candidates.json")[0]["completed_at"] is None


@pytest.mark.parametrize("name, file", [("candidate_1", "candidate_1.joblib"), ("B1", "baseline_B1.joblib")])
def test_final_test_notices_models_that_did_not_make_the_stored_predictions(trained, name, file, capsys):
    """A training with --refreeze can choose the same candidates again and still leave another model, like an edited B1."""
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1", "--final-test"]
    ev.main(argv)
    edit_json(model / "metrics.json", rules_hash="other")
    shutil.copy(model / "models" / "candidate_2.joblib", model / "models" / file)
    edit_json(model / "development.json", model_md5=tm.model_md5(model))
    before = contents(trained)
    with pytest.raises(SystemExit, match="[Ss]elf-checks failed"):
        ev.main(argv)
    text = capsys.readouterr().out
    assert f"the models now give the test runs: {name}." in text and "Restore the model files" in text
    assert "LOGIT_CLIP" not in text
    assert contents(trained) == before


def test_final_test_names_a_changed_setting_that_can_change_the_predictions(trained, monkeypatch, capsys):
    """LOGIT_CLIP is used when a temperature is applied, so it reaches the predictions of the frozen candidates."""
    model, argv = trained / "model", ["--data-dir", str(trained), "--jobs", "1", "--final-test"]
    ev.main(argv)
    frozen = json.loads((model / "candidates.json").read_text())
    scaled = [f"candidate_{c['slot']}" for c in frozen["candidates"] if c["temperature"]]
    assert scaled                               # or this test would check nothing
    monkeypatch.setattr(mc, "LOGIT_CLIP", 0.1)
    before = contents(trained)
    with pytest.raises(SystemExit, match="[Ss]elf-checks failed"):
        ev.main(argv)
    text = capsys.readouterr().out
    assert f"the models now give the test runs: {', '.join(scaled)}." in text and "LOGIT_CLIP" in text
    assert contents(trained) == before


@pytest.mark.parametrize("name, script", [("difficulty_model_data.csv", "clean_dataset.py"),
                                          ("candidates.json", "train_models.py"),
                                          ("oof_predictions.csv", "train_models.py"),
                                          ("models/baseline_B2.joblib", "train_models.py")])
def test_main_needs_the_results_of_the_training(trained, name, script):
    (trained / "model" / name).unlink()
    with pytest.raises(SystemExit, match=f"Run difficulty_model/{script}"):
        ev.main(["--data-dir", str(trained), "--final-test"])
