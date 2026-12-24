"""Tests of evaluate_models.py: the test lock, scoring the test runs, and what is worked out from the scores.

    python -m pytest difficulty_model/tests/test_evaluate_models.py
"""

import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax
from scipy.stats import binomtest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import train_models as tm  # noqa: E402
from conftest import CANDS, SPEC  # noqa: E402

MODELS = ["candidate_1", "candidate_2", "candidate_3", "B0", "B1", "B2"]    # the models of every table with one part per model
PROBA, RAW = [f"p{k}" for k in range(4)], [f"raw_p{k}" for k in range(4)]       # probability columns of the prediction files
PREDICTION_COLUMNS = ["osm_key", "group_id", "y", "model", "test_set", *PROBA, *RAW]    # columns of test_predictions.csv
CORE_KEYS = {"overall", "intervals", "per_class", "confusion", "deciles", "curves", "paired", "mcnemar", "agreement",
             "calibration", "in_vs_out"}                                        # results in metrics.json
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


@pytest.fixture
def quick_copy(quick_model_dir, tmp_path):
    """A copy of the quick run's data folder to change, whose results count as up to date."""
    shutil.copytree(quick_model_dir, tmp_path / "copy")
    q = tmp_path / "copy" / "model" / "quick"
    edit_json(q / "metrics.json", inputs=ev.input_signatures(q, tmp_path / "copy" / "model" / tm.DATA_NAME))
    return tmp_path / "copy"


@pytest.fixture
def few_draws(monkeypatch):
    """Five bootstrap draws instead of 1,000. Changing the setting itself would change config_hash()."""
    draw = mm.group_bootstrap
    monkeypatch.setattr(mm, "group_bootstrap", lambda y, proba, groups, draws, seed: draw(y, proba, groups, 5, seed))


def test_quick_evaluation_runs_again_only_when_needed(quick_copy, few_draws, monkeypatch, caplog, capsys):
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
    for count, (name, change) in enumerate([("bootstrap.csv", None), ("metrics.json", {"rules_hash": "other"}),
                                            ("metrics.json", {"candidates_md5": "other"}),
                                            ("metrics.json", {"inputs": {}})], start=2):
        path = quick_copy / "model" / "quick" / name
        path.unlink() if change is None else edit_json(path, **change)
        ev.main(argv)
        assert len(runs) == count and set(contents(quick_copy)) == set(before)
        ev.main(argv)
        assert len(runs) == count               # up to date again
    ev.main([*argv, "--force"])
    assert len(runs) == 6 and openings(quick_copy / "model" / "quick" / "candidates.json") == []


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
def trained(quick_model_dir, tmp_path, few_draws):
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
    assert {key: again[key] for key in CORE_KEYS} == {key: metrics[key] for key in CORE_KEYS}
    after = contents(model)
    assert {name for name in after if after[name] != first[name]} <= {"metrics.json"} and set(after) == set(first)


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


@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("change, message", [("data", "modeling data changed"), ("spec", "not all from the training"),
                                             ("development", "not all from the training"),
                                             ("models", "the model files are not those of this training")])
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
    else:                                       # models of a training that stopped before the freeze
        edit_json(model / "development.json", candidates_md5="other")
    assert_refused(trained, message, capsys)
    assert len(openings(model / "candidates.json")) == opened           # no look, or no other than the one before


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

    monkeypatch.setattr(mc, "INTERVAL_PERCENTILES", (25, 75))
    capsys.readouterr()
    ev.main(argv)
    text = capsys.readouterr().out
    assert "without another look" in text and "settings" in text and contents(model) == first
    ev.main([*argv, "--final-test"])
    again, after = read_metrics(model), contents(model)
    assert "settings" in caplog.text and {name for name in after if after[name] != first[name]} == {"metrics.json"}
    assert again["overall"] == metrics["overall"] and again["candidates_md5"] == metrics["candidates_md5"]
    old, new = (m["intervals"]["out"]["candidate_1"]["rps"] for m in (metrics, again))
    assert old["low"] < new["low"] <= new["high"] < old["high"]         # worked out with the new setting
    assert again["config_hash"] == mc.config_hash() != frozen["config_hash"]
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
