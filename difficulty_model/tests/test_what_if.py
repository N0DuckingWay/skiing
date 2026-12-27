"""Tests for what_if.py: what the 3D page needs to rate a run as if it lay at another resort.

Run with:  python -m pytest difficulty_model/tests
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import model_config as mc  # noqa: E402
import ordinal_models as om  # noqa: E402
import train_models as tm  # noqa: E402
import what_if as wi  # noqa: E402
from conftest import GROUP_SPEC, fit_small  # noqa: E402

G = mc.BLOCKS["G"]


def everyone(runs: pd.DataFrame) -> np.ndarray:
    """The mask that asks for every run."""
    return np.ones(len(runs), dtype=bool)


# ---------------------------------------------------------------- the models

def group_part(exported: dict, runs: pd.DataFrame) -> np.ndarray:
    """What the group columns add to the first weighted sums of an exported F1 or F6, by the words of export_model."""
    total = np.zeros((len(runs), 1))
    for column, step in exported["inputs"].items():
        x = runs[column].to_numpy(float)
        if step["clip"]:
            x = np.clip(x, *step["clip"])
        if step["fill"] is not None:
            x = np.where(np.isnan(x), step["fill"], x)
        x = np.log1p(x) if step["log"] else x
        x = x / 100 if step["share"] else x
        x = (x > 0).astype(float) if step["indicator"] else x
        total = total + ((x - step["mean"]) / step["scale"])[:, None] * np.array(step["weights"])
    return total


@pytest.mark.parametrize("at", [0, 1])
def test_the_fixed_part_and_the_group_part_give_the_weighted_sums_back(small_models, model_frame, at):
    saved = small_models[at]
    z, last = saved["model"][0].transform(model_frame), saved["model"][-1]
    right = (z @ last.coef_).to_numpy()[:, None] if at == 0 else z @ last.coefs_[0] + last.intercepts_[0]
    fixed = np.array([own["fixed"][0] for own in wi.run_inputs(model_frame, [saved], everyone(model_frame))])
    assert set(wi.export_model(saved)["inputs"]) == set(G) & set(saved["columns"])
    assert fixed + group_part(wi.export_model(saved), model_frame) == pytest.approx(np.asarray(right), abs=1e-6)


def test_the_steps_of_a_column_are_told_apart(small_models):
    inputs = wi.export_model(small_models[0])["inputs"]
    assert inputs["ctx_missing"]["indicator"] and inputs["ctx_missing"]["clip"] is None and not inputs["ctx_missing"]["log"]
    assert inputs["slope_p90_grp_rank"]["clip"] and not inputs["slope_p90_grp_rank"]["indicator"]
    assert wi.export_model(small_models[1])["inputs"]["grp_n_runs"]["log"]


def test_the_other_layers_of_the_network_and_the_cuts_of_the_logit_are_there(small_models):
    logit, net = (wi.export_model(small_models[at]) for at in (0, 1))
    last = small_models[1]["model"][-1]
    assert logit["kind"] == "logit" and logit["cuts"] == pytest.approx(small_models[0]["model"][-1].thresholds_)
    assert logit["floor"] == mc.PROB_FLOOR and net["kind"] == "net" and len(net["layers"]) == 1
    assert np.array(net["layers"][0]["weights"]) == pytest.approx(last.coefs_[1])
    assert net["layers"][0]["bias"] == pytest.approx(last.intercepts_[1])


def tree_margin(tree: dict, x: np.ndarray) -> float:
    """The leaf value of one row, by the words of export_model."""
    node = 0
    while tree["f"][node] >= 0:
        value = x[tree["f"][node]]
        left = tree["d"][node] == 1 if np.isnan(value) else np.float32(value) < tree["t"][node]
        node = tree["l"][node] if left else tree["r"][node]
    return tree["t"][node]


def test_the_exported_trees_give_the_answers_of_every_threshold(small_models, model_frame):
    saved, rows = small_models[2], model_frame.head(80)
    exported, prepared = wi.export_model(saved), saved["model"][0].transform(rows)
    assert exported["kind"] == "trees" and exported["columns"] == list(prepared.columns)
    assert [len(own["trees"]) for own in exported["thresholds"]] == [12, 15, 9]
    for own, fitted in zip(exported["thresholds"], saved["model"][-1].estimator_.estimators_, strict=True):
        margin = [own["base"] + sum(tree_margin(tree, x) for tree in own["trees"]) for x in prepared.to_numpy(float)]
        assert 1 / (1 + np.exp(-np.array(margin))) == pytest.approx(fitted.predict_proba(prepared)[:, 1], abs=1e-6)


def test_every_split_is_a_32_bit_number(small_models):
    values = [value for own in wi.export_model(small_models[2])["thresholds"] for tree in own["trees"] for value in tree["t"]]
    assert values == [float(np.float32(value)) for value in values]


def test_only_the_trees_the_model_uses_are_exported(model_frame, monkeypatch):
    monkeypatch.setitem(mc.FAMILY_PARAMS, "F5", {"n_estimators": 200, "early_stopping_rounds": 5, "learning_rate": 0.3})
    saved = fit_small(model_frame, "F5", {"max_depth": 3}, None)
    fitted, exported = saved["model"][-1], wi.export_model(saved)
    counts = [len(own["trees"]) for own in exported["thresholds"]]
    assert counts == [best + 1 for best in fitted.best_iteration_]
    assert counts != [own.get_booster().num_boosted_rounds() for own in fitted.estimator_.estimators_]      # it grew more
    prepared = saved["model"][0].transform(model_frame.head(20))
    for own, one in zip(exported["thresholds"], fitted.estimator_.estimators_, strict=True):
        margin = [own["base"] + sum(tree_margin(tree, x) for tree in own["trees"]) for x in prepared.to_numpy(float)]
        assert 1 / (1 + np.exp(-np.array(margin))) == pytest.approx(one.predict_proba(prepared)[:, 1], abs=1e-6)


def test_the_temperature_is_exported(small_models):
    assert [wi.export_model(saved)["temperature"] for saved in small_models] == [None] * 3
    assert wi.export_model(small_models[0] | {"temperature": 1.3})["temperature"] == 1.3


def test_a_family_without_an_export_gives_none():
    assert wi.export_model({"family": "F4", "model": None, "temperature": None}) is None


def test_a_group_column_that_becomes_a_curve_has_no_export(model_frame, monkeypatch):
    curve = GROUP_SPEC["linear"] | {"spline": ["slope_p90_grp_rank"]}
    monkeypatch.setitem(GROUP_SPEC, "linear", curve)
    assert wi.export_model(fit_small(model_frame, "F1", {}, None)) is None
    monkeypatch.setitem(GROUP_SPEC, "linear", curve | {"spline": ["slope_p90_deg"]})       # a curve of another column is no problem
    assert wi.export_model(fit_small(model_frame, "F1", {}, None))["kind"] == "logit"


def test_a_tree_with_a_categorical_split_stops_the_export(small_models):
    saved = copy.deepcopy(small_models[2])
    booster = saved["model"][-1].estimator_.estimators_[0].get_booster()
    content, columns = json.loads(bytes(booster.save_raw("json"))), list(saved["model"][0].get_feature_names_out())
    with pytest.raises(ValueError, match="other columns"):
        wi.read_trees(content, 5, columns[1:])
    content["learner"]["gradient_booster"]["model"]["trees"][3]["split_type"][0] = 1
    with pytest.raises(ValueError, match="categorical split"):
        wi.read_trees(content, 5, columns)


# ---------------------------------------------------------------- the runs

def test_here_is_the_finished_model_at_the_own_resort(small_models, model_frame):
    inputs = wi.run_inputs(model_frame, small_models, everyone(model_frame))
    for m, saved in enumerate(small_models):
        proba = tm.class_probabilities(saved["model"], model_frame)
        assert [own["here"]["c"][m] for own in inputs] == list(proba.argmax(1))
        assert [own["here"]["p"][m] for own in inputs] == np.rint(1000 * proba).astype(int).tolist()


def test_here_has_the_temperature_and_nothing_for_a_model_without_an_export(small_models, model_frame):
    warm, other = small_models[0] | {"temperature": 1.5}, small_models[1] | {"family": "F4"}
    own = wi.run_inputs(model_frame, [warm, other], everyone(model_frame))[0]
    proba = om.apply_temperature(tm.class_probabilities(warm["model"], model_frame.head(1)), 1.5)
    assert own["here"]["p"] == [np.rint(1000 * proba[0]).astype(int).tolist(), None]
    assert own["here"]["c"] == [int(proba[0].argmax()), None] and own["fixed"][1] is None


def test_here_holds_the_group_figures_of_the_dataset(small_models, model_frame):
    inputs = wi.run_inputs(model_frame, small_models, everyone(model_frame))
    stored = np.array([own["here"]["g"] for own in inputs], dtype=float)
    assert stored == pytest.approx(model_frame[G].to_numpy(float), rel=1e-6, nan_ok=True)
    small = model_frame.index[model_frame["ctx_missing"] == 1][0]
    assert inputs[small]["here"]["g"] == [None] * 10 + [1]


def test_only_the_wanted_runs_have_inputs(small_models, model_frame):
    wanted = everyone(model_frame)
    wanted[3] = False
    inputs = wi.run_inputs(model_frame, small_models, wanted)
    assert inputs[3] is None and all(own is not None for i, own in enumerate(inputs) if i != 3)
    assert inputs[4] == wi.run_inputs(model_frame, small_models, everyone(model_frame))[4]


def test_x_holds_the_tree_columns_as_32_bit_numbers(small_models, model_frame):
    columns = wi.tree_columns(small_models)
    assert columns == [c for c in small_models[2]["model"][0].get_feature_names_out() if c not in G]
    prepared = small_models[2]["model"][0].transform(model_frame)[columns].to_numpy(np.float32)
    x = np.array([own["x"] for own in wi.run_inputs(model_frame, small_models, everyone(model_frame))], dtype=float)
    assert np.array_equal(x.astype(np.float32), prepared, equal_nan=True)


def test_own_measures_the_top_from_the_lowest_run_of_the_group_that_was_not_dropped(small_models, model_frame):
    runs = model_frame.copy()
    group = runs["group_id"] == runs["group_id"].iloc[0]
    lowest = runs.loc[group, "ele_min"].idxmin()
    runs.loc[lowest, "status"] = "dropped"
    wanted = (runs["status"] != "dropped").to_numpy()
    at = runs.index[group & wanted][0]
    slope, steepest, length, vertical, top = wi.run_inputs(runs, small_models, wanted)[at]["own"]
    assert [slope, length, vertical] == list(runs.loc[at, ["slope_p90_deg", "length_m", "vertical_m"]])    # to the last digit
    assert steepest == runs.loc[at, "steepest_100m_deg"]
    assert top == runs.loc[at, "ele_max"] - runs.loc[group & wanted, "ele_min"].min()


# ---------------------------------------------------------------- the groups, and what all runs share

def test_the_terrain_of_a_group_is_sorted_and_complete(model_frame):
    terrain = wi.group_terrain(model_frame)
    assert set(terrain) == set(model_frame["group_id"])
    for group, own in terrain.items():
        runs = model_frame[model_frame["group_id"] == group]
        assert own["n"] == len(runs) == len(own["s"]) and own["high"] == runs["ele_max"].max() - runs["ele_min"].min()
        for name, column in zip("stlv", ("slope_p90_deg", "steepest_100m_deg", "length_m", "vertical_m")):
            assert own[name] == sorted(runs[column].dropna())


def test_dropped_runs_are_not_in_the_terrain_of_a_group(model_frame):
    runs = model_frame.copy()
    runs.loc[0, "status"] = "dropped"
    group = runs.loc[0, "group_id"]
    assert wi.group_terrain(runs)[group]["n"] == (runs["group_id"] == group).sum() - 1
    runs.loc[runs["group_id"] == group, "status"] = "dropped"
    assert group not in wi.group_terrain(runs)


def test_missing_values_are_left_out_of_the_sorted_lists(model_frame):
    missing = model_frame.loc[model_frame["steepest_100m_deg"].isna(), "group_id"].iloc[0]
    own = wi.group_terrain(model_frame)[missing]
    assert len(own["t"]) < own["n"] and not np.isnan(own["t"]).any()


def test_shared_has_the_models_and_the_settings_and_can_be_written_as_json(small_models, model_frame):
    shared = wi.shared([*small_models, {"family": "F4", "model": None, "temperature": None}], model_frame)
    assert [own and own["kind"] for own in shared["models"]] == ["logit", "net", "trees", None]
    assert shared["columns"] == wi.tree_columns(small_models) and set(shared["groups"]) == set(model_frame["group_id"])
    assert [shared[name] for name in ("min_runs", "iqr_per_sd", "z_limit", "logit_clip")] == [
        mc.MIN_GROUP_RUNS, mc.IQR_PER_SD, mc.GROUP_Z_LIMIT, mc.LOGIT_CLIP]
    inputs = wi.run_inputs(model_frame, small_models, everyone(model_frame))
    assert json.loads(json.dumps(shared, allow_nan=False)) and json.loads(json.dumps(inputs, allow_nan=False)) == inputs
