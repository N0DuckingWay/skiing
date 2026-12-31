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
import run_groups as rg  # noqa: E402
import train_models as tm  # noqa: E402
import what_if as wi  # noqa: E402
from conftest import GROUP_SPEC, fit_small  # noqa: E402
from test_resort_page import needs_jsc, run_js  # noqa: E402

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
    assert wi.export_model(small_models[1])["inputs"]["grp_vertical_m"]["log"]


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
    assert stored[:, 1:] == pytest.approx(model_frame[G].to_numpy(float), rel=1e-6, nan_ok=True)
    small = model_frame.index[model_frame["ctx_missing"] == 1][0]
    assert inputs[small]["here"]["g"] == [None] * 10 + [1]
    sizes = model_frame.groupby("group_id")["group_id"].transform("size")
    assert stored[:, 0] == pytest.approx(sizes.where(model_frame["ctx_missing"] == 0), nan_ok=True)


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


# ---------------------------------------------------------------- the page against Python

def as_if_at(live: pd.DataFrame, key: str, group: str) -> pd.DataFrame:
    """The run `key` with block G worked out as if it lay in `group`: added to it, with its base on the base there."""
    host, run = live[live["group_id"] == group], live[live["osm_key"] == key]
    lowest = live.loc[live["group_id"] == run["group_id"].iloc[0], "ele_min"].min()
    lift = host["ele_min"].min() - lowest
    run = run.assign(group_id=group, ele_min=run["ele_min"] + lift, ele_max=run["ele_max"] + lift)
    return run.assign(**rg.context_features(pd.concat([host, run], ignore_index=True)).iloc[-1].to_dict())


def by_the_page(tmp_path, runs: pd.DataFrame, models: list[dict], pairs: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """The figures (pairs, 10) and the probabilities before rounding (pairs, models, 4) that the page's script works out."""
    inputs = dict(zip(runs["osm_key"], wi.run_inputs(runs, models, everyone(runs))))
    wanted = {key: {"wi": inputs[key]} for key, _ in pairs}
    figures, proba = run_js(tmp_path, f"""const RULES={json.dumps(wi.shared(models, runs))}, W={json.dumps(wanted)},
        P={json.dumps(pairs)}, G={json.dumps(G)};
        const F=P.map(([key,group])=>groupFigures(W[key].wi.own,RULES.groups[group],RULES));
        print(JSON.stringify([F.map(own=>G.map(c=>own[c])),P.map(([key],i)=>probabilitiesAs(W[key].wi,F[i],RULES))]));""")
    return np.array(figures, dtype=float), np.array(proba, dtype=float)


def compare(tmp_path, runs: pd.DataFrame, models: list[dict], pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Check that the page and Python agree on these runs (key, group). The runs with their figures there, by Python."""
    there = pd.concat([as_if_at(runs, *pair) for pair in pairs], ignore_index=True)
    figures, proba = by_the_page(tmp_path, runs, models, pairs)
    assert figures == pytest.approx(there[G].to_numpy(float), abs=1e-9, nan_ok=True)
    for m, saved in enumerate(models):
        assert proba[:, m] == pytest.approx(wi.finished_probabilities(saved, there), abs=1e-6), saved["family"]
    return there


def key_in(runs: pd.DataFrame, group: str) -> str:
    """The first run of a group."""
    return runs.loc[runs["group_id"] == group, "osm_key"].iloc[0]


def sized(runs: pd.DataFrame, group: str, n: int) -> pd.DataFrame:
    """The runs, with only the first n of a group."""
    return runs[(runs["group_id"] != group) | (runs.groupby("group_id").cumcount() < n)].reset_index(drop=True)


@needs_jsc
def test_page_and_python_give_the_same_figures_and_probabilities(tmp_path, small_models, model_frame):
    groups = sorted(model_frame["group_id"].unique())
    pairs = [(key, groups[(i + step) % len(groups)]) for i, key in enumerate(model_frame["osm_key"]) for step in (0, 7, 19)]
    there = compare(tmp_path, model_frame, small_models, [(key, group) for key, group in pairs
                                                          if group != model_frame.set_index("osm_key")["group_id"][key]])
    assert set(there["ctx_missing"]) == {0, 1} and len(there) > 1500


@needs_jsc
@pytest.mark.parametrize("n, missing", [(6, 1), (7, 0)])
def test_with_too_few_runs_there_nothing_is_compared(tmp_path, small_models, model_frame, n, missing):
    """The run itself counts: 7 there and this one are 8, the smallest group that is compared."""
    runs = sized(model_frame, "g5", n)
    there = compare(tmp_path, runs, small_models, [(key_in(runs, "g1"), "g5")])
    assert there["ctx_missing"].tolist() == [missing] and there[G[:-1]].isna().all(axis=None) == bool(missing)


@needs_jsc
def test_a_run_beyond_everything_there_is_first_and_at_the_top(tmp_path, small_models, model_frame):
    runs, key = model_frame.copy(), key_in(model_frame, "g1")
    beyond = {"slope_p90_deg": 80.0, "steepest_100m_deg": 80.0, "length_m": 30_000.0, "vertical_m": 5000.0, "ele_max": 9000.0}
    runs.loc[runs["osm_key"] == key, list(beyond)] = list(beyond.values())
    there = compare(tmp_path, runs, small_models, [(key, "g5")]).iloc[0]
    assert [there[c] for c in G if c.endswith("_rank")] == [1] * 4 and there["ele_top_rel"] == 1


@needs_jsc
def test_a_missing_figure_leaves_only_its_own_rank_empty(tmp_path, small_models, model_frame):
    has = model_frame["steepest_100m_deg"].isna() & (model_frame["group_id"] != "g5")
    there = compare(tmp_path, model_frame, small_models, [(model_frame.loc[has, "osm_key"].iloc[0], "g5")]).iloc[0]
    assert [c for c in G if pd.isna(there[c])] == ["steepest_100m_grp_rank"]


@needs_jsc
def test_equal_values_share_their_rank(tmp_path, small_models, model_frame):
    runs, key = model_frame.copy(), key_in(model_frame, "g1")
    same = runs.loc[runs["group_id"] == "g5", "length_m"].iloc[:4].iloc[-1]
    runs.loc[(runs["group_id"] == "g5") & (runs.groupby("group_id").cumcount() < 3) | (runs["osm_key"] == key), "length_m"] = same
    there = compare(tmp_path, runs, small_models, [(key, "g5")]).iloc[0]
    host = runs.loc[runs["group_id"] == "g5", "length_m"]
    assert (host == same).sum() == 4 and there["length_grp_rank"] == ((host < same).sum() + 3) / (len(host) + 1)


@needs_jsc
def test_where_the_quartiles_are_equal_the_distance_is_0_or_at_its_limit(tmp_path, small_models, model_frame):
    runs, key = model_frame.copy(), key_in(model_frame, "g1")
    runs.loc[runs["group_id"] == "g5", "slope_p90_deg"] = 20.0
    for slope, z in ((20.0, 0), (20.5, mc.GROUP_Z_LIMIT), (19.5, -mc.GROUP_Z_LIMIT)):
        runs.loc[runs["osm_key"] == key, "slope_p90_deg"] = slope
        assert compare(tmp_path, runs, small_models, [(key, "g5")]).iloc[0]["slope_p90_grp_z"] == z


@needs_jsc
def test_a_value_equal_to_a_split_goes_right_as_in_xgboost(tmp_path, small_models, model_frame):
    """Such values differ from the split only as 64-bit numbers: 0.1 is not the 32-bit number nearest to it."""
    exported, runs, key = wi.export_model(small_models[2]), model_frame.copy(), key_in(model_frame, "g1")
    at = exported["columns"].index("slope_p90_deg")
    splits = {t for own in exported["thresholds"] for tree in own["trees"] for f, t in zip(tree["f"], tree["t"]) if f == at}
    assert len(splits) > 5
    for value in sorted(splits)[:6]:
        for own in (value, float(str(np.float32(value)))):
            runs.loc[runs["osm_key"] == key, "slope_p90_deg"] = own
            compare(tmp_path, runs, small_models, [(key, "g5")])


@needs_jsc
def test_a_temperature_and_a_network_with_two_hidden_layers(tmp_path, small_models, model_frame):
    deep = fit_small(model_frame, "F6", {"hidden_layer_sizes": [8, 5], "max_iter": 20}, None)
    models = [small_models[0] | {"temperature": 1.3}, deep, small_models[2] | {"temperature": 0.8}]
    compare(tmp_path, model_frame, models, [(key, "g5") for key in model_frame["osm_key"].iloc[:20]])


@needs_jsc
def test_a_moved_run_has_both_ratings_by_the_finished_model(tmp_path, small_models, model_frame):
    models = [*small_models[:2], small_models[2] | {"family": "F4"}]            # the third has no export
    key, inputs = key_in(model_frame, "g1"), wi.run_inputs(model_frame, models, everyone(model_frame))
    own = dict(zip(model_frame["osm_key"], inputs))[key]
    there = as_if_at(model_frame, key, "g5")
    moved, area, same, none, small = run_js(tmp_path, f"""const RULES={json.dumps(wi.shared(models, model_frame))};
        const run={{k:"w1",y:1,c:[3,3,3],p:[[0,0,0,1000]],w:["tiny_group","short"],wi:{json.dumps(own)},evidence:"dev"}};
        const g=RULES.groups, few={{...g.g5,n:3}};
        print(JSON.stringify([movedWay(run,g.g5,RULES),movedWay({{...run,area:true}},g.g5,RULES),movedWay(run,null,RULES),
          movedWay({{...run,c:null,p:null,wi:null}},g.g5,RULES),movedWay({{...run,w:[]}},few,RULES)]));""")
    proba = [wi.finished_probabilities(saved, there)[0] for saved in models[:2]]
    assert moved["c"] == [int(p.argmax()) for p in proba] + [None]
    assert np.array(moved["p"][:2]) == pytest.approx(1000 * np.array(proba), abs=0.501) and moved["p"][2] is None
    assert moved["here"] == {name: own["here"][name] for name in ("c", "p")} and moved["y"] == 1
    assert [moved["figures"][c] for c in G] == pytest.approx(there[G].iloc[0].to_list(), abs=1e-9)
    assert (moved["evidence"], area["evidence"], none["evidence"]) == ("moved", "moved_area", "")
    assert same["c"] == own["here"]["c"] and same["p"] == own["here"]["p"] and same["here"] == moved["here"]
    assert [same["figures"][c] for c in ["group_size", *G]] == own["here"]["g"] and none["c"] is None and "here" not in none
    assert moved["w"] == ["short"] and small["w"] == ["tiny_group"]             # the warning goes by the group there
