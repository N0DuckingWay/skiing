"""Tests of resort_viewer.py: what the data files hold, and that nothing about a held-back test run gets into them.

The tests run on a small made-up data folder (make_viewer_dir): twelve run lines and two run areas on a tilted plane. Its results
are made up as well.
Only test_the_readers_take_what_the_scripts_write takes what the scripts really write, from quick_model_dir (conftest.py).

    python -m pytest difficulty_model/tests/test_resort_viewer.py
"""

import functools
import io
import json
import os
import re
import sys
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import pyogrio
import pytest
import shapely

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))
sys.path.insert(0, str(PACKAGE_DIR.parent / "osm_data"))
sys.path.insert(0, str(PACKAGE_DIR.parent / "osm_data" / "tests"))

import dem_fixtures as fx  # noqa: E402
import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402
import resort_viewer as rv  # noqa: E402
import run_groups as rg  # noqa: E402
import train_models as tm  # noqa: E402
import what_if as wi  # noqa: E402
from conftest import CANDS, SMALL_FAMILIES, SPEC, fit_small, make_model_frame  # noqa: E402
from download_dem import write_index  # noqa: E402
from elevation import file_signature  # noqa: E402

# rasterio warns about its own code each time dem_fixtures writes a raster, which only this module of the folder does.
pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul:PendingDeprecationWarning")

RUNS = pd.DataFrame([       # metres east and north of the corner of the plane; a run goes from north to south unless said
    ("w1", "g0", "Alpha", "model", "dev", None, "intermediate"), ("w2", "g0", "Alpha", "model", "dev", None, "advanced"),
    ("w3", "g0", None, "model", "dev", None, "easy"), ("w4", "g0", "Alpha", "model", "test_in", None, "expert"),
    ("w5", "g0", "Alpha", "score_only", None, None, None), ("w6", "g0", "Alpha", "score_only", None, None, "freeride"),
    ("w7", "g0", "Alpha", "dropped", None, "R05", "easy"), ("w8", "g1", "Beta", "model", "test", None, "advanced"),
    ("w9", "g1", None, "model", "test", None, "intermediate"), ("w10", "g2", None, "model", "dev", None, "intermediate"),
    ("w11", "g0", None, "model", "dev", None, "easy"), ("w12", "g1", "Beta", "dropped", None, "R11", "advanced")],
    columns=["osm_key", "group_id", "resort", "status", "split", "drop_rule", "difficulty_raw"])
EAST = {"w1": 20, "w2": 45, "w3": 60, "w4": 70, "w5": 30, "w6": 35, "w7": 55, "w8": 400, "w9": 410, "w10": 480, "w11": 590,
        "w12": 402}         # Alpha lies within 70 m of the west edge; w11 lies over 500 m from every run of Alpha
AREAS = pd.DataFrame([      # the run areas, rows of the dataset like the lines; w95 lies around w2, and w96 has no line
    ("w95", "g0", "Alpha", "model", "dev", None, "expert"), ("w96", "g0", "Alpha", "model", "test_in", None, "easy")],
    columns=RUNS.columns)
STAND_INS = {"w2": "out", "w95": "out"}         # the pretend test runs of a quick run
SECRET = ("y", "raw", "also", "c", "p", "wi")
HELD_BACK = ("w4", "w8", "w9", "w96")           # the runs of the test sets


def line(east, *norths):
    """Parts of a line in longitude and latitude, on the ground of the plane: each from one north to another, 10 m a vertex."""
    parts = []
    for start, end in norths:
        y = fx.Y0 + np.linspace(start, end, abs(end - start) // 10 + 1)
        x = np.full(len(y), fx.X0 + east)
        parts.append(np.column_stack([*fx.to_lonlat(x, y), fx.plane(x, y)]))
    return shapely.MultiLineString(parts)


def square(west, south, east, north):
    """A rectangle on the plane as a polygon in longitude and latitude."""
    box = shapely.box(fx.X0 + west, fx.Y0 + south, fx.X0 + east, fx.Y0 + north)
    return shapely.transform(box, fx.to_lonlat, interleaved=False)


OUTLINES = {"w95": square(40, 250, 50, 350), "w96": square(5, 250, 15, 350)}        # of the run areas
PATHS = {"w95": line(45, (260, 340)), "w96": line(10, (260, 340))}                  # and the way down each: the plane falls north


def pretend(df, quick):
    """ev.test_set_labels with the pretend test runs of these tests."""
    return df["osm_key"].map(STAND_INS if quick else {}).fillna("")


@functools.cache
def some_rows():
    """A row with every column of the real dataset for each run."""
    return make_model_frame().iloc[:len(RUNS) + len(AREAS)].reset_index(drop=True)


def make_dataset(lines, ratings, rows):
    """The lines and then the areas as difficulty_model_data.csv has them; ratings and rows as in make_viewer_dir."""
    runs = pd.concat([RUNS, AREAS], ignore_index=True)
    rated = runs.assign(difficulty_raw=[ratings.get(key, raw) for key, raw in zip(runs["osm_key"], runs["difficulty_raw"])])
    label = pd.Series([mc.normalize_label(raw)[0] for raw in rated["difficulty_raw"]])
    own_lines, is_area = [lines[key] for key in RUNS["osm_key"]], runs["osm_key"].isin(AREAS["osm_key"])
    middle = shapely.get_coordinates([*shapely.line_interpolate_point(own_lines, 0.5, normalized=True),
                                      *shapely.centroid(list(OUTLINES.values()))])
    mixed, is_w2 = runs["osm_key"].isin(["w4", "w12"]), runs["osm_key"] == "w2"
    table = some_rows().assign(
        **rated, feature_id=runs["osm_key"].mask(is_area), name=[f"Run {key}" for key in runs["osm_key"]],
        is_area=is_area.astype(int), mapped_as=np.where(is_area, "area", "line"),
        area_on_line=(runs["osm_key"] == "w95").astype(int), elevation_flags=np.where(is_area, "few_pixels;path_wide", None),
        y=label.map(mc.TARGET_MAP), y6=label.map(dict(zip(mc.TARGET6_ORDER, range(6)))), lat=middle[:, 1], lon=middle[:, 0],
        country="US", dem_source="usgs-1m", label_conflict=mixed.astype(int), mixed_sources=is_w2.astype(int),
        label_conflict_values=np.where(mixed, "advanced;expert", None), merged_ids=np.where(is_w2, "w2;w202", None))
    for key, own in rows.items():
        table.loc[table["osm_key"] == key, list(own)] = list(own.values())
    return table


def make_maps(data_dir, lines):
    """The ground, the lines and the map: dem/, ski_elevation.gpkg and ski_nature_merged.gpkg."""
    dem, out = data_dir / "dem", data_dir / "out"
    out.mkdir()
    write_index(dem / "dem_index.gpkg", fx.index_rows(dem, [(fx.write_plane(dem / "a" / "plane.tif"), "usgs-1m", 1, "NAVD88")]))
    lifts = {"w90": line(22, (400, 220)), "w91": line(25, (400, 220))}
    ways = gpd.GeoDataFrame({"layer": "lines", "osm_key": [*lines, *lifts], "kind": ["run"] * len(lines) + ["lift"] * len(lifts)},
                            geometry=[*lines.values(), *lifts.values()], crs=4326)
    pyogrio.write_dataframe(ways, out / "ski_elevation.gpkg", layer="way_profiles", geometry_type="MultiLineString Z")
    pyogrio.write_dataframe(pd.DataFrame({"layer": "multipolygons", "osm_key": ["w95", "w96"], "kind": "run_area"}),
                            out / "ski_elevation.gpkg", layer="way_elevation")
    paths = gpd.GeoDataFrame({"layer": "multipolygons", "osm_key": list(PATHS), "kind": "run_area"},
                             geometry=list(PATHS.values()), crs=4326)
    pyogrio.write_dataframe(paths, out / "ski_elevation.gpkg", layer="area_paths", geometry_type="MultiLineString Z")
    layers = {
        "lines": gpd.GeoDataFrame({
            "osm_id": ["1", "90", "91"], "name": ["Run w1", "Big Chair", "Zip"], "piste_type": ["downhill", None, None],
            "aerialway": [None, "chair_lift", "zip_line"]}, geometry=[shapely.force_2d(shapely.get_geometry(shape, 0)) for shape
                                                                    in (lines["w1"], *lifts.values())]),
        "multipolygons": gpd.GeoDataFrame({
            "osm_id": None, "osm_way_id": ["95", "96"], "name": [None, "The Bowl"], "piste_type": "downhill",
            "landuse": None, "other_tags": None}, geometry=list(OUTLINES.values())),
        "other_relations": gpd.GeoDataFrame({"name": ["A trail"], "type": ["route"], "other_tags": ["{'route': 'hiking'}"]},
                                            geometry=[shapely.GeometryCollection([shapely.Point(fx.to_lonlat(fx.X0, fx.Y0))])]),
        "points": gpd.GeoDataFrame({"name": ["Test Peak", "A tree"], "natural": ["peak", "tree"]},
                                   geometry=[shapely.Point(fx.to_lonlat(fx.X0 + 5000, fx.Y0))] * 2)}
    for name, rows in layers.items():
        pyogrio.write_dataframe(rows.set_crs(4326), out / "ski_nature_merged.gpkg", layer=name)


def record_inputs(data_dir):
    """The records of build_dataset.py for the map as it is now and of clean_dataset.py for the dataset as it is now."""
    paths, model = [data_dir / "out" / name for name in ("ski_nature_merged.gpkg", "ski_elevation.gpkg")], data_dir / "model"
    inputs = {path.stem: file_signature(path) for path in paths}
    counts = {"line": len(RUNS), "area": len(AREAS)}
    (model / "difficulty_dataset.json").write_text(json.dumps({"inputs": inputs, "rows_by_mapped_as": counts}))
    (model / "difficulty_dataset.csv").write_text("only its size and time matter here")
    cleaned = {"inputs": {"difficulty_dataset": file_signature(model / "difficulty_dataset.csv")}}
    (model / "difficulty_cleaning.json").write_text(json.dumps(cleaned))


def chances(keys, seed):
    """Made-up probabilities of the four classes: one row per run."""
    return np.random.default_rng(seed).dirichlet([1.0] * 4, len(keys))


TRAINED = [candidate | {"family": family} for candidate, family in zip(CANDS, SMALL_FAMILIES)]       # the candidates here


@functools.cache
def trained():
    """The three small models of TRAINED, fitted on other made-up runs."""
    return [fit_small(make_model_frame(), family, *settings) for family, settings in SMALL_FAMILIES.items()]


@functools.cache
def model_bytes():
    """What the files of these models hold."""
    files = [io.BytesIO() for _ in trained()]
    for file, saved in zip(files, trained()):
        joblib.dump(saved, file)
    return [file.getvalue() for file in files]


def write_training(folder, data_path, candidates, refreeze=False):
    """What train_models.py leaves behind beside oof_predictions.csv. Of the baselines nothing is read, so they are a few bytes."""
    (folder / "feature_spec.json").write_text(json.dumps(SPEC))
    tm.freeze(candidates, SPEC, folder / "candidates.json", data_path, refreeze=refreeze)
    (folder / "models").mkdir(exist_ok=True)
    for name in tm.MODEL_NAMES:
        (folder / tm.model_file(name)).write_text(f"{name} {candidates[0]['reason']}")
    for name, content in zip(ev.CANDIDATES, model_bytes()):
        (folder / tm.model_file(name)).write_bytes(content)
    frozen = json.loads((folder / "candidates.json").read_text())
    (folder / "development.json").write_text(json.dumps({
        "candidates_md5": frozen["candidates_md5"], "model_md5": tm.model_md5(folder), "oof_md5": tm.oof_md5(folder),
        "train_metrics": {name: {"accuracy": 0.12345} for name in tm.MODEL_NAMES}}))


def write_results(folder, data_path, df, oof, quick):
    """What evaluate_models.py leaves behind: a prediction for every run that is not dropped, and those of the test runs again."""
    runs = df[df["status"] != "dropped"]
    test_set = (pretend(runs, True) if quick else runs["split"].map(mc.TEST_SETS).fillna("")).to_numpy()
    fitted_on = ((runs["split"] == "dev") & (test_set == "")).to_numpy()
    table = runs[["osm_key", "feature_id", "status", "split"]].assign(prediction_type=np.where(fitted_on, "oof", "final"))
    tested = []
    for i, name in enumerate(ev.CANDIDATES):
        proba = wi.finished_probabilities(trained()[i], runs)
        proba[fitted_on] = oof[oof["model"] == name].set_index("osm_key").loc[runs["osm_key"][fitted_on], ev.PROBA]
        table[[f"{name}_{column}" for column in ev.PROBA]] = proba
        table[f"{name}_class"], table[f"{name}_score"] = mm.hard_class(proba), mm.expected_score(proba)
        own = runs.loc[test_set != "", ["osm_key", "group_id", "y"]].assign(model=name, test_set=test_set[test_set != ""])
        tested.append(own.assign(**dict(zip(ev.PROBA, proba[test_set != ""].T))))
    table.to_csv(folder / "predictions_all_runs.csv", index=False)
    pd.concat(tested).to_csv(folder / "test_predictions.csv", index=False)
    frozen = json.loads((folder / "candidates.json").read_text())
    (folder / "metrics.json").write_text(json.dumps({
        "candidates_md5": frozen["candidates_md5"], "inputs": ev.input_signatures(folder, data_path)}))


def make_viewer_dir(tmp_path, state="closed", quick=False, ratings={}, rows={}):
    """Write a small data folder: twelve run lines, two run areas and two lifts on a tilted plane of 600 by 600 m.

    Args:
        tmp_path: The data folder to fill.
        state: How far the final test is: "closed" (never opened), "crashed" (opened and not completed), "open"
            (completed, with results) or "refrozen" (as open, then other candidates were frozen).
        quick: Whether the training and its results are those of a --quick run, with STAND_INS as pretend test runs.
        ratings: osm_key -> another rating than that of RUNS or AREAS.
        rows: osm_key -> other values for some columns of its row in the dataset.

    Returns:
        tmp_path.
    """
    # w1 is drawn uphill and in two parts: the plane falls to the north.
    lines = {key: line(east, (400, 320), (310, 220)) if key == "w1" else line(east, (220, 400)) for key, east in EAST.items()}
    folder, data_path = mc.model_dir(tmp_path, quick), mc.model_dir(tmp_path) / tm.DATA_NAME
    folder.mkdir(parents=True)
    make_maps(tmp_path, lines)
    record_inputs(tmp_path)
    df = make_dataset(lines, ratings, rows)
    df.to_csv(data_path, index=False)
    dev = df[df["split"] == "dev"]
    oof = pd.concat([dev[["osm_key", "group_id", "y"]].assign(model=name) for name in tm.MODEL_NAMES], ignore_index=True)
    oof[ev.PROBA] = oof[ev.RAW_PROBA] = chances(oof, 1)
    oof.to_csv(folder / "oof_predictions.csv", index=False)
    write_training(folder, data_path, TRAINED)
    if state != "closed":
        ev.open_test(folder / "candidates.json", data_path)
    if state in ("open", "refrozen"):
        ev.complete_opening(folder / "candidates.json")
        write_results(folder, data_path, df, oof, quick)
    if state == "refrozen":
        write_training(folder, data_path, [candidate | {"reason": "another"} for candidate in TRAINED], refreeze=True)
    return tmp_path


def built(data_dir, *flags):
    rv.main(["--data-dir", str(data_dir), *flags])
    folder = mc.model_dir(data_dir, "--quick" in flags) / "resorts"
    files = [rv.read_js(p) for p in sorted(folder.glob("w*.js"))]
    return rv.read_js(folder / "index.js"), files, {r["k"]: r for f in files for r in f["runs"]}


def area_of(files):
    """The one run area that is shown."""
    [area] = [area for file in files for area in file["areas"]]
    return area


@pytest.mark.parametrize("state", ["closed", "open"])
def test_the_ratings_of_the_page_are_also_listed_in_a_table(tmp_path, state):
    """The dashboard reads this table, so it must say exactly what the page shows, and keep the test lock."""
    data_dir = make_viewer_dir(tmp_path, state)
    _, files, runs = built(data_dir)
    stored = pd.read_csv(data_dir / "model" / "resorts" / rv.RATINGS_NAME, index_col="osm_key")
    shown = runs | {area["k"]: area for file in files for area in file["areas"]}
    rated = {key: run["c"] for key, run in shown.items() if run["c"] is not None}
    assert list(stored.columns) == list(ev.CANDIDATES) and sorted(stored.index) == sorted(rated)
    assert stored.to_dict("index") == {key: {name: mc.CLASS_NAMES[c] for name, c in zip(ev.CANDIDATES, classes)}
                                       for key, classes in rated.items()}
    assert ("w8" in stored.index) == (state == "open")                        # a test run, held back until the opening


def test_a_missing_table_of_ratings_is_written_again(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    built(data_dir)
    table = data_dir / "model" / "resorts" / rv.RATINGS_NAME
    table.unlink()
    built(data_dir)
    assert table.exists()


# ---------------------------------------------------------------- the test lock

@pytest.mark.parametrize("state", ["closed", "crashed", "refrozen"])     # refrozen: the files of the earlier test are still there
def test_before_the_opening_no_test_run_shows_a_rating_or_a_prediction(tmp_path, state):
    index, files, runs = built(make_viewer_dir(tmp_path, state))
    assert sorted(runs) == sorted(f"w{i}" for i in range(1, 13)) and len(files) == 4 and not index["opened"]
    for key in ("w4", "w8", "w9"):
        assert runs[key]["kind"] == "held_back" and all(runs[key][f] is None for f in SECRET)
        assert "mixed_rating" not in runs[key]["w"]
    area = area_of(files)
    assert (area["k"], area["kind"]) == ("w96", "held_back") and all(area[f] is None for f in SECRET)
    beta = next(p for p in (tmp_path / "model" / "resorts").glob("w*.js") if '"w8"' in p.read_text())
    assert "advanced" not in beta.read_text() and "intermediate" not in beta.read_text()     # w12 is the same run mapped twice
    assert runs["w12"]["drop"] == "R11" and runs["w12"]["y"] is None and "mixed_rating" not in runs["w12"]["w"]
    assert runs["w1"]["kind"] == "dev" and runs["w1"]["y"] == 1 and len(runs["w1"]["c"]) == 3
    assert runs["w5"]["c"] is runs["w5"]["p"] is runs["w6"]["c"] is runs["w6"]["p"] is None
    assert {key for key, run in runs.items() if run["wi"]} == {"w1", "w2", "w3", "w10", "w11"} == {        # where there is no
        key for key, run in runs.items() if run["c"]}           # prediction there is nothing to work one out from either
    assert runs["w7"]["drop"] == "R05" and all(runs["w7"][f] is None for f in SECRET)        # any dropped run may be such a run
    assert {key for key, run in runs.items() if run["twin"]} == {"w7", "w12"}                # so that the page can say why


@pytest.mark.parametrize("state", ["closed", "open"])
def test_a_dropped_run_shows_its_rating_when_it_cannot_be_a_held_back_run_mapped_twice(tmp_path, state):
    """Before the final test that is only a run whose group holds no held-back run, whatever rule dropped it."""
    mixed = {"label_conflict": 1, "label_conflict_values": "advanced;expert"}
    data_dir = make_viewer_dir(tmp_path, state, rows={
        "w12": {"drop_rule": "R05"},                                        # w8 drawn again, and one of the two is not in use
        "w2": {"status": "dropped", "split": None, "drop_rule": "R07", "name": "Run w4", **mixed},       # a piece of the trail w4
        "w10": {"status": "dropped", "split": None, "drop_rule": "R05", **mixed}})                       # alone in its group
    _, _, runs = built(data_dir)
    assert [runs[key]["drop"] for key in ("w7", "w12", "w2", "w10")] == ["R05", "R05", "R07", "R05"]
    assert runs["w2"]["n"] == runs["w4"]["n"]
    assert [runs[key]["kind"] for key in ("w4", "w8")] == (["test_in", "test_out"] if state == "open" else ["held_back"] * 2)
    shown = {key: (runs[key]["y"], runs[key]["raw"], runs[key]["also"], "mixed_rating" in runs[key]["w"])
             for key in ("w7", "w12", "w2", "w10")}
    right = {"w7": (0, "easy", None, False), "w12": (2, "advanced", "advanced;expert", True),
             "w2": (2, "advanced", "advanced;expert", True), "w10": (1, "intermediate", "advanced;expert", True)}
    nothing = dict.fromkeys(("w7", "w12", "w2"), (None, None, None, False))
    assert shown == (right if state == "open" else right | nothing)
    assert {key for key, run in runs.items() if run["twin"]} == (set() if state == "open" else set(nothing))


def test_ratings_of_held_back_runs_change_nothing_in_the_files(tmp_path):
    others = {"w4": "easy", "w8": "expert", "w9": "advanced", "w12": "easy", "w7": "expert", "w96": "expert"}
    folders = [make_viewer_dir(tmp_path / name, ratings=ratings) / "model" / "resorts"
               for name, ratings in (("a", {}), ("b", others))]
    (index, _, _), (other, _, _) = [built(folder.parents[1]) for folder in folders]
    assert index["candidates_md5"] != other["candidates_md5"]                # the ratings are part of the signature of the data
    assert {k for k in index if index[k] != other[k]} <= {"built", "frozen_at", "candidates_md5"}
    names = sorted(p.name for p in folders[0].glob("w*.js"))
    assert names and all((folders[0] / name).read_text() == (folders[1] / name).read_text() for name in names)
    one, two = [json.loads((folder / "manifest.json").read_text()) for folder in folders]
    assert {k for k in one if one[k] != two[k]} <= {"inputs", "candidates_md5", "frozen_at", "started", "finished", "bytes"}


def test_after_the_opening_test_runs_show_the_stored_prediction(tmp_path):
    data_dir = make_viewer_dir(tmp_path, "open")
    index, files, runs = built(data_dir)
    runs["w96"] = area_of(files)
    stored = pd.read_csv(data_dir / "model" / "predictions_all_runs.csv").set_index("osm_key")
    assert (runs["w96"]["kind"], runs["w96"]["y"], runs["w96"]["raw"]) == ("test_in", 0, "easy")
    assert index["opened"] and [runs[k]["kind"] for k in ("w4", "w8", "w5")] == ["test_in", "test_out", "unrated"]
    for key in ("w8", "w5", "w96"):
        assert runs[key]["c"] == [stored.loc[key, f"candidate_{i}_class"] for i in (1, 2, 3)]
    assert (runs["w8"]["y"], runs["w5"]["y"], runs["w12"]["raw"]) == (2, None, "advanced") and "mixed_rating" in runs["w4"]["w"]


def test_a_quick_build_never_shows_a_real_test_run(tmp_path, monkeypatch):
    data_dir = make_viewer_dir(tmp_path, "open", quick=True)     # a real quick run records no opening; here only --quick protects
    monkeypatch.setattr(ev, "test_set_labels",
                        lambda df, quick: pretend(df, True) if quick else df["osm_key"].map({"w8": "out"}).fillna(""))
    index, files, runs = built(data_dir, "--quick")
    stored = pd.read_csv(data_dir / "model" / "quick" / "predictions_all_runs.csv").set_index("osm_key")
    assert not index["opened"] and index["quick"]
    assert all(run["kind"] == "held_back" and run[f] is None for f in SECRET
               for run in (*(runs[key] for key in ("w4", "w8", "w9")), area_of(files)))
    for key in ("w7", "w12"):                                           # may be w4 or w8 mapped twice: no opening ever frees
        assert runs[key]["y"] is runs[key]["raw"] is None               # them in quick mode
    assert runs["w2"]["kind"] == "pretend_test"
    assert runs["w2"]["c"] == [stored.loc["w2", f"candidate_{i}_class"] for i in (1, 2, 3)]
    (data_dir / "model" / "quick" / "metrics.json").unlink()            # training alone has run
    index, _, runs = built(data_dir, "--quick")
    assert runs["w2"]["c"] is None and sum(entry["test"] for entry in index["resorts"]) == 0


# ---------------------------------------------------------------- run areas: shown like lines, but never counted with them

DROPPED = {"status": "dropped", "split": None, "drop_rule": "R05"}         # what a dropped run has in the dataset
MIXED = {"label_conflict": 1, "label_conflict_values": "advanced;expert"}


@pytest.mark.parametrize("state", ["closed", "open"])
def test_run_areas_in_the_dataset_change_nothing_about_the_lines(tmp_path, state):
    """The lines come first, with the same kinds, marks and hidden ratings as in a dataset without areas."""
    path, opened = make_viewer_dir(tmp_path, state) / "model" / tm.DATA_NAME, state == "open"
    both = rv.read_runs(path, quick=False, opened=opened)
    assert list(both["osm_key"]) == [*RUNS["osm_key"], *AREAS["osm_key"]] and list(both.index) == list(range(len(both)))
    assert both["path_wide"].tolist() == [False] * len(RUNS) + [True] * len(AREAS) and not both["path_straight"].any()
    own = both[both["is_area"] == 0]
    table = pd.read_csv(path)
    table[table["is_area"] == 0].to_csv(tmp_path / "lines.csv", index=False)
    alone = rv.read_runs(tmp_path / "lines.csv", quick=False, opened=opened)
    size = "group_size"                         # the one figure that counts areas too
    assert own[size].max() == 9 and alone[size].isna().all()
    # check_dtype: whole numbers may have become 1.0 beside a gap.
    pd.testing.assert_frame_equal(own.drop(columns=size), alone.drop(columns=size), check_dtype=False)


@pytest.mark.parametrize("state", ["closed", "crashed", "refrozen", "open"])
def test_a_held_back_area_keeps_the_ratings_of_the_dropped_runs_around_it_back(tmp_path, state):
    """w10 may be the same run as w96, the only held-back run of its group, mapped a second time."""
    data_dir = make_viewer_dir(tmp_path, state, rows={"w96": {"group_id": "g2", "split": "test"}, "w10": DROPPED | MIXED})
    _, _, runs = built(data_dir)
    if state == "open":
        assert (runs["w10"]["y"], runs["w10"]["raw"], runs["w10"]["also"]) == (1, "intermediate", "advanced;expert")
        assert not runs["w10"]["twin"] and "mixed_rating" in runs["w10"]["w"]
    else:
        assert all(runs["w10"][field] is None for field in SECRET)
        assert runs["w10"]["twin"] and "mixed_rating" not in runs["w10"]["w"]


def areas_as_unrated(df, *_):
    """run_kinds with a mistake: every area passes for a run without a rating."""
    return real_kinds(df, *_).mask(df["is_area"] == 1, "unrated")


real_kinds = rv.rs.run_kinds


@pytest.mark.parametrize("module, name, mistake", [
    (rv.rs, "run_kinds", areas_as_unrated), (rv, "drawn_twice", lambda df, held: held & False)])
def test_the_checks_find_a_dropped_run_beside_a_held_back_area(tmp_path, monkeypatch, capsys, module, name, mistake):
    """They look for the test runs of a group in the split of all runs, not in the kinds and not among the lines alone."""
    data_dir = make_viewer_dir(tmp_path, rows={"w96": {"group_id": "g2", "split": "test"}, "w10": DROPPED,
                                               "w7": {"status": "score_only", "split": None, "drop_rule": None},
                                               "w12": {"status": "score_only", "split": None, "drop_rule": None}})
    monkeypatch.setattr(module, name, mistake)
    with pytest.raises(SystemExit, match="Self-checks failed; no files written"):
        rv.main(["--data-dir", str(data_dir)])
    assert re.search(r"held back for the final test shows a rating or a prediction: w10( and 1 more)?\n", capsys.readouterr().out)
    assert not list((data_dir / "model").glob("*resorts*"))


def test_the_models_know_a_resort_when_they_trained_on_a_run_area_there(tmp_path):
    """w10 is without a rating. Its group has no other line, and in the first folder an area among the development runs."""
    unrated = {"status": "score_only", "split": None}
    folders = [make_viewer_dir(tmp_path / name, ratings={"w10": None}, rows=rows | {"w10": unrated})
               for name, rows in (("a", {"w95": {"group_id": "g2"}}), ("b", {}))]
    assert [built(folder)[2]["w10"]["seen"] for folder in folders] == [True, False]


def manifest_of(data_dir):
    return json.loads((data_dir / "model" / "resorts" / "manifest.json").read_text())


@pytest.mark.parametrize("state", ["closed", "crashed", "refrozen"])
def test_nothing_in_the_files_tells_the_rating_of_a_held_back_area(tmp_path, state):
    """Nor is there anything about an area that a line stands for, of which not even the id is in a file."""
    folders = [make_viewer_dir(tmp_path / "a", state),
               make_viewer_dir(tmp_path / "b", state, ratings={"w95": "easy", "w96": "advanced"},
                               rows={"w95": {"y6": 3} | MIXED, "w96": {"y6": 3} | MIXED})]
    if state == "refrozen":
        for name in ("predictions_all_runs.csv", "test_predictions.csv"):       # other predictions for the areas, too
            table = pd.read_csv(folders[1] / "model" / name)
            table.loc[table["osm_key"].isin(AREAS["osm_key"]), [c for c in table if re.search(r"p[0-3]$", c)]] = 0.25
            table.to_csv(folders[1] / "model" / name, index=False)
    (index, _, _), (index_b, _, _) = [built(folder) for folder in folders]
    assert {k for k in index if index[k] != index_b[k]} <= {"built", "frozen_at", "candidates_md5"}
    texts = [{path.name: path.read_text() for path in (folder / "model" / "resorts").glob("w*.js")} for folder in folders]
    assert texts[0] == texts[1] and len(texts[0]) == 4
    assert "w95" not in "".join(path.read_text() for path in (folders[0] / "model" / "resorts").glob("*"))
    manifests = [manifest_of(folder) for folder in folders]
    assert {k for k in manifests[0] if manifests[0][k] != manifests[1][k]} <= {
        "inputs", "candidates_md5", "frozen_at", "started", "finished", "bytes"}
    assert manifests[0]["runs"] == 12 == sum(manifests[0]["runs_by_kind"].values())
    assert manifests[0]["areas_shown"] == 1 and manifests[0]["areas_by_kind"] == {"held_back": 1}
    assert manifests[0]["match_areas"]["candidate_1"]["test"]["n"] == 0


def test_a_run_area_is_shown_like_a_line_and_counted_apart(tmp_path):
    data_dir = make_viewer_dir(tmp_path, "open", rows={"w96": MIXED})
    index, files, runs = built(data_dir)
    area = area_of(files)
    assert "w96" not in runs and area["n"] == "Run w96" and area["w"] == ["mixed_rating", "path_wide"]
    assert area["also"] == "advanced;expert" and area["seen"] and not area["twin"]
    entry = next(e for e in index["resorts"] if e["name"] == "Alpha")
    lines = [run for file in files if file["key"] == entry["key"] for run in file["runs"]]
    assert entry["test"] == sum(run["kind"].startswith("test") for run in lines) == 1           # w4, and not w96
    assert entry["areas"] == 1 and entry["n"] == len(lines) == len(entry["runs"].split()) - 1
    record = manifest_of(data_dir)
    tested = pd.read_csv(data_dir / "model" / "test_predictions.csv").set_index(["model", "osm_key"])
    for name in ev.CANDIDATES:
        right = float(tested.loc[(name, "w96"), ["p0", "p1", "p2", "p3"]].to_numpy(float).argmax() == area["y"])
        assert (record["match_areas"][name]["test"]["n"], record["match_areas"][name]["test"]["same"]) == (1, right)
        assert record["match"][name]["test"]["n"] == 3 and record["match_areas"][name]["dev"]["n"] == 0


def test_the_way_down_an_area_is_kept_unless_it_is_only_a_straight_line(tmp_path):
    straight = {"elevation_flags": "path_straight;path_wide", **dict.fromkeys(mc.PATH_PREDICTORS)}
    folders = [make_viewer_dir(tmp_path / name, rows=rows) for name, rows in (("a", {}), ("b", {"w96": straight}))]
    (own, file), (stuck, _) = [(area_of(files), next(file for file in files if file["areas"]))
                               for _, files, _ in map(built, folders)]
    [way] = own["path"]
    x, y, z = np.array(way).reshape(-1, 3).T / 10
    assert z[0] > z[-1] and x + file["x0"] == pytest.approx(fx.X0 + 10, abs=0.2)
    assert [y[0] + file["y0"], y[-1] + file["y0"]] == pytest.approx([fx.Y0 + 260, fx.Y0 + 340], abs=0.2)
    assert z + file["base"] == pytest.approx(fx.plane(x + file["x0"], y + file["y0"]), abs=0.2)
    assert stuck["path"] == [] and stuck["w"] == ["path_straight", "path_wide"] and stuck["l"] == own["l"]


def test_ranges_and_bands_of_areas_come_from_those_off_a_line(tmp_path):
    """w95 is the only area among the development runs, and only in the second folder it shares no ground with a line."""
    folders = [make_viewer_dir(tmp_path / name, rows=rows)
               for name, rows in (("on", {}), ("off", {"w95": {"area_on_line": 0, "length_m": 321.0}}))]
    on, off = [built(folder)[0] for folder in folders]
    assert on["ranges"]["line"] == off["ranges"]["line"] and on["trust"]["line"] == off["trust"]["line"]
    assert on["ranges"]["area"]["length_m"] == [[None, None]] * 4
    assert off["ranges"]["area"]["length_m"] == [[None, None]] * 3 + [[321, 321]]
    assert [sum(band["n"] for band in bands) for index in (on, off) for bands in index["trust"]["area"]] == [0] * 3 + [1] * 3


def test_a_build_that_loses_the_areas_stops(tmp_path, monkeypatch, capsys):
    """The shares can't tell: they are compared for the areas that are in the files."""
    data_dir, write = make_viewer_dir(tmp_path), rv.resort_file
    monkeypatch.setattr(rv, "resort_file", lambda *args: write(*args) | {"areas": []})
    with pytest.raises(SystemExit, match="Self-checks failed; no files written"):
        rv.main(["--data-dir", str(data_dir)])
    assert "a run area is in no file: w96" in capsys.readouterr().out


def test_an_area_without_a_resort_name_is_a_guest_of_the_nearest_resort(tmp_path):
    index, files, _ = built(make_viewer_dir(tmp_path, rows={"w96": {"resort": None}}))
    entry = next(e for e in index["resorts"] if e["name"] == "Alpha")
    assert "nearby" in area_of(files)["w"] and entry["nearby"] == 1 and entry["areas"] == 1         # w3; lines only


def test_a_run_area_without_an_outline_stops_the_build(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    path = data_dir / "out" / "ski_nature_merged.gpkg"
    areas = pyogrio.read_dataframe(path, layer="multipolygons")
    pyogrio.write_dataframe(areas[areas["osm_way_id"] != "96"], path, layer="multipolygons")
    record_inputs(data_dir)
    with pytest.raises(SystemExit, match="ski_nature_merged.gpkg has no outline for w96"):
        rv.main(["--data-dir", str(data_dir)])


# ---------------------------------------------------------------- the checks before anything is written

def known_class(df, *_):
    """run_kinds with a mistake: the runs of the test sets pass for development runs."""
    return pd.Series(np.where(df["status"] == "model", "dev", "dropped"), index=df.index)


@pytest.mark.parametrize("module, name, mistake, words", [
    (rv, "hide_ratings", lambda df: df, "held back for the final test shows a rating"),
    (rv.rs, "run_kinds", known_class, "held back for the final test shows a rating"),
    (rv.rs, "run_kinds", lambda df, *_: known_class(df).mask(df["split"] == "test_in", "test_in"),
     "the final test is not finished")])
def test_the_checks_find_a_secret_that_got_into_a_file(tmp_path, monkeypatch, capsys, module, name, mistake, words):
    data_dir = make_viewer_dir(tmp_path)
    oof = pd.read_csv(data_dir / "model" / "oof_predictions.csv")
    tests = pd.concat([oof[oof["osm_key"] == "w1"].assign(osm_key=key) for key in HELD_BACK])
    pd.concat([oof, tests]).to_csv(data_dir / "model" / "oof_predictions.csv", index=False)      # else the missing ones stop it
    change_json(data_dir / "model" / "development.json", oof_md5=tm.oof_md5(data_dir / "model"))
    monkeypatch.setattr(module, name, mistake)
    with pytest.raises(SystemExit, match="Self-checks failed; no files written"):
        rv.main(["--data-dir", str(data_dir)])
    assert words in capsys.readouterr().out and not list((data_dir / "model").glob("*resorts*"))


def change_json(path, **changes):
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def change_table(path, **changes):                                         # column -> function of the table
    pd.read_csv(path).assign(**changes).to_csv(path, index=False)


def change_oof(folder, **changes):
    """Other out-of-fold predictions that count as those of the training."""
    change_table(folder / "oof_predictions.csv", **changes)
    change_json(folder / "development.json", oof_md5=tm.oof_md5(folder))


def miscount(folder, key="w8"):
    """test_predictions.csv with another prediction by candidate_2 for one run than predictions_all_runs.csv has."""
    def column_of_next(i):
        own = ev.PROBA[(i + 1) % len(ev.PROBA)]
        return lambda t: t[ev.PROBA[i]].mask((t["osm_key"] == key) & (t["model"] == "candidate_2"), t[own])

    path = folder / "test_predictions.csv"
    table = pd.read_csv(path)
    table.assign(**{column: column_of_next(i)(table) for i, column in enumerate(ev.PROBA)}).to_csv(path, index=False)


def steeper(t):
    return t["slope_p90_deg"] + 1


@pytest.mark.parametrize("state, spoil, words", [
    ("open", lambda f: change_table(f / "predictions_all_runs.csv",
                                    prediction_type=lambda t: t["prediction_type"].mask(t["osm_key"] == "w1", "final")),
     "out-of-fold"),
    ("open", lambda f: change_table(f / "predictions_all_runs.csv",
                                    prediction_type=lambda t: t["prediction_type"].mask(t["osm_key"] == "w8", "oof")),
     "final model"),
    ("open", lambda f: change_table(f / "predictions_all_runs.csv",
                                    candidate_2_p0=lambda t: t["candidate_2_p0"].mask(t["osm_key"] == "w1", 0.9)),
     "out-of-fold for w1"),                                      # says that it is, but oof_predictions.csv has another one
    ("open", miscount, "the test shares of candidate_2 for runs mapped as lines are not those of test_predictions.csv"),
    ("open", lambda f: miscount(f, key="w96"),
     "the test shares of candidate_2 for runs mapped as areas are not those of test_predictions.csv"),
    ("open", lambda f: (f / "test_predictions.csv").unlink(), "evaluate_models.py"),
    ("open", lambda f: change_json(f / "metrics.json", candidates_md5="other"), "evaluate_models.py"),
    ("open", lambda f: (f / "metrics.json").unlink(), "evaluate_models.py"),
    ("open", lambda f: (f / "predictions_all_runs.csv").unlink(), "evaluate_models.py"),
    ("open", lambda f: change_oof(f, raw_p0=lambda t: t["raw_p0"] / 2), "evaluate_models.py"),
    ("open", lambda f: change_table(f / "difficulty_model_data.csv", slope_p90_deg=steeper), "restore"),
    ("closed", lambda f: change_table(f / "difficulty_model_data.csv", slope_p90_deg=steeper), "run train_models.py again"),
    ("closed", lambda f: change_oof(f, p2=lambda t: t["p2"].mask(t["osm_key"] == "w3")),
     "oof_predictions.csv has no prediction for w3"),
    ("closed", lambda f: change_table(f / "oof_predictions.csv", raw_p0=lambda t: t["raw_p0"] / 2),
     "oof_predictions.csv is not that of this training; run train_models.py again"),
    ("closed", lambda f: change_json(f / "development.json", candidates_md5="other"), "run train_models.py again"),
    ("closed", lambda f: (f / "models" / "candidate_1.joblib").unlink(), "Run difficulty_model/train_models.py first")])
def test_predictions_that_cannot_be_trusted_stop_the_build(tmp_path, state, spoil, words):
    data_dir = make_viewer_dir(tmp_path, state)
    spoil(data_dir / "model")
    with pytest.raises(SystemExit, match=re.escape(words)):
        rv.main(["--data-dir", str(data_dir)])
    assert not (data_dir / "model" / "resorts").exists()


def test_other_shares_of_the_pretend_test_runs_stop_a_quick_build(tmp_path, monkeypatch):
    """A quick run opens no test sets, but it has pretend test runs whose shares the page shows."""
    monkeypatch.setattr(ev, "test_set_labels", pretend)
    data_dir = make_viewer_dir(tmp_path, "open", quick=True)
    miscount(data_dir / "model" / "quick", key="w2")
    with pytest.raises(SystemExit, match="the test shares of candidate_2 for runs mapped as lines are not those"):
        rv.main(["--data-dir", str(data_dir), "--quick"])
    assert not (data_dir / "model" / "quick" / "resorts").exists()


@pytest.mark.parametrize("key, words", [("w3", "11 run lines were read from {}, but {} counts 12"),
                                        ("w96", "1 run area was read from {}, but {} counts 2")])
def test_a_run_that_gets_lost_stops_the_build(tmp_path, monkeypatch, key, words):
    """All other checks compare with the runs that were read, so none of them notices that it is gone."""
    def read_without_it(*args):
        df = read_runs(*args)
        return df[df["osm_key"] != key].reset_index(drop=True)

    data_dir, read_runs = make_viewer_dir(tmp_path), rv.read_runs
    monkeypatch.setattr(rv, "read_runs", read_without_it)
    words = words.format("difficulty_model_data.csv", "difficulty_dataset.json")
    for flags in ([], ["--report"], ["--resorts", "beta"]):
        with pytest.raises(SystemExit, match=re.escape(words)):
            rv.main(["--data-dir", str(data_dir), *flags])
    monkeypatch.setattr(rv, "read_runs", read_runs)
    change_json(data_dir / "model" / "difficulty_dataset.json", rows_by_mapped_as={})
    with pytest.raises(SystemExit, match="but difficulty_dataset.json does not say how many there are"):
        rv.main(["--data-dir", str(data_dir)])
    assert not list((data_dir / "model").glob("*resorts*"))


@pytest.mark.parametrize("name", ["ski_nature_merged.gpkg", "ski_elevation.gpkg"])
def test_another_map_than_that_of_the_dataset_stops_the_build(tmp_path, monkeypatch, name):
    """The page would show new lines with old figures and predictions. The files of the last build stay as they are."""
    data_dir = make_viewer_dir(tmp_path)
    built(data_dir)
    files = {p: p.stat().st_mtime_ns for p in (data_dir / "model" / "resorts").iterdir()}
    changed = (data_dir / "out" / name).stat().st_mtime_ns + 10 ** 9
    os.utime(data_dir / "out" / name, ns=(changed, changed))                   # as if the pipeline had written it again
    monkeypatch.setattr(rv, "read_scenes", lambda *_: pytest.fail("the map was read"))
    words = f"The dataset was not built from {name} as it is now. Run difficulty_model/build_dataset.py first."
    for flags in ([], ["--report"], ["--force"]):
        with pytest.raises(SystemExit, match=re.escape(words)):
            rv.main(["--data-dir", str(data_dir), *flags])
    assert files == {p: p.stat().st_mtime_ns for p in (data_dir / "model" / "resorts").iterdir()}


def test_runs_that_were_not_cleaned_from_the_present_dataset_stop_the_build(tmp_path, monkeypatch):
    """build_dataset.py ran for a new map and clean_dataset.py did not: the runs are then still those of the old map."""
    data_dir = make_viewer_dir(tmp_path)
    built(data_dir)
    files = {p: p.stat().st_mtime_ns for p in (data_dir / "model" / "resorts").iterdir()}
    dataset = data_dir / "model" / "difficulty_dataset.csv"
    changed = dataset.stat().st_mtime_ns + 10 ** 9
    os.utime(dataset, ns=(changed, changed))
    monkeypatch.setattr(rv, "read_scenes", lambda *_: pytest.fail("the map was read"))
    words = ("difficulty_model_data.csv was not made from difficulty_dataset.csv as it is now. "
             "Run difficulty_model/clean_dataset.py first.")
    for flags in ([], ["--report"], ["--force"]):
        with pytest.raises(SystemExit, match=re.escape(words)):
            rv.main(["--data-dir", str(data_dir), *flags])
    change_json(data_dir / "model" / "difficulty_cleaning.json", inputs={})          # a record that does not say it
    with pytest.raises(SystemExit, match=re.escape(words)):
        rv.main(["--data-dir", str(data_dir)])
    change_json(data_dir / "model" / "difficulty_dataset.json", inputs={})           # another map: the dataset comes first
    with pytest.raises(SystemExit, match="Run difficulty_model/build_dataset.py first"):
        rv.main(["--data-dir", str(data_dir)])
    assert files == {p: p.stat().st_mtime_ns for p in (data_dir / "model" / "resorts").iterdir()}


@pytest.mark.parametrize("name, script", [
    ("difficulty_dataset.json", "build_dataset"), ("difficulty_dataset.csv", "build_dataset"),
    ("difficulty_cleaning.json", "clean_dataset")])
def test_without_the_records_of_the_dataset_nothing_is_built(tmp_path, name, script):
    data_dir = make_viewer_dir(tmp_path)
    (data_dir / "model" / name).unlink()
    with pytest.raises(SystemExit, match=re.escape(f"{name}. Run difficulty_model/{script}.py first")):
        rv.main(["--data-dir", str(data_dir)])


def test_shares_that_differ_from_the_stored_ones_are_named():
    right = {m: {"dev": [[3, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]} for m in ev.CANDIDATES}
    wrong = right | {"candidate_2": {"dev": [[3, 0, 0, 1], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]}}
    assert rv.share_problems(right, right, "line") == []
    [problem] = rv.share_problems(wrong, right, "area")
    assert "candidate_2" in problem and "the finished model" in problem and "mapped as areas" in problem
    nothing = {"candidate_1": {"test": [[0] * 4] * 4}}
    assert rv.share_problems(nothing, nothing, "line") == []                 # without runs the shares are NaN on both sides


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A data folder whose files are built. No test may change it."""
    data_dir = make_viewer_dir(tmp_path_factory.mktemp("viewer"))
    built(data_dir)
    return data_dir


def check_files(data_dir, change=lambda shapes, entries: None):
    """What self_checks says of the finished files, after change was called with the shapes and the entries of the index."""
    folder = data_dir / "model" / "resorts"
    shapes, entries = rv.file_shapes(folder), rv.read_js(folder / "index.js")["resorts"]
    change(shapes, entries)
    df = rv.read_runs(data_dir / "model" / tm.DATA_NAME, quick=False, opened=False)
    return rv.self_checks(shapes, entries, df, ["w96"], opened=False, full=True, sizes={})


def row_of(shapes, key):
    return next(shape for shape in shapes if shape["k"] == key)


@pytest.mark.parametrize("change, message", [
    (lambda shapes, entries: row_of(shapes, "w7").update(raw="easy"),
     "a run held back for the final test shows a rating or a prediction: w7"),       # it was dropped, but not by R11
    (lambda shapes, entries: row_of(shapes, "w96").update(y=0),
     "a run held back for the final test shows a rating or a prediction: w96"),
    (lambda shapes, entries: row_of(shapes, "w96").update(wi={"x": [1]}),
     "a run held back for the final test shows a rating or a prediction: w96"),       # enough to work one out
    (lambda shapes, entries: row_of(shapes, "w96").update(kind="test_in"),
     "the final test is not finished, but a test run is shown: w96"),
    (lambda shapes, entries: shapes.append(row_of(shapes, "w1") | {"k": "w94"}), "a run that is not in the dataset: w94"),
    (lambda shapes, entries: shapes.append(row_of(shapes, "w1") | {"k": "w95"}),
     "a line among the run areas, or an area among the lines: w95"),
    (lambda shapes, entries: shapes.append(row_of(shapes, "w5") | {"file": "w8.js"}), "in more than one file: w5"),
    (lambda shapes, entries: shapes.remove(row_of(shapes, "w5")), "in no file: w5"),
    (lambda shapes, entries: shapes.remove(row_of(shapes, "w96")), "a run area is in no file: w96"),
    (lambda shapes, entries: row_of(shapes, "w96").update(drawn=False), "no line, or a coordinate is missing: w96"),
    (lambda shapes, entries: entries[1].update(key=entries[0]["key"]), "two resorts have the same key: "),
    (lambda shapes, entries: entries[1].update(label=entries[0]["label"]), "two resorts have the same label: Alpha, USA")])
def test_each_check_of_the_finished_files_fires(finished, change, message):
    assert check_files(finished) == []
    [failure] = check_files(finished, change)
    assert failure.startswith(message)


@pytest.mark.parametrize("lines", [[], [[]], [[0, 0, 0, 50, None, 0]], [[0, 0, 0, 50, 50, None]]])
def test_a_line_that_is_not_complete_is_read_back_as_not_drawn(tmp_path, finished, lines):
    path = next(path for path in (finished / "model" / "resorts").glob("w*.js") if '"w11"' in path.read_text())
    content = rv.read_js(path)
    content["runs"][0]["l"] = lines
    rv.write_js(tmp_path / path.name, "x=", content)
    assert not row_of(rv.file_shapes(tmp_path), "w11")["drawn"]


def ground_where(known):
    """Ground.heights with heights only where known(x, y) is true, x and y in metres from the corner of the plane."""
    def heights(self, epsg, x, y):
        return np.where(known(x - fx.X0, y - fx.Y0), fx.plane(x, y), np.nan)
    return heights


@pytest.mark.parametrize("known, words", [
    (lambda x, y: np.full(len(x), False), "Alpha, USA and 3 more"), (lambda x, y: x < 300, "Beta, USA and 2 more")])
def test_a_build_without_ground_stops_and_says_what_to_look_at(tmp_path, monkeypatch, capsys, known, words):
    """Without its grid files PROJ gives no heights and no error, and the page would show lines in the air."""
    data_dir = make_viewer_dir(tmp_path)
    monkeypatch.setattr(rv.Ground, "heights", ground_where(known))
    with pytest.raises(SystemExit, match="Self-checks failed; no files written"):
        rv.main(["--data-dir", str(data_dir)])
    out = capsys.readouterr().out
    assert words in out and "PROJ_NETWORK=ON" in out and "cdn.proj.org" in out
    assert not list((data_dir / "model").glob("*resorts*"))


def test_ground_under_half_of_the_vertices_is_enough(tmp_path, monkeypatch):
    """Every line runs from 220 to 400 m north, so this leaves one end of each without ground."""
    monkeypatch.setattr(rv.Ground, "heights", ground_where(lambda x, y: y > 310))
    _, files, _ = built(make_viewer_dir(tmp_path))
    assert len(files) == 4


# ---------------------------------------------------------------- what the files hold

ENTRY = set("key label name region named lat lon step n nearby areas dev test same others runs group comparable".split())
RUN = set("k n at kind y raw c p f w seen drop twin also m l wi".split())


def test_the_files_hold_what_the_schema_says(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    index, files, runs = built(data_dir)
    assert set(index) == set("built snapshot quick opened part candidates_md5 frozen_at credits classes models kinds warnings "
                             "drops figures group_figures ranges trust resorts".split())
    assert all(set(entry) == ENTRY for entry in index["resorts"]) and all(set(run) == RUN for run in runs.values())
    assert all(isinstance(run["y"], int | None) for run in runs.values()) and runs["w1"]["y"] == 1    # an index, not 1.0
    for file in files:
        assert set(file) == {"key", "epsg", "x0", "y0", "base", "terrain", "runs", "areas", "lifts"}
        assert set(file["terrain"]) == {"step", "z"}
    assert len({entry["key"] for entry in index["resorts"]}) == len({entry["label"] for entry in index["resorts"]}) == len(files)
    assert all(isinstance(value, int) for run in runs.values() for part in run["l"] for value in part)     # none is missing
    alpha = next(f for f in files if any(r["k"] == "w1" for r in f["runs"]))
    [area], [lift] = alpha["areas"], alpha["lifts"]
    assert set(area) == RUN | {"path"} and area["n"] == "Run w96" and len(area["at"]) == 2       # the name in the dataset
    assert set(index["ranges"]) == {"line", "area"} == set(index["trust"])
    assert area["l"][0][:3] == area["l"][0][-3:]
    assert set(lift) == {"k", "n", "t", "l"} and (lift["n"], lift["t"]) == ("Big Chair", "chair_lift")
    assert runs["w2"]["m"] == ["w2", "w202"] and runs["w1"]["m"] is None
    assert [key for key, run in runs.items() if "mixed_sources" in run["w"]] == ["w2"] and "mixed_sources" in index["warnings"]
    table = mc.read_table(data_dir / "model" / "difficulty_model_data.csv")
    row = table.assign(group_size=rg.group_sizes(table)).set_index("osm_key").loc["w1"]
    columns = [figure["column"] for figure in index["figures"]]
    for column, value in zip(columns, runs["w1"]["f"], strict=True):
        if pd.isna(row[column]):
            assert value is None, column
        else:
            assert value == (pytest.approx(row[column]) if isinstance(value, float) else row[column]), column
    own = pd.DataFrame([row])
    for saved, thousandths in zip(trained(), runs["w1"]["p"], strict=True):
        finished = wi.finished_probabilities(saved, own)[0]     # a development run too: the finished model rates it
        assert np.array(thousandths) == pytest.approx(1000 * finished, abs=0.51)
    names = {entry["name"]: entry for entry in index["resorts"]}
    far = next(entry for entry in index["resorts"] if entry["runs"] == "w11")
    assert names["Alpha"]["others"] == [far["label"]] and names["Beta"]["others"] == []
    manifest = json.loads((data_dir / "model" / "resorts" / "manifest.json").read_text())
    assert set(manifest) == set("inputs data_rules_hash page_rules_hash quick opened candidates_md5 frozen_at openings "
                                "resorts entries runs runs_by_kind runs_nearby areas_shown areas_by_kind areas_far "
                                "coarse_ground lines_without_heights match match_areas bytes started finished".split())
    assert manifest["lines_without_heights"] == 0


# ---------------------------------------------------------------- what the page needs to rate the runs at another resort

def test_every_run_with_a_prediction_can_be_rated_at_another_resort(tmp_path):
    data_dir = make_viewer_dir(tmp_path, "open")
    index, files, runs = built(data_dir)
    runs["w96"] = area_of(files)
    shared = rv.read_js(data_dir / "model" / "resorts" / "as_if.js")
    table = mc.read_table(data_dir / "model" / tm.DATA_NAME)
    assert shared == json.loads(json.dumps(wi.shared(trained(), table)))
    assert (data_dir / "model" / "resorts" / "as_if.js").read_text().startswith("window.AS_IF=\n")
    assert {key for key, run in runs.items() if run["wi"]} == set(runs) - {"w7", "w12"}         # all but the dropped ones
    inputs = dict(zip(table["osm_key"], wi.run_inputs(table, trained(), (table["status"] != "dropped").to_numpy())))
    assert all(run["wi"] == json.loads(json.dumps(inputs[key])) for key, run in runs.items() if run["wi"])
    rated = [run for run in runs.values() if run["wi"]]     # what is shown is what the field "Rate as if at" calls "here"
    assert {run["kind"] for run in rated} >= {"dev", "test_out"}
    assert all(run["wi"]["here"]["c"] == run["c"] and run["wi"]["here"]["p"] == run["p"] for run in rated)
    assert [own["movable"] for own in index["models"]] == [True] * 3
    assert [own["column"] for own in index["group_figures"]] == ["group_size", *mc.BLOCKS["G"]]
    assert {entry["group"] for entry in index["resorts"]} == {"g0", "g1", "g2"} == set(shared["groups"])
    assert all(entry["comparable"] for entry in index["resorts"])


def test_a_resort_whose_runs_were_all_left_out_cannot_be_compared_with(tmp_path):
    index, _, _ = built(make_viewer_dir(tmp_path, rows={"w10": DROPPED}))
    assert {entry["group"]: entry["comparable"] for entry in index["resorts"]} == {"g0": True, "g1": True, "g2": False}


def test_a_model_without_an_export_is_named(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    folder = data_dir / "model"
    joblib.dump(trained()[1] | {"family": "F4"}, folder / tm.model_file("candidate_2"))
    change_json(folder / "development.json", model_md5=tm.model_md5(folder))
    index, _, runs = built(data_dir)
    assert [own["movable"] for own in index["models"]] == [True, False, True]
    assert runs["w1"]["wi"]["here"]["c"][1] is None and runs["w1"]["c"][1] is not None


@pytest.mark.parametrize("key", ["w8", "w5", "w96"])
def test_a_finished_model_that_predicts_something_else_stops_the_build(tmp_path, key):
    data_dir = make_viewer_dir(tmp_path, "open")
    change_table(data_dir / "model" / "predictions_all_runs.csv", candidate_3_p0=lambda t: t["candidate_3_p0"].mask(
        t["osm_key"] == key, t["candidate_3_p0"] + 1e-5))
    words = f"the finished model gives another prediction than predictions_all_runs.csv for {key}"
    with pytest.raises(SystemExit, match=words):
        rv.main(["--data-dir", str(data_dir)])
    assert not list((data_dir / "model").glob("*resorts*"))


def test_a_build_of_some_resorts_holds_every_group(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    rv.main(["--data-dir", str(data_dir), "--resorts", "beta"])
    part = data_dir / "model" / "resorts_part"
    assert set(rv.read_js(part / "as_if.js")["groups"]) == {"g0", "g1", "g2"}
    assert [entry["group"] for entry in rv.read_js(part / "index.js")["resorts"]] == ["g1"]


def test_geometry_is_right(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    _, files, runs = built(data_dir)
    alpha = next(f for f in files if any(r["k"] == "w1" for r in f["runs"]))
    x, y, z = np.array(runs["w1"]["l"][0]).reshape(-1, 3).T / 10
    assert z + alpha["base"] == pytest.approx(fx.plane(x + alpha["x0"], y + alpha["y0"]), abs=0.2)
    assert len(runs["w1"]["l"]) == 2 and z[0] > z[-1]                       # drawn uphill, stored downhill
    row = pd.read_csv(data_dir / "model" / "difficulty_model_data.csv").set_index("osm_key").loc["w1"]
    assert runs["w1"]["at"] == pytest.approx([row["lat"], row["lon"]], abs=1e-5)
    grid, step = np.array(alpha["terrain"]["z"], float), alpha["terrain"]["step"]          # null becomes NaN
    known = np.isfinite(grid)
    rows, columns = np.flatnonzero(known.any(axis=1)), np.flatnonzero(known.any(axis=0))
    j, i = rows[len(rows) // 2], columns[len(columns) // 2]                 # away from the edges of the raster on both sides
    assert grid[j, i] / 10 + alpha["base"] == pytest.approx(fx.plane(alpha["x0"] + i * step, alpha["y0"] + j * step), abs=0.2)
    assert np.isnan(grid).any() and [lift["k"] for lift in alpha["lifts"]] == ["w90"] and len(alpha["lifts"][0]["l"]) == 6


def test_runs_that_would_be_missed_are_shown_and_counted(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    index, files, runs = built(data_dir)
    alpha = next(f for f in files if any(r["k"] == "w1" for r in f["runs"]))
    entry = next(e for e in index["resorts"] if e["name"] == "Alpha")
    assert [a["k"] for a in alpha["areas"]] == ["w96"] and entry["areas"] == 1 and "w96" in entry["runs"].split()
    assert "nearby" in runs["w3"]["w"] and entry["nearby"] == 1 and "w3" in entry["runs"].split()
    far = next(e for e in index["resorts"] if "w11" in e["runs"].split())
    assert not far["named"] and far["n"] == 1 and "nearby" not in runs["w11"]["w"]
    manifest = json.loads((data_dir / "model" / "resorts" / "manifest.json").read_text())
    assert (manifest["runs_nearby"], manifest["areas_shown"], manifest["areas_far"]) == (2, 1, 0)      # w3 and w9


def test_a_build_of_some_resorts_leaves_out_what_was_counted_on_the_whole_map(tmp_path):
    """These numbers would be wrong beside the other counts of a part."""
    data_dir = make_viewer_dir(tmp_path)
    rv.main(["--data-dir", str(data_dir), "--resorts", "beta"])
    manifest = json.loads((data_dir / "model" / "resorts_part" / "manifest.json").read_text())
    assert manifest["areas_far"] is manifest["lines_without_heights"] is None and manifest["entries"] == 1


def without_heights(shape, *gaps):
    """The line with the heights of some vertices missing: gaps are (part, first, last + 1)."""
    parts = [shapely.get_coordinates(part, include_z=True) for part in shapely.get_parts(shape)]
    for part, start, end in gaps:
        parts[part][start:end, 2] = np.nan
    return shapely.MultiLineString(parts)


def test_a_vertex_without_height_takes_the_nearest_one_along_the_line():
    shape = without_heights(line(20, (400, 320), (310, 220)), (0, 0, 2), (0, 4, 6), (1, 0, 10))
    first, second = rv.to_metres(shape, 32612)
    right = fx.plane(first[:, 0], first[:, 1])
    assert first[:, 2] == pytest.approx(right[[2, 2, 2, 3, 3, 6, 6, 7, 8]], abs=0.01)
    assert np.isnan(second[:, 2]).all()                 # nothing is known of this part


def test_lines_without_any_height_are_left_out_and_counted(tmp_path):
    """w5 has no height at all, w1 none in its second part and too few in the first, and a lift none at one end."""
    data_dir = make_viewer_dir(tmp_path)
    path = data_dir / "out" / "ski_elevation.gpkg"
    ways = pyogrio.read_dataframe(path, layer="way_profiles").set_index("osm_key", drop=False)
    gaps = {"w1": [(0, 3, 6), (1, 0, 10)], "w5": [(0, 0, 19)], "w90": [(0, 0, 3)]}
    ways["geometry"] = [without_heights(shape, *gaps.get(key, [])) for key, shape in ways.geometry.items()]
    pyogrio.write_dataframe(ways, path, layer="way_profiles", geometry_type="MultiLineString Z")
    record_inputs(data_dir)
    index, files, runs = built(data_dir)
    assert "w5" not in runs and len(runs) == 11 and len(runs["w1"]["l"]) == 1
    alpha = next(file for file in files if any(run["k"] == "w1" for run in file["runs"]))
    entry = next(entry for entry in index["resorts"] if entry["name"] == "Alpha")
    assert entry["n"] == len(alpha["runs"]) and "w5" not in entry["runs"].split()
    assert None not in alpha["lifts"][0]["l"]
    manifest = json.loads((data_dir / "model" / "resorts" / "manifest.json").read_text())
    assert (manifest["lines_without_heights"], manifest["runs"]) == (2, 11)
    assert check_files(data_dir) == ["in no file: w5"]              # main knows that it was left out on purpose
    df = rv.read_runs(data_dir / "model" / tm.DATA_NAME, quick=False, opened=False)
    scenes = rv.read_scenes(data_dir / "out", df, None)
    assert scenes["unmeasured"] == {"w5"} and scenes["nearby"].index.equals(df.index)       # run_facts is about every run


@pytest.mark.parametrize("state, quick", [("closed", False), ("open", False), ("open", True)])
def test_counts_in_the_index_equal_the_stored_results(tmp_path, monkeypatch, state, quick):
    """Of the lines. The stored tables hold the run areas too, which are counted apart."""
    data_dir = make_viewer_dir(tmp_path, state, quick)
    if quick:
        monkeypatch.setattr(ev, "test_set_labels", pretend)
    index, _, _ = built(data_dir, *["--quick"] * quick)
    folder, lines = mc.model_dir(data_dir, quick), RUNS["osm_key"]
    oof = pd.read_csv(folder / "oof_predictions.csv")
    own = oof[oof["osm_key"].isin(lines) & ~oof["osm_key"].isin(STAND_INS if quick else [])]
    assert "w95" in set(oof["osm_key"])
    table = mc.read_table(mc.model_dir(data_dir) / tm.DATA_NAME).set_index("osm_key")
    for m, name in enumerate(ev.CANDIDATES):
        rows = own[own["model"] == name]
        learned = wi.finished_probabilities(trained()[m], table.loc[rows["osm_key"]].reset_index())
        assert sum(e["same"]["dev"][m] for e in index["resorts"]) == (learned.argmax(axis=1) == rows["y"].to_numpy()).sum()
        assert sum(band["n"] for band in index["trust"]["line"][m]) == len(rows) == sum(e["dev"] for e in index["resorts"])
        unseen = rows[["p0", "p1", "p2", "p3"]].to_numpy()     # how sure and how right is asked of runs not learned from
        assert sum(band["same"] for band in index["trust"]["line"][m]) == (unseen.argmax(axis=1) == rows["y"]).sum()
        if state == "open":
            tested = pd.read_csv(folder / "test_predictions.csv")
            rows = tested[(tested["model"] == name) & tested["osm_key"].isin(lines)]
            assert sum(e["same"]["test"][m] for e in index["resorts"]) == (
                rows[["p0", "p1", "p2", "p3"]].to_numpy().argmax(axis=1) == rows["y"]).sum()
            assert sum(e["test"] for e in index["resorts"]) == len(rows) == (1 if quick else 3)
            assert len(rows) < (tested["model"] == name).sum()


def test_a_band_of_certainty_holds_its_lower_limit():
    """Runs whose highest probability lies on each limit of TRUST_EDGES, just below it and just above it."""
    # The highest probabilities of the runs of each band, and how many of these runs get their rating.
    bands = [([0.25, 0.2501, 0.3999], 2), ([0.4, 0.4001, 0.4999], 0), ([0.5, 0.5001, 0.5999], 3), ([0.6, 0.6001, 0.6999], 1),
             ([0.7, 0.7001, 0.7999], 2), ([0.8, 0.8001, 0.9999, 1.0], 4)]
    highest = np.array([own for own, _ in bands for own in own])
    proba = np.column_stack([highest, *[(1 - highest) / 3] * 3])               # every run is given class 0
    y = np.concatenate([np.where(np.arange(len(own)) < right, 0, 3) for own, right in bands])
    assert rv.trust_bands(y, proba) == [
        {"from": low, "to": high, "n": len(own), "same": right}
        for low, high, (own, right) in zip((0.25, 0.4, 0.5, 0.6, 0.7, 0.8), (0.4, 0.5, 0.6, 0.7, 0.8, 1), bands, strict=True)]


def test_the_readers_take_what_the_scripts_write(quick_model_dir):
    """Everywhere else the results are made up here, with the columns and names that resort_viewer.py expects."""
    folder, data_path = mc.model_dir(quick_model_dir, quick=True), mc.model_dir(quick_model_dir) / tm.DATA_NAME
    df = rv.read_runs(data_path, quick=True, opened=False).assign(dem_source="usgs-1m")      # the made-up dataset lacks this one
    assert df["is_area"].is_monotonic_increasing and df["is_area"].nunique() == 2
    names = ("oof_predictions.csv", rv.ALL_RUNS_NAME, ev.PREDICTIONS_NAME)
    oof, all_runs, tested = (mc.read_table(folder / name) for name in names)
    assert set(oof["osm_key"]) | set(tested["osm_key"]) <= set(df["osm_key"])
    proba, failures = rv.run_predictions(df, oof, all_runs)
    assert failures == [] and {"dev", "pretend_test", "unrated", "freeride", "held_back"} == set(df["kind"])
    needed = df["kind"].isin(["dev", *rv.FINAL_KINDS]).to_numpy()
    assert np.isfinite(proba[:, needed]).all() and np.isnan(proba[:, ~needed]).all()

    models = rv.load_candidates(folder)
    assert rv.finished_problems(df, proba, models) == []
    inputs, moved = wi.run_inputs(df, models, needed), [wi.export_model(saved) is not None for saved in models]
    assert any(moved) and all((own is not None) == has for own, has in zip(inputs, needed))
    about = rv.run_facts(df, proba, pd.Series(False, index=df.index), inputs)
    stand_ins = df["kind"] == "pretend_test"
    for is_area, mapped in enumerate(rv.MAPPED_AS):
        own = df["is_area"] == is_area
        counts = rv.share_counts([about[key] for key in df.loc[own, "osm_key"]])
        stored = rv.stored_counts(oof, tested, set(df.loc[own, "osm_key"]), set(df.loc[stand_ins, "osm_key"]))
        assert rv.share_problems(counts, stored, mapped) == []
        for name in ev.CANDIDATES:                                             # and nothing is compared with nothing
            right = {"dev": (own & (df["kind"] == "dev")).sum(), "test": (own & stand_ins).sum()}
            assert {evidence: int(np.sum(table)) for evidence, table in stored[name].items()} == right and min(right.values()) > 0


def test_what_a_run_is_compared_with_never_uses_a_test_run(tmp_path):
    before, after = [built(make_viewer_dir(tmp_path / state, state))[0] for state in ("closed", "open")]
    assert before["ranges"] == after["ranges"] and before["trust"] == after["trust"]
    table = mc.read_table(tmp_path / "open" / "model" / "difficulty_model_data.csv").set_index("osm_key")
    row = table.loc[["w3", "w11"], "length_m"]                               # the easy ones
    before["ranges"] = before["ranges"]["line"]
    assert before["ranges"]["length_m"][0] == pytest.approx([np.percentile(row, 10), np.percentile(row, 90)])
    assert "gladed" not in before["ranges"]
    assert before["ranges"]["length_m"][3] == [None, None]                   # the only expert development run is an area


# ---------------------------------------------------------------- names, credits, ground

def test_names_regions_and_credits_come_from_the_map(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    index, _, _ = built(data_dir)
    assert {e["region"] for e in index["resorts"]} == {"USA"} and index["snapshot"] is None and len(index["credits"]) == 1
    assert sorted(e["name"] for e in index["resorts"]) == ["Alpha", "Beta", "Near Test Peak", "Near Test Peak"]

    middle = shapely.Point(fx.to_lonlat(fx.X0 + 300, fx.Y0 + 300))
    site = gpd.GeoDataFrame({"name": ["Old Hill"], "type": ["site"], "other_tags": ["{'site': 'piste', 'note': 'it\\'s old'}"]},
                            geometry=[shapely.GeometryCollection([middle])], crs=4326)
    pyogrio.write_dataframe(site, data_dir / "out" / "ski_nature_merged.gpkg", layer="other_relations", append=True)
    (data_dir / "out" / "ski_nature_merged.json").write_text(json.dumps({"input_snapshot": "2026-11-08T21:21:35Z"}))
    states = gpd.GeoDataFrame({"boundary": "administrative", "admin_level": ["4", "4", "6"],
                               "other_tags": ["{'ISO3166-2': 'US-WY'}", "{'wikidata': 'Q1'}", "{'ISO3166-2': 'US-ID'}"]},
                              geometry=[middle.buffer(1)] * 3, crs=4326)
    pyogrio.write_dataframe(states, data_dir / "out" / "features_near_runs.gpkg", layer="multipolygons")
    (data_dir / "dem" / "manifest.json").write_text(json.dumps({"sources": [
        {"key": key, "attribution": words} for key, words in (("s1m", "USGS"), ("usgs-1m", "USGS"), ("hrdem-1m", "NRCan"))]}))
    record_inputs(data_dir)
    index, _, _ = built(data_dir)
    assert {e["region"] for e in index["resorts"]} == {"WY"} and index["snapshot"] == "2026-11-08T21:21:35Z"
    assert sorted(e["name"] for e in index["resorts"]) == ["Alpha", "Beta", "Old Hill", "Old Hill"]
    assert len(index["credits"]) == 2 and "OpenStreetMap" in index["credits"][0] and index["credits"][1] == "USGS"


def test_a_run_area_partly_without_heights_is_closed_and_complete():
    ring = square(-100, 250, 15, 350)
    known = np.array([[fx.X0 + 20.0, fx.Y0 + 300.0, 2446.0]])
    [filled] = rv.area_rings(ring, 32612, lambda x, y: np.where(x >= fx.X0, fx.plane(x, y), np.nan), known)
    assert np.isfinite(filled).all() and filled[0].tolist() == filled[-1].tolist() and len(filled) == 5
    [borrowed] = rv.area_rings(ring, 32612, lambda x, y: np.full(len(x), np.nan), known)
    assert (borrowed[:, 2] == 2446).all()                # no height of its own at all: that of the nearest run


def test_a_lift_in_pieces_is_one_line_between_its_far_ends():
    parts = [np.array([[0, 0, 100], [0, 50, 130.0]]), np.array([[0, 200, 220], [0, 120, 170], [0, 60, 140.0]])]
    assert rv.cable(parts).tolist() == [[0, 0, 100], [0, 200, 220]]


# ---------------------------------------------------------------- the script

def test_report_says_what_a_build_would_write(tmp_path, capsys, monkeypatch):
    data_dir = make_viewer_dir(tmp_path)
    monkeypatch.setattr(rv.rs, "FINE_STEP_M", 5)                             # every ground is coarser than that
    rv.main(["--data-dir", str(data_dir), "--report"])
    text = capsys.readouterr().out
    assert "4 resorts, 12 run lines, 1 run mapped only as an area" in text
    assert re.search(r"held_back\s+3\s+1\b", text) and "Alpha, USA: 10 m" in text
    assert "index.js" in text and not (data_dir / "model" / "resorts").exists()
    assert "difficulty_model_resorts.html" in text and not list((data_dir / "model").glob("*.html"))


def test_the_page_is_built_again_on_its_own(tmp_path, monkeypatch):
    data_dir = make_viewer_dir(tmp_path)
    page, index = data_dir / "model" / "difficulty_model_resorts.html", data_dir / "model" / "resorts" / "index.js"
    built(data_dir)
    first, data = page.read_text(encoding="utf-8"), index.stat().st_mtime_ns
    assert first.count("plotly.js v") == 1 and md.top_bar("resorts") in first
    assert "The test sets have not been opened yet." in first
    page.unlink()                                                              # the page is missing
    built(data_dir)
    assert page.read_text(encoding="utf-8") == first
    page.write_text("an older page")
    monkeypatch.setattr(rv, "page_rules_hash", lambda: "changed")              # the page's code changed
    built(data_dir)
    assert page.read_text(encoding="utf-8") == first and index.stat().st_mtime_ns == data        # the data files were left alone
    written = page.stat().st_mtime_ns
    built(data_dir)
    assert page.stat().st_mtime_ns == written


def test_other_test_predictions_build_the_files_again(tmp_path):
    """The shares of the page are compared with them, so files that were built before they changed are not up to date."""
    data_dir = make_viewer_dir(tmp_path, "open")
    built(data_dir)
    index, stored = data_dir / "model" / "resorts" / "index.js", data_dir / "model" / "test_predictions.csv"
    written, changed = index.stat().st_mtime_ns, stored.stat().st_mtime_ns + 10 ** 9
    os.utime(stored, ns=(changed, changed))                                    # as if evaluate_models.py had written it again
    built(data_dir)
    assert index.stat().st_mtime_ns != written
    written = index.stat().st_mtime_ns
    built(data_dir)
    assert index.stat().st_mtime_ns == written


@pytest.mark.parametrize("state, quick, words", [
    ("closed", False, r"have not been opened yet\."),
    ("crashed", False, r"were opened on [\d-]+, but the results are not finished\."),
    ("refrozen", False, r"were opened for earlier candidates;"), ("open", False, r"were opened on [\d-]+\."),
    ("open", True, r"real test sets stay closed\.")])
def test_the_page_says_how_far_the_final_test_is(tmp_path, monkeypatch, state, quick, words):
    if quick:
        monkeypatch.setattr(ev, "test_set_labels", pretend)
    data_dir = make_viewer_dir(tmp_path, state, quick)
    built(data_dir, *["--quick"] * quick)
    page = mc.model_dir(data_dir, quick) / "difficulty_model_resorts.html"
    assert re.search(words, page.read_text(encoding="utf-8"))


def test_every_folder_has_a_page_of_its_own(tmp_path, monkeypatch):
    """A build of a few resorts never touches the page of all of them, --report writes no page, and --force writes it again."""
    data_dir = make_viewer_dir(tmp_path)
    full, part = (data_dir / "model" / f"difficulty_model_resorts{end}.html" for end in ("", "_part"))
    rv.main(["--data-dir", str(data_dir), "--resorts", "beta"])
    assert not full.exists() and '<script src="resorts_part/index.js">' in part.read_text(encoding="utf-8")
    built(data_dir)
    assert '<script src="resorts/index.js">' in full.read_text(encoding="utf-8")
    full.write_text("an older page")
    monkeypatch.setattr(rv, "page_rules_hash", lambda: "changed")
    rv.main(["--data-dir", str(data_dir), "--report"])
    assert full.read_text() == "an older page"
    built(data_dir, "--force")
    assert full.read_text(encoding="utf-8") != "an older page"
    assert json.loads((data_dir / "model" / "resorts" / "manifest.json").read_text())["page_rules_hash"] == "changed"


def test_a_missing_line_stops_the_build(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    path = data_dir / "out" / "ski_elevation.gpkg"
    ways = pyogrio.read_dataframe(path, layer="way_profiles")
    kept = ways[~ways["osm_key"].isin(["w5", "w7"])]
    pyogrio.write_dataframe(kept, path, layer="way_profiles", geometry_type="MultiLineString Z")
    record_inputs(data_dir)
    with pytest.raises(SystemExit, match="ski_elevation.gpkg has no line for w5 and 1 more"):
        rv.main(["--data-dir", str(data_dir)])


def test_conventions(tmp_path, monkeypatch):
    data_dir = make_viewer_dir(tmp_path)
    model, run = data_dir / "model", lambda *flags: rv.main(["--data-dir", str(data_dir), *flags])
    folder, part = model / "resorts", model / "resorts_part"
    run("--report")
    assert not folder.exists()
    run()
    times = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    run()
    assert {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == times
    assert "as_if.js" in times and folder / "as_if.js" not in rv.resort_files(folder)
    for gone in (next(folder.glob("w*.js")), folder / "index.js", folder / "as_if.js"):         # one at a time: each is built again
        gone.unlink()
        run()
        assert gone.exists() and set(times) == {p.name for p in folder.iterdir()}, gone.name
    (folder / "w999.js").write_text("a resort that is gone")
    run("--force")
    assert set(times) == {p.name for p in folder.iterdir()}
    for name, key in (("beta", "w8"), ("alpha", "w1")):                        # another choice is not up to date
        run("--resorts", name)
        [file] = part.glob("w*.js")
        assert key in {r["k"] for r in rv.read_js(file)["runs"]}
    with pytest.raises(SystemExit, match="Alpha"):
        run("--resorts", "alpah")
    assert "12345" not in (folder / "index.js").read_text()                    # train_metrics of the made-up development.json
    monkeypatch.setattr(rv, "MAX_FILE_MB", 0)
    with pytest.raises(SystemExit, match="MB"):
        run("--force")
    assert set(times) == {p.name for p in folder.iterdir()} and not list(model.glob("tmp_*"))     # the old files are untouched
    source = Path(rv.__file__).read_text(encoding="utf-8")
    assert not re.search(r"fit_model|\.fit\(|open_test", source)               # it predicts, but never fits or opens the test sets
