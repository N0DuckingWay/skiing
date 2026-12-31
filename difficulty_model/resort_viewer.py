#!/usr/bin/env python3
"""Write the 3D resort page and its data files: every resort with its ground, runs, run areas and lifts.

The page sets the official rating of each run beside what the three candidates predict, on the ground it
lies on. A browser may not read other files from a page opened from disk, but it may load scripts, so each
file is a script of three lines that stores one JSON object (read_js reads it back). resort_shapes.py says
what a resort is and which shape everything has; resort_page.py holds the text of the page.

A run that is mapped only as an area is shown as an outline, with its rating and the predictions like a
line. An area with a run line inside is not shown: the line stands for it. Lines and areas are never counted
together: every share, usual range and band is about one of the two, because the models are less often right
about areas and the figures of an area are measured another way. For areas the ranges and bands come from
those that share no ground with a run line (area_on_line = 0), like nearly all that are shown. Only two figures
come from all runs, lines and areas: the rank of a run in its group (clean_dataset.py) and the size of the group
(run_groups.group_sizes), which is shown and which no model knows.

Every rating the page shows is by the finished candidates, so that a run has one rating at its own resort. They were
trained on the development runs, so these agree with their official rating more often than runs that are new to a
model; the page says so, and works out how far to trust a prediction from the out-of-fold ones that train_models.py
stored (shown_predictions). For the field "Rate as if at" the page works out ratings of its own, and needs the
finished models, the terrain of every group (as_if.js) and some figures of each run (field wi). what_if.py makes
these. This script loads the models and never fits one.

The test lock: until the final test of the frozen candidates is finished (tests_open), no file holds the
rating of a run of the test sets, a prediction for it, what is needed to work one out, or anything that gives
them away. They are taken out
as soon as the dataset is read (hide_ratings), because a value in a file can be read whatever the page
shows. Every dropped run whose group holds such runs, lines or areas, loses its rating too, whatever rule
dropped it: it may be a test run mapped a second time (drawn_twice). In a quick run the real test sets stay
closed for good.

Output (in <data-dir>/model/):
    resorts/index.js          every resort, and what all resorts share: the kinds of run, the figures, what
                              is usual for a class, how often predictions of some certainty are right
    resorts/as_if.js          the finished models and the terrain of every group (what_if.shared)
    resorts/<key>.js          one resort, called after its longest run
    resorts/ratings.csv       osm_key and the class each candidate gives the run on the page, for the dashboard
    resorts/manifest.json     inputs, code hashes, counts, times; written last
    difficulty_model_resorts.html     the page; it needs the folder resorts/ beside it

Usage: python difficulty_model/resort_viewer.py [--data-dir DIR] [--force] [--report] [--quick]
                                                [--resorts TEXT ...]
Up to date files are left alone unless --force is given; when only the page is missing or its code changed,
only the page is written again. --report prints what a build would write, and writes nothing. --quick works
on the results of train_models.py --quick and evaluate_models.py --quick in <data-dir>/model/quick/, which
mean nothing. --resorts builds only the resorts whose label contains one of the texts, in resorts_part/ and
difficulty_model_resorts_part.html, and leaves the full page alone.
"""

from __future__ import annotations

import argparse
import difflib
import functools
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import closing
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import plotly
import pyogrio
import shapely
from plotly.offline import get_plotlyjs
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import clean_dataset  # noqa: E402
import elevation  # noqa: E402
import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402
import ordinal_models  # noqa: E402
import resort_page  # noqa: E402
import resort_shapes as rs  # noqa: E402
import run_groups  # noqa: E402
import train_models as tm  # noqa: E402
import what_if as wi  # noqa: E402
from build_dataset import code_md5  # noqa: E402
from common import (  # noqa: E402
    DEFAULT_DATA_DIR,
    connect_ro,
    finish,
    human_size,
    log,
    now_iso,
    read_json,
    setup_logging,
    tmp_path,
    write_json,
)
from download_dem import osm_key, text  # noqa: E402
from elevation import file_signature  # noqa: E402
from load_database import ELEVATION_NAME, INPUT_NAME, LIFT_TYPES  # noqa: E402

FOLDER_NAME = "resorts"                         # folder of the data files; with --resorts "_part" is added
INDEX_NAME = "index.js"                         # the file about all resorts
AS_IF_NAME = "as_if.js"                         # what the page needs to rate runs as if at another resort (what_if.shared)
MANIFEST_NAME = "manifest.json"                 # the record of the build
RATINGS_NAME = "ratings.csv"                    # the class each run has on the page, for the dashboard (write_ratings)
DATASET_NAME = "difficulty_dataset.csv"         # the dataset before the cleaning; only its size and time are looked at
DATASET_RECORD = "difficulty_dataset.json"      # the record of build_dataset.py: its map and its number of runs
ALL_RUNS_NAME = "predictions_all_runs.csv"      # the predictions evaluate_models.py stores for every run
STATES_NAME = "features_near_runs.gpkg"         # the only file with the outlines of the states and provinces
OSM_CREDIT = "Map data: OpenStreetMap contributors (ODbL)"      # first line of the credits
RATING_COLUMNS = ("y", "y6", "difficulty_raw", "label_conflict_values", "label_conflict")   # all that tells the rating of a run
MAPPED_AS = ("line", "area")                    # runs are counted apart by how they are mapped; the value of is_area is the place
SECRET_FIELDS = ("y", "raw", "also", "c", "p", "wi")        # fields of a run in a file that must be empty when it is held back
FINAL_KINDS = ("test_out", "test_in", "pretend_test", "unrated", "freeride")    # kinds of run whose stored prediction is by the final models
TEXT_FIGURES = tuple(column for column, (_, _, digits) in rs.FIGURES.items() if digits is None)     # figures that are words
RANGE_FIGURES = tuple(column for column in rs.FIGURES if column not in (*TEXT_FIGURES, "gladed"))   # figures with a usual range
RANGE_QUANTILES = (0.1, 0.9)                    # the usual range of a figure: the middle 80% of the development runs of a class
TRUST_EDGES = (0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 1)    # limits of the bands of the highest of the four probabilities
FIGURE_DIGITS = 7                               # significant digits of a figure in a file
PLACE_DIGITS = 5                                # decimals of latitudes and longitudes in a file: about 1 m
SAME_PROBA = 1e-6                               # two stored probabilities this close count as the same
MAX_FILE_MB = 4                                 # a larger file means a mistake; the largest resort needs about 1 MB
MIN_GROUND = 0.5                                # share of the run vertices of a resort that must have ground under them
LOG_EVERY = 100                                 # a line in the log after this many resorts


# ---------------------------------------------------------------- hashes and files

def rules(quick: bool) -> dict:
    """The settings and the code that decide what is in the data files (any edit builds them again).

    Args:
        quick: Whether for a quick run, whose pretend test runs train_models.py chooses.

    Returns:
        lift_types, and the md5 of each code file by its name. The page is not among them: its own hash
        lets it be written again without the data.
    """
    modules = (rs, mc, mm, elevation, clean_dataset, ev, wi, ordinal_models, run_groups, *([tm] if quick else []))
    return {"lift_types": LIFT_TYPES, "code_md5": code_md5(__file__, *(module.__file__ for module in modules))}


def data_rules_hash(quick: bool) -> str:
    """The md5 of rules(quick)."""
    return hashlib.md5(json.dumps(rules(quick), sort_keys=True).encode()).hexdigest()


def page_rules_hash() -> str:
    """The md5 of everything that decides how the page looks, apart from the data (a change writes the page again)."""
    made_of = {"code_md5": code_md5(resort_page.__file__, md.__file__), "plotly": plotly.__version__}
    return hashlib.md5(json.dumps(made_of, sort_keys=True).encode()).hexdigest()


def input_files(data: Path, quick: bool) -> dict[str, Path]:
    """List the files a build reads, and stop if one is missing that it can't do without.

    Args:
        data: The data directory.
        quick: Whether to take the results of a quick run. The dataset itself has no quick version.

    Returns:
        Every file that is read or compared and exists, by its folder and name ("model/candidates.json"). The model files
        must exist too, but are not in the list: development.json holds their md5.

    Raises:
        SystemExit: A needed file is missing. The message names the script that writes it.
    """
    folder, out, dem = mc.model_dir(data, quick), data / "out", data / "dem"
    training = f"difficulty_model/train_models.py{' --quick' if quick else ''}"
    needed = {**{mc.model_dir(data) / name: "difficulty_model/build_dataset.py" for name in (DATASET_NAME, DATASET_RECORD)},
              **{mc.model_dir(data) / name: "difficulty_model/clean_dataset.py" for name in (tm.DATA_NAME, tm.CLEANING_NAME)},
              **{folder / name: training for name in ("candidates.json", "feature_spec.json", "development.json",
                                                      "oof_predictions.csv")},
              out / INPUT_NAME: "osm_data/merge_features.py", out / ELEVATION_NAME: "osm_data/elevation.py",
              dem / "dem_index.gpkg": "osm_data/download_dem.py"}
    for path, step in (needed | {folder / tm.model_file(name): training for name in tm.MODEL_NAMES}).items():
        if not path.exists():
            sys.exit(f"Missing {path}. Run {step} first.")
    optional = (folder / ALL_RUNS_NAME, folder / ev.PREDICTIONS_NAME, folder / "metrics.json",
                (out / INPUT_NAME).with_suffix(".json"), out / STATES_NAME, dem / MANIFEST_NAME)
    return {f"{path.parent.name}/{path.name}": path for path in (*needed, *(path for path in optional if path.exists()))}


def check_map(data: Path) -> None:
    """Stop if the map is not the one that the dataset was built from.

    The lines, areas and names come from the map, the figures and the predictions from the dataset. With another map
    the page would show new lines with the figures of the old ones.

    Args:
        data: The data directory.

    Raises:
        SystemExit: The merged map or the heights changed since build_dataset.py read them.
    """
    record = read_json(mc.model_dir(data) / DATASET_RECORD) or {}
    for path in (data / "out" / name for name in (INPUT_NAME, ELEVATION_NAME)):
        if record.get("inputs", {}).get(path.stem) != file_signature(path):
            sys.exit(f"The dataset was not built from {path.name} as it is now. Run difficulty_model/build_dataset.py first.")


def check_cleaning(data: Path) -> None:
    """Stop if the runs are not those of the present dataset. check_map comes first: a new dataset needs a new cleaning.

    Without this, a map for which only build_dataset.py ran again would pass check_map, although the runs, their figures
    and their predictions are still those of the old one.

    Args:
        data: The data directory.

    Raises:
        SystemExit: The dataset changed since clean_dataset.py read it.
    """
    record, dataset = read_json(mc.model_dir(data) / tm.CLEANING_NAME) or {}, mc.model_dir(data) / DATASET_NAME
    if record.get("inputs", {}).get(dataset.stem) != file_signature(dataset):
        sys.exit(f"{tm.DATA_NAME} was not made from {DATASET_NAME} as it is now. Run difficulty_model/clean_dataset.py first.")


def write_js(path: Path, start: str, data: dict) -> None:
    """Write a data file: a script of three lines that stores one JSON object.

    Args:
        path: The file.
        start: The first line, an assignment without its value.
        data: The object. NaN becomes null.
    """
    content = json.dumps(tm.plain(data), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(f"{start}\n{content}\n;\n", encoding="utf-8")


def read_js(path: Path) -> dict:
    """Read the object out of a data file that write_js wrote."""
    return json.loads(path.read_text(encoding="utf-8").split("\n")[1])


def resort_files(folder: Path) -> list[Path]:
    """The files of the resorts in a folder, without the two that are about all resorts."""
    return sorted(path for path in folder.glob("*.js") if path.name not in (INDEX_NAME, AS_IF_NAME))


def is_current(folder: Path, facts: dict) -> bool:
    """Tell whether the data files are complete and made from the present inputs.

    Args:
        folder: The folder of the data files. It may be missing.
        facts: What the manifest must say: inputs, data_rules_hash, opened and resorts.

    Returns:
        True if nothing has to be built.
    """
    manifest = read_json(folder / MANIFEST_NAME) or {}
    return ({name: manifest.get(name) for name in facts} == facts
            and all((folder / name).exists() for name in (INDEX_NAME, AS_IF_NAME, RATINGS_NAME))
            and len(resort_files(folder)) == manifest["entries"])


def page_path(folder: Path) -> Path:
    """The page that belongs to a folder of data files, and lies beside it."""
    page = folder.parent / md.PAGES["resorts"][0]
    return page.with_stem(page.stem + folder.name.removeprefix(FOLDER_NAME))


def write_page(folder: Path, freeze: str, quick: bool) -> None:
    """Write the page that shows the data files of a folder.

    Args:
        folder: The folder of the data files.
        freeze: The sentence on the models and their final test (model_dashboard.freeze_line).
        quick: Whether the results are those of a quick run.
    """
    colors = {"classes": md.GROUND_CLASS_COLORS, "differences": md.DIFFERENCE_COLORS, "bands": md.BAND_COLORS,
              "signs": md.CLASS_SIGNS}
    page = page_path(folder)
    tmp = tmp_path(page)
    tmp.write_text(resort_page.page_html(get_plotlyjs(), md.PAGE_CSS, md.THEME_JS, md.top_bar("resorts"), freeze, colors,
                                         folder.name, quick), encoding="utf-8")
    finish(tmp, page)


# ---------------------------------------------------------------- the test lock

def tests_open(folder: Path, frozen: dict, data_path: Path, quick: bool) -> bool:
    """Tell whether the ratings of the test runs and the predictions for them may be shown.

    Args:
        folder: The model folder.
        frozen: The content of candidates.json.
        data_path: difficulty_model_data.csv.
        quick: Whether this is a quick run, for which the real test sets are always closed.

    Returns:
        True when the final test of these candidates is finished.

    Raises:
        SystemExit: The candidates were tested, but the results are missing or not theirs. That happens when
            evaluate_models.py stopped after it had saved the predictions.
    """
    if quick or not ev.was_scored(frozen):
        return False
    metrics = read_json(folder / "metrics.json") or {}
    if (metrics.get("candidates_md5") != frozen["candidates_md5"]
            or not all((folder / name).exists() for name in (ALL_RUNS_NAME, ev.PREDICTIONS_NAME))
            or metrics.get("inputs") != ev.input_signatures(folder, data_path)):
        sys.exit("The test results are missing or belong to another training; run evaluate_models.py again.")
    return True


def drawn_twice(df: pd.DataFrame, held: pd.Series) -> pd.Series:
    """Find the runs that may be a held-back run mapped a second time.

    Args:
        df: All runs, lines and areas, with group_id and status: the held-back run can be an area.
        held: Whether each run is held back, with the index of df.

    Returns:
        True for the dropped runs of a group with held-back runs, whatever rule dropped them: drop_rule names only the
        first rule that matched, so a second drawing can have an earlier one than R11. Which run each of them repeats
        is not stored, so all of them count.
    """
    return (df["status"] == "dropped") & df["group_id"].isin(df.loc[held, "group_id"])


def hide_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Take out the ratings that nobody may see yet.

    This is stricter than the review files of the cleaning (clean_dataset.hide_ratings), which still say of a dropped
    run that it is freeride. That is no rating on the scale, but the page has no need to say it.

    Args:
        df: The runs, with kind, twin and RATING_COLUMNS.

    Returns:
        A copy of df in which RATING_COLUMNS are empty for the held-back runs and for the dropped runs that may
        repeat one (twin). Once the final test is finished there are neither.
    """
    held = (df["kind"] == "held_back") | df["twin"]
    return df.assign(**{column: df[column].mask(held) for column in RATING_COLUMNS})


def read_runs(data_path: Path, quick: bool, opened: bool) -> pd.DataFrame:
    """Read the runs, without the ratings that nobody may see yet.

    Everything that depends on the other runs of a group is worked out on lines and areas together: the test runs of a
    group can all be areas, and so can the runs that the models learned from there.

    Args:
        data_path: difficulty_model_data.csv.
        quick: Whether this is a quick run.
        opened: Whether the final test is finished (tests_open).

    Returns:
        Every run line and then every run area, dropped ones too, numbered from 0, with more columns:
          kind: a key of resort_shapes.KINDS.
          twin: whether its rating is taken out because the run may repeat a held-back one (drawn_twice).
          seen: whether its group has development runs, on which the models were trained.
          near_tests: whether its group has runs of the test sets by their split. self_checks finds out with it, and without
            kind and twin, which ratings must not be in a file.
          path_straight, path_wide: whether a run area has that flag of elevation.py (resort_shapes.AREA_FLAGS).
          group_size: how many runs and run areas its ranks compare it with (run_groups.group_sizes).
    """
    df = mc.read_table(data_path).copy()        # copy: a table from a wide CSV lies in pieces, and pandas warns when it grows
    df["kind"] = rs.run_kinds(df, ev.test_set_labels(df, quick), quick, opened)
    df["group_size"] = run_groups.group_sizes(df)
    df["twin"] = drawn_twice(df, df["kind"] == "held_back")
    for column, own in (("seen", df["kind"] == "dev"), ("near_tests", df["split"].isin(list(mc.TEST_SETS)))):
        df[column] = df["group_id"].isin(df.loc[own, "group_id"])
    flags = [set((text(own) or "").split(";")) for own in df["elevation_flags"]]
    df = hide_ratings(df).assign(**{name: [name in own for own in flags] for name in rs.AREA_FLAGS})
    return df.sort_values("is_area", kind="stable", ignore_index=True)


# ---------------------------------------------------------------- predictions

def example(keys: Iterable[str]) -> str:
    """Name the first of some things in a message, and say how many more there are.

    Args:
        keys: Their names, for example osm_keys; at least one.

    Returns:
        A text such as "w5 and 2 more", or "w5" alone.
    """
    first, *more = keys
    return first + (f" and {len(more):,} more" if more else "")


def run_predictions(df: pd.DataFrame, oof: pd.DataFrame, all_runs: pd.DataFrame | None) -> tuple[np.ndarray, list[str]]:
    """Find the stored probabilities of each candidate for each run, none of them by a model that was fitted on the run.

    The page does not show them for development runs (shown_predictions). They tell how often a prediction is right
    for a run that a model has not learned from.

    Args:
        df: The runs, with osm_key and kind.
        oof: The table of oof_predictions.csv, for the development runs.
        all_runs: The table of predictions_all_runs.csv, for all others; None if there is none of these candidates.

    Returns:
        A tuple (proba, failures). proba is a (candidates, runs, classes) array in the order of df, NaN for runs
        without a prediction: held-back and dropped ones, and without all_runs all but the development runs. failures
        are messages about development runs without a prediction, and about predictions in all_runs that are not by
        the model they should be by.
    """
    kind, proba = df["kind"], np.full((len(ev.CANDIDATES), len(df), len(ev.PROBA)), np.nan)
    dev, final = (kind == "dev").to_numpy(), kind.isin(FINAL_KINDS).to_numpy()
    stored = None if all_runs is None else all_runs.set_index("osm_key").reindex(df["osm_key"])
    differs = np.zeros(len(df), dtype=bool)
    for m, name in enumerate(ev.CANDIDATES):
        proba[m, dev] = oof[oof["model"] == name].set_index("osm_key")[ev.PROBA].reindex(df.loc[dev, "osm_key"])
        if stored is not None:
            own = stored[[f"{name}_{column}" for column in ev.PROBA]].to_numpy(float)
            proba[m, final] = own[final]
            differs |= ~np.isclose(own, proba[m], rtol=0, atol=SAME_PROBA).all(axis=1)
    checks = [(dev & np.isnan(proba).any(axis=(0, 2)), "oof_predictions.csv has no prediction")]
    if stored is not None:
        made_by = stored["prediction_type"].to_numpy()
        checks += [(dev & ((made_by != "oof") | differs), f"{ALL_RUNS_NAME} holds a prediction that is not out-of-fold"),
                   (final & (made_by != "final"), f"{ALL_RUNS_NAME} holds a prediction that is not by the final model")]
    return proba, [f"{words} for {example(df.loc[wrong, 'osm_key'])}" for wrong, words in checks if wrong.any()]


def load_candidates(folder: Path) -> list[dict]:
    """Load the finished candidates.

    Args:
        folder: The model folder. Look for an ev.training_problem first: it compares the files with their md5.

    Returns:
        What the file of each of ev.CANDIDATES holds: model, temperature, family and columns.
    """
    return [joblib.load(folder / tm.model_file(name)) for name in ev.CANDIDATES]


def finished_problems(df: pd.DataFrame, proba: np.ndarray, models: list[dict]) -> list[str]:
    """Check that the finished models still predict what is stored: the page compares its own ratings with theirs.

    Args:
        df: The runs (read_runs).
        proba: Their stored probabilities (run_predictions).
        models: What load_candidates returned.

    Returns:
        A message if a run of FINAL_KINDS has a stored prediction that a finished model does not give it now, else none.
    """
    final = df["kind"].isin(FINAL_KINDS).to_numpy() & np.isfinite(proba).all(axis=(0, 2))
    if not final.any():
        return []                               # before the final test: all stored predictions are out-of-fold
    now = np.stack([wi.finished_probabilities(saved, df[final]) for saved in models])
    differs = ~np.isclose(now, proba[:, final], rtol=0, atol=SAME_PROBA).all(axis=(0, 2))
    return [f"the finished model gives another prediction than {ALL_RUNS_NAME} for "
            f"{example(df.loc[final, 'osm_key'][differs])}"] if differs.any() else []


def shown_predictions(df: pd.DataFrame, proba: np.ndarray, models: list[dict]) -> np.ndarray:
    """Find the probabilities the page shows: those the finished candidates give, also for the development runs.

    The field "Rate as if at" rates with the finished candidates, so a run has the same rating with the field empty.
    A development run was fitted on, so it agrees with its official rating more often than a new run would.

    Args:
        df: The runs (read_runs).
        proba: Their stored probabilities (run_predictions). They say which runs have a prediction at all.
        models: What load_candidates returned.

    Returns:
        A (candidates, runs, classes) array like proba, NaN for the same runs.
    """
    shown, predicted = proba.copy(), np.isfinite(proba).all(axis=(0, 2))
    if predicted.any():                                 # a model can't predict for no runs
        shown[:, predicted] = np.stack([wi.finished_probabilities(saved, df[predicted]) for saved in models])
    return shown


def development_table(df: pd.DataFrame, shown: np.ndarray) -> pd.DataFrame:
    """Lay out the shown predictions of the development runs like oof_predictions.csv, for stored_counts.

    Args:
        df: The runs (read_runs).
        shown: Their shown probabilities (shown_predictions).

    Returns:
        A row per candidate and development run, with osm_key, y, model and the four probabilities.
    """
    dev = (df["kind"] == "dev").to_numpy()
    return pd.concat([df.loc[dev, ["osm_key", "y"]].assign(model=name, **dict(zip(ev.PROBA, shown[m, dev].T)))
                      for m, name in enumerate(ev.CANDIDATES)], ignore_index=True)


def usual_ranges(df: pd.DataFrame) -> dict[str, list[list[float | None]]]:
    """Say which figures are usual for each class.

    Args:
        df: Development runs that are all mapped the same way, with y and RANGE_FIGURES.

    Returns:
        For each figure one pair per class: the 10th and the 90th percentile over its runs, None without runs.
    """
    both = pd.MultiIndex.from_product([range(len(mc.CLASS_NAMES)), RANGE_QUANTILES])
    table = df.groupby("y")[list(RANGE_FIGURES)].quantile(list(RANGE_QUANTILES)).reindex(both)
    return {column: [[short(value) for value in pair] for pair in table[column].to_numpy().reshape(-1, 2)]
            for column in RANGE_FIGURES}


def trust_bands(y: np.ndarray, proba: np.ndarray) -> list[dict]:
    """Count how often a model is right when it is about this sure.

    Args:
        y: The rating of each of the development runs, which are all mapped the same way.
        proba: The probabilities a candidate gives them.

    Returns:
        One dict per band of the highest probability (TRUST_EDGES; a band holds its lower limit): from, to, n (runs)
        and same (runs given their rating).
    """
    bands = len(TRUST_EDGES) - 1
    band = np.digitize(proba.max(axis=1), TRUST_EDGES[1:-1])        # the first and the last band also take what lies outside
    n, same = np.bincount(band, minlength=bands), np.bincount(band[mm.hard_class(proba) == y], minlength=bands)
    return [{"from": TRUST_EDGES[i], "to": TRUST_EDGES[i + 1], "n": n[i], "same": same[i]} for i in range(bands)]


# ---------------------------------------------------------------- reading the map

def points_of(shapes: gpd.GeoDataFrame, column: str) -> pd.DataFrame:
    """Take shapes apart into their vertices.

    Args:
        shapes: Any shapes in EPSG:4326.
        column: The column that names them.

    Returns:
        One row per vertex: column, lon and lat.
    """
    places, at = shapely.get_coordinates(shapes.geometry.to_numpy(), return_index=True)
    return pd.DataFrame({column: shapes[column].to_numpy()[at], "lon": places[:, 0], "lat": places[:, 1]})


def read_tagged(path: Path, layer: str, where: str, tag: str, columns: list[str]) -> gpd.GeoDataFrame:
    """Read the features that have a tag without a column of its own.

    SQLite reads the tag, as in build_dataset.py: other_tags is JSON5, and pyogrio returns it as text or as a dict,
    depending on the program that wrote the file.

    Args:
        path: A GeoPackage of the pipeline.
        layer: The layer.
        where: An SQL condition on the other columns.
        tag: The key of the tag.
        columns: More columns to read.

    Returns:
        The features that have the tag, with its value in the column tag.
    """
    with closing(connect_ro(path)) as con:
        rows = con.execute(f'SELECT fid, json_extract(other_tags, ?) FROM "{layer}" WHERE {where}', (f'$."{tag}"',))
        values = {fid: value for fid, value in rows if value is not None}
    shapes = pyogrio.read_dataframe(path, layer=layer, fids=list(values), columns=columns, fid_as_index=True)
    return shapes.assign(tag=shapes.index.map(values))


def read_lifts(merged: Path) -> pd.DataFrame:
    """Read what the lifts are called.

    Args:
        merged: ski_nature_merged.gpkg.

    Returns:
        name (missing for some) and aerialway of every lift, without zip lines and other cables, by osm_key.
    """
    types = ", ".join(f"'{kind}'" for kind in LIFT_TYPES)
    lifts = pyogrio.read_dataframe(merged, layer="lines", where=f"aerialway IN ({types})", read_geometry=False,
                                   columns=["osm_id", "name", "aerialway"])
    return lifts.set_index(lifts["osm_id"].map(lambda number: osm_key("lines", number)))


def read_areas(merged: Path, heights: Path) -> gpd.GeoDataFrame:
    """Read the downhill runs that are mapped as areas.

    Args:
        merged: ski_nature_merged.gpkg.
        heights: ski_elevation.gpkg, which says which areas are runs.

    Returns:
        osm_key, the outline of each, and path: the way down it as a line with heights, None if there is none.
    """
    paths = pyogrio.read_dataframe(heights, layer="area_paths", columns=["osm_key"])
    keys = pyogrio.read_dataframe(heights, layer="way_elevation", where="kind = 'run_area'", columns=["osm_key"])["osm_key"]
    areas = pyogrio.read_dataframe(merged, layer="multipolygons", where="piste_type IS NOT NULL",
                                   columns=["osm_id", "osm_way_id"])
    areas = areas.assign(osm_key=[osm_key("multipolygons", *ids) for ids in zip(areas["osm_id"], areas["osm_way_id"])])
    areas = areas.loc[areas["osm_key"].isin(keys), ["osm_key", "geometry"]].reset_index(drop=True)
    known = {key: path for key, path in zip(paths["osm_key"], paths.geometry) if path is not None and not path.is_empty}
    return areas.assign(path=pd.Series([known.get(key) for key in areas["osm_key"]], dtype=object))


def read_places(merged: Path) -> pd.DataFrame:
    """Read what a resort without a name can be called after.

    Args:
        merged: ski_nature_merged.gpkg.

    Returns:
        One row per vertex of each mapped ski area (kind "resort") and each peak (kind "peak"): name, lon, lat, kind.
    """
    sites = read_tagged(merged, "other_relations", "type = 'site' AND name IS NOT NULL", "site", ["name"])
    outlines, peaks = (pyogrio.read_dataframe(merged, layer=layer, where=f"name IS NOT NULL AND {where}", columns=["name"])
                       for layer, where in (("multipolygons", "landuse = 'winter_sports'"),
                                            ("points", "\"natural\" IN ('peak', 'volcano')")))
    return pd.concat([points_of(shapes, "name").assign(kind=kind) for shapes, kind in
                      ((sites[sites["tag"] == "piste"], "resort"), (outlines, "resort"), (peaks, "peak"))], ignore_index=True)


def read_states(path: Path) -> gpd.GeoDataFrame | None:
    """Read the outlines of the states and provinces.

    Args:
        path: features_near_runs.gpkg.

    Returns:
        The outlines with their ISO 3166-2 code ("US-UT") in the column code, or None without the file.
    """
    if not path.exists():
        log.warning("%s is missing: the page names the country of a resort and not its state", path)
        return None
    states = read_tagged(path, "multipolygons", "boundary = 'administrative' AND admin_level = '4'", "ISO3166-2", [])
    return states.rename(columns={"tag": "code"})


def read_credits(manifest: Path, used: set[str]) -> list[str]:
    """Say whom to thank for the map and the heights.

    Args:
        manifest: dem/manifest.json.
        used: The sources whose heights are in the files.

    Returns:
        The lines, each once. Without the manifest only that of OpenStreetMap.
    """
    known = read_json(manifest)
    if known is None:
        log.warning("%s is missing: the page does not say where the heights come from", manifest)
        return [OSM_CREDIT]
    return list(dict.fromkeys([OSM_CREDIT, *(source["attribution"] for source in known["sources"] if source["key"] in used)]))


def with_heights(lines: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, int]:
    """Leave out every line of which no height is known, because it can't be drawn on the ground.

    Args:
        lines: Runs and lifts with heights, each a line in one part or several.

    Returns:
        A tuple (kept, left_out). kept has the ways that have a height somewhere, without their parts that have none.
        left_out is the number of parts that are gone, those of ways that are gone altogether included.
    """
    parts, way = shapely.get_parts(lines.geometry.to_numpy(), return_index=True)
    places, part = shapely.get_coordinates(parts, include_z=True, return_index=True)
    known = np.bincount(part, np.isfinite(places[:, 2]), minlength=len(parts)) > 0
    if known.all():
        return lines, 0
    left_out = int((~known).sum())
    log.warning("%d lines without any height are left out", left_out)
    own, at = np.unique(way[known], return_inverse=True)
    return lines.iloc[own].set_geometry(shapely.multilinestrings(parts[known], indices=at), crs=lines.crs), left_out


# ---------------------------------------------------------------- resorts

def resort_table(df: pd.DataFrame, entry: pd.Series, places: pd.DataFrame, states: gpd.GeoDataFrame | None) -> pd.DataFrame:
    """Put together what the page says about each resort before anything is drawn.

    Args:
        df: The runs.
        entry: The entry of each run (resort_shapes.assign_entries), with the index of df.
        places: What read_places returned.
        states: What read_states returned.

    Returns:
        One row per entry: name, named, lat and lon (the mean of its runs), group_id, region, label and key.
    """
    runs = df.groupby(entry)
    table = rs.name_entries(df, entry, places).join(runs[["lat", "lon"]].mean()).join(runs[["group_id", "country"]].first())
    table["region"] = rs.region_codes(table["lon"], table["lat"], states, table.pop("country"))
    return table.assign(label=rs.entry_labels(table), key=rs.anchor_runs(df, entry))


def choose_resorts(labels: pd.Series, texts: list[str]) -> pd.Series:
    """Find the resorts that --resorts asks for.

    Args:
        labels: The label of each resort.
        texts: Parts of labels. Upper and lower case are the same.

    Returns:
        True for each resort whose label contains one of the texts, with the index of labels.

    Raises:
        SystemExit: No label contains any of them. The message names the three closest labels.
    """
    lower, chosen = labels.str.lower(), pd.Series(False, index=labels.index)
    by_lower, unknown = dict(zip(lower, labels)), []
    for words in texts:
        found = lower.str.contains(words.lower(), regex=False)
        chosen |= found
        if not found.any():
            closest = difflib.get_close_matches(words.lower(), list(by_lower), n=3, cutoff=0)
            unknown.append(f'No resort is called "{words}". The closest are: {"; ".join(by_lower[label] for label in closest)}.')
    if not chosen.any():
        sys.exit(" ".join(unknown))
    for problem in unknown:
        log.warning(problem)
    return chosen


# ---------------------------------------------------------------- shapes of one resort, in metres of its UTM zone

def to_metres(geom: shapely.Geometry, epsg: int) -> list[np.ndarray]:
    """Turn a line with heights from longitude and latitude into metres.

    Args:
        geom: A line, in one part or several.
        epsg: The UTM zone.

    Returns:
        Each part as an (n, 3) array: metres east and north, and the height. A vertex without height has that of the
        nearest vertex along the part that has one; a part without any height stays without.
    """
    turn, parts = elevation.transformer("EPSG:4326", f"EPSG:{epsg}").transform, []
    for part in shapely.get_parts(geom):
        lon, lat, z = shapely.get_coordinates(part, include_z=True).T
        x, y = turn(lon, lat)
        known = np.isfinite(z)
        if known.any() and not known.all():
            along = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))][:, None]
            z = z[known][cKDTree(along[known]).query(along)[1]]
        parts.append(np.column_stack([x, y, z]))
    return parts


def cable(parts: list[np.ndarray]) -> np.ndarray:
    """Draw a lift as one straight line, because its heights are those of the ground under the cable.

    Args:
        parts: The parts of the lift in metres, in any order.

    Returns:
        A (2, 3) array: the two part ends that lie farthest apart.
    """
    ends = np.concatenate([part[[0, -1]] for part in parts])
    return ends[np.column_stack(np.triu_indices(len(ends), 1))[pdist(ends[:, :2]).argmax()]]


def area_rings(geom: shapely.Geometry, epsg: int, heights: Callable, known: np.ndarray) -> list[np.ndarray]:
    """Draw a run area as closed lines on the ground.

    Args:
        geom: A polygon or several, in longitude and latitude.
        epsg: The UTM zone.
        heights: A function that takes two arrays, metres east and north, and returns the heights there, NaN where
            none are known.
        known: An (n, 3) array of places near the area whose height is known, in metres.

    Returns:
        Each ring as an (n, 3) array whose last row repeats the first, thinned out with OUTLINE_M. Where no height is
        known it has that of the nearest place of the ring or of known, so that the line does not break off.
    """
    turn = elevation.transformer("EPSG:4326", f"EPSG:{epsg}").transform
    rings = shapely.get_rings(shapely.get_parts(shapely.transform(geom, turn, interleaved=False)))
    drawn = []
    for ring in shapely.simplify(rings, rs.OUTLINE_M, preserve_topology=True):
        x, y = shapely.get_coordinates(ring).T
        xyz = np.column_stack([x, y, heights(x, y)])
        gap = np.isnan(xyz[:, 2])
        if gap.any():
            sure = np.concatenate([xyz[~gap], known])
            xyz[gap, 2] = sure[cKDTree(sure[:, :2]).query(xyz[gap, :2])[1], 2]
        drawn.append(xyz)
    return drawn


def decimetres(values: np.ndarray) -> list:
    """Round metres to whole decimetres, as nested lists of int. What is missing or infinite becomes None."""
    whole, out = np.rint(10 * values), np.full(values.shape, None, dtype=object)
    finite = np.isfinite(whole)
    out[finite] = whole[finite].astype(int)
    return out.tolist()


class Ground:
    """The heights of the downloaded elevation data, and a record of the sources they came from.

    Args:
        dem_dir: The dem/ folder.
    """

    def __init__(self, dem_dir: Path):
        self.dem = elevation.Dem(dem_dir, gpd.read_file(dem_dir / "dem_index.gpkg", layer="tiles"))
        self.sources: set[str] = set()      # the keys of all sources used so far

    def heights(self, epsg: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Look up the heights of places given in metres of a UTM zone, NaN where none are known."""
        z, cell = self.dem.sample(*elevation.transformer(f"EPSG:{epsg}", "EPSG:4326").transform(x, y))
        self.sources.update(self.dem.source[np.unique(cell[cell >= 0])])
        return z


def no_heights(epsg: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Stand in for Ground.heights where only the size of the grid is asked for."""
    return np.full(len(x), np.nan)


def lay_out(runs: Iterable[shapely.Geometry], lifts: Iterable[shapely.Geometry], heights: Callable) -> dict:
    """Bring the lines of a resort into metres and measure the ground under them.

    Args:
        runs: The lines of its runs in longitude and latitude, with heights.
        lifts: The lines of its lifts.
        heights: Ground.heights or no_heights.

    Returns:
        A dict: epsg, the UTM zone of the middle of the runs; runs, the parts of each run in metres; lifts, one
        straight line each; grid, what resort_shapes.terrain_grid returned.
    """
    runs = list(runs)
    west, south, east, north = shapely.total_bounds(runs)
    epsg = elevation.utm_epsg((west + east) / 2, (south + north) / 2)
    parts, cables = [to_metres(run, epsg) for run in runs], [cable(to_metres(lift, epsg)) for lift in lifts]
    every = np.concatenate([*(part for run in parts for part in run), *cables])[:, :2]
    grid = rs.terrain_grid((*every.min(axis=0), *every.max(axis=0)), functools.partial(heights, epsg))
    return {"epsg": epsg, "runs": parts, "lifts": cables, "grid": grid}


def resort_file(key: str, layout: dict, runs: list[dict], lifts: pd.DataFrame, areas: gpd.GeoDataFrame,
                about_areas: list[dict], heights: Callable) -> dict:
    """Put together the file of one resort.

    Args:
        key: The osm_key it is called after.
        layout: What lay_out returned.
        runs: What run_facts says about each of its runs, in the order of layout["runs"].
        lifts: name and aerialway of its lifts by osm_key, in the order of layout["lifts"].
        areas: Its run areas that no run line stands for (read_areas).
        about_areas: What run_facts says about each of them, in the same order.
        heights: Ground.heights.

    Returns:
        The content of <key>.js: every place in decimetres from its south-west corner and its lowest height.
    """
    epsg, grid = layout["epsg"], layout["grid"]
    known = np.concatenate([part for run in layout["runs"] for part in run])
    known = known[np.isfinite(known[:, 2])]
    lines = [rs.downhill_parts([rs.simplify(part, facts["k"]) for part in run])
             for facts, run in zip(runs, layout["runs"], strict=True)]
    rings = [area_rings(geom, epsg, functools.partial(heights, epsg), known) for geom in areas.geometry]
    # A straight line across an area is no way down, so it gives no height profile.
    ways = [[] if path is None or "path_straight" in facts["w"] else
            rs.downhill_parts([rs.simplify(part, facts["k"]) for part in to_metres(path, epsg)])
            for facts, path in zip(about_areas, areas["path"], strict=True)]
    drawn = [*(part for way in (*lines, *rings, *ways) for part in way), *layout["lifts"]]
    base = math.floor(np.nanmin(np.concatenate([grid["z"].ravel(), *(part[:, 2] for part in drawn)])))
    corner = np.array([grid["x0"], grid["y0"], base])

    def flat(part: np.ndarray) -> list[int | None]:
        """A line as x, y, z, x, y, z, ... from the corner."""
        return decimetres((part - corner).ravel())

    return {
        "key": key, "epsg": epsg, "x0": grid["x0"], "y0": grid["y0"], "base": base,
        "terrain": {"step": grid["step"], "z": decimetres(grid["z"] - base)},
        "runs": [facts | {"l": [flat(part) for part in run]} for facts, run in zip(runs, lines, strict=True)],
        "areas": [facts | {"l": [flat(ring) for ring in own], "path": [flat(part) for part in way]}
                  for facts, own, way in zip(about_areas, rings, ways)],
        "lifts": [{"k": lift, "n": text(name), "t": kind, "l": flat(line)} for lift, name, kind, line
                  in zip(lifts.index, lifts["name"], lifts["aerialway"], layout["lifts"], strict=True)]}


# ---------------------------------------------------------------- facts about runs and resorts

def short(value: object) -> object:
    """Shorten a figure for a file.

    Args:
        value: A text, a number or a missing value.

    Returns:
        The text as it is, a number with FIGURE_DIGITS significant digits (int if it is whole), None if missing.
    """
    if pd.isna(value) or isinstance(value, str):
        return text(value)
    number = float(f"{value:.{FIGURE_DIGITS}g}")
    return int(number) if number.is_integer() else number


def run_facts(df: pd.DataFrame, proba: np.ndarray, nearby: pd.Series, inputs: list[dict | None]) -> dict[str, dict]:
    """Say everything about each run but where its line goes.

    Args:
        df: The runs (read_runs).
        proba: The probabilities to show (shown_predictions).
        nearby: Whether a run is in its resort only because that is the nearest (read_scenes).
        inputs: What the page needs to rate each run elsewhere (what_if.run_inputs), None for a run without a prediction.

    Returns:
        osm_key -> the fields of the run in its file, all but l and path. c and p are None for a run that some
        candidate has no prediction for. wi is that of inputs. seen and twin are the columns of read_runs.
    """
    predicted = np.isfinite(proba).all(axis=(0, 2))
    given, chances = [None] * len(df), [None] * len(df)
    classes = np.stack([mm.hard_class(own[predicted]) for own in proba], axis=1)    # from the probabilities before rounding
    for i, own, thousandths in zip(np.flatnonzero(predicted), classes, np.rint(1000 * proba[:, predicted]).swapaxes(0, 1)):
        given[i], chances[i] = own.tolist(), thousandths.astype(int).tolist()
    facts = {}
    warnings = rs.run_warnings(df, nearby, df["kind"])
    for row, own, thousandths, codes, needed in zip(df.to_dict("records"), given, chances, warnings, inputs, strict=True):
        pieces = (text(row["merged_ids"]) or "").split(";")
        facts[row["osm_key"]] = {
            "k": row["osm_key"], "n": text(row["name"]),
            "at": [round(row["lat"], PLACE_DIGITS), round(row["lon"], PLACE_DIGITS)], "kind": row["kind"],
            "y": None if pd.isna(row["y"]) else int(row["y"]), "raw": text(row["difficulty_raw"]), "c": own, "p": thousandths,
            "f": [short(row[column]) for column in rs.FIGURES], "w": codes, "seen": row["seen"],
            "drop": text(row["drop_rule"]), "twin": row["twin"], "also": text(row["label_conflict_values"]),
            "m": pieces if len(pieces) > 1 else None, "wi": needed}
    return facts


def compared(runs: Iterable[dict], evidence: str) -> list[dict]:
    """Pick the runs whose prediction can be compared with their rating.

    Args:
        runs: Runs as in the files.
        evidence: What the comparison must be worth (resort_shapes.KINDS): "dev" for development runs, which the
            finished models learned from, "test" for test runs.

    Returns:
        The runs of that kind that have both a rating and a prediction.
    """
    return [run for run in runs if rs.KINDS[run["kind"]][0] == evidence and run["y"] is not None and run["c"] is not None]


def index_entry(row: dict, content: dict, others: list[str], groups: Iterable[str]) -> dict:
    """Say what the index says about one resort.

    Args:
        row: Its row of resort_table.
        content: Its file.
        others: The labels of the other resorts of its group.
        groups: The groups that have runs to compare with (those of what_if.group_terrain).

    Returns:
        Its entry in the list "resorts" of index.js. comparable: whether runs can be rated as if they lay there. n, nearby,
        dev, test and same are about its run lines only.
    """
    runs, areas = content["runs"], content["areas"]
    own = {evidence: compared(runs, evidence) for evidence in ("dev", "test")}
    return {
        "key": row["key"], "label": row["label"], "name": row["name"], "region": row["region"], "named": row["named"],
        "lat": round(row["lat"], PLACE_DIGITS), "lon": round(row["lon"], PLACE_DIGITS),
        "step": round(content["terrain"]["step"], 2), "n": len(runs),
        "nearby": sum("nearby" in run["w"] for run in runs), "areas": len(areas),
        **{evidence: len(rated) for evidence, rated in own.items()},
        "same": {evidence: [sum(run["c"][m] == run["y"] for run in rated) for m in range(len(ev.CANDIDATES))]
                 for evidence, rated in own.items()},
        "others": others, "group": row["group_id"], "comparable": row["group_id"] in groups,
        "runs": " ".join(shape["k"] for shape in (*runs, *areas))}


def shared_facts(frozen: dict, df: pd.DataFrame, proba: np.ndarray, as_if: dict) -> dict:
    """Collect what all resorts of the page share.

    Args:
        frozen: The content of candidates.json.
        df: All runs (read_runs), also those of resorts that are not built.
        proba: Their stored probabilities (run_predictions), not the ones shown: the bands of trust ask how often a
            prediction is right for a run that the model had not learned from.
        as_if: The content of as_if.js (what_if.shared).

    Returns:
        A part of index.js: candidates_md5, frozen_at, classes, models (movable: whether the page can rate runs with it),
        kinds, warnings, drops, figures, group_figures, ranges and trust. The last two have an entry per way of mapping
        (MAPPED_AS), worked out from the development runs that are mapped in this way; for areas from those that share no
        ground with a run line, because nearly all areas shown are of that kind and the models do worse on them.
    """
    dev, rated = (df["kind"] == "dev").to_numpy(), np.isfinite(proba).all(axis=(0, 2))
    groups = {"line": dev & (df["is_area"] == 0).to_numpy(),
              "area": dev & (df["is_area"] == 1).to_numpy() & (df["area_on_line"] == 0).to_numpy()}
    return {
        "candidates_md5": frozen["candidates_md5"], "frozen_at": frozen["frozen_at"], "classes": list(mc.CLASS_NAMES),
        "models": [{"name": f"candidate_{own['slot']}", "title": f"Candidate {own['slot']} ({own['family']})",
                    "recommended": own["slot"] == frozen["recommended"], "movable": exported is not None}
                   for own, exported in zip(sorted(frozen["candidates"], key=lambda own: own["slot"]), as_if["models"],
                                            strict=True)],      # in the order of c and p
        "kinds": {code: dict(zip(("evidence", "badge", "text"), words)) for code, words in rs.KINDS.items()},
        "warnings": rs.WARNINGS,
        "drops": {rule: words for rule, (action, words) in clean_dataset.RULES.items() if action == "drop"},
        **{name: [{"column": column, "label": label, "unit": unit, "digits": digits}
                  for column, (label, unit, digits) in figures.items()]
           for name, figures in (("figures", rs.FIGURES), ("group_figures", rs.GROUP_FIGURES))},
        "ranges": {mapped: usual_ranges(df[own]) for mapped, own in groups.items()},
        "trust": {mapped: [trust_bands(df.loc[own & rated, "y"].to_numpy(), one[own & rated]) for one in proba]
                  for mapped, own in groups.items()}}


# ---------------------------------------------------------------- checks of the finished files

def over_ground(parts: list[list], terrain: dict) -> dict[str, int]:
    """Count the vertices of a run that have ground under them.

    Args:
        parts: The parts of its line as in the file: x, y, z, x, y, z, ... in decimetres from the corner of the grid.
        terrain: The grid of the file: step in metres, and z, its rows of heights, None where none is known.

    Returns:
        A dict: vertices, how many the run has, and on_ground, for how many of them the nearest node of the grid has
        a height.
    """
    grid = np.array(terrain["z"], dtype=float)                              # None becomes NaN, here and below
    places = np.array([value for part in parts for value in part], dtype=float).reshape(-1, 3)
    column, row = np.rint(places[np.isfinite(places[:, :2]).all(axis=1), :2].T / (10 * terrain["step"])).astype(int)
    return {"vertices": len(places), "on_ground": int(np.isfinite(grid[row, column]).sum())}


def file_shapes(folder: Path) -> list[dict]:
    """Read back what the files hold.

    Args:
        folder: The folder of the data files.

    Returns:
        One dict per run, run area and lift: file, what ("runs", "areas" or "lifts"), its fields as they are in the
        file, without l and path, and drawn: whether it has a line without a missing coordinate, for a run area with that
        of its path if it has one. A run line also has vertices and on_ground (over_ground).
    """
    rows = []
    for path in resort_files(folder):
        content = read_js(path)
        for what in ("runs", "areas", "lifts"):
            for shape in content[what]:
                parts = [shape.pop("l")] if what == "lifts" else shape.pop("l")
                every = [*parts, *shape.pop("path", [])]
                rows.append({"file": path.name, "what": what, **shape,
                             "drawn": bool(parts) and all(part and None not in part for part in every)})
                if what == "runs":
                    rows[-1] |= over_ground(parts, content["terrain"])
    return rows


def write_ratings(folder: Path, shapes: list[dict]) -> None:
    """Write the class of every run that the page rates, so that another page can show the same one.

    Args:
        folder: Where to write RATINGS_NAME.
        shapes: What file_shapes read back from the files of the page. Lifts, and runs without a prediction
            (held-back and dropped ones), get no row, so the table tells no more than the page does.
    """
    rows = {shape["k"]: [mc.CLASS_NAMES[c] for c in shape["c"]] for shape in shapes if shape.get("c") is not None}
    table = pd.DataFrame.from_dict(rows, orient="index", columns=list(ev.CANDIDATES))
    table.rename_axis("osm_key").sort_index().to_csv(folder / RATINGS_NAME)


def share_counts(runs: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    """Count the runs by official and predicted class.

    Args:
        runs: Runs as in the files.

    Returns:
        candidate -> "dev" or "test" -> 4 by 4 counts, official class by predicted class.
    """
    size, counts = len(mc.CLASS_NAMES), {name: {} for name in ev.CANDIDATES}
    for evidence in ("dev", "test"):
        own = compared(runs, evidence)
        for m, name in enumerate(ev.CANDIDATES):
            counts[name][evidence] = np.zeros((size, size), dtype=int)
            np.add.at(counts[name][evidence], ([run["y"] for run in own], [run["c"][m] for run in own]), 1)
    return counts


def stored_counts(dev: pd.DataFrame, tested: pd.DataFrame | None, keys: set[str],
                  stand_ins: set[str]) -> dict[str, dict[str, np.ndarray]]:
    """Take the counts that the files must agree with from the development runs and the results of the final test.

    They are counted here from the predictions, because the counts in metrics.json are about lines and areas together.

    Args:
        dev: The table of development_table.
        tested: The table of test_predictions.csv, or None if no test runs are shown.
        keys: osm_key of the runs to count.
        stand_ins: osm_key of the development runs that a quick run tests on.

    Returns:
        The same as share_counts, without "test" when tested is None.
    """
    sources, counts = {"dev": dev[~dev["osm_key"].isin(stand_ins)]} | ({} if tested is None else {"test": tested}), {}
    for name in ev.CANDIDATES:
        own = {evidence: table[(table["model"] == name) & table["osm_key"].isin(keys)] for evidence, table in sources.items()}
        counts[name] = {evidence: mm.confusion(rows["y"].to_numpy(int), rows[ev.PROBA].to_numpy())
                        for evidence, rows in own.items()}
    return counts


def share_problems(counts: dict, stored: dict, mapped: str) -> list[str]:
    """Compare how often the models match the official rating in the files with what is stored elsewhere.

    Args:
        counts: What the files hold: candidate -> "dev" / "test" -> 4 by 4 counts, official class by predicted class.
        stored: The same from the stored results. Only what is in here is compared.
        mapped: How the runs are mapped ("line" or "area"), for the messages.

    Returns:
        One message for each candidate and kind of evidence whose shares (model_metrics.match_shares) differ.
    """
    sources, problems = {"dev": "the finished model", "test": ev.PREDICTIONS_NAME}, []
    for name, by_evidence in stored.items():
        for evidence, right in by_evidence.items():
            ours, theirs = (list(mm.match_shares(np.asarray(table)).values()) for table in (counts[name][evidence], right))
            if not np.allclose(ours, theirs, equal_nan=True):
                problems.append(f"the {evidence} shares of {name} for runs mapped as {mapped}s are not those of "
                                f"{sources[evidence]}")
    return problems


def lost_runs(data: Path, df: pd.DataFrame) -> list[str]:
    """Compare the numbers of run lines and run areas that were read with those that build_dataset.py wrote.

    All other checks compare the files with the runs that were read, so none of them notices a run that got lost before.

    Args:
        data: The data directory.
        df: The runs (read_runs).

    Returns:
        A failure message for each number that differs or that the record of the dataset does not have.
    """
    counted, fails = (read_json(mc.model_dir(data) / DATASET_RECORD) or {}).get("rows_by_mapped_as", {}), []
    for is_area, mapped in enumerate(MAPPED_AS):
        n, right = int((df["is_area"] == is_area).sum()), counted.get(mapped)
        if n != right:
            says = "does not say how many there are" if right is None else f"counts {right:,}"
            fails.append(f"{n:,} run {mapped}{' was' if n == 1 else 's were'} read from {tm.DATA_NAME}, "
                         f"but {DATASET_RECORD} {says}")
    return fails


def self_checks(shapes: list[dict], entries: list[dict], df: pd.DataFrame, flat: Iterable[str], opened: bool, full: bool,
                sizes: dict[str, int]) -> list[str]:
    """Check the finished files before they replace the old ones.

    Args:
        shapes: What file_shapes read back.
        entries: The resorts of the index.
        df: All runs (read_runs) but the lines without heights. Which ratings must not be in a file is worked out again
            from split, status and near_tests, not from kind and twin.
        flat: osm_key of the run areas that the resorts of the index show (shown_areas).
        opened: Whether the final test is finished.
        full: Whether the files are those of all resorts.
        sizes: The size of each file in bytes.

    Returns:
        Failure messages (empty if all is well).
    """
    table, fails = pd.DataFrame(shapes), []
    runs, ways, lines = table[table["what"] == "runs"], table[table["what"] != "lifts"], df[df["is_area"] == 0]

    def expect(wrong: pd.Series, keys: pd.Series, words: str) -> None:
        """Note a failure if wrong is true for one of the keys."""
        if wrong.any():
            fails.append(f"{words}: {example(keys[wrong])}")

    closed = (df["split"].isin(list(mc.TEST_SETS)) | (df["status"] == "dropped") & df["near_tests"]) & (not opened)
    secret = ways["k"].isin(df.loc[closed, "osm_key"]) | (ways["kind"] == "held_back")
    tells = ways[list(SECRET_FIELDS)].notna().any(axis=1) | ways["w"].map(lambda codes: "mixed_rating" in codes).astype(bool)
    expect(secret & tells, ways["k"], "a run held back for the final test shows a rating or a prediction")
    expect(ways["kind"].isin(["test_out", "test_in"]) & (not opened), ways["k"],
           "the final test is not finished, but a test run is shown")
    mapped = ways["k"].map(df.set_index("osm_key")["is_area"])
    expect(mapped.isna(), ways["k"], "a run that is not in the dataset")
    expect(mapped.notna() & (mapped != (ways["what"] == "areas")), ways["k"],
           "a line among the run areas, or an area among the lines")
    times = df["osm_key"].map(ways["k"].value_counts()).fillna(0)
    expect(times > 1, df["osm_key"], "in more than one file")
    if full:
        expect(times[lines.index] == 0, lines["osm_key"], "in no file")
    flat = pd.Series(list(flat), dtype=object)  # all other areas are in none: a line stands for them, or no run is near
    expect(~flat.isin(ways["k"]), flat, "a run area is in no file")
    expect(~table["drawn"], table["k"], "no line, or a coordinate is missing")
    ground = runs.groupby("file")[["vertices", "on_ground"]].sum()
    bare = set(ground.index[ground["on_ground"] < MIN_GROUND * ground["vertices"]])
    if labels := [entry["label"] for entry in entries if f"{entry['key']}.js" in bare]:
        fails.append(f"no ground height is known under more than {1 - MIN_GROUND:.0%} of the run vertices of "
                     f"{example(labels)}. PROJ finds no heights and says nothing when it can't get its "
                     "datum grids: set PROJ_NETWORK=ON and see that cdn.proj.org can be reached")
    for name in ("key", "label"):
        values = pd.Series([entry[name] for entry in entries])
        if values.duplicated().any():
            fails.append(f"two resorts have the same {name}: {values[values.duplicated()].iloc[0]}")
    fails += [f"{name} has {size / 1e6:.1f} MB, more than the {MAX_FILE_MB} MB a file may have"
              for name, size in sizes.items() if size > MAX_FILE_MB * 1e6]
    return fails


def stop_on_failures(failures: list[str]) -> None:
    """Print failed checks and stop, if there are any.

    Args:
        failures: Failure messages, or an empty list.

    Raises:
        SystemExit: There are failures.
    """
    for failure in failures:
        print("SELF-CHECK FAILED:", failure)
    if failures:
        sys.exit(f"Self-checks failed; no files written. {failures[0]}")


# ---------------------------------------------------------------- the script

def read_scenes(out: Path, df: pd.DataFrame, texts: list[str] | None) -> dict:
    """Find out what to draw in each resort.

    Args:
        out: The folder of the pipeline's outputs.
        df: The runs (read_runs).
        texts: The texts of --resorts, or None for all resorts.

    Returns:
        A dict: resorts, the rows of resort_table to build; others, the labels of the other resorts of the group, by
        entry; runs and lifts, lists of osm_key by entry; shapes, the line of each run and lift by osm_key; lift_facts
        (read_lifts); areas, the run areas that no run line stands for, with their entry (missing when no run is near);
        nearby, for each run of df whether it has no resort name and is in its resort only because that is the nearest;
        unmeasured, the osm_keys of the run lines without any height, which are in no resort; left_out, how many lines
        have none (with_heights).

    Raises:
        SystemExit: A run has no line or no outline, or texts match no resort.
    """
    every, df, flat = df, df[df["is_area"] == 0], df[df["is_area"] == 1]
    log.info("reading lines, areas, lifts and names")
    lines = pyogrio.read_dataframe(out / ELEVATION_NAME, layer="way_profiles", columns=["osm_key", "kind"],
                                   where="kind IN ('run', 'lift')")
    lift_facts = read_lifts(out / INPUT_NAME)
    runs = lines[(lines["kind"] == "run") & lines["osm_key"].isin(df["osm_key"])]
    lifts = lines[(lines["kind"] == "lift") & lines["osm_key"].isin(lift_facts.index)]
    lost = df.loc[~df["osm_key"].isin(runs["osm_key"]), "osm_key"]
    stop_on_failures([f"{ELEVATION_NAME} has no line for {example(lost)}"] if len(lost) else [])
    lines, left_out = with_heights(pd.concat([runs, lifts]))
    runs, lifts = lines[lines["kind"] == "run"], lines[lines["kind"] == "lift"]
    drawn = df["osm_key"].isin(runs["osm_key"])
    unmeasured, df = set(df.loc[~drawn, "osm_key"]), df[drawn]

    points = points_of(runs, "osm_key")
    joined = rs.assign_entries(df, points)
    entry_of = pd.Series(joined["entry"].to_numpy(), index=df["osm_key"])
    resorts = resort_table(df, joined["entry"], read_places(out / INPUT_NAME), read_states(out / STATES_NAME))
    others = {entry: sorted(resorts.loc[(resorts["group_id"] == group) & (resorts.index != entry), "label"])
              for entry, group in resorts["group_id"].items()}
    if texts:
        resorts = resorts[choose_resorts(resorts["label"], texts)]
    areas = read_areas(out / INPUT_NAME, out / ELEVATION_NAME)
    lost = flat.loc[~flat["osm_key"].isin(areas["osm_key"]), "osm_key"]
    stop_on_failures([f"{INPUT_NAME} has no outline for {example(lost)}"] if len(lost) else [])
    areas = areas[areas["osm_key"].isin(flat["osm_key"])]
    areas = areas[areas["osm_key"].map(rs.areas_without_line(areas, runs)).astype(bool)]
    near = rs.nearest_entries(points_of(areas, "osm_key"), points, entry_of)
    areas = areas.assign(entry=areas["osm_key"].map(near))
    named = areas["entry"].str.partition("|")[2].fillna("") != ""       # in a resort with a name an area without one is a guest
    guests = set(areas.loc[named, "osm_key"]) & set(flat.loc[flat["resort"].isna(), "osm_key"])
    nearby = joined["nearby"].reindex(every.index, fill_value=False) | every["osm_key"].isin(guests)
    points["entry"] = points["osm_key"].map(entry_of)
    in_order = df.assign(entry=joined["entry"]).sort_values(["name", "osm_key"], key=lambda column: column.str.lower())
    return {
        "resorts": resorts, "others": others, "runs": in_order.groupby("entry")["osm_key"].agg(list).to_dict(),
        "lifts": rs.nearby_lifts(points[points["entry"].isin(resorts.index)], points_of(lifts, "osm_key")),
        "shapes": dict(zip(lines["osm_key"], lines.geometry)), "lift_facts": lift_facts,
        "areas": areas, "nearby": nearby, "unmeasured": unmeasured, "left_out": left_out}


def lay_out_entry(scenes: dict, entry: str, heights: Callable) -> dict:
    """Bring the lines of one resort into metres and measure the ground under them.

    Args:
        scenes: What read_scenes returned.
        entry: The entry of the resort.
        heights: Ground.heights or no_heights.

    Returns:
        What lay_out returns for the runs and lifts of the resort.
    """
    return lay_out(*([scenes["shapes"][key] for key in scenes[what][entry]] for what in ("runs", "lifts")), heights)


def write_resorts(folder: Path, scenes: dict, about: dict[str, dict], heights: Callable, groups: Iterable[str]) -> list[dict]:
    """Write the file of every resort.

    Args:
        folder: Where to write.
        scenes: What read_scenes returned.
        about: What run_facts says about each run.
        heights: Ground.heights.
        groups: The groups that have runs to compare with, for index_entry.

    Returns:
        The entries of the index, sorted by label.
    """
    entries, resorts, areas = [], scenes["resorts"], scenes["areas"]
    log.info("building %d resorts", len(resorts))
    for done, (entry, row) in enumerate(resorts.iterrows(), start=1):
        own = areas[areas["entry"] == entry]
        content = resort_file(row["key"], lay_out_entry(scenes, entry, heights), [about[key] for key in scenes["runs"][entry]],
                              scenes["lift_facts"].loc[scenes["lifts"][entry]], own, [about[key] for key in own["osm_key"]],
                              heights)
        write_js(folder / f"{row['key']}.js", f"(window.RESORTS=window.RESORTS||{{}})[{json.dumps(row['key'])}]=", content)
        entries.append(index_entry(row.to_dict(), content, scenes["others"][entry], groups))
        if done % LOG_EVERY == 0:
            log.info("%d of %d resorts", done, len(resorts))
    return sorted(entries, key=lambda own: own["label"].lower())


def shown_areas(scenes: dict) -> list[str]:
    """osm_key of the run areas that are at one of the resorts to build. scenes is what read_scenes returned."""
    areas = scenes["areas"]
    return list(areas.loc[areas["entry"].isin(scenes["resorts"].index), "osm_key"])


def print_report(scenes: dict, kinds: pd.Series, target: Path, part: bool) -> None:
    """Print what a build would write.

    Args:
        scenes: What read_scenes returned.
        kinds: The kind of each run, by osm_key.
        target: The folder the files would go to.
        part: Whether --resorts chose the resorts. Then each of them is named.
    """
    resorts = scenes["resorts"]
    runs = [key for entry in resorts.index for key in scenes["runs"][entry]]
    shown = shown_areas(scenes)
    print(f"{len(resorts):,} resorts, {len(runs):,} run lines, {len(shown):,} "
          f"{'run mapped only as an area' if len(shown) == 1 else 'runs mapped only as areas'}")
    by_kind = pd.DataFrame({"lines": kinds[runs].value_counts(), "areas": kinds[shown].value_counts()}).fillna(0).astype(int)
    print(f"  {'':<14}{'lines':>8}{'areas':>8}")
    for kind, own in by_kind.reindex([kind for kind in rs.KINDS if kind in by_kind.index]).iterrows():
        print(f"  {kind:<14}{own['lines']:>8,}{own['areas']:>8,}")
    steps = {row["label"]: lay_out_entry(scenes, entry, no_heights)["grid"]["step"] for entry, row in resorts.iterrows()}
    coarse = {label: step for label, step in steps.items() if step > rs.FINE_STEP_M}
    print(f"Ground coarser than {rs.FINE_STEP_M} m: {len(coarse):,} resorts")
    for label, step in coarse.items():
        print(f"  {label}: {round(step, 1):g} m")
    print(f"Files in {target}: {INDEX_NAME}, {AS_IF_NAME}, {MANIFEST_NAME} and {len(resorts):,} files "
          f"such as {resorts['key'].iloc[0]}.js")
    for label, key in zip(resorts["label"], resorts["key"]) if part else ():
        print(f"  {key}.js: {label}")
    print(f"Page: {page_path(target)}")


def main(argv: list[str] | None = None) -> None:
    """Build the data files and the page from the command line (options in the module docstring).

    Args:
        argv: The command-line arguments; None takes those of the process.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="build again even if the files are up to date")
    ap.add_argument("--report", action="store_true", help="print what a build would write; write nothing")
    ap.add_argument("--quick", action="store_true", help="use the results of train_models.py --quick, which mean nothing")
    ap.add_argument("--resorts", nargs="+", metavar="TEXT", help="only resorts whose label contains one of these texts")
    args = ap.parse_args(argv)
    setup_logging()

    started, data, quick, part = now_iso(), args.data_dir.resolve(), args.quick, bool(args.resorts)
    folder, data_path, out, dem = mc.model_dir(data, quick), mc.model_dir(data) / tm.DATA_NAME, data / "out", data / "dem"
    files = input_files(data, quick)

    # The test lock comes before everything else.
    frozen = read_json(folder / "candidates.json")
    if problem := ev.freeze_problem(frozen, data_path, stored=True) or ev.training_problem(folder, frozen, stored=True):
        sys.exit(ev.refusal(problem, frozen, f"train_models.py{' --quick' if quick else ''}"))
    opened = tests_open(folder, frozen, data_path, quick)
    check_map(data)
    check_cleaning(data)

    target = folder / (FOLDER_NAME + ("_part" if part else ""))
    facts = {"inputs": {name: file_signature(path) for name, path in files.items()}, "data_rules_hash": data_rules_hash(quick),
             "opened": opened, "resorts": args.resorts}
    metrics = read_json(folder / "metrics.json")
    freeze = md.freeze_line(frozen, metrics, quick)
    if not (args.force or args.report) and is_current(target, facts):
        manifest, page_hash = read_json(target / MANIFEST_NAME), page_rules_hash()
        if page_path(target).exists() and manifest["page_rules_hash"] == page_hash:
            log.info("%s and its page are up to date (use --force to build them again)", target)
            return
        write_page(target, freeze, quick)
        write_json(target / MANIFEST_NAME, manifest | {"page_rules_hash": page_hash})
        return

    df = read_runs(data_path, quick, opened)
    stop_on_failures(lost_runs(data, df))
    if metrics is not None and metrics["candidates_md5"] != frozen["candidates_md5"]:
        metrics = None          # the results of earlier candidates, and the predictions beside them are theirs
    oof = mc.read_table(folder / "oof_predictions.csv")
    results = [folder / name for name in (ALL_RUNS_NAME, ev.PREDICTIONS_NAME)]
    has_all = metrics is not None and all(path.exists() for path in results)
    all_runs, tested = (mc.read_table(path) if has_all else None for path in results)
    proba, failures = run_predictions(df, oof, all_runs)
    models = load_candidates(folder)
    stop_on_failures(failures or finished_problems(df, proba, models))
    scenes = read_scenes(out, df, args.resorts)
    if args.report:
        print_report(scenes, df.set_index("osm_key")["kind"], target, part)
        return

    as_if, shown = wi.shared(models, df), shown_predictions(df, proba, models)
    about = run_facts(df, shown, scenes["nearby"], wi.run_inputs(df, models, np.isfinite(shown).all(axis=(0, 2))))
    ground, tmp = Ground(dem), tmp_path(target)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        entries = write_resorts(tmp, scenes, about, ground.heights, as_if["groups"])
        write_js(tmp / AS_IF_NAME, "window.AS_IF=", as_if)
        snapshot = (read_json((out / INPUT_NAME).with_suffix(".json")) or {}).get("input_snapshot")
        write_js(tmp / INDEX_NAME, "window.RESORT_INDEX=", {
            "built": now_iso(), "snapshot": snapshot, "quick": quick, "opened": opened, "part": part,
            "credits": read_credits(dem / MANIFEST_NAME, ground.sources), **shared_facts(frozen, df, proba, as_if),
            "resorts": entries})
        shapes, sizes = file_shapes(tmp), {path.name: path.stat().st_size for path in sorted(tmp.glob("*.js"))}
        runs, areas = ([shape for shape in shapes if shape["what"] == what] for what in ("runs", "areas"))
        counts = {"line": share_counts(runs), "area": share_counts(areas)}
        measured = df[~df["osm_key"].isin(scenes["unmeasured"])]
        failures = self_checks(shapes, entries, measured, shown_areas(scenes), opened, not part, sizes)
        if not part:
            stand_ins = set(df.loc[df["kind"] == "pretend_test", "osm_key"])
            # Not all areas are shown, so those in the files say which to count.
            keys = {"line": set(df.loc[df["is_area"] == 0, "osm_key"]), "area": {area["k"] for area in areas}}
            for mapped, own in keys.items():
                stored = stored_counts(development_table(df, shown), tested if opened or quick else None, own, stand_ins)
                failures += share_problems(counts[mapped], stored, mapped)
        stop_on_failures(failures)
        write_ratings(tmp, shapes)
        shutil.rmtree(target, ignore_errors=True)
        tmp.rename(target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)      # nothing is left of a build that failed
    write_page(target, freeze, quick)
    write_json(target / MANIFEST_NAME, tm.plain({
        **facts, "page_rules_hash": page_rules_hash(), "quick": quick, "candidates_md5": frozen["candidates_md5"],
        "frozen_at": frozen["frozen_at"], "openings": len(frozen["openings"]), "entries": len(entries), "runs": len(runs),
        "runs_by_kind": dict(Counter(run["kind"] for run in runs)), "runs_nearby": sum(entry["nearby"] for entry in entries),
        "areas_shown": len(areas), "areas_by_kind": dict(Counter(area["kind"] for area in areas)),
        "areas_far": None if part else scenes["areas"]["entry"].isna().sum(),       # both are figures of the whole map
        "lines_without_heights": None if part else scenes["left_out"],
        "coarse_ground": {entry["label"]: entry["step"] for entry in entries if entry["step"] > rs.FINE_STEP_M},
        **{name: {candidate: {evidence: mm.match_shares(own) for evidence, own in by_evidence.items()}
                  for candidate, by_evidence in counts[mapped].items()}
           for name, mapped in (("match", "line"), ("match_areas", "area"))},
        "bytes": sum(sizes.values()), "started": started, "finished": now_iso()}))
    log.info("done: %s (%s, %d resorts, %d run lines, %d run areas)", target, human_size(sum(sizes.values())), len(entries),
             len(runs), len(areas))


if __name__ == "__main__":
    main()
