#!/usr/bin/env python3
"""Clean the modeling dataset: decide what each run is used for, flag doubtful runs, set test runs aside.

Reads <data-dir>/model/difficulty_dataset.csv (from build_dataset.py) and the run lines and run
areas of <data-dir>/out/ski_nature_merged.gpkg, which are needed to find runs mapped twice and runs
on the same ground. Neither is changed. Also reads <data-dir>/model/candidates.json, if there is
one, but only to see whether the final test is done. Writes, under <data-dir>/model/:

    difficulty_model_data.csv          every run and column of the dataset, plus:
                                       status      model (has a rating and passes the rules),
                                                   score_only (no rating, or freeride) or dropped
                                       drop_rule   the rule that dropped it, such as R07
                                       y, y6       the rating as target class (0-3) and as one of
                                                   six levels (0-5), on every run rated on the scale
                                       FLAGS       0/1 columns; a flagged run is kept
                                       block G     the run beside the others of its group that are
                                                   not dropped (empty for dropped runs)
                                       trail_id    runs of one group and name share it, and so do
                                                   all runs that same_ground joins with them
                                       area_on_line   1 for a run area on the same ground as a run line
                                       split       dev, test (out-of-resort) or test_in
                                                   (in-resort) for runs with status model
                                       cv_fold_r1..r3   fold 0-4 of dev runs, for three repeats
                                       Read it with model_config.read_table.
    difficulty_cleaning.json           runs per rule, status, flag and split, runs on the same
                                       ground, and the seeds used
    difficulty_cleaning_review.csv     one row per run and rule that dropped it, repaired a value,
    difficulty_cleaning_review.html    took it out of modeling or found it lying along a longer run
                                       of another name, with openstreetmap.org links. Until the final
                                       test is done they don't show the ratings of the test runs
                                       (hide_ratings); run the script again after it.
    difficulty_same_ground_review.csv  one row per pair of runs on the same ground (same_ground), with
    difficulty_same_ground_review.html openstreetmap.org links to both. These pairs decide which runs are
                                       kept together. Shows no rating, before or after the final test.

RULES lists the rules in the order they are applied; a run is dropped by the first drop rule that
matches. No rule looks at a rating together with the terrain, so a rating that seems wrong for its
run is never a reason to remove or change it.

Two test sets are held out. "test" is whole groups (resorts with their neighbours), for how good
the models are at a resort they never saw. "test_in" is whole trails at the other resorts, for how
good they are on new trails of resorts they know. The rest is for development, divided into folds
of whole groups three times over.

A run area and the run lines on its ground show the same slope, so they are always on the same side.
The lines are divided first, as if there were no areas, and the areas follow them. So no line is held
back because of an area. A line that shares ground with a development line leaves the in-resort test
set, and that is all that changes for lines.

Typical usage example:

    python difficulty_model/clean_dataset.py --data-dir "/path/to/osm_data/data"

--report prints the summary and writes nothing. --force runs again even if the output is up to date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import build_dataset  # noqa: E402
import merge_features  # noqa: E402
import model_config as mc  # noqa: E402
import run_groups  # noqa: E402
from common import (  # noqa: E402
    DEFAULT_DATA_DIR,
    finish,
    human_size,
    log,
    now_iso,
    polygonal,
    read_json,
    setup_logging,
    tmp_path,
    write_json,
)
from download_dem import read_ski_ways, text  # noqa: E402
from elevation import file_signature, utm_epsg  # noqa: E402
from load_database import INPUT_NAME  # noqa: E402
from merge_features import compare_names, name_key, osm_link, write_csv  # noqa: E402

RULES = {  # rule -> (what it does to a run, which runs it applies to), in the order applied
    "R01": ("repair", "rating written with capitals or spaces, or as a list (the hardest is taken)"),
    "R02": ("score_only", "no rating"),
    "R03": ("score_only", "rated freeride, which is not a step on the scale"),
    "R04": ("drop", "unknown rating"),
    "R05": ("drop", "not in use: tagged abandoned, disused, proposed, razed or removed"),
    "R06": ("flag", f"shorter than {mc.VERY_SHORT_M} m"),
    "R07": ("drop", f"heights missing for all or part of it, fewer than {mc.MIN_SLOPE_SAMPLES} slope samples, or a run area with "
                    "no way down it"),
    "R08": ("flag", f"less than {mc.FLAT_VERTICAL_M} m of vertical"),
    "R09": ("drop", "heights from two height datums"),
    "R10": ("drop", f"steeper than {mc.MAX_MEDIAN_SLOPE_DEG} degrees over half its length (a run area: over half its ground)"),
    "R11": ("drop", "a run line that lies along a longer one of its group and has no name or the same one (with another name: kept "
                    "and flagged)"),
    "R12": ("flag", "drawn uphill"),
    "R13": ("flag", "a grade over 100%"),
    "R14": ("flag", "some heights from 10 m or 30 m data"),
    "R15": ("flag", "heights from more than one source"),
    "R16": ("flag", "merged from pieces with different ratings (the hardest is kept)"),
    "R17": ("flag", f"{mc.VERY_SHORT_M}-{mc.SHORT_M} m long, or over {mc.VERY_LONG_M:,} m"),
    "R18": ("flag", "also a road or path"),
    "R19": ("flag", "closed or nearly closed loop (no sinuosity); never a run area without a path"),
    "R20": ("repair", "no main direction because the ground is flat: aspect set to neutral values"),
}
FLAGS = {  # flag column (0 or 1) -> the rule that sets it
    "very_short": "R06", "flat": "R08", "overlaps_longer_run": "R11", "drawn_uphill": "R12", "steep_flag": "R13",
    "dem_coarse": "R14", "mixed_sources": "R15", "label_conflict": "R16", "short": "R17", "very_long": "R17",
    "is_road": "R18", "closed_loop": "R19", "aspect_missing": "R20"}
STATUSES = ("model", "score_only", "dropped")   # what a run is used for: fitting and testing, only a prediction, nothing
SPLITS = ("dev", "test", "test_in")             # parts of the runs with status model
LAYER_OF = {"line": "lines", "area": "multipolygons"}   # where the merged GeoPackage has the shape of a run, by mapped_as
LARGEST_GROUPS = 5                              # groups listed per split in the manifest
CANDIDATES_NAME = "candidates.json"             # file of train_models.py that also records every look at the test sets
TELLS_RATING = ("R01", "R04", "R16")            # rules whose "before" and "after" in the review say what the rating is (so does
                                                # R03, but only that it is freeride, which is not on the scale)
HELD_BACK = "held back until the final test"    # rating_note of a review row without its rating
RULES_REVIEW = "difficulty_cleaning_review"     # review files, without .csv and .html
GROUND_REVIEW = "difficulty_same_ground_review"
RATINGS_TAG = '<meta name="test-ratings" content="{}">'     # in the page of RULES_REVIEW: "shown" or "held back" (of test runs)


def rules() -> dict:
    """The settings, this script, and the modules that work out block G and compare names (any edit runs the cleaning again)."""
    return {"config_hash": mc.config_hash(),
            "code_md5": build_dataset.code_md5(__file__, mc.__file__, run_groups.__file__, merge_features.__file__)}


def rules_hash() -> str:
    """The md5 of rules()."""
    return hashlib.md5(json.dumps(rules(), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- rules

def osm_page(key: str) -> str:
    """The openstreetmap.org page of a way or relation, given its key ("w12", "r34")."""
    return osm_link({"w": "way", "r": "relation"}[key[0]], key[1:])


def has_flag(df: pd.DataFrame, *names: str) -> pd.Series:
    """Look up the flags that elevation.py gave each run.

    Args:
        df: The runs. Their elevation_flags holds the flags as one text, with ; between, or nothing.
        *names: The flags to look for, such as "path_straight".

    Returns:
        True for each run that has at least one of them, with the index of df.
    """
    return pd.Series([not set(names).isdisjoint((text(flags) or "").split(";")) for flags in df["elevation_flags"]],
                     index=df.index, dtype=bool)


def group_zones(df: pd.DataFrame, geoms: gpd.GeoSeries) -> dict[str, int]:
    """Choose the UTM zone in which the runs of each group are measured.

    Args:
        df: The runs: osm_key and group_id.
        geoms: Their shapes in EPSG:4326, by osm_key.

    Returns:
        The EPSG code of the zone in which the middle of the group lies, by group_id.
    """
    borders = geoms.loc[df["osm_key"]].bounds.groupby(df["group_id"].to_numpy())
    low, high = borders[["minx", "miny"]].min(), borders[["maxx", "maxy"]].max()
    return {group: utm_epsg(*middle) for group, middle in zip(low.index, (low.to_numpy() + high.to_numpy()) / 2)}


def find_overlaps(df: pd.DataFrame, geoms: gpd.GeoSeries) -> tuple[pd.Series, pd.Series]:
    """Find the run lines that lie along a longer one of their group, and which of them are that run mapped twice (rule R11).

    A run lies along another when at least DUPLICATE_OVERLAP_SHARE of it is within
    DUPLICATE_GAP_M of it, or within DUPLICATE_GAP_SHARE of its own length if that is less, so
    that a very short run is not lost for touching a long one. It is the same run mapped twice
    if it has no name or the name of the longer one (merge_features.compare_names, which allows
    small misspellings).

    The runs are looked at from the longest to the shortest, and each is compared only with
    longer runs that are not themselves duplicates. Of two equally long runs the first in the
    table counts as the longer.

    Args:
        df: The run lines to compare: osm_key, group_id, name and length_m.
        geoms: The shapes of these and maybe other runs in EPSG:4326, by osm_key.

    Returns:
        A (longer, duplicate) tuple of two columns with the index of df. longer is the osm_key
        of the run that this one lies along, NaN if there is none; of several, the longest one
        that it duplicates, or else the longest. duplicate is True if it is that run mapped
        twice.
    """
    longer = pd.Series(np.nan, index=df.index, dtype="str")
    duplicate = pd.Series(False, index=df.index)
    for _, runs in df.groupby("group_id"):
        runs = runs.sort_values("length_m", ascending=False, kind="stable")
        lines = geoms.loc[runs["osm_key"]]
        west, south, east, north = lines.total_bounds
        lines = lines.to_crs(utm_epsg((west + east) / 2, (south + north) / 2)).to_numpy()
        length = shapely.length(lines)
        reach = np.minimum(mc.DUPLICATE_GAP_M, mc.DUPLICATE_GAP_SHARE * length)
        run, other = shapely.STRtree(lines).query(lines, predicate="dwithin", distance=reach)
        run, other = run[other < run], other[other < run]           # the longer run comes first
        beside = shapely.length(shapely.intersection(lines[run], shapely.buffer(lines[other], reach[run])))
        along = beside >= mc.DUPLICATE_OVERLAP_SHARE * length[run]
        names = [name_key(name) for name in runs["name"]]           # None for a run without a name
        dropped = set()
        for i, others in pd.Series(other[along]).groupby(run[along]):       # i goes from the longest run to the shortest
            kept = sorted(set(others) - dropped)
            same = [j for j in kept if names[i] is None or (names[j] and compare_names(names[i], names[j])[0])]
            if same:
                dropped.add(i)
            if kept:
                longer[runs.index[i]] = runs["osm_key"].iloc[(same or kept)[0]]
                duplicate[runs.index[i]] = bool(same)
    return longer, duplicate


def apply_rules(df: pd.DataFrame, geoms: gpd.GeoSeries) -> tuple[pd.DataFrame, list[dict]]:
    """Give every run its status, target and flags, and repair what can be repaired.

    The rules are those of RULES, in that order. Drop rules also apply to runs without a usable
    rating. Flags describe the run, so dropped runs have them too, except overlaps_longer_run,
    which marks the runs that rule R11 keeps.

    Args:
        df: The dataset of build_dataset.py, with a unique index.
        geoms: The run lines in EPSG:4326, by osm_key. Those of the run areas may be there too; they are not used.

    Returns:
        A (runs, review) tuple. runs is df with the added columns status, drop_rule, y, y6 and
        FLAGS, and with neutral aspect values where there were none. review has one dict per
        run and rule for the rules that drop, repair or re-route a run or keep one of several
        ratings, and for the runs that R11 keeps: rule, action, before and after (what the rule
        looked at and what became of it), osm_key, osm_link, member_links (the OSM objects a
        merged run was made from), map_link, name, resort and difficulty_raw.
    """
    raw = df["difficulty_raw"]
    label, reading = (pd.Series(values, index=df.index, dtype="str")
                      for values in zip(*map(mc.normalize_label, raw)))
    # copy() puts the columns read from the CSV in one block of memory; adding to them is slow otherwise.
    out = df.copy().assign(status="model", drop_rule=pd.Series(np.nan, index=df.index, dtype="str"))
    review = []

    def note(rule: str, where: pd.Series, before: pd.Series | str, after: pd.Series | str, action: str | None = None) -> None:
        """Add a review row for every run where `where` is True; action is that of the rule unless given."""
        before, after = (pd.Series(value, index=df.index)[where] for value in (before, after))
        for run, was, now in zip(df[where].to_dict("records"), before, after):
            members = (text(run["merged_ids"]) or "").split(";")
            review.append({"rule": rule, "action": action or RULES[rule][0], "before": was, "after": now,
                           "osm_key": run["osm_key"],
                           "osm_link": osm_page(run["osm_key"]),
                           "member_links": " ".join(osm_page(key) for key in members if key), "map_link": run["map_link"],
                           **{c: text(run[c]) or "" for c in ("name", "resort", "difficulty_raw")}})

    def drop(rule: str, where: pd.Series, before: pd.Series | str, after: pd.Series | str = "dropped") -> None:
        """Drop the runs where `where` is True, except those an earlier rule dropped."""
        where = where & (out["status"] != "dropped")
        out.loc[where, "status"] = "dropped"
        out.loc[where, "drop_rule"] = rule
        note(rule, where, before, after)

    note("R01", reading == "repaired", raw, label)
    for rule, where in (("R02", reading == "unlabelled"), ("R03", label.isin(mc.SCORE_ONLY_LABELS))):
        out.loc[where, "status"] = "score_only"
        note(rule, where, raw.fillna(""), "score_only")
    drop("R04", reading == "unknown", raw)
    drop("R05", df["lifecycle"].notna(), df["lifecycle"])
    samples, area = df["n_slope_samples"].fillna(0), df["mapped_as"] == "area"
    no_way_down = area & df["path_length_m"].isna()
    drop("R07", has_flag(df, "no_data", "partial_data") | (samples < mc.MIN_SLOPE_SAMPLES) | no_way_down,
         [f"{n:.0f} slope samples; flags: {text(flags) or 'none'}{'; no way down' if level else ''}"
          for n, flags, level in zip(samples, df["elevation_flags"], no_way_down)])
    drop("R09", has_flag(df, "mixed_datum"), df["vertical_datum"])
    drop("R10", df["slope_p50_deg"] > mc.MAX_MEDIAN_SLOPE_DEG,
         [f"median slope {slope:.1f} degrees" for slope in df["slope_p50_deg"]])
    longer, duplicate = find_overlaps(out[(out["status"] != "dropped") & ~area], geoms)
    longer, duplicate = longer.reindex(df.index), duplicate.reindex(df.index, fill_value=False)
    overlaps = longer.notna() & ~duplicate
    names = dict(zip(df["osm_key"], df["name"]))
    along = ["" if pd.isna(key) else f"along {key} ({text(names[key]) or 'no name'})" for key in longer]
    page = pd.Series(["" if pd.isna(key) else osm_page(key) for key in longer], index=df.index, dtype="str")
    drop("R11", duplicate, along, "dropped; kept " + page)
    note("R11", overlaps, along, "kept, its name differs from that of " + page, "kept; flagged")
    conflict, level = df["label_conflict_values"].notna(), df["aspect_main_deg"].isna()
    note("R16", conflict, df["label_conflict_values"], label.fillna(""))
    note("R20", level, "no main direction", "northness 0, eastness 0, aspect_spread 1")

    length = df["length_m"]
    # The parts of a run are stored in any order, so for several parts drop_m and the flag uphill can compare the wrong ends.
    uphill = (has_flag(df, "uphill") | (df["drop_m"] <= 0)).where(~(df["n_parts"] > 1), df["ascent_m"] > df["descent_drawn_m"])
    no_path = no_way_down | has_flag(df, "path_straight")       # an area without a path has no sinuosity, but it is no loop
    flags = {
        "very_short": length < mc.VERY_SHORT_M, "flat": df["vertical_m"] < mc.FLAT_VERTICAL_M,
        "overlaps_longer_run": overlaps, "drawn_uphill": uphill, "steep_flag": has_flag(df, "steep"),
        "dem_coarse": has_flag(df, "coarse"), "mixed_sources": has_flag(df, "mixed_sources"), "label_conflict": conflict,
        "short": (length >= mc.VERY_SHORT_M) & (length < mc.SHORT_M), "very_long": length > mc.VERY_LONG_M,
        "closed_loop": df["sinuosity"].isna() & ~no_path, "aspect_missing": level}     # is_road is in the dataset already
    out.loc[level, ["northness", "eastness", "aspect_spread"]] = [0.0, 0.0, 1.0]
    levels = {name: i for i, name in enumerate(mc.TARGET6_ORDER)}
    return out.assign(y=label.map(mc.TARGET_MAP), y6=label.map(levels),
                      **{name: where.astype(int) for name, where in flags.items()}), review


# ---------------------------------------------------------------- runs on the same ground

def same_ground(df: pd.DataFrame, geoms: gpd.GeoSeries) -> dict[tuple[str, str], float]:
    """Find the run areas that lie on the same ground as a run line or as another run area.

    An area and a line share ground when AREA_LINK_M of the line are inside the area or, if that
    is less, AREA_LINK_SHARE of the line or of the longer side of the area (of the smallest
    rectangle around it, however it is turned). Two areas do when they have AREA_LINK_SHARE of
    the smaller one in common. Two lines are never a pair; for them there is rule R11.

    Args:
        df: The runs: osm_key, group_id, mapped_as and status. Dropped runs have no part in this;
            runs that are only scored do, because they can join two others.
        geoms: The shapes of the runs in EPSG:4326, by osm_key.

    Returns:
        What each pair shares, by its (osm_key, osm_key) tuple. First come the pairs of an area and
        a line, in this order, with the metres of the line inside the area. Then the pairs of two
        areas, the alphabetically first area before the other, with the share (0 to 1) of the
        smaller one that both have. Both parts are sorted by osm_key.

    Raises:
        SystemExit: If the runs of a pair are in different groups. They could end up on
            different sides of a split then.
    """
    kept = df[df["status"] != "dropped"].sort_values("osm_key")
    key, group, is_area = (kept[c].to_numpy() for c in ("osm_key", "group_id", "mapped_as"))
    is_area, shapes = is_area == "area", geoms.loc[key]
    area, other = shapely.STRtree(shapes.to_numpy()).query(shapes.to_numpy()[is_area])     # those whose boxes touch
    area = np.flatnonzero(is_area)[area]
    once = ~is_area[other] | (area < other)             # of two areas only one way round, and none with itself
    area, other = area[once], other[once]
    zone, pairs = pd.Series(group[area]).map(group_zones(kept, geoms)).to_numpy(), []
    for epsg in np.unique(zone):
        a, b = area[zone == epsg], other[zone == epsg]
        used, place = np.unique(np.concatenate([a, b]), return_inverse=True)
        ground = np.array([polygonal(shapely.make_valid(shape)) if is_area[i] else shape
                           for i, shape in zip(used, shapes.iloc[used].to_crs(epsg))], dtype=object)
        # An outline without any ground is None now. All its measures are NaN, so it shares ground with nothing.
        first, second = np.split(ground[place], 2)
        shared, lines = shapely.intersection(first, second), ~is_area[b]
        around = shapely.get_exterior_ring(shapely.oriented_envelope(first))
        corners = [shapely.get_point(around, k) for k in range(3)]
        longer_side = np.maximum(shapely.distance(corners[0], corners[1]), shapely.distance(corners[1], corners[2]))
        smaller = np.minimum(shapely.area(first), shapely.area(second))
        enough = np.where(lines, np.minimum(mc.AREA_LINK_M, mc.AREA_LINK_SHARE * np.minimum(shapely.length(second), longer_side)),
                          mc.AREA_LINK_SHARE * smaller)
        size = np.where(lines, shapely.length(shared), shapely.area(shared))
        linked = (size > 0) & (size >= enough)
        amount = np.divide(size, smaller, out=size.copy(), where=linked & ~lines)       # a share for two areas, else metres
        pairs += zip(~lines[linked], a[linked], b[linked], amount[linked])
    for _, a, b, _ in pairs:
        if group[a] != group[b]:
            sys.exit(f"{key[a]} (group {group[a]}) and {key[b]} (group {group[b]}) are on the same ground but in different groups, so "
                     f"a split could divide them. Look at them on the map, and at GROUP_LINK_M in model_config.py.")
    return {(key[a], key[b]): float(amount) for _, a, b, amount in sorted(pairs)}


def trail_ids(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.Series:
    """Name the trail each run belongs to.

    Args:
        df: The runs: osm_key, group_id and name.
        pairs: The runs on the same ground (same_ground).

    Returns:
        One text per run. Runs of one group whose names are the same (ignoring capitals and
        surrounding spaces) share it; a run without a name is a trail of its own. All trails that
        pairs join, directly or through others, have the alphabetically first of their ids.
    """
    name = df["name"].fillna("").str.strip().str.lower()
    own = (df["group_id"] + "/" + name).where(name != "", df["group_id"] + "#" + df["osm_key"])
    number, ids = pd.factorize(own, sort=True)
    a, b = np.array(pairs, dtype=object).reshape(-1, 2).T
    a, b = (pd.Series(number, index=df["osm_key"]).loc[ends].to_numpy() for ends in (a, b))
    joined = connected_components(coo_array((np.ones(len(a)), (a, b)), shape=(len(ids), len(ids))), directed=False)[1]
    first = pd.Series(range(len(ids))).groupby(joined).transform("min").to_numpy()
    return pd.Series(ids[first[number]], index=df.index, dtype=own.dtype)


def join_trails(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> tuple[pd.DataFrame, dict]:
    """Add the columns that say which runs belong together.

    Args:
        df: The runs: osm_key, group_id, name, mapped_as and status.
        pairs: The runs on the same ground (same_ground).

    Returns:
        A (runs, summary) tuple. runs is df with the added columns trail_id (trail_ids) and
        area_on_line, which is 1 for a run area that shares ground with a run line. summary is
        for the manifest: pairs (their number), areas_on_a_line, and largest_set (the runs, but
        for dropped ones, of the largest trail with a pair in it; 0 without pairs).
    """
    lines = set(df.loc[df["mapped_as"] == "line", "osm_key"])
    on_line = df["osm_key"].isin([area for area, other in pairs if other in lines])
    out = df.assign(trail_id=trail_ids(df, pairs), area_on_line=on_line.astype(int))
    joined = out.loc[out["osm_key"].isin([area for area, _ in pairs]), "trail_id"]
    sizes = out.loc[(out["status"] != "dropped") & out["trail_id"].isin(joined), "trail_id"].value_counts()
    return out, {"pairs": len(pairs), "areas_on_a_line": int(on_line.sum()), "largest_set": int(sizes.max()) if len(sizes) else 0}


# ---------------------------------------------------------------- splits


def draw_folds(y: pd.Series, group: pd.Series, first_seed: int, min_class_rows: int, max_class_gap: float,
               max_tries: int) -> tuple[pd.Series, int]:
    """Divide runs into N_FOLDS folds of whole groups that are alike in size and classes.

    Groups are dealt to the folds at random, with one seed after the other until every fold
    holds a share of the runs within FOLD_SHARE_RANGE and enough of every class.

    Args:
        y: Target class of each run.
        group: Group of each run.
        first_seed: The first seed tried.
        min_class_rows: Runs of each class that every fold must hold.
        max_class_gap: Largest difference allowed between a class's share of a fold and its
            share of all runs.
        max_tries: How many seeds are tried.

    Returns:
        A (fold, seed) tuple: the fold (0 to N_FOLDS - 1) of each group, by group, and the
        seed that gave it.

    Raises:
        SystemExit: If no seed gives such folds.
    """
    classes = range(len(mc.CLASS_NAMES))
    overall = y.value_counts(normalize=True).reindex(classes, fill_value=0)
    for seed in range(first_seed, first_seed + max_tries):
        folds = GroupKFold(mc.N_FOLDS, shuffle=True, random_state=seed).split(y, groups=group)
        fold = pd.concat([pd.Series(k, index=group.iloc[held_out].unique()) for k, (_, held_out) in enumerate(folds)])
        rows = pd.crosstab(group.map(fold), y).reindex(columns=classes, fill_value=0)
        size = rows.sum(axis=1)
        if ((size / len(y)).between(*mc.FOLD_SHARE_RANGE).all() and rows.min(axis=None) >= min_class_rows
                and (rows.div(size, axis=0) - overall).abs().max(axis=None) <= max_class_gap):
            return fold, seed
    sys.exit(f"There is no split of {len(y):,} runs into {mc.N_FOLDS} folds of whole groups that are alike enough "
             f"with the seeds {first_seed} to {first_seed + max_tries - 1}.")


def draw_share(trails: pd.Series, share: float) -> pd.Series:
    """Draw some of the trails at random, with SEED.

    Args:
        trails: The group of each trail, by trail_id. Their order does not matter.
        share: Share of the trails to draw (0 to 1). Their number is rounded.

    Returns:
        The trails drawn, in the form of trails: the group of each, by trail_id.
    """
    trails = trails.sort_index()
    return trails.iloc[np.random.default_rng(mc.SEED).permutation(len(trails))[:round(share * len(trails))]]


def draw_trails(trails: pd.Series, share: float) -> pd.Index:
    """Draw the trails of the in-resort test set at random, with SEED.

    Args:
        trails: The group of each trail, by trail_id.
        share: Share of the trails to draw.

    Returns:
        The trails drawn. Where every trail of a group was drawn, the last one is given back,
        so that the group is not without development runs.
    """
    drawn = draw_share(trails, share)
    emptied = drawn[~drawn.isin(trails.drop(drawn.index))]
    return drawn.index.difference(emptied.drop_duplicates(keep="last").index)


def assign_splits(df: pd.DataFrame, min_class_rows: int = mc.MIN_FOLD_CLASS_ROWS, max_class_gap: float = mc.MAX_CLASS_GAP,
                  max_tries: int = mc.MAX_SPLIT_TRIES,
                  in_resort_share: float = mc.IN_RESORT_SHARE) -> tuple[pd.DataFrame, dict]:
    """Set the test runs aside and divide the others into folds for cross-validation.

    The out-of-resort test set is one fold of whole groups. The in-resort test set is a share of
    the trails of the other groups. What is left is for development and gets a fold in each of
    three repeats, again of whole groups.

    The run lines are divided first and alone, by their names, so that areas have no say in which
    lines are held back. Then:

    - An area in a group of the out-of-resort test set belongs to that set.
    - In the other groups a trail with a development line is for development as a whole. This is the
      one way in which a line can change sides: another trail may have been drawn for the in-resort
      set and share ground with it. A trail whose lines were all drawn stays in that set, with its
      areas.
    - Of the trails without a line to model, a share is drawn for the in-resort test set as well.
    - A group without a line to model is for development.

    Args:
        df: The runs: osm_key, group_id, name, mapped_as, trail_id, status and y. Only those with
            status "model" are divided.
        min_class_rows: Runs of each class that every development fold must hold.
        max_class_gap: Largest difference allowed between a class's share of a fold and its
            share of all runs divided.
        max_tries: Seeds tried for each division into folds.
        in_resort_share: Share of the trails outside the out-of-resort test set that is held out.

    Returns:
        A (runs, summary) tuple. runs is df with the added columns split and cv_fold_r1,
        cv_fold_r2, cv_fold_r3 (empty where they don't apply). summary is ready for a JSON
        manifest. Its keys "test", "r1", "r2" and "r3" stand for the division that gave the
        out-of-resort test set (its fold 0) and the three repeats: seeds (the one used for
        each), fold_sizes (runs per fold of each; groups without a line to model are in no fold
        of "test"), class_shares (share of each class in every split, and in every fold of each
        repeat), largest_groups (per split, the groups with the most runs: group_id, rows and
        share of the split), rows_by_split and rows_by_mapped_as (the same for lines and areas).

    Raises:
        SystemExit: If no seed gives folds that are alike enough.
    """
    model = df[df["status"] == "model"]
    lines, trail = model[model["mapped_as"] == "line"], model["trail_id"]
    fold, seed = draw_folds(lines["y"], lines["group_id"], mc.SEED, 0, max_class_gap, max_tries)
    folds, seeds = {"test": model["group_id"].map(fold)}, {"test": seed}
    inside = lines[folds["test"][lines.index] != 0]
    by_name = trail_ids(inside, [])         # the trails as they are without areas; with those of trail_id other lines would be drawn
    drawn = draw_trails(inside["group_id"].groupby(by_name).first(), in_resort_share)
    dev_lines = inside.index[~by_name.isin(drawn)]
    with_line, with_dev_line = trail.isin(trail[inside.index]), trail.isin(trail[dev_lines])
    alone = model[(folds["test"] > 0) & ~with_line]             # a group without a line has no fold and is not in here
    drawn_alone = draw_share(alone.groupby("trail_id")["group_id"].first(), in_resort_share).index
    test_in = (with_line & ~with_dev_line) | trail.isin(drawn_alone)
    split = pd.Series("dev", index=model.index).mask(test_in, "test_in").mask(folds["test"] == 0, "test")
    dev = model[split == "dev"]
    for repeat, first_seed in enumerate(mc.CV_SEEDS, start=1):
        fold, seed = draw_folds(dev["y"], dev["group_id"], first_seed, min_class_rows, max_class_gap, max_tries)
        folds[f"r{repeat}"], seeds[f"r{repeat}"] = dev["group_id"].map(fold), seed
    repeats = [name for name in folds if name != "test"]
    out = df.assign(split=split.reindex(df.index),
                    **{f"cv_fold_{name}": folds[name].reindex(df.index).astype(float) for name in repeats})

    def class_shares(rows: pd.Series) -> dict[str, float]:
        """Share of each class among some values of y."""
        shares = rows.value_counts(normalize=True)
        return {name: float(shares.get(k, 0)) for k, name in enumerate(mc.CLASS_NAMES)}

    by_split = model.groupby(split)
    # Sorted by group first, so that the order of equally large groups does not depend on the order of the runs.
    largest = (by_split["group_id"].value_counts().sort_index().sort_values(ascending=False, kind="stable")
               .groupby(level=0).head(LARGEST_GROUPS))
    size = by_split.size()
    return out, {
        "seeds": seeds,
        "fold_sizes": {name: rows.value_counts().sort_index().tolist() for name, rows in folds.items()},
        "class_shares": {name: class_shares(rows) for name, rows in by_split["y"]}
                        | {name: [class_shares(rows) for _, rows in dev["y"].groupby(folds[name])] for name in repeats},
        "largest_groups": {name: [{"group_id": group, "rows": int(n), "share": float(n / size[name])}
                                  for (_, group), n in largest[[name]].items()] for name in size.index},
        "rows_by_split": size.to_dict(),
        "rows_by_mapped_as": {name: {kind: int((rows == kind).sum()) for kind in LAYER_OF} for name, rows in by_split["mapped_as"]}}


# ---------------------------------------------------------------- summary and checks

def summarize(df: pd.DataFrame, review: list[dict]) -> dict:
    """Count what the rules did, for the manifest and the printed summary.

    Args:
        df: The runs from apply_rules.
        review: Its review rows.

    Returns:
        rows; funnel, a list with one dict per rule: rule, action, what (the rule in words), n
        (runs it applied to; for a drop rule, runs it dropped), n_by_class (the same per class,
        with freeride, unlabelled and unknown beside the four target classes) and n_left (runs
        with a rating on the scale that no rule so far has dropped); status_counts;
        dropped_share_by_class (0 to 1); flag_counts (among them the runs that R11 keeps).
    """
    label = [name or reading for name, reading in map(mc.normalize_label, df["difficulty_raw"])]
    kind = pd.Series([mc.CLASS_NAMES[mc.TARGET_MAP[name]] if name in mc.TARGET_MAP else name for name in label],
                     index=df["osm_key"])
    matched = {rule: set() for rule in RULES}
    for row in review:
        matched[row["rule"]].add(row["osm_key"])
    for flag, rule in FLAGS.items():
        matched[rule].update(df.loc[df[flag] == 1, "osm_key"])
    matched["R11"] = set(df.loc[df["drop_rule"] == "R11", "osm_key"])       # it also lists and flags runs that it keeps
    funnel, out = [], set()
    for rule, (action, what) in RULES.items():
        if action in ("score_only", "drop"):
            out |= matched[rule]
        funnel.append({"rule": rule, "action": action, "what": what, "n": len(matched[rule]),
                       "n_by_class": kind[kind.index.isin(matched[rule])].value_counts().to_dict(), "n_left": len(df) - len(out)})
    dropped = pd.Series((df["status"] == "dropped").to_numpy(), index=kind.index)
    return {"rows": len(df), "funnel": funnel, "status_counts": df["status"].value_counts().to_dict(),
            "dropped_share_by_class": dropped.groupby(kind).mean().to_dict(),
            "flag_counts": df[list(FLAGS)].sum().to_dict()}


def self_checks(df: pd.DataFrame, n_runs: int, pairs: list[tuple[str, str]]) -> list[str]:
    """Check the cleaned dataset before anything is written.

    Args:
        df: The finished dataset.
        n_runs: Number of runs in the dataset of build_dataset.py.
        pairs: The runs on the same ground (same_ground). The two runs of each are compared directly,
            so that a wrong trail_id can't hide that a split divides them.

    Returns:
        Failure messages (empty if all is well).
    """
    fails = []

    def fail(bad: pd.Series, what: str) -> None:
        if bad.any():
            fails.append(f"{bad.sum():,} runs {what}, e.g. {df.loc[bad.idxmax(), 'osm_key']}")

    status, split, group, trail = (df[c] for c in ("status", "split", "group_id", "trail_id"))
    model, dev, test_in = status == "model", split == "dev", split == "test_in"
    if len(df) != n_runs:
        fails.append(f"{len(df):,} rows for {n_runs:,} runs")
    fail(~status.isin(STATUSES), "with an unknown status")
    fail((status == "dropped") != df["drop_rule"].notna(), "whose status and drop_rule disagree")
    fail(model & ~df["y"].isin(range(len(mc.CLASS_NAMES))), f"to model with y outside 0..{len(mc.CLASS_NAMES) - 1}")
    fail(model & ~split.isin(SPLITS), "to model with no split")
    fail(~model & split.notna(), "with a split but not to model")
    fail((split == "test") & group.isin(group[dev | test_in]),
         "of the out-of-resort test set in a group with dev or test_in runs")
    fail(test_in & trail.isin(trail[dev]), "of the in-resort test set on a trail with development runs")
    fail(test_in & ~group.isin(group[dev]), "of the in-resort test set in a group with no development run")
    sides = ["split", *(f"cv_fold_r{repeat}" for repeat in range(1, len(mc.CV_SEEDS) + 1))]
    by_key = df.set_index("osm_key")[["status", "trail_id", *sides]]
    a, b = (by_key.loc[list(ends)].reset_index() for ends in (zip(*pairs) if pairs else ((), ())))
    unlike = (a != b) & (a.notna() | b.notna())         # two missing values are alike
    both_modelled = (a["status"] == "model") & (b["status"] == "model")
    for apart, what in ((unlike["trail_id"], "on another trail than a run on the same ground"),
                        (both_modelled & unlike[sides].any(axis=1),
                         "on another side of a split, or in another fold, than a run on the same ground")):
        fail(df["osm_key"].isin(a.loc[apart, "osm_key"]), what)
    for repeat in range(1, len(mc.CV_SEEDS) + 1):
        fold = df[f"cv_fold_r{repeat}"]
        fail(dev & fold.isna(), f"for development with no fold in repeat {repeat}")
        fail(fold.groupby(group).transform("nunique") > 1, f"in a group divided over folds of repeat {repeat}")
    with_path = ~has_flag(df, "path_straight")
    for c in mc.ALLOWLIST:
        if c not in mc.BLOCKS["G"] and c not in mc.GAP_PREDICTORS:
            fail(model & df[c].isna() & (with_path | (c not in mc.PATH_PREDICTORS)), f"to model with no {c}")
    return fails


# ---------------------------------------------------------------- review

def final_test_done(folder: Path, data_path: Path) -> bool:
    """Tell whether the final test of these runs is finished, so that the ratings of the test runs may be shown.

    Args:
        folder: The model folder, with candidates.json.
        data_path: The cleaned dataset whose ratings are in question: difficulty_model_data.csv, or
            the file that is about to take its place.

    Returns:
        True when the present candidates were scored on the test runs and data_path has the same
        modelled runs, with the same splits, as the dataset they were made with. In a dataset with
        other splits some test runs were never tested, and it is not known which. False when there
        are no candidates yet.
    """
    frozen = read_json(folder / CANDIDATES_NAME)
    if not frozen or not frozen["openings"]:
        return False
    import evaluate_models              # not at the top, because it imports this script in turn
    import train_models
    return evaluate_models.was_scored(frozen) and train_models.sign_data(data_path) == frozen["data_signature"]


def hide_ratings(review: list[dict], df: pd.DataFrame, shown: bool) -> list[dict]:
    """Take the ratings that nobody may see yet out of the review rows.

    These are the ratings of the test runs, and those of the dropped runs in a group with test runs. A
    dropped run may be a test run mapped twice, whatever rule dropped it (resort_viewer.drawn_twice).
    That a dropped run is freeride is not held back: it is no rating on the scale, and rule R03 says it.
    What its pieces were rated (R16) is.

    Args:
        review: The review rows of apply_rules.
        df: The finished dataset: osm_key, group_id, status and split.
        shown: Whether all ratings may be shown, because the final test is done.

    Returns:
        The rows with one more entry, rating_note. Where a rating was taken out it is HELD_BACK,
        difficulty_raw is empty, and so are before and after for the rules in TELLS_RATING. Else it
        is empty and nothing changed.
    """
    test = df["split"].isin(["test", "test_in"])
    beside = (df["status"] == "dropped") & df["group_id"].isin(df.loc[test, "group_id"])
    closed = set() if shown else set(df.loc[test | beside, "osm_key"])
    rows = []
    for row in review:
        freeride = mc.normalize_label(row["difficulty_raw"])[0] in mc.SCORE_ONLY_LABELS and row["rule"] != "R16"
        hide = row["osm_key"] in closed and row["difficulty_raw"] != "" and not freeride
        emptied = ("difficulty_raw", *(("before", "after") if row["rule"] in TELLS_RATING else ())) if hide else ()
        rows.append(row | dict.fromkeys(emptied, "") | {"rating_note": HELD_BACK if hide else ""})
    return rows


def ground_rows(df: pd.DataFrame, ground: dict[tuple[str, str], float]) -> list[dict]:
    """List the pairs of runs on the same ground, so that they can be checked on openstreetmap.org.

    Args:
        df: The finished dataset.
        ground: What each pair shares (same_ground).

    Returns:
        One row per pair: osm_key_1, name_1 and mapped_as_1 of the first run (always an area), the same
        of the second one (osm_key_2, ..), line_inside_m (metres of the line inside the area; "" for two
        areas), area_shared_pct (percent of the smaller area that both have; "" for a line), resort,
        group_id, trail_id, split (dev, test or test_in; "" when neither run has the status model), osm_link_1,
        osm_link_2, and map_link to the first run. No row says anything about a rating.
    """
    used = ["name", "mapped_as", "resort", "group_id", "trail_id", "split", "map_link"]
    runs, rows = df.set_index("osm_key")[used].to_dict("index"), []
    for keys, shared in ground.items():
        first, second = (runs[key] for key in keys)
        with_line = second["mapped_as"] == "line"
        row = {}
        for i, (key, run) in enumerate(zip(keys, (first, second)), start=1):
            row |= {f"osm_key_{i}": key, f"name_{i}": text(run["name"]) or "", f"mapped_as_{i}": run["mapped_as"]}
        rows.append(row | {
            "line_inside_m": round(shared, 1) if with_line else "", "area_shared_pct": "" if with_line else round(100 * shared, 1),
            **{c: text(first[c]) or text(second[c]) or "" for c in ("resort", "group_id", "trail_id", "split")},
            "osm_link_1": osm_page(keys[0]), "osm_link_2": osm_page(keys[1]), "map_link": first["map_link"]})
    return rows


class ReviewPage(NamedTuple):
    """What only one of the review pages has.

    Attributes:
        title: Its title.
        picks: The columns by which the rows can be filtered from a list, each with the words for all rows.
        heads: The heads of the table.
        cells: The cells of a row r, as the inside of a JavaScript template string. It may use the
            functions esc, link and linked, and the data D, of REVIEW_HTML.
        rules: What the rules in the rows say, by rule.
    """

    title: str
    picks: dict[str, str]
    heads: tuple[str, ...]
    cells: str
    rules: dict[str, str]


RULES_PAGE = ReviewPage(
    title="Difficulty dataset cleaning review", picks={"rule": "All rules", "action": "All actions"},
    heads=("Rule", "Action", "Name", "Resort", "Run", "Map", "Rating in OSM", "Before", "After", "Merged from"),
    cells="""<td><span class="chip" title="${esc(D.rules[r.rule])}">${esc(r.rule)}</span></td>
 <td>${esc(r.action)}</td><td>${esc(r.name)}</td><td>${esc(r.resort)}</td>
 <td>${link(r.osm_link,r.osm_key)}</td><td>${link(r.map_link,'map')}</td>
 <td>${esc(r.difficulty_raw)}<span class="note">${esc(r.rating_note)}</span></td><td>${esc(r.before)}</td>
 <td>${linked(r.after)}</td><td>${linked(r.member_links)}</td>""",
    rules={rule: what for rule, (_, what) in RULES.items()})
GROUND_PAGE = ReviewPage(
    title="Runs on the same ground", picks={"mapped_as_2": "Lines and areas", "split": "All splits"},
    heads=("Run area", "Its name", "Other run", "Its name", "Mapped as", "On the same ground", "Resort", "Group", "Trail", "Split",
           "Map"),
    cells="""<td>${link(r.osm_link_1,r.osm_key_1)}</td><td>${esc(r.name_1)}</td>
 <td>${link(r.osm_link_2,r.osm_key_2)}</td><td>${esc(r.name_2)}</td><td>${esc(r.mapped_as_2)}</td>
 <td>${r.mapped_as_2==='line'?esc(r.line_inside_m)+' m of the line':esc(r.area_shared_pct)+'% of the smaller area'}</td>
 <td>${esc(r.resort)}</td><td>${esc(r.group_id)}</td><td>${esc(r.trail_id)}</td><td>${esc(r.split)}</td>
 <td>${link(r.map_link,'map')}</td>""",
    rules={})

# Template of the review pages. __HEAD__ becomes further lines for the <head>, __TITLE__, __HEADS__ and __CELLS__ come from a
# ReviewPage, and __DATA__ becomes {"meta": text, "picks": .., "rules": .., "rows": rows}.
REVIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
__HEAD__
<title>__TITLE__</title>
<style>
:root{--bg:#fff;--fg:#1d1d1f;--muted:#6e6e73;--line:#e5e5ea;--accent:#0a66c2;--chip:#f2f2f7}
@media (prefers-color-scheme:dark){:root{--bg:#1c1c1e;--fg:#f2f2f7;--muted:#a1a1a6;--line:#3a3a3c;--accent:#64a8ff;
--chip:#2c2c2e}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,sans-serif}
header{padding:16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg)}
h1{font-size:18px;margin:0 0 8px} .meta{color:var(--muted);font-size:12px}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
input,select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);
max-width:100%}
input{flex:1;min-width:200px}
main{padding:0 16px 32px;overflow-x:auto}
table{border-collapse:collapse;width:100%;margin-top:8px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted)}
a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
.note{color:var(--muted);font-style:italic}
.chip{display:inline-block;padding:1px 6px;border-radius:10px;background:var(--chip);font-size:12px;margin:1px 2px 1px 0}
</style></head><body>
<header><h1>__TITLE__</h1><div class="meta" id="meta"></div>
<div class="controls" id="controls"><input id="q" type="search" placeholder="Filter by name, resort, OSM id..."></div>
<div class="meta" id="count"></div></header>
<main><table><thead><tr>__HEADS__</tr></thead>
<tbody id="body"></tbody></table></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);const LIMIT=400;const $=id=>document.getElementById(id);
$('meta').textContent=D.meta;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const link=(u,t)=>u?`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`:'';
const page=u=>link(u,u.split('/').slice(-2).join('/'));
const linked=s=>s.split(' ').map(w=>w.startsWith('https://')?page(w):esc(w)).join(' ');
const used=k=>[...new Set(D.rows.map(r=>r[k]))].filter(v=>v!=='').sort();
const picks=Object.keys(D.picks);
$('controls').insertAdjacentHTML('afterbegin',picks.map(k=>`<select id="${k}"><option value="">${esc(D.picks[k])}</option>${
 used(k).map(v=>`<option value="${esc(v)}">${esc(D.rules[v]?v+' '+D.rules[v]:v)}</option>`).join('')}</select>`).join(''));
function render(){const q=$('q').value.toLowerCase();
 const rows=D.rows.filter(r=>picks.every(k=>!$(k).value||r[k]===$(k).value)&&(!q||JSON.stringify(r).toLowerCase().includes(q)));
 $('body').innerHTML=rows.slice(0,LIMIT).map(r=>`<tr>
 __CELLS__</tr>`).join('');
 $('count').textContent=`${rows.length.toLocaleString()} rows`
  +(rows.length>LIMIT?` (showing the first ${LIMIT}; filter to narrow down)`:'');}
for(const id of [...picks,'q'])$(id).oninput=render;render();
</script></body></html>
"""


def write_review(stem: Path, page: ReviewPage, rows: list[dict], meta: str, head: str = "") -> None:
    """Write some review rows as a CSV file and as a page, the page last.

    Args:
        stem: Where the files go, without .csv and .html.
        page: RULES_PAGE for the rows of hide_ratings, GROUND_PAGE for those of ground_rows.
        rows: The review rows.
        meta: Summary line for the top of the page.
        head: Further lines for the <head> of the page, such as RATINGS_TAG.
    """
    write_csv(stem.with_suffix(".csv"), rows)
    data = {"meta": meta, "picks": page.picks, "rules": page.rules, "rows": rows}
    html, html_path = REVIEW_HTML, stem.with_suffix(".html")
    for mark, content in (("__HEAD__", head), ("__TITLE__", page.title), ("__CELLS__", page.cells),
                          ("__HEADS__", "".join(f"<th>{name}</th>" for name in page.heads)),
                          # last, because a name in OSM could hold one of the other marks
                          ("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))):
        html = html.replace(mark, content)
    tmp_path(html_path).write_text(html, encoding="utf-8")
    finish(tmp_path(html_path), html_path)


# ---------------------------------------------------------------- main

def print_rules(summary: dict) -> None:
    """Print the runs per rule as a table, then the runs per status and flag (summary is that of summarize)."""
    print(f"{summary['rows']:,} runs in the dataset")
    table = pd.DataFrame(summary["funnel"])[["rule", "action", "n", "n_left", "what"]]
    print(table.to_string(index=False, formatters={"n": "{:,}".format, "n_left": "{:,}".format}))
    for name in ("status_counts", "dropped_share_by_class", "flag_counts"):
        print(f"{name}: {json.dumps(summary[name])}")


def print_splits(splits: dict) -> None:
    """Print the sizes and seeds of the splits (splits is the summary of assign_splits)."""
    for name in ("rows_by_split", "rows_by_mapped_as", "seeds", "fold_sizes", "largest_groups"):
        print(f"{name}: {json.dumps(splits[name])}")


def main(argv: list[str] | None = None) -> None:
    """Clean the dataset from the command line (options in the module docstring).

    Args:
        argv: The command-line arguments; None takes those of the process.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="run again even if the output is up to date")
    ap.add_argument("--report", action="store_true", help="print the summary; write nothing")
    args = ap.parse_args(argv)
    setup_logging()

    data = args.data_dir.resolve()
    folder, merged = mc.model_dir(data), data / "out" / INPUT_NAME
    src, dst, manifest_path = (folder / f"{name}" for name in ("difficulty_dataset.csv", "difficulty_model_data.csv",
                                                               "difficulty_cleaning.json"))
    review_files = [folder / f"{stem}{kind}" for stem in (RULES_REVIEW, GROUND_REVIEW) for kind in (".csv", ".html")]
    built = read_json(src.with_suffix(".json"))
    for f, step in ((merged, "osm_data/merge_features.py"), (src, "difficulty_model/build_dataset.py")):
        if not f.exists():
            sys.exit(f"Missing {f}. Run {step} first.")
    inputs = {f.stem: file_signature(f) for f in (src, merged)}
    if built is None or built["inputs"].get(merged.stem) != inputs[merged.stem]:
        sys.exit(f"{src.name} was not built from {merged.name} as it is now. Run difficulty_model/build_dataset.py first.")
    if built.get("rules_hash") != build_dataset.rules_hash():
        sys.exit(f"{src.name} was built with other settings or code. Run difficulty_model/build_dataset.py first.")
    rh, previous = rules_hash(), read_json(manifest_path) or {}
    # The dataset and its manifest. The review files are looked at on their own, because train_models.py goes by the time of
    # the first two: were they written again after the final test, it would refuse to run and name --refreeze.
    fresh = (not (args.force or args.report) and dst.exists()
             and previous.get("inputs") == inputs and previous.get("rules_hash") == rh)

    def ratings_tag(shown: bool) -> str:
        """The mark in the review page that says whether it shows the ratings of the test runs."""
        return RATINGS_TAG.format("shown" if shown else "held back")

    if (fresh and all(f.exists() for f in review_files)
            and ratings_tag(final_test_done(folder, dst)) in (folder / f"{RULES_REVIEW}.html").read_text(encoding="utf-8")):
        log.info("%s is up to date (use --force to run again)", dst.name)
        return

    started = now_iso()
    dataset = mc.read_table(src)
    # A way can be in both layers, as a run and as the outline of something else.
    of_runs = dataset[["osm_key"]].assign(layer=dataset["mapped_as"].map(LAYER_OF))
    shapes = read_ski_ways(merged).merge(of_runs, on=["layer", "osm_key"]).set_index("osm_key").geometry
    df, review = apply_rules(dataset, shapes)
    df = df.join(run_groups.context_features(df[df["status"] != "dropped"]))
    summary = summarize(df, review)
    print_rules(summary)        # before the splits: these counts help to see why there is no split when that fails
    ground = same_ground(df, shapes)
    df, summary["same_ground"] = join_trails(df, list(ground))
    print(f"same_ground: {json.dumps(summary['same_ground'])}")
    df, summary["splits"] = assign_splits(df)
    print_splits(summary["splits"])
    failures = self_checks(df, len(dataset), list(ground))
    for f in failures:
        print("SELF-CHECK FAILED:", f)
    if args.report:
        return
    if failures:
        sys.exit("Self-checks failed; nothing written.")

    if not fresh:       # first, because whether the ratings may be shown is seen from the runs as they are read from the file
        df.to_csv(tmp_path(dst), index=False)
    shown = final_test_done(folder, dst if fresh else tmp_path(dst))
    snapshot = built.get("input_snapshot")
    pairs = ground_rows(df, ground)
    with_line = sum(row["mapped_as_2"] == "line" for row in pairs)
    write_review(folder / GROUND_REVIEW, GROUND_PAGE, pairs, (
        f"OSM snapshot {snapshot or 'unknown'}. {len(pairs):,} pairs of a run area and another run on the same ground: "
        f"{with_line:,} with a run line, {len(pairs) - with_line:,} with another area. The two runs of a pair are always on the "
        f"same side of a split; neither was changed for it. Split: dev is development, test the out-of-resort and test_in the "
        f"in-resort test set; empty when neither run is used to model. Links open the objects on openstreetmap.org."))
    counts = summary["status_counts"]
    meta = (f"OSM snapshot {snapshot or 'unknown'}. {len(df):,} runs: {counts.get('model', 0):,} to model, "
            f"{counts.get('score_only', 0):,} only scored, {counts.get('dropped', 0):,} dropped. One row per run and rule; "
            f"rules that only set a flag are not listed. Links open the objects on openstreetmap.org.")
    review = hide_ratings(review, df, shown)
    hidden = sum(row["rating_note"] != "" for row in review)
    if not shown:
        meta += (f" The ratings of the test runs, and of dropped runs in their groups, are held back until the final test ({hidden:,} "
                 f"rows). Run clean_dataset.py again after it to see them.")
    write_review(folder / RULES_REVIEW, RULES_PAGE, review, meta, ratings_tag(shown))
    if fresh:
        log.info("%s is up to date; only the review files were written again, with the ratings of the test runs %s", dst.name,
                 "shown" if shown else "held back")
        return
    finish(tmp_path(dst), dst)
    write_json(manifest_path, {"inputs": inputs, "input_snapshot": snapshot, "rules_hash": rh, "rules": rules(), **summary,
                               "review_rows": {RULES_REVIEW: len(review), GROUND_REVIEW: len(pairs)},
                               "started": started, "finished": now_iso()})
    log.info("done: %s (%s, %d runs)", dst.name, human_size(dst.stat().st_size), len(df))


if __name__ == "__main__":
    main()
