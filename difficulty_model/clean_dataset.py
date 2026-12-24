#!/usr/bin/env python3
"""Clean the modeling dataset: decide what each run is used for, flag doubtful runs, set test runs aside.

Reads <data-dir>/model/difficulty_dataset.csv (from build_dataset.py) and the run lines of
<data-dir>/out/ski_nature_merged.gpkg, which are needed to find runs mapped twice. Neither is
changed. Writes, under <data-dir>/model/:

    difficulty_model_data.csv          every run and column of the dataset, plus:
                                       status      model (has a rating and passes the rules),
                                                   score_only (no rating, or freeride) or dropped
                                       drop_rule   the rule that dropped it, such as R07
                                       y, y6       the rating as target class (0-3) and as one of
                                                   six levels (0-5), on every run rated on the scale
                                       FLAGS       0/1 columns; a flagged run is kept
                                       block G     the run beside the others of its group that are
                                                   not dropped (empty for dropped runs)
                                       trail_id    runs of one group and name share it
                                       split       dev, test (out-of-resort) or test_in
                                                   (in-resort) for runs with status model
                                       cv_fold_r1..r3   fold 0-4 of dev runs, for three repeats
                                       Read it with model_config.read_table.
    difficulty_cleaning.json           runs per rule, status, flag and split, and the seeds used
    difficulty_cleaning_review.csv     one row per run and rule that dropped it, repaired a value,
    difficulty_cleaning_review.html    took it out of modeling or found it lying along a longer run
                                       of another name, with openstreetmap.org links

RULES lists the rules in the order they are applied; a run is dropped by the first drop rule that
matches. No rule looks at a rating together with the terrain, so a rating that seems wrong for its
run is never a reason to remove or change it.

Two test sets are held out. "test" is whole groups (resorts with their neighbours), for how good
the models are at a resort they never saw. "test_in" is whole trails at the other resorts, for how
good they are on new trails of resorts they know. The rest is for development, divided into folds
of whole groups three times over.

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

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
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
    "R07": ("drop", f"heights missing for all or part of it, or fewer than {mc.MIN_SLOPE_SAMPLES} slope samples"),
    "R08": ("flag", f"less than {mc.FLAT_VERTICAL_M} m of vertical"),
    "R09": ("drop", "heights from two height datums"),
    "R10": ("drop", f"steeper than {mc.MAX_MEDIAN_SLOPE_DEG} degrees over half its length"),
    "R11": ("drop", "lies along a longer run of its group and has no name or the same one (with another name: kept and flagged)"),
    "R12": ("flag", "drawn uphill"),
    "R13": ("flag", "a grade over 100%"),
    "R14": ("flag", "some heights from 10 m or 30 m data"),
    "R15": ("flag", "heights from more than one source"),
    "R16": ("flag", "merged from pieces with different ratings (the hardest is kept)"),
    "R17": ("flag", f"{mc.VERY_SHORT_M}-{mc.SHORT_M} m long, or over {mc.VERY_LONG_M:,} m"),
    "R18": ("flag", "also a road or path"),
    "R19": ("flag", "closed or nearly closed loop (no sinuosity)"),
    "R20": ("repair", "no main direction because the ground is flat: aspect set to neutral values"),
}
FLAGS = {  # flag column (0 or 1) -> the rule that sets it
    "very_short": "R06", "flat": "R08", "overlaps_longer_run": "R11", "drawn_uphill": "R12", "steep_flag": "R13",
    "dem_coarse": "R14", "mixed_sources": "R15", "label_conflict": "R16", "short": "R17", "very_long": "R17",
    "is_road": "R18", "closed_loop": "R19", "aspect_missing": "R20"}
STATUSES = ("model", "score_only", "dropped")   # what a run is used for: fitting and testing, only a prediction, nothing
SPLITS = ("dev", "test", "test_in")             # parts of the runs with status model
LARGEST_GROUPS = 5                              # groups listed per split in the manifest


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


def find_overlaps(df: pd.DataFrame, geoms: gpd.GeoSeries) -> tuple[pd.Series, pd.Series]:
    """Find the runs that lie along a longer run of their group, and which of them are that run mapped twice (rule R11).

    A run lies along another when at least DUPLICATE_OVERLAP_SHARE of it is within
    DUPLICATE_GAP_M of it, or within DUPLICATE_GAP_SHARE of its own length if that is less, so
    that a very short run is not lost for touching a long one. It is the same run mapped twice
    if it has no name or the name of the longer one (merge_features.compare_names, which allows
    small misspellings).

    The runs are looked at from the longest to the shortest, and each is compared only with
    longer runs that are not themselves duplicates. Of two equally long runs the first in the
    table counts as the longer.

    Args:
        df: The runs to compare: osm_key, group_id, name and length_m.
        geoms: The run lines in EPSG:4326, by osm_key.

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
        geoms: The run lines in EPSG:4326, by osm_key.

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
    pipeline_flags = [set((text(flags) or "").split(";")) for flags in df["elevation_flags"]]
    # copy() puts the columns read from the CSV in one block of memory; adding to them is slow otherwise.
    out = df.copy().assign(status="model", drop_rule=pd.Series(np.nan, index=df.index, dtype="str"))
    review = []

    def flagged(*names: str) -> pd.Series:
        """Whether elevation.py gave the run any of these flags."""
        return pd.Series([not flags.isdisjoint(names) for flags in pipeline_flags], index=df.index)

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
    samples = df["n_slope_samples"].fillna(0)
    drop("R07", flagged("no_data", "partial_data") | (samples < mc.MIN_SLOPE_SAMPLES),
         [f"{n:.0f} slope samples; flags: {text(flags) or 'none'}" for n, flags in zip(samples, df["elevation_flags"])])
    drop("R09", flagged("mixed_datum"), df["vertical_datum"])
    drop("R10", df["slope_p50_deg"] > mc.MAX_MEDIAN_SLOPE_DEG,
         [f"median slope {slope:.1f} degrees" for slope in df["slope_p50_deg"]])
    longer, duplicate = find_overlaps(out[out["status"] != "dropped"], geoms)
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
    uphill = (flagged("uphill") | (df["drop_m"] <= 0)).where(~(df["n_parts"] > 1), df["ascent_m"] > df["descent_drawn_m"])
    flags = {
        "very_short": length < mc.VERY_SHORT_M, "flat": df["vertical_m"] < mc.FLAT_VERTICAL_M,
        "overlaps_longer_run": overlaps, "drawn_uphill": uphill, "steep_flag": flagged("steep"),
        "dem_coarse": flagged("coarse"), "mixed_sources": flagged("mixed_sources"), "label_conflict": conflict,
        "short": (length >= mc.VERY_SHORT_M) & (length < mc.SHORT_M), "very_long": length > mc.VERY_LONG_M,
        "closed_loop": df["sinuosity"].isna(), "aspect_missing": level}     # is_road is in the dataset already
    out.loc[level, ["northness", "eastness", "aspect_spread"]] = [0.0, 0.0, 1.0]
    levels = {name: i for i, name in enumerate(mc.TARGET6_ORDER)}
    return out.assign(y=label.map(mc.TARGET_MAP), y6=label.map(levels),
                      **{name: where.astype(int) for name, where in flags.items()}), review


# ---------------------------------------------------------------- splits

def trail_ids(df: pd.DataFrame) -> pd.Series:
    """Name the trail each run belongs to.

    Args:
        df: The runs: osm_key, group_id and name.

    Returns:
        One text per run. Runs of one group whose names are the same (ignoring capitals and
        surrounding spaces) share it; a run without a name is a trail of its own.
    """
    name = df["name"].fillna("").str.strip().str.lower()
    return (df["group_id"] + "/" + name).where(name != "", df["group_id"] + "#" + df["osm_key"])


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


def draw_trails(trails: pd.Series, share: float) -> pd.Index:
    """Draw the trails of the in-resort test set at random, with SEED.

    Args:
        trails: The group of each trail, by trail_id.
        share: Share of the trails to draw.

    Returns:
        The trails drawn. Where every trail of a group was drawn, the last one is given back,
        so that the group is not without development runs.
    """
    trails = trails.sort_index()        # the draw must not depend on the order of the runs
    drawn = trails.iloc[np.random.default_rng(mc.SEED).permutation(len(trails))[:round(share * len(trails))]]
    emptied = drawn[~drawn.isin(trails.drop(drawn.index))]
    return drawn.index.difference(emptied.drop_duplicates(keep="last").index)


def assign_splits(df: pd.DataFrame, min_class_rows: int = mc.MIN_FOLD_CLASS_ROWS, max_class_gap: float = mc.MAX_CLASS_GAP,
                  max_tries: int = mc.MAX_SPLIT_TRIES,
                  in_resort_share: float = mc.IN_RESORT_SHARE) -> tuple[pd.DataFrame, dict]:
    """Set the test runs aside and divide the others into folds for cross-validation.

    The out-of-resort test set is one fold of whole groups. The in-resort test set is a share of
    the trails of the other groups. What is left is for development and gets a fold in each of
    three repeats, again of whole groups.

    Args:
        df: The runs: osm_key, group_id, name, status and y. Only those with status "model" are
            divided.
        min_class_rows: Runs of each class that every development fold must hold.
        max_class_gap: Largest difference allowed between a class's share of a fold and its
            share of all runs divided.
        max_tries: Seeds tried for each division into folds.
        in_resort_share: Share of the trails outside the out-of-resort test set that is held out.

    Returns:
        A (runs, summary) tuple. runs is df with the added columns trail_id, split and
        cv_fold_r1, cv_fold_r2, cv_fold_r3 (empty where they don't apply). summary is ready for
        a JSON manifest. Its keys "test", "r1", "r2" and "r3" stand for the division that gave
        the out-of-resort test set (its fold 0) and the three repeats: seeds (the one used for
        each), fold_sizes (runs per fold of each), class_shares (share of each class in every
        split, and in every fold of each repeat), largest_groups (per split, the groups with the
        most runs: group_id, rows and share of the split) and rows_by_split.

    Raises:
        SystemExit: If no seed gives folds that are alike enough.
    """
    model = df[df["status"] == "model"].assign(trail_id=trail_ids)
    fold, seed = draw_folds(model["y"], model["group_id"], mc.SEED, 0, max_class_gap, max_tries)
    folds, seeds = {"test": model["group_id"].map(fold)}, {"test": seed}
    inside = model[folds["test"] != 0]
    drawn = draw_trails(inside.groupby("trail_id")["group_id"].first(), in_resort_share)
    split = pd.Series("test", index=model.index).where(folds["test"] == 0, "dev").mask(model["trail_id"].isin(drawn), "test_in")
    dev = model[split == "dev"]
    for repeat, first_seed in enumerate(mc.CV_SEEDS, start=1):
        fold, seed = draw_folds(dev["y"], dev["group_id"], first_seed, min_class_rows, max_class_gap, max_tries)
        folds[f"r{repeat}"], seeds[f"r{repeat}"] = dev["group_id"].map(fold), seed
    repeats = [name for name in folds if name != "test"]
    out = df.assign(trail_id=trail_ids(df), split=split.reindex(df.index),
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
        "rows_by_split": size.to_dict()}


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


def self_checks(df: pd.DataFrame, n_runs: int) -> list[str]:
    """Check the cleaned dataset before anything is written.

    Args:
        df: The finished dataset.
        n_runs: Number of runs in the dataset of build_dataset.py.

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
    for repeat in range(1, len(mc.CV_SEEDS) + 1):
        fold = df[f"cv_fold_r{repeat}"]
        fail(dev & fold.isna(), f"for development with no fold in repeat {repeat}")
        fail(fold.groupby(group).transform("nunique") > 1, f"in a group divided over folds of repeat {repeat}")
    for c in mc.ALLOWLIST:
        if c not in mc.BLOCKS["G"] and c not in mc.GAP_PREDICTORS:
            fail(model & df[c].isna(), f"to model with no {c}")
    return fails


# ---------------------------------------------------------------- review

# Template for difficulty_cleaning_review.html. __DATA__ becomes {"meta": text, "rules": rule -> text, "rows": rows}.
REVIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Difficulty dataset cleaning review</title>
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
.chip{display:inline-block;padding:1px 6px;border-radius:10px;background:var(--chip);font-size:12px;margin:1px 2px 1px 0}
</style></head><body>
<header><h1>Difficulty dataset cleaning review</h1><div class="meta" id="meta"></div>
<div class="controls"><select id="rule"><option value="">All rules</option></select>
<select id="action"><option value="">All actions</option></select>
<input id="q" type="search" placeholder="Filter by name, resort, OSM id, rating..."></div>
<div class="meta" id="count"></div></header>
<main><table><thead><tr><th>Rule</th><th>Action</th><th>Name</th><th>Resort</th><th>Run</th><th>Map</th><th>Rating in OSM</th>
<th>Before</th><th>After</th><th>Merged from</th></tr></thead>
<tbody id="body"></tbody></table></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);const LIMIT=400;const $=id=>document.getElementById(id);
$('meta').textContent=D.meta;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const link=(u,t)=>u?`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`:'';
const page=u=>link(u,u.split('/').slice(-2).join('/'));
const linked=s=>s.split(' ').map(w=>w.startsWith('https://')?page(w):esc(w)).join(' ');
const used=k=>[...new Set(D.rows.map(r=>r[k]))].sort();
used('rule').forEach(v=>$('rule').insertAdjacentHTML('beforeend',`<option value="${esc(v)}">${esc(v+' '+D.rules[v])}</option>`));
used('action').forEach(v=>$('action').insertAdjacentHTML('beforeend',`<option>${esc(v)}</option>`));
function render(){const f=$('rule').value,a=$('action').value,q=$('q').value.toLowerCase();
 const rows=D.rows.filter(r=>(!f||r.rule===f)&&(!a||r.action===a)&&(!q||JSON.stringify(r).toLowerCase().includes(q)));
 $('body').innerHTML=rows.slice(0,LIMIT).map(r=>`<tr>
 <td><span class="chip" title="${esc(D.rules[r.rule])}">${esc(r.rule)}</span></td>
 <td>${esc(r.action)}</td><td>${esc(r.name)}</td><td>${esc(r.resort)}</td>
 <td>${link(r.osm_link,r.osm_key)}</td><td>${link(r.map_link,'map')}</td>
 <td>${esc(r.difficulty_raw)}</td><td>${esc(r.before)}</td>
 <td>${linked(r.after)}</td><td>${linked(r.member_links)}</td></tr>`).join('');
 $('count').textContent=`${rows.length.toLocaleString()} rows`
  +(rows.length>LIMIT?` (showing the first ${LIMIT}; filter to narrow down)`:'');}
for(const id of ['rule','action','q'])$(id).oninput=render;render();
</script></body></html>
"""


def write_review(csv_path: Path, html_path: Path, rows: list[dict], meta: str) -> None:
    """Write the two review files.

    Args:
        csv_path: Where the CSV goes.
        html_path: Where the page goes.
        rows: The review rows of apply_rules.
        meta: Summary line for the top of the page.
    """
    write_csv(csv_path, rows)
    data = {"meta": meta, "rules": {rule: what for rule, (_, what) in RULES.items()}, "rows": rows}
    page = REVIEW_HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    tmp_path(html_path).write_text(page, encoding="utf-8")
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
    for name in ("rows_by_split", "seeds", "fold_sizes", "largest_groups"):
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
    review_files = [folder / f"difficulty_cleaning_review.{kind}" for kind in ("csv", "html")]
    built = read_json(src.with_suffix(".json"))
    for f, step in ((merged, "osm_data/merge_features.py"), (src, "difficulty_model/build_dataset.py")):
        if not f.exists():
            sys.exit(f"Missing {f}. Run {step} first.")
    inputs = {f.stem: file_signature(f) for f in (src, merged)}
    if built is None or built["inputs"].get(merged.stem) != inputs[merged.stem]:
        sys.exit(f"{src.name} was not built from {merged.name} as it is now. Run difficulty_model/build_dataset.py first.")
    if built.get("rules_hash") != build_dataset.rules_hash():
        sys.exit(f"{src.name} was built with other settings or code. Run difficulty_model/build_dataset.py first.")
    rh = rules_hash()
    previous = read_json(manifest_path) or {}
    if (not (args.force or args.report) and all(f.exists() for f in (dst, *review_files))
            and previous.get("inputs") == inputs and previous.get("rules_hash") == rh):
        log.info("%s is up to date (use --force to run again)", dst.name)
        return

    started = now_iso()
    dataset = mc.read_table(src)
    ways = read_ski_ways(merged)
    df, review = apply_rules(dataset, ways[ways["layer"] == "lines"].set_index("osm_key").geometry)
    df = df.join(run_groups.context_features(df[df["status"] != "dropped"]))
    summary = summarize(df, review)
    print_rules(summary)        # before the splits: these counts help to see why there is no split when that fails
    df, summary["splits"] = assign_splits(df)
    print_splits(summary["splits"])
    failures = self_checks(df, len(dataset))
    for f in failures:
        print("SELF-CHECK FAILED:", f)
    if args.report:
        return
    if failures:
        sys.exit("Self-checks failed; nothing written.")

    snapshot = built.get("input_snapshot")
    counts = summary["status_counts"]
    meta = (f"OSM snapshot {snapshot or 'unknown'}. {len(df):,} runs: {counts.get('model', 0):,} to model, "
            f"{counts.get('score_only', 0):,} only scored, {counts.get('dropped', 0):,} dropped. One row per run and rule; "
            f"rules that only set a flag are not listed. Links open the objects on openstreetmap.org.")
    write_review(*review_files, review, meta)
    df.to_csv(tmp_path(dst), index=False)
    finish(tmp_path(dst), dst)
    write_json(manifest_path, {"inputs": inputs, "input_snapshot": snapshot, "rules_hash": rh, "rules": rules(), **summary,
                               "started": started, "finished": now_iso()})
    log.info("done: %s (%s, %d runs)", dst.name, human_size(dst.stat().st_size), len(df))


if __name__ == "__main__":
    main()
