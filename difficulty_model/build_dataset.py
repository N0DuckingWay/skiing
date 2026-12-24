#!/usr/bin/env python3
"""Build the modeling dataset: one row per downhill run, with its OSM rating and every candidate predictor.

Reads <data-dir>/out/ski_nature_merged.gpkg (tags and geometry), ski_elevation.gpkg (the slope
samples) and run_features.gpkg (surroundings, elevation figures, steepness bands); none is
changed. Writes, under <data-dir>/model/:

    difficulty_dataset.csv     one row per downhill run line. The rating as mapped
                               (difficulty_raw), ids and links, what the tags say about the
                               rating and the run's status, every run_features column, and the
                               predictors of model_config.BLOCKS except block G, which
                               clean_dataset.py adds. Read it with model_config.read_table.
    difficulty_dataset.json    inputs, rules hash, runs per rating, groups, untagged runs
    run_sample_features.csv    the figures of sample_features.py for every run, kept because
                               measuring 14 million samples is most of the work
    run_sample_features.json   the elevation file and code they were made with

Four run_features columns get another name here, because a predictor takes theirs: n_samples ->
n_coverage_samples (its own count of samples; n_slope_samples counts the slope samples),
descent_m -> descent_drawn_m (in the direction the run is drawn; descent_m is in skiing
direction), avg_grade_pct -> avg_grade_drawn_pct (between the first point of a run's first part and
the last point of its last one, in the order they are stored; avg_grade_pct does not depend on that
order) and gladed -> gladed_tag (the tag's value; gladed is 0 or 1).

feature_id is the run's permanent id, asked from the PostGIS database. Without the database the
column is empty and a warning is logged; run again with --force to fill it later.

No run is dropped, repaired or judged here, so there is no review output: clean_dataset.py does that.

Typical usage example:

    python difficulty_model/build_dataset.py --data-dir "/path/to/osm_data/data"

--report prints the summary and writes nothing. --force rebuilds the dataset even if it is up to
date; the slope samples are read again only when their file or the code that measures them changed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import elevation  # noqa: E402
import model_config as mc  # noqa: E402
import run_groups  # noqa: E402
import sample_features  # noqa: E402
from common import (  # noqa: E402
    DEFAULT_DATA_DIR,
    connect_ro,
    fid_range,
    finish,
    human_size,
    log,
    now_iso,
    read_json,
    setup_logging,
    tmp_path,
    write_json,
)
from download_dem import is_downhill, osm_key, read_ski_ways, text  # noqa: E402
from load_database import (  # noqa: E402
    DEFAULT_DBNAME,
    ELEVATION_NAME,
    INPUT_NAME,
    RUN_FEATURES_NAME,
    find_tool,
    psql_cmd,
)
from merge_features import GEOD, map_link  # noqa: E402
from run_features import DOWNHILL  # noqa: E402

# Predictor of block F -> the tags that decide it, as columns of the lines layer or keys of other_tags.
TAG_SOURCES = {
    "gladed": ("gladed",),
    "grooming_cat": ("piste_grooming",),
    "lit": ("lit", "piste:lit"),
    "oneway": ("piste_oneway", "oneway"),
    "is_road": ("highway",),
}
RENAMED = {"n_samples": "n_coverage_samples", "descent_m": "descent_drawn_m", "avg_grade_pct": "avg_grade_drawn_pct",
           "gladed": "gladed_tag"}      # run_features column -> its name in the dataset (see the module docstring)
FIRST_COLUMNS = ["osm_key", "feature_id", "name", "resort", "group_id", "lat", "lon", "country", "map_link",
                 "difficulty_raw", "merged_ids", "merged_count", "label_conflict_values", "tag_keys", "lifecycle",
                 "has_label_like_tag"]  # the dataset starts with these; all other columns follow
NO_LABEL = "(no label)"                 # stands for a missing rating in the manifest's counts


def code_md5(*files: str) -> dict[str, str]:
    """The md5 of each code file, by file name."""
    return {Path(f).name: hashlib.md5(Path(f).read_bytes()).hexdigest() for f in files}


def rules() -> dict:
    """The settings, this script and every module that changes the dataset (any edit rebuilds it)."""
    return {"config_hash": mc.config_hash(),
            "code_md5": code_md5(__file__, mc.__file__, sample_features.__file__, run_groups.__file__,
                                 elevation.__file__)}


def rules_hash() -> str:
    """The md5 of rules()."""
    return hashlib.md5(json.dumps(rules(), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- one run at a time

def tag_values(tags: Mapping, row: Mapping, predictor: str) -> list[str]:
    """The values a run has for the tags behind one predictor.

    Args:
        tags: The run's other_tags.
        row: The run's tag columns.
        predictor: A key of TAG_SOURCES.

    Returns:
        The values; empty when the run has none of those tags.
    """
    found = (text(tags.get(key, row.get(key))) for key in TAG_SOURCES[predictor])
    return [value for value in found if value]


def tag_features(tags: Mapping, row: Mapping) -> dict:
    """Turn a run's tags into predictors and into notes for the cleaning step.

    Args:
        tags: The run's other_tags, key to value.
        row: The run's tag columns piste_grooming, gladed, piste_oneway and highway (None or
            NaN when missing).

    Returns:
        Block F: gladed, lit, oneway and is_road (1 when any of their TAG_SOURCES has a value
        other than NO_VALUES, so a run without the tag gets 0) and grooming_cat (one of
        GROOMING_TYPES, "other", or "untagged"). And for cleaning: lifecycle (the first tag
        that says the run is not in use, such as "piste:abandoned", or None) and
        has_label_like_tag (1 when another tag's key looks like a rating).
    """
    def applies(value: str | None) -> bool:
        return value is not None and value not in mc.NO_VALUES

    values = {predictor: tag_values(tags, row, predictor) for predictor in TAG_SOURCES}
    grooming = next(iter(values.pop("grooming_cat")), "untagged")
    lifecycle_keys = [key for p in mc.LIFECYCLE_PREFIXES for key in (p, f"piste:{p}", f"{p}:piste:type")]
    return {
        **{predictor: int(any(map(applies, found))) for predictor, found in values.items()},
        "grooming_cat": grooming if grooming in (*mc.GROOMING_TYPES, "untagged") else "other",
        "lifecycle": next((key for key in lifecycle_keys if applies(tags.get(key))), None),
        "has_label_like_tag": int(any(re.search(mc.LABEL_KEY_PATTERN, key) for key in tags)),
    }


def derived_features(row: Mapping) -> dict:
    """Work out the predictors that combine a run's run_features columns.

    Args:
        row: The run's run_features row, with that file's own column names, and n_parts (NaN for a
            run without samples).

    Returns:
        vertical_m; descent_m and ascent_share (climb as a share of climb plus descent, 0 when
        there is neither), both in skiing direction: the larger of the stored ascent and
        descent is the descent, since they are swapped for a run drawn uphill; avg_grade_pct,
        the stored value for a run of one part or without samples. For a run of several parts
        that value depends on the order in which they are stored, so there it is the descent less
        the climb, both in skiing direction, as a percentage of length_m: the length that the
        stored value divides by too, but rounded to 0.1 m;
        forest_total_pct; northness and eastness of the main aspect (1 = faces that way, -1 =
        faces away, NaN without an aspect); dem_coarse (1 when some heights are from 10 m or
        30 m data).
    """
    ascent, descent = sorted((row["ascent_m"], row["descent_m"]))
    aspect = math.radians(row["aspect_main_deg"])
    return {
        "vertical_m": row["ele_max"] - row["ele_min"],
        "descent_m": descent,
        "ascent_share": ascent / (ascent + descent) if ascent + descent else 0.0,
        "avg_grade_pct": 100 * (descent - ascent) / row["length_m"] if row["n_parts"] > 1 else row["avg_grade_pct"],
        "forest_total_pct": row["forest_inside_pct"] + row["forest_near_pct"],
        "northness": math.cos(aspect),
        "eastness": math.sin(aspect),
        "dem_coarse": int("coarse" in (text(row["elevation_flags"]) or "").split(";")),
    }


def shape_features(geom: shapely.LineString | shapely.MultiLineString, length_m: float) -> dict:
    """Describe where a run is and how much it winds.

    The parts of a run made of several pieces are stored in any order, so its first and last
    point can lie side by side in its middle. Its start and end are therefore the two part
    ends that lie farthest apart (for a run of one part, simply its two ends).

    Args:
        geom: The run line in EPSG:4326.
        length_m: Its length.

    Returns:
        sinuosity: length over the straight distance from start to end, NaN for a closed or
        nearly closed loop (CLOSED_LOOP_GAP_M, CLOSED_LOOP_RATIO). lat, lon: the point halfway
        along. map_link: the run on openstreetmap.org. points: a (3, 2) array with the
        longitude and latitude of start, middle and end, for run_groups.assign_groups.
    """
    parts = shapely.get_parts(geom)
    ends = shapely.get_coordinates([shapely.get_point(parts, 0), shapely.get_point(parts, -1)])
    a, b = np.triu_indices(len(ends), 1)
    apart = GEOD.inv(*ends[a].T, *ends[b].T)[2]
    farthest = apart.argmax()
    gap = float(apart[farthest])
    loop = gap < mc.CLOSED_LOOP_GAP_M and length_m >= mc.CLOSED_LOOP_RATIO * gap
    middle = shapely.get_coordinates(shapely.line_interpolate_point(geom, 0.5, normalized=True))[0]
    return {
        "sinuosity": math.nan if loop else length_m / gap,
        "lat": float(middle[1]), "lon": float(middle[0]), "map_link": map_link(geom),
        "points": np.array([ends[a[farthest]], middle, ends[b[farthest]]]),
    }


def country_of(vertical_datum: str, lat: float, lon: float) -> str:
    """Tell which country a run is in.

    The height data settles it nearly everywhere. Where a Canadian run is measured on US data
    (Grouse Mountain, Cypress), its place does.

    Args:
        vertical_datum: The run's height datums, joined with ";".
        lat: Latitude of the run's middle.
        lon: Longitude of the run's middle.

    Returns:
        "CA" or "US".
    """
    canadian = mc.CANADA_DATUM in (text(vertical_datum) or "") or (lat > mc.CANADA_MIN_LAT and lon > mc.CANADA_MIN_LON)
    return "CA" if canadian else "US"


def name_keywords(name: str | None) -> dict[str, int]:
    """Look for telling words in a run's name (block X2).

    Args:
        name: The run's name, or None / NaN.

    Returns:
        A 0/1 flag for each key of NAME_KEYWORDS: whether the name has one of its words as a
        whole word, in upper or lower case.
    """
    words = set(re.findall(r"\w+", (text(name) or "").lower()))
    return {flag: int(not words.isdisjoint(wanted)) for flag, wanted in mc.NAME_KEYWORDS.items()}


def label_conflict(merge_conflicts: str | None) -> str | None:
    """The ratings of the pieces a run was merged from, when they disagreed.

    Args:
        merge_conflicts: The run's merge_conflicts (JSON from merge_features.py), or None / NaN.

    Returns:
        The values joined with ";", as mapped, or None when the pieces agreed.
    """
    conflict = json.loads(text(merge_conflicts) or "{}").get("piste:difficulty")
    return ";".join(conflict["values"]) if conflict else None


# ---------------------------------------------------------------- reading

def check_inputs(run_features_json: dict, elevation_sig: dict, merged_sig: dict) -> None:
    """Stop if run_features.gpkg was not made from the other two files as they are now.

    Args:
        run_features_json: Contents of run_features.json ({} if it is missing).
        elevation_sig: file_signature of ski_elevation.gpkg.
        merged_sig: file_signature of ski_nature_merged.gpkg.

    Raises:
        SystemExit: If a recorded signature differs, naming the file and what to run.
    """
    for key, name, signature in (("input", INPUT_NAME, merged_sig), ("elevation", ELEVATION_NAME, elevation_sig)):
        if run_features_json.get(key) != signature:
            sys.exit(f"{RUN_FEATURES_NAME} was built from a different {name}. Run osm_data/run_features.py first.")


def read_run_features(gpkg: Path) -> pd.DataFrame:
    """Read the run lines of run_features.gpkg.

    Args:
        gpkg: Path to run_features.gpkg.

    Returns:
        The rows of kind "run", with every column.

    Raises:
        SystemExit: If the steepness bands are missing, because an older elevation.py wrote them.
    """
    df = pyogrio.read_dataframe(gpkg, layer="run_features", where="kind = 'run'", read_geometry=False)
    missing = [c for c in elevation.BAND_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"{gpkg.name} has no {', '.join(missing)}. Run osm_data/elevation.py first, "
                 "then osm_data/run_features.py.")
    return df


def read_run_lines(gpkg: Path) -> pd.DataFrame:
    """Read the geometry and tags of every downhill line.

    Args:
        gpkg: Path to ski_nature_merged.gpkg.

    Returns:
        One row per line: osm_key, aerialway, geometry (EPSG:4326), the columns
        piste_difficulty, piste_grooming, piste_oneway, highway, merged_ids, merged_count and
        merge_conflicts as stored, and tags (other_tags as a dict).
    """
    ways = read_ski_ways(gpkg)
    lines = ways[(ways["layer"] == "lines") & ways["piste_type"].map(is_downhill)]
    # other_tags is JSON5 (single quotes); SQLite's json() rewrites it as standard JSON.
    query = ("SELECT osm_id, piste_difficulty, piste_grooming, piste_oneway, highway, merged_ids, merged_count, "
             f"merge_conflicts, json(other_tags) AS other_tags FROM lines WHERE {DOWNHILL}")
    with closing(connect_ro(gpkg)) as con:
        rows = pd.read_sql_query(query, con)
    rows["osm_key"] = [osm_key("lines", osm_id) for osm_id in rows["osm_id"]]
    rows["tags"] = [json.loads(text(tags) or "{}") for tags in rows["other_tags"]]
    return pd.DataFrame(lines[["osm_key", "aerialway", "geometry"]]).merge(
        rows.drop(columns=["osm_id", "other_tags"]), on="osm_key", how="left")


def iter_run_samples(gpkg: Path, chunk_rows: int = 1_000_000) -> Iterator[tuple]:
    """Read the slope samples of every run line, one run at a time.

    way_samples is read in blocks of rows, because all of it takes gigabytes. The samples of a
    way follow each other in the file; a run that continues in the next block is kept back
    until it is complete.

    Args:
        gpkg: Path to ski_elevation.gpkg.
        chunk_rows: Rows of the file read at a time.

    Yields:
        (osm_key, part, dist_m, slope, along, cross) per run: its key, then one array per
        argument of sample_features.run_sample_features, in stored order.
    """
    columns = ["part", "dist_m", "slope_deg", "along_deg", "cross_deg"]
    query = (f"SELECT osm_key, {', '.join(columns)} FROM way_samples "
             "WHERE fid BETWEEN ? AND ? AND kind = 'run' ORDER BY fid")
    first, last = fid_range(gpkg, "way_samples")
    if first is None:
        return
    held = []           # the last run read so far, which may go on in the next block
    with closing(connect_ro(gpkg)) as con:
        for start in range(first, last + 1, chunk_rows):
            rows = pd.concat([*held, pd.read_sql_query(query, con, params=(start, start + chunk_rows - 1),
                                                       dtype=dict.fromkeys(columns[1:], float))])
            runs = [run for _, run in rows.groupby((rows["osm_key"] != rows["osm_key"].shift()).cumsum())]
            held = runs[-1:]
            for run in runs[:-1]:
                yield run["osm_key"].iloc[0], *(run[c].to_numpy() for c in columns)
    for run in held:
        yield run["osm_key"].iloc[0], *(run[c].to_numpy() for c in columns)


def sample_table(gpkg: Path, cache: Path, key: dict) -> tuple[pd.DataFrame, bool]:
    """Get the figures of sample_features.py for every run, from the cache if it is current.

    Args:
        gpkg: Path to ski_elevation.gpkg.
        cache: run_sample_features.csv; the .json beside it says what it was made with.
        key: What the figures depend on now (see main).

    Returns:
        A (table, cached) tuple: osm_key and SAMPLE_FEATURE_COLUMNS, one row per run, and
        whether they came from the cache.
    """
    if cache.exists() and read_json(cache.with_suffix(".json")) == key:
        log.info("using %s", cache.name)
        # Without round_trip the last digit of some numbers changes, and with it every later file.
        return pd.read_csv(cache, float_precision="round_trip"), True
    log.info("reading the slope samples")
    rows = []
    for run_key, *samples in iter_run_samples(gpkg):
        rows.append({"osm_key": run_key} | sample_features.run_sample_features(*samples))
        if len(rows) % 5000 == 0:
            log.info("  %d runs", len(rows))
    return pd.DataFrame(rows, columns=["osm_key", *sample_features.SAMPLE_FEATURE_COLUMNS]), False


def read_feature_ids() -> dict[str, str] | None:
    """Ask the database for the permanent id of every run.

    Returns:
        osm_key to feature_id, or None (with a warning) when PostgreSQL is not installed, not
        running, or has no ski data.
    """
    query = "COPY (SELECT 'w' || osm_id, feature_id FROM ski.runs) TO STDOUT WITH (FORMAT csv)"
    try:
        command = psql_cmd(find_tool("psql"), DEFAULT_DBNAME)
    except SystemExit as not_found:
        problem = str(not_found)
    else:
        result = subprocess.run([*command, "--no-password", "-c", query], capture_output=True, text=True,
                                env={"PGCONNECT_TIMEOUT": "10"} | os.environ)
        if result.returncode == 0:
            return dict(csv.reader(io.StringIO(result.stdout)))
        problem = result.stderr.strip()
    log.warning("feature_id stays empty (--force fills it later), the database can't be read: %s", problem)
    return None


# ---------------------------------------------------------------- the dataset

def build_table(lines: pd.DataFrame, features: pd.DataFrame, samples: pd.DataFrame,
                feature_ids: dict[str, str]) -> tuple[pd.DataFrame, dict, dict]:
    """Join everything known about the runs into one table.

    Args:
        lines: Output of read_run_lines.
        features: Output of read_run_features.
        samples: Output of sample_table.
        feature_ids: osm_key to feature_id; runs that are not in it get none.

    Returns:
        A (table, groups, untagged) tuple. table has the columns of difficulty_dataset.csv plus
        aerialway and the chk_ bands, which only self_checks needs. groups is the summary of
        run_groups.assign_groups. untagged counts, for each key of TAG_SOURCES, the runs
        without any of its tags.
    """
    rows, points, untagged = [], [], dict.fromkeys(TAG_SOURCES, 0)
    known = lines.merge(features, on="osm_key", how="left").merge(samples[["osm_key", "n_parts"]], on="osm_key", how="left")
    for run in known.to_dict("records"):
        shape = shape_features(run["geometry"], run["length_m"])
        points.append(shape.pop("points"))
        for predictor in TAG_SOURCES:
            untagged[predictor] += not tag_values(run["tags"], run, predictor)
        rows.append({
            **{c: run[c] for c in ("osm_key", "merged_ids", "merged_count", "aerialway")},
            "difficulty_raw": run["piste_difficulty"],
            "label_conflict_values": label_conflict(run["merge_conflicts"]),
            "tag_keys": ";".join(run["tags"]),
            "country": country_of(run["vertical_datum"], shape["lat"], shape["lon"]),
            **shape, **tag_features(run["tags"], run), **derived_features(run), **name_keywords(run["name"]),
        })
    df = (pd.DataFrame(rows)
          .merge(features.rename(columns=RENAMED), on="osm_key", how="left")
          .merge(samples, on="osm_key", how="left"))
    group, groups = run_groups.assign_groups(np.concatenate(points), np.repeat(np.arange(len(rows)), 3), df["resort"])
    df = df.assign(feature_id=df["osm_key"].map(feature_ids), group_id=[f"g{g}" for g in group])
    return df[FIRST_COLUMNS + [c for c in df if c not in FIRST_COLUMNS]], groups, untagged


def self_checks(df: pd.DataFrame, n_runs: int) -> list[str]:
    """Check the table before anything is written.

    Args:
        df: The table from build_table.
        n_runs: Number of run lines in run_features.gpkg.

    Returns:
        Failure messages (empty if all is well).
    """
    fails = []

    def fail(bad: pd.Series, what: str) -> None:
        if bad.any():
            fails.append(f"{bad.sum():,} runs with {what}, e.g. {df.loc[bad.idxmax(), 'osm_key']}")

    if len(df) != n_runs:
        fails.append(f"{len(df):,} rows for {n_runs:,} runs")
    fail(df["osm_key"].duplicated(), "a repeated osm_key")
    fail(df["aerialway"].notna(), "an aerialway value (a lift can't be a run)")
    fail(df["group_id"].isna(), "no group_id")
    for c in df.columns[df.columns.str.endswith("_pct") & ~df.columns.str.contains("_grade_")]:      # grades can exceed 100%
        fail((df[c] < -mc.SHARE_SLACK_PCT) | (df[c] > 100 + mc.SHARE_SLACK_PCT), f"{c} outside 0..100")
    off = []
    for c in elevation.BAND_COLUMNS:
        ours, stored = df[f"chk_{c}"], df[c]
        gap = (ours - stored).abs().fillna(np.inf).mask(ours.isna() & stored.isna(), 0)     # inf: only one is missing
        if gap.median() >= mc.BAND_GAP_MEDIAN_PCT or (gap > mc.BAND_GAP_PCT).mean() >= mc.BAND_GAP_SHARE:
            off.append(c)
    if off:
        fails.append(f"steepness bands of {RUN_FEATURES_NAME} differ from those of the slope samples: {', '.join(off)}")
    return fails


def main(argv: list[str] | None = None) -> None:
    """Build the dataset from the command line (options in the module docstring).

    Args:
        argv: The command-line arguments; None takes those of the process.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="rebuild even if the dataset is up to date")
    ap.add_argument("--report", action="store_true", help="print the summary; write nothing")
    args = ap.parse_args(argv)
    setup_logging()

    data = args.data_dir.resolve()
    merged, elev, features_path = (data / "out" / name for name in (INPUT_NAME, ELEVATION_NAME, RUN_FEATURES_NAME))
    for f, step in ((merged, "merge_features.py"), (elev, "elevation.py"), (features_path, "run_features.py")):
        if not f.exists():
            sys.exit(f"Missing {f}. Run osm_data/{step} first.")
    dst = mc.model_dir(data) / "difficulty_dataset.csv"
    manifest_path = dst.with_suffix(".json")
    inputs = {f.stem: elevation.file_signature(f) for f in (merged, elev, features_path)}
    rh = rules_hash()
    previous = read_json(manifest_path) or {}
    if (not (args.force or args.report) and dst.exists()
            and previous.get("inputs") == inputs and previous.get("rules_hash") == rh):
        log.info("%s is up to date (use --force to rebuild)", dst.name)
        return

    started = now_iso()
    built_from = read_json(features_path.with_suffix(".json")) or {}
    check_inputs(built_from, inputs[elev.stem], inputs[merged.stem])
    features = read_run_features(features_path)
    lines = read_run_lines(merged)
    cache = dst.with_name("run_sample_features.csv")
    cache_key = {"elevation": inputs[elev.stem],
                 **code_md5(sample_features.__file__, mc.__file__, elevation.__file__)}
    samples, cached = sample_table(elev, cache, cache_key)
    feature_ids = read_feature_ids()
    df, groups, untagged = build_table(lines, features, samples, feature_ids or {})

    summary = {"rows": len(df),
               "rows_by_raw_label": df["difficulty_raw"].fillna(NO_LABEL).value_counts().to_dict(),
               "groups": groups, "untagged_counts": untagged,
               "feature_ids_attached": feature_ids is not None, "without_feature_id": int(df["feature_id"].isna().sum())}
    print(json.dumps(summary, indent=2))
    failures = self_checks(df, len(features))
    for f in failures:
        print("SELF-CHECK FAILED:", f)
    if args.report:
        return
    if failures:
        sys.exit("Self-checks failed; nothing written.")

    dst.parent.mkdir(exist_ok=True)
    df = df.drop(columns=["aerialway", *(f"chk_{c}" for c in elevation.BAND_COLUMNS)])
    for table, path in (*([] if cached else [(samples, cache)]), (df, dst)):
        table.to_csv(tmp_path(path), index=False)
        finish(tmp_path(path), path)
    if not cached:
        write_json(cache.with_suffix(".json"), cache_key)
    write_json(manifest_path, {"inputs": inputs, "input_snapshot": built_from.get("input_snapshot"), "rules_hash": rh,
                               "rules": rules(), **summary, "started": started, "finished": now_iso()})
    log.info("done: %s (%s, %d runs)", dst.name, human_size(dst.stat().st_size), len(df))


if __name__ == "__main__":
    main()
