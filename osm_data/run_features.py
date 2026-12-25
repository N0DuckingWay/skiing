#!/usr/bin/env python3
"""Measure what every downhill run is inside of and near: forest, rock, streams, lifts, ...

Reads <data-dir>/out/ski_nature_merged.gpkg and <data-dir>/out/ski_elevation.gpkg
(neither is changed) and writes, under <data-dir>/out/:

    run_features.gpkg         layer run_features: one row per downhill run (run lines,
                              run route relations and run areas; no geometry), keyed by
                              layer + osm_key like way_elevation. For each feature type
                              the share of the run inside it (<type>_inside_pct) and near
                              it (<type>_near_pct), unmapped_pct, whether it is mapped as
                              a line or as an area (mapped_as), and its elevation figures
                              copied from way_elevation, with its share in each steepness
                              band (of the length of a line, of the ground or the path of
                              an area).
                              layer run_feature_links: one row per run, feature type and
                              OSM feature: how much of the run is inside or near that
                              feature (metres for lines, square metres for areas).
    run_features.json         inputs, rules hash, counts, calibration histograms
    run_features_review.csv   one row per run: largest shares, linked features with
                              openstreetmap.org links, and flags for suspicious results
    run_features_review.html  the same, filterable

Definitions (calibration in osm_data/README.md):
    inside    more than EDGE_M (5 m) inside the dissolved polygons of a type. Run
              centerlines traced along a treeline land a few metres either side of the
              forest edge, so the first 5 m inside an edge are too uncertain to count.
    near      within NEAR_M (30 m) of a feature of the type and not inside it. 30 m is
              half a median run (17 m) plus the edge noise plus a margin: a feature that
              near is at the run's edge or just beyond it.
    shares    run lines are sampled every STEP_M (2 m) in their local UTM zone and each
              sample stands for its own stretch of length; run areas are measured
              exactly by overlay (share of the area). For each type inside + near <= 100;
              across types shares overlap (inside forest and near a stream at once).

Typical usage example:

    python osm_data/run_features.py --data-dir "/path/to/osm_data/data"

--report prints the summary and calibration and writes nothing (with --bbox, only the
runs in that box). --force rebuilds even if up to date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from common import (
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
from download_dem import osm_key, read_ski_ways
from elevation import BAND_COLUMNS, file_signature, transformer, utm_epsg
from load_database import ELEVATION_NAME, LIFT_TYPES
from merge_features import map_link, osm_link, write_csv

# ---------------------------------------------------------------- rules

EDGE_M = 5.0              # boundary noise: the first 5 m inside a polygon count as near, not inside
NEAR_M = 30.0             # near = within this distance of a feature (and not inside it)
STEP_M = 2.0              # run lines are sampled this often
CELL_DEG = 0.1            # runs are handled in batches by the 0.1-degree cell of their centre
CLIP_MARGIN_M = 200.0     # features are clipped this far around a cell's runs (far from any sample)
RUN_KINDS = {"run", "run_route", "run_area"}
CALIB_BINS_M = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150]
CALIB_EVERY = 5           # calibration uses every 5th line sample
FOREST_FLAG_INSIDE = 80.0  # review flag: this much inside forest but not tagged gladed
GLADED_FLAG_FOREST = 20.0  # review flag: tagged gladed but less forest (inside + near) than this

WATERWAYS = ("stream", "river", "ditch", "canal", "flowline", "rapids")
ROADS = ("track", "path", "footway", "service")


def tag_in(column: str, values) -> str:
    """SQL condition: a tag column holds one of `values`, alone or in a ``a;b`` list.

    OSM lists several values with ";" and merge_features.py joins differing values of
    merged pieces the same way (``wood;scrub``), so a plain ``=`` misses them; a few
    mappers use commas (``trees, grass``), so "," separates too. Each value must match
    one whole list entry (spaces ignored, case kept, as in download_dem.is_downhill):
    ``wood`` matches ``wood;scrub`` but not ``woodland``, and ``_`` is literal (instr,
    not LIKE, whose ``_`` is a wildcard). NULL stays NULL (no match).

    Args:
        column: Column name (GDAL spelling, such as piste_type).
        values: The accepted values.

    Returns:
        The condition, for SQLite.
    """
    entries = f"';' || replace(replace(\"{column}\", ' ', ''), ',', ';') || ';'"
    return "(" + " OR ".join(f"instr({entries}, ';{v};') > 0" for v in values) + ")"


def tag_has(column: str, value: str) -> str:
    """SQL condition: a tag column holds `value` (see tag_in)."""
    return tag_in(column, (value,))


# Same runs as download_dem.is_downhill ("downhill;sled" counts).
DOWNHILL = tag_has("piste_type", "downhill")


@dataclass(frozen=True)
class FeatureType:
    """One kind of feature runs are measured against.

    Attributes:
        name: Column prefix, such as "forest".
        area: Layer -> SQL condition for polygons a run can be inside of (they also count
            for near).
        near: Layer -> SQL condition for features that only count for near (lines and
            points, which a run can't be inside of).
        cover: Whether it is land cover (counts against unmapped_pct).
    """

    name: str
    area: dict = field(default_factory=dict)
    near: dict = field(default_factory=dict)
    cover: bool = False


TYPES = [
    FeatureType("forest",
                area={"multipolygons": f"{tag_has('natural', 'wood')} OR {tag_has('landuse', 'forest')} "
                                       f"OR {tag_has('landcover', 'trees')}"},
                near={"lines": tag_has("natural", "tree_row"), "points": tag_has("natural", "tree")}, cover=True),
    FeatureType("scrub",
                area={"multipolygons": f"{tag_in('natural', ('scrub', 'heath', 'shrubbery'))} "
                                       f"OR {tag_in('landcover', ('scrub', 'shrubs', 'shrubbery'))}"}, cover=True),
    FeatureType("grassland",
                area={"multipolygons": f"{tag_in('landuse', ('grass', 'meadow'))} "
                                       f"OR {tag_in('natural', ('grassland', 'grass', 'fell', 'tundra'))} "
                                       f"OR {tag_has('landcover', 'grass')}"}, cover=True),
    FeatureType("rock",
                area={"multipolygons": tag_in("natural", ("bare_rock", "scree", "rock", "stone", "shingle",
                                                          "blockfield"))}, cover=True),
    FeatureType("glacier", area={"multipolygons": tag_has("natural", "glacier")}, cover=True),
    FeatureType("wetland", area={"multipolygons": tag_has("natural", "wetland")}, cover=True),
    FeatureType("ski_area", area={"multipolygons": tag_has("landuse", "winter_sports")}),
    FeatureType("terrain_park", area={"multipolygons": tag_has("piste_type", "snow_park")},
                near={"lines": tag_has("piste_type", "snow_park")}),
    # Cliff faces and water bodies mapped as polygons can be skied across, so they count
    # for inside like land cover; cliff lines/points and waterway lines count for near only.
    FeatureType("cliff", area={"multipolygons": tag_has("natural", "cliff")},
                near={"lines": tag_has("natural", "cliff"), "points": tag_has("natural", "cliff")}, cover=True),
    FeatureType("water", area={"multipolygons": tag_has("natural", "water")},
                near={"lines": tag_in("waterway", WATERWAYS)}, cover=True),
    FeatureType("lift", near={"lines": tag_in("aerialway", LIFT_TYPES)}),
    # Run lines are measured against other run lines, run areas against other run areas
    # (run areas and centerlines are kept apart).
    FeatureType("other_run", near={"lines": DOWNHILL, "multipolygons": DOWNHILL}),
    FeatureType("road_path", near={"lines": tag_in("highway", ROADS)}),
]
TYPE_BY_NAME = {t.name: t for t in TYPES}
FEATURE_LAYERS = ["multipolygons", "lines", "points"]
# Which layer of other runs each kind of run is compared with.
OTHER_RUN_LAYER = {"length": "lines", "area": "multipolygons"}

# Columns copied from way_elevation. mapped_as stands beside kind in the table and flags is renamed elevation_flags.
ELEVATION_COLUMNS = ["mapped_as", "ele_start", "ele_end", "ele_min", "ele_max", "ele_mean", "drop_m", "ascent_m", "descent_m",
                     "length_3d_m", "avg_grade_pct", "max_grade_pct", "p90_grade_pct", "slope_mean_deg",
                     "slope_p90_deg", "slope_max_deg", "cross_p90_deg", "aspect_main_deg", "aspect_main",
                     "aspect_spread", "dem_source", "dem_res_m", "share_1m", "vertical_datum", "path_length_m",
                     *BAND_COLUMNS, "flags"]


def rules() -> dict:
    """Every setting that changes the output, plus this script's md5 (any edit rebuilds)."""
    return {
        "edge_m": EDGE_M, "near_m": NEAR_M, "step_m": STEP_M, "cell_deg": CELL_DEG,
        "clip_margin_m": CLIP_MARGIN_M, "run_kinds": sorted(RUN_KINDS),
        "types": {t.name: {"area": t.area, "near": t.near, "cover": t.cover} for t in TYPES},
        "script_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
    }


def rules_hash() -> str:
    return hashlib.md5(json.dumps(rules(), sort_keys=True).encode()).hexdigest()


def flag_column(ftype: str, role: str) -> str:
    """Name of the 0/1 column that marks features of a type and role ("area" or "near")."""
    return f"{ftype}__{role}"


def inside_types() -> list[str]:
    """Types a run can be inside of (they have area sources)."""
    return [t.name for t in TYPES if t.area]


# ---------------------------------------------------------------- reading

def check_elevation_columns(elevation: pd.DataFrame) -> None:
    """Stop if the elevation table was written by an older elevation.py that lacks some columns.

    Args:
        elevation: The way_elevation table.

    Raises:
        SystemExit: If any of ELEVATION_COLUMNS is missing, naming the missing ones.
    """
    missing = [c for c in ELEVATION_COLUMNS if c not in elevation.columns]
    if missing:
        sys.exit(f"{ELEVATION_NAME} has no {', '.join(missing)}. Run osm_data/elevation.py first.")


def read_runs(src: Path, elevation: pd.DataFrame) -> gpd.GeoDataFrame:
    """Read every downhill run (lines, route relations, areas) with its elevation row.

    Args:
        src: ski_nature_merged.gpkg.
        elevation: The way_elevation table.

    Returns:
        A GeoDataFrame (EPSG:4326) with columns layer, osm_key, kind, measure ("length"
        or "area"), name, gladed and the way_elevation columns, one row per run.

    Raises:
        SystemExit: If the way_elevation table lacks a column (see check_elevation_columns).
    """
    check_elevation_columns(elevation)
    ways = read_ski_ways(src)
    runs = ways[ways["kind"].isin(RUN_KINDS)].reset_index(drop=True)
    runs["measure"] = np.where(runs["kind"] == "run_area", "area", "length")
    gladed = {}
    for layer in ("lines", "multipolygons"):
        cols = ["osm_id", "gladed"] + (["osm_way_id"] if layer == "multipolygons" else [])
        df = pyogrio.read_dataframe(src, layer=layer, where=f"gladed IS NOT NULL AND {DOWNHILL}",
                                    columns=cols, read_geometry=False)
        for r in df.to_dict("records"):
            gladed[(layer, osm_key(layer, r.get("osm_id"), r.get("osm_way_id")))] = r["gladed"]
    runs["gladed"] = [gladed.get((a, b)) for a, b in zip(runs["layer"], runs["osm_key"])]
    keep = ["layer", "osm_key", "resort", "length_2d_m", "area_m2"] + ELEVATION_COLUMNS
    runs = runs.merge(elevation[keep], on=["layer", "osm_key"], how="left", validate="one_to_one")
    return gpd.GeoDataFrame(runs, geometry="geometry", crs=4326)


def feature_sql(layer: str, bbox: tuple[float, float, float, float]) -> str | None:
    """SQL that reads the features of one layer inside a box, with one 0/1 column per type and role.

    The GeoPackage's R-tree finds the rows in the box; the CASE columns say which
    feature types (and roles) each row belongs to.

    Args:
        layer: GeoPackage layer.
        bbox: (min lon, min lat, max lon, max lat).

    Returns:
        The SQL, or None if no type reads this layer.
    """
    conds = {flag_column(t.name, role): getattr(t, role)[layer]
             for t in TYPES for role in ("area", "near") if layer in getattr(t, role)}
    if not conds:
        return None
    ids = "osm_id, osm_way_id" if layer == "multipolygons" else "osm_id"
    flags = ", ".join(f'CASE WHEN ({c}) THEN 1 ELSE 0 END AS "{name}"' for name, c in conds.items())
    x0, y0, x1, y1 = bbox
    return (f'SELECT geom, {ids}, {flags} FROM "{layer}" '
            f"WHERE fid IN (SELECT id FROM rtree_{layer}_geom WHERE maxx >= {x0} AND minx <= {x1} "
            f"AND maxy >= {y0} AND miny <= {y1}) AND (" + " OR ".join(f"({c})" for c in conds.values()) + ")")


def feature_key(layer: str, row) -> str:
    """The OSM object a feature row stands for ("n1", "w2", "r3")."""
    if layer == "points":
        return "n" + str(row["osm_id"]).split(".")[0]
    return osm_key(layer, row.get("osm_id"), row.get("osm_way_id"))


def all_flag_columns() -> list[str]:
    return [flag_column(t.name, role) for t in TYPES for role in ("area", "near") if getattr(t, role)]


def read_features(src: Path, bbox: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Read every feature of every type inside a box.

    Args:
        src: ski_nature_merged.gpkg.
        bbox: (min lon, min lat, max lon, max lat).

    Returns:
        A GeoDataFrame (EPSG:4326) with columns key, layer, one 0/1 column per type and
        role (all_flag_columns), and geometry.
    """
    frames = []
    for layer in FEATURE_LAYERS:
        sql = feature_sql(layer, bbox)
        if sql is None:
            continue
        df = pyogrio.read_dataframe(src, sql=sql)
        df = df[df.geometry.notna() & ~df.geometry.is_empty]
        if df.empty:
            continue
        rows = df.drop(columns="geometry").to_dict("records")
        out = pd.DataFrame({"key": [feature_key(layer, r) for r in rows], "layer": layer})
        for c in all_flag_columns():
            out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int).to_numpy() if c in df else 0
        frames.append(gpd.GeoDataFrame(out, geometry=df.geometry.values, crs=4326))
    if not frames:
        return empty_features(4326)
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=4326)


def empty_features(crs) -> gpd.GeoDataFrame:
    """A feature table with no rows (same columns as read_features)."""
    cols = {"key": pd.Series(dtype=str), "layer": pd.Series(dtype=str)}
    cols |= {c: pd.Series(dtype=int) for c in all_flag_columns()}
    return gpd.GeoDataFrame(cols, geometry=gpd.GeoSeries([], crs=crs), crs=crs)


# ---------------------------------------------------------------- measuring

def sample_line(geom, step: float = STEP_M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a (Multi)LineString every `step` metres.

    Each part is cut into pieces of `step` metres (the last one shorter); a sample sits
    in the middle of each piece and carries that piece's length as its weight.

    Args:
        geom: A LineString or MultiLineString in a metric CRS.
        step: Spacing in metres.

    Returns:
        (x, y, weight) arrays. The weights add up to the line's length.
    """
    xs, ys, ws = [], [], []
    for part in shapely.get_parts(geom):
        length = part.length
        if length <= 0:
            continue
        start = np.arange(0.0, length, step)
        end = np.minimum(start + step, length)
        pts = shapely.line_interpolate_point(part, (start + end) / 2)
        xy = shapely.get_coordinates(pts)
        xs.append(xy[:, 0])
        ys.append(xy[:, 1])
        ws.append(end - start)
    if not xs:
        return np.empty(0), np.empty(0), np.empty(0)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def valid(geoms: np.ndarray) -> np.ndarray:
    """The geometries, with invalid ones repaired (make_valid only where needed)."""
    geoms = np.asarray(geoms, dtype=object).copy()
    bad = ~shapely.is_valid(geoms)
    if bad.any():
        geoms[bad] = shapely.make_valid(geoms[bad])
    return geoms


def dissolve(geoms) -> object | None:
    """Union polygons into one (Multi)Polygon; None if there are no polygon parts."""
    if len(geoms) == 0:
        return None
    return polygonal(shapely.union_all(np.asarray(geoms, dtype=object)))


@dataclass
class CellResult:
    """What one batch of runs measured.

    Attributes:
        total: Per run, the length (m) or area (m²) measured.
        n_samples: Per run, the number of samples (0 for areas).
        inside: Type -> per-run amount inside (m or m²).
        near: Type -> per-run amount near.
        covered: Per run, the amount inside any land-cover polygon (no edge allowance).
        links: Rows (run, type, feature_key, inside, near), run = row in the batch.
        calib: Calibration counts for forest (see calibrate).
        widths: 2A/P width of each run area (m).
    """

    total: np.ndarray
    n_samples: np.ndarray
    inside: dict
    near: dict
    covered: np.ndarray
    links: list
    calib: dict
    widths: list


def type_features(feats: gpd.GeoDataFrame, ftype: FeatureType, measure: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The features of one type that runs of one measure are compared with.

    Args:
        feats: The batch's features (metric CRS).
        ftype: The feature type.
        measure: "length" (run lines) or "area" (run areas).

    Returns:
        (geoms, keys, is_area): geometries, OSM keys and whether each is an area source.
    """
    area_col, near_col = flag_column(ftype.name, "area"), flag_column(ftype.name, "near")
    is_area = feats[area_col].to_numpy() == 1 if area_col in feats else np.zeros(len(feats), bool)
    is_near = feats[near_col].to_numpy() == 1 if near_col in feats else np.zeros(len(feats), bool)
    use = is_area | is_near
    if ftype.name == "other_run":
        use &= (feats["layer"] == OTHER_RUN_LAYER[measure]).to_numpy()
    return feats.geometry.to_numpy()[use], feats["key"].to_numpy()[use], is_area[use]


def contained_pairs(run_geoms: np.ndarray, feat_geoms: np.ndarray) -> set[tuple[int, int]]:
    """(run, feature) pairs where the feature lies within EDGE_M of the run all along.

    Such a feature is a piece of the run itself (a short duplicate, a run route's own
    member way) rather than another run beside it.

    Args:
        run_geoms: Run geometries (metric CRS).
        feat_geoms: Feature geometries.

    Returns:
        The pairs, as (run index, feature index).
    """
    if not len(run_geoms) or not len(feat_geoms):
        return set()
    r, f = shapely.STRtree(feat_geoms).query(shapely.buffer(run_geoms, EDGE_M), predicate="contains")
    return set(zip(r.tolist(), f.tolist()))


def measure_lines(runs: gpd.GeoDataFrame, feats: gpd.GeoDataFrame, res: CellResult, rows: np.ndarray) -> None:
    """Measure run lines in one batch (adds to `res`).

    Args:
        runs: The batch's runs (metric CRS) with osm_key.
        feats: The batch's features (metric CRS, already valid and clipped).
        res: Results to fill.
        rows: Row numbers in `runs` (and `res`) of the line runs.
    """
    if not len(rows):
        return
    xs, ys, ws, run_of = [], [], [], []
    for i in rows:
        x, y, w = sample_line(runs.geometry.iloc[i])
        xs.append(x)
        ys.append(y)
        ws.append(w)
        run_of.append(np.full(len(x), i))
    x, y, w, run_of = (np.concatenate(a) for a in (xs, ys, ws, run_of))
    n_runs = len(runs)
    res.total += np.bincount(run_of, weights=w, minlength=n_runs)
    res.n_samples += np.bincount(run_of, minlength=n_runs)
    if not len(x):
        return
    pts = shapely.points(x, y)
    tree = shapely.STRtree(pts)
    run_keys = runs["osm_key"].to_numpy()
    covered = np.zeros(len(pts), bool)
    for ftype in TYPES:
        geoms, keys, is_area = type_features(feats, ftype, "length")
        inside = np.zeros(len(pts), bool)
        halo = np.zeros(len(pts), bool)
        if not len(geoms):
            if ftype.name == "forest":
                res.calib["outside_total"] = res.calib.get("outside_total", 0) + len(pts[::CALIB_EVERY])
            continue
        fi, pj = tree.query(geoms, predicate="dwithin", distance=NEAR_M)
        keep = keys[fi] != run_keys[run_of[pj]]
        if ftype.name == "other_run":
            skip = contained_pairs(runs.geometry.to_numpy()[rows], geoms)
            if skip:
                local = {int(r): k for k, r in enumerate(rows)}
                keep &= np.array([(local[int(r)], int(f)) not in skip for r, f in zip(run_of[pj], fi)], bool)
        fi, pj = fi[keep], pj[keep]
        halo[pj] = True
        union = dissolve(geoms[is_area])
        if union is not None:
            core = union.buffer(-EDGE_M)
            if not core.is_empty:
                inside[tree.query(core, predicate="contains")] = True
            if ftype.cover:
                covered[tree.query(union, predicate="contains")] = True
            if ftype.name == "forest":
                calibrate(res.calib, pts[::CALIB_EVERY], union)
        elif ftype.name == "forest":
            # No forest here: every calibration sample is outside it, beyond every bin.
            res.calib["outside_total"] = res.calib.get("outside_total", 0) + len(pts[::CALIB_EVERY])
        near = halo & ~inside
        res.inside.setdefault(ftype.name, np.zeros(n_runs))
        res.near.setdefault(ftype.name, np.zeros(n_runs))
        res.inside[ftype.name] += np.bincount(run_of[inside], weights=w[inside], minlength=n_runs)
        res.near[ftype.name] += np.bincount(run_of[near], weights=w[near], minlength=n_runs)
        # Links: inside credit goes to the area features that contain the sample, near
        # credit to every feature the sample is near.
        parts = []
        area_idx = np.flatnonzero(is_area)
        if len(area_idx) and inside.any():
            ci, cj = tree.query(geoms[area_idx], predicate="contains")
            m = inside[cj]
            parts.append(pd.DataFrame({"run": run_of[cj[m]], "feature": keys[area_idx[ci[m]]],
                                       "inside": w[cj[m]], "near": 0.0}))
        m = near[pj]
        parts.append(pd.DataFrame({"run": run_of[pj[m]], "feature": keys[fi[m]], "inside": 0.0, "near": w[pj[m]]}))
        links = pd.concat(parts, ignore_index=True).groupby(["run", "feature"], as_index=False).sum()
        res.links.extend((int(r.run), ftype.name, r.feature, float(r.inside), float(r.near))
                         for r in links.itertuples())
    res.covered += np.bincount(run_of[covered], weights=w[covered], minlength=n_runs)


def measure_areas(runs: gpd.GeoDataFrame, feats: gpd.GeoDataFrame, res: CellResult, rows: np.ndarray) -> None:
    """Measure run areas in one batch by exact overlay (adds to `res`).

    For each run area and type, the type's polygons near the area are dissolved (the
    run's own polygon left out): inside = area of the run within the dissolved polygons
    shrunk by EDGE_M; near = area within NEAR_M of any feature of the type, minus inside.

    Args:
        runs: The batch's runs (metric CRS) with osm_key.
        feats: The batch's features (metric CRS, already valid and clipped).
        res: Results to fill.
        rows: Row numbers in `runs` (and `res`) of the run areas.
    """
    if not len(rows):
        return
    areas = runs.geometry.to_numpy()[rows]
    keys = runs["osm_key"].to_numpy()[rows]
    pad = NEAR_M + EDGE_M + 10.0
    cover_parts = {k: [] for k in range(len(rows))}
    for k, a in enumerate(areas):
        res.total[rows[k]] += a.area
        if a.length > 0:
            res.widths.append(2 * a.area / a.length)
    for ftype in TYPES:
        geoms, fkeys, is_area = type_features(feats, ftype, "area")
        res.inside.setdefault(ftype.name, np.zeros(len(runs)))
        res.near.setdefault(ftype.name, np.zeros(len(runs)))
        if not len(geoms):
            continue
        ai, fj = shapely.STRtree(geoms).query(areas, predicate="dwithin", distance=NEAR_M)
        for k in np.unique(ai):
            a = areas[k]
            cand = fj[ai == k]
            cand = cand[fkeys[cand] != keys[k]]
            if ftype.name == "other_run":
                own = a.buffer(EDGE_M)
                cand = np.array([c for c in cand if not geoms[c].within(own)], dtype=int)
            if not len(cand):
                continue
            x0, y0, x1, y1 = a.bounds
            clipped = shapely.clip_by_rect(geoms[cand], x0 - pad, y0 - pad, x1 + pad, y1 + pad)
            union = dissolve(clipped[is_area[cand]])
            core = union.buffer(-EDGE_M) if union is not None else None
            core = None if core is None or core.is_empty else core
            halos = shapely.buffer(clipped, NEAR_M)
            inside_a = a.intersection(core).area if core is not None else 0.0
            near_a = max(a.intersection(shapely.union_all(halos)).area - inside_a, 0.0)
            res.inside[ftype.name][rows[k]] += inside_a
            res.near[ftype.name][rows[k]] += near_a
            if ftype.cover and union is not None:
                cover_parts[k].append(union)
            for c, g, h in zip(cand, clipped, halos):
                f_in = a.intersection(g).intersection(core).area if core is not None and is_area[c] else 0.0
                nb = a.intersection(h)
                f_near = max(nb.area - (nb.intersection(core).area if core is not None else 0.0), 0.0)
                if f_in > 0 or f_near > 0:
                    res.links.append((int(rows[k]), ftype.name, fkeys[c], f_in, f_near))
    for k, parts in cover_parts.items():
        if parts:
            res.covered[rows[k]] += areas[k].intersection(shapely.union_all(parts)).area


def calibrate(calib: dict, pts: np.ndarray, union) -> None:
    """Count how far line samples are from forest edges (adds to `calib`).

    Args:
        calib: Counts to add to: outside_total, outside_within[d] (samples outside the
            forest within d metres of it), inside_total, inside_within[d] (samples inside
            the forest within d metres of its edge), for d in CALIB_BINS_M.
        pts: Sample points (every CALIB_EVERY-th line sample of a batch).
        union: The batch's dissolved forest.
    """
    if not len(pts):
        return
    tree = shapely.STRtree(pts)
    inside = np.zeros(len(pts), bool)
    inside[tree.query(union, predicate="contains")] = True
    edge = union.boundary
    calib["outside_total"] = calib.get("outside_total", 0) + int((~inside).sum())
    calib["inside_total"] = calib.get("inside_total", 0) + int(inside.sum())
    for d in CALIB_BINS_M:
        near = np.zeros(len(pts), bool)
        near[tree.query(union, predicate="dwithin", distance=d)] = True
        at_edge = np.zeros(len(pts), bool)
        at_edge[tree.query(edge, predicate="dwithin", distance=d)] = True
        calib.setdefault("outside_within", {}).setdefault(str(d), 0)
        calib.setdefault("inside_within", {}).setdefault(str(d), 0)
        calib["outside_within"][str(d)] += int((near & ~inside).sum())
        calib["inside_within"][str(d)] += int((at_edge & inside).sum())


def measure_batch(runs: gpd.GeoDataFrame, feats: gpd.GeoDataFrame) -> CellResult:
    """Measure one batch of runs against the features around them.

    Args:
        runs: Runs in one metric CRS, with columns osm_key and measure.
        feats: Features in the same CRS (read_features columns). They are repaired here
            and clipped to the runs' box plus CLIP_MARGIN_M, so clip edges stay far from
            every sample.

    Returns:
        The batch's CellResult (per-run arrays in the order of `runs`).
    """
    n = len(runs)
    res = CellResult(total=np.zeros(n), n_samples=np.zeros(n, int), inside={}, near={},
                     covered=np.zeros(n), links=[], calib={}, widths=[])
    # A self-intersecting run area has a meaningless raw area, so it is repaired first.
    geoms = runs.geometry.to_numpy().copy()
    is_area = (runs["measure"] == "area").to_numpy()
    for i in np.flatnonzero(~shapely.is_valid(geoms)):
        g = shapely.make_valid(geoms[i])
        geoms[i] = (polygonal(g) or shapely.Polygon()) if is_area[i] else g
    runs = runs.set_geometry(gpd.GeoSeries(geoms, crs=runs.crs, index=runs.index))
    if len(feats):
        x0, y0, x1, y1 = shapely.total_bounds(runs.geometry.to_numpy())
        m = CLIP_MARGIN_M
        geoms = shapely.clip_by_rect(valid(feats.geometry.to_numpy()), x0 - m, y0 - m, x1 + m, y1 + m)
        keep = ~shapely.is_empty(geoms)
        feats = gpd.GeoDataFrame(feats.drop(columns="geometry")[keep].reset_index(drop=True),
                                 geometry=geoms[keep], crs=feats.crs)
    measure = runs["measure"].to_numpy()
    measure_lines(runs, feats, res, np.flatnonzero(measure == "length"))
    measure_areas(runs, feats, res, np.flatnonzero(measure == "area"))
    for t in TYPES:
        res.inside.setdefault(t.name, np.zeros(n))
        res.near.setdefault(t.name, np.zeros(n))
    return res


# ---------------------------------------------------------------- batches

def batches(runs: gpd.GeoDataFrame) -> dict[tuple[int, int], np.ndarray]:
    """Group runs by the CELL_DEG cell their centre falls in.

    Args:
        runs: Runs (EPSG:4326).

    Returns:
        Cell (column, row) -> row numbers of its runs.
    """
    c = shapely.point_on_surface(runs.geometry.to_numpy())
    cx = np.floor(shapely.get_x(c) / CELL_DEG).astype(int)
    cy = np.floor(shapely.get_y(c) / CELL_DEG).astype(int)
    groups = pd.Series(np.arange(len(runs))).groupby([cx, cy]).groups
    return {k: np.asarray(v) for k, v in groups.items()}


def measure_all(src: Path, runs: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict, list]:
    """Measure every run, batch by batch.

    Args:
        src: ski_nature_merged.gpkg.
        runs: Output of read_runs (EPSG:4326).

    Returns:
        (shares, links, calib, widths): a per-run table of amounts (columns total,
        n_samples, covered, <type>_inside, <type>_near; same order as `runs`), the link
        rows (run = row in `runs`), the forest calibration counts and run-area widths.
    """
    n = len(runs)
    cols = {"total": np.zeros(n), "n_samples": np.zeros(n, int), "covered": np.zeros(n)}
    for t in TYPES:
        cols[f"{t.name}_inside"] = np.zeros(n)
        cols[f"{t.name}_near"] = np.zeros(n)
    links, calib, widths = [], {}, []
    cells = batches(runs)
    measured = 0
    for done, rows in enumerate(cells.values(), 1):
        batch = runs.iloc[rows]
        x0, y0, x1, y1 = batch.total_bounds
        epsg = utm_epsg((x0 + x1) / 2, (y0 + y1) / 2)
        local = batch.to_crs(epsg).reset_index(drop=True)
        mx0, my0, mx1, my1 = shapely.total_bounds(local.geometry.to_numpy())
        m = CLIP_MARGIN_M + 50
        box = transformer(epsg, 4326).transform_bounds(mx0 - m, my0 - m, mx1 + m, my1 + m)
        feats = read_features(src, box).to_crs(epsg)
        res = measure_batch(local, feats)
        cols["total"][rows] += res.total
        cols["n_samples"][rows] += res.n_samples
        cols["covered"][rows] += res.covered
        for t in TYPES:
            cols[f"{t.name}_inside"][rows] += res.inside[t.name]
            cols[f"{t.name}_near"][rows] += res.near[t.name]
        links.extend((int(rows[r]), t, f, i, nr) for r, t, f, i, nr in res.links)
        for k in ("outside_total", "inside_total"):
            calib[k] = calib.get(k, 0) + res.calib.get(k, 0)
        for k in ("outside_within", "inside_within"):
            for d, v in res.calib.get(k, {}).items():
                calib.setdefault(k, {}).setdefault(d, 0)
                calib[k][d] += v
        widths.extend(res.widths)
        measured += len(rows)
        if done % 50 == 0 or done == len(cells):
            log.info("  %d / %d cells (%d / %d runs)", done, len(cells), measured, n)
    links_df = pd.DataFrame(links, columns=["run", "type", "feature_osm_key", "inside", "near"])
    return pd.DataFrame(cols), links_df, calib, widths


# ---------------------------------------------------------------- output tables

def pct(part: np.ndarray, total: np.ndarray) -> np.ndarray:
    """part / total in percent (NaN where total is 0), rounded to 0.1."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.round(np.where(total > 0, 100 * part / total, np.nan), 1)


def build_table(runs: gpd.GeoDataFrame, amounts: pd.DataFrame) -> pd.DataFrame:
    """The run_features layer.

    Args:
        runs: Output of read_runs.
        amounts: The per-run amounts from measure_all.

    Returns:
        One row per run: identity (mapped_as after kind), length/area, shares per type,
        unmapped_pct and the other ELEVATION_COLUMNS.
    """
    total = amounts["total"].to_numpy()
    is_line = (runs["measure"] == "length").to_numpy()
    table = pd.DataFrame({
        "layer": runs["layer"], "osm_key": runs["osm_key"], "kind": runs["kind"], "mapped_as": runs["mapped_as"],
        "measure": runs["measure"],
        "name": runs["name"], "resort": runs["resort"], "gladed": runs["gladed"],
        "length_m": np.where(is_line, runs["length_2d_m"], np.nan).round(1),
        "area_m2": np.where(~is_line, runs["area_m2"], np.nan).round(1),
        "n_samples": pd.array(np.where(is_line, amounts["n_samples"], 0), dtype="Int64"),
    })
    table.loc[~is_line, "n_samples"] = pd.NA
    for t in TYPES:
        if t.area:
            table[f"{t.name}_inside_pct"] = pct(amounts[f"{t.name}_inside"].to_numpy(), total)
        table[f"{t.name}_near_pct"] = pct(amounts[f"{t.name}_near"].to_numpy(), total)
    table["unmapped_pct"] = np.round(100 - pct(amounts["covered"].to_numpy(), total), 1)
    for c in ELEVATION_COLUMNS:
        if c != "mapped_as":
            table["elevation_flags" if c == "flags" else c] = runs[c].to_numpy()
    return table


def build_links(runs: gpd.GeoDataFrame, links: pd.DataFrame, amounts: pd.DataFrame) -> pd.DataFrame:
    """The run_feature_links layer.

    Amounts measured in the batch's UTM zone are scaled to the run's own length or area
    (from way_elevation), so they add up the same way the shares do.

    Args:
        runs: Output of read_runs.
        links: Link rows from measure_all.
        amounts: The per-run amounts from measure_all.

    Returns:
        Columns run_layer, run_osm_key, type, feature_osm_key, inside_m, near_m (lines)
        and inside_m2, near_m2 (areas).
    """
    if links.empty:
        return pd.DataFrame(columns=["run_layer", "run_osm_key", "type", "feature_osm_key",
                                     "inside_m", "near_m", "inside_m2", "near_m2"])
    links = links.groupby(["run", "type", "feature_osm_key"], as_index=False)[["inside", "near"]].sum()
    r = links["run"].to_numpy()
    is_line = (runs["measure"] == "length").to_numpy()[r]
    own = np.where(is_line, runs["length_2d_m"].to_numpy()[r], runs["area_m2"].to_numpy()[r]).astype(float)
    total = amounts["total"].to_numpy()[r]
    scale = np.where((total > 0) & np.isfinite(own), own / np.where(total > 0, total, 1), 1.0)
    inside, near = links["inside"].to_numpy() * scale, links["near"].to_numpy() * scale
    return pd.DataFrame({
        "run_layer": runs["layer"].to_numpy()[r], "run_osm_key": runs["osm_key"].to_numpy()[r],
        "type": links["type"], "feature_osm_key": links["feature_osm_key"],
        "inside_m": np.where(is_line, inside, np.nan).round(1), "near_m": np.where(is_line, near, np.nan).round(1),
        "inside_m2": np.where(~is_line, inside, np.nan).round(1), "near_m2": np.where(~is_line, near, np.nan).round(1),
    })


def self_checks(table: pd.DataFrame, amounts: pd.DataFrame, n_runs: int,
                repaired: np.ndarray | None = None) -> list[str]:
    """Check the table before anything is written.

    Args:
        table: The run_features table.
        amounts: The per-run amounts (UTM lengths and areas).
        n_runs: Number of runs read.
        repaired: Per run, whether its geometry was invalid and repaired before measuring
            (way_elevation measured the raw shape, so its length or area can't be compared).

    Returns:
        Failure messages (empty if all is well).
    """
    fails = []
    if len(table) != n_runs:
        fails.append(f"{len(table):,} rows for {n_runs:,} runs")
    dup = table.duplicated(["layer", "osm_key"])
    if dup.any():
        fails.append(f"{dup.sum():,} repeated layer + osm_key, e.g. {table[dup].iloc[0]['osm_key']}")
    for c in (c for c in table if c.endswith(("_inside_pct", "_near_pct")) or c == "unmapped_pct"):
        bad = (table[c] < -0.05) | (table[c] > 100.05)
        if bad.any():
            fails.append(f"{c} outside 0..100% for {bad.sum():,} runs, e.g. {table[bad].iloc[0]['osm_key']} "
                         f"({table[bad].iloc[0][c]})")
    for t in inside_types():
        both = table[f"{t}_inside_pct"] + table[f"{t}_near_pct"]
        if (both > 100.15).any():
            fails.append(f"{t}: inside + near over 100% for {(both > 100.15).sum():,} runs")
    own = np.where(table["measure"] == "length", table["length_m"], table["area_m2"]).astype(float)
    total = amounts["total"].to_numpy()
    # Lengths and areas are rounded to 0.1 in the table, hence the small absolute allowance.
    ok = np.isfinite(own) & (own > 0)
    if repaired is not None:
        ok &= ~repaired
    off = ok & (np.abs(total - np.where(ok, own, 0)) > 0.01 * np.where(ok, own, 0) + 0.1)
    if off.any():
        k = int(np.flatnonzero(off)[0])
        fails.append(f"{off.sum():,} runs whose measured length/area is more than 1% off way_elevation, "
                     f"e.g. {table.iloc[k]['osm_key']} ({total[k]:.1f} vs {own[k]:.1f})")
    missing = table["ele_min"].isna() & table["elevation_flags"].isna()
    if missing.all() and len(table):
        fails.append("no run has an elevation row (is ski_elevation.gpkg from this merged GeoPackage?)")
    return fails


def calibration_summary(calib: dict, widths: list) -> dict:
    """Turn calibration counts into shares (for the manifest and --report).

    Args:
        calib: Counts from calibrate.
        widths: 2A/P width of every run area.

    Returns:
        outside_within_pct (share of samples outside forest that are within d m of it,
        among those within the largest bin), inside_within_pct (share of samples inside
        forest within d m of its edge), and run-area width percentiles.
    """
    out = {"bins_m": CALIB_BINS_M, "outside_samples": calib.get("outside_total", 0),
           "inside_samples": calib.get("inside_total", 0)}
    for k, total_key in (("outside_within", "outside_total"), ("inside_within", "inside_total")):
        counts = calib.get(k, {})
        far = counts.get(str(CALIB_BINS_M[-1]), 0)
        out[f"{k}_pct_of_{CALIB_BINS_M[-1]}m"] = {d: round(100 * v / far, 1) if far else None for d, v in counts.items()}
        out[f"{k}_pct_of_all"] = {d: round(100 * v / calib[total_key], 1) if calib.get(total_key) else None
                                  for d, v in counts.items()}
    if widths:
        out["run_area_width_m"] = {f"p{p}": round(float(np.percentile(widths, p)), 1) for p in (10, 25, 50, 75, 90)}
    return out


# ---------------------------------------------------------------- review

def link_for(key: str) -> str:
    """openstreetmap.org link of an OSM key ("n1", "w2", "r3")."""
    return osm_link({"n": "node", "w": "way", "r": "relation"}[key[0]], int(key[1:]))


def review_rows(table: pd.DataFrame, links: pd.DataFrame, geoms: dict) -> list[dict]:
    """One review row per run.

    Args:
        table: The run_features table.
        links: The run_feature_links table.
        geoms: (layer, osm_key) -> run geometry (EPSG:4326), for the map link.

    Returns:
        The rows for run_features_review.csv: the run, its largest shares, its main
        linked features (with OSM links) and flags.
    """
    amount = links["inside_m"].fillna(links["inside_m2"]).fillna(0) + links["near_m"].fillna(links["near_m2"]).fillna(0)
    top = (links.assign(amount=amount).sort_values("amount", ascending=False)
           .groupby(["run_layer", "run_osm_key"]).head(4))
    top_by_run = {k: g for k, g in top.groupby(["run_layer", "run_osm_key"])}
    share_cols = [c for c in table if c.endswith("_inside_pct") or c.endswith("_near_pct")]
    def num(v) -> float:
        return 0.0 if v is None or pd.isna(v) else float(v)

    def txt(v) -> str:
        return v if isinstance(v, str) else ""

    rows = []
    for r in table.to_dict("records"):
        shares = sorted(((num(r[c]), c[:-4].replace("_inside", " inside").replace("_near", " near"))
                         for c in share_cols if num(r[c]) > 0), reverse=True)[:5]
        forest = num(r.get("forest_inside_pct")) + num(r.get("forest_near_pct"))
        gladed = txt(r.get("gladed")).lower() == "yes"
        flags = []
        if num(r.get("forest_inside_pct")) > FOREST_FLAG_INSIDE and not gladed:
            flags.append("forest_not_gladed")
        if gladed and forest < GLADED_FLAG_FOREST:
            flags.append("gladed_little_forest")
        if r["measure"] == "length" and num(r.get("n_samples")) == 0:
            flags.append("not_measured")
        feats = top_by_run.get((r["layer"], r["osm_key"]))
        feat_text = "" if feats is None else "; ".join(f"{f.type} {f.feature_osm_key}" for f in feats.itertuples())
        feat_links = "" if feats is None else " ".join(link_for(f.feature_osm_key) for f in feats.itertuples())
        unit = "m" if r["measure"] == "length" else "m²"
        size = num(r["length_m"] if r["measure"] == "length" else r["area_m2"])
        rows.append({
            "flags": ";".join(flags), "layer": r["layer"], "osm_key": r["osm_key"], "osm_link": link_for(r["osm_key"]),
            "map_link": map_link(geoms.get((r["layer"], r["osm_key"]))), "kind": r["kind"],
            "name": txt(r["name"]), "resort": txt(r["resort"]),
            "gladed": txt(r["gladed"]), "size": f"{size:,.0f} {unit}" if size else "",
            "top_shares": ", ".join(f"{name} {v:g}%" for v, name in shares),
            "unmapped_pct": "" if pd.isna(r["unmapped_pct"]) else r["unmapped_pct"],
            "features": feat_text, "feature_links": feat_links,
        })
    return rows


# Template for run_features_review.html. __DATA__ becomes {"meta": text, "rows": rows}.
REVIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Run features review</title>
<style>
:root{--bg:#fff;--fg:#1d1d1f;--muted:#6e6e73;--line:#e5e5ea;--accent:#0a66c2;--chip:#f2f2f7}
@media (prefers-color-scheme:dark){:root{--bg:#1c1c1e;--fg:#f2f2f7;--muted:#a1a1a6;--line:#3a3a3c;--accent:#64a8ff;--chip:#2c2c2e}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,sans-serif}
header{padding:16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg)}
h1{font-size:18px;margin:0 0 8px} .meta{color:var(--muted);font-size:12px}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
input,select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
input{flex:1;min-width:200px}
main{padding:0 16px 32px;overflow-x:auto}
table{border-collapse:collapse;width:100%;margin-top:8px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted)} td.n{text-align:right;font-variant-numeric:tabular-nums}
a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
.chip{display:inline-block;padding:1px 6px;border-radius:10px;background:var(--chip);font-size:12px;margin:1px 2px 1px 0}
</style></head><body>
<header><h1>Run features review</h1><div class="meta" id="meta"></div>
<div class="controls"><select id="flag"><option value="">All runs</option><option value="*">Any flag</option></select>
<select id="kind"><option value="">All kinds</option></select>
<input id="q" type="search" placeholder="Filter by name, resort, OSM id, feature type..."></div>
<div class="meta" id="count"></div></header>
<main><table><thead><tr><th>Flags</th><th>Kind</th><th>Name</th><th>Resort</th><th>Run</th><th>Map</th><th>Gladed</th>
<th>Size</th><th>Largest shares</th><th>Unmapped %</th><th>Main features</th></tr></thead>
<tbody id="body"></tbody></table></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);const LIMIT=400;const $=id=>document.getElementById(id);
$('meta').textContent=D.meta;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const link=(u,t)=>u?`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`:'';
function feats(r){if(!r.features)return'';const t=r.features.split('; '),u=r.feature_links.split(' ');
 return t.map((x,i)=>`<span class="chip">${link(u[i],x)}</span>`).join('');}
[...new Set(D.rows.flatMap(r=>r.flags?r.flags.split(';'):[]))].sort().forEach(v=>$('flag').insertAdjacentHTML('beforeend',`<option>${esc(v)}</option>`));
[...new Set(D.rows.map(r=>r.kind))].sort().forEach(v=>$('kind').insertAdjacentHTML('beforeend',`<option>${esc(v)}</option>`));
function render(){const f=$('flag').value,k=$('kind').value,q=$('q').value.toLowerCase();
 const rows=D.rows.filter(r=>(!f||(f==='*'?r.flags:r.flags.split(';').includes(f)))&&(!k||r.kind===k)&&(!q||JSON.stringify(r).toLowerCase().includes(q)));
 $('body').innerHTML=rows.slice(0,LIMIT).map(r=>`<tr><td>${r.flags?r.flags.split(';').map(x=>`<span class="chip">${esc(x)}</span>`).join(''):''}</td>
 <td>${esc(r.kind)}</td><td>${esc(r.name)}</td><td>${esc(r.resort)}</td><td>${link(r.osm_link,r.osm_key)}</td><td>${link(r.map_link,'map')}</td>
 <td>${esc(r.gladed)}</td><td class="n">${esc(r.size)}</td><td>${esc(r.top_shares)}</td><td class="n">${esc(r.unmapped_pct)}</td><td>${feats(r)}</td></tr>`).join('');
 $('count').textContent=`${rows.length.toLocaleString()} rows`+(rows.length>LIMIT?` (showing the first ${LIMIT}; filter to narrow down)`:'');}
for(const id of ['flag','kind','q'])$(id).oninput=render;render();
</script></body></html>
"""


def write_review(out: Path, rows: list[dict], meta: str) -> None:
    """Write run_features_review.csv and run_features_review.html.

    Args:
        out: The out/ folder.
        rows: Review rows from review_rows.
        meta: Summary line for the top of the page.
    """
    write_csv(out / "run_features_review.csv", rows)
    tmp = tmp_path(out / "run_features_review.html")
    data = json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False).replace("</", "<\\/")
    tmp.write_text(REVIEW_HTML.replace("__DATA__", data), encoding="utf-8")
    finish(tmp, out / "run_features_review.html")


# ---------------------------------------------------------------- main

def summarize(table: pd.DataFrame, review: list[dict], calibration: dict) -> dict:
    """Counts and mean shares for the manifest and --report."""
    out = {"runs": len(table), "by_kind": table["kind"].value_counts().to_dict(), "mean_pct": {}}
    for measure in ("length", "area"):
        part = table[table["measure"] == measure]
        weight = part["length_m" if measure == "length" else "area_m2"].fillna(0)
        if weight.sum() <= 0:
            continue
        out["mean_pct"][f"{measure}_weighted"] = {
            c: round(float(np.nansum(part[c] * weight) / weight.sum()), 1)
            for c in part if c.endswith(("_inside_pct", "_near_pct")) or c == "unmapped_pct"}
    out["review_flags"] = dict(Counter(f for r in review for f in r["flags"].split(";") if f).most_common())
    out["calibration"] = calibration
    return out


def parse_bbox(text: str | None) -> tuple[float, float, float, float] | None:
    """Parse --bbox "min_lon,min_lat,max_lon,max_lat"."""
    if not text:
        return None
    vals = [float(v) for v in text.split(",")]
    if len(vals) != 4:
        sys.exit("--bbox needs min_lon,min_lat,max_lon,max_lat")
    return tuple(vals)


def main() -> None:
    """Run the run-features step from the command line (options in the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="rebuild even if the output is up to date")
    ap.add_argument("--report", action="store_true", help="print the summary and calibration; write nothing")
    ap.add_argument("--bbox", help="with --report: only runs whose centre is in min_lon,min_lat,max_lon,max_lat")
    args = ap.parse_args()
    setup_logging()
    bbox = parse_bbox(args.bbox)
    if bbox and not args.report:
        sys.exit("--bbox only works with --report (the dataset must cover every run)")

    out = args.data_dir.resolve() / "out"
    src, elev = out / "ski_nature_merged.gpkg", out / "ski_elevation.gpkg"
    dst, manifest_path = out / "run_features.gpkg", out / "run_features.json"
    review = [out / "run_features_review.csv", out / "run_features_review.html"]
    for f, step in ((src, "merge_features.py"), (elev, "elevation.py")):
        if not f.exists():
            sys.exit(f"Missing {f}. Run osm_data/{step} first.")
    elev_manifest = read_json(out / "ski_elevation.json") or {}
    built_from = elev_manifest.get("input") or {}
    if built_from and (built_from.get("size"), built_from.get("mtime_ns")) != (src.stat().st_size, src.stat().st_mtime_ns):
        sys.exit(f"{elev.name} was built from a different {src.name}. Run osm_data/elevation.py first.")
    rh = rules_hash()
    previous = read_json(manifest_path) or {}
    if (not (args.force or args.report) and dst.exists() and all(f.exists() for f in review)
            and dst.stat().st_mtime > max(src.stat().st_mtime, elev.stat().st_mtime)
            and previous.get("rules_hash") == rh):
        log.info("%s is up to date (use --force to rebuild)", dst.name)
        return

    started = now_iso()
    elevation = pyogrio.read_dataframe(elev, layer="way_elevation", read_geometry=False)
    runs = read_runs(src, elevation)
    if bbox:
        c = shapely.point_on_surface(runs.geometry.to_numpy())
        inbox = (shapely.get_x(c) >= bbox[0]) & (shapely.get_y(c) >= bbox[1]) & \
                (shapely.get_x(c) <= bbox[2]) & (shapely.get_y(c) <= bbox[3])
        runs = runs[inbox].reset_index(drop=True)
    log.info("== measuring %d runs (%s)", len(runs),
             ", ".join(f"{k} {v:,}" for k, v in runs["kind"].value_counts().items()))
    amounts, links, calib, widths = measure_all(src, runs)
    table = build_table(runs, amounts)
    link_table = build_links(runs, links, amounts)
    calibration = calibration_summary(calib, widths)
    repaired = ~shapely.is_valid(runs.geometry.to_numpy())
    failures = self_checks(table, amounts, len(runs), repaired)
    geoms = dict(zip(zip(runs["layer"], runs["osm_key"]), runs.geometry))
    rows = review_rows(table, link_table, geoms)
    summary = summarize(table, rows, calibration)
    summary["links"] = len(link_table)
    summary["repaired_geometries"] = runs.loc[repaired, "osm_key"].tolist()
    print(json.dumps(summary, indent=2, default=str))
    for f in failures:
        print("SELF-CHECK FAILED:", f)
    if args.report:
        return
    if failures:
        sys.exit("Self-checks failed; nothing written.")

    tmp = tmp_path(dst)
    tmp.unlink(missing_ok=True)
    pyogrio.write_dataframe(table, tmp, layer="run_features")
    pyogrio.write_dataframe(link_table, tmp, layer="run_feature_links")
    finish(tmp, dst)
    snapshot = (read_json(out / "ski_nature_merged.json") or {}).get("input_snapshot")
    flagged = sum(1 for r in rows if r["flags"])
    meta = (f"OSM snapshot {snapshot or 'unknown'}. {len(table):,} runs, {flagged:,} flagged. Inside = more than "
            f"{EDGE_M:g} m inside a feature type; near = within {NEAR_M:g} m and not inside. Links open the "
            f"objects on openstreetmap.org.")
    write_review(out, rows, meta)
    write_json(manifest_path, {
        "input": file_signature(src), "elevation": file_signature(elev), "input_snapshot": snapshot,
        "input_modified": datetime.fromtimestamp(src.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
        "rules_hash": rh, "rules": {k: v for k, v in rules().items() if k != "script_md5"},
        "summary": summary, "started": started, "finished": now_iso(),
    })
    log.info("done: %s (%s); review files: %s", dst.name, human_size(dst.stat().st_size),
             ", ".join(f.name for f in review))


if __name__ == "__main__":
    main()
