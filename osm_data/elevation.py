#!/usr/bin/env python3
"""Measure the elevation of every ski way from the DEM cells that download_dem.py fetched.

Reads <data-dir>/out/ski_nature_merged.gpkg and <data-dir>/dem/dem_index.gpkg (neither is
changed) and writes, under <data-dir>/out/:

    ski_elevation.gpkg     layer way_elevation: one row per ski way (no geometry), keyed
                           by layer + osm_key ("w123" / "r456", like merged_ids), with
                           start/end/min/max elevation, drop, ascent, descent, 2D and 3D
                           length, grades, which DEM was used, flags, whether it is mapped
                           as a line or as an area (mapped_as), and for runs, run routes,
                           lifts and run areas a summary of the terrain's slope and aspect,
                           with the share of their length or ground in each steepness band.
                           layer way_profiles: every line ski way as a 3D line (EPSG:4326
                           + height in metres), sampled at the DEM's pixel size.
                           layer way_samples: one point per profile sample of every
                           downhill run, run route and lift, with the terrain's slope and
                           aspect there and the way's downhill heading.
                           layer area_samples: one point per grid cell of every run area,
                           with the square metres it stands for and the terrain there.
                           layer area_path_samples: one point per sample of the path down
                           each run area, with the columns of way_samples.
                           layer area_paths: that path as a 3D line, or the straight line
                           from top to bottom of an area whose path gets stuck.
    ski_elevation.json     inputs, rules hash, counts, the OSM ele-tag check
    elevation_review.csv   flagged ways and points, with openstreetmap.org links
    elevation_review.html  the same, filterable, with a small profile for each way
    run_area_review.csv    every run area with its steepness and links to the ends of its
                           path, then the run lines that are closed loops (they may be areas)
    run_area_review.html   the same, filterable

How it measures (details in osm_data/README.md):
    lines     each part is densified in its local UTM zone to the pixel size of the best
              DEM it crosses (1 m in most places). Each point takes its height from the
              best source with data there (download_dem.SOURCES order), by bilinear
              interpolation in that cell's own grid. Ascent and descent ignore wiggles
              under 1 m; grades are measured over 20 m.
    terrain   at every sample of a run, run route or lift, the ground's gradient is
              taken from heights 5 m east, west, north and south of it (or one pixel
              away on coarser DEMs): slope (steepest angle), aspect (compass direction
              the ground faces, from true north), the way's heading going downhill, and
              the slope along and across that heading. Downhill is decided for each part
              of a way on its own, because the parts of a merged way can be in any order.
    bands     the share of a way's length on ground of 10-20, 20-30, 30-40, 40-50 and 50-90
              degrees, and of 20, 30 and 40 degrees or more: once for the ground's own slope
              (slope_*_pct) and once for the slope along the way's downhill heading
              (along_*_pct, where stretches that climb are in no band).
    polygons  min, max and mean height of the area (exactextract, partial pixels
              weighted), each part of the area measured on the best source covering it.
    run areas slope_* and aspect_* describe the ground: they are measured at the cells of a
              grid (5 m, finer for small areas) and weighted by the square metres of each
              cell inside the area. along_*, cross_p90_deg, the grades, the start and end
              heights, drop, ascent and descent describe one way down: the most downhill
              path from the highest tenth of the ground to its lowest tenth, measured like a
              run line (path_length_m is its length). Where that path gets stuck, the ground
              is measured in the straight direction from top to bottom instead, without
              heights of ends, ascent and descent. No run line is looked at.
    flags     uphill (a downhill run whose end is 5 m or more above its start; runs are
              drawn in the direction of travel), lift_reversed (a lift whose end is 5 m or
              more below its start; lifts are drawn bottom to top), steep (ground grade
              over 100%; not for lifts, whose profile is the ground under the cable), coarse (some height from 10 m or 30 m data), mixed_sources,
              mixed_datum, partial_data, no_data; and for run areas path_straight (the path
              gets stuck), path_wide (the area has a path or a straight direction and is
              100 m wide or more on average, so its path is one way down of many) and
              few_pixels (under 20 height pixels).
    points    peaks, saddles and lift stations with an OSM ele tag are compared with the
              DEM; differences over 25 m are listed for review.
Heights are in metres above the source's vertical datum (NAVD88 in the US, CGVD2013 in
Canada); they are not converted.

Typical usage example:

    python osm_data/elevation.py --data-dir "/path/to/osm_data/data"

--report prints the summary and writes nothing. --force rebuilds even if up to date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pyproj
import shapely
from scipy.ndimage import map_coordinates

from clean_features import EQUAL_AREA_CRS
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
from download_dem import SOURCE_BY_KEY, quiet_libraries, read_ski_ways, resort_of, text
from merge_features import map_link, osm_link, write_csv

# ---------------------------------------------------------------- rules

UPHILL_M = 5.0            # a downhill run ending this much above its start is flagged
LIFT_REVERSED_M = 5.0     # a lift ending this much below its start is flagged
STEEP_PCT = 100.0         # grades above this (45 degrees) are flagged
GRADE_WINDOW_M = 20.0     # grades are measured over this distance
HYSTERESIS_M = 1.0        # ascent/descent ignore up-and-down wiggles smaller than this
ASCENT_STEP_M = 5.0       # profiles are resampled at this spacing for ascent/descent
COARSE_RES_M = 7.0        # samples from DEMs coarser than this (10 m, 30 m) flag a way
FINE_RES_M = 1.5          # samples from DEMs finer than this count as 1 m
MIN_SPACING_M, MAX_SPACING_M = 1.0, 30.0
ELE_RANGE_M = (-100.0, 6200.0)
ELE_TAG_TOLERANCE_M = 25.0
ELE_TAG_POINTS = "ele IS NOT NULL AND (\"natural\" IN ('peak', 'saddle', 'volcano') OR aerialway = 'station')"
AREA_KINDS = {"resort", "run_area", "piste_area", "lift_area"}
BATCH_WAYS = 500          # ways sampled together
CACHE_CELLS = 64          # DEM cells kept in memory (about 17 MB each)
PROFILE_POINTS = 120      # points per profile in the review page
# Terrain slope and aspect (way_samples).
SAMPLE_KINDS = {"run", "run_route", "lift"}   # kinds that get way_samples rows
SLOPE_HALF_M = 5.0        # gradient from heights this far each side (10 m baseline), at least one pixel
FLAT_DEG = 2.0            # aspect is left empty where the ground is flatter than this
ALONG_CHECK_DEG = 2.0     # self-check: median gap between the two along-way slopes on 1 m data
CHECK_EVERY = 10          # self-check uses every 10th sample
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
# Steepness bands: shares of a way's length by ground angle (degrees).
SLOPE_BAND_EDGES = (10.0, 20.0, 30.0, 40.0, 50.0, 90.0)   # bands are [lo, hi); the last includes 90
SLOPE_OVER_DEG = (20.0, 30.0, 40.0)                       # "over X" shares: X or steeper; each must be a band edge
SLOPE_BAND_COLUMNS = (                                    # from slope_deg: the ground's steepest angle
    [f"slope_{lo:.0f}_{hi:.0f}_pct" for lo, hi in zip(SLOPE_BAND_EDGES, SLOPE_BAND_EDGES[1:])]
    + [f"slope_over_{deg:.0f}_pct" for deg in SLOPE_OVER_DEG])
ALONG_BAND_COLUMNS = [c.replace("slope", "along", 1) for c in SLOPE_BAND_COLUMNS]   # from along_deg: along the run
BAND_COLUMNS = SLOPE_BAND_COLUMNS + ALONG_BAND_COLUMNS    # all sixteen, in output order
BAND_TOLERANCE_PCT = 0.01   # self-check: shares may miss their sum or limit by this much (they are stored rounded)
# Run areas: the grid over an area and the most downhill path through it.
AREA_STEP_RANGE_M = (1.0, 5.0)    # narrowest and widest grid cell
AREA_MIN_CELLS = 1000             # about how many cells a small area gets, until its cells are as narrow as allowed
PATH_END_SHARE = 0.10             # share of the ground that counts as the top of an area, and as its bottom
PATH_MIN_DROP_M = 0.1             # with less height between top and bottom the area is level and has no path
PATH_STEP_RANGE_M = (2.0, 5.0)    # shortest and longest step of the path; in between it is as long as a grid cell
PATH_PATIENCE_M = 50.0            # after so many metres without getting lower the path is caught in a dip or a hollow
PATH_GAIN_M = 0.05                # a point must lie more than this under another to count as lower
PATH_RISE_M = 1.0                 # rises along the outline under this height are passed; higher ones stop the path
PATH_WIDE_M = 100.0               # an area is wide from this average width on (area / longer side): its path is one way down of many
FEW_PIXELS = 20                   # with fewer height pixels than this in an area its shares rest on almost nothing
AREA_SAMPLE_KINDS = {"run_area"}  # kinds of polygon that get slope figures and area_samples rows
PATH_RISING_MAX_PCT = 1.0         # self-check: at most this share of the areas may have a way down that does not lead down
PATH_STRAIGHT_MAX_PCT = 35.0      # self-check: at most this share of the areas may be measured in the straight direction
SINK_CELLS = 200_000              # cells of areas collected before they are written; changes no figure, so not in rules()
PATH_COLUMNS = [                  # way_elevation columns that an area takes from its path, or from its straight direction
    "ele_start", "ele_end", "drop_m", "ascent_m", "descent_m", "avg_grade_pct", "max_grade_pct", "p90_grade_pct",
    "cross_p90_deg", *ALONG_BAND_COLUMNS]
AREA_LAYER_COLUMNS = {             # per layer of samples of run areas its columns after layer, osm_key and kind, and their types
    "area_samples": {"seq": int} | dict.fromkeys(
        ["weight_m2", "z", "slope_deg", "aspect_deg", "along_deg", "cross_deg"], float) | {"dem_source": object},
    "area_path_samples": {"part": int, "seq": int} | dict.fromkeys(
        ["dist_m", "z", "slope_deg", "aspect_deg", "heading_deg", "along_deg", "cross_deg"], float) | {"dem_source": object}}
MAPPED_AS = {"lines": "line", "multilinestrings": "line", "multipolygons": "area"}   # GeoPackage layer -> mapped_as
AREA_REVIEW_COLUMNS = [            # of run_area_review.csv, in output order
    "flags", "osm_key", "kind", "osm_link", "map_link", "top_link", "bottom_link", "name", "resort", "area_m2",
    "dem_res_m", "n_samples", "slope_mean_deg", "slope_p90_deg", "avg_grade_pct", "aspect_main", "slope_over_20_pct",
    "slope_over_30_pct", "along_over_20_pct", "along_over_30_pct", "path_length_m", "drop_m", "ascent_m", "rise_m", "note"]
# Columns of way_elevation after layer, osm_key, kind, mapped_as, name and resort, in output order.
ELEVATION_TABLE_COLUMNS = [
    "ele_start", "ele_end", "ele_min", "ele_max", "ele_mean", "drop_m", "ascent_m", "descent_m",
    "length_2d_m", "length_3d_m", "area_m2", "avg_grade_pct", "max_grade_pct", "p90_grade_pct",
    "covered_share", "dem_source", "dem_sources", "dem_res_m", "share_1m", "vertical_datum",
    "spacing_m", "path_length_m", "n_samples", "nodata_samples", "flags",
    "slope_max_deg", "slope_p90_deg", "slope_mean_deg", "cross_p90_deg", "aspect_main_deg",
    "aspect_main", "aspect_spread", "heading_reversed", *BAND_COLUMNS]


def rules() -> dict:
    """Every setting that changes the output, plus this script's md5 (any edit rebuilds)."""
    return {
        "sample_kinds": sorted(SAMPLE_KINDS), "slope_half_m": SLOPE_HALF_M, "flat_deg": FLAT_DEG,
        "slope_band_edges": list(SLOPE_BAND_EDGES), "slope_over_deg": list(SLOPE_OVER_DEG),
        "area_step_range_m": list(AREA_STEP_RANGE_M), "area_min_cells": AREA_MIN_CELLS,
        "path_end_share": PATH_END_SHARE, "path_min_drop_m": PATH_MIN_DROP_M,
        "path_step_range_m": list(PATH_STEP_RANGE_M), "path_patience_m": PATH_PATIENCE_M,
        "path_gain_m": PATH_GAIN_M, "path_rise_m": PATH_RISE_M, "path_wide_m": PATH_WIDE_M, "few_pixels": FEW_PIXELS,
        "area_sample_kinds": sorted(AREA_SAMPLE_KINDS), "path_rising_max_pct": PATH_RISING_MAX_PCT,
        "path_straight_max_pct": PATH_STRAIGHT_MAX_PCT,
        "uphill_m": UPHILL_M, "lift_reversed_m": LIFT_REVERSED_M, "steep_pct": STEEP_PCT,
        "grade_window_m": GRADE_WINDOW_M, "hysteresis_m": HYSTERESIS_M, "ascent_step_m": ASCENT_STEP_M,
        "coarse_res_m": COARSE_RES_M, "fine_res_m": FINE_RES_M, "spacing_m": [MIN_SPACING_M, MAX_SPACING_M],
        "ele_range_m": list(ELE_RANGE_M), "ele_tag_tolerance_m": ELE_TAG_TOLERANCE_M,
        "ele_tag_points": ELE_TAG_POINTS, "area_kinds": sorted(AREA_KINDS),
        "script_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
    }


def rules_hash() -> str:
    return hashlib.md5(json.dumps(rules(), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- DEM access

@lru_cache(maxsize=None)
def transformer(src, dst) -> pyproj.Transformer:
    """A cached pyproj Transformer in x, y (lon, lat) order."""
    return pyproj.Transformer.from_crs(src, dst, always_xy=True)


def utm_epsg(lon: float, lat: float) -> int:
    """EPSG code of the UTM zone a point is in (north or south)."""
    zone = min(60, max(1, int(math.floor((lon + 180) / 6)) + 1))
    return (32600 if lat >= 0 else 32700) + zone


class Dem:
    """The downloaded DEM cells, sampled best source first.

    Args:
        dem_dir: The dem/ folder.
        index: dem_index.gpkg "tiles" layer as a GeoDataFrame.
    """

    def __init__(self, dem_dir: Path, index: gpd.GeoDataFrame):
        # Best first: lowest priority number, then the newest source file.
        index = index.sort_values(["priority", "item_date"], ascending=[True, False], kind="stable")
        self.index = index.reset_index(drop=True)
        self.dem_dir = dem_dir
        self.bounds = self.index[["minx", "miny", "maxx", "maxy"]].to_numpy()
        self.tree = shapely.STRtree(shapely.box(*self.bounds.T))
        self.res = self.index["res_m"].to_numpy(dtype=float)
        self.source = self.index["source"].to_numpy()
        self.datum = self.index["datum"].to_numpy()
        self._cache: OrderedDict = OrderedDict()

    def cell(self, i: int):
        """Load cell i (array, inverse transform, CRS), keeping recent cells in memory."""
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        import rasterio

        with rasterio.open(self.dem_dir / self.index.at[i, "path"]) as ds:
            entry = (ds.read(1).astype(np.float32), ~ds.transform, ds.crs.to_string())
        self._cache[i] = entry
        if len(self._cache) > CACHE_CELLS:
            self._cache.popitem(last=False)
        return entry

    def candidates(self, geom) -> np.ndarray:
        """Cells whose box meets a geometry (EPSG:4326), best first."""
        return np.sort(self.tree.query(geom))

    def sample(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Height at each point from the best cell with data there.

        Args:
            lon, lat: Point coordinates (EPSG:4326).

        Returns:
            (z, cell): heights in metres (NaN where no cell has data) and the index of the
            cell each height came from (-1 where none).
        """
        z = np.full(len(lon), np.nan, dtype=np.float64)
        which = np.full(len(lon), -1, dtype=np.int64)
        if not len(lon):
            return z, which
        box = shapely.box(lon.min(), lat.min(), lon.max(), lat.max())
        for i in self.candidates(box):
            x0, y0, x1, y1 = self.bounds[i]
            todo = np.flatnonzero(np.isnan(z) & (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1))
            if not len(todo):
                continue
            arr, inv, crs = self.cell(i)
            x, y = transformer("EPSG:4326", crs).transform(lon[todo], lat[todo])
            col, row = inv @ (np.asarray(x), np.asarray(y))
            # Pixel centres sit at .5; map_coordinates indexes them at whole numbers.
            col, row = col - 0.5, row - 0.5
            h, w = arr.shape
            inside = (col >= -0.5) & (col <= w - 0.5) & (row >= -0.5) & (row <= h - 0.5)
            if not inside.any():
                continue
            vals = map_coordinates(arr, [row[inside], col[inside]], order=1, mode="nearest", prefilter=False)
            ok = np.isfinite(vals)
            hit = todo[inside][ok]
            z[hit] = vals[ok]
            which[hit] = i
            if not np.isnan(z).any():
                break
        return z, which


# ---------------------------------------------------------------- profile measures

def hysteresis_climb(z: np.ndarray, threshold: float) -> tuple[float, float]:
    """Total ascent and descent of a profile, ignoring wiggles smaller than threshold.

    A climb or descent only counts once the height has moved threshold away from the last
    turning point, so DEM noise on a flat stretch adds nothing.

    Args:
        z: Heights along the profile, no NaN.
        threshold: Smallest change that counts, in metres.

    Returns:
        (ascent, descent) in metres, both positive.
    """
    if len(z) < 2:
        return 0.0, 0.0
    ascent = descent = 0.0
    ref = z[0]
    for v in z[1:]:
        if v - ref >= threshold:
            ascent += v - ref
            ref = v
        elif ref - v >= threshold:
            descent += ref - v
            ref = v
    return ascent, descent


def window_grades(d: np.ndarray, z: np.ndarray, window: float) -> np.ndarray:
    """Grades (rise over run, as fractions) measured over a fixed distance.

    Args:
        d: Distance of each sample along the part, increasing, in metres.
        z: Heights, no NaN.
        window: Distance to measure each grade over.

    Returns:
        One grade per sample whose whole window fits on the part; a single end-to-end
        grade for parts shorter than the window; empty for parts with under two samples.
    """
    if len(d) < 2 or d[-1] <= 0:
        return np.empty(0)
    if d[-1] < window:
        return np.array([(z[-1] - z[0]) / d[-1]])
    half = window / 2
    centre = d[(d >= half) & (d <= d[-1] - half)]
    if not len(centre):
        centre = np.array([d[-1] / 2])
    return (np.interp(centre + half, d, z) - np.interp(centre - half, d, z)) / window


def measure_line(parts: list[tuple[np.ndarray, np.ndarray]], ground_length: float) -> dict:
    """Elevation measures of one line way from its sampled parts.

    Args:
        parts: For each part, (d, z): distance along the part in metres (UTM) and the
            height there (NaN where no DEM has data).
        ground_length: The way's geodesic length in metres; UTM distances are scaled to it.

    Returns:
        ele_start, ele_end, ele_min, ele_max, drop_m, ascent_m, descent_m, length_2d_m,
        length_3d_m, avg_grade_pct, max_grade_pct and p90_grade_pct (None when no sample
        has data).
    """
    utm_length = sum(float(d[-1]) for d, _ in parts if len(d))
    scale = ground_length / utm_length if utm_length > 0 else 1.0
    valid = [(d[np.isfinite(z)] * scale, z[np.isfinite(z)]) for d, z in parts]
    valid = [(d, z) for d, z in valid if len(z)]
    out = {"length_2d_m": ground_length}
    if not valid:
        return out | {k: None for k in ("ele_start", "ele_end", "ele_min", "ele_max", "drop_m", "ascent_m",
                                         "descent_m", "length_3d_m", "avg_grade_pct", "max_grade_pct",
                                         "p90_grade_pct")}
    allz = np.concatenate([z for _, z in valid])
    ascent = descent = length_3d = 0.0
    grades = []
    for d, z in valid:
        length_3d += float(np.hypot(np.diff(d), np.diff(z)).sum())
        if d[-1] > 0:
            step = np.arange(0, d[-1] + ASCENT_STEP_M / 2, ASCENT_STEP_M)
            up, down = hysteresis_climb(np.interp(step, d, z), HYSTERESIS_M)
            ascent, descent = ascent + up, descent + down
        grades.append(np.abs(window_grades(d, z, GRADE_WINDOW_M)))
    grades = np.concatenate(grades) if grades else np.empty(0)
    start, end = float(valid[0][1][0]), float(valid[-1][1][-1])
    return out | {
        "ele_start": start, "ele_end": end, "ele_min": float(allz.min()), "ele_max": float(allz.max()),
        "drop_m": start - end, "ascent_m": ascent, "descent_m": descent,
        "length_3d_m": length_3d if length_3d > 0 else ground_length,
        "avg_grade_pct": 100 * abs(start - end) / ground_length if ground_length > 0 else None,
        "max_grade_pct": 100 * float(grades.max()) if len(grades) else None,
        "p90_grade_pct": 100 * float(np.percentile(grades, 90)) if len(grades) else None,
    }


def line_flags(kind: str, m: dict, n_valid: int, n_samples: int, sources: set, datums: set,
               coarsest: float | None) -> list[str]:
    """The review flags of one way.

    Args:
        kind: The way's kind (run, lift, ...).
        m: Its measures (measure_line, or polygon stats).
        n_valid: Samples (or area share, for polygons, as a count > 0) with data.
        n_samples: All samples.
        sources: Source keys used.
        datums: Vertical datums used.
        coarsest: Largest pixel size used, in metres.

    Returns:
        The flags, in a fixed order.
    """
    flags = []
    if n_valid == 0:
        return ["no_data"]
    start, end = m.get("ele_start"), m.get("ele_end")
    if kind in ("run", "run_route") and start is not None and end - start >= UPHILL_M:
        flags.append("uphill")
    if kind == "lift" and start is not None and start - end >= LIFT_REVERSED_M:
        flags.append("lift_reversed")
    # A lift's profile is the ground under its cable, so its grade says nothing about it.
    if kind != "lift" and (m.get("max_grade_pct") or 0) > STEEP_PCT:
        flags.append("steep")
    if coarsest is not None and coarsest > COARSE_RES_M:
        flags.append("coarse")
    if len(sources) > 1:
        flags.append("mixed_sources")
    if len(datums) > 1:
        flags.append("mixed_datum")
    if n_valid < n_samples:
        flags.append("partial_data")
    return flags


# ---------------------------------------------------------------- terrain slope and aspect

def terrain_gradient(dem: Dem, x: np.ndarray, y: np.ndarray, lon: np.ndarray, lat: np.ndarray,
                     zone: np.ndarray, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground gradient at sample points, from heights on either side of each point.

    Heights are sampled SLOPE_HALF_M east, west, north and south of each point in its UTM
    grid (or one pixel away where the point's DEM is coarser), through Dem.sample, so cell
    edges, source priority and gaps work as for the profile itself.

    Args:
        dem: The DEM cells.
        x, y: Point coordinates in their UTM zone (metres).
        lon, lat: The same points in EPSG:4326.
        zone: EPSG code of each point's UTM zone.
        cell: Index of the DEM cell each point's own height came from (all >= 0).

    Returns:
        (gx, gy, north): dz/dx and dz/dy in the UTM grid (rise over run; NaN where an
        offset height is missing), and the grid bearing of true north at each point in
        degrees (the meridian convergence, measured rather than looked up, so its sign
        can't be wrong).
    """
    n = len(x)
    if not n:
        return np.empty(0), np.empty(0), np.empty(0)
    h = np.maximum(SLOPE_HALF_M, dem.res[cell])
    ox = np.concatenate([x + h, x - h, x, x])
    oy = np.concatenate([y, y, y + h, y - h])
    ozone = np.tile(zone, 4)
    olon, olat = np.empty(4 * n), np.empty(4 * n)
    north = np.empty(n)
    for z in np.unique(zone):
        sel = np.flatnonzero(ozone == z)
        olon[sel], olat[sel] = transformer(f"EPSG:{z}", "EPSG:4326").transform(ox[sel], oy[sel])
        own = np.flatnonzero(zone == z)
        # A step due north (true), seen in the grid.
        nx, ny = transformer("EPSG:4326", f"EPSG:{z}").transform(lon[own], lat[own] + 1e-4)
        north[own] = np.degrees(np.arctan2(np.asarray(nx) - x[own], np.asarray(ny) - y[own]))
    oz, _ = dem.sample(olon, olat)
    ze, zw, zn, zs = oz.reshape(4, n)
    return (ze - zw) / (2 * h), (zn - zs) / (2 * h), north


def grid_headings(xy: np.ndarray) -> np.ndarray:
    """Grid bearing (degrees, 0 = grid north, clockwise) of a line at each of its points.

    Args:
        xy: The part's densified points in UTM, in drawn order.

    Returns:
        One bearing per point, in the drawn direction (NaN for a part of one point).
    """
    if len(xy) < 2:
        return np.full(len(xy), np.nan)
    dx, dy = np.gradient(xy[:, 0]), np.gradient(xy[:, 1])
    return np.degrees(np.arctan2(dx, dy))


def terrain_angles(gx: np.ndarray, gy: np.ndarray, north: np.ndarray,
                   heading_grid: np.ndarray) -> dict[str, np.ndarray]:
    """Slope, aspect, heading and along/across slopes from a ground gradient.

    Args:
        gx, gy: dz/dx and dz/dy in the UTM grid.
        north: Grid bearing of true north at each point (degrees).
        heading_grid: Grid bearing of the way at each point, going downhill (degrees).

    Returns:
        slope_deg (steepest ground angle), aspect_deg (compass direction the ground faces,
        downhill, from true north; NaN where flatter than FLAT_DEG), heading_deg (the
        way's downhill direction, from true north), along_deg (ground angle along the
        heading, positive dropping) and cross_deg (ground angle across it, positive when
        the ground falls away to the right of someone facing the heading).
    """
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, -gy)) - north) % 360
    aspect = np.where(slope >= FLAT_DEG, aspect, np.nan)
    b = np.radians(heading_grid)
    ux, uy = np.sin(b), np.cos(b)               # unit vector along the heading
    along = np.degrees(np.arctan(-(gx * ux + gy * uy)))
    cross = np.degrees(np.arctan(-(gx * uy - gy * ux)))   # right of heading = (uy, -ux)
    return {"slope_deg": slope, "aspect_deg": aspect, "heading_deg": (heading_grid - north) % 360,
            "along_deg": along, "cross_deg": cross}


def sample_weights(d: np.ndarray) -> np.ndarray:
    """Length each sample of one part stands for: half the step to each neighbour.

    Samples are unevenly spaced (every OSM vertex is kept), so a share of samples is not a
    share of length; these weights make it one.

    Args:
        d: Distance of each sample along the part, increasing, in metres.

    Returns:
        One weight per sample, in metres. They sum to the part's length, d[-1] - d[0]; a
        part of one sample gets [0.0].
    """
    step = np.diff(d, prepend=d[:1], append=d[-1:])     # 0 before the first and after the last sample
    return (step[:-1] + step[1:]) / 2


def slope_bands(values: np.ndarray, weight: np.ndarray, prefix: str = "slope") -> dict[str, float]:
    """Share of a way's length in each steepness band, and at or over each threshold.

    Args:
        values: Angle at each sample in degrees, slope_deg or along_deg (NaN where unknown).
        weight: Length each sample stands for (sample_weights).
        prefix: First word of the column names: "slope" or "along".

    Returns:
        The eight shares in percent, keyed and ordered like SLOPE_BAND_COLUMNS with the
        prefix put in. They are shares of the length of every sample with a finite value,
        including ground under 10 degrees and stretches that climb (along_deg under 0),
        which are in no band. Each "over" share is exactly the sum of the bands from its
        threshold up. Empty when no value is finite or the finite ones have no length.
    """
    ok = np.isfinite(values)
    total = weight[ok].sum()
    if not total > 0:
        return {}
    # The first bin (0 to 10 degrees) has no column; values under 0 fall outside every bin.
    length, _ = np.histogram(values[ok], bins=[0, *SLOPE_BAND_EDGES], weights=weight[ok])
    bands = (100 * length[1:] / total).tolist()
    over = [sum(share for lo, share in zip(SLOPE_BAND_EDGES, bands) if lo >= deg) for deg in SLOPE_OVER_DEG]
    names = [c.replace("slope", prefix, 1) for c in SLOPE_BAND_COLUMNS]
    return dict(zip(names, bands + over))


def terrain_summary(slope: np.ndarray, aspect: np.ndarray, cross: np.ndarray, reversed_: bool,
                    weight: np.ndarray | None = None, along: np.ndarray | None = None) -> dict:
    """Per-way summary of its samples' terrain angles (way_elevation columns).

    Args:
        slope, aspect, cross: The way's samples' slope_deg, aspect_deg and cross_deg.
        reversed_: The way as a whole is drawn uphill (it ends higher than it starts).
        weight: Length each sample stands for (sample_weights). None leaves out the bands.
        along: The samples' along_deg. None leaves out the bands.

    Returns:
        slope_max_deg, slope_p90_deg, slope_mean_deg, cross_p90_deg (absolute),
        aspect_main_deg (circular mean), aspect_main (8-point compass), aspect_spread
        (0 = all one direction, 1 = no main direction), heading_reversed (0/1) and, given
        weight and along, the BAND_COLUMNS. Only the bands are weighted by length; the
        other figures count every sample once. Figures without any finite sample are left
        out.
    """
    out = {"heading_reversed": int(reversed_)}
    s = slope[np.isfinite(slope)]
    if len(s):
        out |= {"slope_max_deg": float(s.max()), "slope_p90_deg": float(np.percentile(s, 90)),
                "slope_mean_deg": float(s.mean())}
    c = np.abs(cross[np.isfinite(cross)])
    if len(c):
        out["cross_p90_deg"] = float(np.percentile(c, 90))
    a = np.radians(aspect[np.isfinite(aspect)])
    if len(a):
        e, n = np.sin(a).mean(), np.cos(a).mean()
        main = math.degrees(math.atan2(e, n)) % 360
        out |= {"aspect_main_deg": main, "aspect_main": COMPASS[int((main + 22.5) // 45) % 8],
                "aspect_spread": 1 - math.hypot(e, n)}
    if weight is not None and along is not None:
        out |= slope_bands(slope, weight) | slope_bands(along, weight, prefix="along")
    return out


def profile_along(d: np.ndarray, z: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Along-line ground angle from the profile itself, for the self-check.

    Args:
        d: Distance of each sample along the part (metres), z: heights (NaN allowed),
        h: half-window per sample (metres).

    Returns:
        Degrees, positive dropping in the drawn direction; NaN where the window leaves
        the part or there are fewer than two heights.
    """
    ok = np.isfinite(z)
    out = np.full(len(d), np.nan)
    if ok.sum() < 2:
        return out
    dv, zv = d[ok], z[ok]
    inside = (d - h >= dv[0]) & (d + h <= dv[-1])
    lo, hi = np.interp(d - h, dv, zv), np.interp(d + h, dv, zv)
    out[inside] = np.degrees(np.arctan((lo - hi) / (2 * h)))[inside]
    return out


# ---------------------------------------------------------------- lines

def ground_lengths(geoms) -> np.ndarray:
    """Geodesic (WGS84) length of each geometry in metres."""
    geod = pyproj.Geod(ellps="WGS84")
    return np.array([geod.geometry_length(g) for g in geoms])


def measure_lines(ways: gpd.GeoDataFrame, dem: Dem, sink=None) -> tuple[list[dict], list, dict]:
    """Sample and measure every line ski way.

    Ways are handled in batches of nearby ways (sorted along a Hilbert curve), so the DEM
    cells they need stay in memory.

    Args:
        ways: Line ski ways (layers lines and multilinestrings).
        dem: The DEM cells.
        sink: Called once per batch with that batch's terrain samples (ways of
            SAMPLE_KINDS, samples with a height) as a dict of equal-length arrays:
            way (row in `ways`), part, seq, dist_m, lon, lat, z, slope_deg, aspect_deg,
            heading_deg, along_deg, cross_deg, dem_source. None skips them.

    Returns:
        (rows, profiles, check): one measures row per way (same order as `ways`), one 3D
        MultiLineString (or None if no sample had data) per way, and the along-slope
        self-check: n, median and p90 of the gap in degrees between the along-way slope
        from the gradient and from the profile, on 1 m data.
    """
    order = np.argsort(ways.geometry.hilbert_distance().to_numpy(), kind="stable")
    rows: list = [None] * len(ways)
    profiles: list = [None] * len(ways)
    geoms = ways.geometry.to_numpy()
    lengths = ground_lengths(geoms)
    kinds = ways["kind"].to_numpy()
    gaps = []
    done = 0
    for start in range(0, len(order), BATCH_WAYS):
        batch = order[start:start + BATCH_WAYS]
        # Spacing: the finest DEM whose box meets the way; 1 m in most places.
        spacing = np.full(len(batch), MAX_SPACING_M)
        hits_w, hits_c = dem.tree.query(geoms[batch], predicate="intersects")
        if len(hits_w):
            finest = pd.Series(dem.res[hits_c]).groupby(hits_w).min()
            spacing[finest.index.to_numpy()] = finest.to_numpy()
        spacing = np.clip(spacing, MIN_SPACING_M, MAX_SPACING_M)
        cents = shapely.centroid(geoms[batch])
        zones = np.array([utm_epsg(c.x, c.y) for c in cents])
        # Densify every part in its way's UTM zone.
        part_coords = []   # per batch way: list of (x, y) arrays in UTM, one per part
        for k, w in enumerate(batch):
            t = transformer("EPSG:4326", f"EPSG:{zones[k]}")
            local = shapely.transform(geoms[w], lambda xy, t=t: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))
            dense = shapely.segmentize(local, spacing[k])
            part_coords.append([shapely.get_coordinates(p) for p in shapely.get_parts(dense)])
        # Back to lon/lat, all points of the batch together, then sample.
        lon, lat, owner = [], [], []
        for k, parts in enumerate(part_coords):
            t = transformer(f"EPSG:{zones[k]}", "EPSG:4326")
            for p, xy in enumerate(parts):
                x, y = t.transform(xy[:, 0], xy[:, 1])
                lon.append(np.asarray(x))
                lat.append(np.asarray(y))
                owner.append(np.full(len(xy), k))
        lon, lat, owner = np.concatenate(lon), np.concatenate(lat), np.concatenate(owner)
        z, cell = dem.sample(lon, lat)
        # Terrain gradient at the samples of runs, run routes and lifts.
        x = np.concatenate([xy[:, 0] for parts in part_coords for xy in parts])
        y = np.concatenate([xy[:, 1] for parts in part_coords for xy in parts])
        terrain = np.isin(kinds[batch][owner], list(SAMPLE_KINDS)) & np.isfinite(z) & (cell >= 0)
        gx, gy, north = np.full(len(z), np.nan), np.full(len(z), np.nan), np.full(len(z), np.nan)
        t = np.flatnonzero(terrain)
        gx[t], gy[t], north[t] = terrain_gradient(dem, x[t], y[t], lon[t], lat[t], zones[owner[t]], cell[t])
        out = []
        pos = 0
        for k, w in enumerate(batch):
            parts, prof, cells, spans = [], [], [], []
            for xy in part_coords[k]:
                n = len(xy)
                zz, cc = z[pos:pos + n], cell[pos:pos + n]
                d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
                parts.append((d, zz))
                spans.append((pos, n, d))
                ok = np.isfinite(zz)
                if ok.sum() >= 2:
                    prof.append(np.column_stack([lon[pos:pos + n][ok], lat[pos:pos + n][ok], zz[ok]]))
                cells.append(cc[cc >= 0])
                pos += n
            used = np.concatenate(cells) if cells else np.empty(0, dtype=int)
            m = measure_line(parts, float(lengths[w]))
            n_samples = sum(len(d) for d, _ in parts)
            rows[w] = describe(kinds[w], m, used, n_samples, dem, spacing[k])
            profiles[w] = shapely.MultiLineString([shapely.LineString(p) for p in prof]) if prof else None
            if kinds[w] not in SAMPLE_KINDS:
                continue
            # The way as a whole is drawn uphill (heading_reversed) when it ends higher than it starts.
            reversed_ = m.get("drop_m") is not None and m["drop_m"] < 0
            utm_length = sum(float(d[-1]) for _, _, d in spans)
            scale = lengths[w] / utm_length if utm_length > 0 else 1.0
            way_cols, weights = [], []
            for p, (start, n, d) in enumerate(spans):
                sl = slice(start, start + n)
                # The parts of a merged way can be in any order, so whether the way as a whole
                # ends higher says nothing about one part. For a way of one part it is the same.
                heights = z[sl][np.isfinite(z[sl])]
                part_reversed = len(heights) > 0 and heights[-1] > heights[0]
                heading = grid_headings(np.column_stack([x[sl], y[sl]])) + (180.0 if part_reversed else 0.0)
                ang = terrain_angles(gx[sl], gy[sl], north[sl], heading)
                keep = terrain[sl]
                h = np.maximum(SLOPE_HALF_M, dem.res[np.maximum(cell[sl], 0)])
                fine = keep & (dem.res[np.maximum(cell[sl], 0)] < FINE_RES_M)
                drawn_along = -ang["along_deg"] if part_reversed else ang["along_deg"]
                gap = np.abs(profile_along(d, z[sl], h) - drawn_along)[fine][::CHECK_EVERY]
                gaps.append(gap[np.isfinite(gap)])
                way_cols.append({"way": np.full(keep.sum(), w), "part": np.full(keep.sum(), p),
                                 "seq": np.flatnonzero(keep), "dist_m": d[keep] * scale,
                                 "lon": lon[sl][keep], "lat": lat[sl][keep], "z": z[sl][keep],
                                 **{c: v[keep] for c, v in ang.items()},
                                 "dem_source": dem.source[cell[sl][keep]]})
                # Kept apart from way_cols, whose arrays all end up in way_samples.
                weights.append((sample_weights(d) * scale)[keep])
            if way_cols:
                cols = {c: np.concatenate([wc[c] for wc in way_cols]) for c in way_cols[0]}
                rows[w] |= terrain_summary(cols["slope_deg"], cols["aspect_deg"], cols["cross_deg"], reversed_,
                                           weight=np.concatenate(weights), along=cols["along_deg"])
                out.append(cols)
        if sink is not None and out:
            sink({c: np.concatenate([o[c] for o in out]) for c in out[0]})
        done += len(batch)
        if (start // BATCH_WAYS) % 20 == 0:
            log.info("  lines: %d / %d ways", done, len(order))
    gaps = np.concatenate(gaps) if gaps else np.empty(0)
    check = {"n": int(len(gaps)),
             "median_gap_deg": round(float(np.median(gaps)), 3) if len(gaps) else None,
             "p90_gap_deg": round(float(np.percentile(gaps, 90)), 3) if len(gaps) else None}
    return rows, profiles, check


def describe(kind: str, m: dict, used: np.ndarray, n_samples: int, dem: Dem, spacing: float) -> dict:
    """Add the DEM bookkeeping (source, resolution, counts) and flags to a way's measures.

    Args:
        kind: The way's kind.
        m: Its measures.
        used: Index of the DEM cell behind each sample that has data.
        n_samples: Number of samples, with or without data.
        dem: The DEM cells.
        spacing: Sample spacing in metres.

    Returns:
        The full way_elevation row (without layer, osm_key, kind, name, resort).
    """
    sources = Counter(dem.source[used]) if len(used) else Counter()
    res = dem.res[used] if len(used) else np.empty(0)
    coarsest = float(res.max()) if len(res) else None
    datums = set(dem.datum[used]) if len(used) else set()
    flags = line_flags(kind, m, len(used), n_samples, set(sources), datums, coarsest)
    return m | {
        "dem_source": sources.most_common(1)[0][0] if sources else None,
        "dem_sources": ";".join(sorted(sources)) or None,
        "dem_res_m": coarsest, "share_1m": float((res < FINE_RES_M).mean()) if len(res) else None,
        "vertical_datum": ";".join(sorted(datums)) or None,
        "spacing_m": float(spacing), "n_samples": int(n_samples), "nodata_samples": int(n_samples - len(used)),
        "flags": ";".join(flags) or None,
    }


# ---------------------------------------------------------------- polygons

def measure_areas(ways: gpd.GeoDataFrame, dem: Dem) -> list[dict]:
    """Min, max and mean height of every polygon ski way.

    Each polygon is split between the cells that cover it, best cell first: a cell
    measures the part of the polygon inside its valid-data outline that no better cell
    has measured. exactextract weights partial pixels by how much of them is inside.

    Args:
        ways: Polygon ski ways.
        dem: The DEM cells.

    Returns:
        One row per polygon (same order as `ways`).
    """
    import rasterio
    from exactextract import exact_extract

    geoms = ways.geometry.to_numpy()
    # OSM outlines can be invalid (self-touching rings); GEOS set operations need valid input.
    left = [polygonal(shapely.make_valid(g)) for g in geoms]
    acc = [{"count": 0.0, "sum": 0.0, "min": math.inf, "max": -math.inf, "cells": []} for _ in geoms]
    valid = np.array([None if g is None else shapely.make_valid(g) for g in dem.index.geometry.to_numpy()],
                     dtype=object)
    hit_poly, hit_cell = dem.tree.query(geoms, predicate="intersects")
    by_cell = pd.Series(hit_poly).groupby(hit_cell).apply(list)
    for n, (i, polys) in enumerate(sorted(by_cell.items())):
        if valid[i] is None:
            continue
        pieces, owners = [], []
        for p in polys:
            if left[p] is None or left[p].is_empty:
                continue
            # Intersections can return lines or points along shared edges; exactextract
            # wants one geometry type, so only the polygon parts are kept.
            piece = polygonal(shapely.intersection(left[p], valid[i]))
            if piece is None:
                continue
            left[p] = polygonal(shapely.difference(left[p], valid[i]))
            pieces.append(piece)
            owners.append(p)
        if not pieces:
            continue
        with rasterio.open(dem.dem_dir / dem.index.at[i, "path"]) as ds:
            frame = gpd.GeoDataFrame(geometry=pieces, crs=4326).to_crs(ds.crs)
            stats = exact_extract(ds, frame, ["count", "sum", "min", "max"], output="pandas")
        for p, (_, s) in zip(owners, stats.iterrows()):
            if not s["count"] or not np.isfinite(s["count"]):
                continue
            a = acc[p]
            a["count"] += float(s["count"])
            a["sum"] += float(s["sum"])
            a["min"], a["max"] = min(a["min"], float(s["min"])), max(a["max"], float(s["max"]))
            a["cells"].append(i)
        if n % 500 == 0:
            log.info("  areas: %d / %d cells", n, len(by_cell))
    rows = []
    area = gpd.GeoSeries(geoms, crs=4326).to_crs(EQUAL_AREA_CRS).area.to_numpy()
    left_area = gpd.GeoSeries([g if g is not None else shapely.Polygon() for g in left],
                              crs=4326).to_crs(EQUAL_AREA_CRS).area.to_numpy()
    kinds = ways["kind"].to_numpy()
    for p, a in enumerate(acc):
        has = a["count"] > 0
        m = {"ele_min": a["min"] if has else None, "ele_max": a["max"] if has else None,
             "ele_mean": a["sum"] / a["count"] if has else None,
             "area_m2": float(area[p]), "covered_share": float(1 - left_area[p] / area[p]) if area[p] else None}
        used = np.array(a["cells"], dtype=int)
        row = describe(kinds[p], m, used, max(len(used), 1), dem, float("nan"))
        # Polygons have no samples; partial_data means part of the area had no data.
        flags = [f for f in (row["flags"] or "").split(";") if f and f != "partial_data"]
        if has and m["covered_share"] is not None and m["covered_share"] < 0.99:
            flags.append("partial_data")
        row.update(flags=";".join(flags) or None, n_samples=None, nodata_samples=None, spacing_m=None)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- run areas

def area_step(area_m2: float) -> float:
    """Width of the grid cells for a run area.

    Args:
        area_m2: Size of the area in square metres.

    Returns:
        The width in metres, within AREA_STEP_RANGE_M: the widest cell, or a narrower one
        that gives a small area about AREA_MIN_CELLS cells.
    """
    return float(np.clip(math.sqrt(area_m2 / AREA_MIN_CELLS), *AREA_STEP_RANGE_M))


def area_grid(poly: shapely.Geometry, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lay a square grid over a polygon and weigh each cell by how much of it lies inside.

    The grid's edges are multiples of step, so the same polygon always gets the same cells.

    Args:
        poly: A Polygon or MultiPolygon, holes allowed, in a CRS in metres.
        step: Width of the cells in metres.

    Returns:
        (x, y, weight), one entry per cell that lies at least partly inside, row by row
        from the north-west: the coordinates of its centre in the polygon's CRS, and the
        square metres of it inside the polygon. The weights add up to the polygon's area.
        The centre of a cell at the rim can lie just outside.
    """
    from exactextract import exact_extract
    from exactextract.raster import NumPyRasterSource

    minx, miny, maxx, maxy = poly.bounds
    xmin, ymin = math.floor(minx / step) * step, math.floor(miny / step) * step
    cols, rows = math.ceil(maxx / step) - math.floor(minx / step), math.ceil(maxy / step) - math.floor(miny / step)
    ymax = ymin + rows * step
    # The cells carry their own numbers, row 0 on top, so that the values read back say which cells were met.
    ids = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    source = NumPyRasterSource(ids, xmin, ymin, xmin + cols * step, ymax)
    frame = gpd.GeoDataFrame(geometry=[poly], crs=EQUAL_AREA_CRS)    # exactextract needs a CRS but uses none here
    found = exact_extract(source, frame, ["values", "coverage"], output="pandas").iloc[0]
    row, col = np.divmod(found["values"], cols)
    return xmin + (col + 0.5) * step, ymax - (row + 0.5) * step, found["coverage"] * step ** 2


class Surface(NamedTuple):
    """Heights and gradient of the ground on a square grid, read between the cells.

    Attributes:
        x0, y0: Centre of cell [0, 0], the one in the south-west corner of the grid, in metres.
        step: Width of the cells in metres.
        z: Height of each cell's centre in metres, NaN where unknown. Like gx and gy it is
            indexed [row to the north, column to the east].
        gx, gy: Gradient at each cell's centre, dz/dx and dz/dy: metres of height per
            metre to the east and to the north, so it points uphill.
    """
    x0: float
    y0: float
    step: float
    z: np.ndarray
    gx: np.ndarray
    gy: np.ndarray

    @property
    def path_step(self) -> float:
        """Length of one step of a path over this ground, in metres: one cell, within PATH_STEP_RANGE_M."""
        return float(np.clip(self.step, *PATH_STEP_RANGE_M))

    def read(self, grid: np.ndarray, x, y) -> np.ndarray:
        """One of the grids at some points, bilinear between the four cells around each.

        Args:
            grid: z, gx or gy of this surface.
            x, y: Coordinates of the points, arrays of equal length.

        Returns:
            One value per point: NaN where one of its cells has none, and the value at the
            rim for a point outside the grid.
        """
        row, col = (np.asarray(y) - self.y0) / self.step, (np.asarray(x) - self.x0) / self.step
        return map_coordinates(grid, [row, col], order=1, mode="nearest", prefilter=False)

    def at(self, x: float, y: float) -> tuple[float, float, float]:
        """Height and gradient at one point, bilinear between the four cells around it.

        Args:
            x, y: Coordinates of the point.

        Returns:
            (z, gx, gy): the height in metres and the gradient as in the grids of this
            surface, uphill to the east and to the north. Each is NaN where one of the
            cells around the point has no value for it.
        """
        return tuple(float(self.read(grid, [x], [y])[0]) for grid in (self.z, self.gx, self.gy))


def nearest_ring(poly: shapely.Geometry, x: float, y: float) -> tuple[shapely.LineString, float, float]:
    """The ring of a polygon's outline that lies nearest to a point.

    Args:
        poly: A Polygon or MultiPolygon. The edge of a hole counts as outline.
        x, y: The point.

    Returns:
        (ring, along, distance): the ring as a closed line, the position on it nearest to
        the point (its foot) in metres from the ring's first vertex, and how far the point
        lies from it.
    """
    point = shapely.Point(x, y)
    rings = shapely.get_parts(shapely.boundary(poly))
    distances = shapely.distance(rings, point)
    ring = rings[distances.argmin()]
    return ring, ring.project(point), float(distances.min())


def lowest_point(surface: Surface, points) -> tuple[int, float] | None:
    """The lowest of the points a path has reached.

    Args:
        surface: The ground.
        points: The points of the path, one (x, y) each.

    Returns:
        (k, z): the number of the lowest point, the first one if several are equally low,
        and its height in metres. None when no point has a height.
    """
    z = surface.read(surface.z, *np.transpose(points))
    if not np.isfinite(z).any():
        return None
    k = int(np.nanargmin(z))
    return k, float(z[k])


def outline_exit(surface: Surface, poly: shapely.Geometry, points: np.ndarray,
                 stop_z: float = -math.inf) -> tuple[float | None, np.ndarray | None]:
    """The way out of a dip along the outline, for a path that no longer gets lower.

    The bottom of the dip is the lowest position of the outline less than one step from the
    path's lowest point. From there the outline is followed in both directions, up to the
    first point that is lower than all the path has reached. The direction that climbs less
    counts, however long it is.

    Args:
        surface: The ground.
        poly: The area.
        points: The points of the path so far, one row (x, y) each.
        stop_z: Height at which the path ends. A point at or under it ends the way out too.

    Returns:
        (rise, way): how far the way out climbs above the bottom of the dip, in metres, and
        its points about every metre, one row (x, y) each, from the bottom to the first
        lower point. When the bottom itself is at or under stop_z the rise is 0 and the way
        is that one position. (None, None) when the path's lowest point lies further than
        one step from the outline (caught inside the area), or when neither direction leads
        to a lower point without crossing a gap in the heights.
    """
    lowest = lowest_point(surface, points)
    if lowest is None:
        return None, None
    k, lowest_z = lowest
    ring, foot, distance = nearest_ring(poly, *points[k])
    if distance > surface.path_step:
        return None, None
    # Positions all round the ring, about every metre, counted from the foot and not from the ring's first vertex:
    # otherwise the rise would depend on where the outline happens to start.
    n = math.ceil(ring.length)
    ahead = np.arange(n) * ring.length / n
    spots = shapely.get_coordinates(shapely.line_interpolate_point(ring, (foot + ahead) % ring.length))
    z = surface.read(surface.z, *spots.T)
    # The bottom is looked for once. Repeated from the place found, the search would slide over a low hump and on
    # down the mountain.
    near = np.where(np.minimum(ahead, ring.length - ahead) < surface.path_step, z, np.nan)
    if not np.isfinite(near).any():
        return None, None
    bottom = np.nanargmin(near)
    if z[bottom] <= stop_z:
        return 0.0, spots[[bottom]]
    # The path can have been lower inside than the outline is beside it. A way out that ends above the path's own
    # lowest point would lead it back into the same dip for ever.
    bottom_z = min(z[bottom], lowest_z)
    ways = []
    for direction in (1, -1):
        order = (bottom + direction * np.arange(n)) % n
        lower = (z[order] < bottom_z - PATH_GAIN_M) | (z[order] <= stop_z)
        if lower.any():
            way = order[:lower.argmax() + 1]
            if np.isfinite(z[way]).all():
                ways.append((float(z[way].max() - bottom_z), spots[way]))
    return min(ways, key=lambda found: found[0], default=(None, None))


def downhill_path(surface: Surface, poly: shapely.Geometry, start: tuple[float, float],
                  stop_z: float) -> tuple[np.ndarray, bool, float | None]:
    """Follow the slope down through an area, along its outline where the slope leads out of it.

    Each step goes against the gradient, read anew at every point. Where it would leave the
    area, the path takes a step along the outline to the lower side instead, also chosen
    anew at every point: a path that kept its side would climb past dips of any depth. A
    path that has not got lower for PATH_PATIENCE_M is caught. It then goes on only if a
    way out along the outline climbs less than PATH_RISE_M (outline_exit).

    Args:
        surface: The ground.
        poly: The area.
        start: Where the path begins (x, y).
        stop_z: Height at which it ends: at the first point at or under it.

    Returns:
        (points, down, rise): the points visited, one row (x, y) each, which can repeat;
        whether the path got down to stop_z (False: it is stuck); and a rise along the
        outline in metres. For a path that got down that is the highest rise of its ways
        out, None if it took none or none of them climbs. For a stuck one it is the rise
        that stopped it, None if it got stuck inside the area or its ring of the outline
        has no lower point.
    """
    shapely.prepare(poly)               # makes the many tests for "inside" fast
    step = surface.path_step
    points = [tuple(start)]
    passed = []                         # rises of the ways out taken so far
    z, gx, gy = surface.at(*start)
    reference, since = z, 0.0           # the last height that counted as lower, and the metres walked since
    ring, along = None, 0.0             # the ring being followed (None: coming from inside), and the position on it
    while not z <= stop_z:              # also entered without a height (NaN)
        steepness = math.hypot(gx, gy)
        if math.isnan(z) or not steepness > 0 or since >= PATH_PATIENCE_M:
            rise, way = outline_exit(surface, poly, np.array(points), stop_z)
            if rise is None or rise >= PATH_RISE_M:
                return np.array(points), False, rise
            passed.append(rise)
            # The steps to and fro in the dip are left out.
            k, _ = lowest_point(surface, points)
            points = points[:k + 1] + [tuple(p) for p in way]
            z, gx, gy = surface.at(*points[-1])
            reference, since, ring = z, 0.0, None
            continue
        x, y = points[-1]
        x, y = x - step * gx / steepness, y - step * gy / steepness
        if shapely.contains_xy(poly, x, y):
            ring = None
            z, gx, gy = surface.at(x, y)
        else:
            if ring is None:
                ring, along, _ = nearest_ring(poly, *points[-1])
            # A ring is closed and can start anywhere, hence the modulo.
            sides = np.array([along + step, along - step]) % ring.length
            spots = shapely.get_coordinates(shapely.line_interpolate_point(ring, sides))
            # A side without a height counts as the higher one.
            side = np.nan_to_num(surface.read(surface.z, *spots.T), nan=math.inf).argmin()
            along, (x, y) = sides[side], spots[side]
            z, gx, gy = surface.at(x, y)
        points.append((x, y))
        # A whole step, also where the point lies nearer: on a ring about as long as a step the path comes back to the
        # same place, and metres really walked might never add up to PATH_PATIENCE_M.
        since += step
        if z < reference - PATH_GAIN_M:
            reference, since = z, 0.0
    return np.array(points), True, max(passed, default=0.0) or None


def area_path(surface: Surface, poly: shapely.Geometry, x: np.ndarray, y: np.ndarray, z: np.ndarray,
              weight: np.ndarray) -> tuple[shapely.LineString | None, bool, float | None]:
    """The most downhill path from the highest tenth of an area to its lowest tenth.

    The tenths are shares of the ground (PATH_END_SHARE), not of the height. Where the path
    gets stuck, the straight line between the middles of the two tenths takes its place.

    Args:
        surface: The ground.
        poly: The area.
        x, y, z, weight: The cells of the area's grid that have a height (area_grid):
            centre, height and square metres inside the area.

    Returns:
        (path, straight, rise). The path is a line of (x, y) points in the area's CRS;
        straight is True when it is the straight line instead, which has two points with the
        mean heights of the two tenths as z; rise is that of downhill_path. (None, False,
        None) for level ground, and for a stuck area whose two middles are less than one
        cell apart, so that no direction leads down.
    """
    low, high = np.quantile(z, [PATH_END_SHARE, 1 - PATH_END_SHARE], weights=weight, method="inverted_cdf")
    if high - low < PATH_MIN_DROP_M:
        return None, False, None
    # The middles of the two tenths, as (x, y, mean height).
    top, bottom = ([float(np.average(v[tenth], weights=weight[tenth])) for v in (x, y, z)]
                   for tenth in (z >= high, z <= low))
    # The middle of the top tenth can lie outside the area or between two summits: start at the cell nearest to it.
    cells = np.flatnonzero(z >= high)
    inside = shapely.contains_xy(poly, x[cells], y[cells])
    if inside.any():
        cells = cells[inside]
    start = cells[np.hypot(x[cells] - top[0], y[cells] - top[1]).argmin()]
    points, down, rise = downhill_path(surface, poly, (x[start], y[start]), low)
    if down:
        return shapely.remove_repeated_points(shapely.LineString(points)), False, rise
    if math.dist(top[:2], bottom[:2]) < surface.step:
        return None, False, None
    return shapely.LineString([top, bottom]), True, rise


def p90_by_area(values: np.ndarray, weight: np.ndarray) -> float:
    """The value that at most a tenth of an area exceeds.

    Args:
        values: One value per cell, at least one of them finite. NaN where unknown: such
            cells do not count.
        weight: Square metres each cell stands for.

    Returns:
        The 90th percentile weighted by area, always the value of one of the cells.
    """
    known = np.isfinite(values)
    return float(np.percentile(values[known], 90, weights=weight[known], method="inverted_cdf"))


def ground_summary(slope_deg: np.ndarray, aspect_deg: np.ndarray, weight: np.ndarray) -> dict:
    """Slope and aspect figures of the ground of an area (way_elevation columns).

    The same figures as those of a line (terrain_summary), but all of them weighted by area.

    Args:
        slope_deg, aspect_deg: Angles at the area's cells (terrain_angles), NaN where unknown.
        weight: Square metres each cell stands for.

    Returns:
        slope_mean_deg, slope_p90_deg (a tenth of the area is steeper), slope_max_deg, the
        SLOPE_BAND_COLUMNS, aspect_main_deg (circular mean), aspect_main (8-point compass)
        and aspect_spread (0 = all one direction, 1 = no main direction). Each figure is
        made from the cells that have its own angle, and left out when there is none.
    """
    out = slope_bands(slope_deg, weight)
    known = np.isfinite(slope_deg)
    if known.any():
        out |= {"slope_mean_deg": float(np.average(slope_deg[known], weights=weight[known])),
                "slope_p90_deg": p90_by_area(slope_deg, weight), "slope_max_deg": float(slope_deg[known].max())}
    known = np.isfinite(aspect_deg)
    if known.any():
        aspect, w = np.radians(aspect_deg[known]), weight[known]
        e, n = np.average(np.sin(aspect), weights=w), np.average(np.cos(aspect), weights=w)
        main = math.degrees(math.atan2(e, n)) % 360
        out |= {"aspect_main_deg": main, "aspect_main": COMPASS[int((main + 22.5) // 45) % 8],
                "aspect_spread": 1 - math.hypot(e, n)}
    return out


def direction_grades(dem: Dem, poly: shapely.Geometry, x: np.ndarray, y: np.ndarray, epsg: int,
                     bearing: float) -> np.ndarray:
    """Grade of the ground in one direction, over GRADE_WINDOW_M centred on each cell of an area.

    Args:
        dem: The DEM cells.
        poly: The area, in its UTM zone.
        x, y: Centres of the cells, in the same zone.
        epsg: EPSG code of that zone.
        bearing: The direction as a grid bearing (degrees, 0 = grid north, clockwise).

    Returns:
        One grade per cell in percent, positive where the ground drops in that direction.
        NaN where an end of the window lies outside the area or has no height.
    """
    half = GRADE_WINDOW_M / 2
    dx, dy = half * math.sin(math.radians(bearing)), half * math.cos(math.radians(bearing))
    shapely.prepare(poly)               # makes the many tests for "inside" fast
    fits = np.flatnonzero(shapely.contains_xy(poly, x - dx, y - dy) & shapely.contains_xy(poly, x + dx, y + dy))
    ends = np.concatenate([x[fits] - dx, x[fits] + dx]), np.concatenate([y[fits] - dy, y[fits] + dy])
    z, _ = dem.sample(*transformer(f"EPSG:{epsg}", "EPSG:4326").transform(*ends))
    behind, ahead = z.reshape(2, -1)
    grades = np.full(len(x), np.nan)
    grades[fits] = 100 * (behind - ahead) / GRADE_WINDOW_M
    return grades


def direction_summary(along_deg: np.ndarray, cross_deg: np.ndarray, weight: np.ndarray, grades: np.ndarray) -> dict:
    """Figures of an area that is measured in one straight direction (way_elevation columns).

    Args:
        along_deg, cross_deg: Ground angle along and across the direction at the area's
            cells (terrain_angles), NaN where unknown.
        weight: Square metres each cell stands for.
        grades: Grade around each cell in percent (direction_grades), NaN where unknown.

    Returns:
        The ALONG_BAND_COLUMNS, cross_p90_deg (absolute), avg_grade_pct (the mean of
        tan(along_deg), negative when the direction leads uphill), max_grade_pct and
        p90_grade_pct (sizes of the grades, up or down; that of avg_grade_pct when there is
        no grade). All are weighted by area and made from the cells that have the value.
        Empty when no cell has an angle.
    """
    known = np.isfinite(along_deg)
    if not known.any():
        return {}
    average = 100 * float(np.average(np.tan(np.radians(along_deg[known])), weights=weight[known]))
    size = np.abs(grades)
    if not np.isfinite(size).any():
        size = np.full(len(along_deg), abs(average))
    return {"avg_grade_pct": average, "max_grade_pct": float(np.nanmax(size)), "p90_grade_pct": p90_by_area(size, weight),
            "cross_p90_deg": p90_by_area(np.abs(cross_deg), weight), **slope_bands(along_deg, weight, prefix="along")}


def area_surface(dem: Dem, poly: shapely.Geometry, step: float, epsg: int) -> tuple[Surface, np.ndarray, np.ndarray]:
    """Read the ground of an area, and a little around it, from the DEM.

    Args:
        dem: The DEM cells.
        poly: The area, in its UTM zone.
        step: Width of the grid cells in metres. They are those of area_grid(poly, step).
        epsg: EPSG code of the zone.

    Returns:
        (surface, cell, north). The surface reaches three steps beyond the outline, so that
        a point on the outline can be read between cells; further out it has no heights.
        The two arrays are indexed like its grids: the index of the DEM cell each height
        came from (-1 where none) and the grid bearing of true north (terrain_gradient; NaN
        where there is no height).
    """
    x, y, _ = area_grid(poly.buffer(3 * step), step)
    lon, lat = transformer(f"EPSG:{epsg}", "EPSG:4326").transform(x, y)
    z, cell = dem.sample(lon, lat)
    gx, gy, north = np.full((3, len(z)), np.nan)
    has = np.flatnonzero(cell >= 0)
    gx[has], gy[has], north[has] = terrain_gradient(dem, x[has], y[has], lon[has], lat[has],
                                                    np.full(len(has), epsg), cell[has])
    x0, y0 = float(x.min()), float(y.min())
    place = np.rint((y - y0) / step).astype(int), np.rint((x - x0) / step).astype(int)

    def grid(values: np.ndarray, empty: float) -> np.ndarray:
        """Put one value per cell in its place in the grid, and `empty` everywhere else."""
        full = np.full([k.max() + 1 for k in place], empty, dtype=values.dtype)
        full[place] = values
        return full

    return Surface(x0, y0, step, grid(z, np.nan), grid(gx, np.nan), grid(gy, np.nan)), grid(cell, -1), grid(north, np.nan)


def measure_run_area(geom: shapely.Geometry, dem: Dem) -> tuple[dict, shapely.Geometry | None, dict | None]:
    """Measure the ground of one run area and find its way down.

    Args:
        geom: The area's polygon (EPSG:4326). An invalid outline is repaired first.
        dem: The DEM cells.

    Returns:
        (row, path, cells):
        row: the area's entry in the first list of measure_run_areas, still without the
            flag steep, and without PATH_COLUMNS and path_length_m if it has a path.
        path: its path as a LineString in lon/lat, or its straight line as a 3D
            MultiLineString (then row has the flag path_straight). None without either.
        cells: the arrays measure_run_areas gives its sink, without way. None when no cell
            has a height.
    """
    row = {"spacing_m": None, "n_samples": 0, "nodata_samples": 0, "rise_m": None, "extra_flags": []}
    geom = polygonal(shapely.make_valid(geom))
    if geom is None:                    # an outline without any extent
        return row, None, None
    epsg = utm_epsg(geom.centroid.x, geom.centroid.y)
    to_utm, to_lonlat = transformer("EPSG:4326", f"EPSG:{epsg}"), transformer(f"EPSG:{epsg}", "EPSG:4326")
    poly = shapely.transform(geom, lambda xy: np.column_stack(to_utm.transform(xy[:, 0], xy[:, 1])))
    step = area_step(poly.area)
    x, y, weight = area_grid(poly, step)
    surface, cell, north = area_surface(dem, poly, step, epsg)
    at = np.rint((y - surface.y0) / step).astype(int), np.rint((x - surface.x0) / step).astype(int)
    seq = np.flatnonzero(cell[at] >= 0)
    row |= {"spacing_m": step, "n_samples": len(x), "nodata_samples": len(x) - len(seq)}
    if not len(seq):
        return row, None, None
    # Holes must run the other way round than the outline, or their area would be added.
    geodesic = abs(pyproj.Geod(ellps="WGS84").geometry_area_perimeter(shapely.orient_polygons(geom))[0])
    scale = geodesic / weight.sum()     # over all cells, so that those without height keep their share of the area
    x, y, weight, at = x[seq], y[seq], weight[seq], tuple(k[seq] for k in at)
    z, gx, gy, cell, north = (grid[at] for grid in (surface.z, surface.gx, surface.gy, cell, north))

    path, straight = None, False
    if np.isfinite(gx + gy).any():      # without any slope nothing can be measured along a path
        path, straight, row["rise_m"] = area_path(surface, poly, x, y, z, weight)
    bearing = grid_headings(shapely.get_coordinates(path))[0] if straight else math.nan
    angles = terrain_angles(gx, gy, north, np.full(len(x), bearing))
    along, cross = angles["along_deg"], angles["cross_deg"]
    row |= ground_summary(angles["slope_deg"], angles["aspect_deg"], weight)
    if path is not None:
        px, py = to_lonlat.transform(*shapely.get_coordinates(path).T)
        if straight:
            row |= direction_summary(along, cross, weight, direction_grades(dem, poly, x, y, epsg, bearing))
            row["extra_flags"].append("path_straight")
            line = shapely.LineString(np.column_stack([px, py, shapely.get_coordinates(path, include_z=True)[:, 2]]))
            row["path_length_m"] = float(ground_lengths([line])[0])
            path = shapely.MultiLineString([line])
        else:
            path = shapely.LineString(np.column_stack([px, py]))
        # GEOS divides by zero for an outline parallel to the axes; the rectangle is right all the same.
        with np.errstate(divide="ignore", invalid="ignore"):
            corners = shapely.get_coordinates(shapely.minimum_rotated_rectangle(poly))
        if poly.area / np.hypot(*np.diff(corners[:3], axis=0).T).max() >= PATH_WIDE_M:
            row["extra_flags"].append("path_wide")
    if poly.area / dem.res[cell].max() ** 2 < FEW_PIXELS:
        row["extra_flags"].append("few_pixels")
    lon, lat = to_lonlat.transform(x, y)
    return row, path, {"seq": seq, "lon": lon, "lat": lat, "weight_m2": weight * scale, "z": z,
                       "slope_deg": angles["slope_deg"], "aspect_deg": angles["aspect_deg"],
                       "along_deg": along, "cross_deg": cross, "dem_source": dem.source[cell]}


def is_rising(row: dict) -> bool:
    """Whether the way down that was found for a run area does not lead down.

    Args:
        row: The area's entry in the first list of measure_run_areas.

    Returns:
        True if its path ends no lower than it starts, or if the ground on average does not
        drop in its straight direction. False for an area that has neither.
    """
    if row.get("path_length_m") is None:
        return False
    drop = row["avg_grade_pct"] if "path_straight" in row["extra_flags"] else row["drop_m"]
    return (drop or 0) <= 0


def measure_run_areas(ways: gpd.GeoDataFrame, dem: Dem, sink=None, path_sink=None) -> tuple[list[dict], list, dict]:
    """Steepness figures of every run area: of its ground, and of one way down it.

    The ground is measured on a grid, weighted by area. The way down is the most downhill
    path (area_path), measured by measure_lines like a run line. Where that path gets
    stuck, the ground is measured in the straight direction from top to bottom instead. No
    run line is looked at.

    Args:
        ways: The run areas (kind run_area), polygons in EPSG:4326.
        dem: The DEM cells.
        sink: Called with the cells that have a height, of many areas together: whenever at
            least SINK_CELLS have been collected, and once at the end. Gets a dict of
            equal-length arrays: way (row in `ways`), seq (number of the cell in its area's
            grid, row by row from the north-west, cells without height counted), lon, lat,
            weight_m2 (square metres of the cell inside the area; those of a whole grid add
            up to the area's geodesic size), z, slope_deg, aspect_deg, along_deg, cross_deg
            (both NaN unless the area is measured in the straight direction), dem_source.
            None skips them.
        path_sink: Called with the points of the paths, with the arrays that measure_lines
            gives its sink; way is the row in `ways`. The straight direction has no points.
            None skips them.

    Returns:
        (rows, paths, check):
        rows: one dict per area (same order as `ways`) with the columns of ground_summary;
            PATH_COLUMNS and path_length_m if it has a path (without ele_start, ele_end,
            drop_m, ascent_m and descent_m if it is measured in the straight direction);
            spacing_m, n_samples and nodata_samples of its grid; rise_m, the rise along the
            outline in metres (third value of area_path); and extra_flags, a list with any
            of steep, path_straight, path_wide and few_pixels, in this order.
        paths: one 3D MultiLineString in lon/lat per area: its path, or the straight line of
            two points. None for an area with neither.
        check: n, median_gap_deg and p90_gap_deg of the paths (see measure_lines);
            rising_pct, the share of the areas whose path or direction does not lead down
            (is_rising);
            straight_pct, the share measured in the straight direction (both in percent of
            the areas with a path or a direction); and passed, the number of areas whose
            path passed a rise along the outline. None where there is nothing to measure.
    """
    rows: list = [None] * len(ways)
    paths: list = [None] * len(ways)
    check = {"n": 0} | dict.fromkeys(("median_gap_deg", "p90_gap_deg", "rising_pct", "straight_pct", "passed"))
    if not len(ways):
        return rows, paths, check
    geoms = ways.geometry.to_numpy()
    batch, waiting = [], 0              # cells that sink has not got yet, and their number

    def write_batch() -> None:
        """Hand the collected cells to sink and start a new batch."""
        nonlocal batch, waiting
        if sink is not None and batch:
            sink({c: np.concatenate([cells[c] for cells in batch]) for c in batch[0]})
        batch, waiting = [], 0

    # Neighbours one after the other, so that the DEM cells they need stay in memory.
    order = np.argsort(ways.geometry.hilbert_distance().to_numpy(), kind="stable")
    for done, w in enumerate(order):
        rows[w], paths[w], cells = measure_run_area(geoms[w], dem)
        if sink is not None and cells is not None:
            batch.append({"way": np.full(len(cells["seq"]), w)} | cells)
            waiting += len(cells["seq"])
            if waiting >= SINK_CELLS:
                write_batch()
        if done % 500 == 0:
            log.info("  run areas: %d / %d", done, len(ways))
    write_batch()

    found = [w for w in order if paths[w] is not None]
    straight = [w for w in found if "path_straight" in rows[w]["extra_flags"]]
    traced = np.array([w for w in found if "path_straight" not in rows[w]["extra_flags"]], dtype=int)
    if len(traced):
        # A frame of their own: among the real lines the paths would get into way_samples and change the batches.
        frame = gpd.GeoDataFrame({"kind": ["run"] * len(traced)}, geometry=[paths[w] for w in traced], crs=4326)
        to_path_sink = None if path_sink is None else lambda cols: path_sink(cols | {"way": traced[cols["way"]]})
        log.info("  run areas: measuring %d paths", len(traced))
        measured, profiles, gaps = measure_lines(frame, dem, sink=to_path_sink)
        check |= gaps
        for w, m, profile in zip(traced, measured, profiles):
            rows[w] |= {c: m.get(c) for c in PATH_COLUMNS} | {"path_length_m": m["length_2d_m"]}
            paths[w] = profile
    for w in found:
        if (rows[w]["max_grade_pct"] or 0) > STEEP_PCT:
            rows[w]["extra_flags"].insert(0, "steep")
    if found:
        check |= {"rising_pct": 100 * sum(is_rising(rows[w]) for w in found) / len(found),
                  "straight_pct": 100 * len(straight) / len(found),
                  "passed": sum(rows[w]["rise_m"] is not None for w in traced)}
    return rows, paths, check


# ---------------------------------------------------------------- OSM ele tags

def parse_ele(text) -> float | None:
    """Read an OSM ele value in metres.

    Args:
        text: The tag value, such as "1234", "1234 m", "1,234", "1234,5", "4050 ft" or
            "4050'".

    Returns:
        The height in metres, or None if there is no number.
    """
    if not isinstance(text, str):
        return None
    t = text.strip()
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?\D*", t):   # thousands separators
        t = t.replace(",", "")
    m = re.search(r"-?\d+(?:[.,]\d+)?", t)
    if not m:
        return None
    value = float(m.group().replace(",", "."))
    return value * 0.3048 if re.search(r"ft|feet|'", t, re.I) else value


def check_ele_tags(gpkg: Path, dem: Dem) -> tuple[list[dict], dict]:
    """Compare OSM ele tags on peaks and lift stations with the DEM.

    Args:
        gpkg: ski_nature_merged.gpkg.
        dem: The DEM cells.

    Returns:
        (rows, stats): review rows for points that differ by more than
        ELE_TAG_TOLERANCE_M, and the count, median and 90th percentile of the absolute
        differences over all compared points.
    """
    pts = pyogrio.read_dataframe(gpkg, layer="points", where=ELE_TAG_POINTS,
                                 columns=["osm_id", "name", "natural", "aerialway", "ele"])
    tagged = np.array([parse_ele(v) for v in pts["ele"]], dtype=float)
    z, cell = dem.sample(pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy())
    ok = np.isfinite(tagged) & np.isfinite(z)
    diff = z - tagged
    stats = {"points_compared": int(ok.sum())}
    if ok.any():
        a = np.abs(diff[ok])
        stats |= {"median_abs_diff_m": round(float(np.median(a)), 2), "p90_abs_diff_m": round(float(np.percentile(a, 90)), 2),
                  f"over_{ELE_TAG_TOLERANCE_M:g}m": int((a > ELE_TAG_TOLERANCE_M).sum())}
    rows = []
    for i in np.flatnonzero(ok & (np.abs(diff) > ELE_TAG_TOLERANCE_M)):
        r = pts.iloc[i]
        what = r["natural"] if isinstance(r["natural"], str) else f"aerialway={r['aerialway']}"
        rows.append({"flag": "ele_tag_mismatch", "layer": "points", "osm_key": f"n{r['osm_id']}",
                     "osm_link": osm_link("node", int(r["osm_id"])), "map_link": map_link(r.geometry),
                     "kind": what, "name": text(r["name"]) or "", "resort": "", "ele_start": round(float(tagged[i]), 1),
                     "ele_end": "", "drop_m": "", "max_grade_pct": "",
                     "dem_source": dem.source[cell[i]], "dem_res_m": round(float(dem.res[cell[i]]), 2),
                     "detail": f"OSM ele {r['ele']!r} = {tagged[i]:.1f} m, DEM {z[i]:.1f} m "
                               f"(difference {diff[i]:+.1f} m)", "profile": ""})
    return rows, stats


# ---------------------------------------------------------------- review

def profile_text(geom) -> str:
    """A profile reduced to PROFILE_POINTS (distance km, height m) pairs, for the review page."""
    if geom is None:
        return ""
    pts = np.concatenate([shapely.get_coordinates(g, include_z=True) for g in shapely.get_parts(geom)])
    if len(pts) < 2:
        return ""
    geod = pyproj.Geod(ellps="WGS84")
    _, _, step = geod.inv(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1])
    d = np.concatenate([[0], np.cumsum(step)])
    keep = np.unique(np.linspace(0, len(pts) - 1, min(PROFILE_POINTS, len(pts))).round().astype(int))
    return " ".join(f"{d[k] / 1000:.3f},{pts[k, 2]:.1f}" for k in keep)


def review_rows(table: pd.DataFrame, profiles: dict) -> list[dict]:
    """One review row per flag of each flagged way.

    Args:
        table: The way_elevation table, with name and resort columns.
        profiles: (layer, osm_key) -> 3D profile geometry.

    Returns:
        The rows for elevation_review.csv.
    """
    rows = []
    for r in table[table["flags"].notna()].itertuples():
        # itertuples turns missing text into NaN, so text() is used on text fields.
        kind = "relation" if r.osm_key[0] == "r" else "way"
        geom = profiles.get((r.layer, r.osm_key))
        prof = profile_text(geom)

        def num(v, nd=1):
            return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), nd)

        for flag in r.flags.split(";"):
            detail = {
                "uphill": f"drawn uphill: end {num(r.ele_end)} m is above start {num(r.ele_start)} m",
                "lift_reversed": f"drawn top to bottom: end {num(r.ele_end)} m is below start {num(r.ele_start)} m",
                "steep": f"max grade {num(r.max_grade_pct)}% over {GRADE_WINDOW_M:g} m",
                "coarse": f"some heights from {num(r.dem_res_m)} m data",
                "mixed_sources": f"sources {r.dem_sources}",
                "mixed_datum": f"vertical datums {r.vertical_datum}",
                "partial_data": "no DEM data for part of the way" if pd.notna(r.ele_min) else
                                "too little DEM data for ele_min, ele_max and ele_mean; the steepness is that of the "
                                "part with heights",
                "no_data": "no DEM data at all",
                "path_wide": "wide area: along_* figures say little about the whole face; use slope_*",
                "path_straight": "the most downhill path gets stuck: whole area measured in the straight direction from top "
                                 "to bottom; on a wide face this can run across the slope, and along_* then reads far too "
                                 "gentle (near 0 at worst): use slope_*",
                "few_pixels": f"only {r.area_m2 / r.dem_res_m ** 2:.0f} height pixels in the area" if pd.notna(r.dem_res_m)
                              else f"under {FEW_PIXELS} height pixels in the area",
            }.get(flag, "")
            rows.append({"flag": flag, "layer": r.layer, "osm_key": r.osm_key,
                         "osm_link": osm_link(kind, int(r.osm_key[1:])), "map_link": r.map_link, "kind": r.kind,
                         "name": text(r.name) or "", "resort": text(r.resort) or "", "ele_start": num(r.ele_start),
                         "ele_end": num(r.ele_end), "drop_m": num(r.drop_m), "max_grade_pct": num(r.max_grade_pct),
                         "dem_source": text(r.dem_source) or "", "dem_res_m": num(r.dem_res_m, 2), "detail": detail,
                         "profile": prof})
    return rows


def mean_shares(areas: pd.DataFrame, columns: list[str]) -> dict[str, float | None]:
    """Mean of some band shares over the run areas, every area counted once (for the manifest).

    Args:
        areas: The way_elevation rows of the run areas.
        columns: The band columns.

    Returns:
        The mean in percent per column, None where no area has the share: NaN is no valid
        JSON.
    """
    means = areas[columns].mean().round(2).to_dict()
    return {column: None if math.isnan(mean) else mean for column, mean in means.items()}


def closed_run_lines(ways: gpd.GeoDataFrame) -> np.ndarray:
    """Which ways are run lines of one part that end where they start.

    OSM counts a closed way as an area only with area=yes or a land-cover tag, so some of
    these loops may be areas that lack the tag. They are only listed for review.

    Args:
        ways: Line ski ways (columns kind and geometry).

    Returns:
        One boolean per way.
    """
    lines = ways.geometry.to_numpy()
    return (ways["kind"] == "run").to_numpy() & (shapely.get_num_geometries(lines) == 1) & shapely.is_closed(lines)


def area_review_rows(table: pd.DataFrame, closed_lines: pd.DataFrame) -> list[dict]:
    """One review row per run area, then one per run line that is a closed loop.

    Args:
        table: The way_elevation rows of the run areas, with four more columns: map_link,
            top_link and bottom_link (map links to the two ends of the area's path or
            straight line, "" without either) and rise_m (measure_run_areas).
        closed_lines: The rows of the run lines that are closed loops, with the same columns.

    Returns:
        The rows for run_area_review.csv. All have the same keys (AREA_REVIEW_COLUMNS);
        missing values are "".
    """
    rows = []
    for part, note in ((table, ""), (closed_lines, "closed line; may be an area without area=yes")):
        links = [osm_link("relation" if key[0] == "r" else "way", int(key[1:])) for key in part["osm_key"]]
        part = part.assign(osm_link=links, note=note)[AREA_REVIEW_COLUMNS].astype(object)
        rows += part.where(part.notna(), "").to_dict("records")
    return rows


# Template for elevation_review.html. __DATA__ becomes {"meta": text, "rows": rows}.
REVIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Elevation review</title>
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
.chip{display:inline-block;padding:1px 6px;border-radius:10px;background:var(--chip);font-size:12px}
svg{display:block} svg polyline{fill:none;stroke:var(--accent);stroke-width:1.5}
</style></head><body>
<header><h1>Elevation review</h1><div class="meta" id="meta"></div>
<div class="controls"><select id="flag"><option value="">All flags</option></select>
<select id="kind"><option value="">All kinds</option></select>
<input id="q" type="search" placeholder="Filter by name, resort, OSM id..."></div>
<div class="meta" id="count"></div></header>
<main><table><thead><tr><th>Flag</th><th>Kind</th><th>Name</th><th>Resort</th><th>OSM</th><th>Map</th>
<th>Start m</th><th>End m</th><th>Drop m</th><th>Max grade %</th><th>DEM</th><th>Detail</th><th>Profile</th></tr></thead>
<tbody id="body"></tbody></table></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);const LIMIT=400;const $=id=>document.getElementById(id);
$('meta').textContent=D.meta;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const link=(u,t)=>u?`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`:'';
function spark(p){if(!p)return'';const pts=p.split(' ').map(s=>s.split(',').map(Number));
 const xs=pts.map(q=>q[0]),zs=pts.map(q=>q[1]);const x0=Math.min(...xs),x1=Math.max(...xs),z0=Math.min(...zs),z1=Math.max(...zs);
 const W=160,H=40,sx=x1>x0?W/(x1-x0):0,sz=z1>z0?H/(z1-z0):0;
 return `<svg width="${W}" height="${H+2}" aria-label="profile"><title>${zs[0].toFixed(0)} m to ${zs[zs.length-1].toFixed(0)} m over ${x1.toFixed(2)} km</title><polyline points="${pts.map(q=>((q[0]-x0)*sx).toFixed(1)+','+(H+1-(q[1]-z0)*sz).toFixed(1)).join(' ')}"/></svg>`;}
for(const [id,key] of [['flag','flag'],['kind','kind']]){[...new Set(D.rows.map(r=>r[key]))].sort().forEach(v=>$(id).insertAdjacentHTML('beforeend',`<option>${esc(v)}</option>`));}
function render(){const f=$('flag').value,k=$('kind').value,q=$('q').value.toLowerCase();
 const rows=D.rows.filter(r=>(!f||r.flag===f)&&(!k||r.kind===k)&&(!q||JSON.stringify(r).toLowerCase().includes(q)));
 $('body').innerHTML=rows.slice(0,LIMIT).map(r=>`<tr><td><span class="chip">${esc(r.flag)}</span></td><td>${esc(r.kind)}</td><td>${esc(r.name)}</td>
 <td>${esc(r.resort)}</td><td>${link(r.osm_link,r.osm_key)}</td><td>${link(r.map_link,'map')}</td><td class="n">${esc(r.ele_start)}</td>
 <td class="n">${esc(r.ele_end)}</td><td class="n">${esc(r.drop_m)}</td><td class="n">${esc(r.max_grade_pct)}</td>
 <td>${esc(r.dem_source)} ${esc(r.dem_res_m)}${r.dem_res_m!==''?' m':''}</td><td>${esc(r.detail)}</td><td>${spark(r.profile)}</td></tr>`).join('');
 $('count').textContent=`${rows.length.toLocaleString()} rows`+(rows.length>LIMIT?` (showing the first ${LIMIT}; filter to narrow down)`:'');}
for(const id of ['flag','kind','q'])$(id).oninput=render;render();
</script></body></html>
"""


# Template for run_area_review.html: the head of the page above, and a table with one row per run area.
AREA_REVIEW_HTML = REVIEW_HTML.split("<body>")[0].replace("Elevation review", "Run area review") + """<body>
<header><h1>Run area review</h1><div class="meta" id="meta"></div>
<div class="controls"><select id="flag"><option value="">All rows</option><option value="*">Any flag</option></select>
<select id="kind"><option value="">All kinds</option></select>
<input id="q" type="search" placeholder="Filter by name, resort, OSM id, note..."></div>
<div class="meta" id="count"></div></header>
<main><table><thead><tr><th>Flags</th><th>Kind</th><th>Name</th><th>Resort</th><th>OSM</th><th>Map</th>
<th>Area m²</th><th>DEM m</th><th>Cells</th><th>Mean slope °</th><th>p90 slope °</th><th>Faces</th>
<th>Ground over 20° %</th><th>Ground over 30° %</th><th>Path over 20° %</th><th>Path over 30° %</th>
<th>Path</th><th>Path m</th><th>Avg grade %</th><th>Drop m</th><th>Ascent m</th><th>Rise m</th><th>Note</th></tr></thead>
<tbody id="body"></tbody></table></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);const LIMIT=400;const $=id=>document.getElementById(id);
$('meta').textContent=D.meta;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const link=(u,t)=>u?`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`:'';
const num=(v,d=1)=>`<td class="n">${v===''?'':v.toLocaleString(undefined,{minimumFractionDigits:d,maximumFractionDigits:d})}</td>`;
const flags=r=>r.flags?r.flags.split(';'):[];
[...new Set(D.rows.flatMap(flags))].sort().forEach(v=>$('flag').insertAdjacentHTML('beforeend',`<option>${esc(v)}</option>`));
[...new Set(D.rows.map(r=>r.kind))].sort().forEach(v=>$('kind').insertAdjacentHTML('beforeend',`<option>${esc(v)}</option>`));
function render(){const f=$('flag').value,k=$('kind').value,q=$('q').value.toLowerCase();
 const rows=D.rows.filter(r=>(!f||(f==='*'?r.flags:flags(r).includes(f)))&&(!k||r.kind===k)&&(!q||JSON.stringify(r).toLowerCase().includes(q)));
 $('body').innerHTML=rows.slice(0,LIMIT).map(r=>`<tr><td>${flags(r).map(x=>`<span class="chip">${esc(x)}</span>`).join(' ')}</td>
 <td>${esc(r.kind)}</td><td>${esc(r.name)}</td><td>${esc(r.resort)}</td><td>${link(r.osm_link,r.osm_key)}</td><td>${link(r.map_link,'map')}</td>
 ${num(r.area_m2,0)}${num(r.dem_res_m)}${num(r.n_samples,0)}${num(r.slope_mean_deg)}${num(r.slope_p90_deg)}<td>${esc(r.aspect_main)}</td>
 ${num(r.slope_over_20_pct)}${num(r.slope_over_30_pct)}${num(r.along_over_20_pct)}${num(r.along_over_30_pct)}
 <td>${link(r.top_link,'top')} ${link(r.bottom_link,'bottom')}</td>${num(r.path_length_m,0)}${num(r.avg_grade_pct)}${num(r.drop_m)}
 ${num(r.ascent_m)}${num(r.rise_m,2)}<td>${esc(r.note)}</td></tr>`).join('');
 $('count').textContent=`${rows.length.toLocaleString()} rows`+(rows.length>LIMIT?` (showing the first ${LIMIT}; filter to narrow down)`:'');}
for(const id of ['flag','kind','q'])$(id).oninput=render;render();
</script></body></html>
"""


def write_review(csv_path: Path, rows: list[dict], meta: str, template: str) -> None:
    """Write a review file as CSV, and as a page of the same name beside it.

    Args:
        csv_path: Where the CSV goes, such as out/elevation_review.csv.
        rows: The review rows. Their "profile", if they have one, is only on the page.
        meta: Summary line for the top of the page.
        template: The page, with __DATA__ where the rows go.
    """
    write_csv(csv_path, [{k: v for k, v in r.items() if k != "profile"} for r in rows])
    page = csv_path.with_suffix(".html")
    tmp = tmp_path(page)
    data = json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False).replace("</", "<\\/")
    tmp.write_text(template.replace("__DATA__", data), encoding="utf-8")
    finish(tmp, page)


# ---------------------------------------------------------------- checks and output

def band_checks(table: pd.DataFrame) -> list[str]:
    """Check the steepness-band shares of the table (part of self_checks).

    Args:
        table: The way_elevation table, with mapped_as, flags, path_length_m, slope_max_deg
            and all BAND_COLUMNS.

    Returns:
        Failure messages: shares outside 0..100, "over" shares that are not the sum of their
        bands, bands missing where they should be (or present where they should not), and
        more steep ground along the run than the ground itself has. The slope_* bands belong
        to every way with a slope; the along_* bands to every line with a slope and every
        area with a path or a straight direction.
    """
    fails = []

    def fail(bad: pd.Series, what: str) -> None:
        if bad.any():
            fails.append(f"{bad.sum():,} ways with {what}, e.g. {table[bad].iloc[0]['osm_key']}")

    bands = table[BAND_COLUMNS].astype(float).round(3)      # as stored
    fail(((bands < 0) | (bands > 100)).any(axis=1), "band shares outside 0..100")
    area = table["mapped_as"] == "area"
    straight = table["flags"].fillna("").str.split(";").map(lambda flags: "path_straight" in flags)
    no_slope, no_path = table["slope_max_deg"].isna(), table["path_length_m"].isna()
    fail(bands[SLOPE_BAND_COLUMNS].isna().ne(no_slope, axis=0).any(axis=1),
         "slope_* band shares missing where slope_max_deg is not, or the reverse")
    fail(bands[ALONG_BAND_COLUMNS].isna().ne(no_slope.where(~area, no_path), axis=0).any(axis=1),
         "along_* band shares missing where slope_max_deg (of an area: path_length_m) is not, or the reverse")
    for deg in SLOPE_OVER_DEG:
        slope_over, along_over = f"slope_over_{deg:.0f}_pct", f"along_over_{deg:.0f}_pct"
        for over, columns in ((slope_over, SLOPE_BAND_COLUMNS), (along_over, ALONG_BAND_COLUMNS)):
            parts = [c for lo, c in zip(SLOPE_BAND_EDGES[:-1], columns) if lo >= deg]
            fail((bands[over] - bands[parts].sum(axis=1)).abs() > BAND_TOLERANCE_PCT,
                 f"{over} different from the sum of its bands")
        # Both are shares of the same points, except for an area with a path: that can lie in its steepest part.
        fail((~area | straight) & (bands[along_over] - bands[slope_over] > BAND_TOLERANCE_PCT),
             f"{along_over} above {slope_over}")
    return fails


def self_checks(table: pd.DataFrame, n_ways: int, along: dict | None = None, area_check: dict | None = None) -> list[str]:
    """Check the table before anything is written.

    Args:
        table: The way_elevation table. Its steepness bands (band_checks), mapped_as and the
            slope of its run areas are checked only when it has the bands.
        n_ways: Number of ski ways read.
        along: The along-slope check from measure_lines (None skips it). The along-way
            slope from the terrain gradient must agree with the profile's own grade, or
            the gradient's axes, signs or headings are wrong.
        area_check: The check from measure_run_areas (None skips it): the same comparison
            for the paths of the run areas, and the shares of the areas whose way down does
            not lead down or that are measured in the straight direction. These two have a
            limit above 0, because a single odd area is no failure; a mistake in the search
            for the way down moves many.

    Returns:
        Failure messages (empty if all is well).
    """
    fails = []
    if along and along["n"] and along["median_gap_deg"] > ALONG_CHECK_DEG:
        fails.append(f"along-way slope from the gradient differs from the profile by a median "
                     f"{along['median_gap_deg']:.2f} deg (limit {ALONG_CHECK_DEG:g})")
    for name, limit, what in (
            ("median_gap_deg", ALONG_CHECK_DEG, "median gap in degrees between the slope along their paths and the profile"),
            ("rising_pct", PATH_RISING_MAX_PCT, "percent whose way down does not lead down"),
            ("straight_pct", PATH_STRAIGHT_MAX_PCT, "percent whose path gets stuck")):
        value = (area_check or {}).get(name)
        if value is not None and value > limit:
            fails.append(f"run areas: {what}: {value:.2f} (limit {limit:g})")
    if len(table) != n_ways:
        fails.append(f"{len(table):,} rows for {n_ways:,} ski ways")
    dup = table.duplicated(["layer", "osm_key"])
    if dup.any():
        fails.append(f"{dup.sum():,} repeated layer + osm_key, e.g. {table[dup].iloc[0]['osm_key']}")
    flags = table["flags"].fillna("")
    # A run area is flagged partial_data instead when only the grid laid over it found heights (see main).
    partial = (table["kind"].isin(AREA_SAMPLE_KINDS) & flags.str.contains("partial_data")
               & (table["n_samples"] > table["nodata_samples"])).fillna(False)      # a missing count excuses nothing
    empty = table["ele_min"].isna() & ~flags.str.contains("no_data") & ~partial
    if empty.any():
        fails.append(f"{empty.sum():,} ways without heights are not flagged no_data")
    lo, hi = ELE_RANGE_M
    bad = (table["ele_min"] < lo) | (table["ele_max"] > hi)
    if bad.any():
        fails.append(f"{bad.sum():,} ways with heights outside {lo:g}..{hi:g} m, e.g. {table[bad].iloc[0]['osm_key']}")
    if set(BAND_COLUMNS) <= set(table.columns):
        fails += band_checks(table)
        wrong = table["mapped_as"] != table["layer"].map(MAPPED_AS)
        if wrong.any():
            fails.append(f"{wrong.sum():,} ways whose mapped_as does not fit their layer, "
                         f"e.g. {table[wrong].iloc[0]['osm_key']}")
        no_slope = table["kind"].isin(AREA_SAMPLE_KINDS) & table["ele_min"].notna() & table["slope_max_deg"].isna()
        if no_slope.any():
            fails.append(f"{no_slope.sum():,} run areas with heights but without a slope in any cell, "
                         f"e.g. {table[no_slope].iloc[0]['osm_key']}")
    return fails


def file_signature(path: Path) -> dict:
    """Path, size and modification time of a file (to tell later whether it changed)."""
    st = path.stat()
    return {"path": str(path.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


class SampleWriter:
    """Appends batches of samples to a layer of the temporary output GeoPackage as they come.

    Args:
        path: The temporary GeoPackage (tmp_ski_elevation.gpkg).
        ways: The ways that measure_lines or measure_run_areas is given (for layer, osm_key
            and kind).
        name: The layer to write: way_samples, area_samples or area_path_samples.
    """

    def __init__(self, path: Path, ways: gpd.GeoDataFrame, name: str = "way_samples"):
        self.path, self.name = path, name
        self.layer, self.key, self.kind = (ways[c].to_numpy() for c in ("layer", "osm_key", "kind"))
        self.rows = 0

    def __call__(self, cols: dict) -> None:
        w = cols.pop("way")
        lon, lat = cols.pop("lon"), cols.pop("lat")
        frame = pd.DataFrame({"layer": self.layer[w], "osm_key": self.key[w], "kind": self.kind[w]})
        for c, v in cols.items():
            # Not weight_m2 either: the weights of an area must add up to its size.
            frame[c] = v if c in ("part", "seq", "dem_source", "weight_m2") else np.round(v.astype(float), 2)
        gdf = gpd.GeoDataFrame(frame, geometry=shapely.points(lon, lat), crs=4326)
        pyogrio.write_dataframe(gdf, self.path, layer=self.name, geometry_type="Point",
                                append=self.rows > 0)
        self.rows += len(gdf)

    def write_empty(self) -> None:
        """Write the layer without rows if it has none, because load_database.py needs every layer.

        Only for the layers in AREA_LAYER_COLUMNS: a map can have no run area, or none with a path.
        """
        if not self.rows:
            columns = {"way": int, "lon": float, "lat": float} | AREA_LAYER_COLUMNS[self.name]
            self({c: np.empty(0, dtype=kind) for c, kind in columns.items()})


def profile_layer(ways: gpd.GeoDataFrame, lines: list) -> gpd.GeoDataFrame:
    """A layer of 3D lines, one per way that has one.

    Args:
        ways: The ways (columns layer, osm_key and kind).
        lines: For each way its MultiLineString with heights, or None.

    Returns:
        layer, osm_key, kind and the line. Ways without a line are left out, because the
        export to PostGIS fails on an empty geometry.
    """
    frame = gpd.GeoDataFrame({c: ways[c] for c in ("layer", "osm_key", "kind")}, geometry=lines, crs=4326)
    return frame[frame.geometry.notna()].reset_index(drop=True)


def write_output(tmp: Path, dst: Path, table: pd.DataFrame, profiles: gpd.GeoDataFrame,
                 area_paths: gpd.GeoDataFrame) -> None:
    """Add the layers without samples to the temporary GeoPackage, then move it into place.

    Args:
        tmp: The temporary GeoPackage (already holding the samples, if any).
        dst: ski_elevation.gpkg.
        table: The way_elevation table.
        profiles: The way_profiles layer.
        area_paths: The area_paths layer.
    """
    pyogrio.write_dataframe(table, tmp, layer="way_elevation")
    pyogrio.write_dataframe(profiles, tmp, layer="way_profiles", geometry_type="MultiLineString Z")
    pyogrio.write_dataframe(area_paths, tmp, layer="area_paths", geometry_type="MultiLineString Z")
    finish(tmp, dst)


def main() -> None:
    """Run the elevation step from the command line (options in the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="rebuild even if the output is up to date")
    ap.add_argument("--report", action="store_true", help="print the summary; write nothing")
    args = ap.parse_args()
    setup_logging()
    quiet_libraries()

    data = args.data_dir.resolve()
    out = data / "out"
    src, index_path = out / "ski_nature_merged.gpkg", data / "dem" / "dem_index.gpkg"
    dst, manifest_path = out / "ski_elevation.gpkg", out / "ski_elevation.json"
    review = [out / f"{name}.{ending}" for name in ("elevation_review", "run_area_review") for ending in ("csv", "html")]
    for f, step in ((src, "merge_features.py"), (index_path, "download_dem.py")):
        if not f.exists():
            sys.exit(f"Missing {f}. Run osm_data/{step} first.")
    rh = rules_hash()
    previous = read_json(manifest_path) or {}
    if (not (args.force or args.report) and dst.exists() and all(f.exists() for f in review)
            and dst.stat().st_mtime > max(src.stat().st_mtime, index_path.stat().st_mtime)
            and previous.get("rules_hash") == rh):
        log.info("%s is up to date (use --force to rebuild)", dst.name)
        return

    started = now_iso()
    ways = read_ski_ways(src)
    resort_idx, resorts = resort_of(ways)
    ways["mapped_as"] = ways["layer"].map(MAPPED_AS)
    ways["resort"] = [text(resorts.at[r, "name"]) if r >= 0 else None for r in resort_idx]
    dem = Dem(data / "dem", pyogrio.read_dataframe(index_path, layer="tiles"))
    log.info("DEM: %d cells from %s", len(dem.index), ", ".join(sorted(set(dem.source))))

    is_area = ways["kind"].isin(AREA_KINDS).to_numpy()
    line_ways, area_ways = ways[~is_area].reset_index(drop=True), ways[is_area].reset_index(drop=True)
    tmp = tmp_path(dst)
    tmp.unlink(missing_ok=True)
    writer = None if args.report else SampleWriter(tmp, line_ways)
    log.info("== sampling %d line ways", len(line_ways))
    line_rows, line_profiles, along = measure_lines(line_ways, dem, sink=writer)
    log.info("== measuring %d areas", len(area_ways))
    area_rows = measure_areas(area_ways, dem)
    is_run_area = area_ways["kind"].isin(AREA_SAMPLE_KINDS).to_numpy()
    run_areas = area_ways[is_run_area].reset_index(drop=True)
    log.info("== measuring the steepness of %d run areas", len(run_areas))
    cell_writer = None if args.report else SampleWriter(tmp, run_areas, "area_samples")
    path_writer = None if args.report else SampleWriter(tmp, run_areas, "area_path_samples")
    steepness, area_paths, area_check = measure_run_areas(run_areas, dem, sink=cell_writer, path_sink=path_writer)
    if not args.report:
        cell_writer.write_empty()
        path_writer.write_empty()
    for i, found in zip(np.flatnonzero(is_run_area), steepness):
        flags = area_rows[i]["flags"]
        if flags == "no_data" and found["n_samples"] > found["nodata_samples"]:
            # measure_areas counts heights only inside the cautious outline of the valid data, the grid takes any pixel.
            flags = "partial_data"
        area_rows[i] |= found | {"flags": ";".join(flag for flag in (flags, *found["extra_flags"]) if flag) or None}
    log.info("== checking OSM ele tags")
    ele_rows, ele_stats = check_ele_tags(src, dem)

    head = ["layer", "osm_key", "kind", "mapped_as", "name", "resort"]
    table = pd.concat([pd.concat([line_ways[head], pd.DataFrame(line_rows)], axis=1),
                       pd.concat([area_ways[head], pd.DataFrame(area_rows)], axis=1)], ignore_index=True)
    columns = head + ELEVATION_TABLE_COLUMNS
    for c in columns:
        if c not in table:
            table[c] = None
    table = table[columns]
    for c in table.columns:
        if c not in (*head, "dem_source", "dem_sources", "vertical_datum", "flags", "n_samples", "nodata_samples",
                     "aspect_main", "heading_reversed"):
            table[c] = pd.to_numeric(table[c], errors="coerce").round(3)
    for c in ("n_samples", "nodata_samples", "heading_reversed"):
        table[c] = pd.to_numeric(table[c], errors="coerce").astype("Int64")

    uphill = [key for key, found in zip(run_areas["osm_key"], steepness) if is_rising(found)]
    if uphill:
        log.warning("the way down of %d run areas does not lead down: %s", len(uphill), ", ".join(uphill))
    failures = self_checks(table, len(ways), along, area_check)
    flag_counts = Counter(f for v in table["flags"].dropna() for f in v.split(";"))
    flag_counts["ele_tag_mismatch"] = len(ele_rows)
    runs, areas = table[table["kind"] == "run"], table[table["kind"].isin(AREA_SAMPLE_KINDS)]
    summary = {"ways": len(table), "by_kind": table["kind"].value_counts().to_dict(),
               "with_heights": int(table["ele_min"].notna().sum()),
               "line_km_by_source": (table.groupby("dem_source")["length_2d_m"].sum() / 1000).round(1).to_dict(),
               "flags": dict(flag_counts.most_common()), "ele_tags": ele_stats,
               "terrain_samples": writer.rows if writer else None, "along_slope_check": along,
               "aspect_main_runs": runs["aspect_main"].value_counts().to_dict(),
               "slope_band_mean_pct_runs": runs[SLOPE_BAND_COLUMNS].mean().round(2).to_dict(),
               "along_band_mean_pct_runs": runs[ALONG_BAND_COLUMNS].mean().round(2).to_dict(),
               "area_samples": cell_writer.rows if cell_writer else None,
               "area_path_samples": path_writer.rows if path_writer else None, "area_check": area_check,
               "slope_band_mean_pct_areas": mean_shares(areas, SLOPE_BAND_COLUMNS),
               "along_band_mean_pct_areas": mean_shares(areas, ALONG_BAND_COLUMNS)}
    print(json.dumps(summary, indent=2))
    for f in failures:
        print("SELF-CHECK FAILED:", f)
    if args.report:
        return
    if failures:
        tmp.unlink(missing_ok=True)
        sys.exit("Self-checks failed; nothing written.")

    prof_keys = [(r.layer, r.osm_key) for r in line_ways[["layer", "osm_key"]].itertuples()]
    write_output(tmp, dst, table, profile_layer(line_ways, line_profiles), profile_layer(run_areas, area_paths))

    geoms = dict(zip(zip(ways["layer"], ways["osm_key"]), ways.geometry))
    table["map_link"] = [map_link(geoms[(a, b)]) for a, b in zip(table["layer"], table["osm_key"])]
    rows = review_rows(table, dict(zip(prof_keys, line_profiles))) + ele_rows
    snapshot = (read_json(out / "ski_nature_merged.json") or {}).get("input_snapshot")
    dem_manifest = read_json(data / "dem" / "manifest.json") or {}
    meta = (f"OSM snapshot {snapshot or 'unknown'}. {len(table):,} ski ways, {summary['with_heights']:,} with heights. "
            f"{len(rows):,} review rows. OSM ele tags: {ele_stats}. Links open the objects on openstreetmap.org.")
    write_review(out / "elevation_review.csv", rows, meta, REVIEW_HTML)

    # The table begins with the line ways, and both parts keep their order.
    ends = [["", ""] if path is None else [map_link(shapely.Point(c)) for c in shapely.get_coordinates(path)[[0, -1]]]
            for path in area_paths]
    area_table = table[table["kind"].isin(AREA_SAMPLE_KINDS)].assign(
        top_link=[top for top, _ in ends], bottom_link=[bottom for _, bottom in ends],
        rise_m=pd.Series([found["rise_m"] for found in steepness], dtype=float).round(3).to_numpy())
    closed = table.iloc[np.flatnonzero(closed_run_lines(line_ways))].assign(top_link="", bottom_link="", rise_m=None)
    meta = (f"OSM snapshot {snapshot or 'unknown'}. {len(area_table):,} run areas, and {len(closed):,} run lines that are closed loops. "
            "Ground: shares of the area. Path: shares of the most downhill path from its highest to its lowest tenth; with the "
            "flag path_straight, shares of the area in the straight direction from top to bottom. Links open openstreetmap.org.")
    write_review(out / "run_area_review.csv", area_review_rows(area_table, closed), meta, AREA_REVIEW_HTML)

    write_json(manifest_path, {
        "input": file_signature(src), "dem_index": file_signature(index_path), "input_snapshot": snapshot,
        "input_modified": datetime.fromtimestamp(src.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
        "rules_hash": rh, "rules": {k: v for k, v in rules().items() if k != "script_md5"},
        "sources": [s for s in dem_manifest.get("sources", []) if s["key"] in set(dem.source)]
                   or [{"key": k, "attribution": SOURCE_BY_KEY[k].attribution} for k in sorted(set(dem.source))],
        "summary": summary, "review_rows": len(rows), "started": started, "finished": now_iso(),
    })
    log.info("done: %s (%s); review files: %s", dst.name, human_size(dst.stat().st_size),
             ", ".join(f.name for f in review))


if __name__ == "__main__":
    main()
