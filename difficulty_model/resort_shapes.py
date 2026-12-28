"""What the 3D resort page shows, and in which shape: resorts, their names, kinds of run, lines and terrain.

The page (resort_viewer.py writes its data) has one entry per resort. An entry is one resort name inside
one group of runs (run_groups.py), because a group can hold several resorts and a name can occur twice on
the continent. Runs without a resort name join the resort right beside them, or form an entry of their own
that is called after what is mapped nearby. An entry is written "<group_id>|<resort>", and
"<group_id>|" when it has no resort name.

KINDS says what each run can tell about the accuracy of the models, WARNINGS what to be careful about,
and FIGURES which of its figures are shown. A run line is thinned out seen from above and in its height
profile, and the ground is a square grid of heights in which places without heights stay empty.

In this module "points" are a table with one row per vertex and the columns osm_key (of the way), lon and
lat. Nothing here reads or writes a file.

Typical usage example:

    import resort_shapes as rs
    entries = rs.assign_entries(runs, points)
    names = rs.name_entries(runs, entries["entry"], places)
    grid = rs.terrain_grid(bounds, sample)
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import model_config as mc  # noqa: E402
from elevation import PATH_WIDE_M  # noqa: E402
from merge_features import ground_length  # noqa: E402
from run_groups import EARTH_RADIUS_M  # noqa: E402

JOIN_REACH_M = 500          # a run without a resort name, or a run area, joins the resort of a run this near
AREA_LINE_M = 50            # a run area with less run line than this inside counts as mapped without a line
MARGIN_M = 150              # ground drawn around the outermost run or lift
LIFT_REACH_M = 300          # a lift is drawn in every resort that has a run this near to it
MIN_STEP_M = 10             # finest step of the terrain grid
GRID_CELLS = 160            # cells along the longest side of the grid, unless that gives a step outside MIN_STEP_M-FINE_STEP_M
FINE_STEP_M = 25            # coarsest step of the grid, unless it would need more than MAX_GRID_CELLS cells along a side
MAX_GRID_CELLS = 400        # most cells along a side of the grid
OUTLINE_M = 2               # tolerance when a line is simplified as seen from above
PROFILE_M = 1               # tolerance when it is simplified as a height profile (see simplify for the heights lost)
NAME_REACH_M = 1_000        # a resort without a name is called after a mapped ski area this near to one of its runs
PEAK_REACH_M = 20_000       # or else after the nearest peak within this distance
NEAR_PEAK, NEAR_PLACE = "Near ", "Runs near "   # how the name of a resort starts that is called after a peak, or its position
LABEL_DECIMALS = (2, 3, 4, 5)   # decimals of the coordinates that tell equal labels apart, tried in this order
COUNTRY_NAMES = {"US": "USA", "CA": "Canada"}   # country -> what stands for the region where no outline has the run

KINDS = {   # kind of run -> (what a comparison with its rating is worth: "dev", "test" or "" = nothing; badge; sentence)
    "dev_unseen": ("dev", "Resort not seen",
                   "Predicted by a copy of this model that was trained without this resort and its neighbours. The model's "
                   "inputs and settings were chosen using runs like this one, so results here are slightly optimistic."),
    "test_out": ("test", "Final test: resort not seen",
                 "Final test. The model never saw this resort, in training or while it was being designed."),
    "test_in": ("test", "Final test: run not seen, resort seen",
                "Final test. The model never saw this trail, but it did train on other runs of this resort, so this may be "
                "easier than at a new resort."),
    "pretend_test": ("test", "Smoke test: pretend test run",
                     "Smoke test only: a development run that was left out of a small training to try the scripts. It says "
                     "nothing about the models."),
    "held_back": ("", "Held back for the final test",
                  "This run is kept for the final test of these models. Its rating and the predictions for it are shown once "
                  "that test is finished."),
    "unrated": ("", "No official rating",
                "OpenStreetMap has no rating for this run, so there is nothing to compare with. The prediction is an "
                "extrapolation."),
    "freeride": ("", "Freeride: not on the scale",
                 "Mapped as freeride, which is a type of terrain and not a step between easy and expert. The model was not "
                 "trained on such runs."),
    "dropped": ("", "Left out", "Left out of the modeling:"),       # the page adds the rule that dropped it
}
WARNINGS = {    # code -> what to be careful about, in the order in which a run's warnings are listed
    "tiny_group": "No comparison with neighbouring runs: too few runs here.",
    "mixed_rating": "Joined from pieces with different ratings; the hardest is used.",      # the page adds the ratings
    "coarse": "Some heights here are 10 m or 30 m apart: short steep pitches are missing.",
    "mixed_sources": "Heights from more than one source: where they meet, the profile can step by several metres. Such a step is "
                     "not real.",
    "uphill": "Drawn uphill in OpenStreetMap; shown downhill here.",
    "short": f"Short piece, under {mc.VERY_SHORT_M} m: often part of a longer, harder trail.",
    "flat": f"Nearly flat, under {mc.FLAT_VERTICAL_M} m of vertical: often part of a longer, harder trail.",
    "nearby": "No resort name in OpenStreetMap; shown here because it is the nearest.",
    "path_straight": "No way down could be followed inside this area. So its figures along the run are measured in the straight "
                     "direction from top to bottom, and it has no height profile. On a wide face that direction can run across "
                     "the slope, and these figures are then too gentle.",
    "path_wide": f"On average {PATH_WIDE_M:.0f} m wide or more: what is measured along the run is about one line down of many, "
                 "and the ground may include parts that nobody skis.",
}
WARNING_FLAGS = {   # code of WARNINGS -> the 0/1 column behind it; "nearby" comes from read_scenes of resort_viewer.py
    "tiny_group": "ctx_missing", "mixed_rating": "label_conflict", "coarse": "dem_coarse", "mixed_sources": "mixed_sources",
    "uphill": "drawn_uphill", "short": "very_short", "flat": "flat", "path_straight": "path_straight", "path_wide": "path_wide"}
AREA_FLAGS = ("path_straight", "path_wide")     # the ones of them that only a run area can have (elevation.py)
FIGURES = {     # column of the dataset -> (label, unit, decimals shown; None = text), in the order of the panel
    "p90_grade_pct": ("Steepest tenth, along the run", "%", 0),
    "slope_p90_deg": ("Steepest tenth, ground slope", "°", 1),
    "steepest_100m_deg": ("Steepest 100 m, ground slope", "°", 1),
    "slope_over_20_pct": ("Share over 20°, ground slope", "%", 0),
    "along_over_20_pct": ("Share over 20°, along the run", "%", 0),
    "slope_over_30_pct": ("Share over 30°, ground slope", "%", 0),
    "along_over_30_pct": ("Share over 30°, along the run", "%", 0),
    "slope_over_40_pct": ("Share over 40°, ground slope", "%", 0),
    "along_over_40_pct": ("Share over 40°, along the run", "%", 0),
    "slope_p90_grp_rank": ("Rank among the runs and run areas around it, steepest tenth (1 = steepest)", "", 2),
    "steepest_100m_grp_rank": ("Rank among the runs and run areas around it, steepest 100 m (1 = steepest)", "", 2),
    "grp_n_runs": ("Runs and run areas in and around this resort", "", 0),
    "vertical_m": ("Vertical", "m", 0),
    "length_m": ("Length", "m", 0),
    "ele_max": ("Highest point", "m", 0),
    "forest_inside_pct": ("Inside forest", "%", 0),
    "forest_near_pct": ("Beside forest", "%", 0),
    "fall_line_ratio": ("Straight down the slope (1) or across it (0)", "", 2),
    "gladed": ("Tagged as gladed (1 = yes)", "", 0),
    "grooming_cat": ("Grooming tag", "", None),
    "dem_source": ("Source of the heights", "", None),
    "dem_res_m": ("Spacing of the heights", "m", 0),
}
GROUP_FIGURES = {   # the same for block G of model_config.py: what a run is compared with, and how it compares
    "grp_n_runs": ("Runs and run areas it is compared with, itself included", "", 0),
    "grp_vertical_m": ("From the lowest to the highest point of these runs", "m", 0),
    "grp_slope_p90_median": ("Usual steepness of these runs (steepest tenth)", "°", 1),
    "grp_slope_p90_iqr": ("Range of steepness that the middle half of them covers", "°", 1),
    "slope_p90_grp_rank": ("Share of them that are less steep (steepest tenth)", "%", 0),       # the page makes a share of a rank
    "slope_p90_grp_z": ("Steeper (+) or gentler (-) than usual, in standard deviations", "", 1),
    "steepest_100m_grp_rank": ("Share of them that are less steep (steepest 100 m)", "%", 0),
    "length_grp_rank": ("Share of them that are shorter", "%", 0),
    "vertical_grp_rank": ("Share of them with less vertical", "%", 0),
    "ele_top_rel": ("Height of its top (0 = their lowest point, 1 = their highest)", "", 2),
    "ctx_missing": ("Too few runs to compare with (1 = yes)", "", 0),
}


# ---------------------------------------------------------------- what is near what

def on_sphere(points: pd.DataFrame) -> np.ndarray:
    """Place points on a sphere of the size of the earth.

    Args:
        points: A table with lon and lat.

    Returns:
        An (n, 3) array in metres. The straight line between two of these places is as long as the way
        along the ground: over 20 km, the longest distance looked at here, it is 1 cm shorter.
    """
    lon, lat = np.radians(points[["lon", "lat"]].to_numpy(float)).T
    return EARTH_RADIUS_M * np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def nearest(points: pd.DataFrame, others: pd.DataFrame, reach_m: float) -> pd.Series:
    """Find the nearest thing for each of many things, both given as points.

    Args:
        points: lon and lat, with the thing a point belongs to as index (several points may share one).
        others: The same for the things to choose from.
        reach_m: Things without any of the others within this distance are left out.

    Returns:
        The index label of the nearest of others per index label of points. The distance between two things
        is that between their two nearest points.
    """
    distance, at = cKDTree(on_sphere(others)).query(on_sphere(points), distance_upper_bound=reach_m)
    found = pd.DataFrame({"thing": points.index, "distance": distance, "at": at})[np.isfinite(distance)]    # inf = none
    found = found.loc[found.groupby("thing", sort=False)["distance"].idxmin()]
    return pd.Series(others.index.to_numpy()[found["at"]], index=found["thing"].to_numpy(), dtype=object)


# ---------------------------------------------------------------- resorts

def assign_entries(df: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Say in which resort of the page each run is shown.

    A run without a resort name goes to the resort of the nearest named run of its group, if one is within
    JOIN_REACH_M. It never goes to a run of another group, because the model compares it with its own.

    Args:
        df: The runs, with osm_key, group_id and resort (missing for runs without one).
        points: The points of the runs.

    Returns:
        A table with the index of df: entry ("<group_id>|<resort>", or "<group_id>|" for runs without a
        resort name that no named run is near) and nearby (True for runs that joined a resort because it is
        the nearest).
    """
    runs = pd.DataFrame({"group_id": df["group_id"].to_numpy(), "named": df["resort"].notna().to_numpy(),
                         "entry": (df["group_id"] + "|" + df["resort"].fillna("")).to_numpy()}, index=df["osm_key"])
    both = runs[runs.groupby("group_id")["named"].transform("nunique") == 2]    # groups of runs with and without a name
    joins = [pd.Series(dtype=object)]
    for _, rows in points.join(both, on="osm_key", how="inner").set_index("osm_key").groupby("group_id"):
        named = rows["named"].to_numpy(bool)
        joins.append(nearest(rows[~named], rows[named], JOIN_REACH_M))
    joined = df["osm_key"].map(pd.concat(joins).map(runs["entry"]))
    return pd.DataFrame({"entry": joined.where(joined.notna(), runs["entry"].to_numpy()), "nearby": joined.notna()})


def nearest_entries(outlines: pd.DataFrame, points: pd.DataFrame, entry: pd.Series) -> pd.Series:
    """Find the resort in which each run area is drawn.

    Args:
        outlines: The points of the outlines of the areas.
        points: The points of the runs.
        entry: The entry of each run, with its osm_key as index.

    Returns:
        osm_key of an area -> entry of the nearest run. Areas without a run within JOIN_REACH_M are left out.
    """
    return nearest(outlines.set_index("osm_key"), points.set_index("osm_key"), JOIN_REACH_M).map(entry)


def areas_without_line(areas: gpd.GeoDataFrame, runs: gpd.GeoDataFrame) -> pd.Series:
    """Find the run areas that no run line stands for, which are those the page shows.

    Most run areas are also mapped as a line through their middle, which is then the run the page shows.

    Args:
        areas: The run areas in EPSG:4326, with osm_key.
        runs: The run lines in EPSG:4326.

    Returns:
        osm_key of each area -> True if less than AREA_LINE_M of run line lies inside it.
    """
    shapes, lines = shapely.make_valid(areas.geometry.to_numpy()), runs.geometry.to_numpy()
    area, line = shapely.STRtree(lines).query(shapes, predicate="intersects")
    inside = np.bincount(area, weights=ground_length(shapely.intersection(shapes[area], lines[line])), minlength=len(areas))
    return pd.Series(inside < AREA_LINE_M, index=areas["osm_key"].to_numpy())


def anchor_runs(df: pd.DataFrame, entry: pd.Series) -> pd.Series:
    """Find the run that names the file and the address of each resort.

    Args:
        df: The runs, with osm_key and length_m.
        entry: The entry of each run, with the index of df.

    Returns:
        entry -> osm_key of its longest run, sorted by entry. Of equally long runs the one with the smaller
        id number is taken.
    """
    runs = df[["osm_key", "length_m"]].assign(entry=entry, number=df["osm_key"].str[1:].astype("int64"))
    runs = runs.sort_values(["entry", "length_m", "number"], ascending=[True, False, True])
    return runs.drop_duplicates("entry").set_index("entry")["osm_key"]


def nearby_lifts(runs: pd.DataFrame, lifts: pd.DataFrame) -> dict[str, list[str]]:
    """Find the lifts to draw in each resort.

    Args:
        runs: The points of the runs, with the column entry.
        lifts: The points of the lifts.

    Returns:
        entry -> osm_key of every lift within LIFT_REACH_M of one of its runs, in the order of lifts (an
        empty list if there is none). A lift between two resorts is in the lists of both.
    """
    places, keys = on_sphere(lifts), lifts["osm_key"].to_numpy()
    tree, found = cKDTree(places), {}
    for entry, rows in runs.groupby("entry"):
        own = on_sphere(rows)
        # First everything around the box of the resort, then what is really near a run.
        low, high = own.min(axis=0), own.max(axis=0)
        around = tree.query_ball_point((low + high) / 2, math.dist(low, high) / 2 + LIFT_REACH_M, return_sorted=True)
        around = np.array(around, dtype=int)
        distance, _ = cKDTree(own).query(places[around], distance_upper_bound=LIFT_REACH_M)
        found[entry] = list(dict.fromkeys(keys[around[np.isfinite(distance)]]))     # each lift once
    return found


# ---------------------------------------------------------------- names

def name_entries(df: pd.DataFrame, entry: pd.Series, places: pd.DataFrame) -> pd.DataFrame:
    """Give every resort a name.

    Args:
        df: The runs, with lat and lon.
        entry: The entry of each run, with the labels of df as its index, in any order.
        places: What the resorts without a name can be called after: name, kind ("resort" for a mapped ski
            area, "peak"), lat and lon. A place may have several rows.

    Returns:
        A table sorted by its index entry: name, and named (False when the runs have no resort name). Those
        without one are called after the nearest mapped ski area within NAME_REACH_M of a run, else "Near
        <peak>" after the nearest peak within PEAK_REACH_M, else "Runs near <lat>, <lon>" with the mean
        position of their runs.
    """
    entry = entry.reindex(df.index)                             # set_axis below goes by position
    middle = df[["lat", "lon"]].groupby(entry).mean().rename_axis("entry")
    resort = middle.index.to_series().str.partition("|")[2]     # a resort name may hold a "|", a group id does not
    runs = df[["lon", "lat"]].set_axis(entry)
    runs = runs[runs.index.isin(resort.index[resort == ""])]
    ski_area, peak = (nearest(runs, places[places["kind"] == kind].set_index("name"), reach).reindex(middle.index)
                      for kind, reach in (("resort", NAME_REACH_M), ("peak", PEAK_REACH_M)))
    position = pd.Series([f"{NEAR_PLACE}{lat:.2f}, {lon:.2f}" for lat, lon in middle.to_numpy()], index=middle.index)
    borrowed = ski_area.fillna(NEAR_PEAK + peak).fillna(position)
    return pd.DataFrame({"name": resort.where(resort != "", borrowed), "named": resort != ""})


def region_codes(lon: Iterable[float], lat: Iterable[float], outlines: gpd.GeoDataFrame | None,
                 country: Iterable[str]) -> list[str]:
    """Name the state or province of places.

    Args:
        lon: Longitudes.
        lat: Latitudes.
        outlines: States and provinces in EPSG:4326 with their ISO 3166-2 code ("US-UT", "CA-BC") in the
            column code, or None when there are none to look in.
        country: "US" or "CA" for each place.

    Returns:
        The part of the code after the hyphen ("UT", "BC") for each place. For places in no outline "USA" or
        "Canada", written out because "CA" is California.
    """
    regions = [COUNTRY_NAMES[code] for code in country]
    if outlines is not None:
        outline, place = shapely.STRtree(shapely.points(lon, lat)).query(outlines.geometry.to_numpy(), predicate="intersects")
        for code, at in zip(outlines["code"].to_numpy()[outline], place):
            regions[at] = code.partition("-")[2]
    return regions


def entry_labels(entries: pd.DataFrame) -> pd.Series:
    """Write the text by which each resort is found in the list of the page.

    Args:
        entries: The resorts, with name and named (as name_entries gives them), region, lat and lon.

    Returns:
        A text for each, with the index of entries: "Alta Ski Area, UT" for one that has a name. One that
        only borrowed the name of the ski area next to it is called "near Alta Ski Area, UT (40.58, -111.63)",
        so that nobody takes it for that resort. One called after a peak or its position keeps its name.
        Coordinates are also added where texts are the same, with more decimals if the places are that close,
        but to a resort with a name only when the other one has a name too.
    """
    named = entries["named"].astype(bool)
    borrowed = ~named & ~entries["name"].str.startswith((NEAR_PEAK, NEAR_PLACE))
    plain = entries["name"] + ", " + entries["region"]
    plain = label = plain.mask(borrowed, "near " + plain)
    for decimals in LABEL_DECIMALS:
        place = [f" ({lat:.{decimals}f}, {lon:.{decimals}f})" for lat, lon in entries[["lat", "lon"]].to_numpy()]
        shared = label.duplicated(keep=False).mask(named, label.where(named).duplicated(keep=False))
        label = label.mask(shared | borrowed & (label == plain), plain + place)
    return label


# ---------------------------------------------------------------- kinds of run and warnings

def run_kinds(df: pd.DataFrame, test_set: pd.Series, quick: bool, opened: bool) -> pd.Series:
    """Say what each run can tell about the accuracy of the models.

    A run that fits no other kind counts as held back, so that a mistake never shows a test run.

    Args:
        df: The runs, with status, split and difficulty_raw.
        test_set: The test set of each run ("out", "in" or "" for none), with the index of df. With quick it
            names the development runs that stand in for the test sets.
        quick: Whether the models are those of a smoke test. Then runs of the real test sets are held back
            whatever opened says.
        opened: Whether the final test is finished.

    Returns:
        A code of KINDS for each run, with the index of df.
    """
    freeride = np.array([mc.normalize_label(raw)[0] == "freeride" for raw in df["difficulty_raw"]], dtype=bool)
    scored, dev, show_test = df["status"] == "score_only", df["split"] == "dev", opened and not quick
    first_that_fits = {
        "dropped": df["status"] == "dropped", "freeride": scored & freeride, "unrated": scored,
        "pretend_test": dev & (test_set != "") & quick, "dev_unseen": dev,
        "test_out": (df["split"] == "test") & show_test, "test_in": (df["split"] == "test_in") & show_test}
    kinds = np.select(list(first_that_fits.values()), list(first_that_fits), default="held_back")
    return pd.Series(kinds, index=df.index)


def run_warnings(df: pd.DataFrame, nearby: pd.Series, kind: pd.Series) -> pd.Series:
    """List what to be careful about for each run.

    Args:
        df: The runs, with the columns of WARNING_FLAGS (1 = the warning applies; may be missing).
        nearby: Whether the run is shown in a resort only because that is the nearest (assign_entries), with
            the index of df.
        kind: The kind of each run (run_kinds), with the index of df.

    Returns:
        For each run a list of codes of WARNINGS, in their order. A held-back run never has "mixed_rating",
        which would say something about its rating.
    """
    applies = pd.DataFrame({code: df[column] == 1 for code, column in WARNING_FLAGS.items()}).assign(nearby=nearby)
    applies["mixed_rating"] &= kind != "held_back"
    applies = applies[list(WARNINGS)]
    return pd.Series([list(applies.columns[row]) for row in applies.to_numpy(bool)], index=df.index, dtype=object)


# ---------------------------------------------------------------- lines

def simplify(xyz: np.ndarray, way: str = "the line") -> np.ndarray:
    """Drop the vertices of a line that neither its outline nor its height profile needs.

    shapely simplifies in two dimensions and would leave a straight run with two vertices, whatever its
    slope does in between. So the line is simplified twice, seen from above (with OUTLINE_M) and as height
    over distance (with PROFILE_M), and a vertex stays if either result keeps it. On all runs of the dataset
    the heights between the kept vertices are off by 0.9 m at most in half of the lines, 5 m in the worst.

    Args:
        xyz: (n, 3) array of local metres, the last column heights, with at least two rows.
        way: osm_key of the way, for the error message.

    Returns:
        The kept rows of xyz, always with the first and the last.

    Raises:
        ValueError: A height is NaN. The height profile would then keep the first and the last vertex only.
    """
    if missing := np.isnan(xyz[:, 2]).sum():
        raise ValueError(f"{way}: {missing} of {len(xyz)} vertices have no height, so the line can't be simplified")
    numbers = np.arange(len(xyz))
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(xyz[:, :2], axis=0).T))]
    keep = np.isin(numbers, [0, len(xyz) - 1])
    for x, y, tolerance in ((xyz[:, 0], xyz[:, 1], OUTLINE_M), (along, xyz[:, 2], PROFILE_M)):
        # shapely ignores a third coordinate but hands it on, so it can carry the number of the vertex.
        line = shapely.simplify(shapely.linestrings(x, y, numbers), tolerance, preserve_topology=False)
        keep[shapely.get_coordinates(line, include_z=True)[:, 2].astype(int)] = True
    return xyz[keep]


def downhill_parts(parts: list[np.ndarray]) -> list[np.ndarray]:
    """Put the parts of a run in the order and the direction in which it is skied.

    Args:
        parts: The parts of the run as drawn, each an (n, 3) array whose last column holds heights.

    Returns:
        The same parts, each turned if it ends higher than it starts, the one with the highest start first.
    """
    turned = [part[::-1] if part[-1, 2] > part[0, 2] else part for part in parts]
    return sorted(turned, key=lambda part: part[0, 2], reverse=True)


# ---------------------------------------------------------------- terrain

def terrain_grid(bounds: tuple[float, float, float, float], sample: Callable) -> dict:
    """Measure the ground under a resort on a square grid.

    The step is as fine as GRID_CELLS along the longest side allow, but never under MIN_STEP_M, and at most
    FINE_STEP_M as long as that takes no more than MAX_GRID_CELLS: on a coarser grid a short steep pitch
    vanishes from the picture.

    Args:
        bounds: West, south, east and north end of all runs and lifts, in local metres. MARGIN_M is added.
        sample: A function that takes two arrays, x and y of many places in local metres, and returns the
            heights there, NaN where none are known.

    Returns:
        A dict: x0 and y0, the south-west corner in whole metres; step, the distance between two nodes in
        metres; z, a 2D array of heights whose rows go from south to north and columns from west to east,
        so that z[j, i] lies at (x0 + i * step, y0 + j * step). NaN = no heights there; no gap is filled.
    """
    west, south, east, north = bounds
    x0, y0 = math.floor(west - MARGIN_M), math.floor(south - MARGIN_M)
    sides = np.array([east + MARGIN_M - x0, north + MARGIN_M - y0])
    longest = float(sides.max())
    step = max(MIN_STEP_M, min(longest / GRID_CELLS, FINE_STEP_M), longest / MAX_GRID_CELLS)
    columns, rows = np.ceil(sides / step - 1e-9).astype(int) + 1    # a rounding error adds no row
    x, y = np.meshgrid(x0 + step * np.arange(columns), y0 + step * np.arange(rows))
    return {"x0": x0, "y0": y0, "step": step, "z": np.reshape(sample(x.ravel(), y.ravel()), x.shape)}
