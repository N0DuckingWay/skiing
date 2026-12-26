"""Tests for resort_shapes.py: resorts, names, kinds of run, simplified lines and terrain grids on made-up runs.

Run with:  python -m pytest difficulty_model/tests
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, box

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import resort_shapes as rs  # noqa: E402
from conftest import make_model_frame  # noqa: E402

RUNS = pd.DataFrame([                               # seven runs, three groups
    ("w1", "g0", "Alpha", 43.600, 900.0), ("w2", "g0", "Alpha", 43.601, 500.0), ("w3", "g0", None, 43.650, 300.0),
    ("w4", "g0", "Beta", 43.651, 400.0), ("w5", "g1", None, 46.000, 200.0), ("w6", "g2", "Alpha", 40.000, 700.0),
    ("w7", "g0", None, 43.700, 100.0)],
    columns=["osm_key", "group_id", "resort", "lat", "length_m"]).assign(lon=-110.8, country="US")
POINTS = RUNS[["osm_key", "lon", "lat"]]
# The resort of each run: w3 lies 111 m from w4; w7 over 5 km from every run with a resort name.
ENTRIES = ["g0|Alpha", "g0|Alpha", "g0|Beta", "g0|Beta", "g1|", "g2|Alpha", "g0|"]
FLAGS = ["ctx_missing", "label_conflict", "dem_coarse", "mixed_sources", "drawn_uphill", "very_short",
         "flat", "path_straight", "path_wide"]      # columns behind the warnings; the last two are about run areas


def points(*rows):
    """A table of points from (osm_key, lon, lat) rows."""
    return pd.DataFrame(rows, columns=["osm_key", "lon", "lat"])


# ---------------------------------------------------------------- resorts


def test_a_resort_is_a_name_within_a_group():
    got = rs.assign_entries(RUNS, POINTS)
    assert got["entry"].tolist() == ENTRIES
    assert got["nearby"].tolist() == [False, False, True, False, False, False, False]
    assert rs.anchor_runs(RUNS, got["entry"]).to_dict() == {
        "g0|Alpha": "w1", "g0|Beta": "w4", "g1|": "w5", "g2|Alpha": "w6", "g0|": "w7"}


def test_any_point_of_a_run_may_be_the_near_one_but_only_within_its_group():
    df = pd.DataFrame([("w1", "g0", "Alpha"), ("w2", "g0", None), ("w3", "g1", "Beta"), ("w4", "g1", None)],
                      columns=["osm_key", "group_id", "resort"], index=[7, 3, 5, 1])
    # w2 ends 445 m from w1 but starts 56 m from w3, which is of another group; w4 lies 111 m from w1, and 1.2 km from w3.
    lines = points(("w2", -110.8, 43.6095), ("w2", -110.8, 43.604), ("w1", -110.8, 43.6), ("w1", -110.8, 43.59),
                   ("w3", -110.8, 43.61), ("w4", -110.8, 43.599))
    got = rs.assign_entries(df, lines)
    assert got["entry"].to_dict() == {7: "g0|Alpha", 3: "g0|Alpha", 5: "g1|Beta", 1: "g1|"}
    assert got.index[got["nearby"]].tolist() == [3]


def test_equally_long_runs_the_smaller_id_is_the_anchor():
    df = pd.DataFrame({"osm_key": ["w100", "w99", "w5"], "length_m": [800.0, 800.0, 10.0]})
    got = rs.anchor_runs(df, pd.Series("g0|Alpha", index=df.index))
    assert got.to_dict() == {"g0|Alpha": "w99"}                             # smaller as a number, not as text


def test_only_areas_without_a_run_line_count_and_only_near_a_run():
    areas = gpd.GeoDataFrame({"osm_key": ["w95", "w96", "w97"]}, crs=4326, geometry=[
        box(-110.80, 43.600, -110.798, 43.602), box(-110.79, 43.600, -110.788, 43.602),
        box(-110.797, 43.700, -110.795, 43.702)])
    lines = gpd.GeoDataFrame(crs=4326, geometry=[
        LineString([(-110.799, 43.600), (-110.799, 43.602)]),               # 222 m inside w95
        LineString([(-110.789, 43.6019), (-110.789, 43.604)])])             # 10 m inside w96
    assert rs.areas_without_line(areas, lines).to_dict() == {"w95": False, "w96": True, "w97": True}
    outlines = points(("w95", -110.797, 43.600), ("w96", -110.79, 43.600))  # 242 m and 805 m from w1
    got = rs.nearest_entries(outlines, POINTS, pd.Series(ENTRIES, index=RUNS["osm_key"]))
    assert got.to_dict() == {"w95": "g0|Alpha"}


def test_run_lines_in_an_area_add_up_and_a_twisted_outline_is_no_problem():
    twisted = shapely.from_wkt("POLYGON((-110.80 43.600,-110.798 43.602,-110.798 43.600,-110.80 43.602,-110.80 43.600))")
    areas = gpd.GeoDataFrame({"osm_key": ["w95"]}, geometry=[twisted], crs=4326)
    short = [LineString([(x, 43.6009, 9.0), (x, 43.6012, 8.0)]) for x in (-110.7999, -110.7981)]     # 33 m each, with heights
    assert not shapely.is_valid(twisted)
    assert rs.areas_without_line(areas, gpd.GeoDataFrame(geometry=short[:1], crs=4326)).to_dict() == {"w95": True}
    assert rs.areas_without_line(areas, gpd.GeoDataFrame(geometry=short, crs=4326)).to_dict() == {"w95": False}


# ---------------------------------------------------------------- names


@pytest.mark.parametrize("kinds, name", [
    (["resort", "peak"], "Old Hill"), (["peak"], "Near Bald Peak"), ([], "Runs near 46.00, -110.80")])
def test_areas_without_a_name_are_called_after_what_is_near(kinds, name):
    places = pd.DataFrame([("Old Hill", "resort", 46.001, -110.8), ("Bald Peak", "peak", 46.02, -110.8)],
                          columns=["name", "kind", "lat", "lon"])
    got = rs.name_entries(RUNS, pd.Series(ENTRIES), places[places["kind"].isin(kinds)])
    assert got.loc["g1|", "name"] == name and not got.loc["g1|", "named"]
    assert got.loc["g0|Beta"].tolist() == ["Beta", True]


def test_places_far_away_give_no_name():
    places = pd.DataFrame([("Old Hill", "resort", 46.01, -110.8), ("Far Peak", "peak", 46.19, -110.8),
                           ("Bald Peak", "peak", 46.17, -110.8)],
                          columns=["name", "kind", "lat", "lon"])           # 1.1 km, 21 km and 19 km from w5
    assert rs.name_entries(RUNS, pd.Series(ENTRIES), places).loc["g1|", "name"] == "Near Bald Peak"
    assert rs.name_entries(RUNS, pd.Series(ENTRIES), places[:2]).loc["g1|", "name"] == "Runs near 46.00, -110.80"


def test_names_go_by_the_label_of_a_run_and_not_by_its_place_in_the_table():
    places = pd.DataFrame([("Old Hill", "resort", 46.001, -110.8), ("High Hill", "resort", 43.701, -110.8)],
                          columns=["name", "kind", "lat", "lon"])          # beside w5 and beside w7
    entry = pd.Series(ENTRIES)
    usual, turned = rs.name_entries(RUNS, entry, places), rs.name_entries(RUNS, entry[::-1], places)
    assert usual.loc["g1|", "name"] == "Old Hill" and usual.loc["g0|", "name"] == "High Hill"
    pd.testing.assert_frame_equal(turned, usual)


def test_labels_are_unique():
    entries = pd.DataFrame({"name": ["Alpha", "Alpha", "Beta", "Alpha"], "region": ["WY", "WY", "WY", "MI"],
                            "lat": [43.6, 40.0, 43.65, 46.0], "lon": [-110.8] * 4, "named": True})
    assert rs.entry_labels(entries).tolist() == [
        "Alpha, WY (43.60, -110.80)", "Alpha, WY (40.00, -110.80)", "Beta, WY", "Alpha, MI"]


def test_labels_are_unique_even_for_neighbours():
    entries = pd.DataFrame({"name": "Near Bald Peak", "region": "WY", "lat": [43.601, 43.603, 40.0], "lon": -110.8,
                            "named": False}, index=["g1|", "g2|", "g3|"])
    assert rs.entry_labels(entries).to_dict() == {
        "g1|": "Near Bald Peak, WY (43.601, -110.800)", "g2|": "Near Bald Peak, WY (43.603, -110.800)",
        "g3|": "Near Bald Peak, WY (40.00, -110.80)"}


def test_a_named_resort_keeps_its_plain_label_beside_one_that_borrows_its_name():
    entries = pd.DataFrame([("Snowbird", "UT", 40.581, -111.657, True), ("Snowbird", "UT", 40.571, -111.646, False),
                            ("Old Hill", "WY", 46.0, -110.8, False)],      # no resort has the name of the last one
                           columns=["name", "region", "lat", "lon", "named"])
    assert rs.entry_labels(entries).tolist() == [
        "Snowbird, UT", "near Snowbird, UT (40.57, -111.65)", "near Old Hill, WY (46.00, -110.80)"]


def test_two_that_borrow_one_name_in_one_place_get_more_decimals():
    entries = pd.DataFrame({"name": "Snowbird", "region": "UT", "lat": [40.58, 40.571, 40.573], "lon": -111.65,
                            "named": [True, False, False]})
    assert rs.entry_labels(entries).tolist() == [
        "Snowbird, UT", "near Snowbird, UT (40.571, -111.650)", "near Snowbird, UT (40.573, -111.650)"]


def test_a_resort_with_no_ski_area_near_it_keeps_its_label():
    """It gets coordinates only when its label is taken, and a named resort never gives way to it."""
    entries = pd.DataFrame([("Near Bald Peak", 43.6, False), ("Runs near 46.00, -110.80", 46.0, False),
                            ("Near Far Peak", 44.0, False), ("Near Far Peak", 45.0, True)],     # the last is called that
                           columns=["name", "lat", "named"]).assign(region="WY", lon=-110.8)
    assert rs.entry_labels(entries).tolist() == [
        "Near Bald Peak, WY", "Runs near 46.00, -110.80, WY", "Near Far Peak, WY (44.00, -110.80)", "Near Far Peak, WY"]


def test_region_from_the_outlines_or_the_country():
    outlines = gpd.GeoDataFrame({"code": ["US-UT", "CA-BC"]}, crs=4326,
                                geometry=[box(-112, 40, -111, 41), box(-123, 49, -122, 51)])
    lon, lat, country = [-111.5, -122.5, -110.8], [40.5, 50.0, 43.6], ["US", "CA", "US"]
    assert list(rs.region_codes(lon, lat, outlines, country)) == ["UT", "BC", "USA"]
    assert list(rs.region_codes(lon, lat, None, country)) == ["USA", "Canada", "USA"]


# ---------------------------------------------------------------- lifts


def test_a_lift_between_two_resorts_is_drawn_in_both():
    lifts = pd.DataFrame([("w90", 43.6005), ("w91", 43.603), ("w91", 43.648), ("w92", 43.75)],
                         columns=["osm_key", "lat"]).assign(lon=-110.8)
    # w91 ends 222 m from w2 and 222 m from w3; w92 lies over 5 km from any run.
    got = rs.nearby_lifts(POINTS.assign(entry=ENTRIES), lifts)
    assert {entry: sorted(keys) for entry, keys in got.items() if keys} == {
        "g0|Alpha": ["w90", "w91"], "g0|Beta": ["w91"]}


# ---------------------------------------------------------------- kinds, warnings, figures


def test_kinds_of_runs():
    df = pd.DataFrame({"status": ["model"] * 4 + ["score_only", "score_only", "dropped"],
                       "drop_rule": [None] * 6 + ["R05"], "split": ["dev", "dev", "test", "test_in", None, None, None],
                       "difficulty_raw": ["easy", "easy", "easy", "easy", None, "Freeride ", "easy"]})
    real, stand_ins = pd.Series(["", "", "out", "in", "", "", ""]), pd.Series(["", "out", "", "", "", "", ""])
    rest = ["unrated", "freeride", "dropped"]
    assert rs.run_kinds(df, real, quick=False, opened=True).tolist() == [
        "dev_unseen", "dev_unseen", "test_out", "test_in", *rest]
    assert rs.run_kinds(df, real, quick=False, opened=False).tolist() == [
        "dev_unseen", "dev_unseen", "held_back", "held_back", *rest]
    assert rs.run_kinds(df, stand_ins, quick=True, opened=True).tolist() == [
        "dev_unseen", "pretend_test", "held_back", "held_back", *rest]


@pytest.mark.parametrize("quick", [False, True])
def test_a_run_for_the_models_that_is_in_no_split_is_held_back(quick):
    """It should not exist. If it does, nobody knows whether it is a test run, so its rating is not shown."""
    df = pd.DataFrame({"status": ["model"], "split": [None], "difficulty_raw": ["easy"]})
    assert rs.run_kinds(df, pd.Series([""]), quick, opened=True).tolist() == ["held_back"]


def test_every_figure_is_in_the_dataset_and_every_code_has_a_text():
    assert set(rs.FIGURES) - {"dem_source"} <= set(make_model_frame().columns)      # the made-up frame has no dem_source
    assert all(len(v) == 3 and v[1] and v[2] for v in rs.KINDS.values()) and all(rs.WARNINGS.values())
    assert {kind for kind, (evidence, _, _) in rs.KINDS.items() if evidence} == {
        "dev_unseen", "test_out", "test_in", "pretend_test"}
    assert {column for column, (_, _, digits) in rs.FIGURES.items() if digits is None} == {"grooming_cat", "dem_source"}


def test_a_run_that_is_held_back_gets_no_warning_about_its_rating():
    df = pd.DataFrame(1, index=[0, 1], columns=FLAGS)
    held, shown = rs.run_warnings(df, nearby=pd.Series([True, True]), kind=pd.Series(["held_back", "dev_unseen"]))
    assert shown == list(rs.WARNINGS) and held == [code for code in rs.WARNINGS if code != "mixed_rating"]


def test_a_missing_flag_is_no_warning():
    """Runs that were dropped have no local context; ratings of runs held back are blanked before."""
    df = pd.DataFrame([[np.nan, np.nan, 1, np.nan, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0, 1]], index=["a", "b"], columns=FLAGS)
    got = rs.run_warnings(df, nearby=pd.Series(False, index=df.index), kind=pd.Series("dropped", index=df.index))
    assert got.to_dict() == {"a": ["coarse"], "b": ["flat", "path_wide"]}


def test_a_run_whose_heights_come_from_several_sources_is_said_to_have_steps():
    """Also one that is held back: it is about the heights and not about the rating."""
    df = pd.DataFrame([[0, 0, 1, 1, *[0] * 5], [0, 0, 0, 1, *[0] * 5], [0] * 9], columns=FLAGS)
    got = rs.run_warnings(df, nearby=pd.Series([False] * 3), kind=pd.Series(["dev_unseen", "held_back", "dev_unseen"]))
    assert got.tolist() == [["coarse", "mixed_sources"], ["mixed_sources"], []]
    assert rs.WARNINGS["mixed_sources"] == ("Heights from more than one source: where they meet, the profile can step by several "
                                            "metres. Such a step is not real.")


# ---------------------------------------------------------------- lines


def test_simplify_keeps_the_height_profile():
    s = np.arange(1501.0)
    straight = np.column_stack([s, 0 * s, np.interp(s, [0, 600, 700, 1500], [2300, 2240, 2170, 2090])])
    assert rs.simplify(straight)[:, 0].tolist() == [0, 600, 700, 1500]      # simplified in 2D only it keeps 2 and is 32 m off
    plan = np.column_stack([s, 60 * np.sin(s / 120)])
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(plan, axis=0).T))]
    wavy = np.column_stack([plan, 2500 - 0.3 * along + 12 * np.sin(along / 40)])
    kept = rs.simplify(wavy)
    at = along[np.isin(wavy[:, 0], kept[:, 0])]
    assert len(kept) < 100                                                      # 64 of 1,501
    assert np.abs(np.interp(along, at, kept[:, 2]) - wavy[:, 2]).max() <= 2 * rs.PROFILE_M                   # 0.92 m when tried
    assert shapely.distance(shapely.linestrings(kept[:, :2]), shapely.points(plan)).max() <= rs.OUTLINE_M    # 1.15 m when tried


def test_simplify_short_and_closed_lines():
    two = np.array([[0, 0, 100.0], [5, 0, 99]])
    assert rs.simplify(two).tolist() == two.tolist()
    still = np.array([[3, 4, 100.0], [3, 4, 100]])                              # a part without length
    assert rs.simplify(still).tolist() == still.tolist()
    # Round a square and on past its first corner, which is no corner the second time. Where the line ends there, both stay.
    ring = np.array([[0, 0, 100.0], [50, 0, 95], [100, 0, 90], [100, 100, 80], [0, 100, 70], [0, 0, 60], [0, -100, 50]])
    assert rs.simplify(ring).tolist() == ring[[0, 2, 3, 4, 6]].tolist()
    assert rs.simplify(ring[:-1]).tolist() == ring[[0, 2, 3, 4, 5]].tolist()


def test_simplify_refuses_a_line_with_an_unknown_height():
    """It would keep the first and the last vertex only, without a word."""
    line = np.column_stack([np.arange(200.0), np.zeros(200), 2000 + np.sin(np.arange(200) / 5) * 20])
    line[50:80, 2] = np.nan
    with pytest.raises(ValueError, match="w123: 30 of 200 vertices have no height"):
        rs.simplify(line, "w123")
    with pytest.raises(ValueError, match="30 of 200 vertices have no height"):
        rs.simplify(line)


def test_parts_run_downhill_from_the_top():
    low, high = np.array([[0, 0, 100.0], [0, 50, 120]]), np.array([[0, 100, 150.0], [0, 60, 130]])      # low is drawn uphill
    top, bottom = rs.downhill_parts([low, high])
    assert top[:, 2].tolist() == [150, 130] and bottom[:, 2].tolist() == [120, 100]


# ---------------------------------------------------------------- terrain


def test_grid_step_and_gaps():
    def sample(x, y):
        return np.where(x < 500, 1000 + 0.3 * x - 0.2 * y, np.nan)
    grid = rs.terrain_grid((0, 0, 1000, 400), sample)
    assert (grid["x0"], grid["y0"], grid["step"], grid["z"].shape) == (-150, -150, 10, (71, 131))
    assert grid["z"][0, 0] == pytest.approx(1000 - 45 + 30) and np.isnan(grid["z"][:, -1]).all()
    steps = [rs.terrain_grid((0, 0, side, 400), sample)["step"] for side in (2900, 5700, 20_000)]
    assert steps == pytest.approx([20, 25, 50.75])                              # 160 cells; then 25 m; then 400 cells


def test_grid_covers_the_box_and_starts_on_whole_metres():
    _, _, east, north = bounds = (512_000.7, 4_800_000.2, 519_123.4, 4_811_111.9)
    grid = rs.terrain_grid(bounds, lambda x, y: x + 2 * y)
    rows, columns = grid["z"].shape
    assert (grid["x0"], grid["y0"]) == (511_850, 4_799_850) and max(rows, columns) <= rs.MAX_GRID_CELLS + 2
    assert grid["x0"] + (columns - 1) * grid["step"] >= east + rs.MARGIN_M
    assert grid["y0"] + (rows - 1) * grid["step"] >= north + rs.MARGIN_M
    # Node [j][i] lies i steps east and j steps north of the origin.
    assert grid["z"][3, 5] == pytest.approx(grid["x0"] + 5 * grid["step"] + 2 * (grid["y0"] + 3 * grid["step"]))
