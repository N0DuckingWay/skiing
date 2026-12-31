"""Tests for clean_dataset.py: the cleaning rules, duplicate runs, runs on the same ground, the splits, the checks, the ratings
that stay hidden, and the whole script.

The script runs on the made-up dataset of conftest.py; no real data is used.

Run with:  python -m pytest difficulty_model/tests
"""

import html
import json
import re
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import shapely

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))
sys.path.insert(0, str(PACKAGE_DIR.parent / "osm_data"))

import build_dataset as bd  # noqa: E402
import clean_dataset as cd  # noqa: E402
import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import train_models as tm  # noqa: E402
from conftest import make_model_frame  # noqa: E402
from elevation import file_signature  # noqa: E402
from merge_features import GEOD  # noqa: E402
from test_resort_page import needs_jsc, run_js  # noqa: E402

UTAH = (-111.5, 40.6)
SPLIT_COLUMNS = {"trail_id", "area_on_line", "split", "cv_fold_r1", "cv_fold_r2", "cv_fold_r3"}
ADDED = {"status", "drop_rule", "y", "y6", *SPLIT_COLUMNS, *mc.BLOCKS["G"], *cd.FLAGS} - {
    "dem_coarse", "is_road"}        # columns of the output that the input lacks
AREA = {"mapped_as": "area", "path_length_m": 500.0}
STUCK = AREA | {"elevation_flags": "path_straight", "sinuosity": np.nan, "drop_m": np.nan, "ascent_m": np.nan,
                "descent_drawn_m": np.nan}          # an area whose path gets stuck
LEVEL = STUCK | {"elevation_flags": None, "path_length_m": np.nan, "length_m": np.nan}


def away(east, north, start=UTAH):
    """The point this many metres east and north of another."""
    return GEOD.fwd(*GEOD.fwd(*start, 90, east)[:2], 0, north)[:2]


def line(length, east=0.0, north=0.0, azimuth=0):
    """A straight run of this length, starting some metres east and north of UTAH."""
    start = away(east, north)
    return shapely.LineString([start, GEOD.fwd(*start, azimuth, length)[:2]])


def runs(*rows):
    """A dataset with the columns the rules read, one good intermediate run per dict of changes."""
    good = {"name": None, "resort": "X", "group_id": "g0", "map_link": "https://www.openstreetmap.org/#map=15/40.6/-111.5",
            "mapped_as": "line", "path_length_m": np.nan,
            "difficulty_raw": "intermediate", "merged_ids": None, "label_conflict_values": None, "lifecycle": None,
            "elevation_flags": None, "length_m": 500.0, "vertical_m": 120.0, "drop_m": 120.0, "ascent_m": 1.0,
            "descent_drawn_m": 121.0, "n_parts": 1, "n_slope_samples": 500,
            "n_coverage_samples": 250, "slope_p50_deg": 14.0, "vertical_datum": "NAVD88", "sinuosity": 1.1,
            "aspect_main_deg": 90.0, "northness": 0.0, "eastness": 1.0, "aspect_spread": 0.3, "dem_coarse": 0, "is_road": 0}
    return pd.DataFrame([{"osm_key": f"w{i}"} | good | row for i, row in enumerate(rows)])


def lines_of(df):
    """A line for every run, as long as the run and 100 m beside the one before."""
    return gpd.GeoSeries([line(length, east=100 * i) for i, length in enumerate(df["length_m"])], index=df["osm_key"], crs=4326)


def clean(*rows):
    """Apply the rules to runs that lie apart. Returns the frame by osm_key, and the review rows."""
    df = runs(*rows)
    out, review = cd.apply_rules(df, lines_of(df))
    return out.set_index("osm_key"), review


@pytest.fixture
def base():
    """One run per case, named after it."""
    level = dict.fromkeys(("aspect_main_deg", "northness", "eastness", "aspect_spread"), np.nan)
    cases = {
        "w_ok": {}, "w_case": {"difficulty_raw": "Intermediate "}, "w_freeride": {"difficulty_raw": "freeride"},
        "w_null": {"difficulty_raw": None}, "w_novice": {"difficulty_raw": "novice"},
        "w_extreme": {"difficulty_raw": "extreme", "slope_p50_deg": 41.0},
        "w_abandoned": {"difficulty_raw": "easy", "lifecycle": "piste:abandoned"},
        "w_short": {"difficulty_raw": "easy", "length_m": 30.0, "vertical_m": 8.0, "n_slope_samples": 31},
        "w_few_samples": {"difficulty_raw": "expert", "n_slope_samples": 4, "n_coverage_samples": 27,
                          "elevation_flags": "coarse"},
        "w_flat": {"difficulty_raw": "easy", "vertical_m": 3.0, "drop_m": 3.0} | level,
        "w_conflict": {"label_conflict_values": "easy;intermediate", "merged_ids": "w_conflict;r7;w8"},
        "w_loop": {"sinuosity": np.nan}, "w_two_datums": {"elevation_flags": "mixed_sources;mixed_datum"},
        "w_cliff": {"difficulty_raw": "expert", "slope_p50_deg": 60.0},
        "w_steep": {"difficulty_raw": "expert", "slope_p50_deg": 45.0},
        "w_long": {"difficulty_raw": "expert"}, "w_twice": {"difficulty_raw": "easy", "length_m": 300.0}}
    return runs(*({"osm_key": key} | changes for key, changes in cases.items()))


@pytest.fixture
def base_geoms(base):
    """Lines that lie apart, but w_twice lies on w_long."""
    lines = lines_of(base)
    lines["w_twice"] = line(300, east=100 * base["osm_key"].tolist().index("w_long"))
    return lines


# ---------------------------------------------------------------- rules


def test_rules_route_and_drop(base, base_geoms):
    out, review = cd.apply_rules(base, base_geoms)
    s = out.set_index("osm_key")
    assert s.loc["w_ok", ["status", "y"]].tolist() == ["model", 1]
    assert s.loc["w_case", "y"] == 1 and s.loc["w_freeride", "status"] == "score_only"
    assert s.loc["w_null", "status"] == "score_only" and s.loc["w_novice", ["y", "y6"]].tolist() == [0, 0]
    assert s.loc["w_extreme", ["y", "y6"]].tolist() == [3, 5]
    assert s.loc["w_abandoned", "drop_rule"] == "R05" and s.loc["w_short", ["status", "very_short"]].tolist() == ["model", 1]
    assert s.loc["w_few_samples", "drop_rule"] == "R07"          # n_slope_samples 4, n_coverage_samples 27
    assert s.loc["w_flat", ["status", "flat"]].tolist() == ["model", 1] and s.loc["w_conflict", "label_conflict"] == 1
    # w_flat comes in with NaN aspect_main_deg, northness, eastness and aspect_spread
    assert s.loc["w_flat", ["northness", "eastness", "aspect_spread", "aspect_missing"]].tolist() == [0, 0, 1, 1]
    assert s.loc["w_loop", ["status", "closed_loop"]].tolist() == ["model", 1]
    assert s.loc["w_two_datums", "drop_rule"] == "R09" and s.loc["w_cliff", "drop_rule"] == "R10"
    assert s.loc["w_twice", "drop_rule"] == "R11" and s.loc[["w_steep", "w_long"], "status"].tolist() == ["model"] * 2
    assert {r["rule"] for r in review} == {"R01", "R02", "R03", "R05", "R07", "R09", "R10", "R11", "R16", "R20"}
    assert all(r["osm_link"].startswith("https://www.openstreetmap.org/way/") for r in review)


def test_no_rule_reads_label_and_features_together(base, base_geoms):
    """With easy and expert swapped, everything but the rating itself comes out the same, also for the steep run that is kept."""
    swapped = {"easy": "expert", "expert": "easy"}
    flipped = base.assign(difficulty_raw=base["difficulty_raw"].map(swapped).fillna(base["difficulty_raw"]))
    a, _ = cd.apply_rules(base, base_geoms)
    b, _ = cd.apply_rules(flipped, base_geoms)
    rating = ["difficulty_raw", "y", "y6"]
    pd.testing.assert_frame_equal(a.drop(columns=rating), b.drop(columns=rating))
    assert not a["y"].equals(b["y"]) and a["drop_rule"].notna().sum() == 5


def test_rules_leave_the_input_alone_and_keep_its_columns(base, base_geoms):
    before = base.copy()
    out, _ = cd.apply_rules(base, base_geoms)
    pd.testing.assert_frame_equal(base, before)
    assert list(out.columns[:len(base.columns)]) == list(base.columns)
    repaired = ["northness", "eastness", "aspect_spread", "dem_coarse"]
    pd.testing.assert_frame_equal(out[base.columns].drop(columns=repaired), base.drop(columns=repaired))


def test_first_matching_drop_rule_wins():
    out, review = clean({"lifecycle": "disused", "n_slope_samples": 2, "slope_p50_deg": 70.0},
                        {"n_slope_samples": 2, "elevation_flags": "mixed_datum"})
    assert out["drop_rule"].tolist() == ["R05", "R07"] and [r["rule"] for r in review] == ["R05", "R07"]


def test_drop_rules_apply_to_runs_without_a_usable_rating():
    out, review = clean({"difficulty_raw": None, "lifecycle": "disused"}, {"difficulty_raw": "freeride", "n_slope_samples": 1})
    assert out["status"].tolist() == ["dropped", "dropped"] and out["drop_rule"].tolist() == ["R05", "R07"]
    assert out["y"].isna().all() and out["y6"].isna().all()
    assert [(r["rule"], r["osm_key"]) for r in review] == [("R02", "w0"), ("R03", "w1"), ("R05", "w0"), ("R07", "w1")]


def test_unknown_labels_are_dropped_and_lists_are_repaired():
    out, review = clean({"difficulty_raw": "purple"}, {"difficulty_raw": "easy;extreme"}, {"difficulty_raw": "FREERIDE"})
    assert out["drop_rule"].fillna("").tolist() == ["R04", "", ""]
    assert out.loc["w1", ["status", "y", "y6"]].tolist() == ["model", 3, 5] and out.loc["w2", "status"] == "score_only"
    assert [(r["rule"], r["before"], r["after"]) for r in review] == [
        ("R01", "easy;extreme", "extreme"), ("R01", "FREERIDE", "freeride"), ("R03", "FREERIDE", "score_only"),
        ("R04", "purple", "dropped")]


@pytest.mark.parametrize("flags, rule", [("no_data", "R07"), ("steep;partial_data", "R07"), ("mixed_sources;mixed_datum", "R09"),
                                         ("mixed_sources;coarse;steep;uphill", "")])
def test_pipeline_flags_that_drop_a_run(flags, rule):
    out, _ = clean({"elevation_flags": flags})
    assert out["drop_rule"].fillna("").tolist() == [rule]


def test_run_without_any_slope_sample_is_dropped():
    out, _ = clean({"n_slope_samples": np.nan}, {"n_slope_samples": 5})
    assert out["drop_rule"].fillna("").tolist() == ["R07", ""]


def test_pipeline_flags_become_columns():
    out, _ = clean({"elevation_flags": "uphill;steep;coarse;mixed_sources"}, {}, {"drop_m": 0.0}, {"drop_m": -4.0})
    assert out[["drawn_uphill", "steep_flag", "dem_coarse", "mixed_sources"]].to_numpy().tolist() == [
        [1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
    assert (out["status"] == "model").all()


def test_drawn_uphill_does_not_depend_on_the_order_of_the_parts():
    """For a run of several parts the climbs and drops decide, not the ends of the first and the last part in the list."""
    down, up = {"ascent_m": 2.0, "descent_drawn_m": 122.0}, {"ascent_m": 122.0, "descent_drawn_m": 2.0}
    ends = {"drop_m": 120.0}, {"drop_m": -10.0, "elevation_flags": "uphill"}        # the parts in order, and swapped
    for parts, expected in ((2, [0, 0, 1, 1]), (1, [0, 1, 0, 1]), (np.nan, [0, 1, 0, 1])):
        out, _ = clean(*(climbs | end | {"n_parts": parts} for climbs in (down, up) for end in ends))
        assert out["drawn_uphill"].tolist() == expected, parts
    out, _ = clean({"n_parts": 2, "ascent_m": 5.0, "descent_drawn_m": 5.0, "drop_m": 0.0})
    assert out["drawn_uphill"].tolist() == [0]


@pytest.mark.parametrize("length_m, flags", [
    (49.9, ["very_short"]), (50.0, ["short"]), (99.9, ["short"]), (100.0, []), (5000.0, []), (5000.1, ["very_long"])])
def test_length_flags(length_m, flags):
    out, _ = clean({"length_m": length_m})
    assert [c for c in ("very_short", "short", "very_long") if out[c].iloc[0]] == flags and out["status"].iloc[0] == "model"


def test_limits_of_the_vertical_and_median_slope_rules():
    out, _ = clean({"vertical_m": 5.0}, {"vertical_m": 4.9}, {"slope_p50_deg": 55.0}, {"slope_p50_deg": 55.1})
    assert out["flat"].tolist() == [0, 1, 0, 0] and out["drop_rule"].fillna("").tolist() == ["", "", "", "R10"]


def test_review_rows_say_what_changed_with_links(base, base_geoms):
    _, review = cd.apply_rules(base.assign(name="Main Street"), base_geoms)
    rows = {r["rule"]: r for r in review}
    assert list(rows["R01"]) == ["rule", "action", "before", "after", "osm_key", "osm_link", "member_links", "map_link", "name",
                                 "resort", "difficulty_raw"]
    assert (rows["R01"]["action"], rows["R01"]["before"], rows["R01"]["after"]) == ("repair", "Intermediate ", "intermediate")
    assert rows["R05"]["before"] == "piste:abandoned" and rows["R05"]["action"] == "drop" and rows["R05"]["after"] == "dropped"
    assert "4 slope samples" in rows["R07"]["before"] and rows["R09"]["before"] == "NAVD88" and "60" in rows["R10"]["before"]
    assert rows["R02"]["action"] == "score_only" and rows["R02"]["before"] == rows["R02"]["difficulty_raw"] == ""
    assert (rows["R16"]["before"], rows["R16"]["after"]) == ("easy;intermediate", "intermediate")
    assert rows["R16"]["member_links"].split() == [
        f"https://www.openstreetmap.org/{page}" for page in ("way/_conflict", "relation/7", "way/8")]
    assert rows["R05"]["member_links"] == "" and rows["R05"]["name"] == "Main Street" and rows["R05"]["resort"] == "X"
    assert all(r["map_link"].startswith("https://") for r in review)


def test_an_area_without_a_way_down_is_dropped():
    out, review = clean(LEVEL, STUCK, AREA, {})
    assert out["drop_rule"].fillna("").tolist() == ["R07", "", "", ""]
    [row] = review
    assert (row["rule"], row["osm_key"]) == ("R07", "w0") and "no way down" in row["before"]


def test_an_area_without_a_path_is_no_loop_and_not_drawn_uphill():
    """It has no sinuosity because it has no path. An area whose path nearly closes has none for the reason of a line."""
    out, _ = clean(STUCK, LEVEL, AREA | {"sinuosity": np.nan}, {"sinuosity": np.nan}, AREA)
    assert out["closed_loop"].tolist() == [0, 0, 1, 1, 0] and not out["drawn_uphill"].any()


def test_the_review_links_an_area_that_is_a_relation():
    _, [row] = clean(AREA | {"osm_key": "r12", "lifecycle": "disused", "merged_ids": "r12;w5"})
    assert row["osm_link"] == "https://www.openstreetmap.org/relation/12"
    assert row["member_links"] == "https://www.openstreetmap.org/relation/12 https://www.openstreetmap.org/way/5"


# ---------------------------------------------------------------- duplicate runs


def drop_rules_of(*placed, **columns):
    """Apply the rules to runs with given lines; returns the drop rule of each and the review rows."""
    df = runs(*({"length_m": GEOD.geometry_length(geom)} for geom in placed)).assign(**columns)
    out, review = cd.apply_rules(df, gpd.GeoSeries(list(placed), index=df["osm_key"], crs=4326))
    return out["drop_rule"].fillna("").tolist(), review


def test_duplicate_run_drops_the_shorter():
    long, short = line(300), line(280, east=2, north=10)
    rules, review = drop_rules_of(short, long)
    assert rules == ["R11", ""]
    assert "w1" in review[0]["before"] and "https://www.openstreetmap.org/way/1" in review[0]["after"]
    assert drop_rules_of(short, long, group_id=["g0", "g1"])[0] == ["", ""]
    assert drop_rules_of(line(5, north=300), long)[0] == ["", ""]                    # only touches the end of the long one


@pytest.mark.parametrize("short, dropped", [
    (line(280, east=4.5), True), (line(280, east=6), False),
    (line(100, north=212), True), (line(100, north=220), False),                    # 93% and 85% of it within 5 m
    (line(12, east=2.5, north=100), True), (line(12, east=3.5, north=100), False),  # for a 12 m run the reach is 3 m
    (line(280, azimuth=5), False), (line(280, east=2, north=285, azimuth=180), True),   # turning away; drawn the other way
])
def test_how_close_and_how_much_of_a_duplicate(short, dropped):
    assert drop_rules_of(line(300), short)[0] == ["", "R11" if dropped else ""]


def test_one_of_two_identical_runs_is_dropped():
    assert drop_rules_of(line(300), line(300))[0] == ["", "R11"]


def test_a_dropped_run_does_not_take_its_duplicate_with_it():
    """The abandoned long run goes; the shorter run along it is the only one left there, so it stays."""
    assert drop_rules_of(line(300), line(280, east=2), lifecycle=["disused", None])[0] == ["R05", ""]


def test_only_runs_still_kept_count_as_the_longer_run():
    """The middle run goes because of the longest; the shortest is 8 m from that one, so nothing kept lies along it."""
    rules, review = drop_rules_of(line(300), line(290, east=4), line(280, east=8))
    assert rules == ["", "R11", ""] and [(r["osm_key"], r["before"]) for r in review] == [("w1", "along w0 (no name)")]


@pytest.mark.parametrize("long, short, same", [
    ("Sunday Saddle Road", None, True), ("Sunday Saddle Road", " ", True), (None, None, True),
    ("Winnisook", "winisook", True), ("Bear Claw", "Bearclaw", True),
    ("Sunday Saddle Road", "Bookends Traverse", False), ("Upper Bowl", "Lower Bowl", False), (None, "Bookends Traverse", False),
])
def test_a_run_with_another_name_is_kept_and_flagged(long, short, same):
    """Only a run without a name or with the name of the longer run is the same run mapped twice."""
    df = runs({"length_m": 300.0, "name": long}, {"length_m": 280.0, "name": short})
    out, review = cd.apply_rules(df, gpd.GeoSeries([line(300), line(280, east=2)], index=df["osm_key"], crs=4326))
    assert out["status"].tolist() == ["model", "dropped" if same else "model"]
    assert out["drop_rule"].fillna("").tolist() == ["", "R11" if same else ""]
    assert out["overlaps_longer_run"].tolist() == [0, 0 if same else 1]
    [row] = review
    assert (row["rule"], row["osm_key"], row["name"]) == ("R11", "w1", short or "")
    assert row["action"] == ("drop" if same else "kept; flagged")
    assert row["before"] == f"along w0 ({long or 'no name'})" and row["osm_link"] == "https://www.openstreetmap.org/way/1"
    assert row["after"].startswith("dropped" if same else "kept")
    assert row["after"].split()[-1] == "https://www.openstreetmap.org/way/0"


def test_a_run_only_scored_stays_so_when_it_lies_along_another():
    df = runs({"length_m": 300.0, "name": "Main"}, {"length_m": 280.0, "name": "Side", "difficulty_raw": "freeride"})
    out, review = cd.apply_rules(df, gpd.GeoSeries([line(300), line(280, east=2)], index=df["osm_key"], crs=4326))
    assert out.loc[1, ["status", "overlaps_longer_run"]].tolist() == ["score_only", 1]
    assert [r["rule"] for r in review] == ["R03", "R11"]


def test_review_files_list_a_kept_run_with_links_to_both(tmp_path):
    df = runs({"length_m": 300.0, "name": "Main"}, {"length_m": 280.0, "name": "Side"})
    _, review = cd.apply_rules(df, gpd.GeoSeries([line(300), line(280, east=2)], index=df["osm_key"], crs=4326))
    cd.write_review(tmp_path / "review", cd.RULES_PAGE, review, "")
    for name in ("review.csv", "review.html"):
        written = (tmp_path / name).read_text(encoding="utf-8")
        assert all(part in written for part in ("kept; flagged", "openstreetmap.org/way/0", "openstreetmap.org/way/1"))


def test_a_run_along_several_is_compared_with_all_of_them():
    """The last run lies along two longer ones; it has the name of the shorter of these, so it is that run mapped twice."""
    placed = [line(300), line(290, east=2), line(280, east=1)]
    df = runs(*({"length_m": GEOD.geometry_length(geom), "name": name} for geom, name in zip(placed, ("Main", "Side", "side"))))
    out, review = cd.apply_rules(df, gpd.GeoSeries(placed, index=df["osm_key"], crs=4326))
    assert out["drop_rule"].fillna("").tolist() == ["", "", "R11"] and out["overlaps_longer_run"].tolist() == [0, 1, 0]
    assert [(r["osm_key"], r["before"]) for r in review] == [("w2", "along w1 (Side)"), ("w1", "along w0 (Main)")]


def test_kept_runs_do_not_count_as_dropped_in_the_summary():
    df = runs({"length_m": 300.0, "name": "Main"}, {"length_m": 290.0, "name": "Side"}, {"length_m": 280.0})
    shapes = [line(300), line(290, east=2), line(280, east=1)]
    out, review = cd.apply_rules(df, gpd.GeoSeries(shapes, index=df["osm_key"], crs=4326))
    summary = cd.summarize(out, review)
    rule = next(row for row in summary["funnel"] if row["rule"] == "R11")
    assert (rule["action"], rule["n"], rule["n_by_class"], rule["n_left"]) == ("drop", 1, {"intermediate": 1}, 2)
    assert summary["flag_counts"]["overlaps_longer_run"] == 1 and summary["status_counts"] == {"model": 2, "dropped": 1}


def test_duplicates_are_found_at_any_place():
    """Runs of one group are measured in the UTM zone of the group, wherever it is."""
    move = shapely.transform(np.array([line(300), line(280, east=2)]), lambda xy: xy + (-37.5, 20.4))       # Alaska
    assert drop_rules_of(*move)[0] == ["", "R11"]


@pytest.mark.parametrize("name", ["Main", None, "Side"])
@pytest.mark.parametrize("length_m", [200.0, 400.0])
def test_an_area_is_no_second_drawing_of_a_line(name, length_m):
    """Both ways to map a run stay, whichever is the longer, and neither is flagged."""
    df = runs({"name": "Main", "length_m": 300.0}, AREA | {"name": name, "length_m": length_m, "path_length_m": length_m})
    shapes = gpd.GeoSeries([line(300), strip(-20, 20, 0, 300)], index=df["osm_key"], crs=4326)
    out, review = cd.apply_rules(df, shapes)
    assert (out["status"] == "model").all() and not out["overlaps_longer_run"].any() and review == []


# ---------------------------------------------------------------- the same ground


def strip(west, east, south, north):
    """A run area with these borders, in metres east and north of UTAH."""
    return shapely.Polygon([away(west, south), away(east, south), away(east, north), away(west, north)])


def area_and_line(inside_m, length_m):
    """A square of 200 m (w2) and a straight run line (w1) of which inside_m of its length_m lie in it."""
    df = runs({"osm_key": "w1", "length_m": length_m}, AREA | {"osm_key": "w2"}).assign(status="model")
    return df, gpd.GeoSeries([line(length_m, east=100, north=inside_m - length_m), strip(0, 200, 0, 200)],
                             index=["w1", "w2"], crs=4326)


@pytest.mark.parametrize(("inside_m", "length_m", "linked"), [(60, 1000, True), (40, 1000, False), (30, 50, True), (20, 50, False)])
def test_what_counts_as_the_same_ground(inside_m, length_m, linked):
    df, geoms = area_and_line(inside_m, length_m)
    assert list(cd.same_ground(df, geoms)) == ([("w2", "w1")] if linked else [])


def shared_by(*shapes, **columns):
    """What same_ground finds among shapes that are called w0, w1, ..; polygons are run areas and lines are run lines."""
    df = runs(*(AREA if shape.geom_type.endswith("Polygon") else {} for shape in shapes)).assign(**{"status": "model"} | columns)
    return cd.same_ground(df, gpd.GeoSeries(list(shapes), index=df["osm_key"], crs=4326))


def ground_of(*shapes, **columns):
    """Only the pairs of shared_by."""
    return list(shared_by(*shapes, **columns))


def test_a_pair_comes_with_what_it_shares():
    """The metres of the line inside the area, and for two areas the share of the smaller one that both have."""
    square, first, second = strip(0, 200, 0, 200), line(1000, east=100, north=-940), line(300, east=50, north=50)
    assert shared_by(square, first, second) == {("w0", "w1"): pytest.approx(60, abs=0.5), ("w0", "w2"): pytest.approx(150, abs=0.5)}
    assert shared_by(strip(0, 100, 0, 900), strip(0, 100, -90, 110)) == {("w0", "w1"): pytest.approx(0.55, abs=0.002)}


@pytest.mark.parametrize("inside_m, linked", [(48, True), (40, False)])
def test_a_small_area_needs_half_its_longer_side(inside_m, linked):
    """It is 90 m long, 4 m wide and turned by 45 degrees. A box along the compass would have sides of 66 m."""
    small = shapely.Polygon([away(0, 0), away(63.64, 63.64), away(60.81, 66.47), away(-2.83, 2.83)])
    start = away(-1.41 + 0.7071 * (inside_m - 500), 1.41 + 0.7071 * (inside_m - 500))
    through = shapely.LineString([start, GEOD.fwd(*start, 45, 500)[:2]])
    assert ground_of(small, through) == ([("w0", "w1")] if linked else [])


@pytest.mark.parametrize("overlap_m, linked", [(110, True), (90, False)])
def test_two_areas_are_one_when_they_share_half_of_the_smaller(overlap_m, linked):
    large, small = strip(0, 100, 0, 900), strip(0, 100, -200 + overlap_m, overlap_m)
    assert ground_of(small, large) == ([("w0", "w1")] if linked else [])


def test_pairs_with_lines_come_first_and_all_are_sorted():
    pairs = ground_of(strip(0, 100, 0, 300), strip(200, 300, 0, 300), strip(0, 100, 0, 290), line(300, east=250), line(300, east=50),
                      line(300, east=60), line(300, east=500), strip(490, 520, 0, 300), strip(0, 90, 0, 300))
    assert pairs == [("w0", "w4"), ("w0", "w5"), ("w1", "w3"), ("w2", "w4"), ("w2", "w5"), ("w7", "w6"), ("w8", "w4"), ("w8", "w5"),
                     ("w0", "w2"), ("w0", "w8"), ("w2", "w8")]
    assert ground_of(line(300), line(300)) == [] and ground_of(line(300)) == []         # two lines are the business of R11


def test_only_runs_that_were_not_dropped_have_ground():
    shapes = strip(0, 100, 0, 300), line(300, east=50)
    assert ground_of(*shapes, status=["model", "score_only"]) == [("w0", "w1")]
    assert ground_of(*shapes, status=["model", "dropped"]) == ground_of(*shapes, status=["dropped", "model"]) == []


def test_ground_of_odd_outlines():
    """An outline that crosses itself, a relation of two parts, a hole with a run in it, and an outline without any ground."""
    crossed = shapely.Polygon([away(0, 0), away(100, 300), away(100, 0), away(0, 300)])
    assert ground_of(crossed, line(300, east=80)) == [("w0", "w1")]
    parts = shapely.MultiPolygon([strip(0, 100, 0, 100), strip(0, 100, 400, 700)])
    assert ground_of(parts, line(300, east=50, north=400), line(280, east=50, north=110)) == [("w0", "w1")]
    ring = strip(0, 300, 0, 300).difference(strip(100, 200, 20, 280))
    assert ground_of(ring, line(250, east=150, north=25), line(250, east=50)) == [("w0", "w2")]
    point = shapely.Polygon([away(0, 100)] * 3)
    assert ground_of(point, line(300), strip(-50, 50, 0, 300)) == [("w2", "w1")]


def test_runs_of_two_groups_are_paired_within_each_and_measured_in_its_zone():
    """Of the last line 49 m are in the area. In the zone of the other group they would measure over 50 m."""
    alaska = [shapely.transform(shape, lambda xy: xy + (-37.5, 20.4)) for shape in (
        strip(0, 100, 0, 300), line(300, east=50), line(1000, east=70, north=251))]
    pairs = ground_of(strip(0, 100, 0, 300), line(300, east=50), *alaska, group_id=["g0", "g0", "g1", "g1", "g1"])
    assert pairs == [("w0", "w1"), ("w2", "w3")]


def test_the_same_ground_in_two_groups_stops_the_script():
    shapes = strip(0, 100, 0, 300), line(300, east=50)
    with pytest.raises(SystemExit, match="w0 .*g0.* w1 .*g1"):
        ground_of(*shapes, group_id=["g0", "g1"])
    assert ground_of(shapes[0], line(300, east=50, north=290), group_id=["g0", "g1"]) == []     # 10 m are not the same ground


# ---------------------------------------------------------------- trails


def test_area_joins_the_trail_of_the_line_on_its_ground():
    df = pd.DataFrame({"osm_key": ["w1", "w2", "w3", "w4"], "group_id": "g1", "name": ["Apex", None, "Bowl", "Cirque"]})
    trail = cd.trail_ids(df, [("w2", "w1"), ("w2", "w3")])
    assert trail.nunique() == 2 and trail[:3].nunique() == 1 and trail[3] not in set(trail[:3])
    assert cd.trail_ids(df, []).nunique() == 4


def test_joined_trails_get_the_first_of_their_ids():
    df = pd.DataFrame({"osm_key": ["w9", "w2", "w3", "w4", "w5"], "group_id": "g1", "name": ["bowl", "Zoo", None, "ZOO", None]},
                      index=[7, 3, 5, 1, 9])
    trail = cd.trail_ids(df, [("w3", "w4"), ("w3", "w9")])
    assert trail.to_dict() == {7: "g1#w3", 3: "g1#w3", 5: "g1#w3", 1: "g1#w3", 9: "g1#w5"}      # "Zoo" comes along by its name


def test_columns_of_the_same_ground():
    """The areas w1 and w2 lie on the run w0; w3 only shares ground with w2, and nobody with w4."""
    df = runs({"name": "Apex"}, AREA, AREA, AREA, AREA).assign(status="model")
    out, summary = cd.join_trails(df, [("w1", "w0"), ("w2", "w0"), ("w2", "w3")])
    assert out["area_on_line"].tolist() == [0, 1, 1, 0, 0] and out["trail_id"].tolist() == ["g0#w1"] * 4 + ["g0#w4"]
    assert summary == {"pairs": 3, "areas_on_a_line": 2, "largest_set": 4}
    out, summary = cd.join_trails(df, [])
    assert not out["area_on_line"].any() and summary == {"pairs": 0, "areas_on_a_line": 0, "largest_set": 0}


# ---------------------------------------------------------------- splits


def split_frame(classes, n_groups=40):
    """Model rows in groups of 10; five rows of each group carry two names, the others none. All are lines."""
    names = ["Main", "Main ", "Bowl", "bowl", "MAIN", None, None, None, " ", None]
    df = pd.DataFrame({"osm_key": [f"w{i}" for i in range(10 * n_groups)], "status": "model", "y": classes, "mapped_as": "line",
                       "group_id": np.repeat([f"g{g}" for g in range(n_groups)], 10), "name": names * n_groups})
    return df.assign(trail_id=cd.trail_ids(df, []))


def splits_before_areas(df, min_class_rows, max_class_gap):
    """The split of every run as clean_dataset.py drew it when the dataset had only lines: the same steps, written down again."""
    model = df[df["status"] == "model"]
    name = model["name"].fillna("").str.strip().str.lower()
    trail = (model["group_id"] + "/" + name).where(name != "", model["group_id"] + "#" + model["osm_key"])
    fold, _ = cd.draw_folds(model["y"], model["group_id"], mc.SEED, 0, max_class_gap, mc.MAX_SPLIT_TRIES)
    test = model["group_id"].map(fold) == 0
    trails = model[~test].groupby(trail)["group_id"].first().sort_index()
    order = np.random.default_rng(mc.SEED).permutation(len(trails))
    drawn = trails.iloc[order[:round(mc.IN_RESORT_SHARE * len(trails))]]
    emptied = drawn[~drawn.isin(trails.drop(drawn.index))].drop_duplicates(keep="last")
    split = pd.Series("dev", index=model.index).mask(trail.isin(drawn.index.difference(emptied.index)), "test_in").mask(test, "test")
    return split.reindex(df.index)


def add_areas(lines, seed):
    """Add run areas to some lines, and run lines without a rating, with pairs drawn at random.

    Every group gets five areas, one of them unrated, and two unrated lines. Each area is paired with up to two runs of its
    group; so there are areas alone, chains of areas and lines, and rated runs that only an unrated one joins. Two more groups
    have only areas, a third has areas and an unrated line.

    Returns:
        A (runs, pairs) tuple. The lines come first, as they were.
    """
    rng = np.random.default_rng(seed)
    unrated = {"y": np.nan, "status": "score_only"}
    rows, pairs = [], []
    for group in [*lines["group_id"].unique(), "a0", "a1", "a2"]:
        own = lines.loc[lines["group_id"] == group, "osm_key"].tolist()
        new = [{"osm_key": f"{group}l{i}", "mapped_as": "line"} | unrated for i in range(0 if group in ("a0", "a1") else 2)]
        areas = [{"osm_key": f"{group}a{i}", "mapped_as": "area", "y": float(rng.integers(4)), "status": "model"} for i in range(5)]
        areas[0] |= unrated
        rows += [row | {"group_id": group, "name": None} for row in new + areas]
        others = own + [row["osm_key"] for row in new]
        for i, area in enumerate(areas):
            pairs += [(area["osm_key"], str(other)) for other in rng.choice(others, rng.integers(3), replace=False)] if others else []
            pairs += [(areas[j]["osm_key"], area["osm_key"]) for j in range(i) if rng.random() < 0.1]
    df = pd.concat([lines.drop(columns="trail_id"), pd.DataFrame(rows)], ignore_index=True)
    return df.assign(trail_id=cd.trail_ids(df, pairs)), pairs


@pytest.fixture
def mixed():
    """400 rows whose class is drawn at random."""
    return split_frame(np.random.default_rng(0).integers(0, 4, 400).astype(float))


def test_trail_ids(mixed):
    trails = cd.trail_ids(mixed, [])
    assert trails[:10].nunique() == 7 and trails[0] == trails[1] == trails[4] and trails[2] == trails[3]
    assert trails[0] != trails[10] and trails.nunique() == 7 * 40                       # a name counts within its group only


def test_splits_keep_groups_and_trails_whole(mixed):
    out, info = cd.assign_splits(mixed, min_class_rows=5, max_class_gap=0.15)
    out_groups = set(out.loc[out["split"] == "test", "group_id"])
    # Out-of-resort groups are held out whole.
    assert not out_groups & set(out.loc[out["split"] != "test", "group_id"])
    assert 0.1 < (out["split"] == "test").mean() < 0.3 and 0.05 < (out["split"] == "test_in").mean() < 0.2
    inside = out[out["split"].isin(["dev", "test_in"])]
    assert inside.groupby("trail_id")["split"].nunique().max() == 1                         # a named trail is never on both sides
    assert out.loc[out["split"] == "test_in", "cv_fold_r1"].isna().all()
    assert out.loc[out["split"] == "dev"].groupby("group_id")["cv_fold_r1"].nunique().max() == 1
    assert out.equals(cd.assign_splits(mixed, min_class_rows=5, max_class_gap=0.15)[0]) and len(info["seeds"]) == 4


@pytest.mark.parametrize("seed", range(8))
def test_lines_are_split_as_before_there_were_areas(seed):
    lines = split_frame(np.random.default_rng(seed).integers(0, 4, 400).astype(float))
    lines.loc[lines.index % 10 == 5, ["status", "y"]] = ["score_only", np.nan]
    before = splits_before_areas(lines, 5, 0.15)
    out, _ = cd.assign_splits(lines, min_class_rows=5, max_class_gap=0.15)
    pd.testing.assert_series_equal(out["split"], before, check_names=False)

    # With areas no line is newly held back, and a line leaves the in-resort set only for one on the same ground.
    df, pairs = add_areas(lines, seed)
    out, _ = cd.assign_splits(df, min_class_rows=5, max_class_gap=0.15)
    now = out["split"][:len(lines)]
    moved = now.ne(before) & before.notna()
    assert pairs and set(before[moved]) == {"test_in"} and set(now[moved]) == {"dev"}
    stayed = set(out.loc[now.index[(now == "dev") & (before == "dev")], "trail_id"])
    assert set(out.loc[moved[moved].index, "trail_id"]) <= stayed
    lines_alone, _ = cd.assign_splits(df[df["mapped_as"] == "line"].assign(trail_id=lambda d: cd.trail_ids(d, [])),
                                      min_class_rows=5, max_class_gap=0.15)
    pd.testing.assert_series_equal(lines_alone["split"][:len(lines)], before, check_names=False)


@pytest.mark.parametrize("seed", range(8))
def test_runs_on_the_same_ground_are_on_one_side(seed):
    df, pairs = add_areas(split_frame(np.random.default_rng(seed).integers(0, 4, 400).astype(float)), seed)
    out, info = cd.assign_splits(df, min_class_rows=5, max_class_gap=0.15)
    by_key = out.set_index("osm_key")
    rated = by_key[by_key["status"] == "model"]
    assert set(rated["split"]) == {"dev", "test", "test_in"} and by_key.loc[by_key["status"] != "model", "split"].isna().all()

    # Follow the pairs from run to run, through unrated runs too, with nothing of trail_ids.
    neighbours = {key: set() for key in by_key.index}
    for a, b in [*pairs, *((a, b) for _, keys in out[out["name"].fillna("").str.strip() != ""].groupby(
            ["group_id", out["name"].str.strip().str.lower()])["osm_key"] for a, b in zip(keys, keys[1:]))]:
        neighbours[a].add(b)
        neighbours[b].add(a)
    several = through_unrated = 0
    for start in by_key.index:
        reached, todo = {start}, [start]
        while todo:
            new = neighbours[todo.pop()] - reached
            reached |= new
            todo += new
        assert by_key.loc[list(reached), "trail_id"].nunique() == 1
        sides = rated.loc[rated.index.isin(reached)]
        assert sides["split"].nunique() <= 1 and (sides[["cv_fold_r1", "cv_fold_r2", "cv_fold_r3"]].nunique() <= 1).all()
        several += sides["mapped_as"].nunique() > 1
        through_unrated += start.startswith("g") and "l" in start and len(sides) > 1
    assert several and through_unrated

    # Where the areas go: with their lines, else to test in the held-out groups; a share of the other sets is drawn.
    has_line = rated.loc[rated["mapped_as"] == "line", "group_id"].unique()
    held_out = rated.loc[(rated["split"] == "test") & (rated["mapped_as"] == "line"), "group_id"].unique()
    assert (rated.loc[rated["group_id"].isin(held_out), "split"] == "test").all()
    assert (rated.loc[~rated["group_id"].isin(has_line), "split"] == "dev").all() and {"a0", "a1", "a2"}.isdisjoint(has_line)
    alone = rated[rated["group_id"].isin(set(has_line) - set(held_out))].groupby("trail_id").filter(
        lambda rows: (rows["mapped_as"] == "area").all()).groupby("trail_id")["split"].first()
    assert len(alone) > 20 and (alone == "test_in").sum() == round(mc.IN_RESORT_SHARE * len(alone))
    assert info["rows_by_mapped_as"] == {split: {kind: int(((rated["split"] == split) & (rated["mapped_as"] == kind)).sum())
                                                 for kind in ("line", "area")} for split in ("dev", "test", "test_in")}
    assert sum(info["rows_by_split"].values()) == len(rated) and info["fold_sizes"]["r1"] == rated["cv_fold_r1"].value_counts().sort_index().tolist()


def test_two_runs_joined_by_an_unrated_one_are_on_the_same_side():
    """Of a held-back trail and a development trail, the unrated area between them makes development trails of both."""
    lines = split_frame(np.random.default_rng(0).integers(0, 4, 400).astype(float))
    before, _ = cd.assign_splits(lines, min_class_rows=5, max_class_gap=0.15)
    unnamed = before[before["name"].isna()]
    held = unnamed[unnamed["split"] == "test_in"].iloc[0]
    other = unnamed[(unnamed["split"] == "dev") & (unnamed["group_id"] == held["group_id"])].iloc[0]
    new = {"osm_key": "r1", "group_id": held["group_id"], "mapped_as": "area", "status": "score_only"}
    df = pd.concat([lines, pd.DataFrame([new])], ignore_index=True)
    df["trail_id"] = cd.trail_ids(df, [("r1", held["osm_key"]), ("r1", other["osm_key"])])
    after = cd.assign_splits(df, min_class_rows=5, max_class_gap=0.15)[0].set_index("osm_key")["split"]
    assert after[[held["osm_key"], other["osm_key"]]].tolist() == ["dev", "dev"] and pd.isna(after["r1"])
    rest = before.set_index("osm_key")["split"].drop(held["osm_key"])
    pd.testing.assert_series_equal(after[rest.index], rest)


def test_splits_stop_when_no_seed_qualifies():
    with pytest.raises(SystemExit, match="no split"):
        cd.assign_splits(split_frame(np.repeat(np.arange(40) % 4, 10)), min_class_rows=50, max_tries=5)


def test_folds_are_alike_and_every_group_keeps_a_development_run(mixed):
    out, info = cd.assign_splits(mixed, min_class_rows=5, max_class_gap=0.1)
    dev = out[out["split"] == "dev"]
    for fold in ("cv_fold_r1", "cv_fold_r2", "cv_fold_r3"):
        rows = pd.crosstab(dev[fold], dev["y"])
        assert rows.index.tolist() == [0, 1, 2, 3, 4] and rows.min().min() >= 5
        assert (rows.sum(axis=1) / len(dev)).between(0.15, 0.25).all()
        assert (rows.div(rows.sum(axis=1), axis=0) - dev["y"].value_counts(normalize=True)).abs().max().max() <= 0.1
    assert not dev["cv_fold_r1"].equals(dev["cv_fold_r2"])
    assert set(out.loc[out["split"] == "test_in", "group_id"]) <= set(dev["group_id"])
    assert info["fold_sizes"]["r1"] == dev["cv_fold_r1"].value_counts().sort_index().tolist()
    assert info["fold_sizes"]["test"][0] == info["rows_by_split"]["test"] == (out["split"] == "test").sum()
    assert sum(info["rows_by_split"].values()) == 400


def test_a_minimum_per_class_is_asked_of_the_development_folds(mixed):
    """About 14 rows of each class are in a fold, so at least 60 is out of reach however the groups fall."""
    with pytest.raises(SystemExit, match="no split.*101"):
        cd.assign_splits(mixed, min_class_rows=60, max_class_gap=0.15, max_tries=3)


def test_folds_must_be_alike_in_size(mixed):
    """A group with 30% of the runs makes its fold too large wherever it goes."""
    with pytest.raises(SystemExit, match="no split"):
        cd.assign_splits(mixed.assign(group_id=mixed["group_id"].mask(mixed.index < 120, "g0")),
                         min_class_rows=0, max_class_gap=1.0)


def test_a_group_drawn_whole_gets_its_last_trail_back():
    trails = pd.Series({"g0/a": "g0", "g1/a": "g1", "g1/b": "g1", **{f"g2/{i}": "g2" for i in range(20)}})
    drawn = cd.draw_trails(trails, share=1.0)
    assert set(trails.drop(drawn)) == {"g0", "g1", "g2"} and len(drawn) == 20           # one trail of each group stays
    order = trails.sort_index().index[np.random.default_rng(mc.SEED).permutation(23)]
    assert set(trails.index) - set(drawn) == {[t for t in order if trails[t] == g][-1] for g in ("g0", "g1", "g2")}
    half = cd.draw_trails(trails, share=0.5)
    assert set(half) <= set(order[:12]) and len(half) >= 10 and set(trails.drop(half)) == {"g0", "g1", "g2"}


def test_folds_need_every_class(mixed):
    """A class that no run has can't have its minimum in any fold."""
    with pytest.raises(SystemExit, match="no split"):
        cd.assign_splits(mixed.assign(y=mixed["y"].clip(upper=2)), min_class_rows=1, max_class_gap=1.0, max_tries=3)


def test_splits_do_not_depend_on_row_order(mixed):
    out, info = cd.assign_splits(mixed, min_class_rows=5, max_class_gap=0.15)
    shuffled, info2 = cd.assign_splits(mixed.sample(frac=1, random_state=1), min_class_rows=5, max_class_gap=0.15)
    pd.testing.assert_frame_equal(shuffled.sort_index(), out)
    assert info == info2


def test_only_model_rows_are_split(mixed):
    status = mixed["status"].mask(mixed.index % 10 == 5, "score_only").mask(mixed.index % 10 == 6, "dropped")
    df = mixed.assign(status=status, y=mixed["y"].where(status == "model"))
    out, info = cd.assign_splits(df, min_class_rows=5, max_class_gap=0.15)
    others = out[out["status"] != "model"]
    assert others["split"].isna().all() and others["cv_fold_r1"].isna().all() and others["trail_id"].notna().all()
    assert sum(info["rows_by_split"].values()) == 320 and out.loc[out["status"] == "model", "split"].notna().all()


def test_split_summary_is_ready_for_json(mixed):
    _, info = cd.assign_splits(mixed, min_class_rows=5, max_class_gap=0.15)
    assert set(json.loads(json.dumps(info))) == {"seeds", "fold_sizes", "class_shares", "largest_groups", "rows_by_split",
                                                 "rows_by_mapped_as"}
    assert info["rows_by_mapped_as"] == {split: {"line": n, "area": 0} for split, n in info["rows_by_split"].items()}
    assert set(info["seeds"]) == set(info["fold_sizes"]) == {"test", "r1", "r2", "r3"}
    assert info["seeds"]["test"] >= mc.SEED and info["seeds"]["r2"] >= mc.CV_SEEDS[1]
    assert set(info["class_shares"]) == {"dev", "test", "test_in", "r1", "r2", "r3"} and len(info["class_shares"]["r3"]) == 5
    assert list(info["class_shares"]["dev"]) == list(mc.CLASS_NAMES)
    assert sum(info["class_shares"]["dev"].values()) == pytest.approx(1)
    largest = info["largest_groups"]["test"][0]
    assert largest["rows"] == 10 and largest["share"] == pytest.approx(10 / info["rows_by_split"]["test"])


# ---------------------------------------------------------------- the shared test frame


def test_model_frame_fixture_is_complete(model_frame):
    assert set(mc.ALLOWLIST) <= set(model_frame.columns)
    assert (model_frame["status"] == "model").sum() == 600 and (model_frame["status"] == "score_only").sum() == 60
    assert model_frame[model_frame["split"] == "dev"].groupby("cv_fold_r1")["y"].nunique().min() == 4
    assert {"dev", "test", "test_in"} <= set(model_frame["split"])
    assert model_frame.loc[model_frame["split"] == "test_in", "y"].nunique() == 4


@pytest.mark.parametrize("seed", range(5))
def test_model_frame_covers_what_the_later_scripts_look_at(seed):
    df = make_model_frame(seed=seed)
    assert cd.self_checks(df, 660, []) == [] and set(mc.BLOCKS["X1"] + mc.BLOCKS["X2"]) <= set(df.columns)
    model, dev = df[df["status"] == "model"], df[df["split"] == "dev"]
    band = np.digitize(dev["lon"], [-115, -102, -82])
    assert (dev.groupby(band)["y"].nunique() == 4).all() and set(band) == {0, 1, 2, 3}
    assert (dev.groupby(band)["country"].nunique() == 2).all()
    assert all(dev.groupby(f"cv_fold_r{r}")["y"].nunique().min() == 4 for r in (1, 2, 3))
    for split, rows in model.groupby("split"):
        assert rows["y"].nunique() == 4 and set(rows["country"]) == {"US", "CA"} and rows["dem_res_m"].nunique() == 3, split
    assert model.loc[model["split"] == "test", "group_id"].nunique() == 6 and dev["group_id"].nunique() == 24
    assert 0.12 < (df["split"] == "test_in").sum() / (df["split"] != "test")[:600].sum() < 0.18
    assert model.groupby("group_id")["y"].nunique().median() == 4                      # labels vary inside groups
    assert model["y"].corr(model["slope_p90_deg"], method="spearman") > 0.6

    assert set(model["difficulty_raw"]) == set(mc.TARGET6_ORDER) and set(model["y6"]) == set(range(6))
    others = df[df["status"] == "score_only"]
    assert (others["difficulty_raw"].isna().sum(), (others["difficulty_raw"] == "freeride").sum()) == (30, 30)
    assert others[["y", "y6", "split"]].isna().all().all() and others["group_id"].nunique() == 30
    shared = model.groupby("trail_id")["osm_key"].transform("size")
    assert 0.25 < (shared > 1).mean() < 0.4 and shared.max() == 3
    assert (dev[["very_short", "flat", "label_conflict"]].sum() >= 5).all()
    assert 0 < df["slope_p90_grp_rank"].isna().sum() < 30 and 0 < df["sinuosity"].isna().sum() < 30
    assert df["resort"].isna().any() and df["map_link"].str.startswith("https://").all()


@pytest.mark.parametrize("seed", range(5))
def test_model_frame_has_run_areas_in_every_split(seed):
    df, lines = make_model_frame(seed=seed), make_model_frame(seed=seed, areas=False)
    area, no_path = df["is_area"] == 1, df["elevation_flags"].str.contains("path_straight", na=False)
    assert (df["mapped_as"] == np.where(area, "area", "line")).all() and not lines["is_area"].any()
    assert area[no_path].all() and 0.1 < area.mean() < 0.14 and 0.15 < no_path.sum() / area.sum() < 0.25
    for split in ("dev", "test", "test_in"):
        own = df["split"] == split
        assert set(df.loc[own & area, "area_on_line"]) == {0, 1} and (own & no_path).any(), split
    assert not df.loc[~area, "area_on_line"].any()

    gaps = [*mc.PATH_PREDICTORS, "steepest_100m_grp_rank"]
    assert df.loc[no_path, gaps].isna().all().all()
    pd.testing.assert_frame_equal(df[~area], lines[~area], check_dtype=False)          # a line is what it is without areas
    about_areas = ["is_area", "mapped_as", "path_length_m", "area_on_line", "elevation_flags", "closed_loop", *gaps]
    pd.testing.assert_frame_equal(df.drop(columns=about_areas), lines.drop(columns=about_areas))


def test_model_frame_is_what_the_rules_make_of_it(model_frame):
    """The made-up statuses, ratings and flags are the ones the rules give, so later tests see consistent data."""
    raw = model_frame.drop(columns=ADDED)
    out, _ = cd.apply_rules(raw, lines_of(raw))
    assert set(out.columns) == set(model_frame.columns) - set(mc.BLOCKS["G"]) - SPLIT_COLUMNS
    pd.testing.assert_frame_equal(out, model_frame[out.columns], check_dtype=False)


# ---------------------------------------------------------------- checks


def test_self_checks_pass_on_the_made_up_dataset(model_frame):
    assert cd.self_checks(model_frame, 660, []) == []


@pytest.mark.parametrize("message, change", [
    ("rows", lambda df: df.iloc[1:]),
    ("status", lambda df: df.assign(status=df["status"].mask(df["split"] == "dev", "kept"))),
    ("drop_rule disagree", lambda df: df.assign(drop_rule=df["drop_rule"].mask(df.index == 3, "R05"))),
    ("but not to model", lambda df: df.assign(split=df["split"].mask(df["status"] == "score_only", "dev"))),
    ("y outside", lambda df: df.assign(y=df["y"].mask(df.index == df.index[3], 4.0))),
    ("y outside", lambda df: df.assign(y=df["y"].mask(df.index == df.index[3]))),
    ("no split", lambda df: df.assign(split=df["split"].mask(df.index == df[df["split"] == "test"].index[0]))),
    ("out-of-resort", lambda df: df.assign(split=df["split"].mask(df.index == df[df["split"] == "test"].index[0], "test_in"))),
    ("trail", lambda df: df.assign(trail_id=df["trail_id"].mask(df["group_id"] == "g1", "g1/all"))),
    ("no development run", lambda df: df.assign(split=df["split"].mask(df["group_id"] == "g1", "test_in"))),
    ("folds of repeat 2",
     lambda df: df.assign(cv_fold_r2=df["cv_fold_r2"].mask(df.index == df[df["split"] == "dev"].index[0], 9))),
    ("no fold in repeat 3",
     lambda df: df.assign(cv_fold_r3=df["cv_fold_r3"].mask(df.index == df[df["split"] == "dev"].index[0]))),
    ("length_m", lambda df: df.assign(length_m=df["length_m"].mask(df.index == 5))),
])
def test_self_checks_name_what_is_wrong(model_frame, message, change):
    fails = cd.self_checks(change(model_frame), 660, [])
    assert fails and any(message in f for f in fails)


@pytest.mark.parametrize("other_is_area", [0, 1])
def test_self_checks_compare_the_two_runs_of_a_pair_themselves(model_frame, other_is_area):
    """A trail_id that was not joined must not hide that a split divides a pair, be the other run a line or an area."""
    apart = "on another side of a split, or in another fold, than a run on the same ground"
    unjoined = "on another trail than a run on the same ground"
    dev = model_frame["split"] == "dev"
    area = model_frame.index[dev & (model_frame["is_area"] == 1) & model_frame["name"].isna()][0]
    group = model_frame["group_id"] == model_frame.loc[area, "group_id"]
    other = next(i for i in model_frame.index[dev & group & (model_frame["is_area"] == other_is_area)] if i != area)
    key, pair = model_frame.loc[area, "osm_key"], [tuple(model_frame.loc[[area, other], "osm_key"])]
    df = model_frame.assign(trail_id=model_frame["trail_id"].mask(model_frame.index == area, model_frame.loc[other, "trail_id"]))
    assert cd.self_checks(df, 660, pair) == []

    # The trails were not joined, which divides nothing yet ..
    assert cd.self_checks(model_frame, 660, pair) == [f"1 runs {unjoined}, e.g. {key}"]
    # .. and now one of the two is held back. Without the pair nothing seems wrong.
    held = model_frame.copy()
    held.loc[area, ["split", "cv_fold_r1", "cv_fold_r2", "cv_fold_r3"]] = ["test_in", np.nan, np.nan, np.nan]
    assert cd.self_checks(held, 660, []) == []
    assert cd.self_checks(held, 660, pair) == [f"1 runs {unjoined}, e.g. {key}", f"1 runs {apart}, e.g. {key}"]
    # Another fold is as bad as another set.
    moved = df.assign(cv_fold_r2=df["cv_fold_r2"].mask(df.index == area, (df["cv_fold_r2"] + 1) % 5))
    assert f"1 runs {apart}, e.g. {key}" in cd.self_checks(moved, 660, pair)


def test_a_run_that_is_only_scored_is_on_no_side(model_frame):
    dev = model_frame["split"] == "dev"
    in_dev_group = model_frame["group_id"].isin(model_frame.loc[dev, "group_id"])
    scored = model_frame.index[(model_frame["status"] == "score_only") & in_dev_group][0]
    other = model_frame.index[dev & (model_frame["group_id"] == model_frame.loc[scored, "group_id"])][0]
    df = model_frame.assign(trail_id=model_frame["trail_id"].mask(model_frame.index == scored, model_frame.loc[other, "trail_id"]))
    assert cd.self_checks(df, 660, [tuple(df.loc[[scored, other], "osm_key"])]) == []


def test_only_an_area_without_a_path_may_lack_what_needs_one(model_frame):
    model = model_frame["status"] == "model"
    stuck = model & model_frame["elevation_flags"].str.contains("path_straight", na=False)
    area = model & (model_frame["is_area"] == 1) & ~stuck
    assert model_frame.loc[stuck, list(mc.PATH_PREDICTORS)].isna().all().all() and cd.self_checks(model_frame, 660, []) == []
    for row in (model_frame.index[area][0], model_frame.index[model & (model_frame["is_area"] == 0)][0]):
        for c in mc.PATH_PREDICTORS:
            fails = cd.self_checks(model_frame.assign(**{c: model_frame[c].mask(model_frame.index == row)}), 660, [])
            assert fails == ([] if c in mc.GAP_PREDICTORS else [f"1 runs to model with no {c}, e.g. {model_frame.loc[row, 'osm_key']}"])
    lacking = model_frame.assign(slope_p90_deg=model_frame["slope_p90_deg"].mask(model_frame.index == model_frame.index[stuck][0]))
    assert len(cd.self_checks(lacking, 660, [])) == 1                                       # this one needs no path


def test_self_checks_allow_the_known_gaps(model_frame):
    gaps = dict.fromkeys([*mc.BLOCKS["G"], "steepest_50m_deg", "sinuosity", "fall_line_ratio"], np.nan)
    assert cd.self_checks(model_frame.assign(**gaps), 660, []) == []
    unused = model_frame["length_m"].mask(model_frame["status"] == "score_only")
    assert cd.self_checks(model_frame.assign(length_m=unused), 660, []) == []               # only model rows are checked


# ---------------------------------------------------------------- the whole script

REVIEW_FILES = [f"{stem}.{kind}" for stem in ("difficulty_cleaning_review", "difficulty_same_ground_review")
                for kind in ("csv", "html")]
FILES = ["difficulty_cleaning.json", "difficulty_model_data.csv", *REVIEW_FILES]


@pytest.fixture(scope="module")
def big_frame():
    """A dataset as build_dataset.py writes it, large enough for 50 runs of every class in each fold. One area is a relation."""
    df = make_model_frame(n=4000, groups=80).drop(columns=ADDED)
    df.loc[[10, 11], "difficulty_raw"] = ["Intermediate ", "purple"]
    df.loc[12, ["lifecycle", "name"]] = ["disused", "</script><b>Main & Co</b>"]     # a name must not break the review page
    assert not df.loc[10:12, "is_area"].any()
    df.loc[df.index[df["is_area"] == 1][0], "osm_key"] = "r7"
    return df


@pytest.fixture(scope="module")
def big_shapes(big_frame):
    """The lines of lines_of, and the areas as strips in their place. Every other area reaches over the run before it.

    Returns:
        A (shapes, on_line) tuple: the shapes by osm_key, and the keys of the areas that reach over a line that is not dropped.
    """
    shapes, on_line = lines_of(big_frame), set()
    area, group = big_frame["is_area"] == 1, big_frame["group_id"]
    for i in big_frame.index[area]:
        wide = i % 2 == 0 and i > 0 and group[i] == group[i - 1]
        shapes.iloc[i] = strip(100 * i - (120 if wide else 20), 100 * i + 20, 0, 300)
        if wide and not area[i - 1] and i - 1 not in (11, 12):
            on_line.add(big_frame.loc[i, "osm_key"])
    return shapes, on_line


@pytest.fixture
def data_dir(tmp_path, big_frame, big_shapes):
    """A data folder with big_frame, its manifest, and a merged GeoPackage with the line or outline of every run."""
    (tmp_path / "out").mkdir()
    (tmp_path / "model").mkdir()
    merged = tmp_path / "out" / "ski_nature_merged.gpkg"
    area, number = (big_frame["is_area"] == 1).to_numpy(), big_frame["osm_key"].str[1:]
    relation = big_frame["osm_key"].str.startswith("r")
    tags = {"name": None, "piste_name": None, "piste_type": "downhill", "aerialway": None, "landuse": None}
    outlines = pd.DataFrame({"osm_id": number.where(relation), "osm_way_id": number.mask(relation)})[area]
    first = {"osm_id": None, "osm_way_id": big_frame.loc[~area, "osm_key"].iloc[0][1:]}         # an area with the way id of a run
    layers = {"lines": pd.DataFrame({"osm_id": number[~area]}).assign(**tags),
              "multilinestrings": pd.DataFrame([{"osm_id": "1"} | tags]),
              "multipolygons": pd.concat([pd.DataFrame([first]), outlines], ignore_index=True).assign(**tags)}
    shapes = {"lines": big_shapes[0][~area].to_numpy(), "multilinestrings": [shapely.MultiLineString([line(9)])],
              "multipolygons": [strip(-5000, 5000, -5000, 5000), *big_shapes[0][area]]}
    for layer, rows in layers.items():
        pyogrio.write_dataframe(gpd.GeoDataFrame(rows, geometry=shapes[layer], crs=4326), merged, layer=layer,
                                promote_to_multi=False)
    big_frame.to_csv(tmp_path / "model" / "difficulty_dataset.csv", index=False)
    (tmp_path / "model" / "difficulty_dataset.json").write_text(json.dumps(
        {"inputs": {"ski_nature_merged": file_signature(merged)}, "input_snapshot": "2026-11-08T21:21:00Z",
         "rules_hash": bd.rules_hash()}))
    return tmp_path


def change_manifest(data_dir, **values):
    """Change entries of the manifest that build_dataset.py leaves beside the dataset."""
    path = data_dir / "model" / "difficulty_dataset.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | values))


def run_script(data_dir, *options):
    cd.main(["--data-dir", str(data_dir), *options])
    return data_dir / "model" / "difficulty_model_data.csv"


def test_script_keeps_areas_with_the_lines_on_their_ground(data_dir, big_frame, big_shapes, capsys):
    df = mc.read_table(run_script(data_dir))
    area, on_line = df["mapped_as"] == "area", df["area_on_line"] == 1
    assert set(df.loc[on_line, "osm_key"]) == big_shapes[1] and len(big_shapes[1]) > 50 and not (on_line & ~area).any()
    before = splits_before_areas(df[~area], mc.MIN_FOLD_CLASS_ROWS, mc.MAX_CLASS_GAP)
    now = df.loc[~area, "split"]
    assert set(zip(before.dropna(), now.dropna())) <= {(s, s) for s in cd.SPLITS} | {("test_in", "dev")}
    left = df.index[on_line & (df["status"] == "model")] - 1                        # the run before each area
    both = df.loc[left, "status"] == "model"
    assert both.sum() > 50 and (df.loc[left, "split"].to_numpy() == df.loc[left + 1, "split"].to_numpy())[both].all()

    m = json.loads(manifest_of(data_dir))
    assert set(m["same_ground"]) == {"pairs", "areas_on_a_line", "largest_set"} and m["same_ground"]["pairs"] >= on_line.sum()
    assert m["same_ground"]["areas_on_a_line"] == on_line.sum() and m["same_ground"]["largest_set"] >= 2
    sizes = m["splits"]["rows_by_mapped_as"]
    assert {split: sum(size.values()) for split, size in sizes.items()} == m["splits"]["rows_by_split"]
    assert all(size["area"] > 0 for size in sizes.values())
    printed = capsys.readouterr().out
    assert "same_ground" in printed and "rows_by_mapped_as" in printed


def test_script_writes_the_cleaned_dataset(data_dir, big_frame, model_frame, capsys):
    df = mc.read_table(run_script(data_dir))
    assert len(df) == len(big_frame) and df["osm_key"].tolist() == big_frame["osm_key"].tolist()
    assert set(df.columns) == set(model_frame.columns) == set(big_frame.columns) | ADDED
    assert cd.self_checks(df, len(big_frame), []) == []
    assert df["status"].value_counts().to_dict() == {"model": 3998, "score_only": 60, "dropped": 2}
    assert df.loc[[11, 12], "drop_rule"].tolist() == ["R04", "R05"] and df["drop_rule"].notna().sum() == 2
    dropped = df["status"] == "dropped"
    assert df.loc[dropped, mc.BLOCKS["G"]].isna().all().all() and df.loc[~dropped, "ctx_missing"].notna().all()
    live = df[~dropped]
    assert live["ctx_missing"].equals((live.groupby("group_id")["group_id"].transform("size") < mc.MIN_GROUP_RUNS).astype(
        live["ctx_missing"].dtype))                                                         # dropped runs are nobody's neighbour
    printed = capsys.readouterr().out
    assert "4,060" in printed and "3,998" in printed
    assert str(json.loads(manifest_of(data_dir))["splits"]["seeds"]["r1"]) in printed


def manifest_of(data_dir):
    return (data_dir / "model" / "difficulty_cleaning.json").read_text()


def test_manifest(data_dir, big_frame):
    run_script(data_dir)
    m = json.loads(manifest_of(data_dir))
    assert {"inputs", "rules_hash", "funnel", "status_counts", "dropped_share_by_class", "flag_counts", "splits"} <= set(m)
    assert m["input_snapshot"] == "2026-11-08T21:21:00Z" and m["rules_hash"] == cd.rules_hash()
    assert m["inputs"] == {"difficulty_dataset": file_signature(data_dir / "model" / "difficulty_dataset.csv"),
                           "ski_nature_merged": file_signature(data_dir / "out" / "ski_nature_merged.gpkg")}
    funnel = {row["rule"]: row for row in m["funnel"]}
    assert list(funnel) == [f"R{i:02}" for i in range(1, 21)]
    assert (funnel["R01"]["n"], funnel["R01"]["action"], funnel["R01"]["n_by_class"]) == (1, "repair", {"intermediate": 1})
    assert funnel["R02"]["n"] == funnel["R03"]["n"] == 30 and funnel["R03"]["n_by_class"] == {"freeride": 30}
    assert funnel["R04"]["n_by_class"] == {"unknown": 1} and funnel["R05"]["n"] == 1
    assert [funnel[r]["n_left"] for r in ("R01", "R02", "R03", "R04", "R05", "R20")] == [4060, 4030, 4000, 3999, 3998, 3998]
    assert funnel["R06"]["n"] == m["flag_counts"]["very_short"] == (big_frame["length_m"] < 50).sum()
    assert funnel["R18"]["n"] == m["flag_counts"]["is_road"] == big_frame["is_road"].sum()
    assert all(sum(row["n_by_class"].values()) == row["n"] for row in m["funnel"])
    assert m["status_counts"] == {"model": 3998, "score_only": 60, "dropped": 2}
    assert m["dropped_share_by_class"]["unknown"] == 1 and m["dropped_share_by_class"]["freeride"] == 0
    assert set(mc.CLASS_NAMES) <= set(m["dropped_share_by_class"])


def test_review_files(data_dir):
    run_script(data_dir)
    rows = pd.read_csv(data_dir / "model" / "difficulty_cleaning_review.csv", keep_default_na=False)
    assert {"R01", "R02", "R03", "R04", "R05", "R16", "R20"} == set(rows["rule"]) and (rows["osm_link"] != "").all()
    page = (data_dir / "model" / "difficulty_cleaning_review.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S).group(1))
    assert [r["name"] for r in data["rows"] if r["rule"] == "R05"] == ["</script><b>Main & Co</b>"]
    assert len(data["rows"]) == len(rows) and set(data["rules"]) == set(cd.RULES) and "4,060 runs" in data["meta"]
    assert "NaN" not in page and not re.search(r"<(script|link|img)[^>]+(src|href)=", page)


def test_script_stops_when_the_trails_of_the_pairs_were_not_joined(data_dir, monkeypatch, capsys):
    by_name = cd.trail_ids
    monkeypatch.setattr(cd, "trail_ids", lambda df, pairs: by_name(df, []))
    with pytest.raises(SystemExit, match="nothing written"):
        run_script(data_dir)
    assert "than a run on the same ground" in capsys.readouterr().out
    assert not [name for name in FILES if (data_dir / "model" / name).exists()]


def review_of(data_dir, stem="difficulty_cleaning_review"):
    """The rows of a review file, after a check that its page has the same ones, and the summary line of the page."""
    rows = pd.read_csv(data_dir / "model" / f"{stem}.csv", keep_default_na=False)
    page = (data_dir / "model" / f"{stem}.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S).group(1))
    assert pd.DataFrame(data["rows"]).astype(str).equals(rows.astype(str))
    return rows, data["meta"]


def test_the_pairs_are_listed_with_links_to_both_runs(data_dir, big_shapes):
    df = mc.read_table(run_script(data_dir)).copy().set_index("osm_key")
    rows, meta = review_of(data_dir, "difficulty_same_ground_review")
    first, second = (df.loc[rows[f"osm_key_{i}"]].reset_index() for i in (1, 2))
    recorded = json.loads(manifest_of(data_dir))
    assert len(rows) == recorded["same_ground"]["pairs"] and f"{len(rows):,} pairs" in meta
    assert recorded["review_rows"] == {"difficulty_cleaning_review": len(review_of(data_dir)[0]),
                                       "difficulty_same_ground_review": len(rows)}
    with_line = rows["mapped_as_2"] == "line"
    assert set(rows.loc[with_line, "osm_key_1"]) == big_shapes[1] and (rows["mapped_as_1"] == "area").all()
    assert (rows["line_inside_m"] != "").equals(with_line) and (rows["area_shared_pct"] == "").equals(with_line)
    for i, runs_ in ((1, first), (2, second)):
        assert (rows[f"mapped_as_{i}"] == runs_["mapped_as"]).all() and (rows[f"name_{i}"] == runs_["name"].fillna("")).all()
        assert (rows["trail_id"] == runs_["trail_id"]).all() and (rows["group_id"] == runs_["group_id"]).all()
        rated = runs_["split"].notna()
        assert rated.sum() > 50 and (rows.loc[rated, "split"] == runs_.loc[rated, "split"]).all()
        assert [link.rpartition("/")[2] for link in rows[f"osm_link_{i}"]] == [key[1:] for key in rows[f"osm_key_{i}"]]
    assert (rows["map_link"] == first["map_link"]).all()


@needs_jsc
@pytest.mark.parametrize("stem, column, value", [
    ("difficulty_cleaning_review", "rule", "R03"), ("difficulty_cleaning_review", "action", "drop"),
    ("difficulty_same_ground_review", "mapped_as_2", "area")])
def test_the_review_pages_show_and_filter_their_rows(data_dir, tmp_path, stem, column, value):
    """The script of each page, in a stand-in for the document."""
    run_script(data_dir)
    rows, meta = review_of(data_dir, stem)
    page = (data_dir / "model" / f"{stem}.html").read_text(encoding="utf-8")
    data, code = re.findall(r"<script[^>]*>(.*?)</script>", page, re.S)
    all_rows, few, text = run_js(tmp_path, f"""
        const seen=()=>[$('count').textContent,$('body').innerHTML,$('controls').innerHTML,$('meta').textContent];
        const all=seen();$('{column}').value='{value}';$('{column}').oninput();const few=seen();
        $('{column}').value='';$('q').value='no such run';$('q').oninput();print(JSON.stringify([all,few,seen()]));""", f"""
        const made={{}};const document={{getElementById:id=>made[id]??={{value:'',textContent:'',innerHTML:'',
         insertAdjacentHTML(_,more){{this.innerHTML+=more}}}}}};
        document.getElementById('data').textContent={json.dumps(data)};{code}""")
    heads = re.findall("<th>(.*?)</th>", page)
    assert all_rows[0].startswith(f"{len(rows):,} rows") and all_rows[3] == meta
    first = re.findall("<td>(.*?)</td>", all_rows[1].split("</tr>")[0], re.S)
    assert len(first) == len(heads) and html.escape(rows.loc[0, "map_link"]) in all_rows[1]
    assert "undefined" not in all_rows[1] and f'<select id="{column}"' in all_rows[2] and f'<option value="{value}">' in all_rows[2]
    assert few[0].startswith(f"{(rows[column] == value).sum():,} rows") and 0 < (rows[column] == value).sum() < len(rows)
    assert text[:2] == ["0 rows", ""]


def test_rows_of_pairs():
    """An area beside a line, and beside an area without a rating; two unrated runs are on no side."""
    df = runs({"name": "Apex", "resort": None}, AREA | {"osm_key": "r1", "name": None}, AREA, AREA).assign(
        status=["model", "model", "score_only", "score_only"], split=["test_in", "test_in", None, None], trail_id="g0/apex")
    rows = cd.ground_rows(df, {("r1", "w0"): 61.26, ("r1", "w2"): 0.5549, ("w2", "w3"): 1.0})
    assert [(row["osm_key_1"], row["osm_key_2"], row["line_inside_m"], row["area_shared_pct"], row["split"]) for row in rows] == [
        ("r1", "w0", 61.3, "", "test_in"), ("r1", "w2", "", 55.5, "test_in"), ("w2", "w3", "", 100.0, "")]
    assert (rows[0]["name_1"], rows[0]["name_2"], rows[0]["resort"], rows[0]["group_id"]) == ("", "Apex", "X", "g0")
    assert rows[0]["osm_link_1"] == "https://www.openstreetmap.org/relation/1"
    assert rows[0]["osm_link_2"] == "https://www.openstreetmap.org/way/0"
    assert cd.ground_rows(df, {("w2", "w0"): 9.0})[0]["split"] == "test_in"             # that of the run that has one


def test_the_list_of_pairs_tells_no_rating(data_dir):
    """Neither before nor after the final test, which changes nothing in it."""
    path = run_script(data_dir)
    files = [data_dir / "model" / name for name in REVIEW_FILES if "same_ground" in name]
    before = [file.read_bytes() for file in files]
    rows, _ = review_of(data_dir, "difficulty_same_ground_review")
    assert not [c for c in rows if re.search("difficulty|rating|^y", c)]
    assert not rows.astype(str).isin([*mc.TARGET6_ORDER, *mc.SCORE_ONLY_LABELS, *mc.CLASS_NAMES]).any().any()
    freeze(data_dir, ("abc", "2027-01-03"), signature=tm.sign_data(path))
    run_script(data_dir)
    assert [file.read_bytes() for file in files] == before


def freeze(data_dir, *openings, md5="abc", signature=None):
    """Write a candidates.json with these openings of the test sets, each a (candidates_md5, completed_at) pair.

    signature is that of the modelled runs the candidates were made with (None: of those in difficulty_model_data.csv).
    """
    path = data_dir / "model" / "candidates.json"
    signature = signature or tm.sign_data(path.with_name("difficulty_model_data.csv"))
    path.write_text(json.dumps({"candidates_md5": md5, "data_signature": signature, "candidates": [], "openings": [
        {"candidates_md5": of, "opened_at": "2027-01-01", "completed_at": done} for of, done in openings]}))
    return path


OPENINGS = {"no candidates": None, "not opened": (), "crashed": (("abc", None),), "of others": (("old", "2027-01-02"),),
            "opened again": (("abc", "2027-01-02"), ("abc", None)), "finished": (("old", "2027-01-02"), ("abc", "2027-01-03"))}


@pytest.mark.parametrize("case", OPENINGS)
def test_ratings_of_test_runs_are_not_in_the_review_before_the_final_test(data_dir, big_frame, case):
    """Nor are those of the dropped runs beside them, which may be a test run mapped twice."""
    path = data_dir / "model" / "difficulty_dataset.csv"
    changed = big_frame.assign(lifecycle=big_frame["lifecycle"].mask(big_frame.index % 50 == 20, "disused"))
    changed["difficulty_raw"] = changed["difficulty_raw"].mask(changed.index % 50 == 21, "Expert ").mask(changed.index % 50 == 22, "purple")
    changed.to_csv(path, index=False)
    cleaned = run_script(data_dir)
    if OPENINGS[case] is not None:
        frozen = freeze(data_dir, *OPENINGS[case])
        assert cd.final_test_done(cleaned.parent, cleaned) == ev.was_scored(json.loads(frozen.read_text())) == (case == "finished")
    df = mc.read_table(run_script(data_dir)).set_index("osm_key")
    rows, meta = review_of(data_dir)
    assert ("held back" in meta) == (case != "finished")

    split, group, status = (rows["osm_key"].map(df[c]) for c in ("split", "group_id", "status"))
    test_groups = set(df.loc[df["split"].isin(["test", "test_in"]), "group_id"])
    held = split.isin(["test", "test_in"]) | (status == "dropped") & group.isin(test_groups)
    raw = rows["osm_key"].map(df["difficulty_raw"]).fillna("")
    tells = held & (raw != "")
    assert tells.sum() > 20 and set(rows.loc[tells, "rule"]) >= {"R01", "R04", "R05", "R16"} and (~held & (raw != "")).sum() > 20
    if case == "finished":
        assert (rows["difficulty_raw"] == raw).all() and (rows["rating_note"] == "").all()
        return
    assert (rows.loc[tells, "difficulty_raw"] == "").all() and rows.loc[tells, "rating_note"].str.contains("final test").all()
    assert (rows.loc[~held, "difficulty_raw"] == raw[~held]).all() and (rows.loc[~held, "rating_note"] == "").all()
    words = {*mc.TARGET6_ORDER, "purple", "expert "}
    for c in ("before", "after"):
        assert not rows.loc[tells, c].str.lower().str.split(";").map(lambda parts: not words.isdisjoint(parts)).any()
    assert (rows.loc[~held & (rows["rule"] == "R01"), "after"] != "").all()


def test_a_dropped_freeride_run_has_no_rating_to_hold_back():
    """Freeride is not on the scale, and rule R03 says it anyway. The ratings of its pieces are another matter."""
    df = runs({"difficulty_raw": "freeride", "lifecycle": "disused", "label_conflict_values": "advanced;freeride"},
              {"difficulty_raw": "Advanced ", "lifecycle": "disused"}, {}).assign(split=[None, None, "test"])
    review = cd.apply_rules(df.drop(columns="split"), lines_of(df))[1]
    df["status"] = ["dropped", "dropped", "model"]
    told = {(row["osm_key"], row["rule"]): (row["difficulty_raw"], row["before"], row["rating_note"])
            for row in cd.hide_ratings(review, df, shown=False)}
    assert told == {("w0", "R03"): ("freeride", "freeride", ""), ("w0", "R05"): ("freeride", "disused", ""),
                    ("w0", "R16"): ("", "", cd.HELD_BACK),
                    ("w1", "R01"): ("", "", cd.HELD_BACK), ("w1", "R05"): ("", "disused", cd.HELD_BACK)}


def test_ratings_of_runs_that_were_never_tested_stay_hidden(data_dir, big_frame):
    """After the final test the map is read again and has other groups, so other runs are held back. Nobody has tested them."""
    tested = mc.read_table(run_script(data_dir))
    freeze(data_dir, ("abc", "2027-01-03"))
    run_script(data_dir)
    assert (review_of(data_dir)[0]["rating_note"] == "").all()
    path = data_dir / "model" / "difficulty_dataset.csv"
    joined = {f"g{i}": f"g{i + 1}" for i in range(0, 40, 2)}
    big_frame.assign(group_id=big_frame["group_id"].replace(joined)).to_csv(path, index=False)
    df = mc.read_table(run_script(data_dir))
    held, was_held = (set(d.loc[d["split"].isin(["test", "test_in"]), "osm_key"]) for d in (df, tested))
    rows, meta = review_of(data_dir)
    new = rows[rows["osm_key"].isin(held - was_held) & rows["rule"].isin(["R01", "R16"])]
    assert len(new) > 5 and (new["difficulty_raw"] == "").all() and (new["before"] == "").all() and "held back" in meta
    assert (rows.loc[rows["osm_key"].isin(held), "difficulty_raw"] == "").all()


def test_the_final_test_shows_the_ratings_also_when_the_dataset_is_written_again(data_dir):
    """Run as a program, because evaluate_models.py, which it asks about the test, imports this script in turn."""
    path = run_script(data_dir)
    freeze(data_dir, ("abc", "2027-01-03"))
    written = path.stat().st_mtime_ns
    subprocess.run([sys.executable, PACKAGE_DIR / "clean_dataset.py", "--data-dir", data_dir, "--force"], check=True,
                   capture_output=True)
    assert path.stat().st_mtime_ns != written and (review_of(data_dir)[0]["rating_note"] == "").all()
    assert not list(path.parent.glob("tmp_*"))


@pytest.mark.parametrize("name", REVIEW_FILES)
def test_a_missing_review_file_is_written_again_and_nothing_else(data_dir, name):
    """After the final test a dataset or manifest with a new time would make train_models.py refuse and name --refreeze."""
    path = run_script(data_dir)
    freeze(data_dir, ("abc", "2027-01-03"))
    run_script(data_dir)
    read_by_training, missing = [path, path.with_name("difficulty_cleaning.json")], path.with_name(name)
    signed, content = [file_signature(file) for file in read_by_training], missing.read_bytes()
    missing.unlink()
    run_script(data_dir)
    assert [file_signature(file) for file in read_by_training] == signed and missing.read_bytes() == content


def test_the_final_test_brings_the_ratings_into_the_review_and_changes_nothing_else(data_dir):
    """Were the dataset or its manifest only written again, train_models.py would take its results for outdated. Once the
    test sets were opened it then refuses to run and names --refreeze, which leads to a second look at them."""
    path, review = run_script(data_dir), data_dir / "model" / "difficulty_cleaning_review.csv"
    read_by_training = [path, path.with_name("difficulty_cleaning.json")]
    freeze(data_dir)
    signed, hidden = [file_signature(file) for file in read_by_training], review.read_text()
    run_script(data_dir)
    assert review.read_text() == hidden and "final test" in hidden
    freeze(data_dir, ("abc", "2027-01-03"))
    run_script(data_dir)
    assert [file_signature(file) for file in read_by_training] == signed and "final test" not in review.read_text()
    before = review.stat().st_mtime_ns
    run_script(data_dir)
    assert review.stat().st_mtime_ns == before
    freeze(data_dir)                    # new candidates, which nobody has tested yet
    run_script(data_dir)
    assert review.read_text() == hidden and [file_signature(file) for file in read_by_training] == signed


def test_nothing_that_is_printed_or_recorded_names_the_rating_of_a_test_run(data_dir, capsys, caplog):
    """The manifest counts ratings per rule and part, and names no run."""
    df = mc.read_table(run_script(data_dir))
    told = manifest_of(data_dir) + capsys.readouterr().out + caplog.text
    assert not [key for key in df.loc[df["split"].isin(["test", "test_in"]), "osm_key"] if re.search(rf"\b{key}\b", told)]


def test_second_run_does_nothing_and_a_forced_one_repeats_it(data_dir):
    path = run_script(data_dir)
    before, written = path.read_bytes(), path.stat().st_mtime_ns
    run_script(data_dir)
    assert path.stat().st_mtime_ns == written
    run_script(data_dir, "--force")
    assert path.stat().st_mtime_ns != written and path.read_bytes() == before


@pytest.mark.parametrize("change", ["the dataset is gone", "a setting changed", "the dataset was built again"])
def test_what_makes_the_script_run_again(data_dir, monkeypatch, change):
    path = run_script(data_dir)
    written = path.stat().st_mtime_ns
    if change == "the dataset is gone":
        path.unlink()
    elif change == "a setting changed":
        monkeypatch.setattr(mc, "SHORT_M", 120)
        change_manifest(data_dir, rules_hash=bd.rules_hash())       # the dataset was built again with it, and is the same
    else:
        dataset = data_dir / "model" / "difficulty_dataset.csv"
        dataset.write_text(dataset.read_text())
    run_script(data_dir)
    assert path.stat().st_mtime_ns != written and all((data_dir / "model" / name).exists() for name in FILES)


def test_rules_cover_the_settings_and_the_code():
    assert cd.rules()["config_hash"] == mc.config_hash()
    assert {"clean_dataset.py", "model_config.py", "run_groups.py", "merge_features.py"} <= set(cd.rules()["code_md5"])


def test_report_writes_nothing(data_dir, capsys):
    run_script(data_dir, "--report")
    assert not [name for name in FILES if (data_dir / "model" / name).exists()] and "3,998" in capsys.readouterr().out


@pytest.mark.parametrize("options", [(), ("--report",)])
def test_the_counts_per_rule_are_printed_when_no_split_qualifies(data_dir, big_frame, capsys, options):
    """One group with over a third of the runs makes its fold too large with every seed."""
    group = big_frame["group_id"].mask(big_frame.index < 1500, "g0")
    big_frame.assign(group_id=group).to_csv(data_dir / "model" / "difficulty_dataset.csv", index=False)
    with pytest.raises(SystemExit, match="no split"):
        run_script(data_dir, *options)
    printed = capsys.readouterr().out
    assert "4,060 runs" in printed and all(rule in printed for rule in cd.RULES)
    assert '"model": 3998' in printed and "flag_counts" in printed
    assert not [name for name in FILES if (data_dir / "model" / name).exists()]


def test_failed_self_check_stops_before_writing(data_dir, monkeypatch):
    monkeypatch.setattr(cd, "self_checks", lambda df, n_runs, pairs: ["something is off"])
    with pytest.raises(SystemExit, match="nothing written"):
        run_script(data_dir)
    assert not [name for name in FILES if (data_dir / "model" / name).exists()]


def test_changed_merged_file_is_refused(data_dir):
    merged = data_dir / "out" / "ski_nature_merged.gpkg"
    merged.write_bytes(merged.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="ski_nature_merged.gpkg.*build_dataset.py"):
        run_script(data_dir)


@pytest.mark.parametrize("options", [(), ("--force",), ("--report",)])
@pytest.mark.parametrize("recorded", ["of older code", None])
def test_dataset_built_with_other_rules_is_refused(data_dir, recorded, options):
    change_manifest(data_dir, rules_hash=recorded)
    with pytest.raises(SystemExit, match="Run difficulty_model/build_dataset.py first"):
        run_script(data_dir, *options)
    assert not [name for name in FILES if (data_dir / "model" / name).exists()]


@pytest.mark.parametrize("name", ["difficulty_dataset.csv", "difficulty_dataset.json"])
def test_missing_dataset_names_the_script_to_run(data_dir, name):
    (data_dir / "model" / name).unlink()
    with pytest.raises(SystemExit, match="build_dataset.py"):
        run_script(data_dir)
