"""Tests for clean_dataset.py: the cleaning rules, duplicate runs, the splits, the checks, and the whole script.

The script runs on the made-up dataset of conftest.py; no real data is used.

Run with:  python -m pytest difficulty_model/tests
"""

import json
import re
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
import model_config as mc  # noqa: E402
from conftest import make_model_frame  # noqa: E402
from elevation import file_signature  # noqa: E402
from merge_features import GEOD  # noqa: E402

UTAH = (-111.5, 40.6)
ADDED = {"status", "drop_rule", "y", "y6", "trail_id", "split", "cv_fold_r1", "cv_fold_r2", "cv_fold_r3",
         *mc.BLOCKS["G"], *cd.FLAGS} - {"dem_coarse", "is_road"}   # columns of the output that the input lacks


def frame_of_lines(**sizes):
    """make_model_frame with run lines alone: the cleaning has no rules for run areas yet and writes no area_on_line."""
    return make_model_frame(areas=False, **sizes).drop(columns="area_on_line")


@pytest.fixture(scope="module")
def model_frame():
    """The shared frame of conftest.py, with run lines alone."""
    return frame_of_lines()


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
    cd.write_review(tmp_path / "review.csv", tmp_path / "review.html", review, "")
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


# ---------------------------------------------------------------- splits


def split_frame(classes, n_groups=40):
    """Model rows in groups of 10; five rows of each group carry two names, the others none."""
    names = ["Main", "Main ", "Bowl", "bowl", "MAIN", None, None, None, " ", None]
    return pd.DataFrame({"osm_key": [f"w{i}" for i in range(10 * n_groups)], "status": "model", "y": classes,
                         "group_id": np.repeat([f"g{g}" for g in range(n_groups)], 10), "name": names * n_groups})


@pytest.fixture
def mixed():
    """400 rows whose class is drawn at random."""
    return split_frame(np.random.default_rng(0).integers(0, 4, 400).astype(float))


def test_trail_ids(mixed):
    trails = cd.trail_ids(mixed)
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
    assert set(json.loads(json.dumps(info))) == {"seeds", "fold_sizes", "class_shares", "largest_groups", "rows_by_split"}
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
    assert cd.self_checks(frame_of_lines(seed=seed), 660) == [] and set(mc.BLOCKS["X1"] + mc.BLOCKS["X2"]) <= set(df.columns)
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
    pd.testing.assert_frame_equal(
        df.drop(columns=["is_area", "mapped_as", "area_on_line", "elevation_flags", "closed_loop", *gaps]),
        lines.drop(columns=["is_area", "mapped_as", "area_on_line", "elevation_flags", "closed_loop", *gaps]))


def test_model_frame_is_what_the_rules_make_of_it(model_frame):
    """The made-up statuses, ratings and flags are the ones the rules give, so later tests see consistent data."""
    raw = model_frame.drop(columns=ADDED)
    out, _ = cd.apply_rules(raw, lines_of(raw))
    assert set(out.columns) == set(model_frame.columns) - set(mc.BLOCKS["G"]) - {"trail_id", "split", "cv_fold_r1", "cv_fold_r2",
                                                                                "cv_fold_r3"}
    pd.testing.assert_frame_equal(out, model_frame[out.columns], check_dtype=False)


# ---------------------------------------------------------------- checks


def test_self_checks_pass_on_the_made_up_dataset(model_frame):
    assert cd.self_checks(model_frame, 660) == []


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
    fails = cd.self_checks(change(model_frame), 660)
    assert fails and any(message in f for f in fails)


def test_self_checks_allow_the_known_gaps(model_frame):
    gaps = dict.fromkeys([*mc.BLOCKS["G"], "steepest_50m_deg", "sinuosity", "fall_line_ratio"], np.nan)
    assert cd.self_checks(model_frame.assign(**gaps), 660) == []
    unused = model_frame["length_m"].mask(model_frame["status"] == "score_only")
    assert cd.self_checks(model_frame.assign(length_m=unused), 660) == []               # only model rows are checked


# ---------------------------------------------------------------- the whole script

FILES = ["difficulty_cleaning.json", "difficulty_cleaning_review.csv", "difficulty_cleaning_review.html",
         "difficulty_model_data.csv"]


@pytest.fixture(scope="module")
def big_frame():
    """A dataset as build_dataset.py writes it, large enough for 50 runs of every class in each fold."""
    df = frame_of_lines(n=4000, groups=80).drop(columns=ADDED)
    df.loc[[10, 11], "difficulty_raw"] = ["Intermediate ", "purple"]
    df.loc[12, ["lifecycle", "name"]] = ["disused", "</script><b>Main & Co</b>"]     # a name must not break the review page
    return df


@pytest.fixture
def data_dir(tmp_path, big_frame):
    """A data folder with big_frame, its manifest, and a merged GeoPackage with a line for every run."""
    (tmp_path / "out").mkdir()
    (tmp_path / "model").mkdir()
    merged = tmp_path / "out" / "ski_nature_merged.gpkg"
    lines = lines_of(big_frame)
    tags = {"name": None, "piste_name": None, "piste_type": "downhill", "aerialway": None, "landuse": None}
    layers = {"lines": pd.DataFrame({"osm_id": big_frame["osm_key"].str[1:]}).assign(**tags),
              "multilinestrings": pd.DataFrame([{"osm_id": "1"} | tags]),
              "multipolygons": pd.DataFrame([{"osm_id": None, "osm_way_id": "1000"} | tags])}   # an area with the way id of a run
    shapes = {"lines": lines.to_numpy(), "multilinestrings": [shapely.MultiLineString([line(9)])],
              "multipolygons": [line(9).buffer(0.001)]}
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


def test_script_writes_the_cleaned_dataset(data_dir, big_frame, model_frame, capsys):
    df = mc.read_table(run_script(data_dir))
    assert len(df) == len(big_frame) and df["osm_key"].tolist() == big_frame["osm_key"].tolist()
    assert set(df.columns) == set(model_frame.columns) == set(big_frame.columns) | ADDED
    assert cd.self_checks(df, len(big_frame)) == []
    assert df["status"].value_counts().to_dict() == {"model": 3998, "score_only": 60, "dropped": 2}
    assert df.loc[[11, 12], "drop_rule"].tolist() == ["R04", "R05"] and df["drop_rule"].notna().sum() == 2
    dropped = df["status"] == "dropped"
    assert df.loc[dropped, mc.BLOCKS["G"]].isna().all().all() and df.loc[~dropped, "ctx_missing"].notna().all()
    assert df.loc[~dropped & (df["ctx_missing"] == 0)].groupby("group_id")["grp_n_runs"].first().equals(
        df[~dropped].groupby("group_id").size().astype(float).rename("grp_n_runs"))         # dropped runs are nobody's neighbour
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


def test_second_run_does_nothing_and_a_forced_one_repeats_it(data_dir):
    path = run_script(data_dir)
    before, written = path.read_bytes(), path.stat().st_mtime_ns
    run_script(data_dir)
    assert path.stat().st_mtime_ns == written
    run_script(data_dir, "--force")
    assert path.stat().st_mtime_ns != written and path.read_bytes() == before


@pytest.mark.parametrize("change", ["a review file is gone", "a setting changed", "the dataset was built again"])
def test_what_makes_the_script_run_again(data_dir, monkeypatch, change):
    path = run_script(data_dir)
    written = path.stat().st_mtime_ns
    if change == "a review file is gone":
        (data_dir / "model" / "difficulty_cleaning_review.html").unlink()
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
    monkeypatch.setattr(cd, "self_checks", lambda df, n_runs: ["something is off"])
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
