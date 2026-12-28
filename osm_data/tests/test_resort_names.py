"""Tests for resort_names.py on made-up runs, outlines and ski sites near 40 degrees north.

There a degree of latitude is about 111 km and a degree of longitude about 85 km.

Run with:  python -m pytest osm_data/tests
"""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import db_fixtures as dbf  # noqa: E402
import resort_names as rn  # noqa: E402

M = 1 / 111_000     # one metre in degrees of latitude, near enough for these tests


def runs_at(*places: tuple[float, float], groups: list[int] | None = None, resorts: list | None = None) -> gpd.GeoDataFrame:
    """Make runs of about 200 m, each going north from a place.

    Args:
        *places: Longitude and latitude of the south end of each run.
        groups: The group of each run (default: all in group 0).
        resorts: The resort each run has already (default: none).

    Returns:
        The runs as add_names takes them, with osm_key w0, w1, ...
    """
    n = len(places)
    return gpd.GeoDataFrame({
        "layer": "lines", "osm_key": [f"w{i}" for i in range(n)], "group": groups or [0] * n,
        "outline": pd.Series(resorts or [None] * n, dtype=object), "outline_key": pd.Series([None] * n, dtype=object)},
        geometry=[shapely.LineString([(x, y), (x, y + 200 * M)]) for x, y in places], crs=4326)


def named(*rows: tuple, columns: tuple = ("name", "osm_key", "geometry")) -> gpd.GeoDataFrame:
    """Make outlines (or, with more columns, sites) from tuples."""
    return gpd.GeoDataFrame(pd.DataFrame(list(rows), columns=list(columns)), geometry="geometry", crs=4326)


def outline(name: str | None, south: float, key: str = "w900") -> tuple:
    """An outline 2 km wide around longitude -106 whose southern edge is at a latitude."""
    return name, key, shapely.box(-106.01, south, -105.99, south + 0.01)


def site(name: str, geometry: shapely.Geometry, key: str, relation: bool = False, closed: bool = False) -> tuple:
    return name, key, geometry, relation, closed


SITE_COLUMNS = ("name", "osm_key", "geometry", "relation", "closed")
NO_OUTLINES = named()
NO_SITES = named(columns=SITE_COLUMNS)


# ---------------------------------------------------------------- what counts as a resort

@pytest.mark.parametrize("name", ["Terrain Park", "Tubing Hill", "Blackcomb Tube Park", "Ski Jump", "Big Bear Snow Play",
                                  "Casper Nordic Center", "Royal Gorge Cross Country Ski Resort", "Biathlon Range",
                                  "Nickel Plate Cross-Country Ski Trails", "Hyland Ski & Snowboard Area Ski Jump",
                                  "Sibley Park Sledding Hill", "Wachusett Mountain Ski Rental", "Waterville Valley Resort Nordic",
                                  "Ski de montagne", "Hors-piste"])
def test_names_of_other_things_are_no_resort(name):
    assert rn.not_a_resort(name)


@pytest.mark.parametrize("name", ["Nordic Valley Ski Resort", "Nordic Mountain", "Mission Ridge Winter Park", "Winter Park Resort",
                                  "Park City Mountain Resort", "Mt. Shasta Ski Park", "Camden Snow Bowl", "Ski Apache",
                                  "Ski de Montagne Mont Hereford"])
def test_names_of_resorts_are_kept(name):
    assert not rn.not_a_resort(name)


@pytest.mark.parametrize("tags, expected", [
    ({"sport": "skiing", "leisure": "sports_centre"}, True),
    ({"sport": "cycling;skiing;hiking", "leisure": "sports_centre"}, True),
    ({"sport": "ski", "landuse": "recreation_ground"}, True),
    ({"sport": "skiing"}, True),
    ({"landuse": "winter_sports"}, True),
    ({"sport": "skiing", "leisure": "pitch"}, False),               # one slope or jump
    ({"sport": "ski_jumping", "leisure": "sports_centre"}, False),
    ({"sport": "skiing", "shop": "sports"}, False),
    ({"sport": "skiing", "building": "yes"}, False),                # a clubhouse
    ({"sport": "skiing", "building": "yes", "leisure": "sports_centre"}, True),
    ({}, False)])
def test_tags_of_a_ski_site(tags, expected):
    assert rn.is_ski_site(tags) is expected


# ---------------------------------------------------------------- rule 1: an outline within half a mile

def test_run_within_half_a_mile_of_an_outline_gets_its_name():
    found = rn.add_names(runs_at((-106, 40 - 900 * M)), named(outline("Alta", 40)), NO_SITES).iloc[0]    # ends 700 m short
    assert (found["resort"], found["resort_source"], found["resort_osm_key"]) == ("Alta", "near_outline", "w900")
    assert found["resort_distance_m"] == pytest.approx(700, abs=5)


def test_run_beyond_half_a_mile_stays_without_a_name():
    found = rn.add_names(runs_at((-106, 40 - 1100 * M)), named(outline("Alta", 40)), NO_SITES).iloc[0]   # ends 900 m short
    assert found["resort"] is None and found["resort_source"] is None


def test_nearest_of_two_outlines_wins():
    both = named(outline("South", 39.99 - 600 * M, "w901"), outline("North", 40, "w902"))
    found = rn.add_names(runs_at((-106, 40 - 300 * M)), both, NO_SITES).iloc[0]
    assert found["resort"] == "North"


def test_outlines_without_a_name_or_of_a_terrain_park_are_passed_over():
    others = named(outline(None, 40 + 10 * M, "w901"), outline("Terrain Park", 40, "w902"), outline("Alta", 40 + 100 * M, "w903"))
    found = rn.add_names(runs_at((-106, 40 - 300 * M)), others, NO_SITES).iloc[0]
    assert found["resort"] == "Alta"


def test_a_name_that_is_there_already_never_changes():
    runs = runs_at((-106, 40 - 300 * M), resorts=["Snowbird"]).assign(outline_key="w1")
    found = rn.add_names(runs, named(outline("Alta", 40)), NO_SITES).iloc[0]
    assert (found["resort"], found["resort_source"], found["resort_osm_key"]) == ("Snowbird", "outline", "w1")


# ---------------------------------------------------------------- rule 2: a ski site for a whole group

def test_a_point_names_the_whole_group_also_runs_out_of_its_reach():
    runs = runs_at((-106, 40), (-106, 40.02))                       # the second is over 2 km from the point
    found = rn.add_names(runs, NO_OUTLINES, named(site("Ski Apache", shapely.Point(-106, 40), "n5"), columns=SITE_COLUMNS))
    assert list(found["resort"]) == ["Ski Apache"] * 2 and set(found["resort_source"]) == {"group_site"}
    assert list(found["resort_osm_key"]) == ["n5"] * 2
    assert found["resort_distance_m"].iloc[1] == pytest.approx(2221, abs=10)


def test_a_point_out_of_reach_of_every_run_names_nothing():
    far = named(site("Ski Apache", shapely.Point(-106, 40 - 1600 * M), "n5"), columns=SITE_COLUMNS)
    assert rn.add_names(runs_at((-106, 40)), NO_OUTLINES, far)["resort"].isna().all()


def test_a_group_with_a_resort_takes_no_name_from_a_site():
    runs = runs_at((-106, 40), (-106, 40.02), resorts=["Alta", None])
    found = rn.add_names(runs, NO_OUTLINES, named(site("Other", shapely.Point(-106, 40.02), "n5"), columns=SITE_COLUMNS))
    assert list(found["resort"]) == ["Alta", None]


def test_a_group_named_by_rule_1_takes_no_name_from_a_site():
    runs = runs_at((-106, 40 - 300 * M), (-106, 39.98))
    found = rn.add_names(runs, named(outline("Alta", 40)), named(site("Other", shapely.Point(-106, 39.98), "n5"), columns=SITE_COLUMNS))
    assert list(found["resort"]) == ["Alta", None]


def test_a_relation_goes_before_a_point():
    runs = runs_at((-106, 40), (-106, 40.005))
    members = shapely.GeometryCollection(list(runs.geometry))
    sites = named(site("The Point", shapely.Point(-106, 40), "n5"), site("The Relation", members, "r6", relation=True),
                  columns=SITE_COLUMNS)
    assert set(rn.add_names(runs, NO_OUTLINES, sites)["resort"]) == {"The Relation"}


def test_a_relation_that_only_crosses_a_run_is_not_its_resort():
    trails = shapely.GeometryCollection([shapely.LineString([(-106.01, 40 + 20 * M), (-105.99, 40 + 20 * M)])])
    found = rn.add_names(runs_at((-106, 40)), NO_OUTLINES, named(site("Ski Trails", trails, "r6", relation=True), columns=SITE_COLUMNS))
    assert found["resort"].isna().all()


def test_the_site_with_the_most_runs_wins_and_groups_are_told_apart():
    runs = runs_at((-106, 40), (-106, 40.015), (-106, 40.016), (-100, 40), groups=[0, 0, 0, 1])
    sites = named(site("One run", shapely.Point(-106, 40), "n5"), site("Two runs", shapely.Point(-106, 40.0155), "n6"),
                  columns=SITE_COLUMNS)
    assert list(rn.add_names(runs, NO_OUTLINES, sites)["resort"]) == ["Two runs"] * 3 + [None]


# ---------------------------------------------------------------- review file and a whole run

def test_review_lists_only_runs_that_gained_a_name_with_links():
    runs = runs_at((-106, 40), (-105, 40), (-104, 40), groups=[0, 1, 2], resorts=["Alta", None, None]).assign(name=None)
    sites = named(site("Old Hill", shapely.Point(-105, 40), "n5", closed=True), columns=SITE_COLUMNS)
    rows = rn.review_rows(runs, rn.add_names(runs, NO_OUTLINES, sites), sites)
    assert [r["osm_key"] for r in rows] == ["w1"]
    assert rows[0]["osm_link"] == "https://www.openstreetmap.org/way/1"
    assert rows[0]["source_link"] == "https://www.openstreetmap.org/node/5"
    assert rows[0]["resort_before"] == "" and rows[0]["resort_after"] == "Old Hill" and "closed" in rows[0]["flags"]


def test_whole_step_writes_the_table_and_is_up_to_date_afterwards(tmp_path, monkeypatch, caplog):
    out = tmp_path / "out"
    out.mkdir()
    line = shapely.LineString([(-106, 39.6), (-106, 39.61)])
    dbf.write_map(out / "ski_nature_merged.gpkg", lines=[
        {"osm_id": "10", "geometry": line, "piste_type": "downhill", "name": "Line"},
        {"osm_id": "11", "geometry": line, "aerialway": "gondola", "name": "Lift"}], areas=[
        {"osm_way_id": "20", "geometry": dbf.square(-105.9, 39.6), "piste_type": "downhill"},
        {"osm_way_id": "30", "geometry": dbf.square(-106.001, 39.612), "landuse": "winter_sports", "name": "Alta"}])
    monkeypatch.setattr(sys, "argv", ["resort_names.py", "--data-dir", str(tmp_path)])
    rn.main()
    table = rn.pyogrio.read_dataframe(out / "run_resorts.gpkg", layer="run_resorts")
    assert table[["layer", "osm_key", "resort", "resort_source"]].fillna("").to_numpy().tolist() == [
        ["lines", "w10", "Alta", "near_outline"], ["multipolygons", "w20", "", ""]]
    assert "Alta" in (out / "run_resorts_review.csv").read_text() and "Alta" in (out / "run_resorts_review.html").read_text()
    before = (out / "run_resorts.gpkg").stat().st_mtime_ns
    rn.main()
    assert (out / "run_resorts.gpkg").stat().st_mtime_ns == before
