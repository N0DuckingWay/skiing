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


# ---------------------------------------------------------------- rule 3: OpenSkiData

def ski_areas(**names: str) -> pd.DataFrame:
    """Ski areas as read_openskidata returns them, all open: id=name."""
    return pd.DataFrame({"name": pd.Series(names, dtype=object), "closed": False})


ALTA = named(outline("Alta", 40))
BESIDE_ALTA, IN_ALTA = (-106, 40 - 300 * M), (-106, 40.002)


def beside_alta(area_in: str | None, area_beside: str | None) -> gpd.GeoDataFrame:
    """A run inside the outline of Alta and one 100 m south of it, each with its OpenSkiData area."""
    return runs_at(IN_ALTA, BESIDE_ALTA, resorts=["Alta", None]).assign(
        outline_key=["w900", None], area=pd.Series([area_in, area_beside], dtype=object))


def test_openskidata_names_a_run_that_nothing_else_names():
    runs = runs_at((-106, 40), (-106, 40.01)).assign(area=["a", None])
    found = rn.add_names(runs, NO_OUTLINES, NO_SITES, ski_areas(a="Boreal"))
    assert list(found["resort"]) == ["Boreal", None] and list(found["resort_source"]) == ["openskidata", None]
    assert list(found["openskidata_id"]) == ["a", None] and found["resort_osm_key"].isna().all()


def test_openskidata_replaces_the_name_of_the_resort_next_door():
    found = rn.add_names(beside_alta("a", "b"), ALTA, NO_SITES, ski_areas(a="Alta Ski Area", b="Donner Ski Ranch"))
    assert list(found["resort"]) == ["Alta", "Donner Ski Ranch"] and list(found["resort_source"]) == ["outline", "openskidata"]
    assert list(found["instead_of"]) == [None, "Alta"]
    assert found["resort_osm_key"].iloc[1] is None and pd.isna(found["resort_distance_m"].iloc[1])


@pytest.mark.parametrize("area_in, area_beside, other", [
    ("a", "a", "Alta Ski Area"),            # the same resort, by another spelling
    (None, "b", "Three Summits"),           # nobody knows which resort the outline is in OpenSkiData
    ("a", None, "Three Summits"),           # nor the run
    ("a", "b", "Ski de fond Alta"),         # a part of the same resort
    ("a", "b", "Tubing Hill"),              # no resort
    ("a", "b", None)])                      # an area without a name
def test_the_half_mile_name_stays_unless_openskidata_contradicts_it(area_in, area_beside, other):
    found = rn.add_names(beside_alta(area_in, area_beside), ALTA, NO_SITES, ski_areas(a="Alta Ski Area", b=other))
    assert (found["resort"].iloc[1], found["resort_source"].iloc[1], found["instead_of"].iloc[1]) == ("Alta", "near_outline", None)


def test_openskidata_never_changes_the_name_of_an_outline_or_a_site():
    runs = runs_at((-106, 40), (-105, 40), groups=[0, 1], resorts=["Snowbird", None]).assign(outline_key=["w1", None], area=["a", "a"])
    sites = named(site("Ski Apache", shapely.Point(-105, 40), "n5"), columns=SITE_COLUMNS)
    found = rn.add_names(runs, NO_OUTLINES, sites, ski_areas(a="Alta"))
    assert list(found["resort"]) == ["Snowbird", "Ski Apache"]


def test_names_of_other_things_in_openskidata_name_no_run():
    runs = runs_at((-106, 40), (-106, 40.01)).assign(area=["a", "b"])
    assert rn.add_names(runs, NO_OUTLINES, NO_SITES, ski_areas(a="Terrain Park", b=None))["resort"].isna().all()


def test_closed_comes_from_the_site_the_name_or_openskidata():
    runs = runs_at(*[(-106 + i, 40) for i in range(5)], groups=list(range(5))).assign(area=["a", "b", None, None, None])
    sites = named(site("Old Hill", shapely.Point(-104, 40), "n5", closed=True), site("New Hill", shapely.Point(-103, 40), "n6"),
                  columns=SITE_COLUMNS)
    areas = ski_areas(a="Brodie", b="Mont X (fermé)").assign(closed=[True, False])
    assert list(rn.add_names(runs, NO_OUTLINES, sites, areas)["resort_closed"]) == [1, 1, 1, 0, 0]


def write_openskidata(folder: Path, runs: list[dict], areas: list[dict]) -> None:
    """Write the two OpenSkiData files with the columns this step reads."""
    folder.mkdir(exist_ok=True)
    pd.DataFrame(runs, columns=["id", "ski_area_ids", "sources"]).to_csv(folder / "runs.csv", index=False)
    pd.DataFrame(areas, columns=["id", "name", "status", "has_downhill"]).to_csv(folder / "ski_areas.csv", index=False)


WAY = "https://www.openstreetmap.org/way/"


def test_read_openskidata_finds_the_area_of_every_osm_object(tmp_path):
    write_openskidata(tmp_path, [
        {"id": "1", "ski_area_ids": "a;b", "sources": f"{WAY}10 {WAY}11"},
        {"id": "2", "ski_area_ids": "b", "sources": "https://www.openstreetmap.org/relation/10"},
        {"id": "3", "ski_area_ids": "", "sources": f"{WAY}12"},
        {"id": "4", "ski_area_ids": "n", "sources": f"{WAY}13"},
        {"id": "5", "ski_area_ids": "a", "sources": "https://www.skimap.org/SkiAreas/view/5"}], [
        {"id": "a", "name": "Alta", "status": "operating", "has_downhill": "yes"},
        {"id": "b", "name": "", "status": "abandoned", "has_downhill": "yes"},
        {"id": "n", "name": "Trails", "status": "operating", "has_downhill": "no"}])
    area_of, areas = rn.read_openskidata(tmp_path)
    assert area_of == {"w10": ["a", "b"], "w11": ["a", "b"], "r10": ["b"]}       # nordic areas are left out
    assert areas["name"].to_dict() == {"a": "Alta", "b": None} and areas["closed"].to_dict() == {"a": False, "b": True}


def test_files_of_another_form_stop_the_step(tmp_path):
    (tmp_path / "runs.csv").write_text("name\nAlta\n")
    (tmp_path / "ski_areas.csv").write_text("name\nAlta\n")
    with pytest.raises(SystemExit, match="OpenSkiData"):
        rn.read_openskidata(tmp_path)


def test_a_merged_run_belongs_to_the_area_of_most_of_its_pieces():
    area_of = {"w1": ["b"], "w2": ["a"], "w3": ["a"], "w4": ["b"], "w5": ["a"]}
    areas = ski_areas(a="Alta", b="Brighton")
    assert rn.area_of_run(["w1", "w2", "w3", "w9"], area_of, areas) == "a"
    assert rn.area_of_run(["w4", "w5"], area_of, areas) == "a"      # a tie: the smaller id, so that a new run gives the same
    assert rn.area_of_run(["w9"], area_of, areas) is None


def test_of_two_areas_with_the_same_run_the_open_one_counts_and_then_one_with_a_name():
    area_of = {"w1": ["a", "b"]}
    assert rn.area_of_run(["w1"], area_of, ski_areas(a="Fortress", b="Fortress").assign(closed=[True, False])) == "b"
    assert rn.area_of_run(["w1"], area_of, ski_areas(a=None, b="Fortress")) == "b"


# ---------------------------------------------------------------- review file and a whole run

def test_review_lists_only_runs_that_gained_a_name_with_links():
    runs = runs_at((-106, 40), (-105, 40), (-104, 40), groups=[0, 1, 2], resorts=["Alta", None, None]).assign(name=None)
    sites = named(site("Old Hill", shapely.Point(-105, 40), "n5", closed=True), columns=SITE_COLUMNS)
    rows = rn.review_rows(runs, rn.add_names(runs, NO_OUTLINES, sites))
    assert [r["osm_key"] for r in rows] == ["w1"]
    assert rows[0]["osm_link"] == "https://www.openstreetmap.org/way/1"
    assert rows[0]["source_link"] == "https://www.openstreetmap.org/node/5"
    assert rows[0]["resort_before"] == "" and rows[0]["resort_after"] == "Old Hill" and "closed" in rows[0]["flags"]


def test_review_shows_the_name_that_openskidata_replaced():
    runs = beside_alta("a", "b").assign(name=None)
    found = rn.add_names(runs, ALTA, NO_SITES, ski_areas(a="Alta", b="Brodie").assign(closed=[False, True]))
    row, = rn.review_rows(runs, found)
    assert (row["rule"], row["instead_of"], row["resort_after"]) == ("openskidata", "Alta", "Brodie")
    assert row["source_link"] == "https://openskimap.org/?obj=b" and row["distance_m"] == ""
    assert row["flags"] == "closed;corrected"


def test_whole_step_writes_the_table_and_is_up_to_date_afterwards(tmp_path, monkeypatch, caplog):
    out = tmp_path / "out"
    out.mkdir()
    line = shapely.LineString([(-106, 39.6), (-106, 39.61)])
    dbf.write_map(out / "ski_nature_merged.gpkg", lines=[
        {"osm_id": "10", "geometry": line, "piste_type": "downhill", "name": "Line"},
        {"osm_id": "11", "geometry": line, "aerialway": "gondola", "name": "Lift"}], areas=[
        {"osm_way_id": "20", "geometry": dbf.square(-105.9, 39.6), "piste_type": "downhill"},
        {"osm_way_id": "30", "geometry": dbf.square(-106.001, 39.612), "landuse": "winter_sports", "name": "Alta"}])
    write_openskidata(tmp_path / "openskidata", [{"id": "1", "ski_area_ids": "b", "sources": f"{WAY}20"}],
                      [{"id": "b", "name": "Brodie", "status": "abandoned", "has_downhill": "yes"}])
    monkeypatch.setattr(sys, "argv", ["resort_names.py", "--data-dir", str(tmp_path)])
    rn.main()
    table = rn.pyogrio.read_dataframe(out / "run_resorts.gpkg", layer="run_resorts")
    assert table[["layer", "osm_key", "resort", "resort_source"]].fillna("").to_numpy().tolist() == [
        ["lines", "w10", "Alta", "near_outline"], ["multipolygons", "w20", "Brodie", "openskidata"]]
    assert table["resort_closed"].tolist() == [0, 1] and "instead_of" not in table
    assert "Alta" in (out / "run_resorts_review.csv").read_text() and "Alta" in (out / "run_resorts_review.html").read_text()
    before = (out / "run_resorts.gpkg").stat().st_mtime_ns
    rn.main()
    assert (out / "run_resorts.gpkg").stat().st_mtime_ns == before
    write_openskidata(tmp_path / "openskidata", [], [])
    rn.main()                                                   # other names there: made again
    assert (out / "run_resorts.gpkg").stat().st_mtime_ns != before


def test_the_files_are_downloaded_only_when_missing_or_asked_for(tmp_path, monkeypatch):
    calls = []

    def fake_curl(cmd, **_):
        calls.append(cmd[-1])
        Path(cmd[cmd.index("-o") + 1]).write_text("new")

    monkeypatch.setattr(rn, "run_command", fake_curl)
    rn.fetch_openskidata(tmp_path / "openskidata", refresh=False)
    assert calls == [rn.OPENSKIDATA_URL + "runs.csv", rn.OPENSKIDATA_URL + "ski_areas.csv"]
    assert (tmp_path / "openskidata" / "runs.csv").read_text() == "new"
    rn.fetch_openskidata(tmp_path / "openskidata", refresh=False)
    assert len(calls) == 2
    rn.fetch_openskidata(tmp_path / "openskidata", refresh=True)
    assert len(calls) == 4
