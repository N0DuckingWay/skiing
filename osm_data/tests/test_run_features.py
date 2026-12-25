"""Tests for run_features.py: inside/near classification, weighting and run areas.

Every geometry is drawn in metres (UTM zone 18N), so the expected shares are exact.

Run with:  python -m pytest osm_data/tests
"""

import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import elevation as el  # noqa: E402
import run_features as rf  # noqa: E402

CRS = 32618


def runs(*items) -> gpd.GeoDataFrame:
    """Build a batch of runs.

    Args:
        *items: (osm_key, geometry) pairs; polygons are run areas, lines run lines.

    Returns:
        A GeoDataFrame with osm_key, measure and geometry, as measure_batch expects.
    """
    keys, geoms = zip(*items)
    measure = ["area" if g.geom_type.endswith("Polygon") else "length" for g in geoms]
    return gpd.GeoDataFrame({"osm_key": keys, "measure": measure}, geometry=list(geoms), crs=CRS)


def features(*items) -> gpd.GeoDataFrame:
    """Build a feature table.

    Args:
        *items: (key, layer, geometry, flags) tuples, flags being the flag columns
            (such as "forest__area") that are 1 for this feature.

    Returns:
        A GeoDataFrame with the columns read_features gives.
    """
    rows = []
    for key, layer, _, flags in items:
        row = {"key": key, "layer": layer} | {c: 0 for c in rf.all_flag_columns()}
        row |= {f: 1 for f in flags}
        rows.append(row)
    return gpd.GeoDataFrame(pd.DataFrame(rows), geometry=[g for _, _, g, _ in items], crs=CRS)


def forest(key, geom):
    return (key, "multipolygons", geom, ["forest__area"])


def share(res, kind, ftype, run=0) -> float:
    """Share (0..1) of a run inside or near a type."""
    return getattr(res, kind)[ftype][run] / res.total[run]


def test_sample_line_weights_add_up_and_last_piece_is_shorter():
    x, y, w = rf.sample_line(LineString([(0, 0), (5, 0)]), step=2)
    assert w.tolist() == [2, 2, 1]
    assert x.tolist() == [1, 3, 4.5]
    assert np.allclose(y, 0)


def test_short_last_piece_counts_for_less():
    # 101 m line: the first 100 m are beside a forest, the last metre is 100 m away.
    run = LineString([(0, 0), (100, 0), (100, 100), (101, 100)])
    res = rf.measure_batch(runs(("w1", run)), features(forest("w9", box(-50, -60, 150, -10))))
    near_m = res.near["forest"][0]
    assert near_m == pytest.approx(100 + 20, abs=2)   # 100 m plus the first ~20 m going north
    assert res.total[0] == pytest.approx(201)


def test_run_beside_forest_edge_is_near_not_inside():
    res = rf.measure_batch(runs(("w1", LineString([(100, 0), (900, 0)]))),
                           features(forest("w9", box(0, 20, 1000, 500))))
    assert share(res, "inside", "forest") == 0
    assert share(res, "near", "forest") == pytest.approx(1)


def test_run_through_forest_is_inside():
    res = rf.measure_batch(runs(("w1", LineString([(100, 200), (900, 200)]))),
                           features(forest("w9", box(0, 0, 1000, 500))))
    assert share(res, "inside", "forest") == pytest.approx(1)
    assert share(res, "near", "forest") == 0
    assert res.covered[0] == pytest.approx(res.total[0])


def test_run_just_inside_an_edge_counts_as_near():
    # 3 m inside the forest edge: within the 5 m boundary noise.
    res = rf.measure_batch(runs(("w1", LineString([(100, 0), (900, 0)]))),
                           features(forest("w9", box(0, -3, 1000, 500))))
    assert share(res, "inside", "forest") == 0
    assert share(res, "near", "forest") == pytest.approx(1)


def test_touching_forests_leave_no_edge_strip_and_both_get_links():
    res = rf.measure_batch(runs(("w1", LineString([(100, 0), (900, 0)]))),
                           features(forest("w8", box(0, -500, 500, 500)), forest("w9", box(500, -500, 1000, 500))))
    assert share(res, "inside", "forest") == pytest.approx(1)
    links = {f: inside for _, t, f, inside, _ in res.links if t == "forest"}
    assert links == pytest.approx({"w8": 400, "w9": 400})


def test_stream_counts_as_near_only():
    stream = ("w5", "lines", LineString([(0, 20), (1000, 20)]), ["water__near"])
    far = ("w6", "lines", LineString([(0, 80), (1000, 80)]), ["water__near"])
    res = rf.measure_batch(runs(("w1", LineString([(100, 0), (900, 0)]))), features(stream, far))
    assert share(res, "near", "water") == pytest.approx(1)
    assert share(res, "inside", "water") == 0
    assert {f for _, t, f, _, _ in res.links if t == "water"} == {"w5"}


def test_run_across_a_pond_and_cliff_face_is_inside_them():
    # Water and cliff polygons count for inside and as mapped surface; a cliff line only for near.
    pond = ("w5", "multipolygons", box(100, -50, 300, 50), ["water__area"])
    face = ("w6", "multipolygons", box(500, -50, 700, 50), ["cliff__area"])
    edge = ("w7", "lines", LineString([(0, 20), (1000, 20)]), ["cliff__near"])
    res = rf.measure_batch(runs(("w1", LineString([(0, 0), (1000, 0)]))), features(pond, face, edge))
    # Inside = more than 5 m in: x 105..295 and 505..695.
    assert share(res, "inside", "water") == pytest.approx(0.19, abs=0.005)
    assert share(res, "inside", "cliff") == pytest.approx(0.19, abs=0.005)
    assert share(res, "near", "cliff") == pytest.approx(0.81, abs=0.005)   # the cliff line is 20 m away
    assert res.covered[0] == pytest.approx(400, abs=2)
    inside = {f: i for _, t, f, i, _ in res.links if i > 0}
    assert inside == {"w5": pytest.approx(190, abs=2), "w6": pytest.approx(190, abs=2)}


@pytest.mark.parametrize("value, expected", [
    ("wood", True), ("wood;scrub", True), ("scrub;wood", True), ("grassland;water;scrub;wood", True),
    ("scrub; wood", True), ("trees, wood", True),          # spaces ignored, commas separate too
    ("woodland", False), ("driftwood", False), ("wood_chips", False), ("Wood", False),
    ("", False), (None, False),
])
def test_tag_has_matches_whole_list_entries_only(value, expected):
    con = sqlite3.connect(":memory:")
    hit = con.execute(f'SELECT CASE WHEN {rf.tag_has("natural", "wood")} THEN 1 ELSE 0 END '
                      'FROM (SELECT ? AS "natural")', (value,)).fetchone()[0]
    assert bool(hit) is expected


def test_tag_in_treats_underscore_literally():
    con = sqlite3.connect(":memory:")
    cond = rf.tag_in("natural", ("bare_rock", "scree"))
    hits = [con.execute(f'SELECT CASE WHEN {cond} THEN 1 ELSE 0 END FROM (SELECT ? AS "natural")', (v,)).fetchone()[0]
            for v in ("bare_rock", "barexrock", "bare-rock", "scree;wood", "screes")]
    assert hits == [1, 0, 0, 1, 0]


def test_other_run_leaves_out_the_run_itself_and_its_own_pieces():
    a, b, c = LineString([(0, 0), (500, 0)]), LineString([(0, 200), (500, 200)]), LineString([(0, 220), (500, 220)])
    piece = LineString([(100, 2), (200, 2)])     # a short duplicate lying along run a
    feats = features(("w1", "lines", a, ["other_run__near"]), ("w2", "lines", b, ["other_run__near"]),
                     ("w3", "lines", c, ["other_run__near"]), ("w4", "lines", piece, ["other_run__near"]))
    res = rf.measure_batch(runs(("w1", a), ("w2", b)), feats)
    assert share(res, "near", "other_run", run=0) == 0      # only itself and its own piece nearby
    assert share(res, "near", "other_run", run=1) == pytest.approx(1)   # w3 runs 20 m beside it


def test_run_area_half_inside_forest():
    # 100 x 100 m run area; forest from x = 50 on. Inside: x > 55 (45%); near: x 20..55 (35%).
    res = rf.measure_batch(runs(("w1", box(0, 0, 100, 100))), features(forest("w9", box(50, -300, 400, 400))))
    assert res.total[0] == pytest.approx(10_000)
    assert share(res, "inside", "forest") == pytest.approx(0.45)
    assert share(res, "near", "forest") == pytest.approx(0.35, abs=0.001)
    assert res.covered[0] == pytest.approx(5_000)
    (_, ftype, key, inside, near), = [link for link in res.links if link[1] == "forest"]
    assert (key, inside, near) == ("w9", pytest.approx(4_500), pytest.approx(3_500, abs=10))


def test_run_area_ignores_its_own_polygon():
    # A run area that is also tagged landuse=grass is not inside grassland because of itself.
    area = box(0, 0, 100, 100)
    res = rf.measure_batch(runs(("w1", area)), features(("w1", "multipolygons", area, ["grassland__area"])))
    assert share(res, "inside", "grassland") == 0
    assert share(res, "near", "grassland") == 0


def test_self_intersecting_run_area_is_repaired_before_measuring():
    # A bowtie: two 100 x 100 m triangles whose raw area cancels out. Inside a forest,
    # it must still be 100% inside, never over 100%.
    bowtie = shapely.Polygon([(0, 0), (200, 200), (200, 0), (0, 200)])
    res = rf.measure_batch(runs(("w1", bowtie)), features(forest("w9", box(-500, -500, 700, 700))))
    assert res.total[0] == pytest.approx(20_000)
    assert share(res, "inside", "forest") == pytest.approx(1)


def test_tree_points_count_for_forest_near_only():
    trees = [("n%d" % x, "points", Point(x, 10), ["forest__near"]) for x in range(0, 1001, 50)]
    res = rf.measure_batch(runs(("w1", LineString([(100, 0), (900, 0)]))), features(*trees))
    assert share(res, "near", "forest") == pytest.approx(1)
    assert share(res, "inside", "forest") == 0


def run_row(geom, **changes) -> gpd.GeoDataFrame:
    """One run line without any elevation figure, as read_runs gives it.

    Args:
        geom: Its line (EPSG:4326).
        **changes: Columns with another value than here.

    Returns:
        The table of runs, with one row.
    """
    row = {"layer": "lines", "osm_key": "w1", "kind": "run", "measure": "length", "name": "A", "resort": None, "gladed": None,
           "length_2d_m": 800.0, "area_m2": np.nan} | dict.fromkeys(rf.ELEVATION_COLUMNS) | changes
    return gpd.GeoDataFrame([row], geometry=[geom], crs=4326)


def amounts_of(res) -> pd.DataFrame:
    """The amounts of one batch, as measure_all gives them.

    Args:
        res: What measure_batch returned.

    Returns:
        One row per run: total and covered (metres or square metres), n_samples, and per type of
        feature the amounts inside and near it.
    """
    return pd.DataFrame({"total": res.total, "n_samples": res.n_samples, "covered": res.covered}
                        | {f"{t.name}_inside": res.inside[t.name] for t in rf.TYPES}
                        | {f"{t.name}_near": res.near[t.name] for t in rf.TYPES})


def test_build_table_shares_and_checks():
    run_rows = run_row(LineString([(0, 0), (1, 0)]), slope_over_30_pct=12.5, along_over_30_pct=7.5)
    res = rf.measure_batch(runs(("w1", LineString([(100, 200), (900, 200)]))),
                           features(forest("w9", box(0, 0, 1000, 500))))
    amounts = amounts_of(res)
    table = rf.build_table(run_rows, amounts)
    assert table.loc[0, "forest_inside_pct"] == 100
    assert table.loc[0, "unmapped_pct"] == 0
    assert "water_inside_pct" in table and "cliff_inside_pct" in table
    assert "lift_inside_pct" not in table           # near-only types have no inside column
    assert table.loc[0, "slope_over_30_pct"] == 12.5
    assert table.loc[0, "along_over_30_pct"] == 7.5
    assert list(table)[-17:] == [*el.BAND_COLUMNS, "elevation_flags"]
    fails = rf.self_checks(table, amounts, 1)
    assert fails == ["no run has an elevation row (is ski_elevation.gpkg from this merged GeoPackage?)"]


def test_band_columns_are_copied():
    assert {"mapped_as", "path_length_m"} <= set(rf.ELEVATION_COLUMNS)
    assert rf.ELEVATION_COLUMNS[-17:] == [*el.BAND_COLUMNS, "flags"]


def test_table_says_line_or_area_right_after_the_kind():
    line, shape = LineString([(0, 0), (800, 0)]), box(0, 0, 100, 100)
    for row, geom, mapped_as in ((run_row(line, mapped_as="line"), line, "line"),
                                 (run_row(shape, mapped_as="area", kind="run_area", measure="area", area_m2=10_000.0), shape, "area")):
        table = rf.build_table(row, amounts_of(rf.measure_batch(runs(("w1", geom)), rf.empty_features(CRS))))
        assert list(table)[:5] == ["layer", "osm_key", "kind", "mapped_as", "measure"] and list(table).count("mapped_as") == 1
        assert table.loc[0, "mapped_as"] == mapped_as


def test_run_area_keeps_its_steepness():
    shape = box(0, 0, 100, 100)
    figures = {"path_length_m": 95.5, "descent_m": 31.0} | {c: float(k) for k, c in enumerate(el.BAND_COLUMNS)}
    row = run_row(shape, layer="multipolygons", kind="run_area", measure="area", mapped_as="area", length_2d_m=np.nan,
                  area_m2=10_000.0, flags="path_wide", **figures)
    table = rf.build_table(row, amounts_of(rf.measure_batch(runs(("w1", shape)), rf.empty_features(CRS))))
    assert table.loc[0, list(figures)].to_dict() == figures and table.loc[0, "elevation_flags"] == "path_wide"
    assert np.isnan(table.loc[0, "length_m"])           # its path is not its length
    assert list(table)[-18:] == ["path_length_m", *el.BAND_COLUMNS, "elevation_flags"]


def test_old_elevation_file_gets_a_clear_message():
    old = pd.DataFrame({"layer": ["lines"], "osm_key": ["w1"]})
    with pytest.raises(SystemExit, match="Run osm_data/elevation.py first"):
        rf.check_elevation_columns(old)
    # read_runs checks before it reads anything: the merged GeoPackage named here doesn't exist.
    with pytest.raises(SystemExit, match="Run osm_data/elevation.py first"):
        rf.read_runs(Path("no_such.gpkg"), old)


def test_only_the_missing_elevation_columns_are_named():
    complete = pd.DataFrame(columns=["layer", "osm_key", *rf.ELEVATION_COLUMNS])
    rf.check_elevation_columns(complete)            # a current file passes
    with pytest.raises(SystemExit) as stop:
        rf.check_elevation_columns(complete.drop(columns=["slope_over_30_pct", "along_10_20_pct"]))
    assert str(stop.value) == ("ski_elevation.gpkg has no slope_over_30_pct, along_10_20_pct. "
                               "Run osm_data/elevation.py first.")


def test_feature_sql_reads_each_layer_once_with_flags():
    sql = rf.feature_sql("lines", (-1, -1, 1, 1))
    assert "rtree_lines_geom" in sql and '"water__near"' in sql and '"other_run__near"' in sql
    assert "forest__area" not in sql           # forest has no area source in the lines layer
