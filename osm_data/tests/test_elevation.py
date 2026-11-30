"""Tests for elevation.py: sampling, source priority, profile measures, flags and areas.

All heights come from tilted-plane GeoTIFFs (dem_fixtures), so every answer is exact.

Run with:  python -m pytest osm_data/tests
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("rasterio")

import download_dem as dd  # noqa: E402
import elevation as el  # noqa: E402
from dem_fixtures import X0, Y0, index_rows, plane, to_lonlat, write_plane  # noqa: E402


def make_dem(tmp_path, files) -> el.Dem:
    """Index local plane rasters and open them as a Dem.

    Args:
        tmp_path: pytest's temporary folder (the dem/ folder).
        files: (path, source, priority, datum) per raster.

    Returns:
        The Dem.
    """
    index = tmp_path / "dem_index.gpkg"
    dd.write_index(index, index_rows(tmp_path, files))
    import pyogrio
    return el.Dem(tmp_path, pyogrio.read_dataframe(index, layer="tiles"))


# ---------------------------------------------------------------- sampling

def test_bilinear_samples_match_the_plane(tmp_path):
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif"), "usgs-1m", 2, "NAVD88")])
    rng = np.random.default_rng(1)
    x = X0 + rng.uniform(5, 595, 200)
    y = Y0 + rng.uniform(5, 595, 200)
    lon, lat = to_lonlat(x, y)
    z, cell = dem.sample(np.asarray(lon), np.asarray(lat))
    assert np.allclose(z, plane(x, y), atol=1e-3)
    assert (cell == 0).all()


def test_better_source_wins_and_gaps_fall_back(tmp_path):
    fine = write_plane(tmp_path / "fine.tif", res=1, nan_box=(0, 0, 300, 600))      # west half missing
    coarse = write_plane(tmp_path / "coarse.tif", res=10, size=60, c=0.0)          # same plane, 2500 m lower
    dem = make_dem(tmp_path, [(coarse, "usgs-13", 6, "NAVD88"), (fine, "usgs-1m", 2, "NAVD88")])
    lon, lat = to_lonlat(np.array([X0 + 450, X0 + 150]), np.array([Y0 + 300, Y0 + 300]))
    z, cell = dem.sample(np.asarray(lon), np.asarray(lat))
    assert z[0] == pytest.approx(plane(X0 + 450, Y0 + 300), abs=1e-3)               # from the 1 m tile
    assert z[1] == pytest.approx(plane(X0 + 150, Y0 + 300, c=0.0), abs=1e-2)        # 10 m fallback
    assert dem.source[cell[0]] == "usgs-1m" and dem.source[cell[1]] == "usgs-13"


def test_points_outside_every_cell_have_no_height(tmp_path):
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif"), "usgs-1m", 2, "NAVD88")])
    lon, lat = to_lonlat(np.array([X0 - 500.0]), np.array([Y0 + 300.0]))
    z, cell = dem.sample(np.asarray(lon), np.asarray(lat))
    assert np.isnan(z[0]) and cell[0] == -1


# ---------------------------------------------------------------- measures

def test_measure_line_on_a_straight_descent():
    d = np.arange(0, 101, 1.0)
    z = 100 - 0.5 * d
    m = el.measure_line([(d, z)], ground_length=100.0)
    assert m["ele_start"] == 100 and m["ele_end"] == 50
    assert m["drop_m"] == 50 and m["descent_m"] == pytest.approx(50) and m["ascent_m"] == 0
    assert m["avg_grade_pct"] == pytest.approx(50) and m["max_grade_pct"] == pytest.approx(50)
    assert m["length_3d_m"] == pytest.approx(np.hypot(100, 50))


def test_hysteresis_ignores_small_wiggles():
    flat = 1000 + 0.4 * np.sin(np.arange(200))
    assert el.hysteresis_climb(flat, 1.0) == (0.0, 0.0)
    up_down = np.array([0, 10, 0, 10.0])
    assert el.hysteresis_climb(up_down, 1.0) == (20.0, 10.0)


def test_window_grades_find_the_steep_pitch():
    d = np.arange(0, 201, 1.0)
    z = np.where(d < 100, -0.2 * d, -20 - 0.8 * (d - 100))      # 20% then 80%
    g = el.window_grades(d, z, 20.0)
    assert abs(g).max() == pytest.approx(0.8)
    assert el.window_grades(np.array([0.0, 10.0]), np.array([5.0, 4.0]), 20.0) == pytest.approx([-0.1])


def test_nodata_samples_are_left_out():
    d = np.arange(0, 11, 1.0)
    z = 100 - d
    z[:3] = np.nan
    m = el.measure_line([(d, z)], ground_length=10.0)
    assert m["ele_start"] == 97
    none = el.measure_line([(d, np.full_like(d, np.nan))], ground_length=10.0)
    assert none["ele_min"] is None and none["length_2d_m"] == 10.0


@pytest.mark.parametrize("kind, start, end, flag", [
    ("run", 2000, 2010, "uphill"),
    ("run", 2010, 2000, None),
    ("lift", 2010, 2000, "lift_reversed"),
    ("lift", 2000, 2400, None),
])
def test_direction_flags(kind, start, end, flag):
    flags = el.line_flags(kind, {"ele_start": start, "ele_end": end, "max_grade_pct": 30}, 10, 10,
                          {"usgs-1m"}, {"NAVD88"}, 1.0)
    assert flags == ([flag] if flag else [])


def test_lifts_are_never_steep():
    m = {"ele_start": 1900, "ele_end": 3100, "max_grade_pct": 280}
    assert el.line_flags("lift", m, 10, 10, {"usgs-s1m"}, {"NAVD88"}, 1.0) == []


def test_other_flags():
    m = {"ele_start": 1, "ele_end": 0, "max_grade_pct": 120}
    flags = el.line_flags("run", m, 8, 10, {"usgs-1m", "usgs-13"}, {"NAVD88", "CGVD2013"}, 10.0)
    assert flags == ["steep", "coarse", "mixed_sources", "mixed_datum", "partial_data"]
    assert el.line_flags("run", {}, 0, 10, set(), set(), None) == ["no_data"]


@pytest.mark.parametrize("text, metres", [
    ("1234", 1234), ("1234 m", 1234), ("1,234", 1234), ("1234,5", 1234.5),
    ("4050 ft", 4050 * 0.3048), ("4050'", 4050 * 0.3048), ("about", None), (None, None),
])
def test_parse_ele(text, metres):
    assert el.parse_ele(text) == (pytest.approx(metres) if metres is not None else None)


# ---------------------------------------------------------------- whole ways

def test_measure_lines_end_to_end(tmp_path):
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif"), "usgs-1m", 2, "NAVD88")])
    # Drawn east to west across the plane: z rises 0.3 m per metre east, so it descends.
    xs, ys = np.array([X0 + 500, X0 + 100]), np.array([Y0 + 300, Y0 + 300])
    lon, lat = to_lonlat(xs, ys)
    run = shapely.LineString(np.column_stack([lon, lat]))
    lift = shapely.LineString(np.column_stack([lon[::-1], lat[::-1]]))
    ways = gpd.GeoDataFrame({"kind": ["run", "lift"]}, geometry=[run, lift], crs=4326)
    rows, profiles = el.measure_lines(ways, dem)
    r, lft = rows
    assert r["ele_start"] == pytest.approx(plane(X0 + 500, Y0 + 300), abs=0.05)
    assert r["drop_m"] == pytest.approx(120, abs=0.5)
    assert r["max_grade_pct"] == pytest.approx(30, abs=0.5)
    assert r["dem_source"] == "usgs-1m" and r["share_1m"] == 1 and r["flags"] is None
    assert lft["flags"] is None and lft["drop_m"] == pytest.approx(-120, abs=0.5)
    pts = shapely.get_coordinates(profiles[0], include_z=True)
    assert len(pts) >= 400 and shapely.has_z(profiles[0])
    ways.loc[0, "geometry"] = lift          # a run drawn uphill
    rows, _ = el.measure_lines(ways, dem)
    assert rows[0]["flags"] == "uphill"


def test_measure_areas_mean_is_the_plane_at_the_centroid(tmp_path):
    pytest.importorskip("exactextract")
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif"), "usgs-1m", 2, "NAVD88")])
    xs, ys = [X0 + 100, X0 + 300, X0 + 300, X0 + 100], [Y0 + 100, Y0 + 100, Y0 + 400, Y0 + 400]
    lon, lat = to_lonlat(np.array(xs), np.array(ys))
    poly = shapely.Polygon(np.column_stack([lon, lat]))
    ways = gpd.GeoDataFrame({"kind": ["run_area"]}, geometry=[poly], crs=4326)
    (row,) = el.measure_areas(ways, dem)
    assert row["ele_mean"] == pytest.approx(plane(X0 + 200, Y0 + 250), abs=0.5)
    assert row["ele_min"] == pytest.approx(plane(X0 + 100, Y0 + 400), abs=1)
    assert row["ele_max"] == pytest.approx(plane(X0 + 300, Y0 + 100), abs=1)
    assert row["covered_share"] > 0.99 and row["flags"] is None


def test_self_checks():
    import pandas as pd
    t = pd.DataFrame({"layer": ["lines", "lines"], "osm_key": ["w1", "w1"], "ele_min": [None, 7000.0],
                      "ele_max": [None, 7000.0], "flags": [None, None]})
    fails = el.self_checks(t, 3)
    assert len(fails) == 4
