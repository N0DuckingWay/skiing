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

import dem_fixtures  # noqa: E402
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
    rows, profiles, _ = el.measure_lines(ways, dem)
    r, lft = rows
    assert r["ele_start"] == pytest.approx(plane(X0 + 500, Y0 + 300), abs=0.05)
    assert r["drop_m"] == pytest.approx(120, abs=0.5)
    assert r["max_grade_pct"] == pytest.approx(30, abs=0.5)
    assert r["dem_source"] == "usgs-1m" and r["share_1m"] == 1 and r["flags"] is None
    assert lft["flags"] is None and lft["drop_m"] == pytest.approx(-120, abs=0.5)
    pts = shapely.get_coordinates(profiles[0], include_z=True)
    assert len(pts) >= 400 and shapely.has_z(profiles[0])
    ways.loc[0, "geometry"] = lift          # a run drawn uphill
    rows, _, _ = el.measure_lines(ways, dem)
    assert rows[0]["flags"] == "uphill"


# ---------------------------------------------------------------- terrain slope and aspect

# The test plane z = c + 0.3 x - 0.2 y rises to the east and falls to the north, so the
# ground faces down the vector (-0.3, +0.2): west-northwest.
PLANE_SLOPE = np.degrees(np.arctan(np.hypot(0.3, -0.2)))
PLANE_ASPECT_GRID = np.degrees(np.arctan2(-0.3, 0.2)) % 360


def true_bearing(x, y, dx, dy, crs=dem_fixtures.UTM):
    """True-north bearing of a short step (dx, dy) in a projected CRS, by geodesic azimuth."""
    import pyproj
    lon, lat = to_lonlat(np.array([x, x + dx]), np.array([y, y + dy]), crs)
    az, _, _ = pyproj.Geod(ellps="WGS84").inv(lon[0], lat[0], lon[1], lat[1])
    return az % 360


def collect(ways, dem):
    """Run measure_lines and return (rows, samples as one dict of arrays, check)."""
    got = []
    rows, _, check = el.measure_lines(ways, dem, sink=got.append)
    samples = {c: np.concatenate([g[c] for g in got]) for c in got[0]}
    return rows, samples, check


def line(xs, ys, crs=dem_fixtures.UTM):
    lon, lat = to_lonlat(np.asarray(xs, float), np.asarray(ys, float), crs)
    return shapely.LineString(np.column_stack([lon, lat]))


def test_terrain_angles_on_a_known_gradient():
    # Ground rising 0.3 east, falling 0.2 north; grid north is true north.
    gx, gy, north = np.array([0.3]), np.array([-0.2]), np.array([0.0])
    a = el.terrain_angles(gx, gy, north, heading_grid=np.array([PLANE_ASPECT_GRID]))
    assert a["slope_deg"][0] == pytest.approx(PLANE_SLOPE)
    assert a["aspect_deg"][0] == pytest.approx(PLANE_ASPECT_GRID)
    assert a["along_deg"][0] == pytest.approx(PLANE_SLOPE)       # straight down the fall line
    assert a["cross_deg"][0] == pytest.approx(0, abs=1e-9)
    # Heading north on ground that drops to the east: falls away to the right.
    a = el.terrain_angles(np.array([-0.1]), np.array([0.0]), np.array([0.0]), np.array([0.0]))
    assert a["along_deg"][0] == pytest.approx(0, abs=1e-9)
    assert a["cross_deg"][0] == pytest.approx(np.degrees(np.arctan(0.1)))
    # Convergence: grid north 2 degrees east of true north turns every bearing by +2.
    a = el.terrain_angles(gx, gy, np.array([-2.0]), np.array([10.0]))
    assert a["aspect_deg"][0] == pytest.approx(PLANE_ASPECT_GRID + 2)
    assert a["heading_deg"][0] == pytest.approx(12.0)


def test_flat_ground_has_no_aspect():
    a = el.terrain_angles(np.array([0.01]), np.array([0.0]), np.array([0.0]), np.array([0.0]))
    assert a["slope_deg"][0] < el.FLAT_DEG and np.isnan(a["aspect_deg"][0])


def test_samples_on_the_plane(tmp_path):
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif"), "usgs-1m", 2, "NAVD88")])
    # Run drawn east to west: downhill. Lift drawn west to east: uphill, so its downhill
    # heading is reversed. A traverse drawn north: across the slope.
    ways = gpd.GeoDataFrame({"kind": ["run", "lift", "run", "piste"]}, geometry=[
        line([X0 + 500, X0 + 100], [Y0 + 300, Y0 + 300]),
        line([X0 + 100, X0 + 500], [Y0 + 200, Y0 + 200]),
        line([X0 + 300, X0 + 300], [Y0 + 100, Y0 + 500]),
        line([X0 + 100, X0 + 500], [Y0 + 400, Y0 + 400]),
    ], crs=4326)
    rows, s, check = collect(ways, dem)
    assert set(s["way"]) == {0, 1, 2}                     # pistes get no samples
    inner = (s["dist_m"] > 10) & (s["dist_m"] < 390)
    true_aspect = true_bearing(X0 + 300, Y0 + 300, -0.3, 0.2)
    assert np.allclose(s["slope_deg"][inner], PLANE_SLOPE, atol=0.01)
    assert np.allclose(s["aspect_deg"][inner], true_aspect, atol=0.05)
    run, lift, trav = (inner & (s["way"] == i) for i in range(3))
    west = true_bearing(X0 + 300, Y0 + 300, -1, 0)
    assert np.allclose(s["heading_deg"][run], west, atol=0.05)
    assert np.allclose(s["heading_deg"][lift], west, atol=0.05)          # reversed: downhill is west
    assert rows[0]["heading_reversed"] == 0 and rows[1]["heading_reversed"] == 1
    assert np.allclose(s["along_deg"][run], np.degrees(np.arctan(0.3)), atol=0.01)
    assert np.allclose(s["along_deg"][lift], np.degrees(np.arctan(0.3)), atol=0.01)
    # The traverse descends 0.2 per metre northwards, and the ground falls to its left
    # (west) when facing north, so cross is negative.
    assert np.allclose(s["along_deg"][trav], np.degrees(np.arctan(0.2)), atol=0.01)
    assert np.allclose(s["cross_deg"][trav], -np.degrees(np.arctan(0.3)), atol=0.01)
    assert rows[0]["aspect_main"] == "NW" and rows[0]["aspect_spread"] < 1e-4
    assert rows[0]["slope_max_deg"] == pytest.approx(PLANE_SLOPE, abs=0.01)
    assert check["n"] > 0 and check["median_gap_deg"] < 0.05


def test_slope_uses_at_least_one_pixel_on_coarse_data(tmp_path):
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "c.tif", res=30, size=40), "mrdem-30", 9, "CGVD2013")])
    _, s, _ = collect(gpd.GeoDataFrame({"kind": ["run"]}, geometry=[
        line([X0 + 900, X0 + 300], [Y0, Y0])], crs=4326), dem)
    assert np.allclose(s["slope_deg"], PLANE_SLOPE, atol=0.01)


def test_missing_neighbour_heights_leave_slope_empty(tmp_path):
    # Data only east of X0 + 300: a run along that edge has no western neighbours.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", nan_box=(0, 0, 300, 600)), "usgs-1m", 2, "NAVD88")])
    _, s, _ = collect(gpd.GeoDataFrame({"kind": ["run"]}, geometry=[
        line([X0 + 301, X0 + 301], [Y0 + 500, Y0 + 100])], crs=4326), dem)
    assert np.isfinite(s["z"]).all() and np.isnan(s["slope_deg"]).all()


def test_aspect_is_from_true_north_far_from_the_central_meridian(tmp_path):
    # 230 km east of zone 12's central meridian, where grid north is ~2 degrees off.
    far = X0 + 230_000
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "f.tif", x0=far, c=2500 - 0.3 * 230_000), "usgs-1m", 2, "NAVD88")])
    _, s, _ = collect(gpd.GeoDataFrame({"kind": ["run"]}, geometry=[
        line([far + 500, far + 100], [Y0 + 300, Y0 + 300])], crs=4326), dem)
    grid = PLANE_ASPECT_GRID
    true = true_bearing(far + 300, Y0 + 300, -0.3, 0.2)
    assert abs(((true - grid + 180) % 360) - 180) > 1.0      # the correction matters here
    mid = (s["dist_m"] > 10) & (s["dist_m"] < 390)
    assert np.allclose(s["aspect_deg"][mid], true, atol=0.05)


def test_sample_weights_are_half_steps():
    assert el.sample_weights(np.array([0.0, 1.0, 2.0, 4.0])).tolist() == [0.5, 1.0, 1.5, 1.0]
    assert el.sample_weights(np.array([0.0])).tolist() == [0.0]


def test_slope_bands_edges_and_weights():
    slope = np.array([5, 10, 19.99, 20, 29.99, 30, 40, 50, 89, np.nan])   # 9 finite; 6 are >= 20
    b = el.slope_bands(slope, np.ones(10))
    assert b["slope_10_20_pct"] == pytest.approx(200 / 9)
    assert b["slope_20_30_pct"] == pytest.approx(200 / 9)
    assert b["slope_30_40_pct"] == pytest.approx(100 / 9)
    assert b["slope_40_50_pct"] == pytest.approx(100 / 9)
    assert b["slope_50_90_pct"] == pytest.approx(200 / 9)
    assert b["slope_over_20_pct"] == pytest.approx(600 / 9)
    assert b["slope_over_30_pct"] == pytest.approx(400 / 9)
    assert b["slope_over_40_pct"] == pytest.approx(300 / 9)
    w = el.slope_bands(np.array([15.0, 35.0]), np.array([3.0, 1.0]))
    assert (w["slope_10_20_pct"], w["slope_30_40_pct"], w["slope_over_20_pct"], w["slope_over_40_pct"]) == (75, 25, 25, 0)
    assert list(b) == el.SLOPE_BAND_COLUMNS


def test_slope_bands_are_length_shares_on_uneven_coarse_samples():
    # Five samples on a 100 m part, three of them in its first 10 m: a share of samples would
    # put 20% in every band.
    w = el.sample_weights(np.array([0.0, 5.0, 10.0, 60.0, 100.0]))
    assert w.sum() == 100
    b = el.slope_bands(np.array([45.0, 35.0, 25.0, 15.0, 90.0]), w)
    assert [b[c] for c in el.SLOPE_BAND_COLUMNS[:5]] == pytest.approx([45, 27.5, 5, 2.5, 20])
    for over, first in (("slope_over_20_pct", 1), ("slope_over_30_pct", 2), ("slope_over_40_pct", 3)):
        assert b[over] == sum(b[c] for c in el.SLOPE_BAND_COLUMNS[first:5])      # exact, not approximate


def test_slope_bands_empty_cases():
    assert el.slope_bands(np.array([np.nan, np.nan]), np.ones(2)) == {}
    assert el.slope_bands(np.array([25.0]), np.array([0.0])) == {}


def test_along_bands_count_uphill_and_gentle_stretches_in_no_band():
    a = el.slope_bands(np.array([-5.0, 15.0, 35.0, 25.0]), np.ones(4), prefix="along")
    assert list(a) == el.ALONG_BAND_COLUMNS
    assert (a["along_10_20_pct"], a["along_20_30_pct"], a["along_30_40_pct"], a["along_40_50_pct"]) == (25, 25, 25, 0)
    assert (a["along_over_20_pct"], a["along_over_30_pct"], a["along_over_40_pct"]) == (50, 25, 0)
    assert el.slope_bands(np.array([-30.0, -12.0]), np.ones(2), prefix="along")["along_over_20_pct"] == 0


def steep_plane(tmp_path, name="s.tif", **kwargs) -> Path:
    """Write a plane of 35 degrees that rises to the east, so its fall line runs west."""
    return write_plane(tmp_path / name, a=np.tan(np.radians(35)), b=0.0, **kwargs)


def multi(*parts):
    """A MultiLineString of (xs, ys) parts, in the order given."""
    return shapely.MultiLineString([line(xs, ys) for xs, ys in parts])


def runs(*geoms) -> gpd.GeoDataFrame:
    """Downhill runs with these geometries."""
    return gpd.GeoDataFrame({"kind": ["run"] * len(geoms)}, geometry=list(geoms), crs=4326)


def test_bands_on_planes(tmp_path):
    # Default plane: 19.83 degrees everywhere, so the whole run is in the 10-20 band.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif"), "usgs-1m", 2, "NAVD88")])
    run = line([X0 + 500, X0 + 100], [Y0 + 300, Y0 + 300])
    (r,), samples, _ = collect(runs(run), dem)
    assert r["slope_10_20_pct"] == pytest.approx(100) and r["slope_over_20_pct"] == 0
    assert "weight" not in samples                        # way_samples gets no weight column
    # A 35 degree plane: all in 30-40.
    dem = make_dem(tmp_path, [(steep_plane(tmp_path), "usgs-1m", 2, "NAVD88")])
    (r,), _, _ = collect(runs(run), dem)
    assert r["slope_30_40_pct"] == pytest.approx(100) and r["slope_over_20_pct"] == pytest.approx(100)
    assert r["slope_over_30_pct"] == pytest.approx(100) and r["slope_over_40_pct"] == 0


def test_along_bands_follow_the_run_not_the_face(tmp_path):
    # Three 200 m runs on one 35 degree plane: straight down the fall line, at 45 degrees to
    # it, and straight across it.
    dem = make_dem(tmp_path, [(steep_plane(tmp_path), "usgs-1m", 2, "NAVD88")])
    leg = 200 * np.sqrt(0.5)
    (down, diag, across), _, _ = collect(runs(
        line([X0 + 400, X0 + 200], [Y0 + 300, Y0 + 300]),
        line([X0 + 400, X0 + 400 - leg], [Y0 + 400, Y0 + 400 - leg]),
        line([X0 + 300, X0 + 300], [Y0 + 200, Y0 + 400])), dem)
    assert down["along_30_40_pct"] == pytest.approx(100) and down["slope_30_40_pct"] == pytest.approx(100)
    # atan(tan 35 * cos 45) = 26.3 degrees
    assert diag["along_20_30_pct"] == pytest.approx(100) and diag["along_over_30_pct"] == 0
    assert diag["slope_30_40_pct"] == pytest.approx(100)
    assert across["slope_30_40_pct"] == pytest.approx(100)
    assert all(across[c] == 0 for c in el.ALONG_BAND_COLUMNS)


def test_along_bands_do_not_depend_on_part_order(tmp_path):
    dem = make_dem(tmp_path, [(steep_plane(tmp_path), "usgs-1m", 2, "NAVD88")])
    y = [Y0 + 300, Y0 + 300]
    # Both parts are drawn downhill, the lower one first, so the way as a whole ends higher
    # than it starts and the way-level flag would turn both parts round.
    (r,), s, check = collect(runs(multi(([X0 + 200, X0 + 100], y), ([X0 + 500, X0 + 300], y))), dem)
    assert r["along_over_30_pct"] == pytest.approx(100) and r["slope_30_40_pct"] == pytest.approx(100)
    assert r["heading_reversed"] == 1                     # the way-level flag is unchanged
    west = true_bearing(X0 + 300, Y0 + 300, -1, 0)
    assert np.allclose(s["heading_deg"], west, atol=0.05)
    assert check["n"] > 0 and check["median_gap_deg"] < 0.05
    # The upper part drawn downhill, the lower one uphill: only the lower one is turned round.
    (r,), s, check = collect(runs(multi(([X0 + 500, X0 + 300], y), ([X0 + 100, X0 + 200], y))), dem)
    assert r["along_over_30_pct"] == pytest.approx(100) and r["heading_reversed"] == 0
    assert np.allclose(s["heading_deg"], west, atol=0.05)
    assert check["n"] > 0 and check["median_gap_deg"] < 0.05


def test_bands_are_shares_of_length_across_parts(tmp_path):
    # Raster A: 15 degrees. Raster B, 2 km east: 35 degrees. 100 m of the run is on A, 300 m on B.
    dem = make_dem(tmp_path, [
        (write_plane(tmp_path / "a.tif", a=np.tan(np.radians(15)), b=0.0), "usgs-1m", 2, "NAVD88"),
        (steep_plane(tmp_path, "b.tif", x0=X0 + 2000), "usgs-1m", 2, "NAVD88")])
    y = [Y0 + 300, Y0 + 300]
    (r,), _, _ = collect(runs(multi(([X0 + 300, X0 + 200], y), ([X0 + 2400, X0 + 2100], y))), dem)
    assert r["slope_10_20_pct"] == pytest.approx(25.0, abs=0.02)      # unweighted would give 25.12
    assert r["slope_30_40_pct"] == pytest.approx(75.0, abs=0.02)


def test_ways_without_slope_have_no_bands(tmp_path):
    # As in test_missing_neighbour_heights_leave_slope_empty; the second run has its neighbours.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", nan_box=(0, 0, 300, 600)), "usgs-1m", 2, "NAVD88")])
    rows, _, _ = collect(runs(line([X0 + 301, X0 + 301], [Y0 + 500, Y0 + 100]),
                              line([X0 + 450, X0 + 450], [Y0 + 500, Y0 + 100])), dem)
    assert all(rows[0].get(c) is None for c in el.BAND_COLUMNS)
    assert all(rows[1].get(c) is not None for c in el.BAND_COLUMNS)


def test_band_columns_are_registered():
    assert len(el.BAND_COLUMNS) == 16
    assert el.ELEVATION_TABLE_COLUMNS[-17:] == ["heading_reversed", *el.BAND_COLUMNS]
    assert el.rules()["slope_band_edges"] == list(el.SLOPE_BAND_EDGES)
    assert el.rules()["slope_over_deg"] == list(el.SLOPE_OVER_DEG)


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
    t = pd.DataFrame({"layer": ["lines", "lines"], "osm_key": ["w1", "w1"], "kind": ["run", "run"], "ele_min": [None, 7000.0],
                      "ele_max": [None, 7000.0], "n_samples": [9, 9], "nodata_samples": [9, 0], "flags": [None, None]})
    fails = el.self_checks(t, 3)
    assert len(fails) == 4


def band_table(**changes):
    """A one-run way_elevation table that passes self_checks, with some columns changed."""
    import pandas as pd
    row = {"layer": "lines", "osm_key": "w1", "kind": "run", "mapped_as": "line", "ele_min": 2000.0, "ele_max": 2100.0,
           "n_samples": 100, "nodata_samples": 0, "flags": None, "path_length_m": None,
           "slope_max_deg": 38.0} | dict.fromkeys(el.BAND_COLUMNS, 0.0)
    row |= {"slope_10_20_pct": 45.0, "slope_20_30_pct": 30.0, "slope_30_40_pct": 25.0,
            "slope_over_20_pct": 55.0, "slope_over_30_pct": 25.0,
            "along_10_20_pct": 40.0, "along_20_30_pct": 30.0, "along_over_20_pct": 30.0}
    return pd.DataFrame([row | changes])


def test_band_self_check():
    assert el.self_checks(band_table(), 1) == []
    assert el.self_checks(band_table(slope_over_20_pct=55.004), 1) == []       # rounding is not a failure
    fails = el.self_checks(band_table(slope_over_20_pct=60.0), 1)              # its four bands add up to 55
    assert len(fails) == 1 and "slope_over_20_pct" in fails[0]
    # Along-the-run shares that add up, but with more over 30 degrees than the ground has.
    fails = el.self_checks(band_table(along_20_30_pct=0.0, along_30_40_pct=40.0, along_over_20_pct=40.0,
                                      along_over_30_pct=40.0), 1)
    assert len(fails) == 1 and "along_over_30_pct" in fails[0]
    fails = el.self_checks(band_table(slope_10_20_pct=-5.0), 1)
    assert len(fails) == 1 and "0..100" in fails[0]


def test_band_self_check_needs_bands_exactly_where_there_is_slope():
    none = dict.fromkeys(el.BAND_COLUMNS)
    assert el.self_checks(band_table(slope_max_deg=None, **none), 1) == []     # a way whose neighbour heights are missing, for one
    for table in (band_table(slope_max_deg=None), band_table(**none), band_table(along_10_20_pct=None)):
        assert any("slope_max_deg" in f for f in el.self_checks(table, 1))


# ---------------------------------------------------------------- run areas: grid and path

def area(x0, y0, x1, y1):
    """A rectangle in the test planes' UTM grid, in metres from their corner."""
    return shapely.box(X0 + x0, Y0 + y0, X0 + x1, Y0 + y1)


def surface_of(poly, height, step=5.0):
    """A Surface over poly for a made-up height(x, y), and the arguments area_path takes."""
    x, y, weight = el.area_grid(poly, step)
    x0, y0 = x.min() - 2 * step, y.min() - 2 * step
    gx, gy = np.meshgrid(np.arange(x0, x.max() + 2.5 * step, step), np.arange(y0, y.max() + 2.5 * step, step))
    slope_x, slope_y = (height(gx + 5, gy) - height(gx - 5, gy)) / 10, (height(gx, gy + 5) - height(gx, gy - 5)) / 10
    return el.Surface(x0, y0, step, height(gx, gy), slope_x, slope_y), poly, x, y, height(x, y), weight


def test_area_step_is_finer_for_small_areas():
    assert el.area_step(100_000) == 5.0 and el.area_step(25_000) == 5.0
    assert el.area_step(4_000) == 2.0 and el.area_step(15) == 1.0


@pytest.mark.parametrize("poly", [
    area(100, 100, 300, 300).difference(area(150, 150, 250, 250)),                      # a hole
    shapely.union_all([area(0, 0, 50, 50), area(300, 300, 400, 320)]),                  # two parts
    area(100.3, 100.3, 102.8, 103.1),                                                   # 7 m2
    shapely.LineString([(X0 + 100, Y0 + 100), (X0 + 500, Y0 + 140)]).buffer(1.5)])      # 3 m wide
@pytest.mark.parametrize("step", [1.0, 5.0])
def test_grid_weights_add_up_to_the_polygon(poly, step):
    x, y, weight = el.area_grid(poly, step)
    assert weight.sum() == pytest.approx(poly.area, rel=1e-5)
    assert (weight > 0).all() and (weight <= step ** 2 * (1 + 1e-6)).all()
    assert np.average(x, weights=weight) == pytest.approx(poly.centroid.x, abs=step / 2)
    assert np.average(y, weights=weight) == pytest.approx(poly.centroid.y, abs=step / 2)


@pytest.fixture
def no_way_out(monkeypatch):
    """A path that gets caught stays caught, so that a way out can't hide a mistake in following the outline."""
    monkeypatch.setattr(el, "outline_exit", lambda *args, **kwargs: (None, None))


def test_path_goes_straight_down_a_plane():
    path, straight, _ = el.area_path(*surface_of(shapely.box(0, 0, 400, 100), lambda x, y: 0.7 * x))
    (xa, ya), *_, (xb, yb) = path.coords
    assert not straight and xa == pytest.approx(380, abs=5) and ya == pytest.approx(50, abs=5)     # middle of the top tenth
    assert yb == pytest.approx(ya) and 30 <= xb <= 42.5                                            # stops at the bottom tenth
    assert path.length == pytest.approx(xa - xb)


def test_path_turns_with_the_slope():
    # A trough along y = 20: the fall line bends toward it.
    path, straight, _ = el.area_path(*surface_of(shapely.box(0, 0, 400, 100), lambda x, y: 0.3 * x + 0.003 * (y - 20) ** 2))
    c = shapely.get_coordinates(path)
    assert not straight and c[0][1] > 35 and np.abs(c[-10:, 1] - 20).max() < 5


def test_path_starts_inside_the_area():
    # The middle of the top tenth lies in the notch.
    fork = shapely.box(0, 0, 400, 100).difference(shapely.box(300, 40, 400, 60))
    path, straight, _ = el.area_path(*surface_of(fork, lambda x, y: 0.3 * x))
    assert not straight and shapely.contains_xy(fork, *path.coords[0]) and path.coords[0][0] > 355


@pytest.mark.parametrize("track", [
    shapely.box(0, 0, 400, 10),
    # The same outline, but starting in the middle of the edge the path follows. Counter-clockwise, because
    # shapely wraps negative distances by itself, which would hide a missing modulo.
    shapely.Polygon([(200, 0), (400, 0), (400, 10), (0, 10), (0, 0)])])
def test_path_follows_the_outline_down(track, no_way_out):
    # A 10 m wide track across a steep slope: the fall line leaves it at once.
    path, straight, _ = el.area_path(*surface_of(track, lambda x, y: -0.1 * x + 0.7 * y))
    assert not straight and path.length == pytest.approx(311, abs=6) and path.coords[-1][0] > 300
    assert max(track.distance(shapely.Point(p)) for p in path.coords) < 1e-6


def test_path_comes_back_inside(no_way_out):
    # Falls to the west and a little to the north. The northern edge cuts in until x = 150, where the area widens again.
    face = shapely.Polygon([(0, 0), (400, 0), (400, 100), (200, 40), (150, 40), (150, 100), (0, 100)])
    path, straight, _ = el.area_path(*surface_of(face, lambda x, y: 0.3 * x - 0.1 * y))
    to_edge = shapely.distance(shapely.points(shapely.get_coordinates(path)), face.exterior)
    assert not straight and (to_edge[:-20] < 0.01).sum() > 10 and to_edge[-10:].min() > 10


def test_path_goes_round_a_bend_and_a_hole(no_way_out):
    ell = shapely.union_all([shapely.box(0, 0, 300, 40), shapely.box(0, 0, 40, 300)])
    path, straight, _ = el.area_path(*surface_of(ell, lambda x, y: 0.4 * y - 0.2 * x))
    assert not straight and ell.buffer(2.6).covers(path)                                     # a step may cut a corner
    ring = shapely.box(0, 0, 400, 100).difference(shapely.box(150, 20, 250, 80))
    path, straight, _ = el.area_path(*surface_of(ring, lambda x, y: 0.3 * x))
    assert not straight and ring.buffer(2.6).covers(path) and path.coords[-1][0] < 45
    assert np.hypot(*np.diff(shapely.get_coordinates(path), axis=0).T).max() < 10            # no jump from the hole to the outer outline


def hollow(x, y):
    """A slope down to the west with a hollow 30 m deep in the middle."""
    return 0.3 * x - 30 * np.exp(-((x - 200) ** 2 + (y - 50) ** 2) / 900)


def bump_at_the_edge(x, y):
    """A track across a steep slope with a rise of 1.7 m on its way down."""
    return -0.1 * x + 0.7 * y + 5 * np.exp(-((x - 200) / 20) ** 2)


def shallow_hollow(x, y):
    """A slope down to the west with a hollow under 1 m deep in the middle."""
    return 0.05 * x - 2.5 * np.exp(-((x - 200) ** 2 + (y - 50) ** 2) / 900)


def highest_rise(heights):
    """The largest climb above the lowest height so far, in heights in the order of the way down."""
    return (heights - np.minimum.accumulate(heights)).max()


# The boxes must not line up with the 5 m grid, so that the cells at the rim weigh less.
# Only rises along the outline may be passed: a hollow inside stops the path however shallow it is (decision 2).
@pytest.mark.parametrize("poly, height", [(shapely.box(0, 0, 398, 97), hollow),
                                          (shapely.box(0, 0, 398, 97), shallow_hollow),
                                          (shapely.box(0, 0, 400, 12), bump_at_the_edge)])
def test_path_does_not_climb(poly, height):
    surface, _, x, y, z, weight = args = surface_of(poly, height)
    path, straight, rise = el.area_path(*args)
    assert straight and len(path.coords) == 2
    low, high = np.quantile(z, [0.1, 0.9], weights=weight, method="inverted_cdf")
    for point, k in zip(path.coords, (z >= high, z <= low)):
        assert point == pytest.approx([np.average(v[k], weights=weight[k]) for v in (x, y, z)])
    assert not el.downhill_path(surface, poly, path.coords[0][:2], low)[1]
    if height is bump_at_the_edge:
        assert rise == pytest.approx(highest_rise(height(np.arange(0, 400), 0.0)), abs=0.07)
    else:
        assert rise is None                                             # stuck inside, not at the outline
        assert height is hollow or 0.1 < highest_rise(height(np.arange(397, 0, -1), 50.0)) < 1


def track_with_rises(*rises):
    """A track that falls to the east by 5% and has rises this high (m) on its way, each 20 m long, from x = 102.5 on every 90 m.

    The corners lie on cell centres, so that reading between the cells keeps the heights.
    """
    xs, zs = [0.0], [0.0]
    for k, rise in enumerate(rises):
        xs += [102.5 + 90 * k, 122.5 + 90 * k]
        zs += [zs[-1] - 0.05 * (xs[-2] - xs[-3]), zs[-1] - 0.05 * (xs[-2] - xs[-3]) + rise]
    xs, zs = [*xs, 400.0], [*zs, zs[-1] - 0.05 * (400 - xs[-1])]
    return lambda x, y: np.interp(x, xs, zs) + 0.7 * y


@pytest.mark.parametrize("rises, stuck", [((0.15,), False), ((0.8,), False), ((0.8, 0.4), False), ((1.4,), True), ((0.5, 1.4), True)])
def test_path_passes_rises_under_1_m_along_the_outline(rises, stuck, monkeypatch):
    calls, right = [], el.outline_exit
    monkeypatch.setattr(el, "outline_exit", lambda *args, **kwargs: calls.append(1) or right(*args, **kwargs))
    path, straight, rise = el.area_path(*surface_of(shapely.box(0, 0, 400, 12), track_with_rises(*rises)))
    assert straight == stuck and rise == pytest.approx(max(rises), abs=0.1)
    assert len(calls) == len(rises)                                     # one way out per rise, then the path goes on by itself
    if not stuck:
        x = shapely.get_coordinates(path)[:, 0]
        assert x[-1] > 90 * len(rises) + 40 and np.diff(x).min() > -4                    # goes on to the end; of the 5 m steps to and fro in the dip none is left
        assert path.length < 1.05 * (x[-1] - x[0]) + 12


def valley(x, y):
    """A valley across a track, 1 m deep on its eastern side and 3 m on its western side."""
    return np.interp(x, [0, 172.5, 202.5, 212.5, 400], [-10, 3, 0, 1, -10]) + 0.7 * y


def mirrored(x, y):
    """The same seen in a mirror: the lower way out leads west."""
    return valley(400 - x, y)


def valley_with_a_gap(x, y):
    """The same without heights on the lower way out."""
    return np.where((x > 214) & (x < 222), np.nan, valley(x, y))


def ring(first_x):
    """The track 400 x 12 m, counter-clockwise, with an outline that starts at this place of its lower edge."""
    return shapely.Polygon([(first_x, 0), (400, 0), (400, 12), (0, 12), (0, 0)])


# The true bottom lies between two points of the path. The rings that start in the dip or on the rise, and the mirror image,
# catch a search that stops at the first point of the outline or looks in its drawn direction only.
@pytest.mark.parametrize("poly, height, visited, rise, ahead", [
    (shapely.box(0, 0, 400, 12), valley, (200, 205), 1, 1), (ring(203), valley, (200, 205), 1, 1), (ring(210), valley, (200, 205), 1, 1),
    (shapely.box(0, 0, 400, 12), mirrored, (200, 195), 1, -1), (ring(190), mirrored, (200, 195), 1, -1),
    (shapely.box(0, 0, 400, 12), valley_with_a_gap, (200, 205), 3, -1),
    (shapely.box(0, 0, 400, 12), valley, (198.5, 207), 1, 1),               # the bottom lies nearly one step from the path's lowest point
    (shapely.box(0, 0, 400, 12), valley, (200, 205, 212.5), 1, 1)])         # the path's last point is not its lowest
def test_outline_exit_takes_the_lower_way_out(poly, height, visited, rise, ahead):
    surface = surface_of(poly, height)[0]
    found, way = el.outline_exit(surface, poly, np.array([(x, 0.0) for x in visited]))
    assert found == pytest.approx(rise, abs=0.1)
    z = np.array([surface.at(*p)[0] for p in way])
    assert z[-1] < z[0] - el.PATH_GAIN_M <= z[1:-1].min() and ahead * (way[-1][0] - way[0][0]) > 5     # ends at the first lower point
    assert shapely.distance(shapely.points(way), poly.exterior).max() < 1e-6                          # and stays on the outline


def test_way_out_ends_lower_than_the_path_has_been():
    # A hole 0.5 m deep lies 3 m inside the outline, which itself falls to the east by 1%. The first point of the outline
    # that is lower than the outline beside the hole is still higher than the hole: a path sent there comes back for ever.
    pit = lambda x, y: -0.01 * x + 0.02 * y - 0.5 * np.exp(-((x - 202.5) ** 2 + (y - 2.5) ** 2) / 8)
    poly = shapely.box(0, 0, 400, 100)
    surface = surface_of(poly, pit)[0]
    lowest = surface.at(202.5, 2.5)[0]
    rise, way = el.outline_exit(surface, poly, np.array([(197.5, 2.5), (202.5, 2.5)]))
    assert surface.at(*way[-1])[0] < lowest - el.PATH_GAIN_M
    assert rise == pytest.approx(max(surface.at(*p)[0] for p in way) - lowest) and rise > 0.1


def test_no_way_out_inside_the_area():
    face = shapely.box(0, 0, 400, 100)
    for y in (50.0, 7.5):                                               # in the middle, and between one and two steps from the outline
        assert el.outline_exit(surface_of(face, valley)[0], face, np.array([(202.5, y)])) == (None, None)


@pytest.mark.parametrize("first_x", [0, 50.3, 120.7, 250.5, 399.4])
def test_rise_does_not_depend_on_the_first_point_of_the_outline(first_x):
    surface, points = surface_of(ring(0), valley)[0], np.array([(200.2, 0.0), (205.2, 0.0)])
    assert el.outline_exit(surface, ring(first_x), points)[0] == pytest.approx(el.outline_exit(surface, ring(0), points)[0], abs=1e-6)


def test_way_out_along_the_edge_of_a_hole():
    poly = shapely.box(0, 0, 400, 100).difference(shapely.box(50, 40, 350, 60))
    surface = surface_of(poly, lambda x, y: valley(x, 0) + 0.7 * np.abs(y - 60))[0]
    rise, way = el.outline_exit(surface, poly, np.array([(200.0, 60.0), (205.0, 60.0)]))
    assert rise == pytest.approx(1, abs=0.1) and np.allclose(way[:, 1], 60)


def test_way_out_is_the_lower_one_not_the_shorter():
    # 3 m up over 30 m to the west, or 1 m up over 40 m to the east.
    track = shapely.box(0, 0, 400, 12)
    height = lambda x, y: np.interp(x, [0, 172.5, 202.5, 242.5, 400], [-40, 3, 0, 1, -10]) + 0.7 * y
    rise, way = el.outline_exit(surface_of(track, height)[0], track, np.array([(200.0, 0.0), (205.0, 0.0)]))
    assert rise == pytest.approx(1, abs=0.1) and way[-1][0] > way[0][0]


@pytest.mark.parametrize("step, grade, cross", [(5.0, 0.022, 0.63), (3.2, 0.007, 0.53)])
def test_low_hump_before_a_long_descent(step, grade, cross):
    # A hump of 0.2 m, one cell wide, then 40% down: the search for the bottom of the dip must not run on over it.
    c = (np.floor(100 / step) + 0.5) * step
    track = lambda x, y: np.interp(x, [0, c, c + step, 400], [grade * c, 0, 0.2, 0.2 - 0.4 * (400 - c - step)]) + cross * y
    path, straight, rise = el.area_path(*surface_of(shapely.box(0, 0, 400, 12), track, step))
    assert not straight and rise == pytest.approx(0.2, abs=0.05)
    assert np.hypot(*np.diff(shapely.get_coordinates(path), axis=0).T).max() < 10


def test_bottom_is_looked_for_once():
    # On a 1 m grid a hump 1 m wide lies within one step (2 m) of the lowest point, and the ground falls far beyond it.
    track = shapely.box(0, 0, 100.3, 6.3)
    height = lambda x, y: np.interp(x, [0, 50.5, 51.5, 100], [2, 0, 0.05, -19]) + 0.7 * y
    way = el.outline_exit(surface_of(track, height, step=1.0)[0], track, np.array([(50.5, 0.0)]))[1]
    assert abs(way[0][0] - 50.5) < 2


def test_path_ends_at_a_bottom_between_two_of_its_points():
    # A V across the track whose bottom lies under the end level. The path steps over it from one side to the other.
    track, height = shapely.box(0, 0, 400, 12), lambda x, y: np.interp(x, [0, 202.5, 400], [40, 0, 60]) + 0.7 * y
    surface = surface_of(track, height)[0]
    points, down, rise = el.downhill_path(surface, track, (100.0, 0.0), 0.3)
    assert down and surface.at(*points[-1])[0] <= 0.3 and rise is None  # no rise was passed


def test_way_out_stops_at_the_end_level():
    # Beyond the rise of 1 m the ground falls for a long way. Read every metre, the bottom of the dip is at 0.05 m.
    track = shapely.box(0, 0, 400, 12)
    surface = surface_of(track, valley)[0]
    z = [surface.at(*el.outline_exit(surface, track, np.array([(200.0, 0.0), (205.0, 0.0)]), stop)[1][-1])[0] for stop in (0.04, -9.0)]
    assert 0 < z[0] <= 0.04 and z[1] < 0
    # Here one of the positions is the bottom itself, at 0 m, and the only one under the end level: the path ends there.
    rise, way = el.outline_exit(surface, track, np.array([(198.5, 0.0), (207.0, 0.0)]), 0.05)
    assert rise == 0 and len(way) == 1 and way[0][0] == pytest.approx(202.5)


def test_stuck_inside_after_a_passed_rise_gives_no_rise():
    # A track with a rise of 0.5 m leads into a bowl with a deep hollow in its middle.
    poly, track = shapely.union_all([shapely.box(0, 0, 250, 12), shapely.box(250, -100, 450, 112)]), track_with_rises(0.5)

    def height(x, y):
        bowl = track(250.0, 0.0) - 0.15 * (x - 250) - 30 * np.exp(-((x - 350) ** 2 + (y - 6) ** 2) / 1200)
        return np.where(x < 250, track(x, np.maximum(y, 0)), bowl)
    points, down, rise = el.downhill_path(surface_of(poly, height)[0], poly, (22.5, 7.5), -1000.0)
    assert points[:, 0].max() > 300 and not down and rise is None


def test_settings_of_the_path():
    assert (el.PATH_PATIENCE_M, el.PATH_GAIN_M, el.PATH_RISE_M, el.PATH_STEP_RANGE_M) == (50.0, 0.05, 1.0, (2.0, 5.0))


@pytest.mark.parametrize("poly, grade, step", [(shapely.box(0, 0, 400, 100), 0.009, 5.0), (shapely.box(0, 0, 130, 30), 0.02, 2.0)])
def test_gentle_ground_is_not_stuck(poly, grade, step):
    # Each step brings less than PATH_GAIN_M, but the path goes down all the way.
    path, straight, _ = el.area_path(*surface_of(poly, lambda x, y: grade * x, step=step))
    assert not straight and path.length > 100


@pytest.mark.parametrize("width, stuck", [(30, False), (100, True)])
def test_path_gives_up_after_50_m_without_getting_lower(width, stuck):
    # A nearly level shelf that ends at x = 300 on the way down.
    shelf = lambda x, y: 0.3 * np.maximum(x - 300, 0) + 0.0005 * np.clip(x - 300, -width, 0) + 0.3 * np.minimum(x - 300 + width, 0)
    assert el.area_path(*surface_of(shapely.box(0, 0, 400, 100), shelf))[1] == stuck


def test_path_does_not_jump_where_the_ground_is_level():
    # An exactly level terrace has no downhill direction.
    poly, terrace = shapely.box(0, 0, 400, 100), lambda x, y: 0.3 * np.maximum(x - 250, 0) + 0.3 * np.minimum(x - 210, 0)
    points, down, _ = el.downhill_path(surface_of(poly, terrace)[0], poly, (380.0, 50.0), -50.0)
    assert not down and np.hypot(*np.diff(points, axis=0).T).max() < 10


def test_separate_pieces_get_the_straight_line():
    pair = shapely.union_all([shapely.box(0, 0, 50, 50), shapely.box(300, 0, 350, 50)])
    path, straight, rise = el.area_path(*surface_of(pair, lambda x, y: 0.3 * x))
    assert rise is None                                                 # the outline of the upper piece has no lower point
    assert straight and len(path.coords) == 2 and path.coords[0][0] > path.coords[1][0]


def test_level_ground_has_no_path_and_a_knoll_has_one():
    assert el.area_path(*surface_of(shapely.box(0, 0, 200, 200), lambda x, y: np.full(np.shape(x), 2500.0))) == (None, False, None)
    path, straight, _ = el.area_path(*surface_of(shapely.Point(0, 0).buffer(150), lambda x, y: -np.hypot(x, y)))
    assert not straight and path.length > 100


def test_a_knoll_in_a_moat_has_no_direction():
    # Stuck in the moat, and the middles of top and bottom nearly coincide. Half a metre off the grid, so that they are not equal.
    def moat(x, y):
        r = np.hypot(x - 0.5, y - 0.5)
        return -0.3 * r - 20 * np.exp(-((r - 60) / 10) ** 2)
    assert el.area_path(*surface_of(shapely.Point(0.5, 0.5).buffer(150), moat)) == (None, False, None)


def test_path_does_not_start_at_a_cell_whose_centre_is_outside():
    # The notch does not line up with the grid: the cells nearest to its middle lie partly in the area, but not with their centres.
    fork = shapely.box(0, 0, 400, 100).difference(shapely.box(300, 42, 400, 58))
    start = el.area_path(*surface_of(fork, lambda x, y: 0.3 * x))[0].coords[0]
    assert shapely.contains_xy(fork, *start) and start[0] > 355


def test_path_does_not_cross_a_gap_in_the_heights():
    # The gradient is known everywhere, so only the missing heights can stop the path.
    poly = shapely.box(0, 0, 400, 100)
    surface = surface_of(poly, lambda x, y: 0.3 * x)[0]
    x = surface.x0 + surface.step * np.arange(surface.z.shape[1])
    surface = surface._replace(z=np.where((x > 200) & (x < 215), np.nan, surface.z))
    assert not el.downhill_path(surface, poly, (377.5, 52.5), 12.0)[1]


@pytest.mark.parametrize("known, first", [(lambda x: x < 205, 195), (lambda x: x > 195, 205)])
def test_path_follows_the_outline_to_the_side_with_a_height(known, first):
    # A track across a steep slope: the first step leads out of it, and beside the start one side has no height.
    track = shapely.box(0, 0, 400, 12)
    surface = surface_of(track, lambda x, y: 0.7 * y)[0]
    x = surface.x0 + surface.step * np.arange(surface.z.shape[1])
    surface = surface._replace(z=np.where(known(x), surface.z, np.nan))
    points, _, _ = el.downhill_path(surface, track, (200.0, 0.0), -10.0)
    assert tuple(points[1]) == pytest.approx((first, 0))
    assert all(np.isfinite(surface.at(*p)[0]) for p in points)


# ---------------------------------------------------------------- run areas: figures

def run_areas(*polys) -> gpd.GeoDataFrame:
    """Run areas from polygons in the test planes' UTM grid."""
    return gpd.GeoDataFrame({"kind": ["run_area"] * len(polys)}, geometry=list(polys), crs=dem_fixtures.UTM).to_crs(4326)


def one_tile(tmp_path, **coef) -> el.Dem:
    return make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", **coef), "usgs-1m", 2, "NAVD88")])


TAN35 = np.tan(np.radians(35))


def test_area_down_the_fall_line(tmp_path):
    ((r,), (path,), check) = el.measure_run_areas(run_areas(area(100, 250, 500, 340)), one_tile(tmp_path, a=TAN35, b=0.0))
    for c in ("slope_mean_deg", "slope_p90_deg", "slope_max_deg"):
        assert r[c] == pytest.approx(35, abs=0.02)
    for c in ("slope_30_40_pct", "slope_over_30_pct", "along_30_40_pct", "along_over_30_pct"):
        assert r[c] == pytest.approx(100)
    assert r["slope_over_40_pct"] == 0 and r["cross_p90_deg"] == pytest.approx(0, abs=0.2)
    for c in ("avg_grade_pct", "max_grade_pct", "p90_grade_pct"):
        assert r[c] == pytest.approx(100 * TAN35, abs=0.2)
    assert r["path_length_m"] == pytest.approx(340, abs=8) and r["ascent_m"] == 0
    assert r["drop_m"] == pytest.approx(TAN35 * r["path_length_m"], rel=0.002) and r["ele_start"] - r["ele_end"] == r["drop_m"]
    z = shapely.get_coordinates(path, include_z=True)[:, 2]
    assert (z[0], z[-1]) == (r["ele_start"], r["ele_end"])
    assert r["aspect_main"] == "W" and r["extra_flags"] == []
    assert check["n"] > 0 and check["median_gap_deg"] < 0.1 and check["rising_pct"] == 0 and check["straight_pct"] == 0
    # Nothing else of the path's own row may get in, such as its height range or sources.
    assert set(r) == {*el.ground_summary(*np.ones((3, 1))), *el.PATH_COLUMNS, "path_length_m", "spacing_m", "n_samples",
                      "nodata_samples", "rise_m", "extra_flags"}


def test_path_follows_a_trough(tmp_path):
    # Two planes that meet in a trough at Y0 + 300. Both also fall to the west, so the path runs into the trough and then along it.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "n.tif", y0=Y0 + 900, a=0.3, b=0.5, c=2500.0), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "s.tif", y0=Y0 + 300, a=0.3, b=-0.5, c=2800.0), "usgs-1m", 2, "NAVD88")])
    ((r,), (path,), _) = el.measure_run_areas(run_areas(area(100, 270, 500, 360)), dem)
    y = np.array(gpd.GeoSeries([path], crs=4326).to_crs(dem_fixtures.UTM).get_coordinates()["y"]) - Y0
    assert r["extra_flags"] == [] and y[0] > 325 and np.abs(y[-50:] - 300).max() < 6


def test_cat_track_is_gentle_along_and_steep_across(tmp_path):
    # 10 m wide, across a 35 degree face, dropping 0.1 per metre on its way north. Only the first step goes down the face.
    ((r,), _, _) = el.measure_run_areas(run_areas(area(300, 100, 310, 500)), one_tile(tmp_path, a=TAN35, b=-0.1))
    assert r["slope_30_40_pct"] == pytest.approx(100)
    assert r["along_over_20_pct"] < 4 and r["cross_p90_deg"] > 34 and r["avg_grade_pct"] < 15


def test_area_bands_are_shares_of_area_across_parts(tmp_path):
    dem = make_dem(tmp_path, [
        (write_plane(tmp_path / "a.tif", a=np.tan(np.radians(15)), b=0.0), "usgs-1m", 2, "NAVD88"),
        (steep_plane(tmp_path, "b.tif", x0=X0 + 2000), "usgs-1m", 2, "NAVD88")])
    parts = shapely.union_all([area(100, 100, 200, 200), area(2100, 100, 2200, 400)])
    ((r,), _, check) = el.measure_run_areas(run_areas(parts), dem)
    assert r["slope_10_20_pct"] == pytest.approx(25, abs=0.05) and r["slope_30_40_pct"] == pytest.approx(75, abs=0.05)
    assert r["slope_mean_deg"] == pytest.approx(30, abs=0.05)
    assert "path_straight" in r["extra_flags"] and check["straight_pct"] == 100
    assert r["along_10_20_pct"] == pytest.approx(25, abs=0.05) and r["along_30_40_pct"] == pytest.approx(75, abs=0.05)


def test_level_area_has_slope_but_no_path(tmp_path):
    ((r,), paths, _) = el.measure_run_areas(run_areas(area(100, 100, 300, 300)), one_tile(tmp_path, a=0.0, b=0.0))
    assert r["slope_max_deg"] == pytest.approx(0, abs=1e-3) and r["slope_over_20_pct"] == 0
    assert all(r.get(c) is None for c in [*el.PATH_COLUMNS, "path_length_m"])
    assert paths == [None] and r["extra_flags"] == []


def test_wide_area_is_flagged_and_still_measured(tmp_path):
    # 280 x 102 m, 280 x 98 m, and an L with arms 40 m wide; "wide" is area / longer side, not the shorter side of the rectangle.
    bent = shapely.union_all([area(100, 100, 400, 140), area(100, 100, 140, 400)])
    rows, _, _ = el.measure_run_areas(run_areas(area(100, 100, 380, 202), area(100, 300, 380, 398), bent), one_tile(tmp_path, a=TAN35, b=0.0))
    assert ["path_wide" in r["extra_flags"] for r in rows] == [True, False, False]
    assert all(r["along_over_30_pct"] == pytest.approx(100) for r in rows[:2])


def test_stuck_area_gets_the_other_flags_too(tmp_path):
    dem = one_tile(tmp_path, a=1.2, b=0.0, nan_box=(280, 0, 320, 600))
    ((r,), _, _) = el.measure_run_areas(run_areas(area(100, 200, 500, 340)), dem)
    assert r["extra_flags"] == ["steep", "path_straight", "path_wide"]


def test_path_of_a_wide_tilted_face(tmp_path):
    # Falls 27 degrees to the south and a little to the east: down the face first, then along its lower edge.
    ((r,), _, _) = el.measure_run_areas(run_areas(area(100, 200, 500, 350)), one_tile(tmp_path, a=-0.1, b=0.5))
    assert r["slope_over_20_pct"] == pytest.approx(100) and 40 < r["along_over_20_pct"] < 90


def test_bank_beside_an_area_does_not_make_it_steep(tmp_path):
    # 10% inside, 150% right behind the eastern edge.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", a=0.1, b=0.0), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "b.tif", x0=X0 + 600, a=1.5, b=0.0, c=1660.0), "usgs-1m", 2, "NAVD88")])
    ((r,), _, _) = el.measure_run_areas(run_areas(area(400, 250, 599, 300)), dem)
    assert r["max_grade_pct"] == pytest.approx(10, abs=0.2) and r["extra_flags"] == []


def test_steep_area_is_flagged(tmp_path):
    ((r,), _, _) = el.measure_run_areas(run_areas(area(100, 250, 500, 340)), one_tile(tmp_path, a=1.2, b=0.0))
    assert r["max_grade_pct"] == pytest.approx(120, abs=0.5) and r["extra_flags"] == ["steep"]


def test_tiny_and_thin_areas_get_figures(tmp_path):
    tiny = area(100.3, 100.3, 105.3, 103.3)
    thin = shapely.LineString([(X0 + 100, Y0 + 200), (X0 + 500, Y0 + 240)]).buffer(1.5)
    rows, _, _ = el.measure_run_areas(run_areas(tiny, thin), one_tile(tmp_path, a=TAN35, b=0.0))
    for r in rows:
        assert all(r[c] is not None for c in el.BAND_COLUMNS) and r["slope_30_40_pct"] == pytest.approx(100)


def test_ground_figures_are_weighted_and_skip_missing_values():
    nan = np.nan
    weight = np.array([85.0, 10.0, 5.0, 1000.0])        # the last cell has a height, but no angle
    out = el.ground_summary(np.array([10.0, 20, 30, nan]), np.array([90.0, 180, 180, nan]), weight)
    assert out["slope_mean_deg"] == pytest.approx(12) and out["slope_max_deg"] == 30 and out["slope_p90_deg"] == 20
    assert out["aspect_main_deg"] == pytest.approx(100.01, abs=0.01) and out["aspect_main"] == "E"
    assert out["slope_20_30_pct"] == pytest.approx(10) and out["slope_over_20_pct"] == pytest.approx(15)


def test_level_part_has_no_say_in_the_aspect(tmp_path):
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", a=0.0, b=0.0), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "b.tif", x0=X0 + 600, a=0.7, b=0.0, c=2080.0), "usgs-1m", 2, "NAVD88")])
    ((r,), _, _) = el.measure_run_areas(run_areas(area(400, 100, 800, 200)), dem)
    assert r["aspect_main"] == "W" and r["aspect_spread"] < 0.01
    assert r["slope_over_20_pct"] == pytest.approx(50, abs=2) and r["along_over_20_pct"] > 90      # half the ground, nearly all of the path


def test_check_sees_paths_and_directions_that_lead_uphill(tmp_path, monkeypatch):
    right, ways, dem = el.area_path, run_areas(area(100, 250, 500, 340)), one_tile(tmp_path, a=TAN35, b=0.0)
    monkeypatch.setattr(el, "area_path", lambda *args: (right(*args)[0].reverse(), False, 0.3))
    (r,), _, check = el.measure_run_areas(ways, dem)
    assert check["rising_pct"] == 100 and check["passed"] == 1 and r["rise_m"] == 0.3

    def upward(surface, poly, x, y, z, weight):
        return shapely.LineString([(x[k], y[k], z[k]) for k in (z.argmin(), z.argmax())]), True, 1.4
    monkeypatch.setattr(el, "area_path", upward)
    (r,), _, check = el.measure_run_areas(ways, dem)
    assert check["rising_pct"] == 100 and check["passed"] == 0 and r["rise_m"] == 1.4

    def there_and_back(*args):
        a, b = right(*args)[0].coords[:2]
        return shapely.LineString([a, b, a]), False, None
    monkeypatch.setattr(el, "area_path", there_and_back)
    (r,), _, check = el.measure_run_areas(ways, dem)
    assert r["drop_m"] == 0 and check["rising_pct"] == 100       # a path that gets no lower does not lead down either


def test_area_on_coarse_data(tmp_path):
    dem = make_dem(tmp_path, [(steep_plane(tmp_path, "c.tif", res=30, size=40), "mrdem-30", 9, "CGVD2013")])
    ((r,), _, check) = el.measure_run_areas(run_areas(area(300, 0, 450, 80)), dem)      # 13 pixels
    assert r["slope_30_40_pct"] == pytest.approx(100) and r["extra_flags"] == ["few_pixels"]
    assert check["n"] == 0 and check["median_gap_deg"] is None                          # nothing fine enough to compare


def test_few_pixels_goes_by_the_coarsest_data(tmp_path):
    # 90 x 60 m, nearly all on 1 m data: thousands of small pixels, but only 6 of the large ones.
    dem = make_dem(tmp_path, [(steep_plane(tmp_path, "a.tif"), "usgs-1m", 2, "NAVD88"),
                              (steep_plane(tmp_path, "c.tif", res=30, size=40), "mrdem-30", 9, "CGVD2013")])
    rows, _, _ = el.measure_run_areas(run_areas(area(520, 100, 610, 160), area(500, 100, 590, 160)), dem)
    assert [r["extra_flags"] for r in rows] == [["few_pixels"], []]      # the second lies on 1 m data only


def test_area_partly_without_data(tmp_path):
    dem = one_tile(tmp_path, a=TAN35, b=0.0, nan_box=(0, 0, 300, 600))           # nothing west of X0 + 300
    got = []
    rows, paths, _ = el.measure_run_areas(run_areas(area(200, 250, 400, 350), area(50, 50, 150, 90)), dem, sink=got.append)
    r, none = rows
    assert r["slope_30_40_pct"] == pytest.approx(100) and 0 < r["nodata_samples"] < r["n_samples"]
    for c in ("slope_mean_deg", "slope_p90_deg", "slope_max_deg"):       # some cells have a height, but no slope
        assert r[c] == pytest.approx(35, abs=0.02)
    assert r["p90_grade_pct"] == pytest.approx(100 * TAN35, abs=0.2)
    assert none.get("slope_max_deg") is None and none["nodata_samples"] == none["n_samples"] and paths[1] is None
    seq = np.concatenate([s["seq"][s["way"] == 0] for s in got])     # counted before the cells without height are left out
    assert len(seq) == r["n_samples"] - r["nodata_samples"]
    assert seq[0] > 0 and seq[-1] == r["n_samples"] - 1              # no height in the north-west, but in the south-east


def test_stuck_area_is_measured_in_the_straight_direction(tmp_path):
    import pyproj
    # No height between 280 and 320 m, so no path gets across. The ground falls to the west and a little to the south.
    dem, cells, points = one_tile(tmp_path, a=0.5, b=0.1, nan_box=(280, 0, 320, 600)), [], []
    ((r,), (path,), check) = el.measure_run_areas(run_areas(area(100, 250, 500, 340)), dem, sink=cells.append, path_sink=points.append)
    assert r["extra_flags"] == ["path_straight"] and check["straight_pct"] == 100 and check["rising_pct"] == 0 and points == []
    (xa, ya, za), (xb, yb, zb) = shapely.get_coordinates(path.geoms[0], include_z=True)
    azimuth, _, length = pyproj.Geod(ellps="WGS84").inv(xa, ya, xb, yb)
    assert za > zb and r["path_length_m"] == pytest.approx(length)
    turn = np.radians(azimuth % 360 - true_bearing(X0 + 300, Y0 + 300, -0.5, -0.1))
    along, cross = np.hypot(0.5, 0.1) * np.cos(turn), np.hypot(0.5, 0.1) * np.sin(turn)
    for c in ("avg_grade_pct", "max_grade_pct", "p90_grade_pct"):
        assert r[c] == pytest.approx(100 * along, abs=0.3)
    assert r["cross_p90_deg"] == pytest.approx(np.degrees(np.arctan(abs(cross))), abs=0.2) and r["along_20_30_pct"] == pytest.approx(100)
    assert all(r.get(c) is None for c in ("ele_start", "ele_end", "drop_m", "ascent_m", "descent_m"))
    shown = np.isfinite(cells[0]["along_deg"])
    assert (shown == np.isfinite(cells[0]["slope_deg"])).all()                          # every cell, not those near the line
    assert np.allclose(cells[0]["along_deg"][shown], np.degrees(np.arctan(along)), atol=0.2)
    assert np.allclose(cells[0]["cross_deg"][shown], -np.degrees(np.arctan(cross)), atol=0.2)       # + = falls to the right


def test_figures_of_the_straight_direction_are_weighted_and_skip_missing_values():
    nan, weight = np.nan, np.array([85.0, 10.0, 5.0, 1000.0])
    along, cross = np.array([5.0, 10, 20, nan]), np.array([-4.0, 8, -25, nan])
    out = el.direction_summary(along, cross, weight, np.array([5.0, -15, 60, nan]))
    assert (out["cross_p90_deg"], out["p90_grade_pct"], out["max_grade_pct"]) == (8, 15, 60)
    assert out["avg_grade_pct"] == pytest.approx(100 * np.average(np.tan(np.radians([5, 10, 20])), weights=weight[:3]))
    assert out["along_10_20_pct"] == pytest.approx(10) and out["along_over_20_pct"] == pytest.approx(5)
    up = el.direction_summary(-along, cross, weight, np.array([-5.0, 15, -60, nan]))    # a direction that leads uphill
    assert up["avg_grade_pct"] == pytest.approx(-out["avg_grade_pct"]) and (up["p90_grade_pct"], up["max_grade_pct"]) == (15, 60)
    none = el.direction_summary(along, cross, weight, np.full(4, nan))                  # no 20 m window fits
    assert none["max_grade_pct"] == none["p90_grade_pct"] == pytest.approx(out["avg_grade_pct"])


def test_grade_windows_of_the_straight_direction_stay_inside(tmp_path):
    # 10% inside, 150% right behind the eastern edge.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", a=0.1, b=0.0), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "b.tif", x0=X0 + 600, a=1.5, b=0.0, c=1660.0), "usgs-1m", 2, "NAVD88")])
    poly = area(400, 250, 599, 300)
    x, y, _ = el.area_grid(poly, 5.0)
    epsg = int(dem_fixtures.UTM.split(":")[1])
    grades = el.direction_grades(dem, poly, x, y, epsg, 270.0)
    near_an_end = (x < X0 + 410) | (x > X0 + 589)
    assert np.isnan(grades[near_an_end]).all() and np.allclose(grades[~near_an_end], 10, atol=0.1)


def test_no_run_area_is_no_error(tmp_path):
    got = []
    none = run_areas(area(0, 0, 9, 9)).iloc[:0]
    rows, paths, check = el.measure_run_areas(none, one_tile(tmp_path, a=TAN35, b=0.0), sink=got.append, path_sink=got.append)
    assert rows == [] and paths == [] and got == [] and check.pop("n") == 0 and set(check.values()) == {None}


def test_invalid_outline_is_measured(tmp_path):
    bow_tie = shapely.Polygon([(X0 + a, Y0 + b) for a, b in ((100, 100), (300, 200), (300, 100), (100, 200))])
    ((r,), _, _) = el.measure_run_areas(run_areas(bow_tie), one_tile(tmp_path, a=TAN35, b=0.0))
    assert r["slope_30_40_pct"] == pytest.approx(100)


def test_samples_hold_what_the_figures_were_made_from(tmp_path):
    import pyproj
    cells, points = [], []
    level, big, small = area(100, 400, 200, 430), area(100, 250, 500, 350), area(100, 100, 200, 130)
    dem = make_dem(tmp_path, [(steep_plane(tmp_path, "a.tif"), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "b.tif", x0=X0 + 2000, a=0.0, b=0.0), "usgs-1m", 2, "NAVD88")])
    ways = run_areas(shapely.affinity.translate(level, 2000), big, small)          # the first has no path
    rows, _, _ = el.measure_run_areas(ways, dem, sink=cells.append, path_sink=points.append)
    assert len(cells) == 1                       # all areas in one batch
    for w in range(3):
        mine = cells[0]["way"] == w
        size = abs(pyproj.Geod(ellps="WGS84").geometry_area_perimeter(ways.geometry.iloc[w])[0])       # not the UTM area
        assert cells[0]["weight_m2"][mine].sum() == pytest.approx(size, rel=1e-5)
        assert np.isnan(cells[0]["along_deg"][mine]).all() and np.isnan(cells[0]["cross_deg"][mine]).all()      # no direction
        assert mine.sum() == rows[w]["n_samples"] - rows[w]["nodata_samples"] and (np.diff(cells[0]["seq"][mine]) > 0).all()
    way, dist = (np.concatenate([p[c] for p in points]) for c in ("way", "dist_m"))
    assert set(way) == {1, 2}
    for w in (1, 2):
        assert dist[way == w].max() == pytest.approx(rows[w]["path_length_m"], rel=1e-6)


def test_weights_leave_out_a_hole_however_it_is_drawn(tmp_path):
    import pyproj
    outer, hole = area(100, 100, 400, 400), area(200, 200, 300, 300)
    size = [abs(pyproj.Geod(ellps="WGS84").geometry_area_perimeter(g)[0]) for g in run_areas(outer, hole).geometry]
    for ring in (hole.exterior.coords, hole.exterior.coords[::-1]):         # one of them runs the same way round as the outline
        got = []
        ways = run_areas(shapely.Polygon(outer.exterior.coords, [ring]))
        el.measure_run_areas(ways, one_tile(tmp_path, a=TAN35, b=0.0), sink=got.append)
        assert got[0]["weight_m2"].sum() == pytest.approx(size[0] - size[1], rel=1e-5)


def test_cells_are_handed_on_in_batches(tmp_path, monkeypatch):
    ways, dem = run_areas(area(100, 100, 200, 130), area(100, 200, 200, 230), area(100, 300, 200, 330)), one_tile(tmp_path, a=TAN35, b=0.0)
    whole, batches = [], []
    rows, _, _ = el.measure_run_areas(ways, dem, sink=whole.append)
    assert len(whole) == 1
    monkeypatch.setattr(el, "SINK_CELLS", rows[0]["n_samples"] + 1)         # full after two of the three equal areas
    el.measure_run_areas(ways, dem, sink=batches.append)
    assert [len(np.unique(b["way"])) for b in batches] == [2, 1]
    for c, values in whole[0].items():
        np.testing.assert_array_equal(np.concatenate([b[c] for b in batches]), values)


def test_area_without_any_slope_has_no_path(tmp_path):
    # Heights on 8 x 8 m only, so that every cell lacks a height 5 m away on some side.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", size=8, a=TAN35, b=0.0), "usgs-1m", 2, "NAVD88")])
    ((r,), paths, check) = el.measure_run_areas(run_areas(area(0, 592, 8, 600)), dem)
    assert r["n_samples"] > r["nodata_samples"] and paths == [None] and r["extra_flags"] == []
    assert all(r.get(c) is None for c in [*el.BAND_COLUMNS, "slope_max_deg", "path_length_m"])
    assert check["straight_pct"] is None and check["rising_pct"] is None and check["passed"] is None


def test_straight_direction_without_room_for_a_grade_window(tmp_path):
    # Two pieces 12 m wide: no window of 20 m has both ends inside, so the grades are those of the mean.
    ((r,), _, _) = el.measure_run_areas(run_areas(shapely.union_all([area(100, 100, 112, 112), area(300, 100, 312, 112)])),
                                        one_tile(tmp_path, a=0.5, b=0.0))
    assert "path_straight" in r["extra_flags"]
    assert r["avg_grade_pct"] == r["max_grade_pct"] == r["p90_grade_pct"] == pytest.approx(50, abs=0.1)


def test_cells_keep_their_size_where_others_have_no_height(tmp_path):
    got, whole = [], []
    ways = run_areas(area(200, 250, 400, 350))
    el.measure_run_areas(ways, one_tile(tmp_path, a=TAN35, b=0.0), sink=whole.append)
    el.measure_run_areas(ways, one_tile(tmp_path, a=TAN35, b=0.0, nan_box=(0, 0, 300, 600)), sink=got.append)
    sizes = dict(zip(whole[0]["seq"], whole[0]["weight_m2"]))
    assert len(got[0]["seq"]) < len(sizes)
    assert got[0]["weight_m2"] == pytest.approx([sizes[k] for k in got[0]["seq"]])


def test_path_follows_an_outline_that_is_not_parallel_to_the_grid(tmp_path):
    # Along the outline the ground is read between cells of which some lie outside the area.
    track = shapely.affinity.rotate(area(100, 290, 500, 300), 30)
    ((r,), _, _) = el.measure_run_areas(run_areas(track), one_tile(tmp_path, a=0.1, b=0.7))
    assert r["extra_flags"] == [] and r["path_length_m"] > 250


def test_aspect_of_an_area_is_from_true_north(tmp_path):
    # As for lines: 230 km east of the central meridian, where grid north is about 2 degrees off.
    far = X0 + 230_000
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "f.tif", x0=far, c=2500 - 0.3 * 230_000), "usgs-1m", 2, "NAVD88")])
    ((r,), _, _) = el.measure_run_areas(run_areas(area(230_100, 250, 230_500, 340)), dem)
    assert r["aspect_main_deg"] == pytest.approx(true_bearing(far + 300, Y0 + 300, -0.3, 0.2), abs=0.05)


def test_all_flags_of_an_area_and_their_order(tmp_path):
    # 133 x 133 m on 30 m data, with a gap in the heights across it.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "c.tif", res=30, size=40, a=1.2, b=0.0, nan_box=(12, 0, 13, 40)), "mrdem-30", 9, "CGVD2013")])
    ((r,), _, _) = el.measure_run_areas(run_areas(area(308.5, 0, 441.5, 133)), dem)
    assert r["extra_flags"] == ["steep", "path_straight", "path_wide", "few_pixels"]


def test_outline_without_extent_has_no_figures(tmp_path):
    got, ways = [], run_areas(area(100, 100, 200, 200), area(100, 250, 500, 340))
    lon, lat = to_lonlat(X0 + 100, Y0 + 100)
    ways.loc[0, "geometry"] = shapely.Polygon([(lon, lat), (lon, lat + 0.002), (lon, lat + 0.001)])       # three points on one line
    (none, r), paths, _ = el.measure_run_areas(ways, one_tile(tmp_path, a=TAN35, b=0.0), sink=got.append)
    assert none == {"spacing_m": None, "n_samples": 0, "nodata_samples": 0, "rise_m": None, "extra_flags": []} and paths[0] is None
    assert r["slope_30_40_pct"] == pytest.approx(100) and set(got[0]["way"]) == {1}


def test_settings_of_the_area_figures():
    assert (el.PATH_WIDE_M, el.FEW_PIXELS) == (100.0, 20)
    assert (el.rules()["path_wide_m"], el.rules()["few_pixels"]) == (el.PATH_WIDE_M, el.FEW_PIXELS)


# ---------------------------------------------------------------- run areas: output

def test_area_columns_are_registered():
    assert {"path_length_m", *el.PATH_COLUMNS} <= set(el.ELEVATION_TABLE_COLUMNS)
    assert el.ELEVATION_TABLE_COLUMNS[-17:] == ["heading_reversed", *el.BAND_COLUMNS]
    assert el.MAPPED_AS == {"lines": "line", "multilinestrings": "line", "multipolygons": "area"}
    assert el.rules()["area_sample_kinds"] == ["run_area"]


AREA_ROW = {"layer": "multipolygons", "kind": "run_area", "mapped_as": "area", "path_length_m": 300.0}


def test_self_check_of_areas():
    along = dict.fromkeys(el.ALONG_BAND_COLUMNS)
    assert el.self_checks(band_table(**AREA_ROW), 1) == []
    assert el.self_checks(band_table(**AREA_ROW | {"path_length_m": None}, **along), 1) == []        # level ground
    assert any("along" in f for f in el.self_checks(band_table(**AREA_ROW, **along), 1))             # a path, but no bands
    assert any("mapped_as" in f for f in el.self_checks(band_table(**AREA_ROW | {"mapped_as": "line"}), 1))
    # Every run area with heights must have a slope; a resort outline has none.
    none = dict.fromkeys([*el.BAND_COLUMNS, "slope_max_deg", "path_length_m"])
    assert any("run area" in f for f in el.self_checks(band_table(**AREA_ROW | none), 1))
    assert el.self_checks(band_table(**AREA_ROW | none | {"kind": "resort"}), 1) == []


def test_only_an_area_may_be_steeper_along_than_its_ground():
    # Its path can lie in the steepest part. For a line both figures are about the same points.
    more = {"along_20_30_pct": 60.0, "along_over_20_pct": 60.0}
    assert el.self_checks(band_table(**AREA_ROW | more), 1) == []
    assert any("along_over_20_pct above" in f for f in el.self_checks(band_table(**more), 1))
    # In the straight direction both figures are about the same cells.
    assert any("along_over_20_pct above" in f for f in el.self_checks(band_table(**AREA_ROW | more | {"flags": "steep;path_straight"}), 1))
    assert el.self_checks(band_table(**AREA_ROW | {"flags": "steep;path_straight"}), 1) == []


def test_area_review_lists_areas_and_closed_lines(tmp_path):
    import pandas as pd
    links = {"name": "Bowl", "resort": "Alta", "map_link": "m", "top_link": "t", "bottom_link": "b"}
    row = lambda **c: pd.DataFrame([dict.fromkeys(el.ELEVATION_TABLE_COLUMNS) | band_table(**c).iloc[0].to_dict() | links])
    rows = el.area_review_rows(row(**AREA_ROW, osm_key="r7", flags="path_straight").assign(rise_m=1.425), row(osm_key="w8").assign(rise_m=None))
    el.write_csv(tmp_path / "a.csv", rows)              # fails when a row has a column that the first one lacks
    a, b = pd.read_csv(tmp_path / "a.csv", keep_default_na=False, dtype=str).to_dict("records")
    assert a["osm_link"] == "https://www.openstreetmap.org/relation/7" and a["note"] == "" and a["flags"] == "path_straight"
    assert float(a["rise_m"]) == 1.425 and float(a["slope_over_20_pct"]) == 55
    assert (a["kind"], b["kind"]) == ("run_area", "run")
    assert b["osm_link"] == "https://www.openstreetmap.org/way/8" and b["note"].startswith("closed line") and b["rise_m"] == ""


AREA_CHECK = {"n": 100, "median_gap_deg": 0.5, "p90_gap_deg": 2.3, "rising_pct": 0.0, "straight_pct": 12.0, "passed": 219}


@pytest.mark.parametrize("change", [{"median_gap_deg": 9.0},             # a wrong sign or swapped axes in the gradient
                                    {"rising_pct": 100.0},               # every path leads uphill
                                    {"straight_pct": 60.0}])             # the search for the way down fails
def test_area_checks_have_limits(change):
    t = band_table(**AREA_ROW)
    assert el.self_checks(t, 1, area_check=AREA_CHECK | {"rising_pct": 0.1}) == []      # one odd area is no failure
    assert any("run areas" in f for f in el.self_checks(t, 1, area_check=AREA_CHECK | change))
    assert el.self_checks(t, 1, area_check=dict.fromkeys(AREA_CHECK) | {"n": 0}) == []      # nothing to check


def test_ground_bands_and_areas_without_heights():
    no_ground = dict.fromkeys(el.SLOPE_BAND_COLUMNS)
    for row in ({}, AREA_ROW):              # with a slope, the ground of a line and of an area has its bands
        assert any("slope_* band" in f for f in el.self_checks(band_table(**row, **no_ground), 1))
    # Only an area with heights must have a slope.
    nothing = dict.fromkeys([*el.BAND_COLUMNS, "ele_min", "ele_max", "slope_max_deg", "path_length_m"])
    assert el.self_checks(band_table(**AREA_ROW | nothing | {"flags": "no_data"}), 1) == []


def test_area_whose_heights_only_its_grid_finds_is_partial_not_empty():
    # No height, but a slope: measure_areas counted no height, the grid found some.
    row = AREA_ROW | {"ele_min": None, "ele_max": None, "flags": "partial_data;path_wide", "n_samples": 50, "nodata_samples": 20}
    assert el.self_checks(band_table(**row), 1) == []
    # Not flagged, a line (which has both heights and slope, or neither), another kind of area, and a grid that found none.
    a_line = {"layer": "lines", "kind": "run", "mapped_as": "line", "path_length_m": None}
    for change in ({"flags": "path_wide"}, a_line, {"kind": "resort"}, {"nodata_samples": 50}):
        assert any("without heights" in f for f in el.self_checks(band_table(**row | change), 1)), change
    # Nor does a missing count excuse a row. main turns the counts into this type, in which a missing one compares as unknown.
    counts = dict.fromkeys(("n_samples", "nodata_samples"))
    unknown = band_table(**row | counts).astype(dict.fromkeys(counts, "Int64"))
    assert any("without heights" in f for f in el.self_checks(unknown, 1))


def test_closed_run_lines():
    loop = [(0, 0), (1, 0), (1, 1), (0, 0)]
    shapes = {"open": shapely.LineString(loop[:3]), "loop": shapely.LineString(loop),
              "one part": shapely.MultiLineString([loop]), "two parts": shapely.MultiLineString([loop, [(5, 5), (6, 5), (6, 6), (5, 5)]])}
    ways = gpd.GeoDataFrame({"kind": ["run"] * 4 + ["lift", "run_route"]}, geometry=[*shapes.values(), *[shapes["loop"]] * 2], crs=4326)
    assert el.closed_run_lines(ways).tolist() == [False, True, True, False, False, False]


def test_review_explains_the_flags_of_areas():
    row = band_table(**AREA_ROW, flags="path_wide;path_straight;few_pixels", area_m2=11700.0, dem_res_m=30.0)
    texts = {"name": None, "resort": None, "map_link": "", "dem_source": "mrdem-30", "dem_sources": "mrdem-30", "vertical_datum": "CGVD2013"}
    rows = el.review_rows(row.assign(**dict.fromkeys(("ele_start", "ele_end", "drop_m", "max_grade_pct"), np.nan), **texts), {})
    details = {r["flag"]: r["detail"] for r in rows}
    assert details["path_wide"] == "wide area: along_* figures say little about the whole face; use slope_*"
    assert details["path_straight"].startswith("the most downhill path gets stuck: whole area measured in the straight direction")
    assert details["few_pixels"] == "only 13 height pixels in the area"


def test_review_explains_an_area_whose_heights_only_its_grid_finds():
    empty = dict.fromkeys(("ele_min", "ele_start", "ele_end", "drop_m", "max_grade_pct", "dem_res_m"), np.nan)
    texts = dict.fromkeys(("name", "resort", "dem_source", "dem_sources", "vertical_datum")) | {"map_link": ""}
    row = band_table(**AREA_ROW, flags="partial_data;few_pixels", area_m2=11700.0).assign(**empty, **texts)
    details = {r["flag"]: r["detail"] for r in el.review_rows(row, {})}
    assert details == {"partial_data": "too little DEM data for ele_min, ele_max and ele_mean; the steepness is that of the "
                                       "part with heights",
                       "few_pixels": "under 20 height pixels in the area"}


# ---------------------------------------------------------------- the whole script

def run_main(data, monkeypatch, *options, lines, run_areas=(), resorts=(), tiles=({},)) -> Path:
    """Run elevation.py on a made-up map and made-up heights.

    Args:
        data: The data folder. Its map and heights are written when it does not exist yet.
        monkeypatch: pytest's fixture, for the command line.
        *options: Further command-line options.
        lines: Run lines (EPSG:4326): the ways w1, w2, ...
        run_areas: Polygons in the test planes' UTM grid: the relations r101, r102, ...
        resorts: Resort outlines in the same grid: the ways w901, w902, ...
        tiles: Per 1 m raster what write_plane gets.

    Returns:
        The out/ folder.
    """
    import pandas as pd
    import pyogrio
    out = data / "out"
    if not data.exists():
        make_dem(data / "dem", [(write_plane(data / "dem" / f"{k}.tif", **tile), "usgs-1m", 2, "NAVD88") for k, tile in enumerate(tiles)])
        polygons = [*resorts, *run_areas]
        rows = {
            "lines": [{"osm_id": f"{k}", "name": f"Line {k}", "piste_type": "downhill"} for k in range(1, len(lines) + 1)],
            "multilinestrings": [], "points": [],
            "multipolygons": [{"osm_way_id": f"{k}", "name": "Alta", "landuse": "winter_sports"} for k in range(901, 901 + len(resorts))]
            + [{"osm_id": f"{k}", "name": f"Area {k}", "piste_type": "downhill"} for k in range(101, 101 + len(run_areas))]}
        shapes = {"lines": list(lines), "multipolygons": gpd.GeoSeries(polygons, crs=dem_fixtures.UTM).to_crs(4326).tolist()}
        columns = dd.SKI_COLUMNS | {"points": ["osm_id", "name", "natural", "aerialway", "ele"]}
        types = {"lines": "Unknown", "multilinestrings": "MultiLineString", "multipolygons": "Unknown", "points": "Point"}
        out.mkdir()
        for layer, records in rows.items():
            frame = gpd.GeoDataFrame(pd.DataFrame(records, columns=columns[layer], dtype="str"), geometry=shapes.get(layer, []), crs=4326)
            pyogrio.write_dataframe(frame, out / "ski_nature_merged.gpkg", layer=layer, geometry_type=types[layer])
    monkeypatch.setattr(sys, "argv", ["elevation.py", "--data-dir", str(data), *options])
    el.main()
    return out


def read_layers(out) -> dict:
    """Every layer of ski_elevation.gpkg: name -> table, in lon/lat where it has shapes."""
    import pyogrio
    path = out / "ski_elevation.gpkg"
    return {name: pyogrio.read_dataframe(path, layer=name) for name, _ in pyogrio.list_layers(path)}


def review_table(path) -> list[dict]:
    """The rows of a review file, everything as text."""
    import pandas as pd
    return pd.read_csv(path, keep_default_na=False, dtype=str).to_dict("records")


def height_at(link: str, **coef) -> float:
    """Height of the test plane at the marker of an openstreetmap.org map link."""
    import pyproj
    from urllib.parse import parse_qs, urlparse
    marker = {k: float(v[0]) for k, v in parse_qs(urlparse(link).query).items()}
    return plane(*pyproj.Transformer.from_crs(4326, dem_fixtures.UTM, always_xy=True).transform(marker["mlon"], marker["mlat"]), **coef)


RUN = ([X0 + 500, X0 + 100], [Y0 + 450, Y0 + 450])        # 400 m down the default plane


def test_main_writes_areas(tmp_path, monkeypatch):
    import json

    import pandas as pd
    import pyproj
    run, bowl, outline = line(*RUN), area(100, 100, 400, 300), area(50, 50, 550, 550)
    out = run_main(tmp_path / "with", monkeypatch, lines=[run], run_areas=[bowl], resorts=[outline])
    layers = read_layers(out)
    table = layers["way_elevation"].set_index("osm_key")
    assert table["mapped_as"].to_dict() == {"w1": "line", "r101": "area", "w901": "area"}
    assert list(layers["way_elevation"]) == ["layer", "osm_key", "kind", "mapped_as", "name", "resort", *el.ELEVATION_TABLE_COLUMNS]
    assert "rise_m" not in table
    assert table.loc["r101", el.BAND_COLUMNS].notna().all() and table.loc["w901", el.BAND_COLUMNS].isna().all()
    assert table.loc["r101", "slope_10_20_pct"] == 100 and table.loc["r101", ["path_length_m", "drop_m", "n_samples"]].min() > 0
    assert np.isnan(table.loc["w1", "path_length_m"])                                  # a line has no path of ours

    assert table.loc["r101", "flags"] == "path_wide"
    (flagged,) = [r for r in review_table(out / "elevation_review.csv") if r["flag"] == "path_wide"]
    assert flagged["osm_key"] == "r101" and flagged["detail"]

    for name in ("area_samples", "area_path_samples", "area_paths"):
        assert len(layers[name]) and set(layers[name]["osm_key"]) == {"r101"} and set(layers[name]["kind"]) == {"run_area"}
    for name in ("way_samples", "way_profiles"):
        assert len(layers[name]) and set(layers[name]["osm_key"]) == {"w1"}
    cells = layers["area_samples"]
    assert list(cells) == ["layer", "osm_key", "kind", "seq", "weight_m2", "z", "slope_deg", "aspect_deg", "along_deg", "cross_deg",
                           "dem_source", "geometry"]
    assert cells["along_deg"].isna().all() and cells["cross_deg"].isna().all()         # its path has a direction, the ground has none
    # Each size against the outline's size on the WGS84 ellipsoid, never against the other one: area_m2 is measured in a
    # projection on NAD83, and the step from WGS84 to NAD83 depends on PROJ_NETWORK (with PROJ's grids it stretches this
    # area by 1.2e-6; its other grid here would shrink it by 1.5e-6). The weights are stored unrounded, which the tight
    # limit checks: rounded to 0.01 they are 1e-5 off.
    size = abs(pyproj.Geod(ellps="WGS84").geometry_area_perimeter(run_areas(bowl).geometry.iloc[0])[0])
    assert cells["weight_m2"].sum() == pytest.approx(size, rel=1e-6)
    assert table.loc["r101", "area_m2"] == pytest.approx(size, rel=5e-6)
    assert list(layers["area_path_samples"]) == list(layers["way_samples"])
    (path,) = layers["area_paths"].geometry
    z = shapely.get_coordinates(path, include_z=True)[:, 2]
    assert path.geom_type == "MultiLineString" and z[0] - z[-1] == pytest.approx(table.loc["r101", "drop_m"], abs=0.01)

    (row,) = review_table(out / "run_area_review.csv")
    assert row["osm_link"] == "https://www.openstreetmap.org/relation/101" and row["resort"] == "Alta"
    assert height_at(row["top_link"]) > height_at(row["bottom_link"]) + 20
    assert float(row["avg_grade_pct"]) == table.loc["r101", "avg_grade_pct"] and int(row["n_samples"]) == table.loc["r101", "n_samples"]
    page = (out / "run_area_review.html").read_text(encoding="utf-8")
    shown = json.loads(page.split('type="application/json">')[1].split("</script>")[0])["rows"]
    assert [{k: str(v) for k, v in r.items()} for r in shown] == [row] and "<title>Run area review</title>" in page

    summary = json.loads((out / "ski_elevation.json").read_text())["summary"]
    assert (summary["terrain_samples"], summary["area_samples"], summary["area_path_samples"]) \
        == tuple(len(layers[name]) for name in ("way_samples", "area_samples", "area_path_samples"))
    assert summary["area_check"]["straight_pct"] == 0 and summary["area_check"]["median_gap_deg"] < 0.1
    assert summary["slope_band_mean_pct_areas"]["slope_10_20_pct"] == summary["along_band_mean_pct_areas"]["along_10_20_pct"] == 100

    # The figures of the line do not depend on the area.
    alone = read_layers(run_main(tmp_path / "without", monkeypatch, lines=[run], resorts=[outline]))
    pd.testing.assert_frame_equal(alone["way_elevation"].query("osm_key == 'w1'"), layers["way_elevation"].query("osm_key == 'w1'"),
                                  check_exact=True, check_dtype=False)         # a column without any value is read as another type
    for name in ("way_samples", "way_profiles"):
        pd.testing.assert_frame_equal(pd.DataFrame(alone[name]), pd.DataFrame(layers[name]), check_exact=True)


def test_main_writes_a_stuck_area_and_a_level_one(tmp_path, monkeypatch):
    # No height between 280 and 320 m on the slope, and level ground 2 km to the east.
    slope, level = {"a": 0.5, "b": 0.1, "nan_box": (280, 200, 320, 600)}, {"a": 0.0, "b": 0.0, "x0": X0 + 2000}
    areas = [area(100, 250, 500, 340), area(2100, 100, 2300, 180), area(20, 20, 250, 80), area(330, 20, 580, 80)]
    out = run_main(tmp_path / "data", monkeypatch, lines=[line(*RUN)], run_areas=areas, tiles=[slope, level])
    layers = read_layers(out)
    table = layers["way_elevation"].set_index("osm_key")
    assert table.loc["r101", "flags"] == "partial_data;path_straight"
    assert table.loc[["r101", "r102", "r103", "r104"], "path_length_m"].notna().tolist() == [True, False, True, True]
    cells, paths = layers["area_samples"].set_index("osm_key"), layers["area_paths"].set_index("osm_key")
    angles = cells.loc["r101", ["along_deg", "slope_deg"]].notna()
    assert (angles["along_deg"] == angles["slope_deg"]).all() and set(angles["slope_deg"]) == {True, False}     # none beside the gap
    assert cells.loc["r103", "along_deg"].isna().all()
    assert set(cells.index) == {"r101", "r102", "r103", "r104"} and set(paths.index) == {"r101", "r103", "r104"}
    assert shapely.get_num_coordinates(paths.loc["r101", "geometry"]) == 2
    assert set(layers["area_path_samples"]["osm_key"]) == {"r103", "r104"}
    rows = {r["osm_key"]: r for r in review_table(out / "run_area_review.csv")}
    assert height_at(rows["r101"]["top_link"], a=0.5, b=0.1) > height_at(rows["r101"]["bottom_link"], a=0.5, b=0.1) + 100
    assert rows["r102"]["map_link"] and rows["r102"]["top_link"] == rows["r102"]["bottom_link"] == rows["r102"]["path_length_m"] == ""


def test_main_calls_an_area_partial_when_only_its_grid_finds_heights(tmp_path, monkeypatch):
    # The outline of the valid data ends at X0 + 592 (blocks of 16 pixels), the heights themselves at X0 + 600.
    # The other two areas keep the share of stuck ones under its limit.
    areas = [area(592.5, 250, 700, 340), area(610, 100, 700, 190), area(20, 20, 250, 80), area(330, 20, 580, 80)]
    out = run_main(tmp_path / "data", monkeypatch, lines=[line(*RUN)], run_areas=areas)
    table = read_layers(out)["way_elevation"].set_index("osm_key")
    assert table.loc["r101", "flags"].split(";")[0] == "partial_data" and table.loc["r102", "flags"] == "no_data"
    assert table.loc[["r101", "r102"], "ele_min"].isna().all()
    assert table.loc[["r101", "r102"], "slope_max_deg"].notna().tolist() == [True, False]
    details = {(r["osm_key"], r["flag"]): r["detail"] for r in review_table(out / "elevation_review.csv")}
    assert details["r101", "partial_data"].startswith("too little DEM data for ele_min")


def test_manifest_without_run_areas_has_no_nan(tmp_path, monkeypatch):
    import json
    text = (run_main(tmp_path / "data", monkeypatch, lines=[line(*RUN)]) / "ski_elevation.json").read_text()
    summary = json.loads(text, parse_constant=lambda name: pytest.fail(f"{name} is no JSON"))["summary"]
    assert summary["slope_band_mean_pct_areas"] == dict.fromkeys(el.SLOPE_BAND_COLUMNS)
    assert summary["along_band_mean_pct_areas"] == dict.fromkeys(el.ALONG_BAND_COLUMNS)


def test_main_names_the_areas_whose_path_leads_uphill(tmp_path, monkeypatch, caplog):
    right = el.area_path
    monkeypatch.setattr(el, "area_path", lambda *args: (right(*args)[0].reverse(), False, None))
    shapes = {"lines": [line(*RUN)], "run_areas": [area(100, 100, 400, 190)]}
    out = run_main(tmp_path / "data", monkeypatch, "--report", **shapes)
    assert any(r.levelname == "WARNING" and "r101" in r.message for r in caplog.records)
    assert [f.name for f in out.iterdir()] == ["ski_nature_merged.gpkg"]                # a report writes nothing
    with pytest.raises(SystemExit, match="Self-checks failed"):
        run_main(tmp_path / "data", monkeypatch, **shapes)
    assert [f.name for f in out.iterdir()] == ["ski_nature_merged.gpkg"]


def test_main_builds_again_when_a_review_file_of_the_areas_is_missing(tmp_path, monkeypatch):
    import json
    right = el.area_path
    monkeypatch.setattr(el, "area_path", lambda *args: (*right(*args)[:2], 0.12345))     # as if it had passed a rise
    # The run is a loop, which may be an area without the tag that says so.
    loop = line([X0 + 100, X0 + 200, X0 + 200, X0 + 100], [Y0 + 400, Y0 + 400, Y0 + 500, Y0 + 400])
    out = run_main(tmp_path / "data", monkeypatch, lines=[loop], run_areas=[area(100, 100, 400, 190)])
    rows = review_table(out / "run_area_review.csv")
    assert [(r["osm_key"], r["kind"], r["note"][:11]) for r in rows] == [("r101", "run_area", ""), ("w1", "run", "closed line")]
    assert rows[1]["map_link"] and rows[1]["top_link"] == rows[1]["bottom_link"] == ""
    assert [r["rise_m"] for r in rows] == ["0.123", ""]
    summary = json.loads((out / "ski_elevation.json").read_text())["summary"]           # part of the loop runs across the slope
    assert summary["along_band_mean_pct_runs"]["along_10_20_pct"] < 50 and summary["along_band_mean_pct_areas"]["along_10_20_pct"] == 100
    before = (out / "ski_elevation.gpkg").stat().st_mtime_ns
    run_main(tmp_path / "data", monkeypatch, lines=[])
    assert (out / "ski_elevation.gpkg").stat().st_mtime_ns == before                    # up to date
    for name in ("run_area_review.csv", "run_area_review.html"):
        (out / name).unlink()
        run_main(tmp_path / "data", monkeypatch, lines=[])
        assert (out / name).exists()
