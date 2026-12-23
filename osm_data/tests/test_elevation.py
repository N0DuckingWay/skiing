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
    t = pd.DataFrame({"layer": ["lines", "lines"], "osm_key": ["w1", "w1"], "ele_min": [None, 7000.0],
                      "ele_max": [None, 7000.0], "flags": [None, None]})
    fails = el.self_checks(t, 3)
    assert len(fails) == 4


def band_table(**changes):
    """A one-run way_elevation table that passes self_checks, with some columns changed."""
    import pandas as pd
    row = {"layer": "lines", "osm_key": "w1", "ele_min": 2000.0, "ele_max": 2100.0, "flags": None,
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
    assert el.self_checks(band_table(slope_max_deg=None, **none), 1) == []     # a run area, for one
    for table in (band_table(slope_max_deg=None), band_table(**none), band_table(along_10_20_pct=None)):
        assert any("slope_max_deg" in f for f in el.self_checks(table, 1))
