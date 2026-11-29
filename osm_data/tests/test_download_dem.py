"""Tests for download_dem.py: ski way kinds, the need area, catalogs and cell planning.

No network: catalog answers are mocked and "remote" files are local GeoTIFFs.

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

import download_dem as dd  # noqa: E402
from dem_fixtures import UTM, X0, Y0, to_lonlat, write_plane  # noqa: E402

rasterio = pytest.importorskip("rasterio")


# ---------------------------------------------------------------- kinds and keys

@pytest.mark.parametrize("layer, row, kind", [
    ("lines", {"piste_type": "downhill"}, "run"),
    ("lines", {"piste_type": "downhill;sled"}, "run"),
    ("lines", {"piste_type": "nordic"}, "piste"),
    ("lines", {"piste_type": "downhill", "aerialway": "chair_lift"}, "lift"),
    ("lines", {"piste_type": None, "aerialway": "gondola"}, "lift"),
    ("multilinestrings", {"piste_type": "downhill"}, "run_route"),
    ("multilinestrings", {"piste_type": "skitour"}, "route"),
    ("multipolygons", {"landuse": "winter_sports", "piste_type": None}, "resort"),
    ("multipolygons", {"piste_type": "downhill"}, "run_area"),
    ("multipolygons", {"piste_type": "sled"}, "piste_area"),
    ("multipolygons", {"piste_type": None, "aerialway": "station"}, "lift_area"),
])
def test_way_kind(layer, row, kind):
    assert dd.way_kind(layer, row) == kind


@pytest.mark.parametrize("layer, osm_id, osm_way_id, key", [
    ("lines", "123", None, "w123"),
    ("multilinestrings", "456", None, "r456"),
    ("multipolygons", "789", None, "r789"),
    ("multipolygons", None, "321", "w321"),
    ("multipolygons", "", "321", "w321"),
])
def test_osm_key(layer, osm_id, osm_way_id, key):
    assert dd.osm_key(layer, osm_id, osm_way_id) == key


# ---------------------------------------------------------------- need area

def test_need_area_uses_wide_and_narrow_buffers():
    lon0, lat0 = -110.85, 43.6
    run = shapely.LineString([(lon0, lat0), (lon0, lat0 + 0.009)])            # ~1 km
    nordic = shapely.LineString([(lon0 + 0.1, lat0), (lon0 + 0.1, lat0 + 0.009)])
    ways = gpd.GeoDataFrame({"kind": ["run", "piste"]}, geometry=[run, nordic], crs=4326)
    need = dd.need_area(ways, 300, 30)
    parts = sorted(shapely.get_parts(need), key=lambda g: g.centroid.x)
    areas = [dd.area_km2(p) * 1e6 for p in parts]
    length = 1000.8
    assert areas[0] == pytest.approx(2 * 300 * length + np.pi * 300 ** 2, rel=0.01)
    assert areas[1] == pytest.approx(2 * 30 * length + np.pi * 30 ** 2, rel=0.01)


# ---------------------------------------------------------------- catalogs

def test_tnm_items_pages_and_keeps_every_geotiff(monkeypatch):
    pages = [
        {"total": 3, "items": [
            {"title": "old", "downloadURL": "https://x/13/TIFF/historical/n44w111/USGS_13_n44w111_20011201.tif",
             "publicationDate": "2001-12-01", "boundingBox": {"minX": -111, "minY": 43, "maxX": -110, "maxY": 44}},
            {"title": "new", "downloadURL": "https://x/13/TIFF/historical/n44w111/USGS_13_n44w111_20250122.tif",
             "format": "ArcGrid", "publicationDate": "2025-01-23",
             "boundingBox": {"minX": -111, "minY": 43, "maxX": -110, "maxY": 44}}]},
        {"total": 3, "items": [
            {"title": "zip", "downloadURL": "https://x/13/n45w111.zip", "boundingBox": {}}]},
    ]
    calls = []
    monkeypatch.setattr(dd, "http_json", lambda url: (calls.append(url), pages[len(calls) - 1])[1])
    items = dd.tnm_items(dd.SOURCE_BY_KEY["usgs-13"], (-110.9, 43.5, -110.8, 43.6))
    assert [it.item_id for it in items] == ["old", "new"]
    assert len(calls) == 2 and "offset=2" in calls[1] and "prodFormats=GeoTIFF" in calls[0]
    assert items[1].slug == "USGS_13_n44w111_20250122"


def test_grid13_items_are_named_after_the_north_west_corner():
    (it,) = dd.grid13_items(dd.SOURCE_BY_KEY["usgs-13"], -111, 43)
    assert it.url.endswith("/13/TIFF/current/n44w111/USGS_13_n44w111.tif")
    assert it.footprint.contains(shapely.box(-111, 43, -110, 44))


def test_catalog_caches_by_cell(monkeypatch, tmp_path):
    need = shapely.MultiPolygon([shapely.box(-110.9, 43.5, -110.8, 43.6)])
    hits = []

    def fake(src, bbox):
        hits.append(bbox)
        return [dd.Item(src.key, "a", "https://x/a.tif", "2025-01-01", shapely.box(-111, 43, -110, 44)),
                dd.Item(src.key, "far", "https://x/far.tif", "2025-01-01", shapely.box(-100, 40, -99, 41))]

    monkeypatch.setattr(dd, "tnm_items", fake)
    cache = tmp_path / "catalog.json"
    src = dd.SOURCE_BY_KEY["usgs-s1m"]
    first = dd.Catalog(cache, refresh=False).items(src, need)
    again = dd.Catalog(cache, refresh=False).items(src, need)
    assert [it.item_id for it in first] == ["a"]     # "far" doesn't touch the need area
    assert [it.item_id for it in again] == ["a"]
    assert len(hits) == 1                            # second call used the cache
    dd.Catalog(cache, refresh=True).items(src, need)
    assert len(hits) == 2


# ---------------------------------------------------------------- cells

def item_for(path: Path, footprint) -> dd.Item:
    return dd.Item("usgs-1m", path.stem, str(path), "2025-01-01", footprint)


def test_plan_and_fetch_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CELL_PX", 256)
    src = write_plane(tmp_path / "remote" / "tile.tif", size=600, nan_box=(0, 0, 100, 600))
    dem_dir = tmp_path / "dem"
    # Target: a small box in the lower-right quarter of the tile.
    lon, lat = to_lonlat([X0 + 420, X0 + 470], [Y0 + 20, Y0 + 80])
    target = shapely.box(lon[0], lat[0], lon[1], lat[1])
    item = item_for(src, target)
    with rasterio.open(src) as ds:
        cells = dd.plan_cells(item, target, dem_dir, ds)
    assert [(c.col, c.row) for c in cells] == [(1, 2)]
    c = cells[0]
    assert c.window == (255, 511, 258, 89)          # 1-px overlap, clipped at the raster edge
    info = dd.fetch_cell(c, full=True)
    assert c.path.exists() and info["width"] == 258
    with rasterio.open(c.path) as ds:
        arr = ds.read(1)
        assert np.isnan(ds.nodata)
        # Inside the target: the plane. Far outside it (more than KEEP_MARGIN_M): NaN.
        col, row = ~ds.transform @ (X0 + 445, Y0 + 50)
        x, y = ds.transform @ (int(col) + 0.5, int(row) + 0.5)
        assert arr[int(row), int(col)] == pytest.approx(2500 + 0.3 * (x - X0) - 0.2 * (y - Y0), abs=1e-3)
        assert np.isnan(arr[0, 0])


def test_valid_outline_is_conservative(tmp_path):
    from rasterio.transform import from_origin

    mask = np.ones((64, 64), dtype=bool)
    mask[:, :10] = False                         # 10 columns without data
    t = from_origin(X0, Y0, 1, 1)
    outline = dd.valid_outline(mask, t, rasterio.crs.CRS.from_string(UTM), block=16)
    # Blocks of 16 px: the first block column has missing pixels, so only 48 of 64 columns count.
    area = gpd.GeoSeries([outline], crs=4326).to_crs(UTM).area.iloc[0]
    assert area == pytest.approx(48 * 64, rel=0.01)


def test_remaining_cover():
    need = shapely.MultiPolygon([shapely.box(-110.95, 43.55, -110.85, 43.65)])
    rem = dd.Remaining(need)
    assert rem.total().area == pytest.approx(need.area)
    rem.cover(shapely.box(-111, 43.5, -110.9, 43.7))
    assert rem.total().area == pytest.approx(need.area / 2)
    assert rem.within(shapely.box(-111, 43.5, -110.91, 43.7)) is None


def test_run_sources_prefers_the_better_source(tmp_path, monkeypatch):
    """A 10 m tile is only used where the 1 m tile has no data."""
    monkeypatch.setattr(dd, "CELL_PX", 256)
    monkeypatch.setattr(dd, "head_etag", lambda url: "e1")
    fine = write_plane(tmp_path / "remote" / "fine.tif", res=1, size=600, nan_box=(0, 0, 300, 600))
    coarse = write_plane(tmp_path / "remote" / "coarse.tif", res=10, size=60, c=0)
    lon, lat = to_lonlat([X0 + 50, X0 + 550], [Y0 + 50, Y0 + 550])
    need = shapely.MultiPolygon([shapely.box(lon[0], lat[0], lon[1], lat[1])])
    foot = shapely.box(lon[0] - 0.01, lat[0] - 0.01, lon[1] + 0.01, lat[1] + 0.01)
    items = {"usgs-1m": [dd.Item("usgs-1m", "fine", str(fine), "2025", foot)],
             "usgs-13": [dd.Item("usgs-13", "coarse", str(coarse), "2025", foot)]}
    asked = {}

    class FakeCatalog:
        def items(self, src, area):
            asked[src.key] = area
            return items[src.key]

    sources = [dd.SOURCE_BY_KEY["usgs-1m"], dd.SOURCE_BY_KEY["usgs-13"]]
    rows, state = dd.run_sources(sources, FakeCatalog(), need, tmp_path / "dem", full=True, refresh=False,
                                 previous={})
    # The 10 m source is only asked about what the 1 m tile left: roughly the west half.
    assert asked["usgs-13"].area < 0.6 * need.area
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)
    assert set(by_source) == {"usgs-1m", "usgs-13"}
    # The coarse cell only had to cover the left half; the fine tile covers the right.
    fine_valid = shapely.union_all([r["geometry"] for r in by_source["usgs-1m"]])
    assert fine_valid.intersects(shapely.Point(*to_lonlat(X0 + 500, Y0 + 300)))
    assert not fine_valid.intersects(shapely.Point(*to_lonlat(X0 + 100, Y0 + 300)))
    assert state["uncovered_km2"] < 0.001
    assert state["etags"] == {str(fine): "e1", str(coarse): "e1"}


def test_coverage_rows_handle_unnamed_resorts():
    """A resort without a name (NaN from the GeoPackage) once crashed the report."""
    resort = shapely.box(-110.9, 43.5, -110.8, 43.6)
    run = shapely.LineString([(-110.85, 43.52), (-110.85, 43.58)])
    outside = shapely.LineString([(-110.5, 43.52), (-110.5, 43.58)])
    ways = gpd.GeoDataFrame({"kind": ["resort", "run", "run"], "osm_key": ["w1", "w2", "w3"],
                             "name": [dd.text(float("nan")), "Run", "Far run"]},
                            geometry=[resort, run, outside], crs=4326)
    covered = shapely.MultiPolygon([shapely.box(-110.86, 43.5, -110.84, 43.55)])
    rows = dd.coverage_rows(ways, [{"priority": 1, "res_m": 1.0, "geometry": covered}], approximate=False)
    by_name = {r["resort"]: r for r in rows}
    assert set(by_name) == {"(unnamed resort)", "(outside resort outlines)"}
    inside = by_name["(unnamed resort)"]
    assert 0 < inside["pct_1m"] < 100 and inside["pct_1m"] + inside["pct_none"] == pytest.approx(100, abs=0.2)
    assert by_name["(outside resort outlines)"]["pct_none"] == 100
