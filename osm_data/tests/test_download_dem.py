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


# ---------------------------------------------------------------- LidarBC

def s3_page(prefixes, keys, token=None):
    """A ListObjectsV2 answer, as the BC objectstore sends it."""
    ns = "http://s3.amazonaws.com/doc/2006-03-01/"
    body = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes)
    body += "".join(f"<Contents><Key>{k}</Key><Size>{s}</Size></Contents>" for k, s in keys)
    more = f"<IsTruncated>true</IsTruncated><NextContinuationToken>{token}</NextContinuationToken>" if token \
        else "<IsTruncated>false</IsTruncated>"
    return f'<?xml version="1.0"?><ListBucketResult xmlns="{ns}">{more}{body}</ListBucketResult>'.encode()


def test_s3_list_follows_continuation_tokens(monkeypatch):
    pages = [s3_page(["index/update_2025-06-30/"], [("index/a.shp", 10)], token="t1"),
             s3_page(["index/update_2026_09_15/"], [("index/a.dbf", 20)])]
    calls = []
    monkeypatch.setattr(dd, "http_bytes", lambda url, **kw: (calls.append(url), pages[len(calls) - 1])[1])
    folders, files = dd.s3_list(dd.LIDARBC_URL, "index/")
    assert folders == ["index/update_2025-06-30/", "index/update_2026_09_15/"]
    assert files == [("index/a.shp", 10), ("index/a.dbf", 20)]
    assert "continuation-token=t1" in calls[1]


def test_newest_index_folder_reads_mixed_date_formats():
    folders = ["index/update_2025-09-22/", "index/update_2026_01_16/", "index/update_2023_02-22/",
               "index/update_initial_index/"]
    assert dd.newest_index_folder(folders) == "index/update_2026_01_16/"
    assert dd.newest_index_folder(["index/update_initial_index/"]) == "index/"


@pytest.mark.parametrize("url, year, date", [
    ("https://x/bc_082f039_1_1_4_xli1m_utm11_20241008_20250813.tif", 2024, "2024-10-08"),
    ("https://x/bc_092j006_xl1m_utm10_170601.tif", 2016, "2016"),     # processing date only
    ("https://x/bc_092j006_xl1m_utm10_2019.tif", 2019.0, "2019"),
    ("https://x/odd.tif", None, ""),
])
def test_tile_date(url, year, date):
    assert dd.tile_date(url, year) == date


def test_spacing_m():
    assert dd.spacing_m("1 metre") == 1.0
    assert dd.spacing_m("0.5 m") == 0.5
    assert dd.spacing_m("") is None and dd.spacing_m(None) is None


def write_bc_index(folder: Path) -> Path:
    """A four-tile LidarBC index shapefile in BC Albers, like the official one."""
    import pyogrio

    def albers_box(lon0, lat0, lon1, lat1):
        return gpd.GeoSeries([shapely.box(lon0, lat0, lon1, lat1)], crs=4326).to_crs(3005).iloc[0]

    frame = gpd.GeoDataFrame({
        "filename": ["a.tif", "b.tif", "c.tif", "d.tif"],
        "s3Url": ["https://nrs.objectstore.gov.bc.ca/gdwuts/092/092j/2020/dem/bc_092j013_xli1m_utm10_20200812.tif",
                  "https://nrs.objectstore.gov.bc.ca/gdwuts/092/092j/2019/dem/bc 092j013 old_utm10_2019.tif",
                  "https://nrs.objectstore.gov.bc.ca/gdwuts/092/092j/2018/dem/bc_092j014_xli2m_utm10_2018.tif",
                  "https://nrs.objectstore.gov.bc.ca/gdwuts/092/092j/2012/dem/bcts_092j024_x_2012_dem.tif"],
        "year": [2020, 2019, 2018, 2012], "spacing": ["1 metre", "1 metre", "5 metre", ""],
        "open": ["1", "0", "1", "1"],
        "oper_name": ["LidarBC Program", "NDMP", "BCTS", "BCTS"], "maptile": ["092j013", "092j013", "092j014", "092j024"],
    }, geometry=[albers_box(-122.96, 50.05, -122.92, 50.08), albers_box(-122.96, 50.05, -122.92, 50.08),
                 albers_box(-122.92, 50.05, -122.88, 50.08), albers_box(-122.92, 50.08, -122.88, 50.1)], crs=3005)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "lidar_dem_index_112720.shp"
    pyogrio.write_dataframe(frame, path)
    return path


def test_load_lidarbc_index_and_items(tmp_path, monkeypatch):
    remote = write_bc_index(tmp_path / "remote")
    listing = {"index/": (["index/update_2025_01_29/", "index/update_2026_09_15/"], []),
               "index/update_2026_09_15/": ([], [(f"index/update_2026_09_15/{f.name}", f.stat().st_size)
                                                 for f in remote.parent.iterdir()])}
    monkeypatch.setattr(dd, "s3_list", lambda url, prefix: listing[prefix])
    fetched = []

    def fake_download(url, dest):
        fetched.append(url)
        dest.write_bytes((remote.parent / ("lidar_dem_index_112720" + Path(url).suffix)).read_bytes())

    monkeypatch.setattr(dd, "download", fake_download)
    local = tmp_path / "dem" / "lidarbc_index.gpkg"
    index = dd.load_lidarbc_index(local, refresh=False)
    assert local.exists() and not (tmp_path / "dem" / "tmp_lidarbc_index").exists()
    assert all("/index/update_2026_09_15/lidar_dem_index_112720." in u for u in fetched)
    assert index.crs.to_epsg() == 4326 and len(index) == 4
    assert "%20" in index["url"].iloc[1]                        # spaces percent-encoded
    assert list(index["date"]) == ["2020-08-12", "2019", "2018", "2012"]
    # A second load reads the local copy only.
    fetched.clear()
    assert len(dd.load_lidarbc_index(local, refresh=False)) == 4 and not fetched

    src = dd.SOURCE_BY_KEY["lidarbc-1m"]
    items = dd.lidarbc_items(src, (-123.0, 50.0, -122.8, 50.1), index)
    # The closed (open = 0) tile and the 5 m tile are left out; a blank spacing is kept.
    assert [it.item_id for it in items] == ["092j013", "092j024"]
    assert items[0].slug == "bc_092j013_xli1m_utm10_20200812"
    assert items[0].footprint.contains(shapely.Point(-122.94, 50.06))
    assert dd.lidarbc_items(src, (-120.0, 49.0, -119.9, 49.1), index) == []


# ---------------------------------------------------------------- image services

def test_esri_polygon_keeps_holes():
    outer = [[0, 0], [0, 10], [10, 10], [10, 0], [0, 0]]       # clockwise: boundary
    hole = [[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]]            # counter-clockwise: hole
    shape = dd.esri_polygon({"rings": [outer, hole]})
    assert shape.area == pytest.approx(96)
    assert dd.esri_polygon({"rings": [hole]}) is None


def test_imageserver_items_join_projects(monkeypatch):
    def ring(x0, y0, x1, y1):
        return [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]

    pages = [{"features": [{"attributes": {"Name": "OLC_HOOD_2007", "ZOrder": 2007},
                            "geometry": {"rings": [ring(-121.7, 45.3, -121.6, 45.4)]}}],
              "exceededTransferLimit": True},
             {"features": [{"attributes": {"Name": "OLC_WASCO_2015", "ZOrder": 2015},
                            "geometry": {"rings": [ring(-121.65, 45.3, -121.5, 45.4)]}}]}]
    calls = []
    monkeypatch.setattr(dd, "http_json", lambda url: (calls.append(url), pages[len(calls) - 1])[1])
    src = dd.SOURCE_BY_KEY["dogami-1m"]
    (item,) = dd.imageserver_items(src, (-121.7, 45.3, -121.6, 45.4))
    assert item.url == dd.DOGAMI_DTM_URL and item.slug == "DIGITAL_TERRAIN_MODEL_MOSAIC"
    assert item.date == "2015"
    assert item.footprint.area == pytest.approx(0.2 * 0.1)
    assert "where=Category%3D1" in calls[0] and "resultOffset=1" in calls[1]


def test_catalog_joins_an_item_listed_by_several_cells_and_skips_cells_outside_the_source(monkeypatch, tmp_path):
    need = shapely.MultiPolygon([shapely.box(-122.4, 45.3, -121.1, 45.4),     # two 1° cells in Oregon
                                 shapely.box(-110.9, 43.5, -110.8, 43.6)])    # Wyoming: outside the bbox
    asked = []

    def fake(src, bbox):
        asked.append(bbox)
        return [dd.Item(src.key, "mosaic", src.dataset, str(2000 + len(asked)), shapely.box(*bbox))]

    monkeypatch.setattr(dd, "imageserver_items", fake)
    (item,) = dd.Catalog(tmp_path / "catalog.json", refresh=False).items(dd.SOURCE_BY_KEY["dogami-1m"], need)
    assert len(asked) == 2 and all(b[0] < -116 for b in asked)
    assert item.footprint.contains(shapely.box(-122.35, 45.31, -121.15, 45.39))
    assert item.date == "2002"


def fake_export_service(monkeypatch, nodata_east_of=None):
    """An ImageService over a feet-based Oregon Lambert grid, answered locally.

    Heights are the plane z_ft = 5000 + 0.1 * (x - x0) - 0.05 * (y0 - y) in feet; pixels
    east of nodata_east_of (feet) come back as IMAGE_NODATA, as from the real service.
    """
    from affine import Affine
    from rasterio.crs import CRS

    x0, y0, px = 1_354_604.208, 337_971.042, 3.0
    service = dd.ImageService(dd.DOGAMI_DTM_URL, CRS.from_epsg(6557), 6557,
                              Affine(px, 0, x0 - 3000 * px, 0, -px, y0 + 3000 * px), 6000, 6000)
    requests = []

    def plane_ft(x, y):
        return 5000 + 0.1 * (x - x0) - 0.05 * (y0 - y)

    def fake_bytes(url, data=None, accept="*/*", attempts=6):
        import urllib.parse

        from rasterio.io import MemoryFile
        from rasterio.transform import from_bounds

        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        requests.append(q)
        bx0, by0, bx1, by1 = map(float, q["bbox"].split(","))
        w, h = map(int, q["size"].split(","))
        t = from_bounds(bx0, by0, bx1, by1, w, h)
        cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        xs, ys = t @ (cols, rows)
        z = plane_ft(xs, ys).astype(np.float32)
        if nodata_east_of is not None:
            z[xs > nodata_east_of] = float(q["noData"])
        with MemoryFile() as mem:
            with mem.open(driver="GTiff", width=w, height=h, count=1, dtype="float32", crs="EPSG:6557",
                          transform=t) as ds:
                ds.write(z, 1)
            return mem.read()

    monkeypatch.setattr(dd, "image_service", lambda url: service)
    monkeypatch.setattr(dd, "http_bytes", fake_bytes)
    return service, plane_ft, requests, (x0, y0)


def test_image_service_cells_are_on_its_grid_in_metres(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CELL_PX", 256)
    service, plane_ft, requests, (x0, y0) = fake_export_service(monkeypatch, nodata_east_of=1_354_604.208 + 300)
    to_ll = __import__("pyproj").Transformer.from_crs(6557, 4326, always_xy=True)
    lon, lat = to_ll.transform([x0 - 600, x0 + 600], [y0 - 600, y0 + 600])
    target = shapely.box(lon[0], lat[0], lon[1], lat[1])
    item = dd.Item("dogami-1m", "DIGITAL_TERRAIN_MODEL_MOSAIC", dd.DOGAMI_DTM_URL, "2015", target)
    with dd.open_item(item) as ds:
        assert dd.pixel_size_m(ds) == pytest.approx(0.9144)
        cells = dd.plan_cells(item, target, tmp_path / "dem", ds)
    assert cells and all(c.path.parent.name == "DIGITAL_TERRAIN_MODEL_MOSAIC" for c in cells)
    infos = [dd.fetch_cell(c, full=True) for c in cells]
    # Every request asked for exactly the window's pixels with nearest-neighbour sampling.
    for c, q in zip(cells, requests):
        assert q["size"] == f"{c.window[2]},{c.window[3]}"
        assert q["interpolation"] == "RSP_NearestNeighbor" and q["bboxSR"] == q["imageSR"] == "6557"
    assert all(i is None or i["res_m"] == pytest.approx(0.9144) for i in infos)
    import rasterio

    for c in cells:
        if not c.path.exists():
            continue
        with rasterio.open(c.path) as ds:
            arr = ds.read(1)
            assert ds.crs.to_epsg() == 6557 and ds.res == (3.0, 3.0)
            cols, rows = np.meshgrid(np.arange(ds.width) + 0.5, np.arange(ds.height) + 0.5)
            xs, ys = ds.transform @ (cols, rows)
            ok = np.isfinite(arr)
            # Heights are metres, and the service's no-data pixels became NaN.
            assert np.allclose(arr[ok], plane_ft(xs[ok], ys[ok]) * 0.3048, atol=1e-2)
            assert not ok[xs > x0 + 300].any()


def test_image_service_report_mode_reads_a_coarser_overview(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CELL_PX", 256)
    service, _, requests, (x0, y0) = fake_export_service(monkeypatch)
    to_ll = __import__("pyproj").Transformer.from_crs(6557, 4326, always_xy=True)
    lon, lat = to_ll.transform([x0 - 100, x0 + 100], [y0 - 100, y0 + 100])
    target = shapely.box(lon[0], lat[0], lon[1], lat[1])
    item = dd.Item("dogami-1m", "m", dd.DOGAMI_DTM_URL, "2015", target)
    with dd.open_item(item) as ds:
        cells = dd.plan_cells(item, target, tmp_path / "dem", ds)
    info = dd.fetch_cell(cells[0], full=False)
    w, h = map(int, requests[0]["size"].split(","))
    assert (w, h) == (cells[0].window[2] // dd.REPORT_DECIMATE, cells[0].window[3] // dd.REPORT_DECIMATE)
    assert info is not None and not cells[0].path.exists()


def test_sources_are_ranked_by_resolution_and_provincial_lidar_follows_hrdem():
    keys = [s.key for s in sorted(dd.SOURCES, key=lambda s: s.priority)]
    assert keys.index("lidarbc-1m") == keys.index("hrdem-2m") + 1
    assert keys.index("dogami-1m") < keys.index("usgs-ak5m")
    assert len({s.priority for s in dd.SOURCES}) == len(dd.SOURCES)
    assert dd.SOURCE_BY_KEY["dogami-1m"].z_factor == pytest.approx(0.3048)
