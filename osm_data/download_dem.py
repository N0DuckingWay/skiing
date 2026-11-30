#!/usr/bin/env python3
"""Download free elevation models (DEMs) around every ski way, at the best resolution there is.

Reads the ski ways in <data-dir>/out/ski_nature_merged.gpkg (never changed): every line,
route relation and polygon with piste:type, aerialway or landuse=winter_sports. Buffers
them, asks the USGS, NRCan, LidarBC and DOGAMI catalogs which elevation files cover that
area, and copies only the parts of each file that the area touches. Writes, under
<data-dir>:

    dem/need_area.gpkg       the area that needs elevation data (ski ways + buffer)
    dem/<source>/<file>/*.tif   pieces of the source files ("cells", 1024 x 1024 pixels
                             plus a 1-pixel overlap), in the source's own grid and CRS,
                             never resampled. Missing data, and pixels more than 40 m
                             outside the need area, are NaN.
    dem/dem_index.gpkg       one row per cell: path, source, priority, resolution,
                             vertical datum, source file and date; the geometry is the
                             part of the cell with valid data
    dem/catalog.json         cached catalog answers (re-queried with --refresh)
    dem/lidarbc_index.gpkg   slim copy of the official LidarBC DEM tile index (downloaded
                             once, about 320 MB; again with --refresh)
    dem/manifest.json        settings, sources with licences and attribution, counts
    out/dem_coverage.csv     review file: for each resort, the share of ski-way length
                             covered by each resolution

Sources, best first. A place is only fetched from a source if no better source has data
there (details and licences in SOURCES):

    1 usgs-s1m   USGS 3DEP seamless 1 m DEM (S1M)              1 m    US
    2 usgs-1m    USGS 3DEP 1 m DEMs, by lidar project           1 m    US
    3 hrdem-1m   NRCan HRDEM mosaic, 1 m                        1 m    Canada
    4 hrdem-2m   NRCan HRDEM mosaic, 2 m                        2 m    Canada
    5 lidarbc-1m LidarBC 1 m DEM tiles (GeoBC)                  1 m    British Columbia
    6 dogami-1m  DOGAMI statewide lidar bare-earth mosaic       3 ft   Oregon
    7 usgs-ak5m  USGS 3DEP Alaska 5 m IfSAR DTM                 5 m    Alaska
    8 usgs-13    USGS 3DEP 1/3 arc-second (current tiles)       ~10 m  US
    9 mrdem-30   NRCan MRDEM-30 DTM                             30 m   Canada

All are bare-earth terrain models (DTMs), free to use. The USGS, NRCan and LidarBC files
are tiled GeoTIFFs (mostly Cloud Optimized), so only the needed blocks are downloaded
(GDAL HTTP range requests). DOGAMI publishes its mosaic only as an ArcGIS image service:
each cell is one exportImage request on the service's own 3 ft grid (no resampling), and
its heights are converted from feet to metres.

Downhill runs, run areas, run routes and lifts get a wide buffer (--buffer-m, 300 m), so
that slope and aspect around them can be computed later. Other ski ways (nordic, skitour,
...) and resort outlines get a narrow one (--narrow-buffer-m, 30 m).

Typical usage example:

    python osm_data/download_dem.py --data-dir "/path/to/osm_data/data" --report
    python osm_data/download_dem.py --data-dir "/path/to/osm_data/data"

--report reads only low-resolution overviews, writes only dem_coverage.csv (approximate)
and downloads no cells. --refresh asks the catalogs again and re-downloads files whose
remote copy changed. --force re-plans even if the index is up to date; cells already on
disk are kept. Interrupted runs resume where they stopped.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import functools
import hashlib
import http.client
import json
import math
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pyproj
import shapely

from clean_features import EQUAL_AREA_CRS
from common import (
    DEFAULT_DATA_DIR,
    finish,
    human_size,
    log,
    now_iso,
    polygonal,
    read_json,
    setup_logging,
    tmp_path,
    write_json,
)
from filter_near_runs import buffer_union
from merge_features import map_link, osm_link, write_csv

# ---------------------------------------------------------------- sources


@dataclass(frozen=True)
class Source:
    """One elevation model.

    Attributes:
        key: Short name, also the folder under dem/.
        priority: Lower is better. A place uses the best source with data there.
        res_m: Nominal pixel size in metres.
        catalog: "tnm" (USGS TNM Access API), "stac" (NRCan CCMEO STAC API), "grid13"
            (the USGS 1/3 arc-second tiles, whose addresses follow from the 1° grid),
            "lidarbc" (the LidarBC tile index shapefile) or "imageserver" (an ArcGIS
            image service, read with exportImage).
        dataset: TNM dataset name, STAC collection id, or the image service URL.
        datum: Vertical datum of the heights.
        licence: Licence name.
        attribution: Credit line to show wherever the data is used.
        tnm_format: prodFormats filter for TNM queries, or None. The filter keeps TNM fast;
            the Alaska GeoTIFFs are labelled "ArcGrid" and need None.
        z_factor: Multiplies the source's heights to get metres (0.3048 for feet).
        bbox: (min lon, min lat, max lon, max lat) the source can cover, or None. Query
            cells outside it are never asked about.
    """

    key: str
    priority: int
    res_m: float
    catalog: str
    dataset: str
    datum: str
    licence: str
    attribution: str
    tnm_format: str | None = "GeoTIFF"
    z_factor: float = 1.0
    bbox: tuple | None = None


USGS_CREDIT = "U.S. Geological Survey, 3D Elevation Program"
NRCAN_CREDIT = "Contains information licensed under the Open Government Licence – Canada (Natural Resources Canada, CanElevation Series)"
LIDARBC_CREDIT = "Contains information licensed under the Open Government Licence – British Columbia (GeoBC, LidarBC)"
DOGAMI_CREDIT = "Oregon Department of Geology and Mineral Industries (DOGAMI), Oregon Lidar Consortium"
DOGAMI_DTM_URL = "https://gis.dogami.oregon.gov/arcgis/rest/services/lidar/DIGITAL_TERRAIN_MODEL_MOSAIC/ImageServer"
FOOT_M = 0.3048           # international foot, the unit of the Oregon mosaic (CRS and heights)
SOURCES = [
    Source("usgs-s1m", 1, 1.0, "tnm", "Seamless 1-m DEM (S1M)", "NAVD88", "public domain", USGS_CREDIT),
    Source("usgs-1m", 2, 1.0, "tnm", "Digital Elevation Model (DEM) 1 meter", "NAVD88", "public domain", USGS_CREDIT),
    Source("hrdem-1m", 3, 1.0, "stac", "hrdem-mosaic-1m", "CGVD2013", "Open Government Licence – Canada", NRCAN_CREDIT),
    Source("hrdem-2m", 4, 2.0, "stac", "hrdem-mosaic-2m", "CGVD2013", "Open Government Licence – Canada", NRCAN_CREDIT),
    Source("lidarbc-1m", 5, 1.0, "lidarbc", "LidarBC DEM tile index", "CGVD2013",
           "Open Government Licence – British Columbia", LIDARBC_CREDIT, bbox=(-139.1, 48.2, -114.0, 60.1)),
    Source("dogami-1m", 6, 3 * FOOT_M, "imageserver", DOGAMI_DTM_URL, "NAVD88",
           "free public data (DOGAMI states no licence)", DOGAMI_CREDIT, z_factor=FOOT_M,
           bbox=(-124.8, 41.9, -116.4, 46.3)),
    Source("usgs-ak5m", 7, 5.0, "tnm", "Alaska IFSAR 5 meter DEM", "NAVD88", "public domain", USGS_CREDIT, None),
    Source("usgs-13", 8, 10.0, "grid13", "National Elevation Dataset (NED) 1/3 arc-second", "NAVD88", "public domain",
           USGS_CREDIT),
    Source("mrdem-30", 9, 30.0, "stac", "mrdem-30", "CGVD2013", "Open Government Licence – Canada", NRCAN_CREDIT),
]
SOURCE_BY_KEY = {s.key: s for s in SOURCES}

TNM_URL = "https://tnmaccess.nationalmap.gov/api/v1/products"
# The current 1/3 arc-second tile of each 1° cell, named after its north-west corner. TNM
# lists only dated copies of these and is slow to ask about every cell, so they are
# addressed directly; a tile that doesn't exist (sea, Canada) fails to open and is skipped.
USGS_13_URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{name}/USGS_13_{name}.tif"
STAC_URL = "https://datacube.services.geo.ca/stac/api"
STAC_ASSET = "dtm"   # bare earth; the HRDEM/MRDEM items also have a "dsm" (tree tops)
USER_AGENT = "skiing-osm-data/1.0 (elevation download)"
# LidarBC: an S3-compatible bucket that anyone can list. index/ holds the tile index
# shapefile (lidar_dem_index_*.shp, one row per DEM tile with its s3Url), refreshed in
# dated index/update_<date>/ folders; the newest one is used.
LIDARBC_URL = "https://nrs.objectstore.gov.bc.ca/gdwuts"
LIDARBC_INDEX_COLUMNS = ["s3Url", "year", "spacing", "open", "oper_name", "maptile"]
LIDARBC_MAX_RES_M = 2.0   # tiles coarser than this are left to the national sources
# DOGAMI image service: pixels outside every lidar project come back as this value.
IMAGE_NODATA = -9999.0
IMAGE_FOOTPRINT_TOLERANCE_DEG = 0.0002   # project outlines are simplified this much (~20 m)

# ---------------------------------------------------------------- settings

WIDE_BUFFER_M = 300.0     # around downhill runs, run areas, run routes and lifts
NARROW_BUFFER_M = 30.0    # around other ski ways and resort outlines
CELL_PX = 1024            # cell size in source pixels (a multiple of the 512-px COG blocks)
OVERLAP_PX = 1            # extra pixels on each side, so bilinear sampling works at cell edges
VALID_BLOCK_M = 16.0      # valid-data outlines are traced on blocks this size
KEEP_MARGIN_M = 40.0      # pixels this far outside the area a cell is fetched for are kept;
                          # the rest is set to NaN, which compresses to almost nothing
REPORT_DECIMATE = 16      # --report reads overviews 16x coarser than full resolution
QUERY_GRID_DEG = 1.0      # catalog queries are made per cell of this grid
REMAINING_GRID_DEG = 0.1  # the not-yet-covered area is kept in pieces of this grid
WORKERS = 8               # parallel HTTP reads
GDAL_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "6",
    "GDAL_HTTP_RETRY_DELAY": "3",
    "GDAL_HTTP_USERAGENT": USER_AGENT,
    "VSI_CACHE": "TRUE",
}
WRITE_PROFILE = {"driver": "GTiff", "count": 1, "dtype": "float32", "nodata": float("nan"), "tiled": True,
                 "blockxsize": 512, "blockysize": 512, "compress": "deflate", "predictor": 3, "zlevel": 6}

# Ski ways: which rows of each layer, and which columns to read.
SKI_WHERE = {
    "lines": "piste_type IS NOT NULL OR aerialway IS NOT NULL",
    "multilinestrings": "piste_type IS NOT NULL",
    "multipolygons": "piste_type IS NOT NULL OR aerialway IS NOT NULL OR landuse = 'winter_sports'",
}
SKI_COLUMNS = {
    "lines": ["osm_id", "name", "piste_name", "piste_type", "aerialway"],
    "multilinestrings": ["osm_id", "name", "piste_name", "piste_type"],
    "multipolygons": ["osm_id", "osm_way_id", "name", "piste_name", "piste_type", "aerialway", "landuse"],
}
# Kinds of ski way that get the wide buffer.
WIDE_KINDS = {"run", "lift", "run_route", "run_area"}


def settings(args) -> dict:
    """Everything that decides what gets planned, for the up-to-date check.

    Args:
        args: Parsed command-line arguments.

    Returns:
        The settings as a JSON-friendly dict, including this script's md5.
    """
    return {
        "buffer_m": args.buffer_m, "narrow_buffer_m": args.narrow_buffer_m,
        "sources": [s.key for s in selected_sources(args.sources)],
        "cell_px": CELL_PX, "overlap_px": OVERLAP_PX, "valid_block_m": VALID_BLOCK_M,
        "keep_margin_m": KEEP_MARGIN_M,
        "script_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
    }


def selected_sources(keys: list[str] | None) -> list[Source]:
    """The sources to use, best first.

    Args:
        keys: Source keys from --sources, or None for all.

    Returns:
        The matching sources in priority order. Exits on an unknown key.
    """
    if not keys:
        return list(SOURCES)
    unknown = [k for k in keys if k not in SOURCE_BY_KEY]
    if unknown:
        sys.exit(f"Unknown source(s): {', '.join(unknown)}. Known: {', '.join(SOURCE_BY_KEY)}")
    return sorted((SOURCE_BY_KEY[k] for k in keys), key=lambda s: s.priority)


# ---------------------------------------------------------------- ski ways

def is_downhill(piste_type) -> bool:
    """Whether a piste:type value includes downhill ("downhill;sled" does)."""
    return isinstance(piste_type, str) and "downhill" in piste_type.replace(" ", "").split(";")


def way_kind(layer: str, row) -> str:
    """Classify one ski way.

    Args:
        layer: GeoPackage layer the row is from.
        row: The row (needs piste_type, plus aerialway and landuse where the layer has them).

    Returns:
        One of run, piste, lift (lines); run_route, route (multilinestrings); resort,
        run_area, piste_area, lift_area (multipolygons).
    """
    downhill = is_downhill(row.get("piste_type"))
    if layer == "lines":
        if isinstance(row.get("aerialway"), str):
            return "lift"
        return "run" if downhill else "piste"
    if layer == "multilinestrings":
        return "run_route" if downhill else "route"
    if row.get("landuse") == "winter_sports":
        return "resort"
    if downhill:
        return "run_area"
    return "piste_area" if isinstance(row.get("piste_type"), str) else "lift_area"


def osm_key(layer: str, osm_id, osm_way_id=None) -> str:
    """The OSM object a row stands for, written like merged_ids ("w123", "r456").

    Lines are ways. Multilinestrings are relations. A multipolygon is a relation if it
    has an osm_id, otherwise a closed way (osm_way_id).

    Args:
        layer: GeoPackage layer.
        osm_id: The row's osm_id (may be None for multipolygons).
        osm_way_id: The row's osm_way_id (multipolygons only).

    Returns:
        The key.
    """
    def clean(v):
        return None if v is None or (isinstance(v, float) and math.isnan(v)) or v == "" else str(v).split(".")[0]

    if layer == "lines":
        return "w" + clean(osm_id)
    if layer == "multilinestrings":
        return "r" + clean(osm_id)
    rid = clean(osm_id)
    return "r" + rid if rid else "w" + clean(osm_way_id)


def text(value) -> str | None:
    """A text value, or None for missing values (None, NaN, "")."""
    return value if isinstance(value, str) and value else None


def read_ski_ways(gpkg: Path) -> gpd.GeoDataFrame:
    """Read every ski way from the merged GeoPackage.

    Args:
        gpkg: Path to ski_nature_merged.gpkg.

    Returns:
        A GeoDataFrame (EPSG:4326) with columns layer, osm_key, kind, name, piste_type,
        aerialway and geometry, one row per ski way.
    """
    frames = []
    for layer, where in SKI_WHERE.items():
        df = pyogrio.read_dataframe(gpkg, layer=layer, where=where, columns=SKI_COLUMNS[layer])
        df = df[df.geometry.notna() & ~df.geometry.is_empty]
        rows = df.drop(columns="geometry").to_dict("records")
        out = gpd.GeoDataFrame({
            "layer": layer,
            "osm_key": [osm_key(layer, r.get("osm_id"), r.get("osm_way_id")) for r in rows],
            "kind": [way_kind(layer, r) for r in rows],
            "name": [text(r.get("name")) or text(r.get("piste_name")) for r in rows],
            "piste_type": [text(r.get("piste_type")) for r in rows],
            "aerialway": [text(r.get("aerialway")) for r in rows],
        }, geometry=df.geometry.values, crs=4326)
        frames.append(out)
    ways = pd.concat(frames, ignore_index=True)
    log.info("ski ways: %s", ", ".join(f"{k} {n:,}" for k, n in ways["kind"].value_counts().items()))
    return gpd.GeoDataFrame(ways, geometry="geometry", crs=4326)


def need_area(ways: gpd.GeoDataFrame, wide_m: float, narrow_m: float):
    """The area that needs elevation data: every ski way plus its buffer.

    Args:
        ways: Output of read_ski_ways.
        wide_m: Buffer for WIDE_KINDS.
        narrow_m: Buffer for the other kinds.

    Returns:
        A MultiPolygon in EPSG:4326.
    """
    wide = ways["kind"].isin(WIDE_KINDS).to_numpy()
    geoms = ways.geometry.to_numpy()
    parts = [buffer_union(geoms[wide], wide_m), buffer_union(geoms[~wide], narrow_m)]
    return polygonal(shapely.make_valid(shapely.union_all([p for p in parts if p is not None])))


def area_km2(geom) -> float:
    """Ground area of an EPSG:4326 geometry in km²."""
    if geom is None or geom.is_empty:
        return 0.0
    return float(gpd.GeoSeries([geom], crs=4326).to_crs(EQUAL_AREA_CRS).area.iloc[0]) / 1e6


# ---------------------------------------------------------------- catalogs

@dataclass
class Item:
    """One remote elevation file listed by a catalog.

    Attributes:
        source: Source key.
        item_id: Catalog id or title.
        url: HTTPS address of the GeoTIFF.
        date: Publication or acquisition date (ISO text, may be "").
        footprint: Its area in EPSG:4326 as given by the catalog (a box for USGS).
        size: File size in bytes, if known.
    """

    source: str
    item_id: str
    url: str
    date: str
    footprint: object
    size: int | None = None

    @property
    def slug(self) -> str:
        """Folder name for this file's cells: the file name without extension.

        For an image service (".../<name>/ImageServer") it is the service name.
        """
        path = Path(urllib.parse.urlparse(self.url).path)
        return path.parent.name if path.name == "ImageServer" else path.stem

    def to_json(self) -> dict:
        return {"source": self.source, "item_id": self.item_id, "url": self.url, "date": self.date,
                "footprint": shapely.to_wkt(self.footprint, rounding_precision=7), "size": self.size}

    @classmethod
    def from_json(cls, d: dict) -> "Item":
        return cls(d["source"], d["item_id"], d["url"], d["date"], shapely.from_wkt(d["footprint"]), d.get("size"))


def http_bytes(url: str, data: bytes | None = None, accept: str = "*/*", attempts: int = 6) -> bytes:
    """GET (or POST, with data) a URL, retrying with backoff.

    Args:
        url: The address.
        data: A JSON body to POST, or None for GET.
        accept: The Accept header.
        attempts: How many tries before giving up.

    Returns:
        The response body.

    Raises:
        urllib.error.URLError: If every attempt fails (or another network error).
    """
    headers = {"User-Agent": USER_AGENT, "Accept": accept}
    if data is not None:
        headers["Content-Type"] = "application/json"
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=300) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException) as e:
            if attempt == attempts - 1:
                raise
            wait = 2 ** attempt * 3
            log.info("  request failed (%s); retrying in %ds", e, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def http_json(url: str, data: bytes | None = None, attempts: int = 6) -> dict:
    """GET (or POST, with data) a URL and parse its JSON, retrying with backoff.

    Args:
        url: The address.
        data: A JSON body to POST, or None for GET.
        attempts: How many tries before giving up.

    Returns:
        The parsed JSON.

    Raises:
        urllib.error.URLError: If every attempt fails.
    """
    for attempt in range(attempts):
        try:
            return json.loads(http_bytes(url, data, "application/json", attempts))
        except json.JSONDecodeError as e:
            if attempt == attempts - 1:
                raise
            log.info("  catalog answer was not JSON (%s); retrying", e)
            time.sleep(2 ** attempt * 3)
    raise AssertionError("unreachable")


def download(url: str, dest: Path, attempts: int = 6) -> None:
    """Download a file through a .part file, retrying with backoff.

    Args:
        url: The address.
        dest: Where to save it (replaced only once complete).
        attempts: How many tries before giving up.
    """
    part = dest.with_name(dest.name + ".part")
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            part.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as e:
            if attempt == attempts - 1:
                raise
            log.info("  download of %s failed (%s); retrying", url, e)
            time.sleep(2 ** attempt * 3)


def head_etag(url: str) -> str | None:
    """The ETag of a remote file (changes when the file is replaced), or None."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.headers.get("ETag")
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 ** attempt * 2)
    return None


def tnm_items(source: Source, bbox: tuple) -> list[Item]:
    """Ask the USGS TNM Access API for a dataset's GeoTIFFs that overlap a box.

    Args:
        source: A source with catalog "tnm".
        bbox: (min lon, min lat, max lon, max lat).

    Returns:
        The GeoTIFFs found. Each tile can be listed several times (the 1/3 arc-second DEM
        lists a dated copy per update; 1 m tiles can come from several lidar projects);
        catalog() puts the newest first, so older copies only fill gaps in newer ones.
        Any .tif URL is kept, whatever the listed format.
    """
    items, offset = [], 0
    while True:
        params = {"datasets": source.dataset, "max": 500, "offset": offset,
                  "bbox": ",".join(f"{v:.6f}" for v in bbox)}
        if source.tnm_format:
            params["prodFormats"] = source.tnm_format
        query = urllib.parse.urlencode(params)
        page = http_json(f"{TNM_URL}?{query}")
        batch = page.get("items") or []
        for it in batch:
            url = it.get("downloadURL") or ""
            if not url.lower().endswith(".tif"):
                continue
            b = it.get("boundingBox") or {}
            if not b:
                continue
            items.append(Item(source.key, it.get("title") or url, url,
                              it.get("publicationDate") or "",
                              shapely.box(b["minX"], b["minY"], b["maxX"], b["maxY"]), it.get("sizeInBytes")))
        offset += len(batch)
        if not batch or offset >= int(page.get("total") or 0):
            return items


def stac_items(source: Source, bbox: tuple) -> list[Item]:
    """Search the NRCan CCMEO STAC API for a collection's items that overlap a box.

    Args:
        source: A source with catalog "stac".
        bbox: (min lon, min lat, max lon, max lat).

    Returns:
        One Item per STAC item, pointing at its bare-earth (dtm) COG.
    """
    from pystac_client import Client

    client = Client.open(STAC_URL, headers={"User-Agent": USER_AGENT})
    items = []
    for it in client.search(collections=[source.dataset], bbox=list(bbox)).items():
        asset = it.assets.get(STAC_ASSET)
        if asset is None:
            continue
        date = it.datetime.date().isoformat() if it.datetime else ""
        items.append(Item(source.key, it.id, asset.href, date, shapely.geometry.shape(it.geometry)))
    return items


def grid13_items(source: Source, cx: int, cy: int) -> list[Item]:
    """The USGS 1/3 arc-second tile of one 1° cell, addressed from its name.

    Args:
        source: The usgs-13 source.
        cx, cy: The cell's west longitude and south latitude in whole degrees.

    Returns:
        One Item (the tile may not exist; opening it then fails and it is skipped).
    """
    ns = f"n{cy + 1:02d}" if cy + 1 >= 0 else f"s{-(cy + 1):02d}"
    ew = f"w{-cx:03d}" if cx < 0 else f"e{cx:03d}"
    name = ns + ew
    # Tiles overlap their neighbours by 6 pixels (0.0005°).
    foot = shapely.box(cx - 0.0006, cy - 0.0006, cx + 1.0006, cy + 1.0006)
    return [Item(source.key, name, USGS_13_URL.format(name=name), "current", foot)]


# ---------------------------------------------------------------- LidarBC

def s3_list(bucket_url: str, prefix: str) -> tuple[list[str], list[tuple[str, int]]]:
    """List one level of a public S3-compatible bucket.

    Args:
        bucket_url: The bucket's address (no trailing slash).
        prefix: Folder to list, ending in "/".

    Returns:
        (folders, files): sub-folder prefixes, and (key, size) per file directly in it.
    """
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    folders, files, token = [], [], None
    while True:
        params = {"list-type": 2, "prefix": prefix, "delimiter": "/", "max-keys": 1000}
        if token:
            params["continuation-token"] = token
        url = f"{bucket_url}?{urllib.parse.urlencode(params)}"
        for attempt in range(4):
            try:
                root = ET.fromstring(http_bytes(url, accept="application/xml"))
                break
            except ET.ParseError:   # a body cut off mid-transfer
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt * 3)
        folders += [p.text for p in root.iterfind("s3:CommonPrefixes/s3:Prefix", ns)]
        files += [(c.findtext("s3:Key", namespaces=ns), int(c.findtext("s3:Size", "0", ns)))
                  for c in root.iterfind("s3:Contents", ns)]
        token = root.findtext("s3:NextContinuationToken", namespaces=ns)
        if root.findtext("s3:IsTruncated", namespaces=ns) != "true" or not token:
            return folders, files


def newest_index_folder(folders: list[str]) -> str:
    """The newest index/update_<date>/ folder, or index/ itself if there is none.

    Folder names mix separators (update_2025-06-30, update_2025_07_14, update_2023_02-22).

    Args:
        folders: Sub-folders of index/.

    Returns:
        The folder prefix to read the tile index from.
    """
    dated = []
    for f in folders:
        m = re.search(r"update_(\d{4})\D?(\d{2})\D?(\d{2})/?$", f)
        if m:
            dated.append(("".join(m.groups()), f))
    return max(dated)[1] if dated else "index/"


def spacing_m(text_value) -> float | None:
    """Pixel size from the index's spacing field ("1 metre", "0.5 m", "2 metres")."""
    m = re.match(r"\s*(\d+(?:\.\d+)?)", str(text_value or ""))
    return float(m.group(1)) if m else None


def tile_date(url: str, year) -> str:
    """Acquisition date of a LidarBC tile, from its file name, else its year.

    Newer names carry it after the UTM zone ("..._utm11_20241008_20250813.tif"); older
    ones only a processing date ("..._utm10_170601.tif"), so the index's year is used.

    Args:
        url: The tile's address.
        year: The index's year field.

    Returns:
        "YYYY-MM-DD", or "YYYY" (or "" if neither is known).
    """
    m = re.search(r"_utm\d+_((?:19|20)\d{2})(\d{2})(\d{2})(?:_|\.)", url)
    if m and 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(3)) <= 31:
        return "-".join(m.groups())
    try:
        return str(int(float(year)))
    except (TypeError, ValueError):
        return ""


def load_lidarbc_index(path: Path, refresh: bool) -> gpd.GeoDataFrame:
    """The LidarBC DEM tile index, from a local slim copy (downloaded when missing).

    The official index is a shapefile in BC Albers whose .dbf is about 300 MB (wide text
    columns); it is downloaded once, reduced to the columns needed, saved as a small
    GeoPackage in EPSG:4326 and deleted.

    Args:
        path: The local copy (dem/lidarbc_index.gpkg).
        refresh: Download it again even if the local copy exists.

    Returns:
        One row per DEM tile: url, date, res_m, open (True if released under the open
        licence), project, tile and geometry (the tile footprint).
    """
    if path.exists() and not refresh:
        return pyogrio.read_dataframe(path)
    folders, _ = s3_list(LIDARBC_URL, "index/")
    folder = newest_index_folder(folders)
    _, files = s3_list(LIDARBC_URL, folder)
    shp = next((k for k, _ in files if re.search(r"/lidar_dem_index_[^/]*\.shp$", k)), None)
    if shp is None:
        raise RuntimeError(f"no lidar_dem_index_*.shp in {LIDARBC_URL}/{folder}")
    stem = shp[:-4]
    sizes = dict(files)
    work = path.parent / "tmp_lidarbc_index"
    work.mkdir(parents=True, exist_ok=True)
    total = sum(sizes.get(stem + ext, 0) for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"))
    log.info("downloading the LidarBC tile index %s (%s)", shp, human_size(total))
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        if stem + ext in sizes:
            download(f"{LIDARBC_URL}/{stem}{ext}", work / ("index" + ext))
    raw = pyogrio.read_dataframe(work / "index.shp", columns=LIDARBC_INDEX_COLUMNS)
    raw = raw[raw.geometry.notna()].to_crs(4326)
    # A few old addresses hold literal spaces; percent-encode everything but the scheme.
    urls = [urllib.parse.quote(str(u).strip(), safe=":/") for u in raw["s3Url"]]
    frame = gpd.GeoDataFrame({
        "url": urls,
        "date": [tile_date(u, y) for u, y in zip(urls, raw["year"])],
        "res_m": [spacing_m(s) for s in raw["spacing"]],
        "open": [str(o).strip() == "1" for o in raw["open"]],
        "project": [text(str(p).strip()) for p in raw["oper_name"]],
        "tile": [text(str(t).strip()) for t in raw["maptile"]],
        "index_folder": folder,
    }, geometry=raw.geometry.values, crs=4326)
    frame = frame[frame["url"].str.lower().str.endswith(".tif")]
    tmp = tmp_path(path)
    tmp.unlink(missing_ok=True)
    pyogrio.write_dataframe(frame, tmp, layer="tiles")
    finish(tmp, path)
    shutil.rmtree(work)
    log.info("LidarBC index: %d DEM tiles (%d openly licensed)", len(frame), int(frame["open"].sum()))
    return pyogrio.read_dataframe(path)


def lidarbc_items(source: Source, bbox: tuple, index: gpd.GeoDataFrame) -> list[Item]:
    """The LidarBC DEM tiles that overlap a box.

    Only tiles released under the open licence (index field open = 1) and no coarser than
    LIDARBC_MAX_RES_M are kept; tiles whose spacing the index leaves blank are kept too
    (each cell's real pixel size is measured from the file). Projects overlap; catalog()
    puts the newest first.

    Args:
        source: The lidarbc-1m source.
        bbox: (min lon, min lat, max lon, max lat).
        index: Output of load_lidarbc_index.

    Returns:
        One Item per tile, pointing at its GeoTIFF on the objectstore.
    """
    hits = index.sindex.query(shapely.box(*bbox), predicate="intersects")
    rows = index.iloc[np.sort(hits)]
    rows = rows[rows["open"].astype(bool) & (rows["res_m"].fillna(0) <= LIDARBC_MAX_RES_M)]
    return [Item(source.key, r.tile or Path(r.url).stem, r.url, r.date or "", r.geometry)
            for r in rows.itertuples()]


# ---------------------------------------------------------------- ArcGIS image services

def esri_polygon(geom: dict):
    """An Esri JSON polygon as a shapely geometry.

    Esri rings are clockwise for outer boundaries and counter-clockwise for holes.

    Args:
        geom: {"rings": [[[x, y], ...], ...]}.

    Returns:
        A (Multi)Polygon, or None if it has no area.
    """
    outer, holes = [], []
    for ring in geom.get("rings") or []:
        if len(ring) < 4:
            continue
        lr = shapely.LinearRing([p[:2] for p in ring])
        (holes if lr.is_ccw else outer).append(shapely.Polygon(lr))
    if not outer:
        return None
    shape = shapely.union_all(shapely.make_valid(np.array(outer, dtype=object)))
    if holes:
        shape = shapely.difference(shape, shapely.union_all(shapely.make_valid(np.array(holes, dtype=object))))
    return polygonal(shape)


def imageserver_items(source: Source, bbox: tuple) -> list[Item]:
    """The lidar projects of an image service mosaic that overlap a box, as one Item.

    The service is read as a whole (exportImage), so it is one "file"; its footprint is
    the union of the projects' outlines. Every query cell returns this same Item with the
    footprint of its own projects; catalog() joins them.

    Args:
        source: A source with catalog "imageserver" (dataset = the service URL).
        bbox: (min lon, min lat, max lon, max lat).

    Returns:
        [Item], or [] if no project overlaps the box.
    """
    shapes, years, offset = [], [], 0
    while True:
        params = {"f": "json", "where": "Category=1", "geometry": ",".join(f"{v:.6f}" for v in bbox),
                  "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
                  "spatialRel": "esriSpatialRelIntersects", "outFields": "Name,ZOrder", "returnGeometry": "true",
                  "maxAllowableOffset": IMAGE_FOOTPRINT_TOLERANCE_DEG, "resultOffset": offset}
        page = http_json(f"{source.dataset}/query?{urllib.parse.urlencode(params)}")
        if "error" in page:
            raise RuntimeError(f"{source.dataset} query failed: {page['error']}")
        feats = page.get("features") or []
        for f in feats:
            shape = esri_polygon(f.get("geometry") or {})
            if shape is not None:
                shapes.append(shape)
                z = (f.get("attributes") or {}).get("ZOrder")
                if isinstance(z, (int, float)) and 1900 < z < 2100:
                    years.append(int(z))
        offset += len(feats)
        if not feats or not page.get("exceededTransferLimit"):
            break
    if not shapes:
        return []
    name = Path(urllib.parse.urlparse(source.dataset).path).parent.name
    return [Item(source.key, name, source.dataset, str(max(years)) if years else "", shapely.union_all(shapes))]


@dataclass
class ImageService:
    """An ArcGIS image service, read like a (huge) rasterio dataset.

    Only what plan_cells and fetch_cell use is provided: crs, transform, width, height,
    nodata, window_transform() and read(). read() asks exportImage for exactly the
    window's pixels on the service's own grid, with nearest-neighbour sampling, so the
    values are the mosaic's own.

    Attributes:
        url: The ImageServer address.
        crs: Its CRS (rasterio CRS).
        epsg: The CRS's EPSG code, for the requests.
        transform: Affine transform of its pixel grid.
        width, height: Size of the pixel grid.
        nodata: The value requested for pixels without data.
    """

    url: str
    crs: object
    epsg: int
    transform: object
    width: int
    height: int
    nodata: float = IMAGE_NODATA

    def window_transform(self, window):
        from rasterio.windows import transform as window_transform

        return window_transform(window, self.transform)

    def read(self, band: int = 1, window=None, out_shape=None, resampling=None) -> np.ndarray:
        """Pixels of one window, optionally at a coarser out_shape (rows, cols)."""
        import rasterio
        from rasterio.windows import bounds as window_bounds

        h, w = out_shape or (int(window.height), int(window.width))
        x0, y0, x1, y1 = window_bounds(window, self.transform)
        params = {"bbox": f"{x0!r},{y0!r},{x1!r},{y1!r}", "bboxSR": self.epsg, "imageSR": self.epsg,
                  "size": f"{w},{h}", "format": "tiff", "pixelType": "F32", "noData": self.nodata,
                  "noDataInterpretation": "esriNoDataMatchAny", "interpolation": "RSP_NearestNeighbor",
                  "compression": "LZ77", "f": "image"}
        data = http_bytes(f"{self.url}/exportImage?{urllib.parse.urlencode(params)}", accept="image/tiff")
        try:
            with rasterio.MemoryFile(data) as mem, mem.open() as ds:
                arr = ds.read(band)
        except rasterio.errors.RasterioIOError:
            raise RuntimeError(f"exportImage did not return a GeoTIFF: {data[:300]!r}") from None
        if arr.shape != (h, w):
            raise RuntimeError(f"exportImage returned {arr.shape}, asked for {(h, w)}")
        return arr


@functools.lru_cache(maxsize=None)
def image_service(url: str) -> ImageService:
    """Open an ArcGIS image service: its CRS and pixel grid, from the service description.

    Args:
        url: The ImageServer address.

    Returns:
        An ImageService.
    """
    from affine import Affine
    from rasterio.crs import CRS

    info = http_json(f"{url}?f=json")
    sr, e = info["spatialReference"], info["extent"]
    epsg = int(sr.get("latestWkid") or sr["wkid"])
    px, py = float(info["pixelSizeX"]), float(info["pixelSizeY"])
    width = round((e["xmax"] - e["xmin"]) / px)
    height = round((e["ymax"] - e["ymin"]) / py)
    return ImageService(url, CRS.from_epsg(epsg), epsg, Affine(px, 0, e["xmin"], 0, -py, e["ymax"]), width, height)


@contextlib.contextmanager
def open_item(item: Item):
    """Open a catalog item for reading: a rasterio dataset, or an ImageService.

    Args:
        item: The remote file (or service).

    Yields:
        An object with crs, transform, width, height, nodata, window_transform() and read().
    """
    if SOURCE_BY_KEY[item.source].catalog == "imageserver":
        yield image_service(item.url)
        return
    import rasterio

    with rasterio.Env(**GDAL_OPTIONS), rasterio.open(item.url) as ds:
        yield ds


def query_cells(need) -> list[tuple[int, int, tuple]]:
    """The catalog query grid cells that the need area touches.

    Args:
        need: The need area (EPSG:4326).

    Returns:
        (column, row, bbox) per cell, bbox clipped to the need area inside the cell.
    """
    out = []
    parts = shapely.get_parts(need)
    tree = shapely.STRtree(parts)
    x0, y0, x1, y1 = need.bounds
    for cx in range(math.floor(x0 / QUERY_GRID_DEG), math.ceil(x1 / QUERY_GRID_DEG)):
        for cy in range(math.floor(y0 / QUERY_GRID_DEG), math.ceil(y1 / QUERY_GRID_DEG)):
            cell = shapely.box(cx * QUERY_GRID_DEG, cy * QUERY_GRID_DEG, (cx + 1) * QUERY_GRID_DEG,
                               (cy + 1) * QUERY_GRID_DEG)
            hits = tree.query(cell, predicate="intersects")
            if len(hits):
                clip = shapely.union_all(shapely.intersection(parts[hits], cell))
                if not clip.is_empty:
                    out.append((cx, cy, clip.bounds))
    return out


class Catalog:
    """The remote files of each source, asked for per 1° query cell and cached.

    Answers are kept in catalog.json by source and query cell, so a cell is only asked
    about once (until refresh). Sources are asked only about the area that better
    sources left uncovered, which keeps the slow coarse-data queries few.

    Args:
        path: Path of catalog.json. The LidarBC tile index is kept beside it.
        refresh: Ignore the cached answers (and the LidarBC index) and ask again.
    """

    def __init__(self, path: Path, refresh: bool):
        self.path = path
        self.refresh = refresh
        self.cache = {} if refresh else (read_json(path) or {}).get("cells", {})
        self._lidarbc = None

    def save(self) -> None:
        write_json(self.path, {"queried": now_iso(), "cells": self.cache})

    def lidarbc_index(self) -> gpd.GeoDataFrame:
        """The LidarBC tile index, loaded (or downloaded) on first use."""
        if self._lidarbc is None:
            self._lidarbc = load_lidarbc_index(self.path.parent / "lidarbc_index.gpkg", self.refresh)
        return self._lidarbc

    def items(self, src: Source, area) -> list[Item]:
        """The files of one source that overlap an area.

        An item listed by several query cells (an image service) gets the union of the
        footprints and the newest of the dates.

        Args:
            src: The source.
            area: Area to cover (EPSG:4326).

        Returns:
            The files, newest first.
        """
        fetch = {"tnm": tnm_items, "stac": stac_items, "imageserver": imageserver_items,
                 "lidarbc": lambda s, b: lidarbc_items(s, b, self.lidarbc_index())}.get(src.catalog)
        found: dict[str, Item] = {}

        def add(it: Item) -> None:
            seen = found.get(it.url)
            if seen is None:
                found[it.url] = it
            elif not seen.footprint.equals(it.footprint):
                seen.footprint = shapely.union_all([seen.footprint, it.footprint])
                seen.date = max(seen.date, it.date)

        asked = 0
        query_area = area if src.bbox is None else polygonal(shapely.intersection(area, shapely.box(*src.bbox)))
        for cx, cy, bbox in query_cells(query_area) if query_area is not None else []:
            if src.catalog == "grid13":
                for it in grid13_items(src, cx, cy):
                    add(it)
                continue
            key = f"{src.key}|{cx},{cy}"
            if key not in self.cache:
                self.cache[key] = [it.to_json() for it in fetch(src, bbox)]
                asked += 1
                if asked % 25 == 0:
                    self.save()
            for d in self.cache[key]:
                add(Item.from_json(d))
        self.save()
        shapely.prepare(area)
        items = [it for it in found.values() if shapely.intersects(area, it.footprint)]
        items.sort(key=lambda it: (it.date, it.url), reverse=True)
        log.info("catalog %-10s %5d files overlap what is left (%d new queries)", src.key, len(items), asked)
        return items


# ---------------------------------------------------------------- remaining area

class Remaining:
    """The part of the need area that no better source has covered yet.

    Kept as pieces of a fixed REMAINING_GRID_DEG grid, so covering one file's area only
    touches the few pieces under it.
    """

    def __init__(self, need):
        x0, y0, x1, y1 = need.bounds
        g = REMAINING_GRID_DEG
        boxes = [shapely.box(cx * g, cy * g, (cx + 1) * g, (cy + 1) * g)
                 for cx in range(math.floor(x0 / g), math.ceil(x1 / g))
                 for cy in range(math.floor(y0 / g), math.ceil(y1 / g))]
        boxes = np.array(boxes, dtype=object)
        parts = shapely.get_parts(need)
        tree = shapely.STRtree(parts)
        keep, pieces = [], []
        for b in boxes:
            hits = tree.query(b, predicate="intersects")
            if len(hits):
                piece = shapely.union_all(shapely.intersection(parts[hits], b))
                if not piece.is_empty:
                    keep.append(b)
                    pieces.append(piece)
        self.boxes = np.array(keep, dtype=object)
        self.pieces = np.array(pieces, dtype=object)
        self.tree = shapely.STRtree(self.boxes)

    def within(self, footprint):
        """What is left inside a footprint (EPSG:4326), or None if nothing."""
        idx = self.tree.query(footprint, predicate="intersects")
        if not len(idx):
            return None
        part = shapely.union_all(shapely.intersection(self.pieces[idx], footprint))
        return None if part.is_empty else part

    def cover(self, covered) -> None:
        """Remove a covered area (EPSG:4326) from what is left."""
        if covered is None or covered.is_empty:
            return
        for i in self.tree.query(covered, predicate="intersects"):
            if not self.pieces[i].is_empty:
                self.pieces[i] = shapely.make_valid(shapely.difference(self.pieces[i], covered))

    def total(self):
        """Everything still left, as one geometry."""
        return shapely.union_all(self.pieces)


# ---------------------------------------------------------------- cells

@dataclass
class Cell:
    """One piece of a remote file to fetch.

    Attributes:
        item: The remote file.
        col, row: Cell position in the file's CELL_PX grid.
        window: (col_off, row_off, width, height) in pixels, including the overlap.
        path: Local file path.
        keep: The area this cell is fetched for, in the file's CRS, plus KEEP_MARGIN_M.
            Pixels outside it are set to NaN before saving.
    """

    item: Item
    col: int
    row: int
    window: tuple
    path: Path
    keep: object = None


def transformer(src_crs, dst_crs) -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)


def reproject(geom, t: pyproj.Transformer):
    """Reproject a shapely geometry with a pyproj Transformer (x, y order)."""
    return shapely.transform(geom, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))


def plan_cells(item: Item, target, dem_dir: Path, ds) -> list[Cell]:
    """The cells of one remote file that overlap a target area.

    Args:
        item: The remote file.
        target: Area to cover (EPSG:4326).
        dem_dir: The dem/ folder.
        ds: The open remote file (rasterio dataset).

    Returns:
        The cells, each a window of at most CELL_PX + 2 * OVERLAP_PX pixels a side. Cell
        files are named after their window, so a change of CELL_PX never reuses a file
        cut differently.
    """
    geom = reproject(shapely.segmentize(target, 0.002), transformer(4326, ds.crs))
    margin = KEEP_MARGIN_M / pixel_size_m(ds) * abs(ds.transform.a)   # metres -> CRS units
    keep = shapely.buffer(geom, margin, quad_segs=4)
    shapely.prepare(geom)
    inv = ~ds.transform
    xs, ys = shapely.get_coordinates(shapely.envelope(geom)).T
    cols, rows = inv @ (xs, ys)
    c0, c1 = max(0, math.floor(min(cols) / CELL_PX)), min(math.ceil(ds.width / CELL_PX), math.ceil(max(cols) / CELL_PX))
    r0, r1 = max(0, math.floor(min(rows) / CELL_PX)), min(math.ceil(ds.height / CELL_PX), math.ceil(max(rows) / CELL_PX))
    cells = []
    for cc in range(c0, c1):
        for rr in range(r0, r1):
            x_a, y_a = ds.transform @ (cc * CELL_PX, rr * CELL_PX)
            x_b, y_b = ds.transform @ (min((cc + 1) * CELL_PX, ds.width), min((rr + 1) * CELL_PX, ds.height))
            if not geom.intersects(shapely.box(min(x_a, x_b), min(y_a, y_b), max(x_a, x_b), max(y_a, y_b))):
                continue
            col_off = max(0, cc * CELL_PX - OVERLAP_PX)
            row_off = max(0, rr * CELL_PX - OVERLAP_PX)
            width = min(ds.width, (cc + 1) * CELL_PX + OVERLAP_PX) - col_off
            height = min(ds.height, (rr + 1) * CELL_PX + OVERLAP_PX) - row_off
            path = dem_dir / item.source / item.slug / f"x{col_off}_y{row_off}_{width}x{height}.tif"
            x_c, y_c = ds.transform @ (col_off, row_off)
            x_d, y_d = ds.transform @ (col_off + width, row_off + height)
            box = shapely.box(min(x_c, x_d), min(y_c, y_d), max(x_c, x_d), max(y_c, y_d))
            cells.append(Cell(item, cc, rr, (col_off, row_off, width, height), path,
                              shapely.intersection(keep, box)))
    return cells


def pixel_size_m(ds) -> float:
    """Pixel size of a raster in metres (converted from degrees or feet as needed)."""
    size = abs(ds.transform.a)
    if ds.crs.is_geographic:
        lat = ds.transform.f + ds.transform.e * ds.height / 2
        size *= 111_320 * math.cos(math.radians(lat))
    else:
        size *= ds.crs.linear_units_factor[1]
    return size


def valid_outline(mask: np.ndarray, transform, crs, block: int):
    """Trace where a raster has data, as a polygon in EPSG:4326.

    The mask is reduced to blocks of block x block pixels first; a block counts only if
    every pixel in it is valid, so the outline never claims data that isn't there.

    Args:
        mask: True where the pixel has data.
        transform: Affine transform of the mask's pixels.
        crs: The raster's CRS.
        block: Block size in pixels (1 keeps full detail).

    Returns:
        A MultiPolygon in EPSG:4326, or None if no block is fully valid.
    """
    import rasterio.features
    from affine import Affine

    if block > 1:
        h, w = mask.shape
        hp, wp = -(-h // block) * block, -(-w // block) * block
        padded = np.zeros((hp, wp), dtype=bool)
        padded[:h, :w] = mask
        mask = padded.reshape(hp // block, block, wp // block, block).all(axis=(1, 3))
        transform = transform @ Affine.scale(block)
    if not mask.any():
        return None
    shapes = [shapely.geometry.shape(g) for g, _ in
              rasterio.features.shapes(mask.astype(np.uint8), mask=mask, transform=transform)]
    outline = shapely.union_all(shapes)
    outline = reproject(shapely.segmentize(outline, abs(transform.a) * 8), transformer(crs, 4326))
    return polygonal(shapely.make_valid(outline))


def cell_outline(mask: np.ndarray, transform, crs, block: int):
    """A cell's valid-data outline: on blocks, or pixel by pixel if no block is all valid.

    A cell with only scattered valid pixels still gets an outline, so every row of
    dem_index.gpkg has a geometry.

    Args:
        mask: True where the pixel has data (at least one is True).
        transform, crs, block: As for valid_outline.

    Returns:
        A MultiPolygon in EPSG:4326.
    """
    return valid_outline(mask, transform, crs, block) or valid_outline(mask, transform, crs, 1)


def fetch_cell(cell: Cell, full: bool) -> dict | None:
    """Read one cell from its remote file; in full mode also save it.

    Args:
        cell: What to read.
        full: Save the full-resolution cell (True), or read a REPORT_DECIMATE times
            coarser overview just to see where there is data (False).

    Returns:
        A dict describing the cell (valid outline, size, CRS, transform), or None if the
        cell has no data at all.
    """
    import rasterio
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    col_off, row_off, width, height = cell.window
    window = Window(col_off, row_off, width, height)
    with open_item(cell.item) as ds:
        res = pixel_size_m(ds)
        win_transform = ds.window_transform(window)
        nodata = ds.nodata
        if full:
            arr = ds.read(1, window=window).astype(np.float32)
        else:
            shape = (max(1, height // REPORT_DECIMATE), max(1, width // REPORT_DECIMATE))
            arr = ds.read(1, window=window, out_shape=shape, resampling=Resampling.nearest).astype(np.float32)
            win_transform = win_transform @ Affine.scale(width / shape[1], height / shape[0])
        crs = ds.crs
    bad = ~np.isfinite(arr) | (arr < -1e4)
    if nodata is not None and np.isfinite(nodata):
        bad |= arr == nodata
    arr *= SOURCE_BY_KEY[cell.item.source].z_factor
    if cell.keep is not None and not cell.keep.is_empty:
        import rasterio.features
        bad |= rasterio.features.geometry_mask([cell.keep], arr.shape, win_transform, all_touched=True)
    arr[bad] = np.nan
    if bad.all():
        return None
    block = max(1, round(VALID_BLOCK_M / res)) if full else 1
    outline = cell_outline(~bad, win_transform, crs, block)
    if full:
        cell.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tmp_path(cell.path)
        with rasterio.open(tmp, "w", width=width, height=height, crs=crs, transform=win_transform,
                           **WRITE_PROFILE) as out:
            out.write(arr, 1)
        tmp.replace(cell.path)
    return {"outline": outline, "res_m": res, "crs": crs.to_string(), "width": width, "height": height,
            "transform": list(win_transform)[:6]}


def describe_local(path: Path) -> dict | None:
    """Describe a cell that is already on disk, like fetch_cell does.

    Args:
        path: The cell's GeoTIFF.

    Returns:
        The same dict as fetch_cell, or None if the file has no data.
    """
    import rasterio

    with rasterio.open(path) as ds:
        arr = ds.read(1)
        res = pixel_size_m(ds)
        mask = np.isfinite(arr)
        if not mask.any():
            return None
        outline = cell_outline(mask, ds.transform, ds.crs, max(1, round(VALID_BLOCK_M / res)))
        return {"outline": outline, "res_m": res, "crs": ds.crs.to_string(), "width": ds.width,
                "height": ds.height, "transform": list(ds.transform)[:6]}


def bbox_4326(info: dict):
    """The footprint of a cell (from its transform and size) as a polygon in EPSG:4326."""
    from affine import Affine

    t = Affine(*info["transform"])
    corners = [t @ (0, 0), t @ (info["width"], 0), t @ (info["width"], info["height"]), t @ (0, info["height"])]
    box = shapely.segmentize(shapely.Polygon(corners), abs(t.a) * 128)
    return reproject(box, transformer(info["crs"], 4326))


# ---------------------------------------------------------------- planning and fetching

def run_sources(sources: list[Source], catalog: "Catalog", need, dem_dir: Path, full: bool,
                refresh: bool, previous: dict) -> tuple[list[dict], dict]:
    """Fetch (or, in report mode, inspect) the cells of every source, best source first.

    For each source in priority order and each of its files (newest first), only the
    cells that overlap the area no better file has covered are fetched. Cells already on
    disk are reused; cells found empty before are skipped (both are re-checked when a
    file's ETag changed, with refresh).

    Args:
        sources: Sources, best first.
        catalog: Where to look up each source's files.
        need: The need area (EPSG:4326).
        dem_dir: The dem/ folder.
        full: Download cells (True) or only inspect overviews (False, --report).
        refresh: Check each used file's ETag and re-fetch changed files.
        previous: The previous manifest ({} if none), for remembered ETags and empty cells.

    Returns:
        (rows, state): one dict per cell with data (for dem_index.gpkg), and state to
        save in the manifest (ETags, empty cells, per-source counts, what was left
        uncovered).
    """
    remaining = Remaining(need)
    etags = dict(previous.get("etags", {}))
    empty = set(previous.get("empty_cells", [])) if full else set()
    need_hash = hashlib.md5(shapely.to_wkb(need)).hexdigest()
    if full and previous.get("need_hash") not in (None, need_hash):
        # Cells are masked to the area they were fetched for, so a new need area means
        # fetching them again.
        n, size = remove_stale(dem_dir, sources, set())
        empty = set()
        log.info("need area changed: removed %d cells (%s) to fetch again", n, human_size(size))
    rows, per_source = [], {}
    import rasterio

    for src in sources:
        n_cells = n_new = n_bytes = 0
        left = remaining.total()
        if left.is_empty:
            log.info("%s: not needed, better sources cover everything", src.key)
            continue
        for item in catalog.items(src, left):
            target = remaining.within(item.footprint)
            if target is None:
                continue
            try:
                with open_item(item) as ds:
                    cells = plan_cells(item, target, dem_dir, ds)
            except (rasterio.errors.RasterioIOError, urllib.error.URLError) as e:
                log.warning("  skipping %s: %s", item.url, e)
                continue
            if not cells:
                continue
            if full and (refresh or item.url not in etags):
                # An image service has no ETag; the year of its newest project stands in.
                tag = f"newest-project:{item.date}" if src.catalog == "imageserver" else head_etag(item.url)
                if item.url in etags and tag and tag != etags[item.url]:
                    log.info("  %s changed remotely; fetching its cells again", item.slug)
                    for c in cells:
                        c.path.unlink(missing_ok=True)
                        empty.discard(str(c.path.relative_to(dem_dir)))
                if tag:
                    etags[item.url] = tag
            todo = [c for c in cells if str(c.path.relative_to(dem_dir)) not in empty]

            def one(c: Cell):
                if full and c.path.exists():
                    return c, describe_local(c.path), False
                return c, fetch_cell(c, full), True

            covered = []
            with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
                for c, info, fetched in pool.map(one, todo):
                    rel = str(c.path.relative_to(dem_dir))
                    if info is None:
                        empty.add(rel)
                        continue
                    n_cells += 1
                    if fetched and full:
                        n_new += 1
                        n_bytes += c.path.stat().st_size
                    if info["outline"] is not None:
                        covered.append(info["outline"])
                    rows.append({"path": rel, "source": src.key, "priority": src.priority, "res_m": info["res_m"],
                                 "datum": src.datum, "item_id": item.item_id, "url": item.url,
                                 "item_date": item.date, "etag": etags.get(item.url), "crs": info["crs"],
                                 "width": info["width"], "height": info["height"],
                                 "transform": json.dumps(info["transform"]),
                                 "bbox": bbox_4326(info), "geometry": info["outline"]})
            if covered:
                remaining.cover(shapely.union_all(covered))
            log.info("  %-10s %-45s %3d cells", src.key, item.slug[:45], len(todo))
        per_source[src.key] = {"cells": n_cells, "fetched_now": n_new, "fetched_bytes": n_bytes}
        log.info("%s: %d cells with data (%d fetched now, %s)", src.key, n_cells, n_new, human_size(n_bytes))
    left = remaining.total()
    state = {"need_hash": need_hash, "etags": etags, "empty_cells": sorted(empty), "per_source": per_source,
             "uncovered_km2": round(area_km2(left), 3)}
    return rows, state


# ---------------------------------------------------------------- coverage report

def resort_of(ways: gpd.GeoDataFrame) -> tuple[np.ndarray, gpd.GeoDataFrame]:
    """Assign every ski way to the resort outline it overlaps.

    Args:
        ways: Output of read_ski_ways.

    Returns:
        (index, resorts): for each way the row number of its resort in `resorts` (-1 if
        none), and the resort rows (kind == "resort").
    """
    resorts = ways[ways["kind"] == "resort"].reset_index(drop=True)
    tree = shapely.STRtree(resorts.geometry.to_numpy())
    idx = np.full(len(ways), -1)
    w, r = tree.query(ways.geometry.to_numpy(), predicate="intersects")
    # The first resort found wins; nested or overlapping resort outlines are rare.
    first = pd.Series(r, index=w).groupby(level=0).first()
    idx[first.index.to_numpy()] = first.to_numpy()
    is_resort = (ways["kind"] == "resort").to_numpy()
    idx[is_resort] = np.arange(is_resort.sum())
    return idx, resorts


RES_CLASSES = [(1.5, "1m"), (3, "2m"), (7, "5m"), (15, "10m"), (math.inf, "30m")]


def res_class(res_m: float) -> str:
    """Name of the resolution class a pixel size falls in (1m, 2m, 5m, 10m, 30m)."""
    return next(name for limit, name in RES_CLASSES if res_m < limit)


def coverage_rows(ways: gpd.GeoDataFrame, index_rows: list[dict], approximate: bool) -> list[dict]:
    """Build dem_coverage.csv: per resort, the share of ski-way length at each resolution.

    Each line is sampled every ~10 m; each sample counts for the best source whose valid
    area contains it. Polygons count by their outline.

    Args:
        ways: Output of read_ski_ways.
        index_rows: Cells with data (rows from run_sources).
        approximate: Mark the rows as approximate (--report).

    Returns:
        One row per resort, plus one for ways outside every resort outline.
    """
    idx, resorts = resort_of(ways)
    lines = shapely.boundary(ways.geometry.to_numpy())
    lines = np.where(np.isin(ways["kind"], ["resort", "run_area", "piste_area", "lift_area"]), lines,
                     ways.geometry.to_numpy())
    dense = shapely.segmentize(lines, 0.0001)
    coords, which = shapely.get_coordinates(dense, return_index=True)
    # Each sample stands for an equal share of its way's ground length.
    geod = pyproj.Geod(ellps="WGS84")
    length_m = np.array([geod.geometry_length(g) for g in lines])
    weight = length_m[which] / np.bincount(which, minlength=len(lines))[which]
    best = np.full(len(coords), "", dtype=object)
    by_class = {}
    for r in index_rows:
        if r["geometry"] is not None:
            by_class.setdefault((r["priority"], r["res_m"]), []).append(r["geometry"])
    todo = np.ones(len(coords), dtype=bool)
    for (prio, res), geoms in sorted(by_class.items()):
        area = shapely.union_all(geoms)
        shapely.prepare(area)
        hit = todo.copy()
        hit[todo] = shapely.contains_xy(area, coords[todo, 0], coords[todo, 1])
        best[hit] = res_class(res)
        todo &= ~hit
    best[todo] = "none"
    frame = pd.DataFrame({"resort": idx[which], "cls": best, "way": which, "w": weight})
    out = []
    names = [*RES_CLASSES, (None, "none")]
    for r, g in frame.groupby("resort"):
        counts = g.groupby("cls")["w"].sum()
        n = max(g["w"].sum(), 1e-9)
        if r >= 0:
            row = resorts.iloc[r]
            key = row["osm_key"]
            head = {"resort": text(row["name"]) or "(unnamed resort)", "osm_link": osm_link(
                "relation" if key[0] == "r" else "way", int(key[1:])), "map_link": map_link(row.geometry)}
        else:
            head = {"resort": "(outside resort outlines)", "osm_link": "", "map_link": ""}
        out.append({**head, "ski_ways": g["way"].nunique(), "length_km": round(n / 1000, 1),
                    **{f"pct_{name}": round(100 * counts.get(name, 0) / n, 1) for _, name in names},
                    "approximate": "yes" if approximate else ""})
    out.sort(key=lambda d: (d["resort"].startswith("("), -d["pct_none"], -d["pct_30m"], -d["pct_10m"], d["resort"]))
    return out


# ---------------------------------------------------------------- outputs

def write_index(path: Path, rows: list[dict]) -> None:
    """Write dem_index.gpkg (layer "tiles") through a temporary file.

    Args:
        path: Where to write.
        rows: Cells with data, from run_sources.
    """
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)
    bbox = gpd.GeoSeries(frame.pop("bbox"), crs=4326).bounds
    frame[["minx", "miny", "maxx", "maxy"]] = bbox.to_numpy()
    frame["valid_km2"] = frame.geometry.to_crs(EQUAL_AREA_CRS).area / 1e6
    frame["geometry"] = frame.geometry.apply(lambda g: g if g is None or g.geom_type == "MultiPolygon"
                                             else shapely.MultiPolygon([g]))
    tmp = tmp_path(path)
    tmp.unlink(missing_ok=True)
    pyogrio.write_dataframe(frame, tmp, layer="tiles", geometry_type="MultiPolygon")
    finish(tmp, path)


def remove_stale(dem_dir: Path, sources: list[Source], keep: set[str]) -> tuple[int, int]:
    """Delete cell files that are no longer part of the plan.

    Args:
        dem_dir: The dem/ folder.
        sources: Sources in use (only their folders are cleaned).
        keep: Paths (relative to dem_dir) to keep.

    Returns:
        (files deleted, bytes freed).
    """
    n = size = 0
    for src in sources:
        for f in (dem_dir / src.key).rglob("*.tif"):
            rel = str(f.relative_to(dem_dir))
            if rel not in keep:
                size += f.stat().st_size
                f.unlink()
                n += 1
    return n, size


def quiet_libraries() -> None:
    """Keep library chatter out of the log.

    rasterio logs INFO messages such as "boto3 not available", and its in-memory masks
    (rasterio.features.shapes and geometry_mask) warn that they have no georeferencing;
    the transform passed to them is what places the pixels, so that warning doesn't
    apply. A global filter, because catch_warnings isn't thread-safe.
    """
    import logging

    import rasterio.errors

    for name in ("rasterio", "rasterio.session", "rasterio._env", "pystac_client"):
        logging.getLogger(name).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning,
                            module="rasterio.features")


def main() -> None:
    """Run the DEM download from the command line (options in the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--buffer-m", type=float, default=WIDE_BUFFER_M,
                    help="buffer around downhill runs, run areas and lifts (default: %(default)s)")
    ap.add_argument("--narrow-buffer-m", type=float, default=NARROW_BUFFER_M,
                    help="buffer around other ski ways and resort outlines (default: %(default)s)")
    ap.add_argument("--sources", nargs="+", metavar="KEY", help="use only these sources (default: all)")
    ap.add_argument("--report", action="store_true",
                    help="read overviews only and write dem_coverage.csv; download nothing")
    ap.add_argument("--refresh", action="store_true",
                    help="ask the catalogs again and re-fetch files that changed")
    ap.add_argument("--force", action="store_true", help="re-plan even if the index is up to date")
    args = ap.parse_args()
    setup_logging()
    quiet_libraries()

    data = args.data_dir.resolve()
    src = data / "out" / "ski_nature_merged.gpkg"
    if not src.exists():
        sys.exit(f"Missing {src}. Run osm_data/merge_features.py first.")
    dem_dir = data / "dem"
    dem_dir.mkdir(parents=True, exist_ok=True)
    index_path, manifest_path = dem_dir / "dem_index.gpkg", dem_dir / "manifest.json"
    coverage_path = data / "out" / "dem_coverage.csv"
    previous = read_json(manifest_path) or {}
    conf = settings(args)
    if (not (args.report or args.refresh or args.force) and index_path.exists() and coverage_path.exists()
            and index_path.stat().st_mtime > src.stat().st_mtime and previous.get("settings") == conf):
        log.info("%s is up to date (use --refresh to check for new data, --force to re-plan)", index_path.name)
        return

    started = now_iso()
    sources = selected_sources(args.sources)
    ways = read_ski_ways(src)
    need = need_area(ways, args.buffer_m, args.narrow_buffer_m)
    need_km2 = area_km2(need)
    log.info("need area: %.0f km² in %d parts", need_km2, len(shapely.get_parts(need)))
    if not args.report:
        tmp = tmp_path(dem_dir / "need_area.gpkg")
        tmp.unlink(missing_ok=True)
        parts = gpd.GeoDataFrame(geometry=list(shapely.get_parts(need)), crs=4326)
        parts["area_km2"] = parts.to_crs(EQUAL_AREA_CRS).area / 1e6
        pyogrio.write_dataframe(parts, tmp, layer="need_area", geometry_type="Polygon")
        finish(tmp, dem_dir / "need_area.gpkg")

    catalog = Catalog(dem_dir / "catalog.json", args.refresh)
    rows, state = run_sources(sources, catalog, need, dem_dir, full=not args.report, refresh=args.refresh,
                              previous=previous)
    if not rows:
        sys.exit("No source has elevation data for the need area; nothing written.")
    if args.report:
        write_csv(coverage_path, coverage_rows(ways, rows, approximate=True))
        log.info("report written to %s (approximate, from overviews); nothing downloaded", coverage_path)
        return

    # Index and manifest first: the downloads are what took hours.
    write_index(index_path, rows)
    deleted, freed = remove_stale(dem_dir, sources, {r["path"] for r in rows})
    if deleted:
        log.info("deleted %d cells no longer needed (%s)", deleted, human_size(freed))
    snapshot = (read_json(data / "out" / "ski_nature_merged.json") or {}).get("input_snapshot")
    total = sum((dem_dir / r["path"]).stat().st_size for r in rows)
    write_json(manifest_path, {
        "input": str(src), "input_snapshot": snapshot, "settings": conf,
        "need_area_km2": round(need_km2, 1),
        "sources": [{"key": s.key, "priority": s.priority, "res_m": s.res_m, "catalog": s.catalog,
                     "dataset": s.dataset, "vertical_datum": s.datum, "licence": s.licence,
                     "attribution": s.attribution} for s in sources],
        "cells": len(rows), "bytes": total, **state, "started": started, "finished": now_iso(),
    })
    write_csv(coverage_path, coverage_rows(ways, rows, approximate=False))
    log.info("done: %d cells, %s; %.2f km² of the need area has no data from any source",
             len(rows), human_size(total), state["uncovered_km2"])


if __name__ == "__main__":
    main()
