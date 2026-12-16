"""Small synthetic elevation rasters for the download_dem and elevation tests.

Every raster is a tilted plane, z = c + a * x + b * y in its own CRS, so the right answer
for any point, line or area is known exactly.
"""

import sys
from pathlib import Path

import numpy as np
import pyproj

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# A spot in the Tetons, in UTM zone 12N.
UTM = "EPSG:32612"
X0, Y0 = 520_000.0, 4_830_000.0


def plane(x, y, a=0.3, b=-0.2, c=2500.0):
    """Height of the test plane at CRS coordinates x, y."""
    return c + a * (x - X0) + b * (y - Y0)


def write_plane(path: Path, res: float = 1.0, size: int = 600, crs: str = UTM, x0: float = X0,
                y0: float = Y0 + 600, nan_box: tuple | None = None, **coef) -> Path:
    """Write a GeoTIFF of the test plane.

    Args:
        path: Where to write.
        res: Pixel size in CRS units.
        size: Width and height in pixels.
        crs: The CRS.
        x0, y0: Top-left corner.
        nan_box: (col0, row0, col1, row1) pixels to set to NaN (no data), or None.
        **coef: a, b, c for plane().

    Returns:
        The path.
    """
    import rasterio
    from rasterio.transform import from_origin

    transform = from_origin(x0, y0, res, res)
    cols, rows = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    xs, ys = transform @ (cols, rows)
    z = plane(xs, ys, **coef).astype(np.float32)
    if nan_box:
        c0, r0, c1, r1 = nan_box
        z[r0:r1, c0:c1] = np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=1, dtype="float32",
                       crs=crs, transform=transform, nodata=float("nan")) as ds:
        ds.write(z, 1)
    return path


def to_lonlat(x, y, crs: str = UTM):
    """CRS coordinates to lon/lat."""
    t = pyproj.Transformer.from_crs(crs, 4326, always_xy=True)
    return t.transform(x, y)


def index_rows(dem_dir: Path, files: list[tuple[Path, str, int, str]]) -> list[dict]:
    """Build dem_index rows for local files, the way download_dem.run_sources does.

    Args:
        dem_dir: Folder the paths are relative to.
        files: (path, source key, priority, datum) per file.

    Returns:
        Rows ready for download_dem.write_index.
    """
    import download_dem as dd

    rows = []
    for path, source, priority, datum in files:
        info = dd.describe_local(path)
        rows.append({"path": str(path.relative_to(dem_dir)), "source": source, "priority": priority,
                     "res_m": info["res_m"], "datum": datum, "item_id": path.stem, "url": str(path),
                     "item_date": "2025-01-01", "etag": None, "crs": info["crs"], "width": info["width"],
                     "height": info["height"], "transform": str(info["transform"]),
                     "bbox": dd.bbox_4326(info), "geometry": info["outline"]})
    return rows
