"""Tests for load_database.py: the elevation columns of the ski views and the check for old files.

Nothing here needs PostgreSQL: the views are checked as SQL text.

Run with:  python -m pytest osm_data/tests
"""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import load_database as ld  # noqa: E402
from elevation import BAND_COLUMNS, file_signature  # noqa: E402


def elevation_gpkg(path: Path, columns: list[str]) -> Path:
    """Make a stand-in for ski_elevation.gpkg: an SQLite file with an empty way_elevation table.

    Args:
        path: Where to write it.
        columns: Names of the table's columns.

    Returns:
        The path.
    """
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE way_elevation ({', '.join(columns)})")
    con.commit()
    con.close()
    return path


def test_line_views_carry_the_slope_bands():
    with_terrain, without = ld.views(True), ld.views(False)
    for name in ("runs", "run_routes", "lifts"):
        for col in ("slope_over_30_pct", "along_over_30_pct", "along_10_20_pct"):
            assert f"e.{col}" in with_terrain[name] and f"NULL::float8 AS {col}" in without[name]
    for name in ("run_areas", "resorts"):
        assert "slope_over_30_pct" not in with_terrain[name] and "along_over_30_pct" not in with_terrain[name]


def test_line_views_carry_all_sixteen_bands_as_float8():
    assert len(BAND_COLUMNS) == 16
    assert {ld.LINE_ELEVATION.get(c) for c in BAND_COLUMNS} == {"float8"}


def test_old_elevation_gpkg_is_refused_before_loading(tmp_path):
    old = elevation_gpkg(tmp_path / "old.gpkg", ["layer", "osm_key", "ele_min"])
    with pytest.raises(SystemExit, match="Run osm_data/elevation.py first"):
        ld.check_elevation_columns(old)


def test_only_the_missing_elevation_columns_are_named(tmp_path):
    ld.check_elevation_columns(elevation_gpkg(tmp_path / "new.gpkg", ["layer", "osm_key", *ld.LINE_ELEVATION]))
    kept = [c for c in ld.LINE_ELEVATION if c not in ("slope_over_30_pct", "along_10_20_pct")]
    with pytest.raises(SystemExit) as stop:
        ld.check_elevation_columns(elevation_gpkg(tmp_path / "old.gpkg", ["layer", "osm_key", *kept]))
    assert str(stop.value) == ("old.gpkg has no slope_over_30_pct, along_10_20_pct. "
                               "Run osm_data/elevation.py first.")


def test_terrain_inputs_checks_the_elevation_columns(tmp_path):
    # The manifest matches the merged GeoPackage, so only the missing columns can stop the load.
    merged = tmp_path / ld.INPUT_NAME
    merged.write_bytes(b"")
    old = elevation_gpkg(tmp_path / ld.ELEVATION_NAME, ["layer", "osm_key", "ele_min"])
    old.with_suffix(".json").write_text(json.dumps({"input": file_signature(merged)}))
    (tmp_path / "dem").mkdir()
    (tmp_path / "dem" / "dem_index.gpkg").write_bytes(b"")
    with pytest.raises(SystemExit, match="ski_elevation.gpkg has no .*Run osm_data/elevation.py first"):
        ld.terrain_inputs(tmp_path, merged)
