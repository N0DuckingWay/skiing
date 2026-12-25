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
    assert "slope_over_30_pct" not in with_terrain["resorts"] and "along_over_30_pct" not in with_terrain["resorts"]


def test_run_area_view_carries_the_steepness():
    with_terrain, without = ld.views(True), ld.views(False)
    for col in ("slope_mean_deg", "slope_p90_deg", "p90_grade_pct", "descent_m", "path_length_m", *BAND_COLUMNS):
        assert f"e.{col}" in with_terrain["run_areas"] and f"NULL::float8 AS {col}" in without["run_areas"]
        assert f"e.{col}" not in with_terrain["resorts"]


def test_run_area_view_keeps_its_mean_height_and_has_no_drawn_direction():
    columns = ld.views(True)["run_areas"]
    assert "e.ele_mean" in columns and "e.flags AS elevation_flags" in columns and "heading_reversed" not in columns


def test_line_views_have_the_p90_grade_too():
    assert "e.p90_grade_pct" in ld.views(True)["runs"]          # so that runs and areas can be compared in the database


def test_run_views_say_line_or_area():
    for terrain in (True, False):           # known without any elevation data
        found = ld.views(terrain)
        assert "'line' AS mapped_as" in found["runs"] and "'line' AS mapped_as" in found["run_routes"]
        assert "'area' AS mapped_as" in found["run_areas"]


def test_line_views_carry_all_sixteen_bands_as_float8():
    assert len(BAND_COLUMNS) == 16
    assert {ld.LINE_ELEVATION.get(c) for c in BAND_COLUMNS} == {"float8"}


def test_old_elevation_gpkg_is_refused_before_loading(tmp_path):
    old = elevation_gpkg(tmp_path / "old.gpkg", ["layer", "osm_key", "ele_min"])
    with pytest.raises(SystemExit, match="Run osm_data/elevation.py first"):
        ld.check_elevation_columns(old)


def test_missing_area_columns_stop_the_load(tmp_path):
    lines_only = list(ld.LINE_ELEVATION)
    with pytest.raises(SystemExit, match="path_length_m.*Run osm_data/elevation.py first"):
        ld.check_elevation_columns(elevation_gpkg(tmp_path / "old.gpkg", ["layer", "osm_key", *lines_only]))


def test_only_the_missing_elevation_columns_are_named(tmp_path):
    complete = list(ld.LINE_ELEVATION | ld.RUN_AREA_ELEVATION)
    ld.check_elevation_columns(elevation_gpkg(tmp_path / "new.gpkg", ["layer", "osm_key", *complete]))
    kept = [c for c in complete if c not in ("slope_over_30_pct", "along_10_20_pct")]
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


def test_measured_points_of_areas_are_loaded_and_indexed(tmp_path, monkeypatch):
    assert {name: ld.TERRAIN_TABLES[name] for name in ld.TERRAIN_TABLES if name.startswith("area_")} == {
        "area_samples": ("elevation", "area_samples", "POINT"),
        "area_path_samples": ("elevation", "area_path_samples", "POINT"),
        "area_paths": ("elevation", "area_paths", "MULTILINESTRINGZ")}
    files = {"elevation": tmp_path / "e.gpkg", "dem_index": tmp_path / "d.gpkg"}
    for key, layer, _ in ld.TERRAIN_TABLES.values():
        if key in files:
            with sqlite3.connect(files[key]) as con:
                con.execute(f"CREATE TABLE {layer} (layer, osm_key)")
    loaded, scripts = [], []
    monkeypatch.setattr(ld, "load_layer", lambda *args, table, **options: loaded.append(table))
    monkeypatch.setattr(ld, "sql", lambda psql, dbname, script: scripts.append(script) or "0")
    counts = ld.load_terrain("psql", "nowhere", files)
    assert set(loaded) == set(counts) == set(ld.TERRAIN_TABLES) - {"run_features", "run_feature_links"}
    indexes = [line for line in scripts[-1].splitlines() if line.startswith("CREATE INDEX area_")]
    # The cells of an area have no part; the index of way_samples would stop the load.
    assert indexes == [
        "CREATE INDEX area_samples_key ON terrain_new.area_samples (layer, osm_key, seq);",
        "CREATE INDEX area_samples_geom ON terrain_new.area_samples USING gist (geom);",
        "CREATE INDEX area_path_samples_key ON terrain_new.area_path_samples (layer, osm_key, part, seq);",
        "CREATE INDEX area_path_samples_geom ON terrain_new.area_path_samples USING gist (geom);",
        "CREATE INDEX area_paths_key ON terrain_new.area_paths (layer, osm_key);",
        "CREATE INDEX area_paths_geom ON terrain_new.area_paths USING gist (geom);"]
