#!/usr/bin/env python3
"""Load the cleaned ski data into a local PostGIS database.

Reads <data-dir>/out/ski_nature_merged.gpkg (the output of merge_features.py) and, when
they exist, <data-dir>/out/ski_elevation.gpkg (elevation.py), <data-dir>/dem/
dem_index.gpkg (download_dem.py), <data-dir>/out/run_features.gpkg (run_features.py) and
<data-dir>/out/run_resorts.gpkg (resort_names.py); none are changed. Writes a PostgreSQL database, by
default one named "skiing":

    osm schema      one table per GeoPackage layer (points, lines, multilinestrings,
                    multipolygons, other_relations) with the same fids and columns, plus
                    load_info, one row describing what was loaded. other_tags and
                    merge_conflicts are jsonb and merged_ids is a text array. With
                    run_resorts.gpkg also run_resorts, the resort of each run and how it
                    was found.
    terrain schema  way_elevation (one row per ski way, keyed by layer + osm_key),
                    way_profiles (3D lines), way_samples (one point per profile sample
                    of runs, run routes and lifts, with slope, aspect and downhill
                    heading), area_samples (one point per grid cell of every run area),
                    area_path_samples (points of the paths down the run areas),
                    area_paths (those paths, and the straight lines of areas without
                    one, in 3D) and dem_tiles (the DEM cells used). With
                    run_features.gpkg also run_features (per run, the share inside and
                    near each feature type, plus its elevation figures) and
                    run_feature_links (which OSM features a run is inside of or near).
    ski schema      views over those tables: runs, run_areas, run_routes, lifts, resorts,
                    with elevation columns joined from terrain.way_elevation (NULL when
                    there is no elevation data), and run_features (terrain.run_features
                    with feature_id; only when run features were loaded). The views of
                    runs say in mapped_as whether a run is mapped as a line or an area.
                    runs, run_areas, lifts and run_features carry feature_id, the permanent
                    id from the registry (NULL for run routes, which have none). runs,
                    run_areas and run_routes have resort, resort_source and
                    resort_closed (1 = no longer in use) from
                    osm.run_resorts (NULL without that file). The resort in run_features is
                    the older one, only from outlines that a run touches.
    registry        permanent ids for runs, lifts and run areas (see feature_ids.py). Created
                    once and updated by every load, never replaced.

The ratings of the difficulty model are in a schema of their own, ratings, which
difficulty_model/load_ratings.py fills. A load of the map leaves it alone.

If ski_elevation.gpkg is missing the load goes ahead without terrain data, with a warning.
If it was built from a different ski_nature_merged.gpkg, or by an older elevation.py that
didn't write every column the views need, the load stops: run elevation.py first.
run_features.gpkg is loaded only if it was built from the same merged GeoPackage
and elevation file; otherwise the load goes ahead without it, with a warning. The same holds
for run_resorts.gpkg and the merged GeoPackage.

The load builds everything in staging schemas (osm_new, terrain_new), then swaps them in
for osm and terrain in one transaction, so a failed or interrupted load leaves the
previous database as it was. The swap replaces the osm and terrain schemas and the views
above. It deliberately doesn't cascade: if you
add your own view or foreign key that depends on them, the swap fails instead of silently
deleting it. Keep your own tables in another schema.

No features are changed, dropped or merged here, so there is no review output.

GDAL (ogr2ogr) writes a PostgreSQL dump that is piped into psql, so GDAL doesn't need its
live PostgreSQL driver and no Python database package is needed. psql connects the usual
libpq way (PGHOST, PGPORT, PGUSER, ...); the default is the local server.

Typical usage example:

    python osm_data/load_database.py --data-dir "/path/to/osm_data/data"

A load is skipped when the database already holds this input and this version of the
script. --force loads anyway.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import feature_ids
from common import DEFAULT_DATA_DIR, connect_ro, log, read_json, setup_logging
from elevation import BAND_COLUMNS

INPUT_NAME = "ski_nature_merged.gpkg"
ELEVATION_NAME = "ski_elevation.gpkg"
RUN_FEATURES_NAME = "run_features.gpkg"
RESORTS_NAME = "run_resorts.gpkg"
RESORT_COLUMNS = {"resort": "text", "resort_source": "text", "resort_closed": "integer"}     # what the views take from it
DEFAULT_DBNAME = "skiing"
# Where a load is built before it replaces the live "osm" and "terrain" schemas.
STAGING = "osm_new"
TERRAIN_STAGING = "terrain_new"
# terrain tables: name -> (source file key, GeoPackage layer, PostGIS geometry type or None).
TERRAIN_TABLES = {
    "way_elevation": ("elevation", "way_elevation", None),
    "way_profiles": ("elevation", "way_profiles", "MULTILINESTRINGZ"),
    "way_samples": ("elevation", "way_samples", "POINT"),
    "area_samples": ("elevation", "area_samples", "POINT"),
    "area_path_samples": ("elevation", "area_path_samples", "POINT"),
    "area_paths": ("elevation", "area_paths", "MULTILINESTRINGZ"),
    "dem_tiles": ("dem_index", "tiles", "MULTIPOLYGON"),
    "run_features": ("run_features", "run_features", None),
    "run_feature_links": ("run_features", "run_feature_links", None),
}

# GeoPackage layer -> PostGIS geometry type. The lines layer mixes LineString and
# MultiLineString (merged lines), so it takes any geometry type.
LAYERS = {
    "points": "POINT",
    "lines": "GEOMETRY",
    "multilinestrings": "MULTILINESTRING",
    "multipolygons": "MULTIPOLYGON",
    "other_relations": "GEOMETRYCOLLECTION",
}

# Columns that get a plain index, on every table that has them.
BTREE_COLUMNS = ["osm_id", "osm_way_id", "piste_type", "aerialway", "natural", "landuse",
                 "waterway"]
# Tables that also get an index on geom::geography, for fast "within N metres" queries.
GEOGRAPHY_LAYERS = ["points", "lines", "multipolygons"]

# aerialway values that carry skiers. Stations, pylons, zip lines, goods and mining
# lifts, proposed or abandoned lifts and unclear values ("yes", "unknown") are left out
# of ski.lifts; they are still in the osm tables.
LIFT_TYPES = ["cable_car", "gondola", "mixed_lift", "chair_lift", "drag_lift", "t-bar",
              "j-bar", "platter", "rope_tow", "magic_carpet"]

# piste:type can list several uses ("downhill;sled"), so match any one of them.
IS_DOWNHILL = "'downhill' = ANY (string_to_array(replace(t.piste_type, ' ', ''), ';'))"

# The OSM object each row stands for, as in terrain.way_elevation.osm_key ("w123", "r456").
OSM_KEY = {
    "lines": "'w' || t.osm_id",
    "multilinestrings": "'r' || t.osm_id",
    "multipolygons": "CASE WHEN t.osm_id IS NOT NULL THEN 'r' || t.osm_id ELSE 'w' || t.osm_way_id END",
}
# Elevation columns each view gets from terrain.way_elevation, and their SQL types.
LINE_ELEVATION = {"ele_start": "float8", "ele_end": "float8", "ele_min": "float8", "ele_max": "float8",
                  "drop_m": "float8", "ascent_m": "float8", "descent_m": "float8", "avg_grade_pct": "float8",
                  "max_grade_pct": "float8", "p90_grade_pct": "float8", "dem_res_m": "float8", "flags": "text",
                  "slope_max_deg": "float8", "slope_p90_deg": "float8", "slope_mean_deg": "float8",
                  "cross_p90_deg": "float8", "aspect_main_deg": "float8", "aspect_main": "text",
                  "aspect_spread": "float8", "heading_reversed": "int4", **dict.fromkeys(BAND_COLUMNS, "float8")}
# Run areas have the figures of lines, made from their ground and the path down it (elevation.py). A path has no drawn
# direction that heading_reversed could be about.
RUN_AREA_ELEVATION = ({c: typ for c, typ in LINE_ELEVATION.items() if c != "heading_reversed"}
                      | {"ele_mean": "float8", "path_length_m": "float8"})
AREA_ELEVATION = {"ele_min": "float8", "ele_max": "float8", "ele_mean": "float8", "dem_res_m": "float8",
                  "flags": "text"}

# Views whose rows have a permanent id (osm.permanent_ids, joined as "ids").
FEATURE_ID_VIEWS = ("runs", "run_areas", "lifts")
# Views whose rows have a resort (osm.run_resorts, joined as "rr").
RESORT_VIEWS = ("runs", "run_areas", "run_routes")

# Views over the loaded tables: name -> (layer, elevation columns, select list, WHERE).
# Lengths and areas are measured on the WGS84 ellipsoid.
VIEW_PARTS = {
    # Run centerlines.
    "runs": ("lines", LINE_ELEVATION, """ids.feature_id, t.fid, t.osm_id, 'line' AS mapped_as,
               coalesce(t.name, t.piste_name) AS name,
               t.piste_difficulty AS difficulty, t.piste_grooming AS grooming,
               t.piste_oneway AS oneway, t.gladed,
               ST_Length(t.geom::geography) AS length_m,
               t.merged_ids, t.other_tags AS tags""", IS_DOWNHILL),
    # Runs mapped as areas. Kept apart from the centerlines, not linked to them.
    "run_areas": ("multipolygons", RUN_AREA_ELEVATION, """ids.feature_id, t.fid, t.osm_id, t.osm_way_id, 'area' AS mapped_as,
               coalesce(t.name, t.piste_name) AS name,
               t.piste_difficulty AS difficulty, t.piste_grooming AS grooming, t.gladed,
               ST_Area(t.geom::geography) AS area_m2,
               t.merged_ids, t.other_tags AS tags""", IS_DOWNHILL),
    # Downhill route relations that weren't merged into their ways. They can overlap
    # rows in ski.runs, so they are not part of that view.
    "run_routes": ("multilinestrings", LINE_ELEVATION, """t.fid, t.osm_id, 'line' AS mapped_as,
               coalesce(t.name, t.piste_name) AS name, t.piste_difficulty AS difficulty,
               t.merged_ids, t.other_tags AS tags""", IS_DOWNHILL),
    "lifts": ("lines", LINE_ELEVATION, """ids.feature_id, t.fid, t.osm_id, t.name,
               t.aerialway AS lift_type,
               ST_Length(t.geom::geography) AS length_m,
               t.merged_ids, t.other_tags AS tags""",
              "t.aerialway IN (" + ", ".join(f"'{x}'" for x in LIFT_TYPES) + ")"),
    # Ski area outlines. Not every real resort has one in OpenStreetMap.
    "resorts": ("multipolygons", AREA_ELEVATION, """t.fid, t.osm_id, t.osm_way_id, t.name,
               ST_Area(t.geom::geography) AS area_m2,
               t.merged_ids, t.other_tags AS tags""", "t.landuse = 'winter_sports'"),
}


def views(terrain: bool, resorts: bool = False) -> dict[str, str]:
    """The ski views: name -> SELECT.

    Args:
        terrain: Join the elevation columns from terrain.way_elevation. Without terrain
            data the same columns are there, all NULL, so the views keep one shape.
        resorts: Join the resort of each run from osm.run_resorts; likewise NULL without.

    Returns:
        The view queries.
    """
    out = {}
    for name, (layer, elevation, columns, where) in VIEW_PARTS.items():
        if terrain:
            extra = [f"e.{c}" if c != "flags" else "e.flags AS elevation_flags" for c in elevation]
            join = (f"LEFT JOIN terrain.way_elevation e ON e.layer = '{layer}' "
                    f"AND e.osm_key = {OSM_KEY[layer]}")
        else:
            extra = [f"NULL::{typ} AS {c if c != 'flags' else 'elevation_flags'}" for c, typ in elevation.items()]
            join = ""
        if name in RESORT_VIEWS:
            columns += "".join(f", rr.{c}" if resorts else f", NULL::{typ} AS {c}" for c, typ in RESORT_COLUMNS.items())
            join += f" LEFT JOIN osm.run_resorts rr ON rr.layer = '{layer}' AND rr.osm_key = {OSM_KEY[layer]}" if resorts else ""
        if name in FEATURE_ID_VIEWS:
            join = f"LEFT JOIN osm.permanent_ids ids ON ids.layer = '{layer}' AND ids.fid = t.fid {join}"
        out[name] = f"""
        SELECT {columns},
               {", ".join(extra)}, t.geom
        FROM osm.{layer} t {join}
        WHERE {where}"""
    return out


# Run coverage shares and elevation per run (terrain.run_features), with the permanent id of
# run lines and run areas. Run routes have none, so feature_id is NULL there.
RUN_FEATURES_VIEW = """
        SELECT ids.feature_id, rf.*
        FROM terrain.run_features rf
        LEFT JOIN osm.permanent_ids ids ON ids.layer = rf.layer AND ids.osm_key = rf.osm_key"""


def all_views(terrain: bool, run_features: bool, resorts: bool = False) -> dict[str, str]:
    """Every ski view for one load: views() plus run_features when it was loaded."""
    return views(terrain, resorts) | ({"run_features": RUN_FEATURES_VIEW} if run_features else {})


# View names (for dropping); main() builds the queries for the load at hand.
VIEWS = all_views(terrain=True, run_features=True)


def find_tool(name: str) -> str:
    """Find a PostgreSQL command-line tool.

    Homebrew doesn't put its versioned PostgreSQL formulas on PATH, so their folders are
    searched too, newest version first.

    Args:
        name: The program, such as "psql".

    Returns:
        The path to the program. Exits with an install hint if it isn't found.
    """
    found = shutil.which(name)
    if found:
        return found
    kegs = glob.glob(f"/opt/homebrew/opt/postgresql@*/bin/{name}")
    if kegs:
        return max(kegs, key=lambda p: int(p.split("@")[1].split("/")[0]))
    sys.exit(f"Missing {name}. Install PostgreSQL: brew install postgresql@18 postgis")


def require_server() -> None:
    """Stop with a clear message, rather than waiting at a password prompt, if no server answers.

    Raises:
        SystemExit: If PostgreSQL isn't running.
    """
    os.environ.setdefault("PGCONNECT_TIMEOUT", "10")
    if subprocess.run([find_tool("pg_isready"), "-q"]).returncode:
        sys.exit("PostgreSQL isn't running. Start it: brew services start postgresql@18")


def psql_cmd(psql: str, dbname: str) -> list[str]:
    """Build the psql command line used for every database call.

    Args:
        psql: Path to psql.
        dbname: Database to connect to.

    Returns:
        The command as a list. It ignores ~/.psqlrc and stops at the first SQL error.
    """
    return [psql, "-X", "-q", "-v", "ON_ERROR_STOP=1", "-d", dbname]


def sql(psql: str, dbname: str, script: str) -> str:
    """Run an SQL script and return its output.

    Args:
        psql: Path to psql.
        dbname: Database to connect to.
        script: One or more SQL statements.

    Returns:
        The results as bare text (unaligned, no headers), stripped.

    Raises:
        SystemExit: If psql fails, with its error message.
    """
    result = subprocess.run(psql_cmd(psql, dbname) + ["-At", "-f", "-"], input=script,
                            capture_output=True, text=True)
    if result.returncode:
        sys.exit(f"psql failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def literal(value: str) -> str:
    """Quote a string as an SQL literal.

    Args:
        value: Any text.

    Returns:
        The text in single quotes, with quotes inside it doubled.
    """
    return "'" + value.replace("'", "''") + "'"


def ensure_database(psql: str, dbname: str) -> None:
    """Create the database if it doesn't exist, and enable the extensions it needs.

    Args:
        psql: Path to psql.
        dbname: Name of the database.
    """
    exists = sql(psql, "postgres",
                 f"SELECT 1 FROM pg_database WHERE datname = {literal(dbname)};")
    if not exists:
        quoted = '"' + dbname.replace('"', '""') + '"'
        sql(psql, "postgres", f"CREATE DATABASE {quoted};")
        log.info("created database %s", dbname)
    sql(psql, dbname, "SET client_min_messages = warning;"
                      "CREATE EXTENSION IF NOT EXISTS postgis;"
                      "CREATE EXTENSION IF NOT EXISTS pg_trgm;"
                      + feature_ids.REGISTRY_DDL)


def input_signature(gpkg: Path, terrain: dict[str, Path] | None) -> dict:
    """Describe what a load would be built from, to tell whether it needs redoing.

    Args:
        gpkg: The input GeoPackage.
        terrain: The terrain input files (see terrain_inputs), or None.

    Returns:
        A dict with the inputs' paths, sizes and modification times, and a hash of this
        script and feature_ids.py.
    """
    stat = gpkg.stat()
    return {
        "source": str(gpkg.resolve()),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "terrain": {k: [str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns]
                    for k, f in (terrain or {}).items()},
        "loader_hash": hashlib.md5(Path(__file__).read_bytes()
                                   + Path(feature_ids.__file__).read_bytes()).hexdigest(),
    }


def check_elevation_columns(gpkg: Path) -> None:
    """Stop if ski_elevation.gpkg was written by an older elevation.py that lacks some columns.

    Without this the load would only fail at the swap, when the views are created, after
    every table has been staged.

    Args:
        gpkg: ski_elevation.gpkg.

    Raises:
        SystemExit: If way_elevation lacks any of LINE_ELEVATION or RUN_AREA_ELEVATION,
            naming the missing ones.
    """
    with connect_ro(gpkg) as con:
        columns = {row[1] for row in con.execute("PRAGMA table_info(way_elevation)")}
    missing = [c for c in LINE_ELEVATION | RUN_AREA_ELEVATION if c not in columns]
    if missing:
        sys.exit(f"{gpkg.name} has no {', '.join(missing)}. Run osm_data/elevation.py first.")


def terrain_inputs(data_dir: Path, gpkg: Path) -> dict[str, Path] | None:
    """Find the elevation files to load, and check they match the merged GeoPackage.

    Args:
        data_dir: The data folder.
        gpkg: The merged GeoPackage being loaded.

    Returns:
        {"elevation": ski_elevation.gpkg, "dem_index": dem_index.gpkg}, plus
        "run_features": run_features.gpkg when it exists and was built from these files,
        or None (with a warning) if ski_elevation.gpkg doesn't exist.

    Raises:
        SystemExit: If ski_elevation.gpkg was built from a different merged GeoPackage or
            lacks a column the views need, or dem_index.gpkg is missing.
    """
    elevation = gpkg.with_name(ELEVATION_NAME)
    if not elevation.exists():
        log.warning("%s not found: loading without terrain data (run download_dem.py and "
                    "elevation.py to add it)", elevation.name)
        return None
    built_from = (read_json(elevation.with_suffix(".json")) or {}).get("input") or {}
    stat = gpkg.stat()
    if (built_from.get("path") != str(gpkg.resolve()) or built_from.get("size") != stat.st_size
            or built_from.get("mtime_ns") != stat.st_mtime_ns):
        sys.exit(f"{elevation.name} was built from a different {gpkg.name}. "
                 "Run elevation.py first (or delete it to load without terrain data).")
    check_elevation_columns(elevation)
    index = data_dir / "dem" / "dem_index.gpkg"
    if not index.exists():
        sys.exit(f"{index} not found. Run download_dem.py first.")
    found = {"elevation": elevation, "dem_index": index}
    run_features = gpkg.with_name(RUN_FEATURES_NAME)
    if not run_features.exists():
        log.warning("%s not found: loading without run features (run run_features.py to add them)",
                    run_features.name)
        return found
    manifest = read_json(run_features.with_suffix(".json")) or {}
    if not all(same_file(manifest.get(k) or {}, f) for k, f in (("input", gpkg), ("elevation", elevation))):
        log.warning("%s was built from different inputs: loading without run features "
                    "(run run_features.py to update them)", run_features.name)
        return found
    return found | {"run_features": run_features}


def resort_input(gpkg: Path) -> Path | None:
    """Find the resort names to load, and check they match the merged GeoPackage.

    Args:
        gpkg: The merged GeoPackage being loaded.

    Returns:
        run_resorts.gpkg, or None (with a warning) if it is missing, was built from another map or
        by an older resort_names.py that did not write all of RESORT_COLUMNS.
    """
    names = gpkg.with_name(RESORTS_NAME)
    built_from = (read_json(names.with_suffix(".json")) or {}).get("input") or {}
    if not names.exists():
        problem = "not found"
    elif not same_file(built_from, gpkg):
        problem = f"was built from a different {gpkg.name}"
    elif not set(RESORT_COLUMNS) <= set(resort_columns(names)):
        problem = "was made by an older resort_names.py"
    else:
        return names
    log.warning("%s %s: loading runs without resort names (run resort_names.py to add them)", names.name, problem)
    return None


def resort_columns(names: Path) -> set[str]:
    """The columns of the table run_resorts in run_resorts.gpkg."""
    with connect_ro(names) as con:
        return {row[1] for row in con.execute("PRAGMA table_info(run_resorts)")}


def same_file(signature: dict, path: Path) -> bool:
    """Whether a recorded file signature (path, size, mtime_ns) still describes a file."""
    stat = path.stat()
    return (signature.get("path") == str(path.resolve()) and signature.get("size") == stat.st_size
            and signature.get("mtime_ns") == stat.st_mtime_ns)


def loaded_signature(psql: str, dbname: str) -> dict | None:
    """Read what the live database was built from.

    Args:
        psql: Path to psql.
        dbname: Name of the database.

    Returns:
        The stored signature, or None if nothing has been loaded.
    """
    if not sql(psql, dbname, "SELECT to_regclass('osm.load_info');"):
        return None
    stored = sql(psql, dbname, "SELECT signature FROM osm.load_info;")
    return json.loads(stored) if stored else None


def select_for(gpkg: Path, layer: str) -> str:
    """Build the query that reads one layer out of the GeoPackage.

    other_tags is stored as single-quoted JSON5, which PostgreSQL can't parse, so
    SQLite's json() rewrites it as standard JSON on the way out (SQLite 3.42 or newer).

    Args:
        gpkg: The input GeoPackage.
        layer: Name of the layer.

    Returns:
        A SELECT in SQLite's dialect listing every column of the layer.
    """
    with connect_ro(gpkg) as con:
        columns = [row[1] for row in con.execute(f'PRAGMA table_info("{layer}")')]
    parts = [f'json("{c}") AS "{c}"' if c == "other_tags" else f'"{c}"' for c in columns]
    return f'SELECT {", ".join(parts)} FROM "{layer}"'


def load_layer(psql: str, dbname: str, gpkg: Path, layer: str, table: str | None = None,
               schema: str = STAGING, geometry_type: str | None = "", osm: bool = True) -> None:
    """Copy one GeoPackage layer into a table in a staging schema.

    ogr2ogr writes a PostgreSQL dump to its output and psql reads it as it is written,
    so no dump file is stored on disk.

    Args:
        psql: Path to psql.
        dbname: Name of the database.
        gpkg: The input GeoPackage.
        layer: Name of the layer.
        table: Name of the table (default: the layer name).
        schema: Staging schema to write into.
        geometry_type: PostGIS geometry type; "" means LAYERS[layer], None means the layer
            has no geometry.
        osm: The layer is an OSM layer (other_tags and merge_conflicts become jsonb).

    Raises:
        SystemExit: If either program fails.
    """
    geometry_type = LAYERS[layer] if geometry_type == "" else geometry_type
    source = ["-sql", select_for(gpkg, layer)] if osm else [layer]
    geometry = [] if geometry_type is None else [
        "-nlt", geometry_type, "-a_srs", "EPSG:4326", "-lco", "GEOMETRY_NAME=geom", "-lco", "SPATIAL_INDEX=NONE"]
    if geometry_type and geometry_type.endswith("Z"):
        geometry += ["-dim", "XYZ"]
    export = [
        "ogr2ogr", "-f", "PGDUMP", "/vsistdout/", str(gpkg), *source,
        "-nln", table or layer, *geometry, "-preserve_fid",
        "-lco", f"SCHEMA={schema}", "-lco", "CREATE_SCHEMA=OFF",
        "-lco", "DROP_TABLE=OFF", "-lco", "FID=fid",
        *(["-lco", "COLUMN_TYPES=other_tags=jsonb,merge_conflicts=jsonb"] if osm else []),
        "--config", "PG_USE_COPY", "YES",
    ]
    log.info("loading %s", layer)
    log.info("$ %s | %s", shlex.join(export), shlex.join(psql_cmd(psql, dbname)))
    producer = subprocess.Popen(export, stdout=subprocess.PIPE)
    consumer = subprocess.run(psql_cmd(psql, dbname), stdin=producer.stdout,
                              stdout=subprocess.DEVNULL)
    # Closing our end lets ogr2ogr stop instead of hanging if psql quit early.
    producer.stdout.close()
    producer.wait()
    if consumer.returncode or producer.returncode:
        sys.exit(f"Loading {layer} failed (ogr2ogr exit {producer.returncode}, "
                 f"psql exit {consumer.returncode}). The live database is unchanged.")


def finish_staging(psql: str, dbname: str, gpkg: Path) -> dict[str, int]:
    """Check the staged tables against the input, then index them.

    Args:
        psql: Path to psql.
        dbname: Name of the database.
        gpkg: The input GeoPackage.

    Returns:
        The number of rows in each table.

    Raises:
        SystemExit: If a table's row count differs from its GeoPackage layer.
    """
    counts = {}
    for layer in LAYERS:
        with connect_ro(gpkg) as con:
            expected = con.execute(f'SELECT count(*) FROM "{layer}"').fetchone()[0]
        counts[layer] = int(sql(psql, dbname, f"SELECT count(*) FROM {STAGING}.{layer};"))
        if counts[layer] != expected:
            sys.exit(f"{layer}: loaded {counts[layer]:,} rows but the input has "
                     f"{expected:,}. The live database is unchanged.")

    log.info("building indexes")
    statements = []
    for layer in LAYERS:
        table = f"{STAGING}.{layer}"
        with connect_ro(gpkg) as con:
            columns = {row[1] for row in con.execute(f'PRAGMA table_info("{layer}")')}
        if "merged_ids" in columns:
            # "w1;w2;r3" -> {w1,w2,r3}, so a source OSM object can be looked up by index.
            statements += [
                f"ALTER TABLE {table} ALTER COLUMN merged_ids TYPE text[] "
                "USING string_to_array(merged_ids, ';');",
                f"CREATE INDEX {layer}_merged_ids ON {table} USING gin (merged_ids);",
            ]
        statements.append(f"CREATE INDEX {layer}_geom ON {table} USING gist (geom);")
        if layer in GEOGRAPHY_LAYERS:
            statements.append(f"CREATE INDEX {layer}_geog ON {table} "
                              "USING gist ((geom::geography));")
        statements += [f'CREATE INDEX {layer}_{c} ON {table} ("{c}") '
                       f'WHERE "{c}" IS NOT NULL;'
                       for c in BTREE_COLUMNS if c in columns]
        if "name" in columns:
            # Trigram index: fast case-insensitive and misspelled name searches.
            statements.append(f"CREATE INDEX {layer}_name_trgm ON {table} "
                              "USING gin (name gin_trgm_ops);")
        statements.append(f"ANALYZE {table};")
    sql(psql, dbname, "\n".join(statements))
    return counts


def load_resorts(psql: str, dbname: str, names: Path) -> int:
    """Load the resort of each run into the osm staging schema, check and index it.

    Args:
        psql: Path to psql.
        dbname: Name of the database.
        names: run_resorts.gpkg.

    Returns:
        The number of rows.

    Raises:
        SystemExit: If the row count differs from the GeoPackage.
    """
    load_layer(psql, dbname, names, "run_resorts", geometry_type=None, osm=False)
    with connect_ro(names) as con:
        expected = con.execute("SELECT count(*) FROM run_resorts").fetchone()[0]
    loaded = int(sql(psql, dbname, f"SELECT count(*) FROM {STAGING}.run_resorts;"))
    if loaded != expected:
        sys.exit(f"run_resorts: loaded {loaded:,} rows but the input has {expected:,}. The live database is unchanged.")
    sql(psql, dbname, f"CREATE UNIQUE INDEX run_resorts_key ON {STAGING}.run_resorts (layer, osm_key);"
                      f"CREATE INDEX run_resorts_resort ON {STAGING}.run_resorts (resort) WHERE resort IS NOT NULL;"
                      f"ANALYZE {STAGING}.run_resorts;")
    return loaded


def load_terrain(psql: str, dbname: str, terrain: dict[str, Path]) -> dict[str, int]:
    """Load the elevation tables into the terrain staging schema, check and index them.

    Args:
        psql: Path to psql.
        dbname: Name of the database.
        terrain: The terrain input files (see terrain_inputs).

    Returns:
        The number of rows in each terrain table.

    Raises:
        SystemExit: If a table's row count differs from its GeoPackage layer.
    """
    sql(psql, dbname, f"SET client_min_messages = warning; "
                      f"DROP SCHEMA IF EXISTS {TERRAIN_STAGING} CASCADE; CREATE SCHEMA {TERRAIN_STAGING};")
    counts = {}
    for table, (key, layer, geometry_type) in TERRAIN_TABLES.items():
        if key not in terrain:
            continue
        load_layer(psql, dbname, terrain[key], layer, table=table, schema=TERRAIN_STAGING,
                   geometry_type=geometry_type, osm=False)
        with connect_ro(terrain[key]) as con:
            expected = con.execute(f'SELECT count(*) FROM "{layer}"').fetchone()[0]
        counts[table] = int(sql(psql, dbname, f"SELECT count(*) FROM {TERRAIN_STAGING}.{table};"))
        if counts[table] != expected:
            sys.exit(f"terrain.{table}: loaded {counts[table]:,} rows but the input has "
                     f"{expected:,}. The live database is unchanged.")
    t = TERRAIN_STAGING
    sql(psql, dbname, "\n".join([
        f"CREATE UNIQUE INDEX way_elevation_key ON {t}.way_elevation (layer, osm_key);",
        f"CREATE INDEX way_profiles_key ON {t}.way_profiles (layer, osm_key);",
        f"CREATE INDEX way_profiles_geom ON {t}.way_profiles USING gist (geom);",
        f"CREATE INDEX way_samples_key ON {t}.way_samples (layer, osm_key, part, seq);",
        f"CREATE INDEX way_samples_geom ON {t}.way_samples USING gist (geom);",
        f"CREATE INDEX way_samples_geog ON {t}.way_samples USING gist ((geom::geography));",
        f"CREATE INDEX area_samples_key ON {t}.area_samples (layer, osm_key, seq);",
        f"CREATE INDEX area_samples_geom ON {t}.area_samples USING gist (geom);",
        f"CREATE INDEX area_path_samples_key ON {t}.area_path_samples (layer, osm_key, part, seq);",
        f"CREATE INDEX area_path_samples_geom ON {t}.area_path_samples USING gist (geom);",
        f"CREATE INDEX area_paths_key ON {t}.area_paths (layer, osm_key);",
        f"CREATE INDEX area_paths_geom ON {t}.area_paths USING gist (geom);",
        f"CREATE INDEX dem_tiles_geom ON {t}.dem_tiles USING gist (geom);",
        *([f"CREATE UNIQUE INDEX run_features_key ON {t}.run_features (layer, osm_key);",
           f"CREATE INDEX run_feature_links_run ON {t}.run_feature_links (run_layer, run_osm_key);",
           f"CREATE INDEX run_feature_links_feature ON {t}.run_feature_links (feature_osm_key);"]
          if "run_features" in terrain else []),
        *[f"ANALYZE {t}.{table};" for table in counts],
    ]))
    return counts


def swap_in(psql: str, dbname: str, signature: dict, counts: dict, merge_info: dict,
            terrain: bool, run_features: bool = False, resorts: bool = False) -> None:
    """Replace the live osm schema and ski views with the staged load.

    Runs as one transaction, so readers see either the old data or the new. The permanent
    ids staged by feature_ids.py are written to the registry in the same transaction.

    Args:
        psql: Path to psql.
        dbname: Name of the database.
        signature: What this load was built from (see input_signature).
        counts: Rows per table.
        merge_info: Contents of ski_nature_merged.json, or {} if it is missing.
        terrain: Whether terrain_new was loaded. Either way the old terrain schema goes,
            so it can never be left over from a different load.
        run_features: Whether terrain_new holds the run features (adds ski.run_features).
        resorts: Whether osm_new holds run_resorts, the resort of each run.
    """
    snapshot = merge_info.get("input_snapshot")
    # feature_ids is what permanent_ids was called before run areas had ids.
    old_tables = ", ".join(f"osm.{t}" for t in [*LAYERS, "load_info", "permanent_ids", "feature_ids", "run_resorts"])
    old_terrain = ", ".join(f"terrain.{t}" for t in TERRAIN_TABLES)
    statements = [
        # Hides the "already exists, skipping" notices from the IF EXISTS statements.
        "SET client_min_messages = warning;",
        "BEGIN;",
        f"CREATE TABLE {STAGING}.load_info (loaded_at timestamptz, "
        "osm_snapshot timestamptz, row_counts jsonb, signature jsonb);",
        f"INSERT INTO {STAGING}.load_info VALUES (now(), "
        f"{literal(snapshot) if snapshot else 'NULL'}, "
        f"{literal(json.dumps(counts))}, {literal(json.dumps(signature))});",
        *feature_ids.apply_statements(STAGING, literal(snapshot) if snapshot else "now()"),
        "CREATE SCHEMA IF NOT EXISTS ski;",
        # No CASCADE: anything else that depends on these stops the swap (see module docs).
        *[f"DROP VIEW IF EXISTS ski.{name};" for name in VIEWS],
        f"DROP TABLE IF EXISTS {old_tables};",
        "DROP SCHEMA IF EXISTS osm;",
        f"ALTER SCHEMA {STAGING} RENAME TO osm;",
        f"DROP TABLE IF EXISTS {old_terrain};",
        "DROP SCHEMA IF EXISTS terrain;",
        *([f"ALTER SCHEMA {TERRAIN_STAGING} RENAME TO terrain;"] if terrain else []),
        *[f"CREATE VIEW ski.{name} AS {query};" for name, query in all_views(terrain, run_features, resorts).items()],
        "COMMIT;",
    ]
    sql(psql, dbname, "\n".join(statements))


def main() -> None:
    """Load the merged GeoPackage into PostGIS, unless it is already there."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="data folder (default: %(default)s)")
    parser.add_argument("--input", type=Path,
                        help=f"GeoPackage to load (default: <data-dir>/out/{INPUT_NAME})")
    parser.add_argument("--dbname", default=DEFAULT_DBNAME,
                        help="database name (default: %(default)s)")
    parser.add_argument("--force", action="store_true",
                        help="load even if the database is up to date")
    args = parser.parse_args()
    setup_logging()

    gpkg = args.input or args.data_dir / "out" / INPUT_NAME
    if not gpkg.exists():
        sys.exit(f"{gpkg} not found. Run merge_features.py first.")
    if not shutil.which("ogr2ogr"):
        sys.exit("Missing ogr2ogr. Install GDAL (conda install gdal).")
    psql = find_tool("psql")
    require_server()

    terrain = terrain_inputs(args.data_dir, gpkg)
    ensure_database(psql, args.dbname)
    resorts = resort_input(gpkg)
    signature = input_signature(gpkg, (terrain or {}) | ({"resorts": resorts} if resorts else {}))
    if not args.force and loaded_signature(psql, args.dbname) == signature:
        log.info("database %s is already up to date", args.dbname)
        return

    # A leftover staging schema from an interrupted load is only ever ours to delete.
    sql(psql, args.dbname, f"SET client_min_messages = warning; "
                           f"DROP SCHEMA IF EXISTS {STAGING} CASCADE; "
                           f"CREATE SCHEMA {STAGING};")
    for layer in LAYERS:
        load_layer(psql, args.dbname, gpkg, layer)
    counts = finish_staging(psql, args.dbname, gpkg)
    if resorts:
        counts["run_resorts"] = load_resorts(psql, args.dbname, resorts)
    if terrain:
        counts |= {f"terrain.{k}": v for k, v in load_terrain(psql, args.dbname, terrain).items()}
    merge_info = read_json(gpkg.with_suffix(".json")) or {}
    ids = feature_ids.assign(gpkg, psql_cmd(psql, args.dbname), LIFT_TYPES)
    sql(psql, args.dbname, feature_ids.staging_copy_script(ids, STAGING))
    loaded_runs = bool(terrain) and "run_features" in terrain
    swap_in(psql, args.dbname, signature, counts, merge_info, terrain=bool(terrain), run_features=loaded_runs,
            resorts=bool(resorts))
    review = feature_ids.write_review(gpkg.parent, ids, merge_info.get("input_snapshot"))
    log.info(*(("wrote %s rows to %s", f"{review:,}", gpkg.parent / "feature_ids_review.csv") if review
               else ("every id was found again exactly; the review files stay as they are",)))

    size = sql(psql, args.dbname,
               "SELECT pg_size_pretty(pg_database_size(current_database()));")
    log.info("loaded %s into database %s (%s)", gpkg.name, args.dbname, size)
    for name in all_views(bool(terrain), loaded_runs):
        rows = int(sql(psql, args.dbname, f"SELECT count(*) FROM ski.{name};"))
        log.info("  ski.%-12s %9s rows", name, f"{rows:,}")
    for table in TERRAIN_TABLES:
        if f"terrain.{table}" in counts:
            log.info("  terrain.%-17s %9s rows", table, f"{counts[f'terrain.{table}']:,}")


if __name__ == "__main__":
    main()
