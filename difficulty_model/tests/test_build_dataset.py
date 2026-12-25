"""Tests for build_dataset.py: per-run helpers, reading samples in chunks, checks, and a whole small build.

The build runs on three tiny GeoPackages made here; no real data and no database are used.

Run with:  python -m pytest difficulty_model/tests
"""

import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import shapely

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))
sys.path.insert(0, str(PACKAGE_DIR.parent / "osm_data"))

import build_dataset as bd  # noqa: E402
import model_config as mc  # noqa: E402
import run_features as rf  # noqa: E402
from elevation import BAND_COLUMNS, file_signature, line_flags, measure_line, sample_weights, slope_bands  # noqa: E402
from merge_features import GEOD  # noqa: E402

UTAH, WHISTLER = (-111.5, 40.6), (-122.9, 50.1)
SIG_A = {"path": "/d/out/ski_nature_merged.gpkg", "size": 10, "mtime_ns": 100}
SIG_B = {"path": "/d/out/ski_elevation.gpkg", "size": 20, "mtime_ns": 200}
NO_TAGS = {"piste_grooming": None, "gladed": None, "piste_oneway": None, "highway": None}


def path_of(*legs, start=UTAH):
    """A line that starts at a (lon, lat) and follows (azimuth in degrees, metres) legs."""
    points = [start]
    for azimuth, metres in legs:
        points.append(GEOD.fwd(*points[-1], azimuth, metres)[:2])
    return shapely.LineString(points)


def shape_of(geom):
    return bd.shape_features(geom, GEOD.geometry_length(geom))


def sample_rows(osm_key, slopes, kind="run", part=0, step=10.0):
    """way_samples rows of one part, step metres apart, going straight down slopes of these angles."""
    return pd.DataFrame({"layer": "lines", "osm_key": osm_key, "kind": kind, "part": part, "seq": range(len(slopes)),
                         "dist_m": np.arange(len(slopes)) * step, "slope_deg": slopes, "along_deg": slopes,
                         "cross_deg": 0.0})


def write_samples(path, *frames):
    rows = pd.concat(frames, ignore_index=True)
    points = gpd.GeoDataFrame(rows, geometry=[shapely.Point(UTAH)] * len(rows), crs=4326)
    pyogrio.write_dataframe(points, path, layer="way_samples")
    return path


# ---------------------------------------------------------------- one run at a time


def test_tag_features():
    f = bd.tag_features({"lit": "yes", "piste:abandoned": "yes", "piste:difficulty:signed": "easy"},
                        {"piste_grooming": "classic;mogul", "gladed": "yes", "piste_oneway": None, "highway": "track"})
    assert (f["lit"], f["gladed"], f["is_road"], f["grooming_cat"]) == (1, 1, 1, "other")
    assert f["lifecycle"] == "piste:abandoned" and f["has_label_like_tag"] == 1
    assert bd.tag_features({}, NO_TAGS)["grooming_cat"] == "untagged"
    assert bd.tag_features({"piste:abandoned": "no", "abandoned:highway": "track"}, NO_TAGS)["lifecycle"] is None
    assert bd.tag_features({"piste:lit": "yes"}, NO_TAGS)["lit"] == 1


def test_missing_and_negative_tags_are_zero():
    zero = {"gladed": 0, "lit": 0, "oneway": 0, "is_road": 0, "has_label_like_tag": 0, "lifecycle": None}
    missing = dict.fromkeys(NO_TAGS, math.nan)          # how a missing value comes out of a DataFrame
    for tags, row in (({}, NO_TAGS), ({}, missing), ({"lit": "no", "piste:lit": "no", "oneway": "no"},
                                                     NO_TAGS | {"gladed": "no", "piste_oneway": "no"})):
        assert bd.tag_features(tags, row) == zero | {"grooming_cat": "untagged"}


@pytest.mark.parametrize("tags, piste_oneway, expected", [
    ({"oneway": "yes"}, None, 1), ({}, "yes", 1), ({"oneway": "no"}, "yes", 1), ({"oneway": "no"}, None, 0)])
def test_oneway_comes_from_either_tag(tags, piste_oneway, expected):
    assert bd.tag_features(tags, NO_TAGS | {"piste_oneway": piste_oneway})["oneway"] == expected


@pytest.mark.parametrize("value", ["classic", "mogul", "backcountry"])
def test_plain_grooming_values_are_kept(value):
    assert bd.tag_features({}, NO_TAGS | {"piste_grooming": value})["grooming_cat"] == value


@pytest.mark.parametrize("tags, expected", [
    ({"disused": "yes"}, "disused"),
    ({"disused:piste:type": "downhill"}, "disused:piste:type"),
    ({"razed": "yes", "abandoned": "yes"}, "abandoned"),        # the order of LIFECYCLE_PREFIXES, not of the tags
    ({"abandoned": "false", "removed": "0"}, None),
])
def test_lifecycle_tags(tags, expected):
    assert bd.tag_features(tags, NO_TAGS)["lifecycle"] == expected


def test_derived_features_do_not_depend_on_drawing_direction():
    down = {"drop_m": 120.0, "ascent_m": 4.0, "descent_m": 124.0, "ele_min": 2000.0, "ele_max": 2120.0,
            "forest_inside_pct": 60.0, "forest_near_pct": 25.0, "aspect_main_deg": 90.0,
            "elevation_flags": "steep;coarse", "avg_grade_pct": 24.0, "length_m": 500.0, "n_parts": 1}
    up = down | {"drop_m": -120.0, "ascent_m": 124.0, "descent_m": 4.0}
    a, b = bd.derived_features(down), bd.derived_features(up)
    assert a == b and a["descent_m"] == 124 and a["ascent_share"] == pytest.approx(4 / 128) and a["vertical_m"] == 120
    assert bd.derived_features(down | {"ascent_m": 0.0, "descent_m": 0.0})["ascent_share"] == 0
    assert a["forest_total_pct"] == 85 and a["dem_coarse"] == 1
    assert a["northness"] == pytest.approx(0, abs=1e-12) and a["eastness"] == pytest.approx(1)

    level = bd.derived_features(down | {"aspect_main_deg": math.nan, "elevation_flags": math.nan})
    assert math.isnan(level["northness"]) and math.isnan(level["eastness"]) and level["dem_coarse"] == 0


def test_average_grade_does_not_depend_on_the_order_of_the_parts():
    """Two parts that lead down, 90 m and 30 m. The stored grade goes from the first point of one to the last of the other."""
    run = {"ele_min": 2000.0, "ele_max": 2120.0, "forest_inside_pct": 0.0, "forest_near_pct": 0.0, "aspect_main_deg": 90.0,
           "elevation_flags": None, "ascent_m": 2.0, "descent_m": 122.0, "length_m": 600.0}
    in_order, swapped = run | {"avg_grade_pct": 20.0, "drop_m": 120.0}, run | {"avg_grade_pct": 1.7, "drop_m": -10.0}
    for stored in (in_order, swapped):
        assert bd.derived_features(stored | {"n_parts": 2})["avg_grade_pct"] == pytest.approx(20)     # (122 - 2) / 600
        for one in (1, math.nan):                               # one part, or no samples: as stored
            assert bd.derived_features(stored | {"n_parts": one})["avg_grade_pct"] == stored["avg_grade_pct"]
    # Drawn uphill, all of it: the same grade.
    uphill = swapped | {"n_parts": 2, "ascent_m": 122.0, "descent_m": 2.0}
    assert bd.derived_features(uphill)["avg_grade_pct"] == pytest.approx(20)


def test_columns_that_depend_on_the_drawing_are_never_predictors():
    """One run of two parts, measured as elevation.py does: drawn downhill, with its parts swapped, and drawn uphill.

    Every dataset column that changes must stand in the second guard, NEVER_COLUMNS. drawn_uphill is what clean_dataset.py
    makes of the ends, the climbs and the drops.
    """
    def columns(parts):
        measured = measure_line([(np.linspace(0, 300, len(z)), np.array(z)) for z in parts], 600.0)
        flags = line_flags("run", measured, 9, 9, {"usgs-1m"}, {"NAVD88"}, 1.0)
        row = measured | {"elevation_flags": ";".join(flags), "length_m": 600.0, "n_parts": 2, "aspect_main_deg": 90.0,
                          "forest_inside_pct": 0.0, "forest_near_pct": 0.0}
        dataset = {bd.RENAMED.get(name, name): value for name, value in row.items()} | bd.derived_features(row)
        return {name: value if isinstance(value, str) else round(value, 6) for name, value in dataset.items()}

    upper, lower = [2120.0, 2070.0, 2030.0, 2036.0], [2030.0, 2020.0, 2000.0]
    drawn = columns([upper, lower])
    others = columns([lower, upper]), columns([upper[::-1], lower[::-1]])
    changed = {name for name in drawn for other in others if other[name] != drawn[name]}
    assert {"drop_m", "ele_start", "ele_end", "ascent_m", "descent_drawn_m", "avg_grade_drawn_pct",
            "elevation_flags"} == changed
    assert changed | {"drawn_uphill"} <= mc.NEVER_COLUMNS and not (changed | {"drawn_uphill"}) & set(mc.ALLOWLIST)


def test_shape_features_sinuosity():
    straight = path_of((30, 1000))
    f = shape_of(straight)
    assert f["sinuosity"] == pytest.approx(1.0, abs=1e-6)
    assert f["map_link"].startswith("https://")
    assert shape_of(path_of((30, 15)))["sinuosity"] == pytest.approx(1.0, abs=1e-6)
    assert shape_of(path_of((0, 1000), (90, 1000)))["sinuosity"] == pytest.approx(math.sqrt(2), abs=1e-3)

    loop = list(path_of((0, 100), (90, 100), (180, 100)).coords)
    for end in (loop[0], (loop[0][0] + 1e-9, loop[0][1])):
        assert math.isnan(shape_of(shapely.LineString([*loop, end]))["sinuosity"])


def test_shape_features_points():
    f = shape_of(path_of((0, 500), (0, 500)))
    middle, top = (GEOD.fwd(*UTAH, 0, metres)[:2] for metres in (500, 1000))
    assert f["points"] == pytest.approx(np.array([UTAH, middle, top]))
    assert [f["lon"], f["lat"]] == f["points"][1].tolist()


def test_shape_features_do_not_depend_on_the_order_of_the_parts():
    """The parts of a merged run are stored in any order; its ends are the two that lie farthest apart."""
    upper, lower = path_of((0, 400)), path_of((0, 400), start=GEOD.fwd(*UTAH, 0, 410)[:2])
    for parts in ([upper, lower], [lower, upper]):
        assert shape_of(shapely.MultiLineString(parts))["sinuosity"] == pytest.approx(800 / 810, abs=1e-4)


def test_country_of():
    assert bd.country_of("CGVD2013", 50.1, -122.9) == "CA" and bd.country_of("CGVD2013;NAVD88", 49.4, -123.2) == "CA"
    assert bd.country_of("NAVD88", 49.38, -123.08) == "CA"      # Grouse Mountain on USGS data
    assert bd.country_of("NAVD88", 40.6, -111.5) == "US" and bd.country_of("NAVD88", 61.0, -149.1) == "US"
    assert bd.country_of("CGVD2013", 46.1, -74.6) == bd.country_of("CGVD2013;NAVD88", 46.5, -84.0) == "CA"   # south of 49


def test_name_keywords_match_whole_words_in_any_case():
    f = bd.name_keywords("Lower GLADES Way")
    assert list(f) == mc.BLOCKS["X2"] and f == dict.fromkeys(f, 0) | {"name_glade": 1, "name_way": 1}
    assert not any(bd.name_keywords("Broadway Parkside Facet").values())
    assert not any(bd.name_keywords(None).values()) and not any(bd.name_keywords(math.nan).values())


def test_label_conflict_lists_the_values_of_the_pieces():
    conflicts = {"piste:difficulty": {"values": ["easy", "intermediate"], "chosen": "intermediate"},
                 "lit": {"values": ["yes", "no"], "chosen": "yes"}}
    assert bd.label_conflict(json.dumps(conflicts)) == "easy;intermediate"
    assert bd.label_conflict(json.dumps({"lit": conflicts["lit"]})) is None
    assert bd.label_conflict(None) is None and bd.label_conflict(math.nan) is None


# ---------------------------------------------------------------- samples


def test_iter_run_samples_carries_runs_across_chunks(tmp_path):
    slopes = {key: np.arange(10.0) + first for key, first in (("w1", 0), ("w2", 20), ("w3", 40))}
    slopes["w2"][3] = np.nan
    gpkg = write_samples(tmp_path / "e.gpkg", *(sample_rows(k, s) for k, s in slopes.items()))
    found = list(bd.iter_run_samples(gpkg, chunk_rows=7))
    assert [key for key, *_ in found] == ["w1", "w2", "w3"]
    for key, part, dist_m, slope, along, cross in found:
        assert dist_m.tolist() == list(range(0, 100, 10)) and part.tolist() == cross.tolist() == [0] * 10
        np.testing.assert_array_equal(slope, slopes[key])
        np.testing.assert_array_equal(along, slopes[key])


@pytest.mark.parametrize("chunk_rows", [1, 4, 100])
def test_iter_run_samples_keeps_parts_and_leaves_out_lifts(tmp_path, chunk_rows):
    gpkg = write_samples(tmp_path / "e.gpkg", sample_rows("w8", [1.0] * 3, kind="lift"), sample_rows("w1", [10.0] * 3),
                         sample_rows("w1", [20.0] * 2, part=1), sample_rows("w9", [1.0] * 5, kind="lift"),
                         sample_rows("w2", [30.0]), sample_rows("w7", [1.0] * 2, kind="lift"))
    found = {key: (part.tolist(), slope.tolist()) for key, part, _, slope, _, _ in bd.iter_run_samples(gpkg, chunk_rows)}
    assert found == {"w1": ([0, 0, 0, 1, 1], [10, 10, 10, 20, 20]), "w2": ([0], [30])}


# ---------------------------------------------------------------- checks


def test_mismatched_manifests_are_refused():
    with pytest.raises(SystemExit, match="run_features.py"):
        bd.check_inputs({"input": SIG_A, "elevation": SIG_B}, elevation_sig=SIG_B | {"mtime_ns": 1}, merged_sig=SIG_A)
    with pytest.raises(SystemExit, match="ski_nature_merged.gpkg.*run_features.py"):
        bd.check_inputs({"input": SIG_A, "elevation": SIG_B}, elevation_sig=SIG_B, merged_sig=SIG_A | {"size": 1})
    with pytest.raises(SystemExit, match="run_features.py"):
        bd.check_inputs({}, elevation_sig=SIG_B, merged_sig=SIG_A)
    bd.check_inputs({"input": SIG_A, "elevation": SIG_B}, elevation_sig=SIG_B, merged_sig=SIG_A)


def checked_frame(n):
    """A frame of n runs that passes every self-check."""
    df = pd.DataFrame({"osm_key": [f"w{i}" for i in range(n)], "group_id": "g0", "aerialway": None,
                       "forest_total_pct": 100.0, "max_grade_pct": 250.0, "avg_grade_pct": 120.0, "avg_grade_drawn_pct": 120.0})
    return df.assign(**{c: 12.5 for c in BAND_COLUMNS}, **{f"chk_{c}": 12.52 for c in BAND_COLUMNS})


def test_self_checks_catch_a_band_mismatch_and_a_lost_run():
    good = checked_frame(100)
    assert bd.self_checks(good, 100) == []

    off = good.assign(chk_slope_over_20_pct=good["chk_slope_over_20_pct"].where(good.index >= 5, 60.0))
    fails = bd.self_checks(off, 100)
    assert len(fails) == 1 and "band" in fails[0] and "slope_over_20_pct" in fails[0] and "along" not in fails[0]

    fails = bd.self_checks(checked_frame(2), 3)
    assert len(fails) == 1 and "2 rows for 3 runs" in fails[0]


def test_self_checks_band_limits():
    good = checked_frame(1000)
    few = good["along_30_40_pct"].where(good.index >= 9, 60.0)       # 0.9% of the runs, however far off
    assert bd.self_checks(good.assign(chk_along_30_40_pct=few), 1000) == []
    for column in (good["along_30_40_pct"] + 0.06,                    # nearly every run a little off
                   good["along_30_40_pct"].where(good.index >= 10)):  # 1% of the runs without bands from the samples
        assert "along_30_40_pct" in bd.self_checks(good.assign(chk_along_30_40_pct=column), 1000)[0]
    none = good.assign(**{c: math.nan for c in good if c.endswith("30_40_pct")})
    assert bd.self_checks(none, 1000) == []                          # missing on both sides is agreement


@pytest.mark.parametrize("change, message", [
    ({"osm_key": "w1"}, "osm_key"), ({"forest_total_pct": 100.5}, "forest_total_pct"),
    ({"slope_10_20_pct": -1.0, "chk_slope_10_20_pct": -1.0}, "slope_10_20_pct"),
    ({"aerialway": "chair_lift"}, "aerialway"), ({"group_id": None}, "group_id")])
def test_self_checks_name_what_is_wrong(change, message):
    df = checked_frame(200)
    df.loc[0, list(change)] = list(change.values())
    fails = bd.self_checks(df, 200)
    assert fails and all(message in f for f in fails)


# ---------------------------------------------------------------- feature ids


def fake_psql(monkeypatch, path, script):
    """Put a shell script in the place of psql."""
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(0o755)
    monkeypatch.setattr(bd, "find_tool", lambda name: str(path))


def test_feature_ids_come_from_psql(monkeypatch, tmp_path):
    fake_psql(monkeypatch, tmp_path / "psql", r"printf 'w1,w1\nw2,w9-2\n'")
    assert bd.read_feature_ids() == {"w1": "w1", "w2": "w9-2"}


def test_unreachable_database_gives_a_warning_not_an_error(monkeypatch, tmp_path, caplog):
    fake_psql(monkeypatch, tmp_path / "psql", "echo 'connection refused' >&2; exit 2")
    assert bd.read_feature_ids() is None and "connection refused" in caplog.text

    def not_installed(name):
        sys.exit(f"Missing {name}.")
    monkeypatch.setattr(bd, "find_tool", not_installed)
    assert bd.read_feature_ids() is None and "Missing psql" in caplog.text


# ---------------------------------------------------------------- the whole script


def tag_row(osm_id, geometry, **columns):
    """One row of the lines layer of ski_nature_merged.gpkg."""
    empty = dict.fromkeys(("name", "piste_name", "aerialway", "piste_difficulty", "piste_grooming", "piste_oneway",
                           "highway", "gladed", "other_tags", "merge_conflicts"))
    return empty | {"osm_id": osm_id, "piste_type": "downhill", "merged_ids": f"w{osm_id}", "merged_count": 1,
                    "geometry": geometry} | columns


def write_layers(path, **layers):
    for layer, rows in layers.items():
        pyogrio.write_dataframe(gpd.GeoDataFrame(rows, crs=4326), path, layer=layer, promote_to_multi=False)


def write_run_features(out, runs, samples):
    """Write run_features.gpkg and its manifest, with the columns run_features.py itself would write.

    Args:
        out: The out/ folder, already holding the merged and elevation GeoPackages.
        runs: One dict per run: osm_key, geometry, name, resort, vertical_datum, elevation flags.
        samples: The rows of way_samples, for the bands.
    """
    rows = []
    for run in runs:
        own = samples[samples["osm_key"] == run["osm_key"]]
        weight = np.concatenate([sample_weights(p["dist_m"].to_numpy()) for _, p in own.groupby("part")])
        bands = slope_bands(own["slope_deg"].to_numpy(), weight) | slope_bands(own["along_deg"].to_numpy(), weight, "along")
        figures = dict.fromkeys(rf.ELEVATION_COLUMNS, 1.0) | {
            "ascent_m": 80.0, "descent_m": 2.0, "ele_min": 2000.0, "ele_max": 2090.0, "aspect_main": "N", "dem_source": "s",
            "mapped_as": "line", "path_length_m": np.nan}
        rows.append(figures | bands | {"layer": "lines", "kind": "run", "measure": "length", "gladed": None, "flags": None,
                                       "length_2d_m": GEOD.geometry_length(run["geometry"]), "area_m2": np.nan} | run)
    runs = pd.DataFrame(rows)
    amounts = pd.DataFrame({"total": 100.0, "n_samples": 50, "covered": 40.0}, index=runs.index)
    amounts = amounts.assign(**{f"{t.name}_{role}": 20.0 for t in rf.TYPES for role in ("inside", "near")})
    pyogrio.write_dataframe(rf.build_table(runs, amounts), out / "run_features.gpkg", layer="run_features")
    (out / "run_features.json").write_text(json.dumps({
        "input": file_signature(out / "ski_nature_merged.gpkg"), "elevation": file_signature(out / "ski_elevation.gpkg"),
        "input_snapshot": "2026-11-08T21:21:00Z"}))


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A data folder with three runs (two of one resort, one far away in Canada), a lift, a run route and a run area."""
    out = tmp_path / "out"
    out.mkdir()
    near = GEOD.fwd(*UTAH, 90, 300)[:2]
    w1, w3 = path_of((0, 200)), path_of((0, 50), start=WHISTLER)
    w2 = shapely.MultiLineString([path_of((0, 100), start=near), path_of((0, 90), start=GEOD.fwd(*near, 0, 110)[:2])])
    conflicts = {"piste:difficulty": {"values": ["easy", "Intermediate "], "chosen": "Intermediate "}}
    write_layers(
        out / "ski_nature_merged.gpkg",
        lines=[tag_row("1", w1, name="Easy Street", piste_difficulty="easy", piste_grooming="classic",
                       other_tags="{'lit': 'yes', 'oneway': 'no'}"),
               tag_row("2", w2, piste_name="Deep Glade", piste_difficulty="Intermediate ", highway="track",
                       merged_ids="w2;w22", merged_count=2, merge_conflicts=json.dumps(conflicts),
                       other_tags="{'piste:abandoned': 'yes', 'piste:difficulty:signed': \"it's easy\"}"),
               tag_row("3", w3, piste_type="downhill;nordic"),
               tag_row("4", w1, piste_type=None, aerialway="chair_lift"), tag_row("5", w1, piste_type="nordic")],
        multilinestrings=[{"osm_id": "6", "name": None, "piste_name": None, "piste_type": "downhill", "geometry": w2}],
        multipolygons=[{"osm_id": None, "osm_way_id": "7", "name": None, "piste_name": None, "piste_type": "downhill",
                        "aerialway": None, "landuse": None, "geometry": w1.buffer(0.001)}])
    samples = [sample_rows("w4", [5.0] * 21, kind="lift"), sample_rows("w1", np.linspace(5, 33.3, 21)),
               sample_rows("w2", [12.0] * 11), sample_rows("w2", [41.0] * 10, part=1), sample_rows("w3", [22.0] * 6)]
    write_samples(out / "ski_elevation.gpkg", *samples)
    write_run_features(out, [
        {"osm_key": "w1", "geometry": w1, "name": "Easy Street", "resort": "X", "vertical_datum": "NAVD88"},
        {"osm_key": "w2", "geometry": w2, "name": "Deep Glade", "resort": "X", "vertical_datum": "NAVD88",
         "gladed": "yes", "flags": "steep;coarse"},
        {"osm_key": "w3", "geometry": w3, "name": None, "resort": None, "vertical_datum": "CGVD2013"},
    ], pd.concat(samples))
    monkeypatch.setattr(bd, "read_feature_ids", lambda: {"w1": "w1", "w2": "w22"})
    return tmp_path


def build(data_dir, *options):
    bd.main(["--data-dir", str(data_dir), *options])
    return data_dir / "model" / "difficulty_dataset.csv"


def test_build_writes_one_row_per_run_line(data_dir):
    df = mc.read_table(build(data_dir)).set_index("osm_key")
    assert df.index.tolist() == ["w1", "w2", "w3"]
    assert df["difficulty_raw"].tolist()[:2] == ["easy", "Intermediate "] and pd.isna(df.loc["w3", "difficulty_raw"])
    assert df.loc["w1", "group_id"] == df.loc["w2", "group_id"] != df.loc["w3", "group_id"]
    assert df["country"].tolist() == ["US", "US", "CA"]
    assert df["feature_id"].tolist()[:2] == ["w1", "w22"] and pd.isna(df.loc["w3", "feature_id"])
    assert df.loc["w2", ["lifecycle", "tag_keys", "label_conflict_values", "merged_ids"]].tolist() == [
        "piste:abandoned", "piste:abandoned;piste:difficulty:signed", "easy;Intermediate ", "w2;w22"]
    assert df["has_label_like_tag"].tolist() == [0, 1, 0] and df["is_road"].tolist() == [0, 1, 0]
    assert df["gladed"].tolist() == [0, 1, 0] and df.loc["w2", "gladed_tag"] == "yes"
    assert df["grooming_cat"].tolist() == ["classic", "untagged", "untagged"] and df["lit"].tolist() == [1, 0, 0]
    assert df["dem_coarse"].tolist() == [0, 1, 0] and df.loc["w2", "elevation_flags"] == "steep;coarse"
    # Two counts of samples, and descent in skiing direction beside the one in drawn direction.
    assert df["n_coverage_samples"].tolist() == [50] * 3 and df["n_slope_samples"].tolist() == [21, 21, 6]
    assert df["descent_m"].tolist() == [80] * 3 and df["descent_drawn_m"].tolist() == [2] * 3
    assert df["n_parts"].tolist() == [1, 2, 1] and df.loc["w3", "slope_p50_deg"] == 22
    # The stored average grade is kept; for the run of two parts the predictor comes from its descent and climb.
    assert df["avg_grade_drawn_pct"].tolist() == [1] * 3 and df["avg_grade_pct"].tolist()[::2] == [1, 1]
    assert df.loc["w2", "avg_grade_pct"] == pytest.approx(100 * (80 - 2) / df.loc["w2", "length_m"])


def test_dataset_says_line_or_area_but_no_model_reads_it(data_dir):
    df = mc.read_table(build(data_dir))
    assert df["mapped_as"].tolist() == ["line"] * 3
    assert df["path_length_m"].isna().all()             # only a run area has a path
    assert not {"mapped_as", "path_length_m"} & {c for block in mc.BLOCKS.values() for c in block}


def test_build_has_every_candidate_predictor_and_no_check_columns(data_dir):
    columns = set(pd.read_csv(build(data_dir), nrows=0).columns)
    wanted = set(mc.ALLOWLIST) | set(mc.BLOCKS["X1"] + mc.BLOCKS["X2"])
    assert wanted - columns == set(mc.BLOCKS["G"])                      # local context is added by clean_dataset.py
    assert {"n_samples", "aerialway", "geometry", "other_tags", "merge_conflicts"}.isdisjoint(columns)
    assert not [c for c in columns if c.startswith("chk_") or c.endswith(("_x", "_y"))]


def test_build_manifest(data_dir):
    path = build(data_dir)
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert {"input_snapshot", "inputs", "rules_hash", "rows_by_raw_label", "groups", "untagged_counts",
            "feature_ids_attached"} <= set(manifest)
    assert manifest["input_snapshot"] == "2026-11-08T21:21:00Z" and manifest["feature_ids_attached"] is True
    assert manifest["inputs"] == {name: file_signature(data_dir / "out" / f"{name}.gpkg")
                                  for name in ("ski_nature_merged", "ski_elevation", "run_features")}
    assert manifest["rows_by_raw_label"] == {"easy": 1, "Intermediate ": 1, "(no label)": 1}
    assert manifest["groups"]["n_groups"] == 2 and set(manifest["groups"]) == {"n_groups", "largest_share", "rebuilt"}
    assert manifest["untagged_counts"] == {"gladed": 2, "grooming_cat": 2, "lit": 2, "oneway": 2, "is_road": 2}


def test_build_without_a_database(data_dir, monkeypatch):
    monkeypatch.setattr(bd, "read_feature_ids", lambda: None)
    path = build(data_dir)
    assert mc.read_table(path)["feature_id"].isna().all()
    assert json.loads(path.with_suffix(".json").read_text())["feature_ids_attached"] is False


def no_scan(*args, **kwargs):
    raise AssertionError("the samples were read again")


def test_second_build_does_nothing_and_a_forced_one_reuses_the_samples(data_dir, monkeypatch):
    path = build(data_dir)
    before, written = path.read_bytes(), path.stat().st_mtime_ns
    monkeypatch.setattr(bd, "iter_run_samples", no_scan)
    build(data_dir)
    assert path.stat().st_mtime_ns == written
    build(data_dir, "--force")
    assert path.stat().st_mtime_ns != written and path.read_bytes() == before       # to the last digit


def test_rules_cover_the_settings_and_all_code_behind_the_figures():
    assert bd.rules()["config_hash"] == mc.config_hash()
    assert set(bd.rules()["code_md5"]) == {"build_dataset.py", "model_config.py", "sample_features.py", "run_groups.py",
                                           "elevation.py"}


def test_changed_rules_rebuild_the_dataset(data_dir, monkeypatch):
    path = build(data_dir)
    written = path.stat().st_mtime_ns
    monkeypatch.setattr(mc, "GROUP_LINK_M", 100)
    build(data_dir)
    assert path.stat().st_mtime_ns != written


def test_changed_input_rebuilds_the_dataset(data_dir):
    path = build(data_dir)
    features = data_dir / "out" / "run_features.gpkg"
    changed = pyogrio.read_dataframe(features, layer="run_features", read_geometry=False).assign(resort="Y")
    features.unlink()
    pyogrio.write_dataframe(changed, features, layer="run_features")
    build(data_dir)
    assert mc.read_table(path)["resort"].tolist() == ["Y"] * 3


@pytest.mark.parametrize("part", ["elevation", "sample_features.py", "model_config.py", "elevation.py"])
def test_samples_are_read_again_when_their_file_or_code_changed(data_dir, monkeypatch, part):
    build(data_dir)
    cache = data_dir / "model" / "run_sample_features.json"
    recorded = json.loads(cache.read_text())
    assert set(recorded) == {"elevation", "sample_features.py", "model_config.py", "elevation.py"}
    cache.write_text(json.dumps(recorded | {part: "something else"}))
    monkeypatch.setattr(bd, "iter_run_samples", no_scan)
    with pytest.raises(AssertionError, match="read again"):
        build(data_dir, "--force")


def test_report_writes_nothing(data_dir, capsys):
    build(data_dir, "--report")
    assert not (data_dir / "model").exists() and '"n_groups": 2' in capsys.readouterr().out


def test_failed_self_check_stops_before_writing(data_dir, monkeypatch):
    monkeypatch.setattr(bd, "self_checks", lambda df, n_runs: ["something is off"])
    with pytest.raises(SystemExit, match="nothing written"):
        build(data_dir)
    assert not (data_dir / "model").exists()


def test_old_run_features_without_bands_are_refused(data_dir):
    path = data_dir / "out" / "run_features.gpkg"
    old = pyogrio.read_dataframe(path, layer="run_features", read_geometry=False)
    path.unlink()
    pyogrio.write_dataframe(old.drop(columns=["slope_over_30_pct", "along_10_20_pct"]), path, layer="run_features")
    with pytest.raises(SystemExit, match="has no slope_over_30_pct, along_10_20_pct. Run osm_data/elevation.py first"):
        build(data_dir)


def test_changed_elevation_file_is_refused(data_dir):
    write_samples(data_dir / "out" / "ski_elevation.gpkg", sample_rows("w1", [10.0] * 21))
    with pytest.raises(SystemExit, match="ski_elevation.gpkg.*run_features.py"):
        build(data_dir)
    assert not (data_dir / "model").exists()


def test_missing_input_names_the_script_to_run(data_dir):
    (data_dir / "out" / "ski_elevation.gpkg").unlink()
    with pytest.raises(SystemExit, match="ski_elevation.gpkg.*osm_data/elevation.py"):
        build(data_dir)
