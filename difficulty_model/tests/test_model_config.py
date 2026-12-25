"""Tests for model_config.py: label clean-up, the predictor allowlist, expected signs, the config hash.

Run with:  python -m pytest difficulty_model/tests
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))
sys.path.insert(0, str(PACKAGE_DIR.parent / "osm_data"))

import model_config as mc  # noqa: E402
from elevation import BAND_COLUMNS, COARSE_RES_M, FINE_RES_M  # noqa: E402
from run_features import TYPES  # noqa: E402


def test_label_normalisation():
    assert mc.normalize_label("Intermediate ") == ("intermediate", "repaired")
    assert mc.normalize_label("easy;intermediate") == ("intermediate", "repaired")
    assert mc.normalize_label("advanced") == ("advanced", "ok")
    assert mc.normalize_label(None) == (None, "unlabelled")
    assert mc.normalize_label("purple") == (None, "unknown")
    assert mc.normalize_label("freeride") == ("freeride", "ok")


@pytest.mark.parametrize("raw, expected", [
    ("extreme, expert", ("extreme", "repaired")),       # same class, but extreme is the harder label
    ("novice;easy", ("easy", "repaired")),
    ("expert;freeride", ("expert", "repaired")),        # freeride gives way to a value on the scale
    ("freeride;purple", ("freeride", "repaired")),
    ("purple;easy", ("easy", "repaired")),              # unknown entries of a list are ignored
    ("purple;green", (None, "unknown")),
    ("  ", (None, "unlabelled")),
    (" ; ", (None, "unlabelled")),
    (float("nan"), (None, "unlabelled")),               # how pandas reads an empty cell
])
def test_label_lists_and_blanks(raw, expected):
    assert mc.normalize_label(raw) == expected


def test_every_known_label_has_a_class_or_is_score_only():
    assert set(mc.TARGET6_ORDER) == set(mc.TARGET_MAP) and not set(mc.SCORE_ONLY_LABELS) & set(mc.TARGET_MAP)
    classes = [mc.TARGET_MAP[label] for label in mc.TARGET6_ORDER]
    assert classes == sorted(classes) and set(classes) == set(range(len(mc.CLASS_NAMES)))


def test_no_label_derived_name_in_the_allowlist():
    assert not [c for c in mc.ALLOWLIST if re.search(mc.LABEL_KEY_PATTERN, c)]
    assert not set(mc.ALLOWLIST) & mc.NEVER_COLUMNS
    assert not [c for c in mc.ALLOWLIST if c.startswith(("name_", "merge", "resort"))]
    assert not set(mc.BLOCKS["X1"] + mc.BLOCKS["X2"]) & set(mc.ALLOWLIST)
    # 'lon' or 'lat' inside a name is fine.
    assert {"along_p90_deg", "along_over_30_pct", "along_under_10_pct", "flat_pct",
            "longest_over_30_m"} <= set(mc.ALLOWLIST)


def test_allowlist_is_blocks_a_to_j_without_repeats():
    assert mc.ALLOWLIST == [c for block in "ABCDEFGHIJ" for c in mc.BLOCKS[block]]
    assert len(mc.ALLOWLIST) == len(set(mc.ALLOWLIST))
    assert set(mc.BLOCKS) == set("ABCDEFGHIJ") | {"X1", "X2"} and mc.BLOCKS["X2"] == list(mc.NAME_KEYWORDS)


def test_area_predictors_are_named_in_the_config():
    assert "is_area" in mc.ALLOWLIST and set(mc.PATH_PREDICTORS) <= set(mc.ALLOWLIST)


def test_is_area_must_earn_its_place():
    """Whether a run is mapped as an area joins the lists like the tags and the local context: only if it helps."""
    assert mc.BLOCKS["J"] == ["is_area"] and mc.OPTIONAL_BLOCKS == ("F", "G", "J")
    assert mc.EXPECTED_SIGN["is_area"] == 0


def test_path_predictors_are_the_stretches_and_what_needs_a_start_and_an_end():
    stretches = {c for c in mc.BLOCKS["C"] if c.startswith(("steepest_", "longest_", "len_over_"))}
    assert set(mc.PATH_PREDICTORS) == stretches | {"descent_m", "ascent_share", "sinuosity"}
    assert len(mc.PATH_PREDICTORS) == len(set(mc.PATH_PREDICTORS)) == 10


def test_blocks_name_the_columns_the_pipeline_writes():
    derived = {"slope_0_10_pct", "slope_over_10_pct", "along_under_10_pct", "along_over_10_pct"}
    assert set(mc.BLOCKS["B"]) == set(BAND_COLUMNS) | derived
    shares = {f"{t.name}_inside_pct" for t in TYPES if t.area} | {f"{t.name}_near_pct" for t in TYPES}
    shares -= {"ski_area_inside_pct", "ski_area_near_pct"}
    assert set(mc.BLOCKS["E"]) == shares | {"unmapped_pct", "forest_total_pct"}


def test_linear_models_keep_only_the_cumulative_bands():
    kept = set(mc.BLOCKS["B"]) - set(mc.LINEAR_EXCLUDE)
    assert kept == {f"{kind}_over_{deg}_pct" for kind in ("slope", "along") for deg in (10, 20, 30, 40)}
    assert set(mc.LINEAR_EXCLUDE) <= set(mc.BLOCKS["B"]) and len(mc.LINEAR_EXCLUDE) == 12


def test_expected_sign_covers_the_allowlist():
    assert set(mc.EXPECTED_SIGN) == set(mc.ALLOWLIST)
    assert all(mc.EXPECTED_SIGN[c] == 1 for c in mc.MONOTONE_UP)


def test_expected_signs_other_than_steeper_is_harder():
    assert {c for c, sign in mc.EXPECTED_SIGN.items() if sign == 1} == set(mc.MONOTONE_UP)
    easier = {c for c, sign in mc.EXPECTED_SIGN.items() if sign == -1}
    assert easier == {"slope_0_10_pct", "along_under_10_pct", "flat_pct"}
    assert mc.EXPECTED_SIGN["cross_p90_deg"] == mc.EXPECTED_SIGN["slope_10_20_pct"] == mc.EXPECTED_SIGN["length_m"] == 0
    assert {"max_grade_pct", "along_over_40_pct", "slope_p50_deg", "steepest_100m_along_deg", "longest_over_25_m",
            "slope_p90_grp_z"} <= set(mc.MONOTONE_UP)


def test_steepness_spread_is_no_level_but_total_steep_length_is():
    """slope_sd_deg says how uneven a run is, not how steep; len_over_30_m is a length of steep ground."""
    assert "slope_sd_deg" not in mc.MONOTONE_UP and mc.EXPECTED_SIGN["slope_sd_deg"] == 0
    assert "len_over_30_m" in mc.MONOTONE_UP and mc.EXPECTED_SIGN["len_over_30_m"] == 1


def test_every_family_has_a_complexity_order():
    assert set(mc.COMPLEXITY) == set(mc.FAMILY_SIMPLICITY)
    assert {sign for order in mc.COMPLEXITY.values() for sign in order.values()} == {1, -1}


def test_bands_of_the_segments_rise_and_have_no_gap():
    for bands in mc.SEGMENT_BANDS.values():
        *limits, last = bands.values()
        assert last is None and limits == sorted(set(limits))
    assert list(mc.SEGMENT_BANDS["dem_class"].values()) == [FINE_RES_M, COARSE_RES_M, None]


def test_config_hash_is_stable():
    assert mc.config_hash() == mc.config_hash() and len(mc.config_hash()) == 32


def test_config_hash_is_the_same_in_another_process():
    """Python orders sets of text differently in every process; the hash must not follow that."""
    for seed in ("1", "2"):
        out = subprocess.run([sys.executable, "-c", "import model_config; print(model_config.config_hash())"],
                             cwd=PACKAGE_DIR, env=os.environ | {"PYTHONHASHSEED": seed},
                             check=True, capture_output=True, text=True)
        assert out.stdout.strip() == mc.config_hash()


@pytest.mark.parametrize("name, value", [
    ("SEED", 1),
    ("TARGET_MAP", {"novice": 0, "easy": 1}),
    ("NEVER_COLUMNS", {"name"}),
    ("A_CONSTANT_OF_A_LATER_TASK", 0.5),
])
def test_config_hash_follows_every_constant(monkeypatch, name, value):
    before = mc.config_hash()
    monkeypatch.setattr(mc, name, value, raising=False)
    assert mc.config_hash() != before


def test_config_hash_follows_the_order_inside_complexity(monkeypatch):
    """The order decides which of two settings counts as simpler."""
    before = mc.config_hash()
    order = mc.COMPLEXITY["F3"]
    first, second, *rest = order
    swapped = {name: order[name] for name in (second, first, *rest)}
    monkeypatch.setitem(mc.COMPLEXITY, "F3", swapped)
    assert swapped == order and mc.config_hash() != before      # equal as dicts, so only the order differs


def test_model_dir():
    assert mc.model_dir(Path("/d")) == Path("/d/model")
    assert mc.model_dir(Path("/d"), quick=True) == Path("/d/model/quick")


def test_read_table_keeps_ids_and_labels_as_text(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("osm_key,feature_id,group_id,difficulty_raw,label_conflict_values,y,slope_p90_deg\n"
                    "w1,,007,easy,,0,12.5\n"
                    "w2,,12,,,,30\n")
    df = mc.read_table(path)
    assert df["group_id"].tolist() == ["007", "12"] and df["osm_key"].tolist() == ["w1", "w2"]
    assert df["feature_id"].isna().all() and pd.api.types.is_string_dtype(df["feature_id"])
    assert mc.normalize_label(df.loc[1, "difficulty_raw"]) == (None, "unlabelled")
    assert df["y"].sum() == 0 and df["slope_p90_deg"].tolist() == [12.5, 30.0]
