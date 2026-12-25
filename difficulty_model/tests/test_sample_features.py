"""Tests for sample_features.py: steepness figures of run lines and run areas on synthetic samples.

Run with:  python -m pytest difficulty_model/tests
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))
sys.path.insert(0, str(PACKAGE_DIR.parent / "osm_data"))

import elevation as el  # noqa: E402
import model_config as mc  # noqa: E402
import sample_features as sf  # noqa: E402

DERIVED_BANDS = ["slope_0_10_pct", "slope_over_10_pct", "along_under_10_pct", "along_over_10_pct"]


def uniform(n, step, slope, along=None):
    d = np.arange(n) * step
    return np.zeros(n, int), d, np.full(n, slope), np.full(n, slope if along is None else along), np.zeros(n)


def join(*runs):
    """One run whose parts are the given runs, in order."""
    part = np.concatenate([np.full(len(run[0]), p) for p, run in enumerate(runs)])
    return part, *(np.concatenate(arrays) for arrays in list(zip(*runs))[1:])


def profile(*blocks):
    """One part at 1 m spacing: for each (metres, degrees) block, that many samples of that slope."""
    slope = np.concatenate([np.full(n, float(deg)) for n, deg in blocks])
    return np.zeros(len(slope), int), np.arange(len(slope)) * 1.0, slope, slope.copy(), np.zeros(len(slope))


def uneven(rng, n):
    """One part of n samples 0.2 to 12 m apart with random angles; along is never steeper than the ground."""
    slope = rng.uniform(0, 60, n)
    return (np.zeros(n, int), np.concatenate([[0], np.cumsum(rng.uniform(0.2, 12, n - 1))]), slope,
            slope * rng.uniform(-1, 1, n), slope * rng.uniform(-1, 1, n))


def test_constant_slope_run():
    f = sf.run_sample_features(*uniform(301, 1.0, 25.0))
    assert f["slope_p50_deg"] == f["slope_p99_deg"] == 25 and f["slope_sd_deg"] == 0
    assert f["steepest_50m_deg"] == f["steepest_200m_deg"] == 25
    assert f["longest_over_25_m"] == pytest.approx(300) and f["len_over_30_m"] == 0
    assert f["fall_line_ratio"] == 1 and f["flat_pct"] == 0 and f["slope_over_10_pct"] == 100
    assert f["n_slope_samples"] == 301


def test_steep_pitch_in_a_gentle_run():
    part, d, slope, along, cross = uniform(401, 1.0, 10.0)
    slope[100:201] = along[100:201] = 35.0          # a 100 m pitch
    f = sf.run_sample_features(part, d, slope, along, cross)
    assert f["steepest_100m_deg"] == pytest.approx(35, abs=0.3)
    assert f["steepest_200m_deg"] == pytest.approx(22.5, abs=0.3)
    assert f["longest_over_30_m"] == pytest.approx(100, abs=1.5)
    assert f["chk_slope_30_40_pct"] == pytest.approx(25, abs=0.3)


def test_traverse_across_a_steep_face():
    f = sf.run_sample_features(*uniform(201, 1.0, 30.0, along=2.0))
    assert f["traverse_pct"] == 100 and f["fall_line_ratio"] == pytest.approx(2 / 30)
    assert f["chk_slope_over_20_pct"] == 100 and f["chk_along_over_20_pct"] == 0 and f["along_under_10_pct"] == 100


def test_coarse_and_short_runs_do_not_crash():
    f = sf.run_sample_features(*uniform(4, 30.0, 20.0))           # 90 m on 30 m data
    assert np.isnan(f["steepest_50m_deg"]) and f["steepest_100m_deg"] == 20 and f["sample_spacing_m"] == 30
    one = sf.run_sample_features(*uniform(1, 1.0, 20.0))
    assert all(np.isnan(v) or v == 0 or k in ("n_parts", "sample_spacing_m", "n_slope_samples") for k, v in one.items())


def test_run_of_short_parts_uses_the_whole_run_mean():
    f = sf.run_sample_features(*join(*(uniform(81, 1.0, deg) for deg in (10.0, 20.0, 30.0))))
    assert f["steepest_100m_deg"] == pytest.approx(20, abs=0.3) and f["n_parts"] == 3
    assert f["steepest_50m_deg"] == 30                            # 50 m fit on every part


def test_gaps_under_5m_are_bridged_and_parts_are_separate():
    first = profile((20, 10), (30, 35), (3, 20), (27, 35))        # steep for 60 m, with a 3 m dip, up to its end
    second = profile((40, 35), (20, 10))                          # steep from its start
    f = sf.run_sample_features(*join(first, second))
    assert f["longest_over_30_m"] == pytest.approx(60, abs=1)     # not 27, and not 100 across the two parts
    assert f["len_over_30_m"] == pytest.approx(97, abs=1)         # the dip itself is not steep ground
    wide = sf.run_sample_features(*profile((20, 10), (30, 35), (6, 20), (27, 35), (20, 10)))
    assert wide["longest_over_30_m"] == 30                        # a 6 m dip ends the stretch


def test_only_dips_between_steep_ground_are_bridged():
    f = sf.run_sample_features(*profile((3, 10), (40, 35), (3, 10)))
    assert f["longest_over_30_m"] == 40                           # the short gentle ends are not part of it
    assert sf.run_sample_features(*profile((3, 10), (3, 20)))["longest_over_30_m"] == 0


@pytest.mark.parametrize("run", [uniform(301, 1.0, 25.0), uniform(4, 30.0, 20.0), uniform(1, 1.0, 20.0)])
def test_every_run_gets_the_same_columns(run):
    columns = (mc.BLOCKS["C"] + DERIVED_BANDS + ["n_parts", "n_slope_samples", "sample_spacing_m"]
               + [f"chk_{c}" for c in el.BAND_COLUMNS])
    f = sf.run_sample_features(*run)
    assert set(f) == set(columns) and list(f) == sf.SAMPLE_FEATURE_COLUMNS
    # A run that can be measured has every figure; only the 50 m pitch needs closely spaced samples.
    if len(run[0]) > 1:
        assert {c for c, v in f.items() if np.isnan(v)} <= {"steepest_50m_deg"}


def test_figures_are_shares_of_length_on_uneven_samples():
    # 100 m with three of its five samples in the first 10 m; they stand for 2.5, 5, 27.5, 45 and 20 m.
    part, d = np.zeros(5, int), np.array([0.0, 5.0, 10.0, 60.0, 100.0])
    slope = np.array([4.0, 12.0, 45.0, 25.0, 16.0])
    along = np.array([3.0, -6.0, 41.0, -3.0, 4.0])
    cross = np.array([1.0, -10.0, 18.0, -24.0, 15.0])
    f = sf.run_sample_features(part, d, slope, along, cross)
    assert (f["slope_0_10_pct"], f["slope_over_10_pct"], f["along_over_10_pct"], f["along_under_10_pct"]) == (
        2.5, 97.5, 27.5, 72.5)
    assert (f["flat_pct"], f["uphill_pct"], f["traverse_pct"]) == (2.5, 50, 65)
    assert f["len_over_30_m"] == 27.5 and f["longest_over_25_m"] == 72.5
    assert f["cross_mean_abs_deg"] == pytest.approx((2.5 * 1 + 5 * 10 + 27.5 * 18 + 45 * 24 + 20 * 15) / 100)
    mean = (2.5 * 4 + 5 * 12 + 27.5 * 45 + 45 * 25 + 20 * 16) / 100
    assert f["fall_line_ratio"] == pytest.approx((2.5 * 3 + 27.5 * 41 + 20 * 4) / 100 / mean)
    assert f["slope_sd_deg"] == pytest.approx(np.sqrt(np.average((slope - mean) ** 2, weights=el.sample_weights(d))))
    assert f["steepest_100m_deg"] == pytest.approx(mean) and f["sample_spacing_m"] == 22.5
    # Sorted by slope the samples' middles lie at 1.25, 5, 17.5, 50 and 86.25% of the length.
    assert f["slope_p50_deg"] == pytest.approx(25) and f["slope_p95_deg"] == f["slope_p99_deg"] == 45
    assert f["slope_p75_deg"] == pytest.approx(25 + 20 * (75 - 50) / (86.25 - 50))


def test_bands_agree_with_the_pipeline():
    rng = np.random.default_rng(mc.SEED)
    run = join(uneven(rng, 40), uneven(rng, 7), uneven(rng, 1))
    part, d, slope, along, _ = run
    f = sf.run_sample_features(*run)
    weight = np.concatenate([el.sample_weights(d[part == p]) for p in range(3)])
    stored = el.slope_bands(slope, weight) | el.slope_bands(along, weight, prefix="along")
    assert {c: f[f"chk_{c}"] for c in el.BAND_COLUMNS} == {c: round(v, 3) for c, v in stored.items()}
    for kind, rest in (("slope", "slope_0_10_pct"), ("along", "along_under_10_pct")):
        bands = [f[f"chk_{c}"] for c in el.BAND_COLUMNS if c.startswith(kind) and "over" not in c]
        assert f[f"{kind}_over_10_pct"] == pytest.approx(sum(bands), abs=0.005)
        assert f[rest] == round(100 - f[f"{kind}_over_10_pct"], 3)


def test_shares_stay_within_0_and_100():
    rng = np.random.default_rng(mc.SEED)
    for n in range(2, 60):
        part, d, slope, along, cross = uneven(rng, n)
        for angle in (slope, slope + 10, slope / 10):             # mixed, all over 10 and all under 10 degrees
            f = sf.run_sample_features(part, d, angle, along, cross)
            shares = [v for c, v in f.items() if c.endswith("_pct")]
            assert min(shares) >= 0 and max(shares) <= 100 and shares == [round(v, 3) for v in shares]


def test_steepest_stretch_matches_a_slow_search():
    rng = np.random.default_rng(mc.SEED)
    run = part, d, slope, along, _ = join(uneven(rng, 60), uneven(rng, 45), uneven(rng, 5))
    d[:] = d * 0.9                                                # so the 5-sample part is under 50 m
    f = sf.run_sample_features(*run)
    for column, values, window in (("steepest_50m_deg", slope, 50), ("steepest_100m_deg", slope, 100),
                                   ("steepest_200m_deg", slope, 200), ("steepest_100m_along_deg", along, 100)):
        best = -np.inf
        for p in range(3):
            at, v = d[part == p], values[part == p]
            middle = np.concatenate([at[:1], (at[1:] + at[:-1]) / 2, at[-1:]])     # ends of each sample's stretch
            for start in np.arange(0, at[-1] - window, 0.05):
                inside = np.clip(np.minimum(middle[1:], start + window) - np.maximum(middle[:-1], start), 0, None)
                best = max(best, (inside * v).sum() / window)
        assert best <= f[column] + 1e-9 and f[column] == pytest.approx(best, abs=0.05)


def test_parts_shorter_than_the_window_do_not_set_the_steepest_stretch():
    f = sf.run_sample_features(*join(uniform(151, 1.0, 15.0), uniform(61, 1.0, 40.0)))
    assert f["steepest_100m_deg"] == 15 and f["steepest_50m_deg"] == 40
    assert f["steepest_200m_deg"] == pytest.approx((150 * 15 + 60 * 40) / 210)     # no part is that long


def test_uphill_run_and_level_ground():
    up = sf.run_sample_features(*uniform(101, 1.0, 20.0, along=-12.0))
    assert up["uphill_pct"] == up["along_under_10_pct"] == 100 and up["fall_line_ratio"] == 0
    assert up["traverse_pct"] == 0                                 # climbing a face is not crossing it
    assert up["along_p50_deg"] == up["steepest_100m_along_deg"] == -12
    level = sf.run_sample_features(*uniform(101, 1.0, 0.0))
    assert np.isnan(level["fall_line_ratio"]) and level["flat_pct"] == level["slope_0_10_pct"] == 100


def test_samples_without_a_slope_are_left_out_with_their_length():
    part, d, slope, along, cross = profile((101, 20), (10, 0), (101, 20))
    slope[101:111] = along[101:111] = cross[101:111] = np.nan
    f = sf.run_sample_features(part, d, slope, along, cross)
    assert f["n_slope_samples"] == 202 and f["slope_p50_deg"] == f["steepest_200m_deg"] == 20
    assert f["chk_slope_20_30_pct"] == f["slope_over_10_pct"] == 100
    nothing = sf.run_sample_features(part, d, np.full(212, np.nan), np.full(212, np.nan), np.full(212, np.nan))
    assert nothing["n_slope_samples"] == 0 and nothing["n_parts"] == 1 and np.isnan(nothing["slope_p50_deg"])


# ---------------------------------------------------------------- run areas

GROUND = np.array([10.0, 20.0, 30.0, 40.0])
NO_ANGLE = np.full(4, np.nan)


def straight_path(n=301):
    """A path of n - 1 metres with the same angles everywhere."""
    return (np.zeros(n, int), np.arange(n, dtype=float), np.full(n, 25.5), np.full(n, 25.0), np.full(n, 5.0))


def test_area_with_a_path_takes_the_ground_from_its_cells_and_the_rest_from_the_path():
    f = sf.area_sample_features(GROUND, np.ones(4), NO_ANGLE, NO_ANGLE, straight_path())
    assert set(f) == set(sf.SAMPLE_FEATURE_COLUMNS)
    assert f["slope_p50_deg"] == pytest.approx(25) and f["slope_sd_deg"] == pytest.approx(math.sqrt(125))
    assert f["slope_over_10_pct"] == 100 and f["flat_pct"] == 0 and f["chk_slope_over_30_pct"] == 50
    assert f["along_p50_deg"] == 25 and f["chk_along_over_20_pct"] == 100 and f["cross_mean_abs_deg"] == 5
    assert f["steepest_100m_deg"] == pytest.approx(25.5) and f["longest_over_25_m"] == pytest.approx(300)
    assert f["len_over_30_m"] == 0 and f["fall_line_ratio"] == pytest.approx(25 / 25.5)
    assert f["n_parts"] == 1 and f["n_slope_samples"] == 4 and f["sample_spacing_m"] == 1


def test_area_cells_count_by_their_weight():
    f = sf.area_sample_features(GROUND, np.array([3.0, 1, 0, 0]), NO_ANGLE, NO_ANGLE, straight_path())
    assert f["chk_slope_10_20_pct"] == 75 and f["chk_slope_20_30_pct"] == 25


def test_area_with_the_straight_direction_has_no_stretches():
    f = sf.area_sample_features(GROUND, np.ones(4), np.array([-5.0, 0, 10, 20]), np.array([1.0, -1, 3, -3]), None)
    assert f["along_over_10_pct"] == 50 and f["uphill_pct"] == 25 and f["traverse_pct"] == 25
    assert f["fall_line_ratio"] == pytest.approx(7.5 / 25) and f["cross_mean_abs_deg"] == 2
    empty = {c for c, value in f.items() if math.isnan(value)}
    assert empty == {"steepest_50m_deg", "steepest_100m_deg", "steepest_200m_deg", "steepest_100m_along_deg",
                     "longest_over_25_m", "longest_over_30_m", "len_over_30_m", "sample_spacing_m"}


def test_level_area_has_only_the_figures_of_its_ground():
    f = sf.area_sample_features(np.ones(4), np.ones(4), NO_ANGLE, NO_ANGLE, None)
    assert f["flat_pct"] == 100 and math.isnan(f["along_p50_deg"]) and math.isnan(f["fall_line_ratio"])


def test_area_cells_without_a_slope_are_left_out_with_their_ground():
    slope, along = np.array([10.0, 20, 30, np.nan]), np.array([5.0, 15, 25, np.nan])
    f = sf.area_sample_features(slope, np.array([1.0, 1, 2, 6]), along, along / 5, None)
    assert f["n_slope_samples"] == 3 and f["slope_over_10_pct"] == 100 and f["chk_slope_over_30_pct"] == 50
    assert f["along_over_10_pct"] == 75 and f["cross_mean_abs_deg"] == pytest.approx((1 + 3 + 2 * 5) / 4)
    nothing = sf.area_sample_features(NO_ANGLE, np.ones(4), NO_ANGLE, NO_ANGLE, None)
    assert list(nothing) == list(f) == sf.SAMPLE_FEATURE_COLUMNS
    assert {c: v for c, v in nothing.items() if not math.isnan(v)} == {"n_parts": 1, "n_slope_samples": 0}
