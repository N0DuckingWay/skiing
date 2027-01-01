"""Tests for run_groups.py: spatial groups and local-context features on synthetic runs.

Run with:  python -m pytest difficulty_model/tests
"""

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import model_config as mc  # noqa: E402
import run_groups as rg  # noqa: E402

GEOD = pyproj.Geod(ellps="WGS84")
COLORADO = (-106.0, 39.6)
ALASKA = (-149.0, 61.0)     # a degree of longitude is only half as long as at the equator here


def runs_at(*places, base=COLORADO, length=100):
    """Points of straight runs that head north, one per (metres east, metres north) of base."""
    points = []
    for east, north in places:
        lon, lat, _ = GEOD.fwd(*base, 90, east)
        points += [GEOD.fwd(lon, lat, 0, north + along)[:2] for along in (0, length / 2, length)]
    return np.array(points), np.repeat(np.arange(len(places)), 3)


def names(*resorts):
    return pd.Series(resorts, dtype="str")


def make_frame(**slopes):
    """Runs of the given groups; in each, later runs are higher, taller and shorter.

    Args:
        **slopes: Group id -> slope_p90_deg of each of its runs.

    Returns:
        The columns context_features needs, with osm_key-like index labels.
    """
    df = pd.DataFrame([(group, slope, i) for group, values in slopes.items() for i, slope in enumerate(values)],
                      columns=["group_id", "slope_p90_deg", "i"])
    df = df.assign(steepest_100m_deg=df["slope_p90_deg"] + 5, length_m=1000.0 - 10 * df["i"],
                   vertical_m=100.0 + df["i"], ele_min=2000.0 + 10 * df["i"])
    df["ele_max"] = df["ele_min"] + df["vertical_m"]
    return df.drop(columns="i").set_axis([f"w{n}" for n in range(len(df))])


# ---------------------------------------------------------------- groups


def test_runs_within_2km_share_a_group_and_far_ones_do_not():
    g, _ = rg.assign_groups(*runs_at((0, 0), (1500, 0), (40_000, 0)), names(None, None, None), max_share=1.0)
    assert g[0] == g[1] != g[2]


@pytest.mark.parametrize("base", [COLORADO, ALASKA])
def test_the_2km_are_metres_at_any_latitude(base):
    near, _ = rg.assign_groups(*runs_at((0, 0), (1980, 0), base=base), names(None, None), max_share=1.0)
    far, _ = rg.assign_groups(*runs_at((0, 0), (2020, 0), base=base), names(None, None), max_share=1.0)
    assert near[0] == near[1] and far[0] != far[1]


def test_any_point_of_a_run_links_it():
    """The first run's end is 1 km from the second run's start; their other points are over 2 km apart."""
    g, _ = rg.assign_groups(*runs_at((0, 0), (0, 6000), length=5000), names(None, None), max_share=1.0)
    assert g[0] == g[1]


def test_neighbours_of_neighbours_share_a_group():
    g, _ = rg.assign_groups(*runs_at((0, 0), (3000, 0), (1500, 0)), names(None, None, None), max_share=1.0)
    assert g[0] == g[1] == g[2]


def test_same_resort_name_links_within_25km_only():
    g, _ = rg.assign_groups(*runs_at((0, 0), (10_000, 0), (300_000, 0)), names("X", "X", "X"), max_share=1.0)
    assert g[0] == g[1] != g[2]


def test_other_names_and_missing_names_do_not_link():
    g, summary = rg.assign_groups(*runs_at((0, 0), (10_000, 0), (0, 10_000), (10_000, 10_000)),
                                  names("X", "Y", None, None), max_share=1.0)
    assert len(set(g)) == summary["n_groups"] == 4


def test_runs_without_a_resort_join_their_neighbour():
    g, _ = rg.assign_groups(*runs_at((0, 0), (500, 0)), names("X", None), max_share=1.0)
    assert g[0] == g[1]


def test_oversized_component_is_rebuilt_without_name_links():
    # Going west to east: 2 runs of P, 1.2 km, 8 runs of P, 1.5 km, 10 runs of Q. Then 10 runs far from everything.
    p = [(-1200, 0), (-1200, 20)] + [(0, 20 * i) for i in range(8)]
    q = [(1500, 20 * i) for i in range(10)]
    far = [(0, 100_000 * i) for i in range(1, 11)]
    runs = runs_at(*p, *q, *far)
    resort = names(*["P"] * 10, *["Q"] * 10, *[None] * 10)

    whole, summary = rg.assign_groups(*runs, resort, max_share=1.0)
    assert len(set(whole[:20])) == 1 and summary == {"n_groups": 11, "largest_share": pytest.approx(20 / 30), "rebuilt": []}

    g, summary = rg.assign_groups(*runs, resort, max_share=0.5)
    assert len(set(g[:10])) == len(set(g[10:20])) == 1 and g[0] != g[10]    # P's two halves are joined by their name
    assert len(set(g)) == summary["n_groups"] == 12 and summary["largest_share"] == pytest.approx(10 / 30)
    assert summary["rebuilt"] == [{"n_runs": 20, "n_groups": 2, "largest_share": pytest.approx(10 / 30)}]


def test_only_the_oversized_component_is_rebuilt():
    """Two runs 1.5 km apart stay together although a component elsewhere is rebuilt at 1 km."""
    crowd = [(20 * i, 0) for i in range(8)]
    g, summary = rg.assign_groups(*runs_at(*crowd, (100_000, 0), (101_500, 0)), names(*[None] * 10), max_share=0.5)
    assert g[8] == g[9] and len(summary["rebuilt"]) == 1


def test_a_group_that_stays_oversized_is_kept_and_reported():
    g, summary = rg.assign_groups(*runs_at(*[(20 * i, 0) for i in range(8)], (100_000, 0)), names(*[None] * 9), max_share=0.5)
    assert len(set(g[:8])) == 1
    assert summary["largest_share"] == pytest.approx(8 / 9)
    assert summary["rebuilt"] == [{"n_runs": 8, "n_groups": 1, "largest_share": pytest.approx(8 / 9)}]


def test_group_ids_are_numbered_from_0_and_the_summary_fits_a_manifest():
    points, run_index = runs_at((0, 0), (40_000, 0), (500, 0), (80_000, 0))
    g, summary = rg.assign_groups(points, run_index, names(None, None, None, None), max_share=0.3)
    assert g.tolist() == [0, 1, 0, 2] and np.issubdtype(g.dtype, np.integer)
    assert json.loads(json.dumps(summary)) == summary

    shuffled = np.random.default_rng(0).permutation(len(points))     # points may come in any order
    again, _ = rg.assign_groups(points[shuffled], run_index[shuffled], names(None, None, None, None), max_share=0.3)
    assert again.tolist() == g.tolist()


# ---------------------------------------------------------------- local context


def test_context_features_never_use_labels():
    df = make_frame(big=range(10, 22), small=[15, 25, 35])
    out = rg.context_features(df)
    rng = np.random.default_rng(0)
    labelled = df.assign(y=rng.integers(0, 4, len(df)), difficulty_raw=rng.choice(["easy", "expert"], len(df)))
    pd.testing.assert_frame_equal(rg.context_features(labelled), out)
    assert "y" not in inspect.signature(rg.context_features).parameters

    small = df["group_id"] == "small"
    assert out.loc["w11", "slope_p90_grp_rank"] == 1.0                  # the steepest of the 12
    assert out.loc[small, "ctx_missing"].eq(1).all() and out.loc[small, "slope_p90_grp_rank"].isna().all()
    assert out["ele_top_rel"].dropna().between(0, 1).all()


def test_context_features_of_one_group_by_hand():
    df = make_frame(big=range(10, 22))      # slopes 10-21, lengths 1000-890, vertical 100-111, 2000-2221 m high
    out = rg.context_features(df)
    assert list(out.columns) == mc.BLOCKS["G"] and out.index.equals(df.index)
    group = ["grp_vertical_m", "grp_slope_p90_median", "grp_slope_p90_iqr", "ctx_missing"]
    assert (out[group] == [221, 15.5, 5.5, 0]).all(axis=None)

    first, last = out.iloc[0], out.iloc[-1]
    assert first["slope_p90_grp_rank"] == pytest.approx(1 / 12)
    assert first["length_grp_rank"] == last["steepest_100m_grp_rank"] == last["vertical_grp_rank"] == 1
    assert last["length_grp_rank"] == first["steepest_100m_grp_rank"] == first["vertical_grp_rank"] == pytest.approx(1 / 12)
    assert last["slope_p90_grp_z"] == pytest.approx(1.349) and first["slope_p90_grp_z"] == pytest.approx(-1.349)
    assert first["ele_top_rel"] == pytest.approx(100 / 221) and last["ele_top_rel"] == 1


def test_context_features_compare_runs_with_their_own_group_only():
    a, b = make_frame(a=range(10, 20)), make_frame(b=range(30, 45))
    both = pd.concat([a, b.set_axis([f"x{n}" for n in range(len(b))])])
    mixed = both.sample(frac=1, random_state=0)
    out = rg.context_features(mixed)
    assert out.index.equals(mixed.index)
    pd.testing.assert_frame_equal(out.loc[a.index], rg.context_features(a))


def test_group_sizes_leave_out_dropped_runs_and_small_groups():
    n = mc.MIN_GROUP_RUNS
    df = make_frame(enough=range(n + 1), few=range(n)).assign(status="model")
    few = df["group_id"] == "few"
    dropped = [df.index[~few][0], df.index[few][0]]
    df.loc[dropped, "status"] = "dropped"                               # leaves n and n - 1 runs
    sizes = rg.group_sizes(df)
    assert sizes.index.equals(df.index) and sizes[dropped].isna().all() and sizes[few].isna().all()
    assert (sizes[~few].drop(dropped[0]) == n).all()


def test_groups_need_enough_runs_for_context():
    df = make_frame(enough=range(mc.MIN_GROUP_RUNS), few=range(mc.MIN_GROUP_RUNS - 1))
    out, enough = rg.context_features(df), df["group_id"] == "enough"
    assert out[enough].notna().all(axis=None) and out.loc[enough, "ctx_missing"].eq(0).all()
    assert out.loc[~enough].drop(columns="ctx_missing").isna().all(axis=None) and out.loc[~enough, "ctx_missing"].eq(1).all()
    assert rg.context_features(df, min_runs=3)["ctx_missing"].eq(0).all()


def test_slope_z_is_limited():
    out = rg.context_features(make_frame(steep=[*range(10, 22), 80], gentle=[*range(40, 52), 0]))
    assert out.loc["w12", "slope_p90_grp_z"] == 4 and out.loc["w25", "slope_p90_grp_z"] == -4
    assert out["slope_p90_grp_z"].between(-4, 4).all()


def test_slope_z_where_most_runs_are_equally_steep():
    """With no spread between the quartiles, equal runs get 0 and the others the limit; nothing is missing."""
    out = rg.context_features(make_frame(g=[20] * 9 + [25]))
    assert out["slope_p90_grp_z"].tolist() == [0] * 9 + [4]
