"""Groups of neighbouring runs, and how each run compares with its group.

A group is a resort and its neighbours: every run within reach of another is in the same one,
so runs without a resort get a group too. Whole groups are held out when models are tested,
because runs of one resort share its terrain and its way of rating them. The group is also
the yardstick of the local-context predictors (block G of model_config.BLOCKS), which say how
steep, long and high a run is beside its neighbours.

This module reads and writes no files; build_dataset.py assigns the groups and
clean_dataset.py works out the context.

Typical usage example:

    import run_groups as rg
    group_id, summary = rg.assign_groups(points, run_index, runs["resort"])
    context = rg.context_features(runs.assign(group_id=group_id))
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import model_config as mc

EARTH_RADIUS_M = 6_371_008.8    # mean radius; distances on this sphere are within about 0.5% of the true ones


def nearby_runs(xyz: np.ndarray, run_index: np.ndarray, reach_m: float) -> np.ndarray:
    """Find the pairs of runs that come close to each other.

    Args:
        xyz: (n, 3) array of points on the unit sphere.
        run_index: Which run each point belongs to.
        reach_m: Two runs are a pair when any point of one is within this distance of any
            point of the other, in metres along the ground.

    Returns:
        An (m, 2) array of run numbers. A pair can appear several times, and a run can be
        paired with itself.
    """
    chord = 2 * math.sin(reach_m / (2 * EARTH_RADIUS_M))    # the same distance straight through the unit sphere
    return run_index[cKDTree(xyz).query_pairs(chord, output_type="ndarray")]


def assign_groups(points: np.ndarray, run_index: np.ndarray, resort: pd.Series, link_m: float = mc.GROUP_LINK_M,
                  name_link_m: float = mc.NAME_LINK_M,
                  max_share: float = mc.MAX_GROUP_SHARE) -> tuple[np.ndarray, dict]:
    """Put every run in a group with its neighbours.

    Two runs are linked when any of their points are within link_m, or when they have the same
    resort name and points within name_link_m. A group is everything connected by such links,
    however long the chain. A group with more than max_share of the runs is built again once,
    with link_m / 2; if it is still too large after that, it stays.

    Args:
        points: (n, 2) array of longitude and latitude: start, middle and end of every run.
        run_index: Which run each point belongs to, as its position in resort.
        resort: Resort name of each run, missing for runs without one.
        link_m: Reach of the links between any two runs, in metres.
        name_link_m: Reach of the links between runs of one resort name, in metres.
        max_share: Largest share of all runs a group may hold before it is rebuilt.

    Returns:
        A (group, summary) tuple. group is one integer per run, numbered from 0 in the order
        in which the groups first appear. summary is ready for a JSON manifest: n_groups,
        largest_share (share of all runs in the largest group) and rebuilt, a list with an
        entry for every group that was too large: n_runs (its size before), n_groups (how many
        groups it became) and largest_share (share of all runs in the largest of those; above
        max_share when the rebuild did not help).
    """
    n_runs = len(resort)
    lon, lat = np.radians(points).T
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    point_resort = pd.Series(resort.to_numpy()[run_index])
    name_links = [nearby_runs(xyz[at], run_index[at], name_link_m)
                  for at in point_resort.groupby(point_resort).indices.values()]    # leaves out missing names

    def connect(reach_m: float) -> np.ndarray:
        """Number the groups that links of this reach and the name links make, one number per run."""
        a, b = np.concatenate([nearby_runs(xyz, run_index, reach_m), *name_links]).T
        return connected_components(coo_array((np.ones(len(a)), (a, b)), shape=(n_runs, n_runs)), directed=False)[1]

    group = connect(link_m)
    too_large = np.flatnonzero(np.bincount(group) > max_share * n_runs)
    rebuilt = []
    if len(too_large):
        # The name links stay: a rebuild without them would divide runs of one resort name within
        # name_link_m of each other, and exactly those parts have to be joined again.
        smaller = np.where(np.isin(group, too_large), n_runs + connect(link_m / 2), group)
        for large in too_large:
            sizes = np.unique(smaller[group == large], return_counts=True)[1]
            rebuilt.append({"n_runs": int(sizes.sum()), "n_groups": len(sizes),
                            "largest_share": float(sizes.max() / n_runs)})
        group = smaller
    group = pd.factorize(group)[0]
    return group, {"n_groups": int(group.max()) + 1, "largest_share": float(np.bincount(group).max() / n_runs),
                   "rebuilt": rebuilt}


def group_sizes(df: pd.DataFrame, min_runs: int = mc.MIN_GROUP_RUNS) -> pd.Series:
    """Count the runs each run is compared with, itself included.

    Only for texts that put a rank into words ("steeper than 81% of 143 runs"). It is not in the
    dataset, and no model knows it.

    Args:
        df: One row per run, with group_id and status. Dropped runs don't count.
        min_runs: Groups with fewer runs are too small to compare with.

    Returns:
        The size of each run's group, with the index of df. NaN for dropped runs and for runs of
        groups under min_runs, which have no rank either.
    """
    n_runs = df.loc[df["status"] != "dropped"].groupby("group_id")["group_id"].transform("size")
    return n_runs.where(n_runs >= min_runs).reindex(df.index)


def context_features(df: pd.DataFrame, min_runs: int = mc.MIN_GROUP_RUNS) -> pd.DataFrame:
    """Compare every run with the other runs of its group (block G).

    Only terrain is used, never a rating, so runs held out for testing can be included: the
    terrain around a run is known whenever a model is used.

    Args:
        df: One row per run, with group_id, slope_p90_deg, steepest_100m_deg, length_m,
            vertical_m, ele_min and ele_max. Other columns are ignored.
        min_runs: Groups with fewer runs are too small to compare with.

    Returns:
        The columns of block G, with the index of df. About the group: grp_vertical_m (its
        lowest to its highest point), grp_slope_p90_median and grp_slope_p90_iqr (75th minus 25th percentile of slope_p90_deg). About the run within
        it: *_grp_rank (percentile rank, 1 = the highest value of the group), slope_p90_grp_z
        (distance from the group's median in standard deviations, estimated from the quartiles
        and limited to GROUP_Z_LIMIT either way) and ele_top_rel (height of the run's top: 0 =
        the group's lowest point, 1 = its highest). ctx_missing is 1 for runs of groups under
        min_runs, whose other columns are NaN, and 0 otherwise.
    """
    groups = df.groupby("group_id")
    slope = groups["slope_p90_deg"]
    n_runs = slope.transform("size")
    lowest = groups["ele_min"].transform("min")
    vertical = groups["ele_max"].transform("max") - lowest
    median = slope.transform("median")
    iqr = slope.transform("quantile", 0.75) - slope.transform("quantile", 0.25)
    z = (df["slope_p90_deg"] - median) / (iqr / mc.IQR_PER_SD)
    out = pd.DataFrame({
        "grp_vertical_m": vertical,
        "grp_slope_p90_median": median,
        "grp_slope_p90_iqr": iqr,
        "slope_p90_grp_rank": slope.rank(pct=True),
        # At the median the distance is 0, also where the quartiles are equal and z would be 0 / 0.
        "slope_p90_grp_z": z.clip(-mc.GROUP_Z_LIMIT, mc.GROUP_Z_LIMIT).mask(df["slope_p90_deg"] == median, 0.0),
        "steepest_100m_grp_rank": groups["steepest_100m_deg"].rank(pct=True),
        "length_grp_rank": groups["length_m"].rank(pct=True),
        "vertical_grp_rank": groups["vertical_m"].rank(pct=True),
        "ele_top_rel": (df["ele_max"] - lowest) / vertical,
    }).where(n_runs >= min_runs)
    return out.assign(ctx_missing=(n_runs < min_runs).astype(int))
