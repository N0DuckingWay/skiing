"""Per-run steepness figures from the run's slope samples.

osm_data/elevation.py stores a point about every metre along each run (way_samples), with the
ground's own slope there and its slope along and across the run. This module turns the samples
of one run into the predictors of block C (model_config.BLOCKS) and the derived ones of block B.
It reads and writes no files; build_dataset.py calls it once per run.

Samples are unevenly spaced, so every share, mean and percentile weights each sample by the
length it stands for (elevation.sample_weights), as the pipeline's own steepness bands do.

Typical usage example:

    import sample_features as sf
    figures = sf.run_sample_features(part, dist_m, slope_deg, along_deg, cross_deg)
    figures["steepest_100m_deg"]    # mean slope of the run's steepest 100 m
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import model_config as mc  # noqa: E402
from elevation import BAND_COLUMNS, SLOPE_BAND_EDGES, sample_weights, slope_bands  # noqa: E402

GENTLEST_BAND_DEG = SLOPE_BAND_EDGES[0]     # where the pipeline's bands start (10 degrees)
SAMPLE_FEATURE_COLUMNS = (                  # what run_sample_features returns, in this order
    mc.BLOCKS["C"] + ["slope_0_10_pct", "slope_over_10_pct", "along_under_10_pct", "along_over_10_pct",
                      "n_parts", "n_slope_samples", "sample_spacing_m"]
    + [f"chk_{c}" for c in BAND_COLUMNS])   # the pipeline's bands, worked out again to check the stored ones


def split_parts(part: np.ndarray) -> list[slice]:
    """Find the samples of each part of a run.

    Args:
        part: Part number of each sample; the samples of a part follow each other.

    Returns:
        One slice into the samples per part, in order.
    """
    edges = [0, *(np.flatnonzero(np.diff(part)) + 1), len(part)]
    return [slice(a, b) for a, b in zip(edges, edges[1:])]


def weighted_percentiles(values: np.ndarray, weight: np.ndarray, percents: Sequence[float]) -> list[float]:
    """Percentiles of values that stand for different lengths.

    Each value sits at the middle of its own length once all are sorted; a percentile between
    two of those points is interpolated, and one beyond the first or last is that value.
    scipy.stats.quantile takes weights as counts, so its result would depend on the unit of length.

    Args:
        values: The values, none missing.
        weight: Length each value stands for, all above 0.
        percents: The percentiles wanted, 0-100.

    Returns:
        One value per entry of percents.
    """
    order = np.argsort(values)
    weight = weight[order]
    middle = (np.cumsum(weight) - weight / 2) / weight.sum()
    return np.interp(np.asarray(percents) / 100, middle, values[order]).tolist()


def steepest_mean(values: np.ndarray, weight: np.ndarray, window: float) -> float:
    """Highest mean angle over any stretch of a given length in one part.

    The mean changes evenly while neither end of the stretch passes from one sample's length
    into the next, so the highest one starts or ends at such a border. Checking those stretches
    gives the exact answer without resampling the part.

    Args:
        values: Angle at each sample of the part in degrees, none missing.
        weight: Length each sample stands for (sample_weights).
        window: Length of the stretch in metres, at most the length of the part.

    Returns:
        The length-weighted mean angle of the steepest stretch, in degrees.
    """
    border = np.concatenate([[0.0], np.cumsum(weight)])                 # where each sample's length begins and ends
    area = np.concatenate([[0.0], np.cumsum(weight * values)])          # angle times length up to there
    start = np.clip(np.concatenate([border, border - window]), 0, border[-1] - window)
    return float((np.interp(start + window, border, area) - np.interp(start, border, area)).max() / window)


def longest_stretch(steep: np.ndarray, weight: np.ndarray, bridge: float) -> float:
    """Length of the longest steep stretch of one part.

    Args:
        steep: Whether each sample is steep enough.
        weight: Length each sample stands for (sample_weights).
        bridge: A dip shorter than this between two steep pieces joins them, and its own length
            counts. In metres.

    Returns:
        The length in metres; 0 when no sample is steep.
    """
    first = np.flatnonzero(np.diff(steep, prepend=~steep[:1]))          # first sample of each steep or gentle piece
    length = np.add.reduceat(weight, first)
    gap = ~steep[first]
    gap[1:-1] &= length[1:-1] >= bridge                                 # a gentle piece at either end stays a gap
    return float(np.bincount(np.cumsum(gap), weights=np.where(gap, 0.0, length)).max())


def run_sample_features(part: np.ndarray, dist_m: np.ndarray, slope: np.ndarray, along: np.ndarray,
                        cross: np.ndarray) -> dict[str, float]:
    """Work out every steepness figure of one run from its samples.

    Stretches (steepest_*, longest_*) never run across two parts. Samples without a slope are
    left out together with the length they stand for, as in the pipeline's bands.

    Args:
        part: Part number of each sample. The samples are in the order way_samples stores them:
            part by part, and along each part.
        dist_m: Distance of each sample along its part, in metres.
        slope: slope_deg, the ground's own slope in degrees (NaN where unknown).
        along: along_deg, its slope along the run, positive going down. Known wherever slope is.
        cross: cross_deg, its slope across the run. Known wherever slope is.

    Returns:
        A value for each of SAMPLE_FEATURE_COLUMNS: angles in degrees, *_m lengths in metres,
        *_pct shares of the run's length (0-100, rounded to 3 decimals like the pipeline's
        bands), fall_line_ratio (0 = all across the slope or climbing, 1 = straight down it),
        n_parts, n_slope_samples (samples with a slope), sample_spacing_m (median step) and the
        chk_* bands. NaN: everything but the counts and the spacing when no sample with a slope
        stands for any length (a run of one sample); sample_spacing_m when no part has two
        samples; fall_line_ratio on level ground; steepest_50m_deg when the samples are too far
        apart (WINDOW_MAX_SPACING_M).
    """
    parts = split_parts(part)
    steps = np.concatenate([np.diff(dist_m[p]) for p in parts])
    spacing = float(np.median(steps)) if len(steps) else math.nan
    weight = np.concatenate([sample_weights(dist_m[p]) for p in parts])
    out = dict.fromkeys(SAMPLE_FEATURE_COLUMNS, math.nan) | {
        "n_parts": len(parts), "n_slope_samples": int(np.isfinite(slope).sum()), "sample_spacing_m": spacing}
    known = np.isfinite(slope) & (weight > 0)
    if not known.any():
        return out
    part, slope, along, cross, weight = (a[known] for a in (part, slope, along, cross, weight))
    parts = split_parts(part)

    def mean(values: np.ndarray) -> float:
        return float(np.average(values, weights=weight))

    def share(where: np.ndarray) -> float:
        return round(float(100 * weight[where].sum() / weight.sum()), 3)

    def steepest(values: np.ndarray, window: float) -> float:
        """Steepest stretch over all parts; the whole run's mean when no part is that long."""
        if spacing > mc.WINDOW_MAX_SPACING_M.get(window, math.inf):
            return math.nan
        return max((steepest_mean(values[p], weight[p], window) for p in parts if weight[p].sum() >= window),
                   default=mean(values))

    mean_slope = mean(slope)
    slope_over = share(slope >= GENTLEST_BAND_DEG)
    along_over = share(along >= GENTLEST_BAND_DEG)
    bands = slope_bands(slope, weight) | slope_bands(along, weight, prefix="along")
    return (
        out
        | {f"slope_p{n}_deg": v for n, v in zip(mc.SLOPE_PERCENTILES,
                                                weighted_percentiles(slope, weight, mc.SLOPE_PERCENTILES))}
        | {f"along_p{n}_deg": v for n, v in zip(mc.ALONG_PERCENTILES,
                                                weighted_percentiles(along, weight, mc.ALONG_PERCENTILES))}
        | {f"steepest_{m}m_deg": steepest(slope, m) for m in mc.STEEPEST_WINDOWS_M}
        | {f"steepest_{m}m_along_deg": steepest(along, m) for m in mc.STEEPEST_ALONG_WINDOWS_M}
        | {f"longest_over_{deg}_m": max(longest_stretch(slope[p] >= deg, weight[p], mc.BRIDGE_M) for p in parts)
           for deg in mc.LONGEST_OVER_DEG}
        | {f"len_over_{deg}_m": float(weight[slope >= deg].sum()) for deg in mc.LENGTH_OVER_DEG}
        | {f"chk_{c}": round(v, 3) for c, v in bands.items()}
        | {
            "slope_sd_deg": math.sqrt(mean((slope - mean_slope) ** 2)),
            # way_samples holds rounded angles, so along can pass slope by a hair: hence the limit of 1.
            "fall_line_ratio": min(mean(np.maximum(along, 0)) / mean_slope, 1.0) if mean_slope > 0 else math.nan,
            "traverse_pct": share((slope >= mc.TRAVERSE_SLOPE_DEG) & (np.abs(along) < mc.TRAVERSE_ALONG_DEG)),
            "flat_pct": share(slope < mc.FLAT_SLOPE_DEG),
            "uphill_pct": share(along < mc.UPHILL_ALONG_DEG),
            "cross_mean_abs_deg": mean(np.abs(cross)),
            "slope_0_10_pct": round(100 - slope_over, 3),
            "slope_over_10_pct": slope_over,
            "along_under_10_pct": round(100 - along_over, 3),
            "along_over_10_pct": along_over,
        })
