"""How alike the runs of groups with one resort and of groups with several resorts are.

The model compares a run with its group (run_groups.py), and some groups join several resorts. This module sorts
the groups into sets by their number of resorts, works out what the charts of group_page.py are drawn from, and
measures how far the values of two sets lie apart.

The usual p values treat every run as independent. The runs of a resort are alike, so those p values are far too
small. compare therefore also asks how large a difference comes about when the groups are given their labels ("one
resort", "several resorts") at random (relabel). Larger resorts are steeper, and groups with several resorts are
larger, so labels are exchanged only between groups of about the same size.

This module reads and writes no files.

Typical usage example:

    import group_stats as gs
    kinds, sizes = gs.group_kinds(runs), gs.size_classes(rated["group_id"])
    gs.compare(rated["slope_p90_deg"], rated["group_id"], kinds, sizes)["ks_group_p"]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import model_config as mc
import model_metrics as mm

SINGLE, MULTI, NONE = SETS = ("single", "multi", "none")    # groups with one resort, with several, and without a named one

SAME_RESORT = {  # resort name in OSM -> the resort it counts as here. Only for these sets: the groups themselves don't change
    # Two sides of one resort.
    "Palisades Tahoe Alpine Meadows": "Palisades Tahoe", "Palisades Tahoe Olympic Valley": "Palisades Tahoe",
    "Sun Valley - Bald Mountain": "Sun Valley", "Sun Valley - Dollar Mountain": "Sun Valley",
    "Loveland Basin Ski Area": "Loveland", "Loveland Valley Ski Area": "Loveland",
    "Ski Eldorado - Secteur St-Paul": "Ski Eldorado", "Ski Eldorado - Secteur 10e Rang": "Ski Eldorado",
    # Areas of the Summit at Snoqualmie.
    "Alpental": "The Summit at Snoqualmie", "Alpental Backcountry": "The Summit at Snoqualmie",
    "Summit West": "The Summit at Snoqualmie",
    # A small area beside the main one, or a facility of the same resort.
    "Mount Bohemia": "Mount Bohemia", "Little Boho Mountain": "Mount Bohemia",
    "Sugarloaf": "Sugarloaf", "Sugarloaf Outdoor Center": "Sugarloaf",
    "Pine Mountain Ski Hill": "Pine Mountain", "Pine Mountain Ski Jump": "Pine Mountain",
    "Station touristique Val Saint-Côme": "Val Saint-Côme",
    "Centre d’excellence acrobatique de Val Saint-Côme": "Val Saint-Côme",
}

RATING = "y"                    # the column with the official rating, which is compared like a variable
CATEGORICAL = (*mc.BLOCKS["F"], "ctx_missing", *mc.BLOCKS["H"], *mc.BLOCKS["J"], "country",
               *mc.BLOCKS["X2"], RATING)        # variables that sort the runs into kinds; all others are numbers
GROUP_FIGURES = ("grp_n_runs", "grp_vertical_m", "grp_slope_p90_median", "grp_slope_p90_iqr",
                 "ctx_missing")                 # they describe the group itself, so they differ by what the sets are
WITHIN_GROUP_FIGURES = ("slope_p90_grp_rank", "slope_p90_grp_z", "steepest_100m_grp_rank", "length_grp_rank",
                        "vertical_grp_rank", "ele_top_rel")     # they compare a run with its group: over all ratings together
                                                                # their spread comes from how they are worked out
MISSING = "missing"             # what a run without a value counts as in a categorical variable

SIZE_LIMITS = (30, 75, 150, 250)    # rated runs at which the next size class of the groups starts
DRAWS = 1999                    # times the groups get their labels at random
DRAW_SEED = 20261228            # seed of these draws; every comparison starts from it
ALPHA = 0.05                    # a difference counts when chance alone gives one as large less often than this
MIN_RUNS = 30                   # fewer runs than this in a set give no measures and no percentiles
MIN_GROUPS = 5                  # fewer groups than this in a set give no measures either
CHI2_BINS = 10                  # bins with about equal shares that Pearson's chi-squared sorts numbers into
KS_BINS = 400                   # fine bins that stand for the exact values while the groups are relabelled

PERCENTILES = tuple(range(1, 100))  # points of the Q-Q plot
SHOWN_RANGE = (0.5, 99.5)       # percentiles of all runs between which the bars of a histogram lie; the end bars take the rest
MIN_BINS, MAX_BINS = 10, 40     # fewest and most bars of a histogram


# ---------------------------------------------------------------- the sets of groups

def group_kinds(runs: pd.DataFrame) -> pd.Series:
    """Sort the groups by how many resorts they hold.

    Args:
        runs: All runs, those without a rating and the dropped ones too, with group_id and resort (NaN if it has none).

    Returns:
        The set of each group (SETS), by group_id. Names in SAME_RESORT count as one resort.
    """
    resorts = runs["resort"].replace(SAME_RESORT).groupby(runs["group_id"]).nunique()
    return pd.Series(np.select([resorts == 0, resorts == 1], [NONE, SINGLE], MULTI), index=resorts.index)


def size_classes(groups: pd.Series) -> pd.Series:
    """Sort the groups by their size.

    Args:
        groups: The group_id of every rated run.

    Returns:
        The size class of each group, from 0, by group_id. A group with as many runs as one of SIZE_LIMITS is in the class
        that starts there.
    """
    runs = groups.value_counts()
    return pd.Series(np.digitize(runs, SIZE_LIMITS), index=runs.index)


def is_categorical(column: str) -> bool:
    """Whether a variable sorts the runs into kinds, such as tagged or not, and is no number."""
    return column in CATEGORICAL


def has_verdict(column: str, all_ratings: bool) -> bool:
    """Whether it makes sense to ask if the two sets differ in a variable.

    Args:
        column: The variable.
        all_ratings: Whether the runs of all difficulties are looked at together.

    Returns:
        False for a figure of the group itself, and, over all difficulties together, for one that compares a run with its group.
        How such figures differ comes from the way they are worked out and not from the runs.
    """
    return column not in GROUP_FIGURES and not (all_ratings and column in WITHIN_GROUP_FIGURES)


# ---------------------------------------------------------------- how alike two sets are

def relabel(multi: np.ndarray, classes: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """Give the groups their labels anew at random, but only among groups of the same size class.

    scipy.stats.permutation_test can't keep the exchange within classes, which is why this is written out.

    Args:
        multi: Whether each group has several resorts.
        classes: The size class of each group.
        draws: How often to do it.
        seed: Seed of the random numbers.

    Returns:
        A (draws + 1, groups) array that says which groups count as those with several resorts. The first row has the real
        labels. In every row each size class has as many such groups as in truth.
    """
    rng = np.random.default_rng(seed)
    labels = np.empty((draws + 1, len(multi)), dtype=bool)
    labels[0] = multi
    for size in np.unique(classes):
        places = np.flatnonzero(classes == size)
        labels[1:, places] = rng.permuted(np.tile(multi[places], (draws, 1)), axis=1)
    return labels


def ks_of(counts: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The Kolmogorov-Smirnov distance between the two sets, for many ways to label the groups.

    Args:
        counts: Number of runs of each group (row) in each bin (column), the bins in the order of the values.
        labels: Which groups belong to the second set, one way to label them per row (relabel).

    Returns:
        For each row of labels the largest gap between the shares of the two sets that lie below a limit between two bins.
    """
    many = labels.astype(np.float32) @ counts
    one = counts.sum(axis=0) - many
    gaps = np.cumsum(many / many.sum(axis=1, keepdims=True) - one / one.sum(axis=1, keepdims=True), axis=1)
    return np.abs(gaps).max(axis=1)


def v_of(counts: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Cramer's V of the two sets, for many ways to label the groups.

    Args:
        counts: Number of runs of each group (row) in each bin or category (column). Every column has at least one run.
        labels: Which groups belong to the second set, one way to label them per row (relabel).

    Returns:
        For each row of labels the V of the table of two sets by columns. Unlike chi-squared itself it doesn't grow just
        because the random sets are of more equal size.
    """
    many = labels.astype(np.float32) @ counts
    in_column = counts.sum(axis=0)
    runs, in_set = in_column.sum(), many.sum(axis=1, keepdims=True)
    # For two rows, chi-squared over the number of runs is this sum: the gap of the first row, made up for the second.
    expected = in_set * in_column / runs
    chi2 = ((many - expected) ** 2 / in_column).sum(axis=1) * runs * runs / (in_set * (runs - in_set))[:, 0]
    return np.sqrt(chi2 / runs)


def chance_of(measured: np.ndarray) -> tuple[float, float]:
    """Set a measured difference beside those that random labels give.

    Args:
        measured: The difference with the real labels, and behind it those of the draws.

    Returns:
        A (chance, p) tuple. chance is what the draws reach in at most ALPHA of the cases; p is the share of all of them, the
        real one included, that are at least as large as the real one.
    """
    return float(np.quantile(measured[1:], 1 - ALPHA)), float((measured >= measured[0] - 1e-9).mean())


def counts_by_group(group: np.ndarray, column: np.ndarray, columns: int) -> np.ndarray:
    """Count the runs of each group in each bin or category.

    Args:
        group: The number of the group of each run, from 0.
        column: The number of its bin or category, from 0.
        columns: How many bins or categories there are.

    Returns:
        A (groups, columns) array, in a type that multiplies fast and holds these counts exactly.
    """
    counts = np.zeros((group.max() + 1, columns), dtype=np.float32)
    np.add.at(counts, (group, column), 1)
    return counts


def compare(values: pd.Series, groups: pd.Series, kinds: pd.Series, sizes: pd.Series,
            categories: list[str] | None = None) -> dict:
    """Measure how alike the runs of groups with one resort and of groups with several are.

    Args:
        values: The variable for each run.
        groups: The group_id of each run, with the same index.
        kinds: The set of each group (group_kinds). Runs of the set NONE don't count.
        sizes: The size class of each group (size_classes).
        categories: The values of a categorical variable in a fixed order; None for numbers. A category without a run is left
            out, and a run without a value counts as MISSING. Of numbers, runs without a value are left out.

    Returns:
        A dict with n_single, n_multi, groups_single and groups_multi (how many runs and groups were compared) and:
          chi2, chi2_df, chi2_p: Pearson's chi-squared of the table of sets by categories, or by CHI2_BINS bins.
          v, v_chance, v_group_p: Cramer's V of the same table, and what random labels give (chance_of).
          psi: Population stability index, with the runs of groups with one resort as the reference.
        For numbers also:
          ks, ks_p, ks_chance, ks_group_p: the same for the Kolmogorov-Smirnov distance.
          median_single, median_multi: the middle values.
        chi2_p and ks_p treat the runs as independent. When the runs can't tell, there is reason in place of all measures:
        "no_runs" (one of the sets has none), "few_runs" (under MIN_RUNS), "few_groups" (under MIN_GROUPS) or "one_value".
    """
    kind = groups.map(kinds)
    kept = kind.isin((SINGLE, MULTI)) & (values.notna() | (categories is not None))
    values, groups, many = values[kept], groups[kept], (kind[kept] == MULTI).to_numpy()
    numbers = {"n_single": int((~many).sum()), "n_multi": int(many.sum()), "groups_single": int(groups[~many].nunique()),
               "groups_multi": int(groups[many].nunique())}
    fewest, fewest_groups = min(numbers["n_single"], numbers["n_multi"]), min(numbers["groups_single"], numbers["groups_multi"])
    if fewest < MIN_RUNS or fewest_groups < MIN_GROUPS:
        return numbers | {"reason": "no_runs" if not fewest else "few_runs" if fewest < MIN_RUNS else "few_groups"}
    if values.nunique(dropna=False) == 1:
        return numbers | {"reason": "one_value"}

    group, names = pd.factorize(groups)
    labels = relabel((kinds[names] == MULTI).to_numpy(), sizes[names].to_numpy(), DRAWS, DRAW_SEED)
    if categories is None:
        x = values.to_numpy(float)
        edges = mm.bin_edges(x, CHI2_BINS)
        column, columns = np.searchsorted(edges, x), len(edges) + 1
        one, more = x[~many], x[many]
        ks = stats.ks_2samp(one, more, method="asymp")
        fine = np.unique(np.quantile(x, np.arange(1, KS_BINS) / KS_BINS, method="lower"))
        chance, p = chance_of(ks_of(counts_by_group(group, np.searchsorted(fine, x), len(fine) + 1), labels))
        extra = {"ks": float(ks.statistic), "ks_p": float(ks.pvalue), "ks_chance": chance, "ks_group_p": p,
                 "median_single": float(np.median(one)), "median_multi": float(np.median(more)), "psi": mm.psi(one, more)}
    else:
        found = pd.Categorical(values.fillna(MISSING), [*categories, MISSING]).remove_unused_categories()
        column, columns = found.codes, len(found.categories)
        extra = {}
    counts = counts_by_group(group, column, columns)
    table = np.array([np.bincount(column[side], minlength=columns) for side in (~many, many)])
    chi2 = stats.chi2_contingency(table, correction=False)
    chance, p = chance_of(v_of(counts, labels))
    shares = table / table.sum(axis=1, keepdims=True)
    return numbers | {"chi2": float(chi2.statistic), "chi2_df": int(chi2.dof), "chi2_p": float(chi2.pvalue),
                      "v": float(stats.contingency.association(table, method="cramer")), "v_chance": chance, "v_group_p": p,
                      "psi": mm.psi_of_shares(*shares)} | extra


# ---------------------------------------------------------------- what the charts are drawn from

def without_zeros(sets: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, float | None] | None]:
    """Leave the runs at 0 out of a chart when they are more than half of all runs, or nothing else could be seen.

    Args:
        sets: The values of each set, none missing.

    Returns:
        A (sets, zeros) tuple: the values other than 0, and the share of each set's runs at 0 (None for a set without runs).
        When no more than half of all runs are at 0, the values as they were, and None.
    """
    everything = np.concatenate(list(sets.values()))
    if not len(everything) or (everything == 0).mean() <= 0.5:
        return sets, None
    return ({kind: values[values != 0] for kind, values in sets.items()},
            {kind: float((values == 0).mean()) if len(values) else None for kind, values in sets.items()})


def histogram_edges(values: np.ndarray) -> np.ndarray:
    """Choose the bars of a histogram.

    Args:
        values: The values of all sets together, at least one and none missing.

    Returns:
        The limits of the bars, one more than there are bars. A few whole numbers get a bar each.
    """
    low, high = np.percentile(values, SHOWN_RANGE)
    if low == high:                             # nearly all values are the same one
        low, high = values.min(), values.max()
    if low == high:
        return np.array([low - 0.5, high + 0.5])
    if (values == np.round(values)).all() and np.ceil(high) - np.floor(low) < MAX_BINS:
        return np.arange(np.floor(low) - 0.5, np.ceil(high) + 1)
    shown = values[(values >= low) & (values <= high)]
    bins = len(np.histogram_bin_edges(shown, bins="fd")) - 1        # Freedman and Diaconis: by the spread and number of values
    return np.linspace(low, high, min(max(bins, MIN_BINS), MAX_BINS) + 1)


def histogram(sets: dict[str, np.ndarray]) -> dict | None:
    """Work out one histogram for all sets, with the same bars.

    Args:
        sets: The values of each set, none missing.

    Returns:
        A dict with edges (the limits of the bars), shares (per set the share of its own runs in each bar, or None for a set
        without runs), and below and above (whether the first and the last bar also hold runs that lie beyond them). None when
        no set has a run.
    """
    everything = np.concatenate(list(sets.values()))
    if not len(everything):
        return None
    edges = histogram_edges(everything)
    shares = {kind: (np.histogram(np.clip(values, edges[0], edges[-1]), edges)[0] / len(values)).tolist() if len(values) else None
              for kind, values in sets.items()}
    return {"edges": edges.tolist(), "shares": shares, "below": bool(everything.min() < edges[0]),
            "above": bool(everything.max() > edges[-1])}


def percentiles(sets: dict[str, np.ndarray]) -> dict[str, list[float] | None]:
    """The points of the Q-Q plot.

    Args:
        sets: The values of each set, none missing.

    Returns:
        PERCENTILES of each set, or None for one with fewer than MIN_RUNS runs.
    """
    return {kind: np.percentile(values, PERCENTILES).tolist() if len(values) >= MIN_RUNS else None for kind, values in sets.items()}


def category_shares(values: pd.Series, kinds: pd.Series, categories: list[str]) -> dict[str, list[float] | None]:
    """The slices of the pies.

    Args:
        values: The category of each run; a run without one counts as MISSING.
        kinds: The set of each run, with the same index.
        categories: The categories in a fixed order.

    Returns:
        Per set the share of its runs in each category and, last, of those without a value; None for a set without runs.
    """
    named = values.fillna(MISSING)
    return {kind: named[kinds == kind].value_counts(normalize=True).reindex([*categories, MISSING], fill_value=0).tolist()
            if (kinds == kind).any() else None for kind in SETS}


# ---------------------------------------------------------------- the most important variables

def important_variables(importance: dict[str, list[dict]], known: list[str], top: int) -> list[str]:
    """Choose the variables that matter most to the candidates.

    Args:
        importance: Per candidate its predictors with variable and importance, how much worse it gets when the values of the
            predictor are shuffled (metrics.json, interpretation).
        known: The variables that can be shown. Others don't count.
        top: How many of each candidate to take.

    Returns:
        The top variables of all candidates, each once. The one with the best rank at any candidate comes first; of two with the
        same best rank, the one that ranks higher over all candidates, where a candidate that doesn't have it in its top
        counts as the rank after that.
    """
    ranks: dict[str, dict[str, int]] = {}
    for model, rows in importance.items():
        ordered = sorted((row for row in rows if row["variable"] in known), key=lambda row: -row["importance"])
        for rank, row in enumerate(ordered[:top], start=1):
            ranks.setdefault(row["variable"], {})[model] = rank
    return sorted(ranks, key=lambda name: (min(ranks[name].values()), sum(ranks[name].get(model, top + 1) for model in importance)))


def strongest_variables(analysis: pd.DataFrame, known: list[str], top: int) -> list[str]:
    """Choose the variables that say most about the rating by themselves, for when no test tells which matter to the models.

    Args:
        analysis: The table of the variable analysis, with variable and iv_mean, the mean information value.
        known: The variables that can be shown.
        top: How many to take.

    Returns:
        Their names, the strongest first.
    """
    shown = analysis[analysis["variable"].isin(known)].dropna(subset="iv_mean")
    return shown.nlargest(top, "iv_mean")["variable"].tolist()
