"""Which candidate predictors say something about a run's difficulty, and which repeat each other.

Three kinds of functions:

  Bins and tables describe each variable: its values (univariate_table), how it goes with the
  difficulty (bivariate_table), and the bins to draw: as they are (bin_table) or pooled into a few
  steps (monotone_bins).
  Redundancy: correlation_clusters and vif_prune find variables that repeat others.
  Selection: selection_funnel drops variables in four stages and writes down why:
    1. allowlist   not an allowed predictor
    2. quality     mostly missing, or nearly always the same value
    3. power       alone, it says next to nothing about the difficulty
    4. redundancy  a stronger variable says the same. Linear models also lose variables that do
                   not rise or fall steadily with the difficulty (linear_redundancy).

The arguments shared by most functions are:

    df       the runs, one row each; only the columns asked for are read, and nothing is changed
    y        class of each run in the order of df, whole numbers 0 (easiest) to 3
    columns  names of the variables

Give development runs only: what the test runs look like must not influence the choice.

Information value (IV) and weight of evidence (WoE) look at three yes/no questions, "is the class
at least k?" for k = 1, 2, 3. The WoE of a bin is ln(share of the yes runs in it / share of the no
runs in it): above 0 where runs are harder than usual. The IV adds up (yes share - no share) *
WoE over the bins: 0 for a variable that says nothing, above 0.3 for a strong one.

This module reads and writes no files.

Typical usage example:

    import variable_analysis as va
    table = va.bivariate_table(dev, dev["y"], mc.ALLOWLIST)
    spec, log = va.selection_funnel(dev, dev["y"], columns, set(columns), mc.EXPECTED_SIGN)
    spec["tree"]["columns"]                         # the predictors tree models may use
"""

from __future__ import annotations

import itertools
import sys
from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.isotonic import isotonic_regression
from sklearn.metrics import mutual_info_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools import add_constant

import model_config as mc
import model_metrics as mm
from ordinal_models import is_positive

CLASSES = range(len(mc.CLASS_NAMES))    # the values of y
EVENTS = CLASSES[1:]                    # the k of the questions "is the class at least k?"
MISSING, ZERO = "missing", "zero"       # names of the bins that hold no range of values
UNIVARIATE_COLUMNS = (                  # columns of univariate_table
    "variable", "missing_pct", "zero_pct", "n_distinct", "mean", "sd", "skew",
    *(f"p{p}" for p in mc.SUMMARY_PERCENTILES), "top_value_pct", *(f"median_{k}" for k in CLASSES))
BIVARIATE_COLUMNS = (                   # columns of bivariate_table
    "variable", *(f"iv_{k}" for k in EVENTS), "iv_mean", "ar", "rho", "mi", "monotone", "direction", "expected_sign")


# ---------------------------------------------------------------- bins

def name_bins(x: pd.Series, number: np.ndarray) -> pd.Series:
    """Give numbered bins of a numeric variable names that show their range.

    Args:
        x: The values.
        number: A number for the bin of each value, NaN where the value is missing.

    Returns:
        The name of each value's bin, as an ordered categorical with the index of x: "12.3 to
        15.1" (lowest and highest value), "2" for a bin with one value, "zero" for one with
        nothing but zeros, "missing". The categories run from low to high values, "missing" last.
        Numbers have three digits, or as many as it takes to tell the bins apart. -0.0 is 0.
    """
    value = pd.Series(x.to_numpy(dtype=float)) + 0.0            # turns -0.0 into 0.0, which would be written "-0"
    ranges = value.groupby(number).agg(["min", "max", "mean"]).sort_values("mean")
    for digits in itertools.count(3):
        ends = [[np.format_float_positional(end, precision=digits, fractional=False, trim="-") for end in pair]
                for pair in ranges[["min", "max"]].to_numpy()]
        names = [ZERO if low == high == "0" else " to ".join(dict.fromkeys((low, high))) for low, high in ends]
        if len(set(names)) == len(names):
            break
    named = pd.Series(number).map(dict(zip(ranges.index, names))).fillna(MISSING)
    order = names + [MISSING] * int(value.isna().any())
    return pd.Series(pd.Categorical(named, categories=order, ordered=True), index=x.index)


def base_bins(x: pd.Series) -> pd.Series:
    """Sort the values of one variable into bins, fine enough to see how y changes along it.

    Args:
        x: The values: numbers, or text for a categorical variable.

    Returns:
        The bin of each value, as name_bins gives it. Missing values are a bin of their own, and
        so are zeros when at least ZERO_BIN_SHARE of the values are 0. The other values are cut
        into up to BASE_BINS bins of about equal size; equal values always share one. A variable
        with only two values has a bin for each. Text has a bin per category, in alphabetical order.
    """
    if not is_numeric_dtype(x):
        order = sorted(x.dropna().unique()) + [MISSING] * int(x.isna().any())
        return pd.Series(pd.Categorical(x.astype(object).where(x.notna(), MISSING), order, ordered=True), index=x.index)
    value = x.to_numpy(dtype=float)
    found = ~np.isnan(value)
    if len(np.unique(value[found])) <= 2:
        return name_bins(x, value)
    zero = value == 0
    apart = zero if zero[found].mean() >= mc.ZERO_BIN_SHARE else np.zeros(len(x), dtype=bool)
    rest = found & ~apart
    number = np.where(apart, -1, np.nan)
    number[rest] = np.searchsorted(mm.bin_edges(value[rest], mc.BASE_BINS), value[rest])
    return name_bins(x, number)


def class_counts(bins: pd.Series, y: np.ndarray) -> pd.DataFrame:
    """Count the runs of each class in each bin.

    Args:
        bins: The bin of each run, from base_bins or name_bins.
        y: Class of each run.

    Returns:
        The counts: one row per bin, in the order of the bins, and one column per class in CLASSES
        (0 where a class has no runs).
    """
    return pd.crosstab(bins.array, np.asarray(y)).reindex(columns=CLASSES, fill_value=0)


def weight_of_evidence(counts: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Work out WoE and IV (see the top of this file).

    Args:
        counts: Runs per bin and class, from class_counts.

    Returns:
        A (woe, iv) tuple. woe has a row per bin and a column per event k in EVENTS; iv has one
        value per event. CELL_EXTRA is added to every count, so that a bin without yes or no runs
        has a finite WoE. Both are NaN for an event that happens for no run or for all.
    """
    woe, iv = {}, {}
    for k in EVENTS:
        yes, no = counts.loc[:, k:].sum(axis=1), counts.loc[:, :k - 1].sum(axis=1)
        if not yes.sum() or not no.sum():
            woe[k], iv[k] = np.nan, np.nan
            continue
        yes, no = ((side + mc.CELL_EXTRA) / (side + mc.CELL_EXTRA).sum() for side in (yes, no))
        woe[k] = np.log(yes / no)
        iv[k] = ((yes - no) * woe[k]).sum()
    return pd.DataFrame(woe, index=counts.index), pd.Series(iv)


# ---------------------------------------------------------------- one variable and the difficulty

def spearman(a, b) -> float:
    """Spearman rank correlation of two sequences; pairs with a missing value are left out. NaN if one is constant."""
    return float(pd.DataFrame({"a": np.asarray(a), "b": np.asarray(b)}).corr(method="spearman").loc["a", "b"])


def univariate_ar(x: pd.Series, y: np.ndarray) -> float:
    """Measure how well one numeric variable alone ranks the runs by difficulty.

    Args:
        x: The values. Runs where it is missing are left out.
        y: Class of each run.

    Returns:
        The accuracy ratio (model_metrics.accuracy_ratio): 1 when every harder run has the higher
        value, 0 for no ranking, -1 when every harder run has the lower one. NaN when the runs
        that are left all have the same class.
    """
    found = x.notna().to_numpy()
    return mm.accuracy_ratio(np.asarray(y)[found], x.to_numpy(dtype=float)[found])


def information_value(x: pd.Series, y: np.ndarray) -> dict[str, float]:
    """How much one variable, cut into base_bins, says about the difficulty.

    Args:
        x: The values, numbers or text.
        y: Class of each run.

    Returns:
        iv_1, iv_2 and iv_3, the IV for "is the class at least k?", and iv_mean, their mean. An
        event that happens for no run or for all is NaN and does not count in the mean. A
        variable with 20 bins that says nothing still gets an iv_mean of about 100 / number of runs.
    """
    iv = weight_of_evidence(class_counts(base_bins(x), y))[1]
    return {f"iv_{k}": float(iv[k]) for k in EVENTS} | {"iv_mean": float(iv.mean())}


def is_monotone(x: pd.Series, y: np.ndarray) -> bool:
    """Whether the difficulty rises, or falls, steadily with a numeric variable.

    Args:
        x: The values.
        y: Class of each run.

    Returns:
        Whether the order of the base_bins and their mean y have a Spearman correlation of at
        least MONOTONE_RHO, up or down. The missing bin does not count. True for one or two bins.
    """
    mean_y = pd.Series(np.asarray(y)).groupby(base_bins(x).array, observed=True).mean().drop(MISSING, errors="ignore")
    return len(mean_y) <= 2 or abs(spearman(range(len(mean_y)), mean_y)) >= mc.MONOTONE_RHO


def bin_table(bins: pd.Series, y: np.ndarray) -> pd.DataFrame:
    """Describe the runs in each bin of a variable.

    With base_bins it shows the full shape, also of a variable whose difficulty rises and falls
    again; monotone_bins gives the same table for its few pooled bins.

    Args:
        bins: The bin of each run, from base_bins or name_bins.
        y: Class of each run.

    Returns:
        One row per bin, in the order of the bins, with bin (its name, see name_bins), share (of
        all runs), mean_y, share_0..share_3 (share of the bin's runs in each class) and
        woe_1..woe_3 (weight of evidence for "is the class at least k?").
    """
    counts = class_counts(bins, y)
    n = counts.sum(axis=1)
    return pd.concat([
        pd.DataFrame({"share": n / len(y), "mean_y": counts @ np.array(CLASSES) / n}),
        counts.div(n, axis=0).add_prefix("share_"),
        weight_of_evidence(counts)[0].add_prefix("woe_"),
    ], axis=1).rename_axis("bin").reset_index().astype({"bin": object})


def monotone_bins(x: pd.Series, y: np.ndarray, min_share: float = mc.MIN_BIN_SHARE) -> pd.DataFrame:
    """Describe one variable in a few steps that only rise or only fall in difficulty, for charts.

    The base_bins are pooled by isotonic regression, up or down as the variable's accuracy ratio
    says, and a pool that is still too small joins the neighbour whose mean y is nearest. The
    missing and zero bins, the values of a two-valued variable and categories stay as they are.

    Args:
        x: The values, numbers or text.
        y: Class of each run.
        min_share: Share of all runs a pool must hold (rounded down to whole runs), unless it is the
            only one.

    Returns:
        The bin_table of the pooled bins, from low to high values and the missing bin last.
    """
    y = np.asarray(y)
    bins = base_bins(x)
    if is_numeric_dtype(x) and x.nunique() > 2:
        pooled = ~bins.isin([MISSING, ZERO]).to_numpy()
        old = pd.factorize(bins[pooled], sort=True)[0]          # 0, 1, .. from low to high values
        size, total = np.bincount(old), np.bincount(old, weights=y[pooled])
        steps = isotonic_regression(total / size, sample_weight=size, increasing=not univariate_ar(x, y) < 0)
        pool = np.r_[0, np.cumsum(np.diff(steps) != 0)]         # the pool of each old bin, numbered in order
        while pool[-1] > 0:
            pool_size = np.bincount(pool, weights=size)
            if pool_size.min() >= np.floor(min_share * len(y)):     # whole runs: 940 of 18,811 are enough for 5%
                break
            small = pool_size.argmin()
            gap = np.abs(np.diff(np.bincount(pool, weights=total) / pool_size))     # between each pool and the next
            down = small > 0 and (small == len(gap) or gap[small - 1] <= gap[small])
            pool[pool >= (small if down else small + 1)] -= 1
        number = np.where(bins == ZERO, -1, np.nan)
        number[pooled] = pool[old]
        bins = name_bins(x, number)
    return bin_table(bins, y)


# ---------------------------------------------------------------- tables

def univariate_table(df: pd.DataFrame, y: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Describe the values of each variable.

    Args:
        df: The runs.
        y: Class of each run.
        columns: The variables, numbers or text.

    Returns:
        One row per variable, with variable (its name), missing_pct (of all runs), zero_pct and
        top_value_pct (zeros, and the commonest value, in percent of the values that are not
        missing), n_distinct (different values), mean, sd, skew, p1..p99 (percentiles) and
        median_0..median_3 (median of the runs in each class). Text has only the missing_pct,
        n_distinct and top_value_pct; the rest is NaN.
    """
    y = np.asarray(y)
    rows = []
    for c in columns:
        x = df[c]
        row = {"variable": c, "missing_pct": 100 * x.isna().mean(), "n_distinct": x.nunique(),
               "top_value_pct": 100 * x.value_counts(normalize=True).max()}
        if is_numeric_dtype(x):
            x = x.astype(float)
            points = x.quantile([p / 100 for p in mc.SUMMARY_PERCENTILES])
            row |= {"zero_pct": 100 * (x.dropna() == 0).mean(), "mean": x.mean(), "sd": x.std(), "skew": x.skew()}
            row |= {f"p{p}": point for p, point in zip(mc.SUMMARY_PERCENTILES, points)}
            row |= {f"median_{k}": x[y == k].median() for k in CLASSES}
        rows.append(row)
    return pd.DataFrame(rows, columns=UNIVARIATE_COLUMNS)


def bivariate_table(df: pd.DataFrame, y: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Compare each variable with the difficulty.

    Args:
        df: The runs. Development runs only.
        y: Class of each run.
        columns: The variables, numbers or text.

    Returns:
        One row per variable, with:
          variable: its name.
          iv_1, iv_2, iv_3, iv_mean: see information_value.
          ar: accuracy ratio when the variable alone ranks the runs; negative when more is easier.
          rho: Spearman correlation with y.
          mi: mutual information of base_bins and y, in nats.
          monotone: see is_monotone.
          direction: 1 when more is harder, -1 when more is easier, 0 for neither (the sign of ar).
          expected_sign: the direction that makes sense, 0 for no expectation (EXPECTED_SIGN).
        ar, rho, monotone and direction are NaN for text.
    """
    y = np.asarray(y)
    rows = []
    for c in columns:
        x = df[c]
        row = {"variable": c, "mi": mutual_info_score(y, base_bins(x).cat.codes),
               "expected_sign": mc.EXPECTED_SIGN.get(c, 0)} | information_value(x, y)
        if is_numeric_dtype(x):
            ar = univariate_ar(x, y)
            row |= {"ar": ar, "rho": spearman(x, y), "monotone": is_monotone(x, y), "direction": np.sign(ar)}
        rows.append(row)
    return pd.DataFrame(rows, columns=BIVARIATE_COLUMNS)


# ---------------------------------------------------------------- variables that repeat each other

def correlation_clusters(df: pd.DataFrame, columns: list[str], threshold: float) -> pd.Series:
    """Group numeric variables that rise and fall together.

    Average-linkage clustering on 1 - |Spearman correlation|: two groups become one while their
    members correlate at least as strongly as the threshold on average, whatever the sign.

    Args:
        df: The runs. A missing value leaves the run out of the pairs with that variable.
        columns: The variables, numbers only.
        threshold: The correlation, 0 to 1.

    Returns:
        A cluster number for each variable (the index), from 1. A constant is alone in its cluster.
    """
    if len(columns) < 2:
        return pd.Series(1, index=columns, dtype=int)
    distance = 1 - df[columns].corr(method="spearman").abs().fillna(0).to_numpy()
    tree = linkage(squareform(distance, checks=False), method="average")
    return pd.Series(fcluster(tree, 1 - threshold, criterion="distance"), index=columns)


def strongest_first(columns: Sequence[str], iv: pd.Series) -> list[str]:
    """Sort variables by how much each says about the difficulty.

    Args:
        columns: The variables.
        iv: iv_mean of each variable, by name.

    Returns:
        The variables, the highest iv_mean first. Of several with the same (to six decimals), an
        "over" column of the pipeline's steepness bands comes first, then the order given.
    """
    return sorted(columns, key=lambda c: (-round(iv[c], 6), c not in mc.OVER_BAND_COLUMNS))


def cluster_keepers(clusters: pd.Series, iv: pd.Series) -> pd.Series:
    """Choose the variable each cluster keeps.

    Args:
        clusters: Cluster of each variable, from correlation_clusters.
        iv: iv_mean of each variable, by name.

    Returns:
        For each variable the one its cluster keeps: the first of its members in strongest_first.
    """
    best = clusters[strongest_first(clusters.index, iv)].drop_duplicates()
    return clusters.map(dict(zip(best, best.index)))


def vif_prune(df: pd.DataFrame, columns: list[str], limit: float = mc.VIF_LIMIT, protected: str | None = None,
              iv: pd.Series | None = None) -> tuple[list[str], pd.DataFrame]:
    """Drop variables that the others predict together, one at a time, until every VIF is under a limit.

    The variance inflation factor (VIF) of a variable is 1 / (1 - R^2) of a linear regression on
    all the others: 1 when they say nothing about it, infinite when they give it exactly.

    While some VIF is over the limit, the first of these rules that applies says which variable goes:

    1. Of the variables whose removal alone brings every VIF under the limit, the weakest one. It may
       be under the limit itself, and so a strong variable that is over it can stay.
    2. No single removal is enough: the one with the highest VIF among those that are over the limit,
       leaving out the protected one.
    3. No single removal is enough and only the protected one is over the limit: the one whose removal
       lowers the VIF of the protected one most. So one that has nothing to do with it stays.

    Args:
        df: The runs. Missing values count as the variable's median.
        columns: The variables, numbers only.
        limit: What every VIF must be under in the end.
        protected: A variable that stays however high its VIF is: the others give way until its
            VIF is under the limit too. A constant can't be protected, as its VIF never falls.
        iv: iv_mean of each variable, by name. The weakest one of rule 1 is the last of
            strongest_first; of several that are equally weak the one with the highest VIF goes.
            Without iv nothing is known of the strength, and rule 1 drops the one with the highest
            VIF of those whose removal is enough.

    Returns:
        A (kept, log) tuple. kept lists the variables that stay, in the order given. log has one
        row per variable: variable, vif (when it was dropped, or at the end), decision ("kept" or
        "dropped") and reason (empty when kept). The dropped ones come first, in order. The reason
        gives the VIF and the rule that chose the variable. When its removal is enough and one other
        variable was over the limit, it names that one, with its VIF before and after.
    """
    values = df[columns].astype(float)
    values = values.fillna(values.median())
    constant = values.columns[values.nunique() == 1]
    kept, log = list(columns), []

    def vif_among(variable: str, together: list[str]) -> float:
        """VIF of one variable among those it is used together with (itself included)."""
        if variable in constant:
            return np.inf                                           # the regression can't tell: it has no variance
        design = add_constant(values[together].to_numpy(), has_constant="add")  # column 0; without it VIFs mean nothing
        with np.errstate(divide="ignore", invalid="ignore"):        # an R^2 of exactly 1
            return variance_inflation_factor(design, together.index(variable) + 1)

    def vif_without(gone: str, variable: str) -> float:
        """VIF a variable would have if another one of the kept ones went."""
        return vif_among(variable, [k for k in kept if k != gone])

    def change(variable: str, gone: str) -> str:
        """The VIF of a variable now and after another one went, for the log."""
        return f"from {vif[variable]:.3g} to {vif_without(gone, variable):.3g}"

    while kept:
        vif = pd.Series({c: vif_among(c, kept) for c in kept})
        if vif.max() < limit:
            log += [{"variable": c, "vif": vif[c], "decision": "kept", "reason": ""} for c in kept]
            break
        others = vif[(vif.index != protected) | vif.index.isin(constant)]
        over = vif.index[vif >= limit]                              # a removal never raises the VIF of another variable
        enough = [c for c in others.index if all(vif_without(c, k) < limit for k in over if k != c)]
        if enough:
            by_vif = vif[enough].sort_values(kind="stable").index
            worst = by_vif[-1] if iv is None else strongest_first(by_vif, iv)[-1]
            effect, relieved = "every VIF is under the limit", [k for k in over if k != worst]
            if len(relieved) == 1:
                effect = f"the VIF of {relieved[0]} falls under the limit, {change(relieved[0], worst)}"
            rule = "the only one" if len(enough) == 1 else (
                f"the {'highest VIF' if iv is None else 'weakest'} of the {len(enough)}")
            reason = f"without it {effect}; {rule} whose removal is enough"
        elif others.max() >= limit:
            worst = others.idxmax()
            reason = "the highest VIF of those that may go; no single removal is enough"
        else:                                                       # only the protected one is over the limit
            worst = min(others.index, key=lambda c: vif_without(c, protected))
            reason = (f"dropping it lowers the VIF of {protected} most, {change(protected, worst)}; "
                      "no single removal is enough")
        kept.remove(worst)
        log.append({"variable": worst, "vif": vif[worst], "decision": "dropped",
                    "reason": f"VIF {vif[worst]:.3g}; {reason}"})
    return kept, pd.DataFrame(log, columns=["variable", "vif", "decision", "reason"])


# ---------------------------------------------------------------- selection

def stage_log(name: str, stage: str, columns: list[str], dropped: dict[str, str], clusters: pd.Series | None = None,
              vif: pd.Series | None = None) -> pd.DataFrame:
    """Write down what one stage decided.

    Args:
        name: The predictor list it is about: "tree", "linear" or "both".
        stage: Name of the stage.
        columns: The variables that reached the stage.
        dropped: Why each dropped variable was dropped, by name.
        clusters: Cluster of each variable that was put in one.
        vif: VIF of each variable that got one.

    Returns:
        One row per variable: list, variable, stage, decision ("kept" or "dropped"), reason
        ("<stage>: <why>", empty when kept), cluster and vif (missing where there is none).
    """
    return pd.DataFrame({
        "list": name, "variable": columns, "stage": stage,
        "decision": ["dropped" if c in dropped else "kept" for c in columns],
        "reason": [f"{stage}: {dropped[c]}" if c in dropped else "" for c in columns],
        "cluster": pd.array([None if clusters is None else clusters.get(c) for c in columns], dtype="Int64"),
        "vif": np.array([np.nan if vif is None else vif.get(c, np.nan) for c in columns], dtype=float)})


def indicator_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Find the variables a linear model should see as "above 0 or not".

    Args:
        df: The development runs.
        columns: The variables to look at, numbers or text.

    Returns:
        The numeric ones among columns that are never negative and are 0 for at least
        INDICATOR_ZERO_SHARE of the runs where they are not missing, in the order given.
    """
    return [c for c in columns if is_numeric_dtype(df[c]) and df[c].min() >= 0
            and (df[c].dropna() == 0).mean() >= mc.INDICATOR_ZERO_SHARE]


def spec_entry(df: pd.DataFrame, columns: list[str], indicator: Sequence[str] = ()) -> dict[str, list[str]]:
    """Make one predictor list of feature_spec.json, with how each column is prepared.

    Args:
        df: The development runs.
        columns: The predictors of the list.
        indicator: Predictors a linear model sees as "above 0 or not".

    Returns:
        columns, and the ones among them that are: log (never negative, skewed by more than
        LOG_SKEW and not a share), share (0-100; the name ends in _pct), indicator, spline (none
        yet), categorical (text) and monotone (steepness: more of one never lowers the expected
        difficulty in F5, though the rating can still become easier).
        ordinal_models explains what each does.
    """
    numeric = [c for c in columns if is_numeric_dtype(df[c])]
    share = [c for c in numeric if c.endswith("_pct")]
    return {
        "columns": list(columns),
        "log": [c for c in numeric if c not in share and df[c].min() >= 0 and df[c].skew() > mc.LOG_SKEW],
        "share": share,
        "indicator": [c for c in columns if c in indicator],
        "spline": [],
        "categorical": [c for c in columns if c not in numeric],
        "monotone": [c for c in columns if c in mc.MONOTONE_UP],
    }


def linear_redundancy(df: pd.DataFrame, y: np.ndarray, columns: list[str], table: pd.DataFrame, indicator: list[str],
                      categorical: list[str]) -> tuple[list[str], pd.DataFrame]:
    """Keep the variables a linear model can use side by side (stage 4 for linear models).

    Drops, in this order: variables linear models never use (LINEAR_EXCLUDE); those the
    difficulty does not rise or fall with steadily, or that go against their expected sign; all
    but one of each cluster that correlates at LINEAR_CLUSTER_RHO; and what vif_prune drops.
    Excluded variables go first so that they can't take the place of one that may be used. The
    strongest variable left after the clusters is protected from vif_prune: the others together often
    explain it best, and then it could be the first to go, and its whole cluster with it.

    Args:
        df: The development runs.
        y: Class of each run.
        columns: The variables to choose from.
        table: The bivariate_table with a row for each of them. Its expected_sign is what counts.
        indicator: The ones a linear model sees as "above 0 or not". They are judged as that, not
            by their values: always monotone, and with the direction, clusters and VIF of x > 0.
        categorical: The ones that are text. They are always kept.

    Returns:
        A (kept, log) tuple: the variables that stay, in the order given, and the stage_log.
        cluster and vif are missing for a variable that was dropped before it got one.
    """
    facts = table.set_index("variable")
    numeric = [c for c in columns if c not in categorical]
    # The values as measured, but x > 0 for the indicators. The models get the others with caps and logarithms, which come later.
    # So a VIF under the limit is that of these values; that of the columns a model is fitted on can be higher.
    seen = df[numeric].assign(**{c: is_positive(df[c]) for c in numeric if c in indicator})
    dropped = {}
    for c in numeric:
        direction = np.sign(univariate_ar(seen[c], y)) if c in indicator else facts.loc[c, "direction"]
        if c in mc.LINEAR_EXCLUDE:
            dropped[c] = "linear models use the shares over an angle instead"
        elif c not in indicator and not facts.loc[c, "monotone"]:
            dropped[c] = "not monotone"
        elif direction * facts.loc[c, "expected_sign"] < 0:
            dropped[c] = "its direction contradicts the expected sign"
    clusters = correlation_clusters(seen, [c for c in numeric if c not in dropped], mc.LINEAR_CLUSTER_RHO)
    keeper = cluster_keepers(clusters, facts["iv_mean"])
    dropped |= {c: f"in a cluster with {keeper[c]}" for c in keeper.index if keeper[c] != c}
    leads = [c for c in keeper.index if keeper[c] == c]
    strongest = next(iter(strongest_first(leads, facts["iv_mean"])), None)
    kept, vif_log = vif_prune(seen, leads, protected=strongest, iv=facts["iv_mean"])
    vif = vif_log.set_index("variable")
    dropped |= {c: vif.loc[c, "reason"] for c in vif.index if c not in kept}
    log = stage_log("linear", "redundancy", columns, dropped, clusters, vif["vif"])
    return [c for c in columns if c not in dropped], log


def selection_funnel(df: pd.DataFrame, y: np.ndarray, columns: list[str], allowed: set[str],
                     expected_sign: dict[str, int]) -> tuple[dict, pd.DataFrame]:
    """Choose the predictors for linear and for tree models (the four stages at the top of this file).

    The limit on power needs about 10,000 runs: with fewer, variables that say nothing get an
    information value above it by chance and stay.

    Args:
        df: The development runs.
        y: Class of each run.
        columns: The candidates, numbers or text.
        allowed: The columns a model may use.
        expected_sign: Direction that makes sense for each candidate: 1 more is harder, -1 more is
            easier, 0 (or no entry) no expectation.

    Returns:
        A (spec, log) tuple. spec holds two of the predictor lists of feature_spec.json,
        "linear_full" and "tree", each a spec_entry. log is the stage_log of all stages together;
        the first three apply to both lists and are there once, with list "both".

    Raises:
        SystemExit: If a variable that does not describe the slope ranks the runs almost perfectly,
            so it must have been made from the ratings.
    """
    y = np.asarray(y)
    logs = []

    def narrow(stage: str, candidates: list[str], dropped: dict[str, str]) -> list[str]:
        """Log a stage that applies to both lists, and return what is left."""
        logs.append(stage_log("both", stage, candidates, dropped))
        return [c for c in candidates if c not in dropped]

    left = narrow("allowlist", columns, {c: "not an allowed predictor" for c in columns if c not in allowed})

    dropped = {}
    for c, missing, top in univariate_table(df, y, left)[["variable", "missing_pct", "top_value_pct"]].to_numpy():
        if missing > 100 * mc.MAX_MISSING_SHARE:
            dropped[c] = f"{missing:.1f}% missing"
        elif top > 100 * mc.MAX_ONE_VALUE_SHARE:
            dropped[c] = f"one value covers {top:.1f}%"
    left = narrow("quality", left, dropped)

    table = bivariate_table(df, y, left).assign(expected_sign=[expected_sign.get(c, 0) for c in left])
    slope = {c for block in mc.STEEPNESS_BLOCKS for c in mc.BLOCKS[block]}
    facts = table.set_index("variable")
    strength = facts["ar"].abs()
    leaks = [f"{c} ({facts.loc[c, 'ar']:.2f})" for c in left if c not in slope and strength[c] > mc.LEAKAGE_AR]
    if leaks:
        sys.exit(f"Possible leakage of the ratings into the predictors: {', '.join(leaks)} alone gives an accuracy "
                 f"ratio beyond {mc.LEAKAGE_AR}. Check where the column comes from in build_dataset.py.")
    left = narrow("power", left, {
        c: f"mean IV {facts.loc[c, 'iv_mean']:.4f}, accuracy ratio {facts.loc[c, 'ar']:.3f}" for c in left
        if facts.loc[c, "iv_mean"] < mc.MIN_IV and not strength[c] >= mc.MIN_UNIVARIATE_AR})      # text has no ratio

    categorical = [c for c in left if not is_numeric_dtype(df[c])]
    clusters = correlation_clusters(df, [c for c in left if c not in categorical], mc.TREE_CLUSTER_RHO)
    keeper = cluster_keepers(clusters, facts["iv_mean"])
    dropped = {c: f"in a cluster with {keeper[c]}" for c in keeper.index if keeper[c] != c}
    logs.append(stage_log("tree", "redundancy", left, dropped, clusters))

    indicator = indicator_columns(df, left)
    linear, linear_log = linear_redundancy(df, y, left, table, indicator, categorical)
    spec = {"linear_full": spec_entry(df, linear, indicator),
            "tree": spec_entry(df, [c for c in left if c not in dropped])}
    return spec, pd.concat([*logs, linear_log], ignore_index=True)
