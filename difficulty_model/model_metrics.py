"""How good the predicted difficulties are: every metric of the run difficulty model.

A model gives each run a probability for each of the K ordered classes (0 = easiest). Two single
figures are taken from them: the class with the highest probability, and the expected score, which
is the mean class number under the probabilities (0 to K - 1). The arguments shared by most
functions are:

    y      the true class of each run, whole numbers 0..K-1
    proba  (n, K) array of probabilities, one row per run in the order of y

Some metrics look at one threshold k at a time, that is at the yes/no question "is this run harder
than class k?". They take y_binary (1 or True = yes) and the probability or score for yes.

A metric that means nothing for the given runs is NaN, never an error: a ranking when all runs
have the same class, a threshold that no run passes, or anything when a probability is missing or
there are no runs. The most probable class (hard_class) and the tables (confusion, per_class_table,
decile_table) raise a ValueError when a probability is missing, so that a failed prediction is
never counted or written as an easy run.

This module reads and writes no files.

Typical usage example:

    import model_metrics as mm
    mm.all_metrics(y, proba)["ar"]                  # accuracy ratio
    draws = mm.group_bootstrap(y, {"candidate_1": proba}, group_id, draws=1000, seed=mc.SEED)
    draws["ar"].quantile([0.025, 0.975])            # its 95% interval
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import scipy.stats
import sklearn.metrics as skm
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

import model_config as mc

HEADLINE_METRICS = ("accuracy", "within_one", "ar", "rmse_score", "mse_score", "qwk",
                    "rps")  # the metrics that get intervals and a place on the dashboard cards
METRIC_KEYS = (             # everything all_metrics returns, in this order
    "n", "accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "within_one", "within_two", "gross_error",
    "under_rate", "over_rate", "qwk", "lwk", "mcc", "kendall_tau", "ar", "ar_threshold_0", "ar_threshold_1",
    "ar_threshold_2", "ks_0", "ks_1", "ks_2", "mse_score", "rmse_score", "mae_score", "r2_score", "mse_class",
    "rmse_class", "mae_class", "rps", "rps_skill", "log_loss", "brier", "auc_ovr_macro", "ece_0", "ece_1", "ece_2")


# ---------------------------------------------------------------- figures taken from the probabilities

def check_complete(proba: np.ndarray) -> None:
    """Stop when a probability is missing.

    Args:
        proba: (n, K) array of class probabilities.

    Raises:
        ValueError: At least one run has a missing probability. The message says how many.
    """
    incomplete = int(np.isnan(proba).any(axis=1).sum())
    if incomplete:
        raise ValueError(f"{incomplete} of {len(proba)} rows have a missing probability")


def expected_score(proba: np.ndarray) -> np.ndarray:
    """Mean class number under the probabilities, 0 to K - 1, one per run."""
    # Summed row by row, so that equal rows get exactly equal scores; proba @ classes does not promise that.
    return (proba * np.arange(proba.shape[1])).sum(axis=1)


def hard_class(proba: np.ndarray) -> np.ndarray:
    """Find the most probable class of each run.

    Args:
        proba: (n, K) array of class probabilities.

    Returns:
        One class number per run; the easier one when two are equally probable.

    Raises:
        ValueError: A probability is missing (argmax would make that run class 0).
    """
    check_complete(proba)
    return proba.argmax(axis=1)


def exceedance(proba: np.ndarray) -> np.ndarray:
    """Probability of being harder than each threshold.

    Args:
        proba: (n, K) array of class probabilities.

    Returns:
        (n, K - 1) array; column k is P(y > k).
    """
    return proba[:, ::-1].cumsum(axis=1)[:, -2::-1]


# ---------------------------------------------------------------- ranking

def can_rank(y_binary: np.ndarray, score: np.ndarray) -> bool:
    """Whether a yes/no ranking can be judged: both answers occur and no score is missing."""
    return len(np.unique(y_binary)) == 2 and not np.isnan(score).any()


def gini(y_binary: np.ndarray, score: np.ndarray) -> float:
    """Accuracy ratio of a yes/no question.

    Args:
        y_binary: The true answers.
        score: A figure that should be higher for yes.

    Returns:
        2 * AUC - 1: 1 when every yes scores above every no, 0 for a ranking no better than
        chance, -1 when it is upside down. NaN when only one answer occurs.
    """
    return float(2 * skm.roc_auc_score(y_binary, score) - 1) if can_rank(y_binary, score) else math.nan


def accuracy_ratio(y: np.ndarray, score: np.ndarray) -> float:
    """Accuracy ratio (AR) for ordered classes: how well a score ranks the runs by true class.

    Take every pair of runs of different classes. The AR is the share of pairs in which the
    harder run has the higher score, less the share in which it has the lower one. That is
    Somers' D of the score given the class (scipy.stats.somersd gives the same, but is far too
    slow for scores that are nearly all different), and with two classes the usual Gini.

    Args:
        y: True class of each run.
        score: Any figure that should rise with difficulty, such as the expected score.

    Returns:
        The mean of the Ginis of all pairs of classes, weighted by how many pairs of runs each
        holds: 1 is a perfect ranking, 0 none, -1 upside down. Classes without runs do not
        count. NaN when all runs have the same class.
    """
    classes, sizes = np.unique(y, return_counts=True)
    pairs = list(itertools.combinations(range(len(classes)), 2))
    if not pairs:
        return math.nan
    ginis = []
    for a, b in pairs:
        among = (y == classes[a]) | (y == classes[b])
        ginis.append(gini(y[among] == classes[b], score[among]))
    return float(np.average(ginis, weights=[sizes[a] * sizes[b] for a, b in pairs]))


def threshold_ar(y: np.ndarray, proba: np.ndarray) -> list[float]:
    """Accuracy ratio at each threshold.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        K - 1 values. Value k is the Gini of P(y > k) as a ranking of the runs harder than
        class k above the others; NaN when no run or every run is harder.
    """
    return [gini(y > k, above) for k, above in enumerate(exceedance(proba).T)]


def ks_statistic(y_binary: np.ndarray, score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic of a yes/no question.

    Args:
        y_binary: The true answers.
        score: A figure that should be higher for yes.

    Returns:
        The largest gap between the score's cumulative distributions for yes and for no, 0 to 1.
        NaN when only one answer occurs.
    """
    if not can_rank(y_binary, score):
        return math.nan
    yes = np.asarray(y_binary, dtype=bool)
    return float(scipy.stats.ks_2samp(score[yes], score[~yes], method="asymp").statistic)


def roc_points(y_binary: np.ndarray, score: np.ndarray,
               max_points: int = mc.CURVE_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Points of the ROC curve of a yes/no question, few enough to draw.

    Args:
        y_binary: The true answers.
        score: A figure that should be higher for yes.
        max_points: Most points to return. A curve with more is thinned evenly; both ends stay.

    Returns:
        An (x, y) tuple of arrays, from (0, 0) to (1, 1): x is the share of the no runs that
        score above a limit, y the share of the yes runs, while the limit falls. One NaN point
        when only one answer occurs.
    """
    if not can_rank(y_binary, score):
        return np.array([math.nan]), np.array([math.nan])
    false_rate, true_rate, _ = skm.roc_curve(y_binary, score)
    keep = np.linspace(0, len(true_rate) - 1, min(len(true_rate), max_points)).round().astype(int)
    return false_rate[keep], true_rate[keep]


def cap_curve(y_binary: np.ndarray, score: np.ndarray,
              max_points: int = mc.CURVE_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Points of the cumulative accuracy profile (CAP) of a yes/no question.

    Args:
        y_binary: The true answers.
        score: A figure that should be higher for yes.
        max_points: Most points to return, as in roc_points.

    Returns:
        An (x, y) tuple of arrays, from (0, 0) to (1, 1): taking the runs from the highest score
        down, x is the share of all runs taken and y the share of the yes runs among them. Runs
        with equal scores are taken together. One NaN point when only one answer occurs.
    """
    if not can_rank(y_binary, score):
        return np.array([math.nan]), np.array([math.nan])
    false_rate, true_rate = roc_points(y_binary, score, max_points)
    yes_share = np.mean(y_binary)
    return yes_share * true_rate + (1 - yes_share) * false_rate, true_rate


# ---------------------------------------------------------------- errors in classes

def rps_per_row(y: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """Ranked probability score of each run.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        For each run the mean over the K - 1 thresholds of (P(y > k) - whether it is)^2: 0 when
        the true class had probability 1, more the further away the probability lay, at most 1.
    """
    above = exceedance(proba)
    return ((above - (np.asarray(y)[:, None] > np.arange(above.shape[1]))) ** 2).mean(axis=1)


def rps(y: np.ndarray, proba: np.ndarray) -> float:
    """Mean ranked probability score (rps_per_row); the models are chosen by it. Lower is better, NaN without runs."""
    return float(rps_per_row(y, proba).mean()) if len(y) else math.nan


def mse_score(y: np.ndarray, proba: np.ndarray) -> float:
    """Mean squared gap between true class and expected score, all steps counted as equal. NaN without runs."""
    return float(np.mean((y - expected_score(proba)) ** 2)) if len(y) else math.nan


def rmse_score(y: np.ndarray, proba: np.ndarray) -> float:
    """Square root of mse_score: a typical error of the expected score, in classes."""
    return math.sqrt(mse_score(y, proba))


# ---------------------------------------------------------------- calibration and drift

def bin_edges(values: np.ndarray, bins: int) -> np.ndarray:
    """Limits that divide values into bins of about equal size, never between two equal values.

    np.quantile and pandas.qcut can put the limits so that a rare value shares a bin with a very
    common one (5% zeros beside 95% ones). Here a value goes where the middle of its ranks falls.

    Args:
        values: The values, none missing.
        bins: Most bins to make. There are fewer when many values are equal.

    Returns:
        The highest value of every bin but the last. np.searchsorted(edges, x) then gives the
        bin of each x, from 0; for x outside the range of values it is the first or last bin.
    """
    ordered = np.sort(values)
    position = np.floor((scipy.stats.rankdata(ordered) - 0.5) * bins / len(ordered))
    return ordered[np.flatnonzero(np.diff(position))]


def ece(y_binary: np.ndarray, p: np.ndarray, bins: int = mc.QUANTILE_BINS) -> float:
    """Expected calibration error of a yes/no question.

    Args:
        y_binary: The true answers.
        p: Predicted probability of yes.
        bins: Number of bins of about equal size (bin_edges) the runs are put in by p.

    Returns:
        The gap between the mean probability and the share of yes in each bin, averaged over
        all runs: 0 is perfect. NaN without runs or when a probability is missing.
    """
    if not len(p) or np.isnan(p).any():
        return math.nan
    gap = np.bincount(np.searchsorted(bin_edges(p, bins), p), weights=p - y_binary)     # summed over each bin's runs
    return float(np.abs(gap).sum() / len(p))


def calibration_slope_intercept(y_binary: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Straight line that would correct the predicted probabilities, on the logit scale.

    Fits logit(P(yes)) = intercept + slope * logit(p) by maximum likelihood.

    Args:
        y_binary: The true answers.
        p: Predicted probability of yes. Values within LOGIT_CLIP of 0 or 1 count as that far
            away, because the logit of 0 or 1 is infinite.

    Returns:
        A (slope, intercept) tuple; (1, 0) is perfect. A slope under 1 means the probabilities
        are too extreme, over 1 too timid; an intercept over 0 means they are too low (at a slope
        of 1). Both are NaN when no line fits best: only one answer occurs, p is the same for
        every run, or one probability divides the yes from the no runs.
    """
    if not can_rank(y_binary, p):
        return math.nan, math.nan
    yes = np.asarray(y_binary, dtype=bool)
    x = logit(np.clip(p, mc.LOGIT_CLIP, 1 - mc.LOGIT_CLIP))
    if x[yes].min() >= x[~yes].max() or x[yes].max() <= x[~yes].min():
        return math.nan, math.nan
    fit = LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-8).fit(x[:, None], yes)     # no penalty
    return float(fit.coef_[0, 0]), float(fit.intercept_[0])


def psi_of_shares(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index of runs that are sorted into bins already.

    Args:
        expected: Share of the reference runs in each bin.
        actual: Share of the runs to compare with them in each bin, in the same order.

    Returns:
        The sum over the bins of (actual share - expected share) * ln(actual share / expected
        share). A share under PSI_FLOOR, such as that of an empty bin, counts as PSI_FLOOR.
    """
    before, after = (np.maximum(shares, mc.PSI_FLOOR) for shares in (expected, actual))
    return float(((after - before) * np.log(after / before)).sum())


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = mc.QUANTILE_BINS) -> float:
    """Population stability index: how far a figure's distribution has moved from a reference.

    Args:
        expected: The reference values, such as the out-of-fold scores of the development runs.
        actual: The values to compare with them.
        bins: Number of bins of about equal size (bin_edges) made from expected.

    Returns:
        psi_of_shares of these bins. Under 0.10 is stable, over 0.25 shifted. NaN when either is
        empty or has missing values.
    """
    if not len(expected) or not len(actual) or np.isnan(expected).any() or np.isnan(actual).any():
        return math.nan
    edges = bin_edges(expected, bins)
    return psi_of_shares(*(np.bincount(np.searchsorted(edges, v), minlength=len(edges) + 1) / len(v)
                           for v in (expected, actual)))


# ---------------------------------------------------------------- all metrics together

def measurable(proba: np.ndarray) -> bool:
    """Whether there is at least one run and no probability is missing."""
    return len(proba) > 0 and not np.isnan(proba).any()


def weighted_kappa(y: np.ndarray, proba: np.ndarray, weights: str) -> float:
    """Agreement of the most probable class with the true one beyond chance.

    Args:
        y: True class of each run.
        proba: Class probabilities.
        weights: How much a miss counts: "linear" by its distance in classes, "quadratic" by
            the distance squared.

    Returns:
        1 for full agreement, 0 for no more than chance. NaN when all runs have the same class or
        a probability is missing.
    """
    if len(np.unique(y)) < 2 or not measurable(proba):
        return math.nan
    # labels: without them a class nobody has would be left out and its neighbours count as one step apart.
    return float(skm.cohen_kappa_score(y, hard_class(proba), labels=np.arange(proba.shape[1]), weights=weights))


def headline_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Work out the headline metrics only; much faster than all_metrics.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        A value for each of HEADLINE_METRICS, in that order; all_metrics explains them.
    """
    if not measurable(proba):
        return dict.fromkeys(HEADLINE_METRICS, math.nan)
    off = np.abs(hard_class(proba) - y)
    mse = mse_score(y, proba)
    return {
        "accuracy": float(np.mean(off == 0)),
        "within_one": float(np.mean(off <= 1)),
        "ar": accuracy_ratio(y, expected_score(proba)),
        "rmse_score": math.sqrt(mse),
        "mse_score": mse,
        "qwk": weighted_kappa(y, proba, "quadratic"),
        "rps": rps(y, proba),
    }


def all_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Work out every metric of one model on one set of runs.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        A value for each of METRIC_KEYS, in that order:
          n: number of runs.
          accuracy, within_one, within_two: share of runs whose most probable class is right, at
            most one class off, or at most two.
          gross_error: share of runs whose most probable class is more than one class off.
          under_rate, over_rate: share of runs called easier, or harder, than they are rated.
          balanced_accuracy: mean over the rated classes of the share called right.
          f1_macro, f1_weighted: mean F1 of the classes rated or predicted, each counting the
            same or by its number of runs.
          qwk, lwk, mcc: agreement beyond chance: weighted kappa (quadratic, linear) and
            Matthews correlation.
          ar, kendall_tau: how well the expected score ranks the runs by class (accuracy_ratio;
            Kendall's tau-b).
          ar_threshold_k, ks_k, ece_k: accuracy ratio, KS statistic and calibration error of
            P(y > k).
          mse_score, rmse_score, mae_score, r2_score: errors of the expected score, in classes.
          mse_class, rmse_class, mae_class: the same for the most probable class.
          rps: mean ranked probability score. rps_skill: 1 - rps / the rps of giving every run
            the class shares of these runs, so 0 is no better than knowing the shares only.
          log_loss, brier: error of the probabilities, ignoring the order of the classes (brier
            sums over the classes, so 2 is the worst with three classes or more).
          auc_ovr_macro: mean AUC of each class's probability for that class against the rest.
        What does not apply is NaN: thresholds of absent classes (or beyond K - 2), auc_ovr_macro
        when a class is absent, the figures that compare classes when there is only one, and
        everything but n without runs or with a missing probability.
    """
    out = dict.fromkeys(METRIC_KEYS, math.nan) | {"n": len(y)}
    if not measurable(proba):
        return out
    classes = np.arange(proba.shape[1])
    score, hard = expected_score(proba), hard_class(proba)
    sums_to_one = proba / proba.sum(axis=1, keepdims=True)      # 32-bit floats and rounded files are a bit off
    mse_class = float(np.mean((y - hard) ** 2))
    out |= headline_metrics(y, proba)
    out |= {
        "balanced_accuracy": skm.recall_score(y, hard, labels=np.unique(y), average="macro"),
        "f1_macro": skm.f1_score(y, hard, average="macro"),
        "f1_weighted": skm.f1_score(y, hard, average="weighted"),
        "within_two": np.mean(np.abs(hard - y) <= 2),
        "gross_error": np.mean(np.abs(hard - y) > 1),
        "under_rate": np.mean(hard < y),
        "over_rate": np.mean(hard > y),
        "mae_score": np.mean(np.abs(y - score)),
        "mse_class": mse_class,
        "rmse_class": math.sqrt(mse_class),
        "mae_class": np.mean(np.abs(y - hard)),
        "log_loss": skm.log_loss(y, sums_to_one, labels=classes),
        "brier": skm.brier_score_loss(y, sums_to_one, labels=classes),
        "auc_ovr_macro": (np.mean([gini(y == k, proba[:, k]) for k in classes]) + 1) / 2,
    }
    if len(np.unique(y)) > 1:
        shares = np.mean(np.asarray(y)[:, None] == classes, axis=0)
        out |= {
            "lwk": weighted_kappa(y, proba, "linear"),
            "mcc": skm.matthews_corrcoef(y, hard),
            "kendall_tau": scipy.stats.kendalltau(y, score).statistic,
            "r2_score": skm.r2_score(y, score),
            "rps_skill": 1 - out["rps"] / rps(y, np.tile(shares, (len(y), 1))),
        }
    for k, above in enumerate(exceedance(proba).T):
        out |= {f"ar_threshold_{k}": gini(y > k, above), f"ks_{k}": ks_statistic(y > k, above),
                f"ece_{k}": ece(y > k, above)}
    return {key: out[key] if key == "n" else float(out[key]) for key in METRIC_KEYS}


# ---------------------------------------------------------------- tables

def per_class_table(y: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """Precision, recall and F1 of the most probable class.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        One row per class (the index), with precision (share of the runs given this class that
        have it), recall (share of the runs of this class given it), f1 and support (runs of
        this class). Precision is NaN when no run is given the class, recall when none has it,
        f1 when both.

    Raises:
        ValueError: A probability is missing.
    """
    classes = pd.RangeIndex(proba.shape[1], name="class")
    figures = (math.nan, math.nan, math.nan, 0)                 # without runs, which scikit-learn does not accept
    if len(y):
        figures = skm.precision_recall_fscore_support(y, hard_class(proba), labels=classes.to_numpy(),
                                                      zero_division=np.nan)
    return pd.DataFrame(dict(zip(("precision", "recall", "f1", "support"), figures)), index=classes)


def confusion(y: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """Count the runs by true and most probable class.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        (K, K) array of counts: row = true class, column = predicted class. All 0 without runs.

    Raises:
        ValueError: A probability is missing.
    """
    classes = np.arange(proba.shape[1])
    if not len(y):                                              # scikit-learn does not accept that
        return np.zeros((len(classes), len(classes)), dtype=int)
    return skm.confusion_matrix(y, hard_class(proba), labels=classes)


def match_shares(counts: np.ndarray) -> dict[str, float]:
    """Work out how often a model gives the official rating, and to which side it misses.

    The scale limits the direction of a miss: an easy run cannot be called easier, and an expert
    run cannot be called harder. So compare the shares harder and easier between models on the
    same runs, not between the classes.

    Args:
        counts: (K, K) array of numbers of runs, as confusion returns it: row = official class,
            column = most probable class. For the runs of one official class pass the same array
            with the other rows set to 0, not the row alone.

    Returns:
        A dict with these keys:
          n: number of runs.
          same: share of runs given their official class.
          harder, easier: share of runs given a class above, or below, the official one. With
            same they add up to 1.
          within_one, within_two: share of runs at most one, or two, classes off.
        The shares are 0 to 1, and NaN without runs.
    """
    classes = np.arange(len(counts))
    off = classes - classes[:, None]                            # classes too hard (above 0) or too easy (below 0)
    kinds = {"same": off == 0, "harder": off > 0, "easier": off < 0, "within_one": np.abs(off) <= 1,
             "within_two": np.abs(off) <= 2}
    n = int(counts.sum())
    return {"n": n} | {name: float(counts[which].sum() / n) if n else math.nan for name, which in kinds.items()}


def decile_table(y: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """Compare the runs' true classes over ten equal steps of the expected score.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        One row per decile of the expected score (the index, 1 = the easiest runs), with n,
        mean_score, mean_true_class and share_0..share_<K-1> (share of the runs in each class).
        Runs with equal scores share a decile, so there can be fewer than ten. The table's
        attrs["monotone"] says whether mean_true_class never falls from one decile to the next.

    Raises:
        ValueError: A probability is missing.
    """
    check_complete(proba)
    score = expected_score(proba)
    decile = np.searchsorted(bin_edges(score, 10), score) + 1
    runs = pd.DataFrame({"mean_score": score, "mean_true_class": y}
                        | {f"share_{k}": y == k for k in range(proba.shape[1])})
    by_decile = runs.groupby(decile)
    table = by_decile.mean().rename_axis("decile")
    table.insert(0, "n", by_decile.size())
    table.attrs["monotone"] = bool(table["mean_true_class"].is_monotonic_increasing)
    return table


# ---------------------------------------------------------------- uncertainty

def group_bootstrap(y: np.ndarray, proba_by_model: dict[str, np.ndarray], groups: np.ndarray, draws: int,
                    seed: int) -> pd.DataFrame:
    """Repeat the headline metrics on random draws of whole groups, to see how much they vary.

    Runs of one group are alike, so drawing single runs would make the results look more certain
    than they are. Each draw takes as many groups as there are, with replacement, and all runs
    of each; a group drawn twice counts twice.

    Args:
        y: True class of each run.
        proba_by_model: Class probabilities of each model, by the model's name.
        groups: Group of each run.
        draws: Number of draws.
        seed: Seed of the random numbers.

    Returns:
        One row per draw and model: draw (from 0), model, and the HEADLINE_METRICS. Within a draw
        every model is measured on the same runs, so the difference between two models can be
        taken draw by draw.
    """
    members = list(pd.Series(range(len(y))).groupby(np.asarray(groups)).indices.values())
    rng = np.random.default_rng(seed)
    rows = []
    for draw in range(draws):
        drawn = np.concatenate([members[g] for g in rng.integers(len(members), size=len(members))])
        rows += [{"draw": draw, "model": model} | headline_metrics(y[drawn], proba[drawn])
                 for model, proba in proba_by_model.items()]
    return pd.DataFrame(rows)


def nadeau_bengio_se(diffs: np.ndarray, n_train: int, n_test: int) -> float:
    """Standard error of the mean difference between two models over cross-validation folds.

    The training sets of the folds overlap, so the differences are not independent and the plain
    standard error is too small. Nadeau and Bengio's correction adds n_test / n_train to 1 / J.

    Args:
        diffs: Difference between the two models' metric in each of the J folds.
        n_train: Runs a fold is fitted on.
        n_test: Runs a fold is scored on.

    Returns:
        sqrt((1 / J + n_test / n_train) * variance of diffs); NaN with fewer than two folds.
    """
    if len(diffs) < 2:
        return math.nan
    return math.sqrt((1 / len(diffs) + n_test / n_train) * np.var(diffs, ddof=1))
