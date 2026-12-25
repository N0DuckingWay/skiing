#!/usr/bin/env python3
"""Train the run difficulty models and choose three candidates, without looking at the test runs.

Reads <data-dir>/model/difficulty_model_data.csv and difficulty_cleaning.json (from
clean_dataset.py) and writes, under <data-dir>/model/:

    feature_spec.json                  the predictors of each model and how they are prepared
    variable_analysis.csv, binning.json, binning_base.json, correlation.csv, selection_log.csv
                                       what is known about each predictor, and why it stayed or went
    cv_results.csv                     every setting tried, scored on each fold
    oof_predictions.csv                a prediction for every development run by models that did not
                                       see it (out-of-fold), for the candidates and the baselines
    models/*.joblib                    the candidates and baselines, fitted on all development runs
    development.json                   everything else about the training, and what it was made from
    candidates.json                    the three candidates, frozen for the test

Only development runs (split "dev") are used, and for one check also the runs without a rating.
It has twelve stages. Stages 1 to 5 (build_feature_spec) make the three predictor lists of
feature_spec.json:

    1. Describe every candidate predictor and drop weak and repeated ones (variable_analysis.py).
    2. Take each block of predictors out in turn, to see what it is worth (block_ablation). The
       OSM tags, the local context and whether a run is mapped as an area only join when they
       lower the RPS by more than one SE.
    3. Drop predictors that tell tree models no more than random numbers do (prune_tree_list).
    4. Shorten the list of F1 to at most 15 predictors with sound signs, and bend those whose effect
       is no straight line (refine_linear).
    5. Check how much all this depends on the runs at hand (stability).

Stages 6 to 12 (develop) choose the models:

    6. Try settings for every family that has some, on repeat 1 of the folds (tune).
    7. Score the best three of each family, F1 and the baselines on repeats 2 and 3, and choose one
       setting per family: the simplest within one SE of the best (compare_families).
    8. Check the assumption behind F1 (odds_check).
    9. Choose the three candidates (choose_candidates), and correct their probabilities with a
       temperature where that helps (calibrate).
    10. See whether more runs would make them better (learning_curves).
    11. See how much easier new trails of known resorts are (in_resort_cv), and whether the runs
        without a rating look different (covariate_shift).
    12. Fit the candidates and baselines on all development runs, and freeze the candidates.

Models are compared by their ranked probability score (RPS, lower is better) on the same folds of
the development runs. "Within one SE" always means: the mean difference in RPS between two models
over those folds is at most its corrected standard error (model_metrics.nadeau_bengio_se).

The two test sets are meant to be looked at once. freeze writes the chosen candidates to
candidates.json together with a signature of the data. evaluate_models.py notes in the same file
every time it opens the test sets. From then on check_lock stops any new training, because results
seen once must not guide the next choice. Training again all the same (--refreeze) is possible, but
the file keeps the history, so that it shows on the dashboard.

Typical usage example:

    python difficulty_model/train_models.py --data-dir "/path/to/osm_data/data"

It stops when the dataset was cleaned with other settings or code than those of now: run
clean_dataset.py first then. It does nothing when the data, the settings and the code are the same
as last time; --force trains again all the same. --report prints the summary and writes nothing:
the stored one if the results are up to date, else that of a new training. --quick shows in a few
minutes that everything works: it writes to <data-dir>/model/quick/, tries few settings, grows few
trees, and leaves out some development runs (quick_standins) on which evaluate_models.py --quick
can then pretend to test. Its results mean nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import subprocess
import sys
import time
from collections.abc import Collection, Iterable, Iterator
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.stats
from joblib import Parallel, delayed
from pandas.api.types import is_numeric_dtype
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import build_dataset  # noqa: E402
import clean_dataset  # noqa: E402
import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import ordinal_models as om  # noqa: E402
import variable_analysis as va  # noqa: E402
from common import (  # noqa: E402
    DEFAULT_DATA_DIR,
    finish,
    log,
    now_iso,
    read_json,
    setup_logging,
    tmp_path,
    write_json,
)
from elevation import file_signature  # noqa: E402

FOLD_METRICS = ("rps", "log_loss", "ar", "accuracy", "rmse_score")      # what each fold's held-out runs are scored by
CV_COLUMNS = ["family", "setting_id", "params", "stage", "repeat", "fold", *FOLD_METRICS, "fit_seconds",
              "best_iteration", "not_converged", "train_ar", "n_train", "n_test"]       # columns of cv_results.csv
DATA_NAME = "difficulty_model_data.csv"     # the cleaned dataset that clean_dataset.py writes
CLEANING_NAME = "difficulty_cleaning.json"  # its manifest, which describes the splits
BASELINES = ("B0", "B1", "B2")              # the models every candidate is compared with
MODEL_NAMES = ("candidate_1", "candidate_2", "candidate_3", *BASELINES)     # the saved models, as every table calls them
SELECTION_TABLES = ("variable_analysis", "correlation", "selection_log")    # tables of build_feature_spec that become a CSV
SELECTION_DICTS = ("binning", "binning_base")                               # those that become a JSON file
DEVELOPMENT_TABLES = ("block_ablation", "permutation_importance", "transforms", "coefficient_stability",
                      "selection_stability")                                # those that go into development.json
LIBRARIES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "statsmodels", "joblib")    # their versions are recorded
AGAIN = "redundancy with blocks"            # stage of selection_log.csv: linear_redundancy once more after a block joined
BACKWARD, SPLINE = "backward elimination", "spline"     # the two stages of refine_linear, also in selection_log.csv
STEP_TEXT = {"log": "log(1 + x)", "share": "x / 100", "indicator": "above 0 or not",
             "spline": "curve"}             # how transforms_table words the steps of ordinal_models.LINEAR_STEPS


def as_json(value: object) -> str:
    """Write settings as JSON text that is the same for equal settings.

    Args:
        value: Lists, dicts and plain values, numpy numbers included.

    Returns:
        The text, with the keys of every dict in alphabetical order.
    """
    return json.dumps(value, sort_keys=True, default=lambda number: number.item())


def plain(value: object) -> object:
    """Make a value fit for a JSON file.

    Args:
        value: Dicts, lists and tuples of plain values and numpy numbers, at any depth.

    Returns:
        The same with plain Python values and lists only, and None for NaN, which JSON does not have.
    """
    if isinstance(value, dict):
        return {key: plain(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(entry) for entry in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and math.isnan(value) else value


# ---------------------------------------------------------------- cross-validation

def class_probabilities(model, X: pd.DataFrame) -> np.ndarray:
    """Predict with a column for every class, also for those the model was not fitted on.

    Args:
        model: A fitted model.
        X: The runs.

    Returns:
        (n, 4) array, one column per class of CLASS_NAMES. A class that no training run had gets 0.
    """
    proba = np.zeros((len(X), len(mc.CLASS_NAMES)))
    proba[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(X)
    return proba


def needed_columns(model) -> list[str]:
    """Find the columns a model picks from the runs.

    Args:
        model: A model from build_model, or any classifier.

    Returns:
        Their names. Empty for B0, which uses none, and for a classifier that is not from build_model.
    """
    first = model[0] if isinstance(model, Pipeline) else model
    return [c for _, _, columns in first.transformers for c in columns] if isinstance(first, ColumnTransformer) else []


def has_converged(model) -> bool:
    """Tell whether a fitted model settled, or its search for coefficients was cut short.

    This is read from the model. scikit-learn and statsmodels also give a ConvergenceWarning, but
    warnings can't be caught safely while models are fitted on several threads.

    Args:
        model: A fitted model.

    Returns:
        For the ordered logits (F1, B1, B2) their converged_. For F2 False when it took all the steps
        it may take (max_iter), which is when scikit-learn warns. True for all others: they have
        nothing to settle, and how long F6 learns is one of its settings (SilentMLPClassifier).
    """
    last = model[-1] if isinstance(model, Pipeline) else model
    if isinstance(last, LogisticRegression):
        return bool((last.n_iter_ < last.max_iter).all())
    return getattr(last, "converged_", True)


def cv_predict(model, X: pd.DataFrame, y, groups, folds: np.ndarray, label: str = "",
               fit_on: np.ndarray | None = None) -> tuple[np.ndarray, list[dict]]:
    """Predict every run with a model that was fitted without the run's fold.

    A fit fails when it raises a ValueError (as scikit-learn, XGBoost and numpy do when the data
    don't allow one) or says itself that it did not converge (converged_, the ordered logits).
    The fold's predictions and figures are missing then and the reason is logged. The mean RPS of
    such a model is missing too, which is how the rules below leave it out. F2 is different: when it
    does not converge, it is scored all the same, and only not_converged tells.

    A mistake in the code is no failed fit and is raised: a predictor that is not in X, or a
    TypeError. scikit-learn's error for a setting that makes no sense is both a TypeError and a
    ValueError, so it is raised. That of XGBoost is only a ValueError: a wrong setting of F4 or F5
    looks like a failed fit. stop_on_failed_fits notices when that happens to every setting.

    Args:
        model: A model from build_model, or any classifier. It is not changed: a copy is fitted
            for each fold.
        X: The runs, with at least the columns the model uses. Development runs only.
        y: Class of each run.
        groups: Group of each run, for the models that stop early.
        folds: Fold of each run, for one repeat. Any numbers will do; quick mode has no fold 0.
        label: What the log calls the model when a fit fails; the name of its class if empty.
        fit_on: For each run whether a model may be fitted on it; None for all. Every run is scored.

    Returns:
        A (proba, rows) tuple. proba is an (n, 4) array of class probabilities in the order of X.
        rows has one dict per fold, in rising order: fold; rps, log_loss, ar, accuracy and
        rmse_score of the held-out runs; train_ar (the accuracy ratio on the runs it was fitted
        on, which shows overfitting); fit_seconds; best_iteration (best_iteration_ of a model that
        stops early: from 0, so one less than its number of trees; a list for F5; None for other
        models); not_converged (1 if the model did not converge, see has_converged, else 0; NaN if the
        fit raised an error); n_train and n_test (number of runs); failure (why the fit failed; empty
        if it did not).

    Raises:
        ValueError: A run has no fold. Test runs have none.
        KeyError: X lacks a column that the model uses.
        TypeError: scikit-learn refuses a setting of the model, or there is another mistake in the code.
    """
    y, groups, folds = np.asarray(y), np.asarray(groups), np.asarray(folds, dtype=float)
    if np.isnan(folds).any():
        raise ValueError(f"{np.isnan(folds).sum()} runs without a fold; only development runs have one")
    absent = [c for c in needed_columns(model) if c not in X]
    if absent:
        raise KeyError(f"the runs lack columns that the model uses: {', '.join(absent)}")
    proba, rows = np.full((len(X), len(mc.CLASS_NAMES)), np.nan), []
    usable = np.ones(len(X), dtype=bool) if fit_on is None else np.asarray(fit_on)
    for fold in np.unique(folds):
        train, test = np.flatnonzero((folds != fold) & usable), np.flatnonzero(folds == fold)
        started, failure = time.perf_counter(), ""
        try:
            fitted = om.fit_model(clone(model), X.iloc[train], y[train], groups[train])
            last = fitted[-1] if isinstance(fitted, Pipeline) else fitted
            not_converged = int(not has_converged(fitted))
            if not getattr(last, "converged_", True):
                failure = "it did not converge"
        except ValueError as error:
            if isinstance(error, TypeError):        # scikit-learn's InvalidParameterError is both
                raise
            failure, not_converged = str(error) or type(error).__name__, math.nan
        seconds = time.perf_counter() - started
        if not failure:
            proba[test] = class_probabilities(fitted, X.iloc[test])
            train_ar = mm.accuracy_ratio(y[train], mm.expected_score(class_probabilities(fitted, X.iloc[train])))
            best_iteration = getattr(last, "best_iteration_", None)
        else:
            name = label or type(model[-1] if isinstance(model, Pipeline) else model).__name__
            log.warning("%s, fold %d: could not be fitted: %s", name, fold, failure)
            train_ar, best_iteration = math.nan, None
        metrics = mm.all_metrics(y[test], proba[test])
        rows.append({"fold": int(fold)} | {name: metrics[name] for name in FOLD_METRICS}
                    | {"train_ar": train_ar, "fit_seconds": seconds, "best_iteration": best_iteration,
                       "not_converged": not_converged, "n_train": len(train), "n_test": len(test), "failure": failure})
    return proba, rows


def setting_name(family: str, params: dict) -> str:
    """Id of a family with these settings (setting_id in every table). Equal settings always get the same one."""
    return f"{family}-{hashlib.md5(as_json(params).encode()).hexdigest()[:8]}"


def score_and_predict(family: str, params: dict, spec: dict, data: pd.DataFrame, repeats: Collection[int], jobs: int,
                      stage: str = "tune") -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Cross-validate one setting of a family, and keep the predictions.

    Args:
        family: Id of the family or baseline.
        params: Its settings, as for build_model.
        spec: The predictor lists, as in feature_spec.json.
        data: The development runs, with y, group_id and the folds (cv_fold_r1, ..).
        repeats: The repeats of the folds to use, from 1.
        jobs: Number of repeats that run at the same time, on threads.
        stage: What the scores are for: "tune" (search for settings) or "final" (leaderboard).

    Returns:
        A (rows, proba) tuple. rows has one row per repeat and fold with the columns of
        cv_results.csv (CV_COLUMNS) and failure. setting_id is that of setting_name and params is JSON
        text. cv_predict explains the figures. A fit that failed is logged with the family, setting_id,
        repeat and fold. proba has the class probabilities of the held-out runs for each repeat, as
        an (n, 4) array in the order of data.
    """
    setting = {"family": family, "setting_id": setting_name(family, params), "params": as_json(params), "stage": stage}
    model = om.build_model(family, params, spec)
    results = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(cv_predict)(model, data, data["y"], data["group_id"], data[f"cv_fold_r{repeat}"],
                            label=f"family {family}, setting {setting['setting_id']}, repeat {repeat}") for repeat in repeats)
    rows = pd.DataFrame([setting | {"repeat": repeat} | row for repeat, (_, rows) in zip(repeats, results) for row in rows],
                        columns=[*CV_COLUMNS, "failure"]).astype({"not_converged": "Int64"})
    return rows, [proba for proba, _ in results]


def score_config(family: str, params: dict, spec: dict, data: pd.DataFrame, repeats: Collection[int], jobs: int,
                 stage: str = "tune") -> pd.DataFrame:
    """Cross-validate one setting of a family, without keeping the predictions (see score_and_predict).

    Args:
        family: Id of the family or baseline.
        params: Its settings, as for build_model.
        spec: The predictor lists, as in feature_spec.json.
        data: The development runs, with y, group_id and the folds (cv_fold_r1, ..).
        repeats: The repeats of the folds to use, from 1.
        jobs: Number of repeats that run at the same time, on threads.
        stage: What the scores are for: "tune" (search for settings) or "final" (leaderboard).

    Returns:
        One row per repeat and fold: family, setting_id (setting_name), params (as JSON text), stage,
        repeat, fold; rps, log_loss, ar, accuracy and rmse_score of the held-out runs; fit_seconds;
        best_iteration (the best tree of a model that stops early, from 0); not_converged (1 or 0);
        train_ar (the accuracy ratio on the runs fitted on); n_train and n_test (number of runs); and
        failure (why the fit failed, else empty). The figures of a failed fit are missing.
    """
    return score_and_predict(family, params, spec, data, repeats, jobs, stage)[0]


# ---------------------------------------------------------------- comparing settings

def paired_difference(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float]:
    """Compare the RPS of two models fold by fold.

    Some folds are harder than others for every model. The differences within the folds leave that
    out, so they tell two models apart far better than two means would.

    Args:
        a: Per-fold rows of one model: repeat, fold, rps, n_train and n_test. Only the folds that
            are in both a and b count.
        b: The same for the other model.

    Returns:
        A (diff, se) tuple: the mean of a's RPS minus b's (negative when a is better), and its
        Nadeau-Bengio standard error. Both are NaN when a fit failed in one of the folds, and se
        also with a single fold.

    Raises:
        ValueError: a and b have no fold in common, or one of them has a fold twice.
    """
    both = a.merge(b, on=["repeat", "fold"], suffixes=("_a", "_b"), validate="one_to_one")
    if both.empty:
        raise ValueError("the two models have no fold in common")
    diffs = (both["rps_a"] - both["rps_b"]).to_numpy()          # numpy, because pandas would skip a missing value
    n_train, n_test = (both[[f"{n}_a", f"{n}_b"]].to_numpy().mean() for n in ("n_train", "n_test"))
    return float(diffs.mean()), mm.nadeau_bengio_se(diffs, n_train, n_test)


def size_of(value: object) -> float:
    """Put the value of a setting on a scale from small to large.

    Args:
        value: A number, None (no limit), "sqrt" (max_features) or the sizes of hidden layers.

    Returns:
        A number to compare it by: infinity for None or NaN (which pandas makes of None), minus
        infinity for "sqrt", which is less than any share of the predictors, and the total number
        of units for hidden layers.
    """
    if isinstance(value, (list, tuple)):
        return float(sum(value))
    if value == "sqrt":
        return -math.inf
    return math.inf if value is None or math.isnan(value) else float(value)


def one_se_pick(settings: pd.DataFrame, fold_rows: pd.DataFrame, complexity: dict[str, int]) -> str:
    """Choose the simplest setting that is about as good as the best one.

    Args:
        settings: The settings to choose from: setting_id and one column per parameter.
        fold_rows: Their per-fold rows (score_config), all on the same folds. Rows of other settings
            are ignored.
        complexity: The parameters that say which setting is simpler, the most important first: 1
            when a smaller value is simpler, -1 when a larger one is (COMPLEXITY).

    Returns:
        The setting_id of the simplest among the settings whose RPS is within one SE of the lowest.
        Of equally simple ones it is the one with the lower RPS. A setting whose fit failed in any
        fold is never chosen.

    Raises:
        ValueError: Every setting failed in some fold, or the settings were not all scored on the same
            repeats and folds (or not at all), so that their mean RPS can't be compared.
    """
    rows = {setting: fold_rows[fold_rows["setting_id"] == setting] for setting in settings["setting_id"]}
    scored_on = {setting: set(zip(own["repeat"], own["fold"])) for setting, own in rows.items()}
    first = next(iter(scored_on), None)
    if first is not None and not scored_on[first]:
        raise ValueError(f"setting {first} was not scored on any fold")
    odd = [setting for setting, folds in scored_on.items() if folds != scored_on[first]]
    if odd:
        raise ValueError(f"the settings were not all scored on the same folds: {', '.join(odd)} differ from {first}")
    rps = {setting: own["rps"].to_numpy().mean() for setting, own in rows.items()}
    rps = {setting: value for setting, value in rps.items() if not math.isnan(value)}
    if not rps:
        raise ValueError("every setting failed in at least one fold")
    best = min(rps, key=rps.get)

    def is_close(setting: str) -> bool:
        """Whether a setting is within one SE of the best one. One that failed is not: its difference is NaN."""
        diff, se = paired_difference(rows[setting], rows[best])
        return setting == best or diff <= se

    def rank(setting: dict) -> tuple:
        """What the settings are sorted by, simplest first."""
        return *(sign * size_of(setting[name]) for name, sign in complexity.items()), rps[setting["setting_id"]]

    close = [setting for setting in settings.to_dict("records") if is_close(setting["setting_id"])]
    return min(close, key=rank)["setting_id"]


# ---------------------------------------------------------------- comparing families

def within_one_se(families: Iterable[str], best: str, pair_diff: pd.DataFrame) -> list[str]:
    """Find the families that are about as good as the best one.

    Args:
        families: The families to look at.
        best: The one with the lowest RPS.
        pair_diff: a, b, diff (RPS of a minus that of b) and se, for every ordered pair.

    Returns:
        Those whose RPS is at most one SE above that of best, best included, in the order given.
    """
    gaps = pair_diff.set_index(["a", "b"])
    return [f for f in families if f == best or gaps.loc[(f, best), "diff"] <= gaps.loc[(f, best), "se"]]


def choose_candidates(leaderboard: pd.DataFrame, pair_diff: pd.DataFrame, po_violated: bool,
                      po_unknown: bool = False) -> list[dict]:
    """Choose the three families that go to the test.

    1. The transparent benchmark: F1. It is F2 instead when F1 has no valid score, or when F1 did not
       pass the check of its proportional-odds assumption and F2 beats F1 by more than one SE.
    2. The best performer: the lowest RPS among F3 to F6.
    3. The challenger: the lowest RPS among the families that are left. When others are within one
       SE of it, F5 goes first, then the simplest (FAMILY_SIMPLICITY).

    Args:
        leaderboard: One row per family: family, rps and valid (whether it was fitted and scored in
            every fold). Rows of baselines are ignored.
        pair_diff: The differences between the families, as for within_one_se.
        po_violated: Whether F1 did not pass that check: some row of odds_check violates the assumption,
            or could not be estimated, which must not count as a pass.
        po_unknown: Whether the only thing in the way was that rows could not be estimated: none is known
            to violate the assumption. The choice is the same, but the reason says so.

    Returns:
        Three dicts with slot (1 to 3, as above), family and reason (why, for people to read).

    Raises:
        SystemExit: Fewer than three families have a valid score, or neither F1 nor F2 has one.
    """
    scores = leaderboard[leaderboard["valid"]].set_index("family")["rps"].dropna()
    rps = scores[[f for f in mc.FAMILY_SIMPLICITY if f in scores.index]]        # simplest first, which settles ties
    if len(rps) < 3:
        sys.exit(f"Three candidates need three families with a valid score, but only {len(rps)} have one "
                 f"({', '.join(rps.index) or 'none'}). The log says why the others failed.")
    if "F1" not in rps.index and "F2" not in rps.index:
        sys.exit("Neither F1 nor F2 has a valid score, so there is no transparent benchmark. The log says why they failed.")

    check = ("could not be checked for its proportional-odds assumption, because some threshold has no best fit," if po_unknown
             else "did not pass the check of its proportional-odds assumption,")
    if "F1" not in rps.index:
        benchmark, why = "F2", "F1 has no valid score"
    elif not po_violated:
        benchmark, why = "F1", "the simplest family"
    elif "F2" in rps.index and "F1" not in within_one_se(["F1"], "F2", pair_diff):
        benchmark, why = "F2", f"F1 {check} and F2 is better by more than one SE"
    else:
        benchmark, why = "F1", f"the simplest family; it {check} but F2 is not better by more than one SE"
    best = rps.drop(["F1", "F2"], errors="ignore").idxmin()
    left = rps.drop([benchmark, best])
    lowest = left.idxmin()
    close = within_one_se(left.index, lowest, pair_diff)
    challenger = "F5" if "F5" in close else close[0]
    third = f"lowest RPS ({rps[lowest]:.4f}) among the families left"
    if challenger != lowest:
        third = (f"within one SE of {lowest}, which has the {third}, and "
                 f"{'preferred because it knows the order of the classes' if challenger == 'F5' else 'simpler'}")
    return [{"slot": 1, "family": benchmark, "reason": f"transparent benchmark: {why}"},
            {"slot": 2, "family": best, "reason": f"best performer: lowest RPS ({rps[best]:.4f}) among F3 to F6"},
            {"slot": 3, "family": challenger, "reason": f"challenger: {third}"}]


def pick_recommended(candidates: list[dict], leaderboard: pd.DataFrame, pair_diff: pd.DataFrame) -> int:
    """Choose the candidate to recommend.

    Args:
        candidates: The candidates: slot and family.
        leaderboard: family and rps, as for choose_candidates.
        pair_diff: The differences between the families, as for within_one_se.

    Returns:
        The slot of the simplest candidate that is within one SE of the one with the lowest RPS.
    """
    slots = {c["family"]: c["slot"] for c in candidates}
    families = sorted(slots, key=mc.FAMILY_SIMPLICITY.index)
    best = leaderboard.set_index("family")["rps"][families].idxmin()
    return slots[within_one_se(families, best, pair_diff)[0]]


# ---------------------------------------------------------------- the test lock

def data_signature(df: pd.DataFrame) -> str:
    """Hash everything about the modelled runs that the results depend on.

    Args:
        df: The whole modeling dataset, as model_config.read_table reads it from the file. Compare
            only signatures taken from files: saving and reading a CSV can change the last digit of
            a number. The order of the rows does not matter.

    Returns:
        The md5 of osm_key, y, split and every allowed predictor of the runs with status "model",
        test runs included. Other columns and runs don't change it.
    """
    rows = df.loc[df["status"] == "model", ["osm_key", "y", "split", *mc.ALLOWLIST]].sort_values("osm_key")
    return hashlib.md5(rows.to_csv(index=False).encode()).hexdigest()


def sign_data(path: Path) -> str:
    """Take the signature of a dataset file.

    This is the only place that reads the test runs, and only to sign them.

    Args:
        path: difficulty_model_data.csv.

    Returns:
        Its data_signature.
    """
    return data_signature(mc.read_table(path))


def candidates_md5(candidates: list[dict], spec: dict, config_hash: str, data_signature: str) -> str:
    """Hash a freeze, to tell later whether test results belong to it.

    Args:
        candidates: The three candidates, with everything candidates.json says about them.
        spec: The predictor lists, as in feature_spec.json.
        config_hash: model_config.config_hash() at the freeze.
        data_signature: data_signature() of the dataset at the freeze.

    Returns:
        The md5 of all four. The order of the keys in the dicts does not matter.
    """
    return hashlib.md5(as_json([candidates, spec, config_hash, data_signature]).encode()).hexdigest()


def check_lock(path: Path, refreeze: bool, rules_changed_only: bool) -> None:
    """Stop when the test sets were ever opened, with the present candidates or with earlier ones.

    What a look showed can guide every later choice, so a refreeze doesn't lift the lock. Call it before
    anything is written. It returns when there is nothing to protect: no file, no opening in it, or
    refreeze.

    Args:
        path: candidates.json.
        refreeze: Whether the user asked to train again all the same (--refreeze).
        rules_changed_only: Whether nothing but train_models.py itself was edited since the last
            training. That is no reason to train again, so the script ends with a warning. It is False
            when the data, the settings (model_config.py) or another module changed: then the script
            ends with an error.

    Raises:
        SystemExit: The test sets were opened and refreeze is false. The exit code is 0 with
            rules_changed_only.
    """
    openings = (read_json(path) or {}).get("openings", [])
    if not openings or refreeze:
        return
    message = (f"{path.name}: the test set has been opened (last on {openings[-1]['opened_at']}). Training again could let "
               "its results guide the choice of models. --refreeze does it all the same and keeps that on record.")
    if rules_changed_only:
        log.warning("%s Only train_models.py was edited, so the frozen candidates stay as they are.", message)
        sys.exit(0)
    sys.exit(message)


def git_commit() -> str | None:
    """Commit of the checkout this file is in (edits since then don't show), or None outside of git or without git."""
    try:
        found = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                               capture_output=True, text=True)
    except OSError:         # there is no git program
        return None
    return found.stdout.strip() or None


def freeze(candidates: list[dict], spec: dict, path: Path, data_path: Path, refreeze: bool = False,
           recommended: int = 1) -> None:
    """Write down the candidates for the test, with what they were made from.

    Args:
        candidates: The three candidates: slot, family, params, n_trees, temperature and reason.
            Plain Python values, no numpy ones.
        spec: The predictor lists they use, as in feature_spec.json.
        path: candidates.json. Its history (openings, refreezes) is never lost.
        data_path: difficulty_model_data.csv.
        refreeze: Whether to replace the candidates even if the test sets were opened with them.
            What is replaced is added to refreezes.
        recommended: Slot of the recommended candidate.

    Raises:
        SystemExit: The test sets were opened and refreeze is false (check_lock).
    """
    check_lock(path, refreeze, rules_changed_only=False)
    old, now = read_json(path) or {}, now_iso()
    refreezes = old.get("refreezes", [])
    if refreeze and old:
        refreezes.append({"refrozen_at": now, "replaced_md5": old["candidates_md5"], "replaced_frozen_at": old["frozen_at"]})
    settings, data = mc.config_hash(), sign_data(data_path)
    write_json(path, {
        "candidates": candidates, "recommended": recommended, "config_hash": settings, "data_signature": data,
        "candidates_md5": candidates_md5(candidates, spec, settings, data), "git_commit": git_commit(), "frozen_at": now,
        "refreezes": refreezes, "openings": old.get("openings", [])})


# ---------------------------------------------------------------- quick mode

def quick_standins(df: pd.DataFrame) -> pd.Series:
    """Choose development runs that stand in for the two test sets in a --quick run.

    A quick run only shows that the scripts work, so it must not touch the real test sets.

    Args:
        df: The modeling dataset, or only its development runs; the result is the same for them.

    Returns:
        One text per run: "out" (fold 0 of repeat 1, so whole groups, like the out-of-resort test
        set), "in" (IN_RESORT_SHARE of the trails of the other groups, drawn like the in-resort
        test set) or "" (all others). Only development runs are ever "out" or "in".
    """
    dev, first_fold = df["split"] == "dev", df["cv_fold_r1"] == 0
    known = df[dev & ~first_fold]
    drawn = clean_dataset.draw_trails(known.groupby("trail_id")["group_id"].first(), mc.IN_RESORT_SHARE)
    return pd.Series(np.select([dev & first_fold, dev & df["trail_id"].isin(drawn)], ["out", "in"], ""), index=df.index)


# ---------------------------------------------------------------- choosing the predictors: helpers

def load_training_rows(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the runs that training may see.

    Args:
        data_dir: The pipeline's data directory (--data-dir).

    Returns:
        A (dev, score_only) tuple: the development runs, and the runs without a rating on the scale.
        Test runs are left out here, so nothing that works with these tables can use them.

    Raises:
        SystemExit: The cleaned dataset is not there.
    """
    path = mc.model_dir(data_dir) / DATA_NAME
    if not path.exists():
        sys.exit(f"Missing {path}. Run difficulty_model/clean_dataset.py first.")
    df = mc.read_table(path)
    return df[df["split"] == "dev"].astype({"y": int}), df[df["status"] == "score_only"]


def block_columns(blocks: Iterable[str]) -> list[str]:
    """Names of all predictors in these blocks of BLOCKS."""
    return [c for block in blocks for c in mc.BLOCKS[block]]


def training_folds(data: pd.DataFrame) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Go through the folds of repeat 1, the one all choices before the leaderboard are made on.

    Args:
        data: The development runs.

    Yields:
        (fold, train, valid) tuples: the number of the fold, and for each run whether it is one to
        fit on and whether it is held out.

    Raises:
        ValueError: A run has no fold. Test runs have none.
    """
    folds = data["cv_fold_r1"].to_numpy(dtype=float)
    if np.isnan(folds).any():
        raise ValueError(f"{np.isnan(folds).sum()} runs without a fold; only development runs have one")
    for fold in np.unique(folds):
        yield int(fold), folds != fold, folds == fold


def score_lists(family: str, entries: list[dict], data: pd.DataFrame, params: dict, jobs: int = 1) -> list[pd.DataFrame]:
    """Cross-validate a family on several predictor lists, on repeat 1 of the folds.

    Args:
        family: Id of the family.
        entries: The predictor lists, each like one list of feature_spec.json.
        data: The development runs.
        params: Settings of the family, as for build_model.
        jobs: Number of lists that are tried at the same time, on threads. For F1 more than one gains
            nothing: statsmodels spends its time in Python code, which runs on one thread at a time.

    Returns:
        The rows of score_config for each list, in the order given.
    """
    return Parallel(n_jobs=jobs, prefer="threads")(
        delayed(score_config)(family, params, {mc.FAMILY_LISTS[family]: entry}, data, [1], 1) for entry in entries)


def stage_rows(name: str, stage: str, columns: list[str], reasons: dict[str, str], dropped: Collection[str]) -> pd.DataFrame:
    """Write down what a stage decided, like variable_analysis.stage_log, which has no reasons for what stays.

    Args:
        name: The predictor list it is about: "tree", "linear" or "both".
        stage: Name of the stage.
        columns: The variables that reached the stage.
        reasons: Why a variable was dropped, or stays although it was in doubt, by name.
        dropped: The variables that were dropped. Each needs a reason.

    Returns:
        One row per variable with the columns of selection_log.csv.
    """
    rows = va.stage_log(name, stage, columns, {c: reasons[c] for c in dropped})
    return rows.assign(reason=[f"{stage}: {reasons[c]}" if c in reasons else "" for c in columns])


# ---------------------------------------------------------------- stage 2: blocks of predictors

def block_ablation(spec: dict, data: pd.DataFrame, blocks: dict[str, list[str]], jobs: int,
                   params: dict | None = None) -> pd.DataFrame:
    """Measure what each block of predictors is worth to XGBoost (F4), on repeat 1 of the folds.

    A block the tree list uses is taken out of it; the others are added to it. Blocks repeat each
    other, so one that hardly matters here may still do well alone. That is why one more row, B_alone,
    compares the whole of block A (the slope summary the pipeline always had) with A and B together:
    what the steepness bands add to it.

    Args:
        spec: The predictor lists. Only tree is used.
        data: The development runs.
        blocks: The predictors of each block (BLOCKS). A and B must be there.
        jobs: Number of lists that are tried at the same time, on threads.
        params: Settings of F4, as for build_model; None for its default ones.

    Returns:
        One row per block, and B_alone: block; change ("removed" or "added"); n_columns (how many
        predictors that were); rps_before and rps (without and with the change); diff (rps less
        rps_before: above 0 when removing the block hurts, below 0 when adding it helps) and its se;
        joins (whether the block joins the lists: it is one of OPTIONAL_BLOCKS, and adding it lowers
        the RPS by more than one SE).
    """
    tree = spec["tree"]["columns"]
    lists, changes = {"base": tree, "A_alone": blocks["A"]}, {}
    for block, columns in blocks.items():
        if block in mc.OPTIONAL_BLOCKS + mc.DIAGNOSTIC_BLOCKS:
            lists[block], changes[block] = [*tree, *(c for c in columns if c not in tree)], ("added", "base")
        else:
            lists[block], changes[block] = [c for c in tree if c not in columns], ("removed", "base")
    lists["B_alone"], changes["B_alone"] = [*blocks["A"], *blocks["B"]], ("added", "A_alone")
    scores = dict(zip(lists, score_lists("F4", [va.spec_entry(data, columns) for columns in lists.values()], data,
                                         params or {}, jobs)))
    rows = []
    for block, (change, before) in changes.items():
        diff, se = paired_difference(scores[block], scores[before])
        rows.append({"block": block, "change": change, "n_columns": abs(len(lists[block]) - len(lists[before])),
                     "rps_before": scores[before]["rps"].to_numpy().mean(), "rps": scores[block]["rps"].to_numpy().mean(),
                     "diff": diff, "se": se, "joins": block in mc.OPTIONAL_BLOCKS and -diff > se})
    return pd.DataFrame(rows)


def keep_numbers(clusters: pd.Series, earlier: pd.Series) -> pd.Series:
    """Renumber clusters so that one that was there before keeps its number.

    Args:
        clusters: Cluster of each variable (the index) now, missing where it has none.
        earlier: The same from an earlier clustering of some of the variables.

    Returns:
        clusters with new numbers: that of the earlier cluster its members were in (the lowest one, if
        clusters have merged), or the next free number for a cluster of new variables only.
    """
    found = clusters.dropna()
    number = earlier.reindex(found.index).astype(float).groupby(found).min()
    new = number.isna()
    number[new] = earlier.max() + np.arange(1, new.sum() + 1)
    return clusters.map(number.astype(int).to_dict()).astype("Int64")


def add_blocks(spec: dict, data: pd.DataFrame, blocks: Collection[str]) -> tuple[dict, pd.DataFrame]:
    """Add all predictors of some blocks to both predictor lists.

    Tree models get every predictor of the block; prune_tree_list sorts them out. The linear list goes
    through linear_redundancy once more, because the new predictors may repeat each other or old ones.

    Args:
        spec: The predictor lists from selection_funnel (linear_full and tree). It is not changed.
        data: The development runs, or some of them.
        blocks: The blocks to add, at least one.

    Returns:
        A (spec, log) tuple: the lists with the blocks, and the log of linear_redundancy.
    """
    new = block_columns(blocks)
    candidates = spec["linear_full"]["columns"] + new
    indicator = va.indicator_columns(data, candidates)
    categorical = [c for c in candidates if not is_numeric_dtype(data[c])]
    table = va.bivariate_table(data, data["y"], candidates)
    linear, log_again = va.linear_redundancy(data, data["y"], candidates, table, indicator, categorical)
    return {"linear_full": va.spec_entry(data, linear, indicator),
            "tree": va.spec_entry(data, spec["tree"]["columns"] + new)}, log_again


def join_blocks(spec: dict, data: pd.DataFrame, ablation: pd.DataFrame, log_so_far: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Add the blocks that earned it to both predictor lists (add_blocks), and write down why.

    Args:
        spec: The predictor lists from selection_funnel (linear_full and tree). It is not changed.
        data: The development runs.
        ablation: The table of block_ablation.
        log_so_far: The log of selection_funnel, for the numbers of its clusters.

    Returns:
        A (spec, log) tuple: the lists with the blocks, and the log of what was decided, in the layout of
        selection_log.csv: stage "block join" for the predictors of OPTIONAL_BLOCKS and, if a block
        joined, stage "redundancy with blocks" for the linear list.
    """
    facts = ablation.set_index("block")
    joining = [block for block in mc.OPTIONAL_BLOCKS if facts.loc[block, "joins"]]
    reasons = {}
    for block in mc.OPTIONAL_BLOCKS:
        diff, se = facts.loc[block, ["diff", "se"]]
        text = (f"block {block} lowers the RPS by {-diff:.4f} (SE {se:.4f})" if block in joining else
                f"block {block} does not lower the RPS by more than one SE (change {diff:+.4f}, SE {se:.4f})")
        reasons |= dict.fromkeys(mc.BLOCKS[block], text)
    new = block_columns(joining)
    decided = stage_rows("both", "block join", list(reasons), reasons, [c for c in reasons if c not in new])
    if not joining:
        return spec, decided

    spec, again = add_blocks(spec, data, joining)
    earlier = log_so_far[log_so_far["list"] == "linear"].set_index("variable")["cluster"]
    again = again.assign(stage=AGAIN, reason=again["reason"].str.replace("redundancy", AGAIN, n=1),
                         cluster=keep_numbers(again.set_index("variable")["cluster"], earlier).array)
    return spec, pd.concat([decided, again], ignore_index=True)


# ---------------------------------------------------------------- stage 3: the list of the tree models

def negative_rps(model, X: pd.DataFrame, y: np.ndarray) -> float:
    """Score a fitted model for scikit-learn, where higher must be better: minus the RPS."""
    return -mm.rps(y, class_probabilities(model, X))


def prune_tree_list(spec: dict, data: pd.DataFrame, jobs: int, params: dict | None = None) -> tuple[list[str], pd.DataFrame]:
    """Drop predictors that tell XGBoost (F4) no more than random numbers do.

    The importance of a predictor is how much the RPS of held-out runs rises when its values are
    shuffled among them. Three columns of random numbers show what a predictor that says nothing gets
    by chance. Predictors that repeat each other share their importance and can all look weak, so the
    shorter list is only used if it is about as good as the full one.

    Args:
        spec: The predictor lists. Only tree is used.
        data: The development runs.
        jobs: Number of folds (repeat 1) that run at the same time, on threads.
        params: Settings of F4, as for build_model; None for its default ones.

    Returns:
        A (columns, table) tuple. columns is the tree list without the predictors that are no better than
        the best random column, or the full list when leaving them out raises the RPS by more than one
        SE, or would leave none. table has a row per predictor and random column, the most important
        first: variable; importance (mean over the folds) and importance_sd (between them); is_probe
        (whether it is a random column); below_probe (no better than the best one); kept; and reason
        (empty unless below_probe).
    """
    tree, probes = spec["tree"]["columns"], list(mc.PROBE_COLUMNS)
    rng = np.random.default_rng(mc.SEED)
    X = data[tree].assign(**{probe: rng.standard_normal(len(data)) for probe in probes})
    model = om.build_model("F4", params or {}, {"tree": va.spec_entry(X, [*tree, *probes])})
    y, groups = data["y"].to_numpy(), data["group_id"].to_numpy()

    def importances(train: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Importance of each column of X in one fold."""
        fitted = om.fit_model(clone(model), X[train], y[train], groups[train])
        return permutation_importance(fitted, X[valid], y[valid], scoring=negative_rps, n_repeats=mc.PERMUTATION_REPEATS,
                                      n_jobs=1, random_state=mc.SEED).importances_mean

    found = np.array(Parallel(n_jobs=jobs, prefer="threads")(
        delayed(importances)(train, valid) for _, train, valid in training_folds(data)))
    table = pd.DataFrame({"variable": X.columns, "importance": found.mean(axis=0), "importance_sd": found.std(axis=0, ddof=1),
                          "is_probe": X.columns.isin(probes)})
    best_probe = table.loc[table["is_probe"], "importance"].max()
    table["below_probe"] = table["importance"] <= best_probe
    weak = set(table.loc[table["below_probe"], "variable"])
    kept, why = [c for c in tree if c not in weak], ""
    if 0 < len(kept) < len(tree):
        short, full = score_lists("F4", [va.spec_entry(data, columns) for columns in (kept, tree)], data, params or {}, jobs)
        diff, se = paired_difference(short, full)
        if not diff <= se:
            kept, why = tree, f"; stays, because without all of these the RPS changes by {diff:+.4f} (SE {se:.4f})"
    elif not kept:
        kept, why = tree, "; stays, because no predictor is better"
    table["kept"] = table["variable"].isin(kept)
    table["reason"] = [f"importance {i:.2g}, the best random column has {best_probe:.2g}{why}" if below and not probe else ""
                       for i, below, probe in table[["importance", "below_probe", "is_probe"]].itertuples(index=False)]
    return kept, table.sort_values("importance", ascending=False, kind="stable", ignore_index=True)


# ---------------------------------------------------------------- stage 4: the list of the ordered logit

def predictor_of(design_column: str, columns: list[str]) -> str:
    """Find the predictor a column of F1's design matrix was made from.

    Args:
        design_column: Its name, as linear_preprocessor gives it: that of the predictor, or
            <predictor>_sp_0.. for a curve and <predictor>_<category> for a category.
        columns: The predictors.

    Returns:
        The name of the predictor.
    """
    return max((c for c in columns if design_column == c or design_column.startswith(f"{c}_")), key=len)


def linear_facts(entry: dict, data: pd.DataFrame) -> pd.DataFrame:
    """Fit F1 on all development runs and say how sure it is of each predictor.

    Args:
        entry: The predictor list, like one of feature_spec.json.
        data: The development runs.

    Returns:
        One row per predictor (the index), with coef, p (its p-value, with groups counted as
        independent, not runs), strength (size of coef in standard errors) and wrong_sign (whether coef
        contradicts EXPECTED_SIGN). A predictor with several design columns gets the figures of the
        strongest one. When the fit has no standard errors, p is missing and strength is the size of
        coef.
    """
    model = om.fit_model(om.build_model("F1", {}, {"linear": entry}), data, data["y"], None)
    table = model[-1].summary_frame(data["group_id"])
    table = table.assign(variable=[predictor_of(name, entry["columns"]) for name in table.index],
                         strength=table["z"].abs().fillna(table["coef"].abs()))
    facts = table.sort_values("strength", ascending=False).drop_duplicates("variable").set_index("variable")
    facts["wrong_sign"] = facts["coef"] * [mc.EXPECTED_SIGN.get(c, 0) for c in facts.index] < 0
    return facts[["coef", "p", "strength", "wrong_sign"]]


def refine_linear(spec: dict, data: pd.DataFrame, splines: bool = True) -> tuple[dict, pd.DataFrame]:
    """Shorten the linear list for the ordered logit (F1), and bend what is no straight line.

    Backward elimination drops one predictor at a time and fits again: first those whose sign
    contradicts EXPECTED_SIGN, then those with a p-value above MAX_P, the weakest first. A predictor
    stays if without it the RPS on repeat 1 of the folds would be more than MAX_RPS_LOSS above that of
    the list this began with. If more than MAX_LINEAR_PREDICTORS are left when no more can go that way,
    one has to go whatever it costs: one with a wrong sign if there is any, else the weakest of all. The
    RPS after that is what the next drops are held against, and those that had to stay are tried again.

    Then each number with more than two values that is not just "above 0 or not" is tried as a curve,
    the strongest predictor first. It stays one if that lowers the RPS by more than one SE.

    This takes one fit on all runs and one per fold for each step, which is slow, and threads don't help
    (see score_lists).

    Args:
        spec: The predictor lists. It starts from linear_full, which is not changed.
        data: The development runs.
        splines: Whether to look for curves.

    Returns:
        An (entry, steps) tuple. entry is the linear list of feature_spec.json. steps has one row per
        try, in order: stage ("backward elimination" or "spline"), variable, decision ("dropped" or
        "kept"), reason (for backward elimination with the RPS before and after the predictor is taken
        out), n_predictors (in the list that was tried) and rps (of that list, missing when it could not
        be fitted in every fold).
    """
    steps = []

    def score(tried: dict) -> tuple[pd.DataFrame, float]:
        """The rows of score_config for a list, and their mean RPS: infinity when a fit failed."""
        rows = score_lists("F1", [tried], data, {})[0]
        rps = rows["rps"].to_numpy().mean()
        return rows, math.inf if math.isnan(rps) else rps

    def note(stage: str, name: str, decision: str, reason: str, tried: dict, rps: float) -> None:
        """Add a row to steps."""
        steps.append({"stage": stage, "variable": name, "decision": decision, "reason": reason,
                      "n_predictors": len(tried["columns"]), "rps": rps if math.isfinite(rps) else math.nan})

    def shown(rps: float) -> str:
        """An RPS for people to read."""
        return f"{rps:.4f}" if math.isfinite(rps) else "missing"

    entry, needed = spec["linear_full"], set()
    rows, before = score(entry)
    limit, facts = before + mc.MAX_RPS_LOSS, linear_facts(entry, data)
    while len(facts) > 1:
        rest = facts.drop(index=list(needed))
        doubtful = rest[rest["wrong_sign"] | ~(rest["p"] <= mc.MAX_P)]          # a missing p is a doubt too
        forced = doubtful.empty
        if forced and len(facts) <= mc.MAX_LINEAR_PREDICTORS:
            break
        choice = facts if forced else doubtful          # a forced drop spares nobody, not even those in needed
        name = choice.sort_values(["wrong_sign", "strength"], ascending=[False, True]).index[0]
        p = facts.loc[name, "p"]
        why = (f"its sign contradicts the expected one (p {p:.2g})" if facts.loc[name, "wrong_sign"] else
               f"the weakest of {len(facts)}" if forced else f"p {p:.2g}")
        if forced:
            why += f", and at most {mc.MAX_LINEAR_PREDICTORS} may stay"
        tried = {key: [c for c in columns if c != name] for key, columns in entry.items()}
        tried_rows, rps = score(tried)
        cost = f"(RPS {shown(before)} -> {shown(rps)})"
        if rps > limit and not forced:
            needed.add(name)
            note(BACKWARD, name, "kept", f"{why}, but without it the RPS would be above the limit of {limit:.4f} {cost}",
                 tried, rps)
            continue
        note(BACKWARD, name, "dropped", f"{why} {cost}", tried, rps)
        if forced or math.isinf(limit):
            limit = rps + mc.MAX_RPS_LOSS if math.isinf(limit) else max(limit, rps + mc.MAX_RPS_LOSS)
            needed.clear()          # they were held against the old limit
        entry, rows, before, facts = tried, tried_rows, rps, linear_facts(tried, data)

    curved = [c for c in facts.sort_values("strength", ascending=False).index
              if splines and c not in entry["indicator"] + entry["categorical"] and data[c].nunique() > 2]
    for name in curved:
        tried = entry | {"spline": [c for c in entry["columns"] if c in (*entry["spline"], name)]}
        tried_rows, rps = score(tried)
        diff, se = paired_difference(tried_rows, rows)
        helps = -diff > se
        note(SPLINE, name, "kept", f"a curve lowers the RPS by {-diff:.4f} (SE {se:.4f})" if helps else
             f"a curve does not lower the RPS by more than one SE (change {diff:+.4f}, SE {se:.4f})", tried, rps)
        if helps:
            entry, rows = tried, tried_rows
    return entry, pd.DataFrame(steps, columns=["stage", "variable", "decision", "reason", "n_predictors", "rps"])


# ---------------------------------------------------------------- stage 5: stability, and the tables

def stability(spec: dict, data: pd.DataFrame, joined: Collection[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeat the choice of predictors and the fit of F1 on the training runs of each fold of repeat 1.

    The choice is repeated as it was made: selection_funnel without the blocks of OPTIONAL_BLOCKS, then
    add_blocks for those that joined. Whether a block joins is not asked again. Nor are the steps after
    that: the counts are about the lists before tree pruning (prune_tree_list) and backward elimination
    (refine_linear), so a predictor kept in every fold need not be in the finished lists.

    Args:
        spec: The finished predictor lists.
        data: The development runs.
        joined: The blocks of OPTIONAL_BLOCKS that joined the lists in stage 2, also those of which later
            stages left nothing.

    Returns:
        A (coefficients, survival) tuple.
          coefficients: one row per column of F1's design matrix, with variable (its predictor), column
            (its name, which differs for curves and categories), expected_sign (EXPECTED_SIGN; 0 for
            the columns of a curve, whose signs mean nothing), coef_fold_<k> for each fold (missing if
            F1 could not be fitted), coef_mean, coef_sd, positive_folds (folds with a coefficient above
            0) and n_folds (folds with one). The columns are standardized, so the sizes compare.
          survival: one row per candidate predictor, with variable, tree_folds and linear_full_folds (in
            how many folds it is in the tree and the linear list that this gives) and n_folds. The
            candidates are those of stage 1 and the blocks that joined.
    """
    joining = [block for block in mc.OPTIONAL_BLOCKS if block in joined]
    stage_1 = [c for c in mc.ALLOWLIST if c not in block_columns(mc.OPTIONAL_BLOCKS)]
    candidates = [c for c in mc.ALLOWLIST if c in stage_1 + block_columns(joining)]
    entry = spec["linear"]
    coefs, survivors = {}, []
    for fold, train, _ in training_folds(data):
        runs = data[train]
        try:
            model = om.fit_model(om.build_model("F1", {}, spec), runs, runs["y"], None)[-1]
            failure = None if model.converged_ else "it did not converge"
        except ValueError as error:
            failure = str(error)
        if failure is None:
            coefs[fold] = pd.Series(model.coef_, index=model.feature_names_in_)
        else:
            log.warning("fold %d: no coefficients of F1: %s", fold, failure)
            coefs[fold] = pd.Series(dtype=float)
        chosen, _ = va.selection_funnel(runs, runs["y"], stage_1, set(stage_1), mc.EXPECTED_SIGN)
        survivors.append(add_blocks(chosen, runs, joining)[0] if joining else chosen)

    each = pd.DataFrame(coefs)
    variable = [predictor_of(name, entry["columns"]) for name in each.index]
    coefficients = pd.concat([
        pd.DataFrame({"variable": variable, "column": each.index,
                      "expected_sign": [0 if c in entry["spline"] else mc.EXPECTED_SIGN.get(c, 0) for c in variable]},
                     index=each.index),
        each.add_prefix("coef_fold_"),
        pd.DataFrame({"coef_mean": each.mean(axis=1), "coef_sd": each.std(axis=1), "positive_folds": (each > 0).sum(axis=1),
                      "n_folds": each.notna().sum(axis=1)})], axis=1)
    order = {c: i for i, c in enumerate(entry["columns"])}
    coefficients = coefficients.sort_values("variable", key=lambda names: names.map(order), kind="stable", ignore_index=True)
    survival = pd.DataFrame({"variable": candidates} | {
        f"{name}_folds": [sum(c in chosen[name]["columns"] for chosen in survivors) for c in candidates]
        for name in ("tree", "linear_full")} | {"n_folds": len(survivors)})
    return coefficients, survival


def transforms_table(spec: dict, data: pd.DataFrame) -> pd.DataFrame:
    """Tell what linear_preprocessor does to each predictor, with the caps found on all development runs.

    Args:
        spec: The predictor lists. The tree list counts too: F6 gets it through the same steps. Tree models
            use the values as they are.
        data: The development runs.

    Returns:
        One row per list and predictor: list, variable, lower_cap and upper_cap (where extreme values are
        moved to; missing when nothing is capped) and steps (in words, in the order they are done).
    """
    rows = []
    for name, entry in spec.items():
        found = {c: {"steps": "one 0/1 column per category but the first"} for c in entry["categorical"]}
        for keys, steps, columns in om.linear_preprocessor(entry).fit(data).transformers_:
            if not hasattr(steps, "steps"):         # the categories, and the columns that are not used
                continue
            words = [STEP_TEXT[key] for key in keys.split("_") if key in STEP_TEXT] + ["scaled to mean 0 and SD 1"]
            caps = {}
            if isinstance(steps[0], om.Clipper):
                words = ["extreme values capped", "gaps filled with the median", *words]
                caps = {c: {"lower_cap": low, "upper_cap": high}
                        for c, low, high in zip(columns, steps[0].lower_, steps[0].upper_)}
            found |= {c: caps.get(c, {}) | {"steps": ", ".join(words)} for c in columns}
        rows += [{"list": name, "variable": c} | found[c] for c in entry["columns"]]
    return pd.DataFrame(rows, columns=["list", "variable", "lower_cap", "upper_cap", "steps"])


def describe_variables(spec: dict, data: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    """Put everything known about each allowed predictor in one table.

    Args:
        spec: The finished predictor lists.
        data: The development runs.
        selection: The whole selection log.

    Returns:
        One row per predictor of ALLOWLIST: variable, block, the columns of univariate_table and
        bivariate_table, cluster_tree and cluster_linear (missing if it never got that far), vif, and for
        each list decision_<list> ("kept" or "dropped") and reason_<list> (why it was dropped).
    """
    y = data["y"].to_numpy()
    block = {c: name for name, columns in mc.BLOCKS.items() for c in columns}
    table = pd.DataFrame({"variable": mc.ALLOWLIST, "block": [block[c] for c in mc.ALLOWLIST]})
    for facts in (va.univariate_table(data, y, mc.ALLOWLIST), va.bivariate_table(data, y, mc.ALLOWLIST)):
        table = table.merge(facts, on="variable", validate="one_to_one")
    by_list = {name: rows.groupby("variable") for name, rows in selection.groupby("list")}
    for column, name, figure in (("cluster_tree", "tree", "cluster"), ("cluster_linear", "linear", "cluster"),
                                 ("vif", "linear", "vif")):
        table[column] = table["variable"].map(by_list[name][figure].last())             # the last one that is not missing
    dropped = selection[selection["decision"] == "dropped"].set_index("variable")
    for name, entry in spec.items():
        own = dropped[dropped["list"].isin(["both", name.removesuffix("_full")])]
        # The log has one name for both linear lists, but backward elimination shortens only that of F1.
        if name == "linear_full":
            own = own[own["stage"] != BACKWARD]
        table[f"decision_{name}"] = np.where(table["variable"].isin(entry["columns"]), "kept", "dropped")
        table[f"reason_{name}"] = table["variable"].map(own["reason"])
    return table


def records(table: pd.DataFrame) -> list[dict]:
    """Turn a table into rows for a JSON file: plain Python values, and None for what is missing."""
    return table.astype(object).where(table.notna(), None).to_dict("records")


# ---------------------------------------------------------------- stages 1 to 5 together

def build_feature_spec(data: pd.DataFrame, jobs: int, quick: bool) -> tuple[dict, dict]:
    """Choose the predictors of every model (stages 1 to 5 at the top of this file).

    Args:
        data: The development runs. For a quick run those that quick_standins marks must be gone
            already; that leaves folds 1 to 4 of repeat 1.
        jobs: Number of threads.
        quick: Whether this is a smoke test: fewer trees (QUICK_PARAMS), and no curves for F1, so
            selection_log has no rows for stage "spline".

    Returns:
        A (spec, tables) tuple. spec is the content of feature_spec.json: the lists linear (F1),
        linear_full (F2) and tree (F3 to F6). tables holds, by name,
          for development.json, as DataFrames (see records): block_ablation, permutation_importance
            (prune_tree_list), transforms (transforms_table), coefficient_stability and
            selection_stability (stability);
          for the files of write_selection: variable_analysis (describe_variables), correlation (Spearman,
            of the numeric predictors) and selection_log (every decision of stages 1 to 4) as DataFrames,
            and binning and binning_base, dicts with the rows of each predictor's bins, pooled to a few
            steps (monotone_bins) and as they were before (base_bins).
    """
    y, params = data["y"].to_numpy(), mc.QUICK_PARAMS["F4"] if quick else {}
    candidates = [c for c in mc.ALLOWLIST if c not in block_columns(mc.OPTIONAL_BLOCKS)]
    log.info("stage 1: %d candidate predictors on %d development runs", len(candidates), len(data))
    spec, funnel_log = va.selection_funnel(data, y, candidates, set(candidates), mc.EXPECTED_SIGN)

    log.info("stage 2: blocks of predictors (%d left for tree models, %d for linear ones)", len(spec["tree"]["columns"]),
             len(spec["linear_full"]["columns"]))
    ablation = block_ablation(spec, data, mc.BLOCKS, jobs, params)
    spec, block_log = join_blocks(spec, data, ablation, funnel_log)
    joined = ablation.loc[ablation["joins"], "block"].tolist()

    log.info("stage 3: the list of the tree models (joined: %s)", ", ".join(joined) or "no block")
    tree, importance = prune_tree_list(spec, data, jobs, params)
    own = importance[~importance["is_probe"]].set_index("variable")
    logs = [funnel_log, block_log, stage_rows("tree", "pruning", spec["tree"]["columns"],
                                              own.loc[own["below_probe"], "reason"].to_dict(), own.index[~own["kept"]])]

    log.info("stage 4: the list of F1 (%d of %d left for tree models)", len(tree), len(spec["tree"]["columns"]))
    linear, steps = refine_linear(spec, data, splines=not quick)
    stages = {BACKWARD: spec["linear_full"]["columns"]}
    if not quick:           # a quick run tries no curve
        stages[SPLINE] = linear["columns"]
    for stage, columns in stages.items():
        last = steps[steps["stage"] == stage].drop_duplicates("variable", keep="last").set_index("variable")
        logs.append(stage_rows("linear", stage, columns, last["reason"].to_dict(), last.index[last["decision"] == "dropped"]))
    spec = {"linear": linear, "linear_full": spec["linear_full"], "tree": va.spec_entry(data, tree)}
    selection = pd.concat(logs, ignore_index=True)

    log.info("stage 5: stability (%d predictors for F1, %d of them as curves)", len(linear["columns"]), len(linear["spline"]))
    coefficients, survival = stability(spec, data, joined)
    numeric = [c for c in mc.ALLOWLIST if is_numeric_dtype(data[c])]
    return spec, {
        "block_ablation": ablation, "permutation_importance": importance, "transforms": transforms_table(spec, data),
        "coefficient_stability": coefficients, "selection_stability": survival,
        "variable_analysis": describe_variables(spec, data, selection), "correlation": data[numeric].corr(method="spearman"),
        "selection_log": selection, "binning": {c: records(va.monotone_bins(data[c], y)) for c in mc.ALLOWLIST},
        "binning_base": {c: records(va.bin_table(va.base_bins(data[c]), y)) for c in mc.ALLOWLIST}}


def write_selection(spec: dict, tables: dict, folder: Path) -> None:
    """Write what stages 1 to 5 decided: feature_spec.json and the variable-analysis files.

    Args:
        spec: The predictor lists.
        tables: The tables of build_feature_spec.
        folder: Where the files go (model_config.model_dir). It is made if it is not there.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for name in SELECTION_TABLES:
        path = folder / f"{name}.csv"
        tables[name].to_csv(tmp_path(path), index=name == "correlation")
        finish(tmp_path(path), path)
    for name in SELECTION_DICTS:
        write_json(folder / f"{name}.json", tables[name])
    write_json(folder / "feature_spec.json", spec)


# ---------------------------------------------------------------- stage 6: tuning

def search_settings(family: str, quick: bool) -> list[dict]:
    """Draw the settings to try for a family, always the same ones.

    Args:
        family: A family of SEARCH_SPACES.
        quick: Whether to draw only QUICK_SEARCH_SHARE of them, and to add the settings that keep the
            models small (QUICK_PARAMS).

    Returns:
        SEARCH_BUDGETS settings, as for build_model, in plain Python values. There are fewer when a
        draw gives the same setting twice.
    """
    kinds = {"whole": lambda low, high: scipy.stats.randint(low, high + 1),
             "even": lambda low, high: scipy.stats.uniform(low, high - low), "log": scipy.stats.loguniform}
    space = {name: kinds[values[0]](*values[1:]) if isinstance(values, tuple) else values
             for name, values in mc.SEARCH_SPACES[family].items()}
    budget, extra = mc.SEARCH_BUDGETS[family], {}
    if quick:
        budget, extra = round(mc.QUICK_SEARCH_SHARE * budget), mc.QUICK_PARAMS.get(family, {})
    # From lists alone ParameterSampler never draws a setting twice, so the budget of F2 is its whole grid.
    texts = [as_json(extra | drawn) for drawn in ParameterSampler(space, budget, random_state=mc.SEED)]
    return [json.loads(text) for text in dict.fromkeys(texts)]


def tune(spec: dict, data: pd.DataFrame, jobs: int, quick: bool) -> pd.DataFrame:
    """Score every setting to try, of all families that have some, on repeat 1 of the folds.

    Args:
        spec: The predictor lists.
        data: The development runs.
        jobs: Number of settings that are tried at the same time, on threads.
        quick: Whether to try few settings of small models (search_settings).

    Returns:
        The rows of score_config for all settings.
    """
    def score(family: str, params: dict) -> pd.DataFrame:
        """The rows of one setting, with a line in the log to show how far the search is."""
        rows = score_config(family, params, spec, data, [1], 1)
        log.info("  %s: RPS %.4f (%.0f s)", setting_name(family, params), rows["rps"].to_numpy().mean(),
                 rows["fit_seconds"].sum())
        return rows

    tries = [(family, params) for family in mc.SEARCH_BUDGETS for params in search_settings(family, quick)]
    return pd.concat(Parallel(n_jobs=jobs, prefer="threads")(delayed(score)(*one) for one in tries), ignore_index=True)


def best_settings(rows: pd.DataFrame, count: int = mc.TOP_SETTINGS) -> list[dict]:
    """Find the settings of a family that go on to the final folds.

    Args:
        rows: The rows of score_config for all settings of the family.
        count: Number of settings to find.

    Returns:
        The settings with the lowest mean RPS, the best first. One that failed in any fold is left out,
        so there may be fewer than count, or none. They are read from the JSON text, not from a table,
        where a column that also holds None would turn 12 into 12.0.
    """
    rps = rows.groupby("params", sort=False)["rps"].mean(skipna=False).dropna()
    return [json.loads(text) for text in rps.nsmallest(count).index]


def tree_count(best_iterations: pd.Series) -> int | list[int] | None:
    """Decide how many trees a boosted model grows when it is fitted on all development runs.

    Args:
        best_iterations: best_iteration of its scored folds: the best tree, from 0; a list with one per
            threshold for F5; missing for families that don't stop early.

    Returns:
        The median number of trees (so one more than the best tree), one per threshold for F5; None for
        the other families.
    """
    if best_iterations.isna().all():
        return None
    return np.rint(np.median(np.array(best_iterations.tolist()) + 1, axis=0)).astype(int).tolist()


# ---------------------------------------------------------------- stage 7: the leaderboard

def score_finalists(finalists: dict[str, list[dict]], spec: dict, data: pd.DataFrame, repeats: Collection[int],
                    jobs: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Score the settings that got through the tuning on folds not used for tuning.

    The folds are new, the runs are not: all development runs have helped to choose the predictors. The last
    choice among these settings and the choice of the candidates are made on the same folds. So the scores are
    slightly optimistic, and only the results on the test runs are quoted as the performance of a model.

    Args:
        finalists: The settings of each family or baseline.
        spec: The predictor lists.
        data: The development runs.
        repeats: The repeats of the folds to use.
        jobs: Number of settings and repeats that are scored at the same time, on threads.

    Returns:
        A (rows, proba) tuple: the rows of score_config (stage "final"), and by setting_id the
        out-of-fold probabilities of the first repeat, an (n, 4) array in the order of data.
    """
    tries = [(family, params, repeat) for family, settings in finalists.items() for params in settings
             for repeat in repeats]
    results = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(score_and_predict)(family, params, spec, data, [repeat], 1, "final") for family, params, repeat in tries)
    proba = {setting_name(family, params): held_out
             for (family, params, repeat), (_, [held_out]) in zip(tries, results) if repeat == repeats[0]}
    return pd.concat([rows for rows, _ in results], ignore_index=True), proba


def stop_on_failed_fits(rows: pd.DataFrame) -> None:
    """Stop when a family was never fitted, or a baseline not in every fold.

    A family is left out (compare_families) only when none of its settings was fitted in every fold. When
    every fit of a family fails, that points to a mistake, such as a setting that XGBoost refuses (see
    cv_predict). F1 is an exception: a fit that only did not converge (not_converged is 1) has no score, but
    it shows that the data don't suit F1, not a mistake. So it never stops the training. F1 is then left
    out, and F2 takes its place (choose_candidates). Every candidate is compared with the baselines, so
    nothing can be judged without them, and one that does not converge does stop it.

    Args:
        rows: The rows of score_config for all settings and stages so far.

    Raises:
        SystemExit: The message names each such family and why its first fit failed, and for a baseline
            also the folds.
    """
    problems = []
    for family, own in rows.groupby("family", sort=False):
        failed = own[own["rps"].isna()]
        if family not in BASELINES:         # leave out fits that only did not converge; just F1 has any without a score
            failed = failed[failed["not_converged"].fillna(0) != 1]
        if family in BASELINES and len(failed):
            folds = "; ".join(f"repeat {repeat}, fold {fold}" for repeat, fold in zip(failed["repeat"], failed["fold"]))
            what = f"baseline {family} has no score for {folds}"
        elif len(failed) == len(own):
            what = f"{family} could not be fitted a single time"
        else:
            continue
        problems.append(f"{what} (the first fit that failed: {failed['failure'].iloc[0]})")
    if problems:
        sys.exit(f"Training stopped, nothing written: {', and '.join(problems)}.")


def compare_families(rows: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose the setting of each family and compare the families with each other.

    Args:
        rows: The rows of cv_results.csv with stage "final".
        spec: The predictor lists.

    Returns:
        A (leaderboard, pair_diff) tuple.
          leaderboard: one row per family and baseline, the best first: family; setting_id (the simplest
            of its settings within one SE of its best); valid (whether some setting was fitted and
            scored in every fold); n_predictors; rps, log_loss, ar, accuracy, rmse_score, train_ar and
            fit_seconds of that setting (means over the folds); rps_sd and ar_sd (spread between the
            folds, for information only); not_converged (number of folds in which its fit did not
            converge, a whole number and for information only; for a family that is not valid, of all its
            fits in rows, and missing if there is none that says so); note (why a family is not valid, else
            empty).
          pair_diff: a, b, diff (RPS of a minus that of b) and se, for every ordered pair of valid ones.
    """
    board, chosen = [], {}
    for family in (*mc.FAMILY_SIMPLICITY, *BASELINES):
        own = rows[rows["family"] == family]
        facts = {"family": family, "setting_id": None, "valid": False,
                 "n_predictors": len(needed_columns(om.build_model(family, {}, spec)))}
        if own.groupby("setting_id")["rps"].mean(skipna=False).notna().any():
            settings = pd.DataFrame([{"setting_id": name} | json.loads(params)
                                     for name, params in own.groupby("setting_id", sort=False)["params"].first().items()])
            picked = one_se_pick(settings, own, mc.COMPLEXITY.get(family, {}))
            chosen[family] = own = own[own["setting_id"] == picked]
            facts |= {"setting_id": picked, "valid": True, **own[[*FOLD_METRICS, "train_ar", "fit_seconds"]].mean(),
                      "rps_sd": own["rps"].std(), "ar_sd": own["ar"].std(), "note": ""}
        else:
            stage = "tuning" if own.empty else "final repeats"
            facts["note"] = f"every setting failed in at least one fold of the {stage}"
            log.warning("%s is left out: %s", family, facts["note"])
        board.append(facts | {"not_converged": own["not_converged"].sum(min_count=1)})
    columns = ["family", "setting_id", "valid", "n_predictors", "rps", "rps_sd", "log_loss", "ar", "ar_sd", "accuracy",
               "rmse_score", "train_ar", "fit_seconds", "not_converged", "note"]
    gaps = [(a, b, *paired_difference(chosen[a], chosen[b])) for a, b in itertools.permutations(chosen, 2)]
    leaderboard = pd.DataFrame(board, columns=columns).astype({"not_converged": "Int64"})      # whole, also with gaps
    return (leaderboard.sort_values("rps", kind="stable", ignore_index=True),
            pd.DataFrame(gaps, columns=["a", "b", "diff", "se"]))


# ---------------------------------------------------------------- stages 8 and 9: the assumption of F1, and calibration

def odds_check(spec: dict, data: pd.DataFrame) -> pd.DataFrame:
    """Check the proportional-odds assumption of F1 on the development runs.

    Args:
        spec: The predictor lists.
        data: The development runs.

    Returns:
        The table of ordinal_models.proportional_odds_check: one row per column of F1's design matrix, with
        variable (its predictor) and column (its name, which differs for curves and categories) in front,
        and predictor_violates at the end. The columns of one curve or category belong together, so this
        judges the predictor as a whole: True if any of its columns violates the assumption, None if none
        does but one could not be estimated, else False. The log names the predictors with a column that
        could not be estimated.
    """
    design = om.build_model("F1", {}, spec)[:-1].fit_transform(data)        # needs no fit of the logit itself
    table = om.proportional_odds_check(design, data["y"], data["group_id"]).rename_axis("column").reset_index()
    table.insert(0, "variable", [predictor_of(name, spec["linear"]["columns"]) for name in table["column"]])
    found = {name: set(own) for name, own in table.groupby("variable")["violates"]}
    table["predictor_violates"] = pd.Series([True if True in found[name] else None if None in found[name] else False
                                             for name in table["variable"]], dtype=object)
    if not table["estimable"].all():
        log.warning("the proportional-odds assumption of F1 could not be checked for %s: some threshold has no best fit",
                    ", ".join(table.loc[~table["estimable"], "variable"].unique()))
    return table


def with_temperature(proba: np.ndarray, temperature: float | None) -> np.ndarray:
    """Correct probabilities with a candidate's temperature.

    Args:
        proba: Class probabilities as the model gives them.
        temperature: The temperature, or None if the model needs none.

    Returns:
        The probabilities to use: those of apply_temperature, or proba itself without a temperature.
    """
    return proba if temperature is None else om.apply_temperature(proba, temperature)


def calibrate(proba: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[float | None, dict]:
    """Decide whether a model's probabilities need a temperature.

    They get one if they are off by more than MAX_ECE at some threshold, and if a temperature lowers the
    log loss of runs it was not fitted on.

    Args:
        proba: Out-of-fold class probabilities of the development runs.
        y: Their classes.
        folds: The fold of each run that proba comes from.

    Returns:
        A (temperature, facts) tuple. temperature is None if none is needed. facts has temperature (the
        one that fits all runs best, used or not), used, and before and after: log_loss, rps and ece_0
        to ece_2 of proba, and of proba when each fold is scaled with a temperature fitted on the others.
    """
    scaled = np.empty_like(proba)
    for fold in np.unique(folds):
        held_out = folds == fold
        scaled[held_out] = om.TemperatureScaler().fit(proba[~held_out], y[~held_out]).transform(proba[held_out])
    errors = [f"ece_{k}" for k in range(len(mc.CLASS_NAMES) - 1)]
    before, after = ({name: metrics[name] for name in ("log_loss", "rps", *errors)}
                     for metrics in (mm.all_metrics(y, proba), mm.all_metrics(y, scaled)))
    temperature = om.TemperatureScaler().fit(proba, y).temperature_
    used = max(before[name] for name in errors) > mc.MAX_ECE and after["log_loss"] < before["log_loss"]
    return temperature if used else None, {"temperature": temperature, "used": used, "before": before, "after": after}


# ---------------------------------------------------------------- stages 10 and 11: beyond the choice of models

def learning_curves(candidates: list[dict], spec: dict, data: pd.DataFrame, final: pd.DataFrame, repeat: int,
                    shares: Collection[float], jobs: int) -> pd.DataFrame:
    """See how the candidates do when they are fitted on fewer groups, to tell whether more runs would help.

    Args:
        candidates: The candidates: slot, family and params.
        spec: The predictor lists.
        data: The development runs.
        final: The rows of cv_results.csv with stage "final". They already hold the scores for all groups.
        repeat: The repeat of the folds to score on. The held-out runs are the same for every share.
        shares: Shares of the groups to fit on, 1 for all. The groups of a smaller share are among those of
            a larger one.
        jobs: Number of fits at the same time, on threads.

    Returns:
        One row per candidate and share: slot, family, share, n_groups (groups drawn; those of the held-out
        fold are not fitted on), n_train (runs fitted on), and rps, log_loss, ar, accuracy, rmse_score and
        train_ar, all means over the folds, before any temperature. A figure is missing if a fit failed.
    """
    groups = np.random.default_rng(mc.SEED).permutation(np.sort(data["group_id"].unique()))

    def point(candidate: dict, share: float) -> dict:
        """One row of the table."""
        family, params = candidate["family"], candidate["params"]
        drawn = groups[:round(share * len(groups))]
        if share == 1:          # fitted in stage 7 already
            rows = final[(final["setting_id"] == setting_name(family, params)) & (final["repeat"] == repeat)]
        else:
            _, scores = cv_predict(om.build_model(family, params, spec), data, data["y"], data["group_id"],
                                   data[f"cv_fold_r{repeat}"], fit_on=data["group_id"].isin(drawn),
                                   label=f"family {family} on {share:.0%} of the groups, repeat {repeat}")
            rows = pd.DataFrame(scores)
        names = [*FOLD_METRICS, "train_ar"]
        return {"slot": candidate["slot"], "family": family, "share": share, "n_groups": len(drawn),
                "n_train": round(rows["n_train"].mean()),
                **dict(zip(names, rows[names].to_numpy(dtype=float).mean(axis=0)))}

    return pd.DataFrame(Parallel(n_jobs=jobs, prefer="threads")(
        delayed(point)(candidate, share) for candidate in candidates for share in shares))


def fold_numbers(groups: pd.Series, seed: int) -> np.ndarray:
    """Divide runs into N_FOLDS folds at random, keeping every group (or trail) whole.

    Args:
        groups: The group of each run.
        seed: Seed of the draw.

    Returns:
        The fold of each run, from 0.
    """
    fold = np.empty(len(groups), dtype=int)
    splitter = GroupKFold(mc.N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, held_out) in enumerate(splitter.split(groups, groups=groups)):
        fold[held_out] = k
    return fold


def in_resort_cv(entries: dict[str, dict], grouped: dict[str, np.ndarray], spec: dict, data: pd.DataFrame,
                 jobs: int) -> dict[str, dict]:
    """Estimate how much better the models do on new trails of resorts they know than at new resorts.

    Here the folds hold out whole trails, so other trails of the same resort are fitted on. The figures are
    for information only: nothing is chosen by them. Boosting still stops on whole groups.

    Args:
        entries: The models by name: family, params and temperature.
        grouped: The out-of-fold probabilities of each model with whole groups held out, before any
            temperature.
        spec: The predictor lists.
        data: The development runs.
        jobs: Number of models at the same time, on threads.

    Returns:
        For each model and metric of IN_RESORT_METRICS: grouped, in_resort (with whole trails held out) and
        gap (in_resort less grouped). Both are measured over all held-out runs together, after the model's
        temperature.
    """
    y, folds = data["y"].to_numpy(), fold_numbers(data["trail_id"], mc.CV_SEEDS[1])

    def compare(name: str, entry: dict) -> dict:
        """The figures of one model."""
        proba, _ = cv_predict(om.build_model(entry["family"], entry["params"], spec), data, y, data["group_id"], folds,
                              label=f"{name} (family {entry['family']}) with trails held out")
        before, after = (mm.all_metrics(y, with_temperature(p, entry["temperature"])) for p in (grouped[name], proba))
        return {metric: {"grouped": before[metric], "in_resort": after[metric], "gap": after[metric] - before[metric]}
                for metric in mc.IN_RESORT_METRICS}

    found = Parallel(n_jobs=jobs, prefer="threads")(delayed(compare)(name, entry) for name, entry in entries.items())
    return dict(zip(entries, found))


def covariate_shift(spec: dict, data: pd.DataFrame, score_only: pd.DataFrame, params: dict) -> float:
    """See whether the runs without a rating can be told from the rated ones by their predictors.

    If they can, they are unlike anything the models were fitted on, and their predictions are extrapolation.

    Args:
        spec: The predictor lists. Only tree is used.
        data: The development runs.
        score_only: The runs without a rating on the scale.
        params: Settings of XGBoost (F4), as for build_model.

    Returns:
        The AUC of XGBoost models that tell the two apart, each asked about groups it was not fitted on: 0.5
        when they look the same, 1 when they are never mistaken. Above MAX_SHIFT_AUC the warning applies.
        NaN, with a warning in the log, when a fold has no run without a rating to fit on: there are none, or
        all of them are in the groups that this fold holds out.
    """
    runs = pd.concat([part[[*spec["tree"]["columns"], "group_id"]] for part in (data, score_only)], ignore_index=True)
    unrated, folds = np.repeat([0, 1], [len(data), len(score_only)]), fold_numbers(runs["group_id"], mc.SEED)
    if not all(unrated[folds != fold].any() for fold in np.unique(folds)):
        log.warning("%s, so nothing can tell whether they look different from the rated ones",
                    f"all {len(score_only)} runs without a rating are in one fold" if len(score_only)
                    else "there are no runs without a rating")
        return math.nan
    proba, _ = cv_predict(om.build_model("F4", params, spec), runs, unrated, runs["group_id"], folds,
                          label="the model that tells unrated runs from rated ones")
    return (mm.gini(unrated, proba[:, 1]) + 1) / 2


def check_gates(candidates: list[dict], leaderboard: pd.DataFrame, pair_diff: pd.DataFrame) -> dict[str, list[dict]]:
    """Judge whether the candidates are good enough, and not too good to be true. Nothing is stopped by it.

    Args:
        candidates: The candidates: slot and family.
        leaderboard: One row per family and baseline (compare_families). Used here: family, accuracy, ar,
            ar_sd and train_ar. B1 must be there with a valid score (stop_on_failed_fits sees to that).
        pair_diff: The differences between them (compare_families): a, b, diff (RPS of a minus that of b)
            and se, for every ordered pair.

    Returns:
        A dict with two lists of dicts, one dict per row:
        checks: two rows per candidate, with slot, family, gate (what is asked), passed, value and limit, and
          message (what to say of a candidate that failed, else empty). For "better than the slope rule"
          value is the RPS less that of B1, which must be below limit, minus GATE_SE standard errors. For "no
          sign of leakage" it is the accuracy at resorts held out, which must not be above limit.
        info: one row per candidate, for information: slot, family, train_ar_gap (accuracy ratio on the runs
          fitted on, less that on held-out ones: large when a model overfits), and ar_sd and b1_ar_sd
          (spread of the accuracy ratio between folds, of the candidate and of B1).
    """
    facts, gaps = leaderboard.set_index("family"), pair_diff.set_index(["a", "b"])
    checks, info = [], []
    for candidate in candidates:
        who = {"slot": candidate["slot"], "family": candidate["family"]}
        own, (diff, se) = facts.loc[who["family"]], gaps.loc[(who["family"], "B1"), ["diff", "se"]]
        needed, accuracy = -mc.GATE_SE * se, own["accuracy"]
        for gate, passed, value, limit, message in (
                ("better than the slope rule", diff < needed, diff, needed, "no better than the slope rule"),
                ("no sign of leakage", accuracy <= mc.MAX_CV_ACCURACY, accuracy, mc.MAX_CV_ACCURACY,
                 "possible leakage, review before trusting")):
            checks.append(who | {"gate": gate, "passed": bool(passed), "value": value, "limit": limit,
                                 "message": "" if passed else message})
        info.append(who | {"train_ar_gap": own["train_ar"] - own["ar"], "ar_sd": own["ar_sd"],
                           "b1_ar_sd": facts.loc["B1", "ar_sd"]})
    return {"checks": checks, "info": info}


# ---------------------------------------------------------------- stage 12 and all stages together

def prediction_table(entries: dict[str, dict], raw: dict[str, np.ndarray], data: pd.DataFrame) -> pd.DataFrame:
    """Put the out-of-fold predictions in the layout of oof_predictions.csv.

    Args:
        entries: The models by name, with their temperature.
        raw: The probabilities of each model before the temperature, in the order of data.
        data: The development runs.

    Returns:
        One row per model and run: osm_key, group_id, y, model, p0..p3 (the probabilities to use) and
        raw_p0..raw_p3 (before the temperature).
    """
    tables = []
    for name, entry in entries.items():
        own = data[["osm_key", "group_id", "y"]].assign(model=name)
        for prefix, proba in (("p", with_temperature(raw[name], entry["temperature"])), ("raw_p", raw[name])):
            own[[f"{prefix}{k}" for k in range(proba.shape[1])]] = proba
        tables.append(own)
    return pd.concat(tables, ignore_index=True)


def develop(data: pd.DataFrame, score_only: pd.DataFrame, jobs: int, quick: bool) -> dict:
    """Do all twelve stages, without reading or writing any file.

    Args:
        data: The development runs. For a quick run those that quick_standins marks must be gone already.
        score_only: The runs without a rating on the scale.
        jobs: Number of threads.
        quick: Whether this is a smoke test: a quarter of the settings, small models, one repeat of the
            folds, and fewer points on the learning curves.

    Returns:
        spec and tables (of build_feature_spec); cv_results and oof (the tables of cv_results.csv and
        oof_predictions.csv); candidates (as in candidates.json); models (by MODEL_NAMES, what each .joblib
        file holds: model, temperature, family and columns); development (the results that go into
        development.json, ready for JSON).

    Raises:
        SystemExit: A family could never be fitted or a baseline lacks a score (stop_on_failed_fits), or
            there are no three candidates to choose (choose_candidates).
    """
    spec, tables = build_feature_spec(data, jobs, quick)
    y, repeats = data["y"].to_numpy(), mc.QUICK_REPEATS if quick else mc.FINAL_REPEATS

    log.info("stage 6: tuning")
    tuned = tune(spec, data, jobs, quick)
    stop_on_failed_fits(tuned)
    finalists = {family: best_settings(rows) for family, rows in tuned.groupby("family")}
    finalists |= {name: [{}] for name in ("F1", *BASELINES)}

    log.info("stage 7: the best settings of each family")
    final, held_out = score_finalists(finalists, spec, data, repeats, jobs)
    leaderboard, pair_diff = compare_families(final, spec)
    cv_results = pd.concat([tuned, final], ignore_index=True)
    stop_on_failed_fits(cv_results)
    facts = leaderboard.set_index("family")

    log.info("stage 8: the assumption behind F1")
    odds = odds_check(spec, data) if facts.loc["F1", "valid"] else pd.DataFrame({"violates": []}, dtype=bool)

    log.info("stage 9: the three candidates")
    entries, calibration = {}, {}
    passed = odds["violates"].eq(False).all()           # None (not estimable) is no pass
    unknown = not passed and not odds["violates"].eq(True).any()
    for chosen in choose_candidates(leaderboard, pair_diff, po_violated=not passed, po_unknown=unknown):
        name, setting = f"candidate_{chosen['slot']}", facts.loc[chosen["family"], "setting_id"]
        own = final[final["setting_id"] == setting]
        temperature, calibration[name] = calibrate(held_out[setting], y, data[f"cv_fold_r{repeats[0]}"].to_numpy())
        entries[name] = chosen | {"params": json.loads(own["params"].iloc[0]), "temperature": temperature,
                                  "n_trees": tree_count(own["best_iteration"])}
    candidates = list(entries.values())
    recommended = pick_recommended(candidates, leaderboard, pair_diff)
    entries |= {name: {"family": name, "params": {}, "n_trees": None, "temperature": None} for name in BASELINES}
    raw = {name: held_out[setting_name(entry["family"], entry["params"])] for name, entry in entries.items()}

    log.info("stage 10: learning curves of %s", ", ".join(c["family"] for c in candidates))
    shares = mc.QUICK_LEARNING_SHARES if quick else mc.LEARNING_SHARES
    curves = learning_curves(candidates, spec, data, final, repeats[0], shares, jobs)

    log.info("stage 11: new trails of known resorts, and runs without a rating")
    in_resort = in_resort_cv(entries, raw, spec, data, jobs)
    shift = covariate_shift(spec, data, score_only, mc.QUICK_PARAMS["F4"] if quick else {})

    log.info("stage 12: the final fits")
    unfitted = [om.build_model(entry["family"], entry["params"], spec, n_trees=entry["n_trees"]) for entry in entries.values()]
    fitted = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(om.fit_model)(model, data, y, data["group_id"]) for model in unfitted)
    models = {name: {"model": model, "temperature": entry["temperature"], "family": entry["family"],
                     "columns": needed_columns(model)} for (name, entry), model in zip(entries.items(), fitted)}
    train_metrics = {name: mm.all_metrics(y, with_temperature(class_probabilities(saved["model"], data), saved["temperature"]))
                     for name, saved in models.items()}
    development = {
        "leaderboard": records(leaderboard), "pair_diff": records(pair_diff),
        "gates": plain(check_gates(candidates, leaderboard, pair_diff)), "proportional_odds": records(odds),
        **{name: records(tables[name]) for name in DEVELOPMENT_TABLES},
        "learning_curves": records(curves), "calibration": plain(calibration), "in_resort_cv": plain(in_resort),
        "covariate_shift_auc": plain(shift), "train_metrics": plain(train_metrics),
        "converged": {name: has_converged(saved["model"]) for name, saved in models.items()}, "recommended": recommended}
    return {"spec": spec, "tables": tables, "cv_results": cv_results[CV_COLUMNS],
            "oof": prediction_table(entries, raw, data), "candidates": plain(candidates), "models": models,
            "development": development}


# ---------------------------------------------------------------- files

def rules() -> dict:
    """The settings, this script, and every module whose code changes the results (any edit trains again)."""
    modules = [module.__file__ for module in (mc, mm, om, va, clean_dataset)]
    return {"config_hash": mc.config_hash(), "script_md5": build_dataset.code_md5(__file__)[Path(__file__).name],
            "code_md5": build_dataset.code_md5(*modules)}


def rules_hash() -> str:
    """The md5 of rules()."""
    return hashlib.md5(json.dumps(rules(), sort_keys=True).encode()).hexdigest()


def model_file(name: str) -> str:
    """Path of a saved model (one of MODEL_NAMES) inside the model folder."""
    return f"models/{'baseline_' if name in BASELINES else ''}{name}.joblib"


def model_md5(folder: Path) -> dict[str, str]:
    """Take the md5 of every saved model, to tell later whether a file is still that of its training.

    Args:
        folder: The model folder, with the files of all MODEL_NAMES.

    Returns:
        The md5 of each file, by its name without the folder (candidate_1.joblib, ..).
    """
    return build_dataset.code_md5(*(folder / model_file(name) for name in MODEL_NAMES))


def oof_md5(folder: Path) -> str:
    """Take the md5 of oof_predictions.csv, to tell later whether it is still that of its training.

    Args:
        folder: The model folder.

    Returns:
        The md5 of the file.
    """
    [md5] = build_dataset.code_md5(folder / "oof_predictions.csv").values()
    return md5


def is_current(folder: Path, inputs: dict, rules_md5: str) -> bool:
    """Tell whether the results of an earlier run still hold.

    Args:
        folder: The model folder.
        inputs: The signatures of the input files as they are now.
        rules_md5: rules_hash() now.

    Returns:
        True when every result file is there, development.json was made from these inputs with these
        rules, and candidates.json, the model files and oof_predictions.csv are those that belong to it. That
        last part is not so after a run that was stopped while it wrote its files.
    """
    files = [*(f"{name}.csv" for name in (*SELECTION_TABLES, "cv_results", "oof_predictions")),
             *(f"{name}.json" for name in (*SELECTION_DICTS, "feature_spec")), *map(model_file, MODEL_NAMES)]
    development, frozen = (read_json(folder / name) or {} for name in ("development.json", "candidates.json"))
    return (all((folder / name).exists() for name in files) and development.get("inputs") == inputs
            and development.get("rules_hash") == rules_md5 and "candidates_md5" in frozen
            and development.get("candidates_md5") == frozen["candidates_md5"]
            and (development.get("model_md5"), development.get("oof_md5")) == (model_md5(folder), oof_md5(folder)))


def self_checks(results: dict, data: pd.DataFrame) -> list[str]:
    """Check the results before anything is written.

    Args:
        results: What develop returned.
        data: The development runs it was given.

    Returns:
        Failure messages (empty if all is well).
    """
    fails, oof = [], results["oof"]
    strangers = {c for entry in results["spec"].values() for c in entry["columns"]} - set(mc.ALLOWLIST)
    if strangers:
        fails.append(f"predictors that are not on the list of allowed ones: {', '.join(sorted(strangers))}")
    keys = {name: sorted(own["osm_key"]) for name, own in oof.groupby("model")}
    odd = [name for name in MODEL_NAMES if keys.get(name) != sorted(data["osm_key"])]
    if odd:
        fails.append(f"not exactly one prediction for every development run: {', '.join(odd)}")
    bad = ~np.isclose(oof[["p0", "p1", "p2", "p3"]].sum(axis=1, skipna=False), 1)
    if bad.any():
        fails.append(f"{bad.sum():,} out-of-fold predictions are missing or don't add up to 1, e.g. for "
                     f"{oof['osm_key'].iloc[bad.argmax()]}")
    unsettled = [name for name, saved in results["models"].items() if not getattr(saved["model"][-1], "converged_", True)]
    if unsettled:
        fails.append(f"the final fit did not converge: {', '.join(unsettled)}")
    return fails


def write_results(results: dict, development: dict, folder: Path) -> None:
    """Write everything but candidates.json, development.json last.

    Args:
        results: What develop returned.
        development: The content of development.json, but for model_md5 and oof_md5. These are added here,
            from the model files and oof_predictions.csv as they were written, so that evaluate_models.py can
            tell whether they are still the same.
        folder: The model folder. It is made if it is not there.
    """
    write_selection(results["spec"], results["tables"], folder)
    for name, table in (("cv_results", results["cv_results"]), ("oof_predictions", results["oof"])):
        path = folder / f"{name}.csv"
        table.to_csv(tmp_path(path), index=False)
        finish(tmp_path(path), path)
    for name, saved in results["models"].items():
        path = folder / model_file(name)
        path.parent.mkdir(exist_ok=True)
        joblib.dump(saved, tmp_path(path))
        finish(tmp_path(path), path)
    write_json(folder / "development.json", development | {"model_md5": model_md5(folder), "oof_md5": oof_md5(folder)})


def print_summary(development: dict, candidates: list[dict]) -> None:
    """Print the leaderboard, the candidates and the gates.

    Args:
        development: The content of development.json, or the part of it that develop returns.
        candidates: The three candidates, as in candidates.json.
    """
    board = pd.DataFrame(development["leaderboard"]).drop(columns=["setting_id", "valid"])
    print(board.to_string(index=False, float_format="{:.4f}".format, na_rep="-",
                          formatters={"not_converged": lambda count: "-" if pd.isna(count) else f"{count:.0f}"}))
    for c in candidates:
        extra = "".join(f", {what} {c[key]}" for key, what in (("n_trees", "trees"), ("temperature", "temperature"))
                        if c[key] is not None)
        print(f"candidate {c['slot']}: {c['family']} {as_json(c['params'])}{extra}; {c['reason']}")
    for check in development["gates"]["checks"]:
        print(f"candidate {check['slot']}, {check['gate']}: {'passed' if check['passed'] else 'FAILED, ' + check['message']}")
    for info in development["gates"]["info"]:
        print(f"candidate {info['slot']}: accuracy ratio {info['train_ar_gap']:.3f} higher on the runs it was fitted on; "
              f"spread between folds {info['ar_sd']:.3f} (slope rule {info['b1_ar_sd']:.3f})")
    shift = development["covariate_shift_auc"]
    if shift is not None:
        print(f"runs without a rating can be told from rated ones with an AUC of {shift:.2f}"
              + (": their predictions are extrapolation" if shift > mc.MAX_SHIFT_AUC else ""))
    print(f"recommended: candidate {development['recommended']}")


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    """Train the models from the command line (options in the module docstring).

    Args:
        argv: The command-line arguments; None takes those of the process.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="train again even if the results are up to date")
    ap.add_argument("--report", action="store_true", help="print the summary; write nothing")
    ap.add_argument("--jobs", type=int, default=mc.JOBS, help=f"number of parallel threads (default: {mc.JOBS})")
    ap.add_argument("--refreeze", action="store_true",
                    help="train again even though the test sets were opened; this stays on record")
    ap.add_argument("--quick", action="store_true", help="only show that the script works: small models, results in model/quick/")
    args = ap.parse_args(argv)
    setup_logging()

    data_dir = args.data_dir.resolve()
    folder, sources = mc.model_dir(data_dir, args.quick), [mc.model_dir(data_dir) / name for name in (DATA_NAME, CLEANING_NAME)]
    for f in sources:
        if not f.exists():
            sys.exit(f"Missing {f}. Run difficulty_model/clean_dataset.py first.")
    data_path, cleaning_path = sources
    candidates_path = folder / "candidates.json"
    inputs, now, rules_md5 = {f.stem: file_signature(f) for f in sources}, rules(), rules_hash()
    outdated = read_json(cleaning_path).get("rules_hash") != clean_dataset.rules_hash()     # cleaned with other rules
    previous = read_json(folder / "development.json") or {}
    if not args.force and not outdated and is_current(folder, inputs, rules_md5):
        log.info("the results in %s are up to date (use --force to train again)", folder)
        if args.report:
            print_summary(previous, read_json(candidates_path)["candidates"])
        return
    before = previous.get("rules", {})
    script_only = (not outdated and previous.get("inputs") == inputs and before.get("script_md5") != now["script_md5"]
                   and before | {"script_md5": now["script_md5"]} == now)
    check_lock(candidates_path, args.refreeze, rules_changed_only=script_only)
    if outdated:        # after the lock: once the test sets were opened, cleaning the data again would not help
        sys.exit(f"{data_path.name} was cleaned with other settings or code. Run difficulty_model/clean_dataset.py first.")

    started, signature = now_iso(), sign_data(data_path)
    data, score_only = load_training_rows(data_dir)
    if args.quick:
        data = data[quick_standins(data) == ""]
    results = develop(data, score_only, args.jobs, args.quick)
    print_summary(results["development"], results["candidates"])
    failures = self_checks(results, data)
    for failure in failures:
        print("SELF-CHECK FAILED:", failure)
    if args.report:
        return
    if failures:
        sys.exit("Self-checks failed; nothing written.")
    if sign_data(data_path) != signature:
        sys.exit(f"{data_path.name} changed while the models were trained on it; nothing written. Run this script again.")

    check_lock(candidates_path, args.refreeze, rules_changed_only=False)    # the test sets may have been opened meanwhile
    candidates, spec = results["candidates"], results["spec"]
    write_results(results, results["development"] | {
        "splits": read_json(cleaning_path)["splits"],
        "versions": {"python": platform.python_version()} | {name: version(name) for name in LIBRARIES},
        "candidates_md5": candidates_md5(candidates, spec, now["config_hash"], signature),
        "inputs": inputs, "rules_hash": rules_md5, "rules": now, "script_md5": now["script_md5"],
        "quick": args.quick, "started": started, "finished": now_iso()}, folder)
    freeze(candidates, spec, candidates_path, data_path, args.refreeze, results["development"]["recommended"])
    log.info("done: %d development runs, results in %s", len(data), folder)


if __name__ == "__main__":
    main()
