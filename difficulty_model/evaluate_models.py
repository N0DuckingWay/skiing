#!/usr/bin/env python3
"""Test the three candidate models on the runs that were set aside for it, once.

There are two test sets. Every result is given for both, under these names:

    out    out-of-resort: whole groups of runs (split "test"), so resorts the models never saw
    in     in-resort: trails (split "test_in") at resorts of which the models know other trails

Reads what train_models.py wrote to <data-dir>/model/ (candidates.json, models/*.joblib,
feature_spec.json, development.json, oof_predictions.csv) and difficulty_model_data.csv, and writes
to the same folder:

    test_predictions.csv        the class probabilities of every test run, by the three candidates and
                                the baselines B0 to B2, before (raw_p0..) and after (p0..) temperature
    predictions_all_runs.csv    one row per run that was not dropped, with each candidate's
                                probabilities, most probable class and expected score: out-of-fold ones
                                for development runs, those of the final models for all others
    bootstrap.csv               the headline metrics in every bootstrap draw
    segments.csv                results by kind of run (mapped as a line or an area, country, length, flags, ...) and by
                                resort
    sensitivity.csv             results of the frozen candidates when they are fitted again on other runs
    difficulty_model_errors.csv/.html   the runs whose rating is furthest from the prediction, of all
                                rated runs, with links to openstreetmap.org
    metrics.json                all other results (evaluate and analyse list them), and what they were made
                                from. Written last

What the test runs show must not guide the choice of models, or it is no test any more. So the
candidates are frozen in candidates.json before, and open_test notes there each time the test sets
are opened. train_models.py refuses to train again from then on. The predictions are written first.
When a later step fails, or its code or settings change, the script works on from the file and does not
open the test sets again, as long as the candidates and the data are the same.

Typical usage example:

    python difficulty_model/evaluate_models.py --data-dir "/path/to/osm_data/data" --final-test

Without --final-test nothing is scored: the script says whether the results are up to date, and what
--final-test would do. It stops when the data, the models or the out-of-fold predictions are not those
of the training that was frozen, and until the predictions are saved also when the settings
(model_config.py) or the code of the models (a module that train_models.py lists in code_md5) are not.
After that a setting may change, and the results are worked out with the present ones, whose
config_hash is noted in metrics.json. But a few settings reach the predictions too, such as LOGIT_CLIP,
which is used when a temperature is applied. So the script compares the saved predictions with what all
six models give the test runs now (all_runs_checks), and stops when they differ. After a change of the
settings the candidates are not fitted again, so sensitivity.csv is empty: a refit with other settings
would say nothing about them. With --force the results are worked out again although they are up to date,
also without opening the test sets again. --report prints the stored results and writes nothing. --quick
shows that everything works, with the results of train_models.py --quick in <data-dir>/model/quick/: it
pretends to test on development runs that were left out there (quick_standins), and never uses the real
test sets. Its results mean nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from collections.abc import Collection
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import f_oneway
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import partial_dependence, permutation_importance
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import build_dataset  # noqa: E402
import clean_dataset  # noqa: E402
import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import ordinal_models as om  # noqa: E402
import train_models as tm  # noqa: E402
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
from merge_features import write_csv  # noqa: E402

CANDIDATES = tuple(name for name in tm.MODEL_NAMES if name not in tm.BASELINES)     # the candidates, as every table calls them
SIMPLE_RULES = ("B1", "B2")             # the baselines that look at the run, which a candidate must beat to be worth its trouble
PROBA = [f"p{k}" for k in range(len(mc.CLASS_NAMES))]           # columns of the probabilities to use
RAW_PROBA = [f"raw_{name}" for name in PROBA]                   # columns of those before the temperature
PREDICTIONS_NAME = "test_predictions.csv"                       # the predictions of the test runs, written first
ERRORS_NAME = "difficulty_model_errors"                         # the list of the largest errors, a .csv and a .html file
RESULT_NAMES = (PREDICTIONS_NAME, "predictions_all_runs.csv", "bootstrap.csv", "segments.csv", "sensitivity.csv",
                f"{ERRORS_NAME}.csv", f"{ERRORS_NAME}.html")    # every file this script writes before metrics.json
SEGMENT_FIGURES = ("accuracy", "ar", "rps", "rmse_score", "bias")           # what segments.csv tells about each kind of run
MAPPED_AS = ("line", "area on a line", "area without a line")       # the values of the segment mapped_as, in the order of the
                                        # tables; "on a line" is area_on_line of the cleaning: it shares ground with a run line
SENSITIVITY_COLUMNS = ["check", "fit", "test_set", "left_out", "model", "family", "n_train", "n_test", *mm.HEADLINE_METRICS,
                       "constant_predictors", "note"]                       # columns of sensitivity.csv (see sensitivity)
XGBOOST_SETTING_ERRORS = ("Invalid Parameter format", "could not be parsed",
                          "Invalid type for:")              # what XGBoost says of a setting of the wrong kind
TEST_SET_TITLES = {"out": "out-of-resort (resorts the models never saw)",
                   "in": "in-resort (new trails at resorts they know)"}     # what print_summary calls the test sets
NOTES = {  # what a reader of metrics.json must know about some figures
    "rps_skill": "Compared with giving every run the class shares of these very test runs. The baseline B0 gives the shares of "
                 "the development runs, so it scores slightly under 0.",
    "mcnemar": "Counts the runs as independent, but runs of one resort are alike, so these p-values are too small. The "
               "comparison to go by is paired, which draws whole groups.",
    "paired": "The models were chosen by their RPS, so its three comparisons are the ones that count. Those of the other "
              "metrics are descriptive. p_holm is corrected for the three pairs of candidates, within each metric and test set.",
    "vs_baselines": "The intervals are not corrected for the number of comparisons. They are about the test runs. The gate of "
                    f"the training, that a candidate must beat the slope rule B1 by more than {mc.GATE_SE} standard errors, was "
                    "a figure of the cross-validation on the development runs.",
    "secondary": "interpretation, group_bias, merge_check, largest_group_effect and psi.predictors are about the out-of-resort "
                 "test set only.",
    "stability": "train is measured on the runs a model was fitted on, so it is too good. A PSI under 0.10 is stable, over 0.25 "
                 "shifted.",
    "group_bias": "mean_residual is the rating less the score: above 0, the resort rates its runs harder than the model. The "
                  "bias in segments.csv is the other way round, the score less the rating.",
    "sensitivity": "Each refit fits a frozen configuration again on the runs that qualify; no setting is chosen again. For each "
                   "one sensitivity.csv also has the frozen candidate measured on the same runs (fit is frozen), from its stored "
                   "predictions. The refit of six_level has six classes, so its figures are on another scale than all others. "
                   "leave_band_out also fits on test runs, after the predictions of the candidates themselves were saved.",
}
NO_REFITS = ("The refits of sensitivity.csv are left out: model_config.py changed since the candidates were frozen, and a refit "
             "with other settings would say nothing about them.")           # replaces the note on sensitivity then


# ---------------------------------------------------------------- the test lock

def other_settings(frozen: dict) -> bool:
    """Tell whether model_config.py changed since the candidates were frozen.

    Args:
        frozen: The content of candidates.json.

    Returns:
        True when a setting is not what it was at the freeze.
    """
    return frozen["config_hash"] != mc.config_hash()


def freeze_problem(frozen: dict, data_path: Path, stored: bool) -> str:
    """Find out whether the settings or the data changed since the freeze, so that no test is possible.

    Args:
        frozen: The content of candidates.json.
        data_path: difficulty_model_data.csv. Its test runs are read only to take the signature.
        stored: Whether the predictions of the test runs are saved. Other settings are no problem here then,
            because most only change how the results are worked out. all_runs_checks finds out later whether
            one of them changed what the models predict.

    Returns:
        What changed, or "" if there is no problem.
    """
    changed = other_settings(frozen)
    if changed and not stored:
        return "the configuration changed since the candidates were frozen (model_config.py)"
    try:
        same_data = tm.sign_data(data_path) == frozen["data_signature"]
    except KeyError:            # a predictor was added to model_config.py that the file does not have
        same_data = False
    if same_data:
        return ""
    return ("the modeling data changed since the candidates were frozen"
            + (" (the file, or the list of predictors in model_config.py)" if changed else ""))


def training_problem(folder: Path, frozen: dict, stored: bool) -> str:
    """Find out whether the files of the model folder come from different trainings, or from other code.

    The first happens when a training stopped while it wrote its files, or when a file was edited or
    replaced. Both must be known before the test sets are opened, because a look at them can't be taken
    back: results that need another training would then need another look too.

    Args:
        folder: The model folder, with the files of all models.
        frozen: The content of candidates.json.
        stored: Whether the predictions of the test runs are saved, or no run will be scored anyway. Other
            code is no problem here then: all_runs_checks finds out whether it changes what the models predict.

    Returns:
        What is wrong, or "" if candidates.json, feature_spec.json, development.json, the model files and
        oof_predictions.csv (these by their md5 in development.json) belong together and, unless stored, the
        modules that a training depends on (code_md5 of train_models.rules) are as they were then. An edit
        of train_models.py alone is no problem, as in train_models.check_lock.
    """
    spec, development = (read_json(folder / name) for name in ("feature_spec.json", "development.json"))
    md5 = tm.candidates_md5(frozen["candidates"], spec, frozen["config_hash"], frozen["data_signature"])
    if not md5 == frozen["candidates_md5"] == development.get("candidates_md5"):
        return f"the files in {folder} are not all from the training that froze the candidates"
    if development.get("model_md5") != tm.model_md5(folder):
        return "the model files are not those of this training"
    if development.get("oof_md5") != tm.oof_md5(folder):
        return "oof_predictions.csv is not that of this training"
    if stored:
        return ""
    then, now = development["rules"]["code_md5"], tm.rules()["code_md5"]
    changed = sorted(name for name in then | now if then.get(name) != now.get(name))
    return f"the code changed since the models were trained ({', '.join(changed)})" if changed else ""


def refusal(problem: str, frozen: dict, training: str = "train_models.py") -> str:
    """Say why the candidates can't be tested, and what to do about it.

    Args:
        problem: What freeze_problem or training_problem returned.
        frozen: The content of candidates.json. Once it has an opening, train_models.py refuses to train
            again, so the way out is another one.
        training: The command that trains the models again, with --quick for a quick run.

    Returns:
        The message, or "" if there is no problem.
    """
    if not problem:
        return ""
    if not frozen["openings"]:
        return f"{problem}; run {training} again"
    return (f"{problem}; restore what was there at the freeze. The test sets were opened, so train_models.py refuses to train "
            "again. Its option --refreeze overrides that, but it stays on record, and new candidates need another look at the "
            "test runs.")


def open_test(candidates_path: Path, data_path: Path) -> dict:
    """Note in candidates.json that the test sets are opened. Call it before a test run is scored.

    One opening covers both test sets. When the last opening was for the same candidates and never
    completed, the run that made it crashed before its predictions were saved. It counts for this run
    then, and no new one is added.

    Args:
        candidates_path: candidates.json.
        data_path: difficulty_model_data.csv.

    Returns:
        The content of candidates.json, and test_evaluations: how often the test sets were opened, this
        time included.

    Raises:
        SystemExit: The settings or the data changed since the freeze (freeze_problem). Nothing is noted.
    """
    frozen = read_json(candidates_path)
    if problem := freeze_problem(frozen, data_path, stored=False):
        sys.exit(refusal(problem, frozen))
    openings = frozen["openings"]
    last = openings[-1] if openings else {}
    if last.get("candidates_md5") != frozen["candidates_md5"] or last["completed_at"] is not None:
        openings.append({"candidates_md5": frozen["candidates_md5"], "opened_at": now_iso(), "completed_at": None})
        write_json(candidates_path, frozen)
    return frozen | {"test_evaluations": len(openings)}


def complete_opening(candidates_path: Path) -> None:
    """Note in candidates.json that the predictions of the last opening are saved.

    Args:
        candidates_path: candidates.json, with at least one opening.
    """
    frozen = read_json(candidates_path)
    frozen["openings"][-1]["completed_at"] = now_iso()
    write_json(candidates_path, frozen)


def was_scored(frozen: dict) -> bool:
    """Tell whether the saved predictions of the test runs are those of the frozen candidates.

    Args:
        frozen: The content of candidates.json.

    Returns:
        True when the last opening was for these candidates and was completed. An earlier opening does
        not count: a later one, completed or not, may have replaced its predictions.
    """
    last = frozen["openings"][-1] if frozen["openings"] else {}
    return last.get("candidates_md5") == frozen["candidates_md5"] and last["completed_at"] is not None


# ---------------------------------------------------------------- runs, models and predictions

def test_set_labels(frame: pd.DataFrame, quick: bool) -> pd.Series:
    """Say which test set each run belongs to.

    Args:
        frame: The modeling dataset, or some of its runs.
        quick: Whether to name the stand-ins for the test sets (train_models.quick_standins) and not the
            real ones.

    Returns:
        "out", "in" or "" (neither) for each run.
    """
    return tm.quick_standins(frame) if quick else frame["split"].map(mc.TEST_SETS).fillna("")


def load_runs(data_path: Path, quick: bool) -> pd.DataFrame:
    """Read the runs that get a prediction.

    Args:
        data_path: difficulty_model_data.csv.
        quick: Whether this is a quick run, which never gets to see the real test runs.

    Returns:
        The runs that were not dropped, without those of the real test sets in a quick run, in the
        order of the file. The column test_set (test_set_labels) is added. Select test runs by it, never by
        split, so that a quick run works on its stand-ins.
    """
    runs = mc.read_table(data_path)
    runs = runs[runs["status"] != "dropped"]
    if quick:
        runs = runs[~runs["split"].isin(list(mc.TEST_SETS))]
    # copy: a table read from a wide CSV lies in many pieces, and pandas warns when a column is added to it.
    return runs.copy().assign(test_set=test_set_labels(runs, quick))


def load_models(folder: Path) -> dict[str, dict]:
    """Load the candidates and baselines.

    Args:
        folder: The model folder. Look for a training_problem first.

    Returns:
        For each of MODEL_NAMES what its file holds: model, temperature, family and columns.
    """
    return {name: joblib.load(folder / tm.model_file(name)) for name in tm.MODEL_NAMES}


def score_models(models: dict[str, dict], frame: pd.DataFrame, test_set: pd.Series) -> pd.DataFrame:
    """Predict the test runs with every model.

    Args:
        models: What load_models returned.
        frame: The runs, with the predictors of all models.
        test_set: "out", "in" or "" for each run of frame. Runs with "" are left out.

    Returns:
        The table of test_predictions.csv, one row per model and run: osm_key, group_id, y, model, test_set,
        p0..p3 (the probabilities to use) and raw_p0..raw_p3 (before the model's temperature).
    """
    held_out = test_set != ""
    runs = frame[held_out].astype({"y": int})
    raw = {name: tm.class_probabilities(saved["model"], runs) for name, saved in models.items()}
    table = tm.prediction_table(models, raw, runs)
    table.insert(table.columns.get_loc("model") + 1, "test_set", np.tile(test_set[held_out], len(models)))
    return table


def all_runs_predictions(frame: pd.DataFrame, models: dict[str, dict], oof: pd.DataFrame) -> pd.DataFrame:
    """Give every run the candidates' predictions, none of them by a model that was fitted on the run.

    Args:
        frame: The runs, with test_set (load_runs).
        models: What load_models returned.
        oof: The table of oof_predictions.csv.

    Returns:
        The table of predictions_all_runs.csv, one row per run in the order of frame: osm_key, feature_id,
        status, split, prediction_type ("oof" for a development run: out-of-fold, by a model fitted
        without its group; "final" for a test run and a run without a rating: by the final model), and for
        each candidate <name>_p0..p3 (after temperature), <name>_class (the most probable class) and
        <name>_score (the expected score).

    Raises:
        ValueError: A development run has no out-of-fold prediction.
    """
    fitted_on = ((frame["status"] == "model") & (frame["test_set"] == "")).to_numpy()
    table = frame[["osm_key", "feature_id", "status", "split"]].assign(prediction_type=np.where(fitted_on, "oof", "final"))
    for name in CANDIDATES:
        proba = np.empty((len(frame), len(PROBA)))
        proba[fitted_on] = oof[oof["model"] == name].set_index("osm_key")[PROBA].reindex(frame.loc[fitted_on, "osm_key"])
        proba[~fitted_on] = tm.with_temperature(tm.class_probabilities(models[name]["model"], frame[~fitted_on]),
                                                models[name]["temperature"])
        table[[f"{name}_{column}" for column in PROBA]] = proba
        table[f"{name}_class"], table[f"{name}_score"] = mm.hard_class(proba), mm.expected_score(proba)
    return table


# ---------------------------------------------------------------- comparing models, and the test sets

def draw_differences(bootstrap: pd.DataFrame, pairs: Collection[tuple[str, str]],
                     metrics: list[str]) -> list[tuple[dict, pd.Series]]:
    """Take the difference between two models within each bootstrap draw.

    Which groups are drawn moves the metrics of all models up or down together. The difference within
    each draw leaves that out.

    Args:
        bootstrap: The draws of one test set (model_metrics.group_bootstrap).
        pairs: The models to compare, two by two.
        metrics: The metrics to compare them by.

    Returns:
        One (facts, differences) tuple per metric and pair. facts has a, b, metric, mean_diff (metric of a
        less that of b, mean over the draws), low and high (its 95% interval). Draws in which the metric of
        either is missing are skipped; if that is all of them, the figures are missing too.
    """
    by_model = {name: own.set_index("draw")[metrics] for name, own in bootstrap.groupby("model")}
    found = []
    for metric, (a, b) in itertools.product(metrics, pairs):
        diffs = (by_model[a][metric] - by_model[b][metric]).dropna()
        low, high = (diffs.quantile(p / 100) for p in mc.INTERVAL_PERCENTILES)
        found.append(({"a": a, "b": b, "metric": metric, "mean_diff": diffs.mean(), "low": low, "high": high}, diffs))
    return found


def paired_differences(bootstrap: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Compare every two models over the same bootstrap draws.

    The models were chosen by their RPS, so its comparisons are the ones that count; those of the other
    metrics are descriptive. That is why Holm's correction is made within each metric: the others (of which
    mse_score and rmse_score are nearly the same test) must not make the comparisons of the RPS stricter.

    Args:
        bootstrap: The draws of one test set (model_metrics.group_bootstrap), for the models to compare.
        metrics: The metrics to compare them by.

    Returns:
        One row per metric and pair of models: the facts of draw_differences, p_value (two-sided: twice the
        share of the draws in which the difference is 0 or has the rarer sign, counting one more draw than
        there are, so it is never 0), p_holm (the same after Holm's correction for the number of pairs,
        within the metric) and distinguishable (whether the interval leaves out 0).
    """
    rows, pairs = [], list(itertools.combinations(bootstrap["model"].unique(), 2))
    for facts, diffs in draw_differences(bootstrap, pairs, metrics):
        rarer = min((diffs <= 0).sum(), (diffs >= 0).sum())
        rows.append(facts | {"p_value": min(1.0, 2 * (rarer + 1) / (len(diffs) + 1)) if len(diffs) else math.nan,
                             "p_holm": math.nan, "distinguishable": bool(facts["low"] > 0 or facts["high"] < 0)})
    table = pd.DataFrame(rows)
    for _, p_values in table["p_value"].dropna().groupby(table["metric"]):
        table.loc[p_values.index, "p_holm"] = multipletests(p_values, method="holm")[1]
    return table


def baseline_differences(bootstrap: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Compare every candidate with the simple rules B1 and B2 over the same bootstrap draws.

    They stand apart from paired_differences, whose correction is for the three pairs of candidates.

    Args:
        bootstrap: The draws of one test set (model_metrics.group_bootstrap), for the candidates and baselines.
        metrics: The metrics to compare them by.

    Returns:
        One row per metric, candidate (a) and rule (b), with the facts of draw_differences.
    """
    pairs = list(itertools.product(CANDIDATES, SIMPLE_RULES))
    return pd.DataFrame([facts for facts, _ in draw_differences(bootstrap, pairs, metrics)])


def in_vs_out(bootstrap: pd.DataFrame, overall: dict[str, dict]) -> dict[str, dict]:
    """Compare the results on new trails of known resorts with those at new resorts.

    The two test sets share no group and are drawn with different seeds, so any draw of one can be set
    against any draw of the other to see how much their difference varies.

    Args:
        bootstrap: The draws of both test sets, as in bootstrap.csv.
        overall: The metrics of every model, by test set and model (all_metrics).

    Returns:
        For each model and headline metric: out and in (the two values), diff (in less out), and low and high
        (the 95% interval of diff).
    """
    draws = bootstrap.set_index(["test_set", "model", "draw"])[list(mm.HEADLINE_METRICS)]
    diffs = (draws.loc["in"] - draws.loc["out"]).groupby("model")
    low, high = (diffs.quantile(p / 100) for p in mc.INTERVAL_PERCENTILES)
    return {name: {metric: {"out": values[metric], "in": overall["in"][name][metric],
                            "diff": overall["in"][name][metric] - values[metric],
                            "low": low.loc[name, metric], "high": high.loc[name, metric]} for metric in mm.HEADLINE_METRICS}
            for name, values in overall["out"].items()}


def intervals(bootstrap: pd.DataFrame) -> dict[str, dict]:
    """Find the 95% interval of every headline metric.

    Args:
        bootstrap: The draws of one test set (model_metrics.group_bootstrap).

    Returns:
        low and high for each model and headline metric.
    """
    draws = bootstrap.groupby("model", sort=False)[list(mm.HEADLINE_METRICS)]
    low, high = (draws.quantile(p / 100) for p in mc.INTERVAL_PERCENTILES)
    return {name: {metric: {"low": low.loc[name, metric], "high": high.loc[name, metric]} for metric in mm.HEADLINE_METRICS}
            for name in low.index}


def mcnemar_tests(y: np.ndarray, proba_by_model: dict[str, np.ndarray]) -> list[dict]:
    """Test for every two models whether one gets more runs right than the other (McNemar's exact test).

    Args:
        y: True class of each run.
        proba_by_model: Class probabilities of each model.

    Returns:
        One dict per pair: a, b, the number of runs that both_right, only_a_right, only_b_right and
        both_wrong, and p_value. The p-value takes the runs as independent, which they are not (NOTES).
    """
    right = {name: mm.hard_class(proba) == y for name, proba in proba_by_model.items()}
    rows = []
    for a, b in itertools.combinations(right, 2):
        table = [[np.sum(in_a & in_b) for in_b in (right[b], ~right[b])] for in_a in (right[a], ~right[a])]
        (both, only_a), (only_b, neither) = table
        rows.append({"a": a, "b": b, "both_right": both, "only_a_right": only_a, "only_b_right": only_b, "both_wrong": neither,
                     "p_value": mcnemar(table, exact=True).pvalue})
    return rows


def agreement(proba_by_model: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Share of the runs that two models give the same class.

    Args:
        proba_by_model: Class probabilities of each model, for the same runs.

    Returns:
        The share for every two models, as {model: {model: share}}.
    """
    hard = {name: mm.hard_class(proba) for name, proba in proba_by_model.items()}
    return {a: {b: np.mean(hard[a] == hard[b]) for b in hard} for a in hard}


# ---------------------------------------------------------------- one model on one test set

def decile_facts(y: np.ndarray, proba: np.ndarray) -> dict:
    """The decile table of a model for metrics.json.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        rows (model_metrics.decile_table, as dicts) and monotone (whether the mean true class never falls
        from one decile to the next).
    """
    table = mm.decile_table(y, proba)
    return {"rows": tm.records(table.reset_index()), "monotone": table.attrs["monotone"]}


def curve_points(y: np.ndarray, proba: np.ndarray) -> list[dict]:
    """The ROC and CAP curves of a model at every threshold.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        One dict per threshold k, that is for the question whether a run is harder than class k: threshold,
        and roc and cap, each with the lists x and y (model_metrics.roc_points and cap_curve).
    """
    curves = []
    for k, above in enumerate(mm.exceedance(proba).T):
        points = {"roc": mm.roc_points(y > k, above), "cap": mm.cap_curve(y > k, above)}
        curves.append({"threshold": k} | {kind: {"x": x.tolist(), "y": height.tolist()} for kind, (x, height) in points.items()})
    return curves


def reliability_points(y_binary: np.ndarray, p: np.ndarray) -> list[dict]:
    """Compare predicted probabilities with what happened, over bins of about equal size.

    Args:
        y_binary: The true answers to a yes/no question.
        p: Predicted probability of yes.

    Returns:
        One dict per bin, by rising probability: n (runs), mean_p (mean probability) and observed (share of
        yes). The bins are those of the calibration error (model_metrics.ece).
    """
    bins = np.searchsorted(mm.bin_edges(p, mc.QUANTILE_BINS), p)
    points = pd.DataFrame({"p": p, "yes": y_binary}).groupby(bins)
    return tm.records(points.agg(n=("p", "size"), mean_p=("p", "mean"), observed=("yes", "mean")))


def calibration_facts(y: np.ndarray, proba: np.ndarray) -> dict:
    """See whether the probabilities of a model can be taken at their word.

    Args:
        y: True class of each run.
        proba: Class probabilities.

    Returns:
        thresholds: one dict per threshold k, about P(y > k): threshold, ece (calibration error), slope and
          intercept (calibration_slope_intercept; 1 and 0 are perfect) and points (reliability_points).
        class_shares: predicted (mean probability of each class) and observed (its share of the runs).
    """
    thresholds = []
    for k, above in enumerate(mm.exceedance(proba).T):
        slope, intercept = mm.calibration_slope_intercept(y > k, above)
        thresholds.append({"threshold": k, "ece": mm.ece(y > k, above), "slope": slope, "intercept": intercept,
                           "points": reliability_points(y > k, above)})
    observed = np.bincount(y, minlength=proba.shape[1]) / len(y)
    return {"thresholds": thresholds, "class_shares": {"predicted": proba.mean(axis=0).tolist(), "observed": observed.tolist()}}


# ---------------------------------------------------------------- all results together

def probabilities(rows: pd.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
    """Take the probabilities of each model from the rows of test_predictions.csv.

    Args:
        rows: The rows of one test set. Every model has the same runs in the same order (prediction_checks).
        columns: PROBA or RAW_PROBA.

    Returns:
        An (n, 4) array for each of MODEL_NAMES.
    """
    return {name: rows.loc[rows["model"] == name, columns].to_numpy() for name in tm.MODEL_NAMES}


def evaluate_set(rows: pd.DataFrame, draws: int, seed: int) -> tuple[dict, pd.DataFrame]:
    """Work out all results of one test set.

    Args:
        rows: Its rows of test_predictions.csv.
        draws: Number of bootstrap draws.
        seed: Seed of the draws.

    Returns:
        A (results, bootstrap) tuple: the results by their key in metrics.json (evaluate explains them),
        and the table of model_metrics.group_bootstrap.
    """
    runs = rows[rows["model"] == tm.MODEL_NAMES[0]]
    y, proba, raw = runs["y"].to_numpy(), probabilities(rows, PROBA), probabilities(rows, RAW_PROBA)
    candidates = {name: proba[name] for name in CANDIDATES}
    bootstrap = mm.group_bootstrap(y, proba, runs["group_id"].to_numpy(), draws, seed)
    pairs = paired_differences(bootstrap[bootstrap["model"].isin(CANDIDATES)], list(mm.HEADLINE_METRICS))
    return {
        "overall": {name: mm.all_metrics(y, p) for name, p in proba.items()},
        "intervals": intervals(bootstrap),
        "per_class": {name: tm.records(mm.per_class_table(y, p).reset_index()) for name, p in proba.items()},
        "confusion": {name: mm.confusion(y, p).tolist() for name, p in proba.items()},
        "deciles": {name: decile_facts(y, p) for name, p in proba.items()},
        "curves": {name: curve_points(y, p) for name, p in proba.items()},
        "paired": tm.records(pairs),
        "vs_baselines": tm.records(baseline_differences(bootstrap, list(mm.HEADLINE_METRICS))),
        "mcnemar": mcnemar_tests(y, candidates),
        "agreement": agreement(candidates),
        "calibration": {name: {"scaled": calibration_facts(y, p), "raw": calibration_facts(y, raw[name])}
                        for name, p in proba.items()},
    }, bootstrap


def evaluate(predictions: pd.DataFrame, draws: int, jobs: int) -> tuple[dict, pd.DataFrame]:
    """Work out the results of both test sets from the predictions.

    Args:
        predictions: The table of test_predictions.csv.
        draws: Number of bootstrap draws, each of whole groups of a test set.
        jobs: Number of test sets that are worked on at the same time, on threads.

    Returns:
        A (metrics, bootstrap) tuple. bootstrap is the table of bootstrap.csv: test_set, draw, model and the
        headline metrics. metrics holds these keys of metrics.json, ready for JSON, each by test set ("out",
        "in") unless said otherwise:
          overall: every metric of each model (all_metrics; NOTES says what rps_skill compares with).
          intervals: the 95% interval of each headline metric of each model.
          per_class, confusion, deciles, curves: tables and curves of each model.
          paired: the differences between the candidates (paired_differences).
          vs_baselines: those of each candidate to B1 and B2 (baseline_differences).
          mcnemar, agreement: how often the candidates are right, and say the same.
          calibration: of each model, with its temperature (scaled) and without (raw).
          in_vs_out: per model and headline metric, not by test set.
          notes: what to know about some of the figures (NOTES).

    Raises:
        ValueError: A probability is missing.
    """
    sets = {name: predictions[predictions["test_set"] == name] for name in mc.TEST_SETS.values()}
    results = dict(zip(sets, Parallel(n_jobs=jobs, prefer="threads")(
        delayed(evaluate_set)(rows, draws, mc.BOOTSTRAP_SEEDS[name]) for name, rows in sets.items())))
    bootstrap = pd.concat([table.assign(test_set=name) for name, (_, table) in results.items()], ignore_index=True)
    bootstrap = bootstrap[["test_set", "draw", "model", *mm.HEADLINE_METRICS]]
    keys = next(iter(results.values()))[0]
    metrics = {key: {name: found[key] for name, (found, _) in results.items()} for key in keys}
    return tm.plain(metrics | {"in_vs_out": in_vs_out(bootstrap, metrics["overall"]), "notes": NOTES}), bootstrap


def print_summary(metrics: dict) -> None:
    """Print the main results of every model, for both test sets.

    Each test set gets two tables: the headline metrics with their 95% intervals, and below them how many runs were given
    their official rating, a harder or an easier one, and one at most one or two classes off (model_metrics.match_shares).

    Args:
        metrics: The content of metrics.json, or what evaluate returned.
    """
    def cell(value: float | None, interval: dict) -> str:
        """One metric with its interval; "-" where it is missing."""
        if value is None:
            return "-"
        span = "" if interval["low"] is None else f" ({interval['low']:.3f} to {interval['high']:.3f})"
        return f"{value:.3f}{span}"

    for test_set, by_model in metrics["overall"].items():
        spans = metrics["intervals"][test_set]
        table = pd.DataFrame({name: {metric: cell(values[metric], spans[name][metric]) for metric in mm.HEADLINE_METRICS}
                              for name, values in by_model.items()})
        print(f"{TEST_SET_TITLES[test_set]}, {next(iter(by_model.values()))['n']:,} runs:")
        print(table.to_string())
        counts = metrics["confusion"][test_set]
        shares = pd.DataFrame([mm.match_shares(np.array(counts[name])) for name in by_model], index=list(by_model))
        shares = shares.rename(columns={"n": "runs", "within_one": "within 1", "within_two": "within 2"})
        print("The most probable class, compared with the official rating:")
        print(shares.to_string(formatters={"runs": "{:,}".format}, float_format="{:.1%}".format))


# ---------------------------------------------------------------- kinds of runs

def yes_no(flags: pd.Series) -> pd.Series:
    """Write True and False, or 1 and 0, as "yes" and "no"."""
    return pd.Series(np.where(flags.astype(bool), "yes", "no"), index=flags.index)


def bands(values: pd.Series, segment: str) -> pd.Series:
    """Put numbers into the bands of SEGMENT_BANDS.

    Args:
        values: The numbers.
        segment: Which bands, a key of SEGMENT_BANDS.

    Returns:
        The name of the band of each number, as a category in the order of the bands. Missing for a missing number.
    """
    names = mc.SEGMENT_BANDS[segment]
    limits = [end for end in names.values() if end is not None]
    return pd.cut(values, [-np.inf, *limits, np.inf], right=False, labels=list(names))


def mapped_as(runs: pd.DataFrame) -> pd.Series:
    """Tell run lines, run areas on the ground of a run line and all other run areas apart.

    Args:
        runs: The runs, with is_area and area_on_line.

    Returns:
        One of MAPPED_AS for each run, as a category in this order.
    """
    kind = np.where(runs["is_area"] == 0, 0, np.where(runs["area_on_line"] == 1, 1, 2))
    return pd.Series(pd.Categorical.from_codes(kind, list(MAPPED_AS)), index=runs.index)


def run_segments(runs: pd.DataFrame, group_sizes: pd.Series) -> dict[str, pd.Series]:
    """Say of what kind each run is, in every way the results are split up.

    Args:
        runs: The runs.
        group_sizes: Number of runs of each group (the index), counting all that were not dropped.

    Returns:
        A text for each run, by the name of the segment: mapped_as (one of MAPPED_AS), country, longitude_band, dem_class (the
        coarsest heights the run was measured on), in_resort, group_size, length_band (for a run area the length of its way
        down, or of the straight line between its top and its bottom where the path got stuck), gladed, grooming_tagged,
        ctx_missing (its group is too small for the predictors of block G) and every flag of the cleaning
        (clean_dataset.FLAGS).
    """
    flags = {name: yes_no(runs[name]) for name in ("gladed", "ctx_missing", *clean_dataset.FLAGS)}
    return {
        "mapped_as": mapped_as(runs),
        "country": runs["country"],
        "longitude_band": bands(runs["lon"], "longitude_band"),
        "dem_class": bands(runs["dem_res_m"], "dem_class"),
        "in_resort": yes_no(runs["resort"].notna()),
        "group_size": bands(runs["group_id"].map(group_sizes), "group_size"),
        "length_band": bands(runs["length_m"], "length_band"),
        "grooming_tagged": yes_no(runs["grooming_cat"] != "untagged"),
    } | flags


def segment_table(df: pd.DataFrame, proba_by_model: dict[str, np.ndarray], segments: dict[str, pd.Series],
                  min_runs: int = mc.MIN_SEGMENT_RUNS) -> pd.DataFrame:
    """Measure the models on every kind of run.

    Args:
        df: The runs, with their class y.
        proba_by_model: Class probabilities of each model, in the order of df.
        segments: What kind each run is, by the name of the segment and in the order of df. A run without a value is left
            out of that segment.
        min_runs: Fewest runs that get figures.

    Returns:
        One row per segment, value and model: n (runs), accuracy, ar, rps, rmse_score and bias (mean of score less rating:
        above 0, the model rates these runs harder than they are rated). The figures are missing for fewer than min_runs
        runs, and ar when all runs have one class, because there is nothing to rank then.
    """
    y, rows = df["y"].to_numpy(int), []
    for segment, values in segments.items():
        values = values.reset_index(drop=True)
        for value, own in values.groupby(values, observed=True):
            at = own.index.to_numpy()
            for name, proba in proba_by_model.items():
                figures = dict.fromkeys(SEGMENT_FIGURES, math.nan)
                if len(at) >= min_runs:
                    found = mm.headline_metrics(y[at], proba[at]) | {"bias": np.mean(mm.expected_score(proba[at]) - y[at])}
                    figures = {figure: found[figure] for figure in SEGMENT_FIGURES}
                rows.append({"segment": segment, "value": value, "model": name, "n": len(at)} | figures)
    return pd.DataFrame(rows, columns=["segment", "value", "model", "n", *SEGMENT_FIGURES])


def resort_names(df: pd.DataFrame) -> pd.Series:
    """Name the resort of each run.

    Args:
        df: The runs, with resort and group_id.

    Returns:
        The name of its resort, or its group where it has none. When runs of several groups carry one name, those are
        different resorts, so the group is added: "Snow Valley (12)".
    """
    names, groups = df["resort"], df["group_id"].astype(str)
    shared = groups.groupby(names).transform("nunique") > 1
    return names.where(~shared, names + " (" + groups + ")").fillna(groups)


def all_segments(df: pd.DataFrame, proba_by_model: dict[str, np.ndarray], group_sizes: pd.Series) -> pd.DataFrame:
    """Work out the rows of segments.csv for one test set.

    Args:
        df: Its runs.
        proba_by_model: Class probabilities of each model, in the order of df.
        group_sizes: Number of runs of each group, for run_segments.

    Returns:
        The segment_table of run_segments, and two more segments:
          resort: every resort (resort_names) with at least MIN_RESORT_RUNS of these runs.
          all runs: "every run counts the same" is the usual result, and "every group counts the same" the mean over the
            results of the groups, where a large group has no more weight than a small one. A group for which a figure
            does not exist is left out of its mean.
    """
    resorts = resort_names(df)
    large = resorts.where(resorts.groupby(resorts).transform("size") >= mc.MIN_RESORT_RUNS)
    whole = segment_table(df, proba_by_model, {"all runs": pd.Series("every run counts the same", index=df.index)}, min_runs=1)
    by_group = segment_table(df, proba_by_model, {"all runs": df["group_id"]}, min_runs=1).groupby("model")
    averaged = whole.drop(columns=list(SEGMENT_FIGURES)).assign(value="every group counts the same")
    averaged = averaged.join(by_group[list(SEGMENT_FIGURES)].mean(), on="model")
    return pd.concat([whole, averaged, segment_table(df, proba_by_model, run_segments(df, group_sizes)),
                      segment_table(df, proba_by_model, {"resort": large}, mc.MIN_RESORT_RUNS)], ignore_index=True)


# ---------------------------------------------------------------- resorts, groups and merged ratings

def intraclass_correlation(values: np.ndarray, units: np.ndarray) -> float:
    """Find how much of the variation of a figure lies between units and not within them.

    Args:
        values: The figure for each run.
        units: The unit, such as the resort, of each run.

    Returns:
        The one-way intraclass correlation, from the analysis of variance: 1 when all runs of a unit have the same value, about
        0 when units differ no more than chance makes them (it can be a little below). NaN when there is one unit only,
        no unit has two runs, or all values are equal.
    """
    by_unit = [own.to_numpy() for _, own in pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(units))]
    sizes, n = np.array([len(own) for own in by_unit]), len(values)
    if not 1 < len(sizes) < n:
        return math.nan
    f = f_oneway(*by_unit).statistic            # mean square between units / mean square within; NaN if all values are equal
    if np.isinf(f):
        return 1.0                              # all runs of a unit have the same value
    typical_size = (n - (sizes ** 2).sum() / n) / (len(sizes) - 1)      # the mean size, corrected for unequal ones
    return float((f - 1) / (f - 1 + typical_size))      # (between - within) / (between + (typical_size - 1) * within)


def group_bias(df: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    """See whether some resorts rate their runs harder or easier than the model does.

    Args:
        df: The runs, with y, resort and group_id.
        score: Expected score of each run.

    Returns:
        One row per resort (unit, see resort_names), those that rate easiest first: group_id, n (runs) and mean_residual (mean
        of rating less score: above 0, the resort rates its runs harder than the model). attrs["icc"] is the
        intraclass_correlation of the residuals: the share of the model's misses that the runs of a resort have in common. That
        is the resort's way of rating, or something about the resort that the predictors miss, such as coarse heights or a
        resort of which only half is mapped. The figure can't tell these apart.
    """
    runs = pd.DataFrame({"unit": resort_names(df).to_numpy(), "group_id": df["group_id"].to_numpy(),
                         "residual": df["y"].to_numpy() - score})
    table = runs.groupby("unit", as_index=False).agg(group_id=("group_id", "first"), n=("residual", "size"),
                                                     mean_residual=("residual", "mean"))
    table = table.sort_values(["mean_residual", "unit"], ignore_index=True)
    table.attrs["icc"] = intraclass_correlation(runs["residual"].to_numpy(), runs["unit"].to_numpy())
    return table


def largest_group_effect(df: pd.DataFrame, proba_by_model: dict[str, np.ndarray]) -> dict:
    """See how much the results depend on the largest group of runs.

    Args:
        df: The runs of a test set, with y and group_id.
        proba_by_model: Class probabilities of each model, in the order of df.

    Returns:
        group_id, n (its runs) and share (of all runs of df) of the largest group, and for each model the headline metrics
        with and without it.
    """
    sizes, y = df["group_id"].value_counts(), df["y"].to_numpy(int)
    rest = (df["group_id"] != sizes.index[0]).to_numpy()
    effects = {name: {"with": mm.headline_metrics(y, proba), "without": mm.headline_metrics(y[rest], proba[rest])}
               for name, proba in proba_by_model.items()}
    return {"group_id": sizes.index[0], "n": int(sizes.iloc[0]), "share": float(sizes.iloc[0] / len(df))} | effects


def merge_check(df: pd.DataFrame, score: np.ndarray) -> dict[str, dict]:
    """See whether the model can tell apart the two OSM ratings that were merged into one class.

    Args:
        df: The runs, with y6 (the position of the rating in TARGET6_ORDER).
        score: Expected score of each run.

    Returns:
        For novice_vs_easy (class 0) and expert_vs_extreme (class 3): auc (how often a run with the harder of the two ratings
        has the higher score: 0.5 is chance; missing when one of the two does not occur) and the number of runs of each,
        n_<rating>.
    """
    y6, checks = df["y6"].to_numpy(), {}
    for level, (easier, harder) in enumerate(itertools.pairwise(mc.TARGET6_ORDER)):
        if mc.TARGET_MAP[easier] != mc.TARGET_MAP[harder]:
            continue
        own = np.isin(y6, (level, level + 1))
        checks[f"{easier}_vs_{harder}"] = {"auc": (mm.gini(y6[own] == level + 1, score[own]) + 1) / 2,
                                           f"n_{easier}": int((y6 == level).sum()), f"n_{harder}": int((y6 == level + 1).sum())}
    return checks


# ---------------------------------------------------------------- drift

def category_psi(expected: pd.Series, actual: pd.Series) -> float:
    """The PSI of a figure that is a text: every category is a bin (model_metrics.psi_of_shares).

    Args:
        expected: The reference values, none missing.
        actual: The values to compare with them, none missing.

    Returns:
        The PSI. NaN when either is empty.
    """
    if expected.empty or actual.empty:
        return math.nan
    before, after = (values.value_counts(normalize=True) for values in (expected, actual))
    categories = before.index.union(after.index)
    return mm.psi_of_shares(before.reindex(categories, fill_value=0), after.reindex(categories, fill_value=0))


def predictor_drift(development: pd.DataFrame, test: pd.DataFrame, spec: dict) -> list[dict]:
    """Compare the distribution of every final predictor in a test set with that in the development runs.

    Args:
        development: The development runs, the reference.
        test: The runs of the test set.
        spec: The predictor lists (feature_spec.json).

    Returns:
        One dict per predictor of any list: variable, lists (the lists that have it), psi (of the runs that have a value),
        and missing_development and missing_out (the share of the runs that have none).
    """
    lists = {name: spec[name] for name in dict.fromkeys(mc.FAMILY_LISTS.values())}
    rows = []
    for variable in dict.fromkeys(itertools.chain.from_iterable(entry["columns"] for entry in lists.values())):
        users = [name for name, entry in lists.items() if variable in entry["columns"]]
        before, after = (runs[variable].dropna() for runs in (development, test))
        measure = category_psi if variable in lists[users[0]]["categorical"] else mm.psi
        rows.append({"variable": variable, "lists": users, "psi": measure(before, after),
                     "missing_development": development[variable].isna().mean(), "missing_out": test[variable].isna().mean()})
    return rows


def split_score_only(all_runs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Take the runs that have a prediction but no rating on the scale.

    Args:
        all_runs: The table of predictions_all_runs.csv, or some of its rows, with the column difficulty_raw.

    Returns:
        The rows of the runs that are unlabelled (without a rating, or with one nobody knows) and of the freeride ones.
    """
    runs = all_runs[all_runs["status"] == "score_only"]
    off_scale = runs["difficulty_raw"].map(lambda raw: mc.normalize_label(raw)[0]).isin(mc.SCORE_ONLY_LABELS)
    return {"unlabelled": runs[~off_scale], "freeride": runs[off_scale]}


def stability_tables(dev_oof: pd.DataFrame, test: pd.DataFrame, score_only: pd.DataFrame, frame: pd.DataFrame, spec: dict,
                     development: dict) -> dict:
    """See whether the models do as well, and see the same kind of runs, on the test runs as in development.

    Args:
        dev_oof: The table of oof_predictions.csv.
        test: The table of test_predictions.csv.
        score_only: The rows of predictions_all_runs.csv of the runs without a rating, with difficulty_raw.
        frame: The runs, with test_set (load_runs).
        spec: The predictor lists.
        development: The content of development.json, for train_metrics.

    Returns:
        A dict with two keys:
          stability: for each model and headline metric the value on the runs it was fitted on (train), on the development
            runs out of fold (oof), and on the two test sets (out, in).
          psi: scores holds for each candidate the PSI of its expected score. The reference is the out-of-fold scores of the
            development runs, compared with those of out, in, unlabelled and freeride. us_vs_canada and fine_vs_coarse_dem
            compare the development runs among themselves, with those in the US, or on fine heights, as the reference.
            predictors is the predictor_drift of the out-of-resort test set.
    """
    results = {"oof": dev_oof} | {name: test[test["test_set"] == name] for name in mc.TEST_SETS.values()}
    figures = {model: {"train": development["train_metrics"][model]} for model in tm.MODEL_NAMES}
    for source, rows in results.items():
        for model, own in rows.groupby("model"):
            figures[model][source] = mm.headline_metrics(own["y"].to_numpy(int), own[PROBA].to_numpy())
    stability = {model: {metric: {source: found[metric] for source, found in by_source.items()} for metric in mm.HEADLINE_METRICS}
                 for model, by_source in figures.items()}

    facts, others, scores = frame.set_index("osm_key"), split_score_only(score_only), {}
    for name in CANDIDATES:
        own = {source: rows[rows["model"] == name] for source, rows in results.items()}
        score = {source: mm.expected_score(rows[PROBA].to_numpy()) for source, rows in own.items()}
        score |= {kind: rows[f"{name}_score"].to_numpy() for kind, rows in others.items()}
        dev, reference = facts.loc[own["oof"]["osm_key"]], score.pop("oof")
        abroad, coarse = (dev["country"] != "US").to_numpy(), (dev["dem_coarse"] == 1).to_numpy()
        scores[name] = {kind: mm.psi(reference, values) for kind, values in score.items()} | {
            "us_vs_canada": mm.psi(reference[~abroad], reference[abroad]),
            "fine_vs_coarse_dem": mm.psi(reference[~coarse], reference[coarse])}
    rated = frame[frame["status"] == "model"]
    drift = predictor_drift(rated[rated["test_set"] == ""], rated[rated["test_set"] == "out"], spec)
    return {"stability": stability, "psi": {"scores": scores, "predictors": drift}}


def score_only_summary(all_runs: pd.DataFrame, dev_oof: pd.DataFrame, development: dict) -> dict:
    """Describe what the candidates say about the runs without a rating on the scale.

    Nobody knows whether these predictions are right. They can only be compared with those of the development runs.

    Args:
        all_runs: The table of predictions_all_runs.csv, with difficulty_raw.
        dev_oof: The table of oof_predictions.csv.
        development: The content of development.json, for covariate_shift_auc.

    Returns:
        covariate_shift_auc: how well a model can tell rated from unrated runs by their predictors (0.5: not at all).
        n: number of runs of development, unlabelled and freeride.
        candidates: for each candidate and each of these three, class_shares (share of the runs predicted in each class),
          mean_score and, but for development, psi (of the score, with development as the reference).
    """
    kinds, candidates = split_score_only(all_runs), {}
    for name in CANDIDATES:
        proba = dev_oof.loc[dev_oof["model"] == name, PROBA].to_numpy()
        predicted = {"development": pd.DataFrame({"class": mm.hard_class(proba), "score": mm.expected_score(proba)})}
        predicted |= {kind: rows[[f"{name}_class", f"{name}_score"]].set_axis(["class", "score"], axis=1)
                      for kind, rows in kinds.items()}
        reference = predicted["development"]["score"].to_numpy()
        candidates[name] = {
            kind: {"class_shares": [float((rows["class"] == k).mean()) for k in range(len(mc.CLASS_NAMES))],
                   "mean_score": float(rows["score"].mean())}
            | ({} if kind == "development" else {"psi": mm.psi(reference, rows["score"].to_numpy())})
            for kind, rows in predicted.items()}
    counts = {"development": dev_oof["osm_key"].nunique()} | {kind: len(rows) for kind, rows in kinds.items()}
    return {"covariate_shift_auc": development["covariate_shift_auc"], "n": counts, "candidates": candidates}


# ---------------------------------------------------------------- what the models go by

class ExpectedScore(RegressorMixin, BaseEstimator):
    """A saved model as a regressor that predicts the expected score, which is what partial_dependence works with.

    Args:
        saved: What the file of the model holds (load_models).
    """

    def __init__(self, saved: dict):
        self.saved = saved

    def __sklearn_is_fitted__(self) -> bool:
        """The model was fitted before it was saved."""
        return True

    def fit(self, X, y) -> ExpectedScore:
        """Do nothing. scikit-learn asks for this method, but never calls it here."""
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Expected score of each run, after the model's temperature."""
        return mm.expected_score(tm.with_temperature(tm.class_probabilities(self.saved["model"], X), self.saved["temperature"]))


def coefficients(saved: dict, test: pd.DataFrame, entry: dict, fit_groups: pd.Series) -> dict:
    """Table of the coefficients of the benchmark.

    Args:
        saved: What its file holds. Its family is F1 or F2.
        test: Test runs, over which mean_effect is averaged.
        entry: Its predictor list.
        fit_groups: Group of each run it was fitted on, in the order they were given to it.

    Returns:
        family and rows, one dict per column of the design matrix: column, variable (the predictor it was made from) and
          for F1 those of OrderedLogit.summary_frame (coef, se_cluster, z, p, odds_ratio), and
          for F2 coef_0..coef_3, one per class, and mean_effect: by how much the expected class of the test runs rises on
            average for a small rise of the column, per unit. The coefficients of F2 mean little one by one, because only
            their differences between classes count. It has no standard errors, because of its penalty.
        F1 also has thresholds, its cuts between the classes, and F2 intercepts, one per class. Numeric columns are
        standardized, so their unit is one standard deviation.
    """
    model, last = saved["model"], saved["model"][-1]
    if saved["family"] == "F1":
        table, extra = last.summary_frame(fit_groups), {"thresholds": last.thresholds_.tolist()}
    else:
        design = model[:-1].transform(test)
        proba = tm.with_temperature(last.predict_proba(design), saved["temperature"])
        off_mean = last.classes_ - (proba @ last.classes_)[:, None]     # how far each class lies above the expected one
        table = pd.DataFrame(last.coef_.T, index=list(design), columns=[f"coef_{k:g}" for k in last.classes_])
        table["mean_effect"] = ((proba * off_mean) @ last.coef_).mean(axis=0) / (saved["temperature"] or 1)
        extra = {"intercepts": last.intercept_.tolist()}
    table.insert(0, "variable", [tm.predictor_of(column, entry["columns"]) for column in table.index])
    return {"family": saved["family"], "rows": tm.records(table.rename_axis("column").reset_index())} | extra


def importance(saved: dict, test: pd.DataFrame) -> list[dict]:
    """Measure how much worse a model does when the values of one predictor are shuffled among the test runs.

    Predictors that say nearly the same can stand in for each other, so each of them looks less important than it is.

    Args:
        saved: What the file of the model holds.
        test: The test runs.

    Returns:
        One dict per predictor, the most important first: variable, importance (rise of the RPS, mean over PERMUTATION_REPEATS
        shuffles) and sd (its standard deviation over them).
    """
    def score(model, X: pd.DataFrame, y: np.ndarray) -> float:
        """Minus the RPS after the model's temperature: for scikit-learn higher must be better."""
        return -mm.rps(y, tm.with_temperature(tm.class_probabilities(model, X), saved["temperature"]))

    found = permutation_importance(saved["model"], test[saved["columns"]], test["y"].to_numpy(int), scoring=score,
                                   n_repeats=mc.PERMUTATION_REPEATS, random_state=mc.SEED)
    table = pd.DataFrame({"variable": saved["columns"], "importance": found.importances_mean, "sd": found.importances_std})
    return tm.records(table.sort_values("importance", ascending=False, kind="stable"))


def partial_dependence_curves(saved: dict, test: pd.DataFrame, variables: list[str], categorical: list[str]) -> list[dict]:
    """Find the mean expected score of the test runs if all had the same value of a predictor.

    Args:
        saved: What the file of the model holds.
        test: The test runs.
        variables: The predictors to look at.
        categorical: The predictors that are texts.

    Returns:
        One dict per variable: variable, x (the values tried, rising: values that occur in the test runs, all of them
        when they are at most PARTIAL_DEPENDENCE_POINTS) and score (the mean expected score at each).
    """
    numbers = [column for column in saved["columns"] if column not in categorical]
    X, curves = test[saved["columns"]].astype(dict.fromkeys(numbers, float)), []
    for variable in variables:
        values = X[variable].dropna()
        x = np.unique(values)
        if len(x) > mc.PARTIAL_DEPENDENCE_POINTS and variable in numbers:
            # scikit-learn's own choice fails when most runs have the same value, or some have none.
            low, high = (p / 100 for p in mc.PARTIAL_DEPENDENCE_PERCENTILES)
            x = np.unique(np.quantile(values, np.linspace(low, high, mc.PARTIAL_DEPENDENCE_POINTS), method="nearest"))
        found = partial_dependence(ExpectedScore(saved), X, [variable], custom_values={variable: x},
                                   categorical_features=[c for c in saved["columns"] if c in categorical] or None)
        curves.append({"variable": variable, "x": x.tolist(), "score": found["average"][0].tolist()})
    return curves


def contributions(saved: dict, test: pd.DataFrame) -> list[dict]:
    """Average how much each predictor moves the predictions of an XGBoost model, up or down.

    Args:
        saved: What the file of the model holds. Its family is F4 or F5.
        test: The test runs.

    Returns:
        One dict per predictor, the largest mean first: variable, one figure per output of the model and their mean. A figure is
        the mean size over the runs of the predictor's contribution (SHAP value) to the output before it becomes a
        probability. The outputs are class_0..class_3 for F4 and harder_than_0..harder_than_2 (one model per threshold) for F5.
    """
    model, boosted = saved["model"], saved["model"][-1].estimator_
    design = model[:-1].transform(test)
    data = xgb.DMatrix(design, nthread=1)
    if isinstance(boosted, om.CumulativeOrdinalClassifier):
        parts = {f"harder_than_{k:g}": single.get_booster().predict(data, pred_contribs=True)
                 for k, single in zip(boosted.classes_, boosted.estimators_)}
    else:
        by_class = boosted.get_booster().predict(data, pred_contribs=True)
        parts = {f"class_{k:g}": by_class[:, i] for i, k in enumerate(boosted.classes_)}
    # The last column is the bias, which is the same for every run.
    table = pd.DataFrame({name: np.abs(part[:, :-1]).mean(axis=0) for name, part in parts.items()}, index=list(design))
    table["mean"] = table.astype(float).mean(axis=1)
    return tm.records(table.sort_values("mean", ascending=False, kind="stable").rename_axis("variable").reset_index())


def interpretation(models: dict[str, dict], test: pd.DataFrame, spec: dict, fit_groups: pd.Series, jobs: int = 1) -> dict:
    """See what the candidates go by.

    Args:
        models: What load_models returned.
        test: The runs of the out-of-resort test set.
        spec: The predictor lists.
        fit_groups: Group of each run the candidates were fitted on, in the order of the file.
        jobs: Number of candidates that are worked on at the same time, on threads.

    Returns:
        coefficients: those of the benchmark, candidate_1 (see the function of this name).
        importance: of the predictors of each candidate (importance).
        partial_dependence: the curves of the PARTIAL_DEPENDENCE_PREDICTORS most important predictors of each candidate
          (partial_dependence_curves).
        contributions: for the candidates that are XGBoost models only (contributions).
    """
    def look_at(saved: dict) -> tuple[list[dict], list[dict]]:
        """The importance of a model's predictors, and the curves of the first ones."""
        ranked = importance(saved, test)
        first = [row["variable"] for row in ranked[:mc.PARTIAL_DEPENDENCE_PREDICTORS]]
        return ranked, partial_dependence_curves(saved, test, first, spec[mc.FAMILY_LISTS[saved["family"]]]["categorical"])

    chosen = {name: models[name] for name in CANDIDATES}
    found = dict(zip(chosen, Parallel(n_jobs=jobs, prefer="threads")(delayed(look_at)(saved) for saved in chosen.values())))
    benchmark = chosen[CANDIDATES[0]]
    return {"coefficients": coefficients(benchmark, test, spec[mc.FAMILY_LISTS[benchmark["family"]]], fit_groups),
            "importance": {name: ranked for name, (ranked, _) in found.items()},
            "partial_dependence": {name: curves for name, (_, curves) in found.items()},
            "contributions": {name: contributions(saved, test) for name, saved in chosen.items()
                              if saved["family"] in ("F4", "F5")}}


# ---------------------------------------------------------------- refits on other runs

def without_constants(family: str, spec: dict, runs: pd.DataFrame) -> tuple[dict, list[str]]:
    """Leave out the predictors that have the same value for all runs a model is to be fitted on.

    An ordered logit can't be fitted with such a column, and no model can learn from it.

    Args:
        family: Family of the model.
        spec: The predictor lists.
        runs: The runs to fit on.

    Returns:
        A (spec, left_out) tuple: the lists, without these predictors in the family's own one, and their names.
    """
    name = mc.FAMILY_LISTS[family]
    # Looked for after the model has prepared the columns: a cap or "above 0 or not" can make one constant too.
    design = om.build_model(family, {}, spec, n_trees=1)[:-1].fit_transform(runs)
    varies = {tm.predictor_of(column, spec[name]["columns"]) for column in design if design[column].nunique(dropna=False) > 1}
    left_out = [column for column in spec[name]["columns"] if column not in varies]
    return spec | {name: {key: [c for c in columns if c not in left_out] for key, columns in spec[name].items()}}, left_out


def is_setting_error(error: ValueError) -> bool:
    """Tell whether a fit failed because a setting is of the wrong kind, such as 3.0 or a text for a whole number.

    That is a mistake in the code. Any other ValueError is about the runs: they allow no fit.

    Args:
        error: What the fit raised.

    Returns:
        True for scikit-learn's error for a setting, which is a TypeError too, and for that of XGBoost, which only its text
        tells from others.
    """
    return isinstance(error, TypeError) or any(text in str(error) for text in XGBOOST_SETTING_ERRORS)


def refit(candidate: dict, spec: dict, train: pd.DataFrame, tests: dict[str, pd.DataFrame],
          six_level: bool = False) -> list[dict]:
    """Fit a frozen configuration on other runs, and measure it.

    Args:
        candidate: An entry of the candidates in candidates.json. Its settings, tree counts and temperature are kept.
        spec: The predictor lists.
        train: The runs to fit on.
        tests: The runs to measure it on, by test_set.
        six_level: Whether to predict the six OSM ratings (y6) and not the four classes. F5 then grows the median of its three
            tree counts at all five thresholds, and no temperature is applied, because it was found for four classes.

    Returns:
        One dict per entry of tests, with the columns of SENSITIVITY_COLUMNS but for check, fit and left_out. When the runs
        allow no fit, or an ordered logit does not settle, the metrics are missing, note says why, and so does a warning in the
        log.

    Raises:
        TypeError: There is a mistake in the code, such as a setting that the model does not have.
        ValueError: A setting of the candidate is of the wrong kind (is_setting_error), which is a mistake in the code too.
    """
    target, levels = ("y6", len(mc.TARGET6_ORDER)) if six_level else ("y", len(mc.CLASS_NAMES))
    trees, temperature = candidate["n_trees"], None if six_level else candidate["temperature"]
    if six_level and isinstance(trees, list):
        trees = int(np.median(trees))
    spec, constant = without_constants(candidate["family"], spec, train)
    model, note = om.build_model(candidate["family"], candidate["params"], spec, n_trees=trees), ""
    try:
        om.fit_model(model, train, train[target].astype(int), train["group_id"])
    except ValueError as error:
        if is_setting_error(error):
            raise
        model, note = None, f"the fit failed: {error}"
    if model is not None and not tm.has_converged(model):
        note = "the search for the coefficients did not converge"
        if isinstance(model[-1], om.OrderedLogit):              # as in the cross-validation; F2 is only a little off
            model = None
    if model is None:
        log.warning("candidate_%d (%s) could not be fitted again on %d other runs: %s", candidate["slot"], candidate["family"],
                    len(train), note)

    rows, left_out = [], ";".join(constant)
    for test_set, runs in tests.items():
        metrics = dict.fromkeys(mm.HEADLINE_METRICS, math.nan)
        if model is not None and len(runs):
            proba = np.zeros((len(runs), levels))
            proba[:, model.classes_.astype(int)] = model.predict_proba(runs)
            metrics = mm.headline_metrics(runs[target].to_numpy(int), tm.with_temperature(proba, temperature))
        rows.append({"test_set": test_set, "model": f"candidate_{candidate['slot']}", "family": candidate["family"],
                     "n_train": len(train), "n_test": len(runs)} | metrics | {"constant_predictors": left_out, "note": note})
    return rows


def frozen_figures(candidate: dict, all_runs: pd.DataFrame, n_train: int, tests: dict[str, pd.DataFrame]) -> list[dict]:
    """Measure a frozen candidate on the runs of a refit, from the predictions it gave them. Nothing is fitted or scored.

    Args:
        candidate: An entry of the candidates in candidates.json.
        all_runs: The table of predictions_all_runs.csv, by osm_key.
        n_train: Number of runs the frozen candidate was fitted on. Out-of-fold predictions in all_runs come from models
            fitted on fewer (see leave_band_out in sensitivity).
        tests: The runs to measure it on, by test_set: those of refit.

    Returns:
        One dict per entry of tests, with the keys of those of refit.
    """
    name, rows = f"candidate_{candidate['slot']}", []
    for test_set, runs in tests.items():
        proba = all_runs.loc[runs["osm_key"], [f"{name}_{column}" for column in PROBA]].to_numpy()
        none = dict.fromkeys(mm.HEADLINE_METRICS, math.nan)
        metrics = mm.headline_metrics(runs["y"].to_numpy(int), proba) if len(runs) else none
        rows.append({"test_set": test_set, "model": name, "family": candidate["family"], "n_train": n_train, "n_test": len(runs)}
                    | metrics | {"constant_predictors": "", "note": ""})
    return rows


def sensitivity(frozen: dict, frame: pd.DataFrame, spec: dict, all_runs: pd.DataFrame, jobs: int) -> pd.DataFrame:
    """Fit the three frozen configurations again on other runs, to see how much the results depend on them.

    Nothing is chosen here. Run it only once the test runs are scored, because leave_band_out fits on them too.

    Args:
        frozen: The content of candidates.json.
        frame: The runs, with test_set (load_runs).
        spec: The predictor lists.
        all_runs: The table of predictions_all_runs.csv.
        jobs: Number of fits at the same time, on threads.

    Returns:
        The table of sensitivity.csv, two rows per check, candidate and test set, told apart by fit: "refit" is the
        configuration fitted again, and "frozen" the candidate as it was frozen, measured on the same runs (frozen_figures).
        So a difference between the two comes from the fit, while one between a check and the results on all test runs can
        also come from the kind of run. Each check but the last fits on the development runs that qualify and measures on
        those of each test set that do:
          lines_only: runs mapped as a line. It shows what learning from the run areas as well does to the predictions for
            lines, and no more about the areas: the settings, tree counts and temperatures were chosen with them, the
            predictors of block G still count them, and the difference has no interval.
          fine_dem_only: runs without any heights from 10 m or 30 m data.
          no_label_conflict: runs whose merged pieces agree on the rating.
          no_short_flat: runs that are neither very_short nor flat.
          min_length_100: runs of at least SENSITIVITY_MIN_LENGTH_M.
          six_level: all runs, with the six OSM ratings as the classes. The frozen row has the four classes of the
            candidate, so here the two are on different scales.
          leave_band_out: development and test runs together (test_set "pooled"), fitted on three longitude bands and
            measured on the fourth, named in left_out. The frozen row takes the out-of-fold predictions of its development
            runs. Its n_train counts all development runs, as in the other frozen rows, but the models behind these
            predictions were fitted without the fold of the run, on about 1 - 1 / N_FOLDS of them.
        constant_predictors were left out of the fit (without_constants). note says why figures are missing.
    """
    rated = frame[frame["status"] == "model"]
    qualify = {"lines_only": rated["is_area"] == 0,
               "fine_dem_only": rated["dem_coarse"] == 0,
               "no_label_conflict": rated["label_conflict"] == 0,
               "no_short_flat": (rated["very_short"] == 0) & (rated["flat"] == 0),
               f"min_length_{mc.SENSITIVITY_MIN_LENGTH_M}": rated["length_m"] >= mc.SENSITIVITY_MIN_LENGTH_M,
               "six_level": pd.Series(True, index=rated.index)}
    fits = []                   # (check, left_out, runs to fit on, runs to measure on) of each refit
    for check, good in qualify.items():
        own = {name: rated[good & (rated["test_set"] == name)] for name in ("", *mc.TEST_SETS.values())}
        fits.append((check, "", own.pop(""), own))
    band = bands(rated["lon"], "longitude_band")
    for name in band.cat.categories:
        fits.append(("leave_band_out", name, rated[band != name], {"pooled": rated[band == name]}))
    tasks = [(fit, candidate) for fit in fits for candidate in frozen["candidates"]]
    found = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(refit)(candidate, spec, train, tests, check == "six_level") for (check, _, train, tests), candidate in tasks)
    n_train, by_key, rows = int((rated["test_set"] == "").sum()), all_runs.set_index("osm_key"), []
    for ((check, left_out, _, tests), candidate), refitted in zip(tasks, found):
        for fit, own in (("refit", refitted), ("frozen", frozen_figures(candidate, by_key, n_train, tests))):
            rows += [{"check": check, "fit": fit, "left_out": left_out} | row for row in own]
    return pd.DataFrame(rows, columns=SENSITIVITY_COLUMNS)


# ---------------------------------------------------------------- the runs with the largest errors

def error_rows(df: pd.DataFrame, proba: np.ndarray, top: int = mc.TOP_ERRORS) -> list[dict]:
    """List the runs whose rating is furthest from the prediction, to look them up on the OSM website.

    Args:
        df: Rated runs, none predicted by a model that was fitted on it. prediction_type and test_set are listed too if
            df has them.
        proba: Class probabilities, in the order of df.
        top: Most runs to list.

    Returns:
        The rows of difficulty_model_errors.csv, largest error first: the run, mapped_as ("line" or "area"), its rating in OSM,
        its class (rated), the most probable class (predicted), score, error (class less score: above 0, it is rated harder
        than predicted), abs_error, some facts about the run, and links: osm_link, member_links (all OSM objects it was merged
        from) and map_link.
    """
    score, names, y = mm.expected_score(proba), np.array(mc.CLASS_NAMES), df["y"].to_numpy(int)
    given = [column for column in ("prediction_type", "test_set") if column in df]
    figures = ["length_m", "vertical_m", "slope_p90_deg", "steepest_100m_deg"]
    table = pd.concat([
        df[["osm_key", "name", "resort", "mapped_as", "difficulty_raw"]].rename(columns={"difficulty_raw": "rating"}),
        pd.DataFrame({"rated": names[y], "predicted": names[mm.hard_class(proba)], "score": score, "error": y - score,
                      "abs_error": np.abs(y - score)}, index=df.index),
        df[[*given, "label_conflict", *figures, "merged_ids", "map_link"]]], axis=1).nlargest(top, "abs_error")
    members = [ids.split(";") if isinstance(ids, str) else [] for ids in table.pop("merged_ids")]
    table = table.assign(osm_link=table["osm_key"].map(clean_dataset.osm_page), map_link=table.pop("map_link"),
                         member_links=[" ".join(map(clean_dataset.osm_page, keys)) for keys in members])
    return tm.records(table.round(dict.fromkeys(["score", "error", "abs_error", *figures], 3)))


# Template of difficulty_model_errors.html. write_errors replaces __DATA__ with {"meta": text, "rows": error_rows} as JSON.
ERRORS_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Difficulty model: largest errors</title>
<style>
:root{--bg:#fff;--fg:#1d1d1f;--muted:#6e6e73;--line:#e5e5ea;--accent:#0a66c2}
@media (prefers-color-scheme:dark){:root{--bg:#1c1c1e;--fg:#f2f2f7;--muted:#a1a1a6;--line:#3a3a3c;--accent:#64a8ff}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,sans-serif}
header{padding:16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg)}
h1{font-size:18px;margin:0 0 8px} .meta{color:var(--muted);font-size:12px}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
input,select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;max-width:100%}
input,select{background:var(--bg);color:var(--fg)}
input{flex:1;min-width:200px}
main{padding:0 16px 32px;overflow-x:auto}
table{border-collapse:collapse;width:100%;margin-top:8px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted)}
.number{text-align:right;font-variant-numeric:tabular-nums}
a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
</style></head><body>
<header><h1>Runs whose rating is furthest from the prediction</h1><div class="meta" id="meta"></div>
<div class="controls"><select id="side"><option value="">Rated harder or easier than predicted</option>
<option value="harder">Rated harder than predicted</option><option value="easier">Rated easier than predicted</option></select>
<input id="q" type="search" placeholder="Filter by name, resort, OSM id, rating..."></div>
<div class="meta" id="count"></div></header>
<main><table><thead><tr><th>Name</th><th>Resort</th><th>Run</th><th>Mapped as</th><th>Map</th><th>Rating in OSM</th>
<th>Predicted</th><th class="number">Score (0 to 3)</th><th class="number">Error</th><th class="number">Length, m</th>
<th class="number">Vertical, m</th><th class="number">90th percentile of slope</th><th>Merged from</th></tr></thead>
<tbody id="body"></tbody></table></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);const $=id=>document.getElementById(id);
$('meta').textContent=D.meta;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const link=(u,t)=>u?`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`:'';
const pages=s=>(s||'').split(' ').filter(Boolean).map(u=>link(u,u.split('/').slice(-2).join('/'))).join(' ');
const number=(v,digits,unit='')=>`<td class="number">${v==null?'':v.toFixed(digits)+unit}</td>`;
function render(){const side=$('side').value,q=$('q').value.toLowerCase();
 const rows=D.rows.filter(r=>(!side||(r.error>0)===(side==='harder'))&&(!q||JSON.stringify(r).toLowerCase().includes(q)));
 $('body').innerHTML=rows.map(r=>`<tr><td>${esc(r.name)}</td><td>${esc(r.resort)}</td><td>${link(r.osm_link,r.osm_key)}</td>
 <td>${esc(r.mapped_as)}</td><td>${link(r.map_link,'map')}</td><td>${esc(r.rating)}</td><td>${esc(r.predicted)}</td>
 ${number(r.score,2)}${number(r.error,2)}
 ${number(r.length_m,0)}${number(r.vertical_m,0)}${number(r.slope_p90_deg,1,'°')}
 <td>${pages(r.member_links)}</td></tr>`).join('');
 $('count').textContent=`${rows.length.toLocaleString()} of ${D.rows.length.toLocaleString()} runs`;}
for(const id of ['side','q'])$(id).oninput=render;render();
</script></body></html>
"""


def write_errors(folder: Path, rows: list[dict], meta: str) -> None:
    """Write difficulty_model_errors.csv and .html.

    Args:
        folder: The model folder.
        rows: What error_rows returned.
        meta: What the top of the page says about them.
    """
    write_csv(folder / f"{ERRORS_NAME}.csv", rows)
    data, path = json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False), folder / f"{ERRORS_NAME}.html"
    tmp_path(path).write_text(ERRORS_HTML.replace("__DATA__", data.replace("</", "<\\/")), encoding="utf-8")
    finish(tmp_path(path), path)


# ---------------------------------------------------------------- all further analyses together

def analyse(predictions: pd.DataFrame, all_runs: pd.DataFrame, oof: pd.DataFrame, runs: pd.DataFrame, models: dict[str, dict],
            frozen: dict, spec: dict, development: dict, jobs: int) -> tuple[dict, pd.DataFrame, pd.DataFrame, list[dict]]:
    """Look closer at the results: where the models do well, what they go by, and what the results depend on.

    Args:
        predictions: The table of test_predictions.csv.
        all_runs: The table of predictions_all_runs.csv.
        oof: The table of oof_predictions.csv.
        runs: The runs, with test_set (load_runs).
        models: What load_models returned.
        frozen: The content of candidates.json.
        spec: The content of feature_spec.json.
        development: The content of development.json.
        jobs: Number of parallel threads.

    Returns:
        A (metrics, segments, refits, errors) tuple. segments and refits are the tables of segments.csv and sensitivity.csv, and
        errors the rows of difficulty_model_errors.csv, with the predictions of the recommended candidate. metrics holds these
        keys of metrics.json, ready for JSON:
          stability, psi: see stability_tables.
          interpretation: see there.
          group_bias: for each candidate icc and rows (group_bias).
          merge_check: for each candidate (merge_check).
          largest_group_effect: see there; all models.
          score_only: see score_only_summary.
          notes: NOTES, with what to know about sensitivity.csv.
        interpretation, group_bias, merge_check, largest_group_effect and the predictors of psi are about the out-of-resort
        test set only. refits is empty when the settings are not those of the freeze: a refit would use the present ones, and say
        nothing about the frozen candidates.
    """
    by_key, group_sizes = runs.set_index("osm_key", drop=False), runs["group_id"].value_counts()
    tested, proba = {}, {}      # the runs of each test set and what every model gives them, in the same order
    for name in mc.TEST_SETS.values():
        rows = predictions[predictions["test_set"] == name]
        proba[name] = probabilities(rows, PROBA)
        tested[name] = by_key.loc[rows.loc[rows["model"] == tm.MODEL_NAMES[0], "osm_key"]].reset_index(drop=True)
    segments = pd.concat([all_segments(tested[name], proba[name], group_sizes).assign(test_set=name) for name in tested],
                         ignore_index=True)
    segments.insert(0, "test_set", segments.pop("test_set"))

    out, scores = tested["out"], {name: mm.expected_score(proba["out"][name]) for name in CANDIDATES}
    bias = {name: group_bias(out, score) for name, score in scores.items()}
    with_rating = all_runs.assign(difficulty_raw=runs["difficulty_raw"].to_numpy())
    fitted_on = (runs["status"] == "model") & (runs["test_set"] == "")
    log.info("looking at what the candidates go by")
    metrics = stability_tables(oof, predictions, with_rating[with_rating["status"] == "score_only"], runs, spec, development) | {
        "interpretation": interpretation(models, out, spec, runs.loc[fitted_on, "group_id"], jobs),
        "group_bias": {name: {"icc": table.attrs["icc"], "rows": tm.records(table)} for name, table in bias.items()},
        "merge_check": {name: merge_check(out, score) for name, score in scores.items()},
        "largest_group_effect": largest_group_effect(out, proba["out"]),
        "score_only": score_only_summary(with_rating, oof, development)}

    if other_settings(frozen):
        log.warning("model_config.py changed since the candidates were frozen, so they are not fitted again on other runs")
        refits, note = pd.DataFrame(columns=SENSITIVITY_COLUMNS), NO_REFITS
    else:
        log.info("fitting the candidates again on other runs")
        refits, note = sensitivity(frozen, runs, spec, all_runs, jobs), NOTES["sensitivity"]

    rated = (runs["status"] == "model").to_numpy()
    best = [f"candidate_{frozen['recommended']}_{column}" for column in PROBA]
    errors = error_rows(runs[rated].assign(prediction_type=all_runs.loc[rated, "prediction_type"].to_numpy()),
                        all_runs.loc[rated, best].to_numpy())
    return tm.plain(metrics | {"notes": NOTES | {"sensitivity": note}}), segments, refits, errors


# ---------------------------------------------------------------- files and checks

def rules() -> dict:
    """The settings, this script, and every module whose code changes the results."""
    return {"config_hash": mc.config_hash(),
            "code_md5": build_dataset.code_md5(__file__, *(module.__file__ for module in (mc, mm, om, tm, clean_dataset)))}


def rules_hash() -> str:
    """The md5 of rules()."""
    return hashlib.md5(json.dumps(rules(), sort_keys=True).encode()).hexdigest()


def input_signatures(folder: Path, data_path: Path) -> dict[str, dict]:
    """Signatures of the input files that candidates_md5 does not cover entirely.

    Args:
        folder: The model folder.
        data_path: difficulty_model_data.csv. The md5 covers only what the models use of it.

    Returns:
        The file_signature of the dataset and of oof_predictions.csv, by the name of the file without ending.
    """
    return {path.stem: file_signature(path) for path in (data_path, folder / "oof_predictions.csv")}


def is_current(folder: Path, md5: str, inputs: dict, rules_md5: str) -> bool:
    """Tell whether the results of an earlier run still hold.

    Args:
        folder: The model folder.
        md5: candidates_md5 of the frozen candidates.
        inputs: The input_signatures as they are now.
        rules_md5: rules_hash() now.

    Returns:
        True when every result file is there and metrics.json, which is written last, belongs to these
        candidates, inputs and rules.
    """
    metrics = read_json(folder / "metrics.json") or {}
    return (all((folder / name).exists() for name in RESULT_NAMES)
            and (metrics.get("candidates_md5"), metrics.get("inputs"), metrics.get("rules_hash")) == (md5, inputs, rules_md5))


def prediction_checks(predictions: pd.DataFrame, frame: pd.DataFrame) -> list[str]:
    """Check the predictions of the test runs, new ones before they are written and stored ones before they are used.

    Args:
        predictions: The table of test_predictions.csv.
        frame: The runs, with test_set (load_runs).

    Returns:
        Failure messages (empty if all is well).
    """
    fails, test = [], frame[frame["test_set"] != ""].set_index("osm_key")
    order = predictions.loc[predictions["model"] == tm.MODEL_NAMES[0], "osm_key"].tolist()
    if sorted(order) != sorted(test.index):
        fails.append("not exactly one prediction for every test run")
    odd = [name for name in tm.MODEL_NAMES if predictions.loc[predictions["model"] == name, "osm_key"].tolist() != order]
    if odd:
        fails.append(f"not the same runs in the same order for every model: {', '.join(odd)}")
    if not fails:
        facts = ["y", "test_set"]
        if (predictions[facts].to_numpy() != test.loc[predictions["osm_key"], facts].to_numpy()).any():
            fails.append("the ratings or test sets of some runs are not those of the dataset")
    bad = ~np.isclose(predictions[PROBA].sum(axis=1, skipna=False), 1)
    if bad.any():
        fails.append(f"{bad.sum():,} predictions are missing or don't add up to 1, e.g. for "
                     f"{predictions['osm_key'].iloc[bad.argmax()]}")
    return fails


def all_runs_checks(all_runs: pd.DataFrame, predictions: pd.DataFrame, models: dict[str, dict], frame: pd.DataFrame,
                    changed: bool) -> list[str]:
    """Check that the models at hand, baselines included, are those that made the predictions of the test runs.

    For every test run it compares the stored probabilities (p0.., after the temperature) of the three candidates and
    the three baselines with those that the model files and the present settings give now. Each may be off by 1e-6,
    however large it is.

    Args:
        all_runs: The table of predictions_all_runs.csv. It says what the candidates give the test runs now.
        predictions: The table of test_predictions.csv.
        models: What load_models returned, for the baselines, which are not in all_runs.
        frame: The runs, with the predictors of the baselines.
        changed: Whether model_config.py changed since the freeze (other_settings). The message then names that
            as a possible cause.

    Returns:
        Failure messages (empty if all is well): one that names the models that differ, and says what to do.
    """
    by_run, runs, odd = all_runs.set_index("osm_key"), frame.set_index("osm_key"), []
    for name in tm.MODEL_NAMES:
        own, saved = predictions[predictions["model"] == name], models[name]
        if name in CANDIDATES:
            now = by_run.loc[own["osm_key"], [f"{name}_{column}" for column in PROBA]]
        else:
            now = tm.with_temperature(tm.class_probabilities(saved["model"], runs.loc[own["osm_key"]]), saved["temperature"])
        if not np.allclose(now, own[PROBA], rtol=0, atol=1e-6):
            odd.append(name)
    if not odd:
        return []
    return [f"{PREDICTIONS_NAME} does not hold the probabilities that the models now give the test runs: {', '.join(odd)}. "
            "Restore the model files or the setting that changed."
            + (" model_config.py changed since the candidates were frozen, and a setting such as LOGIT_CLIP, which is used "
               "when a temperature is applied, can be the cause." if changed else "")]


def stop_on_failures(failures: list[str]) -> None:
    """Print the failures of the self-checks, if there are any, and stop.

    Args:
        failures: Their messages.

    Raises:
        SystemExit: There is at least one.
    """
    for failure in failures:
        print("SELF-CHECK FAILED:", failure)
    if failures:
        sys.exit("Self-checks failed; no results written.")


def write_table(table: pd.DataFrame, path: Path) -> None:
    """Write a table to a CSV file, in one go.

    Args:
        table: The table. Its index is left out.
        path: The file.
    """
    table.to_csv(tmp_path(path), index=False)
    finish(tmp_path(path), path)


def explain(frozen: dict, stored: bool, stop: str) -> None:
    """Say why nothing was done and what --final-test would do.

    Args:
        frozen: The content of candidates.json.
        stored: Whether the predictions of the frozen candidates for the test runs are saved.
        stop: Why --final-test would stop (refusal), or "" if it would not.
    """
    if stop:
        what = f"stop: {stop}"
    elif stored:
        what = "work out the results again from the stored predictions, without another look at the test runs."
        if other_settings(frozen):
            what += " It would use the settings as they are now; model_config.py changed since the candidates were frozen."
    else:
        what = ("score the three candidates and the baselines on both test sets, and put that on record in candidates.json. "
                "After that train_models.py refuses to train again, because what the test runs show must not guide the choice "
                "of models.")
    print(f"There are no up-to-date results for these candidates. The test sets were opened {len(frozen['openings'])} time(s) "
          f"so far. Nothing was scored or written now. With --final-test (and without --report) this script would {what}")


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    """Evaluate the models from the command line (options in the module docstring).

    Args:
        argv: The command-line arguments; None takes those of the process.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="work out the results again even if they are up to date")
    ap.add_argument("--report", action="store_true", help="print the summary; write nothing and never open the test sets")
    ap.add_argument("--jobs", type=int, default=mc.JOBS, help=f"number of parallel threads (default: {mc.JOBS})")
    ap.add_argument("--final-test", action="store_true", help="open the test sets, once the candidates are final")
    ap.add_argument("--quick", action="store_true",
                    help="only show that the script works, on the results of train_models.py --quick")
    args = ap.parse_args(argv)
    if args.quick and args.final_test:
        ap.error("--quick never opens the test sets, so it can't go with --final-test")
    setup_logging()

    started, data_dir = now_iso(), args.data_dir.resolve()
    folder, data_path = mc.model_dir(data_dir, args.quick), mc.model_dir(data_dir) / tm.DATA_NAME
    trained = ("candidates.json", "feature_spec.json", "development.json", "oof_predictions.csv",
               *map(tm.model_file, tm.MODEL_NAMES))
    training = f"train_models.py{' --quick' if args.quick else ''}"
    for f, step in ((data_path, "clean_dataset.py"), *((folder / name, training) for name in trained)):
        if not f.exists():
            sys.exit(f"Missing {f}. Run difficulty_model/{step} first.")
    candidates_path, predictions_path = folder / "candidates.json", folder / PREDICTIONS_NAME
    frozen, inputs, rules_md5 = read_json(candidates_path), input_signatures(folder, data_path), rules_hash()
    again = args.force and (args.quick or (args.final_test and not args.report))
    if not again and is_current(folder, frozen["candidates_md5"], inputs, rules_md5):
        log.info("the results in %s are up to date (use %s to work them out again)", folder,
                 "--force" if args.quick else "--final-test --force")
        if args.report:
            print_summary(read_json(folder / "metrics.json"))
        return
    stored = not args.quick and was_scored(frozen) and predictions_path.exists()
    stop = refusal(freeze_problem(frozen, data_path, stored) or training_problem(folder, frozen, stored), frozen, training)
    if not args.quick and (args.report or not args.final_test):
        explain(frozen, stored, stop)
        return
    if stop:                    # before the test sets are opened, so that a refusal is not counted as a look
        sys.exit(stop)

    models, runs = load_models(folder), load_runs(data_path, args.quick)
    oof = mc.read_table(folder / "oof_predictions.csv")
    if stored:
        log.info("working on from the stored predictions; the test sets are not opened again")
        if other_settings(frozen):
            log.warning("model_config.py changed since the candidates were frozen; "
                        "the results are worked out with the settings as they are now")
        predictions = mc.read_table(predictions_path)
    else:
        if not args.quick:
            opened = open_test(candidates_path, data_path)
            log.info("the test sets are opened (look number %d)", opened["test_evaluations"])
        predictions = score_models(models, runs, runs["test_set"])
    stop_on_failures(prediction_checks(predictions, runs))
    if not (stored or args.report):
        write_table(predictions, predictions_path)
        if not args.quick:
            complete_opening(candidates_path)
        predictions = mc.read_table(predictions_path)       # as a later run finds them, so that it gets the same results

    all_runs = all_runs_predictions(runs, models, oof)
    stop_on_failures(all_runs_checks(all_runs, predictions, models, runs, other_settings(frozen)))
    draws = mc.QUICK_BOOTSTRAP_DRAWS if args.quick else mc.BOOTSTRAP_DRAWS
    log.info("%d test runs scored; working out the results (%d bootstrap draws)", (runs["test_set"] != "").sum(), draws)
    metrics, bootstrap = evaluate(predictions, draws, args.jobs)
    print_summary(metrics)
    if args.report:
        return
    spec, development = (read_json(folder / name) for name in ("feature_spec.json", "development.json"))
    more, segments, refits, errors = analyse(predictions, all_runs, oof, runs, models, frozen, spec, development, args.jobs)
    for name, table in {"predictions_all_runs": all_runs, "bootstrap": bootstrap, "segments": segments,
                        "sensitivity": refits}.items():
        write_table(table, folder / f"{name}.csv")
    write_errors(folder, errors, f"The {len(errors)} largest errors of candidate {frozen['recommended']}, the recommended one, "
                                 f"among {(runs['status'] == 'model').sum():,} rated runs. No run was predicted by a model "
                                 "that was fitted on it. Either the rating in OSM or the model may be wrong.")
    write_json(folder / "metrics.json", metrics | more | {
        "bootstrap": {"draws": draws, "seeds": mc.BOOTSTRAP_SEEDS}, "candidates_md5": frozen["candidates_md5"],
        "inputs": inputs, "config_hash": mc.config_hash(), "rules_hash": rules_md5, "quick": args.quick,
        "started": started, "finished": now_iso()})
    log.info("done: results in %s", folder)


if __name__ == "__main__":
    main()
