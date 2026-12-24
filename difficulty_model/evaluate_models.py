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
    metrics.json                all results (evaluate lists them), and what they were made from

What the test runs show must not guide the choice of models, or it is no test any more. So the
candidates are frozen in candidates.json before, and open_test notes there each time the test sets
are opened. train_models.py refuses to train again from then on. The predictions are written first.
When a later step fails, or its code or settings change, the script works on from the file and does not
open the test sets again, as long as the candidates and the data are the same.

Typical usage example:

    python difficulty_model/evaluate_models.py --data-dir "/path/to/osm_data/data" --final-test

Without --final-test nothing is scored: the script says whether the results are up to date, and what
--final-test would do. It stops when the data or the models are not those that were frozen, and until
the predictions are saved also when the settings (model_config.py) are not. Saved predictions no longer
depend on the settings, so from then on the results are worked out with the present ones, whose
config_hash is noted in metrics.json. With --force the results are worked out again although they are
up to date, also without opening the test sets again. --report prints the stored results and writes
nothing. --quick shows that everything works, with the results of train_models.py --quick in
<data-dir>/model/quick/: it pretends to test on development runs that were left out there
(quick_standins), and never uses the real test sets. Its results mean nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import build_dataset  # noqa: E402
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

CANDIDATES = tuple(name for name in tm.MODEL_NAMES if name not in tm.BASELINES)     # the candidates, as every table calls them
PROBA = [f"p{k}" for k in range(len(mc.CLASS_NAMES))]           # columns of the probabilities to use
RAW_PROBA = [f"raw_{name}" for name in PROBA]                   # columns of those before the temperature
PREDICTIONS_NAME = "test_predictions.csv"                       # the predictions of the test runs, written first
TEST_SET_TITLES = {"out": "out-of-resort (resorts the models never saw)",
                   "in": "in-resort (new trails at resorts they know)"}     # what print_summary calls the test sets
NOTES = {  # what a reader of metrics.json must know about some figures
    "rps_skill": "Compared with giving every run the class shares of these very test runs. The baseline B0 gives the shares of "
                 "the development runs, so it scores slightly under 0.",
    "mcnemar": "Counts the runs as independent, but runs of one resort are alike, so these p-values are too small. The "
               "comparison to go by is paired, which draws whole groups.",
    "paired": "The models were chosen by their RPS, so its three comparisons are the ones that count. Those of the other "
              "metrics are descriptive. p_holm is corrected for the three pairs of candidates, within each metric and test set.",
}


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
        stored: Whether the predictions of the test runs are saved. Other settings are no problem then: they
            change how the results are worked out, but not the candidates or their predictions.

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


def training_problem(folder: Path, frozen: dict) -> str:
    """Find out whether the files of the model folder come from different trainings.

    That happens when a training stopped while it wrote its files, or when a file was edited or replaced.
    It must be known before the test sets are opened, because a look at them can't be taken back.

    Args:
        folder: The model folder, with the files of all models.
        frozen: The content of candidates.json.

    Returns:
        What is wrong, or "" if candidates.json, feature_spec.json, development.json and the model files
        (by their md5 in development.json) belong together.
    """
    spec, development = (read_json(folder / name) for name in ("feature_spec.json", "development.json"))
    md5 = tm.candidates_md5(frozen["candidates"], spec, frozen["config_hash"], frozen["data_signature"])
    if not md5 == frozen["candidates_md5"] == development.get("candidates_md5"):
        return f"the files in {folder} are not all from the training that froze the candidates"
    if development.get("model_md5") != tm.model_md5(folder):
        return "the model files are not those of this training"
    return ""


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

def paired_differences(bootstrap: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Compare every two models over the same bootstrap draws.

    Which groups are drawn moves the metrics of all models up or down together. The difference within
    each draw leaves that out.

    The models were chosen by their RPS, so its comparisons are the ones that count; those of the other
    metrics are descriptive. That is why Holm's correction is made within each metric: the others (of which
    mse_score and rmse_score are nearly the same test) must not make the comparisons of the RPS stricter.

    Args:
        bootstrap: The draws of one test set (model_metrics.group_bootstrap), for the models to compare.
        metrics: The metrics to compare them by.

    Returns:
        One row per metric and pair of models: a, b, metric, mean_diff (metric of a less that of b, mean
        over the draws), low and high (its 95% interval), p_value (two-sided: twice the share of the
        draws in which the difference is 0 or has the rarer sign, counting one more draw than there
        are, so it is never 0), p_holm (the same after Holm's correction for the number of pairs, within
        the metric) and distinguishable (whether the interval leaves out 0). Draws in which a metric is
        missing are skipped; if that is all of them, the figures are missing too.
    """
    by_model = {name: own.set_index("draw")[metrics] for name, own in bootstrap.groupby("model", sort=False)}
    rows = []
    for metric, (a, b) in itertools.product(metrics, itertools.combinations(by_model, 2)):
        diffs = (by_model[a][metric] - by_model[b][metric]).dropna()
        low, high = (diffs.quantile(p / 100) for p in mc.INTERVAL_PERCENTILES)
        rarer = min((diffs <= 0).sum(), (diffs >= 0).sum())
        rows.append({"a": a, "b": b, "metric": metric, "mean_diff": diffs.mean(), "low": low, "high": high,
                     "p_value": min(1.0, 2 * (rarer + 1) / (len(diffs) + 1)) if len(diffs) else math.nan,
                     "p_holm": math.nan, "distinguishable": bool(low > 0 or high < 0)})
    table = pd.DataFrame(rows)
    for _, p_values in table["p_value"].dropna().groupby(table["metric"]):
        table.loc[p_values.index, "p_holm"] = multipletests(p_values, method="holm")[1]
    return table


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
    """Print the headline metrics of every model with their 95% intervals, for both test sets.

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


# ---------------------------------------------------------------- files and checks

def rules() -> dict:
    """The settings, this script, and every module whose code changes the results."""
    return {"config_hash": mc.config_hash(),
            "code_md5": build_dataset.code_md5(__file__, *(module.__file__ for module in (mc, mm, om, tm)))}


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
    files = (PREDICTIONS_NAME, "predictions_all_runs.csv", "bootstrap.csv")
    return (all((folder / name).exists() for name in files)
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
        if not np.allclose(now, own[PROBA], atol=1e-6):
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

    data_dir = args.data_dir.resolve()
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
    stop = refusal(freeze_problem(frozen, data_path, stored) or training_problem(folder, frozen), frozen, training)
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
    write_table(all_runs, folder / "predictions_all_runs.csv")
    write_table(bootstrap, folder / "bootstrap.csv")
    write_json(folder / "metrics.json", metrics | {
        "bootstrap": {"draws": draws, "seeds": mc.BOOTSTRAP_SEEDS}, "candidates_md5": frozen["candidates_md5"],
        "inputs": inputs, "config_hash": mc.config_hash(), "rules_hash": rules_md5, "quick": args.quick, "finished": now_iso()})
    log.info("done: results in %s", folder)


if __name__ == "__main__":
    main()
