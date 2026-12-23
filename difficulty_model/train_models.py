#!/usr/bin/env python3
"""Train the run difficulty models and choose three candidates, without looking at the test runs.

So far this file holds the building blocks; the training itself and its command line follow:

    cross-validation   cv_predict, score_config
    choosing           paired_difference, one_se_pick (settings of a family), choose_candidates
                       (families) and pick_recommended (one of the three candidates)
    the test lock      data_signature, candidates_md5, check_lock, freeze
    quick mode         quick_standins

Models are compared by their ranked probability score (RPS, lower is better) on the same folds of
the development runs. "Within one SE" always means: the mean difference in RPS between two models
over those folds is at most its corrected standard error (model_metrics.nadeau_bengio_se).

The two test sets are meant to be looked at once. freeze writes the chosen candidates to
candidates.json together with a signature of the data. evaluate_models.py notes in the same file
every time it opens the test sets. From then on check_lock stops any new training, because results
seen once must not guide the next choice. Training again all the same (refreeze) is possible, but
the file keeps the history, so that it shows on the dashboard.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import clean_dataset  # noqa: E402
import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import ordinal_models as om  # noqa: E402
from common import log, now_iso, read_json, write_json  # noqa: E402

FOLD_METRICS = ("rps", "log_loss", "ar", "accuracy", "rmse_score")      # what each fold's held-out runs are scored by
CV_COLUMNS = ["family", "setting_id", "params", "stage", "repeat", "fold", *FOLD_METRICS, "fit_seconds",
              "best_iteration", "train_ar", "n_train", "n_test"]        # columns of cv_results.csv


def as_json(value: object) -> str:
    """Write settings as JSON text that is the same for equal settings.

    Args:
        value: Lists, dicts and plain values, numpy numbers included.

    Returns:
        The text, with the keys of every dict in alphabetical order.
    """
    return json.dumps(value, sort_keys=True, default=lambda number: number.item())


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


def cv_predict(model, X: pd.DataFrame, y, groups, folds: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Predict every run with a model that was fitted without the run's fold.

    A fit fails when it raises a ValueError (as scikit-learn, XGBoost and numpy do when the data
    don't allow one) or says itself that it did not converge (converged_, the ordered logits).
    The fold's predictions and figures are missing then and the reason is logged. The mean RPS of
    such a model is missing too, which is how the rules below leave it out.

    Args:
        model: A model from build_model, or any classifier. It is not changed: a copy is fitted
            for each fold.
        X: The runs, with at least the columns the model uses. Development runs only.
        y: Class of each run.
        groups: Group of each run, for the models that stop early.
        folds: Fold of each run, for one repeat. Any numbers will do; quick mode has no fold 0.

    Returns:
        A (proba, rows) tuple. proba is an (n, 4) array of class probabilities in the order of X.
        rows has one dict per fold, in rising order: fold; rps, log_loss, ar, accuracy and
        rmse_score of the held-out runs; train_ar (the accuracy ratio on the runs it was fitted
        on, which shows overfitting); fit_seconds; best_iteration (best_iteration_ of a model that
        stops early: from 0, so one less than its number of trees; a list for F5; None for other
        models); n_train and n_test (number of runs).

    Raises:
        ValueError: A run has no fold. Test runs have none.
    """
    y, groups, folds = np.asarray(y), np.asarray(groups), np.asarray(folds, dtype=float)
    if np.isnan(folds).any():
        raise ValueError(f"{np.isnan(folds).sum()} runs without a fold; only development runs have one")
    proba, rows = np.full((len(X), len(mc.CLASS_NAMES)), np.nan), []
    for fold in np.unique(folds):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        started, failure = time.perf_counter(), None
        try:
            fitted = om.fit_model(clone(model), X.iloc[train], y[train], groups[train])
            last = fitted[-1] if isinstance(fitted, Pipeline) else fitted
            if not getattr(last, "converged_", True):
                failure = "it did not converge"
        except ValueError as error:
            failure = str(error)
        seconds = time.perf_counter() - started
        if failure is None:
            proba[test] = class_probabilities(fitted, X.iloc[test])
            train_ar = mm.accuracy_ratio(y[train], mm.expected_score(class_probabilities(fitted, X.iloc[train])))
            best_iteration = getattr(last, "best_iteration_", None)
        else:
            log.warning("fold %d: %s could not be fitted: %s", fold,
                        type(model[-1] if isinstance(model, Pipeline) else model).__name__, failure)
            train_ar, best_iteration = math.nan, None
        metrics = mm.all_metrics(y[test], proba[test])
        rows.append({"fold": int(fold)} | {name: metrics[name] for name in FOLD_METRICS}
                    | {"train_ar": train_ar, "fit_seconds": seconds, "best_iteration": best_iteration,
                       "n_train": len(train), "n_test": len(test)})
    return proba, rows


def score_config(family: str, params: dict, spec: dict, data: pd.DataFrame, repeats: list[int], jobs: int,
                 stage: str = "tune") -> pd.DataFrame:
    """Cross-validate one setting of a family.

    Args:
        family: Id of the family or baseline.
        params: Its settings, as for build_model.
        spec: The predictor lists, as in feature_spec.json.
        data: The development runs, with y, group_id and the folds (cv_fold_r1, ..).
        repeats: The repeats of the folds to use, from 1.
        jobs: Number of repeats that run at the same time, on threads.
        stage: What the scores are for: "tune" (search for settings) or "final" (leaderboard).

    Returns:
        One row per repeat and fold with the columns of cv_results.csv (CV_COLUMNS). setting_id
        stands for the family and its settings: the same ones always get the same id. params is
        JSON text. cv_predict explains the figures.
    """
    text = as_json(params)
    setting = {"family": family, "setting_id": f"{family}-{hashlib.md5(text.encode()).hexdigest()[:8]}", "params": text,
               "stage": stage}
    model = om.build_model(family, params, spec)
    results = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(cv_predict)(model, data, data["y"], data["group_id"], data[f"cv_fold_r{repeat}"]) for repeat in repeats)
    return pd.DataFrame([setting | {"repeat": repeat} | row for repeat, (_, rows) in zip(repeats, results) for row in rows],
                        columns=CV_COLUMNS)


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
        fold_rows: Their per-fold rows (score_config). Rows of other settings are ignored.
        complexity: The parameters that say which setting is simpler, the most important first: 1
            when a smaller value is simpler, -1 when a larger one is (COMPLEXITY).

    Returns:
        The setting_id of the simplest among the settings whose RPS is within one SE of the lowest.
        Of equally simple ones it is the one with the lower RPS. A setting whose fit failed in any
        fold is never chosen.

    Raises:
        ValueError: Every setting failed in some fold.
    """
    rows = {setting: fold_rows[fold_rows["setting_id"] == setting] for setting in settings["setting_id"]}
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


def choose_candidates(leaderboard: pd.DataFrame, pair_diff: pd.DataFrame, po_violated: bool) -> list[dict]:
    """Choose the three families that go to the test.

    1. The transparent benchmark: F1. It is F2 instead when F1 has no valid score, or when a
       predictor of F1 breaks its proportional-odds assumption and F2 beats F1 by more than one SE.
    2. The best performer: the lowest RPS among F3 to F6.
    3. The challenger: the lowest RPS among the families that are left. When others are within one
       SE of it, F5 goes first, then the simplest (FAMILY_SIMPLICITY).

    Args:
        leaderboard: One row per family: family, rps and valid (whether it was fitted and scored in
            every fold). Rows of baselines are ignored.
        pair_diff: The differences between the families, as for within_one_se.
        po_violated: Whether proportional_odds_check found a predictor of F1 that violates it.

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

    if "F1" not in rps.index:
        benchmark, why = "F2", "F1 has no valid score"
    elif not po_violated:
        benchmark, why = "F1", "the simplest family"
    elif "F2" in rps.index and "F1" not in within_one_se(["F1"], "F2", pair_diff):
        benchmark, why = "F2", ("a predictor of F1 breaks its proportional-odds assumption, and F2 is better by more than "
                                "one SE")
    else:
        benchmark, why = "F1", ("the simplest family; a predictor breaks its proportional-odds assumption, but F2 is not "
                                "better by more than one SE")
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
    """Stop when the test sets were opened with the candidates that training would replace.

    Call it before anything is written. It returns when there is nothing to protect: no file, no
    opening in it, or refreeze.

    Args:
        path: candidates.json.
        refreeze: Whether the user asked to train again all the same (--refreeze).
        rules_changed_only: Whether only the code or settings changed since the last training, not
            the data. That is no reason to train again, so it ends the script without an error.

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
        log.warning("%s Only the code or settings changed, so the frozen candidates stay as they are.", message)
        sys.exit(0)
    sys.exit(message)


def git_commit() -> str | None:
    """Commit of the checkout this file is in (edits since then don't show), or None outside of git."""
    found = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                           capture_output=True, text=True)
    return found.stdout.strip() or None


def freeze(candidates: list[dict], spec: dict, path: Path, data_path: Path, refreeze: bool = False,
           recommended: int = 1) -> None:
    """Write down the candidates for the test, with what they were made from.

    This is the only place that reads the test runs, and only to take their signature.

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
    settings, data = mc.config_hash(), data_signature(mc.read_table(data_path))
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
