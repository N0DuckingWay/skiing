"""What the 3D resort page needs to rate a run as if it lay at another resort.

The page is opened from disk, so it can't ask Python for a prediction. This module writes the three finished candidates
and the terrain of every group of runs in a form that the page's script can work with. resort_viewer.py puts them into
the data files; the arithmetic of the page is in resort_page.py (groupFigures and ratedAs).

Only the predictors that compare a run with its resort change there: block G of model_config.BLOCKS. All others belong
to the run itself. So what they add to a weighted sum is worked out here, once per run ("fixed"), and the page adds the
part of block G. The trees need the predictors themselves ("x").

"Resort" means the group of the run: the resort with its neighbours (run_groups.py). A run is added to the other group
on its own, and its height is measured from the lowest run of each group, not from sea level.

Nothing is fitted here, and no file is read or written.

Typical usage example:

    import what_if as wi
    shared = wi.shared(saved_models, runs)                    # for all resorts
    inputs = wi.run_inputs(runs, saved_models, has_prediction)      # one entry per run
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

import model_config as mc
import model_metrics as mm
import ordinal_models as om
import run_groups as rg
import train_models as tm

GROUP_COLUMNS = tuple(mc.BLOCKS["G"])           # the predictors that change with the resort
SUPPORTED = ("F1", "F5", "F6")                  # the families that export_model can write
OWN_COLUMNS = ("slope_p90_deg", "steepest_100m_deg", "length_m", "vertical_m")      # what a run is ranked by in its group
TERRAIN_NAMES = dict(zip(("s", "t", "l", "v"), OWN_COLUMNS))    # short names of these in the terrain of a group
FIXED_DIGITS = 9                                # significant digits of the weighted sums in "fixed"
SHOWN_DIGITS = 7                                # significant digits of the group figures that are only shown
CHANGES = {np.log1p: "log", om.percent_to_share: "share", om.is_positive: "indicator"}   # function of a step -> its name


# ---------------------------------------------------------------- numbers for a file

def numbers(values: np.ndarray, digits: int | None = None) -> list:
    """Turn an array into plain numbers that take little room as JSON.

    Args:
        values: Numbers, in one dimension. NaN is a missing one. A 32-bit number keeps its short text: 0.1 stays 0.1.
        digits: Significant digits to round to, or None to keep every digit.

    Returns:
        The numbers as a list: int where they are whole, None where they are missing.
    """
    texts = [f"{value:.{digits}g}" for value in values.tolist()] if digits else np.asarray(values).astype(str)
    plain = (float(text) for text in texts)
    return [None if math.isnan(value) else int(value) if value.is_integer() else value for value in plain]


# ---------------------------------------------------------------- the models

def group_inputs(prepare: ColumnTransformer, weights: np.ndarray) -> dict[str, dict] | None:
    """Say how a linear model or a network turns the group columns into the first weighted sums.

    Args:
        prepare: The fitted preparation of the model (ordinal_models.linear_preprocessor).
        weights: (columns after the preparation, sums) array: the weight of each column in each sum.

    Returns:
        For each group column that the model uses: clip (its lowest and highest value, or None), fill (what a missing
        value counts as, or None), log, share and indicator (whether log(1 + x), x / 100 or "x is above 0" is taken),
        mean and scale (what is taken off then, and what the rest is divided by), and its weights. The steps come in
        this order. None if a group column becomes a curve, which the page can't repeat.
    """
    prepared, inputs = list(prepare.get_feature_names_out()), {}
    for _, steps, columns in prepare.transformers_:
        if isinstance(steps, str) and steps == "drop":
            continue                                    # the columns that the model does not use
        for at, column in enumerate(columns):
            if column not in GROUP_COLUMNS:
                continue
            entry = {"clip": None, "fill": None, "log": False, "share": False, "indicator": False}
            for _, step in steps.steps:
                if isinstance(step, SplineTransformer):
                    return None
                if isinstance(step, om.Clipper):
                    entry["clip"] = [float(step.lower_[at]), float(step.upper_[at])]
                elif isinstance(step, SimpleImputer):
                    entry["fill"] = float(np.nan_to_num(step.statistics_[at]))      # 0 for a column without any value
                elif isinstance(step, FunctionTransformer):
                    entry[CHANGES[step.func]] = True
                elif isinstance(step, StandardScaler):
                    entry |= {"mean": float(step.mean_[at]), "scale": float(step.scale_[at])}
            inputs[column] = entry | {"weights": weights[prepared.index(column)].tolist()}
    return inputs


def read_trees(content: dict, n_trees: int, columns: list[str]) -> dict:
    """Take the trees out of a saved XGBoost model.

    The file holds short decimals of 32-bit numbers, and the values of the runs often equal a split exactly. So every
    number is turned into the 32-bit one it stands for.

    Args:
        content: The model as XGBoost writes it (Booster.save_raw("json")), a yes/no model.
        n_trees: How many trees to take, from the first.
        columns: The names of its columns, in order.

    Returns:
        base, the log-odds before the first tree, and trees. A tree has lists with one entry per node: f (the place of the
        column in columns, -1 for a leaf), t (a value below it goes left; for a leaf what it adds to the log-odds), d (1 if
        a missing value goes left), l and r (the node on the left and on the right).

    Raises:
        ValueError: The columns are others, or a split is by category, which has no single limit.
    """
    learner = content["learner"]
    if learner["feature_names"] != columns:
        raise ValueError("the trees were grown on other columns than those the preparation gives")
    base = float(np.float32(json.loads(learner["learner_model_param"]["base_score"])[0]))
    trees = []
    for tree in learner["gradient_booster"]["model"]["trees"][:n_trees]:
        if any(tree["split_type"]):
            raise ValueError("a tree has a categorical split, which the page can't repeat")
        leaf = [left == -1 for left in tree["left_children"]]
        trees.append({"f": [-1 if own else int(f) for own, f in zip(leaf, tree["split_indices"])],
                      "t": np.array(tree["split_conditions"], dtype=np.float32).astype(float).tolist(),
                      "d": [int(own) for own in tree["default_left"]],
                      "l": list(tree["left_children"]), "r": list(tree["right_children"])})
    return {"base": math.log(base / (1 - base)), "trees": trees}


def export_model(saved: dict) -> dict | None:
    """Write a finished candidate in a form the page can calculate with.

    Args:
        saved: What a file of train_models.py holds: model, temperature and family.

    Returns:
        None for a family that is not in SUPPORTED, and for a model in which a group column becomes a curve. Otherwise a
        dict with kind, temperature (or None) and
          "trees" (F5): columns (the names of its predictors in order), floor, and thresholds: what read_trees returns for
            the question "harder than class k?" of each class but the last.
          "logit" (F1): inputs (group_inputs), cuts (the limits between the classes) and floor.
          "net" (F6): inputs, and layers: weights and bias of each layer after the first.
    """
    if saved["family"] not in SUPPORTED:
        return None
    (_, prepare), (_, model) = saved["model"].steps
    exported = {"temperature": saved["temperature"]}
    if saved["family"] == "F5":
        columns, fitted = list(prepare.get_feature_names_out()), model.estimator_
        boosters = [own.get_booster() for own in fitted.estimators_]
        used = [best + 1 for best in getattr(model, "best_iteration_", [])] or [own.num_boosted_rounds() for own in boosters]
        return exported | {"kind": "trees", "columns": columns, "floor": fitted.prob_floor, "thresholds": [
            read_trees(json.loads(bytes(own.save_raw("json"))), n, columns) for own, n in zip(boosters, used, strict=True)]}
    inputs = group_inputs(prepare, first_weights(saved))
    if inputs is None:
        return None
    if saved["family"] == "F1":
        return exported | {"kind": "logit", "inputs": inputs, "cuts": model.thresholds_.tolist(), "floor": model.prob_floor}
    return exported | {"kind": "net", "inputs": inputs, "layers": [
        {"weights": weights.tolist(), "bias": bias.tolist()} for weights, bias in zip(model.coefs_[1:], model.intercepts_[1:])]}


def first_weights(saved: dict) -> np.ndarray:
    """The weights of the first weighted sums of an F1 or F6: a (prepared columns, sums) array; F1 has one sum."""
    model = saved["model"][-1]
    return model.coef_[:, None] if saved["family"] == "F1" else model.coefs_[0]


def tree_columns(saved_models: list[dict]) -> list[str]:
    """Name the predictors outside block G that the tree models among the candidates need.

    Args:
        saved_models: The candidates, as export_model takes them.

    Returns:
        The columns, each once, in the order in which "x" of run_inputs has them.
    """
    names = [name for saved in saved_models if saved["family"] == "F5" for name in saved["model"][0].get_feature_names_out()]
    return [name for name in dict.fromkeys(names) if name not in GROUP_COLUMNS]


# ---------------------------------------------------------------- the runs

def fixed_sums(saved: dict, runs: pd.DataFrame) -> np.ndarray:
    """Work out what all predictors but those of block G add to the first weighted sums of an F1 or F6.

    Args:
        saved: The candidate.
        runs: The runs.

    Returns:
        A (runs, sums) array: 1 sum for F1, as many as the first layer has units for F6. The intercepts are in it.
    """
    prepared = saved["model"][0].transform(runs)
    own = ~prepared.columns.isin(GROUP_COLUMNS)
    intercept = 0 if saved["family"] == "F1" else saved["model"][-1].intercepts_[0]
    return prepared.to_numpy(float)[:, own] @ first_weights(saved)[own] + intercept


def run_inputs(df: pd.DataFrame, saved_models: list[dict], wanted: np.ndarray) -> list[dict | None]:
    """Say of each run what the page needs to rate it anywhere, and how the finished models rate it where it is.

    Args:
        df: All runs with the columns of difficulty_model_data.csv. Those that were not dropped set the lowest point of
            their group, also when they are not wanted.
        saved_models: The candidates, as export_model takes them.
        wanted: Whether each run may have a prediction. Nothing is worked out for the others.

    Returns:
        None for a run that is not wanted, else a dict:
          x: its values of tree_columns(saved_models), as 32-bit numbers.
          fixed: per candidate the sums of fixed_sums, None for trees and for a model without an export.
          own: its values of OWN_COLUMNS, then how high its top is above the lowest run of its group, in metres. These keep
            every digit, because the page looks for equal values.
          here: the ratings by the finished models at its own resort. c: the class per candidate, p: the four
            probabilities in thousandths; both None for a model without an export. g: the size of its
            group (run_groups.group_sizes), then the values of GROUP_COLUMNS.
    """
    live, runs = df[df["status"] != "dropped"], df[wanted]
    lowest = runs["group_id"].map(live.groupby("group_id")["ele_min"].min())
    columns, trees = tree_columns(saved_models), next((own for own in saved_models if own["family"] == "F5"), None)
    x = trees["model"][0].transform(runs)[columns].to_numpy(np.float32) if trees else np.empty((len(runs), 0))
    own = np.column_stack([runs[list(OWN_COLUMNS)].to_numpy(float), (runs["ele_max"] - lowest).to_numpy(float)])
    fixed, classes, thousandths = [], [], []
    for saved in saved_models:
        exported = export_model(saved)
        sums = None if exported is None or exported["kind"] == "trees" else fixed_sums(saved, runs)
        fixed.append([None] * len(runs) if sums is None else [numbers(row, FIXED_DIGITS) for row in sums])
        proba = finished_probabilities(saved, runs) if exported else None
        classes.append([None] * len(runs) if proba is None else mm.hard_class(proba).tolist())
        thousandths.append([None] * len(runs) if proba is None else np.rint(1000 * proba).astype(int).tolist())
    group = np.column_stack([rg.group_sizes(df)[wanted], runs[list(GROUP_COLUMNS)].to_numpy(float)])
    entries = iter([{"x": numbers(x[i]), "fixed": [sums[i] for sums in fixed], "own": numbers(own[i]),
                     "here": {"c": [c[i] for c in classes], "p": [p[i] for p in thousandths],
                              "g": numbers(group[i], SHOWN_DIGITS)}} for i in range(len(runs))])
    return [next(entries) if own else None for own in wanted]


def finished_probabilities(saved: dict, runs: pd.DataFrame) -> np.ndarray:
    """The probabilities a finished candidate gives runs, with its temperature: a (runs, classes) array."""
    return tm.with_temperature(tm.class_probabilities(saved["model"], runs), saved["temperature"])


# ---------------------------------------------------------------- the groups

def group_terrain(df: pd.DataFrame) -> dict[str, dict]:
    """Describe the runs of every group, as far as a run is compared with them.

    Args:
        df: All runs. Dropped ones do not count, as in clean_dataset.py. Only terrain is used, never a rating.

    Returns:
        group_id -> n (number of runs), high (metres from its lowest to its highest point), and the sorted values of
        OWN_COLUMNS under the names of TERRAIN_NAMES, without the missing ones.
    """
    return {group: {"n": len(runs), "high": float(runs["ele_max"].max() - runs["ele_min"].min()),
                    **{name: numbers(np.sort(runs[column].dropna().to_numpy(float))) for name, column in TERRAIN_NAMES.items()}}
            for group, runs in df[df["status"] != "dropped"].groupby("group_id")}


def shared(saved_models: list[dict], df: pd.DataFrame) -> dict:
    """Collect what the page needs once for all runs.

    Args:
        saved_models: The candidates, in the order of the page.
        df: All runs.

    Returns:
        models (export_model of each), columns (tree_columns), groups (group_terrain), and the settings of the comparison:
        min_runs, iqr_per_sd, z_limit and logit_clip.
    """
    return {"models": [export_model(saved) for saved in saved_models], "columns": tree_columns(saved_models),
            "groups": group_terrain(df), "min_runs": mc.MIN_GROUP_RUNS, "iqr_per_sd": mc.IQR_PER_SD,
            "z_limit": mc.GROUP_Z_LIMIT, "logit_clip": mc.LOGIT_CLIP}
