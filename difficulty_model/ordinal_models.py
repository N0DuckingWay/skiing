"""The models that predict a run's difficulty, as scikit-learn estimators and pipelines.

build_model makes one of nine models from its id, its settings and the predictor lists of
feature_spec.json:

    B0  the class shares, the same for every run (baseline)
    B1  ordered logit on slope_p90_deg only (baseline)
    B2  ordered logit on slope_p90_grp_rank only (baseline)
    F1  ordered (proportional-odds) logit
    F2  multinomial logit with an elastic-net penalty
    F3  random forest
    F4  XGBoost, one model for all classes
    F5  XGBoost, one model per threshold, no threshold answer falls on a steeper run
    F6  neural network

Every model is a scikit-learn Pipeline that takes the whole modeling dataset and picks its own
columns. All that is learned from data (caps, medians, scales, categories, coefficients) is
learned in fit, so a model fitted on training runs knows nothing about other runs. predict_proba
gives one column per class, easiest first (classes_).

No model calls a class impossible. The ordered logits (B1, B2, F1), the random forest (F3) and F5
could give a class exactly 0, which makes the log loss infinite when that class is the right one, so
they add PROB_FLOOR to every class (with_floor). The others don't need it: B0 gives the shares of the
classes, and F2, F4 and F6 end in a softmax, which only gives 0 when the scores of two classes are far
apart: over 100 for F4, which works with 32-bit numbers, and over 700 for F2 and F6 with 64-bit ones.
That is far more than capped inputs and a limited number of trees lead to.

Use fit_model rather than fit: XGBoost needs the group of every run to decide how many trees to
grow, and fit_model hands the groups on to the models that want them.

This module reads and writes no files.

Typical usage example:

    import ordinal_models as om
    model = om.fit_model(om.build_model("F5", {"max_depth": 3}, spec), dev, dev["y"], dev["group_id"])
    proba = model.predict_proba(new_runs)
    trees = [b + 1 for b in model[-1].best_iteration_]
    final = om.fit_model(om.build_model("F5", {"max_depth": 3}, spec, n_trees=trees), dev, dev["y"], None)
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, OneToOneFeatureMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler
from sklearn.utils.validation import validate_data
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.sandwich_covariance import cov_cluster
from xgboost import XGBClassifier

import model_config as mc

LINEAR_STEPS = ("log", "share", "indicator", "spline")  # spec keys that change a number, in the order they are applied


# ---------------------------------------------------------------- estimators

def with_floor(proba: np.ndarray, floor: float) -> np.ndarray:
    """Give every class a little probability, so that none is called impossible.

    Args:
        proba: (n, K) array of class probabilities whose rows add up to 1.
        floor: What is added to each of them before the rows are scaled to add up to 1 again.

    Returns:
        The new probabilities: (n, K) array, none under floor / (1 + K * floor). Every one is changed by
        the same rising rule, so the order of the classes in a row and of the runs in a column stays.
    """
    return (proba + floor) / (1 + proba.shape[1] * floor)


class PriorClassifier(DummyClassifier):
    """Gives every run the class shares of the training runs (B0)."""

    def __init__(self):
        super().__init__(strategy="prior")


class ProbabilityClassifier(ClassifierMixin, BaseEstimator):
    """Base of the classifiers below, which only have to say how probable each class is."""

    def predict(self, X) -> np.ndarray:
        """Most probable class of each row; the easier one when two are equally probable."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class OrderedLogit(ProbabilityClassifier):
    """Ordered (proportional-odds) logit: one weighted sum of the predictors, cut into classes.

    P(y <= k) = F(thresholds_[k] - X @ coef_). A positive coefficient means harder. The model has
    no intercept, so the columns of X must not add up to a constant (a full set of 0/1 columns
    for the categories of one predictor does).

    predict_proba adds a little to every class (with_floor). F is 0 or 1 to the last digit for a run far
    from a threshold, and the classes beyond it would get exactly 0.

    Args:
        distr: The distribution F: "logit", or "probit" for the normal distribution.
        prob_floor: What is added to the probability of every class. It is kept with the fitted model, so a
            later change of PROB_FLOOR does not change what a saved model predicts.

    Attributes:
        classes_: The classes, easiest first.
        coef_: One coefficient per column of X.
        thresholds_: The K - 1 cuts between the classes, rising.
        converged_: Whether the search for the coefficients ended well and every one has a
            standard error. If not, the coefficients can't be trusted.
        result_: The statsmodels result. It holds the training rows, which summary_frame needs.
    """

    def __init__(self, distr: str = "logit", prob_floor: float = mc.PROB_FLOOR):
        self.distr = distr
        self.prob_floor = prob_floor

    def fit(self, X, y) -> OrderedLogit:
        """Find the coefficients by maximum likelihood.

        Args:
            X: The predictors: numeric, without missing values.
            y: The class of each row.

        Returns:
            This classifier. Look at converged_ before using it.
        """
        X, y = validate_data(self, X, y)
        self.classes_ = np.unique(y)
        self.result_ = OrderedModel(y, X, distr=self.distr).fit(method="bfgs", maxiter=mc.LOGIT_MAX_ITER, disp=0)
        params = self.result_.params
        self.coef_ = params[:X.shape[1]]
        self.thresholds_ = self.result_.model.transform_threshold_params(params)[1:-1]     # without the infinite ends
        self.converged_ = bool(self.result_.mle_retvals["converged"] and np.isfinite(self.result_.bse).all())
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Probability of each class: (n, K) array."""
        proba = self.result_.model.predict(self.result_.params, exog=validate_data(self, X, reset=False))
        return with_floor(proba, self.prob_floor)

    def summary_frame(self, groups) -> pd.DataFrame:
        """Table of the coefficients and how certain they are.

        Runs of one group are alike, so the standard errors count the groups, not the runs, as
        independent (clustered standard errors).

        Args:
            groups: Group of each training row, in the order given to fit.

        Returns:
            One row per column of X (the index), with coef, se_cluster (its standard error), z
            (coef / se_cluster), p (two-sided p-value of coef = 0) and odds_ratio (how many times
            higher the odds of being harder are when the column rises by 1; for distr="logit"
            only). In F1 the numeric columns are standardized, so 1 is one standard deviation. All
            but coef and odds_ratio are NaN when the fit has no standard errors (see converged_).
        """
        se = np.full(len(self.coef_), np.nan)
        if np.isfinite(self.result_.bse).all():
            se = np.sqrt(np.diag(cov_cluster(self.result_, pd.factorize(np.asarray(groups))[0])))[:len(self.coef_)]
        z = self.coef_ / se
        return pd.DataFrame({"coef": self.coef_, "se_cluster": se, "z": z, "p": 2 * norm.sf(np.abs(z)),
                             "odds_ratio": np.exp(self.coef_)}, index=getattr(self, "feature_names_in_", None))


class CumulativeOrdinalClassifier(ProbabilityClassifier):
    """Turns a yes/no classifier into one for ordered classes: "is this run harder than class k?".

    One copy of the classifier answers the question for each threshold k. A run can't be more
    likely to be harder than class 2 than to be harder than class 1, so an answer above that of
    the threshold before it is lowered to it. The class probabilities are the differences.

    Lowering an answer leaves nothing for the class between the two thresholds, but no class is
    impossible. So a little is added to every class (with_floor). This changes the answers to one
    threshold by the same rule for every run: the run that was more likely to be harder than class k
    still is, and monotone_columns still holds.

    Args:
        base_estimator: The yes/no classifier.
        monotone_columns: Columns of X whose growth must never lower the answers. base_estimator
            must be an XGBClassifier then, and X a DataFrame. None or empty for no such rule.
        prob_floor: What is added to the probability of every class. It is kept with the fitted model, so a
            later change of PROB_FLOOR does not change what a saved model predicts.

    Attributes:
        classes_: The classes, easiest first.
        estimators_: The K - 1 fitted classifiers, one per threshold.
    """

    def __init__(self, base_estimator, monotone_columns: list[str] | None = None, prob_floor: float = mc.PROB_FLOOR):
        self.base_estimator = base_estimator
        self.monotone_columns = monotone_columns
        self.prob_floor = prob_floor

    def fit(self, X, y, eval_set: list[tuple] | None = None, verbose: bool = False,
            n_trees: int | list[int] | None = None) -> CumulativeOrdinalClassifier:
        """Fit one classifier per threshold.

        Args:
            X: The predictors.
            y: The class of each row.
            eval_set: [(X, y)] of the rows that decide when boosting stops, with y as above. For
                an XGBoost base_estimator with early_stopping_rounds only.
            verbose: Whether XGBoost prints its progress on eval_set.
            n_trees: Number of trees to grow, without early stopping: one for all thresholds or a
                list with one each. None leaves it to base_estimator.

        Returns:
            This classifier.
        """
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        base = clone(self.base_estimator)
        if self.monotone_columns:
            base.set_params(monotone_constraints=dict.fromkeys(self.monotone_columns, 1))
        self.estimators_ = []
        for k, trees in zip(self.classes_[:-1], np.broadcast_to(n_trees, len(self.classes_) - 1)):
            model = clone(base)
            if trees is not None:
                fix_trees(model, trees)
            stopping = {} if eval_set is None else {
                "eval_set": [(X_valid, (np.asarray(y_valid) > k).astype(int)) for X_valid, y_valid in eval_set],
                "verbose": verbose}
            self.estimators_.append(model.fit(X, (y > k).astype(int), **stopping))
        return self

    @property
    def best_iteration(self) -> list[int]:
        """Best tree of each threshold's model, from 0, as XGBClassifier names it. After early stopping only."""
        return [model.best_iteration for model in self.estimators_]

    def predict_proba(self, X) -> np.ndarray:
        """Probability of each class: (n, K) array."""
        harder = np.column_stack([model.predict_proba(X)[:, 1] for model in self.estimators_]).astype(float)
        return with_floor(-np.diff(np.minimum.accumulate(harder, axis=1), axis=1, prepend=1, append=0), self.prob_floor)


class FlooredRandomForest(RandomForestClassifier):
    """A random forest that never calls a class impossible (F3).

    A class that none of the leaves of a run has seen would get exactly 0. So a little is added to every
    class (with_floor).

    Attributes:
        prob_floor_: What is added: PROB_FLOOR at the time of the fit. A later change of the setting does
            not change what a saved model predicts.
    """

    def fit(self, X, y, sample_weight=None) -> FlooredRandomForest:
        """Grow the trees, as RandomForestClassifier does."""
        self.prob_floor_ = mc.PROB_FLOOR
        return super().fit(X, y, sample_weight)

    def predict_proba(self, X) -> np.ndarray:
        """Probability of each class: (n, K) array."""
        return with_floor(super().predict_proba(X), self.prob_floor_)


class GroupedEarlyStopping(ProbabilityClassifier):
    """Decides how many trees XGBoost grows (F4 and F5).

    Boosting stops when more trees no longer help on runs kept out of the fit. XGBoost can't
    choose those runs itself, and random ones would be neighbours of the training runs, so whole
    groups are kept out here.

    Args:
        estimator: An XGBClassifier with early_stopping_rounds, or a CumulativeOrdinalClassifier
            of one.
        n_trees_fixed: Grow exactly this many trees on all rows instead: a number, or for a
            CumulativeOrdinalClassifier also a list with one per threshold.
        valid_share: Share of the groups to keep out.
        seed: Seed of the draw of these groups.

    Attributes:
        classes_: The classes, easiest first.
        estimator_: The fitted estimator.
        best_iteration_: The best tree, from 0, so best_iteration_ + 1 trees are used; a list with
            one per threshold for a CumulativeOrdinalClassifier. Not there with n_trees_fixed.
    """

    def __init__(self, estimator, n_trees_fixed: int | list[int] | None = None,
                 valid_share: float = mc.EARLY_STOP_SHARE, seed: int = mc.SEED):
        self.estimator = estimator
        self.n_trees_fixed = n_trees_fixed
        self.valid_share = valid_share
        self.seed = seed

    def fit(self, X, y, groups=None) -> GroupedEarlyStopping:
        """Fit the estimator.

        Args:
            X: The predictors, a DataFrame.
            y: The class of each row, a number.
            groups: Group of each row. Not used with n_trees_fixed.

        Returns:
            This classifier.

        Raises:
            ValueError: Neither groups nor n_trees_fixed is given, or every row of some class is in
                the groups kept out, so the model would never learn that the class exists.
        """
        y = np.asarray(y)
        self.estimator_ = clone(self.estimator)
        if self.n_trees_fixed is not None:
            if isinstance(self.estimator_, CumulativeOrdinalClassifier):
                self.estimator_.fit(X, y, n_trees=self.n_trees_fixed)
            else:
                fix_trees(self.estimator_, self.n_trees_fixed).fit(X, y)
        elif groups is not None:
            split = GroupShuffleSplit(n_splits=1, test_size=self.valid_share, random_state=self.seed)
            train, valid = next(split.split(X, y, np.asarray(groups)))
            unseen = np.setdiff1d(y, y[train])
            if len(unseen):
                raise ValueError(f"no row of class {', '.join(f'{k:g}' for k in unseen)} is left to fit on: all are in "
                                 "the groups kept out for early stopping")
            self.estimator_.fit(X.iloc[train], y[train], eval_set=[(X.iloc[valid], y[valid])], verbose=False)
            self.best_iteration_ = self.estimator_.best_iteration
        else:
            raise ValueError("early stopping needs the groups of the rows; give groups to fit, or set n_trees_fixed")
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Probability of each class: (n, K) array."""
        proba = self.estimator_.predict_proba(X).astype(float)
        return proba / proba.sum(axis=1, keepdims=True)         # XGBoost's 32-bit numbers don't add up to exactly 1


class SilentMLPClassifier(MLPClassifier):
    """scikit-learn's neural network, without its warning that it learned for max_iter rounds (F6).

    How long the network learns is one of its settings, so reaching the end is no failure. n_iter_
    still tells whether it did. A filter in the warnings module could hide the warning too, but not
    while models are fitted on several threads: all threads share the filters, and scikit-learn swaps
    them during every fit. For the solvers "adam" (the default) and "sgd" with a fixed learning rate.
    """

    def _update_no_improvement_count(self, *args, **kwargs) -> None:
        """Note after each round whether the loss still falls; after the last one, say that it does not.

        The training then ends as it does when the loss stops falling, just before scikit-learn would
        warn. The network is the same: nothing is learned after the last round. This method is
        private to scikit-learn. If a later version drops it, the warning comes back and no more.

        Args:
            *args: What scikit-learn passes on.
            **kwargs: The same.
        """
        super()._update_no_improvement_count(*args, **kwargs)
        if self.n_iter_ == self.max_iter:
            self._no_improvement_count = self.n_iter_no_change + 1


def fix_trees(booster: XGBClassifier, n_trees: int) -> XGBClassifier:
    """Make an unfitted XGBoost model grow exactly n_trees trees, without early stopping. Returns the model."""
    return booster.set_params(n_estimators=int(n_trees), early_stopping_rounds=None)


# ---------------------------------------------------------------- calibration

def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Make probabilities less extreme (temperature above 1) or more extreme (below 1).

    Args:
        proba: (n, K) array of class probabilities. Those under LOGIT_CLIP count as that much,
            because their logarithm is taken.
        temperature: What the logarithms are divided by.

    Returns:
        The new probabilities: (n, K) array whose rows add up to 1. The order of the classes in a
        row does not change.
    """
    return softmax(np.log(np.maximum(proba, mc.LOGIT_CLIP, dtype=float)) / temperature, axis=1)


class TemperatureScaler(BaseEstimator):
    """Corrects a model that is too sure, or not sure enough, with one number.

    Attributes:
        temperature_: The temperature (see apply_temperature) with the lowest log loss.
    """

    def fit(self, proba: np.ndarray, y) -> TemperatureScaler:
        """Find the temperature.

        Args:
            proba: Class probabilities of runs the model was not fitted on (out-of-fold).
            y: Class of each run, whole numbers 0..K-1.

        Returns:
            This scaler.
        """
        def loss(log_temperature: float) -> float:
            """Log loss after scaling."""
            return log_loss(y, apply_temperature(proba, np.exp(log_temperature)), labels=np.arange(np.shape(proba)[1]))

        found = minimize_scalar(loss, bounds=np.log(mc.TEMPERATURE_RANGE), method="bounded")
        self.temperature_ = float(np.exp(found.x))
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        """Scaled probabilities: apply_temperature with the temperature found."""
        return apply_temperature(proba, self.temperature_)


# ---------------------------------------------------------------- preprocessing

class Clipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Moves extreme values to caps learned from the training rows. Missing values stay missing.

    Args:
        lower: Percentile of each column's training values that is its lower cap.
        upper: The same for its upper cap.

    Attributes:
        lower_, upper_: The caps, one per column.
    """

    def __init__(self, lower: float = mc.CLIP_PERCENTILES[0], upper: float = mc.CLIP_PERCENTILES[1]):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None) -> Clipper:
        """Learn the caps. y is not used."""
        X = validate_data(self, X, dtype=float, ensure_all_finite="allow-nan")
        self.lower_, self.upper_ = np.nanpercentile(X, [self.lower, self.upper], axis=0)
        return self

    def transform(self, X):
        """X with every value moved to the nearest cap if it lies beyond it."""
        return np.clip(validate_data(self, X, dtype=float, ensure_all_finite="allow-nan", reset=False),
                       self.lower_, self.upper_)


def percent_to_share(percent):
    """Turn 0-100 into 0-1."""
    return percent / 100


def is_positive(values):
    """1.0 where a value is above 0, else 0.0."""
    return (values > 0).astype(float)


def linear_step(key: str) -> TransformerMixin:
    """Make the transformer for one way of changing a number.

    Args:
        key: One of the spec keys in LINEAR_STEPS.

    Returns:
        An unfitted transformer: log(1 + x) for "log", x / 100 for "share", 1.0 or 0.0 for x > 0
        for "indicator", or the curve of SPLINE_SETTINGS for "spline", which makes several columns
        of one. The others keep the column's name.
    """
    if key == "spline":
        return SplineTransformer(**mc.SPLINE_SETTINGS)
    return FunctionTransformer({"log": np.log1p, "share": percent_to_share, "indicator": is_positive}[key],
                               feature_names_out="one-to-one")


def linear_preprocessor(entry: dict) -> ColumnTransformer:
    """Prepare predictors for models that multiply and add them (F1, F2, F6 and the baselines).

    A numeric column goes through these steps, in this order: caps (Clipper), median for missing
    values (no column says where; ctx_missing already does for block G), log(1 + x) if it is
    listed in log, division by 100 if in share, x > 0 if in indicator, a curve of five columns if
    in spline, and scaling to mean 0 and standard deviation 1. A column in indicator starts at
    x > 0, and a missing value counts as not above 0: the caps would turn a column that is above 0
    in very few runs into all zeros. A categorical column becomes one 0/1 column per category but
    the first, so that they don't add up to a constant; a category that no training run has counts
    as the first (with a warning).

    Args:
        entry: One predictor list of feature_spec.json ("columns", "log", "share", ...).

    Returns:
        An unfitted transformer that picks the listed columns from any DataFrame that has them.
        It gives a DataFrame without missing values. A column keeps its name, except for
        <name>_sp_0.. (spline) and <name>_<category>. Columns treated alike come together, so
        the order differs from that of entry["columns"].
    """
    numeric = [c for c in entry["columns"] if c not in entry["categorical"]]
    steps = {}
    for c in numeric:
        keys = tuple(key for key in LINEAR_STEPS if c in entry[key])
        steps[c] = keys[keys.index("indicator"):] if "indicator" in keys else keys
    transformers = []
    for keys in dict.fromkeys(steps.values()):
        first = [] if "indicator" in keys else [Clipper(), SimpleImputer(strategy="median", keep_empty_features=True)]
        transformers.append(("_".join(keys) or "plain",
                             make_pipeline(*first, *(linear_step(key) for key in keys), StandardScaler()),
                             [c for c in numeric if steps[c] == keys]))
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([*transformers, ("categorical", encoder, list(entry["categorical"]))],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def tree_preprocessor(entry: dict) -> ColumnTransformer:
    """Prepare predictors for tree models (F3-F5), which need no scaling and accept missing values.

    Args:
        entry: One predictor list of feature_spec.json. Only "columns" and "categorical" matter.

    Returns:
        An unfitted transformer that picks the listed columns from any DataFrame that has them.
        It gives a DataFrame with the same column names, numeric columns first: numbers as they
        are, gaps included, and categories as 0, 1, .. in alphabetical order (missing when no
        training run has the category).
    """
    numeric = [c for c in entry["columns"] if c not in entry["categorical"]]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    return ColumnTransformer([("numeric", "passthrough", numeric), ("categorical", encoder, list(entry["categorical"]))],
                             verbose_feature_names_out=False).set_output(transform="pandas")


# ---------------------------------------------------------------- models

def build_model(family: str, params: dict, spec: dict, n_trees: int | list[int] | None = None) -> Pipeline:
    """Make an unfitted model.

    Args:
        family: Its id, B0-B2 or F1-F6.
        params: Settings of the family's estimator (for F5 of the XGBoost models inside it).
            They go before FAMILY_PARAMS; {} for the default settings.
        spec: The predictor lists, as in feature_spec.json. Only the family's own list
            (FAMILY_LISTS) is read; the baselines read none.
        n_trees: F4 and F5: grow exactly this many trees (F5: also a list with one number per
            threshold) instead of stopping early. Other families ignore it.

    Returns:
        A Pipeline of "prepare" (missing for B0) and "model". Fit it with fit_model.
    """
    params = mc.FAMILY_PARAMS.get(family, {}) | params
    if family == "B0":
        return Pipeline([("model", PriorClassifier())])
    if family in mc.BASELINE_COLUMNS:
        entry = dict.fromkeys((*LINEAR_STEPS, "categorical"), ()) | {"columns": [mc.BASELINE_COLUMNS[family]]}
    else:
        entry = spec[mc.FAMILY_LISTS[family]]
    if family in ("B1", "B2", "F1"):
        model = OrderedLogit(prob_floor=mc.PROB_FLOOR, **params)
    elif family == "F2":
        model = LogisticRegression(solver="saga", random_state=mc.SEED, **params)   # the one solver for elastic net
    elif family == "F3":
        model = FlooredRandomForest(n_jobs=1, random_state=mc.SEED, **params)
    elif family == "F6":
        model = SilentMLPClassifier(early_stopping=False, random_state=mc.SEED, **params)   # its own would split groups
    else:
        model = XGBClassifier(tree_method="hist", n_jobs=1, random_state=mc.SEED, **params)
        if family == "F5":
            model = CumulativeOrdinalClassifier(model, monotone_columns=list(entry["monotone"]), prob_floor=mc.PROB_FLOOR)
        model = GroupedEarlyStopping(model, n_trees_fixed=n_trees)
    prepare = tree_preprocessor if family in ("F3", "F4", "F5") else linear_preprocessor
    return Pipeline([("prepare", prepare(entry)), ("model", model)])


def fit_model(model, X, y, groups):
    """Fit a model, giving it the groups if it stops boosting early.

    Args:
        model: A model from build_model, or any classifier.
        X: The runs, with at least the columns the model uses.
        y: Class of each run.
        groups: Group of each run. May be None for a model that does not stop early.

    Returns:
        The same model, fitted.
    """
    last, prefix = (model[-1], f"{model.steps[-1][0]}__") if isinstance(model, Pipeline) else (model, "")
    extra = {f"{prefix}groups": groups} if isinstance(last, GroupedEarlyStopping) else {}
    return model.fit(X, y, **extra)


# ---------------------------------------------------------------- the assumption behind F1

def threshold_slopes(harder: np.ndarray, X: pd.DataFrame, groups: np.ndarray) -> tuple[pd.Series, pd.Series]:
    """Fit a plain logit that answers one yes/no question about every run.

    There is not always a best fit. When all runs with some property have the same answer, the slope of
    that property grows without end, and wherever the search is cut short it leaves a slope and a
    standard error that look real but mean nothing. Such a fit counts as no fit. A sound fit may still be
    certain about some runs (a probability of 0 or 1 to the last digit).

    Args:
        harder: The answer for each run, True or False.
        X: The predictors, as for proportional_odds_check.
        groups: Group of each run, as a number.

    Returns:
        A (slopes, errors) tuple: the slope of each predictor (the index) and its standard error, which
        counts groups as independent. All are missing when there is no best fit.
    """
    design = sm.add_constant(X, has_constant="add")
    model, missing = sm.Logit(harder.astype(float), design), pd.Series(np.nan, index=X.columns)
    try:
        # statsmodels' ridge would make a search without an end stop somewhere, as if it had found a best fit.
        fit = model.fit(method="newton", maxiter=mc.LOGIT_MAX_ITER, ridge_factor=0, disp=0, cov_type="cluster",
                        cov_kwds={"groups": groups})
        # Without full rank the runs say nothing about some slope. Its error can be a number all the same.
        found = fit.mle_retvals["converged"] and np.linalg.matrix_rank(model.hessian(fit.params)) == design.shape[1]
    except np.linalg.LinAlgError:
        found = False
    return (fit.params.drop("const"), fit.bse.drop("const")) if found else (missing, missing)


def proportional_odds_check(X: pd.DataFrame, y, groups) -> pd.DataFrame:
    """Check whether each predictor matters equally at every threshold, as the ordered logit assumes.

    Fits a plain logit with all predictors for each question "harder than class k?" and compares
    the slopes a predictor gets. The slopes come from the same runs, so they are correlated. The
    standard error of the gap between two of them ignores that, which makes it somewhat too large:
    a small violation can be missed.

    Args:
        X: The predictors as F1 sees them (model[:-1].transform(runs)): numeric, without missing
            values, and none constant or a sum of others.
        y: Class of each run.
        groups: Group of each run. The standard errors count groups, not runs, as independent.

    Returns:
        One row per column of X (the index), with slope_<k> and se_<k> (slope at threshold k and its
        standard error; missing when threshold_slopes finds no best fit), max_gap_se (largest gap
        between two of its slopes, in standard errors of the gap: the root of the sum of the two
        squared standard errors), estimable (whether every slope and error is there) and violates
        (whether max_gap_se is above PO_LIMIT_SE). When a row is not estimable, max_gap_se is missing
        and violates is None: not every gap could be looked at, so the row has not passed.
    """
    y, codes = np.asarray(y), pd.factorize(np.asarray(groups))[0]
    slopes, errors = {}, {}
    for k in map(int, np.unique(y)[:-1]):
        slopes[k], errors[k] = threshold_slopes(y > k, X, codes)
    gaps = pd.DataFrame({(a, b): (slopes[a] - slopes[b]).abs() / np.hypot(errors[a], errors[b])
                         for a, b in itertools.combinations(slopes, 2)})
    table = pd.DataFrame({f"slope_{k}": s for k, s in slopes.items()} | {f"se_{k}": e for k, e in errors.items()})
    table["max_gap_se"] = gaps.max(axis=1, skipna=False)
    table["estimable"] = np.isfinite(table).all(axis=1)
    table["violates"] = (table["max_gap_se"] > mc.PO_LIMIT_SE).astype(object).where(table["estimable"], None)
    return table
