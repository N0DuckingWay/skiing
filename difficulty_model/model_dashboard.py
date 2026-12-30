#!/usr/bin/env python3
"""Show the results of the run difficulty model on one HTML page.

Reads only files that the earlier steps saved in <data-dir>/model/ (ARTIFACTS lists them); no model is
fitted or scored here. Writes difficulty_model_dashboard.html to the same folder: a single file that
holds its data and the plotly library, so it opens without a network, in a light and a dark theme.

The page has one function per section, section_<name>(art). Each takes what load_artifacts read and
returns a dict:

    title, intro    heading (one of SECTION_TITLES) and a few sentences of text
    figures, tables every plotly figure and every table (make_table) of the section
    parts           the same figures and tables in reading order, under headings (part)

A figure or table that exists once per test set says for which ("out" or "in", as in metrics.json). The
page then has a switch at the top of the section that shows those of one test set and hides the others.
Where there is one set of figures per candidate, metric or predictor, a choice (choice) shows one of them
at a time.

Figures are drawn in the colours of the light theme. DARK_COLORS holds the dark twin of every colour, and
the page swaps them when the theme changes, so a figure may use no colour that is not in it.

Beside the title of most sections stands a link to the process page that says how it was made (PROCESS_LINKS),
and the largest misses link to their runs in the 3D page (viewer_link). These are links to files beside this
one. When the 3D page there was built for other candidates, or before their final test, the page says so
(viewer_problem).

Results of other candidates than the frozen ones, or of nobody knows whose, are no results: load_artifacts
sets them aside (drop_other_candidates), and what would be shown from them is a gap that says so.

This module is also the home of what all pages of the model share (PAGES): the colours, the stylesheet
(PAGE_CSS), the light and the dark theme (THEME_JS), the bar at the top (top_bar), and the words that say how
far the final test is (freeze_line). The other pages import them from here.

Typical usage example:

    python difficulty_model/model_dashboard.py --data-dir "/path/to/osm_data/data"

Until evaluate_models.py --final-test has run, the page shows the development of the models and says "not
available" where the test results will be. It is built again only when a file it reads, the settings or
the code changed; --force builds it anyway. --report prints the main results and writes nothing. --quick
does the same for the smoke test in <data-dir>/model/quick/, whose numbers mean nothing.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
from jinja2 import Environment
from markupsafe import Markup
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import build_dataset  # noqa: E402
import clean_dataset  # noqa: E402
import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import train_models as tm  # noqa: E402
from common import (  # noqa: E402
    DEFAULT_DATA_DIR,
    finish,
    log,
    now_iso,
    read_json,
    setup_logging,
    tmp_path,
)

OUTPUT_NAME = "difficulty_model_dashboard.html"     # the page, in the folder of the results it shows
MAX_PAGE_MB = 12            # a page bigger than this is not written; the plotly library alone is about 5 MB
MAX_POINTS = 5000           # most points one trace of a figure may have
MAX_TABS = 8                # a choice with more options than this is a list to pick from, not a row of buttons
TOP_MISSES = 50             # largest errors listed on the page; the file has more
TOP_PAIRS = 50              # pairs of predictors listed with the heatmap, the most alike ones
DASH = "–"                  # shown where there is no value
# A number written out that is none: the whole text, or one with a sign or as a percentage ("easier nan%"). A word in a text is
# no such number, because a name can hold it ("Piste inf.").
NAN_TEXT = re.compile(r"^(nan|inf)$|(?<![\w'’-])([+-](nan|inf)(?![\w'’-])|(nan|inf)%)")

TRAINING_FILES = {  # name in the sections -> file that train_models.py writes
    "candidates": "candidates.json", "development": "development.json", "cv_results": "cv_results.csv",
    "oof": "oof_predictions.csv",
    "feature_spec": "feature_spec.json", "variable_analysis": "variable_analysis.csv", "binning": "binning.json",
    "binning_base": "binning_base.json", "correlation": "correlation.csv", "selection_log": "selection_log.csv"}
EVALUATION_FILES = {  # the same for evaluate_models.py
    "metrics": "metrics.json", "test_predictions": ev.PREDICTIONS_NAME, "segments": "segments.csv",
    "sensitivity": "sensitivity.csv", "difficulty_model_errors": f"{ev.ERRORS_NAME}.csv"}
ARTIFACTS = {  # name in the sections -> file, in the folder of the results
    **TRAINING_FILES, **EVALUATION_FILES, "model_data": tm.DATA_NAME, "cleaning": tm.CLEANING_NAME,
    "dataset": "difficulty_dataset.json"}
DATASET_FILES = ("model_data", "cleaning", "dataset")   # those made before any training; a quick run has none of its own
MADE_BY = {  # the script that writes each of them
    **dict.fromkeys(TRAINING_FILES, "train_models.py"), **dict.fromkeys(EVALUATION_FILES, "evaluate_models.py"),
    "model_data": "clean_dataset.py", "cleaning": "clean_dataset.py", "dataset": "build_dataset.py"}
REVIEW_NAME = "difficulty_cleaning_review.html"     # the list of cleaned runs, beside the dataset files
VIEWER_RECORD = "resorts/manifest.json"             # the record of the 3D page (resort_viewer.py), in the folder of the results
PAGE_RATINGS = "resorts/ratings.csv"                # the class each run has on the 3D page, written beside VIEWER_RECORD
PAGE_RATING = "3D page's rating"                    # the column of the largest misses that shows it
WITH_CANDIDATES = ("development", "oof", "feature_spec")    # files of a training that the page shows beside the candidates

BANNER_TITLES = {           # what a warning at the top is about -> its title, in page order; for files the process pages read too
    "quick": "A smoke test, not results", "training": "Development figures of another training",
    "results": "Test numbers of other candidates", "data": "Results of another dataset", "viewer": "An outdated 3D page"}
SETTINGS_CHANGED = ("Settings changed since the candidates were frozen; the values below are "
                    "today's.")             # said by every page that shows settings which are no longer those of the freeze
SECTION_TITLES = [          # every section in page order; its number on the page is its place here
    "Summary", "Data and target", "Steepness bands (Part A)", "Variable analysis", "Transformation and normalization",
    "Model development", "Candidate specifications", "Test results", "Calibration", "Model comparison",
    "Stability and segments", "Errors", "Unlabelled and freeride runs", "Limits, definitions and provenance"]
PROCESS_LINKS = {  # section -> the step of the process pages that says how it was made (process_text.STEPS); the others have none
    "Data and target": "cleaning", "Variable analysis": "selection", "Transformation and normalization": "transforms",
    "Model development": "tuning", "Candidate specifications": "candidates", "Test results": "test",
    "Calibration": "calibration", "Model comparison": "test", "Stability and segments": "analyses", "Errors": "analyses",
    "Limits, definitions and provenance": "limits"}
TEST_SETS = {"out": "Out-of-resort", "in": "In-resort"}     # test set in metrics.json -> its name on the page
SPLIT_NAMES = {"dev": "Development", "test": "Out-of-resort test", "test_in": "In-resort test"}     # split -> its name

FAMILIES = {  # id of a family or baseline -> its name
    "F1": "ordered logit", "F2": "multinomial logit", "F3": "random forest", "F4": "XGBoost",
    "F5": "XGBoost per threshold", "F6": "neural network", "B0": "class shares", "B1": "slope rule",
    "B2": "slope rank in the group"}
BASELINE_TEXTS = {  # what each baseline does, for its card
    "B0": "the same for every run: the share of each class", "B1": "an ordered logit on the steepness of a run alone",
    "B2": "an ordered logit on how steep a run is beside its neighbours"}
THRESHOLDS = [f"Harder than {name}" for name in mc.CLASS_NAMES[:-1]]    # the yes/no question at each threshold

LIST_NAMES = {  # list of feature_spec.json -> its name on the page
    "linear": "short list for linear models", "linear_full": "full list for linear models", "tree": "list for tree models"}
BLOCK_NAMES = {  # block of predictors (model_config.BLOCKS) -> what is in it; B_alone is a trial of its own
    "A": "slope summary", "B": "steepness bands", "C": "figures from the per-metre samples", "D": "size and shape",
    "E": "surroundings", "F": "OSM tags", "G": "local context", "H": "measurement quality", "I": "aspect",
    "J": "line or area", "X1": "geography", "X2": "words in the name", "B_alone": "steepness bands, beside the slope summary alone"}
GROUP_CONSTANTS = ("grp_n_runs", "grp_vertical_m", "grp_slope_p90_median", "grp_slope_p90_iqr")     # block G: one value per group
BAND_COLUMNS = {  # column of a steepness band -> (what the slope is that of, the band in degrees), in the order of the page
    f"{kind}_{band.replace(' ', '_').replace('-', '_')}_pct": (measured, band)
    for kind, measured in (("slope", "Slope of the ground"), ("along", "Slope along the run"))
    for band in ("10-20", "20-30", "30-40", "40-50", "50-90", "over 20", "over 30", "over 40")}
STAGES = {  # stage of selection_log.csv -> (its name on the page, what it does), in the order they are done
    "allowlist": ("Candidates", "every figure about the terrain and the measurement; never the rating or anything made from it."),
    "quality": ("Quality", f"out goes what is missing for more than {mc.MAX_MISSING_SHARE:.0%} of the runs or the same for more "
                           f"than {mc.MAX_ONE_VALUE_SHARE:.0%} of them."),
    "power": ("Power", f"out goes what says next to nothing about the rating: a mean information value under {mc.MIN_IV:g} and "
                       f"an accuracy ratio under {mc.MIN_UNIVARIATE_AR:g}."),
    "redundancy": ("Repetition", "of predictors that say nearly the same, the strongest stays. Linear lists also lose what does "
                                 "not rise or fall all the way or goes against the expected direction, and then one predictor "
                                 "at a time until none can be worked out from the others (VIF). That is asked of the values as "
                                 "measured, before caps and logarithms. Where one removal is enough for it, the weakest "
                                 "predictor that does it goes, so that a stronger one can stay."),
    "block join": ("Tags, local context, line or area", "OSM tags (F), local context (G) and whether a run is mapped as a line "
                                                        "or an area (J) are tried as whole blocks, and join only if they lower "
                                                        "the RPS by more than one standard error."),
    tm.AGAIN: ("Repetition, once more", "the linear lists are checked again after a block has joined."),
    "pruning": ("Tree pruning", "the list for tree models loses what tells XGBoost no more than random numbers do."),
    tm.BACKWARD: ("Backward elimination", "the list of the ordered logit (F1) loses one predictor at a time, as long as that "
                                          f"hardly costs accuracy, down to {mc.MAX_LINEAR_PREDICTORS} at most.")}
FAMILY_TEXTS = {  # how each family works, and what it guarantees about the expected difficulty when steepness grows
    "F1": "One weighted sum of the predictors says how hard a run is, and three cuts on that scale separate the classes. Each "
          "weight can be read off, but the sum has to work equally at all three cuts.",
    "F2": "A weighted sum of the predictors for each class; the largest wins most of the probability. It does not know that the "
          "classes have an order, so there is no guarantee that more steepness never lowers the expected difficulty.",
    "F3": "The mean of many decision trees, each grown on a random part of the runs and predictors. There is no guarantee that "
          "more steepness never lowers the expected difficulty.",
    "F4": "Many small decision trees, each correcting those before it. They find curves and combinations by themselves, but "
          "there is no guarantee that more steepness never lowers the expected difficulty.",
    "F5": "Three XGBoost models, one for each question \"harder than ..?\". They are held to one rule: when one of the "
          "steepness predictors the rule covers grows and all others stay the same, the probability that the run is harder than "
          "a class never falls, so the expected difficulty never falls either. This holds before a temperature, and the most "
          "probable class can still change to an easier one. The rule covers these predictors, where the model has them: "
          f"{', '.join(mc.MONOTONE_UP)}.",
    "F6": "A small neural network: layers of weighted sums with a bend in between. It can follow any curve, but there is no "
          "guarantee that more steepness never lowers the expected difficulty."}
DIFFERENCE_RULE = ("Under one standard error no difference can be told; from one to two it is slight, and within what chance "
                   "could give.")       # how difference_text words a difference, for the charts and tables of such differences
AREA_NOTE = ("Runs without a resort name go by the resort that most other runs of their group carry. A group in which no run has "
             "one goes by the middle of its runs, as latitude and longitude. The ids of the groups are new with every build of "
             "the dataset.")        # below the tables that name resorts (area_names)
EARLY_STOP_NOTE = (f"For F4 and F5 the runs fitted on include the {mc.EARLY_STOP_SHARE:.0%} of the groups that only decide when "
                   "boosting stops.")       # below the tables that set runs fitted on beside runs held out
MATCH_COLUMNS = [           # the shares of match_rows: (heading, key, format) of their columns
    ("Same rating", "same", "share"), ("Rated harder", "harder", "share"), ("Rated easier", "easier", "share"),
    ("Within 1", "within_one", "share"), ("Within 2", "within_two", "share"), ("Runs", "n", "count")]
MATCH_NOTE = ("Harder (higher) = the most probable class of the model is above the official rating; easier (lower) = below it. "
              "Within 1 and within 2 include the runs rated the same. Runs without an official rating, freeride runs and "
              "left-out runs are not counted.")     # below every table of the shares; without a character that HTML escapes
RATING_NOTE = ("The official rating is the rating in OpenStreetMap, in four classes: novice counts as easy, extreme as "
               "expert.")                   # above the same tables
DIRECTIONS = {1: "harder", -1: "easier", 0: "none"}     # sign of an effect -> what more of the predictor means for a run

METRICS = {  # metric, headline ones first -> (name, format of its values, whether higher or lower is better; "" if neither)
    "accuracy": ("Accuracy", "share", "higher"),
    "within_one": ("Within one class", "share", "higher"),
    "ar": ("Accuracy ratio", "number", "higher"),
    "rmse_score": ("RMSE", "number", "lower"),
    "mse_score": ("MSE", "number", "lower"),
    "qwk": ("Weighted kappa", "number", "higher"),
    "rps": ("RPS", "score", "lower"),
    "n": ("Runs", "count", ""),
    "balanced_accuracy": ("Balanced accuracy", "share", "higher"),
    "f1_macro": ("F1, mean over classes", "number", "higher"),
    "f1_weighted": ("F1, weighted by runs", "number", "higher"),
    "within_two": ("Within two classes", "share", "higher"),
    "gross_error": ("More than one class off", "share", "lower"),
    "under_rate": ("Rated easier", "share", ""),
    "over_rate": ("Rated harder", "share", ""),
    "lwk": ("Weighted kappa, linear weights", "number", "higher"),
    "mcc": ("Matthews correlation", "number", "higher"),
    "kendall_tau": ("Kendall's tau", "number", "higher"),
    "ar_threshold_0": ("Accuracy ratio, harder than easy", "number", "higher"),
    "ar_threshold_1": ("Accuracy ratio, harder than intermediate", "number", "higher"),
    "ar_threshold_2": ("Accuracy ratio, harder than advanced", "number", "higher"),
    "ks_0": ("KS, harder than easy", "number", "higher"),
    "ks_1": ("KS, harder than intermediate", "number", "higher"),
    "ks_2": ("KS, harder than advanced", "number", "higher"),
    "mae_score": ("MAE", "number", "lower"),
    "r2_score": ("R squared", "number", "higher"),
    "mse_class": ("MSE of the predicted class", "number", "lower"),
    "rmse_class": ("RMSE of the predicted class", "number", "lower"),
    "mae_class": ("MAE of the predicted class", "number", "lower"),
    "rps_skill": ("RPS skill over the class shares of these runs", "number", "higher"),
    "log_loss": ("Log loss", "number", "lower"),
    "brier": ("Brier score", "number", "lower"),
    "auc_ovr_macro": ("AUC, each class against the rest", "number", "higher"),
    "ece_0": ("Calibration error, harder than easy", "number", "lower"),
    "ece_1": ("Calibration error, harder than intermediate", "number", "lower"),
    "ece_2": ("Calibration error, harder than advanced", "number", "lower"),
}
CHART_METRICS = ("accuracy", "ar", "rmse_score", "rps")     # headline metrics drawn with their intervals
SCORE_BINS = np.linspace(0, len(mc.CLASS_NAMES) - 1, 31)    # edges of the bars of the expected score
SCORE_QUANTILES = {"5%": 0.05, "25%": 0.25, "Median": 0.5, "75%": 0.75, "95%": 0.95}    # columns of its table
GROUP_SIZES = (1, 2, 5, 10, 20, 50, 100, 200, 500)          # smallest number of runs of each bar of the group sizes
BIAS_BARS = 15              # resorts drawn at each end of the chart of what their misses have in common
BIAS_MIN_RUNS = 5           # resorts with fewer test runs are only in its table, if any has more

FORMULAS = {  # metric -> how it is worked out, with the symbols explained above the table of section 14
    "accuracy": "share of runs with h = y",
    "within_one": "share of runs with |h − y| ≤ 1",
    "ar": "Somers' D of s given y: of all pairs of runs with different ratings, the share that s puts in the right order less "
          "the share it puts in the wrong one. Between two classes it is 2·AUC − 1",
    "rmse_score": "√ mean (y − s)²",
    "mse_score": "mean (y − s)²",
    "qwk": "Cohen's kappa of h and y with weights (h − y)²: 1 − weighted disagreement / the disagreement expected by chance",
    "rps": "mean of ⅓ Σ (P(y ≤ k) − [y ≤ k])² over k = 0, 1, 2, where [..] is 1 if true and 0 if not",
    "n": "number of runs",
    "balanced_accuracy": "mean over the rated classes of the share of their runs with h = y",
    "f1_macro": "mean over the classes of 2·precision·recall / (precision + recall)",
    "f1_weighted": "the same, each class weighted by its number of runs",
    "within_two": "share of runs with |h − y| ≤ 2",
    "gross_error": "share of runs with |h − y| > 1",
    "under_rate": "share of runs with h < y",
    "over_rate": "share of runs with h > y",
    "lwk": "as the weighted kappa, with weights |h − y|",
    "mcc": "correlation between h and y taken as classes without an order: 0 is chance, 1 perfect",
    "kendall_tau": "Kendall's tau-b of s and y: pairs in the right order less pairs in the wrong one, corrected for ties",
    **{f"ar_threshold_{k}": f"2·AUC − 1 of P(y > {k}) for the question whether y > {k}" for k in range(len(THRESHOLDS))},
    **{f"ks_{k}": f"largest gap between the cumulative distributions of P(y > {k}) of the runs with y > {k} and of the others"
       for k in range(len(THRESHOLDS))},
    "mae_score": "mean |y − s|",
    "r2_score": "1 − Σ (y − s)² / Σ (y − mean y)²",
    "mse_class": "mean (y − h)²",
    "rmse_class": "√ mean (y − h)²",
    "mae_class": "mean |y − h|",
    "rps_skill": "1 − RPS / the RPS of giving every run the class shares of these runs",
    "log_loss": "− mean ln p of the rated class",
    "brier": "mean of Σ (p_k − [y = k])² over the four classes; 0 is best, 2 worst",
    "auc_ovr_macro": "mean over the classes of the AUC of p_k for the question whether y = k",
    **{f"ece_{k}": f"Σ (runs in the bin / all runs)·|mean P(y > {k}) − share with y > {k}| over {mc.QUANTILE_BINS} bins of equal "
                   "size"
       for k in range(len(THRESHOLDS))}}
MEASURES = {  # other measures on the page -> how they are worked out
    "95% interval": f"the middle 95% of the results of {mc.BOOTSTRAP_DRAWS:,} bootstrap draws ({mc.QUICK_BOOTSTRAP_DRAWS} in a "
                    "quick run). A draw takes whole groups of runs with replacement, because the runs of a resort are alike.",
    "p value of a difference": "twice the share of the draws in which the difference has the other sign. The corrected one "
                               "allows for comparing three pairs of candidates (Holm).",
    "McNemar's test": "whether the runs that only one of two models gets right are split evenly between the two (exact binomial "
                      "test).",
    "Standard error in cross-validation": "that of the difference per fold, corrected for folds that share their training runs "
                                          "(Nadeau and Bengio).",
    "Weight of evidence (WoE)": "ln (share of the harder runs that are in the bin / share of the other runs that are in it), for "
                                "one of the questions \"harder than ..?\".",
    "Information value (IV)": "Σ (share of the harder runs − share of the other runs)·WoE over the bins; the mean is over the "
                              "three questions.",
    "Variance inflation factor (VIF)": "1 / (1 − R²) of a predictor explained by all the others: 1 means that they say nothing "
                                       "about it.",
    "Population stability index (PSI)": f"Σ (a − e)·ln (a / e) over {mc.QUANTILE_BINS} bins with equal shares of the reference, "
                                        "where e is the share of the reference runs in the bin and a that of the runs compared. "
                                        f"A share under {mc.PSI_FLOOR:g} is raised to {mc.PSI_FLOOR:g}, because 0 has no "
                                        "logarithm.",
    "Calibration slope and intercept": "those of the line that would correct the predictions: logit P(harder) = intercept + "
                                       "slope·logit (predicted probability).",
    "Temperature (T)": "the probabilities become p^(1/T), scaled to add up to 1.",
    "Importance": "the rise of the RPS when the values of one predictor are shuffled among the test runs.",
    "Mean effect (partial dependence)": "the mean expected score when every test run is given the same value of one predictor.",
    "Contribution (SHAP)": "how far a predictor moves the output of an XGBoost model for a run, shared fairly between the "
                           "predictors; the page shows the mean size over the test runs.",
    "Intraclass correlation": "the share of the variance of rating less score that lies between resorts, from an analysis of "
                              "variance."}
SEGMENT_NAMES = {  # segment of segments.csv -> its name on the page
    "mapped_as": "Mapped as", "country": "Country", "longitude_band": "Longitude", "dem_class": "Height data",
    "in_resort": "Inside a mapped resort", "group_size": "Size of the group", "length_band": "Length",
    "grooming_tagged": "Grooming tagged", "gladed": "Tagged as gladed",
    "ctx_missing": "Group too small for local context", "very_short": "Very short", "flat": "Flat",
    "overlaps_longer_run": "Along a longer run", "drawn_uphill": "Drawn uphill", "steep_flag": "Steeper than 100% somewhere",
    "dem_coarse": "Coarse heights (10 m or more)", "mixed_sources": "Several height sources",
    "label_conflict": "Pieces disagree on the rating", "short": "Short", "very_long": "Very long", "is_road": "Also a road",
    "closed_loop": "Closed loop", "aspect_missing": "No compass direction"}
SEGMENT_CHARTS = {  # figure of segments.csv -> (its name, format of its values, how to read its heatmap)
    "accuracy": ("Accuracy", "share", "The share of the runs in the right class; the stronger the colour, the better."),
    "rps": ("RPS", "score", "The error of the probabilities; the stronger the colour, the worse."),
    "ar": ("Accuracy ratio", "number", "How well the score ranks the runs; the stronger the colour, the better."),
    "rmse_score": ("RMSE", "number", "The typical error in classes; the stronger the colour, the worse."),
    "bias": ("Bias", "change", "The mean score less rating: red kinds score above their official rating, blue ones below it.")}
CHECKS = {  # check of sensitivity.csv -> the runs it is about
    "lines_only": "Mapped as a line, no run areas",
    "fine_dem_only": "Without coarse heights (10 m or more)", "no_label_conflict": "Pieces agree on the rating",
    "no_short_flat": "Neither very short nor flat",
    f"min_length_{mc.SENSITIVITY_MIN_LENGTH_M}": f"At least {mc.SENSITIVITY_MIN_LENGTH_M} m long",
    "six_level": "All runs, six classes as in OSM"}

# ---------------------------------------------------------------- colours

# The hues come from the default palette of the dataviz skill. Its validator passes the four classes (but for
# black, which is wanted here) and the three candidates, any two side by side, in both themes.
INK, INK_2, MUTED = "#191919", "#666666", "#adadad"         # text, secondary text, marks in the background
COUNT = "#8f8f8f"                                           # bars that count runs or groups
SURFACE, GRID, AXIS = "#ffffff", "#e7e7e7", "#c2c2c2"       # card behind a figure, grid lines, axis lines
DARK_PAGE = "#0b0b0b"                                       # the page behind the cards in the dark theme; also the words on the
                                                            # grey bar "same", the same in both themes: contrast 4.6
ACCENT = "#ec4647"                                          # the marks to look at among muted ones
CLASS_COLORS = ("#008a17", "#257de0", "#191919", "#e24d8b")     # easy, intermediate, advanced, expert, as on trail signs
GROUND_CLASS_COLORS = ("#008a17", "#2370cd", "#191919", "#c2338a")      # the same on the ground of the 3D page, which is light
                                                            # in both themes: blue and pink are darker there, black stays black
CLASS_SIGNS = ("&#9679;", "&#9632;", "&#9670;", "&#9670;&#9670;")       # circle, square, diamond, two diamonds: the trail signs
MODEL_COLORS = {"candidate_1": "#6a4ce2", "candidate_2": "#f47230", "candidate_3": "#00b894",
                "B0": "#b5b5b5", "B1": "#666666", "B2": "#8f8f8f"}      # the baselines are grey
MODEL_DASHES = {"B0": "dot", "B1": "dash", "B2": "dashdot"}     # line style of the baselines; candidates have solid lines
SHADES = ("#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e")    # low to high; from the middle on, text on them is light
DIVERGING = ("#1757ac", "#6aabf1", "#efefef", "#ed847d", "#a12528")     # below 0, 0 and above it; both arms equally light
SIDES = ("#257de0", ACCENT)                                 # resorts that rate easier (left of 0) and harder than the model
DIFFERENCE_COLORS = {  # the model's class beside the official one: easier or harder by one class (1), or by two or more (2)
    "easier2": "#4a2fb0", "easier1": "#7a5fe0", "same": "#7d7a74", "harder1": "#c44a08", "harder2": "#7a2c02",
    "none": "#5c5953"}                                      # none: there are no two classes to compare
BAND_COLORS = {  # theme -> colours of the steepness bands: under 10, 10-20, 20-30, 30-40, and 40 degrees or more
    "light": ["#7cc4b4", "#48a693", "#1f8a78", "#0b6456", "#053d34"],
    "dark": ["#14705f", "#1f9682", "#43b8a3", "#86d7c6", "#cdf3ea"]}
SOURCES = {  # set of runs in metrics.json, stability -> (its name, colour and symbol in the chart of the gaps)
    "train": ("Runs fitted on", COUNT, "circle-open"), "oof": ("Held out in development", INK_2, "circle"),
    "out": (SPLIT_NAMES["test"], ACCENT, "diamond"), "in": (SPLIT_NAMES["test_in"], "#257de0", "square")}
DARK_COLORS = {  # colour in the light theme -> in the dark one
    **dict(zip(SHADES, reversed(SHADES))),      # so that low values stay close to the background
    INK: "#efefef", INK_2: "#9c9c9c", MUTED: "#5c5c5c", SURFACE: "#191919", GRID: "#303030", AXIS: "#474747",
    ACCENT: "#eb6263", "#008a17": "#0aac23", "#257de0": "#338ced", "#e24d8b": "#e24d8b", "#6a4ce2": "#9887ef",
    "#f47230": "#e76624", "#00b894": "#00a888", "#b5b5b5": "#565656", "#8f8f8f": "#767676",
    "#efefef": "#383838", "#ed847d": "#a12528", "#a12528": "#ed847d",       # the middle and the red arm of DIVERGING
    **{DIFFERENCE_COLORS[key]: DIFFERENCE_COLORS[key] for key in ("easier1", "same", "harder1")},   # clear on both cards
    DARK_PAGE: DARK_PAGE}                   # words on a bar that stays as it is

AXIS_STYLE = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False, "automargin": True,
              "title": {"standoff": 8}}         # both axes of every chart
TEMPLATE = go.layout.Template(layout={  # how every figure looks
    "font": {"family": "system-ui, -apple-system, 'Segoe UI', sans-serif", "size": 12, "color": INK_2},
    "paper_bgcolor": SURFACE, "plot_bgcolor": SURFACE, "xaxis": AXIS_STYLE, "yaxis": AXIS_STYLE, "bargap": 0.25,
    "margin": {"l": 56, "r": 16, "t": 48, "b": 48}, "hoverlabel": {"bgcolor": SURFACE, "font": {"color": INK}},
    "legend": {"orientation": "h", "x": 0, "y": 1, "yref": "container", "yanchor": "top", "itemsizing": "constant",
               "traceorder": "normal"},
    "uirevision": "keep"})      # zoom and hidden series survive a change of theme
PLOT_CONFIG = {"responsive": True, "displaylogo": False,
               "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]}    # plotly's own controls


# ---------------------------------------------------------------- the look that all pages share

PAGES = {  # page -> (its file, its name in the bar at the top); all files lie in one folder
    "dashboard": (OUTPUT_NAME, "Results"), "resorts": ("difficulty_model_resorts.html", "3D resorts"),
    "process": ("difficulty_model_process.html", "How it was made"), "groups": ("difficulty_model_groups.html", "Resort groups")}


def color_variables(dark: bool) -> str:
    """The colours of the page and of the models as CSS variables, for one theme."""
    names = {"ink": INK, "ink-2": INK_2, "surface": SURFACE, "grid": GRID, "axis": AXIS, **MODEL_COLORS}
    return " ".join(f"--{name}: {DARK_COLORS[color] if dark else color};" for name, color in names.items())


DARK_THEME = f"color-scheme: dark; {color_variables(dark=True)} --page: {DARK_PAGE}; --border: rgba(255,255,255,.10);"  # as CSS
PAGE_CSS = f"""\
:root {{ color-scheme: light; {color_variables(dark=False)} --page: #f9f9f9; --border: rgba(11,11,11,.10);
  --good: #0aac23; --critical: #dc3c3d; --warning: #fbb315; }}
@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) {{ {DARK_THEME} }} }}
:root[data-theme="dark"] {{ {DARK_THEME} }}
""" + """\
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
a { color: inherit; }
h1 { font-size: 26px; line-height: 1.2; margin: 0 0 4px; }
h2 { font-size: 21px; margin: 0; }
h3 { font-size: 16px; margin: 32px 0 6px; }
h4 { font-size: 14px; margin: 0; }
p { margin: 0 0 10px; max-width: 80ch; overflow-wrap: anywhere; }
button { font: inherit; color: inherit; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 6px 10px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--grid); }
th { position: sticky; top: 0; background: var(--surface); color: var(--ink-2); font-weight: 500; vertical-align: bottom; }
.numeric { text-align: right; font-variant-numeric: tabular-nums; }
.small { color: var(--ink-2); font-size: 13px; }
.box, .banner { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; }
.box { padding: 16px; margin: 0 0 16px; }
.banner { padding: 12px 16px; margin: 0 0 10px; border-left: 4px solid var(--warning); }
.banner p { margin: 0; }
.badge { display: inline-block; margin-left: 6px; padding: 0 7px; border: 1px solid var(--axis); border-radius: 9px;
  font-size: 12px; font-weight: 500; color: var(--ink); white-space: nowrap; }
.chip { display: inline-block; width: 10px; height: 10px; margin-right: 7px; border-radius: 3px; }
""" + "".join(f".chip.{model} {{ background: var(--{model}); }}\n" for model in MODEL_COLORS) + """\
.theme { white-space: nowrap; padding: 6px 12px; border: 1px solid var(--border); border-radius: 6px; background: var(--surface);
  cursor: pointer; }
nav.pages { display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: center; padding: 8px 24px; font-size: 14px;
  background: var(--surface); border-bottom: 1px solid var(--border); }
nav.pages a { padding: 5px 10px; border-radius: 6px; color: var(--ink-2); text-decoration: none; }
nav.pages a:hover, nav.pages a:focus-visible { background: var(--page); color: var(--ink); }
nav.pages a[aria-current] { color: var(--ink); font-weight: 600; border-radius: 6px 6px 0 0;
  box-shadow: inset 0 -3px 0 var(--ink); }
nav.pages .theme { margin-left: auto; }
@media (max-width: 1000px) { nav.pages { padding: 8px 16px; } }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
@media print { nav.pages { display: none; } }"""       # finished text for the <style> of any page, not a template

THEME_JS = """\
// The theme is that of the system until the reader chooses one with the button in the bar at the top. A page that draws in the
// colours of the theme asks isDark(), and draws again when the document gets the event "themechange".
const isDark = (() => {
  const root = document.documentElement, system = matchMedia("(prefers-color-scheme: dark)");
  const dark = () => (root.dataset.theme || (system.matches ? "dark" : "light")) === "dark";
  const changed = () => document.dispatchEvent(new Event("themechange"));
  const follow = () => {                                      // what the reader chose, on this page or another
    try {                                                     // the storage may be blocked for a file opened from disk
      const stored = localStorage.getItem("theme");
      if (stored === "light" || stored === "dark") root.dataset.theme = stored;
    } catch (error) {} };
  follow();
  addEventListener("pageshow", event => {                     // the browser's "back" can show a page as it was left
    const before = dark();
    if (event.persisted) follow();
    if (dark() !== before) changed(); });
  system.addEventListener("change", () => { if (!root.dataset.theme) changed(); });
  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("theme").onclick = () => {
      root.dataset.theme = dark() ? "light" : "dark";
      try { localStorage.setItem("theme", root.dataset.theme); } catch (error) {}
      changed(); }; });
  return dark; })();"""        # for a <script> in the <head>, so that a dark page is dark from the start; its one name is isDark


# For the <style> of a page: the look of the tables that TABLE_MACROS writes. Finished text, like PAGE_CSS.
TABLE_CSS = """\
.how, .note, .detail { color: var(--ink-2); font-size: 13px; }
.how, .note { margin: 2px 0 10px; }
.note { margin-top: 10px; }
.scroll { overflow: auto; max-height: 520px; }
.scroll::-webkit-scrollbar { width: 10px; height: 10px; }       /* so that it is seen even where the system hides it */
.scroll::-webkit-scrollbar-thumb { border: 2px solid var(--surface); border-radius: 5px; background: var(--axis); }
.scroll::-webkit-scrollbar-corner { background: transparent; }
.frame { position: relative; }
.frame.more::after { content: ""; position: absolute; inset: 0 0 10px auto; width: 20px; pointer-events: none;
  background: linear-gradient(to right, transparent, var(--axis)); opacity: .6; }
.wider { margin: 0 0 6px; }
th button { padding: 0; border: 0; background: none; text-align: inherit; cursor: pointer; }
th button::after { content: "\\00a0\\2195"; opacity: .45; }
th[aria-sort="ascending"] button::after { content: "\\00a0\\2191"; opacity: 1; }
th[aria-sort="descending"] button::after { content: "\\00a0\\2193"; opacity: 1; }
.short { white-space: nowrap; }
.long { min-width: 230px; }
.detail { display: block; font-size: 12px; white-space: nowrap; }
tr.marked td { background: var(--page); font-weight: 600; }
.good::before { content: "\\2713  "; color: var(--good); font-weight: 700; }
.critical::before { content: "\\2715  "; color: var(--critical); font-weight: 700; }
.warning::before { content: "\\25B2  "; color: var(--warning); font-weight: 700; }
td a + a { margin-left: 8px; }"""

# For the template of a page: table_of(table) writes a table of make_table, shown(cell) one of its cells. A link that starts
# with # stays on the page; any other opens a new tab.
TABLE_MACROS = """\
{% macro link_to(link) %}<a href="{{ link.href }}"
{%- if link.href[0] != "#" %} target="_blank" rel="noopener"{% endif %}
{%- if link.title %} title="{{ link.title }}"{% endif %}>{{ link.text }}</a>{% endmacro %}
{% macro shown(cell) %}{% if cell.model %}<span class="chip {{ cell.model }}"></span>{% endif %}
{% if cell.status %}<span class="{{ cell.status }}">{{ cell.text }}</span>
{% elif cell.href %}{{ link_to(cell) }}{% else %}{{ cell.text }}{% endif %}
{% for link in cell.links %}{{ link_to(link) }}
{% endfor %}
{% if cell.detail %}<span class="detail">{{ cell.detail }}</span>{% endif %}{% endmacro %}
{% macro table_of(table) %}<p class="small wider" hidden>This table is wider than its box: scroll it sideways to see every
 column.</p><div class="frame"><div class="scroll"><table class="sortable"><thead><tr>
{% for column in table.columns %}<th scope="col"{% if column.numeric %} class="numeric"{% endif %}><button type="button">
{{- column.label }}</button></th>{% endfor %}</tr></thead><tbody>
{% for row in table.rows %}<tr{% if row.mark %} class="marked"{% endif %}>
{% for cell in row.cells %}
<td class="{{ 'numeric' if table.columns[loop.index0].numeric }}{{ ' short' if cell.text | length < 20 }}
{{- ' long' if cell.text | length > 40 }}"
 data-sort="{{ cell.sort if cell.sort is not none else '' }}">{{ shown(cell) }}
{% if loop.first and row.mark %}<span class="badge">{{ row.mark }}</span>{% endif %}</td>{% endfor %}</tr>
{% endfor %}</tbody></table></div></div>{% endmacro %}
"""

# For a <script> at the end of a page: a click on the head of a column sorts its table, and a table too wide for its box says so.
TABLE_JS = """\
// A table wider than its box says so, and has a shade at the edge behind which there are more columns.
const checkWidth = box => {
  const hidden = box.scrollWidth - box.clientWidth, frame = box.parentElement;
  frame.previousElementSibling.hidden = hidden < 2;
  frame.classList.toggle("more", box.scrollLeft < hidden - 1); };
const widths = new ResizeObserver(entries => entries.forEach(entry => checkWidth(entry.target)));
document.querySelectorAll(".scroll").forEach(box => { widths.observe(box); box.onscroll = () => checkWidth(box); });
document.querySelectorAll(".sortable th button").forEach(button => button.onclick = () => {
  const head = button.parentElement, body = head.closest("table").tBodies[0], column = head.cellIndex;
  const down = head.getAttribute("aria-sort") === "ascending", value = row => row.cells[column].dataset.sort;
  head.parentElement.querySelectorAll("th").forEach(other => other.removeAttribute("aria-sort"));
  head.setAttribute("aria-sort", down ? "descending" : "ascending");
  const compare = (a, b) => a === "" || b === "" ? (a === "") - (b === "")      // no value: always at the end
    : (down ? -1 : 1) * (isNaN(a) || isNaN(b) ? a.localeCompare(b) : a - b);
  body.append(...[...body.rows].sort((a, b) => compare(value(a), value(b)))); });"""

# For the <script> of a page that draws figures: themed(part) gives a part of a figure the colours of the theme. Needs THEME_JS.
THEMED_JS = f"const DARK = {json.dumps(DARK_COLORS)};\n" + """\
const themed = part => isDark()
  ? JSON.parse(JSON.stringify(part).replace(/#[0-9a-f]{6}\\b/gi, color => DARK[color.toLowerCase()] || color)) : part;"""


def top_bar(current: str) -> str:
    """The bar at the top of every page.

    Args:
        current: The page it stands on (PAGES).

    Returns:
        HTML with a link to each page, by its file name alone, and the button for the theme (THEME_JS).
    """
    links = [f'<a href="{file}"' + (' aria-current="page"' if page == current else "") + f">{name}</a>"
             for page, (file, name) in PAGES.items()]
    return (f'<nav class="pages" aria-label="Pages">{"".join(links)}'
            '<button type="button" class="theme" id="theme">Light or dark</button></nav>')


def first_without_md5(*files: tuple[str, dict]) -> str:
    """Find a file that does not say which candidates it is about, so that it can't be compared with another.

    Args:
        *files: The name and the content of each file.

    Returns:
        "<name> has no candidates_md5" for the first one without it, or "" when all have it.
    """
    return next((f"{name} has no candidates_md5" for name, content in files if content.get("candidates_md5") is None), "")


def way_out(problem: str, frozen: dict, quick: bool) -> str:
    """Say what is wrong with the files of a training and how to mend it (evaluate_models.refusal).

    Args:
        problem: What is wrong, without a full stop.
        frozen: The content of candidates.json. Uses openings: once there is one, training again is no way out.
        quick: Whether these are the results of a quick run.

    Returns:
        One or more sentences with their full stops.
    """
    return ev.refusal(problem, frozen, train_command(quick)).removesuffix(".") + "."


def was_tested(frozen: dict) -> bool:
    """Tell whether the frozen candidates were scored on the test runs (evaluate_models.was_scored).

    Args:
        frozen: The content of candidates.json.

    Returns:
        True when the last opening was for them and was completed; False also when nobody can tell, because the file has no
        candidates_md5.
    """
    return not first_without_md5(("candidates.json", frozen)) and ev.was_scored(frozen)


def results_problem(frozen: dict | None, metrics: dict | None) -> str:
    """Say so when the test results are not those of the frozen candidates.

    Args:
        frozen: The content of candidates.json, or None.
        metrics: The content of metrics.json, or None.

    Returns:
        A sentence, or "" when the two belong together or one of them is missing. Two that can't be compared, because one has
        no candidates_md5, never count as belonging together.
    """
    if frozen is None or metrics is None:
        return ""
    unknown = first_without_md5(("metrics.json", metrics), ("candidates.json", frozen))
    if unknown:
        return f"Nobody can tell which models the test numbers are about, because {unknown}."
    if metrics["candidates_md5"] == frozen["candidates_md5"]:
        return ""
    return ("The test numbers come from an earlier freeze: metrics.json was made for other candidates than those now in "
            "candidates.json.")


def viewer_link(osm_key: str) -> str:
    """The address of a run in the 3D page, from any page beside it. The page finds the resort by itself. Use it for run lines
    only: that page leaves out every run area that a run line stands for, and nothing here tells which those are."""
    return f"{PAGES['resorts'][0]}#run={osm_key}"


def viewer_problem(frozen: dict | None, manifest: dict | None, metrics: dict | None, quick: bool) -> str:
    """Say so when the 3D page is not about the frozen candidates, or does not know that they were tested.

    Args:
        frozen: The content of candidates.json, or None.
        manifest: The record of the 3D page (VIEWER_RECORD), or None.
        metrics: The content of metrics.json, or None.
        quick: Whether these are the results of a quick run, whose 3D page always holds the real test runs back.

    Returns:
        What is wrong and how to mend it, or "" when the two belong together or one of them is missing. Two that can't be
        compared, because one has no candidates_md5, never count as belonging together.
    """
    if frozen is None or manifest is None:
        return ""
    again, unknown = "Run difficulty_model/resort_viewer.py again.", "Nobody can tell which models the 3D page shows, because"
    if lost := first_without_md5(("candidates.json", frozen)):
        return way_out(f"{unknown} {lost}", frozen, quick)      # resort_viewer.py can't start without it either
    if lost := first_without_md5((VIEWER_RECORD, manifest)):
        return f"{unknown} {lost}. {again}"
    if manifest["candidates_md5"] != frozen["candidates_md5"]:
        return f"The 3D page shows other models than this page. {again}"
    tested = not quick and metrics is not None and not results_problem(frozen, metrics) and was_tested(frozen)
    if tested and not manifest.get("opened", True):
        return f"The 3D page was built before the final test and still holds back the test runs. {again}"
    return ""


def training_problem(frozen: dict | None, development: dict | None) -> str:
    """Say so when the development figures are not from the training that froze the candidates.

    Args:
        frozen: The content of candidates.json, or None. Uses candidates_md5 and openings.
        development: The content of development.json, or None. Uses candidates_md5 and quick.

    Returns:
        What is wrong and how to mend it (way_out), or "" when the two belong together or one of them is missing. Two that
        can't be compared, because one has no candidates_md5, never count as belonging together.
    """
    if frozen is None or development is None:
        return ""
    unknown = first_without_md5(("candidates.json", frozen), ("development.json", development))
    if unknown:
        problem = f"Nobody can tell whether development.json and candidates.json are from the same training, because {unknown}"
    elif development["candidates_md5"] != frozen["candidates_md5"]:
        problem = "development.json and candidates.json do not belong together, because they are from different trainings"
    else:
        return ""
    return way_out(problem, frozen, development["quick"])


def data_problem(frozen: dict | None, development: dict | None, metrics: dict | None, signature: list[int] | None) -> str:
    """Say so when the dataset is not the one the results were made from. Its groups then have other ids than theirs.

    Size and time can't tell whether the modelled runs are other ones too, but evaluate_models.py can (freeze_problem), and it
    goes on without a training and without another look at the test runs when they are the same. So that is the first
    advice, and what costs more comes with its condition.

    Args:
        frozen: The content of candidates.json, or None. Uses candidates_md5 and openings, for the way out.
        development: The content of development.json, or None. Uses inputs and quick, when there are no metrics.
        metrics: The content of metrics.json, or None. Uses inputs. It counts before development: evaluate_models.py
            goes on only with a dataset whose modelled runs are those of the training.
        signature: Size and time of last change of difficulty_model_data.csv, as load_artifacts gives them, or None.

    Returns:
        What is wrong and how to mend it, or "" when the file is that of the results or something is missing.
    """
    recorded = (metrics or development or {}).get("inputs", {}).get(Path(tm.DATA_NAME).stem)
    if recorded is None or signature is None or [recorded["size"], recorded["mtime_ns"]] == signature:
        return ""
    quick = (metrics or development).get("quick", False)
    problem, training = f"{tm.DATA_NAME} is not the file the results were made from", train_command(quick)
    same = f"If {tm.DATA_NAME} was only written again, with the same modelled runs, "
    if frozen is None:
        advice = f"Run {training} again."                       # evaluate_models.py can't start without candidates.json
    else:
        if quick:
            advice = f"Run difficulty_model/evaluate_models.py --quick again. {same}nothing else is needed."
        elif was_tested(frozen):
            advice = (f"Run difficulty_model/evaluate_models.py --final-test again. If {ev.PREDICTIONS_NAME} is missing, "
                      "restore it first, because without it the test sets would be opened again. "
                      f"{same}nothing else is needed: it works on from the stored predictions and does not open the test sets "
                      "again.")
        else:
            advice = (f"Run difficulty_model/evaluate_models.py without --final-test: it opens nothing. {same}it finds no "
                      "fault with the models, and they can be tested as they are.")
        last_resort = way_out(problem, frozen, quick).removeprefix(f"{problem}; ")
        advice += f" Only if the modelled runs changed, {last_resort}"
    return (f"{problem}. {advice} Until then, what the page says about the data can be about other runs than the results, and "
            "groups go by their id alone, because every build of the dataset numbers them anew.")


def opening_words(frozen: dict, metrics: dict | None, quick: bool) -> str:
    """Say how far the final test is. Every page says it with these words and with no others.

    Args:
        frozen: The content of candidates.json. Uses candidates_md5 and openings.
        metrics: The content of metrics.json, or None.
        quick: Whether these are the results of a quick run, which never opens the test sets.

    Returns:
        A sentence without its full stop.
    """
    if quick:
        return "Smoke test with pretend test runs; the real test sets stay closed"
    openings = frozen["openings"]
    if not openings:
        return "The test sets have not been opened yet"
    last = openings[-1]["opened_at"][:10]
    if unknown := first_without_md5(("candidates.json", frozen)):
        return f"The test sets were opened on {last}, but nobody can tell for which candidates, because {unknown}"
    if openings[-1]["candidates_md5"] != frozen["candidates_md5"]:
        return "The test sets were opened for earlier candidates; those shown here are not tested yet"
    if not was_tested(frozen) or metrics is None or results_problem(frozen, metrics):
        return f"The test sets were opened on {last}, but the results are not finished"
    return "The test sets were opened " + (f"{len(openings)} times, last on {last}" if len(openings) > 1 else f"on {last}")


def freeze_line(frozen: dict | None, metrics: dict | None, quick: bool) -> str:
    """The line under the title of every page: which models it is about, and how far their test is.

    Args:
        frozen: The content of candidates.json, or None.
        metrics: The content of metrics.json, or None.
        quick: Whether these are the results of a quick run.

    Returns:
        For example "Models frozen 2026-12-23, 1a2b3c4d. The test sets have not been opened yet." The code is the start
        of candidates_md5; when the file has none, the line says so in its place.
    """
    if frozen is None:
        return "No trained models yet."
    code = first_without_md5(("candidates.json", frozen)) or frozen["candidates_md5"][:8]
    return (f"Models frozen {frozen['frozen_at'][:10]}, {code}. "
            f"{opening_words(frozen, metrics, quick)}.")


# ---------------------------------------------------------------- reading the results

NEEDED_KEYS = {  # place in metrics.json ("*" stands for every entry there) -> the keys the page reads there; outer places first
    "": ("overall", "intervals", "per_class", "confusion", "deciles", "curves", "paired", "vs_baselines", "mcnemar", "agreement",
         "calibration", "in_vs_out", "notes", "stability", "psi", "interpretation", "group_bias", "merge_check",
         "largest_group_effect", "score_only", "bootstrap", "candidates_md5", "config_hash", "inputs", "finished"),
    **dict.fromkeys(("overall", "intervals", "per_class", "confusion", "deciles", "curves", "paired", "vs_baselines", "mcnemar",
                     "agreement", "calibration"), tuple(TEST_SETS)),
    **dict.fromkeys(("overall.*", "intervals.*", "per_class.*", "confusion.*", "deciles.*", "curves.*", "calibration.*",
                     "in_vs_out", "stability"), tm.MODEL_NAMES),
    "overall.*.*": tuple(METRICS), "intervals.*.*": mm.HEADLINE_METRICS, "intervals.*.*.*": ("low", "high"),
    "per_class.*.*.*": ("class", "precision", "recall", "f1", "support"),
    "deciles.*.*": ("rows", "monotone"),
    "deciles.*.*.rows.*": ("decile", "n", "mean_score", "mean_true_class", *(f"share_{k}" for k in range(len(mc.CLASS_NAMES)))),
    "curves.*.*.*": ("threshold", "roc", "cap"), "curves.*.*.*.roc": ("x", "y"), "curves.*.*.*.cap": ("x", "y"),
    "paired.*.*": ("a", "b", "metric", "mean_diff", "low", "high", "p_value", "p_holm", "distinguishable"),
    "vs_baselines.*.*": ("a", "b", "metric", "mean_diff", "low", "high"),
    "mcnemar.*.*": ("a", "b", "both_right", "only_a_right", "only_b_right", "both_wrong", "p_value"),
    "agreement.*": ev.CANDIDATES, "agreement.*.*": ev.CANDIDATES,
    "calibration.*.*": ("scaled", "raw"), "calibration.*.*.*": ("thresholds", "class_shares"),
    "calibration.*.*.*.thresholds.*": ("threshold", "ece", "slope", "intercept", "points"),
    "calibration.*.*.*.thresholds.*.points.*": ("n", "mean_p", "observed"),
    "calibration.*.*.*.class_shares": ("predicted", "observed"),
    "in_vs_out.*": mm.HEADLINE_METRICS, "in_vs_out.*.*": ("out", "in", "diff", "low", "high"),
    "notes": ("rps_skill", "paired", "vs_baselines", "mcnemar", "sensitivity"),
    "stability.*": mm.HEADLINE_METRICS, "stability.*.*": tuple(SOURCES),
    "psi": ("scores", "predictors"), "psi.scores": ev.CANDIDATES,
    "psi.scores.*": ("out", "in", "unlabelled", "freeride", "us_vs_canada", "fine_vs_coarse_dem"),
    "psi.predictors.*": ("variable", "lists", "psi", "missing_development", "missing_out"),
    "interpretation": ("coefficients", "importance", "partial_dependence", "contributions"),
    "interpretation.coefficients": ("family", "rows"), "interpretation.coefficients.rows.*": ("column", "variable"),
    "interpretation.importance": ev.CANDIDATES, "interpretation.importance.*.*": ("variable", "importance", "sd"),
    "interpretation.partial_dependence": ev.CANDIDATES, "interpretation.partial_dependence.*.*": ("variable", "x", "score"),
    "interpretation.contributions.*.*": ("variable", "mean"),
    "group_bias": ev.CANDIDATES, "group_bias.*": ("icc", "rows"),
    "group_bias.*.rows.*": ("unit", "group_id", "n", "mean_residual"),
    "merge_check": ev.CANDIDATES, "merge_check.*": ("novice_vs_easy", "expert_vs_extreme"),
    "merge_check.*.novice_vs_easy": ("auc", "n_novice", "n_easy"),
    "merge_check.*.expert_vs_extreme": ("auc", "n_expert", "n_extreme"),
    "largest_group_effect": ("group_id", "n", "share", *tm.MODEL_NAMES),
    **{f"largest_group_effect.{model}": ("with", "without") for model in tm.MODEL_NAMES},
    **{f"largest_group_effect.{model}.*": mm.HEADLINE_METRICS for model in tm.MODEL_NAMES},
    "score_only": ("covariate_shift_auc", "n", "candidates"), "score_only.n": ("development", "unlabelled", "freeride"),
    "score_only.candidates": ev.CANDIDATES, "score_only.candidates.*": ("development", "unlabelled", "freeride"),
    "score_only.candidates.*.*": ("class_shares", "mean_score"),
    **{f"score_only.candidates.*.{kind}": ("psi",) for kind in ("unlabelled", "freeride")},
    "bootstrap": ("draws", "seeds"), "bootstrap.seeds": tuple(TEST_SETS), "inputs.*": ("path", "size", "mtime_ns")}
COEFFICIENT_KEYS = {  # family of candidate 1 -> the keys that only its coefficients have, as in NEEDED_KEYS
    "F1": {"interpretation.coefficients": ("thresholds",),
           "interpretation.coefficients.rows.*": ("coef", "se_cluster", "z", "p", "odds_ratio")},
    "F2": {"interpretation.coefficients.rows.*": ("mean_effect", *(f"coef_{k}" for k in range(len(mc.CLASS_NAMES))))}}
NEEDED_COLUMNS = {  # table that evaluate_models.py writes -> the columns the page reads
    "test_predictions": ("model", "test_set", "y", *(f"p{k}" for k in range(len(mc.CLASS_NAMES)))),
    "segments": ("test_set", "segment", "value", "model", "n", *SEGMENT_CHARTS),
    "sensitivity": ("check", "fit", "test_set", "left_out", "model", "n_train", "n_test", *mm.HEADLINE_METRICS,
                    "constant_predictors", "note"),
    "difficulty_model_errors": (
        "osm_key", "name", "resort", "mapped_as", "rating", "rated", "predicted", "score", "error", "test_set", "label_conflict",
        "length_m", "vertical_m", "slope_p90_deg", "steepest_100m_deg", "osm_link", "map_link", "member_links")}
NEEDED_ROWS = {  # table that evaluate_models.py writes -> a column and a value that some row must have: a text explains them
    "segments": ("segment", "mapped_as"), "sensitivity": ("check", "lines_only")}


def missing_key(name: str, content: dict | pd.DataFrame) -> str | None:
    """Find what the page reads but a result does not hold, because an older evaluate_models.py wrote it.

    Args:
        name: The result, a key of EVALUATION_FILES.
        content: What its file holds.

    Returns:
        The first column that is missing, or else the value of NEEDED_ROWS that no row has; for metrics.json the place of the
        first key, such as "overall.out.B1.rps". None if all are there. A sensitivity.csv without any row lacks nothing: it is
        written like that when the settings changed since the freeze.
    """
    def lost(needed: dict[str, tuple]) -> str | None:
        """The first key that is not at its place, for places and keys as in NEEDED_KEYS."""
        for place, keys in needed.items():
            found = {"": content}                       # way to an entry -> the entry
            for step in place.split(".") if place else []:
                found = {f"{way}{key}.": inner for way, entry in found.items()
                         for key, inner in (entry.items() if isinstance(entry, dict) else enumerate(entry or []))
                         if step in ("*", key)}
            for (way, entry), key in itertools.product(found.items(), keys):
                if key not in (entry or {}):
                    return f"{way}{key}"
        return None

    if name == "metrics":
        return lost(NEEDED_KEYS) or lost(COEFFICIENT_KEYS.get(content["interpretation"]["coefficients"]["family"], {}))
    missing = next((column for column in NEEDED_COLUMNS[name] if column not in content), None)
    if missing or name not in NEEDED_ROWS or (name == "sensitivity" and content.empty):
        return missing
    column, value = NEEDED_ROWS[name]
    return None if (content[column] == value).any() else value


def load_artifacts(model_dir: Path) -> dict:
    """Read every saved file the page shows.

    Args:
        model_dir: The folder of the results. When it is called "quick", the dataset files (DATASET_FILES)
            are looked for in its parent too. All other files must be in model_dir itself: those in the
            parent are the results of the full run.

    Returns:
        One entry per name in ARTIFACTS: the content of the JSON file, the table of the CSV file, or None
        when there is no such file, it is about other candidates, or it is outdated. Results of other candidates count as
        such, whatever else they lack. Also:
          outdated: The results of an older evaluate_models.py for the present candidates, which lack something the page
            reads: name -> the first key, column or kind of row that is missing (missing_key).
          other_candidates: What drop_other_candidates set aside: name -> why.
          folder: model_dir.
          quick: Whether these are the results of a quick run.
          data_folder: The folder the dataset files belong in.
          found: Sorted names of the files that are there.
          signatures: Size and time of last change of each of them, by file name.
          viewer: The record of the 3D page (VIEWER_RECORD) in model_dir, or None. It is no result, so it is not in
            found and leaves no gap, and that of the full run never stands in for it.
          viewer_signature: Its size and time of last change, or None.
          page_ratings: The table of PAGE_RATINGS in model_dir, or None. Like the record, it is no result.
          page_ratings_signature: Its size and time of last change, or None.
    """
    quick = model_dir.name == "quick"
    data_folder = model_dir.parent if quick else model_dir
    art = {"folder": model_dir, "quick": quick, "data_folder": data_folder, "signatures": {}, "outdated": {}}
    for name, file_name in ARTIFACTS.items():
        folders = (model_dir, data_folder) if name in DATASET_FILES else (model_dir,)
        path = next((folder / file_name for folder in folders if (folder / file_name).exists()), None)
        if path is None:
            art[name] = None
            continue
        art[name] = read_json(path) if path.suffix == ".json" else mc.read_table(path)
        art["signatures"][file_name] = [path.stat().st_size, path.stat().st_mtime_ns]
    record, ratings = model_dir / VIEWER_RECORD, model_dir / PAGE_RATINGS
    signature, ratings_signature = (
        [path.stat().st_size, path.stat().st_mtime_ns] if path.exists() else None for path in (record, ratings))
    # Whose results they are is asked first: only metrics.json tells, and it would be set aside if it lacked a key.
    art = drop_other_candidates(
        art | {"found": sorted(art["signatures"]), "viewer": read_json(record), "viewer_signature": signature,
               "page_ratings": mc.read_table(ratings) if ratings.exists() else None,
               "page_ratings_signature": ratings_signature})
    for name in EVALUATION_FILES:
        missing = None if art[name] is None else missing_key(name, art[name])
        if missing is not None:
            art["outdated"][name], art[name] = missing, None
    return art


def drop_other_candidates(art: dict) -> dict:
    """Set aside what is not about the frozen candidates, so that no section can show it as theirs.

    Args:
        art: The artifacts, as load_artifacts reads them. What was set aside before stays so.

    Returns:
        A copy with other_candidates (name -> a text that says why and what to run). The artifacts named there are None: all
        results of evaluate_models.py when metrics.json is that of other candidates or does not say whose it is
        (results_problem), and WITH_CANDIDATES when development.json is from another training or nobody can tell
        (training_problem). When it is candidates.json that does not say whose it is, both are set aside, and the way out is
        that of a training (way_out), because evaluate_models.py can't test such candidates.
    """
    aside = dict(art.get("other_candidates", {}))
    problem = results_problem(art["candidates"], art["metrics"])
    if problem:
        text = (way_out(problem.removesuffix("."), art["candidates"], art["quick"])
                if first_without_md5(("candidates.json", art["candidates"])) else
                f"{problem} Run {command(art, 'evaluate_models.py')} to test these.")
        aside |= dict.fromkeys(EVALUATION_FILES, text)
    problem = training_problem(art["candidates"], art["development"])
    if problem:
        aside |= dict.fromkeys(WITH_CANDIDATES, problem)
    return art | dict.fromkeys(aside) | {"other_candidates": aside}


def rules(art: dict) -> dict:
    """All that decides what the page looks like: settings, code, plotly, and the files that were found, as they are."""
    modules = (mc, mm, tm, ev, clean_dataset, build_dataset)
    return {"config_hash": mc.config_hash(),
            "code_md5": build_dataset.code_md5(__file__, *(module.__file__ for module in modules)), "plotly": plotly.__version__,
            "quick": art["quick"], "found": art["found"], "signatures": art["signatures"], "viewer": art["viewer_signature"],
            "page_ratings": art["page_ratings_signature"]}


def rules_hash(art: dict) -> str:
    """The md5 of rules(). It is stored in the page, which is built again when it changes."""
    return hashlib.md5(json.dumps(rules(art), sort_keys=True).encode()).hexdigest()


def stored_hash(path: Path) -> str | None:
    """The rules_hash a page was built with, or None if there is no page or it has none."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as page:
        found = re.search(r'<meta name="rules-hash" content="(\w+)">', page.read(5000))     # it is near the top
    return found and found.group(1)


def train_command(quick: bool) -> str:
    """The command that trains the models, for a quick run or a full one."""
    return f"difficulty_model/train_models.py{' --quick' if quick else ''}"


def command(art: dict, script: str) -> str:
    """The command that runs a script for these results, to tell the reader what is missing.

    Args:
        art: The artifacts (load_artifacts). Uses quick, and candidates to see whether the test sets were opened.
        script: The file name of the script.

    Returns:
        The path of the script with its options. For the final test it goes on to say what that does: it opens the
        test sets, or, once they were opened for these candidates, works on from the stored predictions.
    """
    if script == "train_models.py":
        return train_command(art["quick"])
    if script != "evaluate_models.py" or art["quick"]:
        return f"difficulty_model/{script}{' --quick' if script == 'evaluate_models.py' else ''}"
    scored = art["candidates"] is not None and was_tested(art["candidates"])
    return (f"difficulty_model/{script} --final-test " +
            ("(which works on from the stored predictions)" if scored else
             "(which opens the test sets, so run it only once the models are final)"))


def missing_text(art: dict, name: str) -> str:
    """Say why there is nothing to show from a file, and what to run.

    Args:
        art: The artifacts (load_artifacts). Uses outdated and other_candidates, and what command uses.
        name: An artifact that is None.

    Returns:
        A few sentences: the file is missing, it is about other candidates, or it comes from an older script that did not
        write all the page reads.
    """
    file_name, script = ARTIFACTS[name], MADE_BY[name]
    if name in art["other_candidates"]:
        return f"{file_name} is not shown. {art['other_candidates'][name]}"
    if name in art["outdated"]:
        return (f"{file_name} comes from an older {script}: it has no {art['outdated'][name]}. Run {script} again: "
                f"{command(art, script)}.")
    return f"{file_name} is missing; {command(art, script)} writes it."


def file_link(way: str) -> Markup:
    """A link to a file, given by its path from the page, that shows only its name. The page never says where the files lie."""
    return Markup('<a href="{}" target="_blank" rel="noopener">{}</a>').format(way, way.rpartition("/")[2])


# ---------------------------------------------------------------- cells, tables, figures and sections

FORMATS = {  # format -> how a value is written
    "text": str,
    "count": "{:,.0f}".format,
    "share": "{:.1%}".format,
    "percent": "{:.1f}%".format,        # a value that is in percent already
    "number": "{:.3f}".format,
    "score": "{:.4f}".format,
    "p": lambda value: "under 0.001" if value < 0.001 else f"{value:.3f}",      # a p value
    "change": "{:+.4f}".format,
    "points": lambda value: f"{100 * value:+.1f} points",       # difference of two shares, in percentage points
    "seconds": "{:.1f} s".format,
    "yes_no": lambda value: "yes" if value else "no",
}


def cell(value: object, kind: str = "text") -> dict:
    """Write one value for a table.

    Args:
        value: The value, or a cell that is ready, which is returned as it is.
        kind: How to write it (FORMATS).

    Returns:
        A dict with text (what is shown; a dash when there is no value) and sort (the plain value that the
        table is sorted by, or None). A ready cell may also have detail (a second, smaller line), model (the
        model whose colour goes beside it), status ("good", "warning" or "critical", for a mark beside it),
        href (a page that the text links to), title (what a pointer on that link shows) and links (more links after the text,
        each with text and href).
    """
    if isinstance(value, dict):
        return value
    if value is None or pd.isna(value):
        return {"text": DASH, "sort": None}
    value = value.item() if isinstance(value, np.generic) else value
    return {"text": FORMATS[kind](value), "sort": int(value) if isinstance(value, bool) else value}


def interval_cell(value: float | None, interval: dict | None, kind: str) -> dict:
    """Write a value with its 95% interval for a table.

    Args:
        value: The value, or None.
        interval: Its interval, a dict with low and high (either may be None), or None if it has none.
        kind: How to write all three (FORMATS).

    Returns:
        A cell (cell) that sorts by the value. Its detail is the interval as text, empty if it is not known.
    """
    ends = [cell((interval or {}).get(end), kind)["text"] for end in ("low", "high")]
    return cell(value, kind) | {"detail": "" if DASH in ends else " to ".join(ends)}


def psi_cell(value: float | None) -> dict:
    """Write a PSI for a table, with a mark: under 0.10 stable, over 0.25 shifted, some shift between them."""
    if value is None or pd.isna(value):
        return cell(None)
    status, word = ("good", "stable") if value < 0.1 else ("critical", "shifted") if value > 0.25 else ("warning", "some shift")
    return cell(value, "number") | {"status": status, "detail": word}


def class_cell(k: int) -> dict:
    """A cell that names a class. Classes sort from easy to expert."""
    return {"text": mc.CLASS_NAMES[k].capitalize(), "sort": k}


def make_table(title: str, how: str, columns: list[tuple[str, str, str]], records: list[dict], test_set: str | None = None,
               note: str = "") -> dict:
    """Prepare a table for the page.

    Args:
        title: Its heading.
        how: One line that says how to read it.
        columns: (heading, key in the records, format) of each column. Columns of text and yes or no are aligned left.
        records: One dict per row: a value or a ready cell for each key. mark, if given, is a short text
            that is shown at the first cell of a row that stands out.
        test_set: The test set it is about ("out" or "in"), if there is one such table per test set.
        note: A line below the table.

    Returns:
        A dict with title, how, test_set, note, columns (label and numeric of each) and rows (mark, and
        cells as cell makes them).
    """
    return {"title": title, "how": how, "test_set": test_set, "note": note,
            "columns": [{"label": label, "numeric": kind not in ("text", "yes_no")} for label, _, kind in columns],
            "rows": [{"mark": record.get("mark", ""), "cells": [cell(record.get(key), kind) for _, key, kind in columns]}
                     for record in records]}


def describe(fig: go.Figure, title: str, how: str, height: int, test_set: str | None = None, **layout: object) -> go.Figure:
    """Give a figure the common look and what the page writes around it.

    Args:
        fig: The figure.
        title: Its heading, which the page shows above it.
        how: One line that says how to read it.
        height: Its height in pixels.
        test_set: The test set it is about ("out" or "in"), if there is one such figure per test set.
        **layout: More plotly layout settings.

    Returns:
        The same figure. title, how and test_set are in fig.layout.meta.
    """
    texts = {"title": title, "how": how} | ({"test_set": test_set} if test_set else {})
    return fig.update_layout(template=TEMPLATE, height=height, meta=texts, **layout)


def color_steps(colors: tuple[str, ...]) -> list[list]:
    """A plotly colour scale that goes evenly through these colours."""
    return [[step / (len(colors) - 1), color] for step, color in enumerate(colors)]


def panels(titles: list[str], rows: int = 1, **options: object) -> go.Figure:
    """An empty figure with one small chart per title, side by side in this many rows."""
    fig = make_subplots(rows=rows, cols=len(titles) // rows, subplot_titles=titles, **options)
    return fig.update_annotations(font={"size": 12, "color": INK})


def tidy(values: object, digits: int = 4) -> list:
    """Numbers as a plain list for a figure, rounded to keep the page small; None where there is none."""
    return [None if pd.isna(value) else round(float(value), digits) for value in values]


def part(heading: str, *items: go.Figure | dict, text: str = "", points: list[str] | None = None) -> dict:
    """Put one step of a section together.

    Args:
        heading: Its heading; may be empty.
        *items: Its figures (describe), tables (make_table), gaps (gap) and choices (choice) in reading order.
        text: A paragraph below the heading.
        points: A numbered list below the text.

    Returns:
        A dict with heading, text, points and items, for make_section.
    """
    return {"heading": heading, "text": text, "points": points or [], "items": list(items)}


def choice(label: str, options: dict[str, list]) -> dict:
    """Let the reader look at one of several sets of figures and tables, such as one per candidate.

    Args:
        label: What is chosen, for the reader.
        options: The figures, tables and gaps of each option, by its name. The page shows the first one, with
            buttons for the others, or a list to pick from when there are more than MAX_TABS.

    Returns:
        A dict with choice (label) and options (a list of dicts with name and items), for part.
    """
    return {"choice": label, "options": [{"name": name, "items": items} for name, items in options.items()]}


def all_items(items: list) -> list:
    """The figures, tables and gaps among the items of a part, those inside a choice too, in reading order."""
    return [found for item in items for found in (
        all_items([inner for option in item["options"] for inner in option["items"]])
        if isinstance(item, dict) and "options" in item else [item])]


def for_both(build: object, art: dict) -> list:
    """Make a figure or table once per test set.

    Args:
        build: A function that takes (art, test_set) and returns a figure or a table with that test_set.
        art: The artifacts, handed on to build.

    Returns:
        What build made for "out" and for "in", in this order.
    """
    return [build(art, test_set) for test_set in TEST_SETS]


def gap(art: dict, name: str, what: str) -> dict:
    """What stands in the place of something that can't be shown.

    Args:
        art: The artifacts (load_artifacts).
        name: The artifact it would come from.
        what: What is missing, for the reader.

    Returns:
        A dict with gap, the text: "not available" when the file is missing or outdated, with the command
        that makes it, or when a full run has no such results; "skipped in quick mode" when a quick run has none.
    """
    if art[name] is None:
        return {"gap": f"{what}: not available. {missing_text(art, name)}"}
    return {"gap": f"{what}: " + ("skipped in quick mode." if art["quick"] else f"not available in {ARTIFACTS[name]}.")}


def make_section(number: int, intro: str, parts: list[dict], **extra: object) -> dict:
    """Put a section together.

    Args:
        number: Its number on the page, from 1 (SECTION_TITLES).
        intro: Text below the title.
        parts: Its parts (part) in reading order.
        **extra: What only this section has (the summary: banners, cards, recommendation, caveats).

    Returns:
        A dict with title, intro, parts, figures and tables (all those of the parts, whatever is chosen or
        switched on), and extra.
    """
    items = all_items([item for step in parts for item in step["items"]])
    return {"title": SECTION_TITLES[number - 1], "intro": intro, "parts": parts,
            "figures": [item for item in items if isinstance(item, go.Figure)],
            "tables": [item for item in items if isinstance(item, dict) and "rows" in item]} | extra


# ---------------------------------------------------------------- names of models and families

def candidate_families(art: dict) -> dict[str, str]:
    """The family of each candidate ("candidate_1", ..), or nothing when there is no candidates.json."""
    return {f"candidate_{c['slot']}": c["family"] for c in (art["candidates"] or {"candidates": []})["candidates"]}


def family_name(family: str) -> str:
    """A family or baseline for the reader: "F6 neural network"."""
    return f"{family} {FAMILIES[family]}"


def model_name(art: dict, model: str) -> str:
    """A model for the reader: "Candidate 2 (F6)" or "B1 slope rule"."""
    if model in FAMILIES:
        return family_name(model)
    family = candidate_families(art).get(model)
    return f"Candidate {model.split('_')[1]}" + (f" ({family})" if family else "")


def listed(names: list | tuple) -> str:
    """Names as they stand in a sentence: "a", "a and b" or "a, b and c"."""
    return " and ".join(filter(None, (", ".join(names[:-1]), names[-1])))


def model_cell(art: dict, model: str) -> dict:
    """A cell that names a model, with its colour. Models sort in the order of the page."""
    return {"text": model_name(art, model), "sort": tm.MODEL_NAMES.index(model), "model": model}


def family_cell(art: dict, family: str) -> dict:
    """A cell that names a family, with the colour of the candidate it became, if it did."""
    chosen = {own: model for model, own in candidate_families(art).items()}
    return {"text": family_name(family), "sort": family, "model": chosen.get(family)}


def block_text(block: str) -> str:
    """A block of predictors for the reader: "B steepness bands"."""
    return f"{block.removesuffix('_alone')} {BLOCK_NAMES[block]}"


def scored_repeats(art: dict) -> tuple[int, ...]:
    """The repeats of the folds the leaderboard is scored on. The learning curves are scored on the first of them."""
    return mc.QUICK_REPEATS if art["quick"] else mc.FINAL_REPEATS


def folds_text(art: dict, repeats: tuple[int, ...] | None = None) -> str:
    """Say on which folds a development figure was scored.

    Args:
        art: The artifacts. Uses only quick.
        repeats: The repeats of the folds it was scored on; None for those of the leaderboard.

    Returns:
        For example "mean of 10 folds, repeats 2 and 3".
    """
    repeats = repeats or scored_repeats(art)
    folds = len(repeats) * (mc.N_FOLDS - 1 if art["quick"] else mc.N_FOLDS)     # a quick run holds one fold back as its test
    return f"mean of {folds} folds, repeat{'s' if len(repeats) > 1 else ''} {' and '.join(map(str, repeats))}"


def difference_text(diff: float, se: float, subject: str, claim: str) -> str:
    """Say what a difference means, no surer than its standard error allows. For every such sentence of the page.

    Args:
        diff: The difference.
        se: Its standard error.
        subject: Whom the claim is about, with its verb: "the model is".
        claim: What the difference would mean if it were certain: "less accurate without them".

    Returns:
        Under one standard error that no difference can be told, from one to two that it is slight and may be chance, and
        above that the claim itself (DIFFERENCE_RULE); without a capital or a full stop.
    """
    if not diff or abs(diff) < se:
        return "there is no difference that can be told"
    if abs(diff) <= 2 * se:
        return f"{subject} slightly {claim}, within what chance could give"
    return f"{subject} {claim}"


# ---------------------------------------------------------------- the official rating: same, harder, easier

def match_counts(art: dict) -> dict[tuple[str, str], np.ndarray]:
    """Count the runs of every model by their official and their most probable class.

    Args:
        art: The artifacts (load_artifacts). Uses metrics (confusion) and oof; either may be None.

    Returns:
        A dict from (model, set of runs) to the counts, as model_metrics.confusion returns them. The sets of a model stand
        together: "out" and "in" are the test sets, left out while there are no results; "dev" are the development runs, each
        predicted by a model that was not fitted on its resort, left out without oof.
    """
    found = {}
    for model in tm.MODEL_NAMES:
        if art["metrics"] is not None:
            found |= {(model, test_set): np.array(art["metrics"]["confusion"][test_set][model]) for test_set in TEST_SETS}
        if art["oof"] is not None:
            own = art["oof"][art["oof"]["model"] == model]
            found[model, "dev"] = mm.confusion(own["y"].to_numpy(), own[ev.PROBA].to_numpy())
    return found


def match_rows(art: dict) -> list[dict]:
    """Work out how often each model gives the official rating, and to which side it misses.

    Args:
        art: The artifacts (load_artifacts), as match_counts uses them, and the intervals of metrics.

    Returns:
        One dict per model and set of runs, in the order of match_counts: model, runs ("out", "in" or "dev"), the keys of
        model_metrics.match_shares (n, same, harder, easier, within_one, within_two), and same_interval and
        within_one_interval: a dict with low and high, or None for the development runs, which have no intervals.
    """
    def interval(model: str, runs: str, metric: str) -> dict | None:
        """The 95% interval of a metric, if these runs have any."""
        return None if runs == "dev" else art["metrics"]["intervals"][runs][model][metric]

    return [{"model": model, "runs": runs} | mm.match_shares(counts) | {
        "same_interval": interval(model, runs, "accuracy"), "within_one_interval": interval(model, runs, "within_one")}
        for (model, runs), counts in match_counts(art).items()]


def counts_of_class(counts: np.ndarray, k: int) -> np.ndarray:
    """Keep the runs of one official class.

    Args:
        counts: (4, 4) array of numbers of runs: row = official class, column = the class of the model.
        k: The official class.

    Returns:
        The array with the rows of all other classes set to 0, as model_metrics.match_shares wants it.
    """
    return np.where(np.arange(len(counts))[:, None] == k, counts, 0)


def match_by_class(art: dict) -> list[dict]:
    """Work out the shares of match_rows for the runs of each official class.

    Args:
        art: The artifacts (load_artifacts), as match_counts uses them.

    Returns:
        One dict per model, set of runs and class: as in match_rows, with class (0 to 3) and without intervals. The shares of
        a class without runs are NaN.
    """
    return [{"model": model, "runs": runs, "class": k} | mm.match_shares(counts_of_class(counts, k))
            for (model, runs), counts in match_counts(art).items() for k in range(len(mc.CLASS_NAMES))]


def plain_model_cell(art: dict, model: str) -> dict:
    """A cell that names a model without its colour, because violet and orange mean easier and harder in the chart beside it."""
    return model_cell(art, model) | {"model": None}


def within_two_cell(row: dict) -> dict:
    """Write the share within 2 for a table, with the number of runs that are not.

    Args:
        row: A dict of match_rows or match_by_class.

    Returns:
        A cell (cell). Its detail counts the runs that are three classes off; it has none when there are no runs.
    """
    if not row["n"]:
        return cell(None)
    off = round(row["n"] * (1 - row["within_two"]))
    return cell(row["within_two"], "share") | {"detail": f"{len(mc.CLASS_NAMES) - 1} classes off: {off:,}"}


def within_two_text(art: dict, runs: tuple[str, ...]) -> str:
    """Say how little it takes to be within 2, with the figure of the baseline that looks at no run.

    Args:
        art: The artifacts (load_artifacts), as match_counts uses them.
        runs: The sets of runs the table is about ("out", "in", "dev").

    Returns:
        Two sentences, or "" when none of these sets has results.
    """
    counts = {name: own for (model, name), own in match_counts(art).items() if model == "B0" and name in runs}
    if not counts:
        return ""
    several = any(np.count_nonzero(own.sum(axis=0)) > 1 for own in counts.values())     # out of fold, B0 is one model per fold
    shares = [f"{mm.match_shares(own)['within_two']:.0%} of " + (
        "these runs" if len(runs) == 1 else f"the {TEST_SETS[name].lower()} runs") for name, own in counts.items()]
    return ("Within 2 says almost nothing: it fails only when an easy run is called expert or the reverse. Even B0, which gives "
            f"every run{' of a fold' if several else ''} the same class, is within 2 for {listed(shares)}.")


def match_table(art: dict, title: str, how: str, runs: tuple[str, ...]) -> dict:
    """List how often the models give the official rating, and to which side they miss.

    Args:
        art: The artifacts (load_artifacts), as match_rows uses them.
        title: The heading of the table.
        how: One line that says how to read it.
        runs: The sets of runs to list ("out", "in", "dev"). One alone is shown with the intervals it has; with several, a
            column names the test runs of each line and there are no intervals.

    Returns:
        A table (make_table) with one line per model and set of runs. It has a test_set when it is about one test set alone.
    """
    alone = len(runs) == 1
    records = [row | {"who": plain_model_cell(art, row["model"]), "where": TEST_SETS.get(row["runs"]),
                      "within_two": within_two_cell(row)}
               | {key: interval_cell(row[key], row[f"{key}_interval"], "share") for key in ("same", "within_one") if alone}
               for row in match_rows(art) if row["runs"] in runs]
    columns = [("Model", "who", "text"), *([] if alone else [("Test runs", "where", "text")]), *MATCH_COLUMNS]
    return make_table(title, how, columns, records,
                      runs[0] if alone and runs[0] in TEST_SETS else None, f"{MATCH_NOTE} {within_two_text(art, runs)}")


def match_chart(art: dict, runs: str) -> go.Figure:
    """Draw how often the models give the official rating, and to which side they miss.

    Args:
        art: The artifacts (load_artifacts), as match_rows uses them.
        runs: The set of runs: "out", "in" or "dev".

    Returns:
        A figure with one bar per model. The runs rated the same are centred on 0, from minus half to plus half of their
        share; those rated easier follow to the left and those rated harder to the right.
    """
    rows = [row for row in match_rows(art) if row["runs"] == runs]
    fig = go.Figure()
    for key, name, color, start, sign in (("easier", "Rated easier", "easier1", -1, -1), ("same", "Same rating", "same", -1, 1),
                                          ("harder", "Rated harder", "harder1", 1, 1)):
        middle = key == "same"
        fig.add_trace(go.Bar(
            x=tidy(sign * row[key] for row in rows), base=tidy(start * row["same"] / 2 for row in rows),
            y=[model_name(art, row["model"]) for row in rows], orientation="h", name=name, width=0.6,
            marker={"color": DIFFERENCE_COLORS[color], "line": {"color": SURFACE, "width": 2}},
            text=[f"{key} {row[key]:.0%}" for row in rows], textposition="inside" if middle else "outside", textangle=0,
            insidetextanchor="middle", cliponaxis=False,
            textfont={"color": DARK_PAGE, "weight": "bold"} if middle else {"color": INK},
            customdata=tidy(row[key] for row in rows), hovertemplate="%{y}: %{customdata:.1%}<extra>" + name + "</extra>"))
    left, right = (max(row["same"] / 2 + row[key] for row in rows) for key in ("easier", "harder"))
    room = 0.22 * (left + right)                                # for the words beside the bars, also when the page is narrow
    return describe(
        fig, "The models beside the official rating" + ("" if runs in TEST_SETS else ", development runs"),
        "Each bar holds all runs and is centred on those rated the same. The further it reaches to the left, the more runs the "
        "model rates easier than the official rating; the further to the right, the more it rates harder.", 70 + 34 * len(rows),
        runs if runs in TEST_SETS else None, barmode="overlay", margin={"t": 40, "b": 8},
        xaxis={"visible": False, "range": [-left - room, right + room]},
        yaxis={"autorange": "reversed", "showgrid": False, "showline": False})


# ---------------------------------------------------------------- section 1: summary

def banners(art: dict) -> list[dict]:
    """What a reader must know before believing the numbers.

    Args:
        art: The artifacts. What a missing file would tell is left out.

    Returns:
        One dict per warning, the most important first: title (a few words) and text. The last one is not about the
        numbers of this page but about the 3D page beside it.
    """
    frozen, development = (art[name] or {} for name in ("candidates", "development"))
    found = []
    if art["quick"]:
        found.append({"title": BANNER_TITLES["quick"], "text":
                      "This page shows a --quick run: a smoke test, not results. It only proves that the scripts work. The "
                      "models are small, and the \"test\" runs are development runs that were left out of the training."})
    aside = art["other_candidates"]
    found += [{"title": BANNER_TITLES[about], "text": aside[name]}
              for about, name in (("training", "development"), ("results", "metrics")) if name in aside]
    problem = dataset_text(art)
    if problem:
        found.append({"title": BANNER_TITLES["data"], "text": problem})
    if frozen.get("config_hash", mc.config_hash()) != mc.config_hash():
        found.append({"title": "Settings changed since the freeze", "text":
                      f"{SETTINGS_CHANGED} That is about the folds, the search spaces and the limits that the texts name. The "
                      "candidates and all results are shown as they were saved."})
    openings = len(frozen.get("openings", []))              # evaluate_models.py calls this number test_evaluations
    if openings > 1:
        found.append({"title": "The test was repeated", "text":
                      f"The test sets were opened {openings} times. Only the first look was blind: whatever was changed after "
                      "it may have been changed because of what it showed, so the later numbers can be too good."})
    refreezes = frozen.get("refreezes", [])
    if refreezes:
        found.append({"title": "The candidates were replaced", "text":
                      f"The models were trained again with --refreeze (number of times: {len(refreezes)}, last on "
                      f"{refreezes[-1]['refrozen_at'][:10]}), which replaced frozen candidates. If the test sets had been "
                      "opened by then, their results could have guided the new choice."})
    failed = [check for check in development.get("gates", {}).get("checks", []) if not check["passed"]]
    if failed:
        reasons = "; ".join(f"{model_name(art, 'candidate_{slot}'.format(**check))}: {check['message']}" for check in failed)
        found.append({"title": "A gate failed", "text":
                      f"Not every candidate passed the checks made before the test. {reasons}. See \"{SECTION_TITLES[5]}\"."})
    problem = viewer_problem(art["candidates"], art["viewer"], art["metrics"], art["quick"])
    if problem:
        found.append({"title": BANNER_TITLES["viewer"], "text": problem})
    return found


def dataset_text(art: dict) -> str:
    """What data_problem says about these artifacts (load_artifacts); "" when the dataset is that of the results."""
    return data_problem(art["candidates"], art["development"], art["metrics"], art["signatures"].get(tm.DATA_NAME))


def leaderboard_rows(art: dict) -> dict[str, dict]:
    """The rows of the leaderboard by family or baseline; nothing without development.json."""
    return {row["family"]: row for row in (art["development"] or {"leaderboard": []})["leaderboard"]}


def recommendation(art: dict) -> str:
    """Say which candidate is recommended and why, with the numbers that decided it.

    Args:
        art: The artifacts (load_artifacts). Needs candidates. Uses quick, to name the folds. Without
            development the numbers are left out.

    Returns:
        A few sentences of plain text.
    """
    slot = art["candidates"]["recommended"]
    families, board = candidate_families(art), leaderboard_rows(art)
    chosen = f"candidate_{slot}"
    text = (f"{model_name(art, chosen)}, the {FAMILIES[families[chosen]]}, is recommended. The rule was set before the test: "
            "take the simplest candidate whose RPS in cross-validation is within one standard error of the lowest.")
    if not board:
        return text
    basis = (f" These are development figures (each a {folds_text(art)}), which are slightly optimistic; only the test results "
             "say how good a model is.")
    best = min(families, key=lambda model: board[families[model]]["rps"])
    if best == chosen:
        return f"{text} It has the lowest RPS of the three itself ({board[families[best]]['rps']:.4f}).{basis}"
    [pair] = [p for p in art["development"]["pair_diff"] if (p["a"], p["b"]) == (families[chosen], families[best])]
    return (f"{text} The lowest is that of {model_name(art, best)}, {board[families[best]]['rps']:.4f}; the recommended one is "
            f"{pair['diff']:.4f} above it, with a standard error of {pair['se']:.4f}.{basis}")


def model_cards(art: dict) -> list[dict]:
    """Prepare one card per candidate and baseline.

    Args:
        art: The artifacts, with candidates.json.

    Returns:
        For each model: model, kind ("candidate" or "baseline"), label, family (its name, or what the
        baseline does), n_predictors (None without development.json), recommended, and rows: per headline
        metric a label, better ("higher" or "lower"), and a cell with the 95% interval for each test set
        (out, in). Without metrics.json there are no rows, and empty says why.
    """
    families, board, metrics = candidate_families(art), leaderboard_rows(art), art["metrics"]
    aside = art["other_candidates"].get("metrics")
    empty = ("results of an older evaluate_models.py" if "metrics" in art["outdated"] else "not evaluated yet"
             if aside is None else aside if first_without_md5(("candidates.json", art["candidates"])) else
             f"the test results on file belong to other candidates; run {command(art, 'evaluate_models.py')}")

    def rows(model: str) -> list[dict]:
        """The lines of one card."""
        return [{"label": METRICS[metric][0], "better": METRICS[metric][2],
                 **{test_set: interval_cell(metrics["overall"][test_set][model][metric],
                                            metrics["intervals"][test_set][model].get(metric), METRICS[metric][1])
                    for test_set in TEST_SETS}} for metric in mm.HEADLINE_METRICS]

    return [{"model": model, "kind": "baseline" if model in tm.BASELINES else "candidate", "label": model_name(art, model),
             "family": BASELINE_TEXTS.get(model) or family_name(families[model]),
             "n_predictors": board.get(families.get(model, model), {}).get("n_predictors"),
             "recommended": model == f"candidate_{art['candidates']['recommended']}",
             "rows": rows(model) if metrics else [], "empty": empty}
            for model in (*families, *tm.BASELINES)]


def match_answer(art: dict) -> dict:
    """Answer at a glance how often the models give the official rating.

    Args:
        art: The artifacts (load_artifacts), with metrics. Uses candidates for the names of the models.

    Returns:
        A part (part) with a sentence per candidate about the resorts it never saw, and a table of all models on both test
        sets.
    """
    answers = [f"On resorts it never saw, candidate {row['model'].split('_')[1]} gives {row['same']:.0%} of runs their official "
               f"rating, {row['harder']:.0%} a harder one and {row['easier']:.0%} an easier one."
               for row in match_rows(art) if row["runs"] == "out" and row["model"] in ev.CANDIDATES]
    return part("Do the models give the official rating?", match_table(
        art, "How often the models give the official rating", "Two lines per model, one for each set of test runs. Same, harder "
        "and easier add up to 100%. Section 8 has the intervals of Same rating and Within 1; the other shares have none.",
        tuple(TEST_SETS)),
        text=RATING_NOTE, points=answers)


def areas_text(art: dict) -> str:
    """Say how many of the runs behind the results are mapped as an area.

    Args:
        art: The artifacts (load_artifacts). Uses cleaning (splits, rows_by_mapped_as), and quick.

    Returns:
        Some sentences, with a blank before them, or "" when the counts are not known.
    """
    counts = ((art["cleaning"] or {}).get("splits") or {}).get("rows_by_mapped_as")
    if not counts:
        return ""
    names = {"dev": "development runs", "test": "out-of-resort test runs", "test_in": "in-resort test runs"}
    shares = [f"{counts[split]['area']:,} of the {sum(counts[split].values()):,} {name}" for split, name in names.items()]
    return (f" On the map a run is a line or an area. Run areas are {listed(shares)}"
            + (" of the full split, of which a quick run uses only development runs" if art["quick"] else "")
            + ". The results are about lines and areas together, unless they say otherwise; section 11 takes them apart.")


def section_summary(art: dict) -> dict:
    """Section 1: the candidates and their test results at a glance, with all that limits what they mean.

    Args:
        art: The artifacts (load_artifacts). Uses candidates, development, metrics and cleaning (areas_text);
            any of them may be None.

    Returns:
        A section (make_section) with the part of match_answer, and before it one that says which files are
        missing, if any are. Only the summary also has: banners (the warnings of banners), cards (model_cards),
        cards_how (how to read them), recommendation (a text) and caveats (a list of texts).
    """
    caveats = [
        "The ratings are not one scale. Every resort rates its runs by its own convention, which no model can know at a resort "
        "it never saw. So what the misses of a resort have in common can be its way of rating, or something about the resort "
        "that the predictors miss. These results cannot tell the two apart.",
        "The two test sets answer two questions. Out-of-resort numbers say how a model does at a resort it never saw; in-resort "
        "numbers say how it does on unseen trails at resorts it knows. The models were chosen on the first question.",
        "MSE and RMSE take the step between any two neighbouring classes to be the same size. Ratings only promise an order."]
    missing = [gap(art, name, what) for name, what in (("candidates", "The candidates"), ("metrics", "The test results"))
               if art[name] is None]
    how = ("How to read the cards: each number is a result on test runs, with its 95% interval below. ↑ means higher is better, "
           "↓ lower is better. The baselines B0 to B2 show what a model must beat.")
    return make_section(
        1, "How hard is a downhill run? The models below learn it from the terrain of the run, with the difficulty ratings of "
           "OpenStreetMap as their examples: easy, intermediate, advanced or expert." + areas_text(art),
        [*([part("", *missing)] if missing else []), *([match_answer(art)] if art["metrics"] is not None else [])],
        banners=banners(art), cards=model_cards(art) if art["candidates"] else [], cards_how=how,
        recommendation=recommendation(art) if art["candidates"] else "", caveats=caveats)


# ---------------------------------------------------------------- section 2: data and target

LABEL_COLUMNS = [(name.capitalize(), name, "count") for name in (*mc.CLASS_NAMES, "freeride", "unlabelled",
                                                                 "unknown")]    # runs per label, as clean_dataset.py counts them


def cleaning_part(art: dict) -> dict:
    """Show how all runs became the rows the models work with, rule by rule.

    Args:
        art: The artifacts (load_artifacts). Uses cleaning, and quick for the way from the page to the review file.

    Returns:
        A part (part) with a chart of the runs set aside by each rule (left out when there are none), the table
        of the rules and the dropped share of each class. Only a gap without cleaning.
    """
    if art["cleaning"] is None:
        return part("From all runs to the modeling rows", gap(art, "cleaning", "The cleaning rules"))
    cleaning = art["cleaning"]
    funnel, counts = cleaning["funnel"], cleaning["status_counts"]
    actions = {"repair": "repaired", "flag": "flagged, kept", "score_only": "scored only", "drop": "dropped"}
    no_runs = dict.fromkeys((name for _, name, _ in LABEL_COLUMNS), 0)      # n_by_class leaves out the labels no run has
    items = []
    aside = [step for step in funnel if step["action"] in ("drop", "score_only") and step["n"]]
    if aside:
        fig = go.Figure(go.Bar(x=[step["n"] for step in aside], y=[step["rule"] for step in aside],
                               orientation="h", marker={"color": COUNT, "cornerradius": 4}, width=0.6,
                               text=[f"{step['n']:,}" for step in aside], textposition="outside", cliponaxis=False,
                               customdata=[[step["what"], actions[step["action"]]] for step in aside],
                               hovertemplate="%{y}: a run that is %{customdata[0]}<br>%{x:,} runs "
                                             "%{customdata[1]}<extra></extra>"))
        items.append(describe(fig, "Runs set aside, by cleaning rule",
                              "Each bar is the number of runs that one rule took out of the modeling rows. The table below says "
                              "what each rule is about, and so does the bar when you point at it.",
                              90 + 30 * len(aside), margin={"t": 8, "r": 56}, xaxis={"title": {"text": "Runs"}},
                              yaxis={"autorange": "reversed", "showgrid": False}))
    items.append(make_table(
        "Cleaning rules", "One line per rule, in the order they are applied; the class columns count the runs it matched by "
        "their rating, and \"Runs left\" are those not dropped so far.",
        [("Rule", "rule", "text"), ("Applies to a run that is", "what", "text"), ("What happens", "action", "text"),
         ("Runs", "n", "count"), *LABEL_COLUMNS, ("Runs left", "n_left", "count")],
        [no_runs | step | step["n_by_class"] | {"action": actions[step["action"]]} for step in funnel]))
    items.append(make_table(
        "Dropped share of each class", "Share of the runs with each rating that the rules dropped; similar shares mean that the "
        "cleaning did not favour a class.",
        [(name.capitalize(), name, "share") for _, name, _ in LABEL_COLUMNS], [cleaning["dropped_share_by_class"]]))
    text = (f"Of {cleaning['rows']:,} downhill runs, {counts.get('model', 0):,} are used to fit and test the models, "
            f"{counts.get('score_only', 0):,} have no rating on the scale and only get a prediction, and "
            f"{counts.get('dropped', 0):,} are dropped. No rule looks at a rating and the terrain together. Every run that was "
            "changed or dropped is listed with OpenStreetMap links in ") + file_link(
                f"{'../' if art['quick'] else ''}{REVIEW_NAME}") + "."      # a quick page lies one folder below the dataset files
    return part("From all runs to the modeling rows", *items, text=text)


def development_runs(art: dict) -> pd.DataFrame:
    """The rated runs of the development split, the only ones whose rating may be shown beside their terrain.

    Args:
        art: The artifacts, with model_data.

    Returns:
        Their rows. For a quick run this includes the runs it held back as its pretend test.
    """
    return art["model_data"].query("status == 'model' and split == 'dev'")


def target_part(art: dict) -> dict:
    """Show how the ratings in OSM become the four classes.

    Args:
        art: The artifacts (load_artifacts). Uses dataset (rows_by_raw_label), and model_data for the steepness of
            novice and easy runs, which is left out without it.

    Returns:
        A part (part) with one table: per value of piste:difficulty the class, the use and the number of its
        runs. Only a gap without dataset.
    """
    if art["dataset"] is None:
        return part("The target", gap(art, "dataset", "The ratings in OSM"))
    counts = art["dataset"]["rows_by_raw_label"]

    def row(raw: str, n: int) -> dict:
        """One raw rating: what it is read as, and what its runs are for."""
        label, _ = mc.normalize_label(None if raw == build_dataset.NO_LABEL else raw)
        on_scale = label in mc.TARGET_MAP
        return {"raw": raw, "n": n, "label": label, "class": mc.CLASS_NAMES[mc.TARGET_MAP[label]] if on_scale else "none",
                "use": "fitting and testing" if on_scale else
                "dropped" if label is None and raw != build_dataset.NO_LABEL else "prediction only"}

    comparison = ""
    medians = {} if art["model_data"] is None else development_runs(art).groupby("y6")["slope_p90_deg"].median().round(1)
    if 0 in medians and 1 in medians:                           # novice and easy: the first two of the six ratings
        novice, easy = medians[0], medians[1]
        word = "gentler" if novice < easy else "steeper" if novice > easy else "about as steep"
        comparison = (f": they are {word} (median steepness, slope_p90_deg: {novice:.1f} degrees for novice runs against "
                      f"{easy:.1f} degrees for easy runs, on the development runs)")

    return part("The target", make_table(
        "From OSM rating to class", "Each line is a value of piste:difficulty as mapped, and the class its runs get; \"Runs\" "
        "counts them before the cleaning.",
        [("Rating in OSM", "raw", "text"), ("Read as", "label", "text"), ("Class", "class", "text"), ("Used for", "use", "text"),
         ("Runs", "n", "count")], [row(raw, n) for raw, n in sorted(counts.items(), key=lambda item: -item[1])]),
        text=f"The six ratings become four classes. Novice runs join the easy ones{comparison}. Extreme runs join the expert "
             "ones, because they are too few to test on their own. In a list of ratings the hardest counts.")


def shares_chart(rows: list[dict]) -> go.Figure:
    """Draw the class shares of each part of the data.

    Args:
        rows: One dict per part (a split, or a fold of a repeat): name, and the share of each class under its
            name in CLASS_NAMES, from 0 to 1.

    Returns:
        A figure with one stacked bar per part.
    """
    fig = go.Figure([go.Bar(
        x=tidy(row[name] for row in rows), y=[row["name"] for row in rows], orientation="h", name=name.capitalize(),
        marker={"color": color, "line": {"color": SURFACE, "width": 2}},
        text=[f"{row[name]:.0%}" if row[name] >= 0.06 else "" for row in rows], textposition="inside", insidetextanchor="middle",
        textangle=0, textfont={"color": SURFACE}, hovertemplate="%{y}<br>" + name + ": %{x:.1%}<extra></extra>")
        for name, color in zip(mc.CLASS_NAMES, CLASS_COLORS)])
    return describe(fig, "Class shares by split and fold", "Each line adds up to 100%; lines that look alike mean that the split "
                    "gave every part a similar mix of classes.", 80 + 26 * len(rows), barmode="stack", bargap=0.2,
                    xaxis={"tickformat": ".0%", "range": [0, 1]}, yaxis={"autorange": "reversed", "showgrid": False})


def splits_part(art: dict) -> dict:
    """Show how the modeling rows are divided for development and testing, and whether the parts are alike.

    Args:
        art: The artifacts (load_artifacts). Uses cleaning (splits).

    Returns:
        A part (part) with the rows per split, a chart and a table of the class shares of every split and fold,
        and the seeds and fold sizes. Only a gap without cleaning.
    """
    if art["cleaning"] is None:
        return part("Development and test runs", gap(art, "cleaning", "The splits"))
    splits = art["cleaning"]["splits"]
    sizes, shares, seeds, folds = (splits[key] for key in ("rows_by_split", "class_shares", "seeds", "fold_sizes"))
    total, repeats = sum(sizes.values()), [name for name in folds if name != "test"]
    outside = total - sum(folds["test"])                        # runs of the groups without a run line to model
    purpose = {"dev": "fitting, tuning and choosing the models, in cross-validation",
               "test": "one final test, at resorts no model saw: whole groups of runs",
               "test_in": "the same test, on whole trails at resorts of which the models know other trails"}
    parts = ([{"name": SPLIT_NAMES[split], "n": sizes[split]} | shares[split] for split in clean_dataset.SPLITS]
             + [{"name": f"Repeat {name[1:]}, fold {i}", "n": n} | shares[name][i] for name in repeats
                for i, n in enumerate(folds[name])])
    fold_columns = [(f"Fold {i}", i, "count") for i in range(mc.N_FOLDS)]
    return part(
        "Development and test runs",
        make_table("Rows per split", "How many of the modeling rows each part holds, and what it is for.",
                   [("Split", "name", "text"), ("Used for", "use", "text"), ("Runs", "n", "count"), ("Share", "share", "share")],
                   [{"name": SPLIT_NAMES[split], "use": purpose[split], "n": sizes[split], "share": sizes[split] / total}
                    for split in clean_dataset.SPLITS]),
        shares_chart(parts),
        make_table("Class shares in numbers", "The numbers behind the chart: share of the runs of each part in each class.",
                   [("Part", "name", "text"), ("Runs", "n", "count"),
                    *((name.capitalize(), name, "share") for name in mc.CLASS_NAMES)], parts),
        make_table("Seeds and fold sizes", "Each line is one draw of whole groups into folds, with the seed that made it; the "
                   "out-of-resort test set is fold 0 of the first line. That line is drawn from the groups with a run line to "
                   "model: a group without one is in none of its folds and is for development.",
                   [("Draw", "name", "text"), ("Seed", "seed", "text"), *fold_columns],
                   [{"name": "Out-of-resort test" if name == "test" else f"Repeat {name[1:]}", "seed": seeds[name]}
                    | dict(enumerate(folds[name])) for name in folds],
                   note=f"The first line adds up to {total - outside:,} of the {total:,} runs. The other {outside:,} are in "
                        "groups without a run line to model, and all of them are for development." if outside else ""),
        text="Every part keeps whole groups of neighbouring runs together, but for the in-resort test, which takes whole trails."
             + (" This section describes the full split; the quick run uses only development runs." if art["quick"] else ""))


def group_resorts(runs: pd.DataFrame) -> pd.Series:
    """Find the resort that most runs of each group carry.

    Args:
        runs: The runs, with group_id and resort (missing for some).

    Returns:
        Group id -> resort name. A group in which no run has one is not in it.
    """
    names = runs.groupby("group_id")["resort"].value_counts().reset_index("resort")["resort"]      # most frequent first
    return names[~names.index.duplicated()]


def area_names(art: dict) -> dict[str, str]:
    """Name the runs of each group that have no resort name. The id of their group would say nothing.

    Args:
        art: The artifacts (load_artifacts). Uses model_data, and what dataset_text uses.

    Returns:
        Group id -> "Snow Valley, runs without a resort name" after the resort that most runs of the group carry, or, when none
        has one, "unnamed area near 47.40, -121.50", the mean latitude and longitude of its modelled runs. Empty without
        model_data, and when it is not that of the results (dataset_text): the same id is then another group.
    """
    if art["model_data"] is None or dataset_text(art):
        return {}
    runs = art["model_data"].query("status == 'model'")
    middle, resorts = runs.groupby("group_id")[["lat", "lon"]].mean(), group_resorts(runs)
    return {group: f"{resorts[group]}, runs without a resort name" if group in resorts.index
            else f"unnamed area near {lat:.2f}, {lon:.2f}" for group, lat, lon in middle.itertuples()}


def area_note(art: dict) -> str:
    """The line below the tables that name resorts: how groups without a name are called."""
    return ("Groups go by their id alone, because the dataset is not the one the results were made from." if dataset_text(art)
            else AREA_NOTE)


def group_table(art: dict) -> pd.DataFrame:
    """Describe the groups that hold modelled runs.

    Args:
        art: The artifacts, with the modeling dataset.

    Returns:
        One row per group (group_id is the index): n (modelled runs), lon and lat (mean of its runs), test
        (whether it is in the out-of-resort test set) and name (the resort most of its runs carry, or that
        of area_names when none does; the id when the dataset is not that of the results).
    """
    runs = art["model_data"].query("status == 'model'")
    groups = runs.groupby("group_id").agg(n=("osm_key", "size"), lon=("lon", "mean"), lat=("lat", "mean"),
                                          test=("split", lambda split: (split == "test").any()))
    if dataset_text(art):
        return groups.assign(name=groups.index)
    return groups.assign(name=group_resorts(runs).reindex(groups.index).fillna(pd.Series(area_names(art))))


def group_size_chart(sizes: pd.Series) -> go.Figure:
    """Draw how many groups there are of each size.

    Args:
        sizes: The number of modelled runs of each group.

    Returns:
        A figure with one bar per range of sizes (GROUP_SIZES).
    """
    counts, _ = np.histogram(sizes, bins=[*GROUP_SIZES, np.inf])
    ends = [f"{low:,}" if low == high - 1 else f"{low:,} to {high - 1:,}" for low, high in itertools.pairwise(GROUP_SIZES)]
    fig = go.Figure(go.Bar(x=[*ends, f"{GROUP_SIZES[-1]:,} or more"], y=counts.tolist(), text=[f"{n:,}" for n in counts],
                           textposition="outside", cliponaxis=False, marker={"color": COUNT, "cornerradius": 4}, width=0.3,
                           hovertemplate="%{x} runs: %{y:,} groups<extra></extra>"))
    return describe(fig, "Size of the groups", "Each bar is the number of groups with that many modelled runs.", 280,
                    margin={"t": 24}, xaxis={"title": {"text": "Modelled runs in the group"}, "type": "category"},
                    yaxis={"title": {"text": "Groups"}})


def group_map(groups: pd.DataFrame) -> go.Figure:
    """Draw where the groups are, with those of the out-of-resort test apart from the others.

    Args:
        groups: The groups (group_table).

    Returns:
        A figure with one mark per group, by longitude and latitude. It is no map of plotly's own, because
        those fetch their outlines from the network.
    """
    fig = go.Figure()
    for test, name, color, symbol in ((False, "Development groups", MUTED, "circle"),
                                      (True, "Out-of-resort test groups", ACCENT, "diamond")):
        own = groups[groups["test"] == test]
        fig.add_trace(go.Scatter(
            x=tidy(own["lon"], 3), y=tidy(own["lat"], 3), mode="markers", name=name,
            text=[f"{html.escape(place)}: {n:,} runs<br>group {group}" for group, place, n in own[["name", "n"]].itertuples()],
            marker={"color": color, "symbol": symbol, "size": 9, "line": {"color": SURFACE, "width": 1}},
            hovertemplate="%{text}<extra></extra>"))
    return describe(fig, "Where the development and test groups are", "Each mark is a group of runs, by longitude and latitude; "
                    "test groups should be spread over the same regions as the others. In-resort test runs are in development "
                    "groups.", 520, xaxis={"title": {"text": "Longitude"}},
                    yaxis={"title": {"text": "Latitude"}, "scaleanchor": "x", "scaleratio": 1.4})    # 1 / cos(45 degrees)


def groups_part(art: dict) -> dict:
    """Describe the groups of runs that are never split between fitting and testing.

    Args:
        art: The artifacts (load_artifacts). Uses model_data, cleaning (the largest groups of each split) and
            dataset (the number of groups); what a missing one would show is a gap or left out.

    Returns:
        A part (part) with a chart of the group sizes, one of their places, and a table of the largest groups.
    """
    facts = (art["dataset"] or {}).get("groups")
    counted = (f" All runs together form {facts['n_groups']:,} groups; the largest holds {facts['largest_share']:.1%} of them."
               if facts else "")
    text = (f"A group is a resort with its neighbours: runs within {mc.GROUP_LINK_M / 1000:g} km of each other, or of one resort "
            f"name within {mc.NAME_LINK_M / 1000:g} km. Runs of a group resemble each other, so a whole group is either fitted "
            "on or tested on, but for the in-resort test, which holds out single trails of groups that are otherwise fitted on."
            + counted)
    groups = None if art["model_data"] is None else group_table(art)
    items = ([gap(art, "model_data", "Size and place of the groups")] if groups is None
             else [group_size_chart(groups["n"]), group_map(groups)])
    if art["cleaning"] is None:
        items.append(gap(art, "cleaning", "The largest groups"))
    else:
        names = {} if groups is None or dataset_text(art) else groups["name"]
        largest = art["cleaning"]["splits"]["largest_groups"]
        items.append(make_table(
            "Largest groups of each split", "The groups with the most runs in each split, with their share of the split; a large "
            "share means that one place weighs heavily in the result.",
            [("Split", "split", "text"), ("Resort", "name", "text"), ("Group", "group_id", "text"), ("Runs", "rows", "count"),
             ("Share of the split", "share", "share")],
            [group | {"split": SPLIT_NAMES[split], "name": names.get(group["group_id"])}
             for split in ("test", "test_in", "dev") for group in largest.get(split, [])], note=area_note(art)))
    return part("Groups of runs", *items, text=text)


def section_data(art: dict) -> dict:
    """Section 2: the data, from cleaning and target to splits and groups.

    Args:
        art: The artifacts (load_artifacts). Uses cleaning, dataset and model_data.

    Returns:
        A section (make_section) with the parts of cleaning_part, target_part, splits_part and groups_part.
    """
    return make_section(2, "Which runs the models learn from, what they are asked to predict, and how the runs for the test were "
                           "set aside before any model was fitted.",
                        [cleaning_part(art), target_part(art), splits_part(art), groups_part(art)])


# ---------------------------------------------------------------- section 3: steepness bands

def ablation_text(row: dict, block: str) -> str:
    """Say in words what one row of the block ablation found.

    Args:
        row: The row (development.json, block_ablation).
        block: What was taken out or added, as the object of a sentence: "the bands".

    Returns:
        A sentence, worded by difference_text.
    """
    change = f"changes the RPS by {row['diff']:+.4f} (standard error {row['se']:.4f})"
    done, word = (f"Taking {block} out", "without") if row["change"] == "removed" else (f"Adding {block}", "with")
    claim = f"{'less' if row['diff'] > 0 else 'more'} accurate {word} them"
    return f"{done} {change}: {difference_text(row['diff'], row['se'], 'the model is', claim)}."


def band_records(art: dict) -> list[dict]:
    """Sum up the sixteen steepness bands of the development runs of each class.

    Args:
        art: The artifacts, with model_data.

    Returns:
        One dict per band and class, in the order of BAND_COLUMNS and CLASS_NAMES: column, measured (what the slope is
        that of), band, class (its number), n (runs), mean, and one figure per entry of SCORE_QUANTILES; all in percent of a
        run: of its length, for a run area of its ground or of its way down.
    """
    runs = development_runs(art)
    records = []
    for (column, (measured, band)), (k, _) in itertools.product(BAND_COLUMNS.items(), enumerate(mc.CLASS_NAMES)):
        values = runs.loc[runs["y"] == k, column]
        records.append({"column": column, "measured": measured, "band": band, "class": k, "n": len(values), "mean": values.mean()}
                       | dict(zip(SCORE_QUANTILES, values.quantile(list(SCORE_QUANTILES.values())))))
    return records


def bands_chart(records: list[dict], runs_text: str) -> go.Figure:
    """Draw the spread of the sixteen bands by class, the slope of the ground above that along the run.

    Args:
        records: The bands (band_records).
        runs_text: Which runs these are, for the reader.

    Returns:
        A figure with two charts of the same eight bands. A mark is a median, its line the middle half of the runs.
    """
    bands = list(dict.fromkeys(record["band"] for record in records))
    kinds = list(dict.fromkeys(record["measured"] for record in records))
    fig = panels(kinds, rows=len(kinds), shared_xaxes=True, vertical_spacing=0.1)
    for (row, measured), (k, name) in itertools.product(enumerate(kinds, start=1), enumerate(mc.CLASS_NAMES)):
        own = [record for record in records if record["measured"] == measured and record["class"] == k]
        low, middle, high = (np.array([record[q] for record in own]) for q in ("25%", "Median", "75%"))
        fig.add_trace(go.Scatter(
            x=[bands.index(record["band"]) + 0.17 * (k - 1.5) for record in own], y=tidy(middle, 2), mode="markers",
            cliponaxis=False, name=name.capitalize(), legendgroup=name, showlegend=row == 1,
            marker={"color": CLASS_COLORS[k], "size": 9},
            error_y={"type": "data", "array": tidy(high - middle, 2), "arrayminus": tidy(middle - low, 2),
                     "color": CLASS_COLORS[k], "thickness": 2, "width": 0},
            customdata=[[record["band"], round(float(a), 1), round(float(b), 1)] for record, a, b in zip(own, low, high)],
            hovertemplate="%{customdata[0]} degrees: median %{y:.1f}%<br>middle half %{customdata[1]}% to %{customdata[2]}%"
                          "<extra>" + name.capitalize() + "</extra>"), row=row, col=1)
    fig.update_xaxes(tickvals=list(range(len(bands))), ticktext=[f"{band}°" for band in bands], showgrid=False)
    fig.update_yaxes(title_text="Share of the run", ticksuffix="%", rangemode="tozero")
    return describe(fig, "Steepness bands by rating", "A mark is the median share of a run in the band, and its line "
                    f"holds the middle half of the {runs_text} with that rating. Where the four marks of a band rise from easy "
                    "to expert, the band tells the ratings apart.", 560, margin={"t": 72})


def bands_part(art: dict) -> dict:
    """Show how much of a run lies in each steepness band, by rating.

    Args:
        art: The artifacts (load_artifacts). Uses model_data, of which only the development runs are looked at, and quick.

    Returns:
        A part (part) with a chart and a table of the sixteen bands. Only a gap without model_data.
    """
    heading = "How steep the runs of each rating are"
    if art["model_data"] is None:
        return part(heading, gap(art, "model_data", "The steepness bands by rating"))
    records, runs_text = band_records(art), "development runs"
    rows = [record | {"class": class_cell(record["class"])} for record in records]
    return part(
        heading, bands_chart(records, runs_text),
        make_table("Steepness bands in numbers", f"Which share of a run lies in the band, for the {runs_text} by rating; half of "
                   "the runs lie between the 25% and the 75% column.",
                   [("Measured on", "measured", "text"), ("Band, degrees", "band", "text"), ("Rating", "class", "text"),
                    ("Runs", "n", "count"), ("Mean", "mean", "percent"),
                    *((name, name, "percent") for name in SCORE_QUANTILES)], rows),
        text="The slope of the ground is that of the hillside under the run; the slope along the run is what the skier goes "
             "down, which is less where a run crosses a hillside. A run of 200 m with 50 m at 20 to 30 degrees has 25% in that "
             "band. Test runs are left out: their ratings are shown only as test results."
             + (" A quick run counts the runs it held back as its pretend test here too." if art["quick"] else ""))


def band_facts(art: dict) -> list[dict]:
    """Put together what each band says about the rating on its own, and which older figure it repeats.

    Args:
        art: The artifacts, with variable_analysis. Uses correlation.

    Returns:
        One dict per entry of BAND_COLUMNS: measured, band, ar and iv_mean, and closest and rho: the predictor of block A it
        correlates with most, up or down, and how strongly (both None without correlation).
    """
    facts = art["variable_analysis"].set_index("variable")
    matrix = None if art["correlation"] is None else correlation_matrix(art)
    rows = []
    for column, (measured, band) in BAND_COLUMNS.items():
        near = None if matrix is None else matrix.loc[column, mc.BLOCKS["A"]].dropna()
        closest = None if near is None or near.empty else near.abs().idxmax()
        rows.append({"measured": measured, "band": band, "ar": facts.loc[column, "ar"], "iv_mean": facts.loc[column, "iv_mean"],
                     "closest": closest, "rho": None if closest is None else near[closest]})
    return rows


def band_strength_chart(rows: list[dict], best: tuple[str, float]) -> go.Figure:
    """Draw how well each band ranks the runs on its own, beside the best figure of the older slope summary.

    Args:
        rows: The bands (band_facts).
        best: Name and accuracy ratio, without its sign, of the strongest predictor of block A.

    Returns:
        A figure with two marks per band, one for the ground and one for the slope along the run, and a line for best.
    """
    fig, bands = go.Figure(), list(dict.fromkeys(row["band"] for row in rows))
    for measured, color, symbol in zip(dict.fromkeys(row["measured"] for row in rows), (INK_2, ACCENT), ("circle", "diamond")):
        own = [row for row in rows if row["measured"] == measured]
        fig.add_trace(go.Scatter(
            x=tidy(row["ar"] for row in own), y=[f"{row['band']}°" for row in own], mode="markers", name=measured,
            marker={"color": color, "symbol": symbol, "size": 11, "line": {"color": SURFACE, "width": 1}},
            hovertemplate="%{y}: accuracy ratio %{x:.3f}<extra>" + measured + "</extra>"))
    fig.add_trace(go.Scatter(x=tidy([best[1]] * len(bands)), y=[f"{band}°" for band in bands], mode="lines",
                             name=f"{best[0]}, for comparison", line={"color": INK_2, "width": 1.5, "dash": "dash"},
                             hovertemplate=f"{best[0]}: accuracy ratio {best[1]:.3f}<extra></extra>"))
    return describe(fig, "The sixteen columns one by one", "Further right, the band alone ranks the runs better; below 0, more "
                    "of the band means an easier run. The dashed line is the best figure of the slope summary the pipeline had "
                    "before.",
                    400, margin={"t": 56}, xaxis={"title": {"text": "Accuracy ratio of the column alone"}},
                    yaxis={"autorange": "reversed", "showgrid": False})


def bands_worth_part(art: dict) -> dict:
    """Show what the bands say on their own, and what they add to the slope summary the pipeline had before.

    Args:
        art: The artifacts (load_artifacts). Uses variable_analysis and correlation (the bands one by one) and development
            (block_ablation, rows B and B_alone); what a missing one would show is a gap or left out. Uses quick to name
            the folds.

    Returns:
        A part (part) with a chart and a table of the bands one by one, and a table of the two trials.
    """
    items, sentences = [], []
    if art["variable_analysis"] is None:
        items.append(gap(art, "variable_analysis", "The bands one by one"))
    else:
        rows, facts = band_facts(art), art["variable_analysis"].set_index("variable")["ar"]
        older = facts[mc.BLOCKS["A"]].abs()
        best, strongest = (older.idxmax(), older.max()), max(rows, key=lambda row: abs(row["ar"]))
        sentences.append(f"One by one: the strongest band ({strongest['measured'].lower()}, {strongest['band']} degrees) has an "
                         f"accuracy ratio of {strongest['ar']:.3f} on its own, beside {best[1]:.3f} for {best[0]}. The bands "
                         "and the slope summary describe the same slopes, so they overlap.")
        items += [band_strength_chart(rows, best), make_table(
            "The sixteen columns one by one in numbers", "What each band says about the rating on its own (all development "
            "runs), and the figure of the older slope summary it is most alike; near 1 or -1 the two say the same.",
            [("Measured on", "measured", "text"), ("Band, degrees", "band", "text"), ("Accuracy ratio", "ar", "number"),
             ("Information value, mean", "iv_mean", "number"), ("Closest slope summary", "closest", "text"),
             ("Correlation with it", "rho", "number")], rows)]
        if art["correlation"] is None:
            items.append(gap(art, "correlation", "What the bands are most alike"))
    ablation = (art["development"] or {}).get("block_ablation", [])
    tried = {row["block"]: row for row in ablation if row["block"] in ("B", "B_alone")}
    if not tried:
        items.append(gap(art, "development", "What the models lose without the bands"))
    else:
        names = {"B": "List for tree models before pruning, without its bands",
                 "B_alone": "Slope summary alone, with all bands added"}
        items.append(make_table(
            "With and without the bands", f"RPS of XGBoost before and after the change, lower is better; each number is a "
            f"{folds_text(art, (1,))}. {DIFFERENCE_RULE}",
            [("Trial", "name", "text"), ("Predictors changed", "n_columns", "count"), ("RPS before", "rps_before", "score"),
             ("RPS after", "rps", "score"), ("Change in RPS", "diff", "change"), ("Standard error", "se", "score")],
            [row | {"name": names[block]} for block, row in tried.items()]))
        sentences.append(
            "What they add beside other measures of steepness was tried twice; a lower RPS is better. The first trial starts "
            f"from the list for tree models before pruning, which held {tried['B']['n_columns']} of the {len(mc.BLOCKS['B'])} "
            f"band predictors (the sixteen columns and shares made from them). {ablation_text(tried['B'], 'the bands')} The "
            f"second trial starts from the slope summary alone. {ablation_text(tried['B_alone'], 'all the bands')}")
    sentences.append("Whatever they add to the models, the bands describe a run in words a skier understands: how much of it is "
                     "how steep.")
    return part("What the bands add", *items, text=" ".join(sentences))


def section_bands(art: dict) -> dict:
    """Section 3: the steepness bands that were added to the pipeline, and what they are worth to the models.

    Args:
        art: The artifacts (load_artifacts). Uses model_data, variable_analysis, correlation and development.

    Returns:
        A section (make_section) with the parts of bands_part and bands_worth_part.
    """
    return make_section(3, "For every run the pipeline measures which share of it lies in each band of steepness: 10 to 20 "
                           "degrees, 20 to 30 and so on, and over 20, 30 and 40 degrees. It does so twice, for the slope of the "
                           "ground and for the slope along the run, which makes sixteen columns. For a run line both are shares "
                           "of its length, for a run area of its ground and of its way down.",
                        [bands_part(art), bands_worth_part(art)])


# ---------------------------------------------------------------- section 4: variable analysis

def correlation_matrix(art: dict) -> pd.DataFrame:
    """The correlations of correlation.csv with the names of the predictors on both sides."""
    table = art["correlation"]
    return table.set_index(table.columns[0]).rename_axis(None)


def funnel_counts(log_rows: pd.DataFrame) -> list[dict]:
    """Count how many predictors each list has left after every stage of the selection.

    Args:
        log_rows: The table of selection_log.csv.

    Returns:
        One dict per stage in the order they were done: stage (a key of STAGES) and the number of predictors left in linear,
        linear_full and tree. The rows of list "both" count for all three. Those of "linear" count for both linear lists,
        but for backward elimination, which shortens only that of F1. The stage for curves drops nothing and is left out.
    """
    left, rows = dict.fromkeys(mc.FAMILY_LISTS.values(), 0), []
    for stage in STAGES:
        own = log_rows[log_rows["stage"] == stage]
        if own.empty:
            continue
        for name in left:
            rows_of_list = own[own["list"].isin(["both", name if stage == tm.BACKWARD else name.removesuffix("_full")])]
            joins = stage in ("allowlist", "block join")        # where the predictors of a list come from
            decided = rows_of_list["decision"].value_counts()
            left[name] += decided.get("kept", 0) if joins else -decided.get("dropped", 0)
        rows.append({"stage": stage} | {name: int(n) for name, n in left.items()})
    return rows


def funnel_chart(rows: list[dict]) -> go.Figure:
    """Draw how the lists of predictors became shorter.

    Args:
        rows: One dict per stage: label (its name) and the number of predictors left in each list (funnel_counts).

    Returns:
        A figure with one small chart per list and one bar per stage.
    """
    names = list(dict.fromkeys(mc.FAMILY_LISTS.values()))
    fig = panels([LIST_NAMES[name].capitalize() for name in names], shared_yaxes=True, horizontal_spacing=0.04)
    for column, name in enumerate(names, start=1):
        fig.add_trace(go.Bar(x=[row[name] for row in rows], y=[row["label"] for row in rows], orientation="h", showlegend=False,
                             marker={"color": COUNT, "cornerradius": 4}, width=0.6, text=[f"{row[name]}" for row in rows],
                             textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x} left<extra></extra>"),
                      row=1, col=column)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, 1.15 * max(row[name] for row in rows for name in names)])
    return describe(fig, "Selection of the predictors", "Each bar is the number of predictors left after a stage, "
                    "from top to bottom.", 110 + 30 * len(rows))


def funnel_part(art: dict) -> dict:
    """Show how the candidate predictors became the lists of the models.

    Args:
        art: The artifacts (load_artifacts). Uses selection_log and feature_spec (the finished lists).

    Returns:
        A part (part) with what each stage does, a chart and a table of the predictors left. Gaps for what is missing.
    """
    heading = "From all candidates to the finished lists"
    if art["selection_log"] is None:
        return part(heading, gap(art, "selection_log", "The selection of the predictors"))
    counted = funnel_counts(art["selection_log"])
    rows = [row | {"label": STAGES[row["stage"]][0]} for row in counted]
    items = [funnel_chart(rows)]
    if art["feature_spec"] is None:
        items.append(gap(art, "feature_spec", "The finished lists"))
    else:
        rows.append({"label": "Finished lists"} | {name: len(entry["columns"]) for name, entry in art["feature_spec"].items()})
    names = dict.fromkeys(mc.FAMILY_LISTS.values())
    items.append(make_table(
        "Predictors left after each stage", "From top to bottom the lists get shorter; the last line is what the models use.",
        [("Stage", "label", "text"), *((LIST_NAMES[name].capitalize(), name, "count") for name in names)],
        rows))
    return part(heading, *items, text="Each list was made step by step, on development runs only.",
                points=[f"{STAGES[row['stage']][0]}: {STAGES[row['stage']][1]}" for row in counted])


def decision_cell(row: dict, name: str) -> dict:
    """Say in one cell whether a predictor is in a list, and if not, why.

    Args:
        row: A row of variable_analysis.csv.
        name: The list: "linear", "linear_full" or "tree".

    Returns:
        A cell (cell): "kept", or "dropped" with the reason of the log.
    """
    decision, reason = row[f"decision_{name}"], row[f"reason_{name}"]
    text = decision if decision == "kept" or pd.isna(reason) else f"{decision}, {reason}"
    return {"text": text, "sort": text}


def master_part(art: dict) -> dict:
    """List every candidate predictor with all that was found out about it.

    Args:
        art: The artifacts (load_artifacts). Uses variable_analysis.

    Returns:
        A part (part) with one table, a line per predictor of the allowlist. Only a gap without variable_analysis.
    """
    heading = "Every candidate predictor"
    if art["variable_analysis"] is None:
        return part(heading, gap(art, "variable_analysis", "The table of all candidate predictors"))
    records = [row | {
        "direction": DIRECTIONS.get(row["direction"]), "expected": DIRECTIONS[row["expected_sign"]],
        **{f"list_{name}": decision_cell(row, name) for name in ("linear", "linear_full", "tree")}}
        for row in art["variable_analysis"].to_dict("records")]
    return part(heading, make_table(
        "All candidate predictors", "One line per predictor, measured on all development runs. Click a heading to sort. The "
        "direction says whether more of it means a harder or an easier run; the last three columns say whether each list of "
        "predictors kept it, and why not.",
        [("Predictor", "variable", "text"), ("Block", "block", "text"), ("Missing", "missing_pct", "percent"),
         *((f"Information value, {name.lower()}", f"iv_{k}", "number") for k, name in enumerate(THRESHOLDS, start=1)),
         ("Information value, mean", "iv_mean", "number"), ("Accuracy ratio", "ar", "number"), ("Monotone", "monotone", "yes_no"),
         ("Direction", "direction", "text"), ("Expected direction", "expected", "text"),
         ("Cluster, tree list", "cluster_tree", "count"), ("Cluster, linear lists", "cluster_linear", "count"),
         ("VIF", "vif", "number"), ("List for F1", "list_linear", "text"), ("List for F2", "list_linear_full", "text"),
         ("List for tree models", "list_tree", "text")], records),
        text="Information value: how much a predictor says about the answer to one yes/no question; under "
             f"{mc.MIN_IV:g} is next to nothing. Accuracy ratio: how well it ranks the runs on its own, from -1 to 1. Monotone: "
             "the mean rating rises or falls all the way along it. Predictors of one cluster say nearly the same, and one of "
             f"them is kept. VIF: how well the others can stand in for it. The predictors of linear models have one under "
             f"{mc.VIF_LIMIT:g}, worked out from the values as measured, before extreme ones are capped and logarithms are "
             "taken. Names end in their unit: _pct percent, _deg degrees, _m metres. Blocks: "
             + ", ".join(block_text(block) for block in mc.BLOCKS if block not in mc.DIAGNOSTIC_BLOCKS) + ".")


def bins_chart(variable: str, rows: list[dict]) -> go.Figure:
    """Draw how the ratings change along one predictor.

    Args:
        variable: Its name.
        rows: Its bins in order: bin (the range or value), share (of the runs), mean_y and share_0 to share_3.

    Returns:
        A figure with the mix of ratings in each bin above the mean rated class of the bin.
    """
    bins = [row["bin"] for row in rows]
    shares = [f"{row['share']:.1%} of the runs" for row in rows]
    fig = panels(["Mix of the ratings", "Mean rated class, 0 easy to 3 expert"], rows=2, shared_xaxes=True, vertical_spacing=0.12,
                 row_heights=[0.6, 0.4])
    for k, name in enumerate(mc.CLASS_NAMES):
        fig.add_trace(go.Bar(x=bins, y=tidy(row[f"share_{k}"] for row in rows), name=name.capitalize(),
                             marker={"color": CLASS_COLORS[k], "line": {"color": SURFACE, "width": 1}}, customdata=shares,
                             hovertemplate="%{x} (%{customdata})<br>%{y:.1%} rated " + name + "<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=bins, y=tidy((row["mean_y"] for row in rows), 3), mode="lines+markers", showlegend=False,
                             cliponaxis=False, line={"color": INK_2, "width": 2}, marker={"color": INK_2, "size": 8},
                             customdata=shares,
                             hovertemplate="%{x} (%{customdata})<br>mean rated class %{y:.2f}<extra></extra>"), row=2, col=1)
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(tickformat=".0%", range=[0, 1], row=1)
    fig.update_yaxes(rangemode="tozero", row=2)
    return describe(fig, f"{variable}: mix of the ratings and mean rated class", "From left to right the predictor grows, in "
                    "steps of about equally many development runs. A useful predictor changes the mix from step to step; a line "
                    "that goes up or down all the way is monotone.", 460, barmode="stack", bargap=0.1, margin={"t": 72})


def drill_down_part(art: dict) -> dict:
    """Let the reader look at one predictor at a time.

    Args:
        art: The artifacts (load_artifacts). Uses binning_base (the bins as they were cut, for the chart) and binning (those
            pooled to a few steps, for the table; for the chart too without binning_base). Uses variable_analysis to put
            the strongest predictors first.

    Returns:
        A part (part) with a choice of predictors, each with a chart and a table. Gaps for what is missing.
    """
    heading = "One predictor at a time"
    fine, pooled = art["binning_base"], art["binning"]
    gaps = [gap(art, name, what) for name, what in (
        ("binning_base", "The fine steps of each predictor" + ("" if pooled is None else ", so the charts show the pooled ones")),
        ("binning", "The pooled steps of each predictor")) if art[name] is None]
    if fine is None and pooled is None:
        return part(heading, *gaps)
    names = list(fine or pooled)
    blocks = {name: block for block, columns in mc.BLOCKS.items() for name in columns}
    if art["variable_analysis"] is not None:
        strength = art["variable_analysis"].set_index("variable")["iv_mean"]
        names = sorted(names, key=lambda name: -strength.get(name, 0))
    options = {}
    for name in names:
        rows, table_rows = (fine or pooled)[name], (pooled or fine)[name]
        options[f"{name} ({BLOCK_NAMES[blocks[name]]})"] = [
            *([bins_chart(name, rows)] if rows else []),
            make_table(f"{name}: the same in pooled steps", "The steps are joined until the mean rated class goes one way, as "
                       "far as it does. Weight of evidence: above 0, runs in this range are more often on the harder side of the "
                       "question than runs are on average.",
                       [("Pooled range", "bin", "text"), ("Share of the runs", "share", "share"),
                        ("Mean rated class", "mean_y", "number"),
                        *((f"Rated {label}", f"share_{k}", "share") for k, label in enumerate(mc.CLASS_NAMES)),
                        *((f"Weight of evidence, {label.lower()}", f"woe_{k}", "number")
                          for k, label in enumerate(THRESHOLDS, start=1))], table_rows)]
    return part(heading, *gaps, choice("Predictor", options), text="Pick a predictor to see how the ratings change with it"
                + (", the strongest first." if art["variable_analysis"] is not None else "."))


def correlation_chart(matrix: pd.DataFrame) -> go.Figure:
    """Draw how alike the numeric predictors are, with those that go together side by side.

    Args:
        matrix: The correlations (correlation_matrix).

    Returns:
        A square heatmap from -1 to 1. Its order comes from average linkage on 1 less the size of the correlation. A cell
        is empty where a predictor has the same value for all runs.
    """
    distance = 1 - matrix.abs().fillna(0).to_numpy()
    np.fill_diagonal(distance, 0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="average", optimal_ordering=True))
    names = matrix.index[order].tolist()
    fig = go.Figure(go.Heatmap(
        z=[tidy(row, 2) for row in matrix.to_numpy()[np.ix_(order, order)]], x=names, y=names, zmin=-1, zmax=1,
        colorscale=color_steps(DIVERGING), colorbar={"title": {"text": "Correlation"}, "thickness": 12, "outlinewidth": 0},
        hovertemplate="%{y}<br>%{x}<br>correlation %{z:.2f}<extra></extra>"))
    return describe(fig, "Correlation between the numeric predictors", "Red: two predictors rise and fall together; blue: "
                    "one rises where the other falls; grey: they have little to do with each other. Red squares along the "
                    "diagonal are groups of predictors that say nearly the same. A cell is empty where one of the two never "
                    "changes. Drag a rectangle to look closer.",
                    max(420, 11 * len(names) + 160), margin={"t": 8},
                    xaxis={"showgrid": False, "tickfont": {"size": 9}, "tickangle": 90, "dtick": 1},
                    yaxis={"showgrid": False, "tickfont": {"size": 9}, "autorange": "reversed", "dtick": 1})


def correlation_part(art: dict) -> dict:
    """Show which predictors say the same.

    Args:
        art: The artifacts (load_artifacts). Uses correlation.

    Returns:
        A part (part) with a heatmap and a table of the TOP_PAIRS most alike pairs. Only a gap without correlation.
    """
    heading = "Predictors that say the same"
    if art["correlation"] is None:
        return part(heading, gap(art, "correlation", "The correlation between the predictors"))
    matrix = correlation_matrix(art)
    values, (first, second) = matrix.to_numpy(), np.triu_indices(len(matrix), k=1)
    pairs = pd.DataFrame({"a": matrix.index[first], "b": matrix.index[second], "rho": values[first, second]}).dropna()
    pairs = pairs.sort_values("rho", key=np.abs, ascending=False, kind="stable")
    twins = matrix.loc["p90_grade_pct", "along_p90_deg"]
    return part(
        heading, correlation_chart(matrix),
        make_table("Closest pairs", f"The {TOP_PAIRS} pairs of predictors that are most alike; near 1 they say the same, near -1 "
                   "the opposite.", [("Predictor", "a", "text"), ("Goes with", "b", "text"), ("Correlation", "rho", "number")],
                   pairs.head(TOP_PAIRS).to_dict("records")),
        text=f"Of predictors that correlate at {mc.TREE_CLUSTER_RHO:g} or more, tree models keep one; for linear models "
             f"{mc.LINEAR_CLUSTER_RHO:g} is enough. When two are about equally strong, chance decides which one is kept: "
             f"p90_grade_pct and along_p90_deg, with a correlation of {cell(twins, 'number')['text']}, are two measures of the "
             "same thing. Whichever of them leads a list, read it as steepness along the run.")


def ablation_gain(row: dict) -> float:
    """By how much a block lowers the RPS, whether it was taken out or added; under 0, the model is better without it."""
    return row["diff"] if row["change"] == "removed" else -row["diff"]


def ablation_chart(rows: list[dict], folds: str) -> go.Figure:
    """Draw what each block of predictors is worth.

    Args:
        rows: The rows of block_ablation in development.json.
        folds: The folds they were scored on (folds_text).

    Returns:
        A figure with one mark per block, in one colour for those taken out of the list and in another for those added.
    """
    fig = go.Figure()
    for change, name, color, symbol in (("removed", "Taken out of the list", INK_2, "circle"),
                                        ("added", "Added to the list", ACCENT, "diamond")):
        own = [row for row in rows if row["change"] == change]
        fig.add_trace(go.Scatter(
            x=tidy((ablation_gain(row) for row in own), 5), y=[block_text(row["block"]) for row in own], mode="markers",
            name=name,
            marker={"color": color, "symbol": symbol, "size": 11},
            error_x={"type": "data", "array": tidy((row["se"] for row in own), 5), "color": color, "thickness": 1.5, "width": 0},
            customdata=tidy((row["se"] for row in own), 5),
            hovertemplate="%{y}<br>gain in RPS %{x:.4f}, standard error %{customdata:.4f}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=[block_text(row["block"]) for row in rows])
    return describe(fig, f"What each block is worth to XGBoost, {folds}", "Right of 0, the model is better with the block; the "
                    "line is one standard error to each side, so a mark whose line reaches 0 is less than one away from it. "
                    + DIFFERENCE_RULE,
                    120 + 30 * len(rows), margin={"t": 56},
                    xaxis={"title": {"text": "Gain in RPS from the block"}, "zeroline": True, "zerolinecolor": INK_2,
                           "zerolinewidth": 1}, yaxis={"autorange": "reversed", "showgrid": False})


def ablation_part(art: dict) -> dict:
    """Show what each block of predictors is worth, and what comes with the local context.

    Args:
        art: The artifacts (load_artifacts). Uses development (block_ablation), candidates and feature_spec (resort_users), and
            quick to name the folds.

    Returns:
        A part (part) with a chart and a table, a line per block. Only a gap without development or without these rows.
    """
    heading, rows = "What each block of predictors is worth", (art["development"] or {}).get("block_ablation")
    if not rows:
        return part(heading, gap(art, "development", "The worth of each block"))
    folds = folds_text(art, (1,))
    records = [row | {"name": block_text(row["block"]), "gain": ablation_gain(row), "clear": abs(row["diff"]) > row["se"],
                      "what": "taken out" if row["change"] == "removed" else "added",
                      "joins": row["joins"] if row["block"] in mc.OPTIONAL_BLOCKS else None} for row in rows]
    users = resort_users(art)
    names = sorted(name for models in (users or {}).values() for name in models)
    known = ("" if users is None else " No candidate uses them." if not names else
             f" {listed(names)} {'use' if len(names) > 1 else 'uses'} some of them (section 11 says which), and that is part of "
             "the advantage on in-resort runs.")
    return part(
        heading, ablation_chart(rows, folds),
        make_table("Blocks of predictors", "RPS of XGBoost before and after a block is taken out or added; each number is a "
                   f"{folds}. The gain is how much lower the RPS is with the block.",
                   [("Block", "name", "text"), ("Trial", "what", "text"), ("Predictors changed", "n_columns", "count"),
                    ("RPS before", "rps_before", "score"), ("RPS after", "rps", "score"), ("Gain in RPS", "gain", "change"),
                    ("Standard error", "se", "score"), ("More than one standard error", "clear", "yes_no"),
                    ("Joined the lists", "joins", "yes_no")], records),
        text="All trials but the last start from the list for tree models as it was before F, G and J could join and before "
             "pruning; the last one starts from the slope summary alone. A block that hardly matters here can still say a lot on "
             "its own, because the blocks repeat each other. OSM tags (F), local context (G) and whether a run is mapped as a "
             "line or an area (J) join the lists only if they lower the RPS by more than one standard error. Geography and "
             "words in the name are measured for information and never used.",
        points=["Local context compares a run with the other runs of its resort. The whole resort must be mapped first, a "
                f"prediction can change when runs are added to it, and groups of fewer than {mc.MIN_GROUP_RUNS} runs get no "
                "values at all (ctx_missing marks them).",
                f"Four of these predictors ({', '.join(GROUP_CONSTANTS)}) are the same for every run of a resort. A model that "
                f"has them can recognise a resort it has seen, which helps only there.{known}",
                "The tags for glades (gladed) and grooming (grooming_cat) come from mappers. A run without the tag counts as not "
                "gladed or as untagged, so a prediction can change when a mapper adds one."])


def survival_table(art: dict) -> dict:
    """List in how many folds each predictor would be chosen again.

    Args:
        art: The artifacts (load_artifacts). Needs development (selection_stability); uses feature_spec for the finished lists.

    Returns:
        A table (make_table) with one line per candidate predictor, the most steadily chosen first.
    """
    spec = art["feature_spec"]
    lists = {} if spec is None else {f"in_{name}": spec[name]["columns"] for name in ("tree", "linear_full", "linear")}
    records = [row | {name: row["variable"] in columns for name, columns in lists.items()}
               for row in art["development"]["selection_stability"]]
    return make_table(
        "How often each predictor is chosen", "The choice made again on the training runs of each fold of repeat 1: a predictor "
        "that is chosen in every fold does not depend on which resorts are looked at.",
        [("Predictor", "variable", "text"), ("Tree list, folds", "tree_folds", "count"),
         ("Full linear list, folds", "linear_full_folds", "count"), ("Of folds", "n_folds", "count"),
         *((f"In the {LIST_NAMES[name.removeprefix('in_')]}", name, "yes_no") for name in lists)],
        sorted(records, key=lambda row: -(row["tree_folds"] + row["linear_full_folds"])))


def sign_table(art: dict) -> dict:
    """List the coefficients of F1 in each fold.

    Args:
        art: The artifacts (load_artifacts). Needs development (coefficient_stability).

    Returns:
        A table (make_table) with one line per column of the design matrix of F1, and one column per fold.
    """
    rows = art["development"]["coefficient_stability"]
    folds = list(dict.fromkeys(key for row in rows for key in row if key.startswith("coef_fold_")))

    def steady(row: dict) -> bool:
        """Whether the coefficient has the same sign in all folds."""
        return row["positive_folds"] in (0, row["n_folds"])

    return make_table(
        "Coefficients of F1 fold by fold", "One line per column of the ordered logit, fitted on the training runs of each fold "
        "of repeat 1. A sign that changes from fold to fold can't be trusted. The columns of one curve (_sp_) belong together, "
        "and their signs mean nothing.",
        [("Column", "column", "text"), ("Predictor", "variable", "text"), ("Expected direction", "expected", "text"),
         *((f"Fold {key.removeprefix('coef_fold_')}", key, "number") for key in folds), ("Mean", "coef_mean", "number"),
         ("Spread", "coef_sd", "number"), ("Folds with a plus", "positive_folds", "count"), ("Of folds", "n_folds", "count"),
         ("Same sign in all", "steady", "yes_no")],
        [row | {"expected": DIRECTIONS[row["expected_sign"]], "steady": steady(row)} for row in rows])


def selection_stability_part(art: dict) -> dict:
    """Show whether other runs would have led to the same predictors and signs.

    Args:
        art: The artifacts (load_artifacts). Uses development (selection_stability and coefficient_stability) and feature_spec.

    Returns:
        A part (part) with one table of the predictors and one of the coefficients. Only a gap without development.
    """
    heading = "Would other runs give the same predictors?"
    if art["development"] is None:
        return part(heading, gap(art, "development", "The stability of the choice"))
    return part(heading, survival_table(art), sign_table(art),
                text="The folds repeat the choice up to the block join, so the counts are about the lists before tree pruning "
                     "and backward elimination. A predictor with every fold need not be in a finished list, because those last "
                     "two stages may have dropped it.")


def section_variables(art: dict) -> dict:
    """Section 4: what each candidate predictor says about the rating, and how the lists of the models were chosen.

    Args:
        art: The artifacts (load_artifacts). Uses selection_log, feature_spec, variable_analysis, binning, binning_base,
            correlation and development.

    Returns:
        A section (make_section) with the parts of funnel_part, master_part, drill_down_part, correlation_part, ablation_part
        and selection_stability_part.
    """
    return make_section(4, "What each candidate predictor says about the rating on its own, which of them repeat each other, and "
                           "which ended up in the models. Everything here was measured on development runs.",
                        [funnel_part(art), master_part(art), drill_down_part(art), correlation_part(art), ablation_part(art),
                         selection_stability_part(art)])


# ---------------------------------------------------------------- section 5: transformation and normalization

def why_text(variable: str, entry: dict, facts: pd.Series | None) -> str:
    """Say why a predictor is prepared as it is for a linear model.

    Args:
        variable: Its name.
        entry: Its list in feature_spec.json.
        facts: Its row of variable_analysis.csv, for the figures behind the reason; None without them.

    Returns:
        The reasons, separated by semicolons.
    """
    def figure(name: str, words: str) -> str:
        """A figure of the predictor in a sentence, or nothing when it is not known."""
        return "" if facts is None or pd.isna(facts[name]) else words.format(facts[name])

    if variable in entry["categorical"]:
        return "it is a text, so each value gets a column of its own"
    if variable in entry["indicator"]:
        return "nearly all runs have 0" + figure("zero_pct", " ({:.0f}% of them)") + ", so only whether it is above 0 counts"
    reasons = []
    if variable in entry["log"]:
        reasons.append("it is skewed" + figure("skew", " (skewness {:.1f})") + ", and the logarithm pulls the long tail in")
    if variable in entry["share"]:
        reasons.append("it is a percentage, brought to 0 to 1")
    if variable in entry["spline"]:
        reasons.append("the rating does not follow it along a straight line, and a curve lowers the RPS")
    return "; ".join([*reasons, "a few extreme values would pull the whole line"])


def section_transforms(art: dict) -> dict:
    """Section 5: how the predictors are prepared for the models that need it.

    Args:
        art: The artifacts (load_artifacts). Uses development (transforms), feature_spec and variable_analysis (the reasons).

    Returns:
        A section (make_section) with the steps, and a choice of the three lists with one table each. Gaps for what is
        missing.
    """
    intro = ("Linear models and the neural network need predictors of similar size without wild values; tree models do not. "
             "Every figure used for this was learned on development runs.")
    low, high = mc.CLIP_PERCENTILES
    points = [f"Extreme values are capped at the {low:g} and {high:g} percentiles of the development runs.",
              "Gaps are filled with the median.",
              f"A predictor with a skewness above {mc.LOG_SKEW:g} that is never negative is replaced by log(1 + x); percentages "
              "are divided by 100.",
              f"When at least {mc.INDICATOR_ZERO_SHARE:.0%} of the runs have 0, a linear model only sees whether the value is "
              "above 0.",
              "Everything is then scaled to mean 0 and standard deviation 1, so that coefficients can be compared. A text "
              "becomes one 0/1 column per value but the first."]
    texts = {"points": points, "text": (
        "The random forest and the XGBoost models (F3, F4 and F5) use the raw values: a tree only asks whether a value is above "
        "a limit, so caps, logarithms and scaling would not change it. A text is one column there, with its values numbered in "
        "alphabetical order. The logits (F1 and F2) and the neural network (F6), which shares the list of the tree models, get "
        "their predictors prepared, in this order and each step only where it applies:")}
    if art["development"] is None:
        return make_section(5, intro, [part("What is done", gap(art, "development", "The steps of each predictor"), **texts)])
    spec, facts = art["feature_spec"], art["variable_analysis"]
    facts = None if facts is None else facts.set_index("variable")
    rows = {name: [row for row in art["development"]["transforms"] if row["list"] == name] for name in LIST_NAMES}
    if spec is not None:
        for name, own in rows.items():
            rows[name] = [row | {"why": why_text(row["variable"], spec[name],
                                                 None if facts is None else facts.loc[row["variable"]])}
                          for row in own]
    titles = {"linear": "Preparation of the short list, for F1", "linear_full": "Preparation of the full list, for F2",
              "tree": "Preparation of the tree list, for the neural network (F6) only"}
    tables = {LIST_NAMES[name].capitalize(): [make_table(
        titles[name], "One line per predictor, with what is done to it. Values beyond the lowest and highest value kept are "
        "moved to them; a dash means that nothing is capped.",
        [("Predictor", "variable", "text"), ("Steps", "steps", "text"), ("Lowest value kept", "lower_cap", "number"),
         ("Highest value kept", "upper_cap", "number"), *([("Why", "why", "text")] if spec is not None else [])], own)]
        for name, own in rows.items()}
    gaps = [] if spec is not None else [gap(art, "feature_spec", "The reasons for the steps")]
    return make_section(5, intro, [part("What is done", *gaps, choice("List", tables), **texts)])


# ---------------------------------------------------------------- section 6: model development

def params_text(params: dict) -> str:
    """Write the settings of a model for the reader.

    Args:
        params: The settings by name, as in candidates.json.

    Returns:
        For example "max_depth = 4, gamma = 0.27", or "none" if there are none.
    """
    def short(value: object) -> str:
        """One value, with three digits if it has a fraction."""
        return "no limit" if value is None else f"{value:.3g}" if isinstance(value, float) else str(value)
    return ", ".join(f"{name} = {short(value)}" for name, value in params.items()) or "none"


def space_text(space: dict) -> str:
    """Write a search space for the reader.

    Args:
        space: The settings of one family by name (an entry of model_config.SEARCH_SPACES): a list of choices,
            or a (kind, low, high) tuple for a range.

    Returns:
        For example "max_depth: whole numbers 2 to 6; ...", or "nothing to tune" for an empty space.
    """
    kinds = {"whole": "whole numbers {} to {}", "even": "{} to {}", "log": "{} to {} on a log scale"}

    def choices(options: tuple | list) -> str:
        """What one setting may be."""
        if isinstance(options, tuple):
            return kinds[options[0]].format(*(f"{end:g}" for end in options[1:]))
        if len(options) > 5:
            return f"{len(options)} values from {min(options):g} to {max(options):g}"
        *others, last = ("no limit" if option is None else str(option) for option in options)
        return f"{', '.join(others)} or {last}"

    return "; ".join(f"{name}: {choices(options)}" for name, options in space.items()) or "nothing to tune"


def settings_table(cv_results: pd.DataFrame) -> pd.DataFrame:
    """Sum up the search for settings.

    Args:
        cv_results: cv_results.csv, one row per setting, stage, repeat and fold.

    Returns:
        One row per setting that was tried, best first within each family: family, setting_id, params (JSON),
        tune and final (mean RPS over the folds of each stage; missing if a fit failed or, for final, if it
        did not go on) and train_ar (mean, of the tuning).
    """
    def means(stage: str, column: str) -> pd.Series:
        """Mean of a column per setting in one stage; missing when it is missing in any fold."""
        return cv_results[cv_results["stage"] == stage].groupby("setting_id")[column].mean(skipna=False)

    tried = cv_results[cv_results["stage"] == "tune"].drop_duplicates("setting_id")[["family", "setting_id", "params"]]
    means_by_name = {"tune": means("tune", "rps"), "final": means("final", "rps"), "train_ar": means("tune", "train_ar")}
    tried = tried.assign(**{name: tried["setting_id"].map(values) for name, values in means_by_name.items()})
    return tried.sort_values(["family", "tune"], ignore_index=True)


def families_part(art: dict) -> dict:
    """Show which kinds of model were tried, and what the search could choose from.

    Args:
        art: The artifacts (load_artifacts). Uses development (number of predictors) and cv_results (number
            of settings tried); those columns are empty without them. Uses candidates for the colours.

    Returns:
        A part (part) with one table, a line per family and baseline. The search spaces come from model_config.
    """
    board, cv_results = leaderboard_rows(art), art["cv_results"]
    tried = {} if cv_results is None else cv_results[cv_results["stage"] == "tune"].groupby("family")["setting_id"].nunique()
    records = [{"family": family_cell(art, family), "n": board.get(family, {}).get("n_predictors"),
                "list": LIST_NAMES[mc.FAMILY_LISTS[family]] if family in mc.FAMILY_LISTS else
                mc.BASELINE_COLUMNS.get(family, "none"),
                "space": space_text(mc.SEARCH_SPACES.get(family, {})), "tried": tried.get(family)}
               for family in (*mc.FAMILY_SIMPLICITY, *tm.BASELINES)]
    return part("Families and their settings", make_table(
        "Families tried", "Each line is a kind of model, the simplest first, with the settings that the search could choose "
        "from; the baselines B0 to B2 have nothing to choose.",
        [("Family", "family", "text"), ("Predictors from", "list", "text"), ("Predictors", "n", "count"),
         ("Settings to choose from", "space", "text"), ("Settings tried", "tried", "count")], records))


def leaderboard_chart(art: dict, rows: list[dict]) -> go.Figure:
    """Draw the RPS of the families and baselines, with the spread between the folds.

    Args:
        art: The artifacts (load_artifacts). Uses candidates, for the colours, and quick.
        rows: Rows of the leaderboard with a valid score, in the order to draw them: family, rps and rps_sd.

    Returns:
        A figure with one dot per row.
    """
    chosen = {family: model for model, family in candidate_families(art).items()}
    fig = go.Figure()
    for row in rows:
        name, color = family_name(row["family"]), MODEL_COLORS.get(chosen.get(row["family"], row["family"]), MUTED)
        fig.add_trace(go.Scatter(
            x=tidy([row["rps"]], 5), y=[name], mode="markers", marker={"color": color, "size": 11}, showlegend=False,
            error_x={"type": "data", "array": tidy([row["rps_sd"]], 5), "color": color, "thickness": 1.5, "width": 0},
            hovertemplate=f"{name}<br>RPS %{{x:.4f}}<br>spread between folds {row['rps_sd']:.4f}<extra></extra>"))
    return describe(fig, f"RPS in cross-validation, {folds_text(art)}",
                    "Further left is better. A line is the spread between folds, not used for choosing: a hard fold is hard for "
                    "every model, so overlapping lines do not mean a tie. The candidates have their own colours, all others "
                    "are grey.", 90 + 30 * len(rows), margin={"t": 8}, xaxis={"title": {"text": "RPS (lower is better)"}},
                    yaxis={"autorange": "reversed", "showgrid": False})


def leaderboard_part(art: dict) -> dict:
    """Show how the families compare, and why their figures are a little too good.

    Args:
        art: The artifacts (load_artifacts). Needs development (leaderboard); uses candidates for the colours,
            and quick to name the folds.

    Returns:
        A part (part) with a chart of the RPS and the whole leaderboard. The chart leaves out families without a
        valid score; the table has them, with the reason. Only a gap when the leaderboard is empty.
    """
    rows, heading = art["development"]["leaderboard"], "Leaderboard in cross-validation"
    if not rows:
        return part(heading, gap(art, "development", "The leaderboard"))
    repeats = scored_repeats(art)       # with only one, the learning curves use the folds of the leaderboard and agree with it
    elsewhere = [f"the learning curves are a {folds_text(art, repeats[:1])}"] if len(repeats) > 1 else []
    elsewhere.append(f"the temperature scaling in section 9 and the in-resort gap in section 11 score all held-out runs of "
                     f"repeat {repeats[0]} together, and the in-resort side of that gap has folds of its own, which hold out "
                     "whole trails and not whole groups")
    text = (f"Every figure here is a {folds_text(art)}: whole groups held out, so resorts the model did not see. The figures are "
            "slightly optimistic, because the predictors were chosen on all development runs, and the last choice among "
            f"{mc.TOP_SETTINGS} settings and the choice of the candidates use the folds that are scored here. With these choices "
            "made again inside every fold, the RPS would come out slightly higher. Only the test results say how good the models "
            "are. The same model has slightly different figures elsewhere on this page: "
            f"{', and '.join(elsewhere)}.")
    table = make_table(
        "Leaderboard", f"One line per family with its chosen setting, best first; each number is a {folds_text(art)}. Fit time "
        "is wall time while several fits share the machine: a rough comparison between families, not a benchmark.",
        [("Family", "who", "text"), ("RPS", "rps", "score"),
         ("RPS: spread between folds, not used for choosing", "rps_sd", "score"), ("Log loss", "log_loss", "number"),
         ("Accuracy ratio", "ar", "number"), ("Accuracy ratio when fitted on", "train_ar", "number"),
         ("Accuracy", "accuracy", "share"), ("RMSE", "rmse_score", "number"), ("Fit time", "fit_seconds", "seconds"),
         ("Fits that did not converge", "not_converged", "count"), ("Note", "note", "text")],
        [row | {"who": family_cell(art, row["family"]), "note": row["note"] or None} for row in rows])
    return part(heading, leaderboard_chart(art, [row for row in rows if row["valid"]]), table, text=text)


def pairs_part(art: dict) -> dict:
    """Show the comparison of the families the choices rest on.

    Args:
        art: The artifacts (load_artifacts). Needs development (leaderboard and pair_diff); uses candidates for the
            colours, and quick to name the folds.

    Returns:
        A part (part) with one table, a line per pair of families or baselines with a valid score: the RPS of
        the worse one less that of the better, and its standard error. Only a gap when there is no pair.
    """
    ranked = [row["family"] for row in art["development"]["leaderboard"] if row["valid"]]
    gaps = {(p["a"], p["b"]): p for p in art["development"]["pair_diff"]}
    records = [{"worse": family_cell(art, worse), "better": family_cell(art, better), "diff": gaps[worse, better]["diff"],
                "se": gaps[worse, better]["se"], "close": gaps[worse, better]["diff"] <= gaps[worse, better]["se"],
                "ratio": gaps[worse, better]["diff"] / gaps[worse, better]["se"] if gaps[worse, better]["se"] else None}
               for better, worse in itertools.combinations(ranked, 2)]
    if not records:
        return part("Differences used for choosing", gap(art, "development", "The paired differences"))
    return part("Differences used for choosing", make_table(
        "Paired differences in RPS", "How much worse the first family is than the second on the same folds; under one standard "
        f"error the two count as equally good, and the simpler one is preferred. Each difference is a {folds_text(art)}.",
        [("Family", "worse", "text"), ("Compared with", "better", "text"), ("Difference in RPS", "diff", "change"),
         ("Standard error", "se", "score"), ("Difference in standard errors", "ratio", "number"),
         ("Within one standard error", "close", "yes_no")], records),
        text="The standard error is that of the difference per fold, corrected for folds that share their training runs (Nadeau "
             "and Bengio). It is much smaller than the spread between folds, because an easy fold is easy for both models.")


def settings_chart(tried: pd.DataFrame, chosen: set[str]) -> go.Figure:
    """Draw every setting that was tried and mark the chosen ones.

    Args:
        tried: The settings (settings_table).
        chosen: The setting_id of the chosen setting of each family.

    Returns:
        A figure with one strip per family, whose marks go from the best setting to the worst, by their RPS
        while tuning.
    """
    families = list(dict.fromkeys(tried["family"]))
    place = tried.groupby("family").cumcount() / tried.groupby("family")["family"].transform("size").sub(1).clip(lower=1)
    x = tried["family"].map(families.index) + 0.7 * (place - 0.5)       # from best to worst within the family's own strip
    fig = go.Figure()
    kinds = {"Tried": (tried["final"].isna(), MUTED, "circle", 8),
             "Went on to the final folds": (tried["final"].notna() & ~tried["setting_id"].isin(chosen), INK_2, "circle", 9),
             "Chosen": (tried["setting_id"].isin(chosen), ACCENT, "diamond", 13)}
    for name, (rows, color, symbol, size) in kinds.items():
        own = tried[rows]
        fig.add_trace(go.Scatter(
            x=tidy(x[rows]), y=tidy(own["tune"], 5), mode="markers", name=name,
            marker={"color": color, "symbol": symbol, "size": size, "line": {"color": SURFACE, "width": 1}},
            text=[f"{family}: {params_text(json.loads(params))}" for family, params in zip(own["family"], own["params"])],
            hovertemplate="%{text}<br>RPS %{y:.4f}<extra></extra>"))
    return describe(fig, "Settings tried for each family", "Each mark is one setting, from best to worst within its family; a "
                    "flat row means that the settings hardly matter.", 380,
                    xaxis={"tickvals": list(range(len(families))), "ticktext": [family_name(f) for f in families],
                           "showgrid": False},
                    yaxis={"title": {"text": "RPS while tuning (repeat 1)"}})


def search_part(art: dict) -> dict:
    """Show the search for the settings of each family.

    Args:
        art: The artifacts (load_artifacts). Needs development (leaderboard, for the chosen settings); uses
            cv_results, and candidates for the colours.

    Returns:
        A part (part) with a chart and a table of all settings that were tried. Only a gap without cv_results.
    """
    heading = "Search for settings"
    if art["cv_results"] is None:
        return part(heading, gap(art, "cv_results", "The settings tried"))
    tried, chosen = settings_table(art["cv_results"]), {row["setting_id"] for row in art["development"]["leaderboard"]}
    records = [row | {"family": family_cell(art, row["family"]), "params": params_text(json.loads(row["params"])),
                      "mark": "chosen" if row["setting_id"] in chosen else ""} for row in tried.to_dict("records")]
    return part(heading, settings_chart(tried, chosen), make_table(
        "Settings tried", "Every setting with its mean RPS while tuning (folds of repeat 1) and, for the "
        f"{mc.TOP_SETTINGS} best of a family, on the final folds that decided; the chosen one is marked.",
        [("Family", "family", "text"), ("Id", "setting_id", "text"), ("Settings", "params", "text"),
         ("RPS while tuning", "tune", "score"), ("RPS on the final folds", "final", "score"),
         ("Accuracy ratio when fitted on", "train_ar", "number")], records))


def learning_part(art: dict) -> dict:
    """Show whether more runs would help.

    Args:
        art: The artifacts (load_artifacts). Needs development (learning_curves); uses candidates for the names,
            and quick to name the folds.

    Returns:
        A part (part) with a chart (RPS and accuracy ratio by number of runs fitted on) and a table of the
        candidates fitted on a growing share of the groups. Only a gap when a run has no learning curves.
    """
    heading, rows = "Learning curves", art["development"]["learning_curves"]
    if not rows:
        return part(heading, gap(art, "development", "The learning curves"))
    folds = folds_text(art, scored_repeats(art)[:1])
    fig = panels(["RPS on resorts held out", "Accuracy ratio: held out (solid), fitted on (dotted)"], horizontal_spacing=0.09)
    for slot, own in itertools.groupby(rows, key=lambda row: row["slot"]):
        own, model = list(own), f"candidate_{slot}"
        for column, metric, dash in ((1, "rps", "solid"), (2, "ar", "solid"), (2, "train_ar", "dot")):
            fig.add_trace(go.Scatter(
                x=[row["n_train"] for row in own], y=tidy((row[metric] for row in own), 5), mode="lines+markers",
                name=model_name(art, model), legendgroup=model, showlegend=metric == "rps",
                line={"color": MODEL_COLORS[model], "width": 2, "dash": dash}, marker={"size": 8},
                hovertemplate="%{x:,} runs: %{y:.4f}<extra>" + model_name(art, model) + "</extra>"), row=1, col=column)
    fig.update_xaxes(title_text="Runs fitted on")
    figure = describe(fig, f"Learning curves of the candidates, {folds}", "If the curves still improve at the right edge, more "
                      "rated runs would help; a wide gap between solid and dotted lines means that the model overfits.", 360,
                      margin={"t": 72})
    return part(heading, figure, make_table(
        "Learning curves in numbers", f"Each line is a candidate fitted on a share of the groups; each number is a {folds}.",
        [("Candidate", "who", "text"), ("Share of the groups", "share", "share"), ("Groups", "n_groups", "count"),
         ("Runs fitted on", "n_train", "count"), ("RPS", "rps", "score"), ("Log loss", "log_loss", "number"),
         ("Accuracy ratio", "ar", "number"), ("Accuracy ratio when fitted on", "train_ar", "number"),
         ("Accuracy", "accuracy", "share"), ("RMSE", "rmse_score", "number")],
        [row | {"who": model_cell(art, f"candidate_{row['slot']}")} for row in rows], note=EARLY_STOP_NOTE))


def choice_part(art: dict) -> dict:
    """Show the rule that chose the candidates, how each met it, and the checks made before the test.

    Args:
        art: The artifacts (load_artifacts). Needs development (leaderboard, converged and gates); uses
            candidates.

    Returns:
        A part (part) with the rule as a numbered list and three tables: the candidates, the gates, and the
        figures on overfitting that are no gate. Only a gap without candidates.
    """
    heading, development = "The choice of the candidates", art["development"]
    if art["candidates"] is None:
        return part(heading, gap(art, "candidates", "The candidates"))
    board, gates = leaderboard_rows(art), development["gates"]
    rule = [
        f"Setting of a family: all settings are scored on the folds of repeat 1. The {mc.TOP_SETTINGS} with the lowest RPS go on "
        "to the final folds, and the simplest of them that is within one standard error of the best is taken.",
        "Candidate 1, the transparent benchmark: the ordered logit F1. It is the multinomial logit F2 instead if F1 fails, or if "
        "the assumption behind F1 does not hold and F2 beats it by more than one standard error.",
        "Candidate 2, the best performer: the family with the lowest RPS among F3 to F6.",
        "Candidate 3, the challenger: the lowest RPS among the families that are left. When others are within one standard error "
        "of it, F5 goes first, then the simplest.",
        "Recommended: the simplest candidate within one standard error of the one with the lowest RPS."]
    candidates = [c | {"who": model_cell(art, f"candidate_{c['slot']}"), "settings": params_text(c["params"]),
                       "rps": board.get(c["family"], {}).get("rps"),
                       "trees": None if c["n_trees"] is None else str(c["n_trees"]).strip("[]"),
                       "converged": development["converged"].get(f"candidate_{c['slot']}"),
                       "mark": "recommended" if c["slot"] == art["candidates"]["recommended"] else ""}
                  for c in art["candidates"]["candidates"]]
    kinds = {"better than the slope rule": "change", "no sign of leakage": "share"}
    checks = [check | {"who": model_cell(art, f"candidate_{check['slot']}"),
                       "result": {"text": "passed" if check["passed"] else "failed", "sort": int(check["passed"]),
                                  "status": "good" if check["passed"] else "critical"},
                       "value": cell(check["value"], kinds.get(check["gate"], "number")),
                       "limit": cell(check["limit"], kinds.get(check["gate"], "number")), "message": check["message"] or None}
              for check in gates["checks"]]
    return part(
        heading,
        make_table("How each candidate met the rule", "One line per candidate: why it was chosen, and the settings it is "
                   f"frozen with. The RPS is a {folds_text(art)}, as on the leaderboard.",
                   [("Candidate", "who", "text"), ("Why", "reason", "text"), ("RPS", "rps", "score"),
                    ("Settings", "settings", "text"), ("Trees", "trees", "text"), ("Temperature", "temperature", "number"),
                    ("Final fit converged", "converged", "yes_no")], candidates),
        make_table("Gates before the test", "A candidate must beat the slope rule B1 by more than "
                   f"{mc.GATE_SE} standard errors (RPS difference below the limit), and must not be suspiciously accurate; a "
                   f"failed gate stops nothing, but it must be explained. Each value is a {folds_text(art)}.",
                   [("Candidate", "who", "text"), ("Gate", "gate", "text"), ("Result", "result", "text"),
                    ("Value", "value", "number"), ("Limit", "limit", "number"), ("What failed", "message", "text")], checks,
                   note=EARLY_STOP_NOTE),
        make_table("Overfitting and spread", "For information, no gate: a large first number means that the model does much "
                   f"better on the runs it was fitted on than on held-out ones. That number is a {folds_text(art)}; the "
                   "spreads are between the same folds.",
                   [("Candidate", "who", "text"), ("Accuracy ratio, fitted on less held out", "train_ar_gap", "number"),
                    ("Its spread between folds", "ar_sd", "number"), ("Spread of the slope rule B1", "b1_ar_sd", "number")],
                   [row | {"who": model_cell(art, f"candidate_{row['slot']}")} for row in gates["info"]], note=EARLY_STOP_NOTE),
        text="The rules were set before the test. The measure is the RPS (ranked probability score), which looks at all "
             "four probabilities and counts a miss by two classes more than a miss by one.", points=rule)


def match_development_part(art: dict) -> dict:
    """Show how often the models give the official rating of development runs.

    Args:
        art: The artifacts (load_artifacts). Uses oof, quick, and candidates for the names of the models.

    Returns:
        A part (part) with a chart and a table. Only a gap without oof.
    """
    heading = "The official rating in development"
    if art["oof"] is None:
        return part(heading, gap(art, "oof", "How often the models give the official rating of development runs"))
    return part(
        heading, match_chart(art, "dev"),
        match_table(art, "Development runs: same, harder and easier", "One line per model. Same, harder and easier add up to "
                    "100%.", ("dev",)),
        text="Development runs, predicted by models that did not see their resort (out-of-fold). Slightly optimistic; only the "
             f"test results are quoted as performance. The shares count all held-out runs of repeat {scored_repeats(art)[0]} "
             f"together, so they can differ slightly from the leaderboard, whose figures are a {folds_text(art)}. {RATING_NOTE} "
             "Development runs have no intervals: the bootstrap is about the test runs only.")


def section_development(art: dict) -> dict:
    """Section 6: how the models were tuned, compared and chosen, all on development runs.

    Args:
        art: The artifacts (load_artifacts). Uses development, candidates, cv_results and oof.

    Returns:
        A section (make_section) with the parts of families_part, leaderboard_part, pairs_part, search_part,
        learning_part, choice_part and match_development_part. Without development only the first, a gap and the last.
    """
    intro = ("How the settings and the three candidates were chosen. Everything here uses development runs only; no test run was "
             "looked at.")
    if art["development"] is None:
        return make_section(6, intro, [families_part(art), part("", gap(art, "development", "The comparison of the families")),
                                       match_development_part(art)])
    return make_section(6, intro, [families_part(art), leaderboard_part(art), pairs_part(art), search_part(art),
                                   learning_part(art), choice_part(art), match_development_part(art)])


# ---------------------------------------------------------------- section 7: candidate specifications

def specification_table(art: dict, candidate: dict) -> dict:
    """Describe one candidate: what it is, and the settings it is frozen with.

    Args:
        art: The artifacts, with candidates. Uses feature_spec (its predictors) and development (whether the final fit
            converged).
        candidate: Its entry in candidates.json.

    Returns:
        A table (make_table) with one fact per line.
    """
    name, family = model_name(art, f"candidate_{candidate['slot']}"), candidate["family"]
    used, spec = mc.FAMILY_LISTS[family], art["feature_spec"]
    converged = (art["development"] or {"converged": {}})["converged"].get(f"candidate_{candidate['slot']}")
    trees = candidate["n_trees"]
    facts = {"Family": family_name(family), "How it works": FAMILY_TEXTS[family], "Why it is a candidate": candidate["reason"],
             "Predictors": LIST_NAMES[used] + ("" if spec is None else f", {len(spec[used]['columns'])} of them"),
             "Settings": params_text(candidate["params"]),
             "Trees": None if trees is None else f"{trees}" if not isinstance(trees, list) else
             f"{', '.join(map(str, trees))} (one model per threshold)",
             "Temperature": "none, the probabilities are used as they are" if candidate["temperature"] is None else
             f"{candidate['temperature']:.3f}, which makes the probabilities "
             f"{'less' if candidate['temperature'] > 1 else 'more'} extreme (section 9)",
             "Final fit converged": None if converged is None else FORMATS["yes_no"](converged)}
    return make_table(f"Specification, {name}", "What the model is, and the settings it is frozen with.",
                      [("What", "what", "text"), ("Value", "value", "text")],
                      [{"what": what, "value": value} for what, value in facts.items()])


def predictors_table(art: dict, candidate: dict) -> dict:
    """List the predictors of one candidate.

    Args:
        art: The artifacts, with feature_spec.
        candidate: Its entry in candidates.json.

    Returns:
        A table (make_table) with one line per predictor: its block, how it enters the model, and which way it should work.
    """
    name, family = model_name(art, f"candidate_{candidate['slot']}"), candidate["family"]
    entry = art["feature_spec"][mc.FAMILY_LISTS[family]]
    blocks = {column: block for block, columns in mc.BLOCKS.items() for column in columns}
    raw = family in ("F3", "F4", "F5")

    def form(column: str) -> str:
        """How a predictor enters the model.

        Args:
            column: The predictor.

        Returns:
            A few words for the table.
        """
        if column in entry["categorical"]:
            return "one column, its values numbered in alphabetical order" if raw else "one column per value"
        if raw:
            return "as it is" + (", held to the rule of F5" if family == "F5" and column in entry["monotone"] else "")
        if column in entry["indicator"]:
            return "above 0 or not"
        if family == "F6":
            return "prepared as in section 5"
        return "a curve" if column in entry["spline"] else "a straight line"

    return make_table(
        f"Predictors, {name}", "The predictors the model looks at, and how they enter it. Section 5 has the exact preparation.",
        [("Predictor", "variable", "text"), ("Block", "block", "text"), ("Enters as", "form", "text"),
         ("Expected direction", "expected", "text")],
        [{"variable": column, "block": block_text(blocks[column]), "form": form(column),
          "expected": DIRECTIONS[mc.EXPECTED_SIGN[column]]} for column in entry["columns"]])


def coefficient_table(art: dict) -> dict:
    """List the coefficients of the benchmark, candidate 1.

    Args:
        art: The artifacts, with metrics (interpretation). Its family there is F1 or F2.

    Returns:
        A table (make_table) with one line per column of the design matrix: for F1 with standard errors and odds ratios,
        for F2 with the average effect on the expected class first, because it has neither.
    """
    found = art["metrics"]["interpretation"]["coefficients"]
    scale = ("Numeric predictors are standardized, so one unit is one standard deviation; the columns of one curve (_sp_) or one "
             "text belong together.")
    if found["family"] == "F1":
        cuts = ", ".join(f"{cut:.2f} ({name.lower()})" for cut, name in zip(found["thresholds"], THRESHOLDS))
        return make_table(
            "Coefficients of the ordered logit", "The odds ratio says by which factor the odds of a harder class change when the "
            f"predictor grows by one unit: above 1 harder, under 1 easier. {scale}",
            [("Column", "column", "text"), ("Predictor", "variable", "text"), ("Coefficient", "coef", "number"),
             ("Standard error", "se_cluster", "number"), ("z", "z", "number"), ("p value", "p", "p"),
             ("Odds ratio", "odds_ratio", "number")], found["rows"],
            note="The standard errors allow for runs of one group being alike. The cuts between the classes, on the scale of "
                 f"the score: {cuts}.")
    return make_table(
        "Coefficients of the multinomial logit", "Read the average effect: by how much the expected class (0 easy to 3 expert) "
        f"of a test run rises when the predictor grows by one unit. The coefficients per class mean little one by one. {scale}",
        [("Column", "column", "text"), ("Predictor", "variable", "text"),
         ("Average effect on the expected class", "mean_effect", "number"),
         *((f"Coefficient, {name}", f"coef_{k}", "number") for k, name in enumerate(mc.CLASS_NAMES))], found["rows"],
        note="Only the differences between the coefficients of two classes count. There are no standard errors, because the "
             "model was fitted with a penalty.")


def slope_cell(row: dict, k: int) -> dict:
    """The coefficient at threshold k with its standard error below it."""
    error = cell(row[f"se_{k}"], "number")["text"]
    return cell(row[f"slope_{k}"], "number") | {"detail": "" if error == DASH else f"± {error}"}


def odds_table(art: dict) -> dict:
    """Show whether each column of F1 works the same way at every threshold.

    Args:
        art: The artifacts, with development (proportional_odds).

    Returns:
        A table (make_table) with one line per column of the design matrix. A column whose slope could not be estimated at
        some threshold says so, and is never said to pass.
    """
    def verdict(failed: bool | None, estimable: bool) -> dict:
        """The result of one check, as a cell."""
        if failed is None or not estimable:
            return {"text": "not estimable", "sort": 1, "status": "warning"}
        return {"text": "fails" if failed else "passes", "sort": 2 if failed else 0, "status": "critical" if failed else "good"}

    records = []
    for row in art["development"]["proportional_odds"]:
        estimable = row.get("estimable", all(row[f"se_{k}"] is not None for k in range(len(THRESHOLDS))))
        whole = row.get("predictor_violates", row["violates"])
        records.append(row | {f"slope_{k}": slope_cell(row, k) for k in range(len(THRESHOLDS))} | {
            "own": verdict(row["violates"], estimable), "whole": verdict(whole, whole is not None)})
    return make_table(
        "Proportional odds, column by column", "The ordered logit takes a predictor to work equally at all three thresholds. "
        "Each line has the coefficient at every threshold, with its standard error below. The columns of one curve or one text "
        "belong together and can't be judged one by one: read the last column.",
        [("Column", "column", "text"), ("Predictor", "variable", "text"),
         *((name, f"slope_{k}", "number") for k, name in enumerate(THRESHOLDS)),
         ("Largest gap in standard errors", "max_gap_se", "number"),
         ("This column", "own", "text"), ("The whole predictor", "whole", "text")], records,
        note=f"A gap of more than {mc.PO_LIMIT_SE} standard errors fails. \"Not estimable\" means that the coefficient has no "
             "best value at some threshold, for example because all runs above a value are on one side of it; that is not a "
             "pass.")


def bars_chart(names: list[str], values: list, spread: list | None, color: str, axis: str) -> go.Figure:
    """Draw one horizontal bar per name, the first on top.

    Args:
        names: What each bar is.
        values: Its length.
        spread: The standard deviation of each value, drawn as a line; None without.
        color: The colour of the bars.
        axis: What the length means.

    Returns:
        A figure without title, for describe.
    """
    fig = go.Figure(go.Bar(
        x=tidy(values, 5), y=names, orientation="h", width=0.6, marker={"color": color, "cornerradius": 4},
        error_x=None if spread is None else {"type": "data", "array": tidy(spread, 5), "color": INK_2,
                                                 "thickness": 1.5, "width": 0},
        hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    return fig.update_layout(xaxis={"title": {"text": axis}}, yaxis={"autorange": "reversed", "showgrid": False})


def importance_items(art: dict, model: str) -> list:
    """Show what a candidate goes by: which predictors matter to it, and what they do.

    Args:
        art: The artifacts, with metrics (interpretation).
        model: "candidate_1", ..

    Returns:
        Figures and tables of the importance and the partial dependence, and of the contributions for an XGBoost model.
    """
    found, name = art["metrics"]["interpretation"], model_name(art, model)
    ranked, curves, color = found["importance"][model], found["partial_dependence"][model], MODEL_COLORS[model]
    basis = "Measured on the out-of-resort test runs."
    items = [
        describe(bars_chart([row["variable"] for row in ranked], [row["importance"] for row in ranked],
                            [row["sd"] for row in ranked], color, "Rise of the RPS when the predictor is shuffled"),
                 f"Importance of the predictors, {name}", "The longer the bar, the more the model relies on the predictor. "
                 "Predictors that say nearly the same stand in for each other, so each of them looks less important than it is. "
                 f"{basis}",
                 110 + 26 * len(ranked), margin={"t": 8}),
        make_table(f"Importance of the predictors in numbers, {name}", "How much the RPS rises when the values of one predictor "
                   f"are shuffled among the runs, as a mean over {mc.PERMUTATION_REPEATS} shuffles. {basis}",
                   [("Predictor", "variable", "text"), ("Rise of the RPS", "importance", "change"),
                    ("Spread between shuffles", "sd", "score")], ranked)]
    if curves:
        columns = min(3, len(curves))
        rows = -(-len(curves) // columns)
        titles = [curve["variable"] for curve in curves] + [""] * (rows * columns - len(curves))
        fig = panels(titles, rows=rows, shared_yaxes=True, horizontal_spacing=0.04, vertical_spacing=0.12 if rows > 1 else 0)
        for i, curve in enumerate(curves):
            texts = isinstance(curve["x"][0], str)
            fig.add_trace(go.Scatter(
                x=curve["x"] if texts else tidy(curve["x"]), y=tidy(curve["score"]), mode="markers" if texts else "lines+markers",
                showlegend=False, line={"color": color, "width": 2}, marker={"color": color, "size": 8},
                hovertemplate=curve["variable"] + " %{x}: mean expected score %{y:.2f}<extra></extra>"),
                row=i // columns + 1, col=i % columns + 1)
        fig.update_yaxes(title_text="Mean expected score", col=1)
        items += [
            describe(fig, f"Effect of the main predictors, {name}", "The mean expected score (0 easy to 3 expert) if all runs "
                     "had this value and stayed the same otherwise. A flat curve means that the model hardly uses the "
                     f"predictor. {basis}",
                     100 + 230 * rows, margin={"t": 32}),
            make_table(f"Effect of the main predictors in numbers, {name}", "The points of the curves above.",
                       [("Predictor", "variable", "text"), ("Value", "x", "text"), ("Mean expected score", "score", "number")],
                       [{"variable": curve["variable"], "score": score,
                         "x": {"text": x if isinstance(x, str) else f"{x:.4g}", "sort": x}}
                        for curve in curves for x, score in zip(curve["x"], curve["score"])])]
    parts = found["contributions"].get(model)
    if parts:
        outputs = [key for key in parts[0] if key not in ("variable", "mean")]
        words = {key: (THRESHOLDS[int(key[-1])] if key.startswith("harder") else mc.CLASS_NAMES[int(key[-1])].capitalize())
                 for key in outputs}
        items += [
            describe(bars_chart([row["variable"] for row in parts], [row["mean"] for row in parts], None, color,
                                "Mean size of the contribution (SHAP value)"),
                     f"Contributions to the prediction, {name}", "The longer the bar, the further the predictor moves the "
                     f"predictions, up or down, on average. {basis}", 110 + 26 * len(parts), margin={"t": 8}),
            make_table(f"Contributions in numbers, {name}", "The same for each output of the model, "
                       "before it becomes a probability.",
                       [("Predictor", "variable", "text"), ("Mean", "mean", "number"),
                        *((words[key], key, "number") for key in outputs)], parts)]
    return items


def section_candidates(art: dict) -> dict:
    """Section 7: what each candidate is, which predictors it uses, and what it makes of them.

    Args:
        art: The artifacts (load_artifacts). Uses candidates, feature_spec (predictors), development (proportional odds) and
            metrics (coefficients, importance, partial dependence and contributions).

    Returns:
        A section (make_section) with one choice, an option per candidate. Only candidate 1, the benchmark, has the
        coefficients and the check of its odds. Gaps for what is missing; only a gap without candidates.
    """
    intro = ("The three frozen models in detail. A linear model can be read off its coefficients; for the others the page shows "
             "how much they rely on each predictor and what they make of it.")
    if art["candidates"] is None:
        return make_section(7, intro, [part("", gap(art, "candidates", "The candidates"))])
    gaps = [gap(art, name, what) for name, what in (
        ("feature_spec", "The predictors of each candidate"), ("development", "The check of the proportional odds"),
        ("metrics", "Coefficients, importance and effects of the predictors")) if art[name] is None]
    options = {}
    for candidate in art["candidates"]["candidates"]:
        model, items = f"candidate_{candidate['slot']}", [specification_table(art, candidate)]
        if art["feature_spec"] is not None:
            items.append(predictors_table(art, candidate))
        if candidate["slot"] == 1:
            if art["metrics"] is not None:
                items.append(coefficient_table(art))
            if art["development"] is not None:
                items.append(odds_table(art))
        if art["metrics"] is not None:
            items += importance_items(art, model)
        options[model_name(art, model)] = items
    return make_section(7, intro, [part("", *gaps, choice("Candidate", options), text=(
        "The ordered logit is checked for proportional odds in either case: when it fails the check or could not be checked, and "
        "the multinomial logit beats it by more than one standard error, that one becomes the benchmark instead."))])


# ---------------------------------------------------------------- section 8: test results

def metric_chart(art: dict, test_set: str) -> go.Figure:
    """Draw four headline metrics (CHART_METRICS) of every model with their intervals.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (overall and intervals).
        test_set: "out" or "in".

    Returns:
        A figure with one small chart per metric. A model without a value has no dot, and a value without an
        interval has no line.
    """
    fig = panels([f"{METRICS[metric][0]}<br>({METRICS[metric][2]} is better)" for metric in CHART_METRICS], shared_yaxes=True,
                 horizontal_spacing=0.03)
    for column, metric in enumerate(CHART_METRICS, start=1):
        name, kind, _ = METRICS[metric]
        for model in tm.MODEL_NAMES:
            value, ends = art["metrics"]["overall"][test_set][model][metric], art["metrics"]["intervals"][test_set][model][metric]
            if value is None:
                continue
            known, shown = None not in ends.values(), interval_cell(value, ends, kind)
            fig.add_trace(go.Scatter(
                x=tidy([value]), y=[model_name(art, model)], mode="markers", showlegend=False,
                marker={"color": MODEL_COLORS[model], "size": 10},
                error_x={"type": "data", "array": tidy([ends["high"] - value]), "arrayminus": tidy([value - ends["low"]]),
                         "color": MODEL_COLORS[model], "thickness": 2, "width": 0} if known else None,
                hovertemplate=f"{model_name(art, model)}<br>{name} {shown['text']}<br>95% interval {shown['detail'] or DASH}"
                              "<extra></extra>"), row=1, col=column)
        fig.update_xaxes(tickformat=".0%" if kind == "share" else None, nticks=5, row=1, col=column)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return describe(fig, "Headline metrics with 95% intervals", "A dot is the result, its line the 95% interval. Two models can "
                    "differ clearly although their lines overlap, because both are tested on the same runs.", 300, test_set)


def metric_table(art: dict, test_set: str) -> dict:
    """List every metric of every model, the headline ones with their intervals.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (overall, intervals and notes).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per entry of METRICS and one column per model.
    """
    overall, intervals = (art["metrics"][key][test_set] for key in ("overall", "intervals"))
    records = [{"label": label, "better": better or DASH} | {
        model: interval_cell(overall[model][metric], intervals[model].get(metric), kind) for model in tm.MODEL_NAMES}
        for metric, (label, kind, better) in METRICS.items()]
    return make_table(
        "All metrics", "One line per metric, the headline ones first with their 95% interval below the value; \"Better\" says "
        "whether high or low values are good.",
        [("Metric", "label", "text"), *((model_name(art, model), model, "number") for model in tm.MODEL_NAMES),
         ("Better", "better", "text")], records, test_set, note=f"RPS skill: {art['metrics']['notes']['rps_skill']}")


def side_by_side(art: dict) -> dict:
    """Compare the headline metrics of the two test sets.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (in_vs_out).

    Returns:
        A table (make_table) with one line per model and headline metric. It has no test_set, so it stays when
        the switch is used.
    """
    records = [{"who": model_cell(art, model), "metric": METRICS[metric][0], "out": cell(row["out"], METRICS[metric][1]),
                "in": cell(row["in"], METRICS[metric][1]),
                "diff": interval_cell(row["diff"], row, "points" if METRICS[metric][1] == "share" else "change")}
               for model in tm.MODEL_NAMES for metric, row in art["metrics"]["in_vs_out"][model].items()]
    return make_table(
        "The two test sets side by side", "The difference is in-resort less out-of-resort, with its 95% interval below; when the "
        "interval holds 0, the sets are not clearly different.",
        [("Model", "who", "text"), ("Metric", "metric", "text"), (TEST_SETS["out"], "out", "number"),
         (TEST_SETS["in"], "in", "number"), ("Difference", "diff", "number")], records)


def score_table(art: dict, test_set: str) -> dict:
    """List MSE, RMSE and MAE, of the expected score and of the predicted class.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (overall).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per model.
    """
    names = ("mse_score", "rmse_score", "mae_score", "r2_score", "mse_class", "rmse_class", "mae_class")
    return make_table(
        "MSE, RMSE and MAE", "Errors in classes, lower is better: the first four columns are about the expected score (0 easy to "
        "3 expert, with fractions), the last three about the most probable class. All of them take the classes to be equal "
        "steps apart.",
        [("Model", "who", "text"), *((METRICS[name][0], name, METRICS[name][1]) for name in names)],
        [art["metrics"]["overall"][test_set][model] | {"who": model_cell(art, model)} for model in tm.MODEL_NAMES], test_set)


def confusion_chart(art: dict, test_set: str) -> go.Figure:
    """Draw what each model calls the runs of each class.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (confusion: runs by true and predicted class).
        test_set: "out" or "in".

    Returns:
        A figure with one matrix per model. Its cells are shares of the runs with that rating, so each row
        adds up to 100%; the row of a class without runs is empty.
    """
    names = [name.capitalize() for name in mc.CLASS_NAMES]
    fig = panels([model_name(art, model) for model in tm.MODEL_NAMES], rows=2, shared_xaxes=True, shared_yaxes=True,
                 horizontal_spacing=0.03, vertical_spacing=0.12)
    for i, model in enumerate(tm.MODEL_NAMES):
        counts = np.array(art["metrics"]["confusion"][test_set][model])
        totals = counts.sum(axis=1, keepdims=True)
        shares = np.divide(counts, totals, out=np.full(counts.shape, np.nan), where=totals > 0)
        fig.add_trace(go.Heatmap(
            z=[tidy(row) for row in shares], x=list(mc.CLASS_NAMES), y=list(mc.CLASS_NAMES), zmin=0, zmax=1, showscale=False,
            colorscale=color_steps(SHADES), xgap=2, ygap=2,
            customdata=counts.tolist(),
            hovertemplate="Rated %{y}, called %{x}<br>%{z:.1%} of the rated runs (%{customdata:,})<extra></extra>"),
            row=i // 3 + 1, col=i % 3 + 1)
        fig.add_trace(go.Scatter(
            x=list(mc.CLASS_NAMES) * len(names), y=np.repeat(mc.CLASS_NAMES, len(names)).tolist(), mode="text", hoverinfo="skip",
            showlegend=False, text=["" if np.isnan(share) else f"{share:.0%}" for share in shares.flat],
            textfont={"color": [SURFACE if share >= 0.5 else INK for share in shares.flat]}), row=i // 3 + 1, col=i % 3 + 1)
    fig.update_xaxes(showgrid=False, ticks="", tickvals=list(mc.CLASS_NAMES), ticktext=names)
    fig.update_yaxes(showgrid=False, ticks="", autorange="reversed", tickvals=list(mc.CLASS_NAMES), ticktext=names)
    fig.update_xaxes(title_text="Predicted class", row=2)
    fig.update_yaxes(title_text="Rating", col=1)
    return describe(fig, "Confusion matrices", "Each row holds the runs of one rating and adds up to 100%. With a good "
                    "model the cells on the diagonal stand out, and the misses lie beside it.", 560, test_set)


def confusion_table(art: dict, test_set: str) -> dict:
    """List the numbers of runs behind the confusion matrices.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (confusion).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per model and rating, and one column per predicted class.
    """
    records = [{"who": model_cell(art, model), "rated": {"text": name.capitalize(), "sort": k}} | dict(enumerate(counts))
               for model in tm.MODEL_NAMES
               for k, (name, counts) in enumerate(zip(mc.CLASS_NAMES, art["metrics"]["confusion"][test_set][model]))]
    return make_table("Confusion matrices in runs", "How many runs of each rating a model puts in each class.",
                      [("Model", "who", "text"), ("Rating", "rated", "text"),
                       *((f"Called {name}", k, "count") for k, name in enumerate(mc.CLASS_NAMES))], records, test_set)


def class_chart(art: dict, test_set: str) -> go.Figure:
    """Draw precision, recall and F1 of the candidates for each class.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (per_class).
        test_set: "out" or "in".

    Returns:
        A figure with one small chart per measure. A value that does not exist has no bar.
    """
    fig = panels(["Precision", "Recall", "F1"], shared_yaxes=True, horizontal_spacing=0.03)
    for column, metric in enumerate(("precision", "recall", "f1"), start=1):
        for model in ev.CANDIDATES:
            rows = art["metrics"]["per_class"][test_set][model]
            fig.add_trace(go.Bar(
                x=[mc.CLASS_NAMES[row["class"]].capitalize() for row in rows], y=tidy(row[metric] for row in rows),
                name=model_name(art, model), legendgroup=model, showlegend=column == 1,
                marker={"color": MODEL_COLORS[model], "cornerradius": 4, "line": {"color": SURFACE, "width": 1}},
                hovertemplate="%{x}: %{y:.1%}<extra>" + model_name(art, model) + "</extra>"), row=1, col=column)
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    return describe(fig, "Precision, recall and F1 by class", "Precision: how many runs called a class are rated so. Recall: how "
                    "many runs of a rating are found. F1 is high only when both are.", 340, test_set, margin={"t": 72})


def class_table(art: dict, test_set: str) -> dict:
    """List precision, recall and F1 of every model for each class.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (per_class).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per model and class.
    """
    records = [row | {"who": model_cell(art, model),
                      "name": {"text": mc.CLASS_NAMES[row["class"]].capitalize(), "sort": row["class"]}}
               for model in tm.MODEL_NAMES for row in art["metrics"]["per_class"][test_set][model]]
    return make_table("Precision, recall and F1 in numbers", "A dash means that a figure does not exist, for example the "
                      "precision of a class the model never calls.",
                      [("Model", "who", "text"), ("Class", "name", "text"), ("Precision", "precision", "share"),
                       ("Recall", "recall", "share"), ("F1", "f1", "number"), ("Runs", "support", "count")], records, test_set)


def curve_chart(art: dict, test_set: str) -> go.Figure:
    """Draw the ROC and CAP curves of every model at every threshold.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (curves: the points of both, by model).
        test_set: "out" or "in".

    Returns:
        A figure with the ROC curves in the first row and the CAP curves in the second, one column per threshold
        (THRESHOLDS).
    """
    fig = panels([f"{kind}, {name.lower()}" for kind in ("ROC", "CAP") for name in THRESHOLDS], rows=2, shared_yaxes=True,
                 horizontal_spacing=0.06, vertical_spacing=0.16)
    for row, kind in enumerate(("roc", "cap"), start=1):
        for k in range(len(THRESHOLDS)):
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"color": AXIS, "width": 1}, showlegend=False,
                                     hoverinfo="skip"), row=row, col=k + 1)
    for model in reversed(tm.MODEL_NAMES):                          # the candidates last, so that they lie on top
        for curve in art["metrics"]["curves"][test_set][model]:
            for row, kind in enumerate(("roc", "cap"), start=1):
                fig.add_trace(go.Scatter(
                    x=tidy(curve[kind]["x"]), y=tidy(curve[kind]["y"]), mode="lines", name=model_name(art, model),
                    legendgroup=model, showlegend=row == 1 and curve["threshold"] == 0, legendrank=tm.MODEL_NAMES.index(model),
                    line={"color": MODEL_COLORS[model], "width": 2, "dash": MODEL_DASHES.get(model, "solid")},
                    hovertemplate="%{x:.1%}, %{y:.1%}<extra>" + model_name(art, model) + "</extra>"),
                    row=row, col=curve["threshold"] + 1)
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(tickformat=".0%", range=[0, 1.01])
    fig.update_xaxes(title_text="Easier runs wrongly included", row=1)
    fig.update_xaxes(title_text="Share of all runs, hardest score first", row=2)
    fig.update_yaxes(title_text="Harder runs found", col=1)
    return describe(fig, "ROC and CAP curves", "Each chart asks one yes/no question of all runs; the further a curve bends to "
                    "the top left, away from the diagonal of pure chance, the better the model ranks the runs.", 680, test_set,
                    margin={"t": 72})


def curve_table(art: dict, test_set: str) -> dict:
    """List the accuracy ratio and the KS statistic at every threshold.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (overall).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per model and one column per measure and threshold.
    """
    keys = [f"{name}_{k}" for name in ("ar_threshold", "ks") for k in range(len(THRESHOLDS))]
    return make_table(
        "Accuracy ratio and KS per threshold", "Accuracy ratio: 0 is chance and 1 a perfect ranking. KS: the largest gap between "
        "the share of harder runs and the share of easier runs found at any cut-off.",
        [("Model", "who", "text"), *((METRICS[key][0], key, "number") for key in keys)],
        [art["metrics"]["overall"][test_set][model] | {"who": model_cell(art, model)} for model in tm.MODEL_NAMES], test_set)


def candidate_scores(art: dict, test_set: str) -> dict[tuple[str, int], np.ndarray]:
    """Work out the expected scores of the test runs from their saved probabilities.

    Args:
        art: The artifacts (load_artifacts). Needs test_predictions.
        test_set: "out" or "in".

    Returns:
        A dict from (candidate, true class), for example ("candidate_1", 0), to the scores of those runs. A
        class without runs in this test set has no entry.
    """
    rows = art["test_predictions"].query("test_set == @test_set")
    rows = rows.assign(score=mm.expected_score(rows[ev.PROBA].to_numpy()))
    return {key: own.to_numpy() for key, own in rows[rows["model"].isin(ev.CANDIDATES)].groupby(["model", "y"])["score"]}


def score_chart(art: dict, test_set: str) -> go.Figure:
    """Draw how the expected scores of each class spread.

    Args:
        art: The artifacts (load_artifacts). Needs test_predictions.
        test_set: "out" or "in".

    Returns:
        A figure with one column of small charts per candidate and one row per true class. The bars (SCORE_BINS)
        are shares of the runs of that class.
    """
    middles = (SCORE_BINS[:-1] + SCORE_BINS[1:]) / 2
    shares = {key: np.histogram(values, bins=SCORE_BINS)[0] / len(values)
              for key, values in candidate_scores(art, test_set).items()}
    fig = make_subplots(rows=len(mc.CLASS_NAMES), cols=len(ev.CANDIDATES), shared_xaxes=True, shared_yaxes="all",
                        horizontal_spacing=0.03, vertical_spacing=0.03, column_titles=[model_name(art, m) for m in ev.CANDIDATES])
    fig.update_annotations(font={"size": 12, "color": INK})
    for (model, k), heights in shares.items():
        fig.add_trace(go.Bar(
            x=tidy(middles, 3), y=tidy(heights), name=mc.CLASS_NAMES[k].capitalize(), legendgroup=str(k),
            showlegend=model == ev.CANDIDATES[0], marker={"color": CLASS_COLORS[k]},
            hovertemplate="score about %{x:.2f}: %{y:.1%} of the runs rated " + mc.CLASS_NAMES[k] + "<extra></extra>"),
            row=k + 1, col=ev.CANDIDATES.index(model) + 1)
    for k, name in enumerate(mc.CLASS_NAMES, start=1):
        fig.update_yaxes(title_text=name.capitalize(), row=k, col=1)
    fig.update_xaxes(range=[0, SCORE_BINS[-1]])
    fig.update_xaxes(title_text="Expected score", row=len(mc.CLASS_NAMES))
    fig.update_yaxes(tickformat=".0%", nticks=4, range=[0, 1.05 * max(heights.max() for heights in shares.values())])
    return describe(fig, "Expected score by rating", "Each row holds the runs of one rating, whose bars add up to 100%. Good "
                    "models put easy runs near 0 and expert runs near 3, with little overlap between the rows.", 480, test_set,
                    bargap=0.1, margin={"t": 72})


def quantile_table(art: dict, test_set: str) -> dict:
    """List quantiles of the expected score.

    Args:
        art: The artifacts (load_artifacts). Needs test_predictions.
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per candidate and true class that has runs, and a column per entry of
        SCORE_QUANTILES.
    """
    records = [{"who": model_cell(art, model), "rated": {"text": mc.CLASS_NAMES[k].capitalize(), "sort": k}, "n": len(values),
                "mean": values.mean()} | dict(zip(SCORE_QUANTILES, np.quantile(values, list(SCORE_QUANTILES.values()))))
               for (model, k), values in candidate_scores(art, test_set).items()]
    return make_table("Expected score by rating in numbers", "Half of the runs of a rating score between the 25% and the 75% "
                      "column.",
                      [("Model", "who", "text"), ("Rating", "rated", "text"), ("Runs", "n", "count"), ("Mean", "mean", "number"),
                       *((name, name, "number") for name in SCORE_QUANTILES)], records, test_set)


def decile_chart(art: dict, test_set: str) -> go.Figure:
    """Draw the mix of ratings in each tenth of the runs, ordered by the score of each candidate.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (deciles).
        test_set: "out" or "in".

    Returns:
        A figure with one small chart per candidate and a stacked bar per tenth.
    """
    fig = panels([model_name(art, model) for model in ev.CANDIDATES], shared_yaxes=True, horizontal_spacing=0.03)
    for column, model in enumerate(ev.CANDIDATES, start=1):
        rows = art["metrics"]["deciles"][test_set][model]["rows"]
        for k, name in enumerate(mc.CLASS_NAMES):
            fig.add_trace(go.Bar(
                x=[row["decile"] for row in rows], y=tidy(row[f"share_{k}"] for row in rows), name=name.capitalize(),
                legendgroup=name, showlegend=column == 1,
                marker={"color": CLASS_COLORS[k], "line": {"color": SURFACE, "width": 1}},
                hovertemplate="tenth %{x}: %{y:.0%} rated " + name + "<extra></extra>"), row=1, col=column)
    fig.update_xaxes(title_text="Tenth of the runs, easiest score first", dtick=1, showgrid=False)
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    return describe(fig, "Ratings by tenth of the score", "The runs are ordered by score and cut into ten equal parts; from left "
                    "to right the easy ratings should give way to the harder ones without a step back.", 360, test_set,
                    barmode="stack", bargap=0.1, margin={"t": 72})


def decile_rows(art: dict, test_set: str) -> dict:
    """List the score deciles of every model.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (deciles).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per model and tenth. Its note names the models whose mean rated
        class never falls from one tenth to the next.
    """
    deciles = art["metrics"]["deciles"][test_set]
    rising = [model_name(art, model) for model in tm.MODEL_NAMES if deciles[model]["monotone"]]
    return make_table(
        "Score deciles", "The mean rated class should be close to the mean score in every tenth, and never fall from one tenth "
        "to the next.",
        [("Model", "who", "text"), ("Tenth", "decile", "count"), ("Runs", "n", "count"), ("Mean score", "mean_score", "number"),
         ("Mean rated class", "mean_true_class", "number"),
         *((f"Rated {name}", f"share_{k}", "share") for k, name in enumerate(mc.CLASS_NAMES))],
        [row | {"who": model_cell(art, model)} for model in tm.MODEL_NAMES for row in deciles[model]["rows"]], test_set,
        note=f"The mean rated class never falls for: {', '.join(rising) or 'no model'}.")


def match_test_part(art: dict) -> dict:
    """Show how often the models give the official rating of the test runs.

    Args:
        art: The artifacts (load_artifacts), with metrics. Uses candidates for the names of the models.

    Returns:
        A part (part) with a chart and a table for each test set.
    """
    tables = [match_table(art, "Same, harder and easier", "One line per model, with the 95% interval below the value where there "
                          "is one. Same, harder and easier add up to 100%.", (test_set,)) for test_set in TEST_SETS]
    return part("The official rating: same, harder or easier", *for_both(match_chart, art), *tables, text=(
        f"{RATING_NOTE} \"Same rating\" is the accuracy, and \"Within 1\" the metric \"{METRICS['within_one'][0]}\". The "
        "bootstrap gives intervals for these two only. The other columns have none. The shares by official class are in section "
        "12."))


def section_test_results(art: dict) -> dict:
    """Section 8: how the frozen candidates and the baselines do on the runs that were set aside.

    Args:
        art: The artifacts (load_artifacts). Uses metrics and test_predictions, candidates for the names, and feature_spec
            (resort_note).

    Returns:
        A section (make_section). Its figures and tables exist once per test set, but for the one table that
        compares the two sets. Only a gap without metrics.
    """
    intro = ("The candidates were frozen, then scored on runs that played no part in the development. Out-of-resort runs are at "
             "resorts no model saw; in-resort runs are unseen trails at resorts of which the models know other trails.")
    if art["metrics"] is None:
        return make_section(8, intro, [part("", gap(art, "metrics", "The test results"))])
    bootstrap = art["metrics"]["bootstrap"]
    scores = ([*for_both(score_chart, art), *for_both(quantile_table, art)] if art["test_predictions"] is not None
              else [gap(art, "test_predictions", "The distributions of the expected score")])
    return make_section(8, intro, [
        part("Metrics", *for_both(metric_chart, art), *for_both(metric_table, art), side_by_side(art),
             *for_both(score_table, art),
             text=f"The 95% intervals come from {bootstrap['draws']:,} bootstrap draws of whole groups of runs. "
                  f"{resort_note(art)}"),
        match_test_part(art),
        part("Predicted and rated classes", *for_both(confusion_chart, art), *for_both(confusion_table, art),
             *for_both(class_chart, art), *for_both(class_table, art)),
        part("Ranking the runs", *for_both(curve_chart, art), *for_both(curve_table, art)),
        part("The expected score", *scores, *for_both(decile_chart, art), *for_both(decile_rows, art),
             text="The expected score is the mean class under the predicted probabilities, from 0 (surely easy) to 3 (surely "
                  "expert).")])


# ---------------------------------------------------------------- section 9: calibration

def reliability_chart(art: dict, test_set: str) -> go.Figure:
    """Draw whether the predicted probabilities come true.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (calibration).
        test_set: "out" or "in".

    Returns:
        A figure with one chart per threshold and a line per candidate, over bins of about equally many runs. The baselines
        are only in the table.
    """
    fig = panels(THRESHOLDS, shared_yaxes=True, horizontal_spacing=0.03)
    for k in range(len(THRESHOLDS)):
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"color": INK_2, "width": 1.5, "dash": "dash"},
                                 showlegend=False, hoverinfo="skip"), row=1, col=k + 1)
        for model in ev.CANDIDATES:
            points = art["metrics"]["calibration"][test_set][model]["scaled"]["thresholds"][k]["points"]
            fig.add_trace(go.Scatter(
                x=tidy(point["mean_p"] for point in points), y=tidy(point["observed"] for point in points), mode="lines+markers",
                name=model_name(art, model), legendgroup=model, showlegend=k == 0,
                line={"color": MODEL_COLORS[model], "width": 2}, marker={"size": 8, "line": {"color": SURFACE, "width": 1}},
                customdata=[point["n"] for point in points],
                hovertemplate="predicted %{x:.1%}, true for %{y:.1%} of %{customdata:,} runs<extra>" + model_name(art, model)
                              + "</extra>"), row=1, col=k + 1)
    fig.update_xaxes(tickformat=".0%", range=[-0.02, 1.02], title_text="Predicted probability")
    fig.update_yaxes(tickformat=".0%", range=[-0.02, 1.02])
    fig.update_yaxes(title_text="Runs that are harder", col=1)
    return describe(fig, "Reliability diagrams", "Of the runs that get a probability of 70%, 70% should be harder than the "
                    "class: a model that keeps its word follows the dashed line. Under the line it promises too much, above it "
                    "too little.",
                    400, test_set, margin={"t": 72})


def calibration_table(art: dict, test_set: str) -> dict:
    """List how well the probabilities of every model fit, threshold by threshold.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (calibration).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per model and threshold: calibration error, slope and intercept.
    """
    records = [row | {"who": model_cell(art, model), "question": {"text": THRESHOLDS[row["threshold"]], "sort": row["threshold"]}}
               for model in tm.MODEL_NAMES for row in art["metrics"]["calibration"][test_set][model]["scaled"]["thresholds"]]
    return make_table(
        "Calibration in numbers", f"Calibration error (ECE): mean gap between prediction and truth over {mc.QUANTILE_BINS} bins, "
        "0 is perfect. A slope of 1 and an intercept of 0 are perfect; a slope under 1 means that the probabilities are too "
        "extreme.",
        [("Model", "who", "text"), ("Question", "question", "text"), ("Calibration error", "ece", "number"),
         ("Slope", "slope", "number"), ("Intercept", "intercept", "number")], records, test_set,
        note="The probabilities are those after the temperature, where a candidate has one. B0 gives every run the same "
             "probability, so it has no slope.")


def class_share_chart(art: dict, test_set: str) -> go.Figure:
    """Draw how often each class is predicted, beside how often it is rated.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (calibration, class_shares).
        test_set: "out" or "in".

    Returns:
        A figure with a group of bars per class: the ratings, then the mean predicted probability of each candidate.
    """
    stored, names = art["metrics"]["calibration"][test_set], [name.capitalize() for name in mc.CLASS_NAMES]
    rated = stored[ev.CANDIDATES[0]]["scaled"]["class_shares"]["observed"]
    series = [("Rated", COUNT, rated)] + [(model_name(art, model), MODEL_COLORS[model],
                                           stored[model]["scaled"]["class_shares"]["predicted"]) for model in ev.CANDIDATES]
    fig = go.Figure([go.Bar(x=names, y=tidy(values), name=name, marker={"color": color, "cornerradius": 4,
                                                                       "line": {"color": SURFACE, "width": 1}},
                            hovertemplate="%{x}: %{y:.1%}<extra>" + name + "</extra>") for name, color, values in series])
    return describe(fig, "Predicted and rated class shares", "The bars of a class should be equally high: then the model expects "
                    "as many runs of that class as there are.", 340, test_set, margin={"t": 56}, yaxis={"tickformat": ".0%"})


def class_share_table(art: dict, test_set: str) -> dict:
    """List the predicted and the rated share of each class.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (calibration, class_shares).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with the ratings first and then one line per model.
    """
    stored = art["metrics"]["calibration"][test_set]
    rows = [({"text": "Rated", "sort": -1}, stored["B0"]["scaled"]["class_shares"]["observed"])]
    rows += [(model_cell(art, model), stored[model]["scaled"]["class_shares"]["predicted"]) for model in tm.MODEL_NAMES]
    return make_table(
        "Class shares in numbers", "The mean probability each model gives to a class, beside the share of the runs with that "
                                   "rating.",
        [("Model", "who", "text"), *((name.capitalize(), k, "share") for k, name in enumerate(mc.CLASS_NAMES))],
        [{"who": who} | dict(enumerate(shares)) for who, shares in rows], test_set)


def temperature_table(art: dict, test_set: str) -> dict:
    """Compare the calibration error of the scaled candidates before and after their temperature.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (calibration) and candidates (which have a temperature).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with two lines per candidate that has a temperature.
    """
    records = [{"who": model_cell(art, model), "when": when} | {
        row["threshold"]: row["ece"] for row in art["metrics"]["calibration"][test_set][model][key]["thresholds"]}
        for model in scaled_candidates(art) for key, when in (("raw", "before"), ("scaled", "after"))]
    return make_table("Calibration error before and after the temperature", "Lower is better. The temperature was learned on "
                      "development runs; here it is checked on test runs.",
                      [("Model", "who", "text"), ("Temperature", "when", "text"),
                       *((name, k, "number") for k, name in enumerate(THRESHOLDS))], records, test_set)


def scaled_candidates(art: dict) -> list[str]:
    """The candidates whose probabilities are changed by a temperature, as "candidate_1", ..; none without candidates."""
    frozen = (art["candidates"] or {"candidates": []})["candidates"]
    return [f"candidate_{c['slot']}" for c in frozen if c["temperature"] is not None]


def temperature_part(art: dict) -> dict:
    """Show where the probabilities were scaled, and what that changed.

    Args:
        art: The artifacts (load_artifacts). Uses development (calibration), candidates and metrics, and quick to name the
            folds.

    Returns:
        A part (part) with a table of the decision on development runs, and one per test set for the candidates that have a
        temperature. Gaps for what is missing.
    """
    heading, scaled = "Temperature scaling", scaled_candidates(art)
    who = ("" if art["candidates"] is None else "No candidate uses a temperature." if not scaled else
           f"It is used for {', '.join(model_name(art, model) for model in scaled)}.")
    text = ("A temperature above 1 pulls all probabilities of a model towards each other, one under 1 pushes them apart; the "
            f"order of the classes stays. It is used when the calibration error at some threshold is above {mc.MAX_ECE:g} and "
            f"the temperature lowers the log loss of runs it was not learned on. {who}")
    if art["development"] is None:
        items = [gap(art, "development", "The temperatures tried in development")]
    else:
        when = f"all held-out runs of repeat {scored_repeats(art)[0]} together"
        records = [{"who": model_cell(art, model), "temperature": facts["temperature"], "used": facts["used"]} | {
            f"{key}_{moment}": facts[moment][key] for moment in ("before", "after") for key in facts[moment]}
            for model, facts in art["development"]["calibration"].items()]
        keys = [("RPS", "rps", "score"), ("Log loss", "log_loss", "number"),
                *((METRICS[f"ece_{k}"][0], f"ece_{k}", "number") for k in range(len(THRESHOLDS)))]
        items = [make_table(
            "Temperature scaling on the development runs", f"What the best temperature would change, scored on {when}. After: "
            "each fold with a temperature learned on the other folds.",
            [("Candidate", "who", "text"), ("Best temperature", "temperature", "number"), ("Used", "used", "yes_no"),
             *((f"{label}, {moment}", f"{key}_{moment}", kind) for label, key, kind in keys
               for moment in ("before", "after"))], records)]
    if art["metrics"] is not None and scaled:
        items += for_both(temperature_table, art)
    return part(heading, *items, text=text)


def section_calibration(art: dict) -> dict:
    """Section 9: whether the probabilities of the models can be taken at their word.

    Args:
        art: The artifacts (load_artifacts). Uses metrics (calibration), development and candidates.

    Returns:
        A section (make_section) with the reliability diagrams, the class shares and temperature_part. Gaps for what is
        missing.
    """
    intro = ("A model does not only name a class, it gives each class a probability. Calibration asks whether these come true: "
             "whether of all runs that are called 70% sure, about 70% are right.")
    if art["metrics"] is None:
        return make_section(9, intro, [part("Do the probabilities come true?",
                                            gap(art, "metrics", "The calibration on the test runs")),
                                       temperature_part(art)])
    return make_section(9, intro, [
        part("Do the probabilities come true?", *for_both(reliability_chart, art), *for_both(calibration_table, art)),
        part("Does the mix of classes fit?", *for_both(class_share_chart, art), *for_both(class_share_table, art)),
        temperature_part(art)])


# ---------------------------------------------------------------- section 10: model comparison

def pair_text(art: dict, row: dict) -> str:
    """The two models of a comparison for the reader: "Candidate 1 (F1) less Candidate 2 (F6)"."""
    return f"{model_name(art, row['a'])} less {model_name(art, row['b'])}"


def paired_chart(art: dict, test_set: str) -> go.Figure:
    """Draw the differences between the candidates with their intervals.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (paired).
        test_set: "out" or "in".

    Returns:
        A figure with one chart per entry of CHART_METRICS, the RPS first, and one mark per pair of candidates.
    """
    metrics = sorted(CHART_METRICS, key=lambda metric: metric != "rps")
    fig = panels([f"{METRICS[metric][0]}<br>({METRICS[metric][2]} is better)" for metric in metrics], shared_yaxes=True,
                 horizontal_spacing=0.03)
    for column, metric in enumerate(metrics, start=1):
        share = METRICS[metric][1] == "share"
        for row in (row for row in art["metrics"]["paired"][test_set] if row["metric"] == metric):
            shown = interval_cell(row["mean_diff"], row, "points" if share else "change")
            color = ACCENT if row["distinguishable"] else INK_2
            known = row["low"] is not None and row["high"] is not None and row["mean_diff"] is not None
            fig.add_trace(go.Scatter(
                x=tidy([row["mean_diff"]], 5), y=[pair_text(art, row)], mode="markers", showlegend=False,
                marker={"color": color, "size": 10, "symbol": "diamond" if row["distinguishable"] else "circle"},
                error_x={"type": "data", "array": tidy([row["high"] - row["mean_diff"]], 5), "color": color, "thickness": 2,
                         "width": 0, "arrayminus": tidy([row["mean_diff"] - row["low"]], 5)} if known else None,
                hovertemplate=f"{pair_text(art, row)}<br>{METRICS[metric][0]} {shown['text']}<br>95% interval "
                              f"{shown['detail'] or DASH}<extra></extra>"), row=1, col=column)
        fig.update_xaxes(tickformat=".0%" if share else None, nticks=4, zeroline=True, zerolinecolor=INK_2, zerolinewidth=1,
                         row=1, col=column)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return describe(fig, "Differences between the candidates", "Each mark is the first model less the second on the same draws "
                    "of runs, with its 95% interval. A line that crosses 0 means that the two can't be told apart; red diamonds "
                    "are those that can.", 250, test_set)


def paired_table(art: dict, test_set: str) -> dict:
    """List the differences between the candidates in every headline metric.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (paired and notes).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per pair and metric. Those of the RPS come first and are marked, because the
        models were chosen by it.
    """
    rows = sorted(art["metrics"]["paired"][test_set], key=lambda row: row["metric"] != "rps")
    records = [row | {"a": model_cell(art, row["a"]), "b": model_cell(art, row["b"]), "metric": METRICS[row["metric"]][0],
                      "diff": interval_cell(row["mean_diff"], row,
                                            "points" if METRICS[row["metric"]][1] == "share" else "change"),
                      "mark": "counts" if row["metric"] == "rps" else ""} for row in rows]
    return make_table(
        "Paired differences", "The first model less the second, as a mean over the bootstrap draws, with its 95% interval below. "
        "Distinguishable: the interval does not hold 0; this allows for one comparison, not for three.",
        [("Model", "a", "text"), ("Compared with", "b", "text"), ("Metric", "metric", "text"), ("Difference", "diff", "number"),
         ("p value", "p_value", "p"), ("p value corrected for three pairs (p_holm)", "p_holm", "p"),
         ("Distinguishable", "distinguishable", "yes_no")], records, test_set, note=art["metrics"]["notes"]["paired"])


def baseline_table(art: dict, test_set: str) -> dict:
    """List how much better each candidate is than the baselines that look at the run.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (vs_baselines and notes); uses candidates for the names.
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per candidate, baseline and headline metric, those of the RPS first. What a
        difference means is said with difference_text, whose standard error is worked out from the interval.
    """
    width = 2 * norm.ppf(mc.INTERVAL_PERCENTILES[1] / 100)          # of the interval, in standard errors

    def verdict(row: dict) -> str | None:
        """What a difference says about the candidate; None when it or its interval is not known."""
        diff, low, high = (row[key] for key in ("mean_diff", "low", "high"))
        if None in (diff, low, high):
            return None
        better = (diff > 0) == (METRICS[row["metric"]][2] == "higher")
        return difference_text(diff, (high - low) / width, "the candidate is", "better" if better else "worse")

    rows = sorted(art["metrics"]["vs_baselines"][test_set], key=lambda row: row["metric"] != "rps")
    records = [{"a": model_cell(art, row["a"]), "b": model_cell(art, row["b"]), "metric": METRICS[row["metric"]][0],
                "diff": interval_cell(row["mean_diff"], row, "points" if METRICS[row["metric"]][1] == "share" else "change"),
                "says": verdict(row)} for row in rows]
    return make_table(
        "Each candidate less a simple rule", "The candidate less the baseline, as a mean over the bootstrap draws, with its 95% "
        f"interval below. The standard error is worked out from that interval. {DIFFERENCE_RULE}",
        [("Model", "a", "text"), ("Compared with", "b", "text"), ("Metric", "metric", "text"), ("Difference", "diff", "number"),
         ("What it says", "says", "text")], records, test_set, note=art["metrics"]["notes"]["vs_baselines"])


def agreement_chart(art: dict, test_set: str) -> go.Figure:
    """Draw how often two candidates put a run in the same class.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (agreement).
        test_set: "out" or "in".

    Returns:
        A figure with a matrix of the candidates.
    """
    stored, names = art["metrics"]["agreement"][test_set], [model_name(art, model) for model in ev.CANDIDATES]
    values = np.array([[stored[a][b] for b in ev.CANDIDATES] for a in ev.CANDIDATES], dtype=float)
    fig = go.Figure([
        go.Heatmap(z=[tidy(row) for row in values], x=names, y=names, zmin=0, zmax=1, showscale=False,
                   colorscale=color_steps(SHADES), xgap=2, ygap=2,
                   hovertemplate="%{y} and %{x}: the same class for %{z:.1%} of the runs<extra></extra>"),
        go.Scatter(x=names * len(names), y=np.repeat(names, len(names)).tolist(), mode="text", hoverinfo="skip", showlegend=False,
                   text=[f"{value:.0%}" for value in values.flat],
                   textfont={"color": [SURFACE if value >= 0.5 else INK for value in values.flat]})])
    return describe(fig, "Agreement between the candidates", "The share of the runs that two candidates put in the same class. "
                    "Models that agree on nearly every run are nearly the same model, whatever they are made of.", 300, test_set,
                    margin={"t": 8}, xaxis={"showgrid": False}, yaxis={"showgrid": False, "autorange": "reversed"})


def mcnemar_table(art: dict, test_set: str) -> dict:
    """List how often only one of two candidates is right.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (mcnemar, agreement and notes).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per pair of candidates.
    """
    stored = art["metrics"]["agreement"][test_set]
    records = [row | {"a": model_cell(art, row["a"]), "b": model_cell(art, row["b"]), "same": stored[row["a"]][row["b"]]}
               for row in art["metrics"]["mcnemar"][test_set]]
    return make_table(
        "Runs that only one of two candidates gets right", "When \"only the first right\" and \"only the second right\" are "
        "about equal, neither model is right more often (McNemar's test).",
        [("Model", "a", "text"), ("Compared with", "b", "text"), ("Same class", "same", "share"),
         ("Both right", "both_right", "count"),
         ("Only the first right", "only_a_right", "count"), ("Only the second right", "only_b_right", "count"),
         ("Both wrong", "both_wrong", "count"), ("p value", "p_value", "p")], records, test_set,
        note=art["metrics"]["notes"]["mcnemar"])


def sources_chart(art: dict) -> go.Figure:
    """Draw how the figures change from the runs a model was fitted on to the test runs.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (stability).

    Returns:
        A figure with one chart per entry of CHART_METRICS, a line per model and four marks on it (SOURCES).
    """
    fig = panels([f"{METRICS[metric][0]}<br>({METRICS[metric][2]} is better)" for metric in CHART_METRICS], shared_yaxes=True,
                 horizontal_spacing=0.03)
    for column, metric in enumerate(CHART_METRICS, start=1):
        for source, (name, color, symbol) in SOURCES.items():
            fig.add_trace(go.Scatter(
                x=tidy(art["metrics"]["stability"][model][metric][source] for model in tm.MODEL_NAMES),
                y=[model_name(art, model) for model in tm.MODEL_NAMES], mode="markers", name=name, legendgroup=source,
                showlegend=column == 1,
                marker={"color": color, "symbol": symbol, "size": 10, "line": {"color": color, "width": 1.5}},
                hovertemplate="%{y}: "
                              "%{x:" + (".1%" if METRICS[metric][1] == "share" else ".3f") + "}<extra>" + name + "</extra>"),
                row=1, col=column)
        fig.update_xaxes(tickformat=".0%" if METRICS[metric][1] == "share" else None, nticks=5, row=1, col=column)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return describe(fig, "From the runs fitted on to the test runs", "A hollow grey mark far better than the others means that "
                    "the model learned its own runs by heart. The grey dot (held out in development) should lie close to the "
                    "test marks.",
                    330, margin={"t": 80})


def sources_part(art: dict) -> dict:
    """Show the gaps between fitting, cross-validation and test.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (stability); uses quick, to name the runs out of fold.

    Returns:
        A part (part) with a chart and a table of all headline metrics, a line per model and metric.
    """
    records = [{"who": model_cell(art, model), "metric": METRICS[metric][0]} | {
        source: cell(row[source], METRICS[metric][1]) for source in SOURCES}
        for model in tm.MODEL_NAMES for metric, row in art["metrics"]["stability"][model].items()]
    return part(
        "From the runs fitted on to the test runs", sources_chart(art),
        make_table("From the runs fitted on to the test runs, in numbers", "Compare the last three columns: development figures "
                   "close to the test figures mean that the development could be trusted.",
                   [("Model", "who", "text"), ("Metric", "metric", "text"),
                    *((name, source, "number") for source, (name, *_) in SOURCES.items())],
                   records),
        text="The first column is on the runs a model was fitted on. It is not a measure of how good the model is, only of how "
             "closely it follows its own runs. Held out in development means all held-out runs of repeat "
             f"{scored_repeats(art)[0]} together, which is slightly optimistic, because the predictors were chosen on the same "
             "runs.")


def section_comparison(art: dict) -> dict:
    """Section 10: whether the candidates differ, and how far the development could be trusted.

    Args:
        art: The artifacts (load_artifacts). Uses metrics (paired, vs_baselines, agreement, mcnemar, stability), and candidates
            for the names.

    Returns:
        A section (make_section). Only a gap without metrics.
    """
    intro = ("Two models that are tested on the same runs can be compared run by run, which tells them apart far better than "
             "their own intervals do.")
    if art["metrics"] is None:
        return make_section(10, intro, [part("", gap(art, "metrics", "The comparison of the candidates"))])
    return make_section(10, intro, [
        part("Do the candidates differ?", *for_both(paired_chart, art), *for_both(paired_table, art)),
        part("Do they beat the simple rules?", *for_both(baseline_table, art), text=(
            "A model is worth its trouble only if it does better than a rule that looks at one figure. Two such rules are the "
            f"baselines {listed([f'{rule} ({BASELINE_TEXTS[rule]})' for rule in ev.SIMPLE_RULES])}.")),
        part("Do they say the same?", *for_both(agreement_chart, art), *for_both(mcnemar_table, art)),
        sources_part(art)])


# ---------------------------------------------------------------- section 11: stability and segments

def segment_name(row: dict) -> str:
    """A kind of run for the reader: "Length: 100-300 m", or the value alone for all runs."""
    kind = row["segment"]
    return row["value"] if kind == "all runs" else f"{SEGMENT_NAMES.get(kind, kind)}: {row['value']}"


def segment_rows(art: dict, test_set: str) -> pd.DataFrame:
    """The rows of segments.csv for one test set, without the single resorts, with a name for each kind of run."""
    rows = art["segments"]
    rows = rows[(rows["test_set"] == test_set) & (rows["segment"] != "resort")]
    return rows.assign(name=[segment_name(row) for row in rows.to_dict("records")])


def segment_chart(art: dict, test_set: str, figure: str) -> go.Figure:
    """Draw one figure of every model for every kind of run.

    Args:
        art: The artifacts (load_artifacts). Needs segments.
        test_set: "out" or "in".
        figure: The figure, a key of SEGMENT_CHARTS.

    Returns:
        A heatmap with a row per kind of run and a column per model. A cell is empty for a kind with too few runs.
    """
    title, kind, how = SEGMENT_CHARTS[figure]
    rows = segment_rows(art, test_set)
    names, runs = rows["name"].drop_duplicates().tolist(), rows.drop_duplicates("name").set_index("name")["n"]
    grid = rows.pivot(index="name", columns="model", values=figure)
    grid = grid.reindex(index=names, columns=list(tm.MODEL_NAMES)).to_numpy(float)
    models, known = [model_name(art, model) for model in tm.MODEL_NAMES], grid[~np.isnan(grid)]
    if figure == "bias":                    # the one figure with a middle: 0 is neither harder nor easier
        high = float(np.abs(known).max()) if known.size else 1.0
        low, colors, strong = -high, DIVERGING, np.abs(grid) > high / 2
    else:
        low, high = (float(known.min()), float(known.max())) if known.size else (0.0, 1.0)
        colors, strong = SHADES, grid >= (low + high) / 2
    fig = go.Figure([
        go.Heatmap(z=[tidy(row) for row in grid], x=models, y=names, zmin=low, zmax=high, colorscale=color_steps(colors),
                   showscale=False, xgap=2, ygap=2, customdata=[[int(runs[name])] * len(models) for name in names],
                   hovertemplate="%{y} (%{customdata:,} runs)<br>%{x}: %{z:.3f}<extra></extra>"),
        go.Scatter(x=models * len(names), y=np.repeat(names, len(models)).tolist(), mode="text", hoverinfo="skip",
                   showlegend=False, text=["" if np.isnan(value) else FORMATS[kind](value) for value in grid.flat],
                   textfont={"size": 11, "color": np.where(strong, SURFACE, INK).ravel().tolist()})])
    return describe(fig, f"{title} by kind of run", f"{how} A column that changes from row to row means that the model is not "
                    f"equally good everywhere. Kinds with fewer than {mc.MIN_SEGMENT_RUNS} runs are empty: their figures would "
                    "be chance.",
                    90 + 22 * len(names), test_set, margin={"t": 32}, xaxis={"side": "top", "showgrid": False},
                    yaxis={"autorange": "reversed", "showgrid": False, "dtick": 1})


def segment_table(art: dict, test_set: str) -> dict:
    """List all figures of every model for every kind of run.

    Args:
        art: The artifacts (load_artifacts). Needs segments.
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per kind of run and model.
    """
    records = [row | {"who": model_cell(art, row["model"]), "kind": {"text": row["name"], "sort": row["name"]}}
               for row in segment_rows(art, test_set).to_dict("records")]
    return make_table(
        "Results by kind of run", "One line per kind of run and model. Bias is the score less rating: above 0, the model rates "
        "these runs harder than their official rating.",
        [("Kind of run", "kind", "text"), ("Model", "who", "text"), ("Runs", "n", "count"),
         *((title, figure, kind) for figure, (title, kind, _) in SEGMENT_CHARTS.items())],
        records, test_set, note=f"No figures for fewer than {mc.MIN_SEGMENT_RUNS} runs. \"Every group counts the same\" is the "
        "mean over the results of the groups, so a large resort weighs no more than a small one.")


def resort_rows(art: dict, test_set: str) -> pd.DataFrame:
    """The rows of segments.csv about single resorts in one test set: those with at least MIN_RESORT_RUNS test runs."""
    return art["segments"].query("test_set == @test_set and segment == 'resort'")


def resort_chart(art: dict, test_set: str) -> go.Figure | dict:
    """Draw how the accuracy differs between resorts.

    Args:
        art: The artifacts (load_artifacts). Needs segments.
        test_set: "out" or "in".

    Returns:
        A figure with one chart per candidate and a bar per tenth of accuracy, or a gap when no resort has enough runs.
    """
    rows = resort_rows(art, test_set)
    if rows.empty:
        return {"gap": f"Accuracy by resort: No resort has {mc.MIN_RESORT_RUNS} test runs in this set, the fewest that get a "
                       "figure.",
                "test_set": test_set}
    edges = np.arange(0, 101, 10)               # in whole percent: 0.3 and 0.6 are no exact numbers for a computer, 30 and 60 are
    spans = [f"{low}% to {'under ' if high < 100 else ''}{high}%" for low, high in itertools.pairwise(edges)]
    fig = panels([model_name(art, model) for model in ev.CANDIDATES], shared_yaxes=True, horizontal_spacing=0.03)
    for column, model in enumerate(ev.CANDIDATES, start=1):
        accuracy = (100 * rows.loc[rows["model"] == model, "accuracy"]).round(6)        # 18 of 30 runs are 60, not 59.99..
        counts, _ = np.histogram(accuracy, bins=edges)                          # a bar holds its left edge, not its right one
        fig.add_trace(go.Bar(x=tidy((edges[:-1] + edges[1:]) / 200), y=counts.tolist(), showlegend=False, width=0.08,
                             marker={"color": MODEL_COLORS[model], "cornerradius": 4},
                             customdata=spans,
                             hovertemplate="accuracy %{customdata}: %{y} resorts<extra></extra>"), row=1, col=column)
    fig.update_xaxes(tickformat=".0%", range=[0, 1], tickvals=[0.2, 0.4, 0.6, 0.8], title_text="Accuracy at the resort")
    fig.update_yaxes(title_text="Resorts", col=1)
    return describe(fig, "Accuracy by resort", "Each bar counts the resorts where the model is that accurate. A wide spread "
                    f"means that a single resort can do much better or worse than the average. Resorts with {mc.MIN_RESORT_RUNS} "
                    "or more test runs only.", 300, test_set, margin={"t": 40})


def resort_table(art: dict, test_set: str) -> dict:
    """List the accuracy at each resort.

    Args:
        art: The artifacts (load_artifacts). Needs segments; uses model_data to name the groups without a resort name.
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per resort with enough runs, of which there must be one, and the accuracy of each
        model.
    """
    rows, areas = resort_rows(art, test_set), area_names(art)       # value is the resort, or the group id where it has no name
    wide = rows.pivot(index="value", columns="model", values="accuracy")
    runs = rows.drop_duplicates("value").set_index("value")["n"]
    return make_table("Accuracy of each resort", "The share of the test runs of a resort that a model puts in the right class.",
                      [("Resort", "name", "text"), ("Group, if it has no name", "group", "text"), ("Runs", "n", "count"),
                       *((model_name(art, model), model, "share") for model in tm.MODEL_NAMES)],
                      [{"name": areas.get(resort, resort), "group": resort if resort in areas else None, "n": runs[resort]} | row
                       for resort, row in wide.to_dict("index").items()], test_set, note=area_note(art))


def segments_part(art: dict) -> dict:
    """Show for which kinds of runs, and at which resorts, the models do better or worse.

    Args:
        art: The artifacts (load_artifacts). Uses segments, and candidates for the names.

    Returns:
        A part (part) with a choice of heatmaps, the table behind them, and the accuracy by resort, each per test set. Only
        a gap without segments.
    """
    heading = "Are the models equally good everywhere?"
    if art["segments"] is None:
        return part(heading, gap(art, "segments", "The results by kind of run"))
    charts = {title: [segment_chart(art, test_set, figure) for test_set in TEST_SETS]
              for figure, (title, _, _) in SEGMENT_CHARTS.items()}
    return part(heading, choice("Figure", charts), *for_both(segment_table, art), *for_both(resort_chart, art),
                *(resort_table(art, test_set) for test_set in TEST_SETS if len(resort_rows(art, test_set))),
                text="The kinds of run begin with how a run is drawn on the map. An \"area on a line\" is a run area that shares "
                     "its ground with a run line. Where both have a rating they count as two runs in all results, also when they "
                     "are one run mapped both ways.")


def resort_users(art: dict) -> dict[tuple[str, ...], list[str]] | None:
    """Find the candidates that can recognise a resort they have seen.

    Args:
        art: The artifacts (load_artifacts). Uses feature_spec and candidates.

    Returns:
        The GROUP_CONSTANTS in a candidate's own list of predictors -> the names of the candidates that have just these. Empty
        when no candidate has any; None when the candidates or their lists are not known.
    """
    spec, users = art["feature_spec"], {}
    if spec is None or art["candidates"] is None:
        return None
    for model, family in candidate_families(art).items():
        held = tuple(name for name in GROUP_CONSTANTS if name in spec[mc.FAMILY_LISTS[family]]["columns"])
        if held:
            users.setdefault(held, []).append(model_name(art, model))
    return users


def resort_note(art: dict) -> str:
    """Say whether a model can recognise a resort it has seen, which belongs beside every in-resort result.

    Args:
        art: The artifacts (load_artifacts), as resort_users uses them.

    Returns:
        One or two sentences of plain text. They name the candidates that can, each with those of the GROUP_CONSTANTS that its
        own list of predictors holds.
    """
    users, names = resort_users(art), f"({', '.join(GROUP_CONSTANTS)})"
    if users is None:
        return (f"Four of the local-context predictors {names} are the same for every run of a resort. A model that uses them "
                "can recognise a resort it has seen, which helps on the in-resort runs only.")
    if not users:
        return (f"No candidate uses the local-context predictors that are the same for every run of a resort {names}, by which "
                "it could recognise a resort it has seen.")
    uses = "; ".join(f"{listed(models)} {'use' if len(models) > 1 else 'uses'} {listed(held)}" for held, models in users.items())
    return ("A model can recognise a resort seen before by local-context predictors that are the same for every run of a resort: "
            f"{uses}. Part of any advantage on the in-resort runs is that, and not better judgement of the terrain.")


def in_resort_part(art: dict) -> dict:
    """Show how much it helps a model to know other trails of the resort.

    Args:
        art: The artifacts (load_artifacts). Uses development (in_resort_cv), metrics (in_vs_out), candidates and feature_spec
            (resort_note), and quick to name the folds.

    Returns:
        A part (part) with one table: the in-resort gap in cross-validation beside that of the test. Gaps for what is missing.
    """
    heading = "Resorts a model knows, and resorts it does not"
    cv = (art["development"] or {}).get("in_resort_cv")
    tests = (art["metrics"] or {}).get("in_vs_out")
    gaps = [gap(art, name, what) for name, found, what in (
        ("development", cv, "The in-resort gap in cross-validation"), ("metrics", tests, "The in-resort gap on the test runs"))
        if not found]
    items = []
    if cv or tests:
        records = []
        for model, metric in itertools.product(tm.MODEL_NAMES, mc.IN_RESORT_METRICS):
            kind = METRICS[metric][1]
            change = "points" if kind == "share" else "change"
            own = (cv or {}).get(model, {}).get(metric, {})
            if model == "B0" and metric == "ar":
                own = {}            # it gives all runs of a fold the same score, so its ratio only tells the folds apart
            test = (tests or {}).get(model, {}).get(metric, {})
            records.append({"who": model_cell(art, model), "metric": METRICS[metric][0],
                            "cv_out": cell(own.get("grouped"), kind), "cv_in": cell(own.get("in_resort"), kind),
                            "cv_gap": cell(own.get("gap"), change), "out": cell(test.get("out"), kind),
                            "in": cell(test.get("in"), kind), "gap": interval_cell(test.get("diff"), test, change)})
        items.append(make_table(
            "In-resort gap in cross-validation and on the test runs", "The gap is the in-resort figure less the other one: how "
            "much it helps to have seen other trails of the resort. Mind which way is better: accuracy up, RPS and RMSE down.",
            [("Model", "who", "text"), ("Metric", "metric", "text"), ("Cross-validation, resorts held out", "cv_out", "number"),
             ("Cross-validation, trails held out", "cv_in", "number"), ("Gap in cross-validation", "cv_gap", "number"),
             ("Out-of-resort test", "out", "number"), ("In-resort test", "in", "number"),
             ("Gap on the test runs", "gap", "number")],
            records, note="B0 has no accuracy ratio in cross-validation: it gives all runs of a fold the same score."))
    return part(heading, *items, *gaps, text=(
        f"The cross-validation figures score all held-out runs of repeat {scored_repeats(art)[0]} together. Those with trails "
        "held out come from folds of their own, which split whole trails and not whole groups. The two test sets hold different "
        f"runs, so part of their gap can come from that. {resort_note(art)}"))


def drift_part(art: dict) -> dict:
    """Show whether the test runs are of the same kind as the development runs.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (psi); uses candidates for the names.

    Returns:
        A part (part) with the PSI of the scores and of the predictors, each value with its mark (psi_cell).
    """
    psi = art["metrics"]["psi"]
    kinds = {"out": "Out-of-resort test", "in": "In-resort test", "unlabelled": "Unlabelled runs", "freeride": "Freeride runs",
             "us_vs_canada": "US against Canada", "fine_vs_coarse_dem": "Fine against coarse heights"}
    records = [{"who": model_cell(art, model)} | {kind: psi_cell(row.get(kind)) for kind in kinds}
               for model, row in psi["scores"].items()]
    drift = [row | {"psi": psi_cell(row["psi"]), "used": ", ".join(LIST_NAMES[name] for name in row["lists"])}
             for row in sorted(psi["predictors"], key=lambda row: -(row["psi"] or 0))]
    return part(
        "Are the test runs like the development runs?",
        make_table("PSI of the expected score", "How far the scores of these runs are from those of the development runs (out of "
                   "fold). The last two columns compare the development runs among themselves.",
                   [("Candidate", "who", "text"), *((name, kind, "number") for kind, name in kinds.items())], records),
        make_table("PSI of the predictors", "How far the values of each predictor on the out-of-resort test runs are from those "
                   "on the development runs, the largest shift first.",
                   [("Predictor", "variable", "text"), ("PSI", "psi", "number"),
                    ("Missing in development", "missing_development", "share"),
                    ("Missing in the test", "missing_out", "share"), ("Used in", "used", "text")], drift),
        text="The population stability index (PSI) compares two distributions. Under 0.10 they are alike (green check), up to "
             "0.25 there is some shift (amber triangle), above that they are different (red cross). A shift is no error in "
             "itself, but a result on shifted runs says less about the others.")


def largest_group_table(art: dict) -> dict:
    """Show how much the out-of-resort results hang on the largest group.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (largest_group_effect); uses model_data to name the resort.

    Returns:
        A table (make_table) with one line per model and headline metric.
    """
    facts = art["metrics"]["largest_group_effect"]
    group, names = facts["group_id"], {} if art["model_data"] is None or dataset_text(art) else group_table(art)["name"]
    place = f"{names[group]} ({group})" if group in names else group
    records = []
    for model, metric in itertools.product(tm.MODEL_NAMES, mm.HEADLINE_METRICS):
        both, kind = (facts[model][key][metric] for key in ("with", "without")), METRICS[metric][1]
        before, after = both
        records.append({"who": model_cell(art, model), "metric": METRICS[metric][0], "with": cell(before, kind),
                        "without": cell(after, kind), "change": cell(None if before is None or after is None else after - before,
                                                                     "points" if kind == "share" else "change")})
    return make_table(
        "Results with and without the largest group", f"The largest group of the out-of-resort test is {place}, with "
        f"{facts['n']:,} runs or {facts['share']:.1%} of the set. A large change means that the result rests on this one place.",
        [("Model", "who", "text"), ("Metric", "metric", "text"), ("With it", "with", "number"),
         ("Without it", "without", "number"),
         ("Change", "change", "number")], records)


def refit_table(art: dict, metric: str) -> dict:
    """List one metric of the candidates fitted again on other runs, beside that of the frozen ones on the same runs.

    Args:
        art: The artifacts (load_artifacts). Needs sensitivity and metrics (overall, for the frozen candidates).
        metric: One of HEADLINE_METRICS.

    Returns:
        A table (make_table) with a column per test set: the frozen candidates on all runs first, then two lines per check and
        candidate, one frozen and one fitted again.
    """
    kind, overall = METRICS[metric][1], art["metrics"]["overall"]
    records = [{"check": {"text": "As frozen, all runs", "sort": ""}, "who": model_cell(art, model), "fit": "as frozen",
                "out": overall["out"][model][metric], "in": overall["in"][model][metric], "n_out": overall["out"][model]["n"],
                "n_in": overall["in"][model]["n"], "mark": "frozen"} for model in ev.CANDIDATES]
    rows = beside_the_frozen(art["sensitivity"].query("check != 'leave_band_out'"), "check")
    for (check, model, fit), own in rows.groupby(["check", "model", "fit"], sort=False):
        by_set = own.set_index("test_set")
        records.append({"check": {"text": CHECKS[check], "detail": check, "sort": check}, "who": model_cell(art, model),
                        "fit": "as frozen" if fit == "frozen" else "again, on such runs only",
                        "n_train": own["n_train"].iloc[0], "left": next(iter(own["constant_predictors"].dropna()), None),
                        "note": "; ".join(own["note"].dropna().unique()) or None}
                       | {name: by_set.loc[name, metric] for name in TEST_SETS if name in by_set.index}
                       | {f"n_{name}": by_set.loc[name, "n_test"] for name in TEST_SETS if name in by_set.index})
    return make_table(
        f"Refits, {METRICS[metric][0]}", "Two lines per kind of run and candidate, both tested on the test runs of that kind: "
        "the frozen model, and the candidate fitted again on the development runs of that kind only. When the two are close, the "
        "result does not hang on the other runs.",
        [("Runs", "check", "text"), ("Candidate", "who", "text"), ("Fitted", "fit", "text"), ("Fitted on", "n_train", "count"),
         ("Out-of-resort runs", "n_out", "count"), (TEST_SETS["out"], "out", kind), ("In-resort runs", "n_in", "count"),
         (TEST_SETS["in"], "in", kind), ("Left out, same value for all", "left", "text"), ("Note", "note", "text")], records,
        note="A difference from \"As frozen, all runs\" is mostly the kind of run: some runs are easier to rate than others. A "
             "difference between the two lines of a check is the effect of fitting without the others. "
             f"For \"{CHECKS['lines_only']}\" it shows what learning from the run areas as well does to the predictions for "
             "run lines: a better frozen line speaks for it, a worse one against it. It says no more about the areas than that: "
             "the frozen settings were chosen with the run areas, and what compares a run with its group still counts them. "
             "These differences come without intervals, so a small one may be chance. The six-class refit is on another scale "
             "than all other lines, its frozen line included, because it has six classes: compare it with nothing else.")


def beside_the_frozen(refits: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Put the frozen and the refitted line of a candidate side by side.

    Args:
        refits: Rows of sensitivity.csv.
        kind: The column that says which runs a line is about.

    Returns:
        The rows by kind and candidate, in the order in which these come first, the frozen one before the refit.
    """
    place = refits.groupby([kind, "model"], sort=False).ngroup()
    return refits.assign(place=place).sort_values(["place", "fit"], kind="stable")          # "frozen" comes before "refit"


def bands_table(art: dict) -> dict:
    """List how the candidates do in a part of the continent they were not fitted on.

    Args:
        art: The artifacts (load_artifacts). Needs sensitivity (leave_band_out).

    Returns:
        A table (make_table) with two lines per longitude band and candidate, one frozen and one fitted without the band.
    """
    rows = beside_the_frozen(art["sensitivity"].query("check == 'leave_band_out'"), "left_out")
    folds = mc.N_FOLDS - 1 if art["quick"] else mc.N_FOLDS          # a quick run holds one fold back as its test
    return make_table(
        "Leaving out one longitude band", "Two lines per band of longitude and candidate, both tested on the runs of the band, "
        "development and test runs together (leave_band_out): the frozen model, and the candidate fitted on the other bands, "
        "which shows how a model would do in a region it has never seen.",
        [("Tested on", "left_out", "text"), ("Candidate", "who", "text"), ("Fitted", "fit", "text"),
         ("Fitted on", "n_train", "count"), ("Runs", "n_test", "count"),
         *((METRICS[metric][0], metric, METRICS[metric][1]) for metric in mm.HEADLINE_METRICS),
         ("Left out, same value for all", "constant_predictors", "text"), ("Note", "note", "text")],
        [row | {"who": model_cell(art, row["model"]),
                "fit": "as frozen" if row["fit"] == "frozen" else "again, without this band"} for row in rows.to_dict("records")],
        note="The frozen lines take the saved predictions of the runs, for development runs those out of fold, which come from "
             f"models fitted on about {1 - 1 / folds:.0%} of the runs under \"Fitted on\". A difference between the two lines "
             "of a band comes from the runs fitted on: without the band, but with the test runs of the other bands.")


def refits_part(art: dict) -> dict:
    """Show how the results change when the candidates are fitted and tested on other runs.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (overall and notes); uses sensitivity, and candidates for the names.

    Returns:
        A part (part) with a choice of metrics, each with a table of all checks but the last, and a table of the longitude
        bands. Only the note of the evaluation when there are no refits; a gap without sensitivity.
    """
    heading, note = "Fitted again on other runs", art["metrics"]["notes"]["sensitivity"]
    if art["sensitivity"] is None:
        return part(heading, gap(art, "sensitivity", "The refits on other runs"))
    if art["sensitivity"].empty:
        return part(heading, {"gap": note})
    metrics = sorted(mm.HEADLINE_METRICS, key=lambda metric: metric != "rps")
    tables = {METRICS[metric][0]: [refit_table(art, metric)] for metric in metrics}
    return part(heading, choice("Metric", tables), bands_table(art), text=note)


def section_stability(art: dict) -> dict:
    """Section 11: whether the results hold for all kinds of runs, at all resorts and with other training runs.

    Args:
        art: The artifacts (load_artifacts). Uses segments, development, metrics, sensitivity, candidates, feature_spec and
            model_data.

    Returns:
        A section (make_section) with the parts of segments_part, in_resort_part, drift_part, the largest group and
        refits_part. Gaps for what is missing.
    """
    intro = ("One number for all test runs can hide a lot. This section takes the results apart by kind of run and by resort, "
             "checks whether the test runs are like those the models learned from, and fits the candidates again on other runs.")
    first = [segments_part(art), in_resort_part(art)]
    if art["metrics"] is None:
        gaps = [gap(art, "metrics", "Drift, the largest group and the refits")]
        if art["sensitivity"] is None:
            gaps.append(gap(art, "sensitivity", "The refits on other runs"))
        return make_section(11, intro, [*first, part("Drift and refits", *gaps)])
    return make_section(11, intro, [*first, drift_part(art), part("Does one place carry the result?", largest_group_table(art)),
                                    refits_part(art)])


# ---------------------------------------------------------------- section 12: errors

def recommended_model(art: dict) -> str:
    """The recommended candidate as "candidate_1", ..; the first one without candidates.json."""
    return f"candidate_{(art['candidates'] or {'recommended': 1})['recommended']}"


def ratings_of_3d_page(art: dict, model: str) -> dict[str, str] | None:
    """Find the class that the 3D page shows for each run it rates.

    Args:
        art: The artifacts (load_artifacts). Uses candidates, viewer, page_ratings and metrics.
        model: The candidate, such as "candidate_3".

    Returns:
        osm_key -> the name of the class; None when there is no 3D page to go by: it was not built, it was built
        by an older resort_viewer.py, or viewer_problem has something to say about it.
    """
    frozen, record, table = art["candidates"], art["viewer"], art["page_ratings"]
    if frozen is None or record is None or table is None or model not in table:
        return None
    if viewer_problem(frozen, record, art["metrics"], art["quick"]):
        return None
    return dict(zip(table["osm_key"], table[model]))


def misses_part(art: dict) -> dict:
    """List the runs whose rating is furthest from the prediction, with links to look them up on the map and, for lines, in 3D.

    Args:
        art: The artifacts (load_artifacts). Uses difficulty_model_errors, and candidates for the name of the model.

    Returns:
        A part (part) with a table of the TOP_MISSES largest errors. Only a gap without the file.
    """
    heading = "The largest misses"
    rows = art["difficulty_model_errors"]
    if rows is None:
        return part(heading, gap(art, "difficulty_model_errors", "The list of the largest misses"))
    where = {"out": SPLIT_NAMES["test"], "in": SPLIT_NAMES["test_in"]}
    on_page = ratings_of_3d_page(art, recommended_model(art))

    def record(row: dict) -> dict:
        """One run as a line of the table.

        Args:
            row: Its row of difficulty_model_errors.csv.

        Returns:
            The row with run, map and members (cells with links), set (which runs it belongs to) and on_page (the class
            on the 3D page, when there is one to go by).
        """
        name = row["name"] if isinstance(row["name"], str) else "(no name)"
        members = row["member_links"].split() if isinstance(row["member_links"], str) else []
        in_3d = [{"text": "3D", "href": viewer_link(row["osm_key"])}] if row["mapped_as"] == "line" else []
        return row | {
            "on_page": None if on_page is None else on_page.get(row["osm_key"], "not on the 3D page"),
            "run": {"text": name, "sort": name, "href": row["osm_link"]},
            "set": where.get(row["test_set"], "Development, out of fold"),
            "map": {"text": "", "sort": row["osm_key"], "links": [{"text": "map", "href": row["map_link"]}, *in_3d]},
            "members": {"text": "", "sort": len(members), "links": [
                {"text": url.rsplit("/", 1)[-1], "href": url} for url in members]} if members else None}

    shown = [record(row) for row in rows.head(TOP_MISSES).to_dict("records")]
    harder = int((rows["error"] > 0).sum())
    return part(
        heading, make_table(
            f"The {len(shown)} largest misses", "Follow a link to see the run on openstreetmap.org; \"3D\" opens it in the 3D "
            "page, on its ground and among its neighbours. A run area has no such link, because that page shows only the areas "
            "without a run line inside; its length is that of its way down, or of the straight line between its top and its "
            "bottom where no way down was found. Rating less score: above 0, the official rating is harder than the model "
            "expects from the terrain.",
            [("Run", "run", "text"), ("On the map", "map", "text"), ("Mapped as", "mapped_as", "text"),
             ("Resort", "resort", "text"),
             ("Rating in OSM", "rating", "text"),
             ("Rated class", "rated", "text"), ("Predicted class", "predicted", "text"),
             *([] if on_page is None else [(PAGE_RATING, "on_page", "text")]), ("Score", "score", "number"),
             ("Rating less score", "error", "number"), ("Runs of", "set", "text"),
             ("Pieces disagree", "label_conflict", "yes_no"),
             ("Length, m", "length_m", "count"), ("Vertical, m", "vertical_m", "count"),
             ("Steepness, 90th percentile, degrees", "slope_p90_deg", "number"),
             ("Steepest 100 m, degrees", "steepest_100m_deg", "number"), ("Merged from", "members", "text")], shown),
        text=f"These are the runs on which {model_name(art, recommended_model(art))}, the recommended model, is furthest off; "
             f"each was predicted by a model that was not fitted on it. Of the {len(rows)} in the file, {harder} have a "
             f"harder official rating than predicted and {len(rows) - harder} an easier one. A miss can be the model's fault, "
             "but also a wrong rating or a wrong shape on the map, so the list is also a check of the ratings; nothing was "
             "changed because of it. The whole list: " + file_link(f"{ev.ERRORS_NAME}.html") +
             f" and {ev.ERRORS_NAME}.csv beside it. " + (
                 f"{PAGE_RATING} is missing here because there is no up-to-date 3D page to take it from: run "
                 "difficulty_model/resort_viewer.py, then this script again." if on_page is None else
                 f"{PAGE_RATING} is the class of the finished model, which the 3D page shows. It learned from the "
                 "development runs too, so for those it can agree with the official rating where Predicted class does "
                 "not; for test runs the two are the same. \"not on the 3D page\" marks a run that the page leaves out, "
                 "such as a run area with a run line inside."))


def direction_rows(art: dict, test_set: str) -> list[dict]:
    """Count how often each model rates the runs of an official rating easier, the same or harder.

    Args:
        art: The artifacts, with metrics (confusion).
        test_set: "out" or "in".

    Returns:
        One dict per model and rating, and one per model for all of them: model, k (the class, -1 for all), n, and the shares
        easier, right and harder (None without runs).
    """
    rows = []
    for model in tm.MODEL_NAMES:
        counts = np.array(art["metrics"]["confusion"][test_set][model])
        for k in range(-1, len(counts)):
            shares = mm.match_shares(counts if k < 0 else counts_of_class(counts, k))
            rows.append({"model": model, "k": k, "n": shares["n"]} | {
                name: shares[key] if shares["n"] else None
                for name, key in (("easier", "easier"), ("right", "same"), ("harder", "harder"))})
    return rows


def direction_chart(art: dict, test_set: str) -> go.Figure:
    """Draw how often the candidates rate the runs of each official rating easier or harder.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (confusion).
        test_set: "out" or "in".

    Returns:
        A figure with one chart per candidate: a bar to the left for easier, one to the right for harder.
    """
    rows = direction_rows(art, test_set)
    fig = panels([model_name(art, model) for model in ev.CANDIDATES], shared_yaxes=True, horizontal_spacing=0.03)
    for column, model in enumerate(ev.CANDIDATES, start=1):
        own = [row for row in rows if row["model"] == model]
        for key, name, sign, color in (("easier", "Rated easier", -1, DIFFERENCE_COLORS["easier1"]),
                                       ("harder", "Rated harder", 1, DIFFERENCE_COLORS["harder1"])):
            fig.add_trace(go.Bar(
                x=tidy(None if row[key] is None else sign * row[key] for row in own), y=[rating_name(row["k"]) for row in own],
                orientation="h", name=name, legendgroup=key, showlegend=column == 1, width=0.6,
                marker={"color": color, "cornerradius": 4}, customdata=tidy(row[key] for row in own),
                hovertemplate="%{y}: %{customdata:.1%}<extra>" + name + "</extra>"), row=1, col=column)
    largest = max((row[key] or 0 for row in rows if row["model"] in ev.CANDIDATES for key in ("easier", "harder")), default=0)
    ticks = [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1]
    fig.update_xaxes(range=[-1.05 * largest or -1, 1.05 * largest or 1], tickvals=ticks,
                     ticktext=[f"{abs(tick):.0%}" for tick in ticks], zeroline=True, zerolinecolor=INK_2, zerolinewidth=1)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return describe(fig, "Rated easier or harder than the official rating", "The share of the runs of each official rating that "
                    "a model puts too low (left) or too high (right). Calling a hard run easy is the more dangerous mistake.",
                    300, test_set, barmode="overlay", margin={"t": 72})


def rating_name(k: int) -> str:
    """A rated class for the reader, or "All ratings" for -1."""
    return "All ratings" if k < 0 else mc.CLASS_NAMES[k].capitalize()


def direction_table(art: dict, test_set: str) -> dict:
    """List how often each model rates the runs of an official rating easier or harder, and how far off it is.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (confusion); uses candidates for the names.
        test_set: "out" or "in".

    Returns:
        A table (make_table) with one line per model and rating, and one per model for all of them.
    """
    within = {(row["model"], row.get("class", -1)): {"within_one": row["within_one"], "within_two": within_two_cell(row)}
              for row in (*match_rows(art), *match_by_class(art)) if row["runs"] == test_set}
    records = [row | {"who": plain_model_cell(art, row["model"]), "rated": {"text": rating_name(row["k"]), "sort": row["k"]}}
               | within[row["model"], row["k"]] for row in direction_rows(art, test_set)]
    return make_table("Rated easier or harder than the official rating, in numbers", "Rated easier, same rating and rated harder "
                      "add up to 100% in each line.",
                      [("Model", "who", "text"), ("Rating", "rated", "text"), ("Runs", "n", "count"),
                       ("Rated easier", "easier", "share"), ("Same rating", "right", "share"),
                       ("Rated harder", "harder", "share"), ("Within 1", "within_one", "share"),
                       ("Within 2", "within_two", "share")], records, test_set,
                      f"{MATCH_NOTE} {within_two_text(art, (test_set,))} Section 8 has the intervals of Same rating and Within "
                      "1, for all ratings together; Rated easier, Rated harder and Within 2 have none.")


def shared_misses_part(art: dict) -> dict:
    """Show at which resorts the ratings are harder or easier than the model expects from the terrain.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (group_bias); uses candidates for the recommended model, and
            model_data to name the groups without a resort name.

    Returns:
        A part (part) with a chart for the recommended candidate, a table of all resorts of the out-of-resort test, and the
        intraclass correlation of each candidate.
    """
    bias, model, areas = art["metrics"]["group_bias"], recommended_model(art), area_names(art)
    rows, name = [row for row in bias[model]["rows"] if row["mean_residual"] is not None], model_name(art, model)
    large = [row for row in rows if row["n"] >= BIAS_MIN_RUNS] or rows
    drawn = large if len(large) <= 2 * BIAS_BARS else [*large[:BIAS_BARS], *large[-BIAS_BARS:]]
    bars = [row | {"name": html.escape(areas.get(row["unit"], row["unit"]))} for row in reversed(drawn)]
    values, units = ([row[key] for row in bars] for key in ("mean_residual", "unit"))
    fig = go.Figure(go.Bar(
        x=tidy(values), y=units, orientation="h", width=0.6, showlegend=False,
        marker={"color": [SIDES[value > 0] for value in values], "cornerradius": 4},
        customdata=[[row["name"], row["n"], row["group_id"]] for row in bars],
        hovertemplate="%{customdata[0]}: %{customdata[1]} test runs<br>group %{customdata[2]}<br>rating less score %{x:+.2f} "
                      "classes<extra></extra>"))
    which = (f"The {BIAS_BARS} resorts at each end" if len(drawn) < len(large) else "Each bar is a resort")
    chart = describe(
        fig, f"Resorts that rate harder or easier than the model expects, {name}", f"{which}, with its number of test runs"
        + (f"; only those with {BIAS_MIN_RUNS} or more" if len(large) < len(rows) else "") + ". Right of 0 (red) the resort "
        "rates its runs harder than the model expects from their terrain, left of 0 (blue) easier. A tenth is a tenth of a "
        "class.",
        110 + 24 * len(drawn), margin={"t": 8},
        xaxis={"title": {"text": "Rating less score, mean of the resort (out-of-resort test)"},
               "zeroline": True, "zerolinecolor": INK_2, "zerolinewidth": 1},
        yaxis={"autorange": "reversed", "showgrid": False, "tickvals": units,
               "ticktext": [f"{row['name']} ({row['n']})" for row in bars]})
    by_unit = {}
    for candidate in ev.CANDIDATES:
        for row in bias[candidate]["rows"]:
            unit = row["unit"]
            by_unit.setdefault(unit, {"name": areas.get(unit, unit), "group": unit if unit in areas else None,
                                      "n": row["n"]})[candidate] = row["mean_residual"]
    return part(
        "What the misses of a resort have in common", chart,
        make_table("Every resort of the out-of-resort test", "Rating less score, as a mean over the test runs of the resort: "
                   "above 0 it rates harder than the model, below 0 easier. A mean of a few runs says little.",
                   [("Resort", "name", "text"), ("Group, if it has no name", "group", "text"), ("Runs", "n", "count"),
                    *((model_name(art, m), m, "change") for m in ev.CANDIDATES)],
                   sorted(by_unit.values(), key=lambda row: -(row[model] or 0)), note=area_note(art)),
        make_table("Share of the misses that belongs to the resort", "Intraclass correlation of rating less score: 0 means that "
                   "the misses have nothing to do with the resort, 1 that all runs of a resort are missed in the same way.",
                   [("Candidate", "who", "text"), ("Intraclass correlation", "icc", "number")],
                   [{"who": model_cell(art, m), "icc": bias[m]["icc"]} for m in ev.CANDIDATES]),
        text="A resort rates its runs against each other, so one resort's advanced run can be another's intermediate one. No "
             "model can know its way of rating at a resort it never saw. But what the misses of a resort have in common need not "
             "come from that: it can also be something about the resort that the predictors miss, such as coarse heights or a "
             "resort that is only half mapped. These figures cannot tell the two apart. Mind the signs: here and in the list "
             "above it is the rating less the score, while the bias in section 11 is the score less the rating, with the "
             "opposite sign.")


def conflict_table(art: dict, test_set: str) -> dict:
    """Compare the runs whose merged pieces disagree on the rating with the others.

    Args:
        art: The artifacts (load_artifacts). Needs segments (label_conflict).
        test_set: "out" or "in".

    Returns:
        A table (make_table) with two lines per model.
    """
    rows = art["segments"].query("test_set == @test_set and segment == 'label_conflict'")
    return make_table(
        "Runs whose pieces disagree on the rating", "Some runs were joined from pieces with different ratings, of which the "
        "hardest counts. If the models do worse on them, the rating is part of the reason.",
        [("Model", "who", "text"), ("Pieces disagree", "value", "text"), ("Runs", "n", "count"),
         ("Accuracy", "accuracy", "share"), ("Accuracy ratio", "ar", "number"), ("RPS", "rps", "score"),
         ("RMSE", "rmse_score", "number"), ("Bias", "bias", "change")],
        [row | {"who": model_cell(art, row["model"])} for row in rows.to_dict("records")], test_set,
        note=f"No figures for fewer than {mc.MIN_SEGMENT_RUNS} runs. Bias is the score less the rating.")


def merged_ratings_table(art: dict) -> dict:
    """Show whether the models can tell apart the ratings that were merged into one class.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (merge_check).

    Returns:
        A table (make_table) with one line per candidate and pair of ratings.
    """
    records = [{"who": model_cell(art, model), "pair": f"{harder} above {easier}", "auc": facts["auc"],
                "easier": facts[f"n_{easier}"], "harder": facts[f"n_{harder}"]}
               for model in ev.CANDIDATES for key, facts in art["metrics"]["merge_check"][model].items()
               for easier, harder in [key.split("_vs_")]]
    return make_table(
        "Ratings that were merged into one class", "How often a run with the harder of the two ratings gets the higher score, on "
        "the out-of-resort test: 50% is chance, 100% means that the model tells them apart although it was never told to.",
        [("Candidate", "who", "text"), ("Ratings", "pair", "text"), ("Right order", "auc", "share"),
         ("Runs with the easier one", "easier", "count"), ("Runs with the harder one", "harder", "count")], records)


def section_errors(art: dict) -> dict:
    """Section 12: where the models are wrong, in which direction, and what may be behind it.

    Args:
        art: The artifacts (load_artifacts). Uses difficulty_model_errors, metrics, segments and candidates.

    Returns:
        A section (make_section) with the parts of misses_part, the direction of the errors, shared_misses_part, and the
        doubtful and merged ratings. Gaps for what is missing.
    """
    parts, metrics = [misses_part(art)], art["metrics"]
    if metrics is None:
        parts.append(part("Direction of the misses",
                          gap(art, "metrics", "The direction of the misses and what those of a resort have in common")))
    else:
        parts += [part("Too easy or too hard?", *for_both(direction_chart, art), *for_both(direction_table, art), text=(
            f"{RATING_NOTE} The scale limits the direction of a miss: an easy run cannot be rated easier, an expert run cannot "
            "be rated harder. So compare the models with each other, not the ratings.")),
                  shared_misses_part(art)]
    doubtful = (for_both(conflict_table, art) if art["segments"] is not None else
                [gap(art, "segments", "The runs whose pieces disagree")])
    parts.append(part("Doubtful and merged ratings", *doubtful, *([] if metrics is None else [merged_ratings_table(art)])))
    return make_section(12, "Where the models are wrong, in which direction, and how much of it may be the rating's fault and "
                            "not the model's.", parts)


# ---------------------------------------------------------------- section 13: runs without a rating

def shift_part(art: dict) -> dict:
    """Show whether the runs without a rating are like those the models learned from.

    Args:
        art: The artifacts (load_artifacts). Uses development or metrics (covariate_shift_auc).

    Returns:
        A part (part) with one table, whose mark is a warning above MAX_SHIFT_AUC. Only a gap without both files.
    """
    heading = "Are these runs like the rated ones?"
    source = art["development"] or (art["metrics"] or {}).get("score_only")
    if source is None:
        return part(heading, gap(art, "development", "The comparison with the rated runs"))
    auc = source["covariate_shift_auc"]
    if auc is None:
        status, verdict, meaning = None, "could not be worked out", "How alike they are could not be worked out."
    elif auc > mc.MAX_SHIFT_AUC:
        status, verdict = "warning", "unlike the rated runs: treat the predictions with care"
        meaning = ("These runs differ from the rated ones, so their predictions are extrapolation: the models never learned from "
                   "runs quite like them.")
    else:
        status, verdict, meaning = "good", "similar enough to the rated runs", "These runs are similar to the rated ones."
    return part(
        heading, make_table(
            "Can these runs be told from the rated ones?", "A model tries to tell runs without a rating from rated ones by their "
            "predictors. 0.5 means that it can't, 1 that it always can.",
            [("Area under the curve", "auc", "number"), ("Limit", "limit", "number"), ("What it means", "verdict", "text")],
            [{"auc": cell(auc, "number") | {"status": status}, "limit": mc.MAX_SHIFT_AUC, "verdict": verdict}]),
        text=f"{meaning} Nobody knows whether their predictions are right, because there is no rating to compare them with.")


def unrated_rows(art: dict) -> list[dict]:
    """The predicted classes of the rated and unrated runs.

    Args:
        art: The artifacts, with metrics (score_only).

    Returns:
        One dict per candidate and kind of run: model, kind, name, n, shares (list of four), mean_score and psi (None for the
        development runs, the reference).
    """
    names = {"development": "Development runs (out of fold)", "unlabelled": "Unlabelled", "freeride": "Freeride"}
    facts = art["metrics"]["score_only"]
    return [{"model": model, "kind": kind, "name": names[kind], "n": facts["n"][kind], "shares": found["class_shares"],
             "mean_score": found["mean_score"], "psi": found.get("psi")}
            for model, by_kind in facts["candidates"].items() for kind, found in by_kind.items()]


def unrated_chart(art: dict) -> go.Figure:
    """Draw the predicted classes of the runs without a rating beside those of the development runs.

    Args:
        art: The artifacts (load_artifacts). Needs metrics (score_only).

    Returns:
        A figure with one chart per candidate and a stacked bar per kind of run.
    """
    rows = unrated_rows(art)
    fig = panels([model_name(art, model) for model in ev.CANDIDATES], shared_yaxes=True, horizontal_spacing=0.03)
    for (column, model), (k, name) in itertools.product(enumerate(ev.CANDIDATES, start=1), enumerate(mc.CLASS_NAMES)):
        own = [row for row in rows if row["model"] == model]
        fig.add_trace(go.Bar(
            x=tidy(row["shares"][k] for row in own), y=[row["name"].partition(" (")[0] for row in own], orientation="h",
            name=name.capitalize(), legendgroup=name, showlegend=column == 1,
            marker={"color": CLASS_COLORS[k], "line": {"color": SURFACE, "width": 2}},
            text=[f"{row['shares'][k]:.0%}" if row["shares"][k] >= 0.1 else "" for row in own], textposition="inside",
            insidetextanchor="middle", textangle=0, textfont={"color": SURFACE},
            hovertemplate="%{y}: %{x:.1%} called " + name + "<extra></extra>"), row=1, col=column)
    fig.update_xaxes(tickformat=".0%", range=[0, 1], tickvals=[0.25, 0.5, 0.75])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return describe(fig, "Predicted classes", "Each bar adds up to 100%. Freeride runs should come out harder than the others; "
                    "unlabelled runs can differ from the rated ones simply because they are other runs.", 260, barmode="stack",
                    bargap=0.35, margin={"t": 72})


def section_unrated(art: dict) -> dict:
    """Section 13: what the models say about the runs without a rating on the scale.

    Args:
        art: The artifacts (load_artifacts). Uses development, metrics (score_only) and candidates.

    Returns:
        A section (make_section) with shift_part and the predicted classes. Gaps for what is missing.
    """
    intro = ("Runs without a rating, and freeride runs, whose label is a kind of terrain and no step on the scale, were never "
             "used to fit or test a model. They only get a prediction, which is what the app will need.")
    heading = "What the models call them"
    if art["metrics"] is None:
        return make_section(13, intro, [shift_part(art), part(heading, gap(art, "metrics", "The predicted classes"))])
    records = [row | {"who": model_cell(art, row["model"]), "name": row["name"], "psi": psi_cell(row["psi"])}
               | {k: share for k, share in enumerate(row["shares"])} for row in unrated_rows(art)]
    return make_section(13, intro, [shift_part(art), part(heading, unrated_chart(art), make_table(
        "Predicted classes in numbers", "The share of the runs a candidate puts in each class. The PSI compares the scores with "
        "those of the development runs: under 0.10 alike, over 0.25 different.",
        [("Candidate", "who", "text"), ("Runs of", "name", "text"), ("Runs", "n", "count"),
         *((name.capitalize(), k, "share") for k, name in enumerate(mc.CLASS_NAMES)), ("Mean score", "mean_score", "number"),
         ("PSI", "psi", "number")], records))])


# ---------------------------------------------------------------- section 14: limits, definitions and provenance

def limits_part(art: dict) -> dict:
    """Say what the numbers on this page do not show.

    Args:
        art: The artifacts (load_artifacts). Uses cleaning, for the number of dropped runs.

    Returns:
        A part (part) with a numbered list and no figures.
    """
    dropped = "" if art["cleaning"] is None else f" ({art['cleaning']['status_counts'].get('dropped', 0):,} runs)"
    reasons = "; ".join(what for action, what in clean_dataset.RULES.values() if action == "drop")
    return part("What the numbers do not show", text="Read these before using a prediction.", points=[
        "The rating is each resort's own convention. A model learns the average convention, so even a perfect one would disagree "
        "with many ratings.",
        "The runs are lines and areas on OpenStreetMap, and the models rate both. The figures of run areas describe their ground "
        "and one way down, which need not be the way they are skied; where no way down was found, figures are missing. A run "
        "that is mapped and rated both ways counts twice in the training and in the results. The 3D page shows it once, as its "
        "line.",
        f"Runs dropped in cleaning{dropped} get no prediction. One of these is enough to drop a run: {reasons}. Section 2 counts "
        "them.",
        "Predictions for unrated and freeride runs are extrapolation: there is no rating to check them against, and those runs "
        "can differ from the rated ones; section 13 says how much.",
        "The local-context predictors use the terrain, but never the ratings, of all runs of a group, including those held out "
        "for the test. A resort must be mapped as a whole before its runs can be compared, and a prediction can change when runs "
        "are added.",
        "Only F5 guarantees that more steepness never lowers the expected difficulty, one such predictor at a time and before a "
        "temperature. Its rating can still become easier. The other families give no such guarantee.",
        "Snow, grooming on the day, moguls, ice and crowds are not in the data. The prediction is about the terrain.",
        "Tags for glades and grooming come from mappers; a run without the tag counts as not gladed or untagged.",
        "Development figures are slightly optimistic, because the predictors and the candidates were chosen on the same runs. "
        "Only test results are performance.",
        "The saved files of the baselines B1 and B2, and of the ordered logit, hold the ratings of the development runs they "
        "were fitted on, so they should not be shipped as they are."])


def definitions_part() -> dict:
    """Define every measure on the page.

    Returns:
        A part (part) with a table of the metrics (FORMULAS) and one of the other measures (MEASURES).
    """
    return part(
        "Definitions",
        make_table("Metrics", "y is the rated class (0 to 3), p_k the predicted probability of class k, s = Σ k·p_k the expected "
                   "score, and h the class with the highest probability. Means are over the runs.",
                   [("Metric", "name", "text"), ("Better", "better", "text"), ("Formula", "formula", "text")],
                   [{"name": name, "better": better or DASH, "formula": FORMULAS[metric]}
                    for metric, (name, _, better) in METRICS.items()]),
        make_table("Other measures", "What else the page uses.", [("Measure", "name", "text"), ("Definition", "text", "text")],
                   [{"name": name, "text": text} for name, text in MEASURES.items()]))


def provenance_part(art: dict) -> dict:
    """Say from what, with which settings and by which code the results were made.

    Args:
        art: The artifacts (load_artifacts). Uses candidates, development, metrics and dataset; what a missing one would
            say is a dash. Uses data_folder to name the input files.

    Returns:
        A part (part) with tables of the facts, the input files, the library versions and the openings of the test sets.
    """
    def place(path: str) -> str:
        """A file by its path from the data folder, or by its name alone if it lay elsewhere."""
        file, data_dir = Path(path), art["data_folder"].parent
        return str(file.relative_to(data_dir)) if file.is_relative_to(data_dir) else file.name

    frozen, development, metrics, dataset = (art[name] or {} for name in ("candidates", "development", "metrics", "dataset"))
    seeds = (development.get("splits") or {}).get("seeds", {})
    cleaning_seeds = ", ".join(f"{'test split' if name == 'test' else f'repeat {name[1:]}'} "
                               f"{seed}" for name, seed in seeds.items())
    bootstrap = metrics.get("bootstrap")
    facts = {
        "OpenStreetMap snapshot": dataset.get("input_snapshot"),
        "Candidates frozen": frozen.get("frozen_at"),
        "Git commit at the freeze": frozen.get("git_commit"),
        "Fingerprint of the candidates (md5)": frozen.get("candidates_md5"),
        "Fingerprint of the modelled runs (md5)": frozen.get("data_signature"),
        "Settings at the freeze (hash)": frozen.get("config_hash"),
        "Settings of the test results (hash)": metrics.get("config_hash"),
        "Settings now (hash)": mc.config_hash(),
        "Base seed": str(mc.SEED),
        "Seeds of the splits": cleaning_seeds or None,
        "Bootstrap": bootstrap and f"{bootstrap['draws']:,} draws; seeds " + ", ".join(
            f"{TEST_SETS[name].lower()} {seed}" for name, seed in bootstrap["seeds"].items()),
        "Training finished": development.get("finished"), "Evaluation finished": metrics.get("finished")}
    inputs = {name: found for source in (dataset, development, metrics) for name, found in source.get("inputs", {}).items()}
    md5 = frozen.get("candidates_md5")                          # without it nobody can tell whose an opening was
    openings = [opening | {"mine": None if md5 is None else opening["candidates_md5"] == md5}
                for opening in frozen.get("openings", [])]
    missing = [gap(art, name, what) for name, what in (
        ("candidates", "The freeze"), ("development", "Seeds and library versions"), ("metrics", "The test evaluation"),
        ("dataset", "The OpenStreetMap snapshot"))
               if art[name] is None]
    items = [
        make_table("Facts of this run", "Two runs with the same fingerprints and hashes used the same data, settings and models.",
                   [("What", "what", "text"), ("Value", "value", "text")],
                   [{"what": what, "value": value} for what, value in facts.items()]),
        make_table("Input files", "Each file by its place in the data folder (by its name alone if it lay elsewhere), with its "
                   "size and time of last change (UTC) as recorded when it was read.",
                   [("Input", "name", "text"), ("File", "path", "text"),
                    ("Size, MB", "size", "number"), ("Changed", "changed", "text")],
                   [{"name": name, "path": place(found["path"]), "size": found["size"] / 1e6,
                     "changed": pd.Timestamp(found["mtime_ns"], unit="ns").strftime("%Y-%m-%d %H:%M:%S")}
                    for name, found in inputs.items()]),
        make_table("Library versions", "The versions the models were trained with; load the saved models with these.",
                   [("Library", "name", "text"), ("Version", "version", "text")],
                   [{"name": name, "version": version} for name, version in development.get("versions", {}).items()])]
    if openings:
        items.append(make_table("Openings of the test sets", "Every look at the test sets, for these candidates or earlier ones. "
                                "Only the first was blind.",
                                [("Opened", "opened_at", "text"), ("Predictions saved", "completed_at", "text"),
                                 ("Of the present candidates", "mine", "yes_no")], openings))
    looks = "" if art["quick"] or art["candidates"] is None else f" {opening_words(frozen, art['metrics'], quick=False)}."
    later = "" if not (frozen and metrics) or metrics["config_hash"] == frozen["config_hash"] else (
        " The test results were worked out with other settings than those of the freeze. After the test only settings of the "
        "analyses may differ: one that changes a prediction stops evaluate_models.py.")
    return part("Where the numbers come from", *missing, *items, text=(
        "All results were made by the scripts in difficulty_model/ and can be made again from the same files, settings and seeds."
        + looks + later))


def section_provenance(art: dict) -> dict:
    """Section 14: what the numbers do not show, how each is defined, and where they come from.

    Args:
        art: The artifacts (load_artifacts). Uses cleaning, candidates, development, metrics and dataset.

    Returns:
        A section (make_section) with the parts of limits_part, definitions_part and provenance_part.
    """
    return make_section(14, "What to know before using the numbers, how each of them is worked out, and which data, settings and "
                            "code they come from.", [limits_part(art), definitions_part(), provenance_part(art)])


SECTIONS = (section_summary, section_data, section_bands, section_variables, section_transforms, section_development,
            section_candidates, section_test_results, section_calibration, section_comparison, section_stability, section_errors,
            section_unrated, section_provenance)        # one function per entry of SECTION_TITLES, in the same order


# ---------------------------------------------------------------- the page

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="rules-hash" content="{{ meta.rules_hash }}">
<title>{{ meta.title }}</title>
<style>
{{ page_css }}
.layout { display: grid; grid-template-columns: 230px minmax(0, 1fr); max-width: 1440px; margin: 0 auto; }
nav.sections { position: sticky; top: 0; align-self: start; max-height: 100vh; overflow-y: auto; padding: 28px 12px 28px 24px;
  font-size: 14px; }
nav.sections a { display: block; padding: 5px 10px; border-radius: 6px; color: var(--ink-2); text-decoration: none; }
nav.sections a:hover, nav.sections a:focus-visible { background: var(--surface); color: var(--ink); }
nav.sections a[aria-current] { background: var(--surface); color: var(--ink); font-weight: 600;
  box-shadow: inset 3px 0 0 var(--ink); }
main { padding: 28px 24px 80px; min-width: 0; }
.top { margin-bottom: 20px; }
.fold { padding: 2px 10px; border: 1px solid var(--border); border-radius: 6px; background: var(--surface); color: var(--ink-2);
  font-size: 13px; white-space: nowrap; cursor: pointer; }
.fold::before { content: "\\2212\\00a0"; }
.fold[aria-expanded="false"]::before { content: "+\\00a0"; }
section { padding-bottom: 56px; border-top: 1px solid var(--axis); }
section:has(.fold[aria-expanded="false"]) { padding-bottom: 8px; }
.head { display: flex; flex-wrap: wrap; gap: 4px 16px; align-items: baseline; padding: 12px 0 6px; }
.head h2 { margin-right: auto; }
.made { color: var(--ink-2); font-size: 13px; white-space: nowrap; }
.gap { color: var(--ink-2); font-style: italic; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; margin: 12px 0 20px; }
.candidate-card, .baseline-card { padding: 14px 16px; background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; }
.candidate-card h3, .baseline-card h3 { margin: 0; font-size: 15px; }
.cards table { margin-top: 6px; }
.cards th, .cards td { position: static; padding: 5px 0 5px 10px; }
.cards th:first-child, .cards td:first-child { padding-left: 0; }
{{ table_css }}
.pills { display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: center; margin: 12px 0 16px; padding: 8px 0; border: 0;
  min-width: 0; background: var(--page); }
.pills legend { float: left; padding: 0; margin-right: 4px; }
.pills label { padding: 5px 14px; border: 1px solid var(--axis); border-radius: 16px; cursor: pointer; color: var(--ink-2); }
.pills label:has(:checked) { background: var(--ink); border-color: var(--ink); color: var(--surface); }
.pills label:has(:focus-visible) { outline: 2px solid var(--ink); outline-offset: 2px; }
.pills input { position: absolute; opacity: 0; pointer-events: none; }
.pills select { font: inherit; color: var(--ink); background: var(--surface); padding: 5px 10px; max-width: 100%;
  border: 1px solid var(--axis); border-radius: 6px; }
.switch { position: sticky; top: 0; z-index: 5; }
.plot { overflow-x: auto; }
.plot > div { min-width: 640px; }
@media (max-width: 1000px) { .layout { display: block; }
  nav.sections { position: static; max-height: none; padding: 16px 16px 0; columns: 2; }
  main { padding: 20px 16px 60px; } }
@media print { nav.sections, .made, .fold, .pills, .wider, .frame::after { display: none; } .layout { display: block; }
  .scroll { max-height: none; } }
</style>
<script>
{{ theme_js }}
</script>
<script>{{ plotly }}</script>
<script>
// Figures come in the colours of the light theme. They are drawn when they come near the screen, in the colours of the theme.
{{ themed_js }}
const drawn = new Set(), waiting = new Map();
const plot = Plotly.react;
function draw(id) {
  const figure = waiting.get(id);
  drawn.add(id);
  plot(id, themed(figure.data), themed(figure.layout), figure.config); }
const near = new IntersectionObserver(entries => entries.forEach(entry => {
  if (entry.isIntersecting && !drawn.has(entry.target.id)) draw(entry.target.id); }), { rootMargin: "800px" });
Plotly.newPlot = (id, data, layout, config) => {
  waiting.set(id, { data, layout, config }); near.observe(document.getElementById(id)); };
</script>
</head>
<body>
""" + TABLE_MACROS + """\
{% macro set_of(item) %}{% if item.test_set %} data-test-set="{{ item.test_set }}"
{%- if item.test_set != "out" %} hidden{% endif %}{% endif %}{% endmacro %}
{% macro chooser(item) %}<fieldset class="pills chooser"><legend class="small">{{ item.choice }}:</legend>
{% if item.options | length > max_tabs %}<select autocomplete="off" aria-label="{{ item.choice }}">
{% for option in item.options %}<option value="{{ loop.index0 }}">{{ option.name }}</option>
{% endfor %}</select>
{% else %}
{% for option in item.options %}<label><input autocomplete="off" type="radio" name="{{ item.id }}" value="{{ loop.index0 }}"
{%- if loop.first %} checked{% endif %}>{{ option.name }}</label>
{% endfor %}
{% endif %}</fieldset>{% endmacro %}
{% macro blocks_of(blocks) %}
{% for item in blocks %}
{% if item.options %}<div class="choice">{{ chooser(item) }}
{% for option in item.options %}<div data-option="{{ loop.index0 }}"{% if not loop.first %} hidden{% endif %}>
{{ blocks_of(option.blocks) }}</div>
{% endfor %}</div>
{% elif item.gap %}<div class="box gap"{{ set_of(item) }}>{{ item.gap }}</div>
{% else %}<div class="box"{{ set_of(item) }}>
<h4>{{ item.title }}{% if item.test_set %}<span class="badge">{{ test_sets[item.test_set] }}</span>{% endif %}</h4>
<p class="how">How to read this: {{ item.how }}</p>
{% if item.html %}<div class="plot"><div style="min-height: {{ item.height }}px">{{ item.html }}</div></div>
{% else %}{{ table_of(item) }}{% endif %}
{% if item.note %}<p class="note">{{ item.note }}</p>{% endif %}</div>
{% endif %}
{% endfor %}
{% endmacro %}
{{ bar }}
<div class="layout">
<nav class="sections" aria-label="Sections">
{% for section in sections %}<a href="#{{ section.id }}">{{ section.number }}. {{ section.title }}</a>
{% endfor %}</nav>
<main>
<div class="top"><h1>{{ meta.title }}</h1>
<div class="small">{{ meta.freeze }}</div>
<div class="small">{{ meta.subtitle }}</div></div>
{% for section in sections %}
<section id="{{ section.id }}">
<div class="head"><h2 id="{{ section.id }}-title">{{ section.number }}. {{ section.title }}</h2>
{% if section.made %}<a class="made" id="{{ section.id }}-made" href="{{ section.made }}"
 aria-labelledby="{{ section.id }}-made {{ section.id }}-title">How this was made</a>
{% endif %}
<button type="button" class="fold" id="{{ section.id }}-fold" aria-expanded="true" aria-controls="{{ section.id }}-body"
 aria-labelledby="{{ section.id }}-fold {{ section.id }}-title">Collapse</button></div>
<div id="{{ section.id }}-body">
<p>{{ section.intro }}</p>
{% for banner in section.banners %}
<div class="banner" role="note"><p><strong>&#9888; {{ banner.title }}.</strong> {{ banner.text }}</p></div>
{% endfor %}
{% if section.recommendation %}<h3>Recommended model</h3><p>{{ section.recommendation }}</p>{% endif %}
{% if section.cards %}<h3>Candidates and baselines on the test runs</h3><p class="how">{{ section.cards_how }}</p>
<div class="cards">
{% for card in section.cards %}<div class="{{ card.kind }}-card">
<h3><span class="chip {{ card.model }}"></span>{{ card.label }}
{%- if card.recommended %}<span class="badge">recommended</span>{% endif %}</h3>
<div class="small">{{ card.family }}{% if card.n_predictors is not none %}, predictors: {{ card.n_predictors }}{% endif %}</div>
{% if card.rows %}<table><thead><tr><th scope="col">Metric</th>
{% for name in test_sets.values() %}<th scope="col" class="numeric">{{ name }}</th>{% endfor %}</tr></thead><tbody>
{% for row in card.rows %}<tr><td>{{ row.label }}&nbsp;{{ {"higher": "↑", "lower": "↓"}.get(row.better, "") }}</td>
{% for test_set in test_sets %}<td class="numeric">{{ shown(row[test_set]) }}</td>{% endfor %}</tr>
{% endfor %}</tbody></table>{% else %}<p class="gap">{{ card.empty }}</p>{% endif %}</div>
{% endfor %}</div>{% endif %}
{% if section.caveats %}<h3>What to keep in mind</h3>
<ol>{% for caveat in section.caveats %}<li><p>{{ caveat }}</p></li>{% endfor %}</ol>{% endif %}
{% if section.switch %}<fieldset class="pills switch"><legend class="small">Test runs:</legend>
{% for key, name in test_sets.items() %}<label><input autocomplete="off" type="radio" name="{{ section.id }}-set"
 value="{{ key }}"
{%- if loop.first %} checked{% endif %}>{{ name }}</label>{% endfor %}</fieldset>{% endif %}
{% for part in section.parts %}
{% if part.heading %}<h3>{{ part.heading }}</h3>{% endif %}
{% if part.text %}<p>{{ part.text }}</p>{% endif %}
{% if part.points %}<ol>{% for point in part.points %}<li><p>{{ point }}</p></li>{% endfor %}</ol>{% endif %}
{{ blocks_of(part.blocks) }}
{% endfor %}
</div></section>
{% endfor %}
</main></div>
<script>
document.addEventListener("themechange", () => drawn.forEach(draw));
const onPage = figure => figure.offsetParent !== null;       // false inside a block that is hidden
addEventListener("beforeprint", () => waiting.forEach((figure, id) => {
  if (!drawn.has(id) && onPage(document.getElementById(id))) draw(id); }));
const show = (blocks, wanted) => {
  blocks.forEach(block => { block.hidden = !wanted(block); });
  blocks.forEach(block => block.querySelectorAll(".js-plotly-plot").forEach(figure => {
    if (onPage(figure)) Plotly.Plots.resize(figure); })); };
// A section can be folded, and opens again when it is picked from the list, which marks the section a quarter down the screen.
const fold = (button, open) => {
  button.setAttribute("aria-expanded", open);
  button.textContent = open ? "Collapse" : "Expand";
  show([document.getElementById(button.getAttribute("aria-controls"))], () => open); };
document.querySelectorAll(".fold").forEach(button => button.onclick = () =>
  fold(button, button.getAttribute("aria-expanded") === "false"));
const links = new Map([...document.querySelectorAll('nav[aria-label="Sections"] a')].map(link => [link.hash.slice(1), link]));
links.forEach((link, id) => link.onclick = () => fold(document.getElementById(id + "-fold"), true));
const inView = new IntersectionObserver(entries => entries.forEach(entry => {
  if (!entry.isIntersecting) return;
  links.forEach(link => link.removeAttribute("aria-current"));
  links.get(entry.target.id).setAttribute("aria-current", "location"); }), { rootMargin: "-25% 0px -75% 0px" });
links.forEach((link, id) => inView.observe(document.getElementById(id)));
document.querySelectorAll(".switch input").forEach(input => input.onchange = () =>
  show(input.closest("section").querySelectorAll("[data-test-set]"), block => block.dataset.testSet === input.value));
document.querySelectorAll(".chooser").forEach(chooser => chooser.onchange = event =>
  show(chooser.parentElement.querySelectorAll(":scope > [data-option]"), block => block.dataset.option === event.target.value));
{{ table_js }}
</script>
</body></html>
"""


def page_meta(art: dict) -> dict:
    """What the page says about itself.

    Args:
        art: The artifacts.

    Returns:
        A dict with rules_hash, title, freeze (freeze_line) and subtitle (when the page was built, and from which
        OSM snapshot).
    """
    facts = [f"built {now_iso()[:16].replace('T', ' ')} UTC"]
    if art["dataset"]:
        facts.append(f"OpenStreetMap as of {art['dataset']['input_snapshot'][:10]}")
    title = "Run difficulty model" + (" (smoke test)" if art["quick"] else "")
    return {"rules_hash": rules_hash(art), "title": title, "subtitle": ", ".join(facts),
            "freeze": freeze_line(art["candidates"], art["metrics"], art["quick"])}


def render(sections: list[dict], meta: dict) -> str:
    """Write the page.

    Args:
        sections: The sections in page order (section_<name>). title, intro, figures and tables are enough;
            without parts, the figures come first and then the tables.
        meta: What the page says about itself (page_meta).

    Returns:
        The HTML of the whole page, plotly library included.
    """
    numbers = itertools.count(1)

    def block(item: go.Figure | dict) -> dict:
        """A figure, table, gap or choice as the template wants it."""
        if not isinstance(item, go.Figure):
            return item if "options" not in item else item | {"id": f"choice-{next(numbers)}", "options": [
                option | {"blocks": [block(inner) for inner in option["items"]]} for option in item["options"]]}
        drawing = item.to_html(full_html=False, include_plotlyjs=False, div_id=f"figure-{next(numbers)}", config=PLOT_CONFIG)
        return {"title": "", "how": "", "height": item.layout.height or 400, "html": Markup(drawing)} | (item.layout.meta or {})

    def has_test_set(item: go.Figure | dict) -> bool:
        """Whether a figure, table or gap is about one of the two test sets."""
        return bool(((item.layout.meta or {}) if isinstance(item, go.Figure) else item).get("test_set"))

    def prepared(section: dict) -> dict:
        """A section with its number, its blocks, whether it needs a switch, and the address of its process page, if any."""
        parts = [step | {"blocks": [block(item) for item in step["items"]]}
                 for step in section.get("parts") or [part("", *section["figures"], *section["tables"])]]
        number = SECTION_TITLES.index(section["title"]) + 1 if section["title"] in SECTION_TITLES else len(SECTION_TITLES) + 1
        made = PROCESS_LINKS.get(section["title"])
        return section | {"parts": parts, "number": number, "id": f"section-{number}",
                          "made": made and f"{PAGES['process'][0]}#{made}",
                          "switch": any(has_test_set(item) for step in parts for item in all_items(step["items"]))}

    template = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True).from_string(PAGE)
    return template.render(
        sections=[prepared(section) for section in sections], meta=meta, test_sets=TEST_SETS, max_tabs=MAX_TABS,
        page_css=Markup(PAGE_CSS), theme_js=Markup(THEME_JS), bar=Markup(top_bar("dashboard")),
        table_css=Markup(TABLE_CSS), table_js=Markup(TABLE_JS), themed_js=Markup(THEMED_JS), plotly=Markup(get_plotlyjs()))


def has_nan(fig: go.Figure) -> bool:
    """Tell whether a figure holds a value that is not a number, which the page would leave out or print as "nan".

    The JSON of a figure can't tell: a NaN in a list is written as null there, like a gap that is meant, and an array is packed.

    Args:
        fig: The figure. Its template is not looked at.

    Returns:
        True for a NaN or an infinite value, in a list or an array, and for a text that holds one written out (NAN_TEXT). The
        words "nan" and "inf." inside a text are none, because they can be part of a name. A value that is None is a gap and
        no problem.
    """
    def broken(value: object) -> bool:
        """The same for one value, or for all that a list, an array or a dict holds."""
        if isinstance(value, dict) and "bdata" in value:            # how plotly packs an array
            value = np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
        if isinstance(value, (np.ndarray, np.generic)):
            value = value.tolist()
        if isinstance(value, dict):
            return any(map(broken, value.values()))
        if isinstance(value, (list, tuple)):
            return any(map(broken, value))
        if isinstance(value, str):
            return NAN_TEXT.search(value) is not None
        return isinstance(value, float) and not math.isfinite(value)

    drawn = fig.to_plotly_json()
    return broken(drawn["data"]) or broken({key: value for key, value in drawn["layout"].items() if key != "template"})


def page_problems(page: str, sections: list[dict]) -> list[str]:
    """Check the page before it is written.

    Args:
        page: Its HTML.
        sections: The sections it shows.

    Returns:
        Failure messages (empty if all is well).
    """
    fails, size = [], len(page.encode()) / 1e6
    if size > MAX_PAGE_MB:
        fails.append(f"the page has {size:.1f} MB, more than {MAX_PAGE_MB} MB")
    for section in sections:
        for item in (*section["figures"], *section["tables"]):
            texts = (item.layout.meta or {}) if isinstance(item, go.Figure) else item
            where = f"{section['title']}, {texts.get('title') or 'a figure'}"
            if not texts.get("title"):
                fails.append(f"{where}: it has no title, so it was not finished with describe")
            elif not texts.get("how"):
                fails.append(f"{where}: nothing says how to read it")
            if isinstance(item, go.Figure):
                longest = max((len(trace.x) for trace in item.data if getattr(trace, "x", None) is not None), default=0)
                if longest > MAX_POINTS:
                    fails.append(f"{where}: a trace has {longest:,} points, more than {MAX_POINTS:,}")
                if has_nan(item):
                    fails.append(f"{where}: a value is not a number")
    return fails


def print_summary(art: dict) -> None:
    """Print what the top of the page says, and which files are missing or outdated.

    Args:
        art: The artifacts (load_artifacts). Any of them may be None.
    """
    for banner in banners(art):
        print(f"WARNING: {banner['title']}. {banner['text']}")
    if art["candidates"]:
        print(recommendation(art))
        for card in model_cards(art):
            print(f"{card['label']}, predictors: {cell(card['n_predictors'], 'count')['text']}")
            for row in card["rows"]:
                results = [f"{name} {row[test_set]['text']:>7} ({row[test_set]['detail'] or DASH})"
                           for test_set, name in TEST_SETS.items()]
                print(f"  {row['label']:<28}{'   '.join(results)}")
    for name in ARTIFACTS:
        if art[name] is None:
            print(f"not available: {missing_text(art, name)}")


def main(argv: list[str] | None = None) -> None:
    """Build the page from the command line (options in the module docstring).

    Args:
        argv: The command-line arguments; None takes those of the process.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="build the page even if it is up to date")
    ap.add_argument("--report", action="store_true", help="print the main results; write nothing")
    ap.add_argument("--quick", action="store_true", help="show the results of the --quick runs of the other scripts")
    args = ap.parse_args(argv)
    setup_logging()

    folder = mc.model_dir(args.data_dir.resolve(), args.quick)
    art = load_artifacts(folder)
    if art["candidates"] is None and art["development"] is None:
        sys.exit(f"No trained models in {folder}. Run {command(art, 'train_models.py')} first.")
    if args.report:
        print_summary(art)
        return
    path = folder / OUTPUT_NAME
    if not args.force and stored_hash(path) == rules_hash(art):
        log.info("%s is up to date (use --force to build it again)", path)
        return
    for name in ARTIFACTS:
        if art[name] is None:
            log.warning("parts of the page say \"not available\": %s", missing_text(art, name))

    sections = [build(art) for build in SECTIONS]
    page = render(sections, page_meta(art))
    ev.stop_on_failures(page_problems(page, sections))
    tmp = tmp_path(path)
    tmp.write_text(page, encoding="utf-8")
    finish(tmp, path)


if __name__ == "__main__":
    main()
