"""Every setting of the run difficulty model: seeds, target classes, predictor lists, limits.

The other modules and scripts of this package read their constants from here, so a change to
a setting is made once and noticed everywhere: config_hash() covers every upper-case constant
in this file, and the scripts store it in their manifests to tell whether results are current.

Constants must be plain Python values (numbers, text, None, and lists, tuples, sets or dicts
of them), because the hash is taken from their JSON form.

Typical usage example:

    import model_config as mc
    label, action = mc.normalize_label("Intermediate ")    # ("intermediate", "repaired")
    y = mc.TARGET_MAP[label]                               # 1
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- seeds and budgets

SEED = 20261223             # base random seed; also the first seed tried for the test split
CV_SEEDS = (101, 202, 303)  # first seed tried for each repeat of the development folds
N_FOLDS = 5                 # folds per repeat; the out-of-resort test set is one fold of such a split
BOOTSTRAP_DRAWS = 1000      # bootstrap draws (of whole groups) behind every 95% interval
JOBS = 10                   # default number of parallel threads (--jobs)

# ---------------------------------------------------------------- target

CLASS_NAMES = ("easy", "intermediate", "advanced", "expert")  # the four target classes; position = y
TARGET_MAP = {"novice": 0, "easy": 0, "intermediate": 1, "advanced": 2, "expert": 3, "extreme": 3}  # OSM label -> y
TARGET6_ORDER = ("novice", "easy", "intermediate", "advanced", "expert", "extreme")  # easiest first; position = y6
SCORE_ONLY_LABELS = ("freeride",)       # real labels off the scale: runs are scored, never fitted or tested
LABEL_KEY_PATTERN = r"difficulty|colou?r|symbol"  # tag keys that give the rating away; never a predictor
LIFECYCLE_PREFIXES = ("abandoned", "disused", "proposed", "razed", "removed")  # tag prefixes of runs that aren't in use

# ---------------------------------------------------------------- OSM tags, shape and place

# Used by build_dataset.py.
NO_VALUES = ("no", "false", "0")        # tag values that mean the tag does not apply
GROOMING_TYPES = ("classic", "mogul", "backcountry")    # piste:grooming values grooming_cat keeps; any other is "other"
CLOSED_LOOP_GAP_M = 20      # a run whose ends are closer than this ...
CLOSED_LOOP_RATIO = 2       # ... and which is at least this many times longer than that is a loop: no sinuosity
CANADA_DATUM = "CGVD2013"   # height datum used in Canada only
CANADA_MIN_LAT = 49.01      # a run north of this and ...
CANADA_MIN_LON = -128       # ... east of this (so not in Alaska) is in Canada, whatever its datum

# ---------------------------------------------------------------- checks of the built dataset

SHARE_SLACK_PCT = 0.15      # a share may pass 0 or 100 by this much: forest_total_pct adds two rounded shares
BAND_GAP_MEDIAN_PCT = 0.05  # the bands worked out from the samples must match the pipeline's: median gap under this ...
BAND_GAP_PCT = 2            # ... and a gap of more points than this ...
BAND_GAP_SHARE = 0.01       # ... in less than this share of the run lines, and of each kind of run area by itself

# ---------------------------------------------------------------- run rules

VERY_SHORT_M = 50           # runs shorter than this are flagged very_short (kept)
FLAT_VERTICAL_M = 5         # runs with less vertical than this are flagged flat (kept)
MIN_SLOPE_SAMPLES = 5       # runs with fewer slope samples are dropped: too few points to describe the slope
SHORT_M = 100               # runs from VERY_SHORT_M up to this are flagged short (kept)
VERY_LONG_M = 5000          # runs longer than this are flagged very_long (kept)
MAX_MEDIAN_SLOPE_DEG = 55   # runs steeper than this over half their length are dropped: cliffs or wrong heights
DUPLICATE_GAP_M = 5         # a run is a duplicate when it lies this close to a longer one of its group ...
DUPLICATE_GAP_SHARE = 0.25  # ... or, if that is less, within this share of its own length ...
DUPLICATE_OVERLAP_SHARE = 0.9   # ... for at least this share of its length
GAP_PREDICTORS = ("steepest_50m_deg", "sinuosity", "fall_line_ratio")   # may be missing on modelled runs, as block G may

# ---------------------------------------------------------------- splits

FOLD_SHARE_RANGE = (0.15, 0.25)     # every fold must hold a share of the rows in this range
MAX_CLASS_GAP = 0.05        # each class's share of a fold may differ by this much from its share of all rows
MIN_FOLD_CLASS_ROWS = 50    # every development fold must hold this many rows of each class
MAX_SPLIT_TRIES = 50        # seeds tried for one split into folds before giving up
IN_RESORT_SHARE = 0.15      # share of the trails outside the out-of-resort test set held out as the in-resort one
AREA_LINK_M = 50            # a run area and a run line are on the same ground when this much of the line is inside the area ...
AREA_LINK_SHARE = 0.5       # ... or, if that is less, this share of the line or of the area's longer side; and two areas are
                            # when they share this much of the smaller one

# ---------------------------------------------------------------- groups of runs

GROUP_LINK_M = 2000         # runs with a start, middle or end point this close belong to one group
NAME_LINK_M = 25_000        # runs of one resort name belong to one group when they have points this close
MAX_GROUP_SHARE = 0.05      # a group holding more than this share of all runs is rebuilt with links of GROUP_LINK_M / 2
MIN_GROUP_RUNS = 8          # groups with fewer runs get no local-context values (block G), only ctx_missing
IQR_PER_SD = 1.349          # interquartile range of a normal distribution in standard deviations (slope_p90_grp_z)
GROUP_Z_LIMIT = 4           # slope_p90_grp_z is clipped to plus or minus this

# ---------------------------------------------------------------- figures from the slope samples

# Used by sample_features.py. The first six name the columns they fill, which block C lists too.
SLOPE_PERCENTILES = (50, 75, 95, 99)    # slope_p<N>_deg: percentiles of the ground slope (elevation.py writes p90)
ALONG_PERCENTILES = (50, 90)            # along_p<N>_deg: percentiles of the slope along the run
STEEPEST_WINDOWS_M = (50, 100, 200)     # steepest_<W>m_deg: mean slope of the steepest stretch this long
STEEPEST_ALONG_WINDOWS_M = (100,)       # steepest_<W>m_along_deg: the same for the slope along the run
LONGEST_OVER_DEG = (25, 30)             # longest_over_<X>_m: longest stretch at least this steep
LENGTH_OVER_DEG = (30,)                 # len_over_<X>_m: total length at least this steep
WINDOW_MAX_SPACING_M = {50: 10}         # window -> widest sample spacing it is measured on; windows not here: any
BRIDGE_M = 5                            # a gentler dip shorter than this does not end a steep stretch
FLAT_SLOPE_DEG = 5                      # flat_pct: ground slope under this
UPHILL_ALONG_DEG = -2                   # uphill_pct: slope along the run under this (negative = climbing)
TRAVERSE_SLOPE_DEG = 15                 # traverse_pct: ground at least this steep ...
TRAVERSE_ALONG_DEG = 5                  # ... crossed with a slope along the run under this, up or down

# ---------------------------------------------------------------- predictors

# "Share of length" stands for a run line. Of a run area, a slope_ column is a share of its ground, and an along_ column one
# of its path down (or of its ground too, where it has no path).
RANGE_BAND_COLUMNS = [f"{kind}_{band}_pct" for kind in ("slope", "along")   # share of length in each steepness band
                      for band in ("10_20", "20_30", "30_40", "40_50", "50_90")]
OVER_BAND_COLUMNS = [f"{kind}_over_{deg}_pct" for kind in ("slope", "along")  # share of length at or above each angle
                     for deg in (20, 30, 40)]
SURROUNDING_TYPES = ("forest", "scrub", "grassland", "rock", "glacier", "wetland", "terrain_park", "cliff",
                     "water")  # run_features types with an inside and a near share (ski_area is left out)
NAME_KEYWORDS = {  # flag -> words that set it when one is a whole word of the run's name (case ignored)
    "name_glade": ("glade", "glades", "trees", "woods"),
    "name_chute": ("chute", "couloir", "gully", "bowl", "cliff", "face", "headwall"),
    "name_easy": ("bunny", "magic", "carpet", "learning", "beginner", "school", "easy", "meadow"),
    "name_way": ("way", "road", "traverse", "catwalk", "runout", "connector", "access"),
    "name_park": ("park", "pipe"),
}

# Candidate predictors by block. A model may use blocks A-J only; X1 and X2 are diagnostics.
BLOCKS: dict[str, list[str]] = {
    # Slope summary.
    "A": ["slope_mean_deg", "slope_p90_deg", "slope_max_deg", "cross_p90_deg", "max_grade_pct", "p90_grade_pct",
          "avg_grade_pct"],
    # Steepness bands: the pipeline's sixteen columns and four derived ones.
    "B": RANGE_BAND_COLUMNS + OVER_BAND_COLUMNS + ["slope_0_10_pct", "slope_over_10_pct", "along_under_10_pct",
                                                   "along_over_10_pct"],
    # From the per-metre samples, weighted by length.
    "C": ["slope_p50_deg", "slope_p75_deg", "slope_p95_deg", "slope_p99_deg", "slope_sd_deg",
          "along_p50_deg", "along_p90_deg", "fall_line_ratio", "traverse_pct", "flat_pct", "uphill_pct",
          "steepest_50m_deg", "steepest_100m_deg", "steepest_200m_deg", "steepest_100m_along_deg",
          "longest_over_25_m", "longest_over_30_m", "len_over_30_m", "cross_mean_abs_deg"],
    # Size and shape.
    "D": ["length_m", "vertical_m", "descent_m", "ascent_share", "sinuosity", "n_parts"],
    # Surroundings.
    "E": [f"{name}_{role}_pct" for name in SURROUNDING_TYPES for role in ("inside", "near")]
         + ["lift_near_pct", "other_run_near_pct", "road_path_near_pct", "unmapped_pct", "forest_total_pct"],
    # OSM tags (used only if they improve the models).
    "F": ["gladed", "grooming_cat", "lit", "oneway", "is_road"],
    # Local context: the group, then the run within its group (used only if they improve the models).
    "G": ["grp_n_runs", "grp_vertical_m", "grp_slope_p90_median", "grp_slope_p90_iqr",
          "slope_p90_grp_rank", "slope_p90_grp_z", "steepest_100m_grp_rank", "length_grp_rank", "vertical_grp_rank",
          "ele_top_rel", "ctx_missing"],
    # Measurement quality.
    "H": ["dem_coarse"],
    # Aspect.
    "I": ["northness", "eastness", "aspect_spread"],
    # Whether the run is mapped as an area, 1, or as a line, 0 (used only if it improves the models).
    "J": ["is_area"],
    # Diagnostics only: geography and name keywords.
    "X1": ["lat", "lon", "country"],
    "X2": list(NAME_KEYWORDS),
}
ALLOWLIST = [c for block, columns in BLOCKS.items() if not block.startswith("X") for c in columns]  # models use only these
PATH_PREDICTORS = ("steepest_50m_deg", "steepest_100m_deg", "steepest_200m_deg", "steepest_100m_along_deg",
                   "longest_over_25_m", "longest_over_30_m", "len_over_30_m", "descent_m", "ascent_share",
                   "sinuosity")     # missing for a run area whose path down gets stuck: they need one way from top to bottom
LINEAR_EXCLUDE = RANGE_BAND_COLUMNS + ["slope_0_10_pct", "along_under_10_pct"]  # linear models use the "over" shares
NEVER_COLUMNS = {"name", "resort", "lat", "lon", "country", "feature_id", "osm_key", "group_id", "merge_conflicts",
                 "merged_ids", "merged_count", "y", "y6", "difficulty_raw", "drop_m", "ele_start", "ele_end",
                 "heading_reversed", "ascent_m", "descent_drawn_m", "avg_grade_drawn_pct", "elevation_flags",
                 "drawn_uphill"}  # identifiers, labels, and what depends on drawing direction or the order of the parts
MONOTONE_UP = (  # steepness predictors: more of one never lowers the expected difficulty in F5 (before a temperature); the
                 # rating can still become easier
    [c for c in BLOCKS["A"] if c != "cross_p90_deg"]
    + [c for c in BLOCKS["B"] if "_over_" in c]
    + [c for c in BLOCKS["C"] if c.startswith(("slope_", "along_", "steepest_", "longest_"))
       and c != "slope_sd_deg"]                 # how much the slope varies, not how steep it is
    + ["len_over_30_m"]
    + ["slope_p90_grp_rank", "slope_p90_grp_z", "steepest_100m_grp_rank"])
EXPECTED_SIGN = (  # +1 harder, -1 easier as the predictor grows; 0 = no expectation, never dropped for its sign
    dict.fromkeys(ALLOWLIST, 0) | dict.fromkeys(MONOTONE_UP, 1)
    | dict.fromkeys(("slope_0_10_pct", "along_under_10_pct", "flat_pct"), -1))

# ---------------------------------------------------------------- variable analysis and selection

# Used by variable_analysis.py. A share of the values leaves out the missing ones.
SUMMARY_PERCENTILES = (1, 5, 25, 50, 75, 95, 99)    # percentiles in the table that describes each variable
BASE_BINS = 20              # most bins of about equal size a variable is cut into to see how y changes with it
ZERO_BIN_SHARE = 0.05       # zero gets a bin of its own when at least this share of the values are 0
CELL_EXTRA = 0.5            # added to each count behind the weight of evidence, which takes the logarithm of shares
MIN_BIN_SHARE = 0.05        # bins made for display hold at least this share of the runs
MONOTONE_RHO = 0.9          # a variable is monotone when bin order and mean y of the bins correlate this strongly
MAX_MISSING_SHARE = 0.5     # a variable missing for more than this share of the runs is dropped ...
MAX_ONE_VALUE_SHARE = 0.99  # ... and so is one with a single value for more than this share of its values
INDICATOR_ZERO_SHARE = 0.9  # linear models only see whether a variable is above 0 if this share or more is 0
MIN_IV = 0.02               # a variable is dropped for weakness when its mean information value is under this ...
MIN_UNIVARIATE_AR = 0.05    # ... and its accuracy ratio, up or down, is under this
LEAKAGE_AR = 0.9            # a variable that ranks the runs better than this on its own must come from the ratings ...
STEEPNESS_BLOCKS = ("A", "B", "C", "G")     # ... unless it is in one of these blocks: the slope, alone or beside others
TREE_CLUSTER_RHO = 0.90     # tree models: of variables that correlate at least this strongly one is kept
LINEAR_CLUSTER_RHO = 0.75   # the same for linear models
VIF_LIMIT = 5.0             # linear models: every variance inflation factor, of the values as measured, must be under this
LOG_SKEW = 1                # variables more skewed than this (and never negative) are logged for linear models

# ---------------------------------------------------------------- model families

# F1 proportional-odds logit, F2 multinomial logit, F3 random forest, F4 XGBoost, F5 cumulative
# XGBoost, F6 neural network.
FAMILY_SIMPLICITY = ("F1", "F2", "F3", "F5", "F4", "F6")    # simplest first
# Which of two settings of a family is simpler: compare parameter by parameter in this order;
# the first difference decides. +1 = the smaller value is simpler, -1 = the larger one is.
COMPLEXITY: dict[str, dict[str, int]] = {
    "F1": {},                                               # nothing to tune
    "F2": {"C": 1, "l1_ratio": -1},
    "F3": {"max_depth": 1, "min_samples_leaf": -1, "max_features": 1},
    "F4": {"max_depth": 1, "min_child_weight": -1, "reg_lambda": -1, "gamma": -1},
    "F5": {"max_depth": 1, "min_child_weight": -1, "reg_lambda": -1, "gamma": -1},
    "F6": {"hidden_layer_sizes": 1, "alpha": -1, "max_iter": 1},
}

# Used by ordinal_models.py.
BASELINE_COLUMNS = {"B1": "slope_p90_deg", "B2": "slope_p90_grp_rank"}  # the one predictor of each one-variable baseline
FAMILY_LISTS = {"F1": "linear", "F2": "linear_full", "F3": "tree", "F4": "tree", "F5": "tree",
                "F6": "tree"}   # the predictor list of feature_spec.json each family uses
FAMILY_PARAMS = {  # settings a family is built with unless others are given; for the rest the library's defaults hold
    "F2": {"max_iter": 5000},           # enough for the solver to settle at every C that is tried
    "F3": {"n_estimators": 500},
    "F4": {"n_estimators": 800, "early_stopping_rounds": 50, "learning_rate": 0.1},
    "F5": {"n_estimators": 800, "early_stopping_rounds": 50, "learning_rate": 0.1},
}
LOGIT_MAX_ITER = 500        # steps an ordered logit, or a logit that checks its assumption, may take to find its coefficients
CLIP_PERCENTILES = (0.5, 99.5)  # linear models: values beyond these percentiles of the training runs are moved to them
SPLINE_SETTINGS = {"n_knots": 4, "degree": 3, "include_bias": False}    # curve of a spline predictor: 5 columns
PROB_FLOOR = 0.001          # added to every class probability of B1, B2, F1, F3 and F5 before scaling to 1: none is exactly 0
EARLY_STOP_SHARE = 0.15     # share of the training groups that decides when boosting stops
TEMPERATURE_RANGE = (0.05, 20)  # temperatures tried when probabilities are recalibrated; 1 changes nothing
PO_LIMIT_SE = 2             # slopes of two thresholds further apart than this many standard errors are not proportional

# ---------------------------------------------------------------- choosing the predictors while training

# Used by train_models.py.
OPTIONAL_BLOCKS = ("F", "G", "J")   # blocks that join the predictor lists only when they lower the RPS by more than one SE
DIAGNOSTIC_BLOCKS = ("X1", "X2")    # blocks whose effect is measured but that never join
PROBE_COLUMNS = ("probe_1", "probe_2", "probe_3")   # columns of random numbers a predictor of the tree list must beat
PERMUTATION_REPEATS = 5     # times each predictor is shuffled in each fold, or in the test runs, to measure its importance
MAX_P = 0.01                # F1: a predictor with a p-value above this is dropped ...
MAX_RPS_LOSS = 0.001        # ... unless the drops together would raise the RPS by more than this
MAX_LINEAR_PREDICTORS = 15  # most predictors of F1
QUICK_PARAMS = {  # settings that make the families fast in a --quick run, which only shows that the scripts work
    "F3": {"n_estimators": 100},
    "F4": {"n_estimators": 150, "early_stopping_rounds": 15},
    "F5": {"n_estimators": 150, "early_stopping_rounds": 15},
}

# ---------------------------------------------------------------- tuning the models and choosing the candidates

# Used by train_models.py. A range (kind, lowest, highest) is drawn from at random: "whole" numbers, or numbers
# spread evenly ("even") or evenly on a log scale ("log"). A list holds the values to choose from.
BOOSTING_SPACE = {"max_depth": ("whole", 2, 6), "min_child_weight": ("log", 1, 50), "subsample": ("even", 0.6, 1),
                  "colsample_bytree": ("even", 0.5, 1), "reg_lambda": ("log", 0.1, 30),
                  "gamma": ("even", 0, 2)}      # settings tried for F4, and for each of the three models of F5
SEARCH_SPACES = {  # settings tried for each family; F1 and the baselines have none to tune
    "F2": {"C": [round(10 ** (-3 + 5 * step / 11), 8) for step in range(12)], "l1_ratio": [0, 0.5, 1]},
    "F3": {"max_features": ["sqrt", 0.3, 0.5], "min_samples_leaf": ("whole", 1, 50), "max_depth": [None, 12, 20]},
    "F4": BOOSTING_SPACE,
    "F5": BOOSTING_SPACE,
    "F6": {"hidden_layer_sizes": [[32], [64], [64, 32]], "alpha": ("log", 1e-5, 3.0), "max_iter": [50, 100, 200]},
}
SEARCH_BUDGETS = {"F3": 15, "F4": 20, "F5": 20, "F6": 15, "F2": 36}     # settings tried; the 36 of F2 are its whole grid
QUICK_SEARCH_SHARE = 0.25   # share of these budgets that a --quick run tries
TOP_SETTINGS = 3            # settings of each family that go on from the tuning to the final folds
FINAL_REPEATS = (2, 3)      # repeats of the folds behind the leaderboard; out-of-fold predictions are those of the first
QUICK_REPEATS = (1,)        # the same in a --quick run, which has only one repeat
MAX_ECE = 0.03              # a candidate with a calibration error above this at some threshold may get a temperature
LEARNING_SHARES = (0.1, 0.25, 0.5, 1)   # shares of the development groups the learning curves are fitted on
QUICK_LEARNING_SHARES = (0.5, 1)        # the same in a --quick run
IN_RESORT_METRICS = ("accuracy", "ar", "rps", "rmse_score")     # metrics that compare trails held out with resorts held out
MAX_SHIFT_AUC = 0.7         # runs without a rating that can be told from rated ones better than this are unlike them
GATE_SE = 2                 # a candidate must beat the slope rule (B1) by more than this many standard errors
MAX_CV_ACCURACY = 0.75      # more accuracy than this at resorts held out is too good: the rating may leak into a predictor

# ---------------------------------------------------------------- the evaluation on the test runs

# Used by evaluate_models.py, with BOOTSTRAP_DRAWS from the top of this file.
TEST_SETS = {"test": "out", "test_in": "in"}    # split -> what every result calls the test set: out of resort, in resort
QUICK_BOOTSTRAP_DRAWS = 50  # bootstrap draws in a --quick run
BOOTSTRAP_SEEDS = {"out": SEED, "in": SEED + 1}     # seed of each test set's draws: two, so that the sets vary independently
INTERVAL_PERCENTILES = (2.5, 97.5)  # percentiles of the draws at which a 95% interval starts and ends
MIN_SEGMENT_RUNS = 30       # a kind of run with fewer test runs than this gets no figures: they would be mostly chance
MIN_RESORT_RUNS = 20        # the same for a single resort
SEGMENT_BANDS = {  # kinds of runs made from a number: name of each band -> the value it ends below (None: no end)
    # From lon. One refit after the other also leaves out each of these bands (leave_band_out).
    "longitude_band": {"west of -115": -115, "-115 to -102": -102, "-102 to -82": -82, "east of -82": None},
    # From dem_res_m, the coarsest heights of the run. The limits are those of elevation.py.
    "dem_class": {"1 m": 1.5, "2-5 m": 7, "10 m and coarser": None},
    "group_size": {"under 12 runs": 12, "12-56 runs": 57, "over 56 runs": None},
    "length_band": {"under 100 m": 100, "100-300 m": 300, "300-1,000 m": 1000, "1,000-2,000 m": 2000, "over 2,000 m": None},
}
TOP_ERRORS = 100            # runs listed for review, those whose rating is furthest from the prediction
PARTIAL_DEPENDENCE_PREDICTORS = 6           # predictors of each candidate whose effect is drawn, the most important ones
PARTIAL_DEPENDENCE_POINTS = 20              # most values of a predictor at which its effect is worked out ...
PARTIAL_DEPENDENCE_PERCENTILES = (1, 99)    # ... spread evenly over the runs between these percentiles
SENSITIVITY_MIN_LENGTH_M = 100              # one refit leaves out the runs shorter than this

# ---------------------------------------------------------------- metrics

# Used by model_metrics.py; LOGIT_CLIP also by ordinal_models.py.
QUANTILE_BINS = 10          # bins of about equal size behind the calibration error and the PSI
PSI_FLOOR = 1e-4            # share an empty bin counts as in the PSI, which takes the logarithm of the shares
LOGIT_CLIP = 1e-6           # probabilities this close to 0 or 1 are moved to this distance before a logit is taken
CURVE_POINTS = 500          # most points kept of one ROC or CAP curve

# ---------------------------------------------------------------- files

TEXT_COLUMNS = ("osm_key", "feature_id", "group_id", "difficulty_raw",
                "label_conflict_values")    # dataset columns always read as text, even when all digits or empty


def normalize_label(raw: str | None) -> tuple[str | None, str]:
    """Clean one raw difficulty value.

    Case and surrounding spaces are ignored. A list ("easy;intermediate", also with commas)
    becomes its hardest known value; freeride counts in a list only when no value on the
    difficulty scale is there, and unknown entries are ignored.

    Args:
        raw: The piste:difficulty value as mapped, or None / NaN when there is none.

    Returns:
        A (label, action) tuple. label is a member of TARGET6_ORDER or SCORE_ONLY_LABELS, or
        None. action is "ok" (label is raw unchanged), "repaired" (label differs from raw),
        "unlabelled" (raw is empty; label is None) or "unknown" (no known value in raw;
        label is None).
    """
    entries = [] if pd.isna(raw) else [e.strip().lower() for e in re.split("[;,]", raw) if e.strip()]
    if not entries:
        return None, "unlabelled"
    for known in (*reversed(TARGET6_ORDER), *SCORE_ONLY_LABELS):
        if known in entries:
            return known, "ok" if known == raw else "repaired"
    return None, "unknown"


def config_hash() -> str:
    """Hash every constant of this module, so that results made with other settings are noticed.

    Constants are found by their upper-case names, so new ones are covered without a change
    here. The order of the entries of a dict counts, because in COMPLEXITY it decides which
    setting is simpler; the order of the constants in this file does not.

    Returns:
        The md5 of all names and values, as 32 hex digits. It is the same in every process.
    """
    def ordered(value: object) -> object:
        """Write dicts as lists of [key, value] pairs, and sets as sorted lists, at any depth."""
        if isinstance(value, dict):
            return [[key, ordered(entry)] for key, entry in value.items()]
        if isinstance(value, (set, frozenset)):     # no fixed order: for text it differs in every process
            return sorted(value)
        if isinstance(value, (list, tuple)):
            return [ordered(entry) for entry in value]
        return value

    constants = sorted((name, value) for name, value in globals().items() if name.isupper())
    text = json.dumps([[name, ordered(value)] for name, value in constants], default=str)
    return hashlib.md5(text.encode()).hexdigest()


def model_dir(data_dir: Path, quick: bool = False) -> Path:
    """Folder that holds the modeling outputs.

    Args:
        data_dir: The pipeline's data directory (--data-dir).
        quick: Whether the outputs are those of a --quick (smoke test) run.

    Returns:
        <data_dir>/model, or <data_dir>/model/quick. The folder may not exist yet.
    """
    return data_dir / "model" / "quick" if quick else data_dir / "model"


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV of the modeling dataset.

    Args:
        path: A CSV with some or all of the dataset's columns.

    Returns:
        The table. Identifiers and labels (TEXT_COLUMNS) are text with NaN where the cell is
        empty; every other column has the type pandas finds for the whole column.
    """
    # low_memory=False: types are found once per column, not once per chunk of rows.
    return pd.read_csv(path, dtype=dict.fromkeys(TEXT_COLUMNS, str), low_memory=False)
