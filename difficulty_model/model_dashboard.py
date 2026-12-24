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

Figures are drawn in the colours of the light theme. DARK_COLORS holds the dark twin of every colour, and
the page swaps them when the theme changes, so a figure may use no colour that is not in it.

Typical usage example:

    python difficulty_model/model_dashboard.py --data-dir "/path/to/osm_data/data"

Until evaluate_models.py --final-test has run, the page shows the development of the models and says "not
available" where the test results will be. It is built again only when a file it reads, the settings or
the code changed; --force builds it anyway. --report prints the main results and writes nothing. --quick
does the same for the smoke test in <data-dir>/model/quick/, whose numbers mean nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment
from markupsafe import Markup
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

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
DASH = "–"                  # shown where there is no value

ARTIFACTS = {  # name in the sections -> file, in the folder of the results
    "candidates": "candidates.json", "development": "development.json", "cv_results": "cv_results.csv",
    "metrics": "metrics.json", "test_predictions": ev.PREDICTIONS_NAME,
    "model_data": tm.DATA_NAME, "cleaning": tm.CLEANING_NAME, "dataset": "difficulty_dataset.json"}
DATASET_FILES = ("model_data", "cleaning", "dataset")   # those made before any training; a quick run has none of its own
MADE_BY = {  # the script that writes each of them
    "candidates": "train_models.py", "development": "train_models.py", "cv_results": "train_models.py",
    "metrics": "evaluate_models.py", "test_predictions": "evaluate_models.py",
    "model_data": "clean_dataset.py", "cleaning": "clean_dataset.py", "dataset": "build_dataset.py"}
REVIEW_NAME = "difficulty_cleaning_review.html"     # the list of cleaned runs, beside the dataset files

SECTION_TITLES = [          # every section in page order; its number on the page is its place here
    "Summary", "Data and target", "Steepness bands (Part A)", "Variable analysis", "Transformation and normalization",
    "Model development", "Candidate specifications", "Test results", "Calibration", "Model comparison",
    "Stability and segments", "Errors", "Unlabelled and freeride runs", "Limits, definitions and provenance"]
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

METRICS = {  # metric -> (name, format of its values, whether a higher or lower value is better; "" if neither)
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
    "gross_error": ("More than one class off", "share", "lower"),
    "under_rate": ("Called easier than rated", "share", ""),
    "over_rate": ("Called harder than rated", "share", ""),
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

# ---------------------------------------------------------------- colours

# The hues come from the default palette of the dataviz skill. Its validator passes the four classes (but for
# black, which is wanted here) and the three candidates, any two side by side, in both themes.
INK, INK_2, MUTED = "#191919", "#666666", "#adadad"         # text, secondary text, marks in the background
COUNT = "#8f8f8f"                                           # bars that count runs or groups
SURFACE, GRID, AXIS = "#ffffff", "#e7e7e7", "#c2c2c2"       # card behind a figure, grid lines, axis lines
ACCENT = "#ec4647"                                          # the marks to look at among muted ones
CLASS_COLORS = ("#008a17", "#257de0", "#191919", "#e24d8b")     # easy, intermediate, advanced, expert, as on trail signs
MODEL_COLORS = {"candidate_1": "#6a4ce2", "candidate_2": "#f47230", "candidate_3": "#00b894",
                "B0": "#b5b5b5", "B1": "#666666", "B2": "#8f8f8f"}      # the baselines are grey
MODEL_DASHES = {"B0": "dot", "B1": "dash", "B2": "dashdot"}     # line style of the baselines; candidates have solid lines
SHADES = ("#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e")    # low to high; from the middle on, text on them is light
DARK_COLORS = {  # colour in the light theme -> in the dark one
    **dict(zip(SHADES, reversed(SHADES))),      # so that low values stay close to the background
    INK: "#efefef", INK_2: "#9c9c9c", MUTED: "#5c5c5c", SURFACE: "#191919", GRID: "#303030", AXIS: "#474747",
    ACCENT: "#eb6263", "#008a17": "#0aac23", "#257de0": "#338ced", "#e24d8b": "#e24d8b", "#6a4ce2": "#9887ef",
    "#f47230": "#e76624", "#00b894": "#00a888", "#b5b5b5": "#565656", "#8f8f8f": "#767676"}

AXIS_STYLE = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False, "automargin": True, "title": {"standoff": 8}}
TEMPLATE = go.layout.Template(layout={  # how every figure looks
    "font": {"family": "system-ui, -apple-system, 'Segoe UI', sans-serif", "size": 12, "color": INK_2},
    "paper_bgcolor": SURFACE, "plot_bgcolor": SURFACE, "xaxis": AXIS_STYLE, "yaxis": AXIS_STYLE, "bargap": 0.25,
    "margin": {"l": 56, "r": 16, "t": 48, "b": 48}, "hoverlabel": {"bgcolor": SURFACE, "font": {"color": INK}},
    "legend": {"orientation": "h", "x": 0, "y": 1, "yref": "container", "yanchor": "top", "itemsizing": "constant",
               "traceorder": "normal"},
    "uirevision": "keep"})      # zoom and hidden series survive a change of theme
PLOT_CONFIG = {"responsive": True, "displaylogo": False,
               "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]}    # plotly's own controls


# ---------------------------------------------------------------- reading the results

def load_artifacts(model_dir: Path) -> dict:
    """Read every saved file the page shows.

    Args:
        model_dir: The folder of the results. When it is called "quick", the dataset files (DATASET_FILES)
            are looked for in its parent too. All other files must be in model_dir itself: those in the
            parent are the results of the full run.

    Returns:
        One entry per name in ARTIFACTS: the content of the JSON file, the table of the CSV file, or None
        when there is no such file. Also:
          folder: model_dir.
          quick: Whether these are the results of a quick run.
          data_folder: The folder the dataset files belong in.
          found: Sorted names of the files that are there.
          signatures: Size and time of last change of each of them, by file name.
    """
    quick = model_dir.name == "quick"
    data_folder = model_dir.parent if quick else model_dir
    art = {"folder": model_dir, "quick": quick, "data_folder": data_folder, "signatures": {}}
    for name, file_name in ARTIFACTS.items():
        folders = (model_dir, data_folder) if name in DATASET_FILES else (model_dir,)
        path = next((folder / file_name for folder in folders if (folder / file_name).exists()), None)
        if path is None:
            art[name] = None
            continue
        art[name] = read_json(path) if path.suffix == ".json" else mc.read_table(path)
        art["signatures"][file_name] = [path.stat().st_size, path.stat().st_mtime_ns]
    return art | {"found": sorted(art["signatures"])}


def rules(art: dict) -> dict:
    """All that decides what the page looks like: settings, code, and the files that were found, as they are."""
    return {"config_hash": mc.config_hash(), "code_md5": build_dataset.code_md5(__file__, mm.__file__, ev.__file__),
            "quick": art["quick"], "found": art["found"], "signatures": art["signatures"]}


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


def command(art: dict, script: str) -> str:
    """The command that runs a script for these results, to tell the reader what is missing."""
    options = ({"train_models.py": " --quick", "evaluate_models.py": " --quick"} if art["quick"]
               else {"evaluate_models.py": " --final-test"})
    return f"difficulty_model/{script}{options.get(script, '')}"


# ---------------------------------------------------------------- cells, tables, figures and sections

FORMATS = {  # format -> how a value is written
    "text": str,
    "count": "{:,.0f}".format,
    "share": "{:.1%}".format,
    "number": "{:.3f}".format,
    "score": "{:.4f}".format,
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
        model whose colour goes beside it) and status ("good" or "critical", for a mark beside it).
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
        *items: Its figures (describe), tables (make_table) and gaps (gap) in reading order.
        text: A paragraph below the heading.
        points: A numbered list below the text.

    Returns:
        A dict with heading, text, points and items, for make_section.
    """
    return {"heading": heading, "text": text, "points": points or [], "items": list(items)}


def gap(art: dict, name: str, what: str) -> dict:
    """What stands in the place of something that can't be shown.

    Args:
        art: The artifacts (load_artifacts).
        name: The artifact it would come from.
        what: What is missing, for the reader.

    Returns:
        A dict with gap, the text: "not available" when the file is missing, with the command that makes
        it, or when a full run has no such results; "skipped in quick mode" when a quick run has none.
    """
    if art[name] is None:
        return {"gap": f"{what}: not available. {ARTIFACTS[name]} is missing; {command(art, MADE_BY[name])} writes it."}
    return {"gap": f"{what}: " + ("skipped in quick mode." if art["quick"] else f"not available in {ARTIFACTS[name]}.")}


def make_section(number: int, intro: str, parts: list[dict], **extra: object) -> dict:
    """Put a section together.

    Args:
        number: Its number on the page, from 1 (SECTION_TITLES).
        intro: Text below the title.
        parts: Its parts (part) in reading order.
        **extra: What only this section has (the summary: banners, cards, recommendation, caveats).

    Returns:
        A dict with title, intro, parts, figures and tables (all those of the parts), and extra.
    """
    items = [item for step in parts for item in step["items"]]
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


def model_cell(art: dict, model: str) -> dict:
    """A cell that names a model, with its colour. Models sort in the order of the page."""
    return {"text": model_name(art, model), "sort": tm.MODEL_NAMES.index(model), "model": model}


def family_cell(art: dict, family: str) -> dict:
    """A cell that names a family, with the colour of the candidate it became, if it did."""
    chosen = {own: model for model, own in candidate_families(art).items()}
    return {"text": family_name(family), "sort": family, "model": chosen.get(family)}


# ---------------------------------------------------------------- section 1: summary

def banners(art: dict) -> list[dict]:
    """What a reader must know before believing the numbers.

    Args:
        art: The artifacts. What a missing file would tell is left out.

    Returns:
        One dict per warning, the most important first: title (a few words) and text.
    """
    frozen, development, metrics = (art[name] or {} for name in ("candidates", "development", "metrics"))
    found = []
    if art["quick"]:
        found.append({"title": "A smoke test, not results", "text":
                      "This page shows a --quick run: a smoke test, not results. It only proves that the scripts work. The "
                      "models are small, and the \"test\" runs are development runs that were left out of the training."})
    if metrics and frozen and metrics["candidates_md5"] != frozen["candidates_md5"]:
        found.append({"title": "Test numbers of other candidates", "text":
                      "The test numbers come from an earlier freeze: metrics.json was made for other candidates than those now "
                      f"in candidates.json. Run {command(art, 'evaluate_models.py')} to test these."})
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
    return found


def leaderboard_rows(art: dict) -> dict[str, dict]:
    """The rows of the leaderboard by family or baseline; nothing without development.json."""
    return {row["family"]: row for row in (art["development"] or {"leaderboard": []})["leaderboard"]}


def recommendation(art: dict) -> str:
    """Say which candidate is recommended and why, with the numbers that decided it.

    Args:
        art: The artifacts (load_artifacts). Needs candidates. Without development the numbers are left
            out.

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
    best = min(families, key=lambda model: board[families[model]]["rps"])
    if best == chosen:
        return f"{text} It has the lowest RPS of the three itself ({board[families[best]]['rps']:.4f})."
    [pair] = [p for p in art["development"]["pair_diff"] if (p["a"], p["b"]) == (families[chosen], families[best])]
    return (f"{text} The lowest is that of {model_name(art, best)}, {board[families[best]]['rps']:.4f}; the recommended one is "
            f"{pair['diff']:.4f} above it, with a standard error of {pair['se']:.4f}.")


def model_cards(art: dict) -> list[dict]:
    """Prepare one card per candidate and baseline.

    Args:
        art: The artifacts, with candidates.json.

    Returns:
        For each model: model, kind ("candidate" or "baseline"), label, family (its name, or what the
        baseline does), n_predictors (None without development.json), recommended, and rows: per headline
        metric a label, better ("higher" or "lower"), and a cell with the 95% interval for each test set
        (out, in). No rows without metrics.json.
    """
    families, board, metrics = candidate_families(art), leaderboard_rows(art), art["metrics"]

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
             "rows": rows(model) if metrics else []} for model in (*families, *tm.BASELINES)]


def section_summary(art: dict) -> dict:
    """Section 1: the candidates and their test results at a glance, with all that limits what they mean.

    Args:
        art: The artifacts (load_artifacts). Uses candidates, development and metrics; any of them may be
            None.

    Returns:
        A section (make_section) without figures or tables. Its one part, if any, says which files are
        missing. Only the summary also has: banners (the warnings of banners), cards (model_cards), cards_how
        (how to read them), recommendation (a text) and caveats (a list of texts).
    """
    caveats = [
        "The ratings are not one scale. Every resort rates its runs by its own convention, so part of the disagreement between "
        "a model and a rating is the resort's habit and not an error of the model.",
        "The two test sets answer two questions. Out-of-resort numbers say how a model does at a resort it never saw; in-resort "
        "numbers say how it does on unseen trails at resorts it knows. The models were chosen on the first question.",
        "MSE and RMSE take the step between any two neighbouring classes to be the same size. Ratings only promise an order."]
    missing = [gap(art, name, what) for name, what in (("candidates", "The candidates"), ("metrics", "The test results"))
               if art[name] is None]
    how = ("How to read the cards: each number is a result on test runs, with its 95% interval below. ↑ means higher is better, "
           "↓ lower is better. The baselines B0 to B2 show what a model must beat.")
    return make_section(
        1, "How hard is a downhill run? The models below learn it from the terrain of the run, with the difficulty ratings of "
           "OpenStreetMap as their examples: easy, intermediate, advanced or expert.",
        [part("", *missing)] if missing else [], banners=banners(art), cards=model_cards(art) if art["candidates"] else [],
        cards_how=how, recommendation=recommendation(art) if art["candidates"] else "", caveats=caveats)


# ---------------------------------------------------------------- section 2: data and target

LABEL_COLUMNS = [(name.capitalize(), name, "count") for name in (*mc.CLASS_NAMES, "freeride", "unlabelled")]  # runs per label


def cleaning_part(art: dict) -> dict:
    """Show how all runs became the rows the models work with, rule by rule.

    Args:
        art: The artifacts (load_artifacts). Uses cleaning, and data_folder for the path of the review file.

    Returns:
        A part (part) with a chart of the runs set aside by each rule (left out when there are none), the table
        of the rules and the dropped share of each class. Only a gap without cleaning.
    """
    if art["cleaning"] is None:
        return part("From all runs to the modeling rows", gap(art, "cleaning", "The cleaning rules"))
    cleaning = art["cleaning"]
    funnel, counts, review = cleaning["funnel"], cleaning["status_counts"], art["data_folder"] / REVIEW_NAME
    actions = {"repair": "repaired", "flag": "flagged, kept", "score_only": "scored only", "drop": "dropped"}
    no_runs = dict.fromkeys((name for _, name, _ in LABEL_COLUMNS), 0)      # n_by_class leaves out the labels no run has
    items = []
    aside = [step for step in funnel if step["action"] in ("drop", "score_only") and step["n"]]
    if aside:
        fig = go.Figure(go.Bar(x=[step["n"] for step in aside], y=[f"{step['rule']} {step['what']}" for step in aside],
                               orientation="h", marker={"color": COUNT, "cornerradius": 4}, width=0.6,
                               text=[f"{step['n']:,}" for step in aside], textposition="outside", cliponaxis=False,
                               customdata=[actions[step["action"]] for step in aside],
                               hovertemplate="%{y}<br>%{x:,} runs %{customdata}<extra></extra>"))
        items.append(describe(fig, "Runs set aside, by cleaning rule",
                              "Each bar is the number of runs that one rule took out of the modeling rows.",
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
            f"changed or dropped is listed with OpenStreetMap links in {review}.")
    return part("From all runs to the modeling rows", *items, text=text)


def target_part(art: dict) -> dict:
    """Show how the ratings in OSM become the four classes.

    Args:
        art: The artifacts (load_artifacts). Uses dataset (rows_by_raw_label).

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

    return part("The target", make_table(
        "From OSM rating to class", "Each line is a value of piste:difficulty as mapped, and the class its runs get; \"Runs\" "
        "counts them before the cleaning.",
        [("Rating in OSM", "raw", "text"), ("Read as", "label", "text"), ("Class", "class", "text"), ("Used for", "use", "text"),
         ("Runs", "n", "count")], [row(raw, n) for raw, n in sorted(counts.items(), key=lambda item: -item[1])]),
        text="The six ratings become four classes, because novice runs are as steep as easy ones and extreme runs are too few to "
             "test on their own. In a list of ratings the hardest counts.")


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
                   "out-of-resort test set is fold 0 of the first line.",
                   [("Draw", "name", "text"), ("Seed", "seed", "text"), *fold_columns],
                   [{"name": "Out-of-resort test" if name == "test" else f"Repeat {name[1:]}", "seed": seeds[name]}
                    | dict(enumerate(folds[name])) for name in folds]),
        text="Every part keeps whole groups of neighbouring runs together, but for the in-resort test, which takes whole trails."
             + (" This section describes the full split; the quick run uses only development runs." if art["quick"] else ""))


def group_table(art: dict) -> pd.DataFrame:
    """Describe the groups that hold modelled runs.

    Args:
        art: The artifacts, with the modeling dataset.

    Returns:
        One row per group (group_id is the index): n (modelled runs), lon and lat (mean of its runs), test
        (whether it is in the out-of-resort test set) and name (the resort most of its runs carry, or its
        id when none does).
    """
    runs = art["model_data"].query("status == 'model'")
    groups = runs.groupby("group_id").agg(n=("osm_key", "size"), lon=("lon", "mean"), lat=("lat", "mean"),
                                          test=("split", lambda split: (split == "test").any()))
    names = runs.groupby("group_id")["resort"].value_counts().reset_index("resort")["resort"]      # most frequent first
    return groups.assign(name=names[~names.index.duplicated()].reindex(groups.index).fillna(groups.index.to_series()))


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
            text=[f"{html.escape(place)}: {n:,} runs" for place, n in zip(own["name"], own["n"])],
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
    text = ("A group is a resort with its neighbours: runs within 2 km of each other, or of one resort name within 25 km. Runs "
            "of a group resemble each other, so a whole group is either fitted on or tested on." + counted)
    groups = None if art["model_data"] is None else group_table(art)
    items = ([gap(art, "model_data", "Size and place of the groups")] if groups is None
             else [group_size_chart(groups["n"]), group_map(groups)])
    if art["cleaning"] is None:
        items.append(gap(art, "cleaning", "The largest groups"))
    else:
        names = {} if groups is None else groups["name"]
        largest = art["cleaning"]["splits"]["largest_groups"]
        items.append(make_table(
            "Largest groups of each split", "The groups with the most runs in each split, with their share of the split; a large "
            "share means that one place weighs heavily in the result.",
            [("Split", "split", "text"), ("Resort", "name", "text"), ("Group", "group_id", "text"), ("Runs", "rows", "count"),
             ("Share of the split", "share", "share")],
            [group | {"split": SPLIT_NAMES[split], "name": names.get(group["group_id"])}
             for split in ("test", "test_in", "dev") for group in largest.get(split, [])]))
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


# ---------------------------------------------------------------- section 6: model development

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
            of settings tried); those columns are empty without them.

    Returns:
        A part (part) with one table, a line per family and baseline. The search spaces come from model_config.
    """
    board, cv_results = leaderboard_rows(art), art["cv_results"]
    tried = {} if cv_results is None else cv_results[cv_results["stage"] == "tune"].groupby("family")["setting_id"].nunique()
    lists = {"linear": "short list for linear models", "linear_full": "full list for linear models",
             "tree": "list for tree models"}
    records = [{"family": family_cell(art, family), "n": board.get(family, {}).get("n_predictors"),
                "list": lists[mc.FAMILY_LISTS[family]] if family in mc.FAMILY_LISTS else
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
        art: The artifacts (load_artifacts). Needs development (leaderboard).

    Returns:
        A part (part) with a chart of the RPS and the whole leaderboard. The chart leaves out families without a
        valid score; the table has them, with the reason. Only a gap when the leaderboard is empty.
    """
    rows, heading = art["development"]["leaderboard"], "Leaderboard in cross-validation"
    if not rows:
        return part(heading, gap(art, "development", "The leaderboard"))
    audit = ("" if art["quick"] else " A check of the first full training, with these choices made again inside every fold, put "
             "the RPS of F4 at 0.0855 and not 0.0849.")
    repeats = scored_repeats(art)       # with only one, the learning curves use the folds of the leaderboard and agree with it
    elsewhere = [f"the learning curves are a {folds_text(art, repeats[:1])}"] if len(repeats) > 1 else []
    elsewhere.append(f"calibration and in-resort cross-validation score all held-out runs of repeat {repeats[0]} together")
    text = (f"Every figure here is a {folds_text(art)}: whole groups held out, so resorts the model did not see. The figures are "
            "slightly optimistic, because the predictors were chosen on all development runs, and the last choice among three "
            f"settings and the choice of the candidates use the folds that are scored here.{audit} Only the test results say how "
            "good the models are. The same model has slightly different figures elsewhere on this page: "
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
        art: The artifacts (load_artifacts). Needs development (leaderboard and pair_diff).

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
            cv_results.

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
        "Settings tried", "Every setting with its mean RPS while tuning (folds of repeat 1) and, for the three best of a family, "
        "on the final folds that decided; the chosen one is marked.",
        [("Family", "family", "text"), ("Id", "setting_id", "text"), ("Settings", "params", "text"),
         ("RPS while tuning", "tune", "score"), ("RPS on the final folds", "final", "score"),
         ("Accuracy ratio when fitted on", "train_ar", "number")], records))


def learning_part(art: dict) -> dict:
    """Show whether more runs would help.

    Args:
        art: The artifacts (load_artifacts). Needs development (learning_curves).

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
        [row | {"who": model_cell(art, f"candidate_{row['slot']}")} for row in rows]))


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
        "Setting of a family: all settings are scored on the folds of repeat 1. The three with the lowest RPS go on to the final "
        "folds, and the simplest of them that is within one standard error of the best is taken.",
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
                    ("Value", "value", "number"), ("Limit", "limit", "number"), ("What failed", "message", "text")], checks),
        make_table("Overfitting and spread", "For information, no gate: a large first number means that the model does much "
                   f"better on the runs it was fitted on than on held-out ones. That number is a {folds_text(art)}; the "
                   "spreads are between the same folds.",
                   [("Candidate", "who", "text"), ("Accuracy ratio, fitted on less held out", "train_ar_gap", "number"),
                    ("Its spread between folds", "ar_sd", "number"), ("Spread of the slope rule B1", "b1_ar_sd", "number")],
                   [row | {"who": model_cell(art, f"candidate_{row['slot']}")} for row in gates["info"]]),
        text="The rules were set before the test. The measure is the RPS (ranked probability score), which looks at all "
             "four probabilities and counts a miss by two classes more than a miss by one.", points=rule)


def section_development(art: dict) -> dict:
    """Section 6: how the models were tuned, compared and chosen, all on development runs.

    Args:
        art: The artifacts (load_artifacts). Uses development, candidates and cv_results.

    Returns:
        A section (make_section) with the parts of families_part, leaderboard_part, pairs_part, search_part,
        learning_part and choice_part. Without development only the first, and a gap.
    """
    intro = ("How the settings and the three candidates were chosen. Everything here uses development runs only; no test run was "
             "looked at.")
    if art["development"] is None:
        return make_section(6, intro, [families_part(art), part("", gap(art, "development", "The comparison of the families"))])
    return make_section(6, intro, [families_part(art), leaderboard_part(art), pairs_part(art), search_part(art),
                                   learning_part(art), choice_part(art)])


# ---------------------------------------------------------------- section 8: test results

def for_both(build: object, art: dict) -> list:
    """Make a figure or table once per test set.

    Args:
        build: A function that takes (art, test_set) and returns a figure or a table with that test_set.
        art: The artifacts, handed on to build.

    Returns:
        What build made for "out" and for "in", in this order.
    """
    return [build(art, test_set) for test_set in TEST_SETS]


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
            colorscale=[[step / (len(SHADES) - 1), color] for step, color in enumerate(SHADES)], xgap=2, ygap=2,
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


def section_test_results(art: dict) -> dict:
    """Section 8: how the frozen candidates and the baselines do on the runs that were set aside.

    Args:
        art: The artifacts (load_artifacts). Uses metrics and test_predictions.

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
             text=f"The 95% intervals come from {bootstrap['draws']:,} bootstrap draws of whole groups of runs."),
        part("Predicted and rated classes", *for_both(confusion_chart, art), *for_both(confusion_table, art),
             *for_both(class_chart, art), *for_both(class_table, art)),
        part("Ranking the runs", *for_both(curve_chart, art), *for_both(curve_table, art)),
        part("The expected score", *scores, *for_both(decile_chart, art), *for_both(decile_rows, art),
             text="The expected score is the mean class under the predicted probabilities, from 0 (surely easy) to 3 (surely "
                  "expert).")])


SECTIONS = (section_summary, section_data, section_development, section_test_results)   # the sections built, in page order


# ---------------------------------------------------------------- the page

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="rules-hash" content="{{ meta.rules_hash }}">
<title>{{ meta.title }}</title>
<style>
:root { color-scheme: light; {{ light }} --page: #f9f9f9; --border: rgba(11,11,11,.10); --good: #0aac23; --critical: #dc3c3d;
  --warning: #fbb315; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) { color-scheme: dark; {{ dark }} --page: #0b0b0b;
  --border: rgba(255,255,255,.10); } }
:root[data-theme="dark"] { color-scheme: dark; {{ dark }} --page: #0b0b0b; --border: rgba(255,255,255,.10); }
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
a { color: inherit; }
.layout { display: grid; grid-template-columns: 230px minmax(0, 1fr); max-width: 1440px; margin: 0 auto; }
nav { position: sticky; top: 0; align-self: start; max-height: 100vh; overflow-y: auto; padding: 28px 12px 28px 24px;
  font-size: 14px; }
nav a { display: block; padding: 5px 10px; border-radius: 6px; color: var(--ink-2); text-decoration: none; }
nav a:hover, nav a:focus-visible { background: var(--surface); color: var(--ink); }
main { padding: 28px 24px 80px; min-width: 0; }
h1 { font-size: 26px; line-height: 1.2; margin: 0 0 4px; }
h2 { font-size: 21px; margin: 0 0 6px; padding-top: 12px; }
h3 { font-size: 16px; margin: 32px 0 6px; }
h4 { font-size: 14px; margin: 0; }
p { margin: 0 0 10px; max-width: 80ch; overflow-wrap: anywhere; }
.top { display: flex; gap: 16px; align-items: flex-start; justify-content: space-between; margin-bottom: 20px; }
.small, .how, .note, .detail { color: var(--ink-2); font-size: 13px; }
.how, .note { margin: 2px 0 10px; }
.note { margin-top: 10px; }
button { font: inherit; color: inherit; }
.theme { white-space: nowrap; padding: 6px 12px; border: 1px solid var(--border); border-radius: 6px; background: var(--surface);
  cursor: pointer; }
section { margin-bottom: 56px; border-top: 1px solid var(--axis); }
.box, .candidate-card, .baseline-card, .banner { background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; }
.box { padding: 16px; margin: 0 0 16px; }
.gap { color: var(--ink-2); font-style: italic; }
.banner { padding: 12px 16px; margin: 0 0 10px; border-left: 4px solid var(--warning); }
.banner p { margin: 0; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; margin: 12px 0 20px; }
.candidate-card, .baseline-card { padding: 14px 16px; }
.candidate-card h3, .baseline-card h3 { margin: 0; font-size: 15px; }
.badge { display: inline-block; margin-left: 6px; padding: 0 7px; border: 1px solid var(--axis); border-radius: 9px;
  font-size: 12px; font-weight: 500; color: var(--ink); white-space: nowrap; }
.chip { display: inline-block; width: 10px; height: 10px; margin-right: 7px; border-radius: 3px; }
{% for name in colors %}.chip.{{ name }} { background: var(--{{ name }}); }
{% endfor %}
.cards table { margin-top: 6px; }
.cards th, .cards td { position: static; padding: 5px 0 5px 10px; }
.cards th:first-child, .cards td:first-child { padding-left: 0; }
.scroll { overflow: auto; max-height: 520px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 6px 10px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--grid); }
th { position: sticky; top: 0; background: var(--surface); color: var(--ink-2); font-weight: 500; vertical-align: bottom; }
th button { padding: 0; border: 0; background: none; text-align: inherit; cursor: pointer; }
th button::after { content: "\\00a0\\2195"; opacity: .45; }
th[aria-sort="ascending"] button::after { content: "\\00a0\\2191"; opacity: 1; }
th[aria-sort="descending"] button::after { content: "\\00a0\\2193"; opacity: 1; }
.short { white-space: nowrap; }
.numeric { text-align: right; font-variant-numeric: tabular-nums; }
.detail { display: block; font-size: 12px; white-space: nowrap; }
tr.marked td { background: var(--page); font-weight: 600; }
.good::before { content: "\\2713  "; color: var(--good); font-weight: 700; }
.critical::before { content: "\\2715  "; color: var(--critical); font-weight: 700; }
.switch { position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: center;
  margin: 12px 0 16px; padding: 8px 0; border: 0; background: var(--page); }
.switch legend { float: left; padding: 0; margin-right: 4px; }
.switch label { padding: 5px 14px; border: 1px solid var(--axis); border-radius: 16px; cursor: pointer; color: var(--ink-2); }
.switch label:has(:checked) { background: var(--ink); border-color: var(--ink); color: var(--surface); }
.switch label:has(:focus-visible) { outline: 2px solid var(--ink); outline-offset: 2px; }
.switch input { position: absolute; opacity: 0; pointer-events: none; }
.plot { overflow-x: auto; }
.plot > div { min-width: 640px; }
@media (max-width: 1000px) { .layout { display: block; }
  nav { position: static; max-height: none; padding: 16px 16px 0; columns: 2; }
  main { padding: 20px 16px 60px; } }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
@media print { nav, .theme, .switch { display: none; } .layout { display: block; } .scroll { max-height: none; } }
</style>
<script>{{ plotly }}</script>
<script>
// Figures come in the colours of the light theme. They are drawn when they come near the screen, in the colours of the theme.
const DARK = {{ dark_colors }};
const drawn = new Set(), waiting = new Map(), systemDark = matchMedia("(prefers-color-scheme: dark)");
const isDark = () => (document.documentElement.dataset.theme || (systemDark.matches ? "dark" : "light")) === "dark";
const themed = part => isDark()
  ? JSON.parse(JSON.stringify(part).replace(/#[0-9a-f]{6}\\b/gi, color => DARK[color.toLowerCase()] || color)) : part;
const plot = Plotly.react;
function draw(id) {
  const figure = waiting.get(id);
  drawn.add(id);
  plot(id, themed(figure.data), themed(figure.layout), figure.config); }
const near = new IntersectionObserver(entries => entries.forEach(entry => {
  if (entry.isIntersecting && !drawn.has(entry.target.id)) draw(entry.target.id); }), { rootMargin: "800px" });
Plotly.newPlot = (id, data, layout, config) => {
  waiting.set(id, { data, layout, config }); near.observe(document.getElementById(id)); };
try { const saved = localStorage.getItem("theme"); if (saved) document.documentElement.dataset.theme = saved; } catch (error) {}
</script>
</head>
<body>
{% macro shown(cell) %}{% if cell.model %}<span class="chip {{ cell.model }}"></span>{% endif %}
{% if cell.status %}<span class="{{ cell.status }}">{{ cell.text }}</span>{% else %}{{ cell.text }}{% endif %}
{% if cell.detail %}<span class="detail">{{ cell.detail }}</span>{% endif %}{% endmacro %}
{% macro table_of(table) %}<div class="scroll"><table class="sortable"><thead><tr>
{% for column in table.columns %}<th scope="col"{% if column.numeric %} class="numeric"{% endif %}><button type="button">
{{- column.label }}</button></th>{% endfor %}</tr></thead><tbody>
{% for row in table.rows %}<tr{% if row.mark %} class="marked"{% endif %}>
{% for cell in row.cells %}
<td class="{{ 'numeric' if table.columns[loop.index0].numeric }}{{ ' short' if cell.text | length < 20 }}"
 data-sort="{{ cell.sort if cell.sort is not none else '' }}">{{ shown(cell) }}
{% if loop.first and row.mark %}<span class="badge">{{ row.mark }}</span>{% endif %}</td>{% endfor %}</tr>
{% endfor %}</tbody></table></div>{% endmacro %}
<div class="layout">
<nav aria-label="Sections">{% for section in sections %}<a href="#{{ section.id }}">{{ section.number }}. {{ section.title }}</a>
{% endfor %}</nav>
<main>
<div class="top"><div><h1>{{ meta.title }}</h1><div class="small">{{ meta.subtitle }}</div></div>
<button type="button" class="theme" id="theme">Light or dark</button></div>
{% for section in sections %}
<section id="{{ section.id }}">
<h2>{{ section.number }}. {{ section.title }}</h2>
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
{% endfor %}</tbody></table>{% endif %}</div>
{% endfor %}</div>{% endif %}
{% if section.caveats %}<h3>What to keep in mind</h3>
<ol>{% for caveat in section.caveats %}<li><p>{{ caveat }}</p></li>{% endfor %}</ol>{% endif %}
{% if section.switch %}<fieldset class="switch"><legend class="small">Test runs:</legend>
{% for key, name in test_sets.items() %}<label><input type="radio" name="{{ section.id }}-set" value="{{ key }}"
{%- if loop.first %} checked{% endif %}>{{ name }}</label>{% endfor %}</fieldset>{% endif %}
{% for part in section.parts %}
{% if part.heading %}<h3>{{ part.heading }}</h3>{% endif %}
{% if part.text %}<p>{{ part.text }}</p>{% endif %}
{% if part.points %}<ol>{% for point in part.points %}<li><p>{{ point }}</p></li>{% endfor %}</ol>{% endif %}
{% for item in part.blocks %}
{% if item.gap %}<div class="box gap">{{ item.gap }}</div>
{% else %}<div class="box"{% if item.test_set %} data-test-set="{{ item.test_set }}"
{%- if item.test_set != "out" %} hidden{% endif %}{% endif %}>
<h4>{{ item.title }}{% if item.test_set %}<span class="badge">{{ test_sets[item.test_set] }}</span>{% endif %}</h4>
<p class="how">How to read this: {{ item.how }}</p>
{% if item.html %}<div class="plot"><div style="min-height: {{ item.height }}px">{{ item.html }}</div></div>
{% else %}{{ table_of(item) }}{% endif %}
{% if item.note %}<p class="note">{{ item.note }}</p>{% endif %}</div>
{% endif %}
{% endfor %}
{% endfor %}
</section>
{% endfor %}
</main></div>
<script>
const redraw = () => drawn.forEach(draw);
document.getElementById("theme").onclick = () => {
  const theme = document.documentElement.dataset.theme = isDark() ? "light" : "dark";
  try { localStorage.setItem("theme", theme); } catch (error) {}
  redraw(); };
systemDark.addEventListener("change", redraw);
addEventListener("beforeprint", () => waiting.forEach((figure, id) => { if (!drawn.has(id)) draw(id); }));
document.querySelectorAll(".switch input").forEach(input => input.onchange = () =>
  input.closest("section").querySelectorAll("[data-test-set]").forEach(block => {
    block.hidden = block.dataset.testSet !== input.value;
    if (!block.hidden) block.querySelectorAll(".js-plotly-plot").forEach(figure => Plotly.Plots.resize(figure)); }));
document.querySelectorAll(".sortable th button").forEach(button => button.onclick = () => {
  const head = button.parentElement, body = head.closest("table").tBodies[0], column = head.cellIndex;
  const down = head.getAttribute("aria-sort") === "ascending", value = row => row.cells[column].dataset.sort;
  head.parentElement.querySelectorAll("th").forEach(other => other.removeAttribute("aria-sort"));
  head.setAttribute("aria-sort", down ? "descending" : "ascending");
  const compare = (a, b) => a === "" || b === "" ? (a === "") - (b === "")      // no value: always at the end
    : (down ? -1 : 1) * (isNaN(a) || isNaN(b) ? a.localeCompare(b) : a - b);
  body.append(...[...body.rows].sort((a, b) => compare(value(a), value(b)))); });
</script>
</body></html>
"""


def page_meta(art: dict) -> dict:
    """What the page says about itself.

    Args:
        art: The artifacts.

    Returns:
        A dict with rules_hash, title and subtitle (when the page and the models were made, and from which
        OSM snapshot).
    """
    facts = [f"built {now_iso()[:16].replace('T', ' ')} UTC"]
    if art["candidates"]:
        facts.append(f"candidates frozen {art['candidates']['frozen_at'][:10]}")
    if art["dataset"]:
        facts.append(f"OpenStreetMap as of {art['dataset']['input_snapshot'][:10]}")
    title = "Run difficulty model" + (" (smoke test)" if art["quick"] else "")
    return {"rules_hash": rules_hash(art), "title": title, "subtitle": ", ".join(facts)}


def color_variables(dark: bool) -> str:
    """The colours of the page and of the models as CSS variables, for one theme."""
    names = {"ink": INK, "ink-2": INK_2, "surface": SURFACE, "grid": GRID, "axis": AXIS, **MODEL_COLORS}
    return " ".join(f"--{name}: {DARK_COLORS[color] if dark else color};" for name, color in names.items())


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
        """A figure, table or gap as the template wants it."""
        if not isinstance(item, go.Figure):
            return item
        return item.layout.meta | {"height": item.layout.height or 400, "html": Markup(item.to_html(
            full_html=False, include_plotlyjs=False, div_id=f"figure-{next(numbers)}", config=PLOT_CONFIG))}

    def prepared(section: dict) -> dict:
        """A section with its number, its blocks, and whether it needs a switch."""
        parts = [step | {"blocks": [block(item) for item in step["items"]]}
                 for step in section.get("parts") or [part("", *section["figures"], *section["tables"])]]
        number = SECTION_TITLES.index(section["title"]) + 1 if section["title"] in SECTION_TITLES else len(SECTION_TITLES) + 1
        return section | {"parts": parts, "number": number, "id": f"section-{number}",
                          "switch": any(item.get("test_set") for step in parts for item in step["blocks"])}

    template = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True).from_string(PAGE)
    return template.render(
        sections=[prepared(section) for section in sections], meta=meta, test_sets=TEST_SETS, colors=list(MODEL_COLORS),
        light=Markup(color_variables(dark=False)), dark=Markup(color_variables(dark=True)),
        plotly=Markup(get_plotlyjs()), dark_colors=Markup(json.dumps(DARK_COLORS)))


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
            texts = item.layout.meta if isinstance(item, go.Figure) else item
            where = f"{section['title']}, {texts['title']}"
            if not texts.get("how"):
                fails.append(f"{where}: nothing says how to read it")
            if isinstance(item, go.Figure):
                longest = max((len(trace.x) for trace in item.data if getattr(trace, "x", None) is not None), default=0)
                if longest > MAX_POINTS:
                    fails.append(f"{where}: a trace has {longest:,} points, more than {MAX_POINTS:,}")
                if re.search(r"\b(NaN|Infinity)\b", item.to_json()):
                    fails.append(f"{where}: a value is not a number")
    return fails


def print_summary(art: dict) -> None:
    """Print what the top of the page says, and which files are missing.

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
    for name, file_name in ARTIFACTS.items():
        if art[name] is None:
            print(f"not available: {file_name} ({command(art, MADE_BY[name])} writes it)")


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
    for name, file_name in ARTIFACTS.items():
        if art[name] is None:
            log.warning("%s is missing, so parts of the page say \"not available\"", file_name)

    sections = [build(art) for build in SECTIONS]
    page = render(sections, page_meta(art))
    ev.stop_on_failures(page_problems(page, sections))
    tmp = tmp_path(path)
    tmp.write_text(page, encoding="utf-8")
    finish(tmp, path)


if __name__ == "__main__":
    main()
