"""Write the page "Resort groups": do runs in groups of several resorts differ from runs in groups with one resort?

The model compares every run with its group, a resort with its neighbours (run_groups.py), and some groups join several
resorts. If runs in such groups were different ones, at the same official rating, a comparison within the group would
mean something else there. For every variable of the dataset, and for all runs or those of one official rating, the page
shows how the values are spread in both kinds of group (a histogram and a Q-Q plot, or pies for a variable without an
order) and measures how alike they are (group_stats.py). A table at the top does so for the variables that matter most
to the candidates.

Input, in <data-dir>/model/: difficulty_model_data.csv. With --quick the other files are those in model/quick/:
candidates.json (is the final test done?), metrics.json (which variables matter most) or, without it,
variable_analysis.csv, and development.json (only to warn when it is from another training).
Output: difficulty_model_groups.html, beside the other pages of the dashboard. It needs no network.

Until the final test of the present candidates is done, and always with --quick, only development runs are used. It fits
and scores nothing. A full run takes under a minute. It is skipped when neither a file it reads nor a script has changed.

Usage:
  python difficulty_model/group_page.py [--data-dir PATH] [--force] [--report] [--quick]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from pathlib import Path

import pandas as pd
import plotly
from jinja2 import Environment
from markupsafe import Markup
from plotly.offline import get_plotlyjs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import clean_dataset  # noqa: E402
import evaluate_models as ev  # noqa: E402
import group_stats as gs  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import process_pages as pp  # noqa: E402
import process_text as pt  # noqa: E402
import train_models as tm  # noqa: E402
from common import DEFAULT_DATA_DIR, finish, now_iso, read_json, setup_logging, tmp_path  # noqa: E402

log = logging.getLogger(__name__)

OUTPUT_NAME = md.PAGES["groups"][0]
MAX_PAGE_MB = 10            # a page bigger than this is not written; the plotly library alone is about 5 MB
TOP_PREDICTORS = 10         # most important predictors of each candidate in the table at the top
TOP_STRONGEST = 15          # variables in that table while no test tells what matters to the candidates
CHART_HEIGHT, PIE_HEIGHT = 380, 260     # pixels

SET_NAMES = {gs.SINGLE: "One resort", gs.MULTI: "Several resorts", gs.NONE: "No named resort"}
SET_TEXTS = {  # what each set is
    gs.SINGLE: "All runs of the group that name a resort name the same one.",
    gs.MULTI: "The group joins two or more resorts, because their runs come close to each other.",
    gs.NONE: "No run of the group names a resort. These runs are drawn in the charts, but not part of any measure."}
SET_COLORS = {gs.SINGLE: "#257de0", gs.MULTI: "#f47230", gs.NONE: "#8f8f8f"}       # clear for colour-blind readers in both themes
PIE_COLORS = ("#c2c2c2", "#6a4ce2", "#c44a08", "#1757ac", "#008a17")    # of the categories in their order; also clear, side by side

RATING_KEY = "official_rating"          # name of the official rating on the page and in its address; the column is gs.RATING
RATING_NAME = "Official rating"
ALL = "all"                             # name of "all difficulties" in the address; the others are mc.CLASS_NAMES
DIFFICULTIES = {ALL: "All difficulties"} | {name: name.capitalize() for name in mc.CLASS_NAMES}
CATEGORY_WORDS = {  # categorical variable -> its values, in the order of the slices, and what each is called
    "is_area": {0: "mapped as a line", 1: "mapped as an area"}, "country": {"US": "United States", "CA": "Canada"},
    "grooming_cat": {name: name for name in ("untagged", "classic", "mogul", "backcountry", "other")},
    gs.RATING: dict(enumerate(mc.CLASS_NAMES))}
YES_NO = {0: "no", 1: "yes"}            # the values of all other categorical variables
UNITS = {"_deg": "degrees", "_pct": "%", "_m": "m"}     # end of a column name -> unit of its values
OTHER_UNITS = {"lat": "degrees", "lon": "degrees", "grp_slope_p90_median": "degrees", "grp_slope_p90_iqr": "degrees",
               "grp_n_runs": "runs", "n_parts": "parts"}
COUNTED = ("runs", "parts")             # units of whole things
MEASURES = {  # measure of group_stats.compare -> its name
    "ks": "Kolmogorov-Smirnov distance D", "v": "Cramér's V", "chi2": "Pearson's chi-squared",
    "psi": "Population stability index (PSI)", "medians": "Difference of the medians"}
SHORT_REASONS = {"no_runs": "no runs", "few_runs": "too few runs", "few_groups": "too few groups", "one_value": "one value"}
CLOSED_TITLE = "The test runs are left out"
CHOSEN_BY = {  # how the variables of the table at the top were chosen -> what the page says about it
    "test": f"The official rating comes first. Then come the {TOP_PREDICTORS} variables of each candidate that matter most to it: "
            "those that make its ratings worse by the most when their values are shuffled among the runs it is tested on.",
    "analysis": f"The official rating comes first. Then come the {TOP_STRONGEST} variables that say most about the rating by "
                "themselves (the information value, on development runs), because there are no test results of the present "
                "candidates."}


# ---------------------------------------------------------------- input

def all_columns() -> list[str]:
    """The variables of the dataset, in the order of their blocks. The official rating is not among them."""
    return [column for columns in mc.BLOCKS.values() for column in columns]


def read_inputs(data: Path, quick: bool) -> dict:
    """Read what decides which runs and variables the page shows, but not the runs themselves.

    Args:
        data: The pipeline's data directory (--data-dir).
        quick: Whether to go by the results of a --quick run.

    Returns:
        A dict with quick, data_path (the dataset), frozen, development and metrics (contents of the JSON files, None for a
        missing one, and for metrics that are about other candidates), results_problem (a sentence that says so, or ""),
        opened (whether the test runs may be used), important (the variables for the table at the top, the most important
        first), chosen_by (a text that says how they were chosen) and signatures (size and time of last change of every file
        that was found).

    Raises:
        SystemExit: There is no dataset, or nothing tells which variables are important.
    """
    folder, data_path = mc.model_dir(data, quick), mc.model_dir(data) / tm.DATA_NAME
    if not data_path.exists():
        sys.exit(f"No {data_path}. Run difficulty_model/clean_dataset.py first.")
    files = {name: folder / name for name in ("candidates.json", "development.json", "metrics.json", "variable_analysis.csv")}
    files[tm.DATA_NAME] = data_path
    frozen, development, metrics = (read_json(files[name]) for name in ("candidates.json", "development.json", "metrics.json"))
    problem = md.results_problem(frozen, metrics)
    if problem:
        metrics = None
    importance = ((metrics or {}).get("interpretation") or {}).get("importance")
    if importance:
        important = gs.important_variables(importance, all_columns(), TOP_PREDICTORS)
    elif files["variable_analysis.csv"].exists():
        important = gs.strongest_variables(pd.read_csv(files["variable_analysis.csv"]), all_columns(), TOP_STRONGEST)
    else:
        sys.exit(f"No results in {folder}. Run {md.train_command(quick)} first.")
    opened = (not quick and frozen is not None and md.was_tested(frozen)        # was_tested also copes with a file without its key
              and clean_dataset.final_test_done(folder, data_path))
    stats = {name: path.stat() for name, path in files.items() if path.exists()}
    return {"quick": quick, "data_path": data_path, "frozen": frozen, "development": development, "metrics": metrics,
            "results_problem": problem, "opened": opened,
            "important": important, "chosen_by": CHOSEN_BY["test" if importance else "analysis"],
            "signatures": {name: [stat.st_size, stat.st_mtime_ns] for name, stat in stats.items()}}


def rules(inputs: dict) -> dict:
    """Collect all that decides what the page looks like.

    Args:
        inputs: What read_inputs gave.

    Returns:
        A dict with quick, signatures (of the files that were read), plotly (its version) and code_md5: the md5 of every script
        of both folders, because the definitions of the variables quote settings of many of them.
    """
    return {"code_md5": pp.rules()["code_md5"], "plotly": plotly.__version__, "quick": inputs["quick"],
            "signatures": inputs["signatures"]}


def rules_hash(inputs: dict) -> str:
    """The md5 of rules(). It is stored in the page, which is built again when it changes."""
    return hashlib.md5(json.dumps(rules(inputs), sort_keys=True).encode()).hexdigest()


def closed_reason(frozen: dict | None, metrics: dict | None, quick: bool) -> str:
    """Say why the runs of the test sets are left out.

    Args:
        frozen: The content of candidates.json, or None.
        metrics: The content of metrics.json, or None.
        quick: Whether this is the page of a quick run.

    Returns:
        One or more sentences with their full stops. Only while the test is still to come do they say that it is.
    """
    if quick:
        return "A quick run never looks at the real test runs. This page compares development runs only."
    if frozen is not None and md.was_tested(frozen):
        return ("The candidates were tested, but difficulty_model_data.csv has other runs than the dataset they were tested on, or "
                "divides them in another way. So some of its test runs may never have been tested, and nobody may look at their "
                "ratings. This page compares development runs only.")
    state = "There are no candidates yet" if frozen is None else md.opening_words(frozen, metrics, quick)
    return (f"{state}. Until the test of the present candidates is finished, nobody may look at the ratings of the runs that were set "
            "aside for it. This page compares development runs only. Build it again after the test.")


def warnings_of(inputs: dict) -> list[tuple[str, str]]:
    """What a reader must know before believing the page, in the words of the dashboard where it has any.

    Args:
        inputs: What read_inputs gave.

    Returns:
        (title, text) of each warning, the most important first.
    """
    frozen, development, metrics = (inputs[name] for name in ("frozen", "development", "metrics"))
    training = md.training_problem(frozen, development)
    texts = {
        "quick": "This page goes with a --quick run: a smoke test. Which variables count as the most important ones means "
                 "nothing here." if inputs["quick"] else "",
        "training": training, "results": inputs["results_problem"],
        "data": md.data_problem(frozen, None if training else development, metrics, inputs["signatures"][tm.DATA_NAME])}
    found = [(md.BANNER_TITLES[about], text) for about, text in texts.items() if text]
    return found + ([] if inputs["opened"] else [(CLOSED_TITLE, closed_reason(frozen, metrics, inputs["quick"]))])


def chosen_runs(df: pd.DataFrame, opened: bool) -> pd.DataFrame:
    """The runs that are compared.

    Args:
        df: The dataset (difficulty_model_data.csv).
        opened: Whether the runs of the test sets may be used.

    Returns:
        All rated runs that were not dropped, or only the development runs among them.
    """
    rated = df[df["status"] == "model"]
    return rated if opened else rated[rated["split"] == "dev"]


# ---------------------------------------------------------------- the variables

def key_of(column: str) -> str:
    """The name of a column in the page and its address."""
    return RATING_KEY if column == gs.RATING else column


def column_of(key: str) -> str:
    """The column that a name in the page stands for."""
    return gs.RATING if key == RATING_KEY else key


def label_of(column: str) -> str:
    """What the page calls a variable: its column name, as on all other pages."""
    return RATING_NAME if column == gs.RATING else column


def words_of(column: str) -> dict:
    """The values of a categorical variable, in the order of the slices, and what the page calls each."""
    return CATEGORY_WORDS.get(column, YES_NO)


def unit_of(column: str) -> str:
    """The unit of a numerical variable, or "" for one without."""
    return OTHER_UNITS.get(column) or next((unit for end, unit in UNITS.items() if column.endswith(end)), "")


def definition(column: str) -> str:
    """What a variable is, as plain text: the definition on the process pages."""
    if column == gs.RATING:
        return md.RATING_NOTE
    step = next(step for step in pt.STEPS if step.key == "dataset")
    return pp.fill(pt.PREDICTORS[column], step, {}).striptags().replace("†", "")      # the mark is explained on those pages only


def ready(runs: pd.DataFrame, column: str) -> pd.Series:
    """The values of a variable as they are compared and shown.

    Args:
        runs: Runs of the dataset.
        column: The variable.

    Returns:
        Numbers as they are; for a categorical variable the words of each value (words_of).

    Raises:
        SystemExit: A categorical variable has a value without a word.
    """
    if not gs.is_categorical(column):
        return runs[column]
    unknown = set(runs[column].dropna()) - set(words_of(column))
    if unknown:
        sys.exit(f"{column} has values that group_page.py has no words for: {', '.join(map(str, unknown))}. Add them to "
                 "CATEGORY_WORDS.")
    return runs[column].map(words_of(column))


# ---------------------------------------------------------------- words and numbers

def short(values: object) -> object:
    """Round numbers to five digits that count, to keep the page small.

    Args:
        values: A number, a list of numbers, a dict of either, or None.

    Returns:
        The same, rounded.
    """
    if isinstance(values, dict):
        return {key: short(value) for key, value in values.items()}
    if isinstance(values, list):
        return [short(value) for value in values]
    return values if values is None or isinstance(values, bool) else float(f"{values:.5g}")


def number_text(value: float, unit: str = "", sign: bool = False) -> str:
    """Write a number with about three digits that count.

    Args:
        value: The number.
        unit: Its unit (unit_of), or "".
        sign: Whether to write a plus before a number above 0.

    Returns:
        For example "24.1 degrees", "+1,532 m", "12.5%" or, of whole things (COUNTED), "1 part".
    """
    whole = not value or unit in COUNTED and float(value).is_integer()
    digits = 0 if whole else min(max(2 - math.floor(math.log10(abs(value))), 0), 4)
    text = f"{value:{'+' if sign and value else ''},.{digits}f}"
    return text + (unit if unit == "%" else f" {unit.removesuffix('s') if text.lstrip('+-') == '1' else unit}" if unit else "")


def set_shares(shares: dict[str, float | None]) -> str:
    """Write one share per set.

    Args:
        shares: The share of each set (group_stats.SETS), None for one without runs.

    Returns:
        For example "3.1% (one resort), 2.0% (several resorts)". A set without runs is left out.
    """
    return ", ".join(f"{share:.1%} ({SET_NAMES[kind].lower()})" for kind, share in shares.items() if share is not None)


def of_difficulty(difficulty: str) -> str:
    """Name the runs of a choice at the start of a sentence."""
    return "Over all difficulties together," if difficulty == ALL else f"Among the runs rated {difficulty},"


def verdict_of(column: str, difficulty: str, measures: dict) -> dict:
    """Say in words whether the two sets differ.

    Args:
        column: The variable.
        difficulty: The choice of runs (DIFFICULTIES).
        measures: What group_stats.compare gave.

    Returns:
        A dict with status ("differs", "unclear" or "none", for no verdict), title (the answer in a few words) and text (why).
    """
    n_single, n_multi, groups_single, groups_multi = (measures[name] for name in (
        "n_single", "n_multi", "groups_single", "groups_multi"))
    reason = measures.get("reason")
    if reason:
        lacking = SET_NAMES[gs.SINGLE if n_single < n_multi else gs.MULTI].lower()
        return {"status": "none", "title": "Too little data." if reason.startswith("few") else "Nothing to compare.", "text": {
            "no_runs": f"There is no run of this choice in groups with {lacking}.",
            "few_runs": f"There are {n_single:,} runs in groups with one resort and {n_multi:,} runs in groups with several. "
                        f"Each side needs at least {gs.MIN_RUNS}.",
            "few_groups": f"The runs are from {groups_single:,} groups with one resort and {groups_multi:,} groups with several. "
                          f"Each side needs at least {gs.MIN_GROUPS}.",
            "one_value": ("The runs were chosen by their official rating, so it is the same for all of them."
                          if column == gs.RATING and difficulty != ALL else
                          "All runs in groups with one resort and in groups with several have the same value.")}[reason]}
    if not gs.has_verdict(column, difficulty == ALL):
        return {"status": "none", "title": "No verdict.", "text": (
            "This figure describes the group itself and not the run. Groups with several resorts are larger by what they are, so a "
            "difference here says nothing about their runs."
            if column in gs.GROUP_FIGURES else
            "This figure compares a run with its own group. Over all difficulties together, how it is spread comes from the way it "
            "is worked out and says little about the runs. Ranks, for example, run evenly from low to high in every group. Choose one "
            "difficulty for a verdict.")}
    name = "v" if gs.is_categorical(column) else "ks"
    value, chance, p = (measures[key] for key in (name, f"{name}_chance", f"{name}_group_p"))
    measured = f"{'' if name == 'v' else 'the '}{MEASURES[name]} is {value:.3f}"
    if p < gs.ALPHA:
        return {"status": "differs", "title": "Different.", "text":
                f"{of_difficulty(difficulty)} runs in groups with several resorts differ from runs in groups with one resort by "
                f"more than chance explains: {measured}. When the labels "
                f"\"one resort\" and \"several resorts\" are dealt to the groups at random, it is that large in only {p:.1%} of "
                "the cases."}
    return {"status": "unclear", "title": "No clear difference.", "text":
            f"{of_difficulty(difficulty)} {measured}, which is within what chance gives. When the labels \"one resort\" and "
            f"\"several resorts\" are dealt to the groups at random, it is at least that large in {p:.0%} of the cases, and "
            f"{chance:.3f} or more in {gs.ALPHA:.0%} of them. That does not prove that the runs of both kinds of group are "
            f"alike: {groups_multi} groups with several resorts are too few to see a small difference."}


def measure_rows(column: str, difficulty: str, measures: dict) -> list[dict]:
    """The rows of the table below the charts.

    Args:
        column: The variable.
        difficulty: The choice of runs (DIFFICULTIES).
        measures: What group_stats.compare gave.

    Returns:
        One dict of texts per measure: name, value, chance (what random labels reach in ALPHA of the cases), group_p, run_p and
        says (how to read it). Without a verdict there are no p values; without measures there are no rows.
    """
    if "reason" in measures:
        return []
    judged, numbers = gs.has_verdict(column, difficulty == ALL), not gs.is_categorical(column)
    kinds = measures["chi2_df"] + 1
    freedom = f"{measures['chi2_df']} degree{'' if measures['chi2_df'] == 1 else 's'} of freedom"
    sorted_into = (f"the {kinds} categories." if not numbers else f"{kinds} bins with about equal numbers of runs."
                   if kinds == gs.CHI2_BINS else
                   f"{kinds} bins. Runs with the same value stay in one bin, so the bins are not of equal size.")
    reference = " For this measure the bins are made from the groups with one resort." if numbers else ""

    def row(name: str, value: str, says: str, run_p: float | None = None) -> dict:
        """One measure; its chance level and its p value by groups are looked up."""
        values = {"chance": measures.get(f"{name}_chance"), "group_p": measures.get(f"{name}_group_p"), "run_p": run_p}
        return {"name": MEASURES[name], "value": value, "says": says} | {
            key: md.cell(found if judged else None, "number" if key == "chance" else "p")["text"] for key, found in values.items()}

    rows = [
        row("v", f"{measures['v']:.3f}",
            "How far groups with one resort and groups with several lie apart in their shares of runs in "
            f"{sorted_into} 0: the same shares; 1: nothing in common."),
        row("chi2", f"{measures['chi2']:,.1f}",
            f"The same comparison as a test with {freedom}. It grows with the number of runs, so Cramér's V tells how large the "
            "difference is.", measures["chi2_p"]),
        row("psi", f"{measures['psi']:.3f}",
            "How much these shares shift from groups with one resort to groups with several. By the usual reading, under 0.10 is "
            f"stable and over 0.25 is a clear shift.{reference}")]
    if numbers:
        unit, medians = unit_of(column), [measures["median_single"], measures["median_multi"]]
        rows = [
            row("ks", f"{measures['ks']:.3f}",
                "The share of runs below a value differs by at most this much between groups with one resort and groups with "
                "several, whichever value one takes. 0: spread alike; 1: no overlap.", measures["ks_p"]),
            *rows,
            row("medians", number_text(medians[1] - medians[0], "points" if unit == "%" else unit, sign=True),
                f"The run in the middle has {number_text(medians[0], unit)} in groups with one resort and "
                f"{number_text(medians[1], unit)} in groups with several.")]
    return rows


# ---------------------------------------------------------------- the comparison

def view_of(values: pd.Series, kinds: pd.Series, column: str, difficulty: str, measures: dict) -> dict:
    """What the page shows of one variable at one difficulty.

    Args:
        values: The variable for each run of the choice (ready).
        kinds: The set of each of these runs.
        column: The variable.
        difficulty: The choice of runs (DIFFICULTIES).
        measures: What group_stats.compare gave for them.

    Returns:
        A dict with runs (number of runs per set), notes (sentences about runs that a chart leaves out), verdict (verdict_of),
        measures (measure_rows), and for numbers hist (group_stats.histogram), percentiles and gaps (what stands in the place of
        the histogram and of the Q-Q plot when it can't be drawn, else ""), for a categorical variable shares
        (group_stats.category_shares, without the runs that have no value, because there are none).
    """
    runs = {kind: int((kinds == kind).sum()) for kind in gs.SETS}
    view = {"runs": runs, "notes": [], "verdict": verdict_of(column, difficulty, measures),
            "measures": measure_rows(column, difficulty, measures)}
    if gs.is_categorical(column):
        shares = gs.category_shares(values, kinds, list(words_of(column).values()))
        return view | {"shares": {kind: own and short(own[:-1]) for kind, own in shares.items()}}
    known = values.notna()
    drawn, zeros = gs.without_zeros({kind: values[known & (kinds == kind)].to_numpy(float) for kind in gs.SETS})
    if zeros:
        left = ", ".join(f"{len(own):,} ({SET_NAMES[kind].lower()})" for kind, own in drawn.items() if runs[kind])
        view["notes"].append("More than half of the runs are at 0. The charts leave them out, because nothing else could be seen. "
                             f"Share of the runs at 0: {set_shares(zeros)}. Runs that are drawn: {left}. The measures count all "
                             "runs.")
    if not known.all():
        gaps = {kind: float((~known)[kinds == kind].mean()) if runs[kind] else None for kind in gs.SETS}
        view["notes"].append(f"Runs without a value are left out everywhere. Their share: {set_shares(gaps)}.")
    points, enough = gs.percentiles(drawn), gs.MIN_RUNS
    nothing = "All runs of this choice are at 0." if zeros and not sum(map(len, drawn.values())) else (
        "" if any(map(len, drawn.values())) else "No run of this choice has a value.")
    lacking = points[gs.SINGLE] is None or points[gs.MULTI] is None         # the two that are compared
    left = " that are not at 0" if zeros else ""
    few = nothing or (f"Too few runs{left} for a Q-Q plot: there are {len(drawn[gs.SINGLE]):,} runs in groups with one resort and "
                      f"{len(drawn[gs.MULTI]):,} in groups with several, and it needs {enough} of each." if lacking else "")
    if not few and points[gs.NONE] is None and len(drawn[gs.NONE]):
        view["notes"].append("The Q-Q plot leaves out groups with no named resort, because they have only "
                             f"{len(drawn[gs.NONE])} runs to draw.")
    return view | {"hist": short(gs.histogram(drawn)), "percentiles": short(points),
                   "gaps": {"histogram": nothing, "quantiles": few}}


def set_facts(df: pd.DataFrame, runs: pd.DataFrame, kinds: pd.Series) -> dict[str, dict]:
    """Count the groups and runs of each set.

    Args:
        df: The whole dataset.
        runs: The runs that are compared (chosen_runs).
        kinds: The set of each group of df (group_stats.group_kinds).

    Returns:
        Per set a dict with runs and groups. Only groups with a run that is compared count.
    """
    groups = runs["group_id"].value_counts()
    return {kind: {"runs": int(groups[kinds[groups.index] == kind].sum()), "groups": int((kinds[groups.index] == kind).sum())}
            for kind in gs.SETS}


def resort_list(names: pd.Series) -> str:
    """The resorts of a group in one text, the one with the most runs first."""
    return ", ".join(names.value_counts().sort_index().sort_values(ascending=False, kind="stable").index)


def joined_groups(df: pd.DataFrame, runs: pd.DataFrame) -> list[dict]:
    """List the resorts that go by several names in one group and count as one here (group_stats.SAME_RESORT).

    Args:
        df: The whole dataset.
        runs: The runs that are compared (chosen_runs).

    Returns:
        A dict per resort with resort (what it counts as), names (as they are in the map) and runs (how many of runs its group has).
    """
    named = df.dropna(subset="resort")
    counted = named["resort"].replace(gs.SAME_RESORT)
    found = []
    for (group, resort), names in named["resort"].groupby([named["group_id"], counted]):
        if names.nunique() > 1:
            found.append({"resort": resort, "names": ", ".join(sorted(names.unique())),
                          "runs": int((runs["group_id"] == group).sum())})
    return sorted(found, key=lambda row: row["resort"])


def unknown_names(df: pd.DataFrame) -> list[str]:
    """The names in group_stats.SAME_RESORT that no run has. A resort may have been renamed in the map."""
    return sorted(set(gs.SAME_RESORT) - set(df["resort"].dropna()))


def compare_all(df: pd.DataFrame, opened: bool, important: list[str]) -> dict:
    """Compare the two sets in every variable, over all runs and at each difficulty.

    Args:
        df: The dataset (difficulty_model_data.csv).
        opened: Whether the runs of the test sets may be used.
        important: The variables for the table at the top, without the official rating.

    Returns:
        A dict with
          results: column -> difficulty -> what group_stats.compare gave.
          important: the columns of the table at the top, the official rating first.
          left_out: columns that are the same for every run, and so are not shown.
          sets: set_facts. opened: as given.
          multi_groups: a dict per group with several resorts, the largest first: resorts, runs and share (of the runs of
            all these groups).
          joined: joined_groups.
          largest_groups: how many groups of the largest size class have one resort and how many have several.
          data: what the script of the page gets: difficulties, sets (name and colour), choices (the list to pick a variable
            from: heading and names), variables, start (the first one shown) and percentiles.
    """
    runs = chosen_runs(df, opened)
    kinds, sizes = gs.group_kinds(df), gs.size_classes(runs["group_id"])
    of_run = runs["group_id"].map(kinds)
    choices = {ALL: slice(None)} | {name: runs["y"] == k for k, name in enumerate(mc.CLASS_NAMES)}
    columns = [gs.RATING, *all_columns()]
    left_out = [column for column in columns if runs[column].nunique() < 2]
    results, variables = {}, {}
    for column in columns:
        if column in left_out:
            continue
        values, categorical = ready(runs, column), gs.is_categorical(column)
        words = list(words_of(column).values()) if categorical else None
        results[column] = {name: gs.compare(values[rows], runs["group_id"][rows], kinds, sizes, words)
                           for name, rows in choices.items()}
        variables[key_of(column)] = {
            "label": label_of(column), "about": definition(column),
            "views": {name: view_of(values[rows], of_run[rows], column, name, results[column][name])
                      for name, rows in choices.items()}} | (
            {"categories": words, "colors": list(md.CLASS_COLORS if column == gs.RATING else PIE_COLORS[:len(words)])}
            if categorical else {"unit": unit_of(column)})

    important = [gs.RATING, *(column for column in important if column in results)]
    lists = [["Most important", [key_of(column) for column in important]]]
    lists += [[md.BLOCK_NAMES[block].capitalize() if block != "F" else md.BLOCK_NAMES[block],
               [column for column in own if column in results and column not in important]] for block, own in mc.BLOCKS.items()]
    named = runs.assign(resort=runs["resort"].replace(gs.SAME_RESORT))
    multi = [{"resorts": resort_list(df.loc[df["group_id"] == group, "resort"].replace(gs.SAME_RESORT)), "runs": len(own)}
             for group, own in named.groupby("group_id") if kinds[group] == gs.MULTI]
    total = sum(row["runs"] for row in multi)
    top_class = kinds[sizes.index[sizes == len(gs.SIZE_LIMITS)]]
    start = next((column for column in important if not gs.is_categorical(column) and gs.has_verdict(column, True)), important[0])
    return {
        "results": results, "important": important, "left_out": left_out, "sets": set_facts(df, runs, kinds), "opened": opened,
        "multi_groups": sorted((row | {"share": row["runs"] / total} for row in multi), key=lambda row: -row["runs"]),
        "joined": joined_groups(df, runs), "largest_groups": {kind: int((top_class == kind).sum()) for kind in (gs.SINGLE, gs.MULTI)},
        "data": {"difficulties": list(DIFFICULTIES.items()), "choices": [entry for entry in lists if entry[1]],
                 "sets": {kind: {"name": SET_NAMES[kind], "color": SET_COLORS[kind]} for kind in gs.SETS},
                 "variables": variables, "start": key_of(start), "percentiles": list(gs.PERCENTILES)}}


# ---------------------------------------------------------------- the tables that don't change

def difficulty_cell(column: str, measures: dict) -> dict:
    """Write the cell of one difficulty in the table at the top.

    Args:
        column: The variable.
        measures: What group_stats.compare gave for it at this difficulty.

    Returns:
        A cell (model_dashboard.cell) with D or V, and below it the p value from the relabelled groups, or why there is none.
    """
    if "reason" in measures:
        return {"text": md.DASH, "sort": None, "detail": SHORT_REASONS[measures["reason"]]}
    name = "v" if gs.is_categorical(column) else "ks"
    if not gs.has_verdict(column, all_ratings=False):
        return md.cell(measures[name], "number") | {"detail": ""}
    p = measures[f"{name}_group_p"]
    return md.cell(measures[name], "number") | {"detail": f"p {md.FORMATS['p'](p)}"} | ({"status": "warning"} if p < gs.ALPHA else {})


def top_table(results: dict[str, dict[str, dict]], important: list[str]) -> dict:
    """The table at the top: how alike the two sets are in the variables that matter most.

    Args:
        results: What group_stats.compare gave for each column and difficulty (compare_all).
        important: The columns to show, in this order.

    Returns:
        A table (model_dashboard.make_table).
    """
    records, tested = [], []
    for column in important:
        every, judged = results[column][ALL], gs.has_verdict(column, all_ratings=True)
        name = "v" if gs.is_categorical(column) else "ks"
        chance, group_p, run_p = (every.get(key) if judged else None for key in (
            f"{name}_chance", f"{name}_group_p", "chi2_p" if name == "v" else "ks_p"))
        used = md.cell(every.get(name), "number") | ({"status": "warning"} if group_p is not None and group_p < gs.ALPHA else {})
        own = {label: results[column][label] for label in mc.CLASS_NAMES}
        ps = {label: measures[f"{name}_group_p"] for label, measures in own.items()
              if "reason" not in measures and gs.has_verdict(column, all_ratings=False)}
        tested += ps.values()
        differs = [label for label, p in ps.items() if p < gs.ALPHA]
        answer = ("no verdict" if column in gs.GROUP_FIGURES else ", ".join(differs) if differs else
                  "none of the four" if len(ps) == len(own) else f"none of the {len(ps)} tested" if ps else None)
        records.append({
            "variable": {"text": label_of(column), "sort": label_of(column), "href": f"#v={key_of(column)}",
                         "title": definition(column)},
            "ks": used if name == "ks" else None, "v": used if name == "v" else every.get("v"), "chance": chance,
            "group_p": group_p, "run_p": run_p, "psi": every.get("psi"),
            "chi2": md.cell(every.get("chi2"), "count") | {"detail": f"{every['chi2_df']} df" if "chi2_df" in every else ""},
            "differs": answer} | {label: difficulty_cell(column, measures) for label, measures in own.items()})
    under = sum(p < gs.ALPHA for p in tested)
    return md.make_table(
        "Most important variables, across all difficulties",
        "The columns up to PSI are about the runs of all difficulties together, the four after it about one difficulty each: "
        "D for a number, V for a variable without an order, and below it the p value from the relabelled groups. ▲ marks a p "
        f"value under {gs.ALPHA:.2f}. \"Chance reaches\" is what D or V reaches in {gs.ALPHA:.0%} of the cases when the labels "
        "\"one resort\" and \"several resorts\" are dealt to the groups at random. df are the degrees of freedom of chi-squared. "
        "Choose a variable to see its charts below.",
        [("Variable", "variable", "text"), ("KS distance D", "ks", "number"), ("Cramér's V", "v", "number"),
         ("Chance reaches", "chance", "number"), ("p, groups relabelled", "group_p", "p"), ("p, runs independent", "run_p", "p"),
         ("Pearson's chi-squared", "chi2", "count"), ("PSI", "psi", "number"),
         *((label.capitalize(), label, "number") for label in mc.CLASS_NAMES), ("Differs at", "differs", "text")], records,
        note=f"The four columns of single difficulties hold {len(tested)} p values. Even if runs in groups with one resort and in "
             f"groups with several never differed, about {len(tested) * gs.ALPHA:.0f} of them would be under {gs.ALPHA:.2f} by chance; "
             f"here {under} {'is' if under == 1 else 'are'}. So one such value alone says little. \"No verdict\" stands where a figure "
             "describes the group itself, which differs by what is compared. Figures that compare a run with its group, such as "
             "ranks, have no p value over all difficulties: how they are spread there comes from the way they are worked out. The "
             "official rating has none at a single difficulty, where it is one value.")


def sets_table(made: dict) -> dict:
    """The table of the three sets, with the number of their groups and runs."""
    return md.make_table("The three sets", "Only rated runs count.", [
        ("Groups with", "name", "text"), ("Groups", "groups", "count"), ("Rated runs", "runs", "count"),
        ("What it means", "text", "text")],
        [{"name": {"text": SET_NAMES[kind], "sort": SET_NAMES[kind], "model": kind}, "text": SET_TEXTS[kind]} | facts
         for kind, facts in made["sets"].items()])


def group_tables(made: dict) -> list[dict]:
    """Make the tables of the folded lists.

    Args:
        made: What compare_all gave.

    Returns:
        The table (model_dashboard.make_table) of the groups with several resorts and, if there are any, that of the resorts that go
        by several names.
    """
    return [md.make_table("The groups with several resorts", "Share: part of the rated runs of all these groups together.", [
        ("Resorts", "resorts", "text"), ("Rated runs", "runs", "count"), ("Share", "share", "share")], made["multi_groups"])] + (
        [md.make_table("Resorts that count as one although the map has several names", "Their groups are among those with one resort, "
                       "unless another resort is in the group too.", [
                           ("Resort", "resort", "text"), ("Names in OpenStreetMap", "names", "text"),
                           ("Rated runs of the group", "runs", "count")],
                       made["joined"])] if made["joined"] else [])


def called_different(results: dict[str, dict[str, dict]]) -> dict:
    """Count how many comparisons each of the two p values calls different.

    Args:
        results: What group_stats.compare gave for each column and difficulty (compare_all).

    Returns:
        A dict with tested (number of comparisons that get a verdict), and the share of them with a p value under ALPHA: groups (from
        the relabelled groups) and runs (the usual one). Of numbers the p value of D counts, of categories that of the table.
    """
    pairs = []
    for column, own in results.items():
        by_group, by_run = ("v_group_p", "chi2_p") if gs.is_categorical(column) else ("ks_group_p", "ks_p")
        pairs += [(measures[by_group], measures[by_run]) for name, measures in own.items()
                  if "reason" not in measures and gs.has_verdict(column, name == ALL)]
    shares = [sum(pair[i] < gs.ALPHA for pair in pairs) / max(len(pairs), 1) for i in (0, 1)]
    return {"tested": len(pairs), "groups": shares[0], "runs": shares[1]}


def points_to_know(made: dict) -> list[str]:
    """What to keep in mind, worked out from the data.

    Args:
        made: What compare_all gave.

    Returns:
        One text per point.
    """
    calls, limits = called_different(made["results"]), gs.SIZE_LIMITS
    classes = ", ".join([f"under {limits[0]}", *(f"{low} to {high - 1}" for low, high in zip(limits, limits[1:]))])
    points = [
        f"<strong>Use the p value from the relabelled groups.</strong> It tells how often a difference at least as large comes about "
        f"when the labels \"one resort\" and \"several resorts\" are dealt to the groups at random, {gs.DRAWS:,} times. The usual p "
        "value (\"runs independent\") treats every run as a separate observation. Runs of one resort are alike, so it is far too "
        f"small here: it calls {calls['runs']:.0%} of the {calls['tested']} comparisons on this page different, the one from the "
        f"relabelled groups {calls['groups']:.0%}.",
        "<strong>Size is taken into account.</strong> Groups with several resorts are larger, and larger resorts are steeper, whoever "
        f"their neighbours are. So the labels are only exchanged within classes of size: groups with {classes}, and {limits[-1]} or "
        "more rated runs."]
    if made["multi_groups"]:
        largest, counts = made["multi_groups"][0], made["largest_groups"]
        points += [
            f"<strong>One place weighs heavily.</strong> {Markup.escape(largest['resorts'])}: this one group holds "
            f"{largest['share']:.0%} of all runs in groups with several resorts. What is special about it looks like a difference "
            "between groups with one resort and groups with several.",
            f"<strong>There are few such groups.</strong> {made['sets'][gs.MULTI]['groups']} groups have several resorts, so only a "
            f"large difference can be told from chance. Of the groups with {limits[-1]} rated runs or more, "
            f"{counts[gs.SINGLE]} have one resort and {counts[gs.MULTI]} have several."]
    if made["opened"]:
        points.append("<strong>The test runs are included.</strong> So if this page leads to another way of comparing runs with their "
                      "group, the two test sets can't confirm that it is better: they have been looked at.")
    return points


# ---------------------------------------------------------------- the page

LOGIC_JS = r"""
// Everything here works without the page. A choice is { v: name of a variable, d: name of a difficulty }.
const chosen = (hash, data, now) => {           // what an address asks for; what it lacks or gets wrong stays as it is
  const asked = Object.fromEntries(hash.slice(1).split("&").map(part => part.split("=")));
  return { v: Object.hasOwn(data.variables, asked.v) ? asked.v : now.v,
           d: data.difficulties.some(([name]) => name === asked.d) ? asked.d : now.d }; };
const addressOf = ({ v, d }) => `#v=${v}&d=${d}`;
const plain = value => Math.abs(value) >= 1000 ? Math.round(value).toLocaleString("en-US")
  : value.toLocaleString("en-US", { maximumSignificantDigits: 3 });
const percent = share => (100 * share).toFixed(1) + "%";
const withUnit = (text, unit) => text + (unit === "%" ? "%" : unit ? " " + (text === "1" ? unit.replace(/s$/, "") : unit) : "");
const axisTitle = variable => variable.label + (variable.unit ? ` (${variable.unit})` : "");

const barRange = ({ edges, below, above }, i, unit) => i === 0 && below ? "under " + withUnit(plain(edges[1]), unit)
  : i === edges.length - 2 && above ? withUnit(plain(edges[i]), unit) + " or more"
  : plain(edges[i]) + " to " + withUnit(plain(edges[i + 1]), unit);

function histogramFigure(variable, view, sets) {        // bars for the two sets that are compared, an outline for each set
  const { edges, shares } = view.hist, traces = [];
  const x = edges.slice(1).map((edge, i) => (edges[i] + edge) / 2), width = edges.slice(1).map((edge, i) => edge - edges[i]);
  const ranges = x.map((_, i) => barRange(view.hist, i, variable.unit));
  for (const [kind, { name, color }] of Object.entries(sets)) {
    if (!shares[kind]) continue;
    const drawn = kind !== "none";                      // the third set is an outline alone; its bars are there for the pointer
    traces.push({ type: "bar", name, legendgroup: kind, showlegend: drawn, x, y: shares[kind], width, marker: { color },
      opacity: drawn ? 0.4 : 0, customdata: ranges, hovertemplate: "%{customdata}: %{y:.1%}<extra>" + name + "</extra>" });
    traces.push({ type: "scatter", mode: "lines", name, legendgroup: kind, showlegend: !drawn, hoverinfo: "skip",
      line: { color, width: 2 }, x: edges.flatMap(edge => [edge, edge]), y: [0, ...shares[kind].flatMap(share => [share, share]), 0] }); }
  return { data: traces, layout: { barmode: "overlay", bargap: 0, hovermode: "x", xaxis: { title: { text: axisTitle(variable) } },
    yaxis: { title: { text: "Share of runs" }, tickformat: ".0%", rangemode: "tozero" } } }; }

function quantileFigure(variable, view, sets, percentiles) {    // null without the two sets that are compared
  const { single, ...others } = view.percentiles, shown = Object.entries(others).filter(([, values]) => values);
  if (!single || !others.multi) return null;
  const all = [single, ...shown.map(([, values]) => values)].flat(), ends = [Math.min(...all), Math.max(...all)];
  const traces = [{ type: "scatter", mode: "lines", name: "Alike", x: ends, y: ends, hoverinfo: "skip",
                    line: { color: "#666666", width: 1, dash: "dash" } }];
  for (const [kind, values] of shown.reverse()) {               // the set that is compared lies on top
    const { name, color } = sets[kind], filled = kind === "multi";
    traces.push({ type: "scatter", mode: filled ? "markers+text" : "markers", name, x: single, y: values, customdata: percentiles,
      marker: { color, size: 8, symbol: filled ? "circle" : "circle-open" }, textposition: "top left",
      text: percentiles.map(at => filled && [10, 50, 90].includes(at) ? at + "%" : ""),
      hovertemplate: `Percentile %{customdata}<br>${sets.single.name}: %{x:,.4~g}<br>${name}: %{y:,.4~g}<extra></extra>` }); }
  const axis = kind => ({ title: { text: `${sets[kind].name}: ${axisTitle(variable)}` } });
  return { data: traces, layout: { hovermode: "closest", xaxis: axis("single"),
    yaxis: { title: { text: `The other groups: ${axisTitle(variable)}` } } } }; }

const pieFigure = (variable, shares) => ({
  data: [{ type: "pie", labels: variable.categories, values: shares, sort: false, direction: "clockwise", showlegend: false,
    marker: { colors: variable.colors, line: { color: "#ffffff", width: 2 } }, textinfo: "label+percent", textposition: "inside",
    insidetextorientation: "horizontal", hovertemplate: "%{label}: %{percent}<extra></extra>" }],
  layout: { margin: { l: 8, r: 8, t: 8, b: 8 }, uniformtext: { minsize: 11, mode: "hide" } } });

function valueRows(variable, view, sets, percentiles) {         // the table with what the charts show
  const kinds = Object.keys(sets).filter(kind => (view.shares || view.percentiles)[kind]);
  if (view.shares) return [["Category", ...kinds.map(kind => sets[kind].name)],
    ...variable.categories.map((name, i) => [name, ...kinds.map(kind => percent(view.shares[kind][i]))])];
  const shown = [10, 25, 50, 75, 90];
  return [["Groups with", ...shown.map(at => at === 50 ? "Median" : `${at}% are below`)],
    ...kinds.map(kind =>
      [sets[kind].name, ...shown.map(at => withUnit(plain(view.percentiles[kind][percentiles.indexOf(at)]), variable.unit))])]; }
"""

PAGE_JS = r"""
const at = id => document.getElementById(id);
const make = (name, text, className = "") => Object.assign(document.createElement(name), { textContent: text, className });
let now = { v: DATA.start, d: "all" };

const drawnAt = {};                              // box of a figure -> its width when it was drawn last

function put(id, figure, height) {              // draws a figure, or says that there is none
  const box = at(id);
  box.hidden = !figure;
  at(id + "-gap").hidden = Boolean(figure);
  box.style.height = height + "px";             // plotly forgets the height when it fits a figure to a new width
  if (!figure) return;
  Plotly.react(box, themed(figure.data), themed({ template: TEMPLATE, height, ...figure.layout }), CONFIG);
  if (id in drawnAt && drawnAt[id] !== box.clientWidth) Plotly.Plots.resize(box);       // the window changed while it was hidden
  drawnAt[id] = box.clientWidth; }

function fillTable(id, [head, ...rows], numeric) {      // numeric: which columns hold numbers
  const line = (cells, name) => { const row = make("tr", "");
    row.append(...cells.map((text, i) => Object.assign(make(name, text, numeric(i) ? "numeric" : ""),
                                                       name === "th" ? { scope: "col" } : {})));
    return row; };
  const top = make("thead", ""), body = make("tbody", "");
  top.append(line(head, "th"));
  body.append(...rows.map(cells => line(cells, "td")));
  at(id).replaceChildren(top, body); }

function show() {
  const variable = DATA.variables[now.v], view = variable.views[now.d], { sets, percentiles } = DATA;
  at("variable").value = now.v;
  at("difficulty").value = now.d;
  at("about").textContent = variable.about;
  at("notes").replaceChildren(...view.notes.map(text => make("p", text, "note")));
  at("numbers").hidden = !view.percentiles;
  at("kinds").hidden = !view.shares;
  if (view.shares) {
    for (const kind of Object.keys(sets)) {
      put("pie-" + kind, view.shares[kind] && pieFigure(variable, view.shares[kind]), PIE_HEIGHT);
      at("runs-" + kind).textContent = `${view.runs[kind].toLocaleString("en-US")} runs`; }
    at("legend").replaceChildren(...variable.categories.map((name, i) => {
      const entry = make("span", ""), chip = make("span", "", "chip");
      chip.style.background = themed(variable.colors[i]);
      entry.append(chip, make("span", name)); return entry; }));
  } else {
    for (const [id, text] of Object.entries(view.gaps)) at(id + "-gap").textContent = text;
    put("histogram", view.hist && histogramFigure(variable, view, sets), CHART_HEIGHT);
    put("quantiles", quantileFigure(variable, view, sets, percentiles), CHART_HEIGHT); }
  at("verdict").className = "verdict " + view.verdict.status;
  at("verdict").replaceChildren(make("strong", view.verdict.title), make("span", " " + view.verdict.text));
  at("measured").hidden = !view.measures.length;
  fillTable("measures", [["Measure", "Value", "Chance reaches", "p, groups relabelled", "p, runs independent", "How to read it"],
    ...view.measures.map(row => [row.name, row.value, row.chance, row.group_p, row.run_p, row.says])], i => i > 0 && i < 5);
  at("charted").hidden = !Object.values(view.shares || view.percentiles).some(Boolean);
  fillTable("values", valueRows(variable, view, sets, percentiles), i => i > 0); }

const go = () => {                              // the address decides what is shown, so Back and a link work too
  now = chosen(location.hash, DATA, now);
  history.replaceState(null, "", addressOf(now));
  show(); };
for (const id of ["variable", "difficulty"]) at(id).onchange = () => {
  location.hash = addressOf({ v: at("variable").value, d: at("difficulty").value }); };
addEventListener("hashchange", go);
document.addEventListener("themechange", show);
at("important").onclick = event => {            // the keyboard goes along to the charts
  if (event.target.closest("a")) { at("choice").scrollIntoView(); at("variable").focus({ preventScroll: true }); } };
go();
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="rules-hash" content="{{ meta.rules_hash }}">
<title>{{ meta.title }}</title>
<style>
{{ page_css }}
{{ set_css }}
main { max-width: 1400px; margin: 0 auto; padding: 28px 24px 80px; }
.top { margin-bottom: 20px; }
.box { padding: 20px; }
.box h2 { margin: 0 0 10px; }
.made { margin-left: 10px; font-size: 13px; font-weight: 400; color: var(--ink-2); }
{{ table_css }}
li p { margin: 0 0 6px; }
details { margin: 10px 0 0; }
summary { cursor: pointer; font-weight: 600; font-size: 14px; }
.pick { display: flex; flex-wrap: wrap; gap: 10px 24px; margin: 0 0 12px; }
.pick label { display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: center; font-weight: 600; font-size: 14px; }
select { max-width: 100%; padding: 6px 10px; border: 1px solid var(--axis); border-radius: 6px; background: var(--surface);
  color: var(--ink); font: inherit; font-weight: 400; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr)); gap: 8px 28px; }
.pies { grid-template-columns: repeat(auto-fit, minmax(min(250px, 100%), 1fr)); }
.charts > div { min-width: 0; }
.charts h3 { margin-top: 16px; }
.pies h3 { text-align: center; }
.pies h3 .small { font-weight: 400; margin-left: 6px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 4px 0 0; font-size: 13px; }
.gap { padding: 24px; border: 1px dashed var(--axis); border-radius: 6px; color: var(--ink-2); font-size: 13px; }
.verdict { padding: 10px 14px; border-left: 4px solid var(--axis); background: var(--page); }
.verdict.differs { border-color: var(--warning); }
.verdict.differs strong::before { content: "\\25B2\\00a0\\00a0"; color: var(--warning); }
#measures td:last-child { min-width: 260px; }
@media (max-width: 1000px) { main { padding: 20px 16px 60px; } }
</style>
<script>{{ theme_js }}</script>
<script>{{ plotly }}</script>
</head>
<body>
{{ bar }}
""" + md.TABLE_MACROS + """\
{% macro wide(id) %}<p class="small wider" hidden>This table is wider than its box: scroll it sideways to see every column.</p>
<div class="frame"><div class="scroll"><table id="{{ id }}"></table></div></div>{% endmacro %}
<main>
<div class="top"><h1>{{ meta.title }}</h1>
<div class="small">{{ meta.freeze }}</div>
<div class="small">{{ meta.subtitle }}</div></div>
{% for title, text in meta.banners %}
<div class="banner" role="note"><p><strong>&#9888; {{ title }}.</strong> {{ text }}</p></div>
{% endfor %}
<section class="box">
<h2>What is compared<a class="made" href="{{ process }}">How this was made</a></h2>
<p>The model compares every run with the other runs of its group: a resort with its neighbours. Some groups join several resorts.
 This page asks whether the runs of those groups differ from the runs of groups with one resort, in steepness or in any other
 variable. If they did, being "steep for its group" would mean something else there.</p>
{{ table_of(sets) }}
<h3>What to keep in mind</h3>
<ol>{% for point in points %}<li><p>{{ point }}</p></li>{% endfor %}</ol>
{% for table in lists %}
<details><summary>{{ table.title }} ({{ table.rows | length }})</summary><p class="how">{{ table.how }}</p>{{ table_of(table) }}</details>
{% endfor %}
</section>
<section class="box" id="important">
<h2>{{ top.title }}</h2>
<p class="how">{{ meta.chosen_by }}</p>
<p class="how">{{ top.how }}</p>
{{ table_of(top) }}
<p class="note">{{ top.note }}</p>
</section>
<section class="box" id="choice">
<h2>One variable at one difficulty</h2>
<div class="pick"><label>Variable <select id="variable" autocomplete="off">
{% for heading, names in data.choices %}<optgroup label="{{ heading }}">
{% for name in names %}<option value="{{ name }}">{{ data.variables[name].label }}</option>{% endfor %}</optgroup>
{% endfor %}</select></label>
<label>Difficulty <select id="difficulty" autocomplete="off">
{% for name, label in data.difficulties %}<option value="{{ name }}">{{ label }}</option>{% endfor %}</select></label></div>
<p id="about"></p>
<div id="notes"></div>
<div id="numbers" class="charts">
<div><h3>Histogram</h3>
<p class="how">Height: how many percent of the runs lie in each bar, counted for each kind of group on its own, because they have
 very different numbers of runs. The first and the last bar also hold the few runs beyond them.</p>
<p class="gap" id="histogram-gap" hidden></p><div id="histogram"></div></div>
<div><h3>Q-Q plot</h3>
<p class="how">One point per percentile, from 1 to 99: across, its value in groups with one resort; up, its value in the other groups.
 On the dashed line both are alike. Above it the other groups have the higher values.</p>
<p class="gap" id="quantiles-gap" hidden></p>
<div id="quantiles"></div></div>
</div>
<div id="kinds">
<p class="how">One pie per kind of group. The slices have the same order and the same colours in all of them.</p>
<div class="legend" id="legend"></div>
<div class="charts pies">
{% for kind, set in data.sets.items() %}
<div><h3><span class="chip {{ kind }}"></span>{{ set.name }}<span class="small" id="runs-{{ kind }}"></span></h3>
<p class="gap" id="pie-{{ kind }}-gap" hidden>No run of this choice is in such a group.</p><div id="pie-{{ kind }}"></div></div>
{% endfor %}
</div></div>
<h3>How alike are runs in groups with one resort and in groups with several?</h3>
<p id="verdict" class="verdict" aria-live="polite"></p>
<div id="measured">
<p class="how">"Chance reaches" is what a measure reaches in {{ alpha }} of the cases when the labels are dealt to the groups at random.
 The verdict uses the p value from the relabelled groups.</p>
{{ wide("measures") }}
</div>
<div id="charted"><h3>The charts in numbers</h3>
{{ wide("values") }}</div>
{% if left_out %}<p class="note">Not in the list, because every run has the same value: {{ left_out | join(", ") }}.</p>{% endif %}
</section>
</main>
<script>
const DATA = {{ data_js }};
const TEMPLATE = {{ template_js }}, CONFIG = {{ config_js }}, CHART_HEIGHT = {{ chart_height }}, PIE_HEIGHT = {{ pie_height }};
{{ themed_js }}
{{ logic_js }}
{{ page_js }}
{{ table_js }}
</script>
</body></html>
"""


def set_css() -> str:
    """The colours of the three sets as CSS, for both themes, and the marks that use them."""
    def variables(dark: bool) -> str:
        return " ".join(f"--set-{kind}: {md.DARK_COLORS[color] if dark else color};" for kind, color in SET_COLORS.items())

    return (f':root {{ {variables(False)} }}\n@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) '
            f'{{ {variables(True)} }} }}\n:root[data-theme="dark"] {{ {variables(True)} }}\n'
            + "\n".join(f".chip.{kind} {{ background: var(--set-{kind}); }}" for kind in SET_COLORS))


def as_js(value: object) -> Markup:
    """A value as JSON for a <script>.

    Args:
        value: What json can write. A NaN is an error, because the browser can't read it.

    Returns:
        The JSON, with nothing in it that could end the script.
    """
    return Markup(json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))


def page_html(made: dict, meta: dict) -> str:
    """Write the page.

    Args:
        made: What compare_all gave.
        meta: What the page says about itself: title, freeze (which models it is about), subtitle, rules_hash, chosen_by (how the
            variables of the table at the top were chosen) and banners (warnings_of).

    Returns:
        The HTML of the whole page, plotly library included.
    """
    template = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True).from_string(PAGE)
    return template.render(
        meta=meta, data=made["data"], sets=sets_table(made), points=[Markup(point) for point in points_to_know(made)],
        lists=group_tables(made), top=top_table(made["results"], made["important"]), left_out=made["left_out"],
        process=f"{md.PAGES['process'][0]}#groups", alpha=f"{gs.ALPHA:.0%}", data_js=as_js(made["data"]),
        template_js=as_js(md.TEMPLATE.to_plotly_json()), config_js=as_js(md.PLOT_CONFIG), chart_height=CHART_HEIGHT,
        pie_height=PIE_HEIGHT, page_css=Markup(md.PAGE_CSS), set_css=Markup(set_css()), table_css=Markup(md.TABLE_CSS),
        theme_js=Markup(md.THEME_JS), themed_js=Markup(md.THEMED_JS), table_js=Markup(md.TABLE_JS), logic_js=Markup(LOGIC_JS),
        page_js=Markup(PAGE_JS), bar=Markup(md.top_bar("groups")), plotly=Markup(get_plotlyjs()))


def page_problems(page: str, made: dict) -> list[str]:
    """Check the page before it is written.

    Args:
        page: Its HTML.
        made: What compare_all gave.

    Returns:
        Failure messages (empty if all is well).
    """
    fails, size = [], len(page.encode()) / 1e6
    if size > MAX_PAGE_MB:
        fails.append(f"the page has {size:.1f} MB, more than {MAX_PAGE_MB} MB")
    runs = {kind: facts["runs"] for kind, facts in made["sets"].items()}
    for name, variable in made["data"]["variables"].items():
        views = variable["views"]
        if list(views) != list(DIFFICULTIES):
            fails.append(f"{name}: it is not there for every difficulty")
            continue
        if views[ALL]["runs"] != runs or any(sum(views[part]["runs"][kind] for part in mc.CLASS_NAMES) != n for kind, n in runs.items()):
            fails.append(f"{name}: the runs of the difficulties do not add up")
        if "categories" in variable and len(variable["categories"]) != len(variable["colors"]):
            fails.append(f"{name}: there are more categories than colours")
        for difficulty, view in views.items():
            shares = view.get("shares") or (view["hist"] or {}).get("shares", {})
            wrong = [SET_NAMES[kind] for kind, own in shares.items() if own and abs(sum(own) - 1) > 0.001]
            if wrong:
                fails.append(f"{name}, {difficulty}: the shares do not add up to 1 ({', '.join(wrong)})")
    return fails


def print_report(made: dict) -> None:
    """Print the sets and the table at the top.

    Args:
        made: What compare_all gave.
    """
    for table in (sets_table(made), top_table(made["results"], made["important"])):
        labels = [column["label"] for column in table["columns"]]
        rows = [[" ".join(filter(None, (cell["text"], cell.get("detail")))) for cell in row["cells"]] for row in table["rows"]]
        print(f"\n{table['title']}\n" + pd.DataFrame(rows, columns=labels).to_string(index=False))
    print(f"\n{top_table(made['results'], made['important'])['note']}")


def main(argv: list[str] | None = None) -> None:
    """Build the page from the command line (options in the module docstring).

    Args:
        argv: The command-line arguments; None takes those of the process.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="build the page even if it is up to date")
    ap.add_argument("--report", action="store_true", help="print the table at the top; write nothing")
    ap.add_argument("--quick", action="store_true", help="go by the results of the --quick runs of the other scripts")
    args = ap.parse_args(argv)
    setup_logging()

    data = args.data_dir.resolve()
    inputs = read_inputs(data, args.quick)
    path, page_hash = mc.model_dir(data, args.quick) / OUTPUT_NAME, rules_hash(inputs)
    if not (args.force or args.report) and md.stored_hash(path) == page_hash:
        log.info("%s is up to date (use --force to build it again)", path)
        return
    for title, text in warnings_of(inputs):
        log.warning("%s: %s", title, text)
    df = mc.read_table(inputs["data_path"])
    if not args.quick and (gone := unknown_names(df)):
        log.warning("no run has these names of group_stats.SAME_RESORT any more: %s", ", ".join(gone))
    made = compare_all(df, inputs["opened"], inputs["important"])
    if args.report:
        print_report(made)
        return
    page = page_html(made, {
        "title": "Resort groups", "freeze": md.freeze_line(inputs["frozen"], inputs["metrics"], args.quick),
        "subtitle": f"Page built {pp.format_time(now_iso())}.", "rules_hash": page_hash, "chosen_by": inputs["chosen_by"],
        "banners": warnings_of(inputs)})
    ev.stop_on_failures(page_problems(page, made))
    tmp = tmp_path(path)
    tmp.write_text(page, encoding="utf-8")
    finish(tmp, path)


if __name__ == "__main__":
    main()
