#!/usr/bin/env python3
"""Write the pages that document how the data and the difficulty model were made, one page per step.

The words are in process_text.py: what a step does and why, its files, settings, checks and more. This script adds
the numbers. It reads the records (manifests) that the other scripts left in the data folder, some tables of the
training, the code, and nothing else; it measures, fits and scores nothing. Writes difficulty_model_process.html
to <data-dir>/model/: a single file that opens without a network and shows one page at a time, chosen by the
address (#merge).

Where a number comes from:
    record      what a script noted when it made the data. It comes first, because the pages describe the data.
    code        what the constant holds today, for whatever the record does not hold. Such a value is marked. When
                the record and the code differ, the page shows the first and mentions the second.
    hash        of the settings in model_config.py the records hold only a hash. While that is the same, the values of
                today are those that were used, and count as recorded. When it differs, a note above the settings of
                the step says so (settings_unchanged).

The pages also say when a script was changed after it made the data (script_state), and when a text was not compared
with its script since the script changed (stale_texts).

Typical usage example:

    python difficulty_model/process_pages.py --data-dir "/path/to/osm_data/data"

The pages are written again only when a record, a text or a script changed; --force writes them anyway. --report
lists the records, numbers and texts that need attention, and writes nothing. --quick documents the smoke test in
<data-dir>/model/quick/. A step without a record gets its page all the same, and the page says so.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import importlib
import io
import json
import math
import numbers
import os
import re
import sys
import tokenize
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np
from jinja2 import Environment
from markupsafe import Markup, escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import build_dataset  # noqa: E402
import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402
import process_text as pt  # noqa: E402
import resort_shapes as rs  # noqa: E402
from common import DEFAULT_DATA_DIR, finish, human_size, log, now_iso, read_json, setup_logging, tmp_path  # noqa: E402
from elevation import file_signature  # noqa: E402

OUTPUT_NAME = md.PAGES["process"][0]    # the page, in the folder of the results it is about
MAX_PAGE_MB = 4                         # a page bigger than this is not written
FOLDERS = tuple(Path(__file__).resolve().parents[1] / name for name in ("difficulty_model", "osm_data"))      # of the scripts
DATASET_STEMS = {"difficulty_dataset", "run_sample_features", "difficulty_model_data", "difficulty_cleaning",
                 "difficulty_cleaning_review",
                 "difficulty_same_ground_review"}   # files in model/ that a quick run does not make anew
CANDIDATES, TRAINING, LISTS = "model/candidates.json", "model/development.json", "model/feature_spec.json"
SELECTION_LOG, ANALYSIS, FITS = "model/selection_log.csv", "model/variable_analysis.csv", "model/cv_results.csv"
DATASET, CLEANING, RESULTS = "model/difficulty_dataset.json", "model/difficulty_cleaning.json", "model/metrics.json"
VIEWER, DATA = f"model/{md.VIEWER_RECORD}", "model/difficulty_model_data.csv"      # of DATA only size and time are looked at
MORE_RECORDS = (CANDIDATES, TRAINING, RESULTS)                  # read besides those of the steps
TABLE_FILES = (SELECTION_LOG, ANALYSIS, FITS)                   # read as tables
TIMES_FROM = {LISTS: TRAINING, CANDIDATES: TRAINING}            # record without a time -> that of the training behind it
UNTIMED = {"provenance"}                # steps that say nothing about a time, because that of their record is another step's
TIMED_BY_OPENING = {"test", "match"}    # steps about the test: metrics.json has the times of the last evaluation, which can be a
                                        # later run that worked on from the stored predictions
TEST_NOTES = ("rps_skill", "mcnemar", "paired", "vs_baselines")     # the notes of evaluate_models.py on the page of the test;
                                                                    # the others are on that of the analyses
QUICK_SKIPS = {"spline/linear"}         # stages of the selection that a quick run leaves out, as "stage/list"
GATE_FORMATS = {"better than the slope rule": "change", "no sign of leakage": "share"}      # gate -> how its figures are written
RULES_MODULES = {"merge_features", "elevation", "run_features", "resort_names"}     # their rules() lists the settings as the record holds them
PLACEHOLDER = re.compile(r"\{(len\()?([\w-]+(?:\.[\w-]+)*)(\))?\}")     # what fill can fill in
LEFT_OVER = re.compile(r"\{[^{}<]*\}?|\}")     # any brace on a finished page: a placeholder that fill left, or half of one
MISSING = object()                      # returned by look_up for a place that a record does not have
CHANGED = {pt.WORDS[name] for name in ("script_changed", "scripts_behind_changed")}     # what script_state says of a change


# ---------------------------------------------------------------- scripts

@lru_cache(maxsize=None)
def script_path(script: str) -> Path:
    """Where a script lies.

    Args:
        script: Its file name.

    Returns:
        Its path, in the first of the two folders that has it.
    """
    return next(folder / script for folder in FOLDERS if (folder / script).exists())


@lru_cache(maxsize=None)
def module_names() -> frozenset[str]:
    """The names of all modules of the two folders."""
    return frozenset(path.stem for folder in FOLDERS for path in folder.glob("*.py"))


def module_of(name: str) -> ModuleType:
    """Import a script or helper by its name without ".py"."""
    return importlib.import_module(name)


@lru_cache(maxsize=None)
def constant_notes(path: str | Path) -> dict[str, str]:
    """What the comments of a module say about its constants.

    Args:
        path: The Python file.

    Returns:
        Name of each constant (upper-case, at the top level) -> its note: the comment behind it, with the lines that go
        on below it in the same column, or else the comment block right above it. A constant without a comment, right
        below another one, gets the block above that one if the block names it. "" when there is none.
    """
    source = Path(path).read_text(encoding="utf-8")
    comments, lines = {}, source.splitlines()               # comments: line -> (column, text, whether it has the line to itself)
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            (line, column), words = token.start, token.string.lstrip("#").strip()
            comments[line] = (column, words, not lines[line - 1][:column].strip())

    def behind(statement: ast.stmt) -> str:
        for line in (statement.end_lineno, statement.lineno):
            column, words, alone = comments.get(line, (0, "", True))
            if not alone:
                while line + 1 in comments and comments[line + 1][0] == column and comments[line + 1][2]:
                    line += 1
                    words += " " + comments[line][1]
                return words
        return ""

    def above(statement: ast.stmt) -> str:
        line, block = statement.lineno - 1, []
        while line in comments and comments[line][2] and not comments[line][1].startswith("---"):
            block.insert(0, comments[line][1])
            line -= 1
        return " ".join(block)

    notes, shared, end = {}, "", 0
    for statement in ast.parse(source).body:
        if not isinstance(statement, ast.Assign | ast.AnnAssign):
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        names = [node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name) and node.id.isupper()]
        block = above(statement)
        shared = block if block or statement.lineno > end + 1 else shared        # the block above a run of constants
        end = statement.end_lineno
        for name in names:
            notes[name] = behind(statement) or block or (shared if re.search(rf"\b{name}\b", shared) else "")
    return notes


def stale_texts() -> list[str]:
    """The scripts that changed since their text in process_text.py was last compared with them."""
    return [script for script, md5 in pt.CHECKED.items()
            if hashlib.md5(script_path(script).read_bytes()).hexdigest() != md5]


# ---------------------------------------------------------------- records

def place_of(path: str, quick: bool) -> str:
    """Where a file lies in the results the pages are about.

    Args:
        path: Its path below the data folder, as process_text.py has it.
        quick: Whether the pages are about a quick run, whose training and test have a folder of their own.

    Returns:
        The path below the data folder. The dataset is made only once, so its files stay where they are.
    """
    folder, _, rest = path.partition("/")
    if not quick or folder != "model" or Path(rest).stem in DATASET_STEMS:
        return path
    return f"model/quick/{rest}"


def load_records(data_dir: Path, quick: bool) -> dict:
    """Read what the scripts left about their runs.

    Args:
        data_dir: The data folder.
        quick: Whether to read the training and test of the quick run. A file it lacks counts as missing; that of the full
            run never takes its place.

    Returns:
        The content of every record that exists, by its path below the data folder as the steps name it: a dict, or a
        DataFrame for TABLE_FILES. metrics.json is left out when it was made for other candidates than the present
        ones, or when nobody can tell, because it or candidates.json has no candidates_md5. Beside them, under names that
        are no paths:
            quick             as given
            results_problem   a sentence that says so when metrics.json was left out, else ""
            links             path of each review file that exists and is not empty -> its address from the page, or None for
                              a file that metrics.json came with when that was left out: it is about the other candidates too
            signatures        size and time of every file that was read, and of DATA
    """
    wanted = [path for step in pt.STEPS for path in (step.manifest, step.compared) if path]
    records, signatures = {}, {}
    for path in dict.fromkeys([*wanted, *MORE_RECORDS, *TABLE_FILES]):
        file = data_dir / place_of(path, quick)
        if file.exists():
            records[path] = mc.read_table(file) if path in TABLE_FILES else read_json(file)
            signatures[path] = file_signature(file)
    if (data_dir / DATA).exists():
        signatures[DATA] = file_signature(data_dir / DATA)
    problem = told(md.results_problem, records.get(CANDIDATES), records.get(RESULTS))
    if problem:
        del records[RESULTS]
    page_folder, links = mc.model_dir(data_dir, quick), {}
    for step, path in ((step, path) for step in pt.STEPS for path in step.review):
        file = data_dir / place_of(path, quick)
        if file.exists() and file.stat().st_size:
            of_others = problem and step.manifest == RESULTS
            links[path] = None if of_others else Path(os.path.relpath(file, page_folder)).as_posix()
    return records | {"quick": quick, "results_problem": problem, "links": links, "signatures": signatures}


def told(say: Callable[..., str], *about: object) -> str:
    """Let a function of model_dashboard.py say something about some records.

    Args:
        say: The function, such as md.results_problem.
        *about: Its arguments.

    Returns:
        What it says, or "" when a record lacks a part that it asks for. The log then warns.
    """
    try:
        return say(*about)
    except KeyError as error:
        log.warning("%s can't tell: a record lacks %s", say.__name__, error)
        return ""


def look_up(record: object, path: str) -> object:
    """Find one value of a record.

    Args:
        record: The record, or a part of it.
        path: The names on the way to the value, with dots between them. In a list a whole number is a place.

    Returns:
        The value, or MISSING.
    """
    for name in path.split("."):
        if isinstance(record, dict) and name in record:
            record = record[name]
        elif isinstance(record, list) and name.isdigit() and int(name) < len(record):
            record = record[int(name)]
        else:
            return MISSING
    return record


def part_of(step: pt.Step, records: dict, path: str) -> dict | list:
    """A dict or list of the record of a step, for its tables; an empty dict when it is not there."""
    found = look_up(records.get(step.manifest, {}), path)
    return found if isinstance(found, dict | list) else {}


# ---------------------------------------------------------------- values

def as_json(value: object) -> object:
    """A value as a record holds it: tuples and sets become lists, sets in order."""
    def plain(other: object) -> object:
        return sorted(other) if isinstance(other, set | frozenset) else str(other)

    return json.loads(json.dumps(value, default=plain))


def format_time(text: str) -> str:
    """Write a time in ISO form as "2026-12-24 06:30 UTC"."""
    return datetime.fromisoformat(text).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def format_value(value: object, seed: bool = False) -> str:
    """Write a value of a record or a constant for a reader.

    Args:
        value: Anything that JSON can hold.
        seed: Whether it is a seed, or holds seeds. A seed is a name and not an amount, so it gets no commas.

    Returns:
        12.0 as "12", 39147 as "39,147", a time without its seconds, lists with commas, a missing value as a dash. The
        entries of a dict that holds lists or dicts are separated by semicolons.
    """
    if value is None or isinstance(value, float) and math.isnan(value):
        return md.DASH
    if isinstance(value, bool):
        return pt.WORDS["yes" if value else "no"]
    if isinstance(value, numbers.Integral):
        return str(value) if seed else f"{value:,}"
    if isinstance(value, numbers.Real):
        return f"{value:,.0f}" if abs(value) >= 1e5 or value == int(value) else f"{value:,.6g}"
    if isinstance(value, dict):
        between = "; " if any(isinstance(entry, dict | list | tuple) for entry in value.values()) else ", "
        return between.join(f"{name}: {format_value(entry, seed)}" for name, entry in value.items())
    if isinstance(value, list | tuple):
        return ", ".join(format_value(entry, seed) for entry in value)
    return format_time(value) if re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d", str(value)) else str(value)


def format_seconds(seconds: float) -> str:
    """Write how long something took: "13 s", "42 min" or "2 h 15 min"."""
    minutes = round(seconds / 60)
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{minutes} min" if minutes < 90 else f"{minutes // 60} h {minutes % 60} min"


def places_of(setting: pt.Setting) -> list[str]:
    """Where the record of a step may hold a setting, the likeliest place first."""
    return [setting.path] if setting.path else [f"{part}.{setting.label.lower()}" for part in ("rules", "settings")]


def recorded(step: pt.Step, setting: pt.Setting, records: dict) -> object:
    """The value of a setting in the record of its step, or MISSING."""
    found = (look_up(records.get(step.manifest, {}), path) for path in places_of(setting))
    return next((value for value in found if value is not MISSING), MISSING)


def value_today(setting: pt.Setting) -> object:
    """The value of a setting in the code, in the form in which a record holds it, or MISSING when no module has it."""
    if not setting.module:
        return MISSING
    module = module_of(setting.module)
    if setting.module in RULES_MODULES:
        rules_today = {"rules": as_json(module.rules())}
        found = next((value for path in places_of(setting) if (value := look_up(rules_today, path)) is not MISSING), MISSING)
        if found is not MISSING:
            return found
    return as_json(getattr(module, setting.label))


def settings_record(step: pt.Step, records: dict) -> str:
    """The record that holds the hash of the settings in model_config.py with which the data of a step was made.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        Its path. A step of the dataset has a record of its own. A step about the results of the test goes by metrics.json,
        because the evaluation may run with later settings of the analyses than those of the freeze. All others, and that
        one too when metrics.json is missing or has no hash, go by the frozen candidates.
    """
    if of_dataset(step) or step.manifest == RESULTS and "config_hash" in records.get(RESULTS, {}):
        return step.manifest
    return CANDIDATES


def settings_unchanged(step: pt.Step, records: dict) -> bool | None:
    """Whether model_config.py still has the settings that the data of a step was made with.

    Args:
        step: The step.
        records: What load_records read. settings_record says which of them counts.

    Returns:
        True or False, or None when no record tells.
    """
    path = settings_record(step, records)
    stored = look_up(records.get(path, {}), "rules.config_hash" if of_dataset(step) else "config_hash")
    if stored is MISSING and of_dataset(step) and scripts_unchanged(path, records):     # its hash covers the settings too
        return True
    return None if stored is MISSING else stored == mc.config_hash()


def of_dataset(step: pt.Step) -> bool:
    """Whether the record of a step is one of the dataset, which is made before any training."""
    return step.manifest is not None and Path(step.manifest).stem in DATASET_STEMS


def settings_rows(step: pt.Step, records: dict) -> list[dict]:
    """The settings of a step: what the data was made with, and what the code says today.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        One dict per setting: name; value (as JSON holds it); meaning (the comment beside the constant, unless pt.WORDS has
        better words for it under "setting:<name>", or ""); source
        ("manifest" when the record holds the value, or for model_config.py the unchanged hash of all settings; "code"
        when only the code knows it; "" when neither does); code_now (today's value when it differs from the recorded
        one, else None).
    """
    rows, unchanged, words = [], settings_unchanged(step, records), words_for("setting")
    for setting in step.settings:
        value, now = recorded(step, setting, records), value_today(setting)
        known = value is not MISSING or bool(unchanged) and setting.module == "model_config"
        rows.append({
            "name": setting.label,
            "value": next((found for found in (value, now) if found is not MISSING), pt.WORDS["not_recorded"]),
            "meaning": words.get(setting.label) or (constant_notes(module_of(setting.module).__file__).get(setting.label, "")
                                                    if setting.module else ""),
            "source": "manifest" if known else "" if now is MISSING else "code",
            "code_now": now if MISSING not in (value, now) and value != now else None})
    return rows


def fact_rows(step: pt.Step, records: dict) -> list[dict]:
    """The single counts of a step.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        One dict per fact: label, and value as text ("not recorded" when the record has none, or null). The name of the
        place in the record says whether the value is a size in bytes or a share.
    """
    written = {"bytes": human_size, "share": md.FORMATS["share"]}
    rows = []
    for label, path in step.facts:
        value, how = look_up(records.get(step.manifest, {}), path), written.get(path.rpartition("_")[2], format_value)
        rows.append({"label": label, "value": pt.WORDS["not_recorded"] if value is MISSING or value is None else how(value)})
    return rows


def is_constant(name: str) -> bool:
    """Whether a placeholder names a constant ("elevation.UPHILL_M") and not a place in a record ("settings.miles")."""
    module, _, constant = name.rpartition(".")
    return module in module_names() or constant.isupper()


def fill(text: str, step: pt.Step, records: dict) -> Markup:
    """Make a text of process_text.py ready for the page.

    Args:
        text: The text, with placeholders and backticks.
        step: The step whose page it is for.
        records: What load_records read.

    Returns:
        HTML with the numbers filled in and code in <code>. A constant has the value of the record of its own step, or
        else that of the code with a mark; a count of entries and the settings in model_config.py are not marked. A
        place that the record lacks becomes "not recorded". A constant that does not exist and a placeholder of another
        form ("{elevation.UPHILL_M:g}") are left as they are, so that page_problems finds them.
    """
    def constant(counted: bool, name: str) -> Markup | None:
        module, _, label = name.rpartition(".")
        if module not in module_names() or not hasattr(module_of(module), label):
            return None
        if counted:
            return escape(format_value(len(getattr(module_of(module), label))))
        owner = next((other for other in (step, *pt.STEPS) if f"{module}.py" in other.scripts), step)
        setting = next((known for known in owner.settings if (known.module, known.label) == (module, label)),
                       pt.Setting(label, module))
        value = recorded(owner, setting, records) if f"{module}.py" in owner.scripts else MISSING
        if value is not MISSING:
            return escape(format_value(value))
        today = escape(format_value(value_today(setting)))
        if module == "model_config":
            return today
        return today + Markup('<sup class="mark" title="{}">†</sup>').format(pt.WORDS["from_code"])

    def filled(match: re.Match) -> Markup:
        if match["code"]:
            return Markup("<code>{}</code>").format(match["code"])
        placeholder = PLACEHOLDER.fullmatch(match[0])
        if not placeholder or bool(placeholder[1]) != bool(placeholder[3]):
            return escape(match[0])
        if placeholder[1] or is_constant(placeholder[2]):
            value = constant(bool(placeholder[1]), placeholder[2])
            return escape(match[0]) if value is None else value
        value = look_up(records.get(step.manifest, {}), placeholder[2])
        return escape(pt.WORDS["not_recorded"] if value is MISSING else format_value(value))

    pieces, end = [], 0
    for match in re.finditer(r"`(?P<code>[^`]+)`|\{[^{}]+\}", text):
        pieces += [escape(text[end:match.start()]), filled(match)]
        end = match.end()
    return Markup("").join([*pieces, escape(text[end:])])


def texts_of(step: pt.Step) -> list[str]:
    """All texts of a step that are filled in."""
    return [step.what, step.why, *step.checks, *(text for _, text in (*step.reads, *step.writes, *step.more)),
            *(label for label, _ in step.facts), *(setting.label for setting in step.settings if not setting.module)]


def missing_facts(records: dict) -> list[tuple[str, str]]:
    """List the values that a page asks for and its record does not have. A count that is null counts as missing, as it does
    on the page (fact_rows).

    Args:
        records: What load_records read. A step without any record is left out, because its page says so.

    Returns:
        (key of the step, place in its record), in the order of the pages.
    """
    found = []
    for step in (step for step in pt.STEPS if step.manifest in records):
        named = [match[2] for text in texts_of(step) for match in PLACEHOLDER.finditer(text)
                 if not match[1] and not is_constant(match[2])]
        counts = [path for _, path in step.facts]
        asked = counts + [setting.path for setting in step.settings if not setting.module] + named
        for path in dict.fromkeys(asked):
            value = look_up(records[step.manifest], path)
            if value is MISSING or value is None and path in counts:
                found.append((step.key, path))
    return found


# ---------------------------------------------------------------- what is said about a record

def md5_of(rules_found: dict) -> str:
    """The md5 of the rules of a script, as the scripts work it out."""
    return hashlib.md5(json.dumps(rules_found, sort_keys=True).encode()).hexdigest()


COMPARISONS: dict[str, tuple[str, Callable[[dict], str]]] = {  # record -> (where it holds the hash of its scripts, today's hash)
    "dem/manifest.json": ("settings.script_md5",
                          lambda record: hashlib.md5(script_path("download_dem.py").read_bytes()).hexdigest()),
    "out/ski_nature_merged.json": ("rules_hash", lambda record: md5_of(module_of("merge_features").rules())),
    "out/ski_elevation.json": ("rules_hash", lambda record: md5_of(module_of("elevation").rules())),
    "out/run_features.json": ("rules_hash", lambda record: md5_of(module_of("run_features").rules())),
    "out/run_resorts.json": ("rules_hash", lambda record: md5_of(module_of("resort_names").rules())),
    DATASET: ("rules_hash", lambda record: md5_of(module_of("build_dataset").rules())),
    CLEANING: ("rules_hash", lambda record: md5_of(module_of("clean_dataset").rules())),
    TRAINING: ("rules_hash", lambda record: module_of("train_models").rules_hash()),
    RESULTS: ("rules_hash", lambda record: module_of("evaluate_models").rules_hash()),
    VIEWER: ("data_rules_hash", lambda record: module_of("resort_viewer").data_rules_hash(record.get("quick", False))),
}


def scripts_unchanged(path: str | None, records: dict) -> bool | None:
    """Whether the scripts behind a record are still those that made it.

    Args:
        path: Path of the record, as the steps name it, or None.
        records: What load_records read.

    Returns:
        True or False, or None when that can't be told: the record is missing, or holds no hash that can be worked out
        again without the data.
    """
    if path not in COMPARISONS or path not in records:
        return None
    place, today = COMPARISONS[path]
    stored = look_up(records[path], place)
    return None if stored is MISSING else stored == today(records[path])


def script_state(step: pt.Step, records: dict) -> str:
    """Say whether the scripts of a step are still those that made the data.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        A sentence of pt.WORDS: the same, changed since (one of CHANGED: a step without scripts of its own speaks of those
        behind it), or not compared (scripts_unchanged). "" for a step that names neither scripts nor a record to compare
        (compared).
    """
    if not (step.scripts or step.compared):
        return ""
    same = scripts_unchanged(step.compared or step.manifest, records)
    if same is None:
        return pt.WORDS["script_not_compared"]
    return pt.WORDS["script_same" if same else "script_changed" if step.scripts else "scripts_behind_changed"]


def times_of(record: dict) -> tuple[str | None, str | None]:
    """How long the run behind a record took and when it ended, both as text; None for what the record does not hold."""
    started, finished = record.get("started"), record.get("finished")
    ended, took = finished or record.get("updated"), None
    if started and finished:
        took = format_seconds((datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds())
    return took, format_time(ended) if ended else None


def run_time(step: pt.Step, records: dict) -> str:
    """Say how long the last run of a step took.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        A sentence; only the end when the record does not hold both ends of the run, and "" when it holds no time at all or
        the step is one of UNTIMED. A step of TIMED_BY_OPENING first says when the test runs were opened and their
        predictions saved, as candidates.json has it, unless that was never done for these candidates, as in a quick run.
    """
    took, ended = times_of(records.get(TIMES_FROM.get(step.manifest, step.manifest), {}))
    if ended is None or step.key in UNTIMED:
        return ""
    frozen = records.get(CANDIDATES, {}) if step.key in TIMED_BY_OPENING else {}
    opening = next((look for look in reversed(frozen.get("openings", []))
                    if look.get("completed_at") and look.get("candidates_md5") == frozen.get("candidates_md5")), None)
    if opening is None:
        return pt.WORDS["took" if took else "took_unknown"].format(time=took, finished=ended)
    return pt.WORDS["opened_and_took" if took else "opened_and_took_unknown"].format(
        opened=format_time(opening["opened_at"]), saved=format_time(opening["completed_at"]), time=took, finished=ended)


def opening_line(step: pt.Step, records: dict) -> str:
    """Say how far the final test is, on the pages about its results.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        The words that the dashboard uses (md.opening_words), as a sentence; "" for a step that is not about the test.
    """
    if step.manifest != RESULTS:
        return ""
    frozen, quick = records.get(CANDIDATES), bool(records.get("quick"))
    if frozen is None:
        return md.freeze_line(None, None, quick)
    words = told(md.opening_words, frozen, records.get(RESULTS), quick)
    return f"{words}." if words else pt.WORDS["opening_unknown"]


def missing_record(step: pt.Step, records: dict) -> str:
    """Say that a step has no record, or one that belongs to other candidates; "" when there is one or none is due."""
    if step.manifest is None or step.manifest in records:
        return ""
    other = step.manifest == RESULTS and records.get("results_problem")
    return pt.WORDS["other_candidates" if other else "no_record"].format(
        path=place_of(step.manifest, records.get("quick", False)))


def counts_of(step: pt.Step, records: dict, place: str, names: Iterable[str]) -> dict[str, int | str]:
    """Counts by name, from a list in the record of a step that leaves out whatever did not occur.

    Args:
        step: The step.
        records: What load_records read.
        place: Where the list is in the record, with dots between the names.
        names: The names that today's script knows.

    Returns:
        The count of each of these names, then of the others in the record. A name that the record lacks has 0 only when
        today's scripts made the record. Otherwise it is "not recorded", because an older script may not have looked for it.
    """
    found = look_up(records.get(step.manifest, {}), place)
    if not isinstance(found, dict):
        return dict.fromkeys(names, pt.WORDS["not_recorded"])
    same = script_state(step, records) == pt.WORDS["script_same"]
    return dict.fromkeys(names, 0 if same else pt.WORDS["not_recorded"]) | found


# ---------------------------------------------------------------- tables

TEMPLATES = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
TABLE = TEMPLATES.from_string("""\
{% if title %}
<h{{ level }}>{{ title }}</h{{ level }}>
{% endif %}
{% if note %}
<p class="small">{{ note }}</p>
{% endif %}
<div class="scroll"><table>
<thead><tr>{% for head, kind in columns %}<th scope="col"{% if kind != "text" %} class="numeric"{% endif %}>{{ head }}</th>\
{% endfor %}</tr></thead>
<tbody>
{% for row in rows %}
<tr>{% for kind, cell in row %}<td{% if kind != "text" %} class="numeric"{% endif %}>{{ cell }}</td>{% endfor %}</tr>
{% endfor %}
</tbody></table></div>
""")


def share_cell(percent: float) -> Markup:
    """A share as a number with a bar below it.

    Args:
        percent: The share, 0 to 100.

    Returns:
        HTML for a table cell.
    """
    bar = '<span class="bar"><span style="width: {:.1f}%"></span></span>'
    return Markup("{:.1f}%" + bar).format(percent, min(max(percent, 0), 100))


def said(name: str, /, **slots: str) -> Markup:
    """A text of pt.WORDS with its slots filled in."""
    return escape(pt.WORDS[name].format(**slots))


def table(title: str, columns: list[tuple[str, str]], rows: list[tuple], note: str = "", level: int = 4) -> Markup:
    """Make a table.

    Args:
        title: Name of its title in pt.WORDS, or "" for none. A Markup is the title itself.
        columns: Per column the name of its head in pt.WORDS and what it holds: "text", "number" or "share" (in percent). A
            Markup is the head itself.
        rows: The values, in the order of the columns. None is shown as a dash.
        note: Name of the sentence below the title in pt.WORDS, or "" for none. A Markup is the sentence itself.
        level: Level of the heading: 4 below the heading of a part of the page, 3 where the table is a part of its own.

    Returns:
        HTML, or nothing when there are no rows.
    """
    def shown(value: object, kind: str) -> Markup | str:
        if kind == "share" and value is not None:
            return share_cell(value)
        return value if isinstance(value, Markup) else format_value(value)

    def words(name: str) -> str:
        return name if isinstance(name, Markup) or not name else pt.WORDS[name]

    if not rows:
        return Markup("")
    cells = [[(kind, shown(value, kind)) for (_, kind), value in zip(columns, row, strict=True)] for row in rows]
    return Markup(TABLE.render(title=words(title), note=words(note), level=level, rows=cells,
                               columns=[(words(head), kind) for head, kind in columns]))


def words_for(group: str) -> dict[str, str]:
    """The entries of pt.WORDS whose name starts with a group ("flag:steep"), by the rest of their name, in their order."""
    return {name.partition(":")[2]: text for name, text in pt.WORDS.items() if name.startswith(f"{group}:")}


def code(text: str) -> Markup:
    """A name as code."""
    return Markup("<code>{}</code>").format(text)


def share_of(count: float | None, total: float | None) -> float | None:
    """A count in percent of a total, or None when one of them is missing or the total is 0."""
    return 100 * count / total if total and count is not None else None


def chain_table(step: pt.Step, records: dict) -> Markup:
    """The steps in order, each with what it reads and writes."""
    def files(entries: tuple[tuple[str, str], ...]) -> Markup:
        return Markup(", ").join(code(place_of(path, records.get("quick", False))) for path, _ in entries)

    rows = [(Markup('<a href="#{}">{}</a>').format(other.key, other.title), files(other.reads), files(other.writes))
            for other in pt.STEPS if other.key != step.key]
    return table("chain_title", [("col_step", "text"), ("col_reads", "text"), ("col_writes", "text")], rows, "chain_note",
                 level=3)


def regions_table(step: pt.Step, records: dict) -> Markup:
    """The downloaded files of the map."""
    rows = [(region.get("region"), human_size(region["bytes"]) if region.get("bytes") else None, region.get("snapshot"),
             region.get("last_action"), region.get("downloaded")) for region in part_of(step, records, "regions")]
    return table("regions_title", [("col_region", "text"), ("col_size", "number"), ("col_snapshot", "text"),
                                   ("col_action", "text"), ("col_downloaded", "text")], rows)


def layers_table(step: pt.Step, records: dict) -> Markup:
    """How many features of each layer were read and kept."""
    rows = [(layer, counts.get("read"), counts.get("kept"), share_of(counts.get("kept"), counts.get("read")))
            for layer, counts in part_of(step, records, "layers").items()]
    return table("layers_title", [("col_layer", "text"), ("col_read", "number"), ("col_kept", "number"),
                                  ("col_share_kept", "share")], rows)


def clean_tables(step: pt.Step, records: dict) -> Markup:
    """The rules that keep a feature, in words, with the features each fits, and what was kept per layer."""
    fits = {}
    for counts in part_of(step, records, "layers").values():
        for rule, n in counts.get("rules", {}).items():
            fits[rule] = fits.get(rule, 0) + n
    words = words_for("keep")
    rows = [(code(rule), fill(words.get(rule, ""), step, records), fits.get(rule)) for rule in dict.fromkeys([*words, *fits])]
    return (table("keep_title", [("col_rule", "text"), ("col_keeps", "text"), ("col_matches", "number")], rows, "keep_note")
            + layers_table(step, records))


def merge_tables(step: pt.Step, records: dict) -> Markup:
    """What joining did to each layer, and the pairs that were not joined."""
    layers = [(layer, *(counts.get(name) for name in ("before", "replaced", "merged_features", "after")))
              for layer, counts in part_of(step, records, "layers").items()]
    words = words_for("near")
    reasons = [(reason, words.get(reason, ""), n) for reason, n in counts_of(step, records, "summary.near_misses", words).items()]
    return (table("merged_title", [("col_layer", "text"), ("col_before", "number"), ("col_replaced", "number"),
                                   ("col_merged", "number"), ("col_after", "number")], layers)
            + table("near_title", [("col_reason", "text"), ("col_means", "text"), ("col_pairs", "number")], reasons, "near_note"))


def sources_table(step: pt.Step, records: dict) -> Markup:
    """The elevation models in the order in which they are asked."""
    cells = part_of(step, records, "per_source")
    rows = [(source.get("key"), source.get("dataset"), f"{source['res_m']:.2g}" if source.get("res_m") else None,
             source.get("vertical_datum"), source.get("licence"), source.get("attribution"),
             cells.get(source.get("key"), {}).get("cells"))
            for source in sorted(part_of(step, records, "sources"), key=lambda source: source.get("priority", math.inf))]
    return table("sources_title", [("col_model", "text"), ("col_dataset", "text"), ("col_resolution", "number"),
                                   ("col_datum", "text"), ("col_licence", "text"), ("col_attribution", "text"),
                                   ("col_cells", "number")], rows)


def elevation_tables(step: pt.Step, records: dict) -> Markup:
    """The steepness bands of the ground and along the run, the flags, the directions, and the models behind the heights."""
    ground, along = (part_of(step, records, f"summary.{kind}_band_mean_pct_runs") for kind in ("slope", "along"))
    bands = []
    for name, share in ground.items():
        limits = re.findall(r"\d+", name)
        words = pt.WORDS["band_over" if "over" in name else "band"].format(**dict(zip(("low", "high"), limits)))
        bands.append((words, share, along.get(name.replace("slope", "along", 1))))
    words = words_for("flag")
    flagged = [(code(flag), fill(words.get(flag, ""), step, records), n)
               for flag, n in counts_of(step, records, "summary.flags", words).items()]
    faces, lengths = part_of(step, records, "summary.aspect_main_runs"), part_of(step, records, "summary.line_km_by_source")
    compass = module_of("elevation").COMPASS
    directions = [(name, faces[name], share_of(faces[name], sum(faces.values()))) for name in compass if name in faces]
    models = [(name, km, share_of(km, sum(lengths.values()))) for name, km in sorted(lengths.items(), key=lambda item: -item[1])]
    return (table("bands_title", [("col_band", "text"), ("col_ground", "share"), ("col_along", "share")], bands, "bands_note")
            + table("flags_title", [("col_flag", "text"), ("col_means", "text"), ("col_ways", "number")], flagged, "flags_note")
            + table("aspects_title", [("col_direction", "text"), ("col_runs", "number"), ("col_share", "share")], directions)
            + table("lengths_title", [("col_model", "text"), ("col_km", "number"), ("col_share", "share")], models))


def surroundings_tables(step: pt.Step, records: dict) -> Markup:
    """The mean share of the runs inside and near each type, and how far runs are from the edge of a forest."""
    lines, areas = (part_of(step, records, f"summary.mean_pct.{kind}_weighted") for kind in ("length", "area"))
    types = [(code(name), fill(text, step, records), lines.get(f"{name}_inside_pct"), lines.get(f"{name}_near_pct"),
              areas.get(f"{name}_inside_pct"), areas.get(f"{name}_near_pct")) for name, text in words_for("type").items()]
    types.append((code("unmapped"), pt.WORDS["unmapped"], lines.get("unmapped_pct"), None, areas.get("unmapped_pct"), None))
    calibration, bins = part_of(step, records, "summary.calibration"), part_of(step, records, "summary.calibration.bins_m")
    outside, inside = (calibration.get(f"{side}_within_pct_of_{bins[-1]}m", {}) if bins else {} for side in ("outside", "inside"))
    distances = [(distance, outside.get(str(distance)), inside.get(str(distance))) for distance in bins]
    return (table("types_title", [("col_type", "text"), ("col_counts_as", "text"), ("col_line_inside", "share"),
                                  ("col_line_near", "share"), ("col_area_inside", "share"), ("col_area_near", "share")],
                  types, "types_note")
            + table("calibration_title", [("col_distance", "number"), ("col_outside", "share"), ("col_inside", "share")],
                    distances, "calibration_note"))


def database_tables(step: pt.Step, records: dict) -> Markup:
    """The schemas of the database, and the rules by which a permanent id is found again."""
    schemas, matching = ([(code(name), fill(text, step, records)) for name, text in words_for(group).items()]
                         for group in ("schema", "match"))
    return (table("schemas_title", [("col_schema", "text"), ("col_holds", "text")], schemas, level=3)
            + table("matching_title", [("col_rule", "text"), ("col_means", "text")], matching, "matching_note", level=3))


def ratings_table(step: pt.Step, records: dict) -> Markup:
    """What each rating in OSM becomes, with the runs that have it."""
    found = look_up(records.get(step.manifest, {}), "rows_by_raw_label")
    counts = found if isinstance(found, dict) else None
    plain = [*mc.TARGET_MAP, *mc.SCORE_ONLY_LABELS]
    others = {name: mc.normalize_label(name)[1] for name in counts or {} if name not in plain and name != build_dataset.NO_LABEL}
    empty, unknown = ([name for name, reading in others.items() if reading == wanted] for wanted in ("unlabelled", "unknown"))
    repaired = [name for name in others if name not in (*empty, *unknown)]

    def runs(*names: str) -> int | str:
        return pt.WORDS["not_recorded"] if counts is None else sum(counts.get(name, 0) for name in names)

    rows = [(code(rating), mc.CLASS_NAMES[number], runs(rating)) for rating, number in mc.TARGET_MAP.items()]
    rows += [(code(rating), pt.WORDS["no_class"], runs(rating)) for rating in mc.SCORE_ONLY_LABELS]
    rows += [(pt.WORDS["no_rating"], pt.WORDS["no_class"], runs(build_dataset.NO_LABEL, *empty)),
             (pt.WORDS["other_spellings"], pt.WORDS["put_right"], runs(*repaired))]
    if unknown:
        rows.append((pt.WORDS["unknown_ratings"], pt.WORDS["class_unknown"], runs(*unknown)))
    return table("ratings_title", [("col_rating", "text"), ("col_class", "text"), ("col_runs", "number")], rows, "ratings_note")


def predictor_tables(step: pt.Step, records: dict) -> Markup:
    """Every predictor by block: what it measures, also of a run area, how often it is missing, and which models use it."""
    lists, analysis = records.get(LISTS), records.get(ANALYSIS)
    gaps = {} if analysis is None else dict(zip(analysis["variable"], analysis["missing_pct"]))

    def missing(name: str) -> str:
        if name in gaps:
            return md.FORMATS["percent"](gaps[name])
        return pt.WORDS["not_recorded" if analysis is None and name in mc.ALLOWLIST else "not_analysed"]

    def used_by(name: str) -> str:
        if name not in mc.ALLOWLIST:
            return pt.WORDS["never_used"]
        if lists is None:
            return pt.WORDS["not_recorded"]
        users = [baseline for baseline, column in mc.BASELINE_COLUMNS.items() if column == name]
        users += [family for family, which in mc.FAMILY_LISTS.items() if name in columns_of(lists, which)]
        return ", ".join(users) or pt.WORDS["used_by_none"]

    head = Markup('<h3>{}</h3>\n<p class="small">{}</p>\n<p class="small">{}</p>\n').format(
        pt.WORDS["predictors_title"], pt.WORDS["predictors_note"], fill(pt.WORDS["predictors_of_areas"], step, records))
    columns = [("col_predictor", "text"), ("col_defined", "text"), ("col_missing", "number"), ("col_used", "text")]
    return head + Markup("").join(
        table(escape(md.block_text(block)), columns,
              [(code(name), fill(pt.PREDICTORS[name], step, records), missing(name), used_by(name)) for name in names],
              said(f"block:{block}")) for block, names in mc.BLOCKS.items())


def columns_of(lists: dict, name: str) -> list[str]:
    """The predictors of one list of feature_spec.json; none when the file lacks the list."""
    found = look_up(lists, f"{name}.columns")
    return found if isinstance(found, list) else []


def dataset_tables(step: pt.Step, records: dict) -> Markup:
    """From rating to class, the runs without a tag, and every predictor."""
    untagged, total = part_of(step, records, "untagged_counts"), look_up(records.get(step.manifest, {}), "rows")
    tags = [(code(name), untagged.get(name, pt.WORDS["not_recorded"]),
             share_of(untagged.get(name), None if total is MISSING else total)) for name in mc.BLOCKS["F"]]
    return (ratings_table(step, records)
            + table("untagged_title", [("col_predictor", "text"), ("col_untagged", "number"), ("col_share", "share")], tags,
                    "untagged_note")
            + predictor_tables(step, records))


def cleaning_tables(step: pt.Step, records: dict) -> Markup:
    """What became of the runs, by status, rule, flag and class."""
    cleaner, unknown = module_of("clean_dataset"), pt.WORDS["not_recorded"]
    states = words_for("status")
    statuses = [(code(status), states.get(status, ""), n)
                for status, n in counts_of(step, records, "status_counts", cleaner.STATUSES).items()]
    funnel = {row["rule"]: row for row in part_of(step, records, "funnel")}
    done, rules = words_for("done"), []
    for rule in dict.fromkeys([*cleaner.RULES, *funnel]):
        action, what = cleaner.RULES.get(rule, ("", ""))
        row = {"action": action, "what": what, "n": unknown, "n_left": unknown} | funnel.get(rule, {})
        rules.append((code(rule), row["what"], row["n"], row["n_left"], done.get(row["action"], row["action"])))
    unrated, freeride = (next((rule for rule, (action, what) in cleaner.RULES.items()
                               if action == "score_only" and runs in what), unknown) for runs in ("no rating", "freeride"))
    doubts = words_for("doubt")
    flags = [(code(flag), fill(doubts.get(flag, ""), step, records), cleaner.FLAGS.get(flag, ""), n)
             for flag, n in counts_of(step, records, "flag_counts", cleaner.FLAGS).items()]
    dropped = part_of(step, records, "dropped_share_by_class")
    names = {"unlabelled": pt.WORDS["no_rating"], "unknown": pt.WORDS["unknown_ratings"]}
    shares = [(names.get(name, name), share_of(dropped.get(name), 1)) for name in dict.fromkeys([*mc.CLASS_NAMES, *dropped])]
    return (table("statuses_title", [("col_status", "text"), ("col_means", "text"), ("col_runs", "number")], statuses)
            + table("rules_title", [("col_rule", "text"), ("col_means", "text"), ("col_runs", "number"), ("col_left", "number"),
                                    ("col_done", "text")], rules, said("rules_note", unrated=unrated, freeride=freeride))
            + table("doubts_title", [("col_flag", "text"), ("col_means", "text"), ("col_rule", "text"), ("col_runs", "number")],
                    flags, "doubts_note")
            + table("dropped_title", [("col_class", "text"), ("col_dropped_share", "share")], shares, "dropped_note"))


def splits_tables(step: pt.Step, records: dict) -> Markup:
    """The two test sets, the development runs and their folds: sizes, classes, seeds and largest groups."""
    sizes, folds, classes, seeds, largest = (part_of(step, records, f"splits.{name}") for name in
                                             ("rows_by_split", "fold_sizes", "class_shares", "seeds", "largest_groups"))
    class_columns = [(f"col_{name}", "share") for name in mc.CLASS_NAMES]

    def shares(own: dict) -> list[float | None]:
        return [share_of(own.get(name), 1) for name in mc.CLASS_NAMES]

    words, repeats = words_for("split"), {f"r{i}": (i, seed) for i, seed in enumerate(mc.CV_SEEDS, start=1)}
    total = sum(sizes.values()) if sizes else None
    parts = [(code(name), words.get(name, ""), sizes.get(name), share_of(sizes.get(name), total),
              *shares(classes.get(name, {}) if classes else {})) for name in dict.fromkeys([*words, *sizes])]
    fold_rows = [(repeat, fold, size, *shares(own)) for name, (repeat, _) in repeats.items() if name in folds and name in classes
                 for fold, (size, own) in enumerate(zip(folds[name], classes[name]))]
    drawn = [(pt.WORDS["seed_test"], str(mc.SEED), str(seeds.get("test", pt.WORDS["not_recorded"])))] if seeds else []
    drawn += [(said("seed_repeat", repeat=repeat), str(first), str(seeds.get(name, pt.WORDS["not_recorded"])))
              for name, (repeat, first) in repeats.items() if seeds]
    groups = [(md.SPLIT_NAMES.get(name, name), group.get("group_id"), group.get("rows"), share_of(group.get("share"), 1))
              for name in dict.fromkeys([*words, *largest]) if name in largest for group in largest[name]]
    return (table("splits_title", [("col_part", "text"), ("col_means", "text"), ("col_runs", "number"), ("col_share", "share"),
                                   *class_columns], parts, "splits_note")
            + table("folds_title", [("col_repeat", "number"), ("col_fold", "number"), ("col_runs", "number"), *class_columns],
                    fold_rows)
            + table("seeds_title", [("col_draw", "text"), ("col_first_seed", "number"), ("col_seed", "number")], drawn,
                    "seeds_note")
            + table("groups_title", [("col_part", "text"), ("col_group", "text"), ("col_runs", "number"), ("col_share", "share")],
                    groups, "groups_note"))


def folds_label(records: dict, repeats: tuple[int, ...] | None = None) -> str:
    """The folds on which a figure of the training was scored, as md.folds_text has it."""
    return md.folds_text({"quick": bool(records.get("quick"))}, repeats)


def together_label(records: dict) -> str:
    """The runs on which train_models.calibrate works out its errors, once over all of them and not as a mean over folds."""
    repeat = md.scored_repeats({"quick": bool(records.get("quick"))})[0]
    return pt.WORDS["held_out_together"].format(repeat=repeat)


def score(value: float | None, form: str = "score") -> str | None:
    """A figure of the training in one of md.FORMATS, or None when it is missing."""
    return None if value is None or math.isnan(value) else md.FORMATS[form](value)


def funnel_table(step: pt.Step, records: dict) -> Markup:
    """What each stage of the selection kept and dropped, per list."""
    log_rows, words = records.get(SELECTION_LOG), words_for("stage")
    counts = {} if log_rows is None else {f"{stage}/{name}": own["decision"].value_counts()
                                          for (stage, name), own in log_rows.groupby(["stage", "list"], sort=False)}
    rows = []
    for key in dict.fromkeys([*words, *counts]):
        stage, _, name = key.rpartition("/")
        if key in counts:
            numbers = [int(counts[key].get(decision, 0)) for decision in ("kept", "dropped")]
        elif log_rows is None:
            numbers = [pt.WORDS["not_recorded"]] * 2
        else:
            numbers = [pt.WORDS["skipped"] if records.get("quick") and key in QUICK_SKIPS else None] * 2
        rows.append((stage, name, *numbers, fill(words.get(key, ""), step, records)))
    return table("funnel_title", [("col_stage", "text"), ("col_list", "text"), ("col_kept", "number"), ("col_dropped", "number"),
                                  ("col_threshold", "text")], rows, "funnel_note")


def selection_tables(step: pt.Step, records: dict) -> Markup:
    """The stages of the selection, what each block of predictors is worth, and the finished lists."""
    def joins(row: dict) -> str | None:
        if row["block"] in mc.OPTIONAL_BLOCKS:
            return pt.WORDS["joins" if row["joins"] else "joins_not"]
        return pt.WORDS["joins_never"] if row["block"] in mc.DIAGNOSTIC_BLOCKS else None

    blocks = [(md.block_text(row["block"]), pt.WORDS["added" if row["change"] == "added" else "taken_out"], row["n_columns"],
               score(row["rps_before"]), score(row["rps"]), score(row["diff"], "change"), score(row["se"]), joins(row))
              for row in records.get(TRAINING, {}).get("block_ablation", [])]
    lists = records.get(LISTS, {})
    finished = [(title, ", ".join(family for family, own in mc.FAMILY_LISTS.items() if own == name),
                 len(columns_of(lists, name)) if name in lists else pt.WORDS["not_recorded"], ", ".join(columns_of(lists, name)))
                for name, title in md.LIST_NAMES.items()]
    return (funnel_table(step, records)
            + table("blocks_title", [("col_block", "text"), ("col_change", "text"), ("col_n_predictors", "number"),
                                     ("col_rps_before", "number"), ("col_rps", "number"), ("col_difference", "number"),
                                     ("col_se", "number"), ("col_result", "text")], blocks,
                    said("blocks_note", folds=folds_label(records, (1,))))
            + table("lists_title", [("col_list", "text"), ("col_used", "text"), ("col_n_predictors", "number"),
                                    ("col_names", "text")], finished))


def transforms_tables(step: pt.Step, records: dict) -> Markup:
    """How each predictor of each list is prepared, and why."""
    lists, analysis, html = records.get(LISTS, {}), records.get(ANALYSIS), Markup("")
    facts = {} if analysis is None else {row["variable"]: row for _, row in analysis.iterrows()}

    def why(name: str, variable: str) -> str:
        try:
            return md.why_text(variable, lists[name], facts.get(variable))
        except KeyError:                                    # the file of the lists is missing, or lacks a part
            return pt.WORDS["not_recorded"]

    for name, title in md.LIST_NAMES.items():
        rows = [(code(row["variable"]), row["steps"], row.get("lower_cap"), row.get("upper_cap"), why(name, row["variable"]))
                for row in part_of(step, records, "transforms") if row["list"] == name]
        html += table(escape(title[:1].upper() + title[1:]), [("col_predictor", "text"), ("col_steps", "text"),
                                                              ("col_lower_cap", "number"), ("col_upper_cap", "number"),
                                                              ("col_why", "text")], rows, f"prepared:{name}")
    return html


def models_tables(step: pt.Step, records: dict) -> Markup:
    """The baselines and families in words, and the settings that were tried."""
    fits, words = records.get(FITS), words_for("family")

    def tried(family: str) -> int | str:
        return pt.WORDS["not_recorded"] if fits is None else fits.loc[fits["family"] == family, "setting_id"].nunique()

    def uses(family: str) -> Markup | str | None:
        column = mc.BASELINE_COLUMNS.get(family)
        return code(column) if column else md.LIST_NAMES[mc.FAMILY_LISTS[family]] if family in mc.FAMILY_LISTS else None

    families = [(family, md.FAMILIES[family], fill(text, step, records), uses(family)) for family, text in words.items()]
    settings = [(family, md.FAMILIES[family], md.space_text(mc.SEARCH_SPACES.get(family, {})), mc.SEARCH_BUDGETS.get(family),
                 tried(family)) for family in words]
    return (table("families_title", [("col_family", "text"), ("col_name", "text"), ("col_how", "text"), ("col_uses", "text")],
                  families, level=3)
            + table("tried_title", [("col_family", "text"), ("col_name", "text"), ("col_space", "text"), ("col_budget", "number"),
                                    ("col_tried", "number")], settings, fill(pt.WORDS["tried_note"], step, records), level=3))


def tuning_tables(step: pt.Step, records: dict) -> Markup:
    """The stages of the training, how often each model was fitted, and which of two settings is the simpler one."""
    second = md.scored_repeats({"quick": bool(records.get("quick"))})[:1]
    folds = {"first": folds_label(records, (1,)), "final": folds_label(records), "second": folds_label(records, second),
             "together": together_label(records)}
    stages = [(int(number), fill(text, step, records), said(f"folds:{number}", **folds))
              for number, text in words_for("train").items()]
    fits, counts = records.get(FITS), []
    for family in words_for("family"):
        numbers = [pt.WORDS["not_recorded"]] * 3
        if fits is not None:
            own = fits[fits["family"] == family]
            numbers = [*(int((own["stage"] == stage).sum()) for stage in ("tune", "final")), int(own["not_converged"].sum())]
        counts.append((family, md.FAMILIES[family], *numbers))
    order = [(family, md.FAMILIES[family], "; ".join(said("smaller" if sign > 0 else "larger", name=name)
                                                     for name, sign in signs.items()) or pt.WORDS["nothing_to_tune"])
             for family, signs in mc.COMPLEXITY.items()]
    return (table("stages_title", [("col_number", "number"), ("col_done", "text"), ("col_folds", "text")], stages, "stages_note")
            + table("fits_title", [("col_family", "text"), ("col_name", "text"), ("col_tuning_fits", "number"),
                                   ("col_final_fits", "number"), ("col_unsettled", "number")], counts)
            + table("order_title", [("col_family", "text"), ("col_name", "text"), ("col_simpler", "text")], order, "order_note"))


def candidates_of(records: dict) -> dict[int, dict]:
    """The frozen candidates by slot, each with "title" added, its name on the page: "1: F1 ordered logit"."""
    return {candidate["slot"]: candidate | {"title": f"{candidate['slot']}: {candidate['family']} "
                                                     f"{md.FAMILIES[candidate['family']]}"}
            for candidate in records.get(CANDIDATES, {}).get("candidates", [])}


def recommendation_table(records: dict) -> Markup:
    """How far each candidate is from the best of them, the simplest first."""
    training = records.get(TRAINING, {})
    scores = {row["family"]: row["rps"] for row in training.get("leaderboard", []) if row.get("rps") is not None}
    gaps = {(row["a"], row["b"]): row for row in training.get("pair_diff", [])}
    ranked = sorted((own for own in candidates_of(records).values() if own["family"] in scores),
                    key=lambda own: mc.FAMILY_SIMPLICITY.index(own["family"]))
    best = min(ranked, key=lambda own: scores[own["family"]], default=None)
    rows = []
    for own in ranked:
        gap = {"diff": 0.0, "se": 0.0} if own is best else gaps.get((own["family"], best["family"]), {"diff": None, "se": None})
        within = None if gap["se"] is None else gap["diff"] <= gap["se"]
        rows.append((own["title"], score(scores[own["family"]]), score(gap["diff"], "change"), score(gap["se"]), within))
    return table("recommended_title", [("col_candidate", "text"), ("col_rps", "number"), ("col_to_best", "number"),
                                       ("col_se", "number"), ("col_within", "text")], rows,
                 said("recommended_note", folds=folds_label(records)))


def candidates_tables(step: pt.Step, records: dict) -> Markup:
    """The frozen candidates, why one is recommended, and the gates."""
    frozen, words = candidates_of(records), words_for("gate")
    chosen = [(own["title"], md.params_text(own["params"]), own["n_trees"], score(own["temperature"], "number"), own["reason"],
               slot == records[CANDIDATES].get("recommended")) for slot, own in frozen.items()]
    gates = []
    for row in records.get(TRAINING, {}).get("gates", {}).get("checks", []):
        form = GATE_FORMATS.get(row["gate"], "number")
        result = said("passed" if row["passed"] else "failed_because", message=row["message"])
        gates.append((frozen.get(row["slot"], {}).get("title", row["family"]), row["gate"],
                      fill(words.get(row["gate"], ""), step, records), score(row["value"], form), score(row["limit"], form),
                      result))
    return (table("candidates_title", [("col_candidate", "text"), ("col_params", "text"), ("col_trees", "number"),
                                       ("col_temperature", "number"), ("col_reason", "text"), ("col_recommended", "text")],
                  chosen, said("candidates_note", folds=folds_label(records)))
            + recommendation_table(records)
            + table("gates_title", [("col_candidate", "text"), ("col_gate", "text"), ("col_means", "text"),
                                    ("col_value", "number"), ("col_limit", "number"), ("col_result", "text")], gates,
                    said("gates_note", folds=folds_label(records))))


def calibration_tables(step: pt.Step, records: dict) -> Markup:
    """The temperature of each candidate, and its errors before and after."""
    temperatures, errors = [], []
    for slot, own in candidates_of(records).items():
        found = part_of(step, records, f"calibration.candidate_{slot}")
        if found:
            temperatures.append((own["title"], score(found["temperature"], "number"), found["used"]))
            errors += [(own["title"], md.METRICS[name][0], score(before), score(found["after"][name]))
                       for name, before in found["before"].items()]
    return (table("temperatures_title", [("col_candidate", "text"), ("col_temperature", "number"), ("col_corrected", "text")],
                  temperatures)
            + table("errors_title", [("col_candidate", "text"), ("col_measure", "text"), ("col_error_before", "number"),
                                     ("col_error_after", "number")], errors,
                    said("errors_note", together=together_label(records), folds=folds_label(records))))


def classes_text() -> str:
    """The classes with their numbers: "0 easy, 1 intermediate, ..."."""
    return ", ".join(f"{number} {name}" for number, name in enumerate(mc.CLASS_NAMES))


def notes_table(records: dict, wanted: Callable[[str], bool]) -> Markup:
    """What evaluate_models.py says about some of its figures, in its own words.

    Args:
        records: What load_records read. The notes of metrics.json count, or else those that the script has today.
        wanted: Says whether a note belongs on the page, by its name.

    Returns:
        HTML.
    """
    found = look_up(records.get(RESULTS, {}), "notes")
    known = isinstance(found, dict)
    rows = [(code(name), text) for name, text in (found if known else ev.NOTES).items() if wanted(name)]
    return table("notes_title", [("col_about", "text"), ("col_note", "text")], rows, "notes_note" if known else "notes_from_code",
                 level=3)


def test_tables(step: pt.Step, records: dict) -> Markup:
    """Every look at the test runs, what metrics.json holds, and what to know about its figures."""
    frozen = records.get(CANDIDATES, {})
    looks = [(opening.get("opened_at"), opening.get("completed_at"),
              opening.get("candidates_md5") == frozen.get("candidates_md5")) for opening in frozen.get("openings", [])]
    words = words_for("result")
    names = dict.fromkeys([*words, *records.get(RESULTS, {})])
    parts = [(code(name), fill(words.get(name, ""), step, records)) for name in names]
    return (table("openings_title", [("col_opened", "text"), ("col_saved", "text"), ("col_present", "text")], looks,
                  "openings_note")
            + table("results_title", [("col_key", "text"), ("col_holds", "text")], parts,
                    fill(pt.WORDS["results_note"], step, records), level=3)
            + notes_table(records, lambda name: name in TEST_NOTES))


def analyses_tables(step: pt.Step, records: dict) -> Markup:
    """The kinds of runs, the runs of the refits, and what to know about the figures."""
    kinds, checks = md.SEGMENT_NAMES | words_for("segment"), md.CHECKS | words_for("check")
    return (table("kinds_title", [("col_kind", "text"), ("col_means", "text")],
                  [(code(name), text) for name, text in kinds.items()], fill(pt.WORDS["kinds_note"], step, records), level=3)
            + table("checks_title", [("col_check", "text"), ("col_which", "text")],
                    [(code(name), text) for name, text in checks.items()], level=3)
            + notes_table(records, lambda name: name not in TEST_NOTES))


def match_tables(step: pt.Step, records: dict) -> Markup:
    """What the shares of agreement are, how they are counted in an example, and those of every candidate."""
    names = {key: name for name, key, _ in md.MATCH_COLUMNS if key in pt.MATCH_METRICS}         # in the order of the dashboard
    html = table("shares_title", [("col_share", "text"), ("col_means", "text"), ("col_formula", "text")],
                 [(name, *pt.METRICS[pt.MATCH_METRICS[key]]) for key, name in names.items()],
                 said("shares_note", classes=classes_text()), level=3)
    frozen, counts = candidates_of(records), part_of(step, records, "confusion")
    found = {(test_set, slot): np.array(counts[test_set][f"candidate_{slot}"]) for test_set in md.TEST_SETS for slot in frozen
             if f"candidate_{slot}" in counts.get(test_set, {})}
    example = ("out", records.get(CANDIDATES, {}).get("recommended"))
    if example in found:
        matrix, shares = found[example], mm.match_shares(found[example])
        html += table("example_title", [("col_official", "text"), *((f"col_{name}", "number") for name in mc.CLASS_NAMES)],
                      [(name, *row.tolist()) for name, row in zip(mc.CLASS_NAMES, matrix)],
                      said("example_note", model=frozen[example[1]]["title"], n=format_value(shares["n"])))
        html += table("counted_title", [("col_share", "text"), ("col_where", "text"), ("col_runs", "number"),
                                        ("col_share", "share")],
                      [(names[key], where, round(shares[key] * shares["n"]), 100 * shares[key])
                       for key, where in words_for("where").items()])
    every = []
    for (test_set, slot), matrix in found.items():
        shares = mm.match_shares(matrix)
        every.append((md.TEST_SETS[test_set], frozen[slot]["title"], *(100 * shares[key] for key in names), shares["n"]))
    return html + table("every_share_title", [("col_test_set", "text"), ("col_candidate", "text"),
                                              *((escape(name), "share") for name in names.values()), ("col_runs", "number")],
                        every, Markup("{} {}").format(md.RATING_NOTE, md.MATCH_NOTE))


def viewer_tables(step: pt.Step, records: dict) -> Markup:
    """The kinds of run with the number of lines and of areas, the warnings, and the resorts with a coarse ground."""
    lines, areas = (counts_of(step, records, place, rs.KINDS) for place in ("runs_by_kind", "areas_by_kind"))
    kinds = []
    for kind in {**lines, **areas}:
        _, badge, sentence = rs.KINDS.get(kind, ("", "", ""))
        kinds.append((code(kind), badge, pt.WORDS["kind_dropped"] if kind == "dropped" else sentence,
                      lines.get(kind, 0), areas.get(kind, 0)))
    coarse = sorted(part_of(step, records, "coarse_ground").items(), key=lambda item: -item[1])
    return (table("run_kinds_title", [("col_kind", "text"), ("col_badge", "text"), ("col_means", "text"),
                                      ("col_run_lines", "number"), ("col_run_areas", "number")], kinds, "run_kinds_note")
            + table("coarse_ground_title", [("col_resort", "text"), ("col_grid_step", "number")], coarse, "coarse_ground_note")
            + table("warnings_title", [("col_warning", "text"), ("col_means", "text")],
                    [(code(name), text) for name, text in rs.WARNINGS.items()], "warnings_note", level=3))


def provenance_tables(step: pt.Step, records: dict) -> Markup:
    """The state of the map, hashes, seeds, versions and run times, and all commands in order."""
    def shown(path: str, place: str) -> str:
        """A value of a record as text. A seed is a name and not an amount, so it gets no commas."""
        value = look_up(records.get(path, {}), place)
        return pt.WORDS["not_recorded"] if value is MISSING or value is None else str(value)

    def where(path: str) -> Markup:
        return code(place_of(path, records.get("quick", False)))

    snapshot = shown(DATASET, "input_snapshot")
    facts = [(pt.WORDS["map_of"], format_value(snapshot)), (pt.WORDS["hash_now"], mc.config_hash()),
             (pt.WORDS["seed_base"], str(mc.SEED)), (pt.WORDS["seed_test"], shown(CLEANING, "splits.seeds.test"))]
    facts += [(said("seed_repeat", repeat=repeat), shown(CLEANING, f"splits.seeds.r{repeat}"))
              for repeat in range(1, len(mc.CV_SEEDS) + 1)]
    facts += [(said("seed_bootstrap", test_set=name.lower()), shown(RESULTS, f"bootstrap.seeds.{test_set}"))
              for test_set, name in md.TEST_SETS.items()]
    hashes = [(where(path), shown(path, place), scripts_unchanged(path, records)) for path, (place, _) in COMPARISONS.items()]
    pages = {}
    for other in pt.STEPS:
        if other.manifest and other.key not in UNTIMED:
            pages.setdefault(TIMES_FROM.get(other.manifest, other.manifest), []).append(other.title)
    times = [(where(path), "; ".join(titles), *times_of(records.get(path, {}))) for path, titles in pages.items()]
    versions, quick = part_of(dataclasses.replace(step, manifest=TRAINING), records, "versions"), bool(records.get("quick"))
    notes = ("all_commands_note", "all_commands_quick" if quick else "all_commands_test", "all_commands_heights")
    commands = Markup('<h3>{}</h3>\n<p>{}</p>\n<pre>{}</pre>\n').format(
        pt.WORDS["all_commands_title"], Markup(" ").join(fill(pt.WORDS[name], step, records) for name in notes),
        "\n".join(command for other in pt.STEPS for command in commands_of(other, quick)))
    return (table("facts_title", [("col_what", "text"), ("col_value", "text")], facts)
            + table("hashes_title", [("col_record", "text"), ("col_hash", "text"), ("col_same_today", "text")], hashes,
                    "hashes_note")
            + table("versions_title", [("col_library", "text"), ("col_version", "text")], list(versions.items()), "versions_note")
            + table("times_title", [("col_record", "text"), ("col_steps_of", "text"), ("col_took", "text"),
                                    ("col_finished", "text")], times, "times_note")
            + commands)


def glossary_tables(step: pt.Step, records: dict) -> Markup:
    """Every measure with its meaning and formula, below the symbols of the formulas."""
    words, used = words_for("measure"), {formula for _, formula in pt.METRICS.values()}
    rows = []
    for key, (meaning, formula) in pt.METRICS.items():
        name, _, better = md.METRICS.get(key, (words.get(key), "", ""))
        rows.append((name, code(key), meaning, better or None, formula))
    others = [(name, text) for name, text in md.MEASURES.items() if text not in used]
    return (table("measures_title", [("col_measure_name", "text"), ("col_key", "text"), ("col_means", "text"),
                                     ("col_better", "text"), ("col_formula", "text")], rows,
                  said("symbols", classes=classes_text()), level=3)
            + table("other_measures_title", [("col_measure_name", "text"), ("col_formula", "text")], others,
                    "other_measures_note", level=3))


TABLES: dict[str, Callable[[pt.Step, dict], Markup]] = {  # step -> the tables of its page beyond the parts that every page has
    "overview": chain_table, "download": regions_table, "filter": layers_table, "clean": clean_tables, "merge": merge_tables,
    "dem": sources_table, "elevation": elevation_tables, "surroundings": surroundings_tables, "database": database_tables,
    "dataset": dataset_tables, "cleaning": cleaning_tables, "splits": splits_tables, "selection": selection_tables,
    "transforms": transforms_tables, "models": models_tables, "tuning": tuning_tables, "candidates": candidates_tables,
    "calibration": calibration_tables, "test": test_tables, "analyses": analyses_tables, "match": match_tables,
    "viewer": viewer_tables, "provenance": provenance_tables, "glossary": glossary_tables}


# ---------------------------------------------------------------- the page of a step

SECTION = TEMPLATES.from_string("""\
<section class="step" id="{{ step.key }}">
<h2 tabindex="-1">{{ step.title }}</h2>
{% if step.scripts %}
<p class="small">{% for script in step.scripts %}<code>{{ script }}</code>{{ ", " if not loop.last }}{% endfor %}</p>
{% endif %}
{% for line in state if line %}
<p class="small">{{ line }}</p>
{% endfor %}
{% for line in warnings %}
<p class="warn">{{ line }}</p>
{% endfor %}
<h3>{{ words.head_what }}</h3>
<p>{{ what }}</p>
<h3>{{ words.head_why }}</h3>
<p>{{ why }}</p>
{% if step.writes or step.reads %}
<h3>{{ words.head_files }}</h3>
{% for head, files in (("reads", reads), ("writes", writes)) %}
{% if files %}
<h4>{{ words[head] }}</h4>
{{ files }}
{% endif %}
{% endfor %}
{% if not reads %}
<p>{{ words.no_reads }}</p>
{% endif %}
{% endif %}
{% if settings %}
<h3>{{ words.head_settings }}</h3>
{% if settings_note %}
<p class="warn">{{ settings_note }}</p>
{% endif %}
{{ settings }}
{% endif %}
{% if step.manifest %}
<h3>{{ words.head_counts }}</h3>
{% if opening %}
<p>{{ opening }}</p>
{% endif %}
{% if missing %}
<p class="warn">{{ missing }}</p>
{% endif %}
{{ facts }}
{% endif %}
{{ tables }}
{% if step.checks or step.writes %}
<h3>{{ words.head_checks }}</h3>
{% if checks %}
<ul>{% for check in checks %}<li>{{ check }}</li>{% endfor %}</ul>
{% else %}
<p>{{ words.no_checks }}</p>
{% endif %}
{% endif %}
{% if step.review or step.writes %}
<h3>{{ words.head_review }}</h3>
{% if review %}
<ul>{% for file, note in review %}<li>{{ file }}: {{ note }}</li>{% endfor %}</ul>
{% else %}
<p>{{ words.no_review }}</p>
{% endif %}
{% endif %}
{% for heading, text in more %}
<h3>{{ heading }}</h3>
<p>{{ text }}</p>
{% endfor %}
{% if commands %}
<h3>{{ words.head_commands }}</h3>
<p>{{ commands_note }}</p>
<pre>{{ commands | join("\\n") }}</pre>
{% endif %}
{% if docstrings %}
<h3>{{ words.head_docstring }}</h3>
{% if docstrings_note %}
<p>{{ docstrings_note }}</p>
{% endif %}
{% for summary, text in docstrings %}
<details class="docstring"><summary>{{ summary }}</summary><pre>{{ text }}</pre></details>
{% endfor %}
{% endif %}
{% if marked %}
<p class="small"><sup>†</sup> {{ words.mark_note }}</p>
{% endif %}
<nav class="turn" aria-label="{{ words.turn }}">
{% if before %}
<a href="#{{ before.key }}"><span class="small">{{ words.previous }}</span>{{ before.title }}</a>
{% endif %}
{% if after %}
<a class="after" href="#{{ after.key }}"><span class="small">{{ words.next }}</span>{{ after.title }}</a>
{% endif %}
</nav>
</section>
""")


def settings_table(step: pt.Step, records: dict) -> Markup:
    """The settings of a step with their value, what they mean and where the value is from."""
    rows, before = [], ""
    for setting, row in zip(step.settings, settings_rows(step, records)):
        seed = "SEED" in row["name"]
        value = escape(format_value(row["value"], seed))
        if row["code_now"] is not None:
            value += Markup('<br><strong class="small">{}</strong>').format(
                pt.WORDS["code_now"].format(value=format_value(row["code_now"], seed)))
        meaning = pt.WORDS["same_meaning"] if row["meaning"] and row["meaning"] == before else row["meaning"]
        meaning = re.sub(r"\bNaN\b", pt.WORDS["nan"], meaning)       # a comment is written for programmers
        before = row["meaning"]
        source = "hash" if row["source"] == "manifest" and recorded(step, setting, records) is MISSING else row["source"]
        rows.append((code(row["name"]) if setting.module else fill(row["name"], step, records), value, meaning or "",
                     pt.WORDS[f"from_{source}"] if source else ""))
    return table("", [("col_setting", "text"), ("col_value", "text"), ("col_meaning", "text"), ("col_source", "text")], rows)


def settings_note(step: pt.Step, records: dict) -> str:
    """Say that model_config.py changed since the data, the freeze or the results a step is about; "" when it did not, or when
    nobody knows."""
    if all(setting.module != "model_config" for setting in step.settings) or settings_unchanged(step, records) is not False:
        return ""
    if of_dataset(step):
        return pt.WORDS["settings_changed_data"]
    return pt.WORDS["settings_changed_results" if settings_record(step, records) == RESULTS else "settings_changed"]


def files_table(entries: tuple[tuple[str, str], ...], step: pt.Step, records: dict) -> Markup:
    """The files that a step reads or writes, with what they hold."""
    rows = [(code(place_of(path, records.get("quick", False))), fill(note, step, records)) for path, note in entries]
    return table("", [("col_file", "text"), ("col_holds", "text")], rows)


def review_lines(step: pt.Step, records: dict) -> list[tuple[Markup, Markup]]:
    """The review files of a step.

    Args:
        step: The step. The notes of its writes say what each file holds.
        records: What load_records read. Uses links.

    Returns:
        (link; what it holds) per file. A file that is missing or empty, or belongs to other candidates, has no link but its
        name with these words.
    """
    notes, links, lines = dict(step.writes), records.get("links", {}), []
    for path in step.review:
        why_not = pt.WORDS["review_of_others" if path in links else "review_missing"]
        file = md.file_link(links[path]) if links.get(path) else Markup("{} ({})").format(path.rpartition("/")[2], why_not)
        lines.append((file, fill(notes.get(path, ""), step, records)))
    return lines


def docstring_of(script: str) -> str:
    """The docstring of a script or helper."""
    return ast.get_docstring(ast.parse(script_path(script).read_text(encoding="utf-8")))


def runnable(step: pt.Step) -> list[Path]:
    """The scripts of a step that can be run; the others are helpers."""
    return [path for path in map(script_path, step.scripts) if '__name__ == "__main__"' in path.read_text(encoding="utf-8")]


def has_quick_results(step: pt.Step) -> bool:
    """Whether a quick run makes the files of a step anew, in its own folder. The scripts of the step then know --quick."""
    return any(place_of(path, quick=True) != path for path, _ in step.writes)


def commands_of(step: pt.Step, quick: bool = False) -> list[str]:
    """The commands that run the scripts of a step.

    Args:
        step: The step.
        quick: Whether the pages are about a quick run. A script that has results of its own there gets --quick, and never
            --final-test, which does not go with it.

    Returns:
        A line per script; none for a helper that can't be run alone.
    """
    commands = [pt.WORDS.get(f"command_{path.name}", pt.WORDS["command"]).format(folder=path.parent.name, script=path.name)
                for path in runnable(step)]
    if quick and has_quick_results(step):
        commands = [pt.WORDS["quick_command"].format(command=command.removesuffix(" --final-test")) for command in commands]
    return commands


def maker_of(step: pt.Step, quick: bool) -> str | None:
    """Name the script that makes the record of a step.

    Args:
        step: The step.
        quick: Whether the pages are about a quick run.

    Returns:
        The file name of the first script that can be run among the steps with this record, for a quick run with --quick if it
        has results of its own there. None for a step without a record.
    """
    path = step.compared or step.manifest
    record = TIMES_FROM.get(path, path)
    makers = [(script.name, other) for other in pt.STEPS if record and other.manifest == record for script in runnable(other)]
    if not makers:
        return None
    script, other = makers[0]
    return pt.WORDS["quick_command"].format(command=script) if quick and has_quick_results(other) else script


def tables_of(step: pt.Step, records: dict) -> Markup:
    """The tables of a step (TABLES).

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        HTML; nothing for a step without tables. When a file that they are made from lacks a part of an entry, or a column, a
        note stands in their place, and the log warns. The note says which script to run again. Once the test sets were
        opened, train_models.py refuses that, so it then gives the way out of evaluate_models.refusal, as the dashboard does.

    Raises:
        KeyError, ValueError: No file is behind these tables, so it is a mistake in the code.
    """
    if step.key not in TABLES:
        return Markup("")
    try:
        return TABLES[step.key](step, records)
    except (KeyError, ValueError) as error:
        script = maker_of(step, bool(records.get("quick")))
        if script is None:
            raise
        log.warning("%s: no tables, because a file that they are made from lacks a part (%r)", step.key, error)
        problem, frozen = pt.WORDS["tables_missing"], records.get(CANDIDATES) or {}
        refused = script == "train_models.py" and frozen.get("openings")        # a quick run never has an opening
        note = ev.refusal(problem, frozen) if refused else f"{problem}. {pt.WORDS['run_script_again'].format(script=script)}"
        return Markup('<p class="warn">{}</p>\n').format(note)


def step_html(step: pt.Step, records: dict) -> str:
    """The page of one step.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        A <section class="step"> whose id is the key of the step.
    """
    def filled(text: str) -> Markup:
        return fill(text, step, records)

    keys = [other.key for other in pt.STEPS]
    place = keys.index(step.key) if step.key in keys else 0
    changed, stale = script_state(step, records), stale_texts()
    warnings = [pt.WORDS["stale"].format(script=script) for script in step.scripts if script in stale]
    if changed in CHANGED:
        warnings, changed = [changed, *warnings], ""
    missing = missing_record(step, records)
    facts = [] if missing else [(filled(row["label"]), row["value"]) for row in fact_rows(step, records)]
    parts = {
        "state": [run_time(step, records), changed], "warnings": warnings,
        "opening": opening_line(step, records), "missing": missing,
        "what": filled(step.what), "why": filled(step.why),
        "reads": files_table(step.reads, step, records), "writes": files_table(step.writes, step, records),
        "settings_note": settings_note(step, records), "settings": settings_table(step, records),
        "facts": table("", [("col_fact", "text"), ("col_value", "number")], facts),
        "tables": tables_of(step, records),
        "checks": [filled(check) for check in step.checks], "review": review_lines(step, records),
        "more": [(heading, filled(text)) for heading, text in step.more],
        "commands": commands_of(step, bool(records.get("quick"))), "commands_note": filled(pt.WORDS["commands_note"]),
        "docstrings_note": filled(pt.WORDS["docstrings_quick"]) if records.get("quick") else "",
        "docstrings": [(pt.WORDS["docstring"].format(script=script), docstring_of(script)) for script in step.scripts]}
    marked = any('class="mark"' in str(part) for part in parts.values())
    return SECTION.render(step=step, words=pt.WORDS, marked=marked, before=pt.STEPS[place - 1] if place else None,
                          after=pt.STEPS[place + 1] if place + 1 < len(pt.STEPS) else None, **parts)


# ---------------------------------------------------------------- the whole file

STEPS_CSS = """\
.layout { display: grid; grid-template-columns: 250px minmax(0, 1fr); max-width: 1440px; margin: 0 auto; }
nav.steps { position: sticky; top: 0; align-self: start; max-height: 100vh; overflow-y: auto; padding: 28px 12px 28px 24px;
  font-size: 14px; }
nav.steps ol { list-style: none; margin: 0; padding: 0; }
nav.steps a { display: block; padding: 6px 10px; border-radius: 6px; color: var(--ink-2); text-decoration: none; }
nav.steps a:hover, nav.steps a:focus-visible { background: var(--surface); color: var(--ink); }
nav.steps a[aria-current] { background: var(--surface); color: var(--ink); font-weight: 600; box-shadow: inset 3px 0 0 var(--ink);
  border-radius: 0 6px 6px 0; }
main { padding: 28px 24px 80px; min-width: 0; }
header { margin: 0 0 20px; }
header .banner { margin-top: 12px; }
section.step { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 24px; margin: 0 0 24px; }
h2:focus { outline: none; }
h4 { margin: 20px 0 6px; }
ul { margin: 0 0 10px; padding-left: 20px; max-width: 80ch; }
li { margin: 0 0 6px; }
code { font: 0.92em ui-monospace, SFMono-Regular, Menlo, monospace; overflow-wrap: anywhere; }
pre { margin: 0 0 10px; padding: 12px; overflow-x: auto; background: var(--page); border: 1px solid var(--border);
  border-radius: 6px; font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; }
details.docstring { margin: 0 0 10px; }
details.docstring summary { cursor: pointer; margin: 0 0 8px; }
.scroll { overflow-x: auto; margin: 0 0 10px; }
.scroll td { min-width: 90px; overflow-wrap: anywhere; }
.scroll td code { white-space: nowrap; }
.warn { padding: 8px 12px; border-left: 4px solid var(--warning); background: var(--page); border-radius: 0 6px 6px 0; }
.mark { color: var(--ink-2); cursor: help; }
.bar { display: block; height: 4px; margin-top: 4px; border-radius: 2px; background: var(--grid); }
.bar span { display: block; height: 100%; border-radius: 2px; background: var(--ink-2); }
nav.turn { display: flex; gap: 16px; justify-content: space-between; margin-top: 32px; padding-top: 16px;
  border-top: 1px solid var(--grid); }
nav.turn a { text-decoration: none; }
nav.turn a:hover { text-decoration: underline; }
nav.turn .small { display: block; }
nav.turn .after { margin-left: auto; text-align: right; }
@media screen { .one section.step:not(.chosen) { display: none; } }
@media (max-width: 1000px) {
  .layout { display: block; }
  nav.steps { position: static; max-height: none; padding: 16px 16px 0; }
  nav.steps ol { display: flex; flex-wrap: wrap; gap: 2px 4px; }
  nav.steps a[aria-current] { box-shadow: inset 0 -3px 0 var(--ink); border-radius: 6px 6px 0 0; }
  main { padding: 16px 16px 60px; }
  section.step { padding: 16px; }
}
@media print {
  nav.steps, nav.turn { display: none; }
  .layout { display: block; }
  section.step { break-before: page; border: 0; }
}"""

STEPS_JS = """\
// Shows one step at a time: the one that the address names, else the first. Without this script all are shown.
(() => {
  const steps = [...document.querySelectorAll("section.step")], links = [...document.querySelectorAll("nav.steps a")];
  const title = document.title;
  const show = moved => {
    const chosen = steps.find(step => "#" + step.id === location.hash) || steps[0];
    for (const step of steps) step.classList.toggle("chosen", step === chosen);
    for (const link of links) {
      if (link.hash === "#" + chosen.id) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    const heading = chosen.querySelector("h2");
    document.title = heading.textContent + " - " + title;
    if (!moved) return;
    heading.focus({preventScroll: true});
    (matchMedia("(max-width: 1000px)").matches ? chosen : document.body).scrollIntoView({behavior: "instant"});
  };
  document.documentElement.classList.add("one");
  addEventListener("hashchange", () => show(true));
  show(false);
})();"""

PAGE = TEMPLATES.from_string("""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="rules-hash" content="{{ rules_hash }}">
<title>{{ words.page_title }}</title>
<style>
{{ css }}
</style>
<script>
{{ theme_js }}
</script>
</head>
<body>
{{ top_bar }}
<div class="layout">
<nav class="steps">
<ol aria-label="{{ words.steps }}">
{% for step in steps %}
<li><a href="#{{ step.key }}">{{ step.title }}</a></li>
{% endfor %}
</ol>
</nav>
<main>
<header>
<h1>{{ words.page_title }}</h1>
<div class="small">{{ freeze }}</div>
<div class="small">{{ subtitle }}</div>
{% for title, text in banners %}
<div class="banner" role="note"><p><strong>&#9888; {{ title }}.</strong> {{ text }}</p></div>
{% endfor %}
</header>
{% for section in sections %}
{{ section }}
{% endfor %}
</main>
</div>
<script>
{{ steps_js }}
</script>
</body>
</html>
""")


def rules(records: dict | None = None) -> dict:
    """All that decides what the pages look like.

    Args:
        records: What load_records read, or None for the code alone.

    Returns:
        The md5 of every script of both folders (the pages quote their settings and docstrings), the files that were read
        with their size and time, and which review files can be linked.
    """
    found = records or {}
    scripts = sorted(path for folder in FOLDERS for path in folder.glob("*.py"))
    return {"code_md5": build_dataset.code_md5(*scripts), **{name: found.get(name) for name in ("quick", "links", "signatures")}}


def rules_hash(records: dict | None = None) -> str:
    """The md5 of rules(). It is stored in the page, which is written again when it changes."""
    return md5_of(rules(records))


def banners(records: dict) -> list[tuple[str, str]]:
    """The warnings above all pages: those of md.BANNER_TITLES, in the dashboard's words but for the first.

    The dashboard has further warnings of its own, such as the one about a test that was repeated.

    Args:
        records: What load_records read.

    Returns:
        (title, text) of each, in the order of md.BANNER_TITLES.
    """
    frozen, training, metrics, viewer = (records.get(name) for name in (CANDIDATES, TRAINING, RESULTS, VIEWER))
    quick, data = bool(records.get("quick")), records.get("signatures", {}).get(DATA)
    of_other_training = told(md.training_problem, frozen, training)
    texts = {
        "quick": pt.WORDS["quick_text"] if quick else "", "training": of_other_training,
        "results": records.get("results_problem"),
        "data": told(md.data_problem, frozen, None if of_other_training else training, metrics,
                     data and [data["size"], data["mtime_ns"]]),
        "viewer": told(md.viewer_problem, frozen, viewer, metrics, quick)}
    return [(title, texts[about]) for about, title in md.BANNER_TITLES.items() if texts[about]]


def render(records: dict) -> str:
    """Write all pages as one HTML file.

    Args:
        records: What load_records read.

    Returns:
        The HTML.
    """
    freeze = told(md.freeze_line, records.get(CANDIDATES), records.get(RESULTS), bool(records.get("quick")))
    return PAGE.render(
        words=pt.WORDS, steps=pt.STEPS, rules_hash=rules_hash(records), css=Markup(f"{md.PAGE_CSS}\n{STEPS_CSS}"),
        theme_js=Markup(md.THEME_JS), steps_js=Markup(STEPS_JS), top_bar=Markup(md.top_bar("process")),
        freeze=freeze or pt.WORDS["opening_unknown"], banners=banners(records),
        subtitle=pt.WORDS["subtitle"].format(time=format_time(now_iso())),
        sections=[Markup(step_html(step, records)) for step in pt.STEPS])


def page_problems(html: str) -> list[str]:
    """Look for mistakes that would make a page wrong.

    Args:
        html: The whole file.

    Returns:
        One sentence per mistake: a brace, which only a placeholder that was not filled in leaves behind (docstrings may
        hold braces), a link to a step that does not exist, or a file over MAX_PAGE_MB.
    """
    text = re.sub(r'<details class="docstring">.*?</details>|<style>.*?</style>|<script>.*?</script>', "", html, flags=re.S)
    parts = re.split(r'<section class="step" id="([^"]+)"', text)
    places = [("above the steps", parts[0]), *zip(parts[1::2], parts[2::2])]
    problems = [f"{place}: {left} is not filled in" for place, part in places for left in LEFT_OVER.findall(part)]
    problems += [f"{place}: a link leads to #{key}, and there is no such step" for place, part in places
                 for key in re.findall(r'href="#([^"]*)"', part) if key not in parts[1::2]]
    size = len(html.encode("utf-8")) / 1e6
    if size > MAX_PAGE_MB:
        problems.append(f"the page has {size:.1f} MB, more than {MAX_PAGE_MB} MB")
    return problems


def attention(records: dict) -> list[str]:
    """What the person who builds the pages should know: missing records, missing values, and texts that may be out of date."""
    lines = [f"{step.key}: {line}" for step in pt.STEPS if (line := missing_record(step, records))]
    lines += [f"{key}: the record has no {path}" for key, path in missing_facts(records)]
    lines += [f"{step.key}: {state}" for step in pt.STEPS if (state := script_state(step, records)) in CHANGED]
    return lines + [f"{script} changed since its text was last checked. Read the text against it, then write into CHECKED: "
                    f'"{script}": "{hashlib.md5(script_path(script).read_bytes()).hexdigest()}"' for script in stale_texts()]


def main(argv: list[str] | None = None) -> None:
    """Write the pages from the command line (options in the module docstring).

    Args:
        argv: The options, or None for those of the command line.

    Raises:
        SystemExit: There is no such data folder, or the page has a mistake (page_problems) and was not written.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="data folder (default: %(default)s)")
    parser.add_argument("--force", action="store_true", help="write the pages even if they are up to date")
    parser.add_argument("--report", action="store_true", help="list what needs attention; write nothing")
    parser.add_argument("--quick", action="store_true", help="document the smoke test in model/quick/")
    args = parser.parse_args(argv)
    setup_logging()
    data = args.data_dir.resolve()
    if not data.is_dir():
        sys.exit(f"There is no data folder {data}.")
    records = load_records(data, args.quick)
    if args.report:
        print("\n".join(attention(records) or ["Every record, value and text is there and up to date."]))
        return
    path = mc.model_dir(data, args.quick) / OUTPUT_NAME
    if not args.force and md.stored_hash(path) == rules_hash(records):
        log.info("%s is up to date (use --force to write it again)", path)
        return
    for line in attention(records):
        log.warning(line)
    page = render(records)
    problems = page_problems(page)
    if problems:
        sys.exit(f"The pages were not written: {'; '.join(problems)}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(path)
    tmp.write_text(page, encoding="utf-8")
    finish(tmp, path)
    log.info("wrote %s (%s, %d steps)", path, human_size(path.stat().st_size), len(pt.STEPS))


if __name__ == "__main__":
    main()
