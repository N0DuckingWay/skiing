#!/usr/bin/env python3
"""Write the pages that document how the data and the difficulty model were made, one page per step.

The words are in process_text.py: what a step does and why, its files, settings, checks and more. This script adds
the numbers. It reads the records (manifests) that the other scripts left in the data folder, their code, and
nothing else; it measures, fits and scores nothing. Writes difficulty_model_process.html to <data-dir>/model/: a
single file that opens without a network and shows one page at a time, chosen by the address (#merge).

Where a number comes from:
    record      what a script noted when it made the data. It comes first, because the pages describe the data.
    code        what the constant holds today, for whatever the record does not hold. Such a value is marked. When
                the record and the code differ, the page shows the first and mentions the second.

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

from jinja2 import Environment
from markupsafe import Markup, escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import build_dataset  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import process_text as pt  # noqa: E402
from common import DEFAULT_DATA_DIR, finish, human_size, log, now_iso, read_json, setup_logging, tmp_path  # noqa: E402
from elevation import file_signature  # noqa: E402

OUTPUT_NAME = md.PAGES["process"][0]    # the page, in the folder of the results it is about
MAX_PAGE_MB = 4                         # a page bigger than this is not written
FOLDERS = tuple(Path(__file__).resolve().parents[1] / name for name in ("difficulty_model", "osm_data"))      # of the scripts
DATASET_STEMS = {"difficulty_dataset", "run_sample_features", "difficulty_model_data", "difficulty_cleaning",
                 "difficulty_cleaning_review"}      # files in model/ that a quick run does not make anew
MORE_RECORDS = ("model/candidates.json", "model/development.json", "model/metrics.json")    # read besides those of the steps
TABLE_FILES = ("model/selection_log.csv", "model/variable_analysis.csv", "model/cv_results.csv")      # read as tables
TIMES_FROM = {"model/feature_spec.json": "model/development.json",      # record without a time -> that of the training behind it
              "model/candidates.json": "model/development.json"}
RULES_MODULES = {"merge_features", "elevation", "run_features"}     # their rules() lists the settings as the record holds them
PLACEHOLDER = re.compile(r"\{(len\()?([\w-]+(?:\.[\w-]+)*)(\))?\}")     # what fill can fill in
LEFT_OVER = re.compile(r"\{[^{}<]*\}?|\}")     # any brace on a finished page: a placeholder that fill left, or half of one
MISSING = object()                      # returned by look_up for a place that a record does not have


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
        ones. Beside them, under names that are no paths:
            quick             as given
            results_problem   a sentence that says so when metrics.json was left out, else ""
            links             path of each review file that exists and is not empty -> its address from the page
            signatures        size and time of every file that was read
    """
    wanted = [path for step in pt.STEPS for path in (step.manifest, step.compared) if path]
    records, signatures = {}, {}
    for path in dict.fromkeys([*wanted, *MORE_RECORDS, *TABLE_FILES]):
        file = data_dir / place_of(path, quick)
        if file.exists():
            records[path] = mc.read_table(file) if path in TABLE_FILES else read_json(file)
            signatures[path] = file_signature(file)
    problem = md.results_problem(records.get("model/candidates.json"), records.get("model/metrics.json"))
    if problem:
        del records["model/metrics.json"]
    page_folder, links = mc.model_dir(data_dir, quick), {}
    for path in (path for step in pt.STEPS for path in step.review):
        file = data_dir / place_of(path, quick)
        if file.exists() and file.stat().st_size:
            links[path] = Path(os.path.relpath(file, page_folder)).as_posix()
    return records | {"quick": quick, "results_problem": problem, "links": links, "signatures": signatures}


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


def format_value(value: object) -> str:
    """Write a value of a record or a constant for a reader.

    Args:
        value: Anything that JSON can hold.

    Returns:
        12.0 as "12", 39147 as "39,147", a time without its seconds, lists with commas, a missing value as a dash.
    """
    if value is None or isinstance(value, float) and math.isnan(value):
        return md.DASH
    if isinstance(value, bool):
        return pt.WORDS["yes" if value else "no"]
    if isinstance(value, numbers.Integral):
        return f"{value:,}"
    if isinstance(value, numbers.Real):
        return f"{value:,.0f}" if abs(value) >= 1e5 or value == int(value) else f"{value:,.6g}"
    if isinstance(value, dict):
        return ", ".join(f"{name}: {format_value(entry)}" for name, entry in value.items())
    if isinstance(value, list | tuple):
        return ", ".join(map(format_value, value))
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


def settings_rows(step: pt.Step, records: dict) -> list[dict]:
    """The settings of a step: what the data was made with, and what the code says today.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        One dict per setting: name; value (as JSON holds it); meaning (the comment beside the constant, or ""); source
        ("manifest" when the record holds the value, "code" when only the code does); code_now (today's value when it
        differs from the recorded one, else None).
    """
    rows = []
    for setting in step.settings:
        value, now = recorded(step, setting, records), value_today(setting)
        rows.append({
            "name": setting.label,
            "value": next((found for found in (value, now) if found is not MISSING), pt.WORDS["not_recorded"]),
            "meaning": constant_notes(module_of(setting.module).__file__).get(setting.label, "") if setting.module else "",
            "source": "code" if value is MISSING and now is not MISSING else "manifest",
            "code_now": now if MISSING not in (value, now) and value != now else None})
    return rows


def fact_rows(step: pt.Step, records: dict) -> list[dict]:
    """The single counts of a step.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        One dict per fact: label, and value as text ("not recorded" when the record has none).
    """
    rows = []
    for label, path in step.facts:
        value = look_up(records.get(step.manifest, {}), path)
        text = human_size(value) if path.endswith("bytes") and value is not MISSING else format_value(value)
        rows.append({"label": label, "value": pt.WORDS["not_recorded"] if value is MISSING else text})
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
    """List the values that a page asks for and its record does not have.

    Args:
        records: What load_records read. A step without any record is left out, because its page says so.

    Returns:
        (key of the step, place in its record), in the order of the pages.
    """
    found = []
    for step in (step for step in pt.STEPS if step.manifest in records):
        named = [match[2] for text in texts_of(step) for match in PLACEHOLDER.finditer(text)
                 if not match[1] and not is_constant(match[2])]
        asked = [path for _, path in step.facts] + [setting.path for setting in step.settings if not setting.module] + named
        found += [(step.key, path) for path in dict.fromkeys(asked) if look_up(records[step.manifest], path) is MISSING]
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
    "model/difficulty_dataset.json": ("rules_hash", lambda record: md5_of(module_of("build_dataset").rules())),
    "model/difficulty_cleaning.json": ("rules_hash", lambda record: md5_of(module_of("clean_dataset").rules())),
    "model/development.json": ("rules_hash", lambda record: module_of("train_models").rules_hash()),
    "model/metrics.json": ("rules_hash", lambda record: module_of("evaluate_models").rules_hash()),
    "model/resorts/manifest.json": ("data_rules_hash",
                                    lambda record: module_of("resort_viewer").data_rules_hash(record["quick"])),
}


def script_state(step: pt.Step, records: dict) -> str:
    """Say whether the scripts of a step are still those that made the data.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        A sentence of pt.WORDS: the same, changed since, or not compared (the record is missing, or holds no hash that
        can be worked out again without the data). "" for a step without scripts.
    """
    if not step.scripts:
        return ""
    path = step.compared or step.manifest
    if path not in COMPARISONS or path not in records:
        return pt.WORDS["script_not_compared"]
    place, today = COMPARISONS[path]
    stored = look_up(records[path], place)
    if stored is MISSING:
        return pt.WORDS["script_not_compared"]
    return pt.WORDS["script_same" if stored == today(records[path]) else "script_changed"]


def run_time(step: pt.Step, records: dict) -> str:
    """Say how long the last run of a step took.

    Args:
        step: The step.
        records: What load_records read.

    Returns:
        A sentence; only the end when the record does not hold both ends of the run, and "" when it holds no time at all.
    """
    record = records.get(TIMES_FROM.get(step.manifest, step.manifest), {})
    started, finished = record.get("started"), record.get("finished")
    if started and finished:
        seconds = (datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds()
        return pt.WORDS["took"].format(time=format_seconds(seconds), finished=format_time(finished))
    ended = finished or record.get("updated")
    return pt.WORDS["took_unknown"].format(finished=format_time(ended)) if ended else ""


def missing_record(step: pt.Step, records: dict) -> str:
    """Say that a step has no record, or one that belongs to other candidates; "" when there is one or none is due."""
    if step.manifest is None or step.manifest in records:
        return ""
    other = step.manifest == "model/metrics.json" and records.get("results_problem")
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


def table(title: str, columns: list[tuple[str, str]], rows: list[tuple], note: str = "", level: int = 4) -> Markup:
    """Make a table.

    Args:
        title: Name of its title in pt.WORDS, or "" for none.
        columns: Per column the name of its head in pt.WORDS and what it holds: "text", "number" or "share" (in percent).
        rows: The values, in the order of the columns. None is shown as a dash.
        note: Name of the sentence below the title in pt.WORDS, or "" for none.
        level: Level of the heading: 4 below the heading of a part of the page, 3 where the table is a part of its own.

    Returns:
        HTML, or nothing when there are no rows.
    """
    def shown(value: object, kind: str) -> Markup | str:
        if kind == "share" and value is not None:
            return share_cell(value)
        return value if isinstance(value, Markup) else format_value(value)

    if not rows:
        return Markup("")
    cells = [[(kind, shown(value, kind)) for (_, kind), value in zip(columns, row, strict=True)] for row in rows]
    return Markup(TABLE.render(title=pt.WORDS[title] if title else "", note=pt.WORDS[note] if note else "", level=level,
                               columns=[(pt.WORDS[head], kind) for head, kind in columns], rows=cells))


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


TABLES: dict[str, Callable[[pt.Step, dict], Markup]] = {  # step -> the tables of its page beyond the parts that every page has
    "overview": chain_table, "download": regions_table, "filter": layers_table, "clean": clean_tables, "merge": merge_tables,
    "dem": sources_table, "elevation": elevation_tables, "surroundings": surroundings_tables, "database": database_tables}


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
{{ settings }}
{% endif %}
{% if step.manifest %}
<h3>{{ words.head_counts }}</h3>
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
        value = escape(format_value(row["value"]))
        if row["code_now"] is not None:
            value += Markup('<br><strong class="small">{}</strong>').format(
                pt.WORDS["code_now"].format(value=format_value(row["code_now"])))
        meaning = pt.WORDS["same_meaning"] if row["meaning"] and row["meaning"] == before else row["meaning"]
        before = row["meaning"]
        rows.append((code(row["name"]) if setting.module else fill(row["name"], step, records), value, meaning or "",
                     pt.WORDS[f"from_{row['source']}"]))
    return table("", [("col_setting", "text"), ("col_value", "text"), ("col_meaning", "text"), ("col_source", "text")], rows)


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
        (link, or the name of a file that is missing or empty, with these words; what it holds) per file.
    """
    notes, links, lines = dict(step.writes), records.get("links", {}), []
    for path in step.review:
        name = path.rpartition("/")[2]
        file = md.file_link(links[path]) if path in links else Markup("{} ({})").format(name, pt.WORDS["review_missing"])
        lines.append((file, fill(notes.get(path, ""), step, records)))
    return lines


def docstring_of(script: str) -> str:
    """The docstring of a script or helper."""
    return ast.get_docstring(ast.parse(script_path(script).read_text(encoding="utf-8")))


def commands_of(step: pt.Step) -> list[str]:
    """The commands that run the scripts of a step; a helper that can't be run alone has none."""
    commands = []
    for path in map(script_path, step.scripts):
        if '__name__ == "__main__"' in path.read_text(encoding="utf-8"):
            words = pt.WORDS.get(f"command_{path.name}", pt.WORDS["command"])
            commands.append(words.format(folder=path.parent.name, script=path.name))
    return commands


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
    if changed == pt.WORDS["script_changed"]:
        warnings, changed = [changed, *warnings], ""
    missing = missing_record(step, records)
    facts = [] if missing else [(filled(row["label"]), row["value"]) for row in fact_rows(step, records)]
    parts = {
        "state": [run_time(step, records), changed], "warnings": warnings, "missing": missing,
        "what": filled(step.what), "why": filled(step.why),
        "reads": files_table(step.reads, step, records), "writes": files_table(step.writes, step, records),
        "settings": settings_table(step, records), "facts": table("", [("col_fact", "text"), ("col_value", "number")], facts),
        "tables": TABLES[step.key](step, records) if step.key in TABLES else Markup(""),
        "checks": [filled(check) for check in step.checks], "review": review_lines(step, records),
        "more": [(heading, filled(text)) for heading, text in step.more],
        "commands": commands_of(step), "commands_note": filled(pt.WORDS["commands_note"]),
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
<ol>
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


def render(records: dict) -> str:
    """Write all pages as one HTML file.

    Args:
        records: What load_records read.

    Returns:
        The HTML.
    """
    frozen, metrics, quick = (records.get(name) for name in ("model/candidates.json", "model/metrics.json", "quick"))
    banners = [(pt.WORDS["quick_title"], pt.WORDS["quick_text"])] if quick else []
    if records.get("results_problem"):
        banners.append((pt.WORDS["other_title"], records["results_problem"]))
    return PAGE.render(
        words=pt.WORDS, steps=pt.STEPS, rules_hash=rules_hash(records), css=Markup(f"{md.PAGE_CSS}\n{STEPS_CSS}"),
        theme_js=Markup(md.THEME_JS), steps_js=Markup(STEPS_JS), top_bar=Markup(md.top_bar("process")),
        freeze=md.freeze_line(frozen, metrics, bool(quick)), banners=banners,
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
    lines += [f"{step.key}: {pt.WORDS['script_changed']}" for step in pt.STEPS
              if script_state(step, records) == pt.WORDS["script_changed"]]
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
