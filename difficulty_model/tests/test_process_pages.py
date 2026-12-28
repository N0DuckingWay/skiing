"""Tests of the process pages: their texts, their numbers and the page that is written.

Run with: python -m pytest difficulty_model/tests/test_process_pages.py -q

All records are made up. No test reads the real data folder.
"""

import ast
import dataclasses
import hashlib
import json
import re
import shutil
import subprocess
import sys
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import build_dataset as bd  # noqa: E402
import clean_dataset as cd  # noqa: E402
import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402
import ordinal_models as om  # noqa: E402
import process_pages as pp  # noqa: E402
import process_text as pt  # noqa: E402
import resort_shapes as rs  # noqa: E402
import train_models as tm  # noqa: E402

import download_dem  # noqa: E402
import elevation  # noqa: E402
import merge_features  # noqa: E402
import resort_names  # noqa: E402
import run_features  # noqa: E402

STEP = {step.key: step for step in pt.STEPS}
JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"     # the JavaScript engine of macOS
NUMBER_WORDS = re.compile(r"\b(three|four|five|six|seven|eight|nine|ten|eleven|twelve|(thir|four|fif|six|seven|eigh|nine)teen|"
                          r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|dozen)\b", re.I)
NAMES = re.compile(r"\{[^{}]+\}|`[^`]+`|\S+\.(gpkg|json|csv|html|pbf|tif)\b|\b\w*_\w*\b|\b[A-Z]{2,}[-:]\d+\b|\b[A-Za-z]+\d+\b|"
                   r"\b3D\b")


def typed_numbers(text, allowed=()):
    """Digits and number words that nobody will update; a digit in a name is fine."""
    bare = NAMES.sub("", text)
    return ([found for found in re.findall(r"\d+", bare) if found not in allowed]
            + [found[0] for found in NUMBER_WORDS.finditer(bare)])


def as_json(value):
    return json.loads(json.dumps(value))


def without_docstrings(html):
    """The page without the docstrings, which are shown as they are written, so no test of the texts may read them."""
    return re.sub(r'<details class="docstring">.*?</details>', "", html, flags=re.S)


def whole_page_of(data_dir, quick=False):
    """The page as it is, with the docstrings."""
    folder = data_dir / "model" / "quick" if quick else data_dir / "model"
    return (folder / "difficulty_model_process.html").read_text(encoding="utf-8")


def page_of(data_dir, quick=False):
    return without_docstrings(whole_page_of(data_dir, quick))


def process(quick_model_dir):
    """The pages about the quick run on the made-up dataset."""
    return page_of(quick_model_dir, quick=True)


def text_of(html, key):
    """The page of one step."""
    return re.search(rf'<section class="step" id="{key}".*?</section>', html, re.S)[0]


def words_of(html):
    """The words a reader sees, without tags and with single spaces."""
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


def rows_of(html):
    """The cells of every table row, as plain text; a row of heads is an empty list."""
    return [[unescape(re.sub(r"<[^>]+>", "", cell)).strip() for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
            for row in re.findall(r"<tr[^>]*>.*?</tr>", html, re.S)]


@pytest.fixture
def copy_of_quick(quick_model_dir, tmp_path):
    """A copy of the quick run that a test may change, and how to build its pages again."""
    shutil.copytree(quick_model_dir, tmp_path / "copy")

    def rebuilt(name=None, **changes):
        if name:
            path = tmp_path / "copy" / "model" / "quick" / name
            path.write_text(json.dumps(json.loads(path.read_text()) | changes))
        pp.main(["--data-dir", str(tmp_path / "copy"), "--quick"])
        return process(tmp_path / "copy")
    return tmp_path / "copy" / "model" / "quick", rebuilt


# ---------------------------------------------------------------- texts

def test_only_typed_numbers_are_found():
    fine = ("R01, F5, B0, p90_grade_pct, cv_fold_r1, MRDEM-30, EPSG:6557, `1/3 arc-second`, out/runs2.csv, a canteen, "
            "{settings.miles} miles, one or two")
    assert not typed_numbers(fine)
    assert typed_numbers("within 15 m of nineteen lifts, over 30 degrees", allowed=("30",)) == ["15", "nineteen"]


def test_texts_hold_no_typed_numbers():
    for step in pt.STEPS:
        texts = [step.title, step.what, step.why, *step.checks, *step.review, *(note for _, note in step.reads + step.writes),
                 *(words for paragraph in step.more for words in paragraph), *(setting.label for setting in step.settings),
                 *(label for label, _ in step.facts)]
        for text in texts + ([*pt.WORDS.values()] if step.key == "overview" else []):
            assert not typed_numbers(text), (step.key, text)


def test_every_paragraph_and_docstring_is_on_its_page(tmp_path):
    (tmp_path / "model").mkdir()
    pp.main(["--data-dir", str(tmp_path)])
    html = (tmp_path / "model" / "difficulty_model_process.html").read_text(encoding="utf-8")
    for step in pt.STEPS:
        own = text_of(html, step.key)
        assert all(heading in unescape(without_docstrings(own)) for heading, _ in step.more)
        for script in step.scripts:
            folder = next(p for p in (Path(pp.__file__).parent, Path(merge_features.__file__).parent) if (p / script).exists())
            words = ast.get_docstring(ast.parse((folder / script).read_text(encoding="utf-8")))
            assert words.splitlines()[0] in unescape(own) and script in own


def test_a_text_that_may_be_out_of_date_says_so(monkeypatch):
    assert set(pt.CHECKED) == {script for step in pt.STEPS for script in step.scripts} - {"process_text.py"}
    monkeypatch.setitem(pt.CHECKED, "merge_features.py", "older")
    assert "merge_features.py" in pp.stale_texts() and "since this text was last checked" in pp.step_html(STEP["merge"], {})


def test_every_predictor_is_defined_and_its_numbers_are_its_own():
    assert set(pt.PREDICTORS) == {name for block in mc.BLOCKS.values() for name in block} and all(pt.PREDICTORS.values())
    for name, text in pt.PREDICTORS.items():
        assert not typed_numbers(text, allowed=re.findall(r"\d+", name)), (name, text)  # "over 30 degrees" for slope_over_30_pct


def test_texts_of_the_steepness_columns_say_what_their_names_say():
    assert "10 to 20 degrees" in pt.PREDICTORS["slope_10_20_pct"] and "10 to 20 degrees" in pt.PREDICTORS["along_10_20_pct"]
    assert "30 degrees or more" in pt.PREDICTORS["slope_over_30_pct"] and "under 10 degrees" in pt.PREDICTORS["slope_0_10_pct"]
    assert "climb" in pt.PREDICTORS["along_under_10_pct"] and "climb" not in pt.PREDICTORS["slope_0_10_pct"]
    assert "steepest 200 m" in pt.PREDICTORS["steepest_200m_deg"] and "75%" in pt.PREDICTORS["slope_p75_deg"]
    assert all(word in pt.PREDICTORS["name_glade"] for word in mc.NAME_KEYWORDS["name_glade"])


# ---------------------------------------------------------------- settings and numbers in sentences

def test_manifest_values_win_over_the_code():
    records = {"out/ski_nature_merged.json": {"rules": {"line_gap_m": 12.0}, "layers": {}}}
    rows = {r["name"]: r for r in pp.settings_rows(STEP["merge"], records)}
    assert ((rows["LINE_GAP_M"]["value"], rows["LINE_GAP_M"]["source"], rows["LINE_GAP_M"]["code_now"])
            == (12.0, "manifest", merge_features.LINE_GAP_M))
    assert rows["TWIN_APART_M"]["source"] == "code"                      # the manifest does not know it: say so
    assert "the code now says" in pp.step_html(STEP["merge"], records)


def test_numbers_in_sentences_follow_the_manifest_too():
    records = {"out/ski_nature_merged.json": {"rules": {"line_gap_m": 12.0}, "settings": {"miles": 9.0}}}
    text = ("Ends within {merge_features.LINE_GAP_M} m, areas within {merge_features.POLY_GAP_M} m, {settings.miles} miles, "
            "{len(elevation.BAND_COLUMNS)} bands, {model_config.MIN_GROUP_RUNS} runs in `EPSG:4326`")
    got = str(pp.fill(text, STEP["merge"], records))
    words = re.sub(r"<[^>]+>", "", got)
    assert "within 12 m" in got and "9 miles" in got and "16 bands" in words
    assert f"{mc.MIN_GROUP_RUNS} runs in EPSG:4326" in words
    assert got.count("does not record it") == 1          # POLY_GAP_M alone: a count and model_config.py carry no such mark


def test_a_constant_of_another_step_is_read_from_the_record_of_that_step():
    records = {"out/ski_nature_merged.json": {"rules": {"line_gap_m": 12.0}}}
    assert str(pp.fill("Within {merge_features.LINE_GAP_M} m.", STEP["elevation"], records)) == "Within 12 m."


@pytest.mark.parametrize("value, shown", [
    (12.0, "12"), (39147, "39,147"), (0.0011, "0.0011"), (123456.7, "123,457"), (True, "yes"), (None, md.DASH),
    (float("nan"), md.DASH), (float("inf"), "inf"), ([1, 2.5, "a"], "1, 2.5, a"), ({"n": 1}, "n: 1"),
    ("2026-11-08T21:20:59Z", "2026-11-08 21:20 UTC")])
def test_values_are_written_for_a_reader(value, shown):
    assert pp.format_value(value) == shown


def test_values_and_texts_are_escaped():
    records = {"out/ski_nature_merged.json": {"input_snapshot": "<b>now</b>"}}
    assert str(pp.fill("a < b, `<i>`, {input_snapshot}", STEP["merge"], records)) == (
        "a &lt; b, <code>&lt;i&gt;</code>, &lt;b&gt;now&lt;/b&gt;")


@pytest.mark.parametrize("key, module", [("merge", merge_features), ("elevation", elevation), ("surroundings", run_features),
                                         ("resorts", resort_names)])
def test_values_that_did_not_change_raise_no_false_alarm(key, module):
    step = STEP[key]
    rows = pp.settings_rows(step, {step.manifest: {"rules": as_json(module.rules())}})      # tuples and sets came back as lists
    assert rows and all(row["source"] == "manifest" and row["code_now"] is None for row in rows)


def test_settings_recorded_under_another_name():
    dem = {"settings": {"buffer_m": 250.0, "narrow_buffer_m": download_dem.NARROW_BUFFER_M}}
    miles = {"settings": {"miles": 10.0}}
    rows = {r["name"]: r for r in pp.settings_rows(STEP["dem"], {"dem/manifest.json": dem})}
    assert (rows["WIDE_BUFFER_M"]["value"], rows["WIDE_BUFFER_M"]["code_now"]) == (250.0, download_dem.WIDE_BUFFER_M)
    assert rows["NARROW_BUFFER_M"]["source"] == "manifest" and rows["NARROW_BUFFER_M"]["code_now"] is None
    assert any(row["value"] == 10.0 and row["source"] == "manifest"
               for row in pp.settings_rows(STEP["filter"], {"out/manifest.json": miles}))
    rows = {r["name"]: r for r in pp.settings_rows(STEP["elevation"],
                                                   {"out/ski_elevation.json": {"rules": {"spacing_m": [2.0, 30.0]}}})}
    spacing = rows["MIN_SPACING_M"]                                                             # its path is a place in a list
    assert (spacing["value"], spacing["code_now"]) == (2.0, elevation.MIN_SPACING_M)
    assert (rows["MAX_SPACING_M"]["value"], rows["MAX_SPACING_M"]["code_now"]) == (30.0, None)


def test_a_value_that_nobody_has_comes_from_nowhere():
    step = dataclasses.replace(STEP["filter"], settings=(pt.Setting("Distance from a run", path="settings.miles"),))
    [row] = pp.settings_rows(step, {})
    assert (row["value"], row["source"]) == ("not recorded", "")
    assert rows_of(pp.settings_table(step, {}))[-1] == ["Distance from a run", "not recorded", "", ""]
    [row] = pp.settings_rows(step, {"out/manifest.json": {"settings": {"miles": 10.0}}})
    assert (row["value"], row["source"]) == (10.0, "manifest")


MODEL_STEPS = ("selection", "transforms", "models", "tuning", "candidates", "calibration", "test", "analyses", "limits",
               "provenance")


@pytest.mark.parametrize("key", MODEL_STEPS)
def test_settings_of_the_models_count_as_recorded_while_the_hash_is_the_same(key):
    note = "Settings changed since the candidates were frozen; the values below are today's."
    for stored, sources, notes in ((mc.config_hash(), {"manifest"}, 0), ("other", {"code"}, 1), (None, {"code"}, 0)):
        records = {"model/candidates.json": {"config_hash": stored}} if stored else {}
        assert {row["source"] for row in pp.settings_rows(STEP[key], records)} == sources
        html = unescape(pp.step_html(STEP[key], records))
        assert html.count(note) == notes and "the code now says" not in html
        if notes:
            assert html.index(pt.WORDS["head_settings"]) < html.index(note) < html.index(STEP[key].settings[0].label)


@pytest.mark.parametrize("key", ["test", "analyses"])
def test_settings_of_the_results_are_compared_with_the_record_of_the_evaluation(key):
    def shown(frozen, evaluated, key=key):
        """Where the values are from, and whether a note names the freeze, or the results."""
        records = {pp.CANDIDATES: {"config_hash": frozen}, pp.RESULTS: {"config_hash": evaluated} if evaluated else {}}
        html = words_of(pp.step_html(STEP[key], records))
        [source] = {row["source"] for row in pp.settings_rows(STEP[key], records)}
        return source, pt.WORDS["settings_changed"] in html, "Settings changed since these results were worked out" in html

    now = mc.config_hash()
    assert shown("then", now) == ("manifest", False, False)     # a setting of the analyses changed, and they were run again
    assert shown(now, "then") == ("code", False, True)          # model_config.py was put back after such a run
    assert shown(now, None) == ("manifest", False, False) and shown("then", None) == ("code", True, False)      # no hash there
    assert shown(now, "then", "tuning") == ("manifest", False, False)       # the other steps go by the frozen candidates
    assert shown("then", now, "provenance") == ("code", True, False)


@pytest.mark.parametrize("key", ["dataset", "cleaning", "splits"])
def test_settings_of_the_dataset_are_compared_with_its_own_record(key):
    step, other = STEP[key], {"model/candidates.json": {"config_hash": "other"}}
    for record, sources, notes in (({"rules": {"config_hash": mc.config_hash()}}, {"manifest"}, 0),
                                   ({"rules": {"config_hash": "other"}}, {"code"}, 1), ({}, {"code"}, 0)):
        records = other | {step.manifest: record}
        assert {row["source"] for row in pp.settings_rows(step, records)} == sources
        html = unescape(pp.step_html(step, records))
        assert html.count(pt.WORDS["settings_changed_data"]) == notes and pt.WORDS["settings_changed"] not in html
    today = {"dataset": bd, "cleaning": cd, "splits": cd}[key].rules_hash()        # it covers the settings as well
    assert {row["source"] for row in pp.settings_rows(step, {step.manifest: {"rules_hash": today}})} == {"manifest"}


def test_the_table_of_settings_is_for_readers():
    record = {"model/candidates.json": {"config_hash": mc.config_hash()}}
    assert {row[3] for row in rows_of(pp.settings_table(STEP["tuning"], record)) if row} == {pt.WORDS["from_hash"]}
    assert "\N{DAGGER}" not in pp.step_html(STEP["calibration"], record)
    meaning = {row[0]: row[2] for row in rows_of(pp.settings_table(STEP["dem"], {})) if row}["KEEP_MARGIN_M"]
    assert "set to no data" in meaning and "NaN" in pp.constant_notes(download_dem.__file__)["KEEP_MARGIN_M"]


def test_a_seed_is_written_without_commas_in_every_table_of_settings():
    def values(key):
        return {row[0]: row[1] for row in rows_of(pp.settings_table(STEP[key], {})) if row}

    listed, test = values("provenance"), values("test")
    assert listed["SEED"] == str(mc.SEED) and listed["CV_SEEDS"] == ", ".join(map(str, mc.CV_SEEDS))
    assert listed["BOOTSTRAP_SEEDS"] == test["BOOTSTRAP_SEEDS"] == ", ".join(f"{k}: {v}" for k, v in mc.BOOTSTRAP_SEEDS.items())
    assert test["BOOTSTRAP_DRAWS"] == f"{mc.BOOTSTRAP_DRAWS:,}" and "," in test["BOOTSTRAP_DRAWS"]       # an amount keeps them
    step = dataclasses.replace(STEP["test"], settings=(pt.Setting("SEED", "model_config", "seed"),))
    [_, row] = rows_of(pp.settings_table(step, {pp.RESULTS: {"seed": 20270101}}))
    assert row[1] == f"20270101the code now says {mc.SEED}"


def test_constant_notes_come_from_the_source():
    notes = pp.constant_notes(mc.__file__)
    assert notes["MAX_ECE"].startswith("a candidate with a calibration error above this")
    assert all(notes[name] for name in vars(mc) if name.isupper())


def test_constant_notes_find_each_place_of_a_comment(tmp_path):
    (tmp_path / "some.py").write_text("""\
# ---------------------------------------------------------------- settings

# Far from both,
# in metres. SHARE is meant too.
GAP_M = 1.0
SHARE = 0.5
OTHER = 2
LONG = 3      # begins here
              # and ends here
LIST = [      # what the list holds
    1,        # not about the list
]

BARE = 4
FIRST, LAST = 1.0, 30.0    # both ends
def f():
    INNER = 5  # no constant of the module
""")
    assert pp.constant_notes(tmp_path / "some.py") == {
        "GAP_M": "Far from both, in metres. SHARE is meant too.", "SHARE": "Far from both, in metres. SHARE is meant too.",
        "OTHER": "", "LONG": "begins here and ends here", "LIST": "what the list holds", "BARE": "", "FIRST": "both ends",
        "LAST": "both ends"}


# ---------------------------------------------------------------- records

def test_a_changed_script_is_named():
    now = as_json(merge_features.rules())
    same = hashlib.md5(json.dumps(merge_features.rules(), sort_keys=True).encode()).hexdigest()
    records = {"out/ski_nature_merged.json": {"rules": now, "rules_hash": same}}
    assert "changed after the data was made" not in pp.script_state(STEP["merge"], records)
    records["out/ski_nature_merged.json"]["rules_hash"] = "older"
    own = pp.step_html(STEP["merge"], records)
    assert "changed after the data was made" in own and "describe the script as it is now" in own
    assert "not compared" in pp.script_state(STEP["clean"], {"out/ski_nature.json": {"rules_hash": "any"}})


@pytest.mark.parametrize("key, record", [
    ("elevation", {"rules_hash": elevation.rules_hash()}), ("surroundings", {"rules_hash": run_features.rules_hash()}),
    ("resorts", {"rules_hash": resort_names.rules_hash()}),
    ("dem", {"settings": {"script_md5": hashlib.md5(Path(download_dem.__file__).read_bytes()).hexdigest()}})])
def test_each_record_is_compared_with_todays_hash(key, record):
    step = STEP[key]
    assert pp.script_state(step, {step.manifest: record}) == pt.WORDS["script_same"]
    older = {name: "older" if isinstance(value, str) else dict.fromkeys(value, "older") for name, value in record.items()}
    assert pp.script_state(step, {step.manifest: older}) == pt.WORDS["script_changed"]
    assert pp.script_state(step, {}) == pt.WORDS["script_not_compared"]


def test_a_step_without_scripts_and_without_a_record_to_compare_says_nothing_about_them():
    step = dataclasses.replace(STEP["merge"], scripts=())
    assert pp.script_state(step, {}) == "" and pt.WORDS["script_not_compared"] not in pp.step_html(step, {})
    assert [key for key in STEP if pp.script_state(STEP[key], {}) == ""] == ["limits", "glossary"]


def test_a_page_about_the_scripts_of_another_step_says_when_these_changed():
    behind = {key: STEP[key].compared for key in STEP if STEP[key].compared and not STEP[key].scripts}
    assert behind == {"splits": pp.CLEANING, "analyses": pp.RESULTS,
                      **dict.fromkeys(("transforms", "candidates", "calibration"), pp.TRAINING)}
    for key, record in behind.items():
        records = {record: {"rules_hash": "older"}}
        assert "the scripts behind this page changed after the data was made" in pp.script_state(STEP[key], records)
        assert f'<p class="warn">{pt.WORDS["scripts_behind_changed"]}</p>' in pp.step_html(STEP[key], records)
        assert f"{key}: {pt.WORDS['scripts_behind_changed']}" in pp.attention(records)
        own = {pp.CLEANING: "cleaning", pp.TRAINING: "tuning", pp.RESULTS: "test"}[record]      # the page of the scripts
        assert pp.script_state(STEP[own], records) == pt.WORDS["script_changed"]
        assert f"{own}: {pt.WORDS['script_changed']}" in pp.attention(records)


def test_a_fact_the_manifest_lacks_is_named():
    def nested(paths):
        """A manifest with the value 1 at every path."""
        tree = {}
        for path in paths:
            *parents, leaf = path.split(".")
            node = tree
            for name in parents:
                node = node.setdefault(name, {})
            node[leaf] = 1
        return tree

    for step in (s for s in pt.STEPS if s.facts):
        paths = [path for _, path in step.facts]
        assert not any(other.startswith(path + ".") for path in paths for other in paths), step.key      # a fact is one value
        assert "not recorded" not in [row["value"] for row in pp.fact_rows(step, {step.manifest: nested(paths)})]
        assert pp.fact_rows(step, {step.manifest: nested(paths[:-1])})[-1]["value"] == "not recorded"
        assert (step.key, paths[-1]) in pp.missing_facts({step.manifest: nested(paths[:-1])})


def test_a_path_in_a_sentence_that_the_manifest_lacks_is_named(monkeypatch):
    step = dataclasses.replace(STEP["merge"], why="Because of {rules.nothing}.")
    monkeypatch.setattr(pt, "STEPS", (step,))
    assert ("merge", "rules.nothing") in pp.missing_facts({step.manifest: {"rules": {}}})
    assert pp.missing_facts({}) == []                    # without the manifest its page says so once, not once per number


def test_records_are_found_by_their_place(tmp_path):
    names = {"out/manifest.json": "a", "model/candidates.json": "b", "model/quick/candidates.json": "c",
             "model/quick/selection_log.csv": "stage\nd\n", "model/cv_results.csv": "stage\ne\n"}
    for name, text in names.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text if name.endswith("csv") else json.dumps({"candidates_md5": text}))
    full, quick = (pp.load_records(tmp_path, quick=quick) for quick in (False, True))
    assert (full["out/manifest.json"], full["model/candidates.json"]) == ({"candidates_md5": "a"}, {"candidates_md5": "b"})
    assert list(full["model/cv_results.csv"]["stage"]) == ["e"] and "model/selection_log.csv" not in full
    assert quick["out/manifest.json"] == {"candidates_md5": "a"} and quick["model/candidates.json"] == {"candidates_md5": "c"}
    assert list(quick["model/selection_log.csv"]["stage"]) == ["d"] and "model/cv_results.csv" not in quick


def test_a_quick_run_has_no_dataset_of_its_own():
    assert pp.place_of("model/difficulty_cleaning.json", quick=True) == "model/difficulty_cleaning.json"
    assert all(pp.place_of(path, quick=True) == path for path in STEP["cleaning"].review)
    assert pp.place_of("model/metrics.json", quick=True) == "model/quick/metrics.json"
    assert pp.place_of("model/resorts/manifest.json", quick=True) == "model/quick/resorts/manifest.json"
    assert pp.place_of("model/metrics.json", quick=False) == "model/metrics.json"
    assert pp.place_of("out/manifest.json", quick=True) == "out/manifest.json"


def test_results_of_other_candidates_are_left_out(tmp_path, monkeypatch):
    (tmp_path / "model").mkdir()
    frozen = {"candidates_md5": "now", "frozen_at": "2026-12-23T10:00:00+00:00", "openings": []}
    (tmp_path / "model" / "candidates.json").write_text(json.dumps(frozen))
    (tmp_path / "model" / "metrics.json").write_text(json.dumps({"candidates_md5": "then"}))
    (tmp_path / "model" / "difficulty_model_errors.csv").write_text("the errors of the others")
    records = pp.load_records(tmp_path, quick=False)
    assert "model/metrics.json" not in records and "made for other candidates" in records["results_problem"]
    pp.main(["--data-dir", str(tmp_path)])
    for own in (text_of(page_of(tmp_path), key) for key in ("test", "analyses")):       # the list of errors is theirs as well
        assert 'href="difficulty_model_errors' not in own
        assert "difficulty_model_errors.csv (belongs to other candidates)" in own
        assert "difficulty_model_errors.html (missing or empty)" in own                 # there is no such file
    step = dataclasses.replace(STEP["merge"], key="other", manifest="model/metrics.json", settings=(), facts=())
    monkeypatch.setattr(pt, "STEPS", (step,))
    pp.main(["--data-dir", str(tmp_path)])
    html = page_of(tmp_path)
    assert html.count("The record of this step belongs to other candidates (model/metrics.json).") == 1
    assert "No record of this step was found (model/metrics.json)" not in html
    above = html[:html.index("<section")]
    assert "made for other candidates" in above and md.freeze_line(frozen, None, False) in above


# ---------------------------------------------------------------- the page

def test_a_data_folder_without_any_record_still_gives_all_pages(tmp_path):
    (tmp_path / "model").mkdir()
    pp.main(["--data-dir", str(tmp_path)])
    html = page_of(tmp_path)
    assert html.count('<section class="step"') == len(pt.STEPS)
    assert re.search(r'<nav class="steps">\s*<ol aria-label="Steps">', html)
    assert re.findall(r'<nav class="steps">.*?</nav>', html, re.S)[0].count('href="#') == len(pt.STEPS)
    assert html.count("No record of this step was found") == sum(s.manifest is not None for s in pt.STEPS)
    assert not re.search(r"<script[^>]+src=", html)
    assert md.top_bar("process") in html and md.freeze_line(None, None, False) in html
    assert pp.page_problems(html) == [] and len(pp.page_problems(html + '<a href="#nowhere">a dead link</a>')) == 1
    assert str(tmp_path) not in html


def test_the_overview_lists_every_step_with_its_files(tmp_path):
    chain = [row for row in rows_of(pp.step_html(STEP["overview"], {})) if len(row) == 3]
    others = [step for step in pt.STEPS if step.key != "overview"]
    assert [row[0] for row in chain] == [step.title for step in others]
    for row, step in zip(chain, others):
        assert all(path.rpartition("/")[2] in row[1] for path, _ in step.reads)
        assert all(path.rpartition("/")[2] in row[2] for path, _ in step.writes)


def test_no_step_reads_what_only_a_later_one_writes():
    order = {path: place for place, step in enumerate(pt.STEPS) for path, _ in step.writes}
    early = [(step.key, path) for place, step in enumerate(pt.STEPS) for path, _ in step.reads if order.get(path, place) > place]
    assert early == [] and "model/resorts/manifest.json" in dict(STEP["match"].reads)


def test_the_analyses_name_every_file_they_read():
    reads = {key: set(dict(STEP[key].reads)) for key in ("test", "analyses")}
    assert reads["analyses"] == reads["test"] | {"model/test_predictions.csv"}      # one script; it saves the predictions between


def test_a_review_file_stands_after_the_one_its_note_refers_to():
    for step in pt.STEPS:
        above = set()
        for path in step.review:
            stem = path.rpartition(".")[0]
            assert not dict(step.writes)[path].startswith("the same") or stem in above, (step.key, path)
            above.add(stem)


def test_every_step_leads_to_its_neighbours(tmp_path):
    turns = {step.key: re.findall(r'href="#(\w+)"', re.search(r'<nav class="turn".*?</nav>', pp.step_html(step, {}), re.S)[0])
             for step in pt.STEPS}
    keys = [step.key for step in pt.STEPS]
    assert turns[keys[0]] == [keys[1]] and turns[keys[-1]] == [keys[-2]]
    assert all(turns[key] == [before, after] for before, key, after in zip(keys, keys[1:], keys[2:]))


@pytest.mark.parametrize("what, limit, words", [
    ("Ends within {merge_features.NO_SUCH_NAME} m.", 100, "NO_SUCH_NAME"), ("The {settings.nothing} is only missing.", 100, None),
    ("As it is.", 0, "MB")])
def test_a_page_with_a_mistake_is_not_written(tmp_path, monkeypatch, what, limit, words):
    (tmp_path / "model").mkdir()
    monkeypatch.setattr(pp, "MAX_PAGE_MB", limit)
    monkeypatch.setattr(pt, "STEPS", tuple(dataclasses.replace(step, what=what) if step.key == "merge" else step
                                           for step in pt.STEPS))
    if words is None:
        pp.main(["--data-dir", str(tmp_path)])
        assert "The not recorded is only missing." in text_of(page_of(tmp_path), "merge")
        return
    with pytest.raises(SystemExit, match=words):
        pp.main(["--data-dir", str(tmp_path)])
    assert not list((tmp_path / "model").iterdir())


@pytest.mark.parametrize("left", [
    "{merge_features.no_such_name.X}", "{len(elevation.NOTHING)}", "{len(elevation.BAND_COLUMNS}", "{NEAR_M}",
    "{elevation.BAND COLUMNS}", "{elevation.UPHILL_M:g}", "{model_config.MAX_ECE:.0%}", "{rules.spacing_m[0]}",
    "{settings.miles!r}", "{summary.by_kind.lines piste:downhill.groups}", "{elevation.UPHILL_M, elevation.FLAT_DEG}",
    "{elevation.UPHILL_M", "{}", "}"])
def test_every_kind_of_wrong_placeholder_is_found(left):
    html = pp.step_html(dataclasses.replace(STEP["merge"], what=f"Up to {left} metres."), {})
    links = "".join(f'<section class="step" id="{step.key}"></section>' for step in pt.STEPS if step.key != "merge")
    problems = pp.page_problems(html + links)
    assert len(problems) == 1 and "merge" in problems[0] and left in problems[0]


def test_an_older_page_stays_when_the_new_one_has_a_mistake(tmp_path, monkeypatch):
    (tmp_path / "model").mkdir()
    pp.main(["--data-dir", str(tmp_path)])
    page = tmp_path / "model" / "difficulty_model_process.html"
    before = page.read_bytes()
    monkeypatch.setattr(pp, "MAX_PAGE_MB", 0)
    with pytest.raises(SystemExit):
        pp.main(["--data-dir", str(tmp_path), "--force"])
    assert page.read_bytes() == before and [path.name for path in page.parent.iterdir()] == [page.name]


def write_record(data_dir, **values):
    (data_dir / "out").mkdir(exist_ok=True)
    (data_dir / "model").mkdir(exist_ok=True)
    (data_dir / "out" / "manifest.json").write_text(json.dumps(values))


def test_counts_and_times_are_those_of_the_manifest(tmp_path):
    write_record(tmp_path, run_geometries=39147, started="2026-12-01T10:00:00+00:00", finished="2026-12-01T10:42:00+00:00")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "manifest.json").write_text(json.dumps({"updated": "2026-11-09T08:00:00+00:00",
                                                                "snapshot": "2026-11-08T21:20:00Z"}))
    pp.main(["--data-dir", str(tmp_path)])
    html = page_of(tmp_path)
    assert "39,147" in text_of(html, "filter") and html.count("39,147") == text_of(html, "filter").count("39,147")
    assert "42 min" in text_of(html, "filter") and "run time not recorded" in text_of(html, "download")
    assert "2026-11-08 21:20 UTC" in text_of(html, "download")


@pytest.mark.parametrize("record, words", [
    ({"started": "2026-12-01T10:00:00+00:00", "finished": "2026-12-01T10:00:13+00:00"}, "13 s"),
    ({"started": "2026-12-01T10:00:00Z", "finished": "2026-12-01T12:15:00Z"}, "2 h 15 min"),
    ({"finished": "2026-12-01T12:15:00Z"}, "Finished 2026-12-01 12:15 UTC, run time not recorded."),
    ({"updated": "2026-12-01T12:15:00Z", "started": "2026-12-01T10:00:00Z"}, "run time not recorded")])
def test_how_long_a_step_took(record, words):
    assert words in pp.run_time(STEP["merge"], {"out/ski_nature_merged.json": record})


def test_the_pages_of_the_test_say_how_long_it_took(quick_model_dir):
    html = process(quick_model_dir)
    metrics = json.loads((quick_model_dir / "model" / "quick" / "metrics.json").read_text())
    took, ended = pp.times_of(metrics)
    for key in ("test", "analyses", "match"):
        page = words_of(text_of(html, key))
        assert pt.WORDS["took"].format(time=took, finished=ended) in page and "run time not recorded" not in page, key


def test_a_later_evaluation_is_not_shown_as_the_time_of_the_test():
    """A run that works on from the stored predictions has its own times in metrics.json; the test is timed by its opening."""
    old = {"opened_at": "2026-12-01T08:00:00+00:00", "completed_at": "2026-12-01T08:01:00+00:00", "candidates_md5": "earlier"}
    frozen = {"candidates_md5": "now", "openings": [old, OPENED | {"candidates_md5": "now"}]}
    later = {"candidates_md5": "now", "started": "2026-12-26T09:00:00+00:00", "finished": "2026-12-26T09:12:00+00:00"}
    records = {pp.CANDIDATES: frozen, pp.RESULTS: later}
    for key in ("test", "match"):
        said = pp.run_time(STEP[key], records)
        assert said.index("opened 2026-12-24 10:00 UTC") < said.index("saved 2026-12-24 10:05 UTC") < said.index("12 min"), key
        assert "2026-12-26 09:12 UTC" in said and "2026-12-01" not in said, key
        assert pt.WORDS["took"].format(time="12 min", finished="2026-12-26 09:12 UTC") not in said, key
        without = pp.run_time(STEP[key], records | {pp.RESULTS: {"finished": later["finished"]}})
        assert "opened 2026-12-24 10:00 UTC" in without and "2026-12-26 09:12 UTC" in without and "not recorded" in without
    assert pp.run_time(STEP["analyses"], records) == pt.WORDS["took"].format(time="12 min", finished="2026-12-26 09:12 UTC")
    # No finished opening of these candidates, as in a quick run: the run scored its test runs itself.
    for openings in ([], [old], [OPENED | {"candidates_md5": "now", "completed_at": None}]):
        said = pp.run_time(STEP["test"], records | {pp.CANDIDATES: frozen | {"openings": openings}})
        assert said == pt.WORDS["took"].format(time="12 min", finished="2026-12-26 09:12 UTC")


def test_a_record_without_times_has_no_line_on_them():
    assert pp.run_time(STEP["merge"], {"out/ski_nature_merged.json": {"rules": {}}}) == "" == pp.run_time(STEP["merge"], {})
    step = dataclasses.replace(STEP["merge"], manifest="model/feature_spec.json")
    training = {"started": "2026-12-01T10:00:00Z", "finished": "2026-12-01T10:37:00Z"}
    assert "37 min" in pp.run_time(step, {"model/feature_spec.json": {}, "model/development.json": training})


def test_review_files_are_linked_from_where_the_page_lies(tmp_path):
    for name, text in {"merge_review.html": "x", "merge_groups.csv": ""}.items():
        (tmp_path / "out").mkdir(exist_ok=True)
        (tmp_path / "out" / name).write_text(text)
    for quick, way in ((False, "../out/"), (True, "../../out/")):
        pp.main(["--data-dir", str(tmp_path), *(["--quick"] if quick else [])])
        own = text_of(page_of(tmp_path, quick), "merge")
        assert f'href="{way}merge_review.html"' in own
        assert 'merge_groups.csv"' not in own and 'merge_near_misses.csv"' not in own           # empty, and missing
        assert "merge_groups.csv" in own and "merge_near_misses.csv" in own


def test_a_quick_page_says_what_it_is(tmp_path):
    (tmp_path / "model").mkdir()
    for flags in ([], ["--quick"]):
        pp.main(["--data-dir", str(tmp_path), *flags])
        html = page_of(tmp_path, quick=bool(flags))
        assert ("smoke test, not results" in html[:html.index("<section")]) == bool(flags)


def banners_of(html):
    """Title -> text of every banner above the steps."""
    found = re.findall(r'<div class="banner" role="note"><p><strong>&#9888; (.*?)\.</strong> (.*?)</p></div>', html, re.S)
    return {unescape(title): unescape(text) for title, text in found}


def test_the_banners_are_those_of_the_dashboard(copy_of_quick, monkeypatch):
    folder, rebuilt = copy_of_quick
    monkeypatch.setattr(pt, "STEPS", (STEP["viewer"], STEP["limits"]))          # the banners are above the steps
    assert list(banners_of(rebuilt())) == [md.BANNER_TITLES["quick"]]
    with (folder.parent / "difficulty_model_data.csv").open("a") as file:
        file.write("\n")                                        # the dataset was made anew, so the pages are built again
    assert list(banners_of(rebuilt())) == [md.BANNER_TITLES[about] for about in ("quick", "data")]
    (folder / "resorts").mkdir()
    (folder / "resorts" / "manifest.json").write_text(json.dumps({"candidates_md5": "another"}))
    here = banners_of(rebuilt("candidates.json", candidates_md5="of a newer training"))
    assert list(here) == [title for about, title in md.BANNER_TITLES.items() if about != "data"]
    art = md.load_artifacts(folder)
    there = {banner["title"]: banner["text"] for banner in md.banners(art)}
    assert [title for title in there if title in here] == list(here)
    assert here[md.BANNER_TITLES["training"]] == there[md.BANNER_TITLES["training"]]
    assert "train_models.py --quick" in here[md.BANNER_TITLES["training"]]
    rebuilt("metrics.json", candidates_md5="of a newer training")
    here = banners_of(rebuilt("development.json", candidates_md5="of a newer training"))
    assert list(here) == [md.BANNER_TITLES[about] for about in ("quick", "data", "viewer")]
    assert here[md.BANNER_TITLES["data"]] == md.dataset_text(md.load_artifacts(folder))


def test_a_record_that_lacks_what_a_banner_asks_for_does_not_stop_the_build(quick_model_dir, monkeypatch, caplog):
    monkeypatch.setattr(pt, "STEPS", (STEP["test"],))
    records = pp.load_records(quick_model_dir, quick=True) | {pp.VIEWER: {}}
    for name, lost, said in ((pp.CANDIDATES, "candidates_md5", ("quick", "training", "viewer")),
                             (pp.CANDIDATES, "frozen_at", ("quick", "viewer")), (pp.CANDIDATES, "openings", ("quick", "viewer")),
                             (pp.TRAINING, "candidates_md5", ("quick", "training", "viewer")),
                             (pp.RESULTS, "candidates_md5", ("quick", "viewer")), (pp.RESULTS, "inputs", ("quick", "viewer"))):
        caplog.clear()
        html = pp.render(records | {name: {key: value for key, value in records[name].items() if key != lost}})
        assert pp.page_problems(html) == [] and list(banners_of(html)) == [md.BANNER_TITLES[about] for about in said]
        assert "no candidates_md5" in banners_of(html)[md.BANNER_TITLES["viewer"]]          # the record of the 3D page has none
        assert ("a record lacks 'frozen_at'" in caplog.text) == (lost == "frozen_at")


@pytest.mark.parametrize("name", ["metrics.json", "candidates.json"])
def test_results_that_do_not_say_whose_they_are_are_left_out(copy_of_quick, monkeypatch, name):
    """Nobody can tell that they are the results of the present candidates, so they are treated as those of others."""
    folder, rebuilt = copy_of_quick
    monkeypatch.setattr(pt, "STEPS", (STEP["test"],))
    content = json.loads((folder / name).read_text())
    del content["candidates_md5"]
    (folder / name).write_text(json.dumps(content))
    html = rebuilt()
    assert f"{name} has no candidates_md5" in banners_of(html)[md.BANNER_TITLES["results"]]
    assert pt.WORDS["other_candidates"].format(path="model/quick/metrics.json") in html
    records = pp.load_records(folder.parents[1], quick=True)
    assert pp.RESULTS not in records and set(records["links"].values()) == {None}


def test_results_of_unknown_candidates_do_not_stop_the_build(copy_of_quick, monkeypatch):
    folder, rebuilt = copy_of_quick
    monkeypatch.setattr(pt, "STEPS", (STEP["test"],))
    frozen = json.loads((folder / "candidates.json").read_text())
    (folder / "candidates.json").write_text(json.dumps({key: own for key, own in frozen.items() if key != "candidates_md5"}))
    html = rebuilt()
    assert "candidates.json has no candidates_md5. Smoke test with pretend test runs" in html
    assert md.BANNER_TITLES["training"] in banners_of(html)


def test_conventions(tmp_path):
    page = tmp_path / "model" / "difficulty_model_process.html"

    def run(*flags):
        pp.main(["--data-dir", str(tmp_path), *flags])

    write_record(tmp_path, run_geometries=1)
    run("--report")
    assert not page.exists()
    run()
    first = page.stat().st_mtime_ns
    run()
    assert page.stat().st_mtime_ns == first
    write_record(tmp_path, run_geometries=22222)
    run()
    assert "22,222" in page.read_text(encoding="utf-8")
    source = Path(pp.__file__).read_text(encoding="utf-8")
    assert "ordinal_models" not in source and "joblib" not in source


STAND_IN = """\
const listeners = {}, addEventListener = (name, run) => { listeners[name] = run; };
const matchMedia = () => ({matches: false});
const location = {hash: HASHES[0]};
const classes = () => { const set = new Set(); return {set, add: name => set.add(name),
  toggle: (name, on) => on ? set.add(name) : set.delete(name)}; };
let focused = null, scrolled = 0;
const steps = KEYS.map(key => ({id: key, classList: classes(),
  querySelector: () => ({textContent: "Page " + key, focus: () => { focused = key; }})}));
const links = KEYS.map(key => ({hash: "#" + key, current: null, setAttribute(name, value) { this.current = value; },
  removeAttribute() { this.current = null; }}));
const document = {title: "How it was made", documentElement: {classList: classes()},
  body: {scrollIntoView: () => { scrolled += 1; }}, querySelectorAll: what => what.startsWith("nav") ? links : steps};
const state = () => ({chosen: steps.filter(step => step.classList.set.has("chosen")).map(step => step.id),
  current: links.filter(link => link.current === "page").map(link => link.hash), title: document.title, focused, scrolled,
  one: document.documentElement.classList.set.has("one")});
"""


@pytest.mark.skipif(not Path(JSC).exists(), reason="needs the JavaScript engine of macOS")
def test_the_address_chooses_the_step(tmp_path):
    hashes = ["#merge", "#dem", "#nowhere", ""]                  # the page opened at a step, then three changes of the address
    visits = "".join(f"location.hash = {json.dumps(way)}; listeners.hashchange(); seen.push(state());" for way in hashes[1:])
    file = tmp_path / "visit.js"
    file.write_text(f"const HASHES = {json.dumps(hashes)}, KEYS = {json.dumps(list(STEP))};\n{STAND_IN}\n{pp.STEPS_JS}\n"
                    f"const seen = [state()];\n{visits}\nprint(JSON.stringify(seen));", encoding="utf-8")
    done = subprocess.run([JSC, str(file)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    seen, first = json.loads(done.stdout), pt.STEPS[0].key
    assert [visit["chosen"] for visit in seen] == [["merge"], ["dem"], [first], [first]]         # always exactly one
    assert [visit["current"] for visit in seen] == [["#merge"], ["#dem"], [f"#{first}"], [f"#{first}"]]
    assert seen[1]["title"] == "Page dem - How it was made" and all(visit["one"] for visit in seen)
    assert (seen[0]["focused"], seen[0]["scrolled"]) == (None, 0)                      # opening the page moves nothing
    assert (seen[1]["focused"], seen[1]["scrolled"]) == ("dem", 1)


def test_a_new_review_file_is_linked_without_force(tmp_path):
    write_record(tmp_path, run_geometries=1)
    pp.main(["--data-dir", str(tmp_path)])
    assert "../out/merge_review.html" not in page_of(tmp_path)
    (tmp_path / "out" / "merge_review.html").write_text("x")
    pp.main(["--data-dir", str(tmp_path)])
    assert "../out/merge_review.html" in page_of(tmp_path)


def test_a_mistyped_data_folder_is_not_made(tmp_path):
    with pytest.raises(SystemExit, match="data folder"):
        pp.main(["--data-dir", str(tmp_path / "typo")])
    assert not (tmp_path / "typo").exists()


def test_report_names_what_is_missing_and_what_to_write(tmp_path, monkeypatch, capsys):
    write_record(tmp_path, run_geometries=1)
    monkeypatch.setitem(pt.CHECKED, "merge_features.py", "older")
    pp.main(["--data-dir", str(tmp_path), "--report"])
    said = capsys.readouterr().out
    assert "raw/manifest.json" in said and "zone_areas" in said
    assert hashlib.md5(Path(merge_features.__file__).read_bytes()).hexdigest() in said


# ---------------------------------------------------------------- the tables of the steps

LAYERS = {"points": {"read": 200, "kept": 50, "rules": {"natural": 30, "piste": 25}},
          "lines": {"read": 1000, "kept": 400, "rules": {"natural": 1200, "piste": 7}}}


def test_layers_show_what_was_kept():
    for key, path in (("filter", "out/manifest.json"), ("clean", "out/ski_nature.json")):
        rows = rows_of(pp.TABLES[key](STEP[key], {path: {"layers": LAYERS}}))
        assert ["points", "200", "50", "25.0%"] in rows and ["lines", "1,000", "400", "40.0%"] in rows


def test_keep_rules_are_in_words_with_their_matches():
    html = pp.TABLES["clean"](STEP["clean"], {"out/ski_nature.json": {"layers": LAYERS}})
    rows = {row[0]: row for row in rows_of(html) if row}
    assert rows["natural"][2] == "1,230" and rows["piste"][2] == "32" and rows["lifts"][2] == md.DASH
    assert all(rows[name][1] for name in ("natural", "piste", "lifts", "ski_routes"))


def test_every_keep_rule_and_type_and_flag_has_its_words():
    layer = pp.module_of("clean_features").Layer("lines", ["name", "building"])
    rules = [name for name, _ in pp.module_of("clean_features").general_rules(layer)] + ["ski_routes"]
    assert list(pp.words_for("keep")) == rules
    assert list(pp.words_for("type")) == [kind.name for kind in run_features.TYPES]
    source = Path(elevation.__file__).read_text(encoding="utf-8")
    assert all(f'"{flag}"' in source for flag in pp.words_for("flag"))
    assert {"path_straight", "path_wide", "few_pixels"} <= set(pp.words_for("flag"))        # those of run areas only


def test_merge_page_shows_before_and_after_and_near_misses():
    record = {"layers": {"lines": {"before": 970, "replaced": 189, "merged_features": 26, "after": 807}},
              "summary": {"near_misses": {"qualifier differs": 3107, "a new reason": 5}}}
    rows = rows_of(pp.TABLES["merge"](STEP["merge"], {"out/ski_nature_merged.json": record}))
    assert ["lines", "970", "189", "26", "807"] in rows
    near = {row[0]: row[-1] for row in rows if row}
    assert (near["qualifier differs"], near["a new reason"]) == ("3,107", "5")


@pytest.mark.parametrize("key, place, module, name, absent", [
    ("merge", "near_misses", merge_features, "twin lifts", "drawn twice?"),
    ("elevation", "flags", elevation, "steep", "no_data")])
def test_a_count_that_the_record_lacks_is_0_only_if_todays_script_made_it(key, place, module, name, absent):
    def shown(record):
        rows = rows_of(pp.TABLES[key](STEP[key], {STEP[key].manifest: record}))
        return [next(row[-1] for row in rows if row and row[0] == wanted) for wanted in (name, absent)]

    today = hashlib.md5(json.dumps(module.rules(), sort_keys=True).encode()).hexdigest()
    found = {"summary": {place: {name: 6}}}
    assert shown(found | {"rules_hash": today}) == ["6", "0"]                       # it looked for the other and found none
    assert shown(found | {"rules_hash": "older"}) == ["6", "not recorded"]          # an older script may not have known it
    assert shown(found) == ["6", "not recorded"]                                    # nobody can say which script it was
    assert shown({"summary": {place: {}}, "rules_hash": today}) == ["0", "0"]
    assert shown({"summary": {}, "rules_hash": today}) == ["not recorded"] * 2      # the whole list is missing


def test_dem_page_lists_the_sources_in_order_without_its_long_lists():
    sources = [{"key": "usgs-13", "priority": 8, "res_m": 10.0, "dataset": "tiles", "vertical_datum": "NAVD88",
                "licence": "public domain", "attribution": "USGS"},
               {"key": "dogami-1m", "priority": 6, "res_m": 0.9144000000000001, "dataset": "mosaic", "vertical_datum": "NAVD88",
                "licence": "free", "attribution": "DOGAMI"}]
    record = {"sources": sources, "per_source": {"usgs-13": {"cells": 748}}, "etags": {"a": "secret-etag"},
              "empty_cells": ["secret-cell"]}
    html = pp.step_html(STEP["dem"], {"dem/manifest.json": record})
    rows = [row for row in rows_of(html) if row and row[0] in ("usgs-13", "dogami-1m")]
    assert [row[0] for row in rows] == ["dogami-1m", "usgs-13"] and rows[1][-1] == "748" and rows[0][-1] == md.DASH
    assert "0.91" in rows[0] and "secret" not in html


def test_elevation_page_sets_the_ground_beside_the_run():
    summary = {"slope_band_mean_pct_runs": {"slope_10_20_pct": 42.88, "slope_over_20_pct": 30.01},
               "along_band_mean_pct_runs": {"along_10_20_pct": 36.49}, "flags": {"steep": 748},
               "aspect_main_runs": {"N": 30, "S": 10}, "line_km_by_source": {"usgs-1m": 300.0, "usgs-13": 100.0}}
    rows = rows_of(pp.TABLES["elevation"](STEP["elevation"], {"out/ski_elevation.json": {"summary": summary}}))
    assert ["10 to 20 degrees", "42.9%", "36.5%"] in rows and ["20 degrees or more", "30.0%", md.DASH] in rows
    counts = {row[0]: row[-1] for row in rows if row}
    assert counts["steep"] == "748"
    assert ["N", "30", "75.0%"] in rows and ["usgs-1m", "300", "75.0%"] in rows


def test_surroundings_page_lists_the_types_in_words():
    record = {"rules": {"types": {"forest": "SELECT secret"}}, "summary": {"mean_pct": {
        "length_weighted": {"forest_inside_pct": 13.0, "forest_near_pct": 52.0, "lift_near_pct": 15.1, "unmapped_pct": 77.2},
        "area_weighted": {"forest_inside_pct": 38.1}}}}
    html = pp.step_html(STEP["surroundings"], {"out/run_features.json": record})
    rows = {row[0]: row[2:] for row in rows_of(html) if len(row) == 6}
    assert rows["forest"] == ["13.0%", "52.0%", "38.1%", md.DASH] and rows["lift"] == [md.DASH, "15.1%", md.DASH, md.DASH]
    assert "77.2%" in words_of(html) and "SELECT" not in html


@pytest.mark.parametrize("step", pt.STEPS, ids=lambda step: step.key)
def test_tables_cope_with_records_that_lack_a_part(step):
    for record in ({}, {"layers": {}, "summary": {}, "regions": [], "sources": []}, {"layers": {"lines": {}}, "regions": [{}],
                                                                                     "sources": [{}]}):
        assert "<section" in pp.step_html(step, {step.manifest: record} if step.manifest else {})


def without(record, *way):
    """A copy of a record without the entry at the end of the way."""
    copy = as_json(record)
    *parents, last = way
    inner = copy
    for name in parents:
        inner = inner[name]
    del inner[last]
    return copy


@pytest.mark.parametrize("key, name, less, script", [
    ("cleaning", pp.CLEANING, lambda record: without(record, "funnel", 0, "rule"), "clean_dataset.py"),
    ("selection", pp.TRAINING, lambda record: without(record, "block_ablation", 0, "change"), "train_models.py --quick"),
    ("selection", pp.SELECTION_LOG, lambda log: log.drop(columns="decision"), "train_models.py --quick"),
    ("tuning", pp.FITS, lambda fits: fits.drop(columns="not_converged"), "train_models.py --quick"),
    ("models", pp.FITS, lambda fits: fits.drop(columns="setting_id"), "train_models.py --quick"),
    ("candidates", pp.CANDIDATES, lambda record: without(record, "candidates", 0, "n_trees"), "train_models.py --quick"),
    ("calibration", pp.TRAINING, lambda record: without(record, "calibration", "candidate_2", "after"),
     "train_models.py --quick"),
    ("match", pp.RESULTS, lambda record: record | {"confusion": {"out": {"candidate_1": [[1, 2], [3]]}}},
     "evaluate_models.py --quick")])
def test_tables_that_lack_an_inner_part_are_replaced_by_a_note(quick_model_dir, caplog, key, name, less, script):
    records = pp.load_records(quick_model_dir, quick=True)
    assert "lacks a part that they need" not in pp.step_html(STEP[key], records)
    html = pp.step_html(STEP[key], records | {name: less(records[name])})
    note = f'{pt.WORDS["tables_missing"]}. {pt.WORDS["run_script_again"].format(script=script)}'
    assert f'<p class="warn">{note}</p>' in html and script in note
    assert STEP[key].title in html and STEP[key].more[0][0] in html                     # the rest of the page is there
    assert key in caplog.text and "lacks a part" in caplog.text


def test_the_note_on_missing_tables_names_the_script_that_makes_the_record(monkeypatch):
    def broken(step, records):
        raise KeyError("lost")

    named, without_a_record = {}, []
    for key in list(pp.TABLES):
        monkeypatch.setitem(pp.TABLES, key, broken)
        try:
            named[key] = re.search(r"Run (\S+\.py) again", pp.tables_of(STEP[key], {}))[1]
        except KeyError:
            without_a_record.append(key)
    assert without_a_record == ["overview", "database", "glossary"]     # nothing but the code can be wrong there
    assert named == {
        "download": "download_osm.py", "filter": "filter_near_runs.py", "clean": "clean_features.py",
        "merge": "merge_features.py", "dem": "download_dem.py", "elevation": "elevation.py", "surroundings": "run_features.py",
        "dataset": "build_dataset.py",
        **dict.fromkeys(("cleaning", "splits"), "clean_dataset.py"), "viewer": "resort_viewer.py",
        **dict.fromkeys(("selection", "transforms", "models", "tuning", "candidates", "calibration", "provenance"),
                        "train_models.py"),
        **dict.fromkeys(("test", "analyses", "match"), "evaluate_models.py")}


def test_after_the_opening_no_page_advises_to_train_again(quick_model_dir):
    """train_models.py refuses that then. The dashboard gives the same way out (evaluate_models.refusal)."""
    records = pp.load_records(quick_model_dir, quick=True) | {"quick": False}
    records[pp.TRAINING] = without(records[pp.TRAINING], "block_ablation", 0, "change")
    records[pp.CLEANING] = without(records[pp.CLEANING], "funnel", 0, "rule")
    before = words_of(pp.tables_of(STEP["selection"], records))
    assert "Run train_models.py again, and then the steps after it." in before and "restore" not in before
    records[pp.CANDIDATES] = records[pp.CANDIDATES] | {"openings": [OPENED | {"candidates_md5": "of earlier candidates"}]}
    after = words_of(pp.tables_of(STEP["selection"], records))
    assert after == ev.refusal(pt.WORDS["tables_missing"], records[pp.CANDIDATES])
    assert "restore what was there at the freeze" in after and "train_models.py refuses to train again" in after
    assert "Run clean_dataset.py again" in words_of(pp.tables_of(STEP["cleaning"], records))         # that script does not refuse


def test_no_page_of_a_whole_run_lacks_its_tables(quick_model_dir, tmp_path):
    (tmp_path / "model").mkdir()
    pp.main(["--data-dir", str(tmp_path)])
    assert "lacks a part that they need" not in process(quick_model_dir) + page_of(tmp_path)


# ---------------------------------------------------------------- from the dataset to calibration

def test_cleaning_page_shows_every_rule_with_this_runs_counts(quick_model_dir):
    lines = {row[0]: row for row in rows_of(text_of(process(quick_model_dir), "cleaning")) if row and row[0] in cd.RULES}
    funnel = json.loads((quick_model_dir / "model" / "difficulty_cleaning.json").read_text())["funnel"]
    assert list(lines) == list(cd.RULES)
    for row in funnel:
        assert lines[row["rule"]][1:4] == [cd.RULES[row["rule"]][1], f'{row["n"]:,}', f'{row["n_left"]:,}']


def test_cleaning_page_shows_what_became_of_the_runs(quick_model_dir):
    record = json.loads((quick_model_dir / "model" / "difficulty_cleaning.json").read_text())
    html = text_of(process(quick_model_dir), "cleaning")
    lines = {row[0]: row for row in rows_of(html) if row}
    assert list(pp.words_for("status")) == list(cd.STATUSES) and list(pp.words_for("doubt")) == list(cd.FLAGS)
    assert all(lines[status][-1] == f"{record['status_counts'].get(status, 0):,}" for status in cd.STATUSES)
    assert all(lines[flag][-2:] == [rule, f"{record['flag_counts'][flag]:,}"] for flag, rule in cd.FLAGS.items())
    changed = {"dropped_share_by_class": {"easy": 0.125, "unlabelled": 0.5}, "status_counts": {"model": 5}}
    rows = rows_of(pp.TABLES["cleaning"](STEP["cleaning"], {"model/difficulty_cleaning.json": changed}))
    assert ["easy", "12.5%"] in rows and ["no rating", "50.0%"] in rows and ["advanced", md.DASH] in rows
    assert next(row for row in rows if row and row[0] == "dropped")[-1] == "not recorded"    # by scripts nobody knows


def test_cleaning_page_says_where_unrated_and_freeride_runs_leave_the_count(monkeypatch):
    def note():
        return words_of(pp.TABLES["cleaning"](STEP["cleaning"], {}))

    [unrated] = [rule for rule, (_, what) in cd.RULES.items() if what == "no rating"]
    [freeride] = [rule for rule, (_, what) in cd.RULES.items() if what.startswith("rated freeride")]
    assert (f"The first row shows all runs; unrated runs leave the count at {unrated} and freeride runs at {freeride}." in note())
    assert next(iter(cd.RULES.values()))[0] not in ("score_only", "drop")          # so the first rule takes no run out
    rules = {{unrated: "R71", freeride: "R72"}.get(rule, rule): own for rule, own in cd.RULES.items()}
    monkeypatch.setattr(cd, "RULES", rules)
    assert "unrated runs leave the count at R71 and freeride runs at R72." in note()                        # not typed
    monkeypatch.setattr(cd, "RULES", {"R70": ("score_only", "closed this season")} | dict(reversed(rules.items())))
    assert "unrated runs leave the count at R71 and freeride runs at R72." in note()      # one more such rule, another order
    monkeypatch.setattr(cd, "RULES", {rule: own for rule, own in rules.items() if rule != "R72"})
    assert "unrated runs leave the count at R71 and freeride runs at not recorded." in note()          # and one less


def test_dataset_page_leads_from_rating_to_class(copy_of_quick):
    folder, rebuilt = copy_of_quick
    path = folder.parent / "difficulty_dataset.json"
    counts = {"easy": 4111, "Easy": 6, "Advanced": 4, bd.NO_LABEL: 1203, "freeride": 1663}
    path.write_text(json.dumps(json.loads(path.read_text()) | {"rows_by_raw_label": counts}))
    lines = [row[:3] for row in rows_of(text_of(rebuilt(), "dataset"))]
    assert all([rating, mc.CLASS_NAMES[k], f"{counts.get(rating, 0):,}"] in lines for rating, k in mc.TARGET_MAP.items())
    assert ["no rating", "none, predicted only", "1,203"] in lines and ["freeride", "none, predicted only", "1,663"] in lines
    assert ["other spellings", "put right by R01", "10"] in lines


def test_a_share_among_the_counts_is_a_percentage():
    record = {"model/difficulty_dataset.json": {"groups": {"n_groups": 909, "largest_share": 0.0400273}}}
    values = {row["label"]: row["value"] for row in pp.fact_rows(STEP["dataset"], record)}
    assert values["Largest group, as a share of all runs"] == "4.0%" and values["Groups of runs"] == "909"
    assert values["Runs"] == pt.WORDS["not_recorded"]
    empty = {row["label"]: row["value"] for row in pp.fact_rows(STEP["dataset"], {})}
    assert set(empty.values()) == {pt.WORDS["not_recorded"]}


@pytest.mark.parametrize("place", ["bytes", "groups.largest_share", "need_area_km2", "input_snapshot", "summary.gap.p50"])
def test_a_count_that_is_null_is_not_recorded(monkeypatch, place):
    *parents, last = place.split(".")
    record = {last: None}
    for name in reversed(parents):
        record = {name: record}
    step = dataclasses.replace(STEP["dem"], facts=(("A count", place),))
    records = {"dem/manifest.json": record}
    assert pp.fact_rows(step, records) == [{"label": "A count", "value": "not recorded"}]
    monkeypatch.setattr(pt, "STEPS", (step,))
    assert ("dem", place) in pp.missing_facts(records) and f"dem: the record has no {place}" in pp.attention(records)


def test_ratings_nobody_knows_are_not_put_right():
    def lines(counts):
        records = {"model/difficulty_dataset.json": {"rows_by_raw_label": counts}} if counts else {}
        return {row[0]: row[1:3] for row in rows_of(pp.TABLES["dataset"](STEP["dataset"], records)) if row}

    found = lines({"easy": 2, "easy;expert": 3, "purple": 4})
    assert found["other spellings"][1] == "3" and found["unknown ratings"] == ["none, dropped by R04", "4"]
    assert "unknown ratings" not in lines({"easy": 2})
    assert lines({})["easy"] == ["easy", "not recorded"] and lines({})["no rating"][1] == "not recorded"


def test_dataset_page_defines_every_predictor(quick_model_dir):
    folder = quick_model_dir / "model" / "quick"
    spec, html = json.loads((folder / "feature_spec.json").read_text()), text_of(process(quick_model_dir), "dataset")
    analysed = pd.read_csv(folder / "variable_analysis.csv").set_index("variable")["missing_pct"]
    lines = {row[0]: row[1:] for row in rows_of(html) if len(row) == 4 and row[0] in pt.PREDICTORS}
    assert list(lines) == [name for block in mc.BLOCKS.values() for name in block]
    assert all(f"<h4>{md.block_text(block)}</h4>" in html for block in mc.BLOCKS)
    for name, (text, missing, used) in lines.items():
        assert text
        if name in mc.BLOCKS["X1"] + mc.BLOCKS["X2"]:
            assert (missing, used) == ("not analysed", "never a predictor")
            continue
        users = [family for family, which in mc.FAMILY_LISTS.items() if name in spec[which]["columns"]]
        assert missing == f"{analysed[name]:.1f}%" and [one for one in used.split(", ") if one in mc.FAMILY_LISTS] == users
    assert "B1" in lines["slope_p90_deg"][2] and "B2" in lines["slope_p90_grp_rank"][2]
    assert "difficulty_raw" in words_of(html) and "merge_conflicts" in words_of(html)           # what may never be a predictor
    bare = {row[0]: row[2:] for row in rows_of(pp.TABLES["dataset"](STEP["dataset"], {})) if len(row) == 4}
    assert bare["length_m"] == ["not recorded", "not recorded"] and bare["lat"] == ["not analysed", "never a predictor"]


def test_dataset_page_says_what_the_predictors_of_a_run_area_are_about():
    records = {"model/difficulty_dataset.json": {"rows": 5, "rows_by_mapped_as": {"line": 3, "area": 2}}}
    words = words_of(pp.step_html(STEP["dataset"], records))
    assert words.index("For a run area, the columns") < words.index("Slope of the ground at the steepest point.")
    [missing] = re.findall(r"These are missing then: (.*?)\. Latitude", words)
    assert missing.split(", ") == list(mc.PATH_PREDICTORS)
    facts = {row["label"]: row["value"] for row in pp.fact_rows(STEP["dataset"], records)}
    assert (facts["Of these mapped as a line"], facts["Of these mapped as an area"]) == ("3", "2")
    assert "mapped as an area" in pt.PREDICTORS["is_area"]


def test_splits_page_shows_sizes_seeds_and_classes(quick_model_dir):
    splits = json.loads((quick_model_dir / "model" / "difficulty_cleaning.json").read_text())["splits"]
    rows = rows_of(text_of(process(quick_model_dir), "splits"))
    total = sum(splits["rows_by_split"].values())
    assert list(pp.words_for("split")) == list(cd.SPLITS)
    for name, n in splits["rows_by_split"].items():
        [row] = [row for row in rows if row and row[0] == name]
        shares = splits["class_shares"][name]
        assert row[2:] == [f"{n:,}", f"{100 * n / total:.1f}%", *(f"{100 * shares[c]:.1f}%" for c in mc.CLASS_NAMES)]
    for repeat in (1, 2, 3):
        for fold, n in enumerate(splits["fold_sizes"][f"r{repeat}"]):
            shares = splits["class_shares"][f"r{repeat}"][fold]
            assert [str(repeat), str(fold), f"{n:,}", *(f"{100 * shares[c]:.1f}%" for c in mc.CLASS_NAMES)] in rows
    seeds = [row[1:] for row in rows if len(row) == 3 and row[2].isdigit()]
    first_seeds = {"test": mc.SEED} | {f"r{i}": seed for i, seed in enumerate(mc.CV_SEEDS, start=1)}
    assert seeds == [[str(first), str(splits["seeds"][name])] for name, first in first_seeds.items()]
    largest = splits["largest_groups"]["test"][0]
    assert [md.SPLIT_NAMES["test"], largest["group_id"], f"{largest['rows']:,}", f"{100 * largest['share']:.1f}%"] in rows


def test_selection_page_counts_the_log(quick_model_dir):
    log = pd.read_csv(quick_model_dir / "model" / "quick" / "selection_log.csv")
    counted = pd.crosstab([log["stage"], log["list"]], log["decision"]).reindex(columns=["kept", "dropped"], fill_value=0)
    lines = {tuple(row[:2]): row for row in rows_of(text_of(process(quick_model_dir), "selection")) if len(row) >= 4}
    for (stage, name), numbers in counted.iterrows():
        assert lines[stage, name][2:4] == [f"{numbers['kept']:,}", f"{numbers['dropped']:,}"], (stage, name)


def test_selection_page_has_every_stage_in_order_and_says_what_was_skipped(quick_model_dir):
    log = pd.read_csv(quick_model_dir / "model" / "quick" / "selection_log.csv")
    stages = [tuple(name.split("/")) for name in pp.words_for("stage")]
    in_log = list(log[["stage", "list"]].drop_duplicates().itertuples(index=False, name=None))
    assert [stage for stage in stages if stage in in_log] == in_log and (tm.AGAIN, "linear") in stages

    def lines(log, quick):
        records = {"model/selection_log.csv": log, "quick": quick} if log is not None else {"quick": quick}
        return {tuple(row[:2]): row[2:4] for row in rows_of(pp.TABLES["selection"](STEP["selection"], records)) if len(row) == 5}

    assert list(lines(log, True)) == stages and lines(log, True)[tm.SPLINE, "linear"] == ["skipped in quick mode"] * 2
    assert tm.SPLINE not in set(log["stage"]) and lines(log, False)[tm.SPLINE, "linear"] == [md.DASH] * 2
    assert lines(log[log["stage"] != tm.AGAIN], True)[tm.AGAIN, "linear"] == [md.DASH] * 2       # no block joined: nothing to do
    assert set(map(tuple, lines(None, False).values())) == {("not recorded", "not recorded")}
    more = pd.concat([log, log.tail(1).assign(stage="a new stage")])
    assert lines(more, True)["a new stage", log["list"].iloc[-1]] in (["1", "0"], ["0", "1"])


def test_selection_page_shows_the_blocks_and_the_lists(quick_model_dir):
    folder = quick_model_dir / "model" / "quick"
    ablation = json.loads((folder / "development.json").read_text())["block_ablation"]
    spec, html = json.loads((folder / "feature_spec.json").read_text()), text_of(process(quick_model_dir), "selection")
    rows = {row[0]: row for row in rows_of(html) if len(row) == 8}
    assert set(rows) == {md.block_text(row["block"]) for row in ablation}
    for row in ablation:
        own = rows[md.block_text(row["block"])]
        assert own[1] == {"removed": "taken out", "added": "added"}[row["change"]]
        assert own[3:7] == [f"{row['rps_before']:.4f}", f"{row['rps']:.4f}", f"{row['diff']:+.4f}", f"{row['se']:.4f}"]
        assert (own[7] == "joins the lists") == row["joins"]
    assert "mean of 4 folds, repeat 1" in words_of(html)
    lists = {row[0]: row[1:] for row in rows_of(html) if len(row) == 4 and row[0] in md.LIST_NAMES.values()}
    for name, title in md.LIST_NAMES.items():
        users = ", ".join(family for family, own in mc.FAMILY_LISTS.items() if own == name)
        assert lists[title] == [users, str(len(spec[name]["columns"])), ", ".join(spec[name]["columns"])]


def test_transforms_page_says_what_is_done_and_why(quick_model_dir):
    folder = quick_model_dir / "model" / "quick"
    transforms = json.loads((folder / "development.json").read_text())["transforms"]
    html = text_of(process(quick_model_dir), "transforms")
    rows = [row for row in rows_of(html) if len(row) == 5]
    assert [row[:2] for row in rows] == [[entry["variable"], entry["steps"]] for name in ("linear", "linear_full", "tree")
                                         for entry in transforms if entry["list"] == name]
    assert all(row[4] for row in rows) and {row[2] for row in rows if "above 0 or not" in row[1]} <= {md.DASH}
    capped = next(entry for entry in transforms if entry["upper_cap"] is not None)
    assert any(row[0] == capped["variable"] and row[3] == pp.format_value(capped["upper_cap"]) for row in rows)
    assert "raw values" in words_of(html)
    assert (f"A number that is no percentage, is never negative and has a skewness over {mc.LOG_SKEW} is replaced by log(1 + x)"
            in words_of(html))


def test_model_pages_show_what_the_code_and_the_run_say(quick_model_dir):
    html, folder = process(quick_model_dir), quick_model_dir / "model" / "quick"
    frozen, tried = json.loads((folder / "candidates.json").read_text()), pd.read_csv(folder / "cv_results.csv")
    assert all(family in text_of(html, "models") for family in ("B0", "B1", "B2", *mc.FAMILY_LISTS))
    assert all(c["reason"] in unescape(text_of(html, "candidates")) for c in frozen["candidates"])
    assert all(str(name) in text_of(html, "models") for space in mc.SEARCH_SPACES.values() for name in space)
    lines = {row[0]: row for row in rows_of(text_of(html, "models")) if row}
    assert all(str(n) in lines[family] for family, n in tried.groupby("family")["setting_id"].nunique().items()
               if family in mc.SEARCH_SPACES)
    assert "smoke test, not results" in html and not re.search(r"\bNaN\b", html)
    assert "Settings changed since the candidates were frozen" not in html


class Threshold:
    """Stands in for the fitted model of one threshold of F5: gives a run the probability that its predictors hold for it."""

    def __init__(self, k):
        self.k = k

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, self.k], X[:, self.k]])


def test_models_page_promises_no_more_about_steeper_runs_than_f5_keeps(quick_model_dir):
    model = om.CumulativeOrdinalClassifier(None)
    model.estimators_ = [Threshold(k) for k in range(3)]
    gentle, steep = model.predict_proba(np.array([[0.7, 0.36, 0], [0.9, 0.36, 0]]))      # only "harder than easy" has risen
    assert (mm.exceedance(steep[None]) >= mm.exceedance(gentle[None]) - 1e-12).all()
    assert steep @ np.arange(4) > gentle @ np.arange(4)
    assert (gentle.argmax(), steep.argmax()) == (2, 1)                                   # advanced becomes intermediate
    html = text_of(process(quick_model_dir), "models")
    text = words_of(html)
    assert "What F5 guarantees on steeper runs" in text
    assert "When one of the steepness predictors that the rule covers grows" in text
    assert "the probability that the run is harder than a class never falls" in text
    assert "the expected difficulty never falls either" in text and "before a temperature" in text
    assert "The most probable class can still change to an easier one" in text
    assert "never rated easier" not in text and "Steeper is never easier" not in text
    assert f"The rule covers these predictors, as far as the list for tree models has them: {', '.join(mc.MONOTONE_UP)}." in text
    assert "The other steepness figures in the list for tree models have no such rule." in text
    [f5] = [row for row in rows_of(html) if row and row[0] == "F5" and row[2].startswith("The same kind of trees")]
    assert "When one of the steepness predictors named below grows, the answer may not fall." in f5[2]


def test_the_steepness_predictors_that_f5_is_held_to_are_not_typed(monkeypatch):
    monkeypatch.setattr(mc, "MONOTONE_UP", ["one_deg", "other_deg"])
    assert "as far as the list for tree models has them: one_deg, other_deg." in words_of(pp.step_html(STEP["models"], {}))


def test_every_family_and_stage_and_gate_has_its_words(quick_model_dir):
    assert list(pp.words_for("family")) == [*tm.BASELINES, *mc.FAMILY_LISTS]
    assert list(pp.words_for("block")) == list(mc.BLOCKS)
    development = json.loads((quick_model_dir / "model" / "quick" / "development.json").read_text())
    assert set(pp.words_for("gate")) == {row["gate"] for row in development["gates"]["checks"]}
    stages = re.findall(r"^    (\d+)\. ", tm.__doc__, re.M)
    assert stages == list(pp.words_for("train")) == list(pp.words_for("folds"))


def test_tuning_page_shows_the_stages_the_fits_and_what_is_simpler(quick_model_dir):
    fits = pd.read_csv(quick_model_dir / "model" / "quick" / "cv_results.csv")
    html = text_of(process(quick_model_dir), "tuning")
    rows = rows_of(html)
    stages = [row for row in rows if len(row) == 3 and row[0].isdigit()]
    assert [row[0] for row in stages] == [str(i + 1) for i in range(len(pp.words_for("train")))]
    assert "4 folds, repeat 1" in stages[5][2] and "{" not in html
    assert "out-of-fold predictions, all held-out runs of repeat 1 together" in stages[8][2]
    assert "folds" not in stages[8][2]                                                       # calibrate takes no mean over them
    lines = {row[0]: row[2:] for row in rows if len(row) == 5}
    for family, own in fits.groupby("family"):
        numbers = [(own["stage"] == "tune").sum(), (own["stage"] == "final").sum(), int(own["not_converged"].sum())]
        assert lines[family] == [f"{n:,}" for n in numbers], family
    text = words_of(html)
    assert "When not a single fit of a kind succeeds, the training stops" in text
    assert "Fits of F1 that only did not settle never stop it: F1 is then left out, and F2 takes its place" in text
    assert "The training also stops when a baseline (B0, B1 or B2) has no score for a fold of the comparison" in text
    order = {row[0]: row[2] for row in rows if len(row) == 3 and row[0] in mc.COMPLEXITY}
    assert order["F2"] == "C: smaller is simpler; l1_ratio: larger is simpler" and order["F1"] == "nothing to tune"


def test_candidates_page_shows_settings_gates_and_the_recommended_one(copy_of_quick):
    folder, rebuilt = copy_of_quick
    frozen, development = (json.loads((folder / name).read_text()) for name in ("candidates.json", "development.json"))
    before = text_of(process(folder.parents[1]), "candidates")
    rows = rows_of(before)
    assert ("The candidates The RPS in a reason is that of held-out development runs, mean of 4 folds, repeat 1."
            in words_of(before))
    name = {c["slot"]: f"{c['slot']}: {c['family']} {md.FAMILIES[c['family']]}" for c in frozen["candidates"]}
    chosen = [row for row in rows if len(row) == 6 and row[0] in name.values() and row[1] not in pp.words_for("gate")]
    assert [row[0] for row in chosen] == list(name.values())
    for row, c in zip(chosen, frozen["candidates"]):
        assert row[1:3] == [md.params_text(c["params"]), pp.format_value(c["n_trees"])]
        assert row[3] == (md.DASH if c["temperature"] is None else f"{c['temperature']:.3f}")
        assert row[4] == c["reason"]
        assert row[5] == ("yes" if c["slot"] == frozen["recommended"] else "no")
    [close] = [row for row in rows if len(row) == 5 and row[0] == name[frozen["recommended"]]]
    assert close[4] == "yes"                                                                 # within one SE of the best
    scores = {row["family"]: row["rps"] for row in development["leaderboard"]}
    assert close[1] == f"{scores[close[0].split()[1]]:.4f}"
    checks = [row for row in rows if len(row) == 6 and row[1] in pp.words_for("gate")]
    assert [row[5].partition(":")[0] == "passed" for row in checks] == [row["passed"] for row in development["gates"]["checks"]]
    failed = development["gates"]["checks"][0] | {"passed": False, "message": "no better than <the> slope rule"}
    html = text_of(rebuilt("development.json", gates={"checks": [failed], "info": []}), "candidates")
    assert "failed: no better than <the> slope rule" in words_of(html) and "<the>" not in html


def test_a_result_that_lacks_something_never_stops_a_page(quick_model_dir):
    records = pp.load_records(quick_model_dir, True)
    results = [name for name, record in records.items() if name.startswith("model/")]
    assert {pp.CANDIDATES, pp.TRAINING, pp.LISTS, *pp.TABLE_FILES} <= set(results)
    for name in results:
        record, lesser = records[name], [{key: value for key, value in records.items() if key != name}]
        for key, value in record.items() if isinstance(record, dict) else ():
            lesser.append(records | {name: {other: own for other, own in record.items() if other != key}})
            lesser += [records | {name: record | {key: {other: own for other, own in value.items() if other != inner}}}
                       for inner in (value if name == pp.LISTS and isinstance(value, dict) else ())]
        for found in lesser:
            for key in (step.key for step in pt.STEPS if step.manifest is None or step.manifest.startswith("model/")):
                assert "<section" in pp.step_html(STEP[key], found)


def test_calibration_page_shows_the_errors_before_and_after(quick_model_dir):
    folder = quick_model_dir / "model" / "quick"
    calibration = json.loads((folder / "development.json").read_text())["calibration"]
    frozen, html = json.loads((folder / "candidates.json").read_text()), text_of(process(quick_model_dir), "calibration")
    rows = rows_of(html)
    assert "Out-of-fold predictions of the development runs: all held-out runs of repeat 1 together" in words_of(html)
    assert "differ slightly from that on the page about the candidates, which is a mean of 4 folds, repeat 1" in words_of(html)
    assert words_of(html).count("4 folds") == 1                                              # only the figure of the other page
    for c in frozen["candidates"]:
        name, found = f"{c['slot']}: {c['family']} {md.FAMILIES[c['family']]}", calibration[f"candidate_{c['slot']}"]
        assert [name, f"{found['temperature']:.3f}", "yes" if found["used"] else "no"] in rows
        for measure, before in found["before"].items():
            assert [name, md.METRICS[measure][0], f"{before:.4f}", f"{found['after'][measure]:.4f}"] in rows


def test_a_temperature_is_written_alike_on_both_pages(quick_model_dir):
    records = pp.load_records(quick_model_dir, quick=True)
    slot = 2                                    # whichever candidates of the quick run have a temperature, this one gets one
    frozen = [c | ({"temperature": 1.0834567} if c["slot"] == slot else {}) for c in records[pp.CANDIDATES]["candidates"]]
    errors = records[pp.TRAINING]["calibration"]
    errors = errors | {f"candidate_{slot}": errors[f"candidate_{slot}"] | {"temperature": 1.0834567, "used": True}}
    records |= {pp.CANDIDATES: records[pp.CANDIDATES] | {"candidates": frozen},
                pp.TRAINING: records[pp.TRAINING] | {"calibration": errors}}
    title = pp.candidates_of(records)[slot]["title"]
    shown = {key: next(row for row in rows_of(pp.TABLES[key](STEP[key], records)) if row and row[0] == title)
             for key in ("candidates", "calibration")}
    assert (shown["candidates"][3], shown["calibration"][1]) == ("1.083", "1.083")


def test_calibration_figures_of_a_full_run_name_the_first_final_repeat(quick_model_dir):
    records = pp.load_records(quick_model_dir, quick=True) | {"quick": False}
    label = f"all held-out runs of repeat {mc.FINAL_REPEATS[0]} together"
    assert label in words_of(pp.step_html(STEP["calibration"], records))
    assert label in words_of(pp.step_html(STEP["tuning"], records))


def test_times_of_files_without_their_own_come_from_the_training(copy_of_quick):
    _, rebuilt = copy_of_quick
    html = rebuilt("development.json", started="2026-12-23T10:00:00+00:00", finished="2026-12-23T10:37:00+00:00")
    assert all("37 min" in text_of(html, key) for key in ("selection", "tuning", "candidates"))  # feature_spec.json has no time


def test_figures_of_the_runs_a_model_was_fitted_on_are_never_shown(copy_of_quick, quick_model_dir):
    _, rebuilt = copy_of_quick
    before = process(quick_model_dir)
    planted = -987.6543             # nothing on the pages is that far below zero
    html = rebuilt("development.json", train_metrics={m: dict.fromkeys(mm.METRIC_KEYS, planted) for m in tm.MODEL_NAMES})
    assert all(text_of(html, step.key) == text_of(before, step.key) for step in pt.STEPS if step.key != "provenance")
    assert not re.search(r"987\.6|98,?76[56]", html)         # as a number or in percent


def test_settings_changed_since_the_freeze_are_announced(copy_of_quick):
    _, rebuilt = copy_of_quick
    html = rebuilt("candidates.json", config_hash="other")
    told = [key for key in STEP if "Settings changed since the candidates were frozen" in text_of(html, key)]
    assert told == [key for key in MODEL_STEPS if key not in ("test", "analyses")]       # metrics.json has a hash of its own


@pytest.mark.parametrize("key, name", [
    ("cleaning", "difficulty_cleaning.json"), ("splits", "difficulty_cleaning.json"), ("selection", "development.json"),
    ("transforms", "development.json"), ("tuning", "development.json"), ("candidates", "development.json"),
    ("calibration", "development.json"), ("test", "metrics.json"), ("analyses", "metrics.json"), ("match", "metrics.json")])
def test_a_changed_model_script_is_named(quick_model_dir, key, name):
    records = pp.load_records(quick_model_dir, quick=True)
    assert pp.script_state(STEP[key], records) == pt.WORDS["script_same"]
    records[f"model/{name}"] = records[f"model/{name}"] | {"rules_hash": "older"}
    changed = "this script" if STEP[key].scripts else "the scripts behind this page"
    assert f"{changed} changed after the data was made" in pp.script_state(STEP[key], records)
    assert words_of(pp.step_html(STEP[key], records)).count("changed after the data was made") == 1


def test_a_quick_page_never_shows_numbers_of_the_full_training(copy_of_quick, tmp_path):
    folder, _ = copy_of_quick
    names = ["development.json", "metrics.json", "candidates.json", "feature_spec.json", "selection_log.csv", "cv_results.csv"]
    for name in names:
        shutil.move(folder / name, folder.parent / name)
    records = pp.load_records(tmp_path / "copy", quick=True)
    assert not {f"model/{name}" for name in names} & set(records) and "model/difficulty_cleaning.json" in records


def test_nested_settings_can_be_told_apart():
    assert pp.format_value({"F2": {"C": 1, "l1": 2}, "F3": {"depth": 3}}) == "F2: C: 1, l1: 2; F3: depth: 3"
    assert pp.format_value({"alpha": ["log", 1], "size": [2]}) == "alpha: log, 1; size: 2"


# ---------------------------------------------------------------- the test, the 3D map, the limits and the glossary

def test_every_script_belongs_to_one_page():
    folders = (Path(pp.__file__).parent, Path(merge_features.__file__).parent)
    named = [script for step in pt.STEPS for script in step.scripts]
    assert sorted(named) == sorted(p.name for folder in folders for p in folder.glob("*.py"))


def test_every_metric_is_explained():
    assert set(pt.METRICS) >= {*mm.METRIC_KEYS, "psi", "se", "match"}
    assert all(words and formula for words, formula in pt.METRICS.values())
    assert not any(typed_numbers(words, allowed=("0", "1", "2", "95")) for words, _ in pt.METRICS.values())  # only a formula may


def test_every_result_of_the_test_is_mentioned(quick_model_dir):
    html, folder = process(quick_model_dir), quick_model_dir / "model" / "quick"
    pages = text_of(html, "test") + text_of(html, "analyses") + text_of(html, "match") + text_of(html, "provenance")
    for name in (*json.loads((folder / "metrics.json").read_text()), *ev.RESULT_NAMES):
        assert re.search(rf"\b{re.escape(name)}\b", pages), name


def test_test_page_says_what_every_result_holds(quick_model_dir):
    keys = list(json.loads((quick_model_dir / "model" / "quick" / "metrics.json").read_text()))
    assert set(pp.words_for("result")) == set(keys)
    rows = {row[0]: row[1] for row in rows_of(text_of(process(quick_model_dir), "test")) if len(row) == 2}
    assert all(rows[key] for key in keys) and all(rows[f"model/quick/{name}"] for name in ev.RESULT_NAMES)
    newer = pp.TABLES["test"](STEP["test"], {pp.RESULTS: {"brand_new": 1}})
    more = {row[0]: row[1] for row in rows_of(newer) if len(row) == 2}
    assert more["brand_new"] == "" and more["overall"] == rows["overall"]       # a result without words is listed all the same


def test_test_page_promises_a_reason_and_not_a_remedy_when_a_check_fails(quick_model_dir):
    text = words_of(text_of(process(quick_model_dir), "test"))
    assert "If one of these fails, the script stops and says why." in text and "says what to do" not in text


def test_test_page_lists_every_look_at_the_test_runs():
    def lines(**frozen):
        rows = rows_of(pp.TABLES["test"](STEP["test"], {pp.CANDIDATES: frozen} if frozen else {}))
        return [row for row in rows if len(row) == 3 and "UTC" in row[0]]

    looks = [OPENED | {"candidates_md5": "old"}, OPENED | {"candidates_md5": "new", "completed_at": None}]
    assert lines(candidates_md5="new", openings=looks) == [["2026-12-24 10:00 UTC", "2026-12-24 10:05 UTC", "no"],
                                                           ["2026-12-24 10:00 UTC", md.DASH, "yes"]]
    assert lines(candidates_md5="new", openings=[]) == lines() == lines(candidates_md5="new") == []


def test_the_notes_of_the_evaluation_are_quoted():
    def notes(key, records):
        html = pp.TABLES[key](STEP[key], records)
        return {row[0]: row[1] for row in rows_of(html[html.rindex(pt.WORDS["notes_title"]):]) if row}

    both = notes("test", {}), notes("analyses", {})
    assert both[0] | both[1] == ev.NOTES and not set(both[0]) & set(both[1]) and {"paired", "mcnemar"} <= set(both[0])
    records = {pp.RESULTS: {"notes": ev.NOTES | {"sensitivity": ev.NO_REFITS, "brand_new": "read this"}}}
    shown = notes("analyses", records)
    assert shown["sensitivity"] == ev.NO_REFITS and shown["brand_new"] == "read this"            # those of the record come first
    assert pt.WORDS["notes_from_code"] in words_of(pp.TABLES["analyses"](STEP["analyses"], {}))
    assert pt.WORDS["notes_from_code"] not in words_of(pp.TABLES["analyses"](STEP["analyses"], records))


def test_analyses_page_names_every_kind_of_run_and_every_refit(quick_model_dir):
    folder, html = quick_model_dir / "model" / "quick", text_of(process(quick_model_dir), "analyses")
    names = {row[0] for row in rows_of(html) if len(row) == 2 and all(row)}
    assert set(pd.read_csv(folder / "segments.csv")["segment"]) <= names
    assert {*md.CHECKS, *pd.read_csv(folder / "sensitivity.csv")["check"], "leave_band_out"} <= names


def test_the_pages_say_that_run_areas_are_rated_too():
    words = {key: words_of(pp.step_html(STEP[key], {})) for key in ("analyses", "viewer", "match", "limits")}
    assert "mapped as a line or as an area" in words["analyses"] and "mapped_as" in words["analyses"]
    assert "fitted again on the run lines only" in words["analyses"]
    assert not re.search("models rate lines|only rate lines|rate lines only", " ".join(words.values()))
    assert "Run areas are rated too" in words["limits"]
    assert "as an outline, with its rating and the predictions like a line" in words["viewer"]
    assert "Lines and areas are never counted together" in words["viewer"]
    assert "3D map counts lines and areas apart" in words["match"]


def test_the_viewer_page_says_what_is_counted_and_what_the_shares_are_compared_with():
    words = words_of(pp.step_html(STEP["viewer"], {"model/resorts/manifest.json": SHOWN}))
    assert "model/test_predictions.csv" in dict(STEP["viewer"].reads)
    assert "Run lines shown" in words and "of the same runs in the results of the training and of the test" in words
    assert "also when these are all run areas" in words
    assert "still say of a dropped run that it is freeride" in words           # and the page of the cleaning agrees
    assert "Only that a dropped run is freeride is still said" in words_of(pp.step_html(STEP["cleaning"], {}))


def test_worked_example_is_this_runs(quick_model_dir):
    stored = json.loads((quick_model_dir / "model" / "quick" / "metrics.json").read_text())["overall"]["out"]
    text = text_of(process(quick_model_dir), "match")
    keys = ("accuracy", "over_rate", "under_rate", "within_one", "within_two")
    assert any(all(f"{100 * by_model[key]:.1f}%" in text for key in keys) for by_model in stored.values())


def test_the_example_is_counted_from_the_table_of_the_recommended_candidate():
    counts = [[50, 5, 2, 1], [6, 40, 4, 0], [0, 3, 30, 7], [1, 0, 2, 49]]
    other = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    frozen = {"recommended": 2, "candidates": [{"slot": slot, "family": family} for slot, family in ((1, "F1"), (2, "F5"))]}
    found = {"confusion": {"out": {"candidate_1": other, "candidate_2": counts}, "in": {"candidate_1": other}}}
    html = pp.TABLES["match"](STEP["match"], {pp.CANDIDATES: frozen, pp.RESULTS: found})
    rows = rows_of(html)
    assert [row for row in rows if len(row) == 5 and row[0] in ("easy", "expert")] == [["easy", "50", "5", "2", "1"],
                                                                                       ["expert", "1", "0", "2", "49"]]
    assert {row[0]: row[2:] for row in rows if len(row) == 4} == {
        "Same rating": ["169", "84.5%"], "Rated harder": ["19", "9.5%"], "Rated easier": ["12", "6.0%"],
        "Within 1": ["196", "98.0%"], "Within 2": ["198", "99.0%"]}
    assert "2: F5" in words_of(html) and "200 runs" in words_of(html)
    every = [row for row in rows if len(row) == 8]
    assert [row[:2] + row[-1:] for row in every] == [["Out-of-resort", "1: F1 ordered logit", "4"],
                                                     ["Out-of-resort", every[1][1], "200"],
                                                     ["In-resort", "1: F1 ordered logit", "4"]]
    assert every[1][2:7] == ["84.5%", "9.5%", "6.0%", "98.0%", "99.0%"]


def test_match_page_without_results_still_defines_the_shares():
    html = pp.step_html(STEP["match"], {})
    assert all(name in words_of(html) for name, key, _ in md.MATCH_COLUMNS if key != "n")
    assert "%" not in words_of(without_docstrings(html)) and unescape(md.FORMULAS["over_rate"]) in unescape(html)


SHOWN = {"quick": False, "data_rules_hash": "older", "entries": 812, "runs": 30_716, "runs_nearby": 1234, "areas_shown": 321,
         "areas_far": 17, "lines_without_heights": 3, "bytes": 96_000_000, "coarse_ground": {"Big Resort, UT": 37.5},
         "runs_by_kind": {"dev_unseen": 18_745, "test_out": 5502, "dropped": 300, "brand_new": 2},
         "areas_by_kind": {"dev_unseen": 199, "newer": 1}}


def test_viewer_page_shows_the_kinds_of_run_and_what_was_left_out():
    html = pp.step_html(STEP["viewer"], {"model/resorts/manifest.json": SHOWN})
    rows = [row for row in rows_of(html) if row]
    facts = {row[0]: row[1] for row in rows if len(row) == 2}
    assert {"812", "30,716", "1,234", "321", "17", "3"} <= set(facts.values())
    kinds = {row[0]: row[1:] for row in rows if row[0] in (*rs.KINDS, "brand_new", "newer")}
    assert [*kinds] == [*rs.KINDS, "brand_new", "newer"]
    assert all(kinds[kind][0] == badge and (kind == "dropped" or kinds[kind][1] == words)
               for kind, (_, badge, words) in rs.KINDS.items())
    assert kinds["dropped"][1].endswith(".") and kinds["test_in"][-2:] == ["not recorded"] * 2
    assert kinds["dev_unseen"][-2:] == ["18,745", "199"] and kinds["test_out"][-2:] == ["5,502", "not recorded"]    # lines, areas
    assert kinds["brand_new"][-2:] == ["2", "0"] and kinds["newer"][-2:] == ["0", "1"]
    assert all(words in words_of(html) for words in rs.WARNINGS.values())
    assert ["Big Resort, UT", "37.5"] in rows


def test_viewer_page_says_what_its_command_needs():
    html = pp.step_html(STEP["viewer"], {})
    [command] = pp.commands_of(STEP["viewer"])
    assert command.startswith("PROJ_NETWORK=ON python difficulty_model/resort_viewer.py ") and command in unescape(html)
    assert "conda activate coding-projects" in words_of(without_docstrings(html))
    assert "cdn.proj.org" in words_of(without_docstrings(html))


def test_viewer_page_says_when_a_count_was_not_made():
    record = SHOWN | {"areas_far": None, "lines_without_heights": None, "coarse_ground": {}, "runs_by_kind": {}}
    html = pp.step_html(STEP["viewer"], {"model/resorts/manifest.json": record})
    facts = {row[0]: row[1] for row in rows_of(html) if len(row) == 2}
    labels = {path: label for label, path in STEP["viewer"].facts}
    assert facts[labels["areas_far"]] == facts[labels["lines_without_heights"]] == "not recorded"
    assert pt.WORDS["coarse_ground_title"] not in html
    assert "<section" in pp.step_html(STEP["viewer"], {"model/resorts/manifest.json": {}})


@pytest.mark.parametrize("words", [
    "a band that is strong on its own need not make a model better", "never lowers the expected difficulty",
    "most probable class can still change to an easier one",
    "the whole resort must be mapped first", "cannot be read one by one", "before the tree list is pruned",
    "predictions for runs without a rating are extrapolation", "measure the same thing in two ways",
    "hold the ratings of the development runs", "and of F1, when it is a candidate", "can differ from the rated ones",
    "can recognise a resort it has seen", "without heights for all or part of their length"])
def test_every_known_limit_is_named(quick_model_dir, words):
    assert words in unescape(re.sub(r"<[^>]+>|\s+", " ", text_of(process(quick_model_dir), "limits"))).replace("  ", " ")


def test_no_text_tells_the_result_of_one_training():
    """Such a sentence stays when the next training finds something else."""
    texts = " ".join((repr(pt.STEPS), repr(pt.WORDS)))
    for told in ("no measurable accuracy", "coin toss", "resorts are better", "how much easier"):
        assert told not in texts


def test_provenance_holds_every_setting(quick_model_dir):
    names = {row[0] for row in rows_of(text_of(process(quick_model_dir), "provenance")) if row}
    assert {name for name in vars(mc) if name.isupper()} <= names


def test_no_page_promises_more_of_steeper_runs_than_f5_keeps(quick_model_dir):
    html = process(quick_model_dir)
    note = pp.constant_notes(mc.__file__)["MONOTONE_UP"]
    assert "never lowers the expected difficulty" in note and "can still become easier" in note
    assert "predicted difficulty" not in note and "never lower the predicted difficulty" not in words_of(html)
    [meaning] = [row[2] for row in rows_of(text_of(html, "provenance")) if row and row[0] == "MONOTONE_UP"]
    assert "expected difficulty" in meaning and "most probable class" in meaning


def all_commands(html):
    """The list of all commands on the page about the data, settings and commands."""
    blocks = map(unescape, re.findall(r"<pre>(.*?)</pre>", text_of(html, "provenance"), re.S))
    return next(block for block in blocks if "download_osm.py" in block)


@pytest.mark.parametrize("quick", [False, True])
def test_the_commands_are_those_of_the_run_that_the_pages_are_about(tmp_path, quick):
    (tmp_path / "model").mkdir()
    pp.main(["--data-dir", str(tmp_path), *(["--quick"] if quick else [])])
    whole, quoted = whole_page_of(tmp_path, quick), 0
    warning = str(pp.fill(pt.WORDS["docstrings_quick"], STEP["test"], {}))
    for step in pt.STEPS:                                       # a docstring is quoted as it is, --final-test included
        above, *docstrings = text_of(whole, step.key).split('<details class="docstring">')
        assert (warning in above) == (quick and bool(docstrings))
        quoted += any("--final-test" in text for text in docstrings)
    assert quoted > 1 and "--final-test" in warning and "never" in warning
    html = without_docstrings(whole).replace(warning, "")
    listed = all_commands(html)
    lines = {re.search(r"/(\w+\.py)", line)[1]: line for line in listed.splitlines()}
    with_quick = {name for name, line in lines.items() if line.endswith(" --quick")}
    knows = {name for name in lines if '"--quick"' in pp.script_path(name).read_text(encoding="utf-8")}
    assert "train_models.py" in knows and with_quick == (knows if quick else set())
    assert ("--final-test" in html) == (not quick) and ("--quick" in listed) == quick
    for step in pt.STEPS:                                       # the page of each step has the same commands as the list
        assert all(line in unescape(text_of(html, step.key)) for name, line in lines.items() if name in step.scripts)
    words = words_of(text_of(html, "provenance"))
    assert ("the real test sets stay closed" in words) == quick and ("meant to be run once" in words) == (not quick)
    assert "make sure that cdn.proj.org can be reached" in words and "The exception is the download" in words


def test_provenance_lists_every_command_in_order_and_warns_of_the_test(quick_model_dir):
    html = pp.step_html(STEP["provenance"], pp.load_records(quick_model_dir, quick=True) | {"quick": False})
    listed = all_commands(html)
    scripts = re.findall(r"python \S+/(\w+\.py)", listed)
    assert scripts == [re.search(r"\w+\.py", command)[0] for step in pt.STEPS for command in pp.commands_of(step)]
    order = ["download_osm.py", "merge_features.py", "elevation.py", "build_dataset.py", "clean_dataset.py", "train_models.py",
             "evaluate_models.py", "resort_viewer.py", "model_dashboard.py", "group_page.py", "process_pages.py"]
    assert [script for script in scripts if script in order] == order       # the dashboard looks at the record of the 3D page
    assert "evaluate_models.py --data-dir \"<data folder>\" --final-test" in listed and listed.count("--final-test") == 1
    online = re.findall(r"PROJ_NETWORK=ON python \S+/(\w+\.py)", listed)
    assert online == ["elevation.py", "resort_viewer.py"]                   # those that convert heights between projections
    words = words_of(html)
    assert "Activate the conda env before you run elevation.py or resort_viewer.py" in words
    assert "make sure that cdn.proj.org can be reached" in words
    assert "The command with --final-test is meant to be run once" in words
    assert "does nothing while its files, settings and code are the same" in words and "The exception is the download" in words
    assert "the steps that use them must be run again as well" in words
    assert "From then on the training refuses to train again" in words and "--refreeze" in words
    assert "when the modelled runs have changed, they no longer fit the frozen models" in words


def test_no_page_calls_it_harmless_to_repeat_a_step(quick_model_dir):
    html = without_docstrings(process(quick_model_dir))
    assert "at any time" not in words_of(html)                                # a finished test does not survive every repeat
    overview, test = words_of(text_of(html, "overview")), words_of(text_of(html, "test"))
    assert "The download is the exception" in overview and "once the test runs were opened" in overview
    assert "the training refuses to train again" in test                                      # as the list of commands says it


def test_provenance_says_from_what_the_results_were_made(quick_model_dir):
    records = pp.load_records(quick_model_dir, quick=True)
    html = text_of(process(quick_model_dir), "provenance")
    rows, frozen, training = [row for row in rows_of(html) if row], records[pp.CANDIDATES], records[pp.TRAINING]
    values = {row[0]: row[1] for row in rows if len(row) == 2}
    assert pp.format_time(records["model/difficulty_dataset.json"]["input_snapshot"]) in values.values()
    assert {frozen["candidates_md5"], frozen["data_signature"], frozen["config_hash"], mc.config_hash()} <= set(values.values())
    assert {name: values[name] for name in training["versions"]} == training["versions"]
    seeds = records["model/difficulty_cleaning.json"]["splits"]["seeds"]
    assert {str(mc.SEED), *(str(seed) for seed in seeds.values()),
            *(str(seed) for seed in records[pp.RESULTS]["bootstrap"]["seeds"].values())} <= set(values.values())
    hashes = {row[0]: row[1:] for row in rows if len(row) == 3}
    assert hashes["model/quick/development.json"] == [training["rules_hash"], "yes"]
    assert hashes["out/ski_elevation.json"] == ["not recorded", md.DASH]                    # the made-up data has no such record
    times = {row[0]: row[2:] for row in rows if len(row) == 4}
    assert times["model/quick/development.json"][1] == pp.format_time(training["finished"])
    assert "The last run took" not in html                     # the candidates' time is that of the training, not of this page


def test_provenance_copes_with_missing_records():
    html = pp.step_html(STEP["provenance"], {})
    assert "not recorded" in html and mc.config_hash() in html and "/Users/" not in without_docstrings(html)


def test_glossary_explains_every_metric_and_symbol(quick_model_dir):
    html = text_of(process(quick_model_dir), "glossary")
    rows = {row[1]: row for row in rows_of(html) if len(row) == 5}
    assert list(rows) == list(pt.METRICS)
    for key, (words, formula) in pt.METRICS.items():
        assert rows[key][2] == words and rows[key][4] == formula
        if key in md.METRICS:
            assert rows[key][0] == md.METRICS[key][0] and rows[key][3] == (md.METRICS[key][2] or md.DASH)
            assert formula == md.FORMULAS[key]
    assert rows["psi"][4] == md.MEASURES["Population stability index (PSI)"]
    assert rows["se"][4] == md.MEASURES["Standard error in cross-validation"]
    others = {row[0]: row[1] for row in rows_of(html) if len(row) == 2}
    assert others == {name: text for name, text in md.MEASURES.items() if text not in (rows["psi"][4], rows["se"][4])}
    symbols = words_of(html)[:words_of(html).index(rows["n"][2])]                                     # above the table
    assert all(f" {name} " in symbols for name in ("y", "p_k", "s", "h")) and "0 easy" in symbols and "3 expert" in symbols


OPENED = {"opened_at": "2026-12-24T10:00:00+00:00", "completed_at": "2026-12-24T10:05:00+00:00"}


@pytest.mark.parametrize("opened, md5_of, state", [
    (False, None, "have not been opened yet"), (True, "frozen", "were opened on 2026-12-24"),
    (True, None, "results are not finished"), (True, "other", "results are not finished")])
def test_the_pages_say_how_far_the_final_test_is(quick_model_dir, tmp_path, opened, md5_of, state):
    model = tmp_path / "model"                                                   # the quick results in the place of a full run
    shutil.copytree(quick_model_dir / "model" / "quick", model)
    for name in ("difficulty_dataset.json", "difficulty_cleaning.json", "difficulty_model_data.csv"):
        shutil.copy(quick_model_dir / "model" / name, model / name)
    frozen, metrics = (json.loads((model / name).read_text()) for name in ("candidates.json", "metrics.json"))
    frozen["openings"] = [OPENED | {"candidates_md5": frozen["candidates_md5"]}] if opened else []
    (model / "candidates.json").write_text(json.dumps(frozen))
    (model / "metrics.json").unlink()
    if md5_of:
        (model / "metrics.json").write_text(json.dumps(metrics | ({"candidates_md5": "other"} if md5_of == "other" else {})))
    (model / "resorts").mkdir()                                 # a 3D page of these candidates, from before the test
    (model / "resorts" / "manifest.json").write_text(json.dumps({"candidates_md5": frozen["candidates_md5"], "opened": False}))
    pp.main(["--data-dir", str(tmp_path)])
    html, tested = page_of(tmp_path), md5_of == "frozen"
    assert ("built before the final test and still holds back" in html[:html.index("<section")]) == tested
    assert all(state in text_of(html, key) for key in ("test", "analyses", "match")) and state in html[:html.index("<section")]
    assert (f"{100 * metrics['overall']['out']['candidate_1']['accuracy']:.1f}%" in text_of(html, "match")) == tested
    assert html.count("No record of this step was found (model/metrics.json)") == (3 if md5_of is None else 0)
    others = html.count("The record of this step belongs to other candidates (model/metrics.json)")
    assert others == (3 if md5_of == "other" else 0)
    assert ("made for other candidates" in html[:html.index("<section")]) == (md5_of == "other")
    if not tested:                                                      # the opening words come first, then what is missing
        assert all(text_of(html, key).index(state) < text_of(html, key).index("(model/metrics.json)")
                   for key in ("test", "analyses", "match"))


def test_opening_words_without_a_freeze_or_with_parts_missing():
    for key in ("test", "analyses", "match"):
        assert "No trained models yet." in pp.step_html(STEP[key], {})
        assert pt.WORDS["opening_unknown"] in pp.step_html(STEP[key], {pp.CANDIDATES: {"candidates_md5": "a"}})
    assert "Smoke test with pretend test runs" in pp.step_html(STEP["test"], {pp.CANDIDATES: {}, "quick": True})
    assert "trained models" not in pp.step_html(STEP["viewer"], {})
