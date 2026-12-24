"""Tests of the process pages: their texts, their numbers and the page that is written.

Run with: python -m pytest difficulty_model/tests/test_process_pages.py -q

All records are made up. No test reads the real data folder.
"""

import ast
import dataclasses
import hashlib
import json
import re
import subprocess
import sys
from html import unescape
from pathlib import Path

import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import process_pages as pp  # noqa: E402
import process_text as pt  # noqa: E402

import download_dem  # noqa: E402
import elevation  # noqa: E402
import merge_features  # noqa: E402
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


def page_of(data_dir, quick=False):
    folder = data_dir / "model" / "quick" if quick else data_dir / "model"
    return without_docstrings((folder / "difficulty_model_process.html").read_text(encoding="utf-8"))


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


@pytest.mark.parametrize("key, module", [("merge", merge_features), ("elevation", elevation), ("surroundings", run_features)])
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
    ("dem", {"settings": {"script_md5": hashlib.md5(Path(download_dem.__file__).read_bytes()).hexdigest()}})])
def test_each_record_is_compared_with_todays_hash(key, record):
    step = STEP[key]
    assert pp.script_state(step, {step.manifest: record}) == pt.WORDS["script_same"]
    older = {name: "older" if isinstance(value, str) else dict.fromkeys(value, "older") for name, value in record.items()}
    assert pp.script_state(step, {step.manifest: older}) == pt.WORDS["script_changed"]
    assert pp.script_state(step, {}) == pt.WORDS["script_not_compared"]


def test_a_step_without_scripts_says_nothing_about_them():
    step = dataclasses.replace(STEP["merge"], scripts=())
    assert pp.script_state(step, {}) == "" and pt.WORDS["script_not_compared"] not in pp.step_html(step, {})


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
    assert pp.place_of("model/difficulty_cleaning_review.html", quick=True) == "model/difficulty_cleaning_review.html"
    assert pp.place_of("model/metrics.json", quick=True) == "model/quick/metrics.json"
    assert pp.place_of("model/resorts/manifest.json", quick=True) == "model/quick/resorts/manifest.json"
    assert pp.place_of("model/metrics.json", quick=False) == "model/metrics.json"
    assert pp.place_of("out/manifest.json", quick=True) == "out/manifest.json"


def test_results_of_other_candidates_are_left_out(tmp_path, monkeypatch):
    (tmp_path / "model").mkdir()
    frozen = {"candidates_md5": "now", "frozen_at": "2026-12-23T10:00:00+00:00", "openings": []}
    (tmp_path / "model" / "candidates.json").write_text(json.dumps(frozen))
    (tmp_path / "model" / "metrics.json").write_text(json.dumps({"candidates_md5": "then"}))
    records = pp.load_records(tmp_path, quick=False)
    assert "model/metrics.json" not in records and "made for other candidates" in records["results_problem"]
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
