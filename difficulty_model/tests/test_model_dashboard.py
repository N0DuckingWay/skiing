"""Tests of model_dashboard.py: what the page shows, that it needs no network, and when it is built again.

    python -m pytest difficulty_model/tests/test_model_dashboard.py
"""

import ast
import copy
import json
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import clean_dataset  # noqa: E402
import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402
import process_pages  # noqa: E402
import process_text  # noqa: E402
import resort_viewer  # noqa: E402

SECTIONS = ("summary", "data", "bands", "variables", "transforms", "development", "candidates", "test_results", "calibration",
            "comparison", "stability", "errors", "unrated", "provenance")   # all sections in page order, as in section_<name>
MODELS = ["candidate_1", "candidate_2", "candidate_3", "B0", "B1", "B2"]    # the models of every test result
CANDIDATES = MODELS[:3]                                                     # those that are no baseline
DATASET_FILES = ["difficulty_cleaning.json", "difficulty_dataset.json", "difficulty_model_data.csv"]    # shared by all runs
RESULT_FILES = ["candidates.json", "development.json", "cv_results.csv", "oof_predictions.csv", "metrics.json",
                "test_predictions.csv", "variable_analysis.csv", "binning.json", "binning_base.json", "correlation.csv",
                "selection_log.csv", "feature_spec.json", "segments.csv", "sensitivity.csv",
                "difficulty_model_errors.csv"]                              # of one run
SHARES = {"Same rating": "same", "Rated harder": "harder", "Rated easier": "easier", "Within 1": "within_one",
          "Within 2": "within_two", "Runs": "n"}        # column of the tables of the shares -> its key in match_rows


def page(quick_model_dir):
    return (quick_model_dir / "model" / "quick" / "difficulty_model_dashboard.html").read_text(encoding="utf-8")


def visible(html):          # the page without its scripts: plotly.js itself contains "not available", "PSI" and https links
    return re.sub(r"<script.*?</script>", "", html, flags=re.S)


@pytest.fixture(scope="module")
def art(quick_model_dir):
    """What the quick run saved. Shared, so tests change a copy (changed)."""
    return md.load_artifacts(quick_model_dir / "model" / "quick")


def changed(art, name, **changes):
    """The artifacts with some keys of one of them replaced."""
    return art | {name: copy.deepcopy(art[name]) | changes}


def of_others(art):
    """The artifacts of a run whose metrics.json belongs to other candidates, as load_artifacts gives them."""
    return md.drop_other_candidates(changed(art, "metrics", candidates_md5="other"))


def of_another_training(art, **frozen):
    """The same when development.json is that of another training; frozen are changes of candidates.json."""
    return md.drop_other_candidates(changed(changed(art, "candidates", **frozen), "development", candidates_md5="other"))


def section(art, name):
    return getattr(md, f"section_{name}")(art)


def shown(art, *names):
    """The visible text of a page with these sections."""
    return visible(md.render([section(art, name) for name in names], md.page_meta(art)))


def table(section, title, test_set=None):
    """The one table of a section, and of a test set, whose title starts like this."""
    [found] = [t for t in section["tables"] if t["title"].startswith(title) and t["test_set"] == test_set]
    return found


def figure(section, title, test_set=None):
    """The one figure of a section, and of a test set, whose title starts like this."""
    [found] = [f for f in section["figures"]
               if f.layout.meta["title"].startswith(title) and f.layout.meta.get("test_set") == test_set]
    return found


def column(table, label):
    """The cells of one column."""
    at = [c["label"] for c in table["columns"]].index(label)
    return [row["cells"][at] for row in table["rows"]]


def texts(table, label):
    """The texts of one column."""
    return [cell["text"] for cell in column(table, label)]


def step(section, heading):
    """The one part of a section whose heading starts like this."""
    [found] = [part for part in section["parts"] if part["heading"].startswith(heading)]
    return found


def pick(rows, **wanted):
    """The one row (a dict) with these values."""
    [found] = [row for row in rows if all(row[key] == value for key, value in wanted.items())]
    return found


def gaps(section):
    """The text of every gap of a section."""
    return [item["gap"] for part in section["parts"] for item in md.all_items(part["items"])
            if isinstance(item, dict) and "gap" in item]


def prose(art):
    """Every sentence of the page that is no value of a table: intros, paragraphs, lists, and what explains a figure or table."""
    found = []
    for one in (section(art, name) for name in SECTIONS):
        found += [one["intro"], *(text for part in one["parts"] for text in (part["heading"], part["text"], *part["points"]))]
        found += [item[key] or "" for item in [fig.layout.meta for fig in one["figures"]] + one["tables"]
                  for key in ("title", "how", "note") if key in item]
    return " ".join(found)


# ---------------------------------------------------------------- the page

def test_dashboard_is_self_contained(quick_model_dir):
    html = page(quick_model_dir)
    assert html.count("plotly.js v") == 1                                   # the library is embedded exactly once
    assert not re.search(r"<script[^>]+src=", html)
    body = visible(html)
    assert not re.search(r'<(img|link|iframe|source)\b[^>]*(src|href)="(https?:)?//', body)
    assert "NaN" not in body                                                 # no raw NaN shown to the reader


def test_headline_sections_and_statistics_are_present(quick_model_dir):
    html = visible(page(quick_model_dir))
    for title in md.SECTION_TITLES[:1] + [md.SECTION_TITLES[i] for i in (1, 5, 7)]:
        assert title in html
    for word in ("Accuracy ratio", "MSE", "RMSE", "Confusion", "Out-of-resort", "In-resort"):
        assert word in html
    assert html.count('class="candidate-card"') == 3 and "smoke test" in html


def test_every_section_and_named_statistic_is_present(quick_model_dir):
    html = visible(page(quick_model_dir))
    assert len(md.SECTION_TITLES) == 14 and all(t in html for t in md.SECTION_TITLES)
    for word in ("Calibration", "PSI", "Information value"):
        assert word in html
    assert 'href="https://www.openstreetmap.org/way/' in html
    assert "not available" not in html      # the quick dir is complete; quick-only gaps say "skipped in quick mode"


def test_sections_survive_missing_optional_artifacts(quick_model_dir, tmp_path):
    shutil.copytree(quick_model_dir, tmp_path / "copy")
    (tmp_path / "copy" / "model" / "quick" / "sensitivity.csv").unlink()
    md.main(["--data-dir", str(tmp_path / "copy"), "--quick"])       # the removed input changes the rules hash, so it rebuilds
    out = (tmp_path / "copy" / "model" / "quick" / "difficulty_model_dashboard.html").read_text(encoding="utf-8")
    assert "not available" in visible(out)


def test_figures_stay_small_and_valid(quick_model_dir):
    art = md.load_artifacts(quick_model_dir / "model" / "quick")
    for name in SECTIONS:
        for fig in getattr(md, f"section_{name}")(art)["figures"]:
            assert not md.has_nan(fig)
            assert all(len(t.x) <= 5000 for t in fig.data if getattr(t, "x", None) is not None)


def test_the_quick_page_has_no_gaps(quick_model_dir):
    html = visible(page(quick_model_dir))
    assert "not available" not in html and "None" not in html and ">nan<" not in html


def test_every_table_can_say_that_it_is_wider_than_its_box(art):
    """The script of the page shows the hint, and a shade at the edge, while columns are out of sight."""
    data = section(art, "data")
    whole = md.render([data], md.page_meta(art))
    html = visible(whole)
    assert len(data["tables"]) == html.count('<div class="frame"><div class="scroll">')
    assert len(re.findall(r'<p class="small wider" hidden>[^<]*sideways[^<]*</p>', html)) == len(data["tables"])
    assert "scrollWidth" in md.TABLE_JS and md.TABLE_JS in whole and ".frame.more::after" in md.TABLE_CSS and md.TABLE_CSS in whole


def test_a_link_in_a_table_stays_on_the_page_when_it_leads_there():
    table = md.make_table("T", "h", [("A", "a", "text")], [{"a": {"text": "here", "sort": "x", "href": "#v=lit"}},
                                                           {"a": {"text": "away", "sort": "y", "href": "errors.html"}}])
    html = md.Environment(autoescape=True).from_string(md.TABLE_MACROS + "{{ table_of(table) }}").render(table=table)
    assert '<a href="#v=lit">here</a>' in html
    assert re.search(r'<a href="errors.html"\s+target="_blank" rel="noopener">away</a>', html)


def test_every_section_folds_and_starts_open(art):
    html = visible(md.render([section(art, name) for name in SECTIONS], md.page_meta(art)))
    bodies = [f"section-{number}-body" for number in range(1, len(SECTIONS) + 1)]
    assert re.findall(r'<button type="button" class="fold"[^>]* aria-expanded="true" aria-controls="([^"]+)"[^>]*>Collapse<',
                      html) == bodies
    assert re.findall(r'<div id="([^"]+-body)">', html) == bodies               # none is hidden, so a search finds everything
    assert [html.count(f">{number}. {title}<") for number, title in enumerate(md.SECTION_TITLES, start=1)] == [2] * 14


def test_the_list_of_sections_marks_the_one_in_view():
    script = md.PAGE.rpartition("<script>")[2]
    assert "IntersectionObserver" in script and '"aria-current"' in script and "a[aria-current]" in md.PAGE


def test_section_titles_are_in_page_order(art):
    assert len(md.SECTION_TITLES) == len(set(md.SECTION_TITLES)) == 14
    assert [section(art, name)["title"] for name in SECTIONS] == md.SECTION_TITLES
    assert [build.__name__ for build in md.SECTIONS] == [f"section_{name}" for name in SECTIONS]


@pytest.mark.parametrize("name", SECTIONS)
def test_every_figure_and_table_is_explained(art, name):
    part = section(art, name)
    explained = [fig.layout.meta for fig in part["figures"]] + part["tables"]
    assert explained or name == "summary"
    for item in explained:
        assert item["title"] and item["how"] and "\n" not in item["how"]


def test_no_figure_draws_its_map_from_the_network(art):
    kinds = {trace.type for name in SECTIONS for fig in section(art, name)["figures"] for trace in fig.data}
    assert kinds <= {"bar", "scatter", "heatmap"}


def test_names_from_the_map_cannot_break_the_page(art):
    data = art["model_data"].assign(resort='</script><b onclick="x">Peak')
    html = md.render([section(art | {"model_data": data}, "data")], md.page_meta(art))
    assert "</script><b" not in html and "<b onclick" not in html


def test_colours_are_fixed_and_have_a_dark_twin():
    fixed = [*md.CLASS_COLORS, *md.MODEL_COLORS.values()]
    assert len(md.CLASS_COLORS) == len(mc.CLASS_NAMES) and list(md.MODEL_COLORS) == MODELS
    assert len(set(fixed)) == len(fixed) == len({md.DARK_COLORS[color] for color in fixed})


def test_every_colour_of_a_figure_changes_with_the_theme(art):
    used = {color.lower() for name in SECTIONS for fig in section(art, name)["figures"]
            for color in re.findall(r"#[0-9a-fA-F]{6}\b", fig.to_json())}
    assert used and used <= set(md.DARK_COLORS)


def test_no_figure_is_explained_by_how_dark_a_colour_is(art):
    """A strong colour is dark in the light theme and light in the dark one."""
    explained = [fig.layout.meta["how"] for name in SECTIONS for fig in section(art, name)["figures"]]
    assert explained and not [how for how in explained if re.search(r"\b(dark|light)(er|est)?\b", how, re.IGNORECASE)]


# ---------------------------------------------------------------- the look that all pages share

JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"     # the JavaScript engine of macOS
BROWSER = """
const heard = {}, saved = [], button = {}, kept = { theme: STORED }, root = { dataset: {} }, system = { matches: SYSTEM_DARK };
let fired = 0;
const storage = act => { if (BLOCKED) throw new Error("no storage"); return act(); };
system.addEventListener = (name, act) => { heard.system = act; };
globalThis.matchMedia = () => system;
globalThis.addEventListener = (name, act) => { heard[name] = act; };
globalThis.Event = class { constructor(type) { this.type = type; } };
globalThis.localStorage = { getItem: () => storage(() => kept.theme),
  setItem: (name, value) => storage(() => saved.push(value)) };
globalThis.document = { documentElement: root, getElementById: id => id === "theme" ? button : null,
  addEventListener: (name, act) => { heard[name] = act; },
  dispatchEvent: event => { if (event.type === "themechange") fired += 1; } };
"""         # what THEME_JS uses of a browser, for JSC; the test sets SYSTEM_DARK, BLOCKED and STORED before it
THEME_STORY = """
const before = [root.dataset.theme || "none", isDark(), "onclick" in button];
heard.system(); const first = fired;
heard.DOMContentLoaded(); button.onclick(); const pressed = [root.dataset.theme, isDark(), fired];
heard.system();
print(JSON.stringify({ before, first, pressed, last: fired, saved }));
"""         # the theme before the body is there, after a change of the system, after a press, and after another change
BACK_STORY = """
kept.theme = LATER;
heard.pageshow({ persisted: PERSISTED });
print(JSON.stringify([root.dataset.theme || "none", isDark(), fired]));
"""         # another page stored LATER, then the browser shows this page again: as it was left (PERSISTED), or loaded anew


def run_theme_script(tmp_path, story, **settings):
    """Run THEME_JS and a story after it in BROWSER, with these constants, and return what the story prints."""
    file = tmp_path / "theme.js"
    file.write_text("\n".join([*(f"const {name} = {json.dumps(value)};" for name, value in settings.items()),
                               BROWSER, md.THEME_JS, story]))
    done = subprocess.run([JSC, str(file)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout
    return json.loads(done.stdout)


def test_all_pages_share_one_look(quick_model_dir):
    html, folder = page(quick_model_dir), quick_model_dir / "model" / "quick"
    for name in ("page", "surface", "ink", "ink-2", "grid", "axis", "border", "good", "critical", "warning"):
        assert f"--{name}:" in md.PAGE_CSS
    assert md.PAGE_CSS in html and md.THEME_JS in html[:html.index("</head>")] and md.top_bar("dashboard") in html
    frozen, metrics = (json.loads((folder / name).read_text()) for name in ("candidates.json", "metrics.json"))
    assert md.freeze_line(frozen, metrics, quick=True) in visible(html)
    assert len(md.GROUND_CLASS_COLORS) == len(md.CLASS_SIGNS) == len(mc.CLASS_NAMES)
    assert {md.DIFFERENCE_COLORS[key] for key in ("easier1", "same", "harder1")} <= set(md.DARK_COLORS)
    assert 'document.addEventListener("themechange", () => drawn.forEach(draw));' in html       # figures get the new colours


def test_the_shared_style_is_ready_for_any_page(quick_model_dir):
    """The other pages use it without render, and with a list of their own beside the top bar."""
    assert not re.search(r"{{|{%|}}|%}", md.PAGE_CSS + md.TABLE_CSS + md.THEME_JS + md.TABLE_JS)
    assert set(re.findall(r"\bnav\b[.\w]*", md.PAGE_CSS)) == {"nav.pages"}
    [style] = re.findall(r"<style>(.*?)</style>", page(quick_model_dir), re.S)
    assert set(re.findall(r"\bnav\b[.\w]*", style)) == {"nav.pages", "nav.sections"}      # none of these rules is for every nav
    for name in (*MODELS, "ink", "axis"):                       # once per theme: light, dark by the system, dark by choice
        assert len(re.findall(rf"--{name}: #", md.PAGE_CSS)) == 3
    assert all(f".chip.{name} {{" in md.PAGE_CSS for name in MODELS)


@pytest.mark.parametrize("current", ["dashboard", "resorts", "process", "groups"])
def test_top_bar_links_all_pages(current):
    bar = md.top_bar(current)
    assert re.findall(r'href="([^"]+)"', bar) == [file for file, _ in md.PAGES.values()]
    assert bar.count('aria-current="page"') == 1 and bar.count('id="theme"') == 1
    assert re.search(rf'<a href="{md.PAGES[current][0]}"[^>]*aria-current="page"', bar)


@pytest.mark.skipif(not Path(JSC).exists(), reason="needs the JavaScript engine of macOS")
@pytest.mark.parametrize("stored, system_dark, at_once, pressed", [
    (None, False, "none", "dark"), (None, True, "none", "light"), ("dark", False, "dark", "light"),
    ("light", True, "light", "dark"), ("purple", True, "none", "light"), ("blocked", True, "none", "light")])
def test_the_theme_script_keeps_the_choice(tmp_path, stored, system_dark, at_once, pressed):
    blocked = stored == "blocked"
    told = run_theme_script(tmp_path, THEME_STORY, SYSTEM_DARK=system_dark, BLOCKED=blocked, STORED=stored)
    chosen = at_once != "none"
    assert told["before"] == [at_once, at_once == "dark" if chosen else system_dark, False]
    assert told["first"] == (0 if chosen else 1)                # the system counts only while nothing is chosen
    assert told["pressed"] == [pressed, pressed == "dark", told["first"] + 1]
    assert told["last"] == told["first"] + 1 and told["saved"] == ([] if blocked else [pressed])


@pytest.mark.skipif(not Path(JSC).exists(), reason="needs the JavaScript engine of macOS")
@pytest.mark.parametrize("stored, later, persisted, told", [
    ("light", "dark", True, ["dark", True, 1]), (None, "dark", True, ["dark", True, 1]),
    ("dark", "dark", True, ["dark", True, 0]), (None, "light", True, ["light", False, 0]),      # looks the same: not drawn again
    ("dark", None, True, ["dark", True, 0]), ("dark", "purple", True, ["dark", True, 0]),       # no choice to follow
    ("light", "dark", False, ["light", False, 0])])         # a page loaded anew has read the choice already
def test_a_page_shown_again_follows_the_choice_made_on_another(tmp_path, stored, later, persisted, told):
    """The button "back" of a browser shows a page as it was left, without running its scripts again."""
    settings = {"SYSTEM_DARK": False, "BLOCKED": False, "STORED": stored, "LATER": later, "PERSISTED": persisted}
    assert run_theme_script(tmp_path, BACK_STORY, **settings) == told


@pytest.mark.skipif(not Path(JSC).exists(), reason="needs the JavaScript engine of macOS")
def test_a_page_shown_again_keeps_its_theme_when_the_storage_is_blocked(tmp_path):
    settings = {"SYSTEM_DARK": True, "BLOCKED": True, "STORED": "light", "LATER": "light", "PERSISTED": True}
    assert run_theme_script(tmp_path, BACK_STORY, **settings) == ["none", True, 0]


TESTED = {"candidates_md5": "1a2b3c4d5e6f", "opened_at": "2026-12-24T10:00:00+00:00",
          "completed_at": "2026-12-24T10:05:00+00:00"}          # a completed opening for the candidates of the next test
RESULTS = {"candidates_md5": "1a2b3c4d5e6f"}                    # what counts of the metrics.json that belongs to it


@pytest.mark.parametrize("openings, metrics, quick, words", [
    ([], None, False, "The test sets have not been opened yet"),
    ([TESTED], RESULTS, False, "The test sets were opened on 2026-12-24"),
    ([TESTED, TESTED | {"opened_at": "2026-12-26T08:00:00+00:00"}], RESULTS, False,
     "The test sets were opened 2 times, last on 2026-12-26"),
    ([TESTED | {"candidates_md5": "older"}], {"candidates_md5": "older"}, False,
     "The test sets were opened for earlier candidates; those shown here are not tested yet"),
    ([TESTED | {"completed_at": None}], None, False,
     "The test sets were opened on 2026-12-24, but the results are not finished"),
    ([TESTED], None, False,                                     # a crash before metrics.json
     "The test sets were opened on 2026-12-24, but the results are not finished"),
    ([TESTED], {"candidates_md5": "older"}, False, "The test sets were opened on 2026-12-24, but the results are not finished"),
    ([], RESULTS, True, "Smoke test with pretend test runs; the real test sets stay closed")])
def test_every_state_of_the_final_test_has_its_words(openings, metrics, quick, words):
    frozen = {"frozen_at": "2026-12-23T18:04:11+00:00", "candidates_md5": "1a2b3c4d5e6f", "openings": openings}
    assert md.opening_words(frozen, metrics, quick) == words
    assert md.freeze_line(frozen, metrics, quick) == f"Models frozen 2026-12-23, 1a2b3c4d. {words}."
    assert md.freeze_line(None, None, quick) == "No trained models yet."


def test_the_dashboard_says_how_far_the_final_test_is(art):
    done = TESTED | {"candidates_md5": art["candidates"]["candidates_md5"]}
    for openings, words in (([], "have not been opened yet"), ([done], "were opened on 2026-12-24."),
                            ([TESTED], "were opened for earlier candidates"),
                            ([done | {"completed_at": None}], "the results are not finished")):
        real = changed(art, "candidates", openings=openings) | {"quick": False}
        assert words in shown(real, "summary")
        assert words in step(section(real, "provenance"), "Where the numbers come from")["text"]


def test_the_date_of_the_freeze_stands_once_at_the_top(art):
    frozen = changed(art, "candidates", frozen_at="2020-02-29T10:00:00+00:00")
    assert shown(frozen, "summary").count("2020-02-29") == 1
    assert "No trained models yet." in shown(art | {"candidates": None}, "summary")
    made = step(section(art, "provenance"), "Where the numbers come from")["text"]
    assert art["quick"] and "test sets" not in made             # a quick run opens none


def test_results_of_other_candidates_are_named_in_one_sentence(art):
    metrics = art["metrics"] | {"candidates_md5": "another"}
    problem, other = md.results_problem(art["candidates"], metrics), md.drop_other_candidates(passing(art) | {"metrics": metrics})
    assert problem == ("The test numbers come from an earlier freeze: metrics.json was made for other candidates than those now "
                       "in candidates.json.")
    assert md.banners(other)[0]["text"].startswith(problem + " Run ")
    assert [md.results_problem(*pair) for pair in ((art["candidates"], art["metrics"]), (None, art["metrics"]),
                                                   (art["candidates"], None))] == [""] * 3


# ---------------------------------------------------------------- links between the pages

def test_errors_link_into_the_3d_page(quick_model_dir):
    """The 3D page leaves out the run areas that a line stands for, so a run area has no link."""
    html = visible(page(quick_model_dir))
    errors = pd.read_csv(quick_model_dir / "model" / "quick" / "difficulty_model_errors.csv", dtype=str).head(md.TOP_MISSES)
    assert md.viewer_link("w12") == "difficulty_model_resorts.html#run=w12" and set(errors["mapped_as"]) == {"line", "area"}
    for key, kind in zip(errors["osm_key"], errors["mapped_as"]):
        assert (f'href="{md.viewer_link(key)}"' in html) == (kind == "line")


def test_links_between_the_pages_lead_somewhere(quick_model_dir):
    files = {file for file, _ in md.PAGES.values()}
    steps = {step.key for step in process_text.STEPS}
    assert set(md.PROCESS_LINKS) <= set(md.SECTION_TITLES) and set(md.PROCESS_LINKS.values()) <= steps
    for name in (md.PAGES["dashboard"][0], md.PAGES["process"][0], md.PAGES["groups"][0]):
        html = visible((quick_model_dir / "model" / "quick" / name).read_text(encoding="utf-8"))
        for file, target in re.findall(r'href="(difficulty_model_\w+\.html)(#[^"]*)?"', html):
            assert file in files or file.startswith("difficulty_model_errors")
            if file == md.PAGES["process"][0] and target:
                assert target[1:] in steps
    linked = re.findall(r'href="difficulty_model_process\.html#([^"]+)"', visible(page(quick_model_dir)))
    assert set(linked) == set(md.PROCESS_LINKS.values()) and len(linked) >= len(md.PROCESS_LINKS)   # every one of them is there


def test_the_title_of_a_section_leads_to_how_it_was_made(quick_model_dir):
    html = visible(page(quick_model_dir))
    heads = re.findall(r'<div class="head"><h2 id="([^"]+)-title">\d+\. ([^<]+)</h2>(.*?)</div>', html, re.S)
    assert [title for _, title, _ in heads] == md.SECTION_TITLES
    for section_id, title, rest in heads:
        links = re.findall(r'<a [^>]*href="([^"]+)"[^>]*aria-labelledby="([^"]+)"[^>]*>([^<]+)</a>', rest)
        step = md.PROCESS_LINKS.get(title)              # the link is named after its section, or eleven would sound alike
        assert links == ([(f"difficulty_model_process.html#{step}", f"{section_id}-made {section_id}-title", "How this was made")]
                         if step else [])
        assert rest.count("<a ") == len(links)


@pytest.mark.parametrize("place, md5, warned", [
    ("quick/resorts", None, False), ("quick/resorts", "other", True), ("resorts", "other", False)])
def test_pages_say_when_the_3d_page_shows_other_models(quick_model_dir, tmp_path, place, md5, warned):
    shutil.copytree(quick_model_dir, tmp_path / "copy")
    model = tmp_path / "copy" / "model"
    frozen = json.loads((model / "quick" / "candidates.json").read_text())
    (model / place).mkdir(exist_ok=True)                        # the third one is the 3D page of a full run: not this page's
    (model / place / "manifest.json").write_text(json.dumps({"candidates_md5": md5 or frozen["candidates_md5"]}))
    for module, name in ((md, "difficulty_model_dashboard.html"), (process_pages, "difficulty_model_process.html")):
        module.main(["--data-dir", str(tmp_path / "copy"), "--quick"])
        assert ("The 3D page shows other models" in visible((model / "quick" / name).read_text(encoding="utf-8"))) == warned, name


def test_only_two_records_can_show_that_the_3d_page_is_of_other_models(art):
    frozen, other = {"candidates_md5": "now"}, {"candidates_md5": "then"}
    assert md.viewer_problem(frozen, other, None, False) == ("The 3D page shows other models than this page. Run "
                                                             "difficulty_model/resort_viewer.py again.")
    assert [md.viewer_problem(*pair, None, False)
            for pair in ((frozen, frozen), (None, other), (frozen, None), (None, None))] == [""] * 4
    good = passing(art)
    assert good["viewer"] is None and md.banners(good) == []                                    # no 3D page yet: nothing to say
    assert md.banners(good | {"viewer": other}) == [{"title": md.BANNER_TITLES["viewer"],
                                                     "text": md.viewer_problem(frozen, other, None, False)}]
    assert md.banners(art | {"viewer": other})[-1]["title"] == md.BANNER_TITLES["viewer"]       # what is about the numbers first
    # A page from before the final test holds the test runs back, while the list of the largest misses links to them.
    done = opened(good)
    early, late = ({"candidates_md5": done["candidates"]["candidates_md5"], "opened": known} for known in (False, True))
    [banner] = md.banners(done | {"viewer": early})
    assert banner == {"title": md.BANNER_TITLES["viewer"], "text": "The 3D page was built before the final test and still holds "
                      "back the test runs. Run difficulty_model/resort_viewer.py again."}
    assert md.banners(done | {"viewer": late}) == []
    for closed in (passing(art), done | {"metrics": None}, of_others(done), done | {"quick": True}):    # nothing it could show
        assert banner not in md.banners(closed | {"viewer": early})


def test_a_new_3d_page_builds_the_dashboard_again_but_is_no_result(built):
    data_dir, path = built
    before, hashes = md.load_artifacts(path.parent), [stored_hash(path)]
    assert before["viewer"] is None and md.VIEWER_RECORD == f"{resort_viewer.FOLDER_NAME}/{resort_viewer.MANIFEST_NAME}"
    record = path.parent / md.VIEWER_RECORD
    record.parent.mkdir()
    for build_time in ("2026-12-24T10:00:00+00:00", "2026-12-24T10:00:00.5+00:00"):
        record.write_text(json.dumps({"candidates_md5": before["candidates"]["candidates_md5"], "finished": build_time}))
        build(data_dir)
        hashes.append(stored_hash(path))
    assert len(set(hashes)) == 3
    after = md.load_artifacts(path.parent)
    assert after["viewer"]["finished"] == build_time
    assert (after["found"], after["signatures"]) == (before["found"], before["signatures"])     # these are the results
    assert "not available" not in visible(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- figures and cells

@pytest.mark.parametrize("value, kind, text", [
    (0.57777, "share", "57.8%"), (0.78123, "number", "0.781"), (0.092345, "score", "0.0923"), (30729, "count", "30,729"),
    (-0.0123, "change", "-0.0123"), (0.0123, "change", "+0.0123"), (True, "yes_no", "yes"), ("a<b", "text", "a<b"),
    (None, "number", "–"), (float("nan"), "share", "–"), (np.nan, "text", "–"), (np.int64(5), "count", "5")])
def test_cells_are_formatted_for_reading(value, kind, text):
    assert md.cell(value, kind)["text"] == text


def test_cells_sort_by_their_value_and_not_by_their_text():
    assert md.cell(1200, "count")["sort"] == 1200 and md.cell(None, "count")["sort"] is None
    json.dumps(md.cell(np.float64(0.5), "share"))                           # a plain number, not one of numpy


# ---------------------------------------------------------------- the files

def test_dataset_files_come_from_the_parent_in_quick_mode_only(art, quick_model_dir):
    assert art["quick"] and all(art[name] is not None for name in md.ARTIFACTS)
    assert art["found"] == sorted(md.ARTIFACTS.values())
    parent = md.load_artifacts(quick_model_dir / "model")
    assert not parent["quick"] and parent["found"] == DATASET_FILES
    assert parent["metrics"] is None


def full_run(quick_model_dir, tmp_path, *results):
    """A data folder with these results where a full run has them, and nothing in quick/. Returns its model folder."""
    folder = tmp_path / "model"
    shutil.copytree(quick_model_dir / "model", folder, ignore=shutil.ignore_patterns("quick"))
    for name in results:
        shutil.copy(quick_model_dir / "model" / "quick" / name, folder / name)
    return folder


@pytest.mark.parametrize("folder_exists", [True, False])
def test_a_quick_page_never_shows_the_results_of_a_full_run(quick_model_dir, tmp_path, folder_exists):
    folder = full_run(quick_model_dir, tmp_path, *RESULT_FILES)
    if folder_exists:
        (folder / "quick").mkdir()
    art = md.load_artifacts(folder / "quick")
    assert art["found"] == DATASET_FILES
    assert all((art[name] is None) == (file not in DATASET_FILES) for name, file in md.ARTIFACTS.items())
    with pytest.raises(SystemExit, match="train_models.py --quick"):
        build(tmp_path)
    assert not list(tmp_path.rglob(md.OUTPUT_NAME))


def test_a_quick_page_without_an_evaluation_says_so(quick_model_dir, tmp_path):
    """evaluate_models.py --quick has not run, but the full run was evaluated."""
    folder = full_run(quick_model_dir, tmp_path, *RESULT_FILES)
    (folder / "quick").mkdir()
    for name in ("candidates.json", "development.json", "cv_results.csv"):
        shutil.copy(quick_model_dir / "model" / "quick" / name, folder / "quick" / name)
    build(tmp_path)
    html = visible((folder / "quick" / md.OUTPUT_NAME).read_text(encoding="utf-8"))
    assert "smoke test" in html and "The test results: not available. metrics.json is missing" in html
    assert "Headline metrics" not in html and "Confusion" not in html


@pytest.mark.parametrize("name", list(md.ARTIFACTS))
def test_a_missing_file_leaves_a_gap_and_no_error(art, name):
    html = shown(art | {name: None}, *SECTIONS)
    assert "not available" in html and f"difficulty_model/{md.MADE_BY[name]}" in html      # and which script makes it
    assert "NaN" not in html and "None" not in html


def test_a_part_that_quick_mode_leaves_out_says_so(art):
    assert "skipped in quick mode" in shown(changed(art, "development", learning_curves=[]), "development")
    html = shown(changed(art, "development", learning_curves=[]) | {"quick": False}, "development")
    assert "skipped in quick mode" not in html and "not available" in html


def test_the_page_never_shows_where_the_files_lie(quick_model_dir):
    html = page(quick_model_dir)
    assert not [path for path in ("/Users/", str(quick_model_dir), str(quick_model_dir.resolve())) if path in html]


@pytest.mark.parametrize("quick, review", [(True, "../difficulty_cleaning_review.html"),
                                           (False, "difficulty_cleaning_review.html")])
def test_lists_of_runs_are_links_from_the_page(art, quick, review):
    art = art | {"quick": quick}
    assert f'<a href="{review}" target="_blank" rel="noopener">difficulty_cleaning_review.html</a>' in shown(art, "data")
    assert ('<a href="difficulty_model_errors.html" target="_blank" rel="noopener">difficulty_model_errors.html</a>'
            in shown(art, "errors"))


def test_input_files_are_named_by_their_place_in_the_data_folder(art):
    data_dir = art["data_folder"].parent
    inputs = {name: {"path": path, "size": 1, "mtime_ns": 1} for name, path in (
        ("runs", f"{data_dir}/out/run_features.gpkg"), ("moved", "/Volumes/old disk/data/model/oof_predictions.csv"))}
    sources = changed(changed(changed(art, "development", inputs=inputs), "metrics", inputs={}), "dataset", inputs={})
    files = table(section(sources, "provenance"), "Input files")
    assert dict(zip(texts(files, "Input"), texts(files, "File"))) == {
        "runs": "out/run_features.gpkg", "moved": "oof_predictions.csv"}


# ---------------------------------------------------------------- results of an older evaluate_models.py

def without(content, place):
    """A copy of the content of a JSON file without the key at this place (a tuple of keys)."""
    content = copy.deepcopy(content)
    *way, key = place
    inner = content
    for step in way:
        inner = inner[step]
    del inner[key]
    return content


def keys_of(content, way=()):
    """The place of every key of a JSON content. Of entries that are alike, such as the models, only the first one counts."""
    if isinstance(content, dict):
        for key, value in content.items():
            yield (*way, key)
        alike = all(isinstance(value, dict) for value in content.values()) and len(set(map(tuple, content.values()))) == 1
        for key, value in list(content.items())[:1 if alike else None]:
            yield from keys_of(value, (*way, key))
    elif isinstance(content, list) and content:
        yield from keys_of(content[0], (*way, 0))


@pytest.mark.parametrize("name, place, said", [
    ("metrics.json", ("overall", "in", "B1", "gross_error"), "overall.in.B1.gross_error"),
    ("metrics.json", ("group_bias",), "group_bias"), ("segments.csv", "bias", "bias"),
    ("sensitivity.csv", "constant_predictors", "constant_predictors"), ("difficulty_model_errors.csv", "map_link", "map_link"),
    ("difficulty_model_errors.csv", "mapped_as", "mapped_as")])
def test_results_of_an_older_evaluation_leave_a_gap_and_no_error(built, capsys, name, place, said):
    data_dir, path = built
    file = path.with_name(name)
    if file.suffix == ".json":
        file.write_text(json.dumps(without(json.loads(file.read_text()), place)))
    else:
        pd.read_csv(file, dtype=str, keep_default_na=False).drop(columns=place).to_csv(file, index=False)
    build(data_dir)
    html = visible(path.read_text(encoding="utf-8"))
    assert f"not available. {name} comes from an older evaluate_models.py: it has no {said}" in html
    assert "Run evaluate_models.py again: difficulty_model/evaluate_models.py --quick" in html
    build(data_dir, "--report")
    assert f"not available: {name} comes from an older evaluate_models.py" in capsys.readouterr().out


@pytest.mark.parametrize("name, column, value, told", [
    ("segments.csv", "segment", "mapped_as", "begin with how a run is drawn on the map"),
    ("sensitivity.csv", "check", "lines_only", md.CHECKS["lines_only"])])
def test_an_older_evaluation_without_the_rows_about_lines_leaves_a_gap(built, name, column, value, told):
    data_dir, path = built
    file = path.with_name(name)
    rows = pd.read_csv(file, dtype=str, keep_default_na=False)
    rows[rows[column] != value].to_csv(file, index=False)
    build(data_dir)
    html = visible(path.read_text(encoding="utf-8"))
    assert f"not available. {name} comes from an older evaluate_models.py: it has no {value}" in html
    assert told not in html                         # the page doesn't explain rows that are not there


def test_refits_that_were_left_out_do_not_count_as_an_older_evaluation(art):
    """After a change of the settings the file has only its header."""
    assert md.missing_key("sensitivity", art["sensitivity"].iloc[:0]) is None
    assert md.missing_key("segments", art["segments"].iloc[:0]) == "mapped_as"


def test_all_that_the_page_reads_from_the_evaluation_is_checked(art):
    """What the check does not ask for can be taken out without any change of the page."""
    assert art["outdated"] == {} and all(md.missing_key(name, art[name]) is None for name in md.EVALUATION_FILES)
    found = re.compile(r"inputs\.\w+|interpretation\.contributions\.\w+(\.0\.(harder_than|class)_\d)?")   # shown if there are any
    places = [place for place in keys_of(art["metrics"]) if not found.fullmatch(".".join(map(str, place)))]
    unread = [place for place in places if md.missing_key("metrics", without(art["metrics"], place)) is None]
    assert len(places) > 150 and ("notes", "group_bias") in unread and len(unread) < 20
    bare = art | {"metrics": art["metrics"]}
    for place in unread:
        bare["metrics"] = without(bare["metrics"], place)
    for name in set(md.EVALUATION_FILES) - {"metrics"}:
        bare[name] = art[name][[column for column in art[name] if md.missing_key(name, art[name].drop(columns=column))]]
    meta = md.page_meta(art)
    before, after = (md.render([section(one, name) for name in SECTIONS], meta) for one in (art, bare))
    assert before == after


# ---------------------------------------------------------------- choosing one of several, links and marks

def test_a_choice_shows_one_option_at_a_time(art):
    figure = section(art, "test_results")["figures"][0]
    one, two = (md.make_table(name, "x", [("A", "a", "text")], [{"a": name}]) for name in ("One", "Two"))
    part = md.make_section(7, "", [md.part("", md.choice("Candidate", {"First": [one, figure], "Second": [two]}))])
    assert part["tables"] == [one, two] and part["figures"] == [figure]     # found inside the choice too
    html = visible(md.render([part], md.page_meta(art)))
    assert html.count("data-option=") == 2 and len(re.findall(r'data-option="1" hidden', html)) == 1
    assert 'data-option="0" hidden' not in html and html.count('class="pills switch"') == 1     # its figure needs the switch
    assert re.findall(r'type="radio" name="([^"]+)" value="0" checked>First', html)


def test_many_options_become_a_list(art):
    options = {f"variable {i}": [md.make_table(str(i), "x", [("A", "a", "text")], [])] for i in range(md.MAX_TABS + 1)}
    html = visible(md.render([md.make_section(4, "", [md.part("", md.choice("Predictor", options))])], md.page_meta(art)))
    assert html.count("<option") == md.MAX_TABS + 1 and 'type="radio"' not in html


def test_cells_can_link_and_warn(art):
    cells = [{"text": "Run <1>", "sort": 1, "href": "https://www.openstreetmap.org/way/1"},
             {"text": "0.2", "sort": 0.2, "status": "warning"},
             {"text": "2", "sort": 2, "links": [{"text": "w1", "href": "https://www.openstreetmap.org/way/1"},
                                                {"text": "w2", "href": "https://www.openstreetmap.org/way/2"}]}]
    one = md.make_table("T", "x", [(name, name, "text") for name in "abc"], [dict(zip("abc", cells))])
    html = visible(md.render([md.make_section(12, "", [md.part("", one)])], md.page_meta(art)))
    assert '<a href="https://www.openstreetmap.org/way/1" target="_blank" rel="noopener">Run &lt;1&gt;</a>' in html
    assert '<span class="warning">0.2</span>' in html
    assert re.search(r'way/1"[^>]*>w1</a>\s*<a href="https://www.openstreetmap.org/way/2"', html)


# ---------------------------------------------------------------- the hint to open the test sets

def opened(art):
    """A full run whose test sets were opened for the frozen candidates."""
    openings = [OPENING | {"candidates_md5": art["candidates"]["candidates_md5"]}]
    return changed(art, "candidates", openings=openings) | {"quick": False}


def test_every_hint_to_run_the_test_says_that_it_opens_the_test_sets(art, capsys):
    full = art | {"quick": False, "metrics": None}
    for name in SECTIONS:
        for text in re.findall(r"[^.]*--final-test[^.]*", shown(full, name)):
            assert "opens the test sets" in text, name
    assert "opens the test sets" in md.banners(of_others(passing(art)))[0]["text"]
    md.print_summary(full)
    [line] = [line for line in capsys.readouterr().out.splitlines() if line.startswith("not available: metrics.json")]
    assert "--final-test" in line and "opens the test sets" in line


def test_after_the_test_the_same_command_opens_nothing_more(art):
    html = shown(opened(art) | {"segments": None}, "stability")
    assert "--final-test" in html and "opens the test sets" not in html and "stored predictions" in html


def test_a_quick_run_opens_nothing(art):
    html = shown(art | {"metrics": None}, "test_results")
    assert "evaluate_models.py --quick" in html and "opens the test sets" not in html


# ---------------------------------------------------------------- the code behind the page, and figures without a title

def test_an_edit_of_any_module_the_page_uses_builds_it_again(art):
    tree = ast.parse(Path(md.__file__).read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    own = {f"{name}.py" for name in imported if (PACKAGE_DIR / f"{name}.py").exists()}
    assert "evaluate_models.py" in own and set(md.rules(art)["code_md5"]) == own | {"model_dashboard.py"}


def test_another_version_of_plotly_builds_the_page_again(art, monkeypatch):
    before = md.rules_hash(art)
    monkeypatch.setattr(md.plotly, "__version__", "0.0.1")
    assert md.rules_hash(art) != before


@pytest.mark.parametrize("meta", [None, {"test_set": "out"}])
def test_a_figure_without_a_title_is_reported_and_not_an_error(art, meta):
    bare = md.go.Figure(md.go.Scatter(x=[1]), layout={"meta": meta})
    sections = [{"title": "Extra", "intro": "", "figures": [bare], "tables": []}]
    assert "Extra" in visible(md.render(sections, md.page_meta(art)))
    [fail] = md.page_problems("<html></html>", sections)
    assert "Extra" in fail and "describe" in fail


# ---------------------------------------------------------------- the summary

def test_cards_show_the_results_of_both_test_sets(art):
    cards = section(art, "summary")["cards"]
    assert [card["model"] for card in cards] == MODELS
    for card in cards:
        assert [row["label"] for row in card["rows"]] == [md.METRICS[metric][0] for metric in mm.HEADLINE_METRICS]
        for metric, row in zip(mm.HEADLINE_METRICS, card["rows"]):
            for test_set in ("out", "in"):
                interval = art["metrics"]["intervals"][test_set][card["model"]][metric]
                assert row[test_set]["sort"] == art["metrics"]["overall"][test_set][card["model"]][metric]
                if interval["low"] is not None:
                    assert row[test_set]["detail"] == (f"{md.cell(interval['low'], md.METRICS[metric][1])['text']} to "
                                                       f"{md.cell(interval['high'], md.METRICS[metric][1])['text']}")
    text = shown(art, "summary")
    assert all(cell["text"] in text and cell["detail"] in text for card in cards for row in card["rows"]
               for cell in (row["out"], row["in"]))


def test_cards_say_that_the_test_is_still_to_come(art):
    assert shown(art | {"metrics": None}, "summary").count(">not evaluated yet<") == len(MODELS)
    assert "not evaluated yet" not in shown(art, "summary")


def test_cards_name_family_and_number_of_predictors(art):
    board = {row["family"]: row for row in art["development"]["leaderboard"]}
    for card, candidate in zip(section(art, "summary")["cards"], art["candidates"]["candidates"]):
        assert candidate["family"] in card["family"] and card["n_predictors"] == board[candidate["family"]]["n_predictors"]


@pytest.mark.parametrize("quick, words", [(True, "mean of 4 folds, repeat 1"), (False, "mean of 10 folds, repeats 2 and 3")])
def test_recommendation_names_the_basis_of_its_figures(art, quick, words):
    text = section(art | {"quick": quick}, "summary")["recommendation"]
    assert words in text and "slightly optimistic" in text


def test_recommendation_says_which_and_why(art):
    summary = section(art, "summary")
    recommended = [card["recommended"] for card in summary["cards"]]
    assert recommended == [slot == art["candidates"]["recommended"] for slot in (1, 2, 3)] + [False] * 3
    assert f"Candidate {art['candidates']['recommended']}" in summary["recommendation"]
    assert "standard error" in summary["recommendation"]


def passing(art):
    """Artifacts of a full run about which there is nothing to warn."""
    gates = {"checks": [check | {"passed": True, "message": ""} for check in art["development"]["gates"]["checks"]],
             "info": art["development"]["gates"]["info"]}
    return changed(art, "development", gates=gates) | {"quick": False}


OPENING = {"candidates_md5": "a", "opened_at": "2026-12-23T00:00:00+00:00", "completed_at": "2026-12-23T00:01:00+00:00"}


@pytest.mark.parametrize("name, change, words", [
    ("candidates", {"openings": [OPENING, OPENING]}, "2 times"),
    ("candidates", {"refreezes": [{"refrozen_at": "2026-12-23T00:00:00+00:00", "replaced_md5": "a", "replaced_frozen_at": "b"}]},
     "trained again"),
    ("metrics", {"candidates_md5": "another"}, "earlier freeze"),
    ("development", {"candidates_md5": "another"}, "do not belong together"),
    ("candidates", {"config_hash": "another"}, process_text.WORDS["settings_changed"]),
])
def test_banners_warn_about_the_test(art, name, change, words):
    good = passing(art)
    assert md.banners(good) == [] and md.banners(changed(good, "candidates", openings=[OPENING])) == []
    bad = md.drop_other_candidates(changed(good, name, **change))
    [banner] = md.banners(bad)
    assert words in banner["text"] and words in md.html.unescape(shown(bad, "summary"))


def test_banner_names_the_candidate_that_failed_a_gate(art):
    good = passing(art)
    gates = copy.deepcopy(good["development"]["gates"])
    gates["checks"][3] |= {"passed": False, "message": "possible leakage, review before trusting"}
    [banner] = md.banners(changed(good, "development", gates=gates))
    assert "Candidate 2" in banner["text"] and "possible leakage" in banner["text"]


def test_only_a_quick_run_is_called_a_smoke_test(art):
    assert "smoke test, not results" in shown(art, "summary")
    assert "smoke test" not in shown(passing(art), "summary")


# ---------------------------------------------------------------- results that do not belong together

RESULT_SECTIONS = ("summary", *SECTIONS[6:13])          # the sections that show results of the test sets


def test_results_of_other_candidates_are_no_results(art, capsys):
    """Sections 1 and 7 to 13 are those of a run without an evaluation, and each gap says why and what to run."""
    art = passing(art)
    old, never = of_others(art), art | dict.fromkeys(md.EVALUATION_FILES)
    run = md.command(old, "evaluate_models.py")
    assert all(old[name] is None for name in md.EVALUATION_FILES) and set(old["other_candidates"]) == set(md.EVALUATION_FILES)
    for name in RESULT_SECTIONS:
        found, empty = section(old, name), section(never, name)
        assert [t["title"] for t in found["tables"]] == [t["title"] for t in empty["tables"]], name
        assert len(found["figures"]) == len(empty["figures"]), name
        assert not [t for t in found["tables"] if t["test_set"]]
        assert not [f for f in found["figures"] if f.layout.meta.get("test_set")]
        assert len(gaps(found)) == len(gaps(empty)) > 0, name
        for text in gaps(found):
            assert "made for other candidates" in text and run in text, name
    assert not any("temperature" in t["title"] and "after" in t["title"] for t in section(old, "calibration")["tables"])
    for card in section(old, "summary")["cards"]:
        assert card["rows"] == [] and "belong to other candidates" in card["empty"] and run in card["empty"]
    assert "On resorts it never saw" not in shown(old, "summary")
    md.print_summary(old)
    printed = capsys.readouterr().out
    assert "made for other candidates" in printed and run in printed and "%" not in printed.partition("WARNING")[2]


def test_files_of_other_candidates_are_set_aside_when_they_are_read(built):
    data_dir, path = built
    for name, aside in (("metrics.json", md.EVALUATION_FILES), ("development.json", md.WITH_CANDIDATES)):
        file = path.with_name(name)
        before = file.read_text()
        file.write_text(json.dumps(json.loads(before) | {"candidates_md5": "other"}))
        art = md.load_artifacts(path.parent)
        assert {name for name in md.ARTIFACTS if art[name] is None} == set(aside) == set(art["other_candidates"])
        assert art["found"] == sorted(md.ARTIFACTS.values())                # they are there, so a new one builds the page again
        build(data_dir)
        assert md.BANNER_TITLES["results" if name == "metrics.json" else "training"] in visible(path.read_text(encoding="utf-8"))
        file.write_text(before)
    assert md.load_artifacts(path.parent)["other_candidates"] == {}
    assert md.drop_other_candidates(art) == art                                 # what was set aside stays so


@pytest.mark.parametrize("lost", ["vs_baselines", "candidates_md5"])
def test_outdated_results_of_other_candidates_are_theirs_all_the_same(built, lost):
    """After a refreeze metrics.json is that of the old candidates. When it also lacks what the page reads now, the segments and
    the largest misses must not stand under the present names. Without candidates_md5 nobody knows whose results they are."""
    data_dir, path = built
    metrics = json.loads(path.with_name("metrics.json").read_text())
    path.with_name("metrics.json").write_text(json.dumps({key: value for key, value in metrics.items() if key != lost}))
    for name in ("candidates.json", "development.json"):
        content = json.loads(path.with_name(name).read_text())
        path.with_name(name).write_text(json.dumps(content | {"candidates_md5": "of a newer training"}))
    art = md.load_artifacts(path.parent)
    assert {name for name in md.ARTIFACTS if art[name] is None} == set(md.EVALUATION_FILES) == set(art["other_candidates"])
    assert art["outdated"] == {}
    [banner] = [banner for banner in md.banners(art) if banner["title"] == md.BANNER_TITLES["results"]]
    assert ("made for other candidates" in banner["text"]) == (lost != "candidates_md5")
    assert ("no candidates_md5" in banner["text"]) == (lost == "candidates_md5")
    assert section(art, "stability")["figures"] == section(art, "errors")["figures"] == []
    build(data_dir)
    assert md.BANNER_TITLES["results"] in visible(path.read_text(encoding="utf-8"))


def lose_md5(file):
    """Take candidates_md5 out of a JSON file."""
    content = json.loads(file.read_text())
    del content["candidates_md5"]
    file.write_text(json.dumps(content))


@pytest.mark.parametrize("quick", [True, False])
@pytest.mark.parametrize("name, opened, aside, advice", [
    ("candidates.json", False, (*md.EVALUATION_FILES, *md.WITH_CANDIDATES), "run difficulty_model/train_models.py"),
    ("candidates.json", True, (*md.EVALUATION_FILES, *md.WITH_CANDIDATES), "restore what was there at the freeze"),
    ("development.json", False, md.WITH_CANDIDATES, "run difficulty_model/train_models.py")])
def test_files_that_do_not_say_whose_they_are_do_not_stop_the_page(built, capsys, name, opened, aside, advice, quick):
    """Without candidates_md5 nobody can tell what belongs together, so it counts as that of others, and the page says so."""
    data_dir, path = built
    folder, options = path.parent, ["--quick"]
    if not quick:                                               # the quick results in the place of a full run
        folder, options = data_dir / "model", []
        for file in path.parent.glob("*.*"):
            shutil.copy(file, folder / file.name)
    frozen = json.loads((folder / "candidates.json").read_text())
    openings = [OPENING | {"candidates_md5": frozen["candidates_md5"]}] if opened else []
    (folder / "candidates.json").write_text(json.dumps(frozen | {"openings": openings}))
    lose_md5(folder / name)
    art = md.load_artifacts(folder)
    assert {key for key in md.ARTIFACTS if art[key] is None} == set(aside) == set(art["other_candidates"])
    told = f"{name} has no candidates_md5"
    assert all(told in text and advice in text for text in art["other_candidates"].values())
    assert not any("--final-test" in text for text in art["other_candidates"].values())     # it could not test these models

    md.main(["--data-dir", str(data_dir), *options])
    html = md.html.unescape(visible((folder / md.OUTPUT_NAME).read_text(encoding="utf-8")))
    lost = name == "candidates.json"                            # then the test results are nobody's as well
    assert md.BANNER_TITLES["training"] in html and (md.BANNER_TITLES["results"] in html) == lost
    assert told in html and advice in html
    assert f"Models frozen {frozen['frozen_at'][:10]}" in html
    assert (frozen["candidates_md5"][:8] in html) == (not lost)
    if lost and not quick:
        assert ("nobody can tell for which candidates" if opened else "have not been opened yet") in html
    for section_name in RESULT_SECTIONS if lost else ("development", "candidates"):
        assert any(told in text for text in gaps(section(art, section_name))), section_name
    for card in section(art, "summary")["cards"] if lost else []:
        assert card["rows"] == [] and told in card["empty"] and advice in card["empty"]
    if opened:
        assert texts(table(section(art, "provenance"), "Openings of the test sets"), "Of the present candidates") == [md.DASH]

    capsys.readouterr()
    md.main(["--data-dir", str(data_dir), *options, "--report"])
    printed = capsys.readouterr().out
    assert f"WARNING: {md.BANNER_TITLES['training']}." in printed and told in printed and advice in printed


def test_a_3d_page_that_does_not_say_whose_it_is_is_announced(built):
    data_dir, path = built
    record = path.parent / md.VIEWER_RECORD
    record.parent.mkdir()
    record.write_text(json.dumps({"opened": False}))
    build(data_dir)
    html = visible(path.read_text(encoding="utf-8"))
    assert md.BANNER_TITLES["viewer"] in html and f"{md.VIEWER_RECORD} has no candidates_md5" in html
    frozen, shown_there = {"candidates_md5": "now", "openings": []}, {"candidates_md5": "now"}
    assert md.viewer_problem(frozen, {}, None, False).endswith("Run difficulty_model/resort_viewer.py again.")
    unknown = md.viewer_problem({"openings": []}, shown_there, None, False)     # that script needs the candidates too
    assert "candidates.json has no candidates_md5; run difficulty_model/train_models.py again." in unknown


def test_development_figures_of_another_training_stand_beside_no_candidate(art):
    """The new leaderboard may lack what the old candidates need, so what needs both says so instead of an error."""
    board = [row | {"valid": False, "rps": None} for row in art["development"]["leaderboard"]]
    mixed = of_another_training(changed(passing(art), "development", leaderboard=board, pair_diff=[], quick=False))
    [banner] = md.banners(mixed)
    assert banner["title"] == md.BANNER_TITLES["training"]
    for name in ("variables", "development", "candidates", "calibration", "stability", "provenance"):
        found = [text for text in gaps(section(mixed, name)) if "do not belong together" in text]
        assert found and all("run difficulty_model/train_models.py again" in text for text in found), name
    assert all(section(mixed, name) for name in SECTIONS)
    assert "Leaderboard" not in [t["title"] for t in section(mixed, "development")["tables"]]
    assert "do not belong together" in section(mixed, "development")["parts"][-1]["items"][0]["gap"]    # out-of-fold shares
    tested = of_another_training(passing(art), openings=[OPENING])["other_candidates"]["development"]
    assert "restore what was there at the freeze" in tested and "--refreeze" in tested


def test_a_quick_run_is_trained_again_with_quick(art):
    assert "run difficulty_model/train_models.py --quick again" in of_another_training(art)["other_candidates"]["development"]


def test_settings_that_changed_since_the_freeze_are_announced(art):
    """The page describes folds, search spaces and limits with the settings of today."""
    good = passing(art)
    facts = table(section(good, "provenance"), "Facts of this run")
    assert dict(zip(texts(facts, "What"), texts(facts, "Value")))["Settings of the test results (hash)"] == mc.config_hash()
    note = "worked out with other settings than those of the freeze"
    assert note not in shown(good, "provenance")
    assert note in step(section(changed(good, "metrics", config_hash="later"), "provenance"), "Where the numbers")["text"]
    [banner] = md.banners(changed(good, "candidates", config_hash="then"))
    assert banner["text"].startswith(process_text.WORDS["settings_changed"])
    assert "config_hash" in md.NEEDED_KEYS[""]


def test_a_dataset_that_changed_after_the_results_is_announced(built):
    """Every build of the dataset numbers the groups anew, so the names of today's groups are not those of the results."""
    data_dir, path = built
    before, file = md.load_artifacts(path.parent), data_dir / "model" / "difficulty_model_data.csv"
    title = md.BANNER_TITLES["data"]
    assert title not in [banner["title"] for banner in md.banners(before)]
    data = pd.read_csv(file, dtype=str, keep_default_na=False)
    data["group_id"] = data["group_id"].map(dict(zip(sorted(data["group_id"].unique()), sorted(data["group_id"].unique())[::-1])))
    data.to_csv(file, index=False)
    build(data_dir)
    assert title in visible(path.read_text(encoding="utf-8"))
    after = md.load_artifacts(path.parent)
    [banner] = [banner for banner in md.banners(after) if banner["title"] == title]
    assert "difficulty_model_data.csv" in banner["text"] and "train_models.py --quick" in banner["text"]
    group = after["metrics"]["largest_group_effect"]["group_id"]
    assert f"is {group}, with" in table(section(after, "stability"), "Results with and without")["how"]
    assert f"({group}), with" in table(section(before, "stability"), "Results with and without")["how"]
    resorts = section(with_resorts(after, {"Peak": 0.5, group: 0.6}), "stability")
    assert texts(table(resorts, "Accuracy of each resort", "out"), "Resort") == sorted(["Peak", group])
    named = with_resorts(with_resorts(after, {group: 0.5}), {group: 0.5}, "in")
    for name in SECTIONS:                                                       # nowhere on the page is a group given a name
        html = shown(named, name)
        assert "runs without a resort name" not in html.lower(), name
        assert "unnamed area near" not in html, name
    assert not set(texts(table(section(after, "data"), "Largest groups"), "Resort")) - {md.DASH}
    metrics = after["metrics"]["inputs"]["difficulty_model_data"]
    size, changed_at = after["signatures"]["difficulty_model_data.csv"]
    evaluated = changed(after, "metrics", inputs={"difficulty_model_data": metrics | {"size": size, "mtime_ns": changed_at}})
    assert title not in [banner["title"] for banner in md.banners(evaluated)]   # the evaluation has read the file as it is now
    assert title in [banner["title"] for banner in md.banners(evaluated | {"metrics": None})]


@pytest.mark.parametrize("quick, openings, first, way_out", [
    (True, [], "Run difficulty_model/evaluate_models.py --quick again", "run difficulty_model/train_models.py --quick again."),
    (False, [], "Run difficulty_model/evaluate_models.py without --final-test", "run difficulty_model/train_models.py again."),
    (False, [OPENING], "Run difficulty_model/evaluate_models.py --final-test again", "restore what was there at the freeze."),
    (False, [OPENING | {"completed_at": None}], "Run difficulty_model/evaluate_models.py without --final-test", "restore what"),
    (False, [OPENING | {"candidates_md5": "earlier"}], "Run difficulty_model/evaluate_models.py without --final-test",
     "restore what")])
def test_another_dataset_file_asks_for_the_mildest_step_first(quick, openings, first, way_out):
    """Often the file was only written again. Training again, or a second look at the test runs, is no answer to that."""
    frozen = {"candidates_md5": "a", "openings": openings}
    training = {"quick": quick, "inputs": {"difficulty_model_data": {"size": 5, "mtime_ns": 7}}}
    assert md.data_problem(frozen, training, None, [5, 7]) == "" == md.data_problem(frozen, training, None, None)
    text = md.data_problem(frozen, training, None, [5, 8])
    mild, only, strong = text.partition("Only if the modelled runs changed, ")
    assert first in mild and only and strong.startswith(way_out)
    assert "train_models.py" not in mild and "restore what" not in mild and "refreeze" not in mild
    assert ("--final-test again" in mild) == (first.endswith("--final-test again")) and "--final-test" not in strong
    if "--final-test again" in mild:                            # that opens nothing only while the predictions are there
        assert "does not open the test sets again" in mild and "If test_predictions.csv is missing, restore it first" in mild
    elif not quick:
        assert "opens nothing" in mild
    alone = md.data_problem(None, training, None, [5, 8])       # evaluate_models.py can't start without candidates.json
    assert "evaluate_models.py" not in alone and "Run difficulty_model/train_models.py" in alone


def test_the_first_step_after_another_dataset_file_is_the_right_one(built, capsys):
    """Tried on the quick run: the file written again needs an evaluation, and changed runs need a training."""
    data_dir, path = built
    file = data_dir / "model" / "difficulty_model_data.csv"

    def said():
        return md.dataset_text(md.load_artifacts(path.parent))

    assert said() == ""
    with file.open("a") as table_file:
        table_file.write("\n")                                 # another file with the same runs
    assert "evaluate_models.py --quick again" in said()
    ev.main(["--data-dir", str(data_dir), "--quick", "--jobs", "4"])
    assert said() == ""
    mc.read_table(file).assign(length_m=1.0).to_csv(file, index=False)
    assert "train_models.py --quick again" in said()
    with pytest.raises(SystemExit, match="modeling data changed .*; run train_models.py --quick again"):
        ev.main(["--data-dir", str(data_dir), "--quick", "--jobs", "4"])


# ---------------------------------------------------------------- the script of the page

class PageReader(HTMLParser):
    """Reads a page into its elements, as [name, attributes, children] with texts among the children, and its scripts."""

    def __init__(self, html):
        super().__init__()
        self.scripts, self.open = [], [["page", {}, []]]
        self.feed(html)
        assert len(self.open) == 1                              # every element was closed

    def handle_starttag(self, name, attributes):
        element = [name, {key: value or "" for key, value in attributes}, []]
        self.open[-1][2].append(element)
        if name not in ("meta", "br", "input"):                 # these have no end tag
            self.open.append(element)

    def handle_endtag(self, name):
        assert self.open.pop()[0] == name

    def handle_data(self, data):
        (self.scripts if self.open[-1][0] == "script" else self.open[-1][2]).append(data)


ELEMENTS = """
class Element extends Tag {             // one element of the page, with what the script of the dashboard asks of it
  constructor([name, attributes, children], parent) {
    super(attributes.id || name, name);
    Object.assign(this, { id: attributes.id, parentElement: parent, attributes, className: attributes.class || "",
      hidden: "hidden" in attributes, checked: "checked" in attributes, value: attributes.value || "" });
    for (const [key, value] of Object.entries(attributes)) if (key.startsWith("data-"))
      this.dataset[key.slice(5).replace(/-./g, two => two[1].toUpperCase())] = value;
    this.textContent = children.filter(child => typeof child === "string").join("");
    this.children = children.filter(Array.isArray).map(child => new Element(child, this)); }
  getAttribute(name) { return name in this.attributes ? this.attributes[name] : null; }
  get hash() { return this.attributes.href; }
  get offsetParent() {                  // null for an element that is hidden, or lies in one that is
    if (this.hidden || !this.parentElement) return this.hidden ? null : this;
    return this.parentElement.offsetParent && this.parentElement; }
  get within() { return this.children.flatMap(child => [child, ...child.within]); }
  is(part) {                            // whether one part of a selector is about this element: names, classes and attributes
    const bits = part.match(/[a-z]+|\\.[-\\w]+|\\[[^\\]]+\\]/g) || [];
    if (bits.join("") !== part) throw new Error("the stand-in does not know the selector " + part);
    return bits.every(bit => {
      if (bit[0] === ".") return this.className.split(" ").includes(bit.slice(1));
      if (bit[0] !== "[") return this.tagName === bit.toUpperCase();
      const [name, value] = bit.slice(1, -1).split("=");
      return name in this.attributes && (value === undefined || this.attributes[name] === JSON.parse(value)); }); }
  querySelectorAll(selector) {
    if (selector.startsWith(":scope > ")) return this.children.filter(child => child.is(selector.slice(9)));
    const parts = selector.split(" "), last = parts.pop();
    return this.within.filter(found => found.is(last) && parts.reduceRight((at, part) => {
      do at = at && at.parentElement; while (at && !at.is(part));
      return at; }, found)); }
  closest(selector) { return this.is(selector) ? this : this.parentElement && this.parentElement.closest(selector); }
}
const TREE = new Element(HTML, null), WATCHERS = [], ACTS = [];
document.getElementById = id => TREE.within.find(found => found.id === id) || null;
document.querySelectorAll = selector => TREE.querySelectorAll(selector);
globalThis.IntersectionObserver = class {
  constructor(tell) { Object.assign(this, { tell, watched: new Set() }); WATCHERS.push(this); }
  observe(found) { this.watched.add(found); } };
globalThis.ResizeObserver = class { observe() {} };
globalThis.Plotly = {                   // notes what plotly was told to do
  react(id) { ACTS.push("draw " + id); document.getElementById(id).className += " js-plotly-plot"; },
  newPlot(id) { ACTS.push("draw at once " + id); }, Plots: { resize: figure => ACTS.push("resize " + figure.id) } };
"""         # goes between the stand-in browser of test_resort_page.py and the scripts of the page; needs HTML
VISIT = """
const comes = (id, isIntersecting = true) => {       // the browser reports an element that comes near the screen or goes
  const target = document.getElementById(id);
  for (const { tell, watched } of WATCHERS) if (watched.has(target)) tell([{ target, isIntersecting }]); };
const acts = () => ACTS.splice(0);                  // what plotly was told since the last time
const inside = (id, selector) => document.getElementById(id).querySelectorAll(selector);
const seen = (id, selector, name) => inside(id, selector).filter(found => !found.hidden).map(found => found.dataset[name]);
const choose = (tag, value) => {                    // the reader picks a button or a line of a list
  Object.assign(tag, { checked: true, value });
  for (let at = tag; at; at = at.parentElement) if (at.onchange) at.onchange({ target: tag }); };
const sets = () => ["section-8", "section-9"].map(id => seen(id, "[data-test-set]", "testSet").join(" "));
const folds = () => ["section-8", "section-9"].map(id => {
  const button = document.getElementById(id + "-fold");
  return [button.getAttribute("aria-expanded"), button.textContent, document.getElementById(id + "-body").hidden].join(" "); });
"""


@pytest.fixture
def visit(tmp_path):
    """What a visit to a made-up page of two sections notes: a function of the visit, a script that ends with a list."""
    browser = pytest.importorskip("test_resort_page")           # it uses this module, so it can't be asked for at the top
    if not Path(browser.JSC).exists():
        pytest.skip("needs the JavaScript engine of macOS")

    def drawing(name, test_set=None):
        return md.describe(md.go.Figure(md.go.Scatter(x=[1], y=[1])), name, "x", 300, test_set)

    def small(name, test_set=None):
        return md.make_table(name, "x", [("Run", "run", "text")], [{"run": "Lower Bowl"}], test_set)

    of_sets = [build(name, name) for build in (drawing, small) for name in ("out", "in")]
    few = md.choice("Metric", {name: [drawing(name)] for name in "abc"})
    many = md.choice("Predictor", {f"p{i}": [small(f"p{i}")] for i in range(md.MAX_TABS + 1)})
    html = md.render([md.make_section(8, "x", [md.part("Sets", *of_sets), md.part("Choices", few, many)]),
                      md.make_section(9, "x", [md.part("Sets", *[small(name, name) for name in ("out", "in")])])],
                     {"rules_hash": "x", "title": "Made up", "subtitle": "x", "freeze": "x"})
    read = PageReader(html)
    [library] = [script for script in read.scripts if len(script) > 1e6]        # plotly.js, for which there is a stand-in
    scripts = [script for script in read.scripts if script is not library]

    def run(code):
        before = "\n".join([
            "const IDS=[],HIDDEN=[],HASH='',FILES={};", browser.BROWSER, f"const HTML={json.dumps(read.open[0])};", ELEMENTS,
            *scripts, "told_all.fire('DOMContentLoaded');", VISIT])
        return browser.run_js(tmp_path, f"print(JSON.stringify({code}));", before)

    return run


def test_a_figure_is_drawn_when_it_comes_near_the_screen(visit):
    got = visit("""[acts(),(comes("figure-1",false),acts()),(comes("figure-1"),acts()),(comes("figure-1"),acts()),
                    (comes("figure-2"),acts()),(document.getElementById("theme").onclick(),acts())]""")
    assert got == [[], [], ["draw figure-1"], [], ["draw figure-2"], ["draw figure-1", "draw figure-2"]]


def test_the_switch_shows_the_blocks_of_its_test_set(visit):
    got = visit("""[sets(),(comes("figure-1"),acts()),
                    (choose(inside("section-8",".switch input")[1],"in"),sets()),(comes("figure-2"),acts()),
                    (choose(inside("section-8",".switch input")[0],"out"),sets()),acts(),
                    (choose(inside("section-9",".switch input")[1],"in"),sets())]""")
    assert got == [["out out", "out"], ["draw figure-1"], ["in in", "out"], ["draw figure-2"],
                   ["out out", "out"], ["resize figure-1"],         # it was hidden, and the window may have changed since
                   ["out out", "in"]]


def test_a_choice_shows_one_option(visit):
    got = visit("""["fieldset input","select"].map(kind=>{
        const tag=inside("section-8",kind).filter(found=>found.closest(".chooser"))[kind==="select"?0:2];
        const all=()=>inside("section-8",".choice").map(box=>box.children.filter(found=>found.dataset.option&&!found.hidden)
          .map(found=>found.dataset.option).join(" "));
        return [all(),(choose(tag,"2"),all())]; })""")
    assert got == [[["0", "0"], ["2", "0"]], [["2", "0"], ["2", "2"]]]      # the buttons, then the list to pick from


def test_a_section_unfolds_when_it_is_picked_from_the_list(visit):
    got = visit("""[folds(),(document.getElementById("section-9-fold").onclick(),folds()),
                    (document.querySelectorAll("nav a").filter(link=>link.hash==="#section-9")[0].onclick(),folds()),
                    (document.querySelectorAll("nav a").filter(link=>link.hash==="#section-8")[0].onclick(),folds())]""")
    as_built = ["true Collapse false"] * 2
    assert got == [as_built, ["true Collapse false", "false Expand true"], as_built, as_built]


# ---------------------------------------------------------------- data and target

def test_funnel_has_one_line_per_rule_and_the_review_file(art):
    funnel = art["cleaning"]["funnel"]
    rules = table(section(art, "data"), "Cleaning rules")
    assert [c["sort"] for c in column(rules, "Rule")] == [step["rule"] for step in funnel]
    assert [c["sort"] for c in column(rules, "Runs left")] == [step["n_left"] for step in funnel]
    assert any("expert" not in step["n_by_class"] for step in funnel)       # the file leaves out the labels a rule never met
    assert [c["text"] for c in column(rules, "Expert")] == [str(step["n_by_class"].get("expert", 0)) for step in funnel]
    assert "difficulty_cleaning_review.html" in shown(art, "data")


def test_dropped_runs_are_drawn_by_rule(art):
    funnel = copy.deepcopy(art["cleaning"]["funnel"])
    funnel[6] |= {"n": 40, "n_by_class": {"easy": 40}}
    titles = [fig.layout.meta["title"] for fig in section(changed(art, "cleaning", funnel=funnel), "data")["figures"]]
    assert any(title.startswith("Runs set aside") for title in titles)


def test_chart_of_the_rules_has_short_labels_and_the_rule_in_the_hover(art):
    funnel = copy.deepcopy(art["cleaning"]["funnel"])
    funnel[10] |= {"n": 40, "n_by_class": {"easy": 40}}
    chart = figure(section(changed(art, "cleaning", funnel=funnel), "data"), "Runs set aside")
    [bars] = chart.data
    assert "R11" in bars.y and all(re.fullmatch(r"R\d\d", label) for label in bars.y)
    assert funnel[10]["what"] in str(bars.customdata[list(bars.y).index("R11")])


def test_labels_of_the_rules_leave_the_bars_their_room(art):
    """At most 40% of the narrowest chart (640 pixels) goes to the labels, and no label is cut: the margin grows with them."""
    funnel = [step | {"action": "drop", "n": 40, "n_by_class": {"easy": 40}} for step in art["cleaning"]["funnel"]]
    chart = figure(section(changed(art, "cleaning", funnel=funnel), "data"), "Runs set aside")
    [bars] = chart.data
    assert list(bars.y) == [step["rule"] for step in funnel] and [texts[0] for texts in bars.customdata] == [
        step["what"] for step in funnel]
    assert "min-width: 640px" in md.PAGE and max(len(label) for label in bars.y) * 7 <= 0.4 * 640      # 7 pixels per letter
    assert chart.layout.template.layout.yaxis.automargin


def test_runs_with_an_unknown_rating_are_counted(art):
    funnel = copy.deepcopy(art["cleaning"]["funnel"])
    funnel[3] |= {"n": 7, "n_by_class": {"unknown": 7}}
    rules = table(section(changed(art, "cleaning", funnel=funnel), "data"), "Cleaning rules")
    assert texts(rules, "Unknown")[3] == "7" and texts(rules, "Unknown")[2] == "0"


def test_texts_on_target_and_groups_are_true(art):
    dev = art["model_data"].query("status == 'model' and split == 'dev' and y == 0")
    medians = dev.groupby("y6")["slope_p90_deg"].median()
    target = step(section(art, "data"), "The target")["text"]
    assert "gentler" in target and "within the range" not in target
    assert all(f"{median:.1f}" in target for median in medians)
    unknown = step(section(art | {"model_data": None}, "data"), "The target")["text"]
    assert "Novice runs join the easy ones." in unknown and "gentler" not in unknown
    assert "but for the in-resort test" in step(section(art, "data"), "Groups of runs")["text"]


@pytest.mark.parametrize("factor, words", [(1, "gentler"), (None, "about as steep"), (3, "steeper")])
def test_novice_runs_are_called_what_their_steepness_shows(art, factor, words):
    data = art["model_data"].copy()
    novice, easy = (data["y6"] == level for level in (0, 1))
    if factor is None:                              # the same steepness for both, up to what the page prints
        data.loc[novice | easy, "slope_p90_deg"] = 12.3
        data.loc[novice, "slope_p90_deg"] = 12.31
    else:
        data.loc[novice, "slope_p90_deg"] *= factor
    target = step(section(art | {"model_data": data}, "data"), "The target")["text"]
    assert [word for word in ("gentler", "about as steep", "steeper") if word in target] == [words]
    alone = step(section(art | {"model_data": data[~novice]}, "data"), "The target")["text"]
    assert "Novice runs join the easy ones." in alone and "degrees" not in alone            # nothing to compare


def test_distances_and_counts_come_from_the_settings(art, monkeypatch):
    for name, value in (("GROUP_LINK_M", 3500), ("NAME_LINK_M", 41_000), ("TOP_SETTINGS", 17)):
        monkeypatch.setattr(mc, name, value)
    groups = step(section(art, "data"), "Groups of runs")["text"]
    assert "within 3.5 km of each other" in groups and "within 41 km" in groups
    development = section(art, "development")
    assert "for the 17 best of a family" in table(development, "Settings tried")["how"]
    assert "The 17 with the lowest RPS" in step(development, "The choice")["points"][0]
    assert "the last choice among 17 settings" in step(development, "Leaderboard")["text"]
    assert "folds of repeat 1" in table(development, "Settings tried")["how"]


def test_raw_labels_lead_to_their_class(art):
    labels = table(section(art, "data"), "From OSM rating to class")
    found = dict(zip((c["text"] for c in column(labels, "Rating in OSM")), (c["text"] for c in column(labels, "Class"))))
    assert found["novice"] == found["easy"] == "easy" and found["extreme"] == found["expert"] == "expert"
    assert found["freeride"] == found["(no label)"] == "none"
    assert sum(c["sort"] for c in column(labels, "Runs")) == sum(art["dataset"]["rows_by_raw_label"].values())


def test_class_shares_cover_every_split_and_fold(art):
    shares = table(section(art, "data"), "Class shares")
    assert len(shares["rows"]) == 3 + 3 * mc.N_FOLDS
    assert column(shares, "Easy")[1]["sort"] == art["cleaning"]["splits"]["class_shares"]["test"]["easy"]


def test_the_table_of_the_folds_says_which_runs_its_first_line_leaves_out(art):
    """A group without a run line to model is in no fold of the draw of the test set."""
    folds = table(section(art, "data"), "Seeds and fold sizes")
    assert "a group without one is in none of its folds" in folds["how"] and folds["note"] == ""
    splits = copy.deepcopy(art["cleaning"]["splits"])
    splits["fold_sizes"]["test"][2] -= 17
    folds = table(section(changed(art, "cleaning", splits=splits), "data"), "Seeds and fold sizes")
    total = sum(splits["rows_by_split"].values())
    assert folds["note"] == (f"The first line adds up to {total - 17:,} of the {total:,} runs. The other 17 are in groups "
                             "without a run line to model, and all of them are for development.")
    assert sum(cell["sort"] for cell in folds["rows"][0]["cells"][2:]) == total - 17


def test_groups_on_the_map_are_those_of_the_modelled_runs(art):
    where = figure(section(art, "data"), "Where")
    modelled = art["model_data"][art["model_data"]["status"] == "model"]
    assert sum(len(trace.x) for trace in where.data) == modelled["group_id"].nunique()
    drawn = {trace.name: len(trace.x) for trace in where.data}
    assert drawn["Out-of-resort test groups"] == modelled[modelled["split"] == "test"]["group_id"].nunique() > 0


# ---------------------------------------------------------------- model development

@pytest.mark.parametrize("quick, words", [(True, "mean of 4 folds, repeat 1"), (False, "mean of 10 folds, repeats 2 and 3")])
def test_development_figures_say_what_they_are(art, quick, words):
    html = shown(art | {"quick": quick}, "development")
    assert words in html and "slightly optimistic" in html
    assert "spread between folds, not used for choosing" in html and "not a benchmark" in html


@pytest.mark.parametrize("quick, words", [(True, "mean of 4 folds, repeat 1"), (False, "mean of 10 folds, repeats 2 and 3")])
@pytest.mark.parametrize("title", ["Paired differences", "How each candidate met", "Gates before", "Overfitting and spread"])
def test_figures_taken_from_the_leaderboard_name_its_folds(art, title, quick, words):
    assert words in table(section(art | {"quick": quick}, "development"), title)["how"]


@pytest.mark.parametrize("quick, words", [(True, "mean of 4 folds, repeat 1"), (False, "mean of 5 folds, repeat 2")])
def test_learning_curves_name_the_repeat_they_are_scored_on(art, quick, words):
    development = section(art | {"quick": quick}, "development")
    chart = figure(development, "Learning curves").layout.meta
    assert words in chart["title"] + chart["how"] and words in table(development, "Learning curves")["how"]


def test_the_leaderboard_explains_why_the_learning_curves_differ(art):
    """A full run scores them on one repeat of the two. In a quick run both use the same folds, so nothing differs."""
    texts = {quick: next(step["text"] for step in section(art | {"quick": quick}, "development")["parts"]
                         if step["heading"].startswith("Leaderboard")) for quick in (True, False)}
    assert "learning curves" in texts[False] and "mean of 5 folds, repeat 2" in texts[False]
    assert "all held-out runs of repeat 2 together" in texts[False] and "all held-out runs of repeat 1 together" in texts[True]
    assert "learning curves" not in texts[True]
    curves, board = art["development"]["learning_curves"], {row["family"]: row for row in art["development"]["leaderboard"]}
    whole = [row for row in curves if row["share"] == 1]
    assert whole and all(row["rps"] == pytest.approx(board[row["family"]]["rps"]) for row in whole)


def test_leaderboard_lists_every_family_and_baseline(art):
    board = table(section(art, "development"), "Leaderboard")
    assert [c["sort"] for c in column(board, "RPS")] == [row["rps"] for row in art["development"]["leaderboard"]]


def test_a_family_without_a_valid_setting_shows_why(art):
    rows = copy.deepcopy(art["development"]["leaderboard"])
    rows[-1] |= {"valid": False, "setting_id": None, "note": "every setting failed in at least one fold of the tuning",
                 **dict.fromkeys(("rps", "rps_sd", "log_loss", "ar", "ar_sd", "accuracy", "rmse_score", "train_ar", "fit_seconds",
                                  "not_converged"))}
    html = shown(changed(art, "development", leaderboard=rows), "development")
    assert "every setting failed" in html and "None" not in html


def test_the_chosen_setting_of_each_family_is_marked(art):
    tried = table(section(art, "development"), "Settings tried")
    marked = {row["cells"][1]["sort"] for row in tried["rows"] if row["mark"]}
    tuned = set(mc.SEARCH_BUDGETS)
    assert marked == {row["setting_id"] for row in art["development"]["leaderboard"] if row["family"] in tuned}
    assert len(tried["rows"]) == art["cv_results"].query("stage == 'tune'")["setting_id"].nunique()


def test_tables_of_the_choice_show_what_was_saved(art):
    development, stored = section(art, "development"), art["candidates"]["candidates"]
    chosen = table(development, "How each candidate met")
    assert texts(chosen, "Why") == [c["reason"] for c in stored]
    assert texts(chosen, "Settings") == [md.params_text(c["params"]) for c in stored]
    assert [bool(row["mark"]) for row in chosen["rows"]] == [c["slot"] == art["candidates"]["recommended"] for c in stored]
    gates, checks = table(development, "Gates before"), art["development"]["gates"]["checks"]
    assert [c["sort"] for c in column(gates, "Value")] == [check["value"] for check in checks]
    assert [c["sort"] for c in column(gates, "Limit")] == [check["limit"] for check in checks]
    assert texts(gates, "Result") == ["passed" if check["passed"] else "failed" for check in checks]
    assert [c["status"] for c in column(gates, "Result")] == ["good" if check["passed"] else "critical" for check in checks]


def test_leaderboard_points_to_the_sections_with_other_figures(art):
    text = step(section(art | {"quick": False}, "development"), "Leaderboard")["text"]
    assert "section 9" in text and "section 11" in text and "whole trails" in text


def test_every_pair_of_families_is_compared_once(art):
    pairs = table(section(art, "development"), "Paired differences")
    n = len(art["development"]["leaderboard"])
    assert len(pairs["rows"]) == n * (n - 1) // 2
    first, stored = pairs["rows"][0]["cells"], art["development"]["leaderboard"]
    [expected] = [p["diff"] for p in art["development"]["pair_diff"]
                  if (p["a"], p["b"]) == (stored[1]["family"], stored[0]["family"])]
    assert first[2]["sort"] == expected and expected >= 0                   # the worse of the two less the better


# ---------------------------------------------------------------- test results

def test_everything_about_one_test_set_hangs_on_the_switch(art):
    results = section(art, "test_results")
    by_set = {test_set: [item for item in ([f.layout.meta for f in results["figures"]] + results["tables"])
                         if item.get("test_set") == test_set] for test_set in ("out", "in")}
    assert len(by_set["out"]) == len(by_set["in"]) > 5
    without = [t["title"] for t in results["tables"] if not t.get("test_set")]
    assert len(without) == 1 and "side by side" in without[0]
    html = shown(art, "test_results")
    assert html.count('data-test-set="out"') == html.count('data-test-set="in"') == len(by_set["out"])
    assert len(re.findall(r'data-test-set="in" hidden', html)) == len(by_set["in"])
    assert 'data-test-set="out" hidden' not in html
    assert html.count('type="radio"') == 2 and 'type="radio"' not in shown(art, "development")


def test_plain_sections_are_enough_for_render(art):
    """The four keys of the interface: later sections need no more."""
    figure = section(art, "test_results")["figures"][0]
    html = visible(md.render([{"title": "Extra", "intro": "Some text", "figures": [figure], "tables": []}], md.page_meta(art)))
    assert "Extra" in html and "Some text" in html and html.count('data-test-set="out"') == 1


def test_metric_table_holds_every_metric_of_every_model(art):
    results = section(art, "test_results")
    for test_set in ("out", "in"):
        full = table(results, "All metrics", test_set)
        assert len(full["rows"]) == len(mm.METRIC_KEYS) == len(md.METRICS)
        labels = [row["cells"][0]["text"] for row in full["rows"]]
        accuracy = full["rows"][labels.index("Accuracy")]["cells"]
        assert [c["sort"] for c in accuracy[1:-1]] == [art["metrics"]["overall"][test_set][m]["accuracy"] for m in MODELS]


def test_confusion_shares_add_up_to_one_per_rated_class(art):
    heat = figure(section(art, "test_results"), "Confusion", "out")
    cells = [trace for trace in heat.data if trace.type == "heatmap"]
    assert len(cells) == len(MODELS)
    for trace, model in zip(cells, MODELS):
        counts = np.array(art["metrics"]["confusion"]["out"][model])
        order = [list(trace.y).index(name) for name in mc.CLASS_NAMES]
        assert np.allclose(np.array(trace.z, dtype=float)[order], counts / counts.sum(axis=1, keepdims=True), atol=1e-3)


def test_confusion_of_the_in_resort_test_is_its_own(art):
    results, stored = section(art, "test_results"), art["metrics"]["confusion"]
    assert stored["in"] != stored["out"]
    cells = [trace for trace in figure(results, "Confusion", "in").data if trace.type == "heatmap"]
    for trace, model in zip(cells, MODELS):
        assert np.array(trace.customdata).tolist() == stored["in"][model]
    for test_set in ("out", "in"):
        runs = table(results, "Confusion", test_set)
        rows = [[cell["sort"] for cell in row["cells"][2:]] for row in runs["rows"]]
        assert rows == [counts for model in MODELS for counts in stored[test_set][model]]


@pytest.mark.parametrize("test_set", ["out", "in"])
def test_tables_of_curves_classes_and_tenths_show_what_was_saved(art, test_set):
    results, metrics = section(art, "test_results"), art["metrics"]
    curves = table(results, "Accuracy ratio and KS", test_set)
    for label, key in (("Accuracy ratio, harder than advanced", "ar_threshold_2"), ("KS, harder than easy", "ks_0")):
        assert [c["sort"] for c in column(curves, label)] == [metrics["overall"][test_set][m][key] for m in MODELS]
    classes, stored = table(results, "Precision", test_set), metrics["per_class"][test_set]
    for label, key in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("Runs", "support")):
        assert [c["sort"] for c in column(classes, label)] == [row[key] for m in MODELS for row in stored[m]]
    tenths, stored = table(results, "Score deciles", test_set), metrics["deciles"][test_set]
    for label, key in (("Mean score", "mean_score"), ("Mean rated class", "mean_true_class"), ("Rated expert", "share_3")):
        assert [c["sort"] for c in column(tenths, label)] == [row[key] for m in MODELS for row in stored[m]["rows"]]
    assert all((md.model_name(art, m) in tenths["note"]) == stored[m]["monotone"] for m in MODELS)


def test_a_class_without_test_runs_leaves_its_row_empty(art):
    confusion = copy.deepcopy(art["metrics"]["confusion"])
    confusion["out"]["candidate_1"][3] = [0, 0, 0, 0]
    results = section(changed(art, "metrics", confusion=confusion), "test_results")
    assert not any(md.has_nan(fig) for fig in results["figures"])


def test_score_distributions_are_shares_of_each_class(art):
    fig = figure(section(art, "test_results"), "Expected score", "out")
    assert len(fig.data) == 3 * len(mc.CLASS_NAMES)
    assert all(sum(trace.y) == pytest.approx(1, abs=0.01) for trace in fig.data)


def test_side_by_side_table_is_in_less_out(art):
    both = table(section(art, "test_results"), "The two test sets side by side")
    models, metrics = (column(both, name) for name in ("Model", "Metric"))
    at = next(i for i, (m, k) in enumerate(zip(models, metrics)) if m["model"] == "candidate_1" and k["text"] == "Accuracy")
    stored = art["metrics"]["in_vs_out"]["candidate_1"]["accuracy"]
    assert column(both, "Difference")[at]["sort"] == stored["diff"] == pytest.approx(stored["in"] - stored["out"])
    assert stored["in"] != stored["out"]
    assert [column(both, name)[at]["sort"] for name in ("Out-of-resort", "In-resort")] == [stored["out"], stored["in"]]


def test_notes_of_the_results_are_shown(art):
    assert "scores slightly under 0" in shown(art, "test_results")


# ---------------------------------------------------------------- the official rating: same, harder, easier

def test_match_rows_equal_the_stored_metrics(art):
    rows = md.match_rows(art)
    assert [(r["model"], r["runs"]) for r in rows] == [(m, s) for m in MODELS for s in ("out", "in", "dev")]
    for row in rows:
        assert row["same"] + row["harder"] + row["easier"] == pytest.approx(1)
        assert row["same"] <= row["within_one"] <= row["within_two"] <= 1
        if row["runs"] != "dev":
            stored = art["metrics"]["overall"][row["runs"]][row["model"]]
            assert [row[k] for k in SHARES.values()] == pytest.approx(
                [stored[k] for k in ("accuracy", "over_rate", "under_rate", "within_one", "within_two", "n")])
            intervals = art["metrics"]["intervals"][row["runs"]][row["model"]]
            assert (row["same_interval"], row["within_one_interval"]) == (intervals["accuracy"], intervals["within_one"])
        else:
            assert row["same_interval"] is None and row["within_one_interval"] is None


def test_development_shares_are_out_of_fold(art):
    own = art["oof"][art["oof"]["model"] == "candidate_3"]
    row = next(r for r in md.match_rows(art) if (r["model"], r["runs"]) == ("candidate_3", "dev"))
    assert row["n"] == len(own)
    assert row["same"] == pytest.approx((own[["p0", "p1", "p2", "p3"]].to_numpy().argmax(axis=1) == own["y"]).mean())


def test_figures_of_the_runs_a_model_was_fitted_on_are_never_shown(art):
    other = changed(art, "development", train_metrics={model: dict.fromkeys(mm.METRIC_KEYS, 0.12345) for model in MODELS})
    names, meta = ("summary", "development", "test_results"), md.page_meta(art)      # one meta: it holds the minute of building
    before, after = (visible(md.render([section(one, name) for name in names], meta)) for one in (art, other))
    assert after == before


def test_before_the_final_test_only_development_shares_are_shown(art):
    closed = art | {"metrics": None}
    assert {r["runs"] for r in md.match_rows(closed)} == {r["runs"] for r in md.match_by_class(closed)} == {"dev"}
    for name, title in (("summary", "How often the models give the official rating"),
                        ("test_results", "Same, harder and easier")):
        html = shown(closed, name)
        assert html.count("not available") == 1 and title not in [t["title"] for t in section(closed, name)["tables"]]
    assert table(section(closed, "development"), "Development runs")["rows"]
    assert {r["runs"] for r in md.match_rows(art | {"oof": None})} == {"out", "in"}


def test_results_of_other_candidates_are_not_counted(art):
    old = of_others(art)
    problem = old["other_candidates"]["metrics"]
    assert problem in shown(old, "summary") and problem in shown(old, "test_results")
    assert {r["runs"] for r in md.match_rows(old)} == {"dev"} and md.results_problem(art["candidates"], art["metrics"]) == ""
    assert md.results_problem(None, art["metrics"]) == md.results_problem(art["candidates"], None) == ""


def test_shares_by_class_respect_the_ends_of_the_scale(art):
    rows = md.match_by_class(art)
    assert all(r["easier"] == 0 for r in rows if r["class"] == 0 and r["n"])
    assert all(r["harder"] == 0 for r in rows if r["class"] == 3 and r["n"])


def test_shares_by_class_are_those_of_the_confusion_matrix(art):
    rows, stored = md.match_by_class(art), art["metrics"]["confusion"]
    assert [(r["model"], r["runs"], r["class"]) for r in rows] == [
        (m, s, k) for m in MODELS for s in ("out", "in", "dev") for k in range(4)]
    for test_set in ("out", "in"):
        for row in (r for r in rows if r["runs"] == test_set):
            own = stored[test_set][row["model"]][row["class"]]
            assert row["n"] == sum(own) and row["same"] == pytest.approx(own[row["class"]] / sum(own))
        direction = table(section(art, "errors"), "Rated easier or harder", test_set)
        by_class = [row["cells"] for row in direction["rows"] if row["cells"][1]["text"] != "All ratings"]
        assert [[c["sort"] for c in cells[3:]] for cells in by_class] == [
            pytest.approx([r[k] for k in ("easier", "same", "harder", "within_one", "within_two")])
            for r in rows if r["runs"] == test_set]


def test_the_direction_of_the_misses_comes_from_the_shared_shares(art, monkeypatch):
    for test_set in ("out", "in"):
        rows = md.direction_rows(art, test_set)
        assert [(row["model"], row["k"]) for row in rows] == [(m, k) for m in MODELS for k in range(-1, 4)]
        for row in rows:                                        # the same numbers as counted by hand, to the last digit
            counts = np.array(art["metrics"]["confusion"][test_set][row["model"]])
            own = counts if row["k"] < 0 else np.where(np.arange(4)[:, None] == row["k"], counts, 0)
            assert row["n"] == own.sum() and (row["easier"], row["right"], row["harder"]) == (
                np.tril(own, -1).sum() / own.sum(), np.trace(own) / own.sum(), np.triu(own, 1).sum() / own.sum())
    made_up = {"n": 10, "same": 0.5, "harder": 0.3, "easier": 0.2, "within_one": 0.9, "within_two": 1.0}
    monkeypatch.setattr(md.mm, "match_shares", lambda counts: made_up)
    assert {(row["n"], row["easier"], row["right"], row["harder"]) for row in md.direction_rows(art, "out")} == {
        (10, 0.2, 0.5, 0.3)}


def test_a_class_without_runs_has_dashes_and_no_shares(art):
    confusion = copy.deepcopy(art["metrics"]["confusion"])
    confusion["out"]["candidate_1"][3] = [0, 0, 0, 0]
    direction = table(section(changed(art, "metrics", confusion=confusion), "errors"), "Rated easier or harder", "out")
    [cells] = [row["cells"] for row in direction["rows"]
               if row["cells"][0]["text"] == md.model_name(art, "candidate_1") and row["cells"][1]["text"] == "Expert"]
    assert [cell["text"] for cell in cells[2:]] == ["0"] + [md.DASH] * 5


@pytest.mark.parametrize("name, title, runs, test_set", [
    ("summary", "How often the models give the official rating", ("out", "in"), None),
    ("development", "Development runs", ("dev",), None),
    ("test_results", "Same, harder and easier", ("out",), "out"), ("test_results", "Same, harder and easier", ("in",), "in")])
def test_every_cell_of_the_tables_is_what_was_counted(art, name, title, runs, test_set):
    answer = table(section(art, name), title, test_set)
    rows = [r for r in md.match_rows(art) if r["runs"] in runs]
    assert [cell["text"] for cell in column(answer, "Model")] == [md.model_name(art, r["model"]) for r in rows]
    for label, key in SHARES.items():
        assert [cell["sort"] for cell in column(answer, label)] == pytest.approx([r[key] for r in rows]), label
        assert all(cell["text"].endswith("%") for cell in column(answer, label)) == (key != "n")
    off = [round(r["n"] * (1 - r["within_two"])) for r in rows]
    assert [cell["detail"] for cell in column(answer, "Within 2")] == [f"3 classes off: {n}" for n in off]


def test_the_summary_names_the_test_runs_of_each_line(art):
    answer = table(section(art, "summary"), "How often the models give the official rating")
    assert [c["label"] for c in answer["columns"]] == ["Model", "Test runs", *SHARES]
    assert texts(answer, "Test runs") == ["Out-of-resort", "In-resort"] * len(MODELS)
    assert "Section 8 has the intervals of Same rating and Within 1; the other shares have none." in answer["how"]


def test_only_same_and_within_one_have_intervals(art):
    for test_set in ("out", "in"):
        answer = table(section(art, "test_results"), "Same, harder and easier", test_set)
        for label, metric in (("Same rating", "accuracy"), ("Within 1", "within_one")):
            stored = [art["metrics"]["intervals"][test_set][m][metric] for m in MODELS]
            assert [cell["detail"] for cell in column(answer, label)] == [
                "" if ends["low"] is None else f"{ends['low']:.1%} to {ends['high']:.1%}" for ends in stored]
        assert not [cell for label in ("Rated harder", "Rated easier") for cell in column(answer, label) if cell.get("detail")]
    answer = table(section(art, "development"), "Development runs")
    assert not [cell for label in ("Same rating", "Within 1") for cell in column(answer, label) if cell.get("detail")]
    for name, words in (("test_results", "The other columns have none"), ("development", "Development runs have no intervals"),
                        ("errors", "Rated easier, Rated harder and Within 2 have none")):
        assert words in shown(art, name)


@pytest.mark.parametrize("name", ["summary", "development", "test_results"])
def test_each_section_answers_in_plain_words(art, name):
    html = shown(art, name)
    assert all(words in html for words in SHARES) and md.MATCH_NOTE in html
    assert "rating in OpenStreetMap" in html and "novice counts as easy" in html and "extreme as expert" in html


def test_the_summary_answers_with_one_sentence_per_candidate(art):
    html = shown(art, "summary")
    for slot, model in enumerate(CANDIDATES, start=1):
        row = pick(md.match_rows(art), model=model, runs="out")
        assert (f"On resorts it never saw, candidate {slot} gives {row['same']:.0%} of runs their official rating, "
                f"{row['harder']:.0%} a harder one and {row['easier']:.0%} an easier one.") in html


def test_the_summary_says_how_many_runs_are_areas(art):
    counts = {"dev": {"line": 18_000, "area": 1_234}, "test": {"line": 5_000, "area": 321}, "test_in": {"line": 3_000, "area": 45}}
    splits = art["cleaning"]["splits"] | {"rows_by_mapped_as": counts}
    full = changed(art, "cleaning", splits=splits) | {"quick": False}
    intro = section(full, "summary")["intro"]
    assert ("Run areas are 1,234 of the 19,234 development runs, 321 of the 5,321 out-of-resort test runs and 45 of the 3,045 "
            "in-resort test runs.") in intro
    assert "lines and areas together" in intro and "section 11" in intro and "full split" not in intro
    assert "full split" in section(full | {"quick": True}, "summary")["intro"]          # a quick run uses other runs
    own = art["cleaning"]["splits"]["rows_by_mapped_as"]["test"]
    assert f"{own['area']:,} of the {own['line'] + own['area']:,} out-of-resort test runs" in section(art, "summary")["intro"]
    for unknown in (art | {"cleaning": None}, changed(art, "cleaning", splits={})):
        assert "Run areas" not in section(unknown, "summary")["intro"]


def test_shares_of_development_runs_are_called_optimistic(art):
    assert ("Development runs, predicted by models that did not see their resort (out-of-fold). Slightly optimistic; only the "
            "test results are quoted as performance.") in shown(art, "development")


@pytest.mark.parametrize("quick, words", [
    (False, "all held-out runs of repeat 2 together, so they can differ slightly from the leaderboard, whose figures are a mean "
            "of 10 folds, repeats 2 and 3."),
    (True, "all held-out runs of repeat 1 together, so they can differ slightly from the leaderboard, whose figures are a mean "
           "of 4 folds, repeat 1.")])
def test_shares_of_development_runs_name_their_folds(art, quick, words):
    assert words in step(section(art | {"quick": quick}, "development"), "The official rating in development")["text"]


def test_the_test_results_point_to_the_shares_by_class(art):
    assert "section 12" in step(section(art, "test_results"), "The official rating")["text"]


def test_within_two_is_judged_by_the_baseline(art):
    """B0 shows how little it takes to be within 2; its number comes from the results."""
    share = {runs: f"{pick(md.match_rows(art), model='B0', runs=runs)['within_two']:.0%}" for runs in ("out", "in", "dev")}
    results = section(art, "test_results")
    for test_set in ("out", "in"):
        note = table(results, "Same, harder and easier", test_set)["note"]
        assert f"Even B0, which gives every run the same class, is within 2 for {share[test_set]} of these runs." in note
        assert note in (table(section(art, "errors"), "Rated easier or harder", test_set)["note"])
    assert f"is within 2 for {share['dev']} of these runs" in table(section(art, "development"), "Development runs")["note"]
    note = table(section(art, "summary"), "How often the models")["note"]
    assert f"{share['out']} of the out-of-resort runs and {share['in']} of the in-resort runs" in note
    confusion = copy.deepcopy(art["metrics"]["confusion"])
    confusion["out"]["B0"] = [[60, 0, 0, 0], [20, 0, 0, 0], [10, 0, 0, 0], [10, 0, 0, 0]]
    other = table(section(changed(art, "metrics", confusion=confusion), "test_results"), "Same, harder and easier", "out")
    assert "is within 2 for 90% of these runs" in other["note"]


def test_a_baseline_of_several_folds_is_not_said_to_give_one_class(art):
    """Out of fold B0 is five models, whose class can differ."""
    oof = art["oof"].copy()
    first = oof.index[oof["model"] == "B0"][:2]
    oof.loc[first, ["p0", "p1", "p2", "p3"]] = [[1.0, 0, 0, 0], [0, 1.0, 0, 0]]
    note = table(section(art | {"oof": oof}, "development"), "Development runs")["note"]
    assert "which gives every run of a fold the same class" in note


@pytest.mark.parametrize("name, runs, test_set", [("test_results", "out", "out"), ("test_results", "in", "in"),
                                                  ("development", "dev", None)])
def test_bars_are_centred_on_the_runs_rated_the_same(art, name, runs, test_set):
    fig = figure(section(art, name), "The models beside the official rating", test_set)
    rows = [row for row in md.match_rows(art) if row["runs"] == runs]
    easier, same, harder = fig.data
    half = pytest.approx([row["same"] / 2 for row in rows], abs=1e-3)
    assert list(same.x) == pytest.approx([row["same"] for row in rows], abs=1e-3)
    assert [-start for start in same.base] == half and [-start for start in easier.base] == half and list(harder.base) == half
    assert [-x for x in easier.x] == pytest.approx([row["easier"] for row in rows], abs=1e-3)
    assert list(harder.x) == pytest.approx([row["harder"] for row in rows], abs=1e-3)
    assert [trace.marker.color for trace in fig.data] == [md.DIFFERENCE_COLORS[key] for key in ("easier1", "same", "harder1")]
    assert [trace.name for trace in fig.data] == ["Rated easier", "Same rating", "Rated harder"]
    for trace, key in zip(fig.data, ("easier", "same", "harder")):
        assert list(trace.y) == [md.model_name(art, model) for model in MODELS]
        assert list(trace.text) == [f"{key} {row[key]:.0%}" for row in rows]
    assert fig.layout.xaxis.visible is False                                # no numbers on the axis


def contrast(one, other):
    """The contrast of two colours, 1 to 21, as WCAG 2 defines it."""
    def luminance(color):
        parts = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
        return np.where(parts <= 0.04045, parts / 12.92, ((parts + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]
    dark, light = sorted((luminance(one), luminance(other)))
    return (light + 0.05) / (dark + 0.05)


def test_the_words_on_the_grey_bar_can_be_read_in_both_themes(art):
    assert contrast("#ffffff", "#000000") == pytest.approx(21) and contrast("#767676", "#ffffff") == pytest.approx(4.54, abs=0.01)
    charts = [figure(section(art, "test_results"), "The models beside", s) for s in ("out", "in")]
    for fig in (*charts, figure(section(art, "development"), "The models beside")):
        [same] = [trace for trace in fig.data if trace.name == "Same rating"]
        ink, bar = same.textfont.color, same.marker.color
        assert contrast(ink, bar) >= 4.5 and contrast(md.DARK_COLORS[ink], md.DARK_COLORS[bar]) >= 4.5
        assert same.textfont.weight == "bold" and f": {ink};" in md.PAGE_CSS                # one of the page's own colours


def test_no_model_has_its_colour_where_the_colours_mean_easier_and_harder(art):
    """Violet and orange are close to the colours of candidates 1 and 2."""
    results, development, errors = (section(art, name) for name in ("test_results", "development", "errors"))
    charts = [figure(results, "The models beside", s) for s in ("out", "in")] + [figure(development, "The models beside")]
    charts += [figure(errors, "Rated easier or harder", s) for s in ("out", "in")]
    assert not [color for fig in charts for color in list(md.MODEL_COLORS.values())[:3] if color in fig.to_json()]
    tables = [table(results, "Same, harder and easier", s) for s in ("out", "in")]
    tables += [table(errors, "Rated easier or harder", s) for s in ("out", "in")]
    tables += [table(development, "Development runs"), table(section(art, "summary"), "How often the models")]
    assert not [cell for one in tables for cell in column(one, "Model") if cell.get("model")]


def test_harder_means_the_same_on_the_whole_page(art):
    html = shown(art, *SECTIONS)
    assert not re.search(r"called (easier|harder)|right class<|rated (easier|harder) than (predicted|the model)", html, re.I)
    assert "calls these runs" not in html and html.count("rates these runs harder than their official rating") == 2
    chart = figure(section(art, "errors"), "Rated easier or harder", "out")
    assert {trace.name: trace.marker.color for trace in chart.data} == {
        "Rated easier": md.DIFFERENCE_COLORS["easier1"], "Rated harder": md.DIFFERENCE_COLORS["harder1"]}
    assert ("an easy run cannot be rated easier, an expert run cannot be rated harder"
            in step(section(art, "errors"), "Too easy or too hard")["text"])


# ---------------------------------------------------------------- steepness bands

def test_bands_describe_the_development_runs_only(art):
    dev = art["model_data"].query("status == 'model' and split == 'dev'")
    bands = section(art, "bands")
    numbers = table(bands, "Steepness bands in numbers")
    assert len(numbers["rows"]) == 16 * len(mc.CLASS_NAMES)
    rows = [row["cells"] for row in numbers["rows"]]
    assert {(row[0]["text"], row[1]["text"]) for row in rows} == {
        (measured, band) for measured in ("Slope of the ground", "Slope along the run")
        for band in ("10-20", "20-30", "30-40", "40-50", "50-90", "over 20", "over 30", "over 40")}
    [found] = [row for row in rows if [c["text"] for c in row[:3]] == ["Slope along the run", "over 20", "Advanced"]]
    own = dev[dev["y"] == 2]["along_over_20_pct"]
    assert found[3]["sort"] == len(own) and found[4]["sort"] == pytest.approx(own.mean())
    drawn = figure(bands, "Steepness bands by rating")
    assert len(drawn.data) == 2 * len(mc.CLASS_NAMES) and "development runs" in drawn.layout.meta["how"]
    assert "for a run area of its ground and of its way down" in bands["intro"] and "run's length" not in prose(art)
    hidden = art["model_data"].assign(y=art["model_data"]["y"].where(art["model_data"]["split"] == "dev", 0))
    assert figure(section(art | {"model_data": hidden}, "bands"), "Steepness bands by rating").to_json() == drawn.to_json()


@pytest.mark.parametrize("diff, words", [
    (0, "there is no difference that can be told"), (0.0009, "there is no difference that can be told"),
    (0.001, "the model is slightly less accurate without them, within what chance could give"),
    (-0.002, "the model is slightly more accurate without them, within what chance could give"),
    (0.0021, "the model is less accurate without them"), (-0.0021, "the model is more accurate without them")])
def test_a_difference_is_worded_by_its_standard_error(diff, words):
    row = {"diff": diff, "se": 0.001, "change": "removed"}
    assert md.ablation_text(row, "the bands").endswith(f": {words}.")
    assert md.ablation_text(row | {"diff": 0, "se": 0}, "the bands").endswith(": there is no difference that can be told.")


def test_no_text_calls_a_difference_measurable(art):
    texts = prose(art)
    assert "measurable" not in texts
    assert texts.count(md.DIFFERENCE_RULE) == 4     # the table and the chart of the trials, the simple rules on both test sets


@pytest.mark.parametrize("diff, words", [(0.0001, "no difference that can be told"), (0.01, "less accurate without"),
                                         (-0.01, "more accurate without")])
def test_what_the_bands_add_is_worded_by_the_ablation(art, diff, words):
    rows = [row | ({"diff": diff, "se": 0.001} if row["block"] == "B" else {}) for row in art["development"]["block_ablation"]]
    added = step(section(changed(art, "development", block_ablation=rows), "bands"), "What the bands add")
    assert words in added["text"] and "describe" in added["text"]
    left = next(row["n_columns"] for row in rows if row["block"] == "B")        # the trial starts before the tree list is pruned
    assert f"before pruning, which held {left} of the {len(mc.BLOCKS['B'])} band predictors" in added["text"]
    tried = next(t for t in added["items"] if isinstance(t, dict) and t["title"].startswith("With and without"))
    assert [c["sort"] for c in column(tried, "Change in RPS")] == [
        row["diff"] for row in rows if row["block"] in ("B", "B_alone")]


def test_each_band_is_shown_with_what_it_says_alone_and_what_it_repeats(art):
    alone = table(section(art, "bands"), "The sixteen columns one by one")
    stored = art["variable_analysis"].set_index("variable")
    assert [c["sort"] for c in column(alone, "Accuracy ratio")] == [
        stored.loc[f"{kind}_{band}_pct", "ar"] for kind in ("slope", "along")
        for band in ("10_20", "20_30", "30_40", "40_50", "50_90", "over_20", "over_30", "over_40")]
    first = art["correlation"].set_index("Unnamed: 0").loc["slope_10_20_pct", mc.BLOCKS["A"]]
    assert column(alone, "Correlation with it")[0]["sort"] == pytest.approx(first[first.abs().idxmax()])
    assert texts(alone, "Closest slope summary")[0] == first.abs().idxmax()


# ---------------------------------------------------------------- variable analysis

def test_funnel_ends_with_the_finished_lists(art):
    stages = table(section(art, "variables"), "Predictors left after each stage")
    last = stages["rows"][-1]["cells"]
    assert last[0]["text"] == "Finished lists"
    assert [c["sort"] for c in last[1:]] == [
        len(art["feature_spec"][name]["columns"]) for name in ("linear", "linear_full", "tree")]
    counts = [[c["sort"] for c in row["cells"][1:]] for row in stages["rows"]]
    assert counts[-2] == counts[-1]                                         # the log explains every step to them


def test_a_block_that_joined_adds_to_the_funnel(art):
    log = art["selection_log"].copy()
    log.loc[(log["stage"] == "block join") & log["variable"].isin(mc.BLOCKS["F"]), "decision"] = "kept"
    [before] = [row["cells"] for row in table(section(art, "variables"), "Predictors left")["rows"]
                if row["cells"][0]["text"].startswith("Tags, local context")]
    [after] = [row["cells"] for row in table(section(art | {"selection_log": log}, "variables"), "Predictors left")["rows"]
               if row["cells"][0]["text"].startswith("Tags, local context")]
    assert after[3]["sort"] == before[3]["sort"] + len(mc.BLOCKS["F"])


def test_master_table_has_every_candidate_predictor(art):
    master, stored = table(section(art, "variables"), "All candidate predictors"), art["variable_analysis"]
    assert texts(master, "Predictor") == stored["variable"].tolist()
    assert [c["sort"] for c in column(master, "Information value, mean")] == stored["iv_mean"].tolist()
    dropped = stored.index[stored["decision_linear"] == "dropped"][0]
    assert stored.loc[dropped, "reason_linear"] in texts(master, "List for F1")[dropped]
    assert {"Missing", "Accuracy ratio", "Monotone", "Direction", "Expected direction", "VIF"} <= {
        c["label"] for c in master["columns"]}


def test_drill_down_draws_the_fine_bins_beside_the_pooled_ones(art):
    variables = section(art, "variables")
    one = figure(variables, "slope_p95_deg:")
    base, pooled = art["binning_base"]["slope_p95_deg"], art["binning"]["slope_p95_deg"]
    bars = [trace for trace in one.data if trace.type == "bar"]
    assert [trace.name for trace in bars] == ["Easy", "Intermediate", "Advanced", "Expert"]
    assert list(bars[3].x) == [row["bin"] for row in base]
    assert list(bars[3].y) == pytest.approx([row["share_3"] for row in base], abs=1e-4)
    rows = table(variables, "slope_p95_deg:")
    assert texts(rows, "Pooled range") == [row["bin"] for row in pooled]
    assert [c["sort"] for c in column(rows, "Mean rated class")] == [row["mean_y"] for row in pooled]
    drawn = [fig for fig in variables["figures"] if "mean rated class" in fig.layout.meta["title"]]
    assert len(drawn) == sum(bool(rows) for rows in art["binning_base"].values())


def test_drill_down_falls_back_to_the_pooled_bins(art):
    without = art | {"binning_base": None}
    one = figure(section(without, "variables"), "slope_p95_deg:")
    assert list(one.data[0].x) == [row["bin"] for row in art["binning"]["slope_p95_deg"]]
    html = shown(without, "variables")
    assert "binning_base.json is missing" in html and "difficulty_model/train_models.py" in html


def test_heatmap_puts_predictors_that_go_together_side_by_side(art):
    heat = figure(section(art, "variables"), "Correlation between")
    [cells] = heat.data
    names = list(cells.x)
    assert names == list(cells.y) and sorted(names) == sorted(art["correlation"]["Unnamed: 0"])
    stored = art["correlation"].set_index("Unnamed: 0")
    i, j = names.index("slope_p95_deg"), names.index("slope_p99_deg")
    assert cells.z[i][j] == pytest.approx(stored.loc["slope_p95_deg", "slope_p99_deg"], abs=0.01)
    assert (cells.zmin, cells.zmax) == (-1, 1)                              # so grey, the middle colour, is no correlation
    alike = {how: np.nanmean([abs(stored.loc[a, b]) for a, b in zip(order, order[1:])])
             for how, order in (("drawn", names), ("stored", list(stored.index)))}
    assert alike["drawn"] > alike["stored"]                                 # neighbours go together more than in the file


def test_heatmap_order_goes_by_the_size_of_the_correlation():
    """Steep goes with fast, and short against long: each pair is side by side, although the file has them mixed."""
    names = ["steep", "short", "fast", "long"]
    matrix = pd.DataFrame([[1, 0.1, 0.9, 0], [0.1, 1, 0, -0.9], [0.9, 0, 1, 0.1], [0, -0.9, 0.1, 1]], index=names, columns=names)
    [cells] = md.correlation_chart(matrix).data
    assert {frozenset(cells.x[:2]), frozenset(cells.x[2:])} == {frozenset({"steep", "fast"}), frozenset({"short", "long"})}
    assert [list(row) for row in cells.z] == matrix.loc[list(cells.y), list(cells.x)].to_numpy().tolist()


@pytest.mark.parametrize("quick", [True, False])
def test_no_result_of_one_training_is_fixed_text(art, quick):
    """The figures of a training belong in its files: written into the text they are wrong after the next one."""
    texts = prose(art | {"quick": quick})
    assert "0.0855" not in texts and "0.0849" not in texts and "slightly optimistic" in texts


def test_ablation_shows_what_each_block_is_worth(art):
    variables, stored = section(art, "variables"), art["development"]["block_ablation"]
    blocks = table(variables, "Blocks of predictors")
    assert [c["sort"] for c in column(blocks, "Gain in RPS")] == [
        row["diff"] if row["change"] == "removed" else -row["diff"] for row in stored]
    drawn = figure(variables, "What each block")
    assert sum(len(trace.x) for trace in drawn.data) == len(stored)
    worth = step(variables, "What each block")
    text = " ".join([worth["text"], *worth["points"]])
    assert "recognise" in text and "whole resort" in text and f"{mc.MIN_GROUP_RUNS} runs" in text       # rulings on block G


def test_the_lists_say_whether_the_local_context_is_part_of_the_advantage(art):
    """The predictors that are the same for a whole resort help at known resorts only if a candidate has them."""
    lists = {name: entry | {"columns": [c for c in entry["columns"] if c not in md.GROUP_CONSTANTS]}
             for name, entry in art["feature_spec"].items() if name in md.LIST_NAMES}

    def said(spec):
        """The point about these predictors, with these lists."""
        [point] = [text for text in step(section(art | {"feature_spec": spec}, "variables"), "What each block")["points"]
                   if "recognise" in text]
        return point

    without_any = said(art["feature_spec"] | lists)
    assert "No candidate uses them" in without_any and "advantage" not in without_any
    lists["tree"]["columns"] = [*lists["tree"]["columns"], "grp_vertical_m"]
    with_one = said(art["feature_spec"] | lists)
    assert "part of the advantage" in with_one and "section 11" in with_one and "No candidate" not in with_one
    for model, family in md.candidate_families(art).items():
        assert (md.model_name(art, model) in with_one) == (mc.FAMILY_LISTS[family] == "tree")
    unknown = said(None)
    assert "No candidate" not in unknown and "advantage" not in unknown


def test_stability_says_which_lists_it_is_about(art):
    part = step(section(art, "variables"), "Would other runs")
    assert "before" in part["text"] and "tree pruning" in part["text"] and "backward elimination" in part["text"]
    survival = table(section(art, "variables"), "How often each predictor")
    stored = {row["variable"]: row for row in art["development"]["selection_stability"]}
    for name, cell in zip(texts(survival, "Predictor"), column(survival, "Tree list, folds")):
        assert cell["sort"] == stored[name]["tree_folds"]
    signs = table(section(art, "variables"), "Coefficients of F1 fold by fold")
    assert len(signs["rows"]) == len(art["development"]["coefficient_stability"])


# ---------------------------------------------------------------- transformation

def test_transforms_show_steps_caps_and_reasons(art):
    part = section(art, "transforms")
    stored = [row for row in art["development"]["transforms"] if row["list"] == "linear_full"]
    steps = table(part, "Preparation of the full list")
    assert texts(steps, "Steps") == [row["steps"] for row in stored]
    assert [c["sort"] for c in column(steps, "Lowest value kept")] == [row["lower_cap"] for row in stored]
    reasons = dict(zip(texts(steps, "Predictor"), texts(steps, "Why")))
    assert "above 0" in reasons["rock_inside_pct"] and "skewed" in reasons["dem_coarse"]
    text = " ".join(part["parts"][0]["points"] + [part["parts"][0]["text"], part["intro"]])
    assert "raw values" in text and "development runs" in text


# ---------------------------------------------------------------- the candidates

PO_ROW = {"variable": "x", "column": "x", "slope_0": 1.0, "slope_1": 1.1, "slope_2": 1.2, "se_0": 0.1, "se_1": 0.1, "se_2": 0.1,
          "max_gap_se": 1.0, "estimable": True, "violates": False, "predictor_violates": False}


def test_each_candidate_has_a_tab(art):
    interpretation = copy.deepcopy(art["metrics"]["interpretation"])        # which families there are depends on the made-up data
    interpretation["contributions"] = {"candidate_2": [{"variable": "slope_p90_deg", "class_0": 0.5, "class_1": 0.1, "class_2": 0.1,
                                                        "class_3": 0.5, "mean": 0.3}]}
    art = changed(art, "metrics", interpretation=interpretation)
    part = section(art, "candidates")
    [tabs] = [item for step in part["parts"] for item in step["items"] if "options" in item]
    assert [option["name"] for option in tabs["options"]] == [md.model_name(art, model) for model in CANDIDATES]
    for model in CANDIDATES:
        name = md.model_name(art, model)
        ranked = table(part, f"Importance of the predictors in numbers, {name}")
        stored = art["metrics"]["interpretation"]["importance"][model]
        assert [c["sort"] for c in column(ranked, "Rise of the RPS")] == [row["importance"] for row in stored]
        curves = figure(part, f"Effect of the main predictors, {name}")
        assert len(curves.data) == len(art["metrics"]["interpretation"]["partial_dependence"][model])
    assert [f.layout.meta["title"] for f in part["figures"] if "Contributions" in f.layout.meta["title"]] == [
        f"Contributions to the prediction, {md.model_name(art, 'candidate_2')}"]


def test_coefficients_come_with_odds_ratios(art):
    rows = table(section(art, "candidates"), "Coefficients of the ordered logit")
    stored = art["metrics"]["interpretation"]["coefficients"]["rows"]
    assert [c["sort"] for c in column(rows, "Odds ratio")] == [row["odds_ratio"] for row in stored]
    assert [c["sort"] for c in column(rows, "Standard error")] == [row["se_cluster"] for row in stored]


def test_a_slope_that_could_not_be_estimated_never_passes(art):
    rows = [PO_ROW, PO_ROW | {"column": "x_sp_1", "se_1": None, "slope_1": None, "max_gap_se": None, "estimable": False,
                              "violates": None, "predictor_violates": True},
            PO_ROW | {"column": "x_sp_2", "max_gap_se": 3.0, "violates": True, "predictor_violates": True}]
    checks = table(section(changed(art, "development", proportional_odds=rows), "candidates"), "Proportional odds")
    assert texts(checks, "This column") == ["passes", "not estimable", "fails"]
    assert texts(checks, "The whole predictor") == ["passes", "fails", "fails"]
    old = [{key: value for key, value in row.items() if key not in ("estimable", "predictor_violates")} for row in rows[:2]]
    checks = table(section(changed(art, "development", proportional_odds=old), "candidates"), "Proportional odds")
    assert texts(checks, "This column") == ["passes", "not estimable"] and "belong together" in checks["how"]


def with_benchmark_f2(art):
    """The artifacts of a run whose first candidate is the multinomial logit."""
    candidates = [c | ({"family": "F2", "params": {"C": 0.1}} if c["slot"] == 1 else {}) for c in art["candidates"]["candidates"]]
    row = {"column": "slope_p95_deg", "variable": "slope_p95_deg", "coef_0": -1.0, "coef_1": -0.2, "coef_2": 0.3, "coef_3": 0.9,
           "mean_effect": 0.41}
    interpretation = art["metrics"]["interpretation"] | {
        "coefficients": {"family": "F2", "rows": [row], "intercepts": [0, 0, 0, 0]}}
    return changed(changed(art, "candidates", candidates=candidates), "metrics", interpretation=interpretation)


def test_a_multinomial_benchmark_is_read_by_its_mean_effects(art):
    part = section(with_benchmark_f2(art), "candidates")
    rows = table(part, "Coefficients of the multinomial logit")
    assert [c["sort"] for c in column(rows, "Average effect on the expected class")] == [0.41]
    assert "Odds ratio" not in [c["label"] for c in rows["columns"]] and "no standard errors" in rows["how"] + rows["note"]
    assert "None" not in shown(with_benchmark_f2(art), *SECTIONS)


def test_coefficients_and_odds_are_those_of_the_first_candidate_only(art):
    """The saved coefficients are those of slot 1, whatever family is in the others."""
    candidates = [c | ({"family": "F2", "params": {"C": 0.1}} if c["slot"] == 3 else {}) for c in art["candidates"]["candidates"]]
    [tabs] = [item for step in section(changed(art, "candidates", candidates=candidates), "candidates")["parts"]
              for item in step["items"] if "options" in item]
    assert [option["name"] for option in tabs["options"]][2] == "Candidate 3 (F2)"
    for start in ("Coefficients of the", "Proportional odds"):
        assert [sum(item["title"].startswith(start) for item in option["items"] if isinstance(item, dict))
                for option in tabs["options"]] == [1, 0, 0]


@pytest.mark.parametrize("family, promise", [("F5", True), ("F2", False), ("F3", False), ("F4", False), ("F6", False)])
def test_only_f5_promises_anything_about_the_expected_difficulty(family, promise):
    text = md.FAMILY_TEXTS[family]
    assert "expected difficulty" in text and ("no guarantee that more steepness never lowers" in text) != promise
    assert "rated easier" not in text                                       # no family keeps that


def test_f5_promises_no_more_than_it_keeps(art):
    text = md.FAMILY_TEXTS["F5"]
    assert "the probability that the run is harder than a class never falls, so the expected difficulty never falls" in text
    assert "before a temperature" in text and "most probable class can still change to an easier one" in text
    assert set(re.findall(r"\b\w+_\w+\b", text)) == set(mc.MONOTONE_UP)       # the predictors that the rule covers, and no others
    [point] = [text for text in step(section(art, "provenance"), "What the numbers do not show")["points"] if "F5" in text]
    assert point == ("Only F5 guarantees that more steepness never lowers the expected difficulty, one such predictor at a time "
                     "and before a temperature. Its rating can still become easier. The other families give no such guarantee.")


def test_the_predictors_of_f5_say_which_of_them_the_rule_covers(art):
    entry = art["feature_spec"]["tree"]
    entry = entry | {"columns": [*(c for c in entry["columns"] if c != "grooming_cat"), "grooming_cat"],
                     "categorical": ["grooming_cat"]}
    art = art | {"feature_spec": art["feature_spec"] | {"tree": entry}}
    listed = md.predictors_table(art, {"slot": 3, "family": "F5"})
    forms = dict(zip(texts(listed, "Predictor"), texts(listed, "Enters as")))
    numbered = {"grooming_cat": "one column, its values numbered in alphabetical order"}
    covered = entry["monotone"]
    assert forms == {name: "as it is, held to the rule of F5" if name in covered else "as it is" for name in forms} | numbered
    assert set(covered) < set(forms)
    for family in ("F3", "F4"):
        assert texts(md.predictors_table(art, {"slot": 2, "family": family}), "Enters as")[-1] == numbered["grooming_cat"]
    assert texts(md.predictors_table(art, {"slot": 2, "family": "F6"}), "Enters as")[-1] == "one column per value"
    assert "numbered in alphabetical order" in step(section(art, "transforms"), "What is done")["text"]


# ---------------------------------------------------------------- calibration

@pytest.mark.parametrize("test_set", ["out", "in"])
def test_reliability_and_class_shares_are_those_saved(art, test_set):
    calibration, stored = section(art, "calibration"), art["metrics"]["calibration"][test_set]
    curves = figure(calibration, "Reliability", test_set)
    own = [trace for trace in curves.data if trace.name == md.model_name(art, "candidate_2")]
    assert len(own) == 3
    assert list(own[1].y) == pytest.approx([p["observed"] for p in stored["candidate_2"]["scaled"]["thresholds"][1]["points"]],
                                           abs=1e-4)
    numbers = table(calibration, "Calibration in numbers", test_set)
    for label, key in (("Calibration error", "ece"), ("Slope", "slope"), ("Intercept", "intercept")):
        assert [c["sort"] for c in column(numbers, label)] == [
            row[key] for m in MODELS for row in stored[m]["scaled"]["thresholds"]]
    shares = table(calibration, "Class shares in numbers", test_set)
    assert [c["sort"] for c in column(shares, "Easy")] == [stored["B0"]["scaled"]["class_shares"]["observed"][0]] + [
        stored[m]["scaled"]["class_shares"]["predicted"][0] for m in MODELS]
    bars = figure(calibration, "Predicted and rated class shares", test_set).data
    assert [list(bar.y) for bar in bars] == [pytest.approx(shares, abs=1e-4) for shares in (
        stored["B0"]["scaled"]["class_shares"]["observed"],
        *(stored[m]["scaled"]["class_shares"]["predicted"] for m in CANDIDATES))]


def test_temperature_is_shown_before_and_after(art):
    """Which candidates have a temperature is set here, because it is chance on the made-up data."""
    frozen = art["candidates"]["candidates"]
    two = [c | {"temperature": t} for c, t in zip(frozen, (1.2, None, 0.8), strict=True)]
    errors = copy.deepcopy(art["metrics"]["calibration"])
    for slot, key, error in ((1, "raw", 0.11), (1, "scaled", 0.07), (2, "raw", 0.05), (3, "raw", 0.13), (3, "scaled", 0.09)):
        errors["out"][f"candidate_{slot}"][key]["thresholds"][0]["ece"] = error
    calibration = section(changed(changed(art, "candidates", candidates=two), "metrics", calibration=errors), "calibration")
    tests = table(calibration, "Calibration error before and after", "out")
    assert [c["sort"] for c in column(tests, "Harder than easy")] == [0.11, 0.07, 0.13, 0.09]
    assert texts(tests, "Temperature") == ["before", "after"] * 2
    development = table(calibration, "Temperature scaling on the development runs")
    assert texts(development, "Used") == ["yes" if art["development"]["calibration"][m]["used"] else "no" for m in CANDIDATES]
    assert "all held-out runs of repeat 1 together" in development["how"]
    none = [c | {"temperature": None} for c in frozen]
    html = shown(changed(art, "candidates", candidates=none), "calibration")
    assert "No candidate uses a temperature" in html and "Calibration error before and after" not in html


# ---------------------------------------------------------------- comparison

@pytest.mark.parametrize("test_set", ["out", "in"])
def test_paired_table_marks_the_comparisons_that_count(art, test_set):
    comparison, stored = section(art, "comparison"), art["metrics"]["paired"][test_set]
    pairs = table(comparison, "Paired differences", test_set)
    assert len(pairs["rows"]) == len(stored)
    marked = [row for row in pairs["rows"] if row["mark"]]
    assert len(marked) == 3 and all(row["cells"][2]["text"] == "RPS" for row in marked)
    assert marked == pairs["rows"][:3]
    by_key = {(row["a"], row["b"], row["metric"]): row for row in stored}
    names = {md.model_name(art, m): m for m in MODELS}
    for row in pairs["rows"]:
        a, b, metric, diff, p_value, p_holm, clear = row["cells"]
        found = by_key[names[a["text"]], names[b["text"]], next(k for k, v in md.METRICS.items() if v[0] == metric["text"])]
        assert (diff["sort"], p_holm["sort"], clear["text"]) == (
            found["mean_diff"], found["p_holm"], "yes" if found["distinguishable"] else "no")
    assert "are the ones that count" in pairs["note"]


@pytest.mark.parametrize("test_set", ["out", "in"])
def test_agreement_and_mcnemar_are_those_saved(art, test_set):
    comparison = section(art, "comparison")
    [cells] = [trace for trace in figure(comparison, "Agreement", test_set).data if trace.type == "heatmap"]
    stored = art["metrics"]["agreement"][test_set]
    assert np.allclose(np.array(cells.z, dtype=float), [[stored[a][b] for b in CANDIDATES] for a in CANDIDATES], atol=1e-3)
    tests = table(comparison, "Runs that only one", test_set)
    assert [c["sort"] for c in column(tests, "Only the first right")] == [
        row["only_a_right"] for row in art["metrics"]["mcnemar"][test_set]]
    assert "independent" in tests["note"]


def test_gaps_name_the_figures_on_runs_fitted_on_as_no_performance(art):
    part = step(section(art, "comparison"), "From the runs fitted on")
    assert "not a measure of how good" in part["text"]
    rows = table(section(art, "comparison"), "From the runs fitted on to the test runs")
    first = art["metrics"]["stability"]["candidate_1"]["accuracy"]
    assert [c["sort"] for c in rows["rows"][0]["cells"][2:6]] == [first[k] for k in ("train", "oof", "out", "in")]


# ---------------------------------------------------------------- stability and segments

@pytest.mark.parametrize("test_set", ["out", "in"])
def test_segment_heatmap_has_a_row_per_kind_of_run(art, test_set):
    stability, stored = section(art, "stability"), art["segments"]
    kinds = stored[(stored["test_set"] == test_set) & (stored["segment"] != "resort")]
    heat = figure(stability, "Accuracy by kind of run", test_set)
    cells = next(trace for trace in heat.data if trace.type == "heatmap")
    assert len(cells.y) == len(kinds.drop_duplicates(["segment", "value"])) and list(cells.x) == [
        md.model_name(art, m) for m in MODELS]
    first = kinds[kinds["value"] == "every run counts the same"].set_index("model")["accuracy"]
    assert list(cells.z[0]) == pytest.approx([first[m] for m in MODELS], abs=1e-3)
    numbers = table(stability, "Results by kind of run", test_set)
    assert len(numbers["rows"]) == len(kinds)
    assert "score less rating" in numbers["how"] + numbers["note"]


def test_every_kind_of_run_and_every_check_has_its_name(art):
    assert set(art["segments"]["segment"]) - {"all runs", "resort"} == set(md.SEGMENT_NAMES)
    assert set(art["sensitivity"]["check"]) - {"leave_band_out"} == set(md.CHECKS)
    refits = table(section(art, "stability"), "Refits, RPS")
    assert list(dict.fromkeys(texts(refits, "Runs"))) == ["As frozen, all runs", *md.CHECKS.values()]


@pytest.mark.parametrize("test_set", ["out", "in"])
def test_the_kinds_of_run_start_with_lines_and_areas(art, test_set):
    stability = section(art, "stability")
    first = ["every run counts the same", "every group counts the same", "Mapped as: line", "Mapped as: area on a line",
             "Mapped as: area without a line"]
    assert list(dict.fromkeys(texts(table(stability, "Results by kind of run", test_set), "Kind of run")))[:5] == first
    heat = figure(stability, "RPS by kind of run", test_set)
    assert list(next(trace for trace in heat.data if trace.type == "heatmap").y)[:5] == first
    assert "count as two runs" in step(stability, "Are the models equally good everywhere?")["text"]


def test_the_refit_on_lines_says_what_it_is_about(art):
    refits = table(section(art, "stability"), "Refits, RPS")
    own = [row["cells"] for row in refits["rows"] if row["cells"][0]["sort"] == "lines_only"]
    assert len(own) == 2 * len(CANDIDATES) and f"For \"{md.CHECKS['lines_only']}\"" in refits["note"]
    assert "were chosen with the run areas" in refits["note"] and "still counts them" in refits["note"]   # it is no more than that
    assert "without intervals" in refits["note"] and "clearly" not in refits["note"]
    lines = art["test_predictions"].merge(art["model_data"][["osm_key", "is_area"]], on="osm_key").query("is_area == 0")
    for at, test_set in ((4, "out"), (6, "in")):
        n = ((lines["test_set"] == test_set) & (lines["model"] == "B0")).sum()
        assert {row[at]["sort"] for row in own} == {n}


def test_resorts_are_drawn_once_some_have_enough_runs(art):
    empty = shown(art, "stability")
    assert f"No resort has {mc.MIN_RESORT_RUNS} test runs" in empty
    rows = [{"test_set": "out", "segment": "resort", "value": f"Peak {i}", "model": m, "n": 30, "accuracy": 0.5 + i / 10,
             "ar": 0.5, "rps": 0.1, "rmse_score": 0.5, "bias": 0.0} for i in range(3) for m in MODELS]
    with_resorts = art | {"segments": pd.concat([art["segments"], pd.DataFrame(rows)], ignore_index=True)}
    stability = section(with_resorts, "stability")
    drawn = figure(stability, "Accuracy by resort", "out")
    assert all(sum(trace.y) == 3 for trace in drawn.data) and len(drawn.data) == 3
    assert texts(table(stability, "Accuracy of each resort", "out"), "Resort") == ["Peak 0", "Peak 1", "Peak 2"]
    for axis in drawn.select_xaxes():               # a label at an end would run into that of the chart beside it
        assert axis.range == (0, 1) and len(axis.tickvals) > 2 and 0.1 < min(axis.tickvals) and max(axis.tickvals) < 0.9


def with_resorts(art, accuracies, test_set="out"):
    """The artifacts with these resorts (name or group id -> accuracy, the same for every model) in segments.csv."""
    rows = [{"test_set": test_set, "segment": "resort", "value": name, "model": m, "n": 30, "accuracy": accuracy, "ar": 0.5,
             "rps": 0.1, "rmse_score": 0.5, "bias": 0.0} for name, accuracy in accuracies.items() for m in MODELS]
    return art | {"segments": pd.concat([art["segments"], pd.DataFrame(rows)], ignore_index=True)}


@pytest.mark.parametrize("right, bar, words", [
    (0, 0, "0% to under 10%"), (3, 1, "10% to under 20%"), (8, 2, "20% to under 30%"), (9, 3, "30% to under 40%"),
    (18, 6, "60% to under 70%"), (21, 7, "70% to under 80%"), (27, 9, "90% to 100%"), (30, 9, "90% to 100%")])
def test_a_resort_on_an_edge_counts_in_the_bar_that_starts_there(art, right, bar, words):
    drawn = figure(section(with_resorts(art, {"Peak": right / 30}), "stability"), "Accuracy by resort", "out")
    for trace in drawn.data:
        assert list(trace.y) == [int(i == bar) for i in range(10)] and trace.customdata[bar] == words
        assert trace.x[bar] == pytest.approx(0.05 + bar / 10)


@pytest.mark.parametrize("psi, status, word", [(0.05, "good", "stable"), (0.1, "warning", "some shift"),
                                               (0.25, "warning", "some shift"), (0.3, "critical", "shifted")])
def test_psi_marks(psi, status, word):
    cell = md.psi_cell(psi)
    assert cell["status"] == status and cell["sort"] == psi and word in cell["detail"]


def test_psi_tables_hold_what_was_saved(art):
    stability, stored = section(art, "stability"), art["metrics"]["psi"]
    scores = table(stability, "PSI of the expected score")
    assert [c["sort"] for c in column(scores, "Out-of-resort test")] == [stored["scores"][m]["out"] for m in CANDIDATES]
    predictors = table(stability, "PSI of the predictors")
    assert sorted(c["sort"] for c in column(predictors, "PSI")) == sorted(row["psi"] for row in stored["predictors"])


def test_in_resort_gap_stands_beside_what_explains_it(art):
    known = copy.deepcopy(art["development"]["in_resort_cv"])
    known["candidate_1"]["accuracy"] = {"grouped": 0.6, "in_resort": 0.65, "gap": 0.05}     # the saved ones are equal
    art = changed(art, "development", in_resort_cv=known)
    part = step(section(art, "stability"), "Resorts a model knows")
    gap = next(t for t in part["items"] if t["title"].startswith("In-resort gap"))
    row = gap["rows"][0]["cells"]
    cv = art["development"]["in_resort_cv"]["candidate_1"]["accuracy"]
    test = art["metrics"]["in_vs_out"]["candidate_1"]["accuracy"]
    assert [c["sort"] for c in row[2:]] == [cv["grouped"], cv["in_resort"], cv["gap"], test["out"], test["in"], test["diff"]]
    assert "same for every run of a resort" in part["text"]                 # block G lets a model recognise a resort
    assert "same for every run of a resort" in shown(art, "test_results")   # and the same beside the in-resort results
    baseline = [row["cells"] for row in gap["rows"]
                if row["cells"][0]["text"].startswith("B0") and "ratio" in row["cells"][1]["text"]]
    assert baseline and baseline[0][2]["text"] == md.DASH                   # B0 ranks nothing


def test_note_on_resorts_names_only_what_a_candidate_uses(art):
    lists = {name: entry | {"columns": [c for c in entry["columns"] if c not in md.GROUP_CONSTANTS]}
             for name, entry in art["feature_spec"].items() if name in md.LIST_NAMES}
    assert "No candidate uses" in md.resort_note(art | {"feature_spec": art["feature_spec"] | lists})
    lists["tree"]["columns"] = lists["tree"]["columns"] + ["grp_vertical_m"]
    note = md.resort_note(art | {"feature_spec": art["feature_spec"] | lists})
    assert [name for name in md.GROUP_CONSTANTS if name in note] == ["grp_vertical_m"]
    for model, family in md.candidate_families(art).items():
        assert (md.model_name(art, model) in note) == (mc.FAMILY_LISTS[family] == "tree")
    assert "same for every run of a resort" in note
    lists["linear"]["columns"] = lists["linear"]["columns"] + ["grp_slope_p90_iqr"]
    note = md.resort_note(art | {"feature_spec": art["feature_spec"] | lists})
    first, second = re.search(r"Candidate 1 \(F1\) uses ([^;]+); ([^.]+)\.", note).groups()
    assert first == "grp_slope_p90_iqr" and "grp_vertical_m" in second and "grp_slope_p90_iqr" not in second


# ---------------------------------------------------------------- the candidates against the simple rules

def test_each_candidate_is_set_against_the_simple_rules(art):
    comparison, stored = section(art, "comparison"), art["metrics"]["vs_baselines"]
    for test_set in ("out", "in"):
        rules_of = table(comparison, "Each candidate less a simple rule", test_set)
        rows = sorted(stored[test_set], key=lambda row: row["metric"] != "rps")
        assert len(rows) == len(CANDIDATES) * len(ev.SIMPLE_RULES) * len(mm.HEADLINE_METRICS)
        assert [cell["model"] for cell in column(rules_of, "Model")] == [row["a"] for row in rows]
        assert [cell["model"] for cell in column(rules_of, "Compared with")] == [row["b"] for row in rows]
        assert texts(rules_of, "Metric") == [md.METRICS[row["metric"]][0] for row in rows]
        for cell, row in zip(column(rules_of, "Difference"), rows):
            kind = "points" if md.METRICS[row["metric"]][1] == "share" else "change"
            assert cell["sort"] == row["mean_diff"]
            assert cell["detail"] == f"{md.cell(row['low'], kind)['text']} to {md.cell(row['high'], kind)['text']}"
        assert rules_of["note"] == art["metrics"]["notes"]["vs_baselines"]
    assert "vs_baselines" in md.NEEDED_KEYS["notes"]


@pytest.mark.parametrize("metric, diff, low, high, words", [
    ("rps", -0.02, -0.03, -0.01, "the candidate is better"), ("rps", 0.02, 0.01, 0.03, "the candidate is worse"),
    ("accuracy", 0.02, 0.01, 0.03, "the candidate is better"), ("accuracy", -0.02, -0.03, -0.01, "the candidate is worse"),
    ("rps", -0.01, -0.025, 0.005, "the candidate is slightly better, within what chance could give"),
    ("rps", -0.001, -0.02, 0.018, "there is no difference that can be told"), ("ar", None, None, None, md.DASH)])
def test_a_candidate_against_a_simple_rule_is_worded_by_its_interval(art, metric, diff, low, high, words):
    row = {"a": "candidate_1", "b": "B1", "metric": metric, "mean_diff": diff, "low": low, "high": high}
    art = changed(art, "metrics", vs_baselines={"out": [row], "in": [row]})
    assert texts(table(section(art, "comparison"), "Each candidate less a simple rule", "out"), "What it says") == [words]


def test_the_runs_that_stop_the_boosting_are_counted_among_those_fitted_on(art):
    development = section(art, "development")
    note = f"For F4 and F5 the runs fitted on include the {mc.EARLY_STOP_SHARE:.0%} of the groups that only decide when"
    for title in ("Learning curves in numbers", "Gates before the test"):
        assert note in table(development, title)["note"], title


# ---------------------------------------------------------------- groups without a resort name

@pytest.fixture
def unnamed(art):
    """A group none of whose runs has a resort name: a tuple of its id and what the page calls it."""
    runs = art["model_data"].query("status == 'model'")
    group = runs.groupby("group_id")["resort"].count().loc[lambda n: n == 0].index[0]
    lat, lon = runs[runs["group_id"] == group][["lat", "lon"]].mean()
    return group, f"unnamed area near {lat:.2f}, {lon:.2f}"


def test_a_group_without_a_name_is_called_by_its_place(art, unnamed):
    group, place = unnamed
    largest = {"dev": [{"group_id": group, "rows": 5, "share": 0.1}]}
    data = section(changed(art, "cleaning", splits=art["cleaning"]["splits"] | {"largest_groups": largest}), "data")
    table_of = table(data, "Largest groups")
    assert texts(table_of, "Resort") == [place] and texts(table_of, "Group") == [group]
    [hover] = [text for trace in figure(data, "Where").data for text in trace.text if place in text]
    assert group in hover


def test_an_unnamed_group_among_the_resorts_is_called_by_its_place(art, unnamed):
    group, place = unnamed
    stability = section(with_resorts(art, {"Peak": 0.5, group: 0.6}), "stability")
    resorts = table(stability, "Accuracy of each resort", "out")
    assert dict(zip(texts(resorts, "Resort"), texts(resorts, "Group, if it has no name"))) == {"Peak": md.DASH, place: group}
    facts = art["metrics"]["largest_group_effect"] | {"group_id": group}
    effect = table(section(changed(art, "metrics", largest_group_effect=facts), "stability"), "Results with and without")
    assert f"{place} ({group})" in effect["how"]


def test_runs_without_a_name_beside_named_ones_go_by_that_resort(art, unnamed):
    """evaluate_models.py gives them the id of their group, but the place of a whole resort would be no name for them."""
    runs = art["model_data"].query("status == 'model'")
    group = runs.groupby("group_id")["resort"].count().loc[lambda n: n > 0].index[0]
    resort = runs.loc[runs["group_id"] == group, "resort"].mode()[0]
    words = f"{resort}, runs without a resort name"
    stability = section(with_resorts(art, {resort: 0.5, group: 0.6, unnamed[0]: 0.7}), "stability")
    resorts = table(stability, "Accuracy of each resort", "out")
    assert dict(zip(texts(resorts, "Resort"), texts(resorts, "Group, if it has no name"))) == {
        resort: md.DASH, words: group, unnamed[1]: unnamed[0]}
    bias = {m: found | {"rows": [{"unit": group, "group_id": group, "n": 40, "mean_residual": 0.9}]}
            for m, found in art["metrics"]["group_bias"].items()}
    errors = section(changed(art, "metrics", group_bias=bias), "errors")
    assert texts(table(errors, "Every resort of the out-of-resort test"), "Resort") == [words]
    assert list(figure(errors, "Resorts that rate harder").layout.yaxis.ticktext) == [f"{words} (40)"]
    assert md.group_table(art).loc[group, "name"] == resort         # the group as a whole has the name of the resort


def test_the_habits_of_an_unnamed_group_go_by_its_place(art, unnamed):
    group, place = unnamed
    row = {"unit": group, "group_id": group, "n": 40, "mean_residual": 0.9}
    bias = {m: found | {"rows": [r for r in found["rows"] if r["unit"] != group] + [row]}
            for m, found in art["metrics"]["group_bias"].items()}
    errors = section(changed(art, "metrics", group_bias=bias), "errors")
    chart, resorts = figure(errors, "Resorts that rate harder"), table(errors, "Every resort of the out-of-resort test")
    assert f"{place} (40)" in chart.layout.yaxis.ticktext and len(set(chart.data[0].y)) == len(chart.data[0].y)
    assert [place, 40, group] in [list(entry) for entry in chart.data[0].customdata]
    assert dict(zip(texts(resorts, "Resort"), texts(resorts, "Group, if it has no name")))[place] == group
    blind = section(changed(art, "metrics", group_bias=bias) | {"model_data": None}, "errors")      # no positions: only the id
    assert group in texts(table(blind, "Every resort of the out-of-resort test"), "Resort")


def test_no_group_id_stands_where_a_resort_is_named(art):
    every = art["model_data"]["group_id"].unique()
    page_art = with_resorts(with_resorts(art, dict.fromkeys(every, 0.5)), dict.fromkeys(every, 0.5), "in")
    named = [cell["text"] for name in SECTIONS for one in section(page_art, name)["tables"]
             if "Resort" in [c["label"] for c in one["columns"]] for cell in column(one, "Resort")]
    assert len(named) > 2 * len(every) and not [text for text in named if re.fullmatch(r"g\d+", text)]


def test_largest_group_is_shown_with_and_without(art):
    rows = table(section(art, "stability"), "Results with and without the largest group")
    stored = art["metrics"]["largest_group_effect"]
    assert rows["rows"][0]["cells"][2]["sort"] == stored["candidate_1"]["with"]["accuracy"]
    assert rows["rows"][0]["cells"][3]["sort"] == stored["candidate_1"]["without"]["accuracy"]


def test_every_refit_is_listed_with_both_test_sets(art):
    stability, stored = section(art, "stability"), art["sensitivity"]
    checks = stored[stored["check"] != "leave_band_out"]
    refits = table(stability, "Refits, RPS")
    assert len(refits["rows"]) == 3 + len(checks) // 2                      # the frozen candidates first, for comparison
    own = checks[(checks["model"] == "candidate_1") & (checks["check"] == "fine_dem_only")].set_index(["fit", "test_set"])
    rows = [row["cells"] for row in refits["rows"] if row["cells"][0]["sort"] == "fine_dem_only"
            and row["cells"][1]["model"] == "candidate_1"]
    assert [row[2]["text"] for row in rows] == ["as frozen", "again, on such runs only"]        # side by side, on the same runs
    for row, fit in zip(rows, ("frozen", "refit")):
        assert [row[5]["sort"], row[7]["sort"]] == [own.loc[(fit, "out"), "rps"], own.loc[(fit, "in"), "rps"]]
        assert [row[4]["sort"], row[6]["sort"]] == [own.loc[(fit, "out"), "n_test"], own.loc[(fit, "in"), "n_test"]]
    assert "another scale" in refits["note"]
    assert "\"As frozen, all runs\" is mostly the kind of run" in refits["note"]
    assert "the effect of fitting without the others" in refits["note"]
    bands = table(stability, "Leaving out one longitude band")
    assert len(bands["rows"]) == (stored["check"] == "leave_band_out").sum()
    assert set(texts(bands, "Fitted")) == {"as frozen", "again, without this band"} and "out of fold" in bands["note"]
    for quick, share in ((True, "75%"), (False, "80%")):           # fitted on three folds of four, and on four of five
        assert f"about {share} of the runs" in md.bands_table(art | {"quick": quick})["note"]
    assert "fit" in md.NEEDED_COLUMNS["sensitivity"]


def test_failed_refits_say_why_and_a_file_without_rows_too(art):
    failed = art["sensitivity"].copy()
    failed["note"] = failed["note"].astype(object)
    failed.loc[0, "note"] = "it did not converge"
    assert "it did not converge" in shown(art | {"sensitivity": failed}, "stability")
    notes = art["metrics"]["notes"] | {"sensitivity": "The refits are left out."}
    html = shown(changed(art, "metrics", notes=notes) | {"sensitivity": art["sensitivity"].iloc[:0]}, "stability")
    assert "The refits are left out." in html and "Leaving out one longitude band" not in html


# ---------------------------------------------------------------- errors

def test_largest_misses_link_to_the_map(art):
    misses, stored = table(section(art, "errors"), "The 50 largest"), art["difficulty_model_errors"]
    assert len(misses["rows"]) == 50
    assert [c["sort"] for c in column(misses, "Rating less score")] == stored["error"].head(50).tolist()
    links = column(misses, "On the map")
    assert [c["href"] for c in column(misses, "Run")] == stored["osm_link"].head(50).tolist()
    assert all(cell["links"][0]["href"] == url for cell, url in zip(links, stored["map_link"]))
    kinds = stored["mapped_as"].head(50).tolist()
    assert texts(misses, "Mapped as") == kinds and set(kinds) == {"line", "area"}
    assert [cell["links"][1:] for cell in links] == [[{"text": "3D", "href": md.viewer_link(key)}] if kind == "line" else []
                                                     for key, kind in zip(stored["osm_key"], kinds)]
    assert '"3D" opens it in the 3D page' in misses["how"] and "A run area has no such link" in misses["how"]
    assert "of its way down, or of the straight line between its top and its bottom" in misses["how"]
    several = stored["member_links"].head(50).str.split().str.len().fillna(0)
    assert [len(c.get("links", [])) for c in column(misses, "Merged from")] == several.astype(int).tolist()
    assert "difficulty_model_errors.csv" in shown(art, "errors")


def page_ratings(art, keys, classes):
    """The artifacts with a 3D page of the frozen candidates that rates the runs `keys` as `classes`."""
    name = md.recommended_model(art)
    record = {"candidates_md5": art["candidates"]["candidates_md5"], "opened": True}
    return art | {"viewer": record, "page_ratings": pd.DataFrame({"osm_key": keys, name: classes})}


def test_largest_misses_show_the_rating_of_the_3d_page_beside_the_predicted_one(art):
    stored = art["difficulty_model_errors"]
    first, second = stored["osm_key"].iloc[0], stored["osm_key"].iloc[1]
    misses = table(section(page_ratings(art, [second, first], ["expert", "easy"]), "errors"), "The 50 largest")
    labels = [c["label"] for c in misses["columns"]]
    assert labels[labels.index("Predicted class") + 1] == md.PAGE_RATING
    assert texts(misses, md.PAGE_RATING) == ["easy", "expert"] + ["not on the 3D page"] * 48
    assert texts(misses, "Predicted class") == stored["predicted"].head(50).tolist()      # the other rating is as it was
    words = shown(page_ratings(art, [first], ["easy"]), "errors")
    assert "the finished model, which the 3D page shows" in words and "not on the 3D page" in words


@pytest.mark.parametrize("change", [{"viewer": None}, {"page_ratings": None},
                                    {"viewer": {"candidates_md5": "of another training", "opened": True}}])
def test_largest_misses_leave_the_3d_rating_out_when_the_3d_page_cannot_give_it(art, change):
    key = art["difficulty_model_errors"]["osm_key"].iloc[0]
    html_art = page_ratings(art, [key], ["easy"]) | change
    misses = table(section(html_art, "errors"), "The 50 largest")
    assert md.PAGE_RATING not in [c["label"] for c in misses["columns"]]
    assert "resort_viewer.py" in shown(html_art, "errors")


def test_the_table_of_3d_ratings_is_read_but_is_no_result(built):
    data_dir, path = built
    before, hashes = md.load_artifacts(path.parent), [stored_hash(path)]
    assert before["page_ratings"] is None and md.PAGE_RATINGS == f"{resort_viewer.FOLDER_NAME}/{resort_viewer.RATINGS_NAME}"
    table_path = path.parent / md.PAGE_RATINGS
    table_path.parent.mkdir(exist_ok=True)
    for classes in ("w1,easy,easy,easy", "w1,expert,expert,expert"):
        table_path.write_text(f"osm_key,candidate_1,candidate_2,candidate_3\n{classes}\n")
        build(data_dir)
        hashes.append(stored_hash(path))
    assert len(set(hashes)) == 3                                  # a new table builds the page again
    after = md.load_artifacts(path.parent)
    assert after["page_ratings"]["candidate_1"].tolist() == ["expert"]
    assert (after["found"], after["signatures"]) == (before["found"], before["signatures"])


def test_bias_of_resorts_is_the_rating_less_the_score(art):
    errors, name = section(art, "errors"), md.model_name(art, f"candidate_{art['candidates']['recommended']}")
    stored = art["metrics"]["group_bias"][f"candidate_{art['candidates']['recommended']}"]
    [bars] = figure(errors, "Resorts that rate harder").data
    assert sorted(bars.x) == pytest.approx(sorted(row["mean_residual"] for row in stored["rows"]), abs=1e-4)
    red, blue = md.ACCENT, "#257de0"
    assert list(bars.marker.color) == [red if x > 0 else blue for x in bars.x] and {red, blue} == set(bars.marker.color)
    assert name in figure(errors, "Resorts that rate harder").layout.meta["title"]
    shared = step(errors, "What the misses of a resort have in common")
    assert "opposite sign" in shared["text"] and "that the predictors miss" in shared["text"]
    assert not any("habit" in shown(art, name).lower() for name in ("summary", "errors"))
    spread = next(t for t in shared["items"] if isinstance(t, dict) and t["title"].startswith("Share of the misses"))
    assert [c["sort"] for c in column(spread, "Intraclass correlation")] == [
        art["metrics"]["group_bias"][m]["icc"] for m in CANDIDATES]


@pytest.mark.parametrize("test_set", ["out", "in"])
def test_direction_of_the_misses_and_conflicting_labels(art, test_set):
    errors = section(art, "errors")
    direction = table(errors, "Rated easier or harder", test_set)
    whole = [row["cells"] for row in direction["rows"] if row["cells"][1]["text"] == "All ratings"]
    overall = art["metrics"]["overall"][test_set]
    assert [[c["sort"] for c in cells[3:6]] for cells in whole] == [
        pytest.approx([overall[m]["under_rate"], overall[m]["accuracy"], overall[m]["over_rate"]]) for m in MODELS]
    assert [[c["sort"] for c in cells[6:]] for cells in whole] == [
        pytest.approx([overall[m]["within_one"], overall[m]["within_two"]]) for m in MODELS]
    conflict = table(errors, "Runs whose pieces disagree", test_set)
    stored = art["segments"].query("test_set == @test_set and segment == 'label_conflict'")
    assert [c["sort"] for c in column(conflict, "Runs")] == stored["n"].tolist()


# ---------------------------------------------------------------- runs without a rating

@pytest.mark.parametrize("auc, warned", [(0.565, False), (0.7, False), (0.71, True)])
def test_shift_above_the_limit_is_a_warning(art, auc, warned):
    metrics = changed(art, "metrics", score_only=art["metrics"]["score_only"] | {"covariate_shift_auc": auc})
    unrated = section(changed(metrics, "development", covariate_shift_auc=auc), "unrated")
    [cell] = column(table(unrated, "Can these runs be told"), "Area under the curve")
    assert cell["sort"] == auc and (cell["status"] == "warning") == warned
    assert ("are extrapolation" in unrated["parts"][0]["text"]) == warned


def test_a_missing_comparison_is_not_called_similar(art):
    unrated = section(changed(art, "development", covariate_shift_auc=None), "unrated")
    [cell] = column(table(unrated, "Can these runs be told"), "Area under the curve")
    words = unrated["parts"][0]["text"] + texts(table(unrated, "Can these runs be told"), "What it means")[0]
    assert cell["text"] == md.DASH and not cell.get("status") and "similar" not in words and "could not be" in words


def test_predicted_classes_of_unrated_runs(art):
    unrated, stored = section(art, "unrated"), art["metrics"]["score_only"]
    shares = table(unrated, "Predicted classes in numbers")
    assert len(shares["rows"]) == 9
    second = shares["rows"][1]["cells"]
    assert second[1]["text"] == "Unlabelled" and second[2]["sort"] == stored["n"]["unlabelled"]
    assert [c["sort"] for c in second[3:7]] == stored["candidates"]["candidate_1"]["unlabelled"]["class_shares"]


# ---------------------------------------------------------------- definitions and provenance

def test_every_metric_has_a_formula(art):
    assert set(md.FORMULAS) == set(mm.METRIC_KEYS) == set(md.METRICS)
    formulas = table(section(art, "provenance"), "Metrics")
    assert texts(formulas, "Metric") == [name for name, _, _ in md.METRICS.values()] and all(texts(formulas, "Formula"))


def test_the_headline_metrics_come_first():
    """The table of all metrics says so."""
    for table_of in (md.METRICS, md.FORMULAS):
        assert set(list(table_of)[:len(mm.HEADLINE_METRICS)]) == set(mm.HEADLINE_METRICS)
    assert list(md.METRICS) == list(md.FORMULAS)


def test_limits_call_the_predictions_of_unrated_runs_extrapolation(art):
    [point] = [text for text in step(section(art, "provenance"), "What the numbers do not show")["points"]
               if "extrapolation" in text]
    assert "freeride" in point and "no rating" in point and "section 13" in point


def test_definition_of_the_psi_names_the_floor_of_the_code(art):
    measures = table(section(art, "provenance"), "Other measures")
    text = dict(zip(texts(measures, "Measure"), texts(measures, "Definition")))["Population stability index (PSI)"]
    assert mc.PSI_FLOOR == 1e-4 and "A share under 0.0001 is raised to 0.0001" in text


def test_provenance_names_what_the_results_rest_on(art):
    html = shown(art, "provenance")
    for text in (art["candidates"]["config_hash"], art["candidates"]["git_commit"] or md.DASH, art["dataset"]["input_snapshot"],
                 art["development"]["versions"]["xgboost"], art["candidates"]["candidates_md5"], str(mc.SEED)):
        assert text in html
    for words in ("own convention", "run areas", f"fewer than {mc.MIN_SLOPE_SAMPLES} slope samples", "never the ratings",
                  "ratings of the development runs"):
        assert words in html.lower()
    assert "None" not in shown(changed(art, "candidates", git_commit=None), "provenance")


def test_the_page_says_that_run_areas_are_rated_too(art):
    points = step(section(art, "provenance"), "What the numbers do not show")["points"]
    [point] = [text for text in points if "Run areas" in text or "run areas" in text]
    assert "counts twice" in point and "one way down" in point and "dropped" not in point
    assert not re.search("areas (get|have) no prediction|rate lines only", prose(art))


def test_the_limits_name_every_reason_to_drop_a_run(art):
    [point] = [text for text in step(section(art, "provenance"), "What the numbers do not show")["points"] if "dropped" in text]
    reasons = [text for action, text in clean_dataset.RULES.values() if action == "drop"]
    assert len(reasons) > 3 and all(text in point for text in reasons)


# ---------------------------------------------------------------- building the page

@pytest.fixture
def built(quick_model_dir, tmp_path):
    """A copy of the quick run and its page: a (data folder, page path) tuple."""
    shutil.copytree(quick_model_dir, tmp_path / "copy")
    return tmp_path / "copy", tmp_path / "copy" / "model" / "quick" / md.OUTPUT_NAME


def build(data_dir, *options):
    md.main(["--data-dir", str(data_dir), "--quick", *options])


def stored_hash(path):
    return re.search(r'<meta name="rules-hash" content="([0-9a-f]{32})">', path.read_text(encoding="utf-8")).group(1)


def test_page_is_built_again_only_when_something_changed(built):
    data_dir, path = built
    path.write_text(path.read_text(encoding="utf-8") + "<!-- mark -->", encoding="utf-8")
    build(data_dir)
    assert path.read_text(encoding="utf-8").endswith("<!-- mark -->")       # up to date, so left alone
    build(data_dir, "--force")
    assert not path.read_text(encoding="utf-8").endswith("<!-- mark -->")


def test_a_removed_or_changed_file_builds_the_page_again(built):
    data_dir, path = built
    before = stored_hash(path)
    metrics = path.with_name("metrics.json")
    metrics.write_text(json.dumps(json.loads(metrics.read_text()) | {"candidates_md5": "of another freeze"}))
    build(data_dir)
    changed_hash = stored_hash(path)
    assert changed_hash != before and "earlier freeze" in visible(path.read_text(encoding="utf-8"))
    metrics.unlink()
    build(data_dir)
    assert stored_hash(path) not in (before, changed_hash) and "not available" in visible(path.read_text(encoding="utf-8"))


def test_report_writes_nothing(built, capsys):
    data_dir, path = built
    path.unlink()
    before = sorted(data_dir.rglob("*"))
    build(data_dir, "--report")
    printed = capsys.readouterr().out
    assert sorted(data_dir.rglob("*")) == before
    assert "smoke test" in printed and "Accuracy ratio" in printed


def test_a_page_that_is_too_big_is_not_written(built, monkeypatch, capsys):
    data_dir, path = built
    before = path.read_text(encoding="utf-8")
    monkeypatch.setattr(md, "MAX_PAGE_MB", 1)
    with pytest.raises(SystemExit):
        build(data_dir, "--force")
    assert "MB" in capsys.readouterr().out and path.read_text(encoding="utf-8") == before
    assert not list(path.parent.glob("tmp_*"))


def test_self_check_finds_long_traces_and_gaps(art):
    good = section(art, "data")
    assert md.page_problems("<html></html>", [good]) == []
    long = md.go.Figure(md.go.Scatter(x=list(range(md.MAX_POINTS + 1))), layout={"meta": {"title": "Long", "how": "x"}})
    unexplained = md.go.Figure(md.go.Scatter(x=[1]), layout={"meta": {"title": "Bare"}})
    fails = md.page_problems("<html></html>", [{"title": "T", "intro": "", "figures": [long, unexplained], "tables": []}])
    assert len(fails) == 2 and "Long" in fails[0] and "Bare" in fails[1]


NAN = float("nan")


@pytest.mark.parametrize("trace, wrong", [
    ({"y": [1, NAN]}, True), ({"y": np.array([1, NAN])}, True), ({"y": np.array([1, np.inf], dtype="f4")}, True),
    ({"text": ["easier 20%", f"easier {NAN:.0%}"]}, True), ({"text": f"{NAN:+.1f} points"}, True),
    ({"hovertemplate": f"RPS {-np.inf:.4f}<extra></extra>"}, True), ({"customdata": [["Peak", NAN]]}, True),
    ({"error_x": {"array": [NAN]}}, True), ({"y": [1, None], "text": ["Infinity Bowl", "NaN Ridge"]}, False),
    ({"y": np.array([1.0, 2.0]), "customdata": [["Nan Tucket", None], ["Information", 3]]}, False),
    ({"name": "Banana", "text": "infant slope, Nankai"}, False), ({"text": ["2", f"{NAN:.0f}"]}, True),
    ({"text": ["Piste inf.", "Le nan", "nan de Haut, inf. 2"], "customdata": [["Combe inf.", 1]]}, False)])
def test_self_check_finds_values_that_are_no_numbers(trace, wrong):
    """In a JSON text a NaN is null and an array is packed, so the check has to look at the values. A word is none."""
    fig = md.go.Figure(md.go.Scatter(x=[1, 2], **trace), layout={"meta": {"title": "Shares", "how": "x"}})
    fails = md.page_problems("<html></html>", [{"title": "T", "intro": "", "figures": [fig], "tables": []}])
    assert fails == (["T, Shares: a value is not a number"] if wrong else [])


def test_self_check_reads_a_heatmap_and_the_texts_around_a_figure():
    grid = md.go.Figure(md.go.Heatmap(z=np.array([[1, 2], [3, NAN]])), layout={"meta": {"title": "Grid", "how": "x"}})
    label = md.go.Figure(md.go.Scatter(x=[1]), layout={"meta": {"title": "Label", "how": f"{NAN:.0%} of the runs"}})
    axis = md.go.Figure(md.go.Scatter(x=[1]), layout={"meta": {"title": "Axis", "how": "x"}, "xaxis": {"range": [0, NAN]}})
    fails = md.page_problems("<html></html>", [{"title": "T", "intro": "", "figures": [grid, label, axis], "tables": []}])
    assert [fail.partition(":")[0] for fail in fails] == ["T, Grid", "T, Label", "T, Axis"]


def test_without_a_trained_model_there_is_no_page(tmp_path):
    with pytest.raises(SystemExit, match="train_models.py --quick"):
        build(tmp_path)


def test_page_of_a_full_run_before_the_test(art, quick_model_dir, tmp_path):
    """Until --final-test there are no test results, but the page can already show the development."""
    folder = full_run(quick_model_dir, tmp_path, "candidates.json", "development.json", "cv_results.csv", "feature_spec.json")
    md.main(["--data-dir", str(tmp_path)])
    html = visible((folder / md.OUTPUT_NAME).read_text(encoding="utf-8"))
    assert "not available" in html and "--final-test" in html and "smoke test" not in html
    assert html.count('class="candidate-card"') == 3 and "Leaderboard" in html


def test_expected_scores_come_from_the_saved_predictions(art):
    rows = art["test_predictions"].query("model == 'candidate_1' and test_set == 'out' and y == 0")
    score = mm.expected_score(rows[[f"p{k}" for k in range(4)]].to_numpy())
    quantiles = table(section(art, "test_results"), "Expected score", "out")
    first = quantiles["rows"][0]["cells"]
    assert first[2]["sort"] == len(rows) > 0
    median = [c["label"] for c in quantiles["columns"]].index("Median")
    assert first[median]["sort"] == pytest.approx(np.median(score), abs=1e-6)
