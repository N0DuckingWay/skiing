"""Tests of model_dashboard.py: what the page shows, that it needs no network, and when it is built again.

    python -m pytest difficulty_model/tests/test_model_dashboard.py
"""

import copy
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402

SECTIONS = ("summary", "data", "bands", "variables", "transforms", "development", "candidates", "test_results", "calibration",
            "comparison", "stability", "errors", "unrated", "provenance")   # all sections in page order, as in section_<name>
MODELS = ["candidate_1", "candidate_2", "candidate_3", "B0", "B1", "B2"]    # the models of every test result
CANDIDATES = MODELS[:3]                                                     # those that are no baseline
DATASET_FILES = ["difficulty_cleaning.json", "difficulty_dataset.json", "difficulty_model_data.csv"]    # shared by all runs
RESULT_FILES = ["candidates.json", "development.json", "cv_results.csv", "metrics.json", "test_predictions.csv",
                "variable_analysis.csv", "binning.json", "binning_base.json", "correlation.csv", "selection_log.csv",
                "feature_spec.json", "segments.csv", "sensitivity.csv", "difficulty_model_errors.csv"]    # of one run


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
            assert not re.search(r"\b(NaN|Infinity)\b", fig.to_json())
            assert all(len(t.x) <= 5000 for t in fig.data if getattr(t, "x", None) is not None)


def test_the_quick_page_has_no_gaps(quick_model_dir):
    html = visible(page(quick_model_dir))
    assert "not available" not in html and "None" not in html and ">nan<" not in html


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
    earlier = passing(changed(art, "candidates", candidates_md5="another"))
    assert "opens the test sets" in md.banners(earlier)[0]["text"]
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
    assert set(md.rules(art)["code_md5"]) == {"model_dashboard.py", "model_config.py", "model_metrics.py", "train_models.py",
                                              "evaluate_models.py", "clean_dataset.py", "build_dataset.py"}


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
    ("candidates", {"candidates_md5": "another"}, "earlier freeze"),
])
def test_banners_warn_about_the_test(art, name, change, words):
    good = passing(art)
    assert md.banners(good) == [] and md.banners(changed(good, "candidates", openings=[OPENING])) == []
    [banner] = md.banners(changed(good, name, **change))
    assert words in banner["text"] and words in shown(changed(good, name, **change), "summary")


def test_banner_names_the_candidate_that_failed_a_gate(art):
    good = passing(art)
    gates = copy.deepcopy(good["development"]["gates"])
    gates["checks"][3] |= {"passed": False, "message": "possible leakage, review before trusting"}
    [banner] = md.banners(changed(good, "development", gates=gates))
    assert "Candidate 2" in banner["text"] and "possible leakage" in banner["text"]


def test_only_a_quick_run_is_called_a_smoke_test(art):
    assert "smoke test, not results" in shown(art, "summary")
    assert "smoke test" not in shown(passing(art), "summary")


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


def test_runs_with_an_unknown_rating_are_counted(art):
    funnel = copy.deepcopy(art["cleaning"]["funnel"])
    funnel[3] |= {"n": 7, "n_by_class": {"unknown": 7}}
    rules = table(section(changed(art, "cleaning", funnel=funnel), "data"), "Cleaning rules")
    assert texts(rules, "Unknown")[3] == "7" and texts(rules, "Unknown")[2] == "0"


def test_texts_on_target_and_groups_are_true(art):
    dev = art["model_data"].query("status == 'model' and split == 'dev' and y == 0")
    medians = dev.groupby("y6")["slope_p90_deg"].median()
    target = step(section(art, "data"), "The target")["text"]
    assert "as steep as easy" not in target and "gentler" in target
    assert all(f"{median:.1f}" in target for median in medians)
    assert "gentler" in step(section(art | {"model_data": None}, "data"), "The target")["text"]
    assert "but for the in-resort test" in step(section(art, "data"), "Groups of runs")["text"]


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
    assert all(not re.search(r"\b(NaN|Infinity)\b", fig.to_json()) for fig in results["figures"])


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
    hidden = art["model_data"].assign(y=art["model_data"]["y"].where(art["model_data"]["split"] == "dev", 0))
    assert figure(section(art | {"model_data": hidden}, "bands"), "Steepness bands by rating").to_json() == drawn.to_json()


@pytest.mark.parametrize("diff, words", [(0.0001, "no measurable difference"), (0.01, "less accurate without"),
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
                if row["cells"][0]["text"].startswith("Tags and local context")]
    [after] = [row["cells"] for row in table(section(art | {"selection_log": log}, "variables"), "Predictors left")["rows"]
               if row["cells"][0]["text"].startswith("Tags and local context")]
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
    assert cells.z[i][j] == pytest.approx(stored.loc["slope_p95_deg", "slope_p99_deg"], abs=0.01) and abs(i - j) < 12
    assert (cells.zmin, cells.zmid, cells.zmax) == (-1, None, 1) or (cells.zmin, cells.zmax) == (-1, 1)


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
    boosted = [model for model, family in md.candidate_families(art).items() if family in ("F4", "F5")]
    assert [f.layout.meta["title"] for f in part["figures"] if "Contributions" in f.layout.meta["title"]] == [
        f"Contributions to the prediction, {md.model_name(art, model)}" for model in boosted] != []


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


@pytest.mark.parametrize("family, promise", [("F5", True), ("F4", False), ("F2", False)])
def test_only_f5_promises_that_steeper_is_never_easier(family, promise):
    assert ("never rated easier" in md.FAMILY_TEXTS[family]) and ("no guarantee" in md.FAMILY_TEXTS[family]) != promise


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
    calibration = section(art, "calibration")
    scaled = [c for c in art["candidates"]["candidates"] if c["temperature"] is not None]
    assert len(scaled) == 1
    tests, model = table(calibration, "Calibration error before and after", "out"), f"candidate_{scaled[0]['slot']}"
    stored = art["metrics"]["calibration"]["out"][model]
    assert [c["sort"] for c in column(tests, "Harder than easy")] == [
        stored[k]["thresholds"][0]["ece"] for k in ("raw", "scaled")]
    assert texts(tests, "Temperature") == ["before", "after"]
    development = table(calibration, "Temperature scaling on the development runs")
    assert texts(development, "Used") == ["yes" if art["development"]["calibration"][m]["used"] else "no" for m in CANDIDATES]
    assert "all held-out runs of repeat 1 together" in development["how"]
    none = [c | {"temperature": None} for c in art["candidates"]["candidates"]]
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
    first = checks[(checks["model"] == "candidate_1") & (checks["check"] == "fine_dem_only")].set_index("test_set")
    [row] = [row["cells"] for row in refits["rows"] if row["cells"][0]["sort"] == "fine_dem_only"
             and row["cells"][1]["model"] == "candidate_1"]
    assert [row[4]["sort"], row[6]["sort"]] == [first.loc["out", "rps"], first.loc["in", "rps"]]
    assert "another scale" in refits["note"]
    bands = table(stability, "Leaving out one longitude band")
    assert len(bands["rows"]) == (stored["check"] == "leave_band_out").sum()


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
    several = stored["member_links"].head(50).str.split().str.len().fillna(0)
    assert [len(c.get("links", [])) for c in column(misses, "Merged from")] == several.astype(int).tolist()
    assert "difficulty_model_errors.csv" in shown(art, "errors") and str(art["folder"]) in shown(art, "errors")


def test_bias_of_resorts_is_the_rating_less_the_score(art):
    errors, name = section(art, "errors"), md.model_name(art, f"candidate_{art['candidates']['recommended']}")
    stored = art["metrics"]["group_bias"][f"candidate_{art['candidates']['recommended']}"]
    [bars] = figure(errors, "Resorts that rate").data
    assert sorted(bars.x) == pytest.approx(sorted(row["mean_residual"] for row in stored["rows"]), abs=1e-4)
    red, blue = md.ACCENT, "#257de0"
    assert list(bars.marker.color) == [red if x > 0 else blue for x in bars.x] and {red, blue} == set(bars.marker.color)
    assert name in figure(errors, "Resorts that rate").layout.meta["title"]
    habits = step(errors, "Habits of the resorts")
    assert "opposite sign" in habits["text"]
    spread = next(t for t in habits["items"] if isinstance(t, dict) and t["title"].startswith("Share of the misses"))
    assert [c["sort"] for c in column(spread, "Intraclass correlation")] == [
        art["metrics"]["group_bias"][m]["icc"] for m in CANDIDATES]


@pytest.mark.parametrize("test_set", ["out", "in"])
def test_direction_of_the_misses_and_conflicting_labels(art, test_set):
    errors = section(art, "errors")
    direction = table(errors, "Called easier or harder", test_set)
    whole = [row["cells"] for row in direction["rows"] if row["cells"][1]["text"] == "All ratings"]
    overall = art["metrics"]["overall"][test_set]
    assert [[c["sort"] for c in cells[3:]] for cells in whole] == [
        pytest.approx([overall[m]["under_rate"], overall[m]["accuracy"], overall[m]["over_rate"]]) for m in MODELS]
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


def test_provenance_names_what_the_results_rest_on(art):
    html = shown(art, "provenance")
    for text in (art["candidates"]["config_hash"], art["candidates"]["git_commit"] or md.DASH, art["dataset"]["input_snapshot"],
                 art["development"]["versions"]["xgboost"], art["candidates"]["candidates_md5"], str(mc.SEED)):
        assert text in html
    for words in ("own convention", "run areas", f"fewer than {mc.MIN_SLOPE_SAMPLES} slope samples", "never the ratings",
                  "ratings of the development runs"):
        assert words in html.lower()
    assert "None" not in shown(changed(art, "candidates", git_commit=None), "provenance")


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
