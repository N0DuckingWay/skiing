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
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402

SECTIONS = ("summary", "data", "development", "test_results")   # the sections built so far, as in section_<name>
MODELS = ["candidate_1", "candidate_2", "candidate_3", "B0", "B1", "B2"]    # the models of every test result
DATASET_FILES = ["difficulty_cleaning.json", "difficulty_dataset.json", "difficulty_model_data.csv"]    # shared by all runs
RESULT_FILES = ["candidates.json", "development.json", "cv_results.csv", "metrics.json", "test_predictions.csv"]    # of one run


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


def test_figures_stay_small_and_valid(quick_model_dir):
    art = md.load_artifacts(quick_model_dir / "model" / "quick")
    for name in ("summary", "data", "development", "test_results"):
        for fig in getattr(md, f"section_{name}")(art)["figures"]:
            assert not re.search(r"\b(NaN|Infinity)\b", fig.to_json())
            assert all(len(t.x) <= 5000 for t in fig.data if getattr(t, "x", None) is not None)


def test_the_quick_page_has_no_gaps(quick_model_dir):
    html = visible(page(quick_model_dir))
    assert "not available" not in html and "None" not in html and ">nan<" not in html


def test_section_titles_are_in_page_order(art):
    assert len(md.SECTION_TITLES) == len(set(md.SECTION_TITLES)) == 14
    assert [section(art, name)["title"] for name in SECTIONS] == [md.SECTION_TITLES[i] for i in (0, 1, 5, 7)]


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
    assert art["found"] == DATASET_FILES and all(art[name] is None for name in ("candidates", "development", "cv_results",
                                                                                "metrics", "test_predictions"))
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
