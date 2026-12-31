"""Tests of group_page.py: what the page "Resort groups" shows, from which runs, and what its script does.

    python -m pytest difficulty_model/tests/test_group_page.py
"""

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import group_page as gp  # noqa: E402
import group_stats as gs  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import process_text as pt  # noqa: E402
from test_model_dashboard import ELEMENTS, PageReader  # noqa: E402

MULTI_GROUPS = ("g0", "g1", "g4", "g6", "g7", "g8", "g9", "g10")      # these get a second resort in the made-up data


@pytest.fixture(scope="module")
def frame(model_frame) -> pd.DataFrame:
    """The made-up dataset with some groups of two resorts. Change only a copy."""
    df = model_frame.copy()
    second = df["group_id"].isin(MULTI_GROUPS) & (np.arange(len(df)) % 2 == 0)
    df["resort"] = df["resort"].where(~second, df["resort"] + " East")
    return df


@pytest.fixture(scope="module")
def made(frame) -> dict:
    """What the page shows of all rated runs, with few draws. Change only a copy."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gs, "DRAWS", 99)
        return gp.compare_all(frame, opened=True, important=["slope_p90_deg", "gladed", "grp_vertical_m", "slope_p90_grp_rank"])


@pytest.fixture(scope="module")
def html(made) -> str:
    """The finished page of `made`."""
    return gp.page_html(made, {"title": "Resort groups", "freeze": "Frozen.", "subtitle": "Built.", "rules_hash": "abc",
                               "chosen_by": "Chosen by a rule.", "banners": [("A title", "A warning")]})


def view(made, name="slope_p90_deg", difficulty="all"):
    return made["data"]["variables"][name]["views"][difficulty]


# ---------------------------------------------------------------- which runs

def test_before_the_final_test_only_development_runs_count(frame):
    assert set(gp.chosen_runs(frame, opened=False)["split"]) == {"dev"}
    rated = gp.chosen_runs(frame, opened=True)
    assert len(rated) == (frame["status"] == "model").sum() and set(rated["split"]) == {"dev", "test", "test_in"}


def test_the_resorts_of_a_group_are_those_of_all_its_runs(frame):
    """A resort whose runs have no rating still makes the group one of several resorts."""
    df = frame.copy()
    unrated = df.index[(df["group_id"] == "g11") & (df["status"] == "score_only")][0]
    df.loc[unrated, "resort"] = "Next Door"
    kinds = gs.group_kinds(df)
    assert kinds["g11"] == gs.MULTI and gs.group_kinds(gp.chosen_runs(df, True))["g11"] == gs.SINGLE
    row = gp.set_facts(df, gp.chosen_runs(df, True), kinds)[gs.MULTI]
    assert row["groups"] == len(MULTI_GROUPS) + 1


def test_the_sets_add_up_to_all_rated_runs(frame, made):
    counts = [sum(row[name] for row in made["sets"].values()) for name in ("runs", "groups")]
    rated = frame[frame["status"] == "model"]
    assert counts == [len(rated), rated["group_id"].nunique()]
    everything = view(made)["runs"]
    assert everything == {kind: row["runs"] for kind, row in made["sets"].items()}
    parts = [view(made, difficulty=name)["runs"] for name in mc.CLASS_NAMES]
    assert {kind: sum(part[kind] for part in parts) for kind in gs.SETS} == everything


# ---------------------------------------------------------------- the variables

def test_every_variable_of_the_dataset_is_there_once_in_a_list(frame, made):
    columns = [column for block in mc.BLOCKS.values() for column in block]
    same = {column for column in columns if frame.loc[frame["status"] == "model", column].nunique() < 2}
    assert set(made["data"]["variables"]) == {gp.RATING_KEY, *columns} - same and set(made["left_out"]) == same
    listed = [name for _, names in made["data"]["choices"] for name in names]
    assert sorted(listed) == sorted(made["data"]["variables"]) and made["data"]["choices"][0][1][0] == gp.RATING_KEY


def test_every_variable_can_be_understood(made):
    for name, variable in made["data"]["variables"].items():
        assert len(variable["about"]) > 20 and not re.search(r"[{}†<>`]", variable["about"]), name
        assert set(variable["views"]) == {"all", *mc.CLASS_NAMES}
        if gs.is_categorical(gp.column_of(name)):
            assert 2 <= len(variable["categories"]) == len(variable["colors"]) and "unit" not in variable
        else:
            assert variable["unit"] or name in ("fall_line_ratio", "ascent_share", "sinuosity", "slope_p90_grp_rank",
                                                "slope_p90_grp_z", "steepest_100m_grp_rank", "length_grp_rank",
                                                "vertical_grp_rank", "ele_top_rel", "northness", "eastness", "aspect_spread"), name


def test_a_category_nobody_has_named_is_a_failure(frame):
    df = frame.copy()
    df.loc[df.index[0], "grooming_cat"] = "new kind"
    with pytest.raises(SystemExit, match="grooming_cat.*new kind"):
        gp.ready(df, "grooming_cat")
    assert gp.ready(frame, gs.RATING).dropna().isin(mc.CLASS_NAMES).all() and gp.ready(frame, "length_m").equals(frame["length_m"])


def test_the_colours_have_a_twin_in_the_dark_theme(made):
    used = {*gp.SET_COLORS.values(), *gp.PIE_COLORS, *md.CLASS_COLORS}
    assert used <= set(md.DARK_COLORS) and len(set(gp.PIE_COLORS)) == len(gp.PIE_COLORS)
    assert made["data"]["variables"][gp.RATING_KEY]["colors"] == list(md.CLASS_COLORS)


# ---------------------------------------------------------------- one choice of variable and difficulty

def test_a_view_holds_what_its_charts_need(frame, made):
    numbers, kinds = view(made, difficulty="easy"), view(made, "grooming_cat", "easy")
    easy = frame[(frame["status"] == "model") & (frame["y"] == 0)]
    known = easy["group_id"].map(gs.group_kinds(frame))
    assert sum(numbers["hist"]["shares"][gs.MULTI]) == pytest.approx(1, abs=1e-3)
    assert numbers["percentiles"][gs.SINGLE][49] == pytest.approx(easy.loc[known == gs.SINGLE, "slope_p90_deg"].median(), rel=1e-3)
    assert numbers["percentiles"][gs.NONE] is None or (known == gs.NONE).sum() >= gs.MIN_RUNS
    assert sum(kinds["shares"][gs.SINGLE]) == pytest.approx(1, abs=1e-3) and "hist" not in kinds and "shares" not in numbers


def test_the_measures_under_the_charts_are_those_of_group_stats(frame, made):
    rated = frame[(frame["status"] == "model") & (frame["y"] == 1)]
    raw = made["results"]["slope_p90_deg"]["intermediate"]
    kinds, sizes = gs.group_kinds(frame), gs.size_classes(frame.loc[frame["status"] == "model", "group_id"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gs, "DRAWS", 99)
        assert raw == gs.compare(rated["slope_p90_deg"], rated["group_id"], kinds, sizes)
    rows = {row["name"]: row for row in view(made, difficulty="intermediate")["measures"]}
    assert list(rows) == ["Kolmogorov-Smirnov distance D", "Cramér's V", "Pearson's chi-squared", "Population stability index (PSI)",
                          "Difference of the medians"]
    first, second, third = (rows[name] for name in list(rows)[:3])
    assert first["value"] == f"{raw['ks']:.3f}" and first["chance"] == f"{raw['ks_chance']:.3f}"
    assert (first["group_p"], first["run_p"]) == (md.FORMATS["p"](raw["ks_group_p"]), md.FORMATS["p"](raw["ks_p"]))
    assert second["value"] == f"{raw['v']:.3f}" and second["run_p"] == md.DASH and third["group_p"] == md.DASH
    assert "with 1 degree of freedom" in view(made, "gladed")["measures"][1]["says"] and "degrees of" in third["says"]
    assert [row["name"] for row in view(made, "gladed")["measures"]] == list(rows)[1:4]        # no order, so no D and no median


@pytest.mark.parametrize("p, status, words", [
    (0.03, "differs", "Different."), (0.05, "unclear", "No clear difference."), (0.6, "unclear", "No clear difference.")])
def test_the_verdict_goes_by_the_groups(p, status, words):
    measures = {"ks": 0.2, "ks_p": 1e-9, "ks_chance": 0.21, "ks_group_p": p, "v_group_p": 0.001, "groups_multi": 17,
                "groups_single": 90, "n_single": 900, "n_multi": 300}
    got = gp.verdict_of("slope_p90_deg", "easy", measures)
    assert got["status"] == status and got["title"] == words and "rated easy" in got["text"]
    assert "the Kolmogorov-Smirnov distance D is 0.200" in got["text"] and "two sets" not in got["text"]
    assert ("17 groups" in got["text"]) == (status == "unclear")
    swapped = measures | {"v": 0.1, "v_chance": 0.09, "v_group_p": p, "ks_group_p": 0.9}
    assert gp.verdict_of("gladed", "all", swapped)["status"] == status                         # of a category V counts


def test_no_verdict_where_the_answer_is_built_in(made):
    for name, difficulty in (("grp_vertical_m", "all"), ("grp_vertical_m", "easy"), ("slope_p90_grp_rank", "all")):
        shown = view(made, name, difficulty)
        assert shown["verdict"]["status"] == "none"
        assert {row[p] for row in shown["measures"] for p in ("group_p", "run_p", "chance")} == {md.DASH}
        assert shown["measures"][0]["value"] != md.DASH                                       # how far apart they are is still told
    assert view(made, "slope_p90_grp_rank", "easy")["verdict"]["status"] in ("differs", "unclear")


@pytest.mark.parametrize("reason, words", [("no_runs", "no run"), ("few_runs", "12 runs"), ("few_groups", "3 groups"),
                                           ("one_value", "same value")])
def test_too_little_data_is_said_in_words(reason, words):
    measures = {"n_single": 400, "n_multi": {"no_runs": 0, "few_runs": 12}.get(reason, 50), "groups_single": 90,
                "groups_multi": 3 if reason == "few_groups" else 8, "reason": reason}
    got = gp.verdict_of("length_m", "expert", measures)
    assert got["status"] == "none" and words in got["text"] and gp.measure_rows("length_m", "expert", measures) == []


MEASURED = {"n_single": 900, "n_multi": 300, "groups_single": 90, "groups_multi": 17, "ks": 0.21, "ks_p": 0.011, "ks_chance": 0.12,
            "ks_group_p": 0.013, "v": 0.31, "v_chance": 0.14, "v_group_p": 0.015, "chi2": 41.25, "chi2_df": 9, "chi2_p": 0.017,
            "psi": 0.051, "median_single": 6.64, "median_multi": 11.71}      # made up: every measure is another number


def test_every_measure_stands_in_its_own_row_and_place():
    rows = {row["name"]: [row[place] for place in ("value", "chance", "group_p", "run_p")]
            for row in gp.measure_rows("along_over_20_pct", "all", MEASURED)}
    assert rows == {
        "Kolmogorov-Smirnov distance D": ["0.210", "0.120", "0.013", "0.011"], "Cramér's V": ["0.310", "0.140", "0.015", md.DASH],
        "Pearson's chi-squared": ["41.2", md.DASH, md.DASH, "0.017"],
        "Population stability index (PSI)": ["0.051", md.DASH, md.DASH, md.DASH],
        "Difference of the medians": ["+5.07 points", md.DASH, md.DASH, md.DASH]}


def test_the_medians_are_told_of_the_right_groups_and_in_their_unit():
    """Several less one. A difference of two percentages is in points, or it would read as a relative change."""
    last = gp.measure_rows("along_over_20_pct", "all", MEASURED)[-1]
    assert "6.64% in groups with one resort and 11.7% in groups with several" in last["says"]
    swapped = MEASURED | {"median_single": 700.0, "median_multi": 512.0}
    assert gp.measure_rows("length_m", "all", swapped)[-1]["value"] == "-188 m"
    assert gp.measure_rows("n_parts", "all", MEASURED | {"median_single": 1.0, "median_multi": 2.0})[-1]["value"] == "+1 part"


def test_bins_of_unequal_size_are_not_called_equal():
    def bins(**change):
        rows = gp.measure_rows("slope_50_90_pct", "easy", MEASURED | change)
        return next(row["says"] for row in rows if row["name"] == "Cramér's V")

    assert "10 bins with about equal numbers of runs" in bins()
    assert "2 bins" in bins(chi2_df=1) and "about equal" not in bins(chi2_df=1) and "same value" in bins(chi2_df=1)


def test_the_rating_of_one_difficulty_is_one_value_by_choice(made):
    assert "chosen by" in view(made, gp.RATING_KEY, "easy")["verdict"]["text"]
    assert view(made, gp.RATING_KEY)["verdict"]["status"] in ("differs", "unclear")


def test_what_is_left_out_is_said(frame):
    df = frame.copy()
    df["slope_50_90_pct"] = np.where(np.arange(len(df)) % 10 == 0, 5.0 + np.arange(len(df)) % 7, 0.0)
    df.loc[df.index % 8 == 0, "length_m"] = np.nan
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gs, "DRAWS", 19)
        made = gp.compare_all(df, opened=True, important=["length_m"])
    zeros, gaps = view(made, "slope_50_90_pct"), view(made, "length_m")
    own = df.loc[(df["status"] == "model") & (df["group_id"].map(gs.group_kinds(df)) == gs.MULTI), "slope_50_90_pct"]
    assert "at 0" in zeros["notes"][0] and f"{(own == 0).mean():.1%} (several resorts)" in zeros["notes"][0]
    assert f"{(own > 0).sum()} (several resorts)" in zeros["notes"][0]
    assert zeros["hist"]["edges"][0] > 0 and zeros["runs"] == {kind: row["runs"] for kind, row in made["sets"].items()}
    assert "without a value" in gaps["notes"][0] and view(made)["notes"] == []


def test_an_empty_chart_says_why():
    """No Q-Q plot without the groups with several resorts, and no word of a missing value where all runs are at 0."""
    kinds = pd.Series([gs.SINGLE] * 60 + [gs.MULTI] * 60 + [gs.NONE] * 40)
    measures = {"n_single": 60, "n_multi": 60, "groups_single": 9, "groups_multi": 9, "reason": "one_value"}

    def gaps(values):
        shown = gp.view_of(pd.Series(values, dtype=float), kinds, "slope_50_90_pct", "easy", measures)
        return shown["gaps"], shown

    some = [1.0 + i % 7 for i in range(160)]
    assert gaps(some)[0] == {"histogram": "", "quantiles": ""}
    few, shown = gaps(some[:40] + [0.0] * 55 + some[95:120] + [0.0] * 40)
    assert few["histogram"] == "" and shown["percentiles"][gs.MULTI] is None
    assert "40 runs in groups with one resort and 25 in groups with several" in few["quantiles"]
    zeros = gaps([0.0] * 160)[0]
    assert "at 0" in zeros["histogram"] and "at 0" in zeros["quantiles"]
    assert "no run" in gaps([np.nan] * 160)[0]["histogram"].lower()
    [note] = gaps(some[:120] + [3.0] * 10 + [np.nan] * 30)[1]["notes"][1:]
    assert "10 runs" in note and "no named resort" in note.lower() and "Q-Q" in note


def test_one_value_among_the_compared_runs_is_not_said_of_all(made):
    measures = {"n_single": 400, "n_multi": 50, "groups_single": 90, "groups_multi": 8, "reason": "one_value"}
    assert "one resort" in gp.verdict_of("glacier_inside_pct", "intermediate", measures)["text"]


# ---------------------------------------------------------------- the table at the top

def test_the_table_at_the_top(made):
    table = gp.top_table(made["results"], made["important"])
    labels = [column["label"] for column in table["columns"]]
    rows = {row["cells"][0]["text"]: dict(zip(labels, row["cells"])) for row in table["rows"]}
    assert list(rows) == ["Official rating", "slope_p90_deg", "gladed", "grp_vertical_m", "slope_p90_grp_rank"]
    steep, raw = rows["slope_p90_deg"], made["results"]["slope_p90_deg"]
    assert steep["Variable"]["href"] == "#v=slope_p90_deg" and steep["Variable"]["title"].startswith("90%")
    assert steep["KS distance D"]["sort"] == raw["all"]["ks"] and steep["Expert"]["sort"] == raw["expert"]["ks"]
    every = {"KS distance D": "ks", "Cramér's V": "v", "Chance reaches": "ks_chance", "p, groups relabelled": "ks_group_p",
             "p, runs independent": "ks_p", "Pearson's chi-squared": "chi2", "PSI": "psi"}
    assert {label: steep[label]["sort"] for label in every} == {label: raw["all"][name] for label, name in every.items()}
    of_category = {"Chance reaches": "v_chance", "p, groups relabelled": "v_group_p", "p, runs independent": "chi2_p"}
    assert {label: rows["gladed"][label]["sort"] for label in of_category} == {
        label: made["results"]["gladed"]["all"][name] for label, name in of_category.items()}
    differs = [name for name in mc.CLASS_NAMES if raw[name].get("ks_group_p", 1) < gs.ALPHA]
    assert steep["Differs at"]["text"] == (", ".join(differs) or "none of the four")
    assert rows["gladed"]["KS distance D"]["text"] == md.DASH and rows["gladed"]["Easy"]["sort"] == raw_v(made, "gladed", "easy")
    built_in = rows["grp_vertical_m"]
    assert built_in["Differs at"]["text"] == "no verdict" and built_in["Easy"]["detail"] == "" != built_in["KS distance D"]["text"]
    assert built_in["p, groups relabelled"]["text"] == md.DASH
    assert rows["slope_p90_grp_rank"]["p, groups relabelled"]["text"] == md.DASH != rows["slope_p90_grp_rank"]["Easy"]["detail"]
    assert rows["Official rating"]["Easy"]["detail"] == "one value"


def raw_v(made, name, difficulty):
    return made["results"][name][difficulty]["v"]


def test_the_note_counts_the_p_values_that_chance_gives(made):
    note = gp.top_table(made["results"], made["important"])["note"]
    tested = [measures for column in made["important"] for name, measures in made["results"][column].items()
              if name != "all" and "reason" not in measures and gs.has_verdict(column, False)]
    assert f"{len(tested)} " in note and f"about {len(tested) * gs.ALPHA:.0f}" in note


def test_the_usual_p_value_is_judged_by_what_it_does_here(made):
    """How many comparisons each p value calls different is counted, not claimed."""
    tested = [(measures["v_group_p" if gs.is_categorical(column) else "ks_group_p"],
               measures["chi2_p" if gs.is_categorical(column) else "ks_p"])
              for column, own in made["results"].items() for name, measures in own.items()
              if "reason" not in measures and gs.has_verdict(column, name == "all")]
    groups, runs = (np.mean([pair[i] < gs.ALPHA for pair in tested]) for i in (0, 1))
    assert gp.called_different(made["results"]) == {
        "tested": len(tested), "groups": pytest.approx(groups), "runs": pytest.approx(runs)}
    first = gp.points_to_know(made)[0]
    assert f"{runs:.0%} of the {len(tested)} comparisons" in first and f"{groups:.0%}" in first


def test_the_size_classes_are_named(made):
    assert "under 30, 30 to 74, 75 to 149, 150 to 249, and 250 or more" in gp.points_to_know(made)[1]


# ---------------------------------------------------------------- the page

def test_the_page_is_whole(html, made):
    read = PageReader(html)
    names = [name for name, _, _ in walk(read.open[0])]
    assert names.count("select") == 2 and names.count("details") >= 1 and "A warning" in html
    assert 'aria-current="page">Resort groups' in html and '<meta name="rules-hash" content="abc">' in html
    assert not re.search(r"\bNaN\b|{{|{%", "".join(script for script in read.scripts if len(script) < 1e6))
    ids = [attributes["id"] for _, attributes, _ in walk(read.open[0]) if "id" in attributes]
    assert len(ids) == len(set(ids))
    for address in re.findall(r'href="#v=(\w+)"', html):
        assert address in made["data"]["variables"]
    for file, step in re.findall(r'href="(\w+\.html)#(\w+)"', html):
        assert file == md.PAGES["process"][0] and step in {step.key for step in pt.STEPS}
    own = html.replace(md.get_plotlyjs(), "")
    assert len(own) < len(html) and not re.search(r'(src|href)="https?://', own)               # it needs no network


def walk(element):
    yield element
    for child in element[2]:
        if isinstance(child, list):
            yield from walk(child)


def test_the_groups_of_several_resorts_are_listed(frame, made):
    [largest, *rest] = made["multi_groups"]
    rated = frame[frame["status"] == "model"]
    assert len(rest) + 1 == len(MULTI_GROUPS) and largest["runs"] == (rated["group_id"] == "g1").sum()
    assert largest["resorts"] == "Resort 1, Resort 1 East"
    assert sum(row["share"] for row in made["multi_groups"]) == pytest.approx(1)
    assert any("Resort 1, Resort 1 East" in point and f"{largest['share']:.0%}" in point for point in gp.points_to_know(made))


def test_a_resort_of_unrated_runs_counts_in_the_whole_comparison(frame):
    df = frame.copy()
    df.loc[df.index[(df["group_id"] == "g11") & (df["status"] == "score_only")][0], "resort"] = "Next Door"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gs, "DRAWS", 9)
        patch.setattr(gp, "all_columns", lambda: ["length_m"])
        found = gp.compare_all(df, opened=True, important=["length_m"])
    assert found["sets"][gs.MULTI]["groups"] == found["results"]["length_m"]["all"]["groups_multi"] == len(MULTI_GROUPS) + 1


def test_names_counted_as_one_resort_are_listed(frame):
    df = frame.copy()
    df.loc[df["group_id"] == "g11", "resort"] = np.where(np.arange((df["group_id"] == "g11").sum()) % 2, "Alpental", "Summit West")
    own = df[(df["group_id"] == "g11") & (df["status"] == "model")]
    for opened in (True, False):                                                              # the runs that are compared, no others
        [row] = gp.joined_groups(df, gp.chosen_runs(df, opened))
        assert row == {"resort": "The Summit at Snoqualmie", "names": "Alpental, Summit West",
                       "runs": len(own) if opened else int((own["split"] == "dev").sum())}
    assert gp.joined_groups(frame, frame) == []
    assert "Alpental" not in gp.unknown_names(df) and "Sugarloaf" in gp.unknown_names(df)


# ---------------------------------------------------------------- whole runs of the script

@pytest.fixture
def folder(quick_model_dir, tmp_path) -> Path:
    """A copy of the folder of the quick run."""
    shutil.copytree(quick_model_dir, tmp_path / "copy")
    return tmp_path / "copy"


def test_a_quick_run_uses_development_runs_and_says_so(folder, monkeypatch):
    monkeypatch.setattr(gs, "DRAWS", 19)
    page = folder / "model" / "quick" / gp.OUTPUT_NAME
    gp.main(["--data-dir", str(folder), "--quick", "--force"])
    html = page.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const DATA = (.*);\n", html)[1])
    dev = (mc.read_table(folder / "model" / "difficulty_model_data.csv")["split"] == "dev").sum()
    assert sum(data["variables"]["slope_p90_deg"]["views"]["all"]["runs"].values()) == dev
    assert md.BANNER_TITLES["quick"] in html and gp.CLOSED_TITLE in html and not (folder / "model" / gp.OUTPUT_NAME).exists()


def test_it_is_built_again_only_when_something_changed(folder, monkeypatch, caplog, capsys):
    monkeypatch.setattr(gs, "DRAWS", 19)
    page, arguments = folder / "model" / "quick" / gp.OUTPUT_NAME, ["--data-dir", str(folder), "--quick"]
    before = page.stat().st_mtime_ns                                                          # the fixture has built it
    with caplog.at_level("INFO"):
        gp.main(arguments)
    assert page.stat().st_mtime_ns == before and "up to date" in caplog.text
    gp.main([*arguments, "--report"])
    assert page.stat().st_mtime_ns == before and "slope" in capsys.readouterr().out
    metrics = folder / "model" / "quick" / "metrics.json"
    metrics.write_text(metrics.read_text() + "\n")
    gp.main(arguments)
    assert page.stat().st_mtime_ns > before


def test_every_script_counts_for_whether_it_is_up_to_date():
    found = gp.rules({"quick": False, "signatures": {}})["code_md5"]
    assert {"group_page.py", "group_stats.py", "process_text.py", "model_dashboard.py", "elevation.py"} <= set(found)


def test_results_of_other_candidates_do_not_choose_the_variables(folder):
    path = folder / "model" / "quick" / "metrics.json"
    before = gp.read_inputs(folder, quick=True)
    assert before["important"] == gs.important_variables(json.loads(path.read_text())["interpretation"]["importance"],
                                                         gp.all_columns(), gp.TOP_PREDICTORS) and not gp.warnings_of(before)[2:]
    path.write_text(json.dumps(json.loads(path.read_text()) | {"candidates_md5": "of others"}))
    after = gp.read_inputs(folder, quick=True)
    analysis = pd.read_csv(folder / "model" / "quick" / "variable_analysis.csv")
    assert after["important"] == gs.strongest_variables(analysis, gp.all_columns(), gp.TOP_STRONGEST)
    assert after["metrics"] is None and md.BANNER_TITLES["results"] in [title for title, _ in gp.warnings_of(after)]


def test_without_data_or_models_it_says_what_to_run(tmp_path, folder):
    with pytest.raises(SystemExit, match="clean_dataset.py"):
        gp.main(["--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="train_models.py"):
        gp.main(["--data-dir", str(folder)])                                                  # there are results of a quick run only


OPENING = {"opened_at": "2026-12-24T10:00:00+00:00", "completed_at": "2026-12-24T10:05:00+00:00"}


@pytest.fixture
def full(folder) -> Path:
    """The folder with the results of the quick run in the place of a full one, whose candidates were tested."""
    for name in ("candidates.json", "development.json", "metrics.json", "variable_analysis.csv"):
        shutil.copy(folder / "model" / "quick" / name, folder / "model" / name)
    change_candidates(folder, openings=[OPENING])
    return folder


def change_candidates(folder, openings, **keys):
    """Give candidates.json these openings, for its own candidates unless they name others, and other keys (None takes one out)."""
    path = folder / "model" / "candidates.json"
    frozen = json.loads(path.read_text())
    frozen |= {"openings": [{"candidates_md5": frozen.get("candidates_md5")} | opening for opening in openings]} | keys
    path.write_text(json.dumps({key: value for key, value in frozen.items() if value is not None}))


def test_the_test_lock(full, monkeypatch):
    """The runs of the test sets count only once clean_dataset.py says that their test is done, and never in a quick run."""
    monkeypatch.setattr(gp.clean_dataset, "final_test_done", lambda *about: True)
    assert not gp.read_inputs(full, quick=True)["opened"]
    assert gp.read_inputs(full, quick=False)["opened"]
    monkeypatch.setattr(gp.clean_dataset, "final_test_done", lambda *about: False)
    closed = gp.read_inputs(full, quick=False)
    assert not closed["opened"] and gp.CLOSED_TITLE in [title for title, _ in gp.warnings_of(closed)]


@pytest.mark.parametrize("openings, keys, words", [
    ([], {}, "have not been opened yet"), ([OPENING], {}, "other runs than the dataset"),
    ([OPENING | {"completed_at": None}], {}, "not finished"), ([OPENING | {"candidates_md5": "of others"}], {}, "earlier candidates"),
    ([OPENING], {"candidates_md5": None}, "nobody can tell")])
def test_why_the_test_runs_are_left_out(full, openings, keys, words):
    """Each state of the test has its own reason. Only the first one is about a test that is still to come."""
    change_candidates(full, openings, **keys)
    monkey = json.loads((full / "model" / "candidates.json").read_text())
    if words.startswith("other runs"):                                                        # they were tested on another dataset
        change_candidates(full, openings, data_signature="of another dataset")
    inputs = gp.read_inputs(full, quick=False)
    text = dict(gp.warnings_of(inputs))[gp.CLOSED_TITLE]
    assert not inputs["opened"] and words in text and "development runs only" in text and len(monkey["openings"]) == len(openings)


def test_it_is_said_what_most_important_means(folder, html, made):
    path = folder / "model" / "quick" / "metrics.json"
    assert "shuffled" in gp.read_inputs(folder, quick=True)["chosen_by"]
    path.unlink()
    alone = gp.read_inputs(folder, quick=True)["chosen_by"]
    assert "information value" in alone and str(gp.TOP_STRONGEST) in alone
    assert "<p class=\"how\">Chosen by a rule." in html


def test_nothing_in_the_data_ends_the_script():
    assert "</" not in gp.as_js({"name": "</script><b>"}) and json.loads(gp.as_js({"name": "</script>"})) == {"name": "</script>"}


def test_a_mistake_stops_the_build(html, made):
    assert gp.page_problems(html, made) == []
    broken = json.loads(json.dumps(made["data"]))
    broken["variables"]["slope_p90_deg"]["views"]["all"]["hist"]["shares"][gs.SINGLE][0] += 0.2
    broken["variables"]["gladed"]["views"]["easy"]["shares"][gs.MULTI][0] += 0.2
    del broken["variables"]["length_m"]["views"]["expert"]
    problems = gp.page_problems(html, made | {"data": broken})
    assert len(problems) == 3 and "slope_p90_deg" in problems[0]


# ---------------------------------------------------------------- the script of the page

@pytest.fixture
def visit(tmp_path, html):
    """What a visit to the page notes: a function of the address and of the visit, which calls tell()."""
    browser = pytest.importorskip("test_resort_page")
    if not Path(browser.JSC).exists():
        pytest.skip("needs the JavaScript engine of macOS")
    read = PageReader(html)
    scripts = [script for script in read.scripts if len(script) < 1e6 or "const DATA" in script]

    def run(story, start=""):
        before = "\n".join([
            f"const IDS=[],HIDDEN=[],HASH={json.dumps(start)},FILES={{}};", browser.BROWSER,
            f"const HTML={json.dumps(read.open[0])};", ELEMENTS, DRAWER, *scripts, "told_all.fire('DOMContentLoaded');"])
        return browser.run_js(tmp_path, f"const told = []; {VISIT}\n{story}\nprint(JSON.stringify(told));", before)

    return run


DRAWER = """
const LAST = {};                        // the last figure of each box
Object.defineProperty(Tag.prototype, "within", { get() { return this.children.flatMap(tag => [tag, ...tag.within]); } });
Tag.prototype.is = () => false;         // what the script of the page made itself is in no selector
Plotly.react = (box, data, layout, config) => { LAST[box.id] = JSON.parse(JSON.stringify({ data, layout, config })); };
"""
VISIT = """
const tell = () => told.push({ hash: location.hash, variable: at("variable").value, difficulty: at("difficulty").value,
  about: at("about").textContent, verdict: at("verdict").text, numbers: !at("numbers").hidden, kinds: !at("kinds").hidden,
  measures: at("measures").text, table: at("values").text, notes: at("notes").text, figures: JSON.parse(JSON.stringify(LAST)) });
const pick = (id, value) => { at(id).value = value; at(id).onchange({ target: at(id) }); page.fire("hashchange"); };
const come = hash => { location.hash = hash; page.fire("hashchange"); };
"""


def test_the_page_opens_with_the_most_important_number(visit, made):
    [seen] = visit("tell();")
    assert seen["hash"] == "#v=slope_p90_deg&d=all" and seen["variable"] == "slope_p90_deg" and seen["numbers"] and not seen["kinds"]
    assert seen["about"] == made["data"]["variables"]["slope_p90_deg"]["about"]
    bars, quantiles = seen["figures"]["histogram"], seen["figures"]["quantiles"]
    shares = view(made)["hist"]["shares"]
    drawn = {trace["name"]: trace for trace in bars["data"] if trace["type"] == "bar"}
    assert drawn["One resort"]["y"] == shares[gs.SINGLE] and drawn["Several resorts"]["y"] == shares[gs.MULTI]
    assert bars["layout"]["barmode"] == "overlay" and drawn["One resort"]["opacity"] < 1
    points = {trace["name"]: trace for trace in quantiles["data"]}
    assert points["Several resorts"]["x"] == view(made)["percentiles"][gs.SINGLE]
    assert points["Several resorts"]["y"] == view(made)["percentiles"][gs.MULTI]
    line = points["Alike"]
    assert line["x"] == line["y"] and line["mode"] == "lines"
    for name in ("histogram", "quantiles"):                                                   # plotly refuses what it doesn't know
        figure = seen["figures"][name]
        assert not md.has_nan(go.Figure(data=figure["data"], layout=figure["layout"]))
    assert view(made)["verdict"]["title"] in seen["verdict"] and "Kolmogorov-Smirnov distance D" in seen["measures"]


def test_the_tables_under_the_charts_have_every_value_under_its_heading(visit, made):
    [[measures, values]] = visit("""
        const cells = id => at(id).children.flatMap(part => part.children.map(row => row.children.map(cell => cell.textContent)));
        told.push([cells("measures"), cells("values")]);""")
    head, *rows = measures
    keys = {"Measure": "name", "Value": "value", "Chance reaches": "chance", "p, groups relabelled": "group_p",
            "p, runs independent": "run_p", "How to read it": "says"}
    assert [dict(zip(head, row)) for row in rows] == [
        {label: row[key] for label, key in keys.items()} for row in view(made)["measures"]]
    head, *rows = values
    assert head == ["Groups with", "10% are below", "25% are below", "Median", "75% are below", "90% are below"]
    names = {gp.SET_NAMES[kind]: own for kind, own in view(made)["percentiles"].items() if own}
    assert [row[0] for row in rows] == list(names)
    for name, *cells in rows:
        shown = [float(cell.removesuffix(" degrees")) for cell in cells]
        assert shown == pytest.approx([names[name][at - 1] for at in (10, 25, 50, 75, 90)], rel=0.006)


def test_the_end_bars_say_that_they_hold_more(visit, made):
    [seen] = visit("tell();")
    hist = view(made)["hist"]
    assert hist["below"] and hist["above"]
    ranges = seen["figures"]["histogram"]["data"][0]["customdata"]
    assert ranges[0].startswith("under ") and ranges[-1].endswith(" degrees or more") and " to " in ranges[1]
    assert float(ranges[0].split()[1]) == pytest.approx(hist["edges"][1], rel=0.006)
    assert float(ranges[-1].split()[0]) == pytest.approx(hist["edges"][-2], rel=0.006)


def test_a_click_in_the_table_at_the_top_leads_to_the_charts(visit):
    seen = visit("""
        at("choice").scrollIntoView = () => told.push("scrolled");
        const link = at("important").querySelectorAll("a").find(a => a.getAttribute("href") === "#v=gladed");
        at("important").onclick({ target: at("important") }); told.push("nothing yet");
        at("important").onclick({ target: link }); told.push(document.activeElement.id);""")
    assert seen == ["nothing yet", "scrolled", "variable"]


def test_a_choice_without_anything_to_draw_has_no_empty_table(visit):
    seen = visit("""
        const own = DATA.variables.slope_p90_deg.views.expert;
        own.hist = null; own.percentiles = { single: null, multi: null, none: null };
        own.gaps = { histogram: "All at 0.", quantiles: "None." };
        told.push(at("charted").hidden); pick("difficulty", "expert");
        told.push(at("charted").hidden, at("histogram-gap").textContent, at("quantiles-gap").textContent);""")
    assert seen == [False, True, "All at 0.", "None."]


def test_a_screen_reader_hears_the_verdict_and_knows_the_headings(visit, html):
    assert re.search(r'<p id="verdict"[^>]*aria-live="polite"', html)
    [scopes] = visit("""told.push(at("measures").children[0].children[0].children.map(cell => cell.scope));""")
    assert scopes == ["col"] * 6


def test_a_category_is_shown_in_pies_of_the_same_colours(visit, made):
    seen = visit("""tell(); pick("variable", "grooming_cat"); tell(); pick("difficulty", "expert"); tell();
                    pick("variable", "slope_p90_deg"); tell();""")
    assert [(step["numbers"], step["kinds"]) for step in seen] == [(True, False), (False, True), (False, True), (True, False)]
    assert seen[2]["hash"] == "#v=grooming_cat&d=expert" and seen[3]["hash"] == "#v=slope_p90_deg&d=expert"
    pies = [seen[2]["figures"][f"pie-{kind}"]["data"][0] for kind in gs.SETS]
    shown = view(made, "grooming_cat", "expert")["shares"]
    for kind, pie in zip(gs.SETS, pies):
        assert pie["type"] == "pie" and pie["values"] == shown[kind] and pie["sort"] is False
        assert pie["labels"] == made["data"]["variables"]["grooming_cat"]["categories"]
        assert pie["marker"]["colors"] == made["data"]["variables"]["grooming_cat"]["colors"] == pies[0]["marker"]["colors"]
        assert not md.has_nan(go.Figure(data=[pie]))
    assert "untagged" in seen[2]["table"] and "%" in seen[2]["table"]


def test_an_address_opens_a_choice_and_a_wrong_one_changes_nothing(visit):
    seen = visit("""tell(); come("#v=length_m"); tell(); come("#v=nonsense&d=easy"); tell(); come("#d=toString&v=toString"); tell();
                    come(""); tell();""", "#v=gladed&d=advanced")
    assert [step["hash"] for step in seen] == ["#v=gladed&d=advanced", "#v=length_m&d=advanced", "#v=length_m&d=easy",
                                               "#v=length_m&d=easy", "#v=length_m&d=easy"]
    assert [step["difficulty"] for step in seen] == ["advanced", "advanced", "easy", "easy", "easy"]


def test_a_chart_keeps_its_height(visit):
    """Plotly drops the height of the layout when it fits a figure to its box, so the box needs one."""
    seen = visit("""tell(); pick("variable", "gladed");
                    told.push(["histogram", "quantiles", "pie-single"].map(id => at(id).style.height));""")
    assert seen[1] == [f"{gp.CHART_HEIGHT}px"] * 2 + [f"{gp.PIE_HEIGHT}px"]
    assert seen[0]["figures"]["histogram"]["layout"]["height"] == gp.CHART_HEIGHT


def test_a_chart_that_was_hidden_while_the_window_changed_gets_its_new_width(visit):
    seen = visit("""
        const box = at("histogram"), resized = () => ACTS.splice(0).filter(act => act.startsWith("resize"));
        box.clientWidth = 600; at("quantiles").clientWidth = 600; go(); resized();
        pick("difficulty", "easy"); told.push(resized()); pick("variable", "gladed"); box.clientWidth = 400;
        pick("variable", "length_m"); told.push(resized()); pick("difficulty", "expert"); told.push(resized());""")
    assert seen == [[], ["resize histogram"], []]


@pytest.mark.parametrize("value, unit, sign, text", [
    (24.126, "degrees", False, "24.1 degrees"), (1531.6, "m", True, "+1,532 m"), (-0.0312, "", True, "-0.0312"), (0, "%", True, "0%"),
    (12.54, "%", False, "12.5%"), (0.00001, "", False, "0.0000"), (1.0, "parts", False, "1 part"), (81.0, "parts", False, "81 parts"),
    (2.5, "parts", True, "+2.50 parts")])
def test_numbers_have_three_digits_that_count(value, unit, sign, text):
    assert gp.number_text(value, unit, sign) == text


def test_the_theme_changes_the_colours(visit):
    seen = visit("""tell(); at("theme").onclick(); tell(); pick("variable", "gladed"); tell(); at("theme").onclick(); tell();""")
    light, dark = (step["figures"]["histogram"]["data"][0]["marker"]["color"] for step in seen[:2])
    assert light == gp.SET_COLORS[gs.SINGLE] and dark == md.DARK_COLORS[light]
    pies = [step["figures"]["pie-single"]["data"][0]["marker"]["colors"][0] for step in seen[2:]]
    assert pies == [md.DARK_COLORS[gp.PIE_COLORS[0]], gp.PIE_COLORS[0]]


def test_sets_without_enough_runs_leave_a_gap_and_no_error(visit, made, html, tmp_path):
    """Of made-up views: no percentiles of a set, no runs of a set, and no runs at all."""
    seen = visit("""
        const own = DATA.variables.slope_p90_deg.views;
        own.easy.percentiles.none = null; own.easy.hist.shares.none = null; own.easy.runs.none = 0;
        own.advanced.percentiles.multi = null; own.advanced.percentiles.none = own.advanced.percentiles.single;
        own.expert.hist = null; own.expert.percentiles.single = null;
        DATA.variables.gladed.views.easy.shares.none = null;
        for (const d of ["easy", "advanced", "expert"]) { pick("difficulty", d); tell(); }
        const gaps = [at("histogram-gap").hidden, at("quantiles-gap").hidden];
        pick("difficulty", "advanced"); const main = [at("histogram-gap").hidden, at("quantiles-gap").hidden];
        pick("variable", "gladed"); pick("difficulty", "easy"); tell();
        told.push([gaps, main, at("pie-none-gap").hidden, at("pie-none").hidden]);""")
    names = [[trace["name"] for trace in step["figures"]["quantiles"]["data"]] for step in seen[:1]]
    assert "No named resort" not in names[0] and "Several resorts" in names[0]
    assert "No named resort" not in {trace["name"] for trace in seen[0]["figures"]["histogram"]["data"]}
    assert seen[4] == [[False, False], [True, False], False, True]      # without the groups that are compared there is no Q-Q plot
