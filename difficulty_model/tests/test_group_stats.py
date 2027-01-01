"""Tests of group_stats.py: the sets of groups, the measures of how alike they are, and what the charts are drawn from.

    python -m pytest difficulty_model/tests/test_group_stats.py
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import group_stats as gs  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402


def runs_of(**groups):
    """Runs of the given groups, one per resort name in each list."""
    rows = [(group, name) for group, names in groups.items() for name in names]
    return pd.DataFrame(rows, columns=["group_id", "resort"]).astype({"resort": "str"})


def made_up(rng, single=40, multi=12, runs=(20, 60), shift=0.0, spread=1.0, multi_runs=None):
    """Runs whose groups each have a level of their own, so that the runs of a group are alike.

    Args:
        rng: The random numbers.
        single: Number of groups with one resort.
        multi: Number of groups with several.
        runs: Fewest and most runs of a group.
        shift: What is added to the runs of the groups with several resorts.
        spread: How much the levels of the groups differ, against 1 within a group.
        multi_runs: The same as runs for the groups with several resorts; None takes runs.

    Returns:
        (values, groups, kinds, sizes), as compare takes them.
    """
    kinds = pd.Series([gs.SINGLE] * single + [gs.MULTI] * multi, index=[f"g{i}" for i in range(single + multi)])
    count = np.concatenate([rng.integers(*runs, single), rng.integers(*(multi_runs or runs), multi)])
    groups = pd.Series(np.repeat(kinds.index, count))
    values = pd.Series(np.repeat(rng.normal(0, spread, len(kinds)), count) + rng.normal(size=count.sum()))
    values += shift * (groups.map(kinds) == gs.MULTI)
    return values, groups, kinds, gs.size_classes(groups)


# ---------------------------------------------------------------- the three sets

def test_a_group_is_single_multi_or_without_a_name_by_its_resorts():
    kinds = gs.group_kinds(runs_of(a=["Alta", "Alta", None], b=["Alta", "Snowbird", None], c=[None, None], d=["Alta"]))
    assert kinds.to_dict() == {"a": gs.SINGLE, "b": gs.MULTI, "c": gs.NONE, "d": gs.SINGLE}


def test_names_of_one_resort_count_once():
    kinds = gs.group_kinds(runs_of(
        a=["Palisades Tahoe Alpine Meadows", "Palisades Tahoe Olympic Valley"],
        b=["Alpental", "Alpental Backcountry", "Summit West"], c=["Alpental", "Alpental Backcountry", "Alta"]))
    assert kinds.to_dict() == {"a": gs.SINGLE, "b": gs.SINGLE, "c": gs.MULTI}


def test_the_list_of_names_that_belong_together():
    assert len(set(gs.SAME_RESORT.values())) == 9                                   # the nine resorts that were agreed on
    assert all(sum(own == name for own in gs.SAME_RESORT.values()) > 1 for name in gs.SAME_RESORT.values())     # one name is no list


def test_size_classes_split_at_the_limits():
    sizes = {"a": 1, "b": 29, "c": 30, "d": 74, "e": 75, "f": 149, "g": 150, "h": 249, "i": 250, "j": 900}
    found = gs.size_classes(pd.Series(np.repeat(list(sizes), list(sizes.values()))))
    assert found.to_dict() == {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2, "f": 2, "g": 3, "h": 3, "i": 4, "j": 4}


# ---------------------------------------------------------------- which measures a variable gets

def test_categorical_variables_are_the_tags_flags_and_words():
    columns = [column for block in mc.BLOCKS.values() for column in block]
    assert [column for column in columns if gs.is_categorical(column)] == [
        "gladed", "grooming_cat", "lit", "oneway", "is_road", "ctx_missing", "dem_coarse", "is_area", "country", "name_glade",
        "name_chute", "name_easy", "name_way", "name_park"]
    assert gs.is_categorical(gs.RATING)


def test_the_figures_that_describe_the_group_itself_are_known():
    assert set(gs.GROUP_FIGURES) == {*md.GROUP_CONSTANTS, "ctx_missing"}
    assert {*gs.GROUP_FIGURES, *gs.WITHIN_GROUP_FIGURES} == set(mc.BLOCKS["G"])


@pytest.mark.parametrize("column, everything, one_class", [
    ("grp_vertical_m", False, False), ("ctx_missing", False, False), ("slope_p90_grp_rank", False, True), ("ele_top_rel", False, True),
    ("slope_p90_deg", True, True), ("gladed", True, True)])
def test_no_verdict_where_the_answer_is_built_in(column, everything, one_class):
    assert gs.has_verdict(column, all_ratings=True) == everything and gs.has_verdict(column, all_ratings=False) == one_class


# ---------------------------------------------------------------- the measures

def test_the_measures_of_numbers_are_those_of_the_libraries():
    values, groups, kinds, sizes = made_up(np.random.default_rng(1), shift=0.4)
    values[:7] = np.nan                                                              # left out
    got = gs.compare(values, groups, kinds, sizes)
    known = values.notna()
    one, many = (values[known & (groups.map(kinds) == kind)].to_numpy() for kind in (gs.SINGLE, gs.MULTI))
    ks = stats.ks_2samp(one, many, method="asymp")                                     # the exact one is slow for many runs
    assert (got["ks"], got["ks_p"]) == (pytest.approx(ks.statistic), pytest.approx(ks.pvalue))
    edges = mm.bin_edges(np.concatenate([one, many]), gs.CHI2_BINS)
    table = np.array([np.bincount(np.searchsorted(edges, side), minlength=len(edges) + 1) for side in (one, many)])
    chi2 = stats.chi2_contingency(table, correction=False)
    assert (got["chi2"], got["chi2_df"], got["chi2_p"]) == (pytest.approx(chi2.statistic), 9, pytest.approx(chi2.pvalue))
    assert got["v"] == pytest.approx(stats.contingency.association(table, method="cramer"))
    assert got["psi"] == pytest.approx(mm.psi(one, many))
    assert (got["median_single"], got["median_multi"]) == (pytest.approx(np.median(one)), pytest.approx(np.median(many)))
    assert (got["n_single"], got["n_multi"], got["groups_single"], got["groups_multi"]) == (len(one), len(many), 40, 12)


def test_the_measures_of_categories_are_those_of_the_libraries():
    values, groups, kinds, sizes = made_up(np.random.default_rng(2), shift=0.4)
    words = pd.Series(np.select([values < -0.5, values < 0.5], ["low", "middle"], "high"))
    words[:9] = None                                                                 # a category of its own
    got = gs.compare(words, groups, kinds, sizes, ["low", "middle", "high", "never seen"])
    many = groups.map(kinds) == gs.MULTI
    table = pd.crosstab(many, words.fillna("missing"))
    chi2 = stats.chi2_contingency(table, correction=False)
    assert (got["chi2"], got["chi2_df"], got["chi2_p"]) == (pytest.approx(chi2.statistic), 3, pytest.approx(chi2.pvalue))
    assert got["v"] == pytest.approx(stats.contingency.association(table, method="cramer"))
    one, more = (table.loc[side] / table.loc[side].sum() for side in (False, True))
    assert got["psi"] == pytest.approx(mm.psi_of_shares(one.to_numpy(), more.to_numpy()))
    assert "ks" not in got and "median_single" not in got and got["n_single"] + got["n_multi"] == len(values)


def test_two_categories_get_no_correction():
    """The chi-squared of a table of two by two would otherwise be another one than that behind Cramer's V."""
    values, groups, kinds, sizes = made_up(np.random.default_rng(3))
    got = gs.compare((values > 0).map({True: "yes", False: "no"}), groups, kinds, sizes, ["no", "yes"])
    assert got["v"] == pytest.approx(np.sqrt(got["chi2"] / len(values))) and got["chi2_df"] == 1


def test_groups_without_a_named_resort_are_never_tested():
    values, groups, kinds, sizes = made_up(np.random.default_rng(4))
    more = pd.Series(["x"] * 200)
    with_others = gs.compare(pd.concat([values, pd.Series(np.full(200, 99.0))], ignore_index=True),
                             pd.concat([groups, more], ignore_index=True), pd.concat([kinds, pd.Series({"x": gs.NONE})]),
                             pd.concat([sizes, pd.Series({"x": 3})]))
    assert with_others == gs.compare(values, groups, kinds, sizes)


@pytest.mark.parametrize("change, reason", [
    (lambda v, g, k: (v[g.map(k) == gs.SINGLE], g, k), "no_runs"),
    (lambda v, g, k: (v[(g.map(k) == gs.SINGLE) | (g == "g40") & (g.groupby(g).cumcount() < 9)], g, k), "few_runs"),
    (lambda v, g, k: (v[(g.map(k) == gs.SINGLE) | g.isin(["g40", "g41", "g42", "g43"])], g, k), "few_groups"),
    (lambda v, g, k: (v * 0, g, k), "one_value")])
def test_too_little_data_gives_a_reason_instead_of_measures(change, reason):
    values, groups, kinds, sizes = made_up(np.random.default_rng(5))
    values, groups, kinds = change(values, groups, kinds)
    got = gs.compare(values, groups[values.index], kinds, sizes)
    assert got["reason"] == reason and "ks" not in got and "ks_group_p" not in got and got["n_single"] > 0


# ---------------------------------------------------------------- relabelling the groups

def test_relabelling_stays_within_the_size_class():
    multi = np.array([True, False, False, True, False, False, False, True])
    classes = np.array([0, 0, 0, 1, 1, 1, 1, 2])
    labels = gs.relabel(multi, classes, 500, seed=1)
    assert labels.shape == (501, 8) and (labels[0] == multi).all()
    for size in range(3):
        assert (labels[:, classes == size].sum(axis=1) == multi[classes == size].sum()).all()       # as many in every draw
    assert labels[:, 7].all()                                                        # alone in its class: it can't be another
    assert 0.25 < labels[1:, 0].mean() < 0.42 and 0.18 < labels[1:, 3].mean() < 0.32                # each as likely as the next
    assert (labels == gs.relabel(multi, classes, 500, seed=1)).all()


def test_the_vectorised_measures_are_those_of_the_libraries():
    """relabel and these two are all that is written by hand, because scipy can't shuffle within size classes."""
    rng = np.random.default_rng(6)
    counts = rng.integers(0, 9, (30, 7)).astype(np.float32)
    labels = gs.relabel(np.arange(30) < 11, np.arange(30) % 3, 20, seed=2)
    for row, ks, v in zip(labels, gs.ks_of(counts, labels), gs.v_of(counts, labels)):
        many, one = counts[row].sum(axis=0), counts[~row].sum(axis=0)
        assert v == pytest.approx(stats.contingency.association(np.array([one, many]).astype(int), method="cramer"), abs=1e-5)
        sides = [np.repeat(np.arange(7), side.astype(int)) for side in (one, many)]
        assert ks == pytest.approx(stats.ks_2samp(*sides).statistic, abs=1e-5)


def test_the_bins_of_the_relabelling_stand_for_the_exact_distance(monkeypatch):
    """The first distance is that of the real labels, so it can be set beside the exact one."""
    seen, chance_of = [], gs.chance_of
    monkeypatch.setattr(gs, "chance_of", lambda measured: seen.append(measured[0]) or chance_of(measured))
    monkeypatch.setattr(gs, "DRAWS", 9)
    for seed in range(5):
        found = gs.compare(*made_up(np.random.default_rng(seed), shift=0.4))
        assert seen[-2] == pytest.approx(found["ks"], abs=0.006)                                # the last one is that of V


def test_the_p_value_counts_the_real_labels_as_a_draw():
    assert gs.chance_of(np.array([0.9, 0.1, 0.2, 0.3])) == (pytest.approx(0.29), 0.25)          # the 95th percentile of the draws
    assert gs.chance_of(np.array([0.1, 0.1, 0.2, 0.3]))[1] == 1


@pytest.mark.parametrize("many", [False, True])
def test_groups_that_do_not_differ_are_rarely_called_different(monkeypatch, many):
    """Also when the groups with several resorts are larger, and larger groups have higher values."""
    monkeypatch.setattr(gs, "DRAWS", 199)
    rng, p_ks, p_v, p_runs = np.random.default_rng(7), [], [], []
    for _ in range(200):
        values, groups, kinds, sizes = made_up(rng, 60, 12, runs=(5, 140), multi_runs=(70, 140) if many else None)
        values += groups.map(sizes) * 0.8
        got = gs.compare(values, groups, kinds, sizes)
        p_ks.append(got["ks_group_p"])
        p_v.append(got["v_group_p"])
        p_runs.append(got["ks_p"])
    alarms = [np.mean(np.array(p) < gs.ALPHA) for p in (p_ks, p_v, p_runs)]
    assert alarms[0] < 0.11 and alarms[1] < 0.11 and alarms[2] > 0.8                # what treats runs as independent is no guide


def test_a_real_shift_is_found():
    values, groups, kinds, sizes = made_up(np.random.default_rng(8), shift=2.0, spread=0.5)
    got = gs.compare(values, groups, kinds, sizes)
    assert got["ks_group_p"] < 0.01 and got["v_group_p"] < 0.01 and got["ks"] > got["ks_chance"] and got["v"] > got["v_chance"]
    assert got == gs.compare(values, groups, kinds, sizes)                           # the same seed, so the same result


# ---------------------------------------------------------------- what the charts are drawn from

def test_histogram_shares_are_of_each_sets_own_runs():
    rng = np.random.default_rng(9)
    sets = {gs.SINGLE: rng.normal(10, 2, 900), gs.MULTI: rng.normal(12, 2, 90), gs.NONE: np.append(rng.normal(9, 2, 50), 1000)}
    got = gs.histogram(sets)
    assert gs.MIN_BINS <= len(got["edges"]) - 1 <= gs.MAX_BINS and all(sum(got["shares"][kind]) == pytest.approx(1) for kind in sets)
    assert got["edges"][-1] < 20 and got["shares"][gs.NONE][-1] >= 1 / 51            # the last bar takes what lies beyond it
    assert got["below"] and got["above"]


def test_histogram_of_a_few_whole_numbers_has_a_bar_for_each():
    got = gs.histogram({gs.SINGLE: np.array([1, 1, 2, 4.0]), gs.MULTI: np.array([1.0, 2]), gs.NONE: np.array([])})
    assert got["edges"] == [0.5, 1.5, 2.5, 3.5, 4.5] and got["shares"][gs.SINGLE] == [0.5, 0.25, 0, 0.25]
    assert got["shares"][gs.NONE] is None and not got["below"] and not got["above"]


@pytest.mark.parametrize("values", [np.full(50, 7.25), np.array([7.25])])
def test_histogram_of_one_value_has_one_bar(values):
    got = gs.histogram({gs.SINGLE: values, gs.MULTI: values, gs.NONE: values})
    assert len(got["edges"]) == 2 and got["edges"][0] < 7.25 < got["edges"][1] and got["shares"][gs.SINGLE] == [1]


def test_histogram_without_runs_is_none():
    assert gs.histogram(dict.fromkeys(gs.SETS, np.array([]))) is None


def test_percentiles_of_each_set():
    values = np.random.default_rng(10).normal(size=500)
    got = gs.percentiles({gs.SINGLE: values, gs.MULTI: values[:40], gs.NONE: values[:5]})
    assert got[gs.SINGLE] == pytest.approx(np.percentile(values, range(1, 100))) and len(got[gs.MULTI]) == 99
    assert got[gs.NONE] is None                                                      # too few runs for ninety-nine percentiles


def test_runs_at_zero_are_left_out_of_the_charts_when_they_are_most_of_them():
    mostly = {gs.SINGLE: np.array([0, 0, 0, 5.0]), gs.MULTI: np.array([0, 3.0]), gs.NONE: np.array([])}
    drawn, zeros = gs.without_zeros(mostly)
    assert [side.tolist() for side in drawn.values()] == [[5], [3], []]
    assert zeros == {gs.SINGLE: 0.75, gs.MULTI: 0.5, gs.NONE: None}
    few = {gs.SINGLE: np.array([0, 5.0]), gs.MULTI: np.array([0, 3.0]), gs.NONE: np.array([])}       # exactly half is not most
    assert gs.without_zeros(few) == (few, None)


def test_shares_of_categories_keep_their_order():
    values = pd.Series(["b", "a", "b", None, "a", "b"])
    kinds = pd.Series([gs.SINGLE] * 4 + [gs.MULTI] * 2)
    got = gs.category_shares(values, kinds, ["a", "b", "never"])
    assert got == {gs.SINGLE: [0.25, 0.5, 0, 0.25], gs.MULTI: [0.5, 0.5, 0, 0], gs.NONE: None}       # and last the missing ones


# ---------------------------------------------------------------- the most important variables

def test_the_most_important_variables_are_the_best_of_every_candidate():
    ranks = {"candidate_1": ["a", "b", "c"], "candidate_2": ["b", "d", "gone"], "candidate_3": ["b", "a", "e"]}
    importance = {model: [{"variable": name, "importance": 1 - 0.1 * i} for i, name in enumerate(names)]
                  for model, names in ranks.items()}
    known = ["e", "d", "c", "b", "a"]
    assert gs.important_variables(importance, known, top=2) == ["b", "a", "d"]       # b is first twice, a once, d second once
    assert gs.important_variables(importance, known, top=3) == ["b", "a", "d", "c", "e"]            # what is not known is left out
    shuffled = {model: rows[::-1] for model, rows in importance.items()}             # the order in the file does not matter
    assert gs.important_variables(shuffled, known, top=2) == ["b", "a", "d"]


def test_without_a_test_the_information_value_says_what_is_important():
    analysis = pd.DataFrame({"variable": ["a", "b", "c", "gone"], "iv_mean": [0.1, 0.5, np.nan, 0.9]})
    assert gs.strongest_variables(analysis, ["a", "b", "c"], top=5) == ["b", "a"]


def test_no_function_reads_or_writes_a_file():
    source = inspect.getsource(gs)
    assert not any(word in source for word in ("open(", "read_csv", "read_text", "write_text", "Path("))
