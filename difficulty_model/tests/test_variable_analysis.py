"""Tests for variable_analysis.py: bins, the tables per variable, clusters, VIF and the selection funnel.

Run with:  python -m pytest difficulty_model/tests
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import ordinal_models as om  # noqa: E402
import variable_analysis as va  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")

SPEC_KEYS = {"columns", "log", "share", "indicator", "spline", "categorical", "monotone"}


@pytest.fixture(scope="module")
def toy():
    """20,000 rows in four equal classes. Change only a copy.

    At 3,000 rows a column of pure noise would have an iv_mean of about 0.03, above MIN_IV.
    sig drives y and sig2 is nearly the same; rare is 0 for 97% of the rows and positive only in
    class 3; grade is text; noise and gappy (10% missing) have nothing to do with y.
    """
    rng = np.random.default_rng(0)
    n = 20_000
    sig = rng.normal(size=n)
    y = pd.qcut(sig + rng.normal(0, 0.8, n), 4, labels=False)
    rare = np.zeros(n)
    chosen = rng.choice(np.flatnonzero(y == 3), n * 3 // 100, replace=False)
    rare[chosen] = rng.uniform(1, 50, len(chosen))
    return pd.DataFrame({
        "y": y, "sig": sig, "sig2": sig + rng.normal(0, 0.01, n), "noise": rng.normal(size=n), "rare": rare,
        "const": 7.0, "mostly_missing": np.where(rng.random(n) < 0.6, np.nan, sig),
        "gappy": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)),
        "grade": np.array(["low", "mid", "top"])[np.digitize(sig + rng.normal(0, 2, n), [-1, 1])]})


# ---------------------------------------------------------------- bins

def test_mostly_zero_variable_keeps_its_power(toy):
    assert va.base_bins(toy["rare"]).nunique() >= 2 and va.information_value(toy["rare"], toy["y"])["iv_mean"] > 0.1


def test_base_bins_are_twenty_equal_steps_in_the_order_of_the_values(toy):
    bins = va.base_bins(toy["sig"])
    assert bins.index.equals(toy.index) and bins.value_counts().tolist() == [1000] * 20
    assert toy["sig"].groupby(bins).max().is_monotonic_increasing and bins.cat.ordered


@pytest.mark.parametrize("zeros, own_bin", [(49, False), (50, True)])
def test_zero_gets_its_own_bin_from_five_percent_of_the_values(zeros, own_bin):
    """The missing values do not count: 50 zeros of 1,000 values are 5%, whatever is missing."""
    x = pd.Series(np.r_[np.zeros(zeros), np.linspace(-1, 1.01, 1000 - zeros), np.full(500, np.nan)])
    bins = va.base_bins(x)
    assert (x[bins == "zero"] == 0).all() and (bins == "zero").sum() == (zeros if own_bin else 0)
    assert (bins == "missing").sum() == 500 and bins.isna().sum() == 0
    if own_bin:                                     # between the bins below and above it, and missing comes last
        order = list(bins.cat.categories)
        assert 8 <= order.index("zero") <= 12 and order[-1] == "missing"


def test_two_valued_variable_uses_its_values_however_rare():
    bins = va.base_bins(pd.Series([0] * 99 + [1] + [None] * 5, dtype=float))
    assert bins.value_counts().to_dict() == {"zero": 99, "missing": 5, "1": 1}
    assert va.base_bins(pd.Series([1, 2, 2])).tolist() == ["1", "2", "2"]


def test_rare_large_values_do_not_share_the_bin_of_the_common_one():
    """n_parts: 96% of the runs have one part. Quantile limits alone would give a single bin."""
    bins = va.base_bins(pd.Series([1] * 96 + [2, 2, 3, 5]))
    assert bins.nunique() == 2 and (bins[:96] == "1").all()


def test_bin_that_starts_at_zero_is_not_the_zero_bin():
    bins = va.base_bins(pd.Series(np.arange(100)))
    assert bins[0] == "0 to 4" and bins.nunique() == 20


@pytest.mark.parametrize("first", [0.0, -0.0])
def test_minus_zero_is_zero(first):
    """-0.0 equals 0 but is written "-0", which would hide the zero bin from monotone_bins."""
    x = pd.Series(np.r_[first, -first, np.zeros(98), np.arange(1, 901)])
    bins = va.base_bins(x)
    assert (bins == "zero").sum() == 100 and bins.cat.categories[0] == "zero"
    shown = va.monotone_bins(x, np.arange(1000) // 250)
    assert shown["bin"][0] == "zero" and shown["share"][0] == pytest.approx(0.1)
    assert va.base_bins(pd.Series([first, -first, 1])).tolist() == ["zero", "zero", "1"]        # two values
    assert va.base_bins(pd.Series(np.r_[first, np.arange(1, 100)]))[0] == "0 to 4"              # no bin of its own


def test_text_is_binned_by_category():
    bins = va.base_bins(pd.Series(["mogul", None, "classic", "mogul"]))
    assert bins.tolist() == ["mogul", "missing", "classic", "mogul"]


def test_bin_labels_tell_the_bins_apart():
    """Values so close that three digits would give every bin the same name."""
    bins = va.base_bins(pd.Series(1000 + np.arange(100) / 1000))
    assert bins.nunique() == 20
    assert va.base_bins(pd.Series(np.arange(1, 25_001))).cat.categories[-1] == "23800 to 25000"     # no exponents


# ---------------------------------------------------------------- information value and monotonicity

def test_information_value_by_hand():
    """Bin "zero" holds 3 easy and 1 expert run, bin "1" holds 1 easy and 3 expert runs."""
    iv = va.information_value(pd.Series([0, 0, 0, 0, 1, 1, 1, 1]), pd.Series([0, 0, 0, 3, 0, 3, 3, 3]))
    expected = (3.5 / 5 - 1.5 / 5) * np.log(3.5 / 1.5) * 2      # 0.5 added to every cell, the same for both bins
    assert iv == pytest.approx({"iv_1": expected, "iv_2": expected, "iv_3": expected, "iv_mean": expected})


def test_an_absent_class_leaves_its_event_out(toy):
    """Without experts nothing can be said about y >= 3; the mean is that of the other two events."""
    no_expert = toy[toy["y"] < 3]
    iv = va.information_value(no_expert["sig"], no_expert["y"])
    assert np.isnan(iv["iv_3"]) and iv["iv_mean"] == pytest.approx((iv["iv_1"] + iv["iv_2"]) / 2)
    one_class = toy[toy["y"] == 1]
    table = va.bivariate_table(one_class, one_class["y"], ["sig", "rare", "grade"])
    assert table[["iv_mean", "ar", "rho"]].isna().all(axis=None)
    assert va.monotone_bins(one_class["sig"], one_class["y"])["share"].sum() == pytest.approx(1)


def test_is_monotone(toy):
    assert va.is_monotone(toy["sig"], toy["y"]) and va.is_monotone(-toy["sig"], toy["y"])
    assert not va.is_monotone(toy["sig"].abs(), toy["y"]) and not va.is_monotone(toy["noise"], toy["y"])
    assert va.is_monotone(toy["noise"] > 0, toy["y"]) and va.is_monotone(toy["const"], toy["y"])    # one or two bins
    assert va.is_monotone(pd.Series([0, 1, 0, 1]), [2, 2, 2, 2])        # even when the two do not differ
    assert va.is_monotone(toy["sig"].where(toy["y"] > 0), toy["y"])     # the missing bin (all easy) does not count


# ---------------------------------------------------------------- bins for display

def test_monotone_bins_respect_min_share_and_direction(toy):
    b = va.monotone_bins((-toy["sig"]).where(toy.index % 10 != 0), toy["y"])    # a falling variable with missing values
    body = b[~b["bin"].isin(["missing", "zero"])]
    assert (body["share"] >= 0.05 - 1e-9).all() and b["bin"].eq("missing").sum() == 1
    assert body["mean_y"].is_monotonic_decreasing and len(body) > 1


def test_monotone_bins_describe_all_rows(toy):
    b = va.monotone_bins(toy["gappy"], toy["y"])
    assert list(b) == ["bin", "share", "mean_y", "share_0", "share_1", "share_2", "share_3", "woe_1", "woe_2", "woe_3"]
    assert b["share"].sum() == pytest.approx(1) and np.allclose(b.filter(like="share_").sum(axis=1), 1)
    assert (b["share"] * b["mean_y"]).sum() == pytest.approx(toy["y"].mean())
    missing = toy.loc[toy["gappy"].isna(), "y"]
    assert b.iloc[-1]["bin"] == "missing" and b.iloc[-1]["mean_y"] == pytest.approx(missing.mean())


@pytest.mark.parametrize("min_share", [0.05, 0.2, 0.7])
def test_monotone_bins_stay_monotone_when_small_ones_are_merged(toy, min_share):
    """A hump: first the rising or falling part is pooled, then what is still too small."""
    for x in (toy["sig"].abs(), toy["sig"] + 0.3 * toy["sig"] ** 2, toy["noise"]):
        body = va.monotone_bins(x, toy["y"], min_share)
        rising = mm.accuracy_ratio(toy["y"].to_numpy(), x.to_numpy()) >= 0
        assert (body["share"] >= min_share - 1e-9).all() and body["share"].sum() == pytest.approx(1)
        assert (body["mean_y"].diff().dropna() * (1 if rising else -1) > 0).all()


def test_pooling_counts_runs_not_bins():
    """Mean y is 1, 0, 0.7 and 3. The first two pool to 0.875 as most of their runs are in the first, so 0.7 joins them."""
    x = pd.Series(np.repeat([1, 2, 3, 4], [700, 100, 100, 100]))
    y = np.r_[np.repeat([1, 0, 1, 0], [700, 100, 70, 30]), np.full(100, 3)]
    assert va.monotone_bins(x, y)[["bin", "mean_y"]].to_numpy().tolist() == [["1 to 3", 770 / 900], ["4", 3.0]]


def test_base_bins_that_already_rise_are_not_merged():
    """1,010 rows make bins of 50 or 51; 5% of them would be 50.5."""
    x = pd.Series(np.arange(1010.0))
    y = np.repeat([0, 1, 2, 3], [100, 300, 400, 210])
    assert len(va.monotone_bins(x, np.where(x % 7 == 0, 3 * (x > 500), y))) > 10


def test_monotone_bins_keep_what_has_nothing_to_merge_with(toy):
    rare = va.monotone_bins(toy["rare"], toy["y"])
    assert rare["bin"].tolist()[0] == "zero" and len(rare) == 2 and rare["share"].tolist() == pytest.approx([0.97, 0.03])
    assert rare["bin"][1].startswith("1") and rare["bin"][1].endswith(" to 50")     # named by its own range
    assert va.monotone_bins(toy["rare"].gt(0) + 1, toy["y"])["bin"].tolist() == ["1", "2"]      # 2 for 3% of the runs
    assert va.monotone_bins(toy["grade"], toy["y"])["bin"].tolist() == ["low", "mid", "top"]


def test_weight_of_evidence_by_hand():
    b = va.monotone_bins(pd.Series([0, 0, 0, 0, 1, 1, 1, 1]), pd.Series([0, 0, 0, 3, 0, 3, 3, 3])).set_index("bin")
    assert b.loc["1", ["woe_1", "woe_2", "woe_3"]].tolist() == pytest.approx([np.log(3.5 / 1.5)] * 3)   # harder: above 0
    assert b.loc["zero", "woe_1"] == pytest.approx(-np.log(3.5 / 1.5)) and b.loc["zero", "mean_y"] == 0.75


def test_bin_table_shows_a_hump_that_pooling_hides(toy):
    x = toy["sig"].abs()
    y = np.where(x.between(0.5, 1), 3, 0)
    base, pooled = va.bin_table(va.base_bins(x), y), va.monotone_bins(x, y)
    assert list(base) == list(pooled) and base["bin"].tolist() == list(va.base_bins(x).cat.categories) and len(base) == 20
    assert base["share"].tolist() == pytest.approx([0.05] * 20)
    middle = base["mean_y"].idxmax()
    assert 0 < middle < 19 and base["mean_y"][middle] == 3 and base["mean_y"][0] == base["mean_y"][19] == 0
    first = base["bin"][0]
    assert base["share_3"][0] == np.mean(y[va.base_bins(x) == first] == 3)


# ---------------------------------------------------------------- tables

def test_univariate_table_by_hand():
    df = pd.DataFrame({"x": [0, 0, 1, 3, None], "word": ["a", "a", "b", None, "a"]}, index=[7, 3, 9, 1, 5])
    t = va.univariate_table(df, [0, 0, 1, 1, 3], ["x", "word"]).set_index("variable")
    x = t.loc["x"]
    assert (x["missing_pct"], x["zero_pct"], x["n_distinct"], x["top_value_pct"]) == (20, 50, 3, 50)
    assert (x["mean"], x["p50"], x["median_0"], x["median_1"]) == (1, 0.5, 0, 2) and x["sd"] == pytest.approx(2 ** 0.5)
    assert x["skew"] == pytest.approx(df["x"].skew()) and x[["median_2", "median_3"]].isna().all()
    assert {"p1", "p5", "p25", "p75", "p95", "p99"} <= set(t.columns)
    word = t.loc["word"]
    assert (word["missing_pct"], word["n_distinct"], word["top_value_pct"]) == (20, 2, 75) and np.isnan(word["mean"])


def test_iv_and_ar_rank_a_signal_above_noise(toy):
    t = va.bivariate_table(toy, toy["y"], ["sig", "noise"]).set_index("variable")
    assert t.loc["sig", "iv_mean"] > 0.3 and t.loc["noise", "iv_mean"] < 0.02
    assert t.loc["sig", "ar"] > 0.3 and abs(t.loc["noise", "ar"]) < 0.05 and t.loc["sig", "monotone"]
    assert t.loc["sig", "mi"] > 0.1 > 0.01 > t.loc["noise", "mi"] >= 0 and t.loc["sig", "rho"] > 0.5


def test_bivariate_table_of_gappy_and_text_columns(toy):
    df = toy.assign(slope_p90_deg=(-toy["sig"]).where(toy["noise"] > -1))
    t = va.bivariate_table(df, df["y"], ["slope_p90_deg", "grade"]).set_index("variable")
    found = df["slope_p90_deg"].notna().to_numpy()      # missing values take no part in the ranking
    assert t.loc["slope_p90_deg", "ar"] == mm.accuracy_ratio(df["y"].to_numpy()[found], df["slope_p90_deg"].to_numpy()[found])
    assert t.loc["slope_p90_deg", ["direction", "expected_sign"]].tolist() == [-1, 1]
    assert t.loc["grade", ["ar", "rho", "monotone", "direction"]].isna().all()
    assert t.loc["grade", "iv_mean"] > 0.02 and t.loc["grade", "mi"] > 0


def test_tables_match_rows_by_position_not_by_index(toy):
    """The development rows are a slice of the dataset, and y may come without its index."""
    part = toy[toy.index % 3 == 1]
    expected = va.bivariate_table(part.reset_index(drop=True), part["y"].reset_index(drop=True), ["sig", "gappy"])
    pd.testing.assert_frame_equal(va.bivariate_table(part, part["y"].astype(float), ["sig", "gappy"]), expected)
    pd.testing.assert_frame_equal(va.bivariate_table(part, part["y"].to_numpy(), ["sig", "gappy"]), expected)


# ---------------------------------------------------------------- redundancy

def test_clusters_and_vif(toy):
    c = va.correlation_clusters(toy, ["sig", "sig2", "noise"], 0.75)
    assert c["sig"] == c["sig2"] != c["noise"]
    kept, log = va.vif_prune(toy, ["sig", "sig2", "noise"])
    assert len(kept) == 2 and "noise" in kept
    log = log.set_index("variable")
    dropped = ({"sig", "sig2"} - set(kept)).pop()
    assert log.loc[dropped, "decision"] == "dropped" and log.loc[dropped, "vif"] > 1000
    assert (log.loc[kept, "decision"] == "kept").all() and (log.loc[kept, "vif"] < 1.01).all()


def test_clusters_ignore_the_sign_and_cope_with_odd_columns(toy):
    df = toy.assign(minus=-toy["sig"] ** 3)
    c = va.correlation_clusters(df, ["sig", "const", "minus", "gappy"], 0.9)
    assert c["sig"] == c["minus"] and c.nunique() == 3      # a constant is like nothing else
    assert va.correlation_clusters(df, ["sig"], 0.9).tolist() == [1] and va.correlation_clusters(df, [], 0.9).empty


def test_clusters_need_the_correlation_on_average(toy):
    """The middle one correlates at 0.85 with both others, but those two only at 0.7."""
    df = pd.DataFrame({"left": toy["sig"] + 0.6 * toy["noise"], "middle": toy["sig"], "right": toy["sig2"] - 0.6 * toy["noise"]})
    assert va.correlation_clusters(df, list(df), 0.8).nunique() == 2 and va.correlation_clusters(df, list(df), 0.6).nunique() == 1


def test_vif_is_that_of_a_regression_with_an_intercept_on_filled_values(toy):
    """Far from 0 all columns look alike to a regression without one; and a gap filled with 0 would hide a twin."""
    df = pd.DataFrame({"a": 100 + toy["sig"], "b": 100 + toy["noise"], "c": (100 + toy["sig"]).where(toy.index % 10 != 0)})
    assert va.vif_prune(df, ["a", "b"])[1]["vif"].tolist() == pytest.approx([1, 1], abs=0.01)
    filled = df["c"].fillna(df["c"].median())
    r = np.corrcoef(df["a"], filled)[0, 1]
    assert va.vif_prune(df, ["a", "c"], limit=100)[1]["vif"][0] == pytest.approx(1 / (1 - r ** 2))
    assert len(va.vif_prune(df, ["a", "b", "c"])[0]) == 2


def test_vif_prune_with_gaps_constants_and_sums(toy):
    df = toy.assign(total=toy["sig"] + toy["noise"])        # exactly the sum of two others: infinite VIF
    kept, log = va.vif_prune(df, ["sig", "noise", "total", "gappy", "const"])
    assert len(kept) == 3 and "gappy" in kept and "const" not in kept
    assert kept == [c for c in ["sig", "noise", "total", "gappy"] if c in kept] and len(log) == 5
    assert va.vif_prune(df, ["sig", "sig2"], limit=1e9)[0] == ["sig", "sig2"]
    none, empty = va.vif_prune(df, [])
    assert none == [] and empty.empty and "vif" in empty


def test_vif_prune_never_drops_the_protected_variable(toy):
    """The total has the highest VIF of the three, so it is the first to go unless it is protected."""
    df = toy.assign(total=toy["sig"] + toy["noise"] + 0.5 * toy["gappy"].fillna(0))
    cols = ["sig", "noise", "total"]
    assert va.vif_prune(df, cols)[0] == ["sig", "noise"]
    kept, log = va.vif_prune(df, cols, protected="total")
    log = log.set_index("variable")
    assert "total" in kept and len(kept) == 2 and (log.loc[kept, "vif"] < mc.VIF_LIMIT).all()
    assert log["decision"].tolist() == ["dropped", "kept", "kept"]


def test_vif_prune_lowers_the_vif_of_the_protected_variable_too(toy):
    """Each of the six parts is under the limit; only their sum is over it. The log says whom a part gives way to."""
    parts = pd.DataFrame(np.random.default_rng(1).normal(size=(len(toy), 6))).add_prefix("part_")
    df = parts.assign(total=parts.sum(axis=1) + toy["noise"])
    first = va.vif_prune(df, list(df), limit=100)[1].set_index("variable")["vif"]
    assert first.drop("total").max() < mc.VIF_LIMIT < first["total"]
    kept, log = va.vif_prune(df, list(df), protected="total")
    log = log.set_index("variable")
    assert "total" in kept and (log.loc[kept, "vif"] < mc.VIF_LIMIT).all() and len(kept) < len(df.columns)
    dropped = log[log["decision"] == "dropped"]
    assert (dropped["vif"] < mc.VIF_LIMIT).all() and dropped["reason"].str.contains("total").all()


@pytest.mark.parametrize("closeness, own_vif_too_high", [(0.55, False), (0.3, True)])
def test_vif_prune_spares_what_has_nothing_to_do_with_the_protected_variable(toy, closeness, own_vif_too_high):
    """The pair has the highest VIF after the lead and says the least, but only the lead's parts bring its VIF down.

    When the pair is over the limit itself, one of the two goes first and for its own sake.
    """
    rng = np.random.default_rng(3)
    parts = pd.DataFrame(rng.normal(size=(len(toy), 4)) * [1, 1.4, 1, 1]).add_prefix("part_")
    pair = pd.DataFrame({"pair_0": toy["noise"], "pair_1": toy["noise"] + closeness * rng.normal(size=len(toy))})
    df = pd.concat([pair, parts], axis=1).assign(lead=parts.sum(axis=1) + rng.normal(0, 0.8, len(toy)))
    first = va.vif_prune(df, list(df), limit=1000)[1].set_index("variable")["vif"]
    assert first.drop("lead").idxmax() in pair and first["lead"] > mc.VIF_LIMIT
    assert (first[list(pair)].max() > mc.VIF_LIMIT) == own_vif_too_high and first[list(parts)].max() < mc.VIF_LIMIT

    iv = pd.Series({"pair_0": 0.01, "pair_1": 0.02, "part_0": 0.3, "part_1": 0.6, "part_2": 0.1, "part_3": 0.2, "lead": 2.0})
    kept, log = va.vif_prune(df, list(df), protected="lead", iv=iv)
    dropped = log[log["decision"] == "dropped"].set_index("variable")
    assert "lead" in kept and (log.loc[log["decision"] == "kept", "vif"] < mc.VIF_LIMIT).all()
    assert len(set(pair) & set(kept)) == (1 if own_vif_too_high else 2)
    if own_vif_too_high:
        assert dropped.index[0] in pair and "lead" not in dropped["reason"].iloc[0]
        dropped = dropped[1:]
    assert dropped.index.tolist() == ["part_2"]             # any part is enough, and this one says the least
    before, after = (va.vif_prune(df, cols, limit=1000)[1].set_index("variable").loc["lead", "vif"]
                     for cols in ([*kept, "part_2"], kept))
    assert f"the VIF of lead falls under the limit, from {before:.3g} to {after:.3g}" in dropped["reason"].iloc[0]
    assert "weakest" in dropped["reason"].iloc[0]


def test_vif_prune_drops_what_helps_most_while_no_single_variable_is_enough(toy):
    """The echo repeats the lead, so its VIF stays over the limit whichever part goes. After one part any other is enough.

    The part that helps most goes first although it is the strongest; then the weakest, not the echo, which helps most.
    """
    rng = np.random.default_rng(0)
    parts = pd.DataFrame(rng.normal(size=(len(toy), 4)) * [1, 1.4, 1.1, 1.2]).add_prefix("part_")
    df = parts.assign(lead=parts.sum(axis=1) + rng.normal(0, 0.9, len(toy)))
    df["echo"] = df["lead"] + rng.normal(0, 1.45, len(toy))

    def vif_of_lead(*without):
        """The VIF of the lead when these are gone."""
        return va.vif_prune(df, [c for c in df if c not in without], limit=1000)[1].set_index("variable").loc["lead", "vif"]

    others = ["part_0", "part_1", "part_2", "part_3", "echo"]
    assert va.vif_prune(df, list(df), limit=1000)[1].set_index("variable").loc[others, "vif"].max() < mc.VIF_LIMIT
    first = {c: vif_of_lead(c) for c in others}
    assert min(first.values()) > mc.VIF_LIMIT and min(first, key=first.get) == "part_1"
    second = {c: vif_of_lead("part_1", c) for c in others if c != "part_1"}
    assert max(second.values()) < mc.VIF_LIMIT and min(second, key=second.get) == "echo"

    iv = pd.Series({"lead": 2.0, "part_1": 0.9, "echo": 0.8, "part_3": 0.3, "part_2": 0.2, "part_0": 0.1})
    log = va.vif_prune(df, list(df), protected="lead", iv=iv)[1].set_index("variable")
    dropped = log[log["decision"] == "dropped"]
    assert dropped.index.tolist() == ["part_1", "part_0"]
    assert f"lowers the VIF of lead most, from {vif_of_lead():.3g} to {first['part_1']:.3g}" in dropped["reason"].iloc[0]
    assert f"falls under the limit, from {first['part_1']:.3g} to {second['part_0']:.3g}" in dropped["reason"].iloc[1]
    assert "no single" in dropped["reason"].iloc[0] and "weakest of the 4" in dropped["reason"].iloc[1]
    # Without iv the second one is chosen by its own VIF.
    again = va.vif_prune(df, list(df), protected="lead")[1].set_index("variable")
    left = va.vif_prune(df, [c for c in df if c != "part_1"], limit=1000)[1].set_index("variable")["vif"]
    assert again.index[again["decision"] == "dropped"].tolist() == ["part_1", left.drop("lead").idxmax()]


@pytest.fixture
def grouped_slope():
    """A run's slope is that of its group, a weak predictor, plus how it compares with the group, a strong one.

    The strong one has a VIF just over the limit, the weak one is under it, and without either every VIF is fine.
    """
    level, beside, rest = np.random.default_rng(5).normal(size=(3, 4000))
    df = pd.DataFrame({"grp_slope_p90_median": 0.9 * level, "slope_p90_grp_z": 1.1 * beside})
    df["slope_p90_deg"] = df.sum(axis=1) + 0.53 * rest
    vif = va.vif_prune(df, list(df), limit=1000)[1].set_index("variable")["vif"]
    assert vif["grp_slope_p90_median"] < mc.VIF_LIMIT < vif["slope_p90_grp_z"] < 1.1 * mc.VIF_LIMIT < vif["slope_p90_deg"]
    return df


GROUPED_IV = pd.Series({"grp_slope_p90_median": 0.23, "slope_p90_grp_z": 2.09, "slope_p90_deg": 2.2})


@pytest.mark.parametrize("protected, enough", [("slope_p90_deg", 2), (None, 3)])
def test_vif_prune_drops_the_weakest_variable_whose_removal_is_enough(grouped_slope, protected, enough):
    """The strong variable is over the limit itself, but it stays when a weak one can go instead."""
    kept, log = va.vif_prune(grouped_slope, list(grouped_slope), protected=protected, iv=GROUPED_IV)
    assert kept == ["slope_p90_grp_z", "slope_p90_deg"]
    gone = log.iloc[0]
    assert gone["variable"] == "grp_slope_p90_median" and gone["vif"] < mc.VIF_LIMIT
    assert gone["reason"].startswith("VIF ") and f"weakest of the {enough} whose removal is enough" in gone["reason"]


def test_vif_prune_without_iv_drops_the_highest_vif_whose_removal_is_enough(grouped_slope):
    kept, log = va.vif_prune(grouped_slope, list(grouped_slope), protected="slope_p90_deg")
    assert kept == ["grp_slope_p90_median", "slope_p90_deg"] and "highest VIF of the 2" in log["reason"][0]
    # That strongest_first prefers the bands "over X degrees" doesn't count: nothing is known of the strength.
    named = grouped_slope.rename(columns={"slope_p90_grp_z": mc.OVER_BAND_COLUMNS[0]})
    assert va.vif_prune(named, list(named), protected="slope_p90_deg")[0] == kept
    assert va.vif_prune(grouped_slope, list(grouped_slope))[0] == ["grp_slope_p90_median", "slope_p90_grp_z"]


def test_vif_prune_drops_the_highest_vif_while_no_single_removal_is_enough(toy):
    """Two pairs that have nothing to do with each other: one of each has to go, and the closer pair comes first."""
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"far": toy["sig"], "far_twin": toy["sig"] + 0.3 * rng.normal(size=len(toy)),
                       "close": toy["noise"], "close_twin": toy["noise"] + 0.1 * rng.normal(size=len(toy))})
    first = va.vif_prune(df, list(df), limit=1000)[1].set_index("variable")["vif"]
    iv = pd.Series({"far": 0.1, "far_twin": 0.2, "close": 0.3, "close_twin": 0.4})
    log = va.vif_prune(df, list(df), iv=iv)[1]
    dropped = log[log["decision"] == "dropped"]
    assert dropped["variable"].tolist() == [first.idxmax(), "far"] and first.idxmax().startswith("close")
    assert first["far"] < first["far_twin"]                         # the second goes for being weak, not for its VIF
    assert "highest VIF" in dropped["reason"][0] and "no single" in dropped["reason"][0]
    assert "weakest of the 2" in dropped["reason"][1]


def test_vif_prune_says_when_only_one_variable_would_do(toy):
    """No "weakest of the 1"."""
    iv = pd.Series({"sig": 2.0, "sig2": 1.0, "noise": 0.0})
    reason = va.vif_prune(toy, ["sig", "sig2", "noise"], protected="sig", iv=iv)[1]["reason"][0]
    assert "the only one whose removal is enough" in reason and "weakest" not in reason
    constant = va.vif_prune(toy, ["sig", "const", "noise"])[1]["reason"][0]
    assert "the only one whose removal is enough" in constant


def test_linear_redundancy_gives_up_the_weakest_variable_for_the_strongest(toy):
    """Every part explains the lead well enough to bring its VIF down, the largest one best. The smallest says the least."""
    rng = np.random.default_rng(2)
    parts = pd.DataFrame(rng.normal(size=(len(toy), 4)) * [1.2, 1.4, 1, 1.1]).add_prefix("part_")
    df = parts.assign(lead=parts.sum(axis=1) + rng.normal(0, 0.8, len(toy)))
    y = pd.qcut(df["lead"] + rng.normal(0, 1, len(toy)), 4, labels=False)
    table = va.bivariate_table(df, y, list(df))
    assert table.set_index("variable")["iv_mean"].sort_values().index.tolist() == ["part_2", "part_3", "part_0", "part_1", "lead"]
    kept, log = va.linear_redundancy(df, y, list(df), table, indicator=[], categorical=[])
    assert kept == ["part_0", "part_1", "part_3", "lead"]
    assert "weakest" in log.set_index("variable").loc["part_2", "reason"]


def test_vif_prune_does_not_protect_a_constant(toy):
    """Nothing the others do brings its VIF down, so protecting it would empty the list."""
    kept, log = va.vif_prune(toy, ["sig", "const", "noise"], protected="const")
    assert kept == ["sig", "noise"] and log["variable"][0] == "const"


def test_linear_redundancy_keeps_the_strongest_variable(toy):
    """What clusters and VIF did to steepness: the strongest variable speaks for its cluster, then goes itself.

    Four things make a run steep. None is close enough to p90_grade_pct to be in its cluster, but
    together they give it away.
    """
    rng = np.random.default_rng(2)
    parts = pd.DataFrame(rng.normal(size=(len(toy), 4))).add_prefix("part_")
    steep = parts.sum(axis=1) + rng.normal(0, 0.45, len(toy))
    df = parts.assign(p90_grade_pct=steep, slope_p90_deg=steep + rng.normal(0, 0.3, len(toy)),
                      slope_mean_deg=steep + rng.normal(0, 0.4, len(toy)))
    y = pd.qcut(steep + rng.normal(0, 1, len(toy)), 4, labels=False)
    table = va.bivariate_table(df, y, list(df))
    assert table.set_index("variable")["iv_mean"].idxmax() == "p90_grade_pct"
    leads = [*parts, "p90_grade_pct"]
    assert va.vif_prune(df, leads)[0] == list(parts)                # what happens when nothing is protected

    kept, log = va.linear_redundancy(df, y, list(df), table, indicator=[], categorical=[])
    log = log.set_index("variable")
    assert "p90_grade_pct" in kept and len(kept) == 4 and (log.loc[kept, "vif"] < mc.VIF_LIMIT).all()
    covered = log["reason"].str.contains("cluster")
    assert set(log.index[covered]) == {"slope_p90_deg", "slope_mean_deg"}
    assert log.loc[covered, "reason"].str.contains("p90_grade_pct").all()       # and that one is in the list
    assert log.loc[list(set(parts) - set(kept)), "reason"].str.contains("VIF").all()


def test_linear_redundancy_accepts_text_and_gappy_columns(toy):
    cols = ["sig", "sig2", "rare", "grade", "gappy"]
    table = va.bivariate_table(toy, toy["y"], cols)
    kept, log = va.linear_redundancy(toy, toy["y"], cols, table, indicator=["rare"], categorical=["grade"])
    assert "grade" in kept and "rare" in kept and len({"sig", "sig2"} & set(kept)) == 1
    assert {"cluster", "vif"} <= set(log.columns)
    assert sorted(log["variable"]) == sorted(cols) and set(log.loc[log["decision"] == "kept", "variable"]) == set(kept)


def test_linear_redundancy_drops_what_does_not_rise_or_falls_the_wrong_way(toy):
    df = pd.DataFrame({"hump": toy["sig"].abs(), "slope_p90_deg": -toy["sig"], "length_m": -toy["sig2"]})
    table = va.bivariate_table(df, toy["y"], list(df))
    kept, log = va.linear_redundancy(df, toy["y"], list(df), table, indicator=[], categorical=[])
    reasons = log.set_index("variable")["reason"]
    assert kept == ["length_m"]                             # no sign is expected of it, so it may fall
    assert "monotone" in reasons["hump"] and "direction" in reasons["slope_p90_deg"]


def test_indicator_columns_are_judged_as_above_zero(toy):
    """The first two are positive for the same runs, but there one falls while the other rises."""
    positive, size = toy["sig"] > 0, toy["noise"].clip(-3, 3)
    df = pd.DataFrame({"slope_over_40_pct": np.where(positive, 30 - size, 0),
                       "along_over_40_pct": np.where(positive, 30 + size, 0),
                       "rock_inside_pct": np.where(toy["sig"] + toy["gappy"].fillna(0) > 0, 30 - 5 * toy["sig"], 0)})
    assert va.correlation_clusters(df, list(df), mc.LINEAR_CLUSTER_RHO).nunique() == 3
    table = va.bivariate_table(df, toy["y"], list(df)).assign(monotone=False)
    kept, log = va.linear_redundancy(df, toy["y"], list(df), table, indicator=list(df), categorical=[])
    log = log.set_index("variable")
    assert log.loc["slope_over_40_pct", "cluster"] == log.loc["along_over_40_pct", "cluster"]
    assert len(kept) == 2 and "rock_inside_pct" in kept
    phi = np.corrcoef(positive, df["rock_inside_pct"] > 0)[0, 1]
    assert log.loc[kept, "vif"].tolist() == pytest.approx([1 / (1 - phi ** 2)] * 2)


def test_indicator_direction_is_that_of_being_above_zero(toy):
    """Positive only for some of the easiest runs, whatever the table says of the values themselves."""
    df = pd.DataFrame({"len_over_30_m": np.where((toy["y"] == 0) & (toy["noise"] > 1), 1.0, 0)})
    table = va.bivariate_table(df, toy["y"], list(df)).assign(direction=1)
    kept, log = va.linear_redundancy(df, toy["y"], list(df), table, indicator=list(df), categorical=[])
    assert kept == [] and "direction" in log["reason"][0]


def test_equal_members_of_a_cluster_give_way_to_a_part_a_column(toy):
    share = 50 + 10 * toy["sig"].clip(-4, 4)
    df = pd.DataFrame({"slope_p50_deg": share / 2, "slope_over_20_pct": share, "slope_over_10_pct": share + 5})
    table = va.bivariate_table(df, toy["y"], list(df))
    assert table["iv_mean"].nunique() == 1
    table["iv_mean"] += [1e-12, 0, 1e-12]                   # rounding of the computer, not a stronger variable
    assert va.linear_redundancy(df, toy["y"], list(df), table, [], [])[0] == ["slope_over_20_pct"]


# ---------------------------------------------------------------- the funnel

def test_funnel_drops_and_logs_each_reason(toy):
    cols = ["const", "mostly_missing", "noise", "sig", "sig2", "rare", "not_allowed"]
    spec, log = va.selection_funnel(toy, toy["y"], cols, allowed=set(cols) - {"not_allowed"}, expected_sign={c: 0 for c in cols})
    reasons = log[log["decision"] == "dropped"].set_index("variable")["reason"]
    assert "allowlist" in reasons["not_allowed"] and "quality" in reasons["const"]
    assert "quality" in reasons["mostly_missing"] and "power" in reasons["noise"]
    assert ("sig" in spec["linear_full"]["columns"]) != ("sig2" in spec["linear_full"]["columns"])
    assert "rare" in spec["tree"]["columns"] and "rare" in spec["linear_full"]["indicator"]
    assert set(spec["tree"]) == {"columns", "log", "share", "indicator", "spline", "categorical", "monotone"}
    assert spec["tree"]["indicator"] == [] and set(spec) == {"linear_full", "tree"}


def test_quality_limits(toy):
    """More than 50% missing or more than 99% one value is too much; 90% zeros make an indicator."""
    share = np.arange(len(toy)) / len(toy)              # which rows are missing or 0; the class is random along them
    sig = 10 + toy["sig"]
    df = pd.DataFrame({
        "half_missing": sig.where(share >= 0.5), "over_half_missing": sig.where(share >= 0.501),
        "one_value": np.where(share < 0.99, 0, sig), "over_one_value": np.where(share < 0.991, 0, sig),
        "mostly_zero": np.where(share < 0.9, 0, sig), "fewer_zeros": np.where(share < 0.899, 0, sig),
        "below_zero": np.where(share < 0.95, 0, toy["sig"])})
    _, log = va.selection_funnel(df, toy["y"], list(df), set(df), {})
    quality = log[log["stage"] == "quality"].set_index("variable")["decision"]
    assert set(quality.index[quality == "dropped"]) == {"over_half_missing", "over_one_value"}
    assert va.indicator_columns(df.assign(text="0"), [*df, "text"]) == ["one_value", "over_one_value", "mostly_zero"]


def test_power_needs_only_one_of_the_two_measures(toy):
    """A weak trend over all runs shows in the accuracy ratio, a strong one of few runs in the IV."""
    df = pd.DataFrame({"trend": (toy["sig"] + 8 * toy["noise"] > 0).astype(int), "few": toy["rare"].where(toy.index % 2 == 0, 0)})
    t = va.bivariate_table(df, toy["y"], list(df)).set_index("variable")
    assert t.loc["trend", "iv_mean"] < mc.MIN_IV < t.loc["few", "iv_mean"]
    assert abs(t.loc["few", "ar"]) < mc.MIN_UNIVARIATE_AR < t.loc["trend", "ar"]
    assert va.selection_funnel(df, toy["y"], list(df), set(df), {})[0]["tree"]["columns"] == ["trend", "few"]


def test_linear_models_accept_less_repetition_than_tree_models(toy):
    """Two variables that correlate at 0.88: over the limit of the linear lists, under that of the tree list."""
    df = pd.DataFrame({"first": toy["sig"], "second": toy["sig"] + 0.5 * toy["noise"]})
    spec, _ = va.selection_funnel(df, toy["y"], list(df), set(df), {})
    assert spec["tree"]["columns"] == ["first", "second"] and spec["linear_full"]["columns"] == ["first"]


def test_funnel_goes_by_the_signs_it_is_given(toy):
    spec, log = va.selection_funnel(toy, toy["y"], ["sig"], {"sig"}, {"sig": -1})
    assert spec["linear_full"]["columns"] == [] and spec["tree"]["columns"] == ["sig"]
    assert "direction" in log["reason"].iloc[-1]


def test_funnel_that_leaves_nothing(toy):
    for cols in (["noise"], ["const"], ["not_allowed"], []):
        spec, log = va.selection_funnel(toy, toy["y"], cols, {"noise", "const"}, {})
        assert spec["tree"]["columns"] == spec["linear_full"]["columns"] == []
        assert (log["decision"] == "dropped").sum() == len(cols) and "vif" in log


def test_funnel_log_has_one_row_per_variable_and_stage(toy):
    cols = ["not_allowed", "const", "noise", "sig", "sig2", "rare", "grade"]
    _, log = va.selection_funnel(toy, toy["y"], cols, set(cols[1:]), dict.fromkeys(cols, 0))
    assert list(log) == ["list", "variable", "stage", "decision", "reason", "cluster", "vif"]
    assert not log.duplicated(["list", "variable", "stage"]).any() and set(log["decision"]) == {"kept", "dropped"}
    counts = log.groupby(["list", "stage"])["decision"].value_counts().unstack(fill_value=0)
    assert counts.loc[("both", "allowlist")].tolist() == [1, 6] and counts.loc[("both", "quality")].tolist() == [1, 5]
    assert counts.loc[("both", "power")].tolist() == [1, 4]
    assert counts.loc[("tree", "redundancy")].tolist() == counts.loc[("linear", "redundancy")].tolist() == [1, 3]
    last = log[log["stage"] == "redundancy"].set_index(["list", "variable"])
    twin = last.loc["tree"].query("decision == 'dropped'")
    assert twin["reason"].str.contains("sig").all() and last.loc["tree"].drop("grade")["cluster"].notna().all()
    assert last.loc["linear"].query("decision == 'kept'").drop("grade")["vif"].between(1, 5).all()


def test_excluded_band_does_not_take_its_cluster_with_it(toy):
    """The band 40-50 is the stronger one of the pair; the tree list keeps it, linear models may not use it."""
    over = (10 * toy["sig"] + 3 * toy["noise"]).clip(0)
    df = pd.DataFrame({"slope_40_50_pct": (10 * toy["sig"] + 2.5 * toy["noise"]).clip(0), "slope_over_40_pct": over})
    iv = va.bivariate_table(df, toy["y"], list(df)).set_index("variable")["iv_mean"]
    assert iv["slope_40_50_pct"] > iv["slope_over_40_pct"]
    spec, log = va.selection_funnel(df, toy["y"], list(df), set(df), mc.EXPECTED_SIGN)
    assert "slope_over_40_pct" in spec["linear_full"]["columns"] and "slope_40_50_pct" not in spec["linear_full"]["columns"]
    assert spec["tree"]["columns"] == ["slope_40_50_pct"]


def test_leakage_alarm_stops_the_run(toy):
    leaky = toy.assign(forest_inside_pct=toy["y"] * 30.0)
    with pytest.raises(SystemExit, match="leakage"):
        va.selection_funnel(leaky, leaky["y"], ["sig", "forest_inside_pct"], allowed={"sig", "forest_inside_pct"},
                            expected_sign={"sig": 0, "forest_inside_pct": 0})
    falling = toy.assign(forest_inside_pct=100 - toy["y"] * 30.0)
    with pytest.raises(SystemExit, match="forest_inside_pct"):
        va.selection_funnel(falling, falling["y"], ["forest_inside_pct"], {"forest_inside_pct"}, mc.EXPECTED_SIGN)


@pytest.mark.parametrize("column", ["slope_p90_deg", "slope_over_30_pct", "steepest_50m_deg", "slope_p90_grp_z"])
def test_steepness_may_be_a_near_perfect_ranking(toy, column):
    """Blocks A-C and G describe the slope itself, which is what the ratings are about."""
    df = pd.DataFrame({column: toy["y"] * 30.0 + toy["noise"]})
    spec, _ = va.selection_funnel(df, toy["y"], [column], {column}, mc.EXPECTED_SIGN)
    assert spec["linear_full"]["columns"] == [column]


def test_spec_records_how_each_column_is_treated(toy):
    wide = np.exp(toy["sig"])                               # skewed to the right
    df = pd.DataFrame({
        "length_m": 100 * wide, "slope_p90_deg": 20 + toy["sig"], "slope_over_30_pct": toy["rare"], "rock_near_pct": wide,
        "slope_p90_grp_z": wide - 1, "grooming_cat": toy["grade"]})
    entry = va.spec_entry(df, list(df), ["slope_over_30_pct"])
    assert entry == {
        "columns": list(df), "log": ["length_m"], "share": ["slope_over_30_pct", "rock_near_pct"],     # z is below 0 in places
        "indicator": ["slope_over_30_pct"], "spline": [], "categorical": ["grooming_cat"],
        "monotone": ["slope_p90_deg", "slope_over_30_pct", "slope_p90_grp_z"]}
    assert va.spec_entry(df, ["slope_p90_deg"]) == dict.fromkeys(SPEC_KEYS, []) | {
        "columns": ["slope_p90_deg"], "monotone": ["slope_p90_deg"]}


def test_funnel_marks_text_and_mostly_zero_columns(toy):
    df = toy.rename(columns={"rare": "slope_over_40_pct"})
    spec, _ = va.selection_funnel(df, df["y"], ["grade", "slope_over_40_pct", "sig"], set(df), {})
    for name, indicator in (("tree", []), ("linear_full", ["slope_over_40_pct"])):
        assert spec[name]["columns"] == ["grade", "slope_over_40_pct", "sig"]       # in the order they were given
        assert spec[name]["categorical"] == ["grade"] and spec[name]["indicator"] == indicator
        assert set(spec[name]) == SPEC_KEYS and spec[name]["share"] == spec[name]["monotone"] == ["slope_over_40_pct"]


def test_spec_fits_the_models(model_frame):
    """The whole allowlist of the made-up dataset, from the funnel into a linear and a tree model."""
    dev = model_frame[model_frame["split"] == "dev"]
    before = dev.copy()
    spec, log = va.selection_funnel(dev, dev["y"], mc.ALLOWLIST, set(mc.ALLOWLIST), mc.EXPECTED_SIGN)
    pd.testing.assert_frame_equal(dev, before)
    assert not set(spec["linear_full"]["columns"]) & set(mc.LINEAR_EXCLUDE)
    assert "slope_p90_deg" in set(log["variable"]) and any(c in mc.MONOTONE_UP for c in spec["linear_full"]["columns"])
    for family, params in (("F2", {}), ("F4", {"n_estimators": 20, "early_stopping_rounds": 5})):
        model = om.fit_model(om.build_model(family, params, spec), dev, dev["y"], dev["group_id"])
        assert np.isfinite(model.predict_proba(dev)).all()
