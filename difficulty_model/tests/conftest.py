"""Test data shared by the difficulty_model tests: a made-up modeling dataset, and a quick run on it.

make_model_frame returns a small frame with the columns and the structure of
difficulty_model_data.csv, so that training, evaluation and dashboard tests need no real data.
quick_model_dir is a data folder with that dataset and everything a --quick run makes of it, up to the
dashboard, the page of the resort groups and the process pages.
SPEC and CANDS stand for the predictor lists and the three candidates where any will do.
GROUP_SPEC and small_models are predictor lists with resort-related predictors (block G), and three candidates that use them.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))
sys.path.insert(0, str(PACKAGE_DIR.parent / "osm_data"))

import build_dataset as bd  # noqa: E402
import clean_dataset as cd  # noqa: E402
import evaluate_models as ev  # noqa: E402
import group_page as gp  # noqa: E402
import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
import ordinal_models as om  # noqa: E402
import process_pages as pp  # noqa: E402
import run_groups as rg  # noqa: E402
import train_models as tm  # noqa: E402
from merge_features import map_link  # noqa: E402

PLACES = [(-121.5, 47.4, "US"), (-122.9, 50.1, "CA"),   # west of -115
          (-106.4, 39.6, "US"), (-114.2, 51.1, "CA"),   # -115 to -102
          (-90.0, 46.5, "US"), (-89.3, 48.3, "CA"),     # -102 to -82
          (-72.8, 44.5, "US"), (-74.6, 46.2, "CA")]     # east of -82; the groups take these places in turn
SCORE_ONLY_ROWS = 60                                    # half of them without a rating, half freeride
LABEL_LIMITS = (10, 17, 23, 30, 36)                     # steepness at which the next harder rating starts
WORDS = ("Ridge", "Glade", "Chute", "Meadow", "Way", "Park", "Main Street", "North Side")   # run names start with these
AREA_SHARE, STRAIGHT_SHARE = 0.12, 0.2                  # share of the runs mapped as an area, and of those the share without a path
SURFACE_ODDS = {"forest": 0.8, "scrub": 0.2, "grassland": 0.3}  # share of runs with some of it; other types: 0.05

BASE = {"log": [], "share": [], "indicator": [], "spline": [], "categorical": [], "monotone": []}  # how no column is prepared
SPEC = {"linear": BASE | {"columns": ["a", "b", "gappy", "cat"], "categorical": ["cat"], "spline": ["gappy"]},
        "linear_full": BASE | {"columns": ["a", "b", "noise", "gappy", "cat"], "categorical": ["cat"]},
        "tree": BASE | {"columns": ["a", "b", "noise", "gappy", "cat"], "categorical": ["cat"],
                        "monotone": ["a"]}}             # a feature_spec.json for made-up columns
CANDS = [{"slot": slot, "family": family, "params": {}, "n_trees": None, "temperature": None, "reason": "test"}
         for slot, family in enumerate(("F1", "F4", "F5"), start=1)]    # the candidates of a candidates.json

GROUP_SPEC = {  # real predictors, some of block G among them, prepared in every way the page can repeat for block G
    "linear": BASE | {"columns": ["slope_p90_deg", "length_m", "forest_total_pct", "grooming_cat", "slope_p90_grp_rank",
                                  "ctx_missing"],
                      "log": ["length_m", "ctx_missing"], "share": ["forest_total_pct"], "indicator": ["ctx_missing"],
                      "categorical": ["grooming_cat"]},     # with a category the preparation lists unused columns by name
    "tree": BASE | {"columns": ["slope_p90_deg", "steepest_100m_deg", "length_m", "vertical_m", "forest_total_pct", "grooming_cat",
                                *mc.BLOCKS["G"]],
                    "log": ["length_m", "grp_vertical_m", "ctx_missing"], "share": ["forest_total_pct"],
                    "categorical": ["grooming_cat"], "monotone": ["slope_p90_deg", "slope_p90_grp_rank"]}}
SMALL_FAMILIES = {"F1": ({}, None), "F6": ({"hidden_layer_sizes": [8], "max_iter": 30}, None),
                  "F5": ({"max_depth": 3}, [12, 15, 9])}    # family of candidates 1 to 3 -> settings, number of trees


def make_model_frame(n: int = 600, groups: int = 30, seed: int = 0, areas: bool = True) -> pd.DataFrame:
    """Make up a modeling dataset as clean_dataset.py would write it.

    A run's slope angles follow a normal distribution, from which its percentiles and steepness
    bands are worked out; the rating depends on slope_p90_deg and chance. All other predictors
    are plausible but have nothing to do with the rating.

    The groups lie in all four longitude bands of the evaluation and in both countries. Every
    fifth one is the out-of-resort test set. One group is large, and with the default sizes two
    have too few runs for local context (block G is NaN there).

    AREA_SHARE of the runs of every split are run areas, two of three with a run line on their
    ground (as area_on_line says; no trail is joined with that of another run for it). STRAIGHT_SHARE of
    them have the flag path_straight, and so no PATH_PREDICTORS and no rank for their steepest 100 m.
    They are ordinary rows until the end, so all their other values, and all those of the lines, are the
    same with areas=False.

    Args:
        n: Number of rows with status "model". They come first.
        groups: Number of groups.
        seed: Seed of the random numbers.
        areas: Whether some of the runs are run areas. Without, all are lines.

    Returns:
        n + SCORE_ONLY_ROWS rows with the columns of difficulty_model_data.csv that the later
        scripts use. No row is dropped.
    """
    rng = np.random.default_rng(seed)
    total = n + SCORE_ONLY_ROWS
    rows = np.arange(total)
    size = np.ones(groups)
    size[1], size[2:4] = 3.5, 0.2
    group = np.concatenate([np.searchsorted(np.cumsum(size) / size.sum(), (np.arange(n) + 0.5) / n),
                            np.arange(SCORE_ONLY_ROWS) % groups])
    freeride = rows >= n + SCORE_ONLY_ROWS // 2

    def near(values, noise: float = 0.5) -> np.ndarray:
        """The values with some noise, never below 0."""
        return np.clip(values + rng.normal(0, noise, total), 0, None)

    def some(odds: float) -> np.ndarray:
        """1 for about this share of the rows, 0 for the others."""
        return (rng.random(total) < odds).astype(int)

    def bands(kind: str, middle: np.ndarray, spread: np.ndarray, gentle: str) -> dict:
        """Block B for one kind of slope, from the share of its angles under each limit."""
        under = dict(zip((10, 20, 30, 40, 50), norm.cdf(np.array([[10], [20], [30], [40], [50]]), middle, spread)))
        under[90] = np.ones(total)
        shares = {f"{kind}_{lo}_{hi}_pct": under[hi] - under[lo] for lo, hi in zip(under, list(under)[1:])}
        shares |= {f"{kind}_over_{deg}_pct": 1 - under[deg] for deg in (10, 20, 30, 40)}
        return {c: (100 * share).round(3) for c, share in (shares | {gentle: under[10]}).items()}

    # Slope: the angles of a run have this middle and spread.
    middle = np.clip(15 + 2.5 * rng.normal(size=groups)[group] + 6 * rng.normal(size=total) + 8 * freeride, 2, None)
    spread = rng.uniform(2, 8, total)
    ratio = rng.uniform(0.6, 1, total)
    along = middle * ratio
    df = pd.DataFrame({
        "osm_key": [f"w{1000 + i}" for i in rows], "group_id": [f"g{g}" for g in group],
        "slope_mean_deg": near(middle), "slope_max_deg": near(middle + 3 * spread),
        "slope_sd_deg": near(spread, 0.2), "fall_line_ratio": ratio,
        **{f"slope_p{p}_deg": near(middle + norm.ppf(p / 100) * spread) for p in (50, 75, 90, 95, 99)},
        **{f"along_p{p}_deg": near(along + norm.ppf(p / 100) * spread) for p in (50, 90)},
        "max_grade_pct": near(100 * np.tan(np.radians(along + 2 * spread)), 3),
        "p90_grade_pct": near(100 * np.tan(np.radians(along + 1.3 * spread)), 3),
        "avg_grade_pct": near(100 * np.tan(np.radians(along)), 2),
        "cross_p90_deg": near(12 * (1 - ratio) + spread, 1), "cross_mean_abs_deg": near(6 * (1 - ratio) + spread / 2, 1),
        **bands("slope", middle, spread, "slope_0_10_pct"), **bands("along", along, spread, "along_under_10_pct"),
        "flat_pct": (100 * norm.cdf(5, middle, spread)).round(3),
        "uphill_pct": (100 * norm.cdf(-2, along, spread)).round(3), "traverse_pct": (30 * (1 - ratio)).round(3),
    }, index=rows)

    # Size, shape and place.
    place = np.array(PLACES, dtype=object)[group % len(PLACES)]
    length = np.exp(rng.normal(np.log(450), 1.2, total)).clip(20, 9000)
    vertical = length * np.sin(np.radians(along))
    ele_min = rng.uniform(500, 2500, groups)[group] + rng.uniform(0, 500, total)
    df = df.assign(
        length_m=length, vertical_m=vertical, descent_m=near(vertical, 0.2), ele_min=ele_min, ele_max=ele_min + vertical,
        ascent_share=rng.exponential(0.03, total).clip(0, 1) * some(0.5), n_parts=1 + some(0.05),
        sinuosity=np.where(rows % 97 == 5, np.nan, 1 + rng.exponential(0.1, total)),
        longest_over_25_m=length * norm.sf(25, middle, spread) * 0.6, len_over_30_m=length * norm.sf(30, middle, spread),
        longest_over_30_m=length * norm.sf(30, middle, spread) * 0.6,
        lat=place[:, 1].astype(float) + 0.1 * (group // len(PLACES)) + rng.uniform(0, 0.02, total),
        lon=place[:, 0].astype(float) + rng.uniform(0, 0.02, total), country=place[:, 2],
        resort=pd.Series([f"Resort {g}" for g in group]).where(group % 7 != 5),
        dem_res_m=rng.choice([1.0, 10.0, 30.0], total, p=[0.75, 0.1, 0.15]))
    df = df.assign(
        steepest_50m_deg=near(middle + 2 * spread).round(2), steepest_100m_deg=near(middle + 1.6 * spread),
        steepest_200m_deg=near(middle + 1.2 * spread), steepest_100m_along_deg=near(along + 1.6 * spread),
        dem_coarse=(df["dem_res_m"] >= 10).astype(int), sample_spacing_m=df["dem_res_m"],
        n_slope_samples=5 + (length / df["dem_res_m"]).astype(int), n_coverage_samples=(length / 2).astype(int),
        vertical_datum=np.where(df["country"] == "CA", "CGVD2013", "NAVD88"),
        map_link=[map_link(shapely.Point(lon, lat)) for lon, lat in zip(df["lon"], df["lat"])])
    df["steepest_50m_deg"] = df["steepest_50m_deg"].where(df["sample_spacing_m"] <= 10)

    # Surroundings, tags and aspect.
    for name in mc.SURROUNDING_TYPES:
        odds = SURFACE_ODDS.get(name, 0.05)
        df[f"{name}_inside_pct"] = (some(odds) * rng.uniform(0, 70, total)).round(1)
        df[f"{name}_near_pct"] = (some(odds) * rng.uniform(0, 30, total)).round(1)
    aspect = rng.uniform(0, 360, total)
    aspect[df["slope_p90_deg"] < 8] = np.nan                                        # rule R20: no main direction
    df = df.assign(
        lift_near_pct=some(0.3) * rng.uniform(0, 50, total), other_run_near_pct=some(0.6) * rng.uniform(0, 60, total),
        road_path_near_pct=some(0.2) * rng.uniform(0, 40, total), unmapped_pct=some(0.7) * rng.uniform(0, 100, total),
        forest_total_pct=df["forest_inside_pct"] + df["forest_near_pct"],
        gladed=some(0.1), lit=some(0.05), oneway=some(0.3), is_road=some(0.03),
        grooming_cat=rng.choice(["untagged", "classic", "mogul", "backcountry", "other"], total,
                                p=[0.55, 0.25, 0.07, 0.05, 0.08]),
        aspect_main_deg=aspect, aspect_missing=np.isnan(aspect).astype(int),
        northness=np.nan_to_num(np.cos(np.radians(aspect))), eastness=np.nan_to_num(np.sin(np.radians(aspect))),
        aspect_spread=np.where(np.isnan(aspect), 1.0, rng.uniform(0, 1, total)))

    # Rating, from the steepness and chance.
    y6 = np.digitize(df["slope_p90_deg"] + rng.normal(0, 4, total), LABEL_LIMITS)
    label = pd.Series(np.array(mc.TARGET6_ORDER)[y6]).where(rows < n)
    conflict = (some(0.06) == 1) & (y6 > 0) & (rows < n)
    df = df.assign(
        difficulty_raw=label.mask(freeride, "freeride"), y=label.map(mc.TARGET_MAP), y6=pd.Series(y6).where(rows < n),
        status=np.where(rows < n, "model", "score_only"), drop_rule=pd.Series(np.nan, index=rows, dtype="str"),
        label_conflict=conflict.astype(int), label_conflict_values=("novice;" + label).where(conflict),
        feature_id=df["osm_key"], merged_count=1 + conflict,
        merged_ids=(df["osm_key"] + ";" + df["osm_key"] + "00").where(conflict))

    # Flags, and the pipeline's own flags behind some of them.
    uphill, mixed_sources, steep = some(0.02), some(0.03), (df["max_grade_pct"] > 100).astype(int)
    climb = df["descent_m"] * df["ascent_share"] / (1 - df["ascent_share"])         # in skiing direction
    pipeline_flags = pd.DataFrame({"uphill": uphill, "steep": steep, "coarse": df["dem_coarse"], "mixed_sources": mixed_sources})
    df = df.assign(
        elevation_flags=[";".join(pipeline_flags.columns[row == 1]) or None for row in pipeline_flags.to_numpy()],
        drop_m=np.where(uphill == 1, -vertical, vertical), ascent_m=np.where(uphill == 1, df["descent_m"], climb),
        descent_drawn_m=np.where(uphill == 1, climb, df["descent_m"]),
        drawn_uphill=uphill, steep_flag=steep, mixed_sources=mixed_sources,
        very_short=(length < 50).astype(int), short=((length >= 50) & (length < 100)).astype(int),
        very_long=(length > 5000).astype(int), flat=(vertical < 5).astype(int), overlaps_longer_run=0,
        closed_loop=df["sinuosity"].isna().astype(int), lifecycle=pd.Series(np.nan, index=rows, dtype="str"),
        tag_keys=pd.Series(np.nan, index=rows, dtype="str"), has_label_like_tag=0)

    # Names: about a third of a group's runs share theirs with one or two others, half of the rest have none.
    position = pd.Series(group).groupby(group).cumcount().to_numpy()
    pieces = 2 + group % 2
    shared = (rows < n) & ((position // pieces + 1) * pieces <= 0.36 * np.bincount(group[:n], minlength=groups)[group])
    number = np.where(shared, position // pieces, 100 + position)
    df["name"] = pd.Series([f"{WORDS[i % len(WORDS)]} {i}" for i in number]).where(shared | (position % 2 == 0))
    df = df.join(pd.DataFrame([bd.name_keywords(name) for name in df["name"]]))
    df["trail_id"] = cd.trail_ids(df, [])
    df = df.join(rg.context_features(df))

    # Splits: whole groups out, then whole trails of the other groups, but never a group's first trail.
    inside = df[(rows < n) & (group % 5 != 0)]
    trails = inside.drop_duplicates("trail_id")
    drawn = rng.choice(trails.loc[trails["group_id"].duplicated(), "trail_id"], round(mc.IN_RESORT_SHARE * len(trails)),
                       replace=False)
    df["split"] = pd.Series(np.nan, index=rows, dtype="str")
    df.loc[(rows < n) & (group % 5 == 0), "split"] = "test"
    df.loc[inside.index, "split"] = np.where(inside["trail_id"].isin(drawn), "test_in", "dev")
    for repeat in (1, 2, 3):
        fold = dict(zip(inside["group_id"].unique(), rng.permutation(inside["group_id"].nunique()) % mc.N_FOLDS))
        df[f"cv_fold_r{repeat}"] = df["group_id"].map(fold).where(df["split"] == "dev")

    # Run areas, drawn within each split with random numbers of their own, so that no other value changes.
    draw = pd.Series(np.random.default_rng([seed, 1]).permutation(total)).groupby(df["split"].fillna("none")).rank(pct=True)
    area, straight = areas & (draw <= AREA_SHARE), areas & (draw <= AREA_SHARE * STRAIGHT_SHARE)
    df = df.assign(is_area=area.astype(int), mapped_as=np.where(area, "area", "line"), path_length_m=df["length_m"].where(area),
                   area_on_line=(area & (rows % 3 > 0)).astype(int))
    df.loc[straight, [*mc.PATH_PREDICTORS, "steepest_100m_grp_rank"]] = np.nan
    df.loc[straight, "closed_loop"] = 0             # as rule R19 has it: no path, so no loop
    df.loc[straight, "elevation_flags"] = [";".join(filter(None, [flags, "path_straight"]))
                                           for flags in df.loc[straight, "elevation_flags"].fillna("")]
    return df.copy()        # one block of memory again after all the added columns


@pytest.fixture(scope="session")
def model_frame() -> pd.DataFrame:
    """The default frame of make_model_frame. Shared by all tests, so change only a copy."""
    return make_model_frame()


def make_manifests(frame: pd.DataFrame) -> dict[str, dict]:
    """Make up the manifests that build_dataset.py and clean_dataset.py write beside the dataset.

    Args:
        frame: A frame of make_model_frame.

    Returns:
        The content of difficulty_dataset.json and difficulty_cleaning.json, by file name. The counts are
        those of the frame; the input files and seeds are made up. The rules hashes are those of the two
        scripts as they are, because each script refuses data made with other rules.
    """
    model = frame[frame["status"] == "model"]
    dev = model[model["split"] == "dev"]
    folds = {f"r{repeat}": dev[f"cv_fold_r{repeat}"].astype(int) for repeat in (1, 2, 3)}

    def shares(y: pd.Series) -> dict[str, float]:
        """Share of each class."""
        return {name: float((y == k).mean()) for k, name in enumerate(mc.CLASS_NAMES)}

    size = model["split"].value_counts()
    largest = {name: runs["group_id"].value_counts().head(cd.LARGEST_GROUPS) for name, runs in model.groupby("split")}
    splits = {
        "seeds": {"test": mc.SEED} | dict(zip(folds, mc.CV_SEEDS)),
        "fold_sizes": {"test": [int(size["test"]), *map(len, np.array_split(np.arange(len(model) - size["test"]), 4))]}
                      | {name: fold.value_counts().sort_index().tolist() for name, fold in folds.items()},
        "class_shares": {name: shares(runs["y"]) for name, runs in model.groupby("split")}
                        | {name: [shares(y) for _, y in dev["y"].groupby(fold)] for name, fold in folds.items()},
        "largest_groups": {name: [{"group_id": group, "rows": int(n), "share": float(n / size[name])}
                                  for group, n in rows.items()]
                           for name, rows in largest.items()},
        "rows_by_split": size.to_dict(),
        "rows_by_mapped_as": {name: {kind: int((runs["mapped_as"] == kind).sum()) for kind in ("line", "area")}
                              for name, runs in model.groupby("split")}}
    on_line = int(frame["area_on_line"].sum())
    ground = {"pairs": on_line, "areas_on_a_line": on_line, "largest_set": 2}
    made_up = {"inputs": {"made_up": {"path": "made up", "size": 1, "mtime_ns": 1}}}
    return {
        "difficulty_dataset.json": made_up | {
            "rules_hash": bd.rules_hash(), "input_snapshot": "2026-11-08T21:21:35Z", "rows": len(frame),
            "rows_by_mapped_as": {kind: int((frame["mapped_as"] == kind).sum()) for kind in ("line", "area")},
            "rows_by_raw_label": frame["difficulty_raw"].fillna(bd.NO_LABEL).value_counts().to_dict(),
            "groups": {"n_groups": int(frame["group_id"].nunique()),
                       "largest_share": float(frame["group_id"].value_counts(normalize=True).max()),
                       "rebuilt": []},
            "untagged_counts": {name: int(len(frame) - frame[name].sum()) for name in ("gladed", "lit", "oneway")},
            "feature_ids_attached": True},
        "difficulty_cleaning.json": made_up | {"rules_hash": cd.rules_hash()} | cd.summarize(frame, []) | {
            "same_ground": ground, "splits": splits}}


def fit_small(frame: pd.DataFrame, family: str, params: dict, n_trees: list[int] | None) -> dict:
    """Fit a model on the development runs, with the lists of GROUP_SPEC.

    Args:
        frame: A frame of make_model_frame.
        family: "F1", "F5" or "F6".
        params: The settings of the family.
        n_trees: F5: the number of trees per threshold, or None to stop early.

    Returns:
        What a file of train_models.py holds: model, temperature, family and columns.
    """
    dev = frame[frame["split"] == "dev"]
    model = om.build_model(family, params, GROUP_SPEC, n_trees)
    om.fit_model(model, dev, dev["y"].to_numpy(int), dev["group_id"].to_numpy())
    return {"model": model, "temperature": None, "family": family, "columns": GROUP_SPEC[mc.FAMILY_LISTS[family]]["columns"]}


@pytest.fixture(scope="session")
def small_models(model_frame) -> list[dict]:
    """Three fitted candidates, F1, F6 and F5, as the real ones are. Shared by all tests, so change only a copy."""
    return [fit_small(model_frame, family, *settings) for family, settings in SMALL_FAMILIES.items()]


@pytest.fixture(scope="session")
def quick_model_dir(tmp_path_factory, model_frame) -> Path:
    """A data folder with the made-up dataset, on which the scripts have run once with --quick.

    The dataset files are in <folder>/model; the results of training and evaluation, the dashboard, the page
    of the resort groups and the process pages are in <folder>/model/quick. Shared by all tests, so copy it before changing anything.
    """
    data_dir = tmp_path_factory.mktemp("quick")
    folder = mc.model_dir(data_dir)
    folder.mkdir()
    model_frame.to_csv(folder / "difficulty_model_data.csv", index=False)
    for name, content in make_manifests(model_frame).items():
        (folder / name).write_text(json.dumps(content))
    with warnings.catch_warnings():
        # Four folds of this small frame leave F2 only 200 runs to fit on. With a weak penalty it then never settles.
        warnings.filterwarnings("ignore", "The max_iter was reached", ConvergenceWarning)
        tm.main(["--data-dir", str(data_dir), "--quick", "--jobs", "4"])
    ev.main(["--data-dir", str(data_dir), "--quick", "--jobs", "4"])
    md.main(["--data-dir", str(data_dir), "--quick"])
    gp.main(["--data-dir", str(data_dir), "--quick"])
    pp.main(["--data-dir", str(data_dir), "--quick"])
    return data_dir
