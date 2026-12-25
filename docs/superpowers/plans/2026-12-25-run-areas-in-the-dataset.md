# Run Areas in the Difficulty Dataset: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution model:** implementers and reviewers on Opus at xhigh effort. The plan itself is reviewed the same way before Task 1.

**Goal:** Train the difficulty model on every rated run area as well as on the run lines, then run the final test once.

**Architecture:** `build_dataset.py` adds one row per run area, with the predictors that lines have, worked out from `area_samples`, `area_path_samples` and `area_paths` of `ski_elevation.gpkg`. `clean_dataset.py` puts areas through the same rules and keeps an area and the lines on its ground on the same side of every split. The training needs no change of method. The evaluation reports lines and areas apart.

**Tech Stack:** Python 3.11 (conda env `coding-projects`), pandas, numpy, shapely, scipy, scikit-learn, XGBoost, statsmodels, pytest. No new packages.

**Spec:** the owner's words of 2026-12-25, "we are doing the run area work so that it will become training data" and "All rated areas", with the decisions below. The figures of areas come from [the plan for run area steepness](2026-12-24-run-area-steepness.md), called "the area plan" here; its section "Per run, for the difficulty model only" says what each predictor means for an area.

**Start condition:** Tasks 1-5 of the area plan are done, on the branch `claude/run-area-steepness`. This plan goes on there, and only then: Task 5 of the area plan rebuilds the dataset with the code of the branch and expects the modeled runs of today, which Task 2 here changes.

## Decisions

1. **Which areas.** Decided by the owner on 2026-12-25: all rated ones, also those with a run line inside. 1,924 areas have a rating on the scale. The cleaning rules hold for them too, so a few drop out (2 have heights of two datums). Another 209 have no rating (145) or are `freeride` (64); they only get a prediction.
   - *Known cost:* 1,262 rated areas share ground with a run line, 1,019 of them under the same name. Those runs count twice in training and in the test.
2. **An area and the lines on its ground stay together in every split.** Without it a run could be in training while its own outline is in the test. Whole resorts are safe already, because they are held out as groups. Trails are not: 243 of the 1,262 areas have no line of the same name (80 of them have no name at all). So `trail_id` joins an area with the lines on its ground. This is the one place where areas and lines are paired. It decides only which side of a split a run is on; no figure, name or rating is passed on.
   - **The held-back runs stay the ones nobody has seen.** Drawing the splits again with the areas in would put about half of the held-back lines into `dev`, and as many former `dev` lines, whose ratings and predictions are on today's pages, into the test sets (simulated: 2,868 of the 5,525 lines of the new out-of-resort set). So the lines are divided exactly as today, and the areas follow the lines. No line becomes held back that was not. The model is chosen again, but on `dev` rows only.
3. **`is_area` is a candidate predictor in a block of its own (J), which joins like the blocks F and G:** only when it lowers the RPS by more than one SE. The figures of an area mean something slightly different: its path reads 2 to 3 points steeper in grade, shares are of the ground and not of a line, and `other_run_near_pct` compares areas only with areas (0 on 26% of the areas, on 6% of the lines). In block H it would be dropped for telling little on its own, as `dem_coarse` was. If it does not join, nothing corrects for the difference, and the segment `mapped_as` shows what that costs.
4. **What stays empty.** The 247 areas with the straight direction have no path, so the stretches, `descent_m`, `ascent_share` and `sinuosity` are missing for them. Trees accept that; linear models and F6 take the median.
5. **Lines and areas are reported apart.** The main figures cover all test runs. `segments.csv` gets `mapped_as` with three values: `line`, `area on a line`, `area without a line`. A refit `lines_only` shows whether the areas helped or hurt the predictions for lines.
6. **Local context (block G) counts every run that is not dropped, areas too,** so a run mapped both ways counts twice in its resort. Ranks hardly move where a resort is mapped evenly. Leaving some areas out would need a second kind of row. 17 groups with 107 lines reach the minimum of 8 runs only with their areas.
7. **The 3D page keeps showing lines only.** Areas stay outlines without a rating or prediction. Showing theirs is a follow-up.

## Measured facts

Read-only, 2026-12-25, on the data of the 2026-11-08 snapshot. No rating of a test row was looked at.

- 2,133 areas: 1,924 rated on the scale, 64 `freeride`, 145 without a rating.
- 1,262 rated areas have a line on their ground (at least half of the line, or 50 m of it, inside). In no case do these lines belong to two groups.
- Joining trails this way makes 29,336 sets of 29,954 trails. The largest hold 24, 21 and 17 lines. 875 of the lines are in a set of two or more trails.
- 6 pairs of areas overlap by over 90% of the smaller one.
- The layer `multipolygons` has no columns `piste_oneway` and `highway`; there these tags are in `other_tags`.

## Global Constraints

- Python docstrings in Google style (`Args:`, `Returns:`), with tuple and dict returns explained. Constants get a comment saying what they mean.
- Use maintained libraries rather than hand-written standard algorithms.
- `CLAUDE.md`, the READMEs and `process_text.py` (with its `CHECKED` md5) are updated in the same change as the code.
- Every setting is in `model_config.py`. No rule of `clean_dataset.py` looks at a rating and the terrain together.
- Development uses only `dev` rows. **Never look at the ratings or predictions of rows whose split is `test` or `test_in`** before the final test. Nothing is chosen, tuned or trained again because of what the test shows.
- No figure of a run line may change, except block G, which depends on the neighbours. `group_id` and `split` of a line stay, but a line may go from `test_in` to `dev`.
- Real data: `/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data`, always with `--data-dir`. Only Task 6 writes there.
- Python: `/opt/miniconda3/envs/coding-projects/bin/python`. Tests: `python -m pytest osm_data/tests difficulty_model/tests`. Lint: `ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/`.
- Commit after every task. No push before Task 6 is done.

## Review Focus

1. A run line in `dev` whose outline is in `test_in`, through a chain of areas: the whole set must be on one side.
2. An area without a path (straight direction) or without any direction (level ground): the first is modeled with gaps, the second is dropped by R07, and neither stops the script.
3. An area missing a predictor for any other reason: the self-check must still fail.
4. A rating or a prediction of a held-back run, line or area, on a page before the final test.
5. An area that is a relation (`r123`) or has several parts or holes: key, OSM link and place must be right.

---

### Task 1: The predictors of one area

**Files:**
- Modify: `difficulty_model/sample_features.py`
- Test: `difficulty_model/tests/test_sample_features.py`

**Interfaces:**
- Consumes: `run_sample_features`, `weighted_percentiles`, `slope_bands`.
- Produces: `area_sample_features(slope, weight, along, cross, path) -> dict[str, float]`, with the keys of `SAMPLE_FEATURE_COLUMNS`. `slope`, `weight`: cells of the ground. `along`, `cross`: their angles in the straight direction, all NaN when there is a path. `path`: the five arrays that `run_sample_features` takes (`part, dist_m, slope, along, cross`), or None.

- [ ] **Step 1: Write the failing tests** (the file needs `import math`)

```python
GROUND = np.array([10.0, 20.0, 30.0, 40.0])
NO_ANGLE = np.full(4, np.nan)


def straight_path(n=301):
    """A path of n - 1 metres with the same angles everywhere."""
    return (np.zeros(n, int), np.arange(n, dtype=float), np.full(n, 25.5), np.full(n, 25.0), np.full(n, 5.0))


def test_area_with_a_path_takes_the_ground_from_its_cells_and_the_rest_from_the_path():
    f = sf.area_sample_features(GROUND, np.ones(4), NO_ANGLE, NO_ANGLE, straight_path())
    assert set(f) == set(sf.SAMPLE_FEATURE_COLUMNS)
    assert f["slope_p50_deg"] == pytest.approx(25) and f["slope_sd_deg"] == pytest.approx(math.sqrt(125))
    assert f["slope_over_10_pct"] == 100 and f["flat_pct"] == 0 and f["chk_slope_over_30_pct"] == 50
    assert f["along_p50_deg"] == 25 and f["chk_along_over_20_pct"] == 100 and f["cross_mean_abs_deg"] == 5
    assert f["steepest_100m_deg"] == pytest.approx(25.5) and f["longest_over_25_m"] == pytest.approx(300)
    assert f["len_over_30_m"] == 0 and f["fall_line_ratio"] == pytest.approx(25 / 25.5)
    assert f["n_parts"] == 1 and f["n_slope_samples"] == 4 and f["sample_spacing_m"] == 1


def test_area_cells_count_by_their_weight():
    f = sf.area_sample_features(GROUND, np.array([3.0, 1, 0, 0]), NO_ANGLE, NO_ANGLE, straight_path())
    assert f["chk_slope_10_20_pct"] == 75 and f["chk_slope_20_30_pct"] == 25


def test_area_with_the_straight_direction_has_no_stretches():
    f = sf.area_sample_features(GROUND, np.ones(4), np.array([-5.0, 0, 10, 20]), np.array([1.0, -1, 3, -3]), None)
    assert f["along_over_10_pct"] == 50 and f["uphill_pct"] == 25 and f["traverse_pct"] == 25
    assert f["fall_line_ratio"] == pytest.approx(7.5 / 25) and f["cross_mean_abs_deg"] == 2
    empty = {c for c, value in f.items() if math.isnan(value)}
    assert empty == {"steepest_50m_deg", "steepest_100m_deg", "steepest_200m_deg", "steepest_100m_along_deg",
                     "longest_over_25_m", "longest_over_30_m", "len_over_30_m", "sample_spacing_m"}


def test_level_area_has_only_the_figures_of_its_ground():
    f = sf.area_sample_features(np.ones(4), np.ones(4), NO_ANGLE, NO_ANGLE, None)
    assert f["flat_pct"] == 100 and math.isnan(f["along_p50_deg"]) and math.isnan(f["fall_line_ratio"])
```

- [ ] **Step 2: Run them.** `python -m pytest difficulty_model/tests/test_sample_features.py -q`. Expected: 4 failures, "has no attribute 'area_sample_features'".

- [ ] **Step 3: Implement**
  - Ground figures, from the cells: `slope_p*`, `slope_sd_deg`, `flat_pct`, `slope_0_10_pct`, `slope_over_10_pct`, the `chk_slope_*` bands, `n_slope_samples`.
  - All others: from `run_sample_features(*path)`; without a path from the cells' `along` and `cross`, weighted by area, with the stretches NaN; all NaN where `along` is NaN too. `n_parts` is 1 in every case.
  - Share the weighted figures with `run_sample_features` in a helper that takes angles and weights, so that a formula stands in one place. The existing tests of lines must pass unchanged.

- [ ] **Step 4: Run the file again.** Expected: all pass.
- [ ] **Step 5: Commit** "Work out the predictors of a run area".

---

### Task 2: One row per area in `difficulty_dataset.csv`

**Files:**
- Modify: `difficulty_model/model_config.py`, `difficulty_model/build_dataset.py`, `difficulty_model/README.md`, `CLAUDE.md`, `difficulty_model/process_text.py`
- Test: `test_model_config.py`, `test_build_dataset.py`, `conftest.py` in `difficulty_model/tests/`

**Interfaces:**
- Consumes: `area_sample_features`; the layers and columns that the area plan's Task 3 writes.
- Produces:
  - `model_config.BLOCKS["J"] = ["is_area"]` and `OPTIONAL_BLOCKS = ("F", "G", "J")`; `PATH_PREDICTORS`: the seven stretches of Task 1 without `sample_spacing_m`, and `descent_m`, `ascent_share`, `sinuosity`; `AREA_LINK_SHARE = 0.5`, `AREA_LINK_M = 50`.
  - `build_dataset.read_run_areas(merged) -> pd.DataFrame`: the columns of `read_run_lines`; `piste_oneway` and `highway` come from `other_tags`.
  - `build_dataset.iter_area_samples(gpkg)`: yields `(osm_key, slope, weight, along, cross, path)` per area.
  - `build_dataset.area_shape(geom, path, length_m) -> dict`: the keys of `shape_features`. `path` is None for a level area.
  - Dataset columns `is_area` (0/1) and, for areas, `length_m` = `path_length_m`. `mapped_as` is there already. The manifest gets `rows_by_mapped_as`.

- [ ] **Step 1: Write the failing tests**

```python
SQUARE = shapely.box(-111.600, 40.500, -111.598, 40.502)
PATH = shapely.MultiLineString([[(-111.599, 40.502, 100), (-111.599, 40.501, 60), (-111.599, 40.500, 20)]])


def test_place_and_points_of_an_area_come_from_its_path_and_outline():
    f = bd.area_shape(SQUARE, PATH, 222.1)
    assert f["sinuosity"] == pytest.approx(1, abs=0.001)
    assert f["points"][:, 1] == pytest.approx([40.502, 40.501, 40.500])
    assert SQUARE.contains(shapely.Point(f["lon"], f["lat"]))


def test_level_area_has_a_place_and_no_sinuosity():
    level = bd.area_shape(SQUARE, None, math.nan)
    assert math.isnan(level["sinuosity"]) and np.isfinite(level["points"]).all()


def test_area_predictors_are_named_in_the_config():
    assert "is_area" in mc.ALLOWLIST and set(mc.PATH_PREDICTORS) <= set(mc.ALLOWLIST)
```

  `build_table` empties `sinuosity` for areas with the flag `path_straight`. Extend the whole-build test on tiny GeoPackages with three areas: a closed way with a path, a relation with two parts and the flag `path_straight`, and a level one without a row in `area_paths`. Assert:
  - one row each, keyed `w…` and `r…`, with `is_area` 1, after all lines; the lines have `is_area` 0 and the same values as in a build without areas, `group_id` included;
  - `length_m` equals `path_length_m`; `difficulty_raw`, `oneway` and `is_road` come from the area's own tags;
  - every column of `PATH_PREDICTORS` is missing for the straight area, and `steepest_100m_deg` is there for the one with a path;
  - the build stops with "Run osm_data/elevation.py first" when the layer `area_samples` is missing.

- [ ] **Step 2: Run them.** Expected: failures that name the missing functions and constants.
- [ ] **Step 3: Implement**
  - `read_run_features` reads the kinds `run` and `run_area`.
  - The place (`lat`, `lon`) is `shapely.point_on_surface` of the valid outline; `points` are the start, the middle and the end of the path or the straight line, and for a level area three times the place.
  - `sample_table` holds lines and areas. The md5 of `build_dataset.py` joins the key of its cache, because the script reads the cells and paths.
  - Lines come first in the table, so that `assign_groups`, which numbers groups in the order in which they appear, gives the lines the ids they have today.
  - `feature_id` stays empty for areas; `without_feature_id` counts lines only.
  - The check of the bands against the stored ones runs apart for lines, areas with a path, and `path_straight` areas: these are 0.75% of all rows, and the check allows 1%.
- [ ] **Step 4: Update the shared test data.** `make_model_frame` gets about 12% areas (`is_area`, `mapped_as`, `area_on_line`; a fifth of them without `PATH_PREDICTORS`), also in the test sets. Existing rows are turned into areas with a random generator of their own, so that all other values stay.
- [ ] **Step 5: Update the documents.** `PREDICTORS` needs the words of `is_area`, `WORDS` those of `block:J`, and `BLOCK_NAMES` of the dashboard its name; above the table of predictors one paragraph says what "share of the run's length", start, end and path mean for an area; the sentences "a row per downhill run line" and "a row is a run line" change in `process_text.py`, the README and `CLAUDE.md`.
- [ ] **Step 6: Run both suites and ruff.** Expected: all pass.
- [ ] **Step 7: Commit** "Add the run areas to the difficulty dataset".

---

### Task 3: Clean the areas and keep the same ground together

**Files:**
- Modify: `difficulty_model/clean_dataset.py`, the documents as above
- Test: `difficulty_model/tests/test_clean_dataset.py`

**Interfaces:**
- Produces:
  - `same_ground(df, geoms) -> list[tuple[str, str]]`: pairs of `osm_key` that share ground, among all runs that are not dropped, unrated ones too. First (area, line) pairs, then pairs of areas, each sorted. An area and a line are a pair when the part of the line inside is at least `AREA_LINK_M` long, or `AREA_LINK_SHARE` of the line or of the area's longer side. Two areas are one when they overlap by `AREA_LINK_SHARE` of the smaller one. It searches across groups and stops if a pair spans two (none does today).
  - `trail_ids(df, pairs) -> pd.Series`: as today, then all trails that a pair joins, directly or through others, get the alphabetically first of their ids (`scipy.sparse.csgraph.connected_components`). Without pairs the result is that of today. `main` calls it once, on the whole table after `apply_rules`; `assign_splits` and `self_checks` read the column `trail_id` and work out nothing of their own.
  - `assign_splits(df)`: (1) divides the lines alone as today, with the same seeds and with trails that no pair joins; (2) an area in a group of the out-of-resort set is `test`; (3) elsewhere a set of trails with a `dev` line is `dev` as a whole, and any other set with a line stays `test_in`; (4) groups of areas only are `dev`; (5) of the sets of areas only in the other groups `IN_RESORT_SHARE` are drawn for `test_in` with `SEED`; (6) the folds are drawn on the new `dev` rows, areas included.
  - Column `area_on_line` (0/1): 1 for an area that shares ground with a line.

- [ ] **Step 1: Write the failing tests**

```python
def test_area_joins_the_trail_of_the_line_on_its_ground():
    df = pd.DataFrame({"osm_key": ["w1", "w2", "w3", "w4"], "group_id": "g1", "name": ["Apex", None, "Bowl", "Cirque"]})
    trail = cd.trail_ids(df, [("w2", "w1"), ("w2", "w3")])
    assert trail.nunique() == 2 and trail[:3].nunique() == 1 and trail[3] not in set(trail[:3])
    assert cd.trail_ids(df, []).nunique() == 4


@pytest.mark.parametrize(("inside_m", "length_m", "linked"), [(60, 1000, True), (40, 1000, False), (30, 50, True), (20, 50, False)])
def test_what_counts_as_the_same_ground(inside_m, length_m, linked):
    df, geoms = area_and_line(inside_m, length_m)
    assert cd.same_ground(df, geoms) == ([("w2", "w1")] if linked else [])
```

  `area_and_line` is a helper of the test file: a 200 m square `w2` and a straight line `w1` that has `inside_m` of its `length_m` in it. Also test:
  - lines and areas of different groups are never paired, and a dropped line pairs with nothing;
  - `assign_splits` on made-up runs with unnamed areas: no pair is divided between `dev`, `test_in` and `test`; **no line is held back that was not held back without the areas**; a frame without areas gives the same splits as before;
  - two rated runs that are linked only through an unrated one are on the same side;
  - a pair across two groups stops the script;
  - R11 compares lines with lines only: an area on a line is neither dropped nor flagged `overlaps_longer_run`;
  - `closed_loop` and `drawn_uphill` are 0 for areas without a path;
  - R07 drops an area without `path_length_m`, and the review says "no way down";
  - the self-check passes for an area with the flag `path_straight` without `PATH_PREDICTORS`, and fails for a line, or an area with a path, that lacks one of those not in `GAP_PREDICTORS`;
  - the review links an area relation to `/relation/`.

- [ ] **Step 2: Run them.** Expected: failures.
- [ ] **Step 3: Implement.** The review files leave `difficulty_raw` empty for held-back runs until `candidates.json` has a completed opening, and say so. `main` passes the shapes of lines and areas; invalid outlines go through `shapely.make_valid`. Lengths and areas are measured in the group's UTM zone, as in `find_overlaps`. New self-check: "run areas on another side of a split than a line on their ground". The manifest gets `same_ground` (pairs, areas on a line, largest set) and the split sizes by `mapped_as`.
- [ ] **Step 4: Documents.** The pages `cleaning` and `splits` in `process_text.py`, README, `CLAUDE.md`: that areas are cleaned too, what the same ground is, how the areas follow the lines into the splits, and that a trail can hold several names now. The new constants get their `Setting(...)` entries.
- [ ] **Step 5: Run both suites and ruff, then commit** "Clean run areas and keep them with the lines on their ground".

---

### Task 4: Report lines and areas apart

**Files:**
- Modify: `difficulty_model/evaluate_models.py`, `difficulty_model/model_dashboard.py`, the documents
- Test: `test_evaluate_models.py`, `test_model_dashboard.py`, `test_train_models.py`

**Interfaces:**
- Produces: the segment `mapped_as` in `segments.csv` (`line`, `area on a line`, `area without a line`) and the check `lines_only` in `sensitivity.csv`: fitted on development lines, measured on test lines, beside the frozen candidate on the same runs.

- [ ] **Step 1: Write the failing tests**

```python
def test_segments_tell_lines_and_the_two_kinds_of_areas_apart(model_frame):
    runs = model_frame.assign(is_area=[0, 1, 1] + [0] * (len(model_frame) - 3), area_on_line=[0, 1, 0] + [0] * (len(model_frame) - 3))
    kind = ev.run_segments(runs, runs["group_id"].value_counts())["mapped_as"]
    assert kind[:4].tolist() == ["line", "area on a line", "area without a line", "line"]
```

  And: `lines_only` fits and measures on rows with `is_area` 0 only, and its frozen rows have the same `n_test`; `is_area` is left out of that refit as a constant predictor; the dashboard names the segment, its values and the check (`SEGMENT_NAMES`, `CHECKS`), and no longer says that run areas get no prediction; the list of the largest misses has a 3D link for lines only, because the page can't show areas.

- [ ] **Step 2: Run them.** Expected: failures.
- [ ] **Step 3: Implement.** The dashboard's opening section says how many development and test runs are areas, from the files. Its section on segments puts the three kinds first. No result is written into a text.
- [ ] **Step 4: Check the training.** `train_models.py` needs no change of method. Confirm with a test on `model_frame` that every family fits with the gaps of Decision 4 and that `selection_log.csv` says what became of `is_area`.
- [ ] **Step 5: Documents, both suites, ruff, commit** "Report run lines and run areas apart".

---

### Task 5: The 3D page and the process pages

**Files:**
- Modify: `difficulty_model/resort_viewer.py`, `difficulty_model/resort_page.py`, `difficulty_model/resort_shapes.py`, `difficulty_model/process_pages.py`, `difficulty_model/process_text.py`, the documents
- Test: `test_resort_viewer.py`, `test_resort_page.py`, `test_process_pages.py`

- [ ] **Step 1: Write the failing tests**
  - With areas in the dataset, `read_runs` returns lines only, and hides the same ratings as before. In a group whose held-back rows are all areas a dropped line still has `twin`, and in one whose `dev` rows are all areas the page does not say that the model never saw the resort.
  - No data file holds a rating, a prediction or `area_on_line` of an area, before and after the final test.
  - The shares of a resort and of all resorts count lines only, and the self-check compares them with `oof_predictions.csv` and `test_predictions.csv` restricted to lines, not with the `confusion` of `metrics.json`, which also counts areas.
  - No text says that the models only rate lines (today `resort_shapes.py`, `resort_page.py`, and two places in `process_text.py`). In its place: "The models rate this area, but this page shows ratings and predictions of lines only."
  - Where a rank counts the runs around, the page says "runs and run areas".
  - The page says that its shares are about runs mapped as lines and that the dashboard counts areas too.
- [ ] **Step 2: Run them.** Expected: failures.
- [ ] **Step 3: Implement.** `read_runs` works out `kind` (with `test_set_labels`), `twin` and `seen` on the whole table and filters by `is_area` last; `run_facts` and `self_checks` read these columns. `usual_ranges` and `trust_bands` follow from it. `test_predictions.csv` joins the optional files of `input_files`.
- [ ] **Step 4: Process pages.** Read every page listed under "After a change of a script" in `CLAUDE.md` against its script and write the new md5s into `CHECKED`.
- [ ] **Step 5: Both suites, ruff, commit** "Keep the 3D page on run lines".
- [ ] **Step 6: Whole-branch review** (code-reviewer template, Opus at xhigh). Fix what is confirmed, and finish every edit of a hashed module before Task 6.

---

### Task 6: Train on the real data, and test once

Run outside the command sandbox with the conda env activated. `<data>` is the real data directory. `backup_pre_areas/` of the area plan stays until this task is done.

- [ ] **Step 1: Smoke test in a copy.** `cp -cpR` the folder `model/` and links to `out/` and `dem/` into the scratchpad; there run `build_dataset.py`, `clean_dataset.py`, `train_models.py --quick`, `evaluate_models.py --quick`, `resort_viewer.py --quick`, `model_dashboard.py --quick`, `process_pages.py --quick`. Expected: no failed self-check. This finds mistakes before the real files change.
- [ ] **Step 2: Dataset.** First `cd "<data>" && cp -cpR model backup_pre_training`, and note the last commit of the area plan. Then `build_dataset.py`, then `clean_dataset.py`. Compare with the copy: every line has the same values in all columns but block G, `trail_id`, `split` and the folds, and its `split` is the same or went from `test_in` to `dev` (expected: 98 lines). `test` keeps its 5,502 lines and gains about 378 areas. Compare splits by `osm_key` only; print no rating of a held-back run. Expected: 32,862 rows (30,729 lines, 2,133 areas), about 1,900 areas with status `model`, no group over 5% of the runs, and no pair divided between splits.
- [ ] **Step 3: Train.** `candidates.json` has no opening, so `--refreeze` is not needed; stop if it asks for it. `train_models.py --jobs 6`, in the background (24.5 minutes for the first run; more now). Read the summary: self-checks, gates, what became of `is_area`. **If a gate fails, stop and ask the owner before the test.**
- [ ] **Step 4: Final test.** Only after the owner has seen the results of the training and says yes (they did on 2026-12-25). First run `evaluate_models.py` without the flag and read what it says. Then `evaluate_models.py --final-test`, once. Expected: one opening in `candidates.json`, with `completed_at`. After a crash run the same command again: it reuses the opening.
- [ ] **Step 5: Pages.** `resort_viewer.py` (`PROJ_NETWORK=ON`), `model_dashboard.py`, `process_pages.py`, in this order. Open all three in a browser and check them in both themes.
- [ ] **Step 6: Record.** Put times, counts and the status into `CLAUDE.md` and the READMEs, replace "timing: to be measured", and commit. An edit of a document changes no hash; don't touch a script now.
- [ ] **Step 7: Pull request.** Run both suites and ruff, push `claude/run-area-steepness`, and open a pull request into `main`. It holds the difficulty model too, because this branch starts from its branch. The owner merges.

**Going back:** possible until the final test. Move `model/` aside, copy `backup_pre_training` back as `model` with `cp -cpR`, and check out the commit noted in Step 2. The files in `out/` stay: this task changes none. After the final test nothing goes back: the look has been taken.

## Not in this plan

Ratings and predictions of areas on the 3D page, permanent ids for areas, weights that make a run mapped twice count once, and a last training on all runs, test runs included, for use in the app.
