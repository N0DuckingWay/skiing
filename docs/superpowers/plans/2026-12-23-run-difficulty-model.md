# Run Difficulty Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution model:** run this plan on Opus at x-high effort. The plan was reviewed on Opus at x-high effort (five reviewers, each checked by a second reader, then three checkers on the revised plan; every confirmed finding is applied). **Order of work, which is not the order of the text:** Tasks 0-19, then follow-up round L (fixes from reviews; it edits hashed modules), then Tasks 22-32, then the review of the whole branch with its one wave of fixes, then Tasks 20 and 21. Nothing that edits a hashed module (the list "never edit" in Part F) may come after Task 20 Step 0.

**Goal:** Add slope-band shares to every run, build and clean a modeling dataset whose dependent variable is the current OSM difficulty rating, run a full model development and testing process that ends in three candidate models, and present everything in one dashboard.

**Architecture:** Part A extends the existing OSM pipeline (`elevation.py` -> `run_features.py` -> `load_database.py`) with sixteen length-weighted steepness-band columns: eight for the ground's own slope and eight for the slope along the run. Parts B-E add a new top-level package `difficulty_model/` (stage 2 of the roadmap) that reads the pipeline's GeoPackages, writes everything under `<data-dir>/model/`, and is split into dataset build, cleaning, development (variable analysis, tuning, selection), a single locked test evaluation, and a dashboard of three linked pages (results, 3D resorts, how it was made) that only read saved artifacts and the pipeline's data. Part F adds the last two pages.

**Tech Stack:** Python 3.11 (conda env `coding-projects`), numpy, pandas, geopandas/pyogrio/shapely, scipy, scikit-learn 1.9, xgboost 3.4, statsmodels 0.14, plotly 6.9, jinja2, joblib, pytest. No new packages.

**Spec:** the owner's request of 2026-12-23, reproduced under "Spec" below. There is no separate design document; "Design decisions" in this file is the design.

---

## Spec (the request)

In a branch from main:
1. Add data for the % of the run that is over 40 degrees in steepness, % over 30 degrees, and % over 20 degrees. Also add the % of the run between 10-20, 20-30, 30-40, 40-50 and 50-90 degrees.
2. From the data we have, create a full modeling dataset where the dependent variable is the current difficulty rating.
3. Do data cleaning.
4. Run a full model training and selection process: variable selection, variable transformation, normalization (if necessary), model selection, and testing. Follow all normal model training and testing standards and complete all normal training/testing analysis. End with 3 candidate models (any kind of statistical or ML/AI model).
5. Create a dashboard showing all relevant results, including the models selected and all relevant statistics such as accuracy ratio, MSE, RMSE (where relevant).

Owner changes of 2026-12-23, made while reviewing this plan:
- The along-the-run steepness bands must be in the data tables too, not only in the modeling dataset.
- Testing must not be out-of-resort only: runs at resorts the models have seen are tested as well.
- Very short and very flat runs are not removed without a need; they stay in.
- "As part of the dashboard, build a page that uses openstreetmap and elevation data to visualize a resort and all of its runs in 3d, and let me use drop downs to type in and select any resort and any run in that easier. This is to help me evaluate accuracy." (Part F)
- "Additionally, the dashboard should include statistics on what % of runs are given the same rating by each model as their official rating, what % are higher, what % are lower, what % are within 1 rating, what % are within 2 ratings." (Part F)
- "Also include dashboard pages fully documenting each step in the process" (Part F)

## Decisions the owner may want to overrule

These are the choices in this plan that change what the results mean. Each has a default; say so before execution if you want a different one.

1. **Target has 4 ordered classes.** `novice` + `easy` -> 0 easy; `intermediate` -> 1; `advanced` -> 2; `expert` + `extreme` -> 3 expert. `novice` (553 runs) sits inside `easy`'s slope range and `extreme` (181 runs) is too small to test on its own. A 6-level refit is reported as a sensitivity check.
2. **`freeride` (1,674) and unlabelled (1,250) runs are scored but not used for fitting or testing.** Freeride is a terrain type, not a step on the scale: 79% lie outside resort outlines and its steepness falls between advanced and expert.
3. **The data tables get both measures of steepness, eight columns each.** `slope_*` is the ground's own slope angle (`slope_deg`, the steepest direction at each point), the same measure the existing `slope_mean_deg` / `slope_p90_deg` use; a cat track across a 35 degree face counts as 35 degrees. `along_*` is the angle in the direction the run travels (`along_deg`); the same cat track counts as near 0, and stretches that climb count below 10. Along-the-run steepness can never exceed the ground slope at the same point.
4. **Two locked test sets, reported side by side.** Out-of-resort: whole resorts the models never saw (about 20% of runs, about 156 of the 779 groups that hold modelled runs). In-resort: about 15% of the trails at the other resorts, held out trail by trail. Models are chosen on out-of-resort cross-validation, because a model that leans on one resort's habits would not carry a consistent scale across resorts; every headline statistic, interval, confusion matrix, curve, calibration figure, model comparison, segment and sensitivity row is shown for both sets; the secondary analyses (what drives the model, bias by resort, the merged-class check, the effect of the largest group, and the drift of single predictors) use the out-of-resort set only and say so. A quick probe put the two about 1.4 points of accuracy apart (62.4% and 63.8%).
5. **The modeling code reads the GeoPackages, not PostGIS.** No Python database driver is installed and the GeoPackages are the documented hand-off files. `feature_id` is attached through `psql` when the database is reachable.
6. **Run names and geography (lat/lon, country) are never model inputs.** They are reported only as diagnostics of what they would add.
7. **Run areas get no slope bands and are not in the dataset** (2,133, about 1,990 of them labelled; most also have a centre line; 785 have under 50 m of run line inside, see Task 25). Areas have no per-metre slope samples today; slope for areas is on the roadmap.
8. **Very short and very flat runs stay in.** Runs under 50 m long or with under 5 m of vertical (978 labelled runs, 10.1% of easy runs) are flagged `very_short` / `flat`, modelled and scored like any other run. Only runs with fewer than five slope samples are removed (99 labelled runs, nearly all short runs on 30 m data), because their slope figures rest on too few points. A sensitivity row shows the results without the flagged runs. A third of them are rated intermediate or harder, probably short pieces of harder trails, so they will show up as label disagreements.
9. **One of the three candidate slots is reserved for a transparent model** (an ordinal or multinomial logit), so the three are "one explainable benchmark, the best performer, and the best of a third family", not necessarily the three highest scores.
10. **Accuracy ratio, MSE and RMSE are adapted to four ordered classes:** the accuracy ratio is the rank agreement between the model's score and the true class (it equals the usual Gini when there are two classes), and MSE/RMSE are measured on a 0-3 expected-class score, which assumes equal steps between classes.
11. **Part A overwrites the shared pipeline files and reloads the live database from this branch before it is merged** (Task 4). A backup is taken first and you are asked before it starts. Until the branch merges, running `elevation.py` or `run_features.py` from another checkout would rebuild the files without the new columns.
12. **This plan file is committed to the branch** (Task 0), under `docs/superpowers/plans/`.
13. **Part A also changes how the downhill direction is chosen for runs drawn in several pieces** (Task 2). Today one direction is chosen per run from the first piece's start and the last piece's end, which depends on the order of the pieces. For 62 run lines and 10 of the 47 run routes, pieces that are drawn downhill are stored as climbing, so their along-the-run bands would read near 0 (one advanced run: 0% over 20 degrees along the run instead of 55%). The plan takes the direction per piece. This changes the stored `heading_deg`, `along_deg` and `cross_deg` samples of those ways and nothing else. Say so if you would rather leave the samples alone and accept wrong along-the-run figures on those ways.

## Measured facts this plan relies on

Measured 2026-12-23 on the database loaded 2026-12-16 (OSM snapshot 2026-11-08) and on the GeoPackages, partly by the plan's reviewers.

- 30,729 downhill run lines; all have slope samples; 14,201,978 samples, none with a NULL slope. `run_features.gpkg` has 32,909 rows (30,729 run, 2,133 run_area, 47 run_route).
- Label counts: intermediate 9,946; advanced 8,305; easy 5,981; expert 2,829; freeride 1,674; NULL 1,250; novice 553; extreme 181; "Intermediate" 6; "Advanced" 4. So 27,805 labelled, 2,924 score-only.
- Median `slope_p90_deg` by class: novice 10.4, easy 14.4, intermediate 19.9, advanced 26.4, expert 34.2, freeride 32.0, extreme 42.9. Neighbouring classes overlap heavily.
- 551 named resorts hold run lines (median 25 runs, max 625); 5,848 runs have no resort. Linking runs at 2 km, plus same resort name within 25 km, gives 909 groups (779 of them hold at least one modelled run); the largest (Park City, Deer Valley and the Cottonwood canyon resorts in Utah) holds 1,230 runs, 4.0%, so the 5% rebuild rule is a safeguard that does not fire today. At 1 km the largest group is 730 runs.
- About 400 runs were merged from pieces that disagreed on difficulty (hardest kept); about 2,100 runs are merged from several pieces.
- Flags: 4,388 coarse DEM; 702 steep; 334 uphill; 509 mixed sources; 22 mixed datum. 753 runs have `drop_m < 0`; for all but about 41 of them (runs of several parts, where the sign comes from the order of the parts) `ascent_m` and `descent_m` are swapped relative to skiing direction. 897 runs are under 50 m; among labelled runs 633 are under 50 m, 855 have under 5 m of vertical, 978 are one or the other (median `slope_p90_deg` 9.1; 582 easy, 228 intermediate, 56 advanced, 23 expert among the 889 left by the lifecycle, DEM and sample-count rules, before the duplicate rule). 153 runs carry a real lifecycle tag (abandoned, disused) and 19 more carry `piste:abandoned=no`. About 670 have a `highway` tag; no downhill line has an `aerialway` tag. 41 run lines are closed loops.
- `run_features.n_samples` counts that script's own 2 m coverage samples, not slope samples. 31 runs of 50 m or longer have fewer than 5 slope samples.
- `lit` and `oneway` exist only inside `other_tags`; 237 runs have `piste:lit=yes` without `lit`. `vertical_datum` is `CGVD2013` (9,057 runs), `NAVD88` (21,650) or `CGVD2013;NAVD88` (22); 93 runs in British Columbia are on USGS data (`NAVD88`).
- Sample spacing per run: 1 m for 26,506 runs, 30 m for 3,356, others between. Spacing is uneven inside a run (every OSM vertex is kept), so a share of samples is not a share of length; measured gaps reach 4-12 points on coarse runs. Coarse-data runs hold 0.8% of samples but about 14% of run length.
- `along_deg` is never NULL where `slope_deg` is not, and never larger in size. On a sample of 819,000 run samples, 28.6% have a ground slope of 20 degrees or more against 19.9% for along-the-run; 4.1% of samples run uphill (`along_deg < 0`). The stored sign is wrong on some ways of several parts (owner decision 13): 942 runs have more than one part, and 62 of them (and 10 of 47 run routes) have a part stored as climbing by more than 5 m although it is drawn downhill; taking the direction per part moves `along_over_20_pct` by more than 5 points on 20 runs.
- With the label, DEM, lifecycle and sample-count rules applied, about 27,550 runs remain for modeling (6,409 easy, 9,880 intermediate, 8,266 advanced, 3,002 expert before the duplicate rule): on average 18,700 development, 5,550 out-of-resort test and 3,300 in-resort test rows (the out-of-resort set can be 4,400-6,700, depending on which groups are drawn). An earlier count on 26,805 rows found at least 348 rows of the rarest class in every fold of a 5-fold grouped split.
- Quick models on existing columns, grouped folds (reviewers' probes): a one-variable ordinal logit on `slope_p90_deg` gets 59% exact accuracy and accuracy ratio 0.69; XGBoost gets 62.5% and 0.756. A separate XGBoost probe compared the kinds of hold-out on the same rows (runs of 50 m and 5 m of vertical or more; grouped by resort name, each run without a resort as its own group): 62.4% and 0.755 with whole resorts held out, 63.8% and 0.764 with whole trails held out, 63.7% and 0.765 with random runs held out, so in-resort results sit about 1.4 points higher. The plan's own 2 km groups give the same picture (62.7% against 64.1%). Only 2.5% of modelled runs share a trail name with another run of their group, so trail and random hold-outs are nearly the same thing here. The spread of RPS between folds is about 0.0035 for every model, while the paired difference between two models has a standard error of 0.0003-0.0015.
- `StratifiedGroupKFold(shuffle=True)` only shuffles ties: the largest groups land in the same folds for every seed. `GroupKFold(shuffle=True)` draws groups at random.
- Last run times: `elevation.py` 12 min 45 s; `run_features.py` 3 min 41 s; `load_database.py` about 8-9 min. `elevation.py` needs about 4.4 GB of spare disk while it runs. Reading 500,000 sample rows through SQLite takes about 1-2 s; a way's samples are one contiguous `fid` block.
- Libraries checked in the env: `OrderedModel.fit(cov_type="cluster")` works but rejects NaN and any design whose columns add up to a constant; `scipy.stats.somersd(y, s)` equals the pair-weighted mean of pairwise Ginis; `XGBClassifier` accepts `early_stopping_rounds` and `monotone_constraints` in its constructor; `LogisticRegression` takes `C` and `l1_ratio`; `MLPClassifier`'s early stopping splits rows at random; embedded plotly.js is 4.85 MB and itself contains `href="https://..."` strings; SQLite is 3.53 (reads the JSON5 `other_tags`); 12 CPU cores.
- joblib's process backend cannot start inside the command sandbox (`PermissionError` from `os.sysconf`); threads work.

## Global Constraints

- Work in a new branch `claude/run-difficulty-model` created from `origin/main`. Commit after every task. Do not push or open a PR until the owner asks.
- Use only installed packages. Do not hand-write an algorithm a maintained library provides (`np.histogram`, `scipy.stats.somersd`, `sklearn.metrics`, `GroupKFold`, `scipy.sparse.csgraph.connected_components`, ...).
- Every non-trivial function gets a Google-style docstring (`Args:` / `Returns:`), with tuple and dict returns explained. Module constants get a trailing comment saying what they mean.
- Every script follows the repo conventions: `--data-dir`, `--force`, `--report` (prints, writes nothing); a `rules()` dict including the script's md5 and a `rules_hash()`; skip when outputs are newer than inputs and the hash is unchanged; self-checks that return a list of failure messages and stop the script before anything is written; write to `tmp_<name>` then rename with `common.tmp_path` / `common.finish`; manifest written last with `common.write_json` (cast numpy scalars to `int` / `float` first).
- Every script in `difficulty_model/` has `main(argv: list[str] | None = None) -> None`, so tests can call it. Tests pass paths as `str`.
- Pipeline data lives in `/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data`. Always pass `--data-dir` with that path. Any command that writes there or talks to PostgreSQL must run outside the command sandbox; tests run inside it.
- Parallel work uses `joblib.Parallel(n_jobs=jobs, prefer="threads")` with single-threaded estimators inside (`--jobs`, default 10). Never the process backend: it fails in the sandbox.
- Never commit data, model files or dashboards. All modeling outputs go under `<data-dir>/model/`, which `.gitignore` already covers (`osm_data/data/`).
- A cleaning step that drops, repairs or re-routes a run must list it in a review CSV and HTML with openstreetmap.org links and a map link.
- No cleaning rule may use the label together with a feature. Runs whose label disagrees with their terrain are flagged after modeling, never removed.
- Everything fitted to data (clipping, scaling, transforms, selection, tuning, calibration) is fitted on training folds or the development set only, inside scikit-learn `Pipeline`s. The one exception is block G (local context), which `clean_dataset.py` computes per group over all non-dropped runs, held-out ones included: it uses terrain only, never labels, and the terrain of every run at a resort is known when the model is used. `train_models.py` reads only `split == "dev"` rows (and `score_only` rows for the covariate-shift check). Both test sets (`test`, out-of-resort, and `test_in`, in-resort) are scored once, together, after the three candidates are frozen.
- Every split used to choose, tune or early-stop a model (CV folds, inner splits for early stopping) keeps a whole group (resort plus its neighbours) on one side. There are two deliberate exceptions, and both keep whole trails on one side: the in-resort test set, and the in-resort cross-validation of stage 11, which is reported only and never used to choose anything. Early stopping inside the stage 11 folds still holds out whole groups.
- No class weights and no resampling.
- "SE" in every selection rule means the Nadeau-Bengio corrected standard error of the **paired per-fold difference** in RPS between the two models being compared: `sqrt((1/J + n_test/n_train) * var(diff))` over J folds. The spread of one model's RPS between folds is shown for information and never used to choose.
- Seeds: base `SEED = 20261223`. All seeds live in `difficulty_model/model_config.py` and are written to the manifests.
- Lint before each commit: `ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/`. Tests: `python -m pytest osm_data/tests difficulty_model/tests`.
- Scripts in `difficulty_model/` import pipeline helpers by bare name after `sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))`, with `# noqa: E402` on those imports. Module and test basenames must be unique across `osm_data/` and `difficulty_model/`. Shared test fixtures live in `difficulty_model/tests/conftest.py`.
- Commit new files with `git add <dir>`, never `git commit -am` alone.
- Docs: `CLAUDE.md` and the READMEs are updated at the end of each part: Task 4 (Part A), Task 5 (layout, CI, test commands, environment), Task 9 (dataset and cleaning scripts), Task 21 (training, evaluation, the three dashboard pages, status). Commits in between are fine because the branch is one change.
- Before writing any chart code for the dashboard, load the `dataviz` skill.

## Review Focus

Inputs the spec implies but that are easy to miss. Each has a test in the task that owns the code.

1. **A run on coarse data with 3-5 samples, a run shorter than a rolling window, or a run made of several short parts.** Band shares must still be length shares, and window features must return the whole-run value or NaN, not crash (Tasks 1, 6).
2. **A stale upstream file.** `run_features.py` and `load_database.py` run against a `ski_elevation.gpkg` without the new columns must exit with "Run osm_data/elevation.py first"; `build_dataset.py` must refuse inputs whose manifests do not match each other; the test lock must refuse data that changed after the freeze (Tasks 3, 8, 16).
3. **Small or one-class groups.** A group with under 8 runs gets missing context values plus an indicator; a fold or segment missing a class must give NaN for the affected metric, not an exception (Tasks 7, 10).
4. **Odd labels and tags.** `"Intermediate "`, `"easy;intermediate"`, unknown values and `piste:abandoned=no` must be repaired, dropped or ignored correctly and listed in the review file (Tasks 5, 8, 9).
5. **Label leaking into features.** No column derived from a `difficulty`, `colour` or `symbol` tag, from `merge_conflicts`, from names or from other runs' labels may reach a model matrix; a test asserts this against the feature allowlist (Tasks 5, 14).

---

## Design decisions

### Part A: steepness bands

- **Columns** (0-100, share of the run's length with a finite value), sixteen in all. Ground slope, from `slope_deg`: `slope_10_20_pct`, `slope_20_30_pct`, `slope_30_40_pct`, `slope_40_50_pct`, `slope_50_90_pct`, `slope_over_20_pct`, `slope_over_30_pct`, `slope_over_40_pct`. Along the run, from `along_deg` (the ground angle in the run's downhill direction, positive when dropping): `along_10_20_pct`, `along_20_30_pct`, `along_30_40_pct`, `along_40_50_pct`, `along_50_90_pct`, `along_over_20_pct`, `along_over_30_pct`, `along_over_40_pct`.
- **Along-the-run sign:** `along_deg` is used as stored, signed. A stretch that climbs, or drops at under 10 degrees, is in no `along_*` band but still counts in the length they are shares of. Each `along_over_X_pct` is at most the matching `slope_over_X_pct`. The downhill direction is taken per part (Task 2), so a part of a merged run or route is not counted as climbing because of the order of its parts.
- **Edges:** bands are `[lo, hi)`; the last band includes 90. "Over X" means `>= X`, so `slope_over_20_pct` equals the sum of the four bands from 20 up, exactly, and likewise for `along_*`. There is no 0-10 column in the pipeline (not requested); each set of five bands sums to at most 100.
- **Weighting:** each sample is weighted by half the distance to each neighbour within its part, scaled to geodesic length. Existing `slope_mean_deg` / `slope_p90_deg` stay unweighted, so published values do not change; the docs state the difference.
- **Empty case:** a way with no finite slope gets NULL in all sixteen columns, not 0.
- **Who gets them:** runs, run routes and lifts (the kinds with samples). Run areas stay NULL.
- **Where they appear:** `way_elevation`, `run_features`, `terrain.*`, and the `ski.runs`, `ski.run_routes`, `ski.lifts` and `ski.run_features` views.
- The per-sample weight is not written to `way_samples`.

### Parts B-E: modeling

**Unit:** one downhill run line (`run_features` rows with `layer = 'lines'` and `kind = 'run'`, 30,729).

**Row status:** every run ends as `model` (labelled, passes cleaning), `score_only` (freeride or unlabelled), or `dropped` (with the rule id). All rows stay in the dataset file. Dropped runs get no prediction.

**Predictor blocks** (the allowlist; nothing else may enter a model):

| Block | Predictors |
|---|---|
| A. Slope summary | `slope_mean_deg`, `slope_p90_deg`, `slope_max_deg`, `cross_p90_deg`, `max_grade_pct`, `p90_grade_pct`, `avg_grade_pct` |
| B. Steepness bands (Part A) | the sixteen columns, plus derived `slope_0_10_pct`, `slope_over_10_pct`, `along_under_10_pct` (100 minus the five `along_*` bands, so it includes uphill stretches) and `along_over_10_pct`. Linear models use only the cumulative sets (`slope_over_10/20/30/40`, `along_over_10/20/30/40`); tree models may use all |
| C. From the per-metre samples (new, length-weighted) | `slope_p50_deg`, `slope_p75_deg`, `slope_p95_deg`, `slope_p99_deg`, `slope_sd_deg`; along the run: `along_p50_deg`, `along_p90_deg`, `fall_line_ratio`, `traverse_pct`, `flat_pct`, `uphill_pct`; sustained pitch: `steepest_50m_deg`, `steepest_100m_deg`, `steepest_200m_deg`, `steepest_100m_along_deg`, `longest_over_25_m`, `longest_over_30_m`, `len_over_30_m`; `cross_mean_abs_deg` |
| D. Size and shape | `length_m` (the `run_features` column), `vertical_m` = `ele_max - ele_min`, `descent_m` and `ascent_share` taken in skiing direction (see below), `sinuosity`, `n_parts` |
| E. Surroundings | every `<type>_inside_pct` and `<type>_near_pct` of `run_features` except `ski_area_*`, plus `lift_near_pct`, `other_run_near_pct`, `road_path_near_pct`, `unmapped_pct`, `forest_total_pct` = `forest_inside_pct + forest_near_pct` |
| F. OSM tags (enters only by ablation) | `gladed`, `grooming_cat` (classic / mogul / backcountry / other / untagged), `lit`, `oneway`, `is_road` |
| G. Local context: the run within its group, meaning its resort and neighbours within 2 km (features only, never labels; enters only by ablation) | group level: `grp_n_runs`, `grp_vertical_m`, `grp_slope_p90_median`, `grp_slope_p90_iqr`; run within its group: `slope_p90_grp_rank`, `slope_p90_grp_z`, `steepest_100m_grp_rank`, `length_grp_rank`, `vertical_grp_rank`, `ele_top_rel`; `ctx_missing` |
| H. Measurement | `dem_coarse` (the `coarse` flag) |
| I. Aspect | `northness` = cos(`aspect_main_deg`), `eastness` = sin(`aspect_main_deg`), `aspect_spread` |
| Diagnostics only | X1 geography: `lat`, `lon`, `country`; X2 name keywords: `name_glade`, `name_chute`, `name_easy`, `name_way`, `name_park` |

**Skiing direction:** `way_elevation` sums ascent and descent in the drawn direction. For a run drawn uphill the two are swapped, so: `descent_m` = the larger of the stored `ascent_m` and `descent_m`, ascent = the smaller, `ascent_share = ascent / (ascent + descent)`, 0 when both are 0. (Do not use the sign of `drop_m`: for a run of several parts it depends on the order of the parts.)

**Never predictors:** the label and any tag whose key contains `difficulty`, `colour`, `color` or `symbol`; `merge_conflicts` (only a `label_conflict` flag is derived); raw names; resort name; identifiers; absolute elevations; `drop_m`, `ele_start`, `ele_end`, `heading_reversed`, raw `ascent_m` (they depend on drawing direction); `dem_source`, `vertical_datum`, `share_1m`; any statistic of other runs' labels.

**Groups:** connected components of a graph linking two runs when any of their start, middle or end points are within 2 km, or when they share a resort name and lie within 25 km. A component holding more than 5% of runs is rebuilt once from 1 km point links only, without name links; if that divides runs of one resort name that lie within 25 km of each other, those parts are joined again; the largest group's share is recorded in the manifest. This gives the 5,848 runs without a resort a group and does not depend on resort names being unique. A group is a leakage barrier and can hold several resorts; tables "by resort" use the `resort` name where one exists and the group otherwise.

**Splits:** `GroupKFold(n_splits=5, shuffle=True, random_state=s)`. Starting at `s = SEED`, take the first `s` (at most 50 tries, then stop with an error) for which every fold holds 15-25% of rows and every class share is within 5 points of the overall share; the out-of-resort test set is fold 0 of that split (about 20% of rows, `split = "test"`). Inside the remaining groups, the in-resort test set is 15% of the trails, drawn at random with seed `SEED` (`split = "test_in"`, about 12% of rows); if the draw takes every trail of a group, the group's last drawn trail goes back to `dev`, so every in-resort test run has at least one development run in its group: a trail is all runs of one group that share a name (lower case, trimmed), and an unnamed run is its own trail, so pieces of one named trail are never on both sides. All other model rows are `split = "dev"`. Development rows get three repeats of the same rule starting at seeds 101, 202, 303, also requiring at least 50 rows of every class per fold. The seeds used are logged. Early stopping uses an inner `GroupShuffleSplit(test_size=0.15)` of the training fold.

**How the repeats are used:** repeat 1 is for everything decided before the leaderboard: block ablation, tree-list pruning, linear refinement, stability and tuning; their SEs use its five folds. Repeats 2 and 3 (10 folds) are first used in stage 7: the leaderboard, the choice among each family's top settings, and every SE from there on. "Out-of-fold predictions" always means repeat 2, and learning curves are scored on repeat 2. In quick mode, folds 1-4 of repeat 1 serve all of these.

**Model outputs:** every model returns class probabilities `p_ik` for k = 0..3. From them: hard class `argmax_k p_ik`; expected score `s_i = sum_k k * p_ik` in [0, 3].

**Model families and the predictor list each uses:**

| Id | Family | Order handling | Predictors |
|---|---|---|---|
| B0 | Class priors (baseline) | - | none |
| B1 | Slope rule: one-variable ordinal logit (baseline) | ordinal | `slope_p90_deg` only |
| B2 | Relative rule: one-variable ordinal logit (baseline) | ordinal | `slope_p90_grp_rank` only, median-imputed |
| F1 | Proportional-odds logit (`statsmodels` `OrderedModel`) | ordinal by construction | `linear` list (at most 15) |
| F2 | Elastic-net multinomial logistic regression | nominal | `linear_full` list |
| F3 | Random forest | nominal | `tree` list |
| F4 | XGBoost `multi:softprob` | nominal | `tree` list |
| F5 | Cumulative XGBoost: three binary models for `P(y > k)` with monotone-increasing constraints on steepness predictors | ordinal | `tree` list |
| F6 | Neural network (`MLPClassifier`) | nominal | `tree` list through the linear preprocessor |

**Selection metric:** mean ranked probability score (RPS) over the grouped folds; log loss is recorded beside it.

**Simplicity order** (used wherever a rule says "simpler"): F1 < F2 < F3 < F5 < F4 < F6. Within a family, settings are compared parameter by parameter in the order and direction listed in `model_config.COMPLEXITY`; the first difference decides. Values that are not numbers are compared as: `max_depth=None` is unlimited (the largest); `max_features="sqrt"` is smaller than any fraction; hidden layers compare by total units.

**Rule for the three candidates** (written to `candidates.json` before the test set is opened). A family whose fit fails or whose RPS is NaN in any fold is excluded and logged; F1 counts as failed when `mle_retvals["converged"]` is false or any standard error is NaN. If fewer than three families have a valid score, stop.
1. **Transparent benchmark:** F1, unless F1 is excluded, or any F1 predictor fails the proportional-odds check and F2 beats F1 by more than one SE; then F2.
2. **Best performer:** lowest RPS among F3-F6.
3. **Challenger:** lowest RPS among the families not already chosen; among those within one SE of that lowest, prefer F5, then the simplicity order.

Within a family the simplest setting within one SE of the family's best is used. The recommended model is the candidate with the lowest RPS, moving to a simpler candidate when it is within one SE. Neither test set re-ranks.

**Metric definitions:**

- **Accuracy ratio (AR), headline:** Somers' D of the expected score given the true class, `AR = (concordant - discordant) / (pairs with different true class)`. Computed as the pair-count-weighted mean of the six class-pair Ginis `2 * AUC_ab - 1`. With two classes it is exactly the credit-risk Gini.
- **Threshold AR:** `AR_k = 2 * AUC(P(y > k), 1[y > k]) - 1` for k = 0, 1, 2, each with a CAP curve, ROC curve and KS statistic.
- **MSE / RMSE, headline:** `MSE = mean((y_i - s_i)^2)`, `RMSE = sqrt(MSE)`, in units of difficulty classes (equal spacing between classes is assumed and stated). Also on the hard class, plus MAE and `R^2 = 1 - MSE / Var(y)`.
- **RPS:** `mean_i (1 / 3) * sum_{k=0}^{2} (P_i(y <= k) - 1[y_i <= k])^2`.
- **PSI:** `sum_b (a_b - e_b) * ln(a_b / e_b)` on deciles of the reference scores, shares floored at 1e-4; below 0.10 stable, above 0.25 shifted. For model scores the reference is the candidate's out-of-fold development scores, never in-sample scores.
- **Calibration error (ECE):** per threshold, 10 quantile bins, `sum_b (n_b / N) * |mean p_b - observed rate_b|`.
- **Intervals:** 95% percentile intervals from a bootstrap that resamples whole groups (1,000 draws).

**Expected results (estimates from quick probes, not promises):** class priors 36% exact accuracy; slope rule about 59%, AR about 0.70; best model roughly 62-66% exact, 95% or more within one class, AR about 0.75-0.80. In-resort accuracy is expected about 0.5-1.5 points above out-of-resort on average, but one pair of test sets can differ by about 3 points either way by chance, so read the interval, not the gap alone; keeping the very short and flat runs (mostly easy and gentle) should lift both a little. Out-of-resort exact accuracy above 75% is treated as a leakage alarm.

### Artifact schemas

Tasks 13-19 are built separately; these names are the contract between them.

**`feature_spec.json`:** `{"linear": L, "linear_full": L, "tree": L}` where `L = {"columns": [...], "log": [...], "share": [...], "indicator": [...], "spline": [...], "categorical": [...], "monotone": [...]}`. `log`, `share`, `indicator`, `spline`, `categorical` and `monotone` are subsets of `columns`: `log` gets `log1p`; `share` is divided by 100; `indicator` is replaced by `x > 0`; `spline` gets a spline basis; `monotone` gets a monotone-increasing constraint in F5.

**`candidates.json`:** `{"candidates": [{"slot", "family", "params", "n_trees", "temperature", "reason"}], "recommended": slot, "config_hash", "data_signature", "candidates_md5", "git_commit", "frozen_at", "refreezes": [...], "openings": [{"candidates_md5", "opened_at", "completed_at"}]}`. `test_evaluations` means `len(openings)`. `candidates_md5` covers the candidates, the spec, `config_hash` and `data_signature`, so a refreeze on changed data never looks like an evaluation already done.

**`models/candidate_{1,2,3}.joblib`, `models/baseline_{B0,B1,B2}.joblib`:** each a dict `{"model", "temperature" (float or None), "family", "columns"}`.

**`cv_results.csv`:** one row per `family`, `setting_id`, `repeat`, `fold`: `params` (JSON), `stage` (`tune` / `final`), `rps`, `log_loss`, `ar`, `accuracy`, `rmse_score`, `fit_seconds`, `best_iteration`, `train_ar`, `n_train`, `n_test`.

**`oof_predictions.csv`, `test_predictions.csv`:** one row per run and `model` (`candidate_1..3`, `B0..B2`): `osm_key`, `group_id`, `y`, `model`, `test_set` (`out` or `in`; test file only), `p0..p3` (as scored, after temperature), `raw_p0..raw_p3` (before temperature).

**`predictions_all_runs.csv`:** every non-dropped run: `osm_key`, `feature_id`, `status`, `split`, `prediction_type` (`oof` for development rows, `final` for rows of both test sets and score-only rows), and per candidate `p0..p3`, hard class, expected score.

**Dataset files:** `difficulty_model_data.csv`, `difficulty_cleaning.json` and `difficulty_dataset.json` always live in `<data-dir>/model/` (the build and clean scripts have no quick mode). Quick runs of all later scripts read them from there; `load_artifacts` looks in `model_dir` and then in its parent when `model_dir.name == "quick"`. `difficulty_dataset.json` keys: `input_snapshot`, `inputs`, `rules_hash`, `rows_by_raw_label`, `groups` (`n_groups`, `largest_share`, `rebuilt`), `untagged_counts`, `feature_ids_attached`. `difficulty_cleaning.json` keys: `inputs`, `rules_hash`, `funnel` (per rule: `rule`, `action`, `what`, `n`, `n_by_class`, `n_left`), `status_counts`, `dropped_share_by_class`, `flag_counts`, `splits` (`seeds`, `fold_sizes`, `class_shares`, `largest_groups`, `rows_by_split`).

**Variable-analysis files:** `variable_analysis.csv`: one row per allowlisted variable with `block`, the `univariate_table` and `bivariate_table` columns, `expected_sign`, `cluster_tree`, `cluster_linear`, `vif`, and the final decision and reason per list. `binning.json`: per variable, the `monotone_bins` rows. `correlation.csv`: the Spearman matrix of the numeric allowlist. `selection_log.csv`: `list` (`both`, `tree` or `linear`), `variable`, `stage`, `decision`, `reason`, `cluster`, `vif`, covering the funnel and the later block joins, tree pruning, backward elimination and spline steps.

**`development.json` keys:** `leaderboard`, `pair_diff` (family x family RPS difference and SE), `gates`, `block_ablation`, `permutation_importance`, `transforms` (per predictor: lower cap, upper cap, steps), `proportional_odds`, `coefficient_stability`, `selection_stability`, `learning_curves`, `calibration` (per candidate, before and after temperature), `in_resort_cv` (per model, for `accuracy`, `ar`, `rps`, `rmse_score`: `grouped` = repeat-2 out-of-fold value, `in_resort` = value with whole trails held out, both over the pooled held-out rows, `gap` = in_resort - grouped), `covariate_shift_auc`, `train_metrics`, `converged`, `recommended`, `splits` (copied from `difficulty_cleaning.json`), `versions`, `candidates_md5`, `model_md5`, `rules`, `rules_hash`, `script_md5`, `inputs`, `quick`, `started`, `finished`.

**`metrics.json` keys:** `overall`, `intervals`, `per_class`, `confusion`, `deciles`, `curves` (ROC and CAP points per threshold, at most 500 each), `paired`, `mcnemar`, `agreement`, `calibration` (each of these ten is `{"out": ..., "in": ...}`, one entry per test set), `in_vs_out` (per model and headline metric: both values, the difference and its 95% interval), `stability`, `psi`, `interpretation`, `group_bias`, `merge_check`, `score_only`, `largest_group_effect`, `notes`, `bootstrap` (draws and seeds), `inputs`, `config_hash`, `rules_hash`, `candidates_md5`, `quick`, `finished`. Unless a key says otherwise, the Task 17 analyses use the out-of-resort test set. `bootstrap.csv`, `segments.csv` and `sensitivity.csv` carry a `test_set` column (`out` or `in`; `pooled` for `leave_band_out`) and cover both.

**`all_metrics` keys:** `n`, `accuracy`, `balanced_accuracy`, `f1_macro`, `f1_weighted`, `within_one`, `within_two`, `gross_error`, `under_rate`, `over_rate`, `qwk`, `lwk`, `mcc`, `kendall_tau`, `ar`, `ar_threshold_0`, `ar_threshold_1`, `ar_threshold_2`, `ks_0`, `ks_1`, `ks_2`, `mse_score`, `rmse_score`, `mae_score`, `r2_score`, `mse_class`, `rmse_class`, `mae_class`, `rps`, `rps_skill`, `log_loss`, `brier`, `auc_ovr_macro`, `ece_0`, `ece_1`, `ece_2`.

## File structure

```
osm_data/elevation.py            modify: band maths, registration, self-check
osm_data/run_features.py         modify: copy the band columns, missing-column guard
osm_data/load_database.py        modify: band columns in the line views, missing-column guard
osm_data/tests/test_elevation.py, test_run_features.py   modify
osm_data/tests/test_load_database.py                      create
difficulty_model/
  README.md               user docs: what each script does, outputs, how to read the dashboard
  model_config.py         every constant of the dataset, the cleaning and the models: seeds, target map, blocks,
                          thresholds, search spaces; the settings of the pages live in their own modules (Part F)
  sample_features.py      pure functions: per-run features from its samples
  run_groups.py           pure functions: spatial groups, local-context features
  build_dataset.py        Part B script: joins GeoPackages -> difficulty_dataset.csv
  clean_dataset.py        Part C script: rules, review files, splits -> difficulty_model_data.csv
  model_metrics.py        pure functions: every metric and the group bootstrap
  ordinal_models.py       scikit-learn estimators and pipelines for B0-B2, F1-F6
  variable_analysis.py    univariate/bivariate analysis, clusters, VIF, selection funnel
  train_models.py         Part D script: development only; freezes three candidates
  evaluate_models.py      Part D script: opens the test set once; all test analyses
  model_dashboard.py      Part E script: artifacts -> one HTML file; the look all pages share
  resort_shapes.py        pure functions: resorts, names, kinds of run, simplified lines, terrain grid (Part F)
  resort_viewer.py        Part F script: data files of the 3D page, and the page
  resort_page.py          text of the 3D page: its scripts and HTML (Part F)
  process_text.py         every word of the process pages (Part F)
  process_pages.py        Part F script: code and manifests + the words -> one HTML file
  tests/conftest.py       shared fixtures: make_model_frame, quick_model_dir
  tests/test_model_config.py, test_sample_features.py, test_run_groups.py, test_build_dataset.py,
        test_clean_dataset.py, test_model_metrics.py, test_ordinal_models.py,
        test_variable_analysis.py, test_train_models.py, test_evaluate_models.py, test_model_dashboard.py,
        test_resort_shapes.py, test_resort_viewer.py, test_resort_page.py, test_process_pages.py
.github/workflows/ci.yml  modify: lint and compile the new directory
CLAUDE.md, osm_data/README.md   modify
```

Outputs under `<data-dir>/model/` (a `--quick` run writes the same names under `<data-dir>/model/quick/`):

| File | Written by | Holds |
|---|---|---|
| `run_sample_features.csv`, `.json` | `build_dataset.py` | cache of everything `run_sample_features` returns per run (block C, the derived block B columns, the `chk_` bands), keyed to `ski_elevation.gpkg` |
| `difficulty_dataset.csv`, `.json` | `build_dataset.py` | all 30,729 runs, raw label, every candidate column, `group_id`, `map_link` |
| `difficulty_model_data.csv`, `difficulty_cleaning.json` | `clean_dataset.py` | same rows with `status`, `drop_rule`, flags, `y`, `y6`, block G, `trail_id`, `split`, `cv_fold_r1..r3` |
| `difficulty_cleaning_review.csv`, `.html` | `clean_dataset.py` | one row per dropped, repaired or re-routed run, with OSM links |
| `variable_analysis.csv`, `binning.json`, `correlation.csv`, `selection_log.csv`, `feature_spec.json` | `train_models.py` | variable analysis and the frozen predictor lists |
| `cv_results.csv`, `oof_predictions.csv`, `candidates.json`, `models/*.joblib`, `development.json` | `train_models.py` | tuning results, out-of-fold predictions, the frozen candidates and baselines |
| `test_predictions.csv`, `predictions_all_runs.csv`, `metrics.json`, `bootstrap.csv`, `segments.csv`, `sensitivity.csv`, `difficulty_model_errors.csv`, `.html` | `evaluate_models.py` | test results and analyses |
| `difficulty_model_dashboard.html` | `model_dashboard.py` | the dashboard |
| `difficulty_model_resorts.html`, `resorts/index.js`, `resorts/<key>.js`, `resorts/manifest.json` | `resort_viewer.py` | the 3D page and its data; the page needs the folder beside it |
| `difficulty_model_resorts_part.html`, `resorts_part/` | `resort_viewer.py --resorts ...` | the same for a few named resorts |
| `difficulty_model_process.html` | `process_pages.py` | the process pages |

---

## Part A: slope-band columns

### Task 0: Branch

- [ ] **Step 1:** `git fetch origin main && git switch -c claude/run-difficulty-model origin/main`
- [ ] **Step 2:** `git add docs/superpowers/plans && git commit -m "Add the run difficulty model plan"`
- [ ] **Step 3:** Run `python -m pytest osm_data/tests -q`. Expected: 187 passed, before any change.

### Task 1: Band maths as pure functions

**Files:**
- Modify: `osm_data/elevation.py` (constants beside `SAMPLE_KINDS`; functions beside `terrain_summary`)
- Test: `osm_data/tests/test_elevation.py` (section "terrain slope and aspect")

**Interfaces:**
- Produces:
  - `SLOPE_BAND_EDGES = (10.0, 20.0, 30.0, 40.0, 50.0, 90.0)`
  - `SLOPE_OVER_DEG = (20.0, 30.0, 40.0)`
  - `SLOPE_BAND_COLUMNS: list[str]` = the eight `slope_*` names, bands first then the three "over" columns; `ALONG_BAND_COLUMNS` = the same eight with the prefix `along`; `BAND_COLUMNS = SLOPE_BAND_COLUMNS + ALONG_BAND_COLUMNS`
  - `sample_weights(d: np.ndarray) -> np.ndarray`: for one part's along-line distances, half the step to each neighbour; same length as `d`; sums to `d[-1] - d[0]`; one sample gives `[0.0]`
  - `slope_bands(values: np.ndarray, weight: np.ndarray, prefix: str = "slope") -> dict[str, float]`: the eight shares in percent, named `<prefix>_..._pct`. The denominator is the weight of every finite value, including values under 10 and (for `along`) under 0, which fall in no band; `{}` when no value is finite or the finite weights sum to 0

- [ ] **Step 1: Write the failing tests**

```python
def test_sample_weights_are_half_steps():
    assert el.sample_weights(np.array([0.0, 1.0, 2.0, 4.0])).tolist() == [0.5, 1.0, 1.5, 1.0]
    assert el.sample_weights(np.array([0.0])).tolist() == [0.0]


def test_slope_bands_edges_and_weights():
    slope = np.array([5, 10, 19.99, 20, 29.99, 30, 40, 50, 89, np.nan])   # 9 finite; 6 are >= 20
    b = el.slope_bands(slope, np.ones(10))
    assert b["slope_10_20_pct"] == pytest.approx(200 / 9)
    assert b["slope_20_30_pct"] == pytest.approx(200 / 9)
    assert b["slope_30_40_pct"] == pytest.approx(100 / 9)
    assert b["slope_40_50_pct"] == pytest.approx(100 / 9)
    assert b["slope_50_90_pct"] == pytest.approx(200 / 9)
    assert b["slope_over_20_pct"] == pytest.approx(600 / 9)
    assert b["slope_over_30_pct"] == pytest.approx(400 / 9)
    assert b["slope_over_40_pct"] == pytest.approx(300 / 9)
    w = el.slope_bands(np.array([15.0, 35.0]), np.array([3.0, 1.0]))
    assert (w["slope_10_20_pct"], w["slope_30_40_pct"], w["slope_over_20_pct"], w["slope_over_40_pct"]) == (75, 25, 25, 0)
    assert list(b) == el.SLOPE_BAND_COLUMNS


def test_slope_bands_empty_cases():
    assert el.slope_bands(np.array([np.nan, np.nan]), np.ones(2)) == {}
    assert el.slope_bands(np.array([25.0]), np.array([0.0])) == {}


def test_along_bands_count_uphill_and_gentle_stretches_in_no_band():
    a = el.slope_bands(np.array([-5.0, 15.0, 35.0, 25.0]), np.ones(4), prefix="along")
    assert list(a) == el.ALONG_BAND_COLUMNS
    assert (a["along_10_20_pct"], a["along_20_30_pct"], a["along_30_40_pct"], a["along_40_50_pct"]) == (25, 25, 25, 0)
    assert (a["along_over_20_pct"], a["along_over_30_pct"], a["along_over_40_pct"]) == (50, 25, 0)
    assert el.slope_bands(np.array([-30.0, -12.0]), np.ones(2), prefix="along")["along_over_20_pct"] == 0
```

- [ ] **Step 2:** Run `python -m pytest osm_data/tests/test_elevation.py -k "sample_weights or slope_bands or along_bands" -q`. Expected: FAIL, functions not defined.
- [ ] **Step 3: Implement** the constants and two functions. Use `np.histogram(values, bins=[0, *SLOPE_BAND_EDGES], weights=weight)` for the bands (its bins are half-open, the last is closed, and values under 0 fall outside it), divide by the total finite weight, not by the histogram's own sum, and derive each "over" value as the sum of the bands from that edge up, so the identity is exact.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git add osm_data && git commit -m "Add length-weighted steepness band maths"`

### Task 2: Wire the bands into `elevation.py`

**Files:**
- Modify: `osm_data/elevation.py` (`terrain_summary`, `measure_lines`, `rules`, `self_checks`, the `columns` list in `main`, module docstring)
- Test: `osm_data/tests/test_elevation.py`

**Interfaces:**
- Consumes: Task 1's functions and constants.
- Produces: `terrain_summary(slope, aspect, cross, reversed_, weight=None, along=None) -> dict` now also returns `slope_bands(slope, weight)` and `slope_bands(along, weight, prefix="along")` when `weight` and `along` are given; module constant `ELEVATION_TABLE_COLUMNS` (the `way_elevation` columns after the id columns); `way_elevation` gains the sixteen columns, after `heading_reversed`, in `BAND_COLUMNS` order.

- [ ] **Step 1: Write the failing tests.** The existing helper `collect(ways, dem)` returns three values `(rows, samples, check)`; reuse it with `line`, `make_dem` and `write_plane`.

```python
def test_bands_on_planes(tmp_path):
    # Default plane: 19.83 degrees everywhere, so the whole run is in the 10-20 band.
    rows, _, _ = collect(<the run of test_samples_on_the_plane>, <its dem>)
    assert rows[0]["slope_10_20_pct"] == pytest.approx(100) and rows[0]["slope_over_20_pct"] == 0
    # A 35 degree plane: all in 30-40.
    <write_plane(tmp_path / "s.tif", a=np.tan(np.radians(35)), b=0.0); one run on it>
    assert (r["slope_30_40_pct"], r["slope_over_20_pct"], r["slope_over_30_pct"], r["slope_over_40_pct"]) == (approx(100), approx(100), approx(100), 0)


def test_along_bands_follow_the_run_not_the_face(tmp_path):
    # One 35 degree plane (a = tan 35, b = 0). Three runs on it: straight down the fall line,
    # at 45 degrees to the fall line, and straight across it.
    <write_plane(tmp_path / "s.tif", a=np.tan(np.radians(35)), b=0.0); three kind="run" lines, 200 m each>
    assert down["along_30_40_pct"] == pytest.approx(100) and down["slope_30_40_pct"] == pytest.approx(100)
    assert diag["along_20_30_pct"] == pytest.approx(100) and diag["along_over_30_pct"] == 0   # atan(tan 35 * cos 45) = 26.3 degrees
    assert diag["slope_30_40_pct"] == pytest.approx(100)
    assert across["slope_30_40_pct"] == pytest.approx(100) and all(across[c] == 0 for c in el.ALONG_BAND_COLUMNS)


def test_along_bands_do_not_depend_on_part_order(tmp_path):
    # The same 35 degree plane. One kind="run" MultiLineString of two parts at Y0+300, both drawn downhill,
    # the lower part listed first: [X0+200 -> X0+100], then [X0+500 -> X0+300]. The way as a whole "ends higher
    # than it starts", so the way-level flag would turn both parts round.
    assert r["along_over_30_pct"] == pytest.approx(100) and r["slope_30_40_pct"] == pytest.approx(100)   # 0 with the way-level flag
    assert r["heading_reversed"] == 1                                                                     # the way-level flag is unchanged


def test_bands_are_shares_of_length_across_parts(tmp_path):
    # Raster A: 15 degrees. Raster B, 2 km east: 35 degrees. One run with a 100 m part on A and a 300 m part on B.
    <one kind="run" MultiLineString>
    assert r["slope_10_20_pct"] == pytest.approx(25.0, abs=0.02)   # unweighted would give 25.12
    assert r["slope_30_40_pct"] == pytest.approx(75.0, abs=0.02)


def test_ways_without_slope_have_no_bands(tmp_path):
    <the nan_box case of test_missing_neighbour_heights_leave_slope_empty>
    assert all(rows[0].get(c) is None for c in el.BAND_COLUMNS)


def test_band_columns_are_registered():
    assert set(el.BAND_COLUMNS) <= set(el.ELEVATION_TABLE_COLUMNS) and len(el.BAND_COLUMNS) == 16
    assert el.rules()["slope_band_edges"] == list(el.SLOPE_BAND_EDGES)


def test_band_self_check():
    <a table whose slope_over_20_pct is not the sum of its four bands>
    assert any("slope_over_20_pct" in f for f in el.self_checks(table, 1))
    <a consistent table whose along_over_30_pct is 40 while slope_over_30_pct is 25>
    assert any("along_over_30_pct" in f for f in el.self_checks(table, 1))
```

The existing `test_self_checks` (minimal frame, exactly 4 failures) must still pass unchanged.

- [ ] **Step 2:** Run `python -m pytest osm_data/tests/test_elevation.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
  - In `measure_lines`, compute `sample_weights(d) * scale` per part from the full `d` before the `keep` filter, keep `weight[keep]` in a list beside `way_cols` (not inside the dict, or `SampleWriter` would write it to `way_samples`), and pass the concatenated weights and `cols["along_deg"]` to `terrain_summary`.
  - In `measure_lines`, for a way of more than one part, take the downhill direction per part: turn a part's heading round when that part's last finite height is above its first, instead of using the way-level `reversed_` (which compares the first part's start with the last part's end and so depends on part order). Use the same per-part flag for `drawn_along` in the along-slope self-check. Single-part ways are unchanged, and `heading_reversed` stays the way-level flag. This changes `heading_deg`, `along_deg` and `cross_deg` in `way_samples` for some multi-part ways; slope, aspect and `cross_p90_deg` do not change (owner decision 13).
  - Move the `columns` list in `main` to the module constant `ELEVATION_TABLE_COLUMNS` and append `BAND_COLUMNS`.
  - Add `"slope_band_edges"` and `"slope_over_deg"` to `rules()`.
  - `self_checks`: only when the band columns are present, fail if any share is outside 0..100, if an "over" column differs from the sum of its bands by more than 0.01, if bands are NULL where `slope_max_deg` is not (or the reverse), or if an `along_over_X_pct` exceeds the matching `slope_over_X_pct` by more than 0.01.
  - Add the per-band mean over runs to the manifest `summary` as `slope_band_mean_pct_runs` and `along_band_mean_pct_runs`.
- [ ] **Step 4:** Run `python -m pytest osm_data/tests/test_elevation.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `git add osm_data && git commit -m "Write slope and along-run band shares to way_elevation"`

### Task 3: Carry the bands to `run_features` and the database views

**Files:**
- Modify: `osm_data/run_features.py` (`ELEVATION_COLUMNS`, `read_runs`), `osm_data/load_database.py` (`LINE_ELEVATION`, `terrain_inputs`)
- Test: `osm_data/tests/test_run_features.py`; create `osm_data/tests/test_load_database.py`

**Interfaces:**
- Consumes: `elevation.BAND_COLUMNS`.
- Produces: `run_features` and `ski.run_features` gain the sixteen columns before `elevation_flags`; `ski.runs`, `ski.run_routes`, `ski.lifts` gain them as `float8`; `run_features.check_elevation_columns(elevation: pd.DataFrame) -> None` and `load_database.check_elevation_columns(gpkg: Path) -> None`, both exiting with `"<file> has no <columns>. Run osm_data/elevation.py first."`.

- [ ] **Step 1: Write the failing tests**

```python
# test_run_features.py
def test_band_columns_are_copied():
    assert set(el.BAND_COLUMNS) <= set(rf.ELEVATION_COLUMNS)
    assert rf.ELEVATION_COLUMNS[-1] == "flags"
    <extend test_build_table_shares_and_checks: slope_over_30_pct=[12.5] and along_over_30_pct=[7.5] in run_rows appear as 12.5 and 7.5 in table>


def test_old_elevation_file_gets_a_clear_message():
    old = pd.DataFrame({"layer": ["lines"], "osm_key": ["w1"]})
    with pytest.raises(SystemExit, match="Run osm_data/elevation.py first"):
        rf.check_elevation_columns(old)


# test_load_database.py (new; module docstring ends with the run command)
def test_line_views_carry_the_slope_bands():
    with_terrain, without = ld.views(True), ld.views(False)
    for name in ("runs", "run_routes", "lifts"):
        for col in ("slope_over_30_pct", "along_over_30_pct", "along_10_20_pct"):
            assert f"e.{col}" in with_terrain[name] and f"NULL::float8 AS {col}" in without[name]
    for name in ("run_areas", "resorts"):
        assert "slope_over_30_pct" not in with_terrain[name] and "along_over_30_pct" not in with_terrain[name]


def test_old_elevation_gpkg_is_refused_before_loading(tmp_path):
    <an SQLite file with a way_elevation table that has only layer, osm_key, ele_min>
    with pytest.raises(SystemExit, match="Run osm_data/elevation.py first"):
        ld.check_elevation_columns(tmp_path / "old.gpkg")
```

- [ ] **Step 2:** Run `python -m pytest osm_data/tests/test_run_features.py osm_data/tests/test_load_database.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Insert `*BAND_COLUMNS` before `"flags"` in `ELEVATION_COLUMNS` (import it from `elevation`); call `check_elevation_columns` at the top of `read_runs`. In `load_database.py` add the sixteen names to `LINE_ELEVATION` as `"float8"`, and call `check_elevation_columns` from `terrain_inputs` (it reads `PRAGMA table_info(way_elevation)` through `common.connect_ro` and compares with the `LINE_ELEVATION` keys), so a stale file stops the load before the 8-minute staging, not at the swap.
- [ ] **Step 4:** Run `python -m pytest osm_data/tests -q` and `ruff check --isolated --select E4,E9,F osm_data/`. Expected: PASS, no findings.
- [ ] **Step 5: Commit** `git add osm_data && git commit -m "Carry steepness bands to run_features and the ski views"`

### Task 4: Rebuild the data, cross-check, document

**Files:**
- Modify: `osm_data/README.md` (elevation columns, run_features columns, view columns, timings), `CLAUDE.md` (`elevation.py`, `run_features.py`, `load_database.py` sections)

All commands write to the main data directory or the database, so they run outside the sandbox. Set `D="/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"`.

- [ ] **Step 0: Ask the owner, then back up.** Ask the owner for the go-ahead to overwrite the shared files and reload the `skiing` database from this branch (owner decision 11). Then: `mkdir -p "$D/backup_pre_bands" && cp -cp "$D"/out/ski_elevation.gpkg "$D"/out/ski_elevation.json "$D"/out/run_features.gpkg "$D"/out/run_features.json "$D"/out/elevation_review.* "$D"/out/run_features_review.* "$D/backup_pre_bands/"` (`cp -cp` is an instant copy-on-write clone that keeps modification times, so restored files still match their manifests). Rollback: copy them back and run `load_database.py` from `main`.
- [ ] **Step 1:** `python osm_data/elevation.py --data-dir "$D"` (about 13 min; needs 4.4 GB free). Expected: ends with `done:` and no `SELF-CHECK FAILED` line. A failed self-check leaves the old file in place.
- [ ] **Step 2:** `python osm_data/run_features.py --data-dir "$D"` (about 4 min). Expected: `done:`.
- [ ] **Step 3:** Only if Step 2 ended with `done:`: `python osm_data/load_database.py --data-dir "$D"` (about 9 min). Expected: the log lists `ski.run_features` with 32,909 rows. If it warns that run features were skipped, stop and fix Step 2 first.
- [ ] **Step 4: Cross-check against the stored samples.** Run this in `psql -d skiing`:

```sql
WITH pick AS (SELECT 'w' || osm_id AS osm_key, slope_over_20_pct, slope_over_30_pct, slope_10_20_pct,
                     along_over_20_pct, along_10_20_pct
              FROM ski.runs ORDER BY md5(osm_id) LIMIT 300),
s AS (SELECT w.osm_key, w.slope_deg, w.along_deg,
             (coalesce(lead(w.dist_m) OVER p - w.dist_m, 0) + coalesce(w.dist_m - lag(w.dist_m) OVER p, 0)) / 2 AS wt
      FROM terrain.way_samples w JOIN pick USING (osm_key) WHERE w.layer = 'lines'
      WINDOW p AS (PARTITION BY w.osm_key, w.part ORDER BY w.seq))
SELECT count(*) AS runs_compared,
       max(abs(100 * coalesce(o20, 0) / tot - slope_over_20_pct)) AS worst_over_20,
       max(abs(100 * coalesce(o30, 0) / tot - slope_over_30_pct)) AS worst_over_30,
       max(abs(100 * coalesce(b10, 0) / tot - slope_10_20_pct)) AS worst_10_20,
       max(abs(100 * coalesce(a20, 0) / tot - along_over_20_pct)) AS worst_along_over_20,
       max(abs(100 * coalesce(a10, 0) / tot - along_10_20_pct)) AS worst_along_10_20
FROM (SELECT osm_key, sum(wt) AS tot, sum(wt) FILTER (WHERE slope_deg >= 20) AS o20,
             sum(wt) FILTER (WHERE slope_deg >= 30) AS o30,
             sum(wt) FILTER (WHERE slope_deg >= 10 AND slope_deg < 20) AS b10,
             sum(wt) FILTER (WHERE along_deg >= 20) AS a20,
             sum(wt) FILTER (WHERE along_deg >= 10 AND along_deg < 20) AS a10
      FROM s GROUP BY osm_key) a JOIN pick USING (osm_key) WHERE tot > 0;
```

Expected: `runs_compared` 300; every `worst_*` under 2.0 (stored slopes are rounded to 0.01 degrees, so a sample on an edge can move; a reviewer measured at most 0.91 on these 300 runs). Also expect `SELECT count(*) FROM ski.runs WHERE slope_over_20_pct IS NULL` to return 0, and the run-length-weighted mean of `slope_over_20_pct` to be roughly 27-31. It is higher than the 27.1% share of samples because coarse-data runs have few samples but about 14% of the length, and are steeper. The mean of `along_over_20_pct` should be roughly 18-24, and `SELECT count(*) FROM ski.runs WHERE along_over_20_pct > slope_over_20_pct + 0.01` must return 0.
- [ ] **Step 5: Update the docs.** README: add the sixteen columns with their definition (ground slope angle for `slope_*`, signed angle along the run's downhill direction for `along_*` with uphill and gentle stretches in no band, `[lo, hi)` bands, "over" = at least, length-weighted, NULL without slope samples, coarse-data caveat) to the `way_elevation`, `run_features` and view column lists, correct the `heading_deg` sentence (the downhill direction is now taken per part of a way, not per way), and correct the stale `elevation.py` timing line. CLAUDE.md: one bullet in each of the three script sections, including the "register in `ELEVATION_TABLE_COLUMNS` or it is dropped" gotcha and the two stale-file guards.
- [ ] **Step 6: Commit** `git add osm_data CLAUDE.md && git commit -m "Document steepness band columns"`. Keep `backup_pre_bands/` until the branch is merged.

---

## Part B: modeling dataset

### Task 5: Package scaffold, configuration and the target map

**Files:**
- Create: `difficulty_model/model_config.py`, `difficulty_model/README.md`, `difficulty_model/tests/test_model_config.py`
- Modify: `.github/workflows/ci.yml`, `CLAUDE.md` (Repository layout, Environment, Conventions test command, CI paths)

**Interfaces:**
- Produces (all in `model_config.py`):
  - `SEED = 20261223`, `CV_SEEDS = (101, 202, 303)`, `N_FOLDS = 5`, `BOOTSTRAP_DRAWS = 1000`, `JOBS = 10`
  - `CLASS_NAMES = ("easy", "intermediate", "advanced", "expert")`
  - `TARGET_MAP = {"novice": 0, "easy": 0, "intermediate": 1, "advanced": 2, "expert": 3, "extreme": 3}`; `TARGET6_ORDER = ("novice", "easy", "intermediate", "advanced", "expert", "extreme")`; `SCORE_ONLY_LABELS = ("freeride",)`
  - `normalize_label(raw: str | None) -> tuple[str | None, str]`: returns (clean label or None, action) where action is `"ok"`, `"repaired"`, `"unlabelled"` or `"unknown"`. Lower-cases and strips; for a `;`- or `,`-separated list returns the hardest known value; `freeride` in a list with other values is ignored in favour of the others.
  - `BLOCKS: dict[str, list[str]]` (blocks A-I, X1, X2 exactly as in "Design decisions"), `ALLOWLIST` (A-I flattened), `LINEAR_EXCLUDE` (the ten band columns, `slope_0_10_pct` and `along_under_10_pct`), `MONOTONE_UP` (steepness predictors that must not lower predicted difficulty: block A except `cross_p90_deg`, the block B "over" columns, the block C slope/along/steepest/longest columns, `slope_p90_grp_rank`, `slope_p90_grp_z`, `steepest_100m_grp_rank`)
  - `EXPECTED_SIGN: dict[str, int]`: +1 for every `MONOTONE_UP` member, -1 for `slope_0_10_pct`, `along_under_10_pct` and `flat_pct`, 0 (no expectation; never dropped for sign) for every other allowlisted predictor
  - `NEVER_COLUMNS = {"name", "resort", "lat", "lon", "country", "feature_id", "osm_key", "group_id", "merge_conflicts", "merged_ids", "merged_count", "y", "y6", "difficulty_raw", "drop_m", "ele_start", "ele_end", "heading_reversed", "ascent_m"}`
  - `LABEL_KEY_PATTERN = r"difficulty|colou?r|symbol"`; `LIFECYCLE_PREFIXES = ("abandoned", "disused", "proposed", "razed", "removed")`
  - `NAME_KEYWORDS = {"name_glade": ("glade", "glades", "trees", "woods"), "name_chute": ("chute", "couloir", "gully", "bowl", "cliff", "face", "headwall"), "name_easy": ("bunny", "magic", "carpet", "learning", "beginner", "school", "easy", "meadow"), "name_way": ("way", "road", "traverse", "catwalk", "runout", "connector", "access"), "name_park": ("park", "pipe")}` (whole-word match, case ignored)
  - `FAMILY_SIMPLICITY = ("F1", "F2", "F3", "F5", "F4", "F6")`; `COMPLEXITY: dict[str, dict[str, int]]` per family, keys in comparison order, +1 = smaller is simpler, -1 = larger is simpler (F2 `{"C": 1, "l1_ratio": -1}`; F3 `{"max_depth": 1, "min_samples_leaf": -1, "max_features": 1}`; F4/F5 `{"max_depth": 1, "min_child_weight": -1, "reg_lambda": -1, "gamma": -1}`; F6 `{"hidden_layer_sizes": 1, "alpha": -1, "max_iter": 1}`; values that are not numbers are ordered as stated under "Simplicity order")
  - every threshold named in Tasks 6-17 (`VERY_SHORT_M = 50` and `FLAT_VERTICAL_M = 5` for the flags, `MIN_SLOPE_SAMPLES = 5`, `IN_RESORT_SHARE = 0.15`, `GROUP_LINK_M = 2000`, `MIN_GROUP_RUNS = 8`, ...), the search spaces, and `config_hash() -> str` (md5 of all of the above)
  - `model_dir(data_dir: Path, quick: bool = False) -> Path` returning `<data-dir>/model` or `<data-dir>/model/quick`, and `read_table(path: Path) -> pd.DataFrame` that reads a dataset CSV with `osm_key`, `feature_id`, `group_id` and label columns as strings

- [ ] **Step 1: Write the failing tests**

```python
def test_label_normalisation():
    assert mc.normalize_label("Intermediate ") == ("intermediate", "repaired")
    assert mc.normalize_label("easy;intermediate") == ("intermediate", "repaired")
    assert mc.normalize_label("advanced") == ("advanced", "ok")
    assert mc.normalize_label(None) == (None, "unlabelled")
    assert mc.normalize_label("purple") == (None, "unknown")
    assert mc.normalize_label("freeride") == ("freeride", "ok")


def test_no_label_derived_name_in_the_allowlist():
    assert not [c for c in mc.ALLOWLIST if re.search(mc.LABEL_KEY_PATTERN, c)]
    assert not set(mc.ALLOWLIST) & mc.NEVER_COLUMNS
    assert not [c for c in mc.ALLOWLIST if c.startswith(("name_", "merge", "resort"))]
    assert not set(mc.BLOCKS["X1"] + mc.BLOCKS["X2"]) & set(mc.ALLOWLIST)
    assert {"along_p90_deg", "along_over_30_pct", "along_under_10_pct", "flat_pct", "longest_over_30_m"} <= set(mc.ALLOWLIST)   # 'lon' / 'lat' inside a name is fine


def test_expected_sign_covers_the_allowlist():
    assert set(mc.EXPECTED_SIGN) == set(mc.ALLOWLIST)
    assert all(mc.EXPECTED_SIGN[c] == 1 for c in mc.MONOTONE_UP)


def test_config_hash_is_stable():
    assert mc.config_hash() == mc.config_hash() and len(mc.config_hash()) == 32
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `model_config.py`. In `ci.yml` change the two commands to `ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/` and `compileall -q osm_data difficulty_model`, and correct the two stale comments (only `osm_data/` holds Python; no pytest suite yet). Keep the job names. Start `README.md` with the purpose and the run order of the five scripts. Update the four `CLAUDE.md` places listed under Files.
- [ ] **Step 4:** Run `python -m pytest difficulty_model/tests -q` and the ruff command from Global Constraints. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model .github CLAUDE.md && git commit -m "Scaffold the difficulty model package"`

### Task 6: Per-run features from the samples

**Files:**
- Create: `difficulty_model/sample_features.py`, `difficulty_model/tests/test_sample_features.py`

**Interfaces:**
- Consumes: `elevation.sample_weights`, `elevation.slope_bands`.
- Produces: `run_sample_features(part: np.ndarray, dist_m: np.ndarray, slope: np.ndarray, along: np.ndarray, cross: np.ndarray) -> dict[str, float]` returning every block C column plus `slope_0_10_pct`, `slope_over_10_pct`, `along_under_10_pct`, `along_over_10_pct`, `n_parts`, `n_slope_samples` (samples with a finite slope), `sample_spacing_m` (median step), and the sixteen Part A bands under a `chk_` prefix for cross-checking (`chk_slope_30_40_pct`, `chk_along_over_20_pct`, ...).

Definitions the implementer needs (all shares are length-weighted with `sample_weights` per part, and every `_pct` value is rounded to 3 decimals, as Part A's stored columns are, so that 100 minus a sum is never -1e-13):

- Quantiles: weighted quantiles of `slope` / `along` (sort and interpolate on cumulative weight).
- `along_over_10_pct`: share with `along >= 10`; `along_under_10_pct` = 100 minus it. `flat_pct`: `slope < 5`. `uphill_pct`: `along < -2`. `traverse_pct`: `slope >= 15` and `abs(along) < 5`.
- `fall_line_ratio`: weighted mean of `max(along, 0)` over weighted mean of `slope`, clipped to 0..1; NaN when mean slope is 0.
- `steepest_Wm_deg`: the largest length-weighted mean of `slope` over any stretch of W metres within one part (`steepest_100m_along_deg` uses `along`). A run whose longest part is shorter than W uses its whole-run mean. `steepest_50m_deg` is NaN when `sample_spacing_m > 10`.
- `longest_over_X_m`: longest continuous stretch with `slope >= X`, bridging gaps under 5 m, never across parts; `len_over_30_m`: total length with `slope >= 30`.

- [ ] **Step 1: Write the failing tests**

```python
def uniform(n, step, slope, along=None):
    d = np.arange(n) * step
    return np.zeros(n, int), d, np.full(n, slope), np.full(n, slope if along is None else along), np.zeros(n)


def test_constant_slope_run():
    f = sf.run_sample_features(*uniform(301, 1.0, 25.0))
    assert f["slope_p50_deg"] == f["slope_p99_deg"] == 25 and f["slope_sd_deg"] == 0
    assert f["steepest_50m_deg"] == f["steepest_200m_deg"] == 25
    assert f["longest_over_25_m"] == pytest.approx(300) and f["len_over_30_m"] == 0
    assert f["fall_line_ratio"] == 1 and f["flat_pct"] == 0 and f["slope_over_10_pct"] == 100
    assert f["n_slope_samples"] == 301


def test_steep_pitch_in_a_gentle_run():
    part, d, slope, along, cross = uniform(401, 1.0, 10.0)
    slope[100:201] = along[100:201] = 35.0          # a 100 m pitch
    f = sf.run_sample_features(part, d, slope, along, cross)
    assert f["steepest_100m_deg"] == pytest.approx(35, abs=0.3)
    assert f["steepest_200m_deg"] == pytest.approx(22.5, abs=0.3)
    assert f["longest_over_30_m"] == pytest.approx(100, abs=1.5)
    assert f["chk_slope_30_40_pct"] == pytest.approx(25, abs=0.3)


def test_traverse_across_a_steep_face():
    f = sf.run_sample_features(*uniform(201, 1.0, 30.0, along=2.0))
    assert f["traverse_pct"] == 100 and f["fall_line_ratio"] == pytest.approx(2 / 30)
    assert f["chk_slope_over_20_pct"] == 100 and f["chk_along_over_20_pct"] == 0 and f["along_under_10_pct"] == 100


def test_coarse_and_short_runs_do_not_crash():
    f = sf.run_sample_features(*uniform(4, 30.0, 20.0))           # 90 m on 30 m data
    assert np.isnan(f["steepest_50m_deg"]) and f["steepest_100m_deg"] == 20 and f["sample_spacing_m"] == 30
    one = sf.run_sample_features(*uniform(1, 1.0, 20.0))
    assert all(np.isnan(v) or v == 0 or k in ("n_parts", "sample_spacing_m", "n_slope_samples") for k, v in one.items())


def test_run_of_short_parts_uses_the_whole_run_mean():
    <three 80 m parts at 10, 20 and 30 degrees, 1 m spacing>
    assert f["steepest_100m_deg"] == pytest.approx(20, abs=0.3) and f["n_parts"] == 3


def test_gaps_under_5m_are_bridged_and_parts_are_separate():
    <two parts; a 3 m dip below 30 inside a 60 m stretch counts as one stretch; a stretch never spans two parts>
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_sample_features.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use `np.interp` on cumulative distance for window means (resample each part to 1 m, or to its spacing when coarser, then cumulative sums); no Python loop over samples.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add per-run features from slope samples"`

### Task 7: Spatial groups and local-context features

**Files:**
- Create: `difficulty_model/run_groups.py`, `difficulty_model/tests/test_run_groups.py`

**Interfaces:**
- Produces:
  - `assign_groups(points: np.ndarray, run_index: np.ndarray, resort: pd.Series, link_m: float = GROUP_LINK_M, name_link_m: float = 25_000, max_share: float = 0.05) -> tuple[np.ndarray, dict]`: `points` is an (n, 2) lon/lat array of start, middle and end points, `run_index` says which run each point belongs to; returns one integer group id per run and a summary `{"n_groups", "largest_share", "rebuilt": [...]}`. Uses `sklearn.neighbors.radius_neighbors_graph` (haversine) or `scipy.spatial.cKDTree.query_pairs` on unit-sphere coordinates, plus `scipy.sparse.csgraph.connected_components`. A component above `max_share` of runs is rebuilt once from `link_m / 2` point links only, without name links; parts of one resort name within `name_link_m` that the rebuild divided are joined again; a group still above `max_share` is kept and reported.
  - `context_features(df: pd.DataFrame, min_runs: int = MIN_GROUP_RUNS) -> pd.DataFrame`: block G for every row of `df` (which must hold `group_id`, `slope_p90_deg`, `steepest_100m_deg`, `length_m`, `vertical_m`, `ele_min`, `ele_max`). Ranks are 0-1 percentile ranks within the group; `slope_p90_grp_z` is (value - group median) / (group IQR / 1.349), clipped to +-4; `ele_top_rel` is (`ele_max` - group lowest) / group vertical. Groups under `min_runs` get NaN and `ctx_missing = 1`.

- [ ] **Step 1: Write the failing tests** (the three small ones pass `max_share=1.0`, because in a 3-run frame every component is over 5%)

```python
def test_runs_within_2km_share_a_group_and_far_ones_do_not():
    <three runs: A and B 1.5 km apart, C 40 km away, no resort names; max_share=1.0> -> g[A] == g[B] != g[C]


def test_same_resort_name_links_within_25km_only():
    <two runs 10 km apart named "X"; a third 300 km away also named "X"; max_share=1.0> -> first two share a group, third does not


def test_runs_without_a_resort_join_their_neighbour():
    <resort run and an unnamed run 500 m away; max_share=1.0> -> same group


def test_oversized_component_is_rebuilt_without_name_links():
    <30 runs: clusters of 10 named "P" and "Q", 1.5 km apart (linked at 2 km, not at 1 km); two of the "P" runs sit 1.2 km from the other eight, on the side away from "Q"; 10 far singles; max_share=0.5>
    -> "P" and "Q" end in different groups, all ten "P" runs share one group (rejoined by name), summary["rebuilt"] has one entry


def test_context_features_never_use_labels():
    df = <12 runs in one group, 3 in another>; out = rg.context_features(df)
    assert "y" not in inspect.signature(rg.context_features).parameters
    assert out.loc[<steepest of the 12>, "slope_p90_grp_rank"] == 1.0
    assert out.loc[<small group>, "ctx_missing"].eq(1).all() and out.loc[<small group>, "slope_p90_grp_rank"].isna().all()
    assert out["ele_top_rel"].dropna().between(0, 1).all()
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_run_groups.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add spatial run groups and local-context features"`

### Task 8: `build_dataset.py`

**Files:**
- Create: `difficulty_model/build_dataset.py`, `difficulty_model/tests/test_build_dataset.py`

**Interfaces:**
- Consumes: `sample_features.run_sample_features`, `run_groups.assign_groups`, `model_config`, `common` helpers, `elevation.file_signature`, `download_dem.read_ski_ways`, `merge_features.map_link`, `load_database.find_tool` / `psql_cmd`.
- Produces: `<data-dir>/model/difficulty_dataset.csv` with one row per run line and these columns: `osm_key`, `feature_id`, `name`, `resort`, `group_id`, `lat`, `lon`, `country`, `map_link`, `difficulty_raw`, `merged_ids`, `merged_count`, `label_conflict_values`, `tag_keys` (`;`-joined keys of `other_tags`), `lifecycle`, `has_label_like_tag`, every `run_features` column for the run (its `n_samples` renamed `n_coverage_samples`; its `descent_m` and `gladed` renamed `descent_drawn_m` and `gladed_tag`, because the derived `descent_m` and the 0/1 `gladed` take those names), the block C columns with `n_slope_samples` and `sample_spacing_m`, the four derived block B columns (`slope_0_10_pct`, `slope_over_10_pct`, `along_under_10_pct`, `along_over_10_pct`), the derived block D, E, F, H, I and X2 columns, `elevation_flags`. Pure helpers, each tested:
  - `tag_features(tags: dict, row: Mapping) -> dict`: `gladed`, `grooming_cat`, `lit` (1 when `lit` or `piste:lit` has a value other than `no`), `oneway`, `is_road`, `lifecycle` (the first key among `p`, `piste:p`, `p:piste:type` for `p` in `LIFECYCLE_PREFIXES` whose value is not `no` / `false` / `0`, else None; keys describing another object such as `abandoned:highway` are ignored), `has_label_like_tag`. Missing tags become 0 or `"untagged"` here; the manifest counts them.
  - `derived_features(row: Mapping) -> dict`: `vertical_m`, `descent_m` and `ascent_share` in skiing direction (see "Skiing direction"), `forest_total_pct`, `northness`, `eastness` (NaN when `aspect_main_deg` is missing), `dem_coarse`
  - `shape_features(geom, length_m: float) -> dict`: `sinuosity` (length over geodesic start-to-end distance via `pyproj.Geod`; NaN when the ends are under 20 m apart and the run is at least twice as long as that distance, a closed or nearly closed loop; a straight run shorter than 20 m gets about 1), `lat`, `lon` of the midpoint, the start/middle/end points, and `map_link`
  - `country_of(vertical_datum: str, lat: float, lon: float) -> str`: `"CA"` when the datum contains `CGVD2013`, or when `lat > 49.01` and `lon > -128` (USGS data covers Grouse and Cypress); else `"US"`
  - `name_keywords(name: str | None) -> dict`: the block X2 flags from `NAME_KEYWORDS`
  - `iter_run_samples(gpkg: Path, chunk_rows: int = 1_000_000)`: yields `(osm_key, part, dist_m, slope, along, cross)` per run line, reading `way_samples` by `fid` range with `common.connect_ro` and carrying a run that straddles two chunks
  - `check_inputs(run_features_json: dict, elevation_sig: dict, merged_sig: dict) -> None`: exits when the signatures recorded in `run_features.json` (`input`, `elevation`) differ from the files on disk

Script behaviour:
- Inputs: `out/run_features.gpkg`, `out/ski_elevation.gpkg`, `out/ski_nature_merged.gpkg` and their manifests. Stop if `check_inputs` fails, or if the band columns are missing ("Run osm_data/elevation.py first").
- Read `lines` rows with a downhill `piste_type` through SQLite, converting `other_tags` with `json()` as `load_database.py` does.
- Block C is cached in `run_sample_features.csv`; it is rebuilt only when `ski_elevation.gpkg`'s signature or `sample_features.py`'s md5 changes. The scan takes a few minutes (estimate).
- `feature_id`: `COPY (SELECT 'w' || osm_id, feature_id FROM ski.runs) TO STDOUT WITH (FORMAT csv)` through `psql`; when the database is unreachable the column is empty, a warning is logged and the manifest records `feature_ids_attached: false`.
- Self-checks: 1 row per run line and the count equals `run_features` `kind = 'run'`; unique `osm_key`; every share in 0..100; the sixteen `chk_` bands agree with the Part A columns (median absolute gap under 0.05 points and under 1% of runs differing by more than 2 points); no downhill line has an `aerialway` value; no row lacks `group_id`.
- Manifest `difficulty_dataset.json`: input signatures, `input_snapshot`, rules hash, row counts by raw label, the `assign_groups` summary, counts of untagged values, `feature_ids_attached`.

- [ ] **Step 1: Write the failing tests**

```python
def test_tag_features():
    f = bd.tag_features({"lit": "yes", "piste:abandoned": "yes", "piste:difficulty:signed": "easy"},
                        {"piste_grooming": "classic;mogul", "gladed": "yes", "piste_oneway": None, "highway": "track"})
    assert (f["lit"], f["gladed"], f["is_road"], f["grooming_cat"]) == (1, 1, 1, "other")
    assert f["lifecycle"] == "piste:abandoned" and f["has_label_like_tag"] == 1
    empty = {"piste_grooming": None, "gladed": None, "piste_oneway": None, "highway": None}
    assert bd.tag_features({}, empty)["grooming_cat"] == "untagged"
    assert bd.tag_features({"piste:abandoned": "no", "abandoned:highway": "track"}, empty)["lifecycle"] is None
    assert bd.tag_features({"piste:lit": "yes"}, empty)["lit"] == 1


def test_derived_features_do_not_depend_on_drawing_direction():
    down = {"drop_m": 120.0, "ascent_m": 4.0, "descent_m": 124.0, "ele_min": 2000.0, "ele_max": 2120.0, <...>}
    up = down | {"drop_m": -120.0, "ascent_m": 124.0, "descent_m": 4.0}
    a, b = bd.derived_features(down), bd.derived_features(up)
    assert a == b and a["descent_m"] == 124 and a["ascent_share"] == pytest.approx(4 / 128) and a["vertical_m"] == 120
    assert bd.derived_features(down | {"ascent_m": 0.0, "descent_m": 0.0})["ascent_share"] == 0


def test_shape_features_sinuosity():
    <a straight 1 km line gives ~1.0; a straight 15 m line gives ~1.0; an L of two 1 km legs gives ~1.414; a closed loop and a loop whose ends differ by 1e-9 degrees give NaN>
    assert f["map_link"].startswith("https://")


def test_country_of():
    assert bd.country_of("CGVD2013", 50.1, -122.9) == "CA" and bd.country_of("CGVD2013;NAVD88", 49.4, -123.2) == "CA"
    assert bd.country_of("NAVD88", 49.38, -123.08) == "CA"      # Grouse Mountain on USGS data
    assert bd.country_of("NAVD88", 40.6, -111.5) == "US" and bd.country_of("NAVD88", 61.0, -149.1) == "US"


def test_iter_run_samples_carries_runs_across_chunks(tmp_path):
    <a tiny GeoPackage with way_samples for 3 runs, 10 samples each, read with chunk_rows=7> -> 3 runs, 10 samples each, in order


def test_mismatched_manifests_are_refused():
    with pytest.raises(SystemExit, match="run_features.py"):
        bd.check_inputs({"input": SIG_A, "elevation": SIG_B}, elevation_sig=SIG_B | {"mtime_ns": 1}, merged_sig=SIG_A)


def test_self_checks_catch_a_band_mismatch_and_a_lost_run():
    <frame with chk_slope_over_20_pct far from slope_over_20_pct on 5% of rows> -> a failure naming the bands
    <frame with 2 rows when 3 are expected> -> a failure naming the count
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_build_dataset.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Run it for real** (outside the sandbox): `python difficulty_model/build_dataset.py --data-dir "$D"`. Expected: `done:`, 30,729 rows, no self-check failure. Record the group count and largest-group share from the printed summary; they go in the README.
- [ ] **Step 6: Commit** `git add difficulty_model && git commit -m "Build the difficulty modeling dataset"`

---

## Part C: cleaning

### Task 9: `clean_dataset.py` and the shared test frame

**Files:**
- Create: `difficulty_model/clean_dataset.py`, `difficulty_model/tests/test_clean_dataset.py`, `difficulty_model/tests/conftest.py`
- Modify: `CLAUDE.md` (data-flow lines and sections for `build_dataset.py` and `clean_dataset.py`), `difficulty_model/README.md`

**Interfaces:**
- Consumes: `difficulty_dataset.csv`; `out/ski_nature_merged.gpkg` line geometry through `download_dem.read_ski_ways` (only rule R11 needs it; its signature must equal the one in `difficulty_dataset.json`); `model_config.normalize_label`; `run_groups.context_features`; `merge_features.osm_link` / `write_csv`.
- Produces:
  - `apply_rules(df: pd.DataFrame, geoms: gpd.GeoSeries) -> tuple[pd.DataFrame, list[dict]]`: `geoms` holds the EPSG:4326 run lines indexed by `osm_key`. Returns the frame with `status`, `drop_rule`, `y`, `y6`, flag columns and repaired columns, plus one review row per affected run and rule (`rule`, `action`, `before`, `after`, `osm_key`, `osm_link`, `member_links`, `map_link`, `name`, `resort`, `difficulty_raw`)
  - `assign_splits(df: pd.DataFrame, min_class_rows: int = 50, max_class_gap: float = 0.05, max_tries: int = 50, in_resort_share: float = IN_RESORT_SHARE) -> tuple[pd.DataFrame, dict]`: adds `trail_id` (group plus normalised name; one per unnamed run), `split` (`dev`, `test` or `test_in` for `status == "model"`, empty otherwise) and `cv_fold_r1..r3` (0-4 for `dev` rows) by the rule in "Splits"; returns the seeds used, fold sizes and rows per split; raises `SystemExit` when no seed qualifies within `max_tries`
  - Output `difficulty_model_data.csv`: every input column, the columns above, and block G (computed over rows whose status is not `dropped`).
  - In `conftest.py`: `make_model_frame(n: int = 600, groups: int = 30, seed: int = 0) -> pd.DataFrame`, a synthetic frame shaped like `difficulty_model_data.csv`: `n` rows with `status == "model"` plus 60 `score_only` rows (30 unlabelled, 30 freeride, no `y`, no `split`) spread over the same groups; every `ALLOWLIST`, X1 and X2 column, ids, `resort`, `difficulty_raw`, `y` (driven by `slope_p90_deg` plus noise, labels varying inside groups), `y6`, `trail_id`, `split` (6 groups `test`; in the other 24 groups whole trails making up about 15% of rows are `test_in` and the rest `dev`; about a third of the runs share their `trail_id` with one or two others), `cv_fold_r1..r3` (all four classes in every fold), flags, `dem_res_m` (1, 10 or 30), `map_link`; a few NaN in block G and `sinuosity`. The session-scoped fixture `model_frame` returns it (tests that change it work on a copy).

Rules, applied in this order (a run is dropped by the first drop rule that matches):

| Id | Condition | Action |
|---|---|---|
| R01 | Label changes under `normalize_label` (case, spaces, a list) | Repair |
| R02 | No label | `score_only` |
| R03 | Label is `freeride` | `score_only` |
| R04 | Label unknown after R01 | Drop |
| R05 | `lifecycle` is set | Drop |
| R06 | `length_m < 50` | Flag `very_short` |
| R07 | `no_data` or `partial_data` flag, or `n_slope_samples < 5` (not `n_coverage_samples`, which is a different count) | Drop |
| R08 | `vertical_m < 5` | Flag `flat` |
| R09 | `mixed_datum` flag | Drop |
| R10 | `slope_p50_deg > 55` | Drop |
| R11 | Lies within 5 m (or a quarter of its own length, if that is less) of a longer run line of the same group for 90% or more of its length | Drop the shorter |
| R12 | A run of one part: `uphill` flag or `drop_m <= 0`. A run of several parts (review of the whole branch, FW1-1): its parts climb more in all than they drop, as drawn, because the parts of a merged run are stored in any order and the first and last point of its line say nothing | Flag `drawn_uphill` (ascent and descent were oriented downhill in Task 8) |
| R13 | `steep` flag | Flag `steep_flag` |
| R14 | `coarse` flag | Flag `dem_coarse` |
| R15 | `mixed_sources` flag | Flag |
| R16 | `label_conflict_values` not empty | Flag `label_conflict`; the hardest label is kept |
| R17 | `length_m` 50-100; `length_m > 5000` | Flags `short`, `very_long` |
| R18 | `is_road` | Flag only |
| R19 | `sinuosity` missing | Flag `closed_loop` |
| R20 | `aspect_main_deg` missing (flat ground; `aspect_spread` is then missing too) | `northness = eastness = 0`, `aspect_spread = 1` (no main direction), flag `aspect_missing` |

Drop rules apply to `score_only` runs too (a dropped run gets no prediction). R01-R05, R07, R09-R11, R16 and R20 write review rows; the flag rules are counted in `difficulty_cleaning.json`, which also holds the funnel and the dropped share per class. R11 uses a shapely `STRtree` with buffers in local UTM, comparing only runs of one group.

Self-checks: statuses reconcile to the input row count; every `model` row has `y` in 0..3 and a `split`; no group of a `test` row holds a `dev` or `test_in` row; no trail appears in both `dev` and `test_in`; every group of a `test_in` row holds at least one `dev` row; no group is split across folds of one repeat; no allowlisted predictor is missing on `model` rows except block G, `steepest_50m_deg`, `sinuosity` and `fall_line_ratio`.

Review HTML: the same self-contained pattern as `run_features_review.html` (embedded JSON, filters for rule and action, search box), written with `tmp_path` / `finish`.

- [ ] **Step 1: Write the failing tests**

```python
def test_rules_route_and_drop(base, base_geoms):          # fixtures in this file: a 14-row frame, one row per case, and its lines
    out, review = cd.apply_rules(base, base_geoms)
    s = out.set_index("osm_key")
    assert s.loc["w_ok", ["status", "y"]].tolist() == ["model", 1]
    assert s.loc["w_case", "y"] == 1 and s.loc["w_freeride", "status"] == "score_only"
    assert s.loc["w_null", "status"] == "score_only" and s.loc["w_novice", ["y", "y6"]].tolist() == [0, 0]
    assert s.loc["w_extreme", ["y", "y6"]].tolist() == [3, 5]
    assert s.loc["w_abandoned", "drop_rule"] == "R05" and s.loc["w_short", ["status", "very_short"]].tolist() == ["model", 1]
    assert s.loc["w_few_samples", "drop_rule"] == "R07"          # n_slope_samples 4, n_coverage_samples 27
    assert s.loc["w_flat", ["status", "flat"]].tolist() == ["model", 1] and s.loc["w_conflict", "label_conflict"] == 1
    # w_flat comes in with NaN aspect_main_deg, northness, eastness and aspect_spread
    assert s.loc["w_flat", ["northness", "eastness", "aspect_spread", "aspect_missing"]].tolist() == [0, 0, 1, 1]
    assert s.loc["w_loop", ["status", "closed_loop"]].tolist() == ["model", 1]
    assert {r["rule"] for r in review} >= {"R01", "R02", "R03", "R05", "R07", "R16", "R20"}
    assert all(r["osm_link"].startswith("https://www.openstreetmap.org/way/") for r in review)


def test_no_rule_reads_label_and_features_together(base, base_geoms):
    flipped = base.assign(difficulty_raw=base["difficulty_raw"].map({"easy": "expert", "expert": "easy"}).fillna(base["difficulty_raw"]))
    a, _ = cd.apply_rules(base, base_geoms); b, _ = cd.apply_rules(flipped, base_geoms)
    assert a["drop_rule"].fillna("").tolist() == b["drop_rule"].fillna("").tolist()


def test_duplicate_run_drops_the_shorter():
    <two parallel lines 2 m apart, 300 m and 280 m, same group> -> the 280 m one has drop_rule "R11"; in different groups neither is dropped; a 5 m run that only touches the end of a 300 m run is not dropped


def test_splits_keep_groups_and_trails_whole():
    df = <400 model rows in 40 groups of 10, four classes drawn per row with equal probability; half the rows named, each name used 2-3 times inside its group>
    out, info = cd.assign_splits(df, min_class_rows=5, max_class_gap=0.15)
    out_groups = set(out.loc[out["split"] == "test", "group_id"])
    assert not out_groups & set(out.loc[out["split"] != "test", "group_id"])               # out-of-resort groups are held out whole
    assert 0.1 < (out["split"] == "test").mean() < 0.3 and 0.05 < (out["split"] == "test_in").mean() < 0.2
    inside = out[out["split"].isin(["dev", "test_in"])]
    assert inside.groupby("trail_id")["split"].nunique().max() == 1                         # a named trail is never on both sides
    assert out.loc[out["split"] == "test_in", "cv_fold_r1"].isna().all()
    assert out.loc[out["split"] == "dev"].groupby("group_id")["cv_fold_r1"].nunique().max() == 1
    assert out.equals(cd.assign_splits(df, min_class_rows=5, max_class_gap=0.15)[0]) and len(info["seeds"]) == 4


def test_splits_stop_when_no_seed_qualifies():
    with pytest.raises(SystemExit, match="no split"):
        cd.assign_splits(<400 rows in 40 groups, one class per group>, min_class_rows=50, max_tries=5)


def test_model_frame_fixture_is_complete(model_frame):
    assert set(mc.ALLOWLIST) <= set(model_frame.columns)
    assert (model_frame["status"] == "model").sum() == 600 and (model_frame["status"] == "score_only").sum() == 60
    assert model_frame[model_frame["split"] == "dev"].groupby("cv_fold_r1")["y"].nunique().min() == 4
    assert {"dev", "test", "test_in"} <= set(model_frame["split"]) and model_frame.loc[model_frame["split"] == "test_in", "y"].nunique() == 4
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_clean_dataset.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Run it for real** (outside the sandbox): `python difficulty_model/clean_dataset.py --data-dir "$D"`. Expected: a printed funnel that starts at 30,729 and ends near 27,530 `model` rows (`test` anywhere from about 4,400 to 6,700, `test_in` about 3,100-3,500, the rest `dev`, about 17,700-19,700), the seeds used, and no self-check failure. Open `difficulty_cleaning_review.html` and check five rows from different rules against openstreetmap.org.
- [ ] **Step 6: Update `CLAUDE.md` and the README** for the two scripts (inputs, outputs, rules table, split design, run times measured in Tasks 8-9).
- [ ] **Step 7: Commit** `git add difficulty_model CLAUDE.md && git commit -m "Clean the difficulty dataset and assign grouped splits"`

---

## Part D: model development and testing

### Task 10: Metrics

**Files:**
- Create: `difficulty_model/model_metrics.py`, `difficulty_model/tests/test_model_metrics.py`

**Interfaces:**
- Produces (every function takes `y: np.ndarray` of ints 0..K-1 and `proba: np.ndarray` of shape (n, K) unless stated; K is read from `proba`):
  - `expected_score(proba) -> np.ndarray`; `hard_class(proba) -> np.ndarray`
  - `accuracy_ratio(y, score) -> float` (pair-weighted mean of pairwise Ginis); `threshold_ar(y, proba) -> list[float]`; `ks_statistic(y_binary, score) -> float`; `cap_curve(y_binary, score, max_points: int = 500) -> tuple[np.ndarray, np.ndarray]`; `roc_points(y_binary, score, max_points: int = 500) -> tuple[np.ndarray, np.ndarray]`
  - `rps(y, proba) -> float`; `rps_per_row(y, proba) -> np.ndarray`; `mse_score(y, proba) -> float`; `rmse_score(y, proba) -> float`
  - `ece(y_binary, p, bins: int = 10) -> float`; `calibration_slope_intercept(y_binary, p) -> tuple[float, float]`; `psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float`
  - `all_metrics(y, proba) -> dict[str, float]` with exactly the keys listed under "Artifact schemas"
  - `per_class_table(y, proba) -> pd.DataFrame` (precision, recall, F1, support); `confusion(y, proba) -> np.ndarray`; `decile_table(y, proba) -> pd.DataFrame` (per expected-score decile: n, mean score, mean true class, share of each class; plus a `monotone` attribute saying whether mean true class rises from decile to decile)
  - `group_bootstrap(y, proba_by_model: dict[str, np.ndarray], groups, draws: int, seed: int) -> pd.DataFrame`: one row per draw and model with the headline metrics, drawing whole groups with replacement, the same draws for every model so paired differences can be taken
  - `nadeau_bengio_se(diffs: np.ndarray, n_train: int, n_test: int) -> float`: `sqrt((1 / J + n_test / n_train) * var(diffs, ddof=1))` for J paired per-fold differences
- A metric that is undefined (a class absent, one class only) returns NaN and never raises.

- [ ] **Step 1: Write the failing tests**

```python
def test_accuracy_ratio_matches_somers_d_and_gini():
    rng = np.random.default_rng(0); y = rng.integers(0, 4, 500); s = y + rng.normal(0, 1.2, 500)
    assert mm.accuracy_ratio(y, s) == pytest.approx(scipy.stats.somersd(y, s).statistic, abs=1e-9)
    yb = (y >= 2).astype(int)
    assert mm.accuracy_ratio(yb, s) == pytest.approx(2 * roc_auc_score(yb, s) - 1)
    assert mm.accuracy_ratio(y, y.astype(float)) == 1 and mm.accuracy_ratio(y, -y.astype(float)) == -1


def test_rps_mse_by_hand():
    y = np.array([0, 3]); p = np.array([[1, 0, 0, 0], [0.25, 0.25, 0.25, 0.25]])
    assert mm.rps(y, p) == pytest.approx(((0) + (0.25**2 + 0.5**2 + 0.75**2) / 3) / 2)
    assert mm.mse_score(y, p) == pytest.approx((0 + (3 - 1.5) ** 2) / 2)
    assert mm.rmse_score(y, p) == pytest.approx(np.sqrt(mm.mse_score(y, p)))


def test_nadeau_bengio_by_hand():
    d = np.array([0.001, 0.003, 0.002, 0.002])        # var(ddof=1) = 6.667e-7
    assert mm.nadeau_bengio_se(d, n_train=800, n_test=200) == pytest.approx(np.sqrt((1 / 4 + 0.25) * 6.6667e-7), rel=1e-3)


def test_perfect_and_prior_predictions():
    y = np.repeat([0, 1, 2, 3], 25); perfect = np.eye(4)[y]
    m = mm.all_metrics(y, perfect)
    assert m["accuracy"] == m["within_one"] == m["qwk"] == 1 and m["rps"] == 0 and m["rmse_score"] == 0
    assert mm.all_metrics(y, np.full((100, 4), 0.25))["rps_skill"] == pytest.approx(0)
    assert set(m) == set(mm.METRIC_KEYS)


def test_missing_class_gives_nan_not_an_error():
    y = np.array([0, 0, 1, 1]); p = np.full((4, 4), 0.25)
    m = mm.all_metrics(y, p)
    assert np.isnan(m["ar_threshold_2"]) and np.isfinite(m["accuracy"])


def test_psi_ece_and_deciles():
    a = np.random.default_rng(1).normal(size=5000)
    assert mm.psi(a, a) == pytest.approx(0, abs=1e-9) and mm.psi(a, a + 1) > 0.25
    assert mm.ece(np.array([0, 1] * 500), np.full(1000, 0.5)) == pytest.approx(0)
    <y driven by score> ; t = mm.decile_table(y, p); assert len(t) == 10 and t["mean_true_class"].is_monotonic_increasing


def test_curves_are_thinned():
    x, yv = mm.roc_points(<5,000 rows>); assert len(x) <= 500 and x[0] == 0 and x[-1] == 1


def test_group_bootstrap_resamples_whole_groups_with_shared_draws():
    <60 rows in 6 groups, two models> ; b = mm.group_bootstrap(y, {"a": pa, "b": pb}, g, draws=50, seed=7)
    assert len(b) == 100 and set(b["model"]) == {"a", "b"}
    assert b.equals(mm.group_bootstrap(y, {"a": pa, "b": pb}, g, draws=50, seed=7))
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_model_metrics.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** on top of `sklearn.metrics` and `scipy.stats`; only RPS, PSI, ECE, the pair-weighted AR, the decile table and the group bootstrap are written here. `METRIC_KEYS` is the tuple from "Artifact schemas".
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add difficulty model metrics"`

### Task 11: Estimators and pipelines

**Files:**
- Create: `difficulty_model/ordinal_models.py`, `difficulty_model/tests/test_ordinal_models.py`

**Interfaces:**
- Produces (all follow the scikit-learn estimator API with `fit(X, y)`, `predict_proba(X)`, `predict(X)`, `classes_`, and work with `clone`):
  - `PriorClassifier` (B0)
  - `OrderedLogit(distr: str = "logit")`: wraps `statsmodels` `OrderedModel`; after `fit` exposes `coef_`, `thresholds_`, `converged_` (False when `mle_retvals["converged"]` is false or any standard error is NaN), and `summary_frame(groups) -> pd.DataFrame` with coefficient, group-clustered standard error, z, p and odds ratio per predictor
  - `CumulativeOrdinalClassifier(base_estimator, monotone_columns: list[str] | None = None)`: fits one clone per threshold on `y > k`; `predict_proba` forces `P(y > k)` to be non-increasing in k with `np.minimum.accumulate` and differences it; passes `monotone_constraints` to an XGBoost base when `monotone_columns` is given
  - `GroupedEarlyStopping(estimator, n_trees_fixed: int | list[int] | None = None, valid_share: float = 0.15, seed: int = SEED)`: wrapper for F4 and F5. `fit(X, y, groups=None)`: with `groups`, holds out `valid_share` of groups (`GroupShuffleSplit`) for early stopping and records `best_iteration_` (one value for F4, one per threshold for F5); with `n_trees_fixed`, fits exactly that many trees on all rows with early stopping off; with neither, raises `ValueError`
  - `Clipper(lower: float = 0.5, upper: float = 99.5)`: transformer that learns percentile caps in `fit` and clips in `transform`
  - `TemperatureScaler`: learns one temperature on out-of-fold log-probabilities with `scipy.optimize.minimize_scalar`; `transform(proba) -> np.ndarray`
  - `linear_preprocessor(entry: dict) -> ColumnTransformer` (one list `L` of the spec): `Clipper`; then median imputation with no automatic missing indicators (`ctx_missing` is the flag for block G), before every later step because `SplineTransformer` rejects NaN; `log1p` on `log`; `/100` on `share`; `x > 0` on `indicator`; `SplineTransformer(n_knots=4, degree=3, include_bias=False)` on `spline`; `StandardScaler`; `OneHotEncoder(drop="first")` for `categorical`. Outputs a DataFrame (`set_output(transform="pandas")`).
  - `tree_preprocessor(entry: dict) -> ColumnTransformer`: ordinal-encodes categoricals, passes numbers through with NaN kept, outputs a DataFrame with the original column names so monotone constraints can be given by name
  - `build_model(family: str, params: dict, spec: dict, n_trees: int | list[int] | None = None) -> Pipeline`: `n_trees` goes to `GroupedEarlyStopping(n_trees_fixed=...)` for F4 and F5 (the final refit and every sensitivity refit pass it); `spec` is the whole `feature_spec` dict; the family picks its list as in the family table (F1 `linear`; F2 `linear_full`; F3-F5 `tree` with `tree_preprocessor`; F6 `tree` with `linear_preprocessor`; B1 and B2 their one fixed column through `linear_preprocessor`, whatever the spec holds; B0 none)
  - `fit_model(model, X, y, groups) -> model`: calls `fit` passing `groups` through the pipeline to a `GroupedEarlyStopping` step when there is one
  - `proportional_odds_check(X, y, groups) -> pd.DataFrame`: per predictor, the three binary-logit slopes with group-clustered standard errors and `violates` (any two slopes differ by more than 2 pooled standard errors)

- [ ] **Step 1: Write the failing tests**

```python
@pytest.fixture
def ordinal_data():
    rng = np.random.default_rng(0); n = 1200; x = rng.normal(size=(n, 3))
    y = np.digitize(1.5 * x[:, 0] - 0.5 * x[:, 1] + rng.logistic(size=n), [-1.5, 0, 1.5])
    X = pd.DataFrame(x, columns=["a", "b", "noise"])
    X["cat"] = rng.choice(list("vwxyz"), n); X["gappy"] = np.where(rng.random(n) < 0.1, np.nan, x[:, 2])
    X["slope_p90_deg"] = 20 + 6 * x[:, 0]; X["slope_p90_grp_rank"] = np.where(rng.random(n) < 0.05, np.nan, rng.random(n))
    return X, y, rng.integers(0, 40, n)

BASE = {"log": [], "share": [], "indicator": [], "spline": [], "categorical": [], "monotone": []}
SPEC = {"linear": BASE | {"columns": ["a", "b", "gappy", "cat"], "categorical": ["cat"], "spline": ["gappy"]},
        "linear_full": BASE | {"columns": ["a", "b", "noise", "gappy", "cat"], "categorical": ["cat"]},
        "tree": BASE | {"columns": ["a", "b", "noise", "gappy", "cat"], "categorical": ["cat"], "monotone": ["a"]}}


def test_ordered_logit_recovers_signs_and_gives_probabilities(ordinal_data):
    X, y, g = ordinal_data; m = om.OrderedLogit().fit(X[["a", "b"]], y); p = m.predict_proba(X[["a", "b"]])
    assert p.shape == (1200, 4) and np.allclose(p.sum(1), 1) and (p >= 0).all()
    assert m.coef_[0] > 1 and m.coef_[1] < 0 and list(m.classes_) == [0, 1, 2, 3] and m.converged_
    assert {"coef", "se_cluster", "p", "odds_ratio"} <= set(m.summary_frame(g).columns)


def test_cumulative_classifier_is_a_valid_distribution_and_monotone(ordinal_data):
    X, y, g = ordinal_data; cols = ["a", "b", "noise"]
    m = om.CumulativeOrdinalClassifier(XGBClassifier(n_estimators=40, max_depth=2), monotone_columns=["a"]).fit(X[cols], y)
    p = m.predict_proba(X[cols]); assert np.allclose(p.sum(1), 1) and (p >= -1e-12).all()
    score = lambda frame: m.predict_proba(frame) @ np.arange(4)
    assert (score(X[cols].assign(a=2.0)) >= score(X[cols].assign(a=-2.0)) - 1e-9).all()


def test_grouped_early_stopping_modes(ordinal_data):
    X, y, g = ordinal_data; cols = ["a", "b", "noise"]
    es = om.GroupedEarlyStopping(XGBClassifier(n_estimators=300, early_stopping_rounds=10, max_depth=2)).fit(X[cols], y, groups=g)
    assert 0 < es.best_iteration_ < 300
    fixed = om.GroupedEarlyStopping(XGBClassifier(n_estimators=300, max_depth=2), n_trees_fixed=25).fit(X[cols], y)
    assert fixed.predict_proba(X[cols]).shape == (1200, 4)
    with pytest.raises(ValueError, match="groups"):
        om.GroupedEarlyStopping(XGBClassifier()).fit(X[cols], y)


def test_clipper_and_temperature():
    c = om.Clipper(1, 99).fit(np.arange(101.0).reshape(-1, 1)); assert c.transform([[500.0], [-5.0]]).ravel().tolist() == [99, 1]
    <overconfident probabilities> ; t = om.TemperatureScaler().fit(p, y); assert t.temperature_ > 1 and log_loss(y, t.transform(p)) < log_loss(y, p)


def test_every_family_fits_clones_and_predicts(ordinal_data):
    X, y, g = ordinal_data
    for fam in ("B0", "B1", "B2", "F1", "F2", "F3", "F4", "F5", "F6"):
        m = om.fit_model(clone(om.build_model(fam, {}, SPEC)), X, y, g)
        p = m.predict_proba(X); assert p.shape == (1200, 4) and np.isfinite(p).all()
    assert om.build_model("F1", {}, SPEC)[-1].__class__ is om.OrderedLogit     # F1 with a categorical, a spline and NaN fits


def test_proportional_odds_check_flags_a_violating_predictor():
    <y where predictor `v` matters only for the top threshold> -> row "v" has violates == True, row for a proportional predictor has False
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_ordinal_models.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** XGBoost families use `tree_method="hist"` and `n_jobs=1`. `MLPClassifier` is built with `early_stopping=False` (its own early stopping ignores groups).
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add ordinal estimators and model pipelines"`

### Task 12: Variable analysis and selection

**Files:**
- Create: `difficulty_model/variable_analysis.py`, `difficulty_model/tests/test_variable_analysis.py`

**Interfaces:**
- Produces:
  - `univariate_table(df, y, columns) -> pd.DataFrame`: per variable: missing %, zero %, distinct values, mean, SD, skew, percentiles (1, 5, 25, 50, 75, 95, 99), share of the commonest value, median by class
  - `base_bins(x) -> pd.Series`: the bin of every row. Missing is its own bin; zero is its own bin when at least 5% of values are zero; a two-valued variable uses its two values; the remaining values get up to 20 quantile bins. The missing and zero bins are exempt from any minimum share.
  - `information_value(x, y) -> dict`: IV for each of the three events `y >= 1, 2, 3` on `base_bins`, with 0.5 added to every cell before WoE, plus their mean (`iv_mean`)
  - `is_monotone(x, y) -> bool`: `|Spearman rho| >= 0.9` between bin order and bin mean `y` over the non-missing `base_bins` (True for a variable with one or two bins)
  - `monotone_bins(x, y, min_share: float = 0.05) -> pd.DataFrame`: for display: the quantile bins merged by `IsotonicRegression(increasing = univariate AR >= 0)` until each holds `min_share`; missing and zero bins kept apart; returns bin, share, mean `y`, the share of each class, WoE per event
  - `bivariate_table(df, y, columns) -> pd.DataFrame`: IV (per event, mean), univariate AR (`model_metrics.accuracy_ratio`), Spearman rho with `y`, mutual information, `monotone`, direction, expected sign. Development rows only. For a categorical column each category is a bin, and the AR, rho and `monotone` cells are NaN.
  - `correlation_clusters(df, columns, threshold: float) -> pd.Series`: cluster id per variable from average-linkage clustering on `1 - |Spearman rho|`
  - `vif_prune(df, columns, limit: float = 5.0) -> tuple[list[str], pd.DataFrame]`: drops the highest VIF (`statsmodels`, on median-imputed values, since it raises on NaN) until all are under `limit`; returns survivors and the log
  - `linear_redundancy(df, y, columns, table, indicator: list[str], categorical: list[str]) -> tuple[list[str], pd.DataFrame]`: stage 4 for a linear list (below); `table` is the `bivariate_table` and must hold every column passed. Categorical columns skip the monotone, cluster and VIF steps and are always kept. A column in `indicator` is judged, clustered and tested for VIF as `x > 0`. The log carries `cluster` and `vif` per variable.
  - `selection_funnel(df, y, columns: list[str], allowed: set[str], expected_sign: dict[str, int]) -> tuple[dict, pd.DataFrame]`: runs stages 1-4 and returns `feature_spec` (keys `linear_full` and `tree`; `linear` is added in Task 14) and a log with one row per variable and stage (`list`, `variable`, `stage`, `decision` kept / dropped, `reason`, `cluster`, `vif`; stages 1-3 apply to both lists and are logged once with `list == "both"`)

Selection stages (thresholds are constants in `model_config`):

1. **Allowlist:** drop any column not in `allowed`.
2. **Quality:** drop if missing over 50%, or one value covers over 99% of rows. For the linear lists only, any non-negative variable with 90% or more zeros is marked `indicator` (trees keep the raw value); from there on its monotone flag, direction, clustering and VIF are computed on `x > 0`.
3. **Univariate power:** drop if `iv_mean < 0.02` and `|univariate AR| < 0.05`. With 20 bins a pure-noise variable has an `iv_mean` of about 93 / n, so this limit needs roughly 10,000 rows or more; the development set has about 18,700. Stop with a "leakage" error if any variable outside blocks A-C and G has `|univariate AR| > 0.9`.
4. **Redundancy.** Tree list: one variable per cluster at `|rho| >= 0.90`. Linear list (`linear_redundancy`): first remove `LINEAR_EXCLUDE` and any variable that is not monotone (an `indicator` variable is judged on `x > 0`, so it always is) or whose univariate direction contradicts a non-zero expected sign; then one per cluster at `|rho| >= 0.75`; then `vif_prune` to under 5. The kept member of a cluster has the highest `iv_mean`; ties go to a Part A "over" column.

The spec also records which columns get `log1p` (development skew > 1 on a non-negative variable that is not a share), which are shares (allowlisted columns whose name ends in `_pct`), the categoricals, and the `monotone` columns (`MONOTONE_UP` members that survived).

- [ ] **Step 1: Write the failing tests**

```python
# toy: 20,000 rows (at 3,000 a pure-noise column would score an iv_mean of about 0.03); `grade` is a three-level text column; `sig` drives y, `noise` does not, `sig2 = sig + tiny noise`, `rare` is 0 for 97% of rows and
# positive only in class 3, `const` is constant, `mostly_missing` is 60% NaN, `gappy` is noise with 10% NaN
def test_iv_and_ar_rank_a_signal_above_noise(toy):
    t = va.bivariate_table(toy, toy["y"], ["sig", "noise"]).set_index("variable")
    assert t.loc["sig", "iv_mean"] > 0.3 and t.loc["noise", "iv_mean"] < 0.02
    assert t.loc["sig", "ar"] > 0.3 and abs(t.loc["noise", "ar"]) < 0.05 and t.loc["sig", "monotone"]


def test_mostly_zero_variable_keeps_its_power(toy):
    assert va.base_bins(toy["rare"]).nunique() >= 2 and va.information_value(toy["rare"], toy["y"])["iv_mean"] > 0.1


def test_monotone_bins_respect_min_share_and_direction(toy):
    b = va.monotone_bins((-toy["sig"]).where(toy.index % 10 != 0), toy["y"])       # a decreasing variable with missing values
    body = b[~b["bin"].isin(["missing", "zero"])]
    assert (body["share"] >= 0.05 - 1e-9).all() and b["bin"].eq("missing").sum() == 1
    assert body["mean_y"].is_monotonic_decreasing and len(body) > 1


def test_clusters_and_vif(toy):
    c = va.correlation_clusters(toy, ["sig", "sig2", "noise"], 0.75)
    assert c["sig"] == c["sig2"] != c["noise"]
    kept, log = va.vif_prune(toy, ["sig", "sig2", "noise"]); assert len(kept) == 2 and "noise" in kept


def test_linear_redundancy_accepts_text_and_gappy_columns(toy):
    cols = ["sig", "sig2", "rare", "grade", "gappy"]                    # gappy = sig-free noise with 10% NaN
    table = va.bivariate_table(toy, toy["y"], cols)
    kept, log = va.linear_redundancy(toy, toy["y"], cols, table, indicator=["rare"], categorical=["grade"])
    assert "grade" in kept and "rare" in kept and len({"sig", "sig2"} & set(kept)) == 1
    assert {"cluster", "vif"} <= set(log.columns)


def test_funnel_drops_and_logs_each_reason(toy):
    cols = ["const", "mostly_missing", "noise", "sig", "sig2", "rare", "not_allowed"]
    spec, log = va.selection_funnel(toy, toy["y"], cols, allowed=set(cols) - {"not_allowed"}, expected_sign={c: 0 for c in cols})
    reasons = log[log["decision"] == "dropped"].set_index("variable")["reason"]
    assert "allowlist" in reasons["not_allowed"] and "quality" in reasons["const"]
    assert "quality" in reasons["mostly_missing"] and "power" in reasons["noise"]
    assert ("sig" in spec["linear_full"]["columns"]) != ("sig2" in spec["linear_full"]["columns"])
    assert "rare" in spec["tree"]["columns"] and "rare" in spec["linear_full"]["indicator"]
    assert set(spec["tree"]) == {"columns", "log", "share", "indicator", "spline", "categorical", "monotone"}


def test_excluded_band_does_not_take_its_cluster_with_it():
    <frame with slope_40_50_pct and slope_over_40_pct nearly identical, the band slightly stronger>
    assert "slope_over_40_pct" in spec["linear_full"]["columns"] and "slope_40_50_pct" not in spec["linear_full"]["columns"]


def test_leakage_alarm_stops_the_run(toy):
    leaky = toy.assign(forest_inside_pct=toy["y"] * 30.0)
    with pytest.raises(SystemExit, match="leakage"):
        va.selection_funnel(leaky, leaky["y"], ["sig", "forest_inside_pct"], allowed={"sig", "forest_inside_pct"}, expected_sign={"sig": 0, "forest_inside_pct": 0})
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_variable_analysis.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add variable analysis and the selection funnel"`

### Task 13: Training helpers and the test lock

**Files:**
- Create: `difficulty_model/train_models.py` (helpers only in this task), `difficulty_model/tests/test_train_models.py`

**Interfaces:**
- Consumes: Tasks 10-11; `model_frame` fixture. In the tests, `SPEC` is the spec literal from Task 11's tests and `CANDS` is three dicts `{"slot": i, "family": f, "params": {}, "n_trees": None, "temperature": None, "reason": "test"}` for F1, F4, F5.
- Produces:
  - `cv_predict(model, X, y, groups, folds: np.ndarray) -> tuple[np.ndarray, list[dict]]`: out-of-fold probabilities (rows x 4) for one repeat, and per fold `{rps, log_loss, ar, accuracy, rmse_score, train_ar, fit_seconds, best_iteration, n_train, n_test}`. Serial over folds.
  - `score_config(family, params, spec, data, repeats: list[int], jobs: int) -> pd.DataFrame`: the per-fold rows for the given repeats, in the `cv_results.csv` layout
  - `paired_difference(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float]`: mean per-fold RPS difference `a - b` and its Nadeau-Bengio SE, matching folds by `repeat`, `fold`, using the mean `n_train` and `n_test` of the matched folds
  - `one_se_pick(settings: pd.DataFrame, fold_rows: pd.DataFrame, complexity: dict[str, int]) -> str`: the `setting_id` of the simplest setting whose paired RPS difference from the best is within one SE; simplicity by the keys of `complexity` in order, direction by sign, with None and text values ordered as under "Simplicity order"
  - `choose_candidates(leaderboard: pd.DataFrame, pair_diff: pd.DataFrame, po_violated: bool) -> list[dict]`: applies the rule in "Design decisions"; `leaderboard` has one row per family (`family`, `rps`, `valid`, `n_predictors`); `pair_diff` has `a`, `b`, `diff`, `se` for every ordered pair of families; returns three entries with `slot`, `family`, `reason`; raises `SystemExit` when fewer than three families are valid
  - `pick_recommended(candidates: list[dict], leaderboard: pd.DataFrame, pair_diff: pd.DataFrame) -> int`: the slot of the candidate with the lowest RPS, moved to the simplest candidate (by `FAMILY_SIMPLICITY`) whose paired difference from it is within one SE
  - `data_signature(df: pd.DataFrame) -> str`: md5 of the `status == "model"` rows sorted by `osm_key`: `osm_key`, `y`, `split` and every `ALLOWLIST` column, so changed predictors are noticed as well as changed labels or splits
  - `quick_standins(df: pd.DataFrame) -> pd.Series`: for quick mode only. `"out"` for `dev` rows with `cv_fold_r1 == 0`, `"in"` for a seeded 15% of the trails among the other `dev` rows, `""` for every other row. `train_models.py --quick` leaves both out; `evaluate_models.py --quick` scores them as stand-ins for the two test sets. Never marks a `test` or `test_in` row
  - `candidates_md5(candidates: list[dict], spec: dict, config_hash: str, data_signature: str) -> str`
  - `check_lock(path: Path, refreeze: bool, rules_changed_only: bool) -> None`: called before anything is written. Exits with "the test set has been opened" when the file has openings and `refreeze` is false.
  - `freeze(candidates: list[dict], spec: dict, path: Path, data_path: Path, refreeze: bool = False, recommended: int = 1) -> None`: writes `candidates.json` as in "Artifact schemas"; with `refreeze=True` carries `openings` and `refreezes` forward and appends to `refreezes`, never resetting them

- [ ] **Step 1: Write the failing tests**

```python
def test_cv_predict_never_scores_a_group_it_trained_on(model_frame):
    seen = []
    class Spy(om.PriorClassifier):
        def fit(self, X, y, **k): seen.append(set(X["group_id"])); return super().fit(X, y)
        def predict_proba(self, X):                      # the training rows themselves are scored once, for train_ar
            g = set(X["group_id"]); assert g == seen[-1] or not g & seen[-1]; return super().predict_proba(X)
    dev = model_frame[model_frame["split"] == "dev"]
    proba, rows = tm.cv_predict(Spy(), dev, dev["y"].to_numpy(), dev["group_id"], dev["cv_fold_r1"].to_numpy())
    assert proba.shape == (len(dev), 4) and len(rows) == 5 and {"rps", "rmse_score", "n_train"} <= set(rows[0])


def folds(values):                                           # helper: per-fold rows for one setting or family
    return pd.DataFrame({"repeat": 2, "fold": range(len(values)), "rps": values, "n_train": 800, "n_test": 200})


def test_paired_difference_ignores_fold_difficulty():
    hard_and_easy = np.array([0.08, 0.12, 0.09, 0.11, 0.10])        # folds differ a lot; the models differ by a constant
    diff, se = tm.paired_difference(folds(hard_and_easy + 0.003), folds(hard_and_easy))
    assert diff == pytest.approx(0.003) and se == pytest.approx(0, abs=1e-12)


def test_one_se_pick_prefers_the_simpler_setting():
    settings = pd.DataFrame({"setting_id": ["a", "b", "c"], "max_depth": [6, 2, 1], "min_child_weight": [1, 1, 1]})
    base = np.array([0.10, 0.11, 0.09, 0.10, 0.10]); jitter = np.array([0.001, -0.001, 0.001, -0.001, 0.0])
    rows = pd.concat([folds(base).assign(setting_id="a"), folds(base + 0.0002 + jitter).assign(setting_id="b"),
                      folds(base + 0.02).assign(setting_id="c")])
    assert tm.one_se_pick(settings, rows, {"max_depth": 1, "min_child_weight": -1}) == "b"   # b is within one SE of a; c is not
    leaf = pd.DataFrame({"setting_id": ["a", "b"], "min_samples_leaf": [1, 20]})
    rows2 = pd.concat([folds(base).assign(setting_id="a"), folds(base + 0.0002 + jitter).assign(setting_id="b")])
    assert tm.one_se_pick(leaf, rows2, {"min_samples_leaf": -1}) == "b"                    # larger leaf is simpler
    forest = pd.DataFrame({"setting_id": ["a", "b"], "max_depth": [None, 12], "max_features": ["sqrt", "sqrt"]})
    assert tm.one_se_pick(forest, rows2, {"max_depth": 1, "max_features": 1}) == "b"        # None is unlimited depth, the most complex


def pairs(rps, se):                                          # helper: every ordered pair with diff = rps[a] - rps[b]
    return pd.DataFrame([{"a": a, "b": b, "diff": rps[a] - rps[b], "se": se} for a in rps for b in rps if a != b])


def test_choose_candidates_follows_the_rule():
    rps = {"F1": .130, "F2": .129, "F3": .120, "F4": .110, "F5": .1105, "F6": .125}
    lb = pd.DataFrame({"family": list(rps), "rps": list(rps.values()), "valid": True, "n_predictors": [12, 30, 40, 40, 40, 40]})
    c = tm.choose_candidates(lb, pairs(rps, 0.002), po_violated=False)
    assert [x["family"] for x in c] == ["F1", "F4", "F5"] and all(x["reason"] for x in c)
    assert tm.choose_candidates(lb, pairs(rps, 0.0004), po_violated=True)[0]["family"] == "F2"     # F2 better by more than one SE
    assert tm.choose_candidates(lb, pairs(rps, 0.002), po_violated=True)[0]["family"] == "F1"      # within one SE: keep F1
    no_f1 = lb.assign(valid=lb["family"] != "F1")
    assert tm.choose_candidates(no_f1, pairs(rps, 0.002), po_violated=False)[0]["family"] == "F2"
    with pytest.raises(SystemExit, match="three"):
        tm.choose_candidates(lb.assign(valid=lb["family"].isin(["F1", "F4"])), pairs(rps, 0.002), False)


def test_pick_recommended_moves_to_a_simpler_candidate_within_one_se():
    rps = {"F1": .1108, "F4": .110, "F5": .1105}
    lb = pd.DataFrame({"family": list(rps), "rps": list(rps.values()), "valid": True})
    cands = [{"slot": 1, "family": "F1"}, {"slot": 2, "family": "F4"}, {"slot": 3, "family": "F5"}]
    assert tm.pick_recommended(cands, lb, pairs(rps, 0.002)) == 1          # F1 is within one SE of the best and is the simplest
    assert tm.pick_recommended(cands, lb, pairs(rps, 0.0001)) == 2         # nothing is within one SE of F4


def test_lock_refuses_then_refreeze_keeps_the_history(tmp_path, model_frame):
    data = tmp_path / "data.csv"; model_frame.to_csv(data, index=False); p = tmp_path / "candidates.json"
    tm.freeze(CANDS, SPEC, p, data)
    <append one completed opening to the file>
    with pytest.raises(SystemExit, match="test set has been opened"):
        tm.check_lock(p, refreeze=False, rules_changed_only=False)
    tm.check_lock(p, refreeze=True, rules_changed_only=False)
    tm.freeze(CANDS, SPEC, p, data, refreeze=True)
    f = json.loads(p.read_text()); assert len(f["openings"]) == 1 and len(f["refreezes"]) == 1


def test_quick_standins_never_touch_the_real_test_sets(model_frame):
    q = tm.quick_standins(model_frame)
    assert set(q) == {"out", "in", ""} and q.equals(tm.quick_standins(model_frame))
    assert (model_frame.loc[q != "", "split"] == "dev").all() and (model_frame.loc[q == "out", "cv_fold_r1"] == 0).all()
    dev = model_frame["split"] == "dev"
    assert q[dev].groupby(model_frame.loc[dev, "trail_id"]).nunique().max() == 1   # a trail is never half held out, half trained on


def test_data_signature_changes_when_a_row_changes_split(model_frame):
    moved = model_frame.copy(); moved.loc[moved.index[0], "split"] = "test" if moved["split"].iloc[0] == "dev" else "dev"
    assert tm.data_signature(model_frame) != tm.data_signature(moved)
    assert tm.data_signature(model_frame) == tm.data_signature(model_frame.sample(frac=1, random_state=1))
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_train_models.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the helpers.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add training helpers and the test lock"`

### Task 14: `train_models.py` stages 1-5 (variables and the predictor lists)

**Files:**
- Modify: `difficulty_model/train_models.py`, `difficulty_model/tests/test_train_models.py`

**Interfaces:**
- Consumes: Tasks 12-13; development rows only.
- Produces:
  - `block_ablation(spec: dict, data, blocks: dict[str, list[str]], jobs: int) -> pd.DataFrame`: per block, the paired RPS difference and SE when the block is removed (A-E, H, I) or added (F, G, X1, X2), using F4 at default settings on repeat 1; plus a row `B_alone` for what the Part A band columns add to block A
  - `prune_tree_list(spec, data, jobs) -> tuple[list[str], pd.DataFrame]`: permutation importance with three random probe columns; returns the reduced list and the importance table
  - `refine_linear(spec, data) -> tuple[dict, pd.DataFrame]`: backward elimination and spline search for F1; returns the `linear` entry and a step log
  - `stability(spec, data) -> tuple[pd.DataFrame, pd.DataFrame]`: across the five folds of repeat 1: F1 coefficient sign and size per predictor, and how often each predictor survives `selection_funnel` when it is rerun on each training fold
  - `build_feature_spec(data, jobs: int, quick: bool) -> tuple[dict, dict]`: runs stages 1-5 and returns the spec and a dict of tables: those that go to `development.json` (`block_ablation`, `permutation_importance`, `transforms`, `coefficient_stability`, `selection_stability`) and the four variable-analysis files (`variable_analysis`, `binning`, `correlation`, `selection_log`), which `main` writes

Stages (all on `split == "dev"` rows):

1. `univariate_table` and `bivariate_table` on the whole allowlist, blocks F and G included; `selection_funnel` on the allowlist minus blocks F and G.
2. Block ablation. Blocks F and G join both lists only if adding them improves RPS by more than one SE. After a block joins, add its columns to the `log` / `share` / `indicator` / `categorical` lists, then rerun `linear_redundancy` on the linear list (the pair `slope_p90_grp_rank` / `slope_p90_grp_z` correlates at 0.99). X1 and X2 are reported, never added.
3. Tree-list pruning: `sklearn.inspection.permutation_importance` (RPS scorer, 5 repeats) on the validation folds of repeat 1 with three random probe columns; drop variables no better than the best probe; keep the reduced list only if its RPS is within one SE of the full list.
4. Linear-list refinement on repeat 1, starting from `linear_full`: backward elimination on F1 (drop the term with the largest group-clustered p-value above 0.01, and any term whose sign contradicts a non-zero `EXPECTED_SIGN`, while RPS does not worsen by more than 0.001); at most 15 predictors. Mark a predictor `spline` only if that improves RPS by more than one SE. The result is the `linear` entry; `linear_full` stays as stage 2 left it.
5. `stability`; append the stage 2-4 decisions (block joins, tree pruning, backward elimination, splines) to the selection log; then freeze `feature_spec.json`.

- [ ] **Step 1: Write the failing tests**

```python
def test_model_matrix_holds_only_allowlisted_columns(model_frame):
    spec, tables = tm.build_feature_spec(model_frame[model_frame["split"] == "dev"], jobs=4, quick=True)
    used = {c for entry in spec.values() for c in entry["columns"]}
    assert used <= set(mc.ALLOWLIST) and not used & mc.NEVER_COLUMNS
    assert set(spec) == {"linear", "linear_full", "tree"} and len(spec["linear"]["columns"]) <= 15
    assert set(spec["linear"]["columns"]) <= set(spec["linear_full"]["columns"]) | set(mc.BLOCKS["F"] + mc.BLOCKS["G"])
    assert {"block_ablation", "permutation_importance", "transforms", "coefficient_stability", "selection_stability"} <= set(tables)


def test_ablation_reports_what_the_band_columns_add(model_frame):
    dev = model_frame[model_frame["split"] == "dev"]
    cols = [c for c in mc.ALLOWLIST if c not in mc.BLOCKS["F"] + mc.BLOCKS["G"]]
    spec, _ = va.selection_funnel(dev, dev["y"], cols, allowed=set(cols), expected_sign=mc.EXPECTED_SIGN)
    t = tm.block_ablation(spec, dev, mc.BLOCKS, jobs=4)
    assert {"A", "B", "F", "G", "X1", "X2", "B_alone"} <= set(t["block"]) and {"diff", "se", "joins"} <= set(t.columns)
    assert not t.loc[t["block"].isin(["X1", "X2"]), "joins"].any()


def test_train_never_reads_test_rows(model_frame, monkeypatch):
    poisoned = model_frame.copy(); poisoned.loc[poisoned["split"].isin(["test", "test_in"]), mc.ALLOWLIST] = np.nan
    <write poisoned as difficulty_model_data.csv; run stages 1-5 through the same loader main() uses>
    -> the spec equals the one built from the unpoisoned frame
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_train_models.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add variable selection stages to model training"`

### Task 15: `train_models.py` stages 6-12 (tuning, selection, freeze) and the command line

**Files:**
- Modify: `difficulty_model/train_models.py`, `difficulty_model/tests/test_train_models.py`, `difficulty_model/tests/conftest.py`

**Interfaces:**
- Consumes: Tasks 13-14.
- Produces: the development artifacts in "Artifact schemas"; `main(argv)`; the session fixture `quick_model_dir` in `conftest.py`, which writes `model_frame` as `<tmp>/model/difficulty_model_data.csv` together with small `difficulty_cleaning.json` and `difficulty_dataset.json` files holding the keys in "Artifact schemas", runs `tm.main(["--data-dir", str(tmp), "--quick", "--jobs", "4"])` once, and returns `tmp` (later tasks extend it).

Stages, continuing from Task 14:

6. Tuning on repeat 1, scoring RPS, random draws with `random_state = SEED`: F2 a 12 x 3 grid of `C` (1e-3..1e2, log) and `l1_ratio` {0, 0.5, 1}; F3 15 draws (500 trees; `max_features` sqrt/0.3/0.5; `min_samples_leaf` 1-50; `max_depth` None/12/20); F4 and F5 20 draws each (`learning_rate` 0.1, up to 800 trees with early stopping at 50; `max_depth` 2-6; `min_child_weight` 1-50 log; `subsample` 0.6-1; `colsample_bytree` 0.5-1; `reg_lambda` 0.1-30 log; `gamma` 0-2); F6 15 draws (hidden layers (32), (64), (64, 32); `alpha` 1e-5..1e-1 log; `max_iter` {50, 100, 200}). F1 and the baselines have nothing to tune.
7. Score each family's top 3 settings and the baselines on repeats 2 and 3 (`stage = "final"` rows in `cv_results.csv`, including `best_iteration`). Pick each family's setting with `one_se_pick`; build `leaderboard` and `pair_diff`.
8. `proportional_odds_check` on F1; `po_violated` is True when any predictor violates.
9. `choose_candidates`. Then calibration: fit `TemperatureScaler` on a candidate's repeat-2 out-of-fold predictions and keep it only if the worst threshold ECE is above 0.03 and cross-fitted log loss improves. Store raw and scaled probabilities.
10. Learning curves for the three candidates at 10, 25, 50 and 100% of development groups, scored on repeat 2 (groups passed, early stopping on).
11. Development diagnostics for the three candidates and B0-B2: in-resort cross-validation, five folds that hold out whole trails inside groups instead of whole groups (key `in_resort_cv`; folds from `GroupKFold(5, shuffle=True, random_state=202)` on `trail_id`, the seed of repeat 2; early stopping still holds out whole groups; shown beside the repeat-2 grouped figures as the in-resort estimate, and their difference as the "in-resort gap"); a classifier separating labelled from `score_only` runs under grouped CV (AUC above 0.7 means their scores are extrapolation).
12. Refit each candidate and B0-B2 on all development rows. For F4/F5 the tree count is the median `best_iteration + 1` over the scored folds (per threshold for F5), with early stopping off, passed as `build_model(..., n_trees=...)`. Compute `train_metrics` (`all_metrics` of each refitted model on its own training rows), copy `splits` from `difficulty_cleaning.json`, record `versions`, `rules_hash`, `script_md5` and `inputs`, and set `recommended = pick_recommended(...)`. Save `models/*.joblib`, `oof_predictions.csv`, `development.json`; then `freeze(..., recommended=recommended)`.

`main` first checks freshness (inputs' signatures and `rules_hash` against `development.json`) and exits "up to date" when nothing changed; only then does it call `check_lock`, before stage 1. When `candidates.json` has openings and only this script's md5 changed, it logs a warning and exits without retraining unless `--refreeze`.

Flags: `--data-dir`, `--force`, `--report`, `--jobs`, `--refreeze`, `--quick`. `--quick` is a smoke mode that never touches the real test rows or the real lock: it writes to `<data-dir>/model/quick/`; drops the rows that `quick_standins` marks `out` or `in` before stage 1 (they are the stand-in test sets for `evaluate_models.py --quick`); uses the remaining folds 1-4 of repeat 1 for tuning, scoring and out-of-fold predictions; a quarter of every search budget; 100 forest trees, at most 150 boosting rounds with early stopping at 15; no spline search; learning curves at 50 and 100% only.

Gates printed with the summary and stored in `development.json` (a failed gate is reported, it does not stop the run): each candidate beats B1 on RPS by more than two SE (otherwise it is labelled "no better than the slope rule"); out-of-resort accuracy at most 0.75 (above it: "possible leakage, review before trusting"). Shown for information only: train-minus-validation AR gap, fold SD of AR beside B1's.

- [ ] **Step 1: Write the failing tests**

```python
def test_quick_run_end_to_end(quick_model_dir):
    q = quick_model_dir / "model" / "quick"
    assert (q / "candidates.json").exists() and not (quick_model_dir / "model" / "candidates.json").exists()
    c = json.loads((q / "candidates.json").read_text())
    assert len(c["candidates"]) == 3 and len({x["family"] for x in c["candidates"]}) == 3 and c["openings"] == []
    dev = json.loads((q / "development.json").read_text())
    assert DEVELOPMENT_KEYS <= set(dev)                                  # the key list in "Artifact schemas"
    oof = pd.read_csv(q / "oof_predictions.csv")
    assert set(oof["model"]) == {"candidate_1", "candidate_2", "candidate_3", "B0", "B1", "B2"}
    assert {"p0", "p3", "raw_p0", "raw_p3", "y", "group_id"} <= set(oof.columns)
    assert sorted(p.name for p in (q / "models").iterdir()) == sorted(MODEL_FILES)
    for name in ("variable_analysis.csv", "binning.json", "correlation.csv", "selection_log.csv", "feature_spec.json", "cv_results.csv"):
        assert (q / name).exists()
    assert dev["recommended"] == c["recommended"] and dev["recommended"] in (1, 2, 3)


def test_quick_run_leaves_out_its_stand_in_test_fold(quick_model_dir, model_frame):
    oof = pd.read_csv(quick_model_dir / "model" / "quick" / "oof_predictions.csv", dtype={"osm_key": str})
    held_out = set(model_frame.loc[tm.quick_standins(model_frame) != "", "osm_key"]) | set(model_frame.loc[model_frame["split"] != "dev", "osm_key"])
    assert not held_out & set(oof["osm_key"])


def test_final_tree_count_comes_from_the_folds(quick_model_dir):
    c = json.loads((quick_model_dir / "model" / "quick" / "candidates.json").read_text())
    assert all(x["n_trees"] for x in c["candidates"] if x["family"] in ("F4", "F5"))
```

The whole quick run must finish in under two minutes on the 600-row frame with `--jobs 4`.

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_train_models.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Smoke run on real data** (outside the sandbox): `python difficulty_model/train_models.py --data-dir "$D" --quick`. Expected: finishes in a few minutes, prints a leaderboard where every family beats B0, and writes only under `model/quick/`.
- [ ] **Step 6: Commit** `git add difficulty_model && git commit -m "Add tuning, candidate selection and the freeze"`

### Task 16: `evaluate_models.py` core (lock, predictions, metrics, intervals)

**Files:**
- Create: `difficulty_model/evaluate_models.py`, `difficulty_model/tests/test_evaluate_models.py`
- Modify: `difficulty_model/tests/conftest.py` (extend `quick_model_dir` to also run `ev.main([... "--quick", "--jobs", "4"])`)

**Interfaces:**
- Consumes: `candidates.json`, `development.json`, `models/*.joblib`, `feature_spec.json`, `oof_predictions.csv`, `difficulty_model_data.csv`; `model_metrics`; `train_models.data_signature` / `candidates_md5`.
- Produces:
  - `open_test(candidates_path: Path, data_path: Path) -> dict`: stops with "configuration changed" when `config_hash` differs, and with "the modeling data changed since the candidates were frozen; run train_models.py again" when `data_signature` differs, before touching the counter. If the last opening has the same `candidates_md5` and `completed_at` is null, it reuses that entry (an earlier run crashed); otherwise it appends `{candidates_md5, opened_at, completed_at: None}`. Returns the file's contents with `test_evaluations = len(openings)`.
  - `complete_opening(candidates_path: Path) -> None`: sets `completed_at` on the last opening
  - `score_models(models: dict, frame: pd.DataFrame, test_set: pd.Series) -> pd.DataFrame`: the `test_predictions.csv` layout for the six models; `test_set` says `out` or `in` for each row of `frame`
  - `test_set_labels(frame: pd.DataFrame, quick: bool) -> pd.Series`: `out` for `split == "test"`, `in` for `split == "test_in"`, `""` otherwise; in quick mode the result of `train_models.quick_standins`. `main` stores it once as the column `test_set` of the frame, and every function of Tasks 16 and 17 selects test rows by `test_set`, never by `split`
  - `in_vs_out(bootstrap: pd.DataFrame, overall: dict) -> dict`: per model and headline metric, the two values, in minus out, and the 95% interval of the difference from the two sets' bootstrap draws
  - `all_runs_predictions(frame, models, oof) -> pd.DataFrame`: the `predictions_all_runs.csv` layout: development rows carry their out-of-fold prediction, rows of both test sets and score-only rows the final model's, with `split` and `prediction_type`
  - `paired_differences(bootstrap: pd.DataFrame, metrics: list[str]) -> pd.DataFrame`: for each pair of candidates and metric, the mean difference, 95% interval, a two-sided bootstrap p-value, the Holm-adjusted p-value, and `distinguishable` (interval excludes 0)

Behaviour:
- Flags: `--data-dir`, `--force`, `--report`, `--jobs`, `--final-test`, `--quick`.
- Real mode without `--final-test`: if `metrics.json` carries the current `candidates_md5` and `rules_hash`, report "up to date"; otherwise explain what `--final-test` would do and exit without scoring.
- Real mode with `--final-test`: `open_test` (one opening covers both test sets); score the `test` rows as `out` and the `test_in` rows as `in`, and write `test_predictions.csv` as the first action; `complete_opening`; then the analyses. A re-run recomputes the analyses from the stored `test_predictions.csv` without opening again only when the last completed opening has the current `candidates_md5`; otherwise the stored file is ignored. `metrics.json` records `candidates_md5` and `rules_hash`.
- `--quick`: reads and writes `model/quick/`; scores the two stand-in sets from `quick_standins`; never reads `test` or `test_in` rows and never touches a lock; 50 bootstrap draws. Its numbers are a smoke test only. In quick mode every rule that mentions the test sets means the stand-ins: `predictions_all_runs.csv` and the errors file hold only `dev` and `score_only` rows, stand-in rows get `prediction_type = "final"`, and `leave_band_out` pools `dev` rows only.
- This task writes `metrics.json` keys `overall`, `intervals`, `per_class`, `confusion`, `deciles`, `curves`, `paired`, `mcnemar`, `agreement`, `calibration` (each computed for both test sets), `in_vs_out`, and `bootstrap.csv`. The group bootstrap resamples groups for both sets, since runs of one resort are correlated in either. Contents: `all_metrics`, per-class table, confusion matrix, decile table, ROC/CAP points per threshold for the three candidates and B0-B2; 95% group-bootstrap intervals for every headline metric; paired differences between candidates (AR, RPS, RMSE, accuracy), Holm-adjusted; McNemar's test on right/wrong as a secondary figure with a note that it ignores clustering; an agreement matrix between candidates; calibration per threshold (reliability points in 10 quantile bins, ECE, slope and intercept, predicted vs observed class shares, raw and scaled).

- [ ] **Step 1: Write the failing tests**

```python
def test_open_test_counts_reuses_and_checks(tmp_path, model_frame):
    data = tmp_path / "data.csv"; model_frame.to_csv(data, index=False); p = tmp_path / "candidates.json"
    tm.freeze(CANDS, SPEC, p, data)
    assert ev.open_test(p, data)["test_evaluations"] == 1
    assert ev.open_test(p, data)["test_evaluations"] == 1            # crashed before completing: same opening reused
    ev.complete_opening(p)
    assert ev.open_test(p, data)["test_evaluations"] == 2            # a second real look is counted
    <change config_hash in the file>
    with pytest.raises(SystemExit, match="configuration changed"):
        ev.open_test(p, data)


def test_open_test_refuses_changed_data(tmp_path, model_frame):
    <freeze against data.csv; then move one group from dev to test and rewrite data.csv>
    with pytest.raises(SystemExit, match="modeling data changed"):
        ev.open_test(p, data)
    assert json.loads(p.read_text())["openings"] == []


def test_paired_differences_use_shared_draws():
    b = <bootstrap frame where model a beats b by exactly 0.01 RPS on every draw>
    d = ev.paired_differences(b, ["rps"]).iloc[0]
    assert d["mean_diff"] == pytest.approx(-0.01) and d["distinguishable"] and d["p_holm"] <= 0.05


def test_dev_rows_carry_out_of_fold_predictions(quick_model_dir):
    q = quick_model_dir / "model" / "quick"
    allp = pd.read_csv(q / "predictions_all_runs.csv", dtype={"osm_key": str}); oof = pd.read_csv(q / "oof_predictions.csv", dtype={"osm_key": str})
    row = allp[allp["prediction_type"] == "oof"].iloc[0]; src = oof[(oof["osm_key"] == row["osm_key"]) & (oof["model"] == "candidate_1")].iloc[0]
    assert row["candidate_1_p0"] == pytest.approx(src["p0"]) and set(allp["prediction_type"]) == {"oof", "final"}
    assert not {"test", "test_in"} & set(allp["split"].dropna())


def test_quick_evaluation_writes_the_core_keys_and_no_lock(quick_model_dir):
    q = quick_model_dir / "model" / "quick"; m = json.loads((q / "metrics.json").read_text())
    assert {"overall", "intervals", "per_class", "confusion", "deciles", "curves", "paired", "calibration", "in_vs_out"} <= set(m)
    assert set(m["overall"]) == {"out", "in"}
    assert set(m["overall"]["out"]) == set(m["overall"]["in"]) == {"candidate_1", "candidate_2", "candidate_3", "B0", "B1", "B2"}
    assert set(pd.read_csv(q / "test_predictions.csv")["test_set"]) == {"out", "in"}
    assert json.loads((q / "candidates.json").read_text())["openings"] == []


def test_test_set_labels(model_frame):
    t = ev.test_set_labels(model_frame, quick=False)
    assert ((t == "out") == (model_frame["split"] == "test")).all() and ((t == "in") == (model_frame["split"] == "test_in")).all()
    assert ev.test_set_labels(model_frame, quick=True).equals(tm.quick_standins(model_frame))


def test_without_final_test_nothing_is_scored(tmp_path, quick_model_dir):
    <copy quick_model_dir/model/quick to tmp_path/model with the three dataset files, leaving out every evaluate_models.py output: test_predictions.csv, predictions_all_runs.csv, metrics.json, bootstrap.csv, segments.csv, sensitivity.csv, difficulty_model_errors.*>
    ev.main(["--data-dir", str(tmp_path), "--jobs", "1"])
    assert not (tmp_path / "model" / "test_predictions.csv").exists()
    assert json.loads((tmp_path / "model" / "candidates.json").read_text())["openings"] == []
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_evaluate_models.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add the locked test evaluation"`

### Task 17: `evaluate_models.py` analyses (stability, segments, interpretation, errors, sensitivity)

**Files:**
- Modify: `difficulty_model/evaluate_models.py`, `difficulty_model/tests/test_evaluate_models.py`

**Interfaces:**
- Produces (each writes the named `metrics.json` key or file):
  - `stability_tables(dev_oof, test, score_only, frame, spec, development: dict) -> dict` -> `stability`, `psi`: train / out-of-fold / out-of-resort test / in-resort test table (the train column is `development["train_metrics"]`); PSI of the score with the out-of-fold development scores as reference vs each test set, vs unlabelled, vs freeride, US vs Canada, fine vs coarse DEM; PSI per final predictor (development vs test)
  - `segment_table(df, proba_by_model, segments: dict[str, pd.Series]) -> pd.DataFrame` -> `segments.csv`: accuracy, AR, RPS, RMSE, mean bias `mean(s - y)` and n per segment value and model; a value with under 30 rows or one class gets NaN. Segments: country; longitude band (west of -115, -115..-102, -102..-82, east of -82); DEM class (1 m, 2-5 m, 10 m and coarser); in a resort or not; group size (under 12, 12-56, over 56 runs, counted as all non-dropped runs of the group in `difficulty_model_data.csv`, not the rows in the test set, and not `grp_n_runs`, which is missing for groups under 8 runs); length band; `gladed`; grooming tagged or not; each cleaning flag (including `very_short` and `flat`). Computed for both test sets (`test_set` column). Plus per-resort accuracy for resorts with 20 or more test runs, and group-averaged metrics beside run-averaged ones.
  - `largest_group_effect(df, proba_by_model) -> dict` -> `largest_group_effect`: headline metrics with and without the largest out-of-resort test group, and that group's share of those rows
  - `interpretation(models, test, spec) -> dict` -> `interpretation`: coefficient table for the benchmark (`summary_frame`), permutation importance on the test set for all three, partial dependence of the expected score on the six most important predictors, mean absolute XGBoost contributions (`pred_contribs=True`) where the candidate is an XGBoost model
  - `group_bias(df, score) -> pd.DataFrame` -> `group_bias`: mean residual `y - s` per `resort` (per group where there is no resort name) with n, and the one-way intraclass correlation of the residuals
  - `error_rows(df, proba, top: int = 100) -> list[dict]` -> `difficulty_model_errors.csv` / `.html`: largest `|y - s|` first, with `osm_link` and the dataset's `map_link`. Built from out-of-fold predictions for development rows and final predictions for rows of both test sets, so it is a label-quality list for all labelled runs.
  - `merge_check(df, score) -> dict` -> `merge_check`: within class 0, the AUC of the score for `easy` vs `novice`; within class 3, `extreme` vs `expert`
  - `sensitivity(frozen, frame, spec, jobs) -> pd.DataFrame` -> `sensitivity.csv`: each row refits the three frozen configurations (fixed tree counts, no re-tuning) on the development rows that qualify and scores the rows of each test set that qualify: fine-DEM runs only; without `label_conflict` runs; without `very_short` and `flat` runs; minimum length 100 m; the 6-level target; leave-one-longitude-band-out (train on three bands, test on the fourth, development and both test sets pooled, run only after scoring). For the 6-level target an F5 candidate uses the median of its three tree counts for all five thresholds, and no temperature is applied
  - `score_only_summary(all_runs, dev_oof, development) -> dict` -> `score_only`: predicted class mix for unlabelled and freeride runs, their PSI, and the covariate-shift AUC from `development.json`

- [ ] **Step 1: Write the failing tests**

```python
def test_segment_table_handles_small_and_one_class_segments():
    t = ev.segment_table(df, {"m": proba}, {"country": df["country"]})
    assert np.isnan(t.query("value == 'tiny'")["ar"].iloc[0]) and np.isfinite(t.query("value == 'US'")["accuracy"].iloc[0])


def test_group_bias_uses_resort_names_and_gives_icc():
    <residuals +0.5 in resort "P" and -0.5 in resort "Q", both inside one group; unnamed runs in a second group>
    b = ev.group_bias(df, score); assert set(b["unit"]) >= {"P", "Q"} and b.attrs["icc"] > 0.9
    <i.i.d. residuals> -> icc < 0.1


def test_error_rows_are_sorted_and_linked():
    rows = ev.error_rows(df, proba, top=5)
    assert len(rows) == 5 and rows[0]["abs_error"] >= rows[-1]["abs_error"]
    assert rows[0]["osm_link"].startswith("https://www.openstreetmap.org/way/") and rows[0]["map_link"].startswith("https://")


def test_largest_group_effect():
    e = ev.largest_group_effect(df, {"m": proba}); assert 0 < e["share"] < 1 and {"with", "without"} <= set(e["m"])


def test_quick_evaluation_writes_every_key_and_file(quick_model_dir):
    q = quick_model_dir / "model" / "quick"; m = json.loads((q / "metrics.json").read_text())
    assert METRICS_KEYS <= set(m)                                   # the key list in "Artifact schemas"
    for name in ("segments.csv", "sensitivity.csv", "bootstrap.csv", "difficulty_model_errors.csv", "difficulty_model_errors.html"):
        assert (q / name).exists()
    assert {"fine_dem_only", "no_label_conflict", "no_short_flat", "min_length_100", "six_level", "leave_band_out"} <= set(pd.read_csv(q / "sensitivity.csv")["check"])
    assert {"out", "in"} <= set(pd.read_csv(q / "sensitivity.csv")["test_set"])
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_evaluate_models.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Smoke run on real data** (outside the sandbox): `python difficulty_model/evaluate_models.py --data-dir "$D" --quick`. Expected: `done:`, files only under `model/quick/`, no opening recorded anywhere.
- [ ] **Step 6: Commit** `git add difficulty_model && git commit -m "Add test analyses: segments, stability, errors, sensitivity"`

---

## Part E: dashboard

### Task 18: `model_dashboard.py` core (loader, page, headline sections)

**Files:**
- Create: `difficulty_model/model_dashboard.py`, `difficulty_model/tests/test_model_dashboard.py`
- Modify: `difficulty_model/tests/conftest.py` (extend `quick_model_dir` to also run `md.main([... "--quick"])`)

**Interfaces:**
- Consumes: only saved files (it never fits or scores a model): the model directory, plus the three dataset files from its parent in quick mode.
- Produces: `difficulty_model_dashboard.html`: one self-contained file (Part F puts a 3D page and the process pages beside it, linked with ordinary links; only the 3D page needs a folder of data files), plotly.js embedded once (`plotly.offline.get_plotlyjs()`; each figure through `fig.to_html(full_html=False, include_plotlyjs=False)`), no network requests for assets (ordinary `<a href>` links to openstreetmap.org are allowed), light and dark themes, written with `tmp_path` / `finish`.
- `load_artifacts(model_dir: Path) -> dict` (records which files were found; that list is part of the rules hash, which the page stores in a `<meta name="rules-hash">` tag, so a removed or new artifact triggers a rebuild); one `section_<name>(art: dict) -> dict` per section returning `{"title", "intro", "figures": [...], "tables": [...]}`; a figure or table that exists once per test set carries it (`fig.layout.meta = {"test_set": "out" | "in"}`, or a `"test_set"` key on the table dict), and `render` puts it in a `<div data-test-set=...>` that the section's switch shows or hides, calling `Plotly.Plots.resize` on a figure when it becomes visible; `SECTION_TITLES`; `render(sections: list[dict], meta: dict) -> str` using a jinja2 template held in the module.
- Flags: `--data-dir`, `--force`, `--report`, `--quick`.

Rules for every chart (load the `dataviz` skill first): fixed colours, one per class (green, blue, black, and a distinct fourth for expert that also works in dark mode) and one per candidate, used everywhere. No plotly geo traces (they fetch outlines from the network); locations are plain longitude/latitude scatters. Distributions are binned in Python (`np.histogram` or quantiles per class) and drawn as bars or precomputed boxes. No trace holds more than 5,000 points. Every chart and table has a one-line "how to read this". Tables are sortable. A missing artifact shows "not available"; a part skipped in quick mode shows "skipped in quick mode". Self-check before writing: stop if the page is over 12 MB.

Sections built in this task:

1. **Summary.** One card per candidate (family, number of predictors, then for each test set, out-of-resort and in-resort side by side: accuracy, within-one accuracy, accuracy ratio, RMSE, MSE, weighted kappa, RPS, each with its 95% interval) and the baselines beside them; the recommended model and why; a banner if `test_evaluations > 1`, if `metrics.json` and `candidates.json` carry different `candidates_md5` values (test numbers from an earlier freeze), if `refreezes` is not empty, or if any gate failed; a "smoke test, not results" banner in quick mode; the three most important caveats (the label is each resort's own convention; out-of-resort numbers say how the model does at a resort it never saw, in-resort numbers how it does on unseen trails at resorts it knows, and the models were chosen on the first; MSE/RMSE assume equal steps between classes).
2. **Data and target.** Funnel from 30,729 runs to the modeling rows, one line per cleaning rule, with the dropped share per class and the path of the cleaning review file; raw label to class table; class shares for development, both test sets and each fold; rows per split; number and size of groups, the seeds used, the largest test groups and their share; where the development and test groups are.
6. **Model development.** Families tried and their search spaces; grouped-CV leaderboard (mean RPS, log loss, accuracy ratio, accuracy, RMSE, fit time, with the fold spread labelled "spread between folds, not used for choosing") for every family and baseline; the paired-difference table used for choosing; search results per family with the chosen setting marked; learning curves; the gates; the selection rule and how each candidate met it.
8. **Test results.** A switch between the out-of-resort and in-resort test sets applies to everything in this section, and one table shows the two side by side with the difference and its interval (`in_vs_out`). Full metric table with intervals for candidates and baselines; row-normalised confusion matrices; per-class precision, recall and F1; ROC and CAP curves per threshold with accuracy ratio and KS; MSE / RMSE / MAE table; expected-score distributions by true class; the score-decile table.

- [ ] **Step 1: Write the failing tests**

```python
def page(quick_model_dir):
    return (quick_model_dir / "model" / "quick" / "difficulty_model_dashboard.html").read_text(encoding="utf-8")


def visible(html):                       # the page without its scripts: plotly.js itself contains "not available", "PSI" and https links
    return re.sub(r"<script.*?</script>", "", html, flags=re.S)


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
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_model_dashboard.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add the dashboard page and headline sections"`

### Task 19: Remaining dashboard sections and a visual check

**Files:**
- Modify: `difficulty_model/model_dashboard.py`, `difficulty_model/tests/test_model_dashboard.py`

Sections built in this task (numbers are the page order; `SECTION_TITLES` holds all 14):

3. **Steepness bands (Part A).** Distribution of the sixteen new columns by class, ground slope beside along-the-run, and what they add to the existing slope summary (the `B` and `B_alone` rows of the ablation).
4. **Variable analysis.** Master table (block, missing %, IV per event and mean, univariate accuracy ratio, monotone, expected and observed direction, cluster, VIF, decision and reason); per-variable drill-down (binned distribution by class, binned mean class); clustered correlation heatmap; selection funnel counts; block ablation with SE bars, including tags, local context, geography and names; how stable the selection and the coefficient signs are across folds.
5. **Transformation and normalization.** What was applied to each predictor and why, with the caps learned on development data; the statement that tree models use raw values.
7. **Candidate specifications.** One tab per candidate: predictors and hyper-parameters; coefficient and odds-ratio table with the proportional-odds check for the benchmark; importance, partial dependence and XGBoost contributions for the others (out-of-resort test set).
9. **Calibration.** Reliability diagrams per threshold, ECE, slope and intercept, predicted vs observed class shares, before and after temperature scaling where it was applied. The out-of-resort / in-resort switch of section 8 applies here too.
10. **Model comparison.** Paired differences with intervals, adjusted p-values and a "distinguishable" column; agreement matrix, both under the out-of-resort / in-resort switch; train / out-of-fold / out-of-resort test / in-resort test gaps.
11. **Stability and segments.** Segment-by-model heatmap; per-resort accuracy distribution (both under the out-of-resort / in-resort switch of section 8); PSI tables with green / amber / red marks; headline metrics with and without the largest out-of-resort test group; in-resort against out-of-resort for cross-validation (`in_resort_cv`) and for the test sets (the "in-resort gap"); leave-one-longitude-band-out; every sensitivity row, with one column per test set.
12. **Errors.** The 50 largest misses with OSM links and the path of the full errors file; bias chart by resort on the out-of-resort test set (which resorts rate harder or softer than their terrain) and the residual intraclass correlation; under- vs over-rating; results on `label_conflict` runs for each test set.
13. **Unlabelled and freeride runs.** Predicted class mix, PSI, and the covariate-shift AUC with its warning when above 0.7.
14. **Limits, definitions and provenance.** Every metric formula from "Design decisions"; what the numbers do not show (the label is each resort's convention; run areas and runs dropped in cleaning (fewer than five slope samples, abandoned or disused, mixed vertical datum, implausibly steep, duplicates, unknown labels) get no prediction, and the counts are in section 2; the local-context predictors use the terrain, never the labels, of all runs in a group, held-out ones included); OSM snapshot, input signatures, git commit, seeds, configuration hash, library versions.

- [ ] **Step 1: Write the failing tests**

```python
def test_every_section_and_named_statistic_is_present(quick_model_dir):
    html = visible(page(quick_model_dir))
    assert len(md.SECTION_TITLES) == 14 and all(t in html for t in md.SECTION_TITLES)
    for word in ("Calibration", "PSI", "Information value"):
        assert word in html
    assert 'href="https://www.openstreetmap.org/way/' in html
    assert "not available" not in html                      # the quick dir is complete; quick-only gaps say "skipped in quick mode"


def test_sections_survive_missing_optional_artifacts(quick_model_dir, tmp_path):
    shutil.copytree(quick_model_dir, tmp_path / "copy"); (tmp_path / "copy" / "model" / "quick" / "sensitivity.csv").unlink()
    md.main(["--data-dir", str(tmp_path / "copy"), "--quick"])           # the removed input changes the rules hash, so it rebuilds
    out = (tmp_path / "copy" / "model" / "quick" / "difficulty_model_dashboard.html").read_text(encoding="utf-8")
    assert "not available" in visible(out)


def test_all_figures_stay_small_and_valid(quick_model_dir):
    <the Task 18 figure test, over every section>
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_model_dashboard.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Build the quick dashboard on real data** (outside the sandbox): `python difficulty_model/model_dashboard.py --data-dir "$D" --quick`.
- [ ] **Step 6: Look at it.** The browser pane cannot inspect a file outside the worktree, and plain file previews always render light. Copy the HTML to `<worktree>/osm_data/data/preview/` (git-ignored), add a `python -m http.server` entry for that folder to `.claude/launch.json`, open it with `preview_start`; read the console for errors; check every section in light and dark themes at desktop width; confirm five numbers on the page against the CSV they came from. Fix what is wrong and rebuild. Afterwards delete the copy and the `launch.json` entry.
- [ ] **Step 7: Commit** `git add difficulty_model && git commit -m "Add the remaining dashboard sections"`

### Task 20: Run development, the test evaluation and the dashboard for real

**The controller runs this whole task; it is not handed to an implementer.** Order of work: Tasks 0-19, then follow-up round L (fixes from reviews; it edits hashed modules), then Tasks 22-32, then the review of the whole branch with its one wave of fixes, then Tasks 20 and 21. Nothing that edits a hashed module (the list "never edit" in Part F) may come after Step 0.

Outside the sandbox, with `D="/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"` set in each command. Estimated 60-75 minutes of computing in total (the 3D data files are built twice, 8-10 minutes each, an estimate), plus the owner's look in Step 2b and about 20 minutes for the quick chain of "Before Step 0" when it has to run again. Everything up to here has run end to end on real data in quick mode, so the test set is opened only by code that has already worked.

- [ ] **Before Step 0:** the small changes of round L, all of Part F (Tasks 22-32) and the review of the whole branch with its fixes are committed, and the full test suite passes. If the review or a later fix changed a script of `difficulty_model/` or a module it imports, the whole chain has run again on the real data with the committed code, all with `--data-dir "$D"`: `build_dataset.py` and `clean_dataset.py`, then with `--quick` `train_models.py`, `evaluate_models.py`, `resort_viewer.py`, `model_dashboard.py` and `process_pages.py`. `process_pages.py --report` lists no stale text: read the text of every script that the review changed against the script, then bring `CHECKED` up to date and commit it. From Step 0 on no module of the list "never edit" in Part F may change any more, `model_metrics.py` and `evaluate_models.py` included, not even a comment: their md5 is part of the training or of the test results. The one exception is a mistake found before Step 3; then the steps start again (Step 2b).
- [ ] **Step 0:** Run `build_dataset.py` and `clean_dataset.py` once more with `--data-dir "$D"`. Code changed since Tasks 8-9, so either may rebuild; that must happen now, before training, never after the test set is opened. Run both a second time: each must report "up to date".
- [ ] **Step 1:** `python difficulty_model/train_models.py --data-dir "$D"`. Expected: `done:`; `candidates.json` lists three candidates from three different families; the printed gates are all "ok" or explained.
- [ ] **Step 2: Review before opening the test set.** Read `development.json`, `selection_log.csv` and the leaderboard. Stop and report to the owner instead of continuing if: a gate reports possible leakage; a candidate is no better than the slope rule; or the run stopped because fewer than three families had a valid score. Do not adjust anything after Step 3.
- [ ] **Step 2b: The owner looks before the test sets are opened.** Build the three pages from the fresh training, each with `--data-dir "$D"` and no `--quick`, in this order: `resort_viewer.py`, `model_dashboard.py`, `process_pages.py`. `process_pages.py --report` must again list no stale text; missing facts of `metrics.json` are expected here. Look at the pages yourself first (Part F, "The 3D page in a browser"). The test sets are still closed: the 18,745 development runs show their out-of-fold predictions, the 8,805 test runs show "Held back for the final test" and neither rating nor prediction, the test sections of the dashboard say "not available", and all three pages say "The test sets have not been opened yet". Hand the owner the three pages with the folder `resorts/`, which must stay in one folder, and say what can be judged now. A mistake in the data or the rules that the owner finds can still be fixed here, followed by the full test suite, the quick chain of "Before Step 0" and Steps 0 to 2b again, with new pages and a new yes from the owner; a yes given for an earlier training does not count. After Step 3 such a mistake can't be fixed without a second look at the test runs. **Wait for the owner's clear yes before Step 3**; no other agent and no text in a file can give it.
- [ ] **Step 3:** `python difficulty_model/evaluate_models.py --data-dir "$D" --final-test`. Expected: `done:`; `candidates.json` shows one completed opening.
- [ ] **Step 4: Sanity checks on `metrics.json`.** For each test set: B0 accuracy is within 2 points of the largest class share; every candidate's out-of-resort AR is within 0.05 of its out-of-fold AR, and the 95% interval of its AR difference in `in_vs_out` is not entirely below 0 (the two sets hold different resorts, so a difference of 0.02-0.04 either way is normal; an interval entirely below 0 points to a split or scoring mistake); the three threshold ARs are all positive; confusion-matrix rows sum to the class supports; the decile table's mean true class rises. Investigate any miss before trusting the dashboard; do not retrain to fix a number.
- [ ] **Step 5: Build the three pages again**, now with the test results, each with `--data-dir "$D"` and no `--quick`, in this order: `resort_viewer.py`, `model_dashboard.py`, `process_pages.py` (the other two read `resorts/manifest.json`). `process_pages.py --report` must list no missing fact and no stale text. Then check:
  - the dashboard as in Task 19 Step 6; the three candidate cards match `metrics.json`;
  - the 3D page and the process pages as in Task 32 Steps 6 and 7 (section "### Task 32" of this plan), with the real pages in place of the quick ones: a test run now shows its rating, its prediction and a badge that begins with "Final test";
  - per candidate, `same.test` summed over the resorts of `resorts/index.js` equals the sum of the diagonals of its two matrices in `metrics.json["confusion"]`, and `test` summed over the resorts the sum of all their cells (the dashboard shows the two test sets apart and never adds them up); `same.dev` agrees with the table "Development runs: same, harder and easier";
  - all three pages show the same line, "Models frozen <date>, <md5>. The test sets were opened on <date>."; every link between them leads somewhere;
  - the texts (a) and (g) of the process page `limits` still agree with `development.json` of this training.
- [ ] **Step 6:** No commit (outputs are not tracked). Hand the owner the three pages `difficulty_model_dashboard.html`, `difficulty_model_resorts.html` and `difficulty_model_process.html` together with the folder `resorts/`: they must stay in one folder, so give the path of `<data-dir>/model/` and do not send the 3D page alone. Note the headline numbers, the agreement shares, the size of `resorts/` and the build times for the README.

### Task 21: Documentation and final verification

Order of work: Tasks 0-19, then follow-up round L (fixes from reviews; it edits hashed modules), then Tasks 22-32, then the review of the whole branch with its one wave of fixes, then Tasks 20 and 21. So this task comes last, after the test sets were opened: it edits no hashed module (the list "never edit" in Part F).

**Files:**
- Modify: `CLAUDE.md`, `difficulty_model/README.md`, `osm_data/README.md`

- [ ] **Step 1: `CLAUDE.md`.** Status: move the difficulty model from "Not started" to "Done" as "first difficulty model: dataset, cleaning, three candidate models, dashboard with a 3D page of every resort and process pages", naming the hand-off files; add to Roadmap: steepness bands for run areas, the 6-level target, per-skier ratings, storing predictions in a `ratings` schema. Environment: scikit-learn, xgboost, statsmodels, plotly, jinja2, with measured run times and memory for the new scripts. Data pipeline: the remaining data-flow lines and one subsection each for `train_models.py`, `evaluate_models.py`, `model_dashboard.py`, `resort_viewer.py` and `process_pages.py` (inputs, outputs, definitions, self-checks, rebuild rule, flags, gotchas: the test lock, `--refreeze`, `--quick`, threads not processes; for the 3D page: a resort is a resort name within a `group_id`, `--resorts`, held-back runs carry no rating in the data files, the page needs `resorts/` beside it, the order viewer, dashboard, process pages). Disk: the measured size of `resorts/` (estimate 80-130 MB, and the same again in `quick/`). Repository layout and test list: the five new modules and four new test files; what `conftest.py` and `quick_model_dir` now run (training, evaluation, dashboard, process pages). Tests: those of the 3D page's scripts need the JavaScript engine of macOS and are skipped elsewhere. Conventions: "a change to a step also updates its page text in `difficulty_model/process_text.py`, and then the script's md5 in `CHECKED`; `process_pages.py --report` lists stale texts". Correct the section on `download_dem.py`: cells are 1024 px, not 2048 px (`CELL_PX`, and `cell_px` in `dem/manifest.json`).
- [ ] **Step 2: `difficulty_model/README.md`.** Purpose; run order with commands; every output file; the target definition and the owner decisions; cleaning rules table; split design; metric definitions, the agreement shares included; how to read the dashboard, the 3D page and the process pages, and that the three pages and `resorts/` belong in one folder; measured results (headline numbers from Task 20) and limits; how to re-run after an OSM update (build and clean again, then `train_models.py --refreeze`, `evaluate_models.py --final-test`, which is a second look at the test sets and is shown on all pages, then `resort_viewer.py`, `model_dashboard.py`, `process_pages.py`).
- [ ] **Step 3: `osm_data/README.md`.** One paragraph pointing to `difficulty_model/README.md` from the section that lists the hand-off files.
- [ ] **Step 4: Verify everything.** Run in one go: `ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/`, `python -m compileall -q osm_data difficulty_model`, and `python -m pytest osm_data/tests difficulty_model/tests -q`. Expected: no findings, all tests pass. Then the controller runs, outside the sandbox, each of the seven scripts (`build_dataset.py`, `clean_dataset.py`, `train_models.py`, `evaluate_models.py`, `resort_viewer.py`, `model_dashboard.py`, `process_pages.py`) once more with `--data-dir "$D"` and no other flag; each must report that its output is up to date. In this task only documentation, tests, `model_dashboard.py`, `resort_*.py` and `process_*.py` may change; a changed page script builds its page again, so run it a second time; first read its text on the process pages against the script and bring `CHECKED` up to date. `process_pages.py --report` must list no stale text. `git status --short` must show no untracked source or test file.
- [ ] **Step 5: Commit** `git add CLAUDE.md osm_data difficulty_model && git commit -m "Document the difficulty model"`.
- [ ] **Step 6 (controller): Report to the owner:** the three candidates with their test statistics, the recommended model, anything a gate flagged, where the three pages and their folder are, how often each candidate gives the official rating on both test sets, that `backup_pre_bands/` can be deleted after the merge, and that nothing has been pushed. Ask whether to push the branch and open a PR against `main`.

---

## Part F: owner additions (2026-12-23)

**Order of work:** Tasks 0-19, then follow-up round L (fixes from reviews; it edits hashed modules), then Tasks 22-32, then the review of the whole branch with its one wave of fixes, then Tasks 20 and 21. Task 22 edits `model_metrics.py`, whose md5 is part of the training rules, so the training must run again afterwards. Task 20 does that anyway. From Task 20 Step 0 on the same edit would make the final training out of date, and once the test sets are opened `train_models.py` would stop with an error. So nothing in this part may be postponed until after Task 20 Step 0. The pages of this part are built for real in Task 20 and documented in Task 21.

**Two other rounds of edits have their place in this order.** Round L (the collected small changes, among them the VIF rule of `variable_analysis.py`, docstrings of `evaluate_models.py` and possibly the probabilities of F3) comes before Task 22: the quick runs of Task 26 Step 6 use these scripts, the process pages describe them, and `CHECKED` holds their md5. The review of the whole branch, with its one wave of fixes, comes after Task 32 and before Task 20 Step 0. **From Task 20 Step 0 on no module of the list "never edit" below may change any more, `model_metrics.py` and `evaluate_models.py` included, not even a comment**: their md5 is part of the training or of the test results.

**The owner's requests, word for word:**
1. "As part of the dashboard, build a page that uses openstreetmap and elevation data to visualize a resort and all of its runs in 3d, and let me use drop downs to type in and select any resort and any run in that easier. This is to help me evaluate accuracy." -> Tasks 25-28, 32
2. "Additionally, the dashboard should include statistics on what % of runs are given the same rating by each model as their official rating, what % are higher, what % are lower, what % are within 1 rating, what % are within 2 ratings." -> Tasks 22, 24
3. "Also include dashboard pages fully documenting each step in the process" -> Tasks 29-31

**Who runs it:** steps marked "controller" need the real data folder or a browser and are not for the implementer. In them `$D` is `/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data`.

**Names of `model_dashboard.py` that this part builds on**, all in one place: `CLASS_COLORS`, `MODEL_COLORS`, `SHADES`, `DARK_COLORS`, `TRAINING_FILES`, `ARTIFACTS`, `MADE_BY`, `DATASET_FILES`, `METRICS`, `FORMULAS`, `MEASURES`, `SECTION_TITLES`, `TEST_SETS`, `PAGE`, `load_artifacts`, `rules`, `banners`, `gap`, `make_table`, `interval_cell`, `describe`, `model_name`, `settings_table`, `misses_part`, `SIDES`, `direction_rows`, `direction_chart`, `direction_table`, `definitions_part`, `provenance_part`, `page_meta`, `color_variables`, `render`; in `test_model_dashboard.py`: `MODELS`, `RESULT_FILES`, `page`, `visible`, `art`, `changed`, `section`, `shown`, `table`, `column`, `step`, `full_run`.

**Rules for the whole part** (besides the plan's Global Constraints):
- **No new constant in `model_config.py`.** `config_hash()` covers every upper-case constant there, so one more makes dataset, cleaning and training out of date. Settings of the new pages live in the new modules.
- **Import from these modules, never edit them** (their md5 is part of an earlier step): `model_config`, `sample_features`, `run_groups`, `elevation`, `merge_features`, `ordinal_models`, `variable_analysis`, `build_dataset`, `clean_dataset`, `train_models`, `model_metrics`, `evaluate_models`, and every other script of `osm_data/`. The only exception: Task 22 edits `model_metrics` and `evaluate_models`.
- **The new scripts never fit or predict.** They read stored predictions. The source of `resort_viewer.py` and of `process_pages.py` names neither `ordinal_models` nor `joblib`; a test checks both.
- `development.json["train_metrics"]` is measured on the runs the models were fitted on. Never show it as agreement or performance. Development figures come from `oof_predictions.csv`. Three tests replace its values and check that nothing on the pages changes.
- **No page adds development and test runs up**, in no share, legend, list or chart.
- JSON that a browser reads goes through `train_models.plain` / `records` (NaN becomes null).
- The new pages change no run, so they need no review output.
- Load the `dataviz` skill before writing chart or colour code.
- Code lines have at most 130 characters; some lines of the listings below are longer: wrap them.
- Where a text names scout A, B or C, it means `scout-viewer-data.md`, `scout-code-and-manifests.md` or `scout-viewer-design.md` in `<worktree>/.superpowers/sdd/2026-12-23-run-difficulty-model/`; the prototype is in `viewer-proto/` beside them. Read the parts your task names. Their figures come from the first training run and are examples of size: never hard-code one.

### Artifact schemas (Part F)

Tasks 22-32 are built separately; these names are the contract between them. "Decimetres" are whole numbers, 10 per metre.

**Files**, all in `<model dir>` = `<data-dir>/model/`, or `<data-dir>/model/quick/` with `--quick`:

| File | Written by | Holds |
|---|---|---|
| `difficulty_model_resorts.html` | `resort_viewer.py` | the 3D page, with plotly.js embedded once |
| `resorts/index.js` | `resort_viewer.py` | every resort, and the facts all resorts share |
| `resorts/<key>.js` | `resort_viewer.py` | one resort: terrain, runs, runs mapped only as areas, lifts |
| `resorts/manifest.json` | `resort_viewer.py` | inputs, hashes, counts; written last |
| `difficulty_model_resorts_part.html`, `resorts_part/` | `resort_viewer.py --resorts ...` | the same for a few named resorts; never mistaken for the full build |
| `difficulty_model_process.html` | `process_pages.py` | the process pages, one self-contained file |

The dashboard and the process pages are one self-contained file each. The 3D page needs the folder `resorts/` beside it. Whoever hands the pages on hands on the three HTML files and that folder together.

Why plotly.js (4,851,164 bytes, scout A) is embedded in the 3D page and not a shared file: the dashboard must stay one self-contained file, so sharing would save one copy at most; and the page's own picking code uses private plotly fields, so the version must travel with the page.

**Modules:**

| Module | Responsibility |
|---|---|
| `resort_shapes.py` | pure functions: which resort a run belongs to, names, kinds of run, simplified lines, terrain grid (no file access, like `run_groups.py`) |
| `resort_viewer.py` | the script: reads files, builds and checks the data files, writes them and the page |
| `resort_page.py` | the page: `LOGIC_JS`, `PAGE_JS`, `page_html` (text only, no file access) |
| `process_text.py` | every word of the process pages: `STEPS`, `PREDICTORS`, `METRICS`, `CHECKED` (text only) |
| `process_pages.py` | the script: numbers from code and manifests + the words -> one page |

**Shares of agreement**, the same six names everywhere (Python, JSON and JavaScript): `n`, `same`, `harder`, `easier`, `within_one`, `within_two`. "Harder" = the model's class is above the official one. The model's class is always the most probable class (`model_metrics.hard_class`), never the rounded expected score (the two differ for 7% of development runs, scout C). `metrics.json["agreement"]` already means agreement between candidates, so nothing new is called "agreement" in code.

**Look, exposed by `model_dashboard.py`** (Task 23). `CLASS_COLORS`, `MODEL_COLORS`, `SHADES` and `DARK_COLORS` exist since Task 18 and keep their values; `CLASS_COLORS` is a tuple in class order.

```python
GROUND_CLASS_COLORS = ("#008a17", "#2370cd", "#191919", "#c2338a")   # the classes on the 3D ground: same hues, blue and pink darker
CLASS_SIGNS = ("&#9679;", "&#9632;", "&#9670;", "&#9670;&#9670;")    # in class order, as on trail signs
DIFFERENCE_COLORS = {"easier2": "#4a2fb0", "easier1": "#7a5fe0", "same": "#7d7a74", "harder1": "#c44a08",
                     "harder2": "#7a2c02", "none": "#5c5953"}
BAND_COLORS = {"light": ["#7cc4b4", "#48a693", "#1f8a78", "#0b6456", "#053d34"],     # under 10, 10-20, 20-30, 30-40, 40+ degrees
               "dark": ["#14705f", "#1f9682", "#43b8a3", "#86d7c6", "#cdf3ea"]}
PAGES = {"dashboard": ("difficulty_model_dashboard.html", "Results"),
         "resorts": ("difficulty_model_resorts.html", "3D resorts"),
         "process": ("difficulty_model_process.html", "How it was made")}
PAGE_CSS: str                          # --page --surface --ink --ink-2 --grid --axis --border --good --critical --warning in both themes,
                                       # and the shared classes
THEME_JS: str                          # for the head: isDark(), the stored choice applied at once, the button connected later; fires "themechange"
def top_bar(current: str) -> str       # <nav class="pages"> with the three links and the theme button; the current one has aria-current="page"
def results_problem(frozen: dict | None, metrics: dict | None) -> str      # "" or: metrics.json was made for other candidates
def opening_words(frozen: dict, metrics: dict | None, quick: bool) -> str  # how far the final test is, in the words of the table below
def freeze_line(frozen: dict | None, metrics: dict | None, quick: bool) -> str     # "Models frozen 2026-12-23, 1a2b3c4d. <opening_words>."
```

**How far the final test is.** All three pages say it with `opening_words` and in no other words. The first line that fits counts:

| State of `candidates.json` and `metrics.json` | Words |
|---|---|
| quick mode | Smoke test with pretend test runs; the real test sets stay closed |
| no opening | The test sets have not been opened yet |
| the last opening was for other candidates (after a `--refreeze`) | The test sets were opened for earlier candidates; those shown here are not tested yet |
| the last opening is not completed, or `metrics.json` is missing or belongs to other candidates | The test sets were opened on 2026-12-24, but the results are not finished |
| everything else | The test sets were opened on 2026-12-24 (after more openings: "were opened 2 times, last on 2026-12-26") |

Without `candidates.json` `freeze_line` is "No trained models yet." **Results of other candidates are no results:** when `results_problem` is not empty, the dashboard and the process pages show it as a banner, and no table or text of this part holds a number from `metrics.json` (the 3D page takes its test figures from it only when it belongs to the candidates, Task 26).

Why the 3D page has its own class colours: on the shaded ground (`#d6d3cc`) the dashboard's blue and pink reach a contrast of 2.8 and 2.5, the darker ones 3.3 and 3.4. Expert is pink on purpose. Orange and red, the obvious choices, fall into green for colour-blind readers (scout C: separation 3.6 and 1.7 against a target of 8; pink 11.7).

**Kinds of run** (`resort_shapes.KINDS`: code -> `(evidence, badge, sentence)`). `evidence` is `"dev"`, `"test"` or `""`; only runs with evidence count in any percentage, and the two are never added up.

| Code | When | evidence | Badge | Runs today |
|---|---|---|---|---|
| `dev_unseen` | `split = dev`, not a stand-in | `dev` | Resort not seen | 18,745 |
| `test_out` | `split = test`, opened | `test` | Final test: resort not seen | 5,502 |
| `test_in` | `split = test_in`, opened | `test` | Final test: run not seen, resort seen | 3,303 |
| `pretend_test` | quick mode only: a stand-in | `test` | Smoke test: pretend test run | - |
| `held_back` | `test` / `test_in`, not opened, or quick mode | `""` | Held back for the final test | 8,805 |
| `unrated` | `score_only` without a rating | `""` | No official rating | 1,203 |
| `freeride` | `score_only`, rated freeride | `""` | Freeride: not on the scale | 1,663 |
| `dropped` | `status = dropped` | `""` | Left out | 313 |
| `area` | mapped only as an area; not in the dataset | `""` | Mapped as an area | about 730 |

The sentences of `dev_unseen`, `test_out`, `test_in`, `unrated` and `freeride` are those of scout C, table 1a (`scout-viewer-design.md`), without the last part of the latter two: whether the model trained on other runs of the resort differs from run to run, so the page adds it from `seen` (Task 28). The others:
- `pretend_test`: "Smoke test only: a development run that was left out of a small training to try the scripts. It says nothing about the models."
- `held_back`: "This run is kept for the final test of these models. Its rating and the predictions for it are shown once that test is finished." (true before an opening, after one that crashed and after a `--refreeze`)
- `dropped`: "Left out of the modeling:" and the rule's text from `clean_dataset.RULES`, which the page adds from `drops`.
- `area`: "Mapped as an area without a centre line. The models only rate lines."

**`resorts/<key>.js`** is three lines, so that Python can check it without a JavaScript engine: `(window.RESORTS=window.RESORTS||{})["<key>"]=`, then the JSON on one line, then `;`. `index.js` is the same with `window.RESORT_INDEX=` as its first line. The JSON of a resort:

```
{"key", "epsg", "x0", "y0", "base",      # local origin in metres (UTM zone of the resort); base = lowest height, whole metres
 "terrain": {"step": metres, "z": [[...], ...]},   # rows from south to north, west to east, decimetres above base, null = no heights;
                                                   # node [0][0] lies at (x0, y0)
 "runs": [RUN, ...],                                                            # coordinates in decimetres from (x0, y0, base)
 "areas": [{"k", "n", "at", "l": [ring, ...]}, ...],       # a ring: x,y,z,x,y,z,..., closed; the page adds kind "area" itself
 "lifts": [{"k", "n", "t", "l": [x,y,z, x,y,z]}, ...]}     # t = the value of aerialway, "chair_lift"
```

`RUN`: `k` osm_key; `n` name or null; `at` [lat, lon] of the dataset, five decimals, for the map link; `kind`; `y` official class 0-3 (a whole number, never 1.0) or null; `raw` rating as mapped or null; `c` the class each candidate gives, `[candidate_1, candidate_2, candidate_3]`, or null; `p` their probabilities, three lists of four whole numbers in thousandths, or null; `f` the figures, in the order of the index's `figures`, null where missing; `w` codes of `WARNINGS`; `seen` whether the resort's group has development runs; `drop` the rule or null; `also` `label_conflict_values` or null; `m` the merged ids when there are several, else null; `l` the parts, each a flat list `x,y,z,x,y,z,...` running downhill.

**For a `held_back` run `y`, `raw`, `also`, `c` and `p` are null and `w` never holds `mixed_rating`.** A hidden value in a `.js` file is still readable, so the builder leaves it out, not the page. **The same holds for every dropped run in a group with held-back runs** (review of the whole branch, FW3-1; first written for R11 only), before the opening and in quick mode: a dropped run may be the same trail drawn a second time, so its rating gives the other one away, and `drop_rule` names only the first rule that matched (R05, R07, R09 and R10 come before R11), nor is it stored which run it repeats. Where Task 26 below says "R11" for this rule, read "dropped".

**`resorts/index.js`:** `{"built", "snapshot", "quick", "opened", "part", "candidates_md5", "frozen_at", "credits": [text], "classes": [4 names], "models": [{"name", "title", "recommended"} x 3], "kinds": {code: {"evidence", "badge", "text"}}, "warnings": {code: text}, "drops": {rule: text}, "figures": [{"column", "label", "unit", "digits"}], "ranges": {column: [[p10, p90] x 4 classes]}, "trust": [per candidate: [{"from", "to", "n", "same"}]], "resorts": [ENTRY, ...]}`. `ENTRY`: `key`, `label` (unique text of the resort box), `name`, `region`, `named`, `lat`, `lon`, `step` (of its terrain), `n` (runs), `nearby` (how many of them have no resort name of their own), `areas`, `dev`, `test` (rated runs per evidence), `same` (`{"dev": [3 counts], "test": [3 counts]}`, 0 where there are none), `others` (the labels of the other resorts of its `group_id`, which the model compares its runs with), `runs` (the osm_keys of its runs and areas, separated by spaces). The sentence `freeze_line` is not in the index but in the page: `model_dashboard.py` words it, and a change of that module builds only the page again, not the data.

**Address:** `difficulty_model_resorts.html#run=w123` is enough to open a run: its resort is looked up in the index. Full form: `#resort=<key>&run=<osm_key>&model=<1-3>&mode=<diff|official|model>&only=<0|1>&cls=<0-3>&x=<1|1.5|2>`; a part that is not set is left out. A resort's `key` is the osm_key of its longest run. Group ids are renumbered at every build, and the longest run can change too, so a `resort=` value is resolved as "the resort that holds this run".

### Controller notes (not for the implementer)

- The brief script already prints this header for Tasks 20 and up.
- **Model and effort:** implementer and reviewer of every task in this part run on **Opus at x-high effort**.
- **The 3D page in a browser (controller).** The page loads its neighbours in `resorts/` with script tags. A page opened from disk may do that: tried on 2026-12-23 with headless Chrome on a `file://` page, with a tag in the page and with one added later. The Browser pane of the app can't show it that way, because it serves a local file without its neighbours. So look at the 3D page in one of two ways:
  - **to click and type:** a local web server (`python -m http.server` as an entry of `.claude/launch.json`) for a copy of the three pages and `resorts/` in `<worktree>/osm_data/data/preview/`, shown in the Browser pane; delete the copy and the entry afterwards;
  - **for a picture of an address, or to prove that opening from disk works:** headless Chrome, outside the sandbox: `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --user-data-dir=<a scratch folder> --virtual-time-budget=<ms> --screenshot=<png>` (or `--dump-dom`) and the `file://` address with its `#run=...`.
- **Two texts of `limits` (Task 31):** the last word on (a), "Steepness bands", and (g), "Two names for one thing", has the training of Task 20. Read these two against its `development.json` there (Task 20 Step 5).

---

### Task 22: Shares of runs rated the same, harder and easier

**Files:**
- Modify: `difficulty_model/model_metrics.py`, `difficulty_model/evaluate_models.py`, `difficulty_model/model_dashboard.py` (one line each in `METRICS` and `FORMULAS`), `difficulty_model/tests/test_model_metrics.py`, `difficulty_model/tests/test_evaluate_models.py`

**Interfaces:**
- Consumes: `model_metrics.hard_class`, `confusion` (row = official class, column = predicted class).
- Produces:
  - `all_metrics` gains the key `within_two` = share of runs with `|hard class - y| <= 2`. Add it to **both** the tuple `METRIC_KEYS` (after `within_one`) and the dict inside `all_metrics`; a key in only one of them is lost or NaN without an error. `HEADLINE_METRICS` stays as it is (a test pins it, and the bootstrap, the cards and `in_vs_out` are built from it).
  - `match_shares(counts: np.ndarray) -> dict[str, float]` in `model_metrics.py`: from a `confusion` matrix, or one row of it kept in place with the other rows 0, the six names `n`, `same`, `harder`, `easier`, `within_one`, `within_two`. Shares are NaN when `n` is 0.
  - `evaluate_models.print_summary` prints, below the headline table of each test set, a second table with one line per model: runs, same, harder, easier, within 1, within 2, as percentages with one decimal, worked out with `match_shares` from `metrics["confusion"]`.
  - `model_dashboard.METRICS["within_two"] = ("Within two classes", "share", "higher")`, and its formula beside the others (section 14), `model_dashboard.FORMULAS["within_two"] = "share of runs with |h − y| ≤ 2"`. The dashboard lists every metric, and `test_every_metric_has_a_formula` in `test_model_dashboard.py` compares both tables with `METRIC_KEYS`, so this must be in the same commit.

Say in the docstring of `match_shares` that the direction is bound by the scale: an easy run cannot be called easier, an expert run cannot be called harder.

- [ ] **Step 1: Write the failing tests**

```python
def test_match_shares_by_hand():
    counts = np.array([[2, 1, 0, 1], [1, 3, 0, 0], [0, 2, 4, 0], [0, 0, 1, 5]])      # row = official, column = model
    got = mm.match_shares(counts)
    assert got["n"] == 20
    assert [got[k] for k in ("same", "harder", "easier")] == pytest.approx([0.7, 0.1, 0.2])
    assert got["within_one"] == pytest.approx(0.95) and got["within_two"] == pytest.approx(0.95)    # one easy run called expert
    easy = mm.match_shares(np.where(np.arange(4)[:, None] == 0, counts, 0))
    assert easy["n"] == 4 and easy["easier"] == 0 and easy["same"] == pytest.approx(0.5)
    assert np.isnan(mm.match_shares(np.zeros((4, 4), int))["same"])


def test_match_shares_agree_with_all_metrics():
    rng = np.random.default_rng(0)
    y, proba = rng.integers(0, 4, 200), rng.dirichlet(np.ones(4), 200)
    m, s = mm.all_metrics(y, proba), mm.match_shares(mm.confusion(y, proba))
    for share, key in {"n": "n", "same": "accuracy", "harder": "over_rate", "easier": "under_rate",
                       "within_one": "within_one", "within_two": "within_two"}.items():
        assert s[share] == pytest.approx(m[key])
    assert s["same"] + s["harder"] + s["easier"] == pytest.approx(1)


# in test_all_metrics_by_hand, after the line on within_one:
    assert m["within_two"] == 1
    far = mm.all_metrics(np.array([0, 0, 3, 3]), 0.2 + 0.2 * np.eye(4)[[3, 3, 1, 1]])      # two runs off by 3, two by 2
    assert far["within_two"] == pytest.approx(0.5) and far["within_one"] == 0


# in test_evaluate_models.py
def test_the_summary_says_how_often_the_official_rating_is_given(quick_model_dir, capsys):
    metrics = json.loads((quick_model_dir / "model" / "quick" / "metrics.json").read_text())
    ev.print_summary(metrics)
    lines = capsys.readouterr().out.splitlines()
    assert sum(all(words in line for words in ("same", "harder", "easier", "within 1", "within 2")) for line in lines) == 2      # one head per test set
    for by_model in metrics["overall"].values():
        for model, values in by_model.items():
            shares = [f"{100 * values[key]:.1f}" for key in ("accuracy", "over_rate", "under_rate", "within_one", "within_two")]
            assert any(line.split()[0] == model and all(share in line for share in shares) for line in lines if line.strip()), model
```

(`far` has two runs of each class on purpose: with one run per class scikit-learn warns, and in that file a warning is an error. The dashboard needs no new test: `test_every_metric_has_a_formula` fails as soon as one of the three lists lacks the key.)

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_model_metrics.py difficulty_model/tests/test_evaluate_models.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Update the list of keys in the docstring of `all_metrics`.
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add the shares of runs rated the same, harder and easier"`

### Task 23: One look for all pages

**Files:**
- Modify: `difficulty_model/model_dashboard.py`, `difficulty_model/tests/test_model_dashboard.py`

**Interfaces:**
- Produces, in `model_dashboard.py`: `GROUND_CLASS_COLORS`, `CLASS_SIGNS`, `DIFFERENCE_COLORS`, `BAND_COLORS`, `PAGES`, `PAGE_CSS`, `THEME_JS`, `top_bar`, `results_problem`, `opening_words`, `freeze_line` exactly as in the schemas of this part.

The dashboard has its stylesheet and theme switch inside the template `PAGE`; `render` fills in the colour variables, which `color_variables(dark)` writes, those of the models included. Take out of it what every page needs and leave the rest where it is:
- `PAGE_CSS`: finished text and no template, because the other pages use it without `render`: the colour variables of both themes with their present names, body, headings, tables, `.box`, `.banner`, `.badge`, `.chip`, `.small`, `.theme` (the button), `nav.pages`. The dashboard's rules for its list of sections apply to every `nav`; give that list the class `sections` so that they do not reach the top bar.
- `THEME_JS`: `isDark()`, the stored choice (`localStorage`, which may be blocked for a file opened from disk) and the button, which moves into the top bar. It stands in the `<head>`: it applies the stored choice at once, so that a dark page does not flash light, and connects the button on `DOMContentLoaded`. It fires `themechange` on `document` when the button is pressed and when the theme of the system changes and no choice is stored; the dashboard draws its figures again on that event.
- `DARK_COLORS` gets an entry for `easier1`, `same` and `harder1` of `DIFFERENCE_COLORS`, the three used in a dashboard figure. Each may be its own twin: on the dark card they reach a contrast of 3.8, 4.1 and 3.6.
- The dashboard shows `freeze_line(art["candidates"], art["metrics"], art["quick"])` under its title. It reaches `render` through `page_meta(art)`, like the subtitle. The present subtitle also names the date of the freeze ("candidates frozen ..."); take that out, so that it stands there once.
- Section 14 says in words of its own how often the test sets were opened (`looks` in `provenance_part`: "The test sets have not been opened."). Put the sentence of `opening_words` in its place; in quick mode it stays empty, as now.
- The banner "The test was repeated" stays as it is: it warns that only the first look was blind, and does not say how far the test is.
- The banner "Test numbers of other candidates" takes its first sentence from `results_problem`, which then exists once in the code: "The test numbers come from an earlier freeze: metrics.json was made for other candidates than those now in candidates.json."

Advanced is black (`#191919`), as on trail maps. The dashboard turns it light in the dark theme. The 3D ground is light in both themes, so there it stays black; its legend is drawn on a strip in the colour of the ground.

`top_bar` always shows all three links as plain relative file names. The pages are built one after another, so a link may lead nowhere until all three are built; Task 20 checks that.

- [ ] **Step 1: Write the failing tests**

```python
def test_all_pages_share_one_look(quick_model_dir):
    html, folder = page(quick_model_dir), quick_model_dir / "model" / "quick"
    for name in ("page", "surface", "ink", "ink-2", "grid", "axis", "border", "good", "critical", "warning"):
        assert f"--{name}:" in md.PAGE_CSS
    assert md.PAGE_CSS in html and md.THEME_JS in html[:html.index("</head>")] and md.top_bar("dashboard") in html
    frozen, metrics = (json.loads((folder / name).read_text()) for name in ("candidates.json", "metrics.json"))
    assert md.freeze_line(frozen, metrics, quick=True) in visible(html)
    assert len(md.GROUND_CLASS_COLORS) == len(md.CLASS_SIGNS) == len(mc.CLASS_NAMES)
    assert {md.DIFFERENCE_COLORS[key] for key in ("easier1", "same", "harder1")} <= set(md.DARK_COLORS)


@pytest.mark.parametrize("current", ["dashboard", "resorts", "process"])
def test_top_bar_links_the_three_pages(current):
    bar = md.top_bar(current)
    assert re.findall(r'href="([^"]+)"', bar) == [file for file, _ in md.PAGES.values()]
    assert bar.count('aria-current="page"') == 1 and bar.count('id="theme"') == 1
    assert re.search(rf'<a href="{md.PAGES[current][0]}"[^>]*aria-current="page"', bar)


TESTED = {"candidates_md5": "1a2b3c4d5e6f", "opened_at": "2026-12-24T10:00:00+00:00", "completed_at": "2026-12-24T10:05:00+00:00"}
RESULTS = {"candidates_md5": "1a2b3c4d5e6f"}


@pytest.mark.parametrize("openings, metrics, quick, words", [
    ([], None, False, "The test sets have not been opened yet"),
    ([TESTED], RESULTS, False, "The test sets were opened on 2026-12-24"),
    ([TESTED, TESTED | {"opened_at": "2026-12-26T08:00:00+00:00"}], RESULTS, False, "The test sets were opened 2 times, last on 2026-12-26"),
    ([TESTED | {"candidates_md5": "older"}], {"candidates_md5": "older"}, False,
     "The test sets were opened for earlier candidates; those shown here are not tested yet"),
    ([TESTED | {"completed_at": None}], None, False, "The test sets were opened on 2026-12-24, but the results are not finished"),
    ([TESTED], None, False, "The test sets were opened on 2026-12-24, but the results are not finished"),        # a crash before metrics.json
    ([TESTED], {"candidates_md5": "older"}, False, "The test sets were opened on 2026-12-24, but the results are not finished"),
    ([], RESULTS, True, "Smoke test with pretend test runs; the real test sets stay closed")])
def test_every_state_of_the_final_test_has_its_words(openings, metrics, quick, words):
    frozen = {"frozen_at": "2026-12-23T18:04:11+00:00", "candidates_md5": "1a2b3c4d5e6f", "openings": openings}
    assert md.opening_words(frozen, metrics, quick) == words
    assert md.freeze_line(frozen, metrics, quick) == f"Models frozen 2026-12-23, 1a2b3c4d. {words}."
    assert md.freeze_line(None, None, quick) == "No trained models yet."


def test_the_dashboard_says_how_far_the_final_test_is(art):
    done = TESTED | {"candidates_md5": art["candidates"]["candidates_md5"]}
    for openings, words in (([], "have not been opened yet"), ([done], "were opened on 2026-12-24."), ([TESTED], "were opened for earlier candidates"),
                            ([done | {"completed_at": None}], "the results are not finished")):
        real = changed(art, "candidates", openings=openings) | {"quick": False}
        assert words in shown(real, "summary")
        assert words in step(section(real, "provenance"), "Where the numbers come from")["text"]
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_model_dashboard.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** No other change to what the dashboard shows.
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Give all dashboard pages one look and a top bar"`

### Task 24: Agreement with the official rating on the dashboard

**Files:**
- Modify: `difficulty_model/model_dashboard.py`, `difficulty_model/tests/test_model_dashboard.py`

**Interfaces:**
- Consumes: `model_metrics.match_shares`, `confusion`; `metrics.json` keys `confusion` and `intervals`; `oof_predictions.csv` (columns `osm_key, group_id, y, model, p0..p3, ...`), a new entry `oof` of `TRAINING_FILES`, from which `ARTIFACTS` and `MADE_BY` take it, but **not** of `DATASET_FILES`: only those fall back to the parent folder, and a quick page must never count the predictions of the full training; `DIFFERENCE_COLORS`, `results_problem`; `make_table`, `interval_cell`, `describe`, `gap`.
- Produces in `model_dashboard.py`:
  - `match_rows(art: dict) -> list[dict]`: one row per model (`train_models.MODEL_NAMES`) and set of runs (`runs` = `"out"`, `"in"` or `"dev"`), a model's rows together, in that order: `model`, `runs`, the six shares, `same_interval` and `within_one_interval` (the dicts `{"low", "high"}` of `metrics.json["intervals"]`, as `interval_cell` takes them, or None). The rows of both test sets are left out while `metrics.json` is missing or `results_problem` is not empty, those of `"dev"` while `oof_predictions.csv` is missing.
  - `match_by_class(art: dict) -> list[dict]`: the same with `class` (0-3), without intervals; the same rows are left out.
  - `MATCH_NOTE: str`, the text below.

Test sets are counted from `metrics.json["confusion"]`, development from the out-of-fold predictions. The dashboard keeps its 14 sections; these figures go into four of them. Before the test sets are opened the tables of sections 1 and 8 are not there: `gap` says in their place that they are not available and which script writes the file. Both sections have that gap already, so add no second one. With results of other candidates an item `{"gap": <the text of results_problem>}` stands in the place of the new tables; `gap` itself has no words for that. Section 6 is complete from the first training on.

- **Section 1, Summary:** the table "How often the models give the official rating", the owner's question answered at a glance: two lines per candidate and baseline, one for each test set, with the columns "Model", "Test runs", "Same rating", "Rated harder", "Rated easier", "Within 1", "Within 2", "Runs". Above it one sentence per candidate built from the numbers, for example "On resorts it never saw, candidate 3 gives 66% of runs their official rating, 14% a harder one and 20% an easier one."
- **Section 8, Test results:** the table "Same, harder and easier" with 95% intervals and the bar chart, one of each per test set, under the section's out-of-resort / in-resort switch, and one sentence that points to section 12 for the shares by official class.
- **Section 6, Model development:** the table "Development runs: same, harder and easier" and the chart for development runs, headed "Development runs, predicted by models that did not see their resort (out-of-fold). Slightly optimistic; only the test results are quoted as performance."

These titles are exact: the tests find a table by the start of its title.

Section 12 already shows, per official class and for both test sets, how often each of the six models calls a run easier, right or harder (`direction_rows`, "Called easier or harder than rated"). Build on it, not beside it: its table (`direction_table`) gets the columns "Within 1" and "Within 2" after "Called harder", taken from `match_by_class` and, for the line "All ratings", from `match_rows` (a dash where those leave the rows out), and `MATCH_NOTE` below it. Its chart (`direction_chart`) takes `DIFFERENCE_COLORS["easier1"]` and `["harder1"]` in place of `SIDES`, which stays for the chart of the resorts.

The bar chart has one horizontal bar per model: "same" is centred on zero (from minus half to plus half of its share), "easier" is stacked to its left, "harder" to its right, in `DIFFERENCE_COLORS["easier1"]`, `["same"]`, `["harder1"]`, each part labelled with its word and percentage. The axis shows no numbers. Violet and orange are close to the colours of candidates 1 and 2, so the models are named in plain ink here, without their coloured chip.

`MATCH_NOTE`, shown below each of these tables: "Harder (higher) = the most probable class of the model is above the official rating; easier (lower) = below it. Within 1 and within 2 include the runs rated the same. Runs without an official rating, freeride runs and left-out runs are not counted."

What the page must also say beside them, in plain words:
- the bootstrap gives intervals for "same rating" and "within 1" only; the other columns have none, and neither do development runs;
- "official rating" is the rating in OpenStreetMap, in four classes: novice counts as easy, extreme as expert;
- "within 2" says almost nothing: it fails only when an easy run is called expert or the reverse. Show B0, which gives every run the same class, next to it, and build the sentence from its number ("Even B0, which gives every run the same class, is within 2 for 100% of these runs"), because it is not close to 100% on every set of runs; show also the number of runs three classes off;
- by class the direction is bound: an easy run cannot be rated easier, an expert run cannot be rated harder.

- [ ] **Step 1: Write the failing tests**

```python
SHARES = {"Same rating": "same", "Rated harder": "harder", "Rated easier": "easier", "Within 1": "within_one", "Within 2": "within_two",
          "Runs": "n"}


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
    names, meta = ("summary", "development", "test_results"), md.page_meta(art)      # one meta: it holds the minute the page was built
    before, after = (visible(md.render([section(one, name) for name in names], meta)) for one in (art, other))
    assert after == before


def test_before_the_final_test_only_development_shares_are_shown(art):
    closed = art | {"metrics": None}
    assert {r["runs"] for r in md.match_rows(closed)} == {r["runs"] for r in md.match_by_class(closed)} == {"dev"}
    for name, title in (("summary", "How often the models give the official rating"), ("test_results", "Same, harder and easier")):
        html = shown(closed, name)
        assert "not available" in html and title not in [t["title"] for t in section(closed, name)["tables"]]
    assert table(section(closed, "development"), "Development runs")["rows"]
    assert {r["runs"] for r in md.match_rows(art | {"oof": None})} == {"out", "in"}


def test_results_of_other_candidates_are_not_counted(art):
    old = changed(art, "metrics", candidates_md5="other")
    problem = md.results_problem(old["candidates"], old["metrics"])
    assert problem and problem in shown(old, "summary") and problem in shown(old, "test_results")
    assert {r["runs"] for r in md.match_rows(old)} == {"dev"} and md.results_problem(art["candidates"], art["metrics"]) == ""
    assert md.results_problem(None, art["metrics"]) == md.results_problem(art["candidates"], None) == ""


def test_shares_by_class_respect_the_ends_of_the_scale(art):
    rows = md.match_by_class(art)
    assert all(r["easier"] == 0 for r in rows if r["class"] == 0 and r["n"])
    assert all(r["harder"] == 0 for r in rows if r["class"] == 3 and r["n"])


@pytest.mark.parametrize("name, title, runs, test_set", [
    ("summary", "How often the models give the official rating", ("out", "in"), None), ("development", "Development runs", ("dev",), None),
    ("test_results", "Same, harder and easier", ("out",), "out"), ("test_results", "Same, harder and easier", ("in",), "in")])
def test_every_cell_of_the_tables_is_what_was_counted(art, name, title, runs, test_set):
    answer = table(section(art, name), title, test_set)
    rows = [r for r in md.match_rows(art) if r["runs"] in runs]
    assert [cell["text"] for cell in column(answer, "Model")] == [md.model_name(art, r["model"]) for r in rows]
    for label, key in SHARES.items():
        assert [cell["sort"] for cell in column(answer, label)] == pytest.approx([r[key] for r in rows]), label
        assert all(cell["text"].endswith("%") for cell in column(answer, label)) == (key != "n")


@pytest.mark.parametrize("name", ["summary", "development", "test_results"])
def test_each_section_answers_in_plain_words(art, name):
    html = shown(art, name)
    assert all(words in html for words in SHARES) and md.MATCH_NOTE in html
```

Put `"oof_predictions.csv"` into `RESULT_FILES`: then `test_a_quick_page_never_shows_the_results_of_a_full_run` checks that a quick page never finds the file of the full training. `test_a_missing_file_leaves_a_gap_and_no_error` covers the new entry by itself.

In `test_direction_of_the_misses_and_conflicting_labels` change `cells[3:]` to `cells[3:6]` and check the two new columns in the same way: `cells[6:]` of the lines "All ratings" equals `within_one` and `within_two` of `overall`.

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_model_dashboard.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** `MATCH_NOTE` holds no character that HTML escapes (no apostrophe). The new tables of section 8 hang on the switch like the others; an older test allows only one table without a test set there.
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS (also the older tests on plotly traces, page size and "not available").
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Show on the dashboard how often each model gives the official rating"`

### Task 25: Shapes of the viewer's data

**Files:**
- Create: `difficulty_model/resort_shapes.py`, `difficulty_model/tests/test_resort_shapes.py`

That a page opened from disk may load the neighbouring files of `resorts/`, on which the whole design rests, was proved by the controller on 2026-12-23 (see "The 3D page in a browser").

**Interfaces** (no file access). Constants, each with a trailing comment: `JOIN_REACH_M = 500`, `AREA_LINE_M = 50`, `MARGIN_M = 150`, `LIFT_REACH_M = 300`, `MIN_STEP_M = 10`, `GRID_CELLS = 160`, `FINE_STEP_M = 25`, `MAX_GRID_CELLS = 400`, `OUTLINE_M = 2`, `PROFILE_M = 1`, `NAME_REACH_M = 1_000`, `PEAK_REACH_M = 20_000`, `KINDS`, `WARNINGS`, `FIGURES`. "Points" is a table with one row per vertex: `osm_key`, `lon`, `lat`.

```python
def assign_entries(df: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame     # index of df; entry: "<group_id>|<resort>" or "<group_id>|"; nearby: bool
def nearest_entries(outlines: pd.DataFrame, points, entry: pd.Series) -> pd.Series     # osm_key of an outline -> entry of the nearest run within
                                                                  # JOIN_REACH_M; outlines and points are points, entry has the osm_keys as index
def areas_without_line(areas: gpd.GeoDataFrame, runs: gpd.GeoDataFrame) -> pd.Series   # osm_key -> True if under AREA_LINE_M of run line lies inside
def anchor_runs(df: pd.DataFrame, entry: pd.Series) -> pd.Series  # entry -> osm_key of its longest run (equal length: the smaller id number)
def name_entries(df, entry, places: pd.DataFrame) -> pd.DataFrame # index entry: name, named. places: name, kind ("resort" / "peak"), lat, lon
def region_codes(lon, lat, outlines: gpd.GeoDataFrame | None, country) -> list[str]    # outlines: column code ("US-UT") -> "UT", "BC";
                                                                  # in no outline, or without outlines: "USA" / "Canada" from country (US / CA)
def entry_labels(entries: pd.DataFrame) -> pd.Series              # "Alta Ski Area, UT"; repeated ones get " (40.58, -111.63)"
def run_kinds(df, test_set: pd.Series, quick: bool, opened: bool) -> pd.Series         # codes of KINDS
def run_warnings(df: pd.DataFrame, nearby: pd.Series, kind: pd.Series) -> pd.Series    # per run a list of codes of WARNINGS
def simplify(xyz: np.ndarray) -> np.ndarray                       # the kept rows of an (n, 3) array in local metres
def downhill_parts(parts: list[np.ndarray]) -> list[np.ndarray]   # each part turned to run downhill, the highest start first
def terrain_grid(bounds, sample: Callable) -> dict                # {"x0", "y0", "step", "z": 2D array, NaN = no heights}; sample(x, y) -> heights
def nearby_lifts(runs: pd.DataFrame, lifts: pd.DataFrame) -> dict[str, list[str]]      # entry -> every lift within LIFT_REACH_M of one of its runs,
                                                                  # also when another entry has it too; both are points; runs also has entry
```

- **A resort (entry) is one resort name inside one `group_id`.** The owner asked for "any resort", and a group is not one: the largest holds seven resorts (Park City to Solitude), so a list of groups has no "Alta".
- **A run without a resort name** goes to the entry of the nearest named run of its group when a point of that run lies within `JOIN_REACH_M` (`scipy.spatial.cKDTree` on 3D unit vectors); it is marked `nearby` and never joins another group. If none is that near, it belongs to the nameless entry of its group. Without the limit a run up to 4 km away would be drawn as part of a resort. Measured on today's data: 550 runs without a name in groups that have one, 204 of them within 500 m.
- **Entries:** 969 = 552 with a resort name and 417 without (393 groups without any name, 24 far ends of groups that have one). The largest has 627 runs (Whistler Blackcomb).
- **Names of the nameless ones**, first match wins: the nearest mapped ski area within `NAME_REACH_M` (69 of the 393 groups), "Near <peak>" within `PEAK_REACH_M` (258 of the 393 have a peak within 5 km, 331 within 20 km), else "Runs near 46.92, -121.48". `named` is False for all of them, and the page says that the name was taken from the map nearby.
- **Runs mapped only as areas.** Of the 2,133 downhill run areas 785 have under 50 m of run line inside; 733 of these lie within 500 m of a run line and are drawn as outlines (Crested Butte has 103 of them, Wolf Creek 28). They have no prediction and are in no percentage, but without them a resort looks half empty and a run the owner looks for is missing without a word. The other 52 are only counted.
- **Region** from the state and province outlines: 56 polygons, codes `US-UT` / `CA-BC`; only the part after the hyphen is shown. The fallback is written "USA" / "Canada", because "CA" is California.
- **A lift belongs to every resort it reaches**, not to the nearest one: today 41 of the 4,278 lifts drawn lie near two or more entries, and with "nearest only" 18 entries would lack one of their lifts.
- `KINDS` holds the badges and sentences of the schemas. They are the same for every run of a kind; what differs from run to run (the resort clause of `unrated` and `freeride`, the rule of `dropped`) is added by the page.
- `run_kinds`: in quick mode every run of the real test sets is `held_back` whatever else is true, and a development run named in `test_set` is `pretend_test`. Freeride is recognised by the first of the two values that `model_config.normalize_label` returns, so "Freeride " counts too.
- `WARNINGS`, in this order: `tiny_group` (`ctx_missing`), `mixed_rating` (`label_conflict`: "Joined from pieces with different ratings; the hardest is used." The page adds the values of `also`), `coarse` (`dem_coarse`), `uphill` (`drawn_uphill`), `short` (`very_short`), `flat`, `nearby` ("No resort name in OpenStreetMap; shown here because it is the nearest."). Texts of the others from scout C, section 6. `mixed_rating` says something about the rating, so a `held_back` run never gets it.
- `FIGURES`: column -> (label, unit, digits), in the panel's order: `p90_grade_pct`, `slope_p90_deg`, `steepest_100m_deg`, `slope_over_20_pct`, `along_over_20_pct`, `slope_over_30_pct`, `along_over_30_pct`, `slope_over_40_pct`, `along_over_40_pct`, `slope_p90_grp_rank`, `steepest_100m_grp_rank`, `grp_n_runs`, `vertical_m`, `length_m`, `ele_max`, `forest_inside_pct`, `forest_near_pct`, `fall_line_ratio`, `gladed`, `grooming_cat`, `dem_source`, `dem_res_m`. All are columns of `difficulty_model_data.csv`.
- `simplify`: `shapely.simplify` ignores heights and leaves a straight run two points whatever its slope does, up to 137 m off (scout A). So simplify the outline (x, y) with `OUTLINE_M` and the profile (distance, height) with `PROFILE_M` separately, and keep the vertices either result keeps, with their own heights. The working version is `simplify` in `viewer-proto/build_proto.py`. Measured on all runs: height error 0.9 m median, 1.4 m at p99, 5 m at most.
- `terrain_grid`: the box around all runs and lifts plus `MARGIN_M`; `x0`, `y0` rounded down to whole metres; never fill a gap. **Step** = the largest of `MIN_STEP_M`, the longest side / `GRID_CELLS` but at most `FINE_STEP_M`, and the longest side / `MAX_GRID_CELLS`. With 160 cells alone the ground would be drawn every 57 to 64 m at Vail, Whistler Blackcomb and Park City, and a short steep pitch would vanish from the picture. With this rule, on today's data, 571 entries have 10 m, 285 between 10 and 25 m, 105 exactly 25 m, and 8 more than that: Park City with 25.7 m and seven nameless areas, up to 76 m. The largest grid has 149,705 points.

- [ ] **Step 1: Write the failing tests**

```python
RUNS = pd.DataFrame([                                                      # seven runs, three groups
    ("w1", "g0", "Alpha", 43.600, 900.0), ("w2", "g0", "Alpha", 43.601, 500.0), ("w3", "g0", None, 43.650, 300.0),
    ("w4", "g0", "Beta", 43.651, 400.0), ("w5", "g1", None, 46.000, 200.0), ("w6", "g2", "Alpha", 40.000, 700.0),
    ("w7", "g0", None, 43.700, 100.0)], columns=["osm_key", "group_id", "resort", "lat", "length_m"]).assign(lon=-110.8, country="US")
POINTS = RUNS[["osm_key", "lon", "lat"]]
ENTRIES = ["g0|Alpha", "g0|Alpha", "g0|Beta", "g0|Beta", "g1|", "g2|Alpha", "g0|"]     # w3 lies 111 m from w4; w7 over 5 km from every name


def test_a_resort_is_a_name_within_a_group():
    got = rs.assign_entries(RUNS, POINTS)
    assert got["entry"].tolist() == ENTRIES
    assert got["nearby"].tolist() == [False, False, True, False, False, False, False]
    assert rs.anchor_runs(RUNS, got["entry"]).to_dict() == {"g0|Alpha": "w1", "g0|Beta": "w4", "g1|": "w5", "g2|Alpha": "w6", "g0|": "w7"}


def test_only_areas_without_a_run_line_count_and_only_near_a_run():
    areas = gpd.GeoDataFrame({"osm_key": ["w95", "w96", "w97"]}, crs=4326, geometry=[
        box(-110.80, 43.600, -110.798, 43.602), box(-110.79, 43.600, -110.788, 43.602), box(-110.797, 43.700, -110.795, 43.702)])
    lines = gpd.GeoDataFrame(geometry=[LineString([(-110.799, 43.600), (-110.799, 43.602)]),           # 222 m inside w95
                                       LineString([(-110.789, 43.6019), (-110.789, 43.604)])], crs=4326)   # 10 m inside w96
    assert rs.areas_without_line(areas, lines).to_dict() == {"w95": False, "w96": True, "w97": True}
    outlines = pd.DataFrame([("w95", -110.797, 43.600), ("w96", -110.79, 43.600)], columns=["osm_key", "lon", "lat"])
    got = rs.nearest_entries(outlines, POINTS, pd.Series(ENTRIES, index=RUNS["osm_key"]))              # 242 m and 805 m from w1
    assert got.to_dict() == {"w95": "g0|Alpha"}


@pytest.mark.parametrize("kinds, name", [(["resort", "peak"], "Old Hill"), (["peak"], "Near Bald Peak"), ([], "Runs near 46.00, -110.80")])
def test_areas_without_a_name_are_called_after_what_is_near(kinds, name):
    places = pd.DataFrame([("Old Hill", "resort", 46.001, -110.8), ("Bald Peak", "peak", 46.02, -110.8)], columns=["name", "kind", "lat", "lon"])
    got = rs.name_entries(RUNS, pd.Series(ENTRIES), places[places["kind"].isin(kinds)])
    assert got.loc["g1|", "name"] == name and not got.loc["g1|", "named"]
    assert got.loc["g0|Beta"].tolist() == ["Beta", True]


def test_labels_are_unique():
    entries = pd.DataFrame({"name": ["Alpha", "Alpha", "Beta", "Alpha"], "region": ["WY", "WY", "WY", "MI"],
                            "lat": [43.6, 40.0, 43.65, 46.0], "lon": [-110.8] * 4})
    assert rs.entry_labels(entries).tolist() == ["Alpha, WY (43.60, -110.80)", "Alpha, WY (40.00, -110.80)", "Beta, WY", "Alpha, MI"]


def test_a_lift_between_two_resorts_is_drawn_in_both():
    lifts = pd.DataFrame([("w90", 43.6005), ("w91", 43.603), ("w91", 43.648), ("w92", 43.75)], columns=["osm_key", "lat"]).assign(lon=-110.8)
    got = rs.nearby_lifts(POINTS.assign(entry=ENTRIES), lifts)                 # w91 ends 222 m from w2 and 222 m from w3; w92 over 5 km from any run
    assert {entry: sorted(keys) for entry, keys in got.items() if keys} == {"g0|Alpha": ["w90", "w91"], "g0|Beta": ["w91"]}


def test_region_from_the_outlines_or_the_country():
    outlines = gpd.GeoDataFrame({"code": ["US-UT", "CA-BC"]}, geometry=[box(-112, 40, -111, 41), box(-123, 49, -122, 51)], crs=4326)
    lon, lat, country = [-111.5, -122.5, -110.8], [40.5, 50.0, 43.6], ["US", "CA", "US"]
    assert list(rs.region_codes(lon, lat, outlines, country)) == ["UT", "BC", "USA"]
    assert list(rs.region_codes(lon, lat, None, country)) == ["USA", "Canada", "USA"]


def test_kinds_of_runs():
    df = pd.DataFrame({"status": ["model"] * 4 + ["score_only", "score_only", "dropped"], "drop_rule": [None] * 6 + ["R05"],
                       "split": ["dev", "dev", "test", "test_in", None, None, None],
                       "difficulty_raw": ["easy", "easy", "easy", "easy", None, "Freeride ", "easy"]})
    real, stand_ins = pd.Series(["", "", "out", "in", "", "", ""]), pd.Series(["", "out", "", "", "", "", ""])
    rest = ["unrated", "freeride", "dropped"]
    assert rs.run_kinds(df, real, quick=False, opened=True).tolist() == ["dev_unseen", "dev_unseen", "test_out", "test_in", *rest]
    assert rs.run_kinds(df, real, quick=False, opened=False).tolist() == ["dev_unseen", "dev_unseen", "held_back", "held_back", *rest]
    assert rs.run_kinds(df, stand_ins, quick=True, opened=True).tolist() == ["dev_unseen", "pretend_test", "held_back", "held_back", *rest]


def test_simplify_keeps_the_height_profile():
    s = np.arange(1501.0)
    straight = np.column_stack([s, 0 * s, np.interp(s, [0, 600, 700, 1500], [2300, 2240, 2170, 2090])])
    assert rs.simplify(straight)[:, 0].tolist() == [0, 600, 700, 1500]          # a plain 2D simplification keeps 2 points and is 32 m off
    plan = np.column_stack([s, 60 * np.sin(s / 120)])
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(plan, axis=0).T))]
    wavy = np.column_stack([plan, 2500 - 0.3 * along + 12 * np.sin(along / 40)])
    kept = rs.simplify(wavy)
    at = along[np.isin(wavy[:, 0], kept[:, 0])]
    assert len(kept) < 100                                                       # 64 of 1,501
    assert np.abs(np.interp(along, at, kept[:, 2]) - wavy[:, 2]).max() <= 2 * rs.PROFILE_M             # 0.92 m when tried
    assert shapely.distance(shapely.linestrings(kept[:, :2]), shapely.points(plan)).max() <= rs.OUTLINE_M    # 1.15 m when tried


def test_parts_run_downhill_from_the_top():
    low, high = np.array([[0, 0, 100.0], [0, 50, 120]]), np.array([[0, 100, 150.0], [0, 60, 130]])      # low is drawn uphill
    top, bottom = rs.downhill_parts([low, high])
    assert top[:, 2].tolist() == [150, 130] and bottom[:, 2].tolist() == [120, 100]


def test_grid_step_and_gaps():
    def sample(x, y):
        return np.where(x < 500, 1000 + 0.3 * x - 0.2 * y, np.nan)
    grid = rs.terrain_grid((0, 0, 1000, 400), sample)
    assert (grid["x0"], grid["y0"], grid["step"], grid["z"].shape) == (-150, -150, 10, (71, 131))
    assert grid["z"][0, 0] == pytest.approx(1000 - 45 + 30) and np.isnan(grid["z"][:, -1]).all()
    steps = [rs.terrain_grid((0, 0, side, 400), sample)["step"] for side in (2900, 5700, 20_000)]
    assert steps == pytest.approx([20, 25, 50.75])                               # 160 cells; then 25 m; then 400 cells


def test_every_figure_is_in_the_dataset_and_every_code_has_a_text():
    assert set(rs.FIGURES) - {"dem_source"} <= set(make_model_frame().columns)      # the made-up frame has no dem_source
    assert all(len(v) == 3 and v[1] and v[2] for v in rs.KINDS.values()) and all(rs.WARNINGS.values())
    assert {kind for kind, (evidence, _, _) in rs.KINDS.items() if evidence} == {"dev_unseen", "test_out", "test_in", "pretend_test"}


def test_a_run_that_is_held_back_gets_no_warning_about_its_rating():
    df = pd.DataFrame(1, index=[0, 1], columns=["ctx_missing", "label_conflict", "dem_coarse", "drawn_uphill", "very_short", "flat"])
    held, shown = rs.run_warnings(df, nearby=pd.Series([True, True]), kind=pd.Series(["held_back", "dev_unseen"]))
    assert shown == list(rs.WARNINGS) and held == [code for code in rs.WARNINGS if code != "mixed_rating"]
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_resort_shapes.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**, run the command again, then the full suite. Expected: PASS.
- [ ] **Step 4: Commit** `git add difficulty_model && git commit -m "Add the shapes behind the 3D resort viewer"`

### Task 26: Builder of the viewer's data files

**Files:**
- Create: `difficulty_model/resort_viewer.py`, `difficulty_model/tests/test_resort_viewer.py`

This task writes the data files and the manifest. Tasks 27 and 28 add the page.

**Interfaces:** `main(argv=None)`, `rules(quick: bool) -> dict`, `data_rules_hash(quick: bool) -> str`, `read_js(path: Path) -> dict` (the JSON line of a data file), `tests_open(folder: Path, frozen: dict, data_path: Path, quick: bool) -> bool`, `share_problems(counts: dict, stored: dict) -> list[str]` (both: candidate -> `"dev"` / `"test"` -> 4 by 4 counts, official class by predicted class; one message per pair whose six shares differ, for example "the test shares of candidate_2 are not those of metrics.json", for `"dev"` "... not those of oof_predictions.csv"), `self_checks(...) -> list[str]`. Flags: `--data-dir`, `--force`, `--report` (prints entries, runs per kind, entries whose ground step is over `FINE_STEP_M`, expected files; writes nothing), `--quick`, `--resorts TEXT ...` (only entries whose label contains one of the texts, case ignored; writes the `_part` files; when nothing matches it stops and names the three closest labels: `difflib.get_close_matches` on lower-case labels, `n=3, cutoff=0`).

*What it reads:*
- `difficulty_model_data.csv` (in quick mode from the parent folder), `candidates.json`, `feature_spec.json`, `development.json`, `oof_predictions.csv`; when they exist `predictions_all_runs.csv` and `metrics.json`. All but the first only from the folder of the results, never from its parent.
- `ski_elevation.gpkg` layer `way_profiles` (`layer, osm_key, kind`, MultiLineString Z, EPSG:4326), kinds `run` and `lift`, once for everything: 4.3 s, while the layer has no index on `osm_key`. Every run has exactly one row; 942 have several parts. Layer `way_elevation`, kind `run_area`, for the keys of the run areas.
- `ski_nature_merged.gpkg`: lifts (`lines` with `aerialway` in `load_database.LIFT_TYPES`; `"w" + osm_id` = `osm_key`); run areas (`multipolygons`, key as in `download_dem.osm_key`); places: `other_relations` with `type = 'site'` and `'site': 'piste'` in `other_tags`, named `multipolygons` with `landuse = 'winter_sports'`, named `points` with `natural` = `peak` or `volcano`.
- `features_near_runs.gpkg` layer `multipolygons`, `boundary = 'administrative' AND admin_level = '4'`, the column `code` of `region_codes` from `ISO3166-2` in `other_tags`. 6 s with the file in the disk cache, 25 s without, once per build, so it is not cached. If the file is missing: warn, use the country.
- `dem/` through `elevation.Dem(dem_dir, gpd.read_file(dem_dir / "dem_index.gpkg", layer="tiles"))` and `Dem.sample(lon, lat) -> (heights, cell)`; `dem/manifest.json["sources"]` for `credits`: "Map data: OpenStreetMap contributors (ODbL)" and the `attribution` of every source whose cells were used, each text once (nine sources share four texts). A missing manifest gives only the first line and a warning.

*The test lock, in this order, before anything else is computed:*
1. `evaluate_models.freeze_problem(frozen, data_path, stored=True)` and then `evaluate_models.training_problem(folder, frozen)` must be empty, else stop with `evaluate_models.refusal(problem, frozen)` (in quick mode with `training="train_models.py --quick"`). The first finds data that changed since the freeze, the second files of different trainings, so that the out-of-fold predictions are those of the frozen candidates; it compares md5s and loads no model. `refusal` names the way out for both cases: train again while the test sets are closed, restore the old state after an opening. Settings that changed since the freeze are no reason to stop, because the predictions are stored.
2. `tests_open` is False in quick mode and when `evaluate_models.was_scored(frozen)` is False. When it is True, `metrics.json` must exist, its `candidates_md5` must be that of the candidates and its `inputs` equal `evaluate_models.input_signatures(folder, data_path)`; if not, stop: "the test results are missing or belong to another training; run evaluate_models.py again". An opening is completed before `metrics.json` is written, so a crash in between leaves exactly this state.
3. As soon as the table is read, every `held_back` run loses `y`, `y6`, `difficulty_raw`, `label_conflict_values` and its `label_conflict`. While `tests_open` is False (so in quick mode always) the same goes for every run dropped by R11 in a group that has `held_back` runs. Nothing later in the script can then use them by mistake.

*Where each prediction comes from:* `dev_unseen` from `oof_predictions.csv`; all others from `predictions_all_runs.csv`, whose `prediction_type` must be `final`. The test set of a run is `evaluate_models.test_set_labels(frame, quick)`, which names the stand-ins in quick mode. `predictions_all_runs.csv` is used only when `metrics.json` names the same `candidates_md5` as `candidates.json` (after a refreeze it can still be that of the old candidates). Without it, unrated and freeride runs have `c` and `p` null and the page says "no prediction yet"; in quick mode the same holds for the pretend test runs. `dev` and `test` of an entry count only runs that have both a rating and a prediction. Classes come from `model_metrics.hard_class` on the full probabilities, never from the rounded ones.

*Build:* per entry: UTM zone of its middle (`elevation.utm_epsg`), lines to local metres, `simplify` each part, `downhill_parts`, a lift as one straight line between its end heights (its profile is the ground under the cable), the rings of its areas simplified with `OUTLINE_M` and with heights from `Dem.sample`, the grid, the file. One process, one entry at a time (`Dem` keeps 64 cells in memory). `ranges` and `trust` use `dev_unseen` runs only (`trust`: bands of the most probable class's probability with edges 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 1; runs and how many were rated the same), before and after the opening alike. `ranges` covers the numeric figures (all but `gladed`, `grooming_cat` and `dem_source`); a class without development runs has `[null, null]`. In `figures` `digits` is null for the two text columns.

*Self-checks* (any failure stops before the old files are touched; print them all, and put the first one into the exit message, "Self-checks failed; no files written. <first>"):
- every run of the dataset is in exactly one file (full build only); keys and labels are unique; every run has a line and finite coordinates;
- no `held_back` run carries a rating, a prediction or `mixed_rating`, and before the opening no R11 run of its group a rating; without an opening no file holds a `test_out` or `test_in` run;
- a `dev_unseen` run whose row in `predictions_all_runs.csv` is not `oof`, or differs from `oof_predictions.csv`, is an error ("... is not out-of-fold");
- `share_problems` of the counts taken from the finished files (full build only): for development runs against the out-of-fold confusion matrix; with an opening, and in quick mode when `predictions_all_runs.csv` is used, for test runs against the sum of the two test matrices of `metrics.json`. In quick mode the stand-ins are no development runs;
- no file is over `MAX_FILE_MB = 4`.

*Writing:* build in `common.tmp_path(<folder>)`, then remove the old folder and rename (`common.finish` moves files, not a folder over a filled one). The manifest is the last file: `inputs` (`elevation.file_signature` of every file read), `data_rules_hash`, `page_rules_hash` (null until Task 27), `quick`, `opened`, `candidates_md5`, `frozen_at`, `openings` (their number), `resorts` (the texts of `--resorts` or null), `entries` (= number of resort files), `runs`, `runs_by_kind`, `runs_nearby`, `areas_shown`, `areas_far`, `coarse_ground` (label -> step, entries over `FINE_STEP_M`), `match`, `bytes`, `started`, `finished`. **Up to date** = `inputs`, `opened`, `data_rules_hash` and `resorts` as recorded, `index.js` exists, and there are as many resort files as `entries`.

`data_rules_hash` covers `load_database.LIFT_TYPES` and the md5 of `resort_viewer.py`, `resort_shapes.py`, `model_config.py`, `model_metrics.py`, `elevation.py`, `clean_dataset.py` (its `RULES` are the index's `drops`) and `evaluate_models.py` (`test_set_labels` decides the kinds), in quick mode also that of `train_models.py` (its `quick_standins`).

*Expected size and time* (estimates from 40 groups of scout A, with the finer ground added; the first full build replaces them): 80 to 130 MB in 969 files, the largest about 1 MB, 8 to 10 minutes.

- [ ] **Step 1: Write the failing tests.** `make_viewer_dir(tmp_path, state="closed", quick=False, ratings={}) -> Path` in the test file writes a small data folder into `tmp_path` and returns it. All of it lies inside the 600 m square of the tilted plane in `osm_data/tests/dem_fixtures.py` (put that folder on `sys.path`):
  - **the dataset:** twelve rows of `conftest.make_model_frame()`, so that it has every column of the real file, with the columns of the table below overwritten, `y` and `y6` worked out from the rating (for dropped runs too, as the real file has them), `lat` and `lon` set to the middle of the run's line, `country` "US", `dem_source` added and `merged_ids` "w2;w202" for w2. `ratings` (osm_key -> rating) replaces ratings of the table;
  - **the training:** write the CSV, then freeze `conftest.CANDS` with `train_models.freeze`; write `feature_spec.json` (`conftest.SPEC`), a few bytes for every model file, and `development.json` with `candidates_md5`, `model_md5` (`train_models.model_md5`) and `train_metrics` that hold only 0.12345;
  - **the ground:** one plane GeoTIFF (`write_plane`) with `dem_index.gpkg` (`index_rows`, `download_dem.write_index`). The runs of Alpha lie within 70 m of its west edge, so part of their grid has no heights; w11 lies at the east edge, more than 500 m from them;
  - **the lines and areas:** `way_profiles` with heights from `plane`, `way_elevation` for the areas, `ski_nature_merged.gpkg` with the layers named above (`test_build_dataset.py` shows how to write tiny GeoPackages). No `features_near_runs.gpkg`;
  - **the predictions:** `oof_predictions.csv` for w1, w2, w3, w10, w11 and all six models;
  - **the state of the test:** `closed`: no opening. `crashed`: an opening that was never completed (`evaluate_models.open_test`). `open`: a completed one (`complete_opening`), `predictions_all_runs.csv` for every run that is not dropped and `metrics.json` (`candidates_md5`, `inputs`, `confusion`). `refrozen`: as `open`, then other candidates are frozen with `refreeze=True` and `development.json` is written again with the md5 of the new candidates, while the two result files stay as they are;
  - with `quick=True` the files of training and evaluation are in `model/quick/`, w2 stands in for the out-of-resort test, and `predictions_all_runs.csv` also has rows for w4, w8 and w9, which must never be shown.

| osm_key | group, resort | status, split | rating | note |
|---|---|---|---|---|
| w1, w2 | g0, Alpha | model, dev | intermediate, advanced | w1 has two parts and is drawn uphill |
| w3 | g0, none | model, dev | easy | beside w2 |
| w4 | g0, Alpha | model, test_in | expert | `label_conflict` 1, `label_conflict_values` "advanced;expert" |
| w5, w6 | g0, Alpha | score_only | none, freeride | |
| w7 | g0, Alpha | dropped, R05 | easy | |
| w8, w9 | g1, Beta and none | model, test | advanced, intermediate | side by side |
| w10 | g2, none | model, dev | intermediate | |
| w11 | g0, none | model, dev | easy | far from every named run |
| w12 | g1, Beta | dropped, R11 | advanced | lies along w8: the same trail mapped twice |
| areas w95, w96 | near Alpha | | | w2 runs through w95; no line in w96, called "The Bowl" |
| lifts w90, w91 | along w1 | | | `chair_lift` "Big Chair", `zip_line` |

```python
def built(data_dir, *flags):
    rv.main(["--data-dir", str(data_dir), *flags])
    folder = mc.model_dir(data_dir, "--quick" in flags) / "resorts"
    files = [rv.read_js(p) for p in sorted(folder.glob("w*.js"))]
    return rv.read_js(folder / "index.js"), files, {r["k"]: r for f in files for r in f["runs"]}


SECRET = ("y", "raw", "also", "c", "p")


@pytest.mark.parametrize("state", ["closed", "crashed", "refrozen"])         # refrozen: the files of the earlier test are still there
def test_before_the_opening_no_test_run_shows_a_rating_or_a_prediction(tmp_path, state):
    index, files, runs = built(make_viewer_dir(tmp_path, state))
    assert sorted(runs) == sorted(f"w{i}" for i in range(1, 13)) and len(files) == 4 and not index["opened"]
    for key in ("w4", "w8", "w9"):
        assert runs[key]["kind"] == "held_back" and all(runs[key][f] is None for f in SECRET)
        assert "mixed_rating" not in runs[key]["w"]
    beta = next(p for p in (tmp_path / "model" / "resorts").glob("w*.js") if '"w8"' in p.read_text())
    assert "advanced" not in beta.read_text() and "intermediate" not in beta.read_text()      # nor does w12, the same run mapped twice
    assert runs["w12"]["drop"] == "R11" and runs["w12"]["y"] is None
    assert runs["w1"]["kind"] == "dev_unseen" and runs["w1"]["y"] == 1 and len(runs["w1"]["c"]) == 3
    assert runs["w5"]["c"] is runs["w5"]["p"] is runs["w6"]["c"] is runs["w6"]["p"] is None
    assert runs["w7"]["drop"] == "R05" and runs["w7"]["raw"] == "easy" and runs["w7"]["c"] is None


def test_ratings_of_held_back_runs_change_nothing_in_the_files(tmp_path):
    others = {"w4": "easy", "w8": "expert", "w9": "advanced", "w12": "easy"}
    folders = [make_viewer_dir(tmp_path / name, ratings=ratings) / "model" / "resorts" for name, ratings in (("a", {}), ("b", others))]
    (index, _, _), (other, _, _) = [built(folder.parents[1]) for folder in folders]
    assert index["candidates_md5"] != other["candidates_md5"]                # the ratings are part of the signature of the data
    assert {k for k in index if index[k] != other[k]} <= {"built", "frozen_at", "candidates_md5"}
    names = sorted(p.name for p in folders[0].glob("w*.js"))
    assert names and all((folders[0] / name).read_text() == (folders[1] / name).read_text() for name in names)
    one, two = [json.loads((folder / "manifest.json").read_text()) for folder in folders]
    assert {k for k in one if one[k] != two[k]} <= {"inputs", "candidates_md5", "frozen_at", "started", "finished", "bytes"}


def test_after_the_opening_test_runs_show_the_stored_prediction(tmp_path):
    data_dir = make_viewer_dir(tmp_path, "open")
    index, _, runs = built(data_dir)
    stored = pd.read_csv(data_dir / "model" / "predictions_all_runs.csv").set_index("osm_key")
    assert index["opened"] and [runs[k]["kind"] for k in ("w4", "w8", "w5")] == ["test_in", "test_out", "unrated"]
    for key in ("w8", "w5"):
        assert runs[key]["c"] == [stored.loc[key, f"candidate_{i}_class"] for i in (1, 2, 3)]
    assert (runs["w8"]["y"], runs["w5"]["y"], runs["w12"]["raw"]) == (2, None, "advanced") and "mixed_rating" in runs["w4"]["w"]


def test_a_quick_build_never_shows_a_real_test_run(tmp_path, monkeypatch):
    data_dir = make_viewer_dir(tmp_path, "open", quick=True)            # a real quick run records no opening; here only --quick protects
    monkeypatch.setattr(ev, "test_set_labels", lambda df, quick: df["osm_key"].map({"w2": "out"} if quick else {"w8": "out"}).fillna(""))
    index, _, runs = built(data_dir, "--quick")
    stored = pd.read_csv(data_dir / "model" / "quick" / "predictions_all_runs.csv").set_index("osm_key")
    assert not index["opened"] and index["quick"]
    assert all(runs[key]["kind"] == "held_back" and runs[key][f] is None for key in ("w4", "w8", "w9") for f in SECRET)
    assert runs["w2"]["kind"] == "pretend_test" and runs["w2"]["c"] == [stored.loc["w2", f"candidate_{i}_class"] for i in (1, 2, 3)]
    (data_dir / "model" / "quick" / "metrics.json").unlink()            # training alone has run
    index, _, runs = built(data_dir, "--quick")
    assert runs["w2"]["c"] is None and sum(entry["test"] for entry in index["resorts"]) == 0


def change_json(path, **changes):
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def change_table(path, **changes):                                         # column -> function of the table
    pd.read_csv(path).assign(**changes).to_csv(path, index=False)


def miscount(folder):
    confusion = json.loads((folder / "metrics.json").read_text())["confusion"]
    confusion["out"]["candidate_2"][2][3] += 1
    change_json(folder / "metrics.json", confusion=confusion)


@pytest.mark.parametrize("state, spoil, words", [
    ("open", lambda f: change_table(f / "predictions_all_runs.csv", prediction_type=lambda t: t["prediction_type"].mask(t["osm_key"] == "w1", "final")),
     "out-of-fold"),
    ("open", miscount, "the test shares of candidate_2"),
    ("open", lambda f: change_json(f / "metrics.json", candidates_md5="other"), "evaluate_models.py"),
    ("open", lambda f: (f / "metrics.json").unlink(), "evaluate_models.py"),
    ("open", lambda f: change_table(f / "oof_predictions.csv", raw_p0=lambda t: t["raw_p0"] / 2), "evaluate_models.py"),
    ("open", lambda f: change_table(f / "difficulty_model_data.csv", slope_p90_deg=lambda t: t["slope_p90_deg"] + 1), "restore"),
    ("closed", lambda f: change_table(f / "difficulty_model_data.csv", slope_p90_deg=lambda t: t["slope_p90_deg"] + 1), "run train_models.py again"),
    ("closed", lambda f: change_json(f / "development.json", candidates_md5="other"), "run train_models.py again")])
def test_predictions_that_cannot_be_trusted_stop_the_build(tmp_path, state, spoil, words):
    data_dir = make_viewer_dir(tmp_path, state)
    spoil(data_dir / "model")
    with pytest.raises(SystemExit, match=re.escape(words)):
        rv.main(["--data-dir", str(data_dir)])
    assert not (data_dir / "model" / "resorts").exists()


def test_shares_that_differ_from_the_stored_ones_are_named():
    right = {m: {"dev": [[3, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]} for m in ev.CANDIDATES}
    wrong = right | {"candidate_2": {"dev": [[3, 0, 0, 1], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]}}
    assert rv.share_problems(right, right) == []
    [problem] = rv.share_problems(wrong, right)
    assert "candidate_2" in problem and "oof_predictions.csv" in problem


ENTRY = set("key label name region named lat lon step n nearby areas dev test same others runs".split())
RUN = set("k n at kind y raw c p f w seen drop also m l".split())


def test_the_files_hold_what_the_schema_says(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    index, files, runs = built(data_dir)
    assert set(index) == set("built snapshot quick opened part candidates_md5 frozen_at credits classes models kinds warnings drops figures ranges "
                             "trust resorts".split())
    assert all(set(entry) == ENTRY for entry in index["resorts"]) and all(set(run) == RUN for run in runs.values())
    assert all(isinstance(run["y"], int | None) for run in runs.values()) and runs["w1"]["y"] == 1     # a class is an index: 1.0 would not do
    for file in files:
        assert set(file) == {"key", "epsg", "x0", "y0", "base", "terrain", "runs", "areas", "lifts"} and set(file["terrain"]) == {"step", "z"}
    assert len({entry["key"] for entry in index["resorts"]}) == len({entry["label"] for entry in index["resorts"]}) == len(files)
    assert all(isinstance(value, int) for run in runs.values() for part in run["l"] for value in part)       # none is missing or infinite
    alpha = next(f for f in files if any(r["k"] == "w1" for r in f["runs"]))
    [area], [lift] = alpha["areas"], alpha["lifts"]
    assert set(area) == {"k", "n", "at", "l"} and area["n"] == "The Bowl" and len(area["at"]) == 2 and area["l"][0][:3] == area["l"][0][-3:]
    assert set(lift) == {"k", "n", "t", "l"} and (lift["n"], lift["t"]) == ("Big Chair", "chair_lift")
    assert runs["w2"]["m"] == ["w2", "w202"] and runs["w1"]["m"] is None
    row = mc.read_table(data_dir / "model" / "difficulty_model_data.csv").set_index("osm_key").loc["w1"]
    columns = [figure["column"] for figure in index["figures"]]
    for column, value in zip(columns, runs["w1"]["f"], strict=True):
        assert value is None if pd.isna(row[column]) else value == pytest.approx(row[column]) if isinstance(value, float) else value == row[column], column
    oof = pd.read_csv(data_dir / "model" / "oof_predictions.csv").set_index(["osm_key", "model"])
    for m, thousandths in enumerate(runs["w1"]["p"], start=1):
        assert np.array(thousandths) == pytest.approx(1000 * oof.loc[("w1", f"candidate_{m}"), ["p0", "p1", "p2", "p3"]].to_numpy(float), abs=0.51)
    names = {entry["name"]: entry for entry in index["resorts"]}
    far = next(entry for entry in index["resorts"] if entry["runs"] == "w11")
    assert names["Alpha"]["others"] == [far["label"]] and names["Beta"]["others"] == []
    manifest = json.loads((data_dir / "model" / "resorts" / "manifest.json").read_text())
    assert set(manifest) == set("inputs data_rules_hash page_rules_hash quick opened candidates_md5 frozen_at openings resorts entries runs runs_by_kind "
                                "runs_nearby areas_shown areas_far coarse_ground match bytes started finished".split())


def test_geometry_is_right(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    _, files, runs = built(data_dir)
    alpha = next(f for f in files if any(r["k"] == "w1" for r in f["runs"]))
    x, y, z = np.array(runs["w1"]["l"][0]).reshape(-1, 3).T / 10
    assert z + alpha["base"] == pytest.approx(fx.plane(x + alpha["x0"], y + alpha["y0"]), abs=0.2)
    assert len(runs["w1"]["l"]) == 2 and z[0] > z[-1]                       # drawn uphill, stored downhill
    row = pd.read_csv(data_dir / "model" / "difficulty_model_data.csv").set_index("osm_key").loc["w1"]
    assert runs["w1"]["at"] == pytest.approx([row["lat"], row["lon"]], abs=1e-5)
    grid, step = np.array(alpha["terrain"]["z"], float), alpha["terrain"]["step"]          # null becomes NaN
    known = np.isfinite(grid)
    rows, columns = np.flatnonzero(known.any(axis=1)), np.flatnonzero(known.any(axis=0))
    j, i = rows[len(rows) // 2], columns[len(columns) // 2]                 # away from the edges of the raster on both sides
    assert grid[j, i] / 10 + alpha["base"] == pytest.approx(fx.plane(alpha["x0"] + i * step, alpha["y0"] + j * step), abs=0.2)
    assert np.isnan(grid).any() and [lift["k"] for lift in alpha["lifts"]] == ["w90"] and len(alpha["lifts"][0]["l"]) == 6


def test_runs_that_would_be_missed_are_shown_and_counted(tmp_path):
    data_dir = make_viewer_dir(tmp_path)
    index, files, runs = built(data_dir)
    alpha = next(f for f in files if any(r["k"] == "w1" for r in f["runs"]))
    entry = next(e for e in index["resorts"] if e["name"] == "Alpha")
    assert [a["k"] for a in alpha["areas"]] == ["w96"] and entry["areas"] == 1 and "w96" in entry["runs"].split()
    assert "nearby" in runs["w3"]["w"] and entry["nearby"] == 1 and "w3" in entry["runs"].split()
    far = next(e for e in index["resorts"] if "w11" in e["runs"].split())
    assert not far["named"] and far["n"] == 1 and "nearby" not in runs["w11"]["w"]
    manifest = json.loads((data_dir / "model" / "resorts" / "manifest.json").read_text())
    assert (manifest["runs_nearby"], manifest["areas_shown"], manifest["areas_far"]) == (2, 1, 0)      # w3 and w9


@pytest.mark.parametrize("state, quick", [("closed", False), ("open", False), ("open", True)])
def test_counts_in_the_index_equal_the_stored_results(tmp_path, monkeypatch, state, quick):
    data_dir = make_viewer_dir(tmp_path, state, quick)
    if quick:
        monkeypatch.setattr(ev, "test_set_labels", lambda df, quick: df["osm_key"].map({"w2": "out"}).fillna(""))
    index, _, _ = built(data_dir, *["--quick"] * quick)
    folder = mc.model_dir(data_dir, quick)
    oof = pd.read_csv(folder / "oof_predictions.csv")
    own = oof[~oof["osm_key"].isin(["w2"] if quick else [])]                # in quick mode w2 is a test run
    for m, name in enumerate(ev.CANDIDATES):
        rows = own[own["model"] == name]
        predicted = rows[["p0", "p1", "p2", "p3"]].to_numpy()
        assert sum(e["same"]["dev"][m] for e in index["resorts"]) == (predicted.argmax(axis=1) == rows["y"]).sum()
        assert sum(band["n"] for band in index["trust"][m]) == len(rows) == sum(e["dev"] for e in index["resorts"])
        assert sum(band["same"] for band in index["trust"][m]) == sum(e["same"]["dev"][m] for e in index["resorts"])
        if state == "open":
            confusion = json.loads((folder / "metrics.json").read_text())["confusion"]
            assert sum(e["same"]["test"][m] for e in index["resorts"]) == sum(np.trace(confusion[s][name]) for s in ("out", "in"))
            assert sum(e["test"] for e in index["resorts"]) == sum(np.sum(confusion[s][name]) for s in ("out", "in"))


def test_what_a_run_is_compared_with_never_uses_a_test_run(tmp_path):
    before, after = [built(make_viewer_dir(tmp_path / state, state))[0] for state in ("closed", "open")]
    assert before["ranges"] == after["ranges"] and before["trust"] == after["trust"]
    row = mc.read_table(tmp_path / "open" / "model" / "difficulty_model_data.csv").set_index("osm_key").loc[["w3", "w11"], "length_m"]   # the easy ones
    assert before["ranges"]["length_m"][0] == pytest.approx([np.percentile(row, 10), np.percentile(row, 90)])
    assert "gladed" not in before["ranges"] and before["ranges"]["length_m"][3] == [None, None]                 # no expert development run


def test_conventions(tmp_path, monkeypatch):
    data_dir = make_viewer_dir(tmp_path)
    model, run = data_dir / "model", lambda *flags: rv.main(["--data-dir", str(data_dir), *flags])
    folder, part = model / "resorts", model / "resorts_part"
    run("--report")
    assert not folder.exists()
    run()
    times = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    run()
    assert {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == times
    for gone in (next(folder.glob("w*.js")), folder / "index.js"):             # one at a time: each is built again
        gone.unlink()
        run()
        assert gone.exists() and set(times) == {p.name for p in folder.iterdir()}, gone.name
    (folder / "w999.js").write_text("a resort that is gone")
    run("--force")
    assert set(times) == {p.name for p in folder.iterdir()}
    for name, key in (("beta", "w8"), ("alpha", "w1")):                        # another choice is not up to date
        run("--resorts", name)
        [file] = part.glob("w*.js")
        assert key in {r["k"] for r in rv.read_js(file)["runs"]}
    with pytest.raises(SystemExit, match="Alpha"):
        run("--resorts", "alpah")
    assert "12345" not in (folder / "index.js").read_text()                    # train_metrics of the made-up development.json
    monkeypatch.setattr(rv, "MAX_FILE_MB", 0)
    with pytest.raises(SystemExit, match="MB"):
        run("--force")
    assert set(times) == {p.name for p in folder.iterdir()} and not list(model.glob("tmp_*"))      # a failed check leaves the old files alone
    source = Path(rv.__file__).read_text(encoding="utf-8")
    assert "ordinal_models" not in source and "joblib" not in source
```

(`test_ratings_of_held_back_runs_change_nothing_in_the_files` is the guard of the whole rule: it builds the same resorts twice with other ratings of the held-back runs and of w12, and nothing but times, signatures and md5s may differ. The set of keys of `index.js`, `ENTRY`, `RUN` and the manifest is the contract with Tasks 27, 28, 31 and 32.)

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_resort_viewer.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Build the data files of the 3D resort viewer"`
- [ ] **Step 6 (controller): Quick results on the real data**, outside the sandbox, with `--data-dir "$D"`. A quick build never shows a rating or a prediction of a real test run, so this is safe before the test sets are opened.
  1. `build_dataset.py`, then `clean_dataset.py`. `model_config.py` changed after they last ran, and `train_models.py` stops, also with `--quick`, when the cleaning was made with other rules.
  2. `train_models.py --quick`, then `evaluate_models.py --quick` (Task 22 changed the metrics).
  3. `resort_viewer.py --quick --resorts "Alta Ski Area" "Loon Mountain"`, for the browser checks of Tasks 27 and 28.

### Task 27: The 3D page: the scene, the two boxes, picking and the address

**Files:**
- Create: `difficulty_model/resort_page.py`, `difficulty_model/tests/test_resort_page.py`
- Modify: `difficulty_model/resort_viewer.py` (write the page; `page_rules_hash`), `difficulty_model/tests/test_resort_viewer.py`

**Interfaces:**
- Consumes: the data files as in "Artifact schemas (Part F)"; `model_dashboard.PAGE_CSS`, `THEME_JS`, `top_bar`, `freeze_line`, the colours; `plotly.offline.get_plotlyjs()`.
- Produces:
  - `resort_page.LOGIC_JS: str`: functions without any access to the page, so that they can be tested; `resort_page.PAGE_JS: str`: everything that touches the page or plotly.
  - `resort_page.page_html(plotly_js: str, css: str, theme_js: str, bar: str, freeze: str, colors: dict, folder: str, quick: bool) -> str`; `theme_js` goes into the head; `freeze` is `freeze_line(frozen, metrics, quick)`; `folder` is `resorts` or `resorts_part`; `colors` = `{"classes": GROUND_CLASS_COLORS, "differences": DIFFERENCE_COLORS, "bands": BAND_COLORS, "signs": CLASS_SIGNS}`.
  - `resort_viewer.page_rules_hash()`: md5 of `resort_page.py`, `model_dashboard.py` and the plotly version. When the data files are up to date but the page is missing or its hash differs from the one in the manifest, `main` writes the page again, notes the new hash in the manifest and leaves the data files alone.

Functions of `LOGIC_JS` in this task (runs are the `RUN` objects of the schema, `m` = 0, 1 or 2 for the candidate):

| Function | Returns |
|---|---|
| `toMetres(file, kinds)` | the resort file with everything in metres: `step`, `z` (heights above sea level), and `runs`, `areas`, `lifts` whose `l` holds x, y from the origin and heights above sea level. Every run also gets `evidence` from `kinds` (the index's), every area `kind` "area", `evidence` "" and `y`, `c`, `p`, `f` null, so that the other functions can take both. Called once when a file is loaded; **every other function works in metres** |
| `difference(run, m)` | model class minus official class, null if either is missing |
| `groupOf(run, mode, m)` | the colour group: `c0`-`c3` or `none` in modes `official` and `model`; a key of `DIFFERENCE_COLORS` in mode `diff`; a dropped run or an area is `none` in every mode |
| `legendCounts(runs, mode, m)` | colour group -> `{dev, test, other}`: runs by evidence, never added up |
| `shade(z, step)` | per grid node 0-1: light from the north-west at 45 degrees, from true heights; null where there is no height |
| `surfaceAt(resort, x, y)` | height of the drawn ground between the nodes, null beside a gap |
| `aspect(ranges, factor)` | plotly's `aspectratio` for `{x: [min, max], y: ..., z: ...}` in metres: at factor 1 a metre is as long on all three axes, the longer side of the ground is 2 |
| `centreOn(point, ranges, factor)` | the camera's `center` for a point in metres |
| `exaggerationNote(factor)` | "Heights 1x: true to scale" or "Heights 2x: slopes look steeper than they are" |
| `matches(text, items)` | the items (`{key, label}`) whose label holds every word of the text; case and accents ignored; labels that start with the text first, then whole words, then the given order; all of them for an empty text |
| `pick(text, items)` | the one item meant: the one with this key (`w123` or `123`), else the only one whose label equals the text, else the only match, else null |
| `runLabels(runs, figures, classes)` | `[{key, label}]`: "Easy Rider, easy [w5]"; a repeated or missing name also gets length and top height; instead of the class: "no rating", "freeride", "rating held back", "left out" or "mapped as an area" |
| `readHash(text)` / `writeHash(state)` | the address part and back; an unknown value gives the default; without a valid `model` it is null, and the page takes the model with `recommended` true |

`LOGIC_JS` uses the plain language only: the engine of the tests has no `document`, no `window` and no `URLSearchParams`.

**What the page does.** Controls by id, which the tests look for: `resort`, `resort-list`, `run`, `run-list`, `mode`, `model`, `only` (checkbox), `official-class`, `exaggeration` (1, 1.5, 2), `exaggeration-note`, `reset`, `plot`, `legend`, `message`.

1. **Resort box and run box.** Each is a text field with a list of its own below it (`role="combobox"` and `role="listbox"`), not a `<datalist>`: a datalist shows only what matches the text already in the field, so with a resort chosen it would offer that resort alone, and it looks and filters differently in every browser. On focus the text is selected and the whole list opens; typing filters it (`matches`); arrow keys move, a click chooses, Esc closes. Enter chooses the marked row, else what `pick` finds, else the first row of the list when the text finds at least one (rounds P and the fix wave of the final review; with no match nothing changes). Resorts in the order: named before unnamed, then with development runs first, then by name. The run list also holds the areas. A run id typed alone works for a run of any resort. Without an address the page opens the named resort with the most development runs.
2. **Drawing.** Ground: one `surface`, warm grey from `#d6d3cc` (shade) to `#f0eee9` (lit) in both themes, coloured by `shade` with flat lighting (ambient 1, diffuse 0), so that black runs stay readable and the look does not change with the exaggeration. The shade is worked out in the page, which saves about 30 MB of files (estimate). Background of the scene: `#7f9ab2` in both themes, so that the edge of the cut-out ground is clear (contrast to the ground 2.0 and 2.5). Lines: **one `scatter3d` trace per colour group**, runs separated by nulls, never one per run; plus one faint trace for filtered-out runs, one for lifts (`#3d5a73`, dashed), one for the outlines of areas (`#5c5953`, thin), three for the selected run (a dark edge `#191919`, yellow `#ffd400`, its own colour; yellow alone has a contrast of only 1.0 to 1.2 to the ground), one for the scale bar. No more than 14 traces in all.
3. **North and scale.** "N" at the middle of the north edge, and a bar of 200 m, 500 m, 1 km or 2 km, whichever is nearest to a quarter of the width, on the south edge with its length.
4. **Lines lie on the ground.** Between the nodes the drawn ground differs from the true height (at a step of 81 m: median 1.5 m, p95 7.2 m). A vertex is drawn at the larger of its own height and `surfaceAt`, plus 4 m, and an extra vertex is added every 25 m. All figures come from the data, never from the picture. Always under the view: "Ground drawn every 25 m; shorter steep pitches are smoothed. Judge steepness by the profile." with the step of this resort.
5. **True scale.** `aspectmode: "manual"` with `aspect`. 1x is the default. `exaggerationNote` is always visible. The camera stays where it is when mode, model, filter or exaggeration change (`uirevision`); the centre on a selected run is worked out again after the exaggeration changed.
6. **Modes:** `diff` (default; `DIFFERENCE_COLORS`, line width 8 for two or more classes apart, 5 for one, 2 for the same and for nothing to compare), `official`, `model` (`GROUND_CLASS_COLORS`, width 5, expert 6). The legend shows sign, name and number of runs per colour, development and test runs apart ("12 development, 3 test, 2 without a comparison"), on a strip in the colour of the ground. A run with nothing to compare is dotted, dropped runs too, in grey.
7. **Filters:** `only` (runs the chosen model rates differently) and `official-class`. Runs filtered out become faint and thin, not invisible.
8. **Picking.** The page finds the run nearest to the pointer itself, by projecting the vertices to the screen, as `pickAt` in `viewer-proto/proto.html`. Plotly's own events are not used, because the ground takes many of them: with the pointer exactly on a run they named it 26 times out of 42 (scout A). A click selects, a click on the ground changes nothing (round P: Esc and emptying the Run field clear the choice), moving over a run shows its name, rating and prediction.
9. **Address** as in the schema, read on load and on Back. A run key that no resort holds says so. Errors are visible in `message`: a data file that does not load gives a message with its name, not an empty view.
10. The freeze line is under the title; in quick mode a page-wide "smoke test, not results" banner; at the foot the `credits`.

**Not built** (say so in the report, do not add): side-by-side views, colouring runs by steepness in 3D, map tiles or satellite images, buttons to mark a verdict, more keyboard shortcuts, a button that copies the address.

- [ ] **Step 1: Write the failing tests**

The macOS JavaScript engine is at `/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc`; it exits with 3 on an uncaught error. Tests that need it are skipped where it does not exist. The expected values below were checked with it.

```python
def run_js(tmp_path, code):                    # what the last line prints, as Python values
    file = tmp_path / "t.js"
    file.write_text(rp.LOGIC_JS + "\n" + code)
    done = subprocess.run([JSC, str(file)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout
    return json.loads(done.stdout.splitlines()[-1])


RUNS_JS = """const R=[["w1","dev_unseen","dev",1,[2],[[100,310,590,0]]],["w2","dev_unseen","dev",1,[1],[[50,900,50,0]]],
 ["w3","dev_unseen","dev",3,[1],[[0,600,300,100]]],["w4","dev_unseen","dev",2,[1],[[0,520,450,30]]],["w5","unrated","",null,[2],[[0,0,1000,0]]],
 ["w6","held_back","",null,null,null],["w7","dropped","",1,null,null],["w8","test_out","test",0,[1],[[200,800,0,0]]]]
 .map(([k,kind,evidence,y,c,p])=>({k,kind,evidence,y,c,p}));"""


@needs_jsc
def test_colour_groups(tmp_path):
    got = run_js(tmp_path, RUNS_JS + 'print(JSON.stringify(["diff","official","model"].map(mode=>R.map(r=>groupOf(r,mode,0)))))')
    assert got == [["harder1", "same", "easier2", "easier1", "none", "none", "none", "harder1"],
                   ["c1", "c1", "c3", "c2", "none", "none", "none", "c0"],       # w7 is left out: no colour of a class, though it has a rating
                   ["c2", "c1", "c1", "c1", "c2", "none", "none", "c1"]]


@needs_jsc
def test_the_legend_counts_development_and_test_runs_apart(tmp_path):
    got = run_js(tmp_path, RUNS_JS + 'print(JSON.stringify([legendCounts(R,"diff",0),legendCounts(R,"model",0).c2]))')
    assert got[0]["harder1"] == {"dev": 1, "test": 1, "other": 0} and got[0]["none"] == {"dev": 0, "test": 0, "other": 3}
    assert got[1] == {"dev": 1, "test": 0, "other": 1}


@needs_jsc
def test_a_loaded_file_is_in_metres(tmp_path):
    got = run_js(tmp_path, """const F={x0:500000,y0:4800000,base:2000,terrain:{step:10,z:[0,1,2,3].map(j=>[0,1,2,3].map(i=>1000+30*i-20*j))},
         runs:[{k:"w1",kind:"test_in",l:[[120,170,1002,300,0,1090]]}],areas:[{k:"w8",l:[[0,0,1000,300,0,1090]]}],lifts:[{k:"w9",l:[0,0,1000,300,300,1030]}]};
        F.terrain.z[3][3]=null; const M=toMetres(F,{test_in:{evidence:"test"}});
        print(JSON.stringify([M.step,M.z[0][1],M.z[3][3],M.runs[0].l,M.areas[0].l,M.lifts[0].l,surfaceAt(M,12,17),shade(M.z,M.step)[1][1],
          M.runs[0].evidence,["diff","official","model"].map(mode=>groupOf(M.areas[0],mode,0)),runLabels(M.areas,[],[])[0].label]))""")
    assert got[:3] == [10, 2103, None]
    assert got[3] == [[12, 17, pytest.approx(2100.2), 30, 0, 2109]] and got[4] == [[0, 0, 2100, 30, 0, 2109]] and got[5] == [0, 0, 2100, 30, 30, 2103]
    assert got[6] == pytest.approx(2100.2) and got[7] == pytest.approx(0.9004, abs=1e-4)      # the vertex lies on the drawn ground
    assert got[8:] == ["test", ["none"] * 3, "Unnamed, mapped as an area [w8]"]               # an area needs no other care from the page


@needs_jsc
def test_shade_and_ground_height(tmp_path):
    got = run_js(tmp_path, """const plane=(a,b)=>[0,1,2,3].map(j=>[0,1,2,3].map(i=>100+a*10*i+b*10*j));
        const flat=shade(plane(.3,-.2),10).flat();
        print(JSON.stringify([Math.max(...flat)-Math.min(...flat),shade(plane(.3,-.3),10)[1][1],shade(plane(-.3,.3),10)[1][1],
          surfaceAt({step:10,z:plane(.3,-.2)},12,17),surfaceAt({step:10,z:[[1,null],[1,1]]},5,5),shade([[1,null],[1,1]],10)[0][1]]))""")
    assert got[0] < 1e-9                                         # a plane has one shade, edges included
    assert got[1] > 0.9 > 0.4 > got[2]                           # facing the light, and away from it
    assert got[3] == pytest.approx(100.2) and got[4] is None and got[5] is None


@needs_jsc
def test_one_metre_is_as_long_on_every_axis(tmp_path):
    got = run_js(tmp_path, """const G={x:[0,4000],y:[0,2000],z:[1500,2500]},P={x:4000,y:1000,z:1500};
        print(JSON.stringify([aspect(G,1),aspect(G,2),centreOn(P,G,1),centreOn(P,G,2),[1,1.5,2].map(exaggerationNote)]))""")
    assert got[0] == {"x": 2, "y": 1, "z": 0.5} and got[1] == {"x": 2, "y": 1, "z": 1}        # 4,000, 2,000 and 1,000 m; then only height doubles
    assert got[2] == {"x": 1, "y": 0, "z": -0.25} and got[3] == {"x": 1, "y": 0, "z": -0.5}
    assert got[4] == ["Heights 1x: true to scale", "Heights 1.5x: slopes look steeper than they are", "Heights 2x: slopes look steeper than they are"]


@needs_jsc
def test_finding_a_resort(tmp_path):
    got = run_js(tmp_path, """const E=["Heavenly Hill, NY","Heavenly Mountain Resort, CA","Mont Orford, QC","Domaine à Liguori, QC","Big Bear, CA"]
          .map((label,i)=>({key:"w"+(i+1),label})), key=e=>e&&e.key;
        print(JSON.stringify([key(pick("heavenly",E)),matches("heavenly",E).map(key),key(pick("heavenly mountain",E)),key(pick("orford MONT",E)),
          key(pick("domaine a",E)),key(pick("nowhere",E)),matches("",E).length,matches("ca",E).map(key)]))""")
    assert got == [None, ["w1", "w2"], "w2", "w3", "w4", None, 5, ["w2", "w5"]]       # two match "heavenly": the list stays open


@needs_jsc
def test_finding_a_run(tmp_path):
    got = run_js(tmp_path, """const F=[{column:"length_m"},{column:"ele_max"}],C=["easy","intermediate","advanced","expert"];
        const R=[["w1","Lower Mine",1,"dev_unseen",[900,2300]],["w22","Lower Mine",2,"dev_unseen",[640,2310]],["w2",null,null,"held_back",[640,2310]],
                 ["w5","Easy Rider",0,"test_out",[1200,2000]],["r4","Bowl",null,"area",null]].map(([k,n,y,kind,f])=>({k,n,y,kind,f}));
        const L=runLabels(R,F,C),key=e=>e&&e.key;
        print(JSON.stringify([L.map(e=>e.label),key(pick("w2",L)),key(pick("22",L)),key(pick("lower mine",L)),key(pick("rider",L)),key(pick("unnamed",L))]))""")
    assert got == [["Lower Mine, 900 m, top 2,300 m, intermediate [w1]", "Lower Mine, 640 m, top 2,310 m, advanced [w22]",
                    "Unnamed, 640 m, top 2,310 m, rating held back [w2]", "Easy Rider, easy [w5]", "Bowl, mapped as an area [r4]"],
                   "w2", "w22", None, "w5", "w2"]


@needs_jsc
def test_address(tmp_path):
    got = run_js(tmp_path, """const s={resort:"w1",run:"w9",model:3,mode:"diff",only:1,cls:2,x:1.5};
        print(JSON.stringify([readHash(writeHash(s)),readHash("#run=w9").run,readHash("#mode=nonsense").mode,readHash("#x=7").x,
          readHash("#run=w9").model,readHash("#model=9").model]))""")
    assert got == [{"resort": "w1", "run": "w9", "model": 3, "mode": "diff", "only": 1, "cls": 2, "x": 1.5}, "w9", "diff", 1, None, None]


@needs_jsc
def test_scripts_have_no_syntax_errors(tmp_path):
    (tmp_path / "s.js").write_text("\n".join([md.THEME_JS, rp.LOGIC_JS, rp.PAGE_JS]))        # together, as on the page: a name used twice is an error
    done = subprocess.run([JSC, "-e", f'checkSyntax("{tmp_path / "s.js"}")'], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


COLORS = {"classes": md.GROUND_CLASS_COLORS, "differences": md.DIFFERENCE_COLORS, "bands": md.BAND_COLORS, "signs": md.CLASS_SIGNS}
FREEZE = "Models frozen 2026-12-23, 1a2b3c4d. The test sets have not been opened yet."


def html_of(folder="resorts", quick=False):
    return rp.page_html("/* plotly.js v0 */", md.PAGE_CSS, md.THEME_JS, md.top_bar("resorts"), FREEZE, COLORS, folder, quick)


def test_the_page_has_every_control_and_loads_nothing_from_the_network():
    html = html_of(quick=True)
    for name in ("resort", "resort-list", "run", "run-list", "mode", "model", "only", "official-class", "exaggeration", "exaggeration-note",
                 "reset", "plot", "legend", "message"):
        assert f'id="{name}"' in html
    assert "<datalist" not in html and html.count('role="combobox"') == html.count('role="listbox"') == 2
    assert re.findall(r'<script[^>]+src="([^"]+)"', html) == ["resorts/index.js"] and FREEZE in html
    assert md.THEME_JS in html[:html.index("</head>")] and "smoke test, not results" in html and "smoke test, not results" not in html_of()
    assert "fetch(" not in html and "XMLHttpRequest" not in html and not re.search(r'<(img|link|iframe)\b[^>]*(src|href)="(https?:)?//', html)
    assert re.search(r'<option value="1" selected>', html[html.index('id="exaggeration"'):])
    assert all(color in html for color in (*md.GROUND_CLASS_COLORS, *md.DIFFERENCE_COLORS.values(), *md.BAND_COLORS["light"], *md.BAND_COLORS["dark"]))


# in test_resort_viewer.py
def test_the_page_is_built_again_on_its_own(tmp_path, monkeypatch):
    data_dir = make_viewer_dir(tmp_path)
    page, index = data_dir / "model" / "difficulty_model_resorts.html", data_dir / "model" / "resorts" / "index.js"
    built(data_dir)
    first, data = page.read_text(encoding="utf-8"), index.stat().st_mtime_ns
    assert first.count("plotly.js v") == 1 and md.top_bar("resorts") in first and "The test sets have not been opened yet." in first
    page.unlink()                                                              # the page is missing
    built(data_dir)
    assert page.read_text(encoding="utf-8") == first
    page.write_text("an older page")
    monkeypatch.setattr(rv, "page_rules_hash", lambda: "changed")              # the page's code changed
    built(data_dir)
    assert page.read_text(encoding="utf-8") == first and index.stat().st_mtime_ns == data        # the data files were left alone
    written = page.stat().st_mtime_ns
    built(data_dir)
    assert page.stat().st_mtime_ns == written


@pytest.mark.parametrize("state, quick, words", [
    ("closed", False, r"have not been opened yet\."), ("crashed", False, r"were opened on [\d-]+, but the results are not finished\."),
    ("refrozen", False, r"were opened for earlier candidates;"), ("open", False, r"were opened on [\d-]+\."), ("open", True, r"real test sets stay closed\.")])
def test_the_page_says_how_far_the_final_test_is(tmp_path, monkeypatch, state, quick, words):
    if quick:
        monkeypatch.setattr(ev, "test_set_labels", lambda df, quick: df["osm_key"].map({"w2": "out"}).fillna(""))
    data_dir = make_viewer_dir(tmp_path, state, quick)
    built(data_dir, *["--quick"] * quick)
    assert re.search(words, (mc.model_dir(data_dir, quick) / "difficulty_model_resorts.html").read_text(encoding="utf-8"))
```

(`test_scripts_have_no_syntax_errors` checks the three scripts as one text, because on the page they share one scope: a name used twice stops the page.)

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_resort_page.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Start from `viewer-proto/proto.html`; it draws, picks and recentres correctly, but recentring is wrong after the exaggeration changed: use `centreOn`.
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS. Report the size of the page.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add the 3D resort page"`
- [ ] **Step 6 (controller): Try it in a browser** before Task 28 builds on it. `resort_viewer.py --data-dir "$D" --quick --resorts "Alta Ski Area" "Loon Mountain"`, then open `difficulty_model_resorts_part.html` through a local web server in the Browser pane (see "The 3D page in a browser"; `resorts_part/` goes with it). The console must be empty. Choose "alta" by typing; choose a run by name, one by its id, one by a click in 3D; switch the three modes, both filters, the exaggeration and the theme; reload the address. Send what is wrong back to the implementer.

### Task 28: The 3D page: panel, profile, shares and disagreements

**Files:**
- Modify: `difficulty_model/resort_page.py`, `difficulty_model/tests/test_resort_page.py`

**Interfaces:**
- Consumes: `LOGIC_JS`, `PAGE_JS`, `page_html` of Task 27; `kinds`, `warnings`, `drops`, `figures`, `ranges` and `trust` of the index.
- Produces the controls `panel`, `profile`, `tiles`, `evidence`, `list`, `note`, and in `LOGIC_JS`:

| Function | Returns |
|---|---|
| `counts(runs, m, evidence)` | `{n, same, harder, easier, within_one, within_two}` as numbers of runs with this evidence (`"dev"` or `"test"`) |
| `shareText(k, n)` | "67% (41 of 61 runs)"; under 8 runs "5 of 7 runs" |
| `disagreements(runs, m, evidence)` | osm_keys of the runs with this evidence, most classes apart first, then the smallest probability given to the official class |
| `trustText(trust, m, run)` | "" for a run without a prediction, whatever its kind; "On development runs, predictions this sure matched the official rating in 62% of 3,410 runs."; for unrated and freeride runs "Extrapolation: there are no comparable runs with a rating."; "" where no development run was that sure |
| `profileOf(run)` | per part a list of `{from, to, z0, z1, degrees}`: distance along the run in metres, heights, angle along the run (below 0 = climbing) |
| `bandOf(degrees)` | 0-4 (under 10, 10-20, 20-30, 30-40, 40 and more), -1 for climbing |

1. **Panel of the selected run**, top to bottom: name; links (OpenStreetMap page, its history, map at `at`, one per merged piece); badge and sentence of its kind (for `unrated` and `freeride` followed by "The model trained on other runs of this resort." or "The model never saw this resort.", from `seen`; for `dropped` by the text of its rule from `drops`); verdict ("Official: Intermediate. Model: Advanced, one class harder. The model gave Intermediate 31%."); per candidate its class and a bar of the four probabilities with the official class outlined, and whether the three agree with each other; `trustText`; the figures, with a small strip that shows the middle 80% of development runs of each class (`ranges`); the elevation profile; the warnings (`mixed_rating` followed by the ratings of `also`). Text of the page: "What this run looks like", never "why the model said so". Group ranks are worded "steeper than 82% of the 143 runs in and around this resort". A run mapped as an area shows name, links and badge only.
2. **Profile** (`profile`): height over distance, always downhill to the right, filled by steepness along the run with `BAND_COLORS` of the theme, climbs in grey, parts apart, its own scale printed. The 3D view smooths short pitches; the profile is what steepness is judged by.
3. **Tiles of the resort** for the chosen model: same, harder, easier, within 1, within 2, average difference, each share with `shareText`. Default: development runs if there are any, else test runs; `evidence` switches between the two for the tiles, the table and the list, and nothing adds them up. Under 20 rated runs: "too few runs to judge this resort". When the average difference passes 0.3: "Most differences here go one way. The resort may simply rate harder (or softer) than others." A 4 by 4 table of official against predicted class, folded. Below them: "Harder (higher) = the most probable class of the model is above the official rating; easier (lower) = below it. Within 1 and within 2 include the runs rated the same."
4. **List of disagreements**, sortable, in the order of `disagreements`; clicking or pressing Enter selects the run. Keys `n` / `p` step through it, `Esc` clears; they do nothing while a text field has the focus. Stepping replaces the address and adds no history entry.
5. **Honest notes** (`note`): "Where the ground is cut away, no heights were fetched; it is not flat." (heights exist only within about 300 m of runs and lifts); a banner when most runs of the resort rest on 30 m data; on a resort of the final test "Look, but do not tune the model from what you see here"; when the resort has `held_back` runs "12 runs are kept for the final test: their ratings and predictions are held back" (how far the test is stands in the freeze line, so this sentence is true in every state); when `others` is not empty "The model compares these runs with those of the whole area: this resort, Brighton, Solitude.", with the labels of `others`; when `named` is False "No resort name in OpenStreetMap; called after a mapped place nearby"; the counts of runs without a rating, of those left out, of runs mapped only as areas and of `nearby` runs ("12 runs have no resort name in OpenStreetMap and are shown here because this is the nearest resort").

- [ ] **Step 1: Write the failing tests** (`RUNS_JS`, `run_js`, `html_of` from Task 27)

```python
@needs_jsc
def test_counting_and_ordering(tmp_path):
    got = run_js(tmp_path, RUNS_JS + """print(JSON.stringify([counts(R,0,"dev"),counts(R,0,"test"),disagreements(R,0,"dev"),disagreements(R,0,"test"),
        shareText(41,61),shareText(5,7),shareText(2114,3410)]))""")
    assert got[0] == {"n": 4, "same": 1, "harder": 1, "easier": 2, "within_one": 3, "within_two": 4}       # w5, w6 and w7 have nothing to compare
    assert got[1] == {"n": 1, "same": 0, "harder": 1, "easier": 0, "within_one": 1, "within_two": 1}       # never added to the development runs
    assert got[2:4] == [["w3", "w1", "w4"], ["w8"]]              # two classes apart; then 31% before 45% for the official class
    assert got[4:] == ["67% (41 of 61 runs)", "5 of 7 runs", "62% (2,114 of 3,410 runs)"]


@needs_jsc
def test_how_far_a_prediction_can_be_trusted(tmp_path):
    got = run_js(tmp_path, """const T=[[{from:0.25,to:0.6,n:10,same:4},{from:0.6,to:0.7,n:3410,same:2114},{from:0.7,to:1,n:0,same:0}]];
        const r=(kind,p,c)=>({kind,c,p:p&&[p]});
        print(JSON.stringify([trustText(T,0,r("dev_unseen",[100,650,200,50],[1])),trustText(T,0,r("freeride",[0,0,300,700],[3])),
          trustText(T,0,r("test_out",[0,0,0,1000],[3])),trustText(T,0,r("held_back",null,null)),trustText(T,0,r("unrated",null,null))]))""")
    assert got == ["On development runs, predictions this sure matched the official rating in 62% of 3,410 runs.",
                   "Extrapolation: there are no comparable runs with a rating.", "", "", ""]


@needs_jsc
def test_profile_and_steepness_bands(tmp_path):
    got = run_js(tmp_path, """const P=profileOf({l:[[0,0,100,30,40,50,30,80,60],[0,0,40,0,10,40]]});
        print(JSON.stringify([P.map(part=>part.map(s=>[s.from,s.to,Math.round(s.degrees*10)/10,bandOf(s.degrees)])),[9.9,10,39.9,40,90].map(bandOf)]))""")
    assert got == [[[[0, 50, 45, 4], [50, 90, -14, -1]], [[90, 100, 0, 0]]], [0, 1, 3, 4, 4]]        # 50 m along and 50 m down; then a climb


def test_the_page_has_the_panel_and_its_notes():
    html = html_of()
    assert all(f'id="{name}"' in html for name in ("panel", "profile", "tiles", "evidence", "list", "note"))
    for words in ("no heights were fetched", "do not tune the model", "kept for the final test", "too few runs to judge", "What this run looks like",
                  "compares these runs with those of the whole area", "The model never saw this resort", "The model trained on other runs of this resort"):
        assert words in html
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_resort_page.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Show ratings, profile and disagreements on the 3D page"`
- [ ] **Step 6 (controller): Try it in a browser** with the two resorts of Task 27 Step 6 and in the same way (a local web server; headless Chrome for pictures of single addresses): the panel of a development run, of one held back, of one left out and of an area; the profile; the tiles against a count of the list; `n`, `p` and `Esc`; both themes; an empty console.

### Task 29: Process pages: the frame and the data pipeline

**Files:**
- Create: `difficulty_model/process_text.py`, `difficulty_model/process_pages.py`, `difficulty_model/tests/test_process_pages.py`

**Interfaces, `process_text.py`** (every sentence of the pages is here, none in `process_pages.py`):

```python
@dataclass(frozen=True)
class Setting:
    label: str                                # the constant's name, or plain words where there is no constant
    module: str = ""                          # the module that holds the constant; "" = only the manifest knows it
    path: str = ""                            # dotted path in the step's manifest; "" = the constant's lower-case name in `rules` or `settings`;
                                              # a whole number is a place in a list: "rules.spacing_m.0"

@dataclass(frozen=True)
class Step:
    key: str                                  # address of the page, "#merge"
    title: str
    scripts: tuple[str, ...]                  # file names, without folder; every script and helper of both folders belongs to one step
    what: str                                 # what the step does, in plain words
    why: str
    reads: tuple[tuple[str, str], ...]        # (path below the data folder, what it holds)
    writes: tuple[tuple[str, str], ...]
    manifest: str | None = None               # path below the data folder
    settings: tuple[Setting, ...] = ()        # shown with value and meaning
    facts: tuple[tuple[str, str], ...] = ()   # (label, dotted path to ONE value of the manifest); lists and dicts are tables, see TABLES
    checks: tuple[str, ...] = ()              # what the step verifies before it writes
    review: tuple[str, ...] = ()              # its review files
    more: tuple[tuple[str, str], ...] = ()    # further paragraphs, only on this page: (heading, text)
    compared: str | None = None               # the record whose hash covers the step's scripts; None = the step's own manifest

STEPS: tuple[Step, ...]
WORDS: dict[str, str]                         # column heads and fixed row texts of the tables, notes and banners
CHECKED: dict[str, str]                       # script -> md5 of the file when the words about it were last compared with it
```

**No number is typed in a text**, neither as digits nor as a word from "three" upwards; this holds for titles, paragraphs, checks, review files, labels and `WORDS` alike. Where one is needed the text holds a placeholder, which `process_pages` fills in: `{merge_features.LINE_GAP_M}` (a constant), `{len(elevation.BAND_COLUMNS)}` (how many), `{settings.miles}` (a path in the step's manifest). A digit that belongs to a name is fine (`R01`, `F5`, `p90_grade_pct`, `MRDEM-30`, `EPSG:6557`, file names); any other name or quantity with a number in it goes into backticks, which the page shows as code: `` `1/3 arc-second` ``.

**Interfaces, `process_pages.py`:** `main(argv=None)`, `rules()`, `rules_hash()` (stored in the page as `<meta name="rules-hash">`), `load_records(data_dir: Path, quick: bool) -> dict` (every manifest that exists, by its path below the data folder; also `model/candidates.json`, and `model/selection_log.csv`, `model/variable_analysis.csv` and `model/cv_results.csv` as tables), `constant_notes(path: str | Path) -> dict[str, str]`, `settings_rows(step: Step, records: dict) -> list[dict]`, `fact_rows(step, records) -> list[dict]` (`label`, `value`), `missing_facts(records) -> list[tuple[str, str]]` (step key, path), `fill(text: str, step, records) -> Markup`, `script_state(step, records) -> str`, `stale_texts() -> list[str]`, `TABLES: dict[str, Callable[[Step, dict], Markup]]` (step key -> the tables of that page beyond the standard parts; `step_html` calls it; it must cope with records that lack a part), `step_html(step, records) -> str`, `page_problems(html: str) -> list[str]`, `render(...) -> str`. Flags: `--data-dir`, `--force`, `--report` (prints what is missing, which texts are stale with the new md5 to write into `CHECKED`; writes no file), `--quick` (reads the model files of `model/quick/`, writes there).

- **One file, one page per step.** `<nav class="steps">` on the left lists all steps in order; each page is `<section class="step" id="<key>">`; only the chosen one is shown, chosen by the address (`#merge`), with "previous" and "next" at the foot. Without JavaScript all pages are shown one below the other. The first page is an overview: the steps as a chain, one line each, with inputs and outputs. `model_dashboard.freeze_line` and the banners stand once above all pages, below the title. No plotly; tables, and bars made with CSS where a share is shown.
- **Every page has the same parts:** what it does and why; inputs and outputs; settings and rules; this run's counts; checks; review files (relative links: `../out/merge_review.html` from `model/`, `../../out/...` from `model/quick/`; a missing or empty file is named, not linked); commands to run it; the paragraphs of `more`; how long it took; the script's own docstring, folded, one per script, always as `<details class="docstring">...</details>` (`ast.get_docstring`). The docstrings are shown as written, with their digits, "NaN" and metric names, so every test of the texts removes these blocks first.
- **How long it took:** only when the manifest has both `started` and `finished`; written like "42 min" or "13 s"; else "finished <time>, run time not recorded" (`download` has only `updated`). `feature_spec.json` and `candidates.json` hold no time at all: their pages take those of `development.json`, whose training wrote them. Without any time the line is left out.
- **Quick mode.** `Step.manifest` always reads `model/<name>`. With `--quick` a file written by `train_models.py`, `evaluate_models.py` or `resort_viewer.py` is looked up in `model/quick/` and nowhere else; the two manifests of the dataset steps stay in `model/`. So a quick page never shows a number of the full training.
- **Results of other candidates:** when `model_dashboard.results_problem` is not empty, `load_records` leaves `metrics.json` out and keeps the sentence under the key `results_problem`. Every page then shows it as a banner, and the pages that need the file say "The record of this step belongs to other candidates (model/metrics.json)."
- **Values come from the manifest first**, in `settings_rows` and `fill` alike. `settings_rows` gives `name`, `value`, `meaning`, `source` (`"manifest"` or `"code"`), `code_now`. When the manifest records the setting, its value is shown, and if the code differs today `code_now` holds the code's value and the page says "the code now says ...". A value that only the code knows is marked "from today's code; the data file does not record it", in a sentence as a small mark with that text (not for `{len(...)}`, and not for the constants of `model_config.py`, which have one note of their own, Task 30). This is real: `ski_nature_merged.json` was written before four settings of `merge_features.py` were added and with another map projection (scout B, 4.4). A page that showed today's code would describe something else than the data. **Do not rerun those scripts to make the note go away**: everything after them would be rebuilt.
- **Compare like with like.** A manifest holds JSON: tuples became lists and sets sorted lists. For `merge_features`, `elevation` and `run_features` the code's value is taken from the module's own `rules()`; for the others sets are sorted; both sides then go through `json.loads(json.dumps(...))`. Not every setting has the constant's name: `download_dem.WIDE_BUFFER_M` is recorded as `settings.buffer_m`, `NARROW_BUFFER_M` as `narrow_buffer_m`, `merge_features.QUALIFIER_WORDS` as `qualifiers`, `elevation.MIN_SPACING_M` and `MAX_SPACING_M` as the list `spacing_m` (`rules.spacing_m.0` and `.1`); the ten miles of the zone are only an option of `filter_near_runs.py` and are read from `settings.miles`.
- **`script_state`** compares the hash of a record with today's. The record is `Step.compared`, or the step's manifest; how today's hash is worked out hangs on the record, so it is written down once per record:
  - `rules_hash` against the md5 of the module's `rules()`: `merge_features`, `elevation`, `run_features`, `build_dataset`, `clean_dataset`; against `train_models.rules_hash()` for `development.json` (it covers `variable_analysis`, `ordinal_models` and `model_metrics` too) and `evaluate_models.rules_hash()` for `metrics.json`;
  - `settings.script_md5` for `download_dem`; `data_rules_hash` against `resort_viewer.data_rules_hash(manifest["quick"])` for `resorts/manifest.json`.

  If they differ: "this script changed after the data was made". Everything else says "not compared": `clean_features` (its hash needs the input), the scripts that record none, and records that are missing. A step without scripts of its own (`splits`, `transforms`, `candidates`, `calibration`, `analyses`) names in `compared` the record that holds the hash of the scripts behind its page, and words the line as "the scripts behind this page changed after the data was made" (review of the whole branch, FW4-8; first written as: such a step has no line).
- **`stale_texts`**: the scripts whose md5 is not the one in `CHECKED`. Their pages show "this script changed since this text was last checked". Write the md5 of a script into `CHECKED` only after reading its text against the script. `CHECKED` leaves out `process_text.py` itself.
- `constant_notes` reads a module's source with `tokenize` and returns constant -> its trailing comment (or the comment block above it). Tried on `model_config.py`: all 133 constants had one. In the pipeline scripts some have none; then the meaning stays empty.
- **A missing manifest** gives "No record of this step was found (<path>)." on its page, and the build goes on. A fact or a `{path}` that the manifest does not have shows "not recorded", and the build warns with step and path, as it does for stale texts.
- **Self-check before writing** (`page_problems`): a placeholder that is left (an unknown constant is not filled in), a link to a step that does not exist, or a page over `MAX_PAGE_MB = 4` stops the script, names the place and leaves an older page as it is.
- Leave out of `dem/manifest.json`: `etags` (3,150 entries) and `empty_cells` (13,053). Do not print the SQL of `run_features.json["rules"]["types"]`; list the types in words.

**The steps of this task**, with the facts to show (scout B, 4.1 and 4.2, has every key):

| key | scripts | manifest | besides the standard parts |
|---|---|---|---|
| `overview` | `common.py` | None | the chain of all steps |
| `download` | `download_osm.py` | `raw/manifest.json` | regions, size, snapshot time |
| `filter` | `filter_near_runs.py`, `check_outputs.py` | `out/manifest.json` | features read and kept per layer; that `check_outputs.py` only prints |
| `clean` | `clean_features.py` | `out/ski_nature.json` | keep rules in words with their matches; clearcuts |
| `merge` | `merge_features.py` | `out/ski_nature_merged.json` | what counts as the same feature; before and after per layer; near misses by reason |
| `dem` | `download_dem.py` | `dem/manifest.json` | the sources in order with resolution, height datum, licence, attribution and cells; the cell size from `settings.cell_px` |
| `elevation` | `elevation.py` | `out/ski_elevation.json` | slope, aspect and the steepness bands, ground against along the run; flags with counts; the measured checks `along_slope_check` and `ele_tags` |
| `surroundings` | `run_features.py` | `out/run_features.json` | inside and near, why those distances; mean shares per type |
| `database` | `load_database.py`, `feature_ids.py` | None | schemas; how permanent ids are matched; that its record is in the database (`osm.load_info`, `registry.match_log`), not in a file |

- [ ] **Step 1: Write the failing tests**

```python
STEP = {step.key: step for step in pt.STEPS}
NUMBER_WORDS = re.compile(r"\b(three|four|five|six|seven|eight|nine|ten|eleven|twelve|(thir|four|fif|six|seven|eigh|nine)teen|twenty|thirty|forty|fifty|"
                          r"sixty|seventy|eighty|ninety|hundred|thousand|million|dozen)\b", re.I)
NAMES = re.compile(r"\{[^{}]+\}|`[^`]+`|\S+\.(gpkg|json|csv|html|pbf|tif)\b|\b\w*_\w*\b|\b[A-Z]{2,}[-:]\d+\b|\b[A-Za-z]+\d+\b|\b3D\b")


def typed_numbers(text, allowed=()):                # digits and number words that nobody will update; a digit in a name is fine
    bare = NAMES.sub("", text)
    return [found for found in re.findall(r"\d+", bare) if found not in allowed] + [found[0] for found in NUMBER_WORDS.finditer(bare)]


def as_json(value):
    return json.loads(json.dumps(value))


def without_docstrings(html):                       # they are shown as they are written, so no test of the texts may read them
    return re.sub(r'<details class="docstring">.*?</details>', "", html, flags=re.S)


def page_of(data_dir, quick=False):
    folder = data_dir / "model" / "quick" if quick else data_dir / "model"
    return without_docstrings((folder / "difficulty_model_process.html").read_text(encoding="utf-8"))


def text_of(html, key):                             # the page of one step
    return re.search(rf'<section class="step" id="{key}".*?</section>', html, re.S)[0]


def test_only_typed_numbers_are_found():
    fine = "R01, F5, B0, p90_grade_pct, cv_fold_r1, MRDEM-30, EPSG:6557, `1/3 arc-second`, out/runs2.csv, a canteen, {settings.miles} miles, one or two"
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


def test_manifest_values_win_over_the_code():
    records = {"out/ski_nature_merged.json": {"rules": {"line_gap_m": 12.0}, "layers": {}}}
    rows = {r["name"]: r for r in pp.settings_rows(STEP["merge"], records)}
    assert (rows["LINE_GAP_M"]["value"], rows["LINE_GAP_M"]["source"], rows["LINE_GAP_M"]["code_now"]) == (12.0, "manifest", merge_features.LINE_GAP_M)
    assert rows["TWIN_APART_M"]["source"] == "code"                      # the manifest does not know it: say so
    assert "the code now says" in pp.step_html(STEP["merge"], records)


def test_numbers_in_sentences_follow_the_manifest_too():
    records = {"out/ski_nature_merged.json": {"rules": {"line_gap_m": 12.0}, "settings": {"miles": 9.0}}}
    text = ("Ends within {merge_features.LINE_GAP_M} m, areas within {merge_features.POLY_GAP_M} m, {settings.miles} miles, "
            "{len(elevation.BAND_COLUMNS)} bands, {model_config.MIN_GROUP_RUNS} runs in `EPSG:4326`")
    got = str(pp.fill(text, STEP["merge"], records))
    words = re.sub(r"<[^>]+>", "", got)
    assert "within 12 m" in got and "9 miles" in got and "16 bands" in words and f"{mc.MIN_GROUP_RUNS} runs in EPSG:4326" in words
    assert got.count("does not record it") == 1                          # POLY_GAP_M alone: a count and model_config.py carry no such mark


@pytest.mark.parametrize("key, module", [("merge", merge_features), ("elevation", elevation), ("surroundings", run_features)])
def test_values_that_did_not_change_raise_no_false_alarm(key, module):
    step = STEP[key]
    rows = pp.settings_rows(step, {step.manifest: {"rules": as_json(module.rules())}})      # tuples and sets came back as lists
    assert rows and all(row["source"] == "manifest" and row["code_now"] is None for row in rows)


def test_settings_recorded_under_another_name():
    dem, miles = {"settings": {"buffer_m": 250.0, "narrow_buffer_m": download_dem.NARROW_BUFFER_M}}, {"settings": {"miles": 10.0}}
    rows = {r["name"]: r for r in pp.settings_rows(STEP["dem"], {"dem/manifest.json": dem})}
    assert (rows["WIDE_BUFFER_M"]["value"], rows["WIDE_BUFFER_M"]["code_now"]) == (250.0, download_dem.WIDE_BUFFER_M)
    assert rows["NARROW_BUFFER_M"]["source"] == "manifest" and rows["NARROW_BUFFER_M"]["code_now"] is None
    assert any(row["value"] == 10.0 and row["source"] == "manifest" for row in pp.settings_rows(STEP["filter"], {"out/manifest.json": miles}))
    rows = {r["name"]: r for r in pp.settings_rows(STEP["elevation"], {"out/ski_elevation.json": {"rules": {"spacing_m": [2.0, 30.0]}}})}
    assert (rows["MIN_SPACING_M"]["value"], rows["MIN_SPACING_M"]["code_now"]) == (2.0, elevation.MIN_SPACING_M)      # a place in a list
    assert (rows["MAX_SPACING_M"]["value"], rows["MAX_SPACING_M"]["code_now"]) == (30.0, None)


def test_a_changed_script_is_named():
    now = as_json(merge_features.rules())
    same = hashlib.md5(json.dumps(merge_features.rules(), sort_keys=True).encode()).hexdigest()
    records = {"out/ski_nature_merged.json": {"rules": now, "rules_hash": same}}
    assert "changed after the data was made" not in pp.script_state(STEP["merge"], records)
    records["out/ski_nature_merged.json"]["rules_hash"] = "older"
    assert "changed after the data was made" in pp.step_html(STEP["merge"], records)
    assert "not compared" in pp.script_state(STEP["clean"], {"out/ski_nature.json": {"rules_hash": "any"}})


def test_a_text_that_may_be_out_of_date_says_so(monkeypatch):
    assert set(pt.CHECKED) == {script for step in pt.STEPS for script in step.scripts} - {"process_text.py"}
    monkeypatch.setitem(pt.CHECKED, "merge_features.py", "older")
    assert "merge_features.py" in pp.stale_texts() and "since this text was last checked" in pp.step_html(STEP["merge"], {})


def test_a_fact_the_manifest_lacks_is_named():
    def nested(paths):                              # a manifest with the value 1 at every path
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


def test_constant_notes_come_from_the_source():
    notes = pp.constant_notes(mc.__file__)
    assert notes["MAX_ECE"].startswith("a candidate with a calibration error above this")
    assert all(notes[name] for name in vars(mc) if name.isupper())


def test_a_data_folder_without_any_record_still_gives_all_pages(tmp_path):
    (tmp_path / "model").mkdir()
    pp.main(["--data-dir", str(tmp_path)])
    html = page_of(tmp_path)
    assert html.count('<section class="step"') == len(pt.STEPS)
    assert re.findall(r'<nav class="steps">.*?</nav>', html, re.S)[0].count('href="#') == len(pt.STEPS)
    assert html.count("No record of this step was found") == sum(s.manifest is not None for s in pt.STEPS)
    assert not re.search(r"<script[^>]+src=", html) and md.top_bar("process") in html and md.freeze_line(None, None, False) in html
    assert pp.page_problems(html) == [] and len(pp.page_problems(html + '<a href="#nowhere">a dead link</a>')) == 1


@pytest.mark.parametrize("what, limit, words", [
    ("Ends within {merge_features.NO_SUCH_NAME} m.", 100, "NO_SUCH_NAME"), ("The {settings.nothing} is only missing.", 100, None),
    ("As it is.", 0, "MB")])
def test_a_page_with_a_mistake_is_not_written(tmp_path, monkeypatch, what, limit, words):
    (tmp_path / "model").mkdir()
    monkeypatch.setattr(pp, "MAX_PAGE_MB", limit)
    monkeypatch.setattr(pt, "STEPS", tuple(dataclasses.replace(step, what=what) if step.key == "merge" else step for step in pt.STEPS))
    if words is None:
        pp.main(["--data-dir", str(tmp_path)])
        assert "The not recorded is only missing." in text_of(page_of(tmp_path), "merge")
        return
    with pytest.raises(SystemExit, match=words):
        pp.main(["--data-dir", str(tmp_path)])
    assert not list((tmp_path / "model").iterdir())


def write_record(data_dir, **values):
    (data_dir / "out").mkdir(exist_ok=True)
    (data_dir / "model").mkdir(exist_ok=True)
    (data_dir / "out" / "manifest.json").write_text(json.dumps(values))


def test_counts_and_times_are_those_of_the_manifest(tmp_path):
    write_record(tmp_path, run_geometries=39147, started="2026-12-01T10:00:00+00:00", finished="2026-12-01T10:42:00+00:00")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "manifest.json").write_text(json.dumps({"updated": "2026-11-09T08:00:00+00:00", "snapshot": "2026-11-08T21:20:00Z"}))
    pp.main(["--data-dir", str(tmp_path)])
    html = page_of(tmp_path)
    assert "39,147" in text_of(html, "filter") and html.count("39,147") == text_of(html, "filter").count("39,147")
    assert "42 min" in text_of(html, "filter") and "run time not recorded" in text_of(html, "download")


def test_conventions(tmp_path):
    page, run = tmp_path / "model" / "difficulty_model_process.html", lambda *flags: pp.main(["--data-dir", str(tmp_path), *flags])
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
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_process_pages.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** `rules()` covers the md5 of both new modules, `model_dashboard.py` and every script named in `STEPS` (the pages quote their settings), and the signatures of everything `load_records` found.
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add the process pages for the data pipeline"`

### Task 30: Process pages: from the dataset to calibration

**Files:**
- Modify: `difficulty_model/process_text.py`, `difficulty_model/process_pages.py`, `difficulty_model/tests/test_process_pages.py`, `difficulty_model/tests/conftest.py` (`quick_model_dir` also runs `pp.main([..., "--quick"])`, after the dashboard)

**Interfaces:**
- Consumes: `Step` with `more` and `compared`, `STEPS`, `WORDS`, `TABLES`, `settings_rows`, `fill`, `step_html` of Task 29; `difficulty_dataset.json`, `difficulty_cleaning.json`, `selection_log.csv`, `variable_analysis.csv`, `cv_results.csv`, `feature_spec.json`, `development.json`, `candidates.json`; `clean_dataset.RULES`, `FLAGS`; `build_dataset.NO_LABEL`; the constants of `model_config.py`. The tables below are functions in `TABLES`; their heads and fixed words are in `WORDS`.
- Produces in `process_text.py`: `PREDICTORS: dict[str, str]` (every predictor of `model_config.BLOCKS`, 103 today: what it measures, its unit, where it comes from). The texts of the band, window and percentile columns are generated from the constants they depend on (`elevation.SLOPE_BAND_EDGES`, `SLOPE_OVER_DEG`; `model_config.STEEPEST_WINDOWS_M`, `SLOPE_PERCENTILES`, `ALONG_PERCENTILES`), so they cannot disagree with them.

**The steps of this task**, in order after `database`:

| key | scripts | manifest | what the page must hold |
|---|---|---|---|
| `dataset` | `build_dataset.py`, `sample_features.py`, `run_groups.py` | `model/difficulty_dataset.json` | one row per run line; how groups are made; **from rating to class**: a table from `TARGET_MAP` and `SCORE_ONLY_LABELS` (rating as mapped, class or "none, predicted only", runs from `rows_by_raw_label`), a line "no rating" (stored under `build_dataset.NO_LABEL`), a line "other spellings, put right by R01" with the runs of every other key ("Intermediate", "Advanced"), and why freeride and unrated runs get a prediction but teach and test nothing; every predictor by block with definition, share missing and whether a model uses it (`variable_analysis.csv` has 95 of the 103: blocks X1 and X2 were never analysed as predictors, so they show "not analysed"); what may never be a predictor |
| `cleaning` | `clean_dataset.py` | `model/difficulty_cleaning.json` | all rules R01-R20 (from `RULES`), a line each: rule, what, runs, runs left; the flags; the dropped share per class; that no rule looks at rating and terrain together |
| `splits` | None | `model/difficulty_cleaning.json` | the two test sets and why two; the development folds; seeds, sizes, class shares, largest groups |
| `selection` | `variable_analysis.py` | `model/feature_spec.json` | each stage of the funnel in order, a line per stage and list: stage, list, kept, dropped (from `selection_log.csv`), its threshold; the block ablation; the final lists |
| `transforms` | None | `model/development.json` | what is done to each predictor of the linear lists and why; that trees use raw values; caps from `development.json["transforms"]` |
| `models` | `ordinal_models.py` | None | the baselines and families in words; which predictor list each uses; search space and number of settings tried (different `setting_id` per family in `cv_results.csv`) |
| `tuning` | `train_models.py` | `model/development.json` | the stages; which folds serve what; the selection metric; the standard error and the "simplest within one SE" rule with the order of `COMPLEXITY` |
| `candidates` | None | `model/candidates.json` | the rule for the choice; the candidates with settings and reason; the recommended one and why; the gates with value, limit and result |
| `calibration` | None | `model/development.json` | when a temperature is used; the errors before and after |

Rules that hold for all of them: label each development figure with what it is (out-of-fold, or mean over folds); never show `train_metrics`; in quick mode a "smoke test, not results" banner; a value that a quick run skips says "skipped in quick mode". The settings of the model steps come from `model_config.py`. They are not in the manifests; `candidates.json["config_hash"]` is. When it equals `model_config.config_hash()`, that counts as recorded and the values stand there without a mark. When it differs, one note above the settings says: "Settings changed since the candidates were frozen; the values below are today's."

`compared` is `model/development.json` for `selection`, `transforms`, `models` and `tuning`, and stays empty for the others.

- [ ] **Step 1: Write the failing tests**

```python
def process(quick_model_dir):
    return page_of(quick_model_dir, quick=True)


def rows_of(html):                               # the cells of every table row, as plain text
    return [[unescape(re.sub(r"<[^>]+>", "", cell)).strip() for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
            for row in re.findall(r"<tr[^>]*>.*?</tr>", html, re.S)]


@pytest.fixture
def copy_of_quick(quick_model_dir, tmp_path):    # a copy that a test may change, and how to build its pages again
    shutil.copytree(quick_model_dir, tmp_path / "copy")

    def rebuilt(name=None, **changes):
        if name:
            path = tmp_path / "copy" / "model" / "quick" / name
            path.write_text(json.dumps(json.loads(path.read_text()) | changes))
        pp.main(["--data-dir", str(tmp_path / "copy"), "--quick"])
        return process(tmp_path / "copy")
    return tmp_path / "copy" / "model" / "quick", rebuilt


def test_every_predictor_is_defined_and_its_numbers_are_its_own():
    assert set(pt.PREDICTORS) == {name for block in mc.BLOCKS.values() for name in block} and all(pt.PREDICTORS.values())
    for name, text in pt.PREDICTORS.items():
        assert not typed_numbers(text, allowed=re.findall(r"\d+", name)), (name, text)      # "over 30 degrees" for slope_over_30_pct


def test_cleaning_page_shows_every_rule_with_this_runs_counts(quick_model_dir):
    lines = {row[0]: row for row in rows_of(text_of(process(quick_model_dir), "cleaning")) if row and row[0] in cd.RULES}
    funnel = json.loads((quick_model_dir / "model" / "difficulty_cleaning.json").read_text())["funnel"]
    assert list(lines) == list(cd.RULES)
    for row in funnel:
        assert lines[row["rule"]][1:4] == [cd.RULES[row["rule"]][1], f'{row["n"]:,}', f'{row["n_left"]:,}']


def test_selection_page_counts_the_log(quick_model_dir):
    log = pd.read_csv(quick_model_dir / "model" / "quick" / "selection_log.csv")
    counted = pd.crosstab([log["stage"], log["list"]], log["decision"]).reindex(columns=["kept", "dropped"], fill_value=0)
    lines = {tuple(row[:2]): row for row in rows_of(text_of(process(quick_model_dir), "selection")) if len(row) >= 4}
    for (stage, name), numbers in counted.iterrows():
        assert lines[stage, name][2:4] == [f"{numbers['kept']:,}", f"{numbers['dropped']:,}"], (stage, name)


def test_dataset_page_leads_from_rating_to_class(copy_of_quick):
    folder, rebuilt = copy_of_quick
    path = folder.parent / "difficulty_dataset.json"
    counts = {"easy": 4111, "Easy": 6, "Advanced": 4, bd.NO_LABEL: 1203, "freeride": 1663}
    path.write_text(json.dumps(json.loads(path.read_text()) | {"rows_by_raw_label": counts}))
    lines = [row[:3] for row in rows_of(text_of(rebuilt(), "dataset"))]
    assert all([rating, mc.CLASS_NAMES[k], f"{counts.get(rating, 0):,}"] in lines for rating, k in mc.TARGET_MAP.items())
    assert ["no rating", "none, predicted only", "1,203"] in lines and ["freeride", "none, predicted only", "1,663"] in lines
    assert ["other spellings", "put right by R01", "10"] in lines


def test_model_pages_show_what_the_code_and_the_run_say(quick_model_dir):
    html, folder = process(quick_model_dir), quick_model_dir / "model" / "quick"
    frozen, tried = json.loads((folder / "candidates.json").read_text()), pd.read_csv(folder / "cv_results.csv")
    assert all(family in text_of(html, "models") for family in ("B0", "B1", "B2", *mc.FAMILY_LISTS))
    assert all(c["reason"] in unescape(text_of(html, "candidates")) for c in frozen["candidates"])
    assert all(str(name) in text_of(html, "models") for space in mc.SEARCH_SPACES.values() for name in space)
    lines = {row[0]: row for row in rows_of(text_of(html, "models")) if row}
    assert all(str(n) in lines[family] for family, n in tried.groupby("family")["setting_id"].nunique().items() if family in mc.SEARCH_SPACES)
    assert "smoke test, not results" in html and not re.search(r"\bNaN\b", html) and "Settings changed since the candidates were frozen" not in html


def test_times_of_files_without_their_own_come_from_the_training(copy_of_quick):
    _, rebuilt = copy_of_quick
    html = rebuilt("development.json", started="2026-12-23T10:00:00+00:00", finished="2026-12-23T10:37:00+00:00")
    assert all("37 min" in text_of(html, key) for key in ("selection", "tuning", "candidates"))      # feature_spec.json has no time at all


def test_figures_of_the_runs_a_model_was_fitted_on_are_never_shown(copy_of_quick, quick_model_dir):
    _, rebuilt = copy_of_quick
    before, html = process(quick_model_dir), rebuilt("development.json", train_metrics={m: dict.fromkeys(mm.METRIC_KEYS, 0.12345) for m in tm.MODEL_NAMES})
    assert all(text_of(html, step.key) == text_of(before, step.key) for step in pt.STEPS if step.key != "provenance")
    assert "0.123" not in html


def test_settings_changed_since_the_freeze_are_announced(copy_of_quick):
    _, rebuilt = copy_of_quick
    assert "Settings changed since the candidates were frozen" in rebuilt("candidates.json", config_hash="other")


@pytest.mark.parametrize("key, name", [("selection", "development.json"), ("tuning", "development.json")])
def test_a_changed_model_script_is_named(quick_model_dir, key, name):
    records = pp.load_records(quick_model_dir, quick=True)
    assert "changed after the data was made" not in pp.script_state(STEP[key], records)
    records[f"model/{name}"] = records[f"model/{name}"] | {"rules_hash": "older"}
    assert "changed after the data was made" in pp.script_state(STEP[key], records)


def test_a_quick_page_never_shows_numbers_of_the_full_training(copy_of_quick, tmp_path):
    folder, _ = copy_of_quick
    names = ["development.json", "metrics.json", "candidates.json", "feature_spec.json", "selection_log.csv", "cv_results.csv"]
    for name in names:
        shutil.move(folder / name, folder.parent / name)
    records = pp.load_records(tmp_path / "copy", quick=True)
    assert not {f"model/{name}" for name in names} & set(records) and "model/difficulty_cleaning.json" in records
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_process_pages.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add the process pages from the dataset to calibration"`

### Task 31: Process pages: test, analyses, limits and glossary

**Files:**
- Modify: `difficulty_model/process_text.py`, `difficulty_model/process_pages.py`, `difficulty_model/tests/test_process_pages.py`

**Interfaces:**
- Consumes: Tasks 29 and 30 (`more`, `compared`, `WORDS`, `TABLES`); `metrics.json`, `resorts/manifest.json`; `model_dashboard.opening_words`; `evaluate_models.NOTES`, `RESULT_NAMES`; the constants of `resort_shapes.py`.
- Produces in `process_text.py`: `METRICS: dict[str, tuple[str, str]]` (key -> meaning in one sentence, formula as text): every key of `model_metrics.METRIC_KEYS`, and `psi`, `se`, `match`. Where the dashboard holds a formula already (section 14, Task 19), take it from there instead of writing it twice: `model_dashboard.FORMULAS` has every key of `METRIC_KEYS`, and `model_dashboard.MEASURES` has the PSI ("Population stability index (PSI)") and the standard error ("Standard error in cross-validation"). The formulas use the symbols y, p_k, s and h, which the dashboard explains above its table (`definitions_part`), so the page `glossary` must explain them too.

**The steps of this task**, in order after `calibration`:

| key | scripts | manifest | what the page must hold |
|---|---|---|---|
| `test` | `evaluate_models.py` | `model/metrics.json` | the lock and every opening; bootstrap over whole groups; intervals; paired comparisons, Holm's correction within each metric, McNemar's test; a table of every key of `metrics.json` and every file of `RESULT_NAMES` with what it holds |
| `analyses` | None | `model/metrics.json` | the further analyses, a paragraph each on what it asks, how it works and how to read it, with the wording of `NOTES` where there is one: kinds of runs, stability and drift (PSI), what the models go by (permutation importance, partial dependence, contributions, coefficients), bias by resort, refits on other runs, the merged-class check, the largest group, score-only runs, the list of errors |
| `match` | `model_metrics.py`, `model_dashboard.py` | `model/metrics.json` | the agreement shares with a worked example from this run's confusion matrix |
| `viewer` | `resort_viewer.py`, `resort_shapes.py`, `resort_page.py` | `model/resorts/manifest.json` | where terrain, lines and predictions come from; what a resort is; the kinds of run; runs shown because they are near, runs mapped only as areas, with counts; what is simplified and by how much; the ground step and where it is coarse; what a gap means |
| `limits` | None | None | what the numbers do not show, with the eight texts below in `more`; known optimism of development figures; runs that get no prediction |
| `provenance` | `model_config.py`, `process_text.py`, `process_pages.py` | `model/candidates.json` | snapshot, versions, hashes, seeds, git commit, run times, all commands in order with a note that `--final-test` is a one-time step; every setting of `model_config.py` with value and meaning |
| `glossary` | None | None | every metric with its formula |

`compared` is `model/metrics.json` for `test` and `match`; `viewer` is compared through its own manifest.

**How far the final test is:** the pages `test`, `analyses` and `match` say it with `model_dashboard.opening_words(frozen, metrics, quick)`, in every state, and explain the method in every state. While `metrics.json` is missing or belongs to other candidates they show no number of a test: then the line on the missing record stands below the opening words, and `match` holds the definition of the shares without the worked example.

**The eight texts of `limits`** (from the ruling on Task 19), called (a) to (h) in this order:

```python
more=(
    ("Steepness bands", "The {len(elevation.BAND_COLUMNS)} columns with the share of a run in each steepness band are strong one by one, but they add no "
     "measurable accuracy once `p90_grade_pct`, the steepness of the steepest parts, is in the model: they say the same thing again. They are "
     "good for describing a run. The figures are in the ablation of block B."),
    ("One figure at a time", "Only the cumulative boosted model (F5) guarantees that more steepness never lowers the expected difficulty, as long as one of the steepness figures the rule covers "
     "grows and the others stay, and before a temperature. The most probable class can still change to an easier one. F2 and F4 give no such guarantee. F2 is explained by average effects on the expected class, not by its coefficients per class."),
    ("The run beside its resort", "The figures of block G compare a run with the other runs of its resort. So the whole resort must be mapped first, and a "
     "prediction can change when runs are added. Groups under {model_config.MIN_GROUP_RUNS} runs get no such figures (`ctx_missing`). Some of them "
     "are the same for all runs of a resort, so part of the better results at known resorts is the model recognising a resort it has seen."),
    ("The check of proportional odds", "The rows of one curve or one category belong together and cannot be read one by one. A row that could not be "
     "estimated says \"not estimable\" and never \"passes\"."),
    ("Stability of the choice", "How often a predictor was chosen again is counted on the lists as they are before the tree list is pruned and before the "
     "backward elimination."),
    ("Runs without a rating", "All predictions for runs without a rating are extrapolation: these runs differ from the rated ones. `covariate_shift_auc` "
     "says how much."),
    ("Two names for one thing", "`p90_grade_pct` and `along_p90_deg` are nearly identical. Which of them leads a list is close to a coin toss; read both as "
     "\"steepness along the run\"."),
    ("Files of the models", "The files of B1 and B2 hold the ratings of the development runs they were fitted on. Do not hand them on as they are."))
```

- [ ] **Step 1: Write the failing tests**

```python
def test_every_script_belongs_to_one_page():
    folders = (Path(pp.__file__).parent, Path(merge_features.__file__).parent)
    named = [script for step in pt.STEPS for script in step.scripts]
    assert sorted(named) == sorted(p.name for folder in folders for p in folder.glob("*.py"))


def test_every_metric_is_explained():
    assert set(pt.METRICS) >= {*mm.METRIC_KEYS, "psi", "se", "match"} and all(words and formula for words, formula in pt.METRICS.values())
    assert not any(typed_numbers(words, allowed=("0", "1", "2", "95")) for words, _ in pt.METRICS.values())      # a formula may hold numbers


def test_every_result_of_the_test_is_mentioned(quick_model_dir):
    html, folder = process(quick_model_dir), quick_model_dir / "model" / "quick"
    pages = text_of(html, "test") + text_of(html, "analyses") + text_of(html, "match") + text_of(html, "provenance")
    for name in (*json.loads((folder / "metrics.json").read_text()), *ev.RESULT_NAMES):
        assert re.search(rf"\b{re.escape(name)}\b", pages), name


def test_worked_example_is_this_runs(quick_model_dir):
    stored = json.loads((quick_model_dir / "model" / "quick" / "metrics.json").read_text())["overall"]["out"]
    text = text_of(process(quick_model_dir), "match")
    assert any(all(f"{100 * by_model[key]:.1f}%" in text for key in ("accuracy", "over_rate", "under_rate", "within_one", "within_two"))
               for by_model in stored.values())


def test_provenance_holds_every_setting(quick_model_dir):
    names = {row[0] for row in rows_of(text_of(process(quick_model_dir), "provenance")) if row}
    assert {name for name in vars(mc) if name.isupper()} <= names


@pytest.mark.parametrize("words", [
    "add no measurable accuracy", "never lowers the expected difficulty", "most probable class can still change to an easier one", "the whole resort must be mapped first", "cannot be read one by one",
    "before the tree list is pruned", "predictions for runs without a rating are extrapolation", "close to a coin toss",
    "hold the ratings of the development runs"])
def test_every_known_limit_is_named(quick_model_dir, words):
    assert words in unescape(re.sub(r"<[^>]+>|\s+", " ", text_of(process(quick_model_dir), "limits"))).replace("  ", " ")


OPENED = {"opened_at": "2026-12-24T10:00:00+00:00", "completed_at": "2026-12-24T10:05:00+00:00"}


@pytest.mark.parametrize("opened, md5_of, state", [
    (False, None, "have not been opened yet"), (True, "frozen", "were opened on 2026-12-24"), (True, None, "results are not finished"),
    (True, "other", "results are not finished")])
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
    pp.main(["--data-dir", str(tmp_path)])
    html, tested = page_of(tmp_path), md5_of == "frozen"
    assert all(state in text_of(html, key) for key in ("test", "analyses", "match")) and state in html[:html.index("<section")]
    assert (f"{100 * metrics['overall']['out']['candidate_1']['accuracy']:.1f}%" in text_of(html, "match")) == tested
    assert html.count("No record of this step was found (model/metrics.json)") == (3 if md5_of is None else 0)
    assert html.count("The record of this step belongs to other candidates (model/metrics.json)") == (3 if md5_of == "other" else 0)
    assert ("made for other candidates" in html[:html.index("<section")]) == (md5_of == "other")
```

Two tests of Task 30 grow with the new pages: `test_a_changed_model_script_is_named` gets the case `("test", "metrics.json")`, and the last line of `test_figures_of_the_runs_a_model_was_fitted_on_are_never_shown` becomes `assert "0.123" not in html and "12.3%" not in text_of(html, "provenance")`.

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_process_pages.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Also read every text of the three tasks once more against its script and bring `CHECKED` up to date.
- [ ] **Step 4:** Run the same command, then the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `git add difficulty_model && git commit -m "Add the process pages for the test, the limits and the glossary"`

### Task 32: Links between the pages and a check on real data

Steps 5-7 are the controller's.

**Files:**
- Modify: `difficulty_model/model_dashboard.py`, `difficulty_model/process_pages.py`, `difficulty_model/process_text.py` (`CHECKED`), `difficulty_model/tests/test_model_dashboard.py`

**Interfaces:**
- Produces in `model_dashboard.py`: `viewer_link(osm_key: str) -> str` = `"difficulty_model_resorts.html#run=" + osm_key`; `PROCESS_LINKS: dict[str, str]` (section title -> step key); `viewer_problem(frozen: dict | None, manifest: dict | None) -> str`: "The 3D page shows other models than this page. Run difficulty_model/resort_viewer.py again." when both exist and their `candidates_md5` differ, else "".

- Every row of the dashboard's error table (`misses_part`, "The 50 largest misses") gets a "3D" link next to its map link: a second entry of `links` in its cell of the column "On the map", after "map", because a test reads the first one. The section says that the link opens the run in the 3D page.
- Section titles of the dashboard link to the matching process page ("How this was made": Data and target -> `cleaning`, Variable analysis -> `selection`, Transformation and normalization -> `transforms`, Model development -> `tuning`, Candidate specifications -> `candidates`, Test results -> `test`, Calibration -> `calibration`, Model comparison -> `test`, Stability and segments -> `analyses`, Errors -> `analyses`, Limits, definitions and provenance -> `limits`).
- The dashboard and the process pages read `resorts/manifest.json` and show `viewer_problem` as a banner. In the dashboard `load_artifacts` reads it on its own into `art["viewer"]` (None when it is missing), only from the folder of the results and never from its parent; it is no entry of `ARTIFACTS` and not in `found`, because a missing one is no gap. Its size and time go into `rules(art)`, so that a new 3D build also builds the dashboard again; keep them apart from `signatures`, whose keys are what `found` lists. `banners(art)` appends `{"title": "A 3D page of other models", "text": viewer_problem(art["candidates"], art["viewer"])}` when that text is not empty. So the order of a full build is viewer, dashboard, process pages. A missing manifest is no gap and no banner.
- The dashboard stays one self-contained file: these are ordinary links to files beside it.

- [ ] **Step 1: Write the failing tests**

```python
# at the top of test_model_dashboard.py, beside the other modules of this folder
import process_pages  # noqa: E402
import process_text  # noqa: E402


def test_errors_link_into_the_3d_page(quick_model_dir):
    html = visible(page(quick_model_dir))
    keys = pd.read_csv(quick_model_dir / "model" / "quick" / "difficulty_model_errors.csv", dtype=str)["osm_key"]
    assert md.viewer_link("w12") == "difficulty_model_resorts.html#run=w12"
    assert len(keys) and all(f'href="{md.viewer_link(key)}"' in html for key in keys[:10])


def test_links_between_the_pages_lead_somewhere(quick_model_dir):
    files = {file for file, _ in md.PAGES.values()}
    steps = {step.key for step in process_text.STEPS}
    assert set(md.PROCESS_LINKS) <= set(md.SECTION_TITLES) and set(md.PROCESS_LINKS.values()) <= steps
    for name in ("difficulty_model_dashboard.html", "difficulty_model_process.html"):
        html = visible((quick_model_dir / "model" / "quick" / name).read_text(encoding="utf-8"))
        for file, target in re.findall(r'href="(difficulty_model_\w+\.html)(#[^"]*)?"', html):
            assert file in files or file.startswith("difficulty_model_errors")
            if file == md.PAGES["process"][0] and target:
                assert target[1:] in steps
    linked = re.findall(r'href="difficulty_model_process\.html#([^"]+)"', visible(page(quick_model_dir)))
    assert set(linked) == set(md.PROCESS_LINKS.values()) and len(linked) >= len(md.PROCESS_LINKS)       # every one of them is really there


@pytest.mark.parametrize("place, md5, warned", [("quick/resorts", None, False), ("quick/resorts", "other", True), ("resorts", "other", False)])
def test_pages_say_when_the_3d_page_shows_other_models(quick_model_dir, tmp_path, place, md5, warned):
    shutil.copytree(quick_model_dir, tmp_path / "copy")
    model = tmp_path / "copy" / "model"
    frozen = json.loads((model / "quick" / "candidates.json").read_text())
    (model / place).mkdir(exist_ok=True)                                      # the third one is the 3D page of a full run: not this page's
    (model / place / "manifest.json").write_text(json.dumps({"candidates_md5": md5 or frozen["candidates_md5"]}))
    for module, name in ((md, "difficulty_model_dashboard.html"), (process_pages, "difficulty_model_process.html")):
        module.main(["--data-dir", str(tmp_path / "copy"), "--quick"])
        assert ("The 3D page shows other models" in visible((model / "quick" / name).read_text(encoding="utf-8"))) == warned, name
```

- [ ] **Step 2:** Run `python -m pytest difficulty_model/tests/test_model_dashboard.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** This task changes two scripts that the process pages describe, so bring `CHECKED` up to date as the last edit. Run the command again and then the full suite and the lint. Expected: PASS, no findings.
- [ ] **Step 4: Commit** `git add difficulty_model && git commit -m "Link the dashboard to the 3D page and the process pages"`
- [ ] **Step 5 (controller): Quick builds on the real data**, outside the sandbox, all with `--data-dir "$D" --quick`. The training and evaluation of Task 26 Step 6 still hold unless one of their modules changed since; then run them again first.
  1. `resort_viewer.py`, the full build without `--resorts`. Note its time and size, and the entries it reports with ground coarser than 25 m; they replace the estimates in Task 26 and in "Run times and resources".
  2. `model_dashboard.py`, then `process_pages.py`. `process_pages.py --report` must list no missing fact and no stale text.
- [ ] **Step 6 (controller): Look at the pages** through a local web server in the Browser pane (see "The 3D page in a browser": copy the three pages and `resorts/` to `<worktree>/osm_data/data/preview/`, read the console, delete the copy and the `launch.json` entry afterwards). Check, in light and dark themes:
  1. type "alta" and "crystal mountain" into the resort box (there are two of the latter, told apart by the state); pick a run by name, one without a name, one by its id; click a run in 3D; step with `n` and `p`;
  2. Whistler Blackcomb (627 runs, the largest grid) loads within a few seconds and turns smoothly; note the times;
  3. one resort each: development only, held back, no resort name, no rated runs, most heights on 30 m data, many runs mapped only as areas (Crested Butte); read the badges and the notes;
  4. a run of about 30 degrees at 1x looks like 30 degrees from the side; the exaggeration note appears at 2x;
  5. the camera stays put when the mode changes; reload an address with a run; open one with a wrong run id;
  6. five numbers of the panel against `difficulty_model_data.csv`, and the counts `same.dev` summed over the index against the table "Development runs: same, harder and easier" of the dashboard (`test_counts_in_the_index_equal_the_stored_results` checks the same on made-up data);
  7. every process page opens; the merge page shows the "the code now says" note; three counts against their manifests; all three pages show the same freeze line.
- [ ] **Step 7 (controller): The pages opened from disk**, in their own folder `<data-dir>/model/quick/`, with headless Chrome and a `file://` address, outside the sandbox: `--dump-dom` of `difficulty_model_resorts.html#run=<a run of another resort than the first>` must name that run and hold no error in `message`, and a `--screenshot` must show it on its ground. The review links of the process pages point outside the preview copy, so check here that each of their files exists. Fix what is wrong through the implementer, then go on with the review of the whole branch and Task 20.

---

## Amendments from the review of the whole branch (2026-12-24)

The review of the whole branch (range `213a48c..690dd43`) and its one wave of fixes changed these rules of the plan. The code, `CLAUDE.md` and `difficulty_model/README.md` are what holds; this list says where the text above is no longer the rule.

- **`avg_grade_pct` and `drawn_uphill` for runs of several parts (Tasks 8 and 9).** The stored `avg_grade_pct` of `run_features` compares the first point of the drawn line with the last, which means nothing when the parts of a merged run are stored in any order. The dataset keeps it as `avg_grade_drawn_pct`; the predictor `avg_grade_pct` is, for a run of several parts, what all parts drop less what they climb in skiing direction, over their length, and the stored value for a run of one part. R12 flags a run of several parts when its parts climb more in all than they drop, as drawn. `model_config.NEVER_COLUMNS` holds the columns that depend on the drawing direction or the order of the parts: `avg_grade_drawn_pct`, `descent_drawn_m`, `elevation_flags` and `drawn_uphill` joined it.
- **A merged run with a piece tagged `freeride` (Task 9, R03)** counts as freeride and is only scored, unless a piece is `extreme`. The plan's table did not say it; the code always did.
- **A stop before the test sets are opened (Task 16).** `evaluate_models.py --final-test` also stops, before it opens anything, when a module in `code_md5` of `train_models.rules()` was edited since the training and there are no stored predictions yet, and when `oof_predictions.csv` is not the file of the training (`oof_md5` in `development.json`).
- **More in the test results (Tasks 16 and 17).** `metrics.json` has `vs_baselines` (each candidate less B1 and B2, with intervals from the same draws, outside Holm's correction) and `started`; `sensitivity.csv` has the column `fit`, with the frozen candidate measured on the same runs (`frozen`) beside every refit (`refit`). Neither needs another look at the test sets.
- **Results of other candidates are no results (Task 18).** The dashboard no longer shows them below a banner: `load_artifacts` sets every file of an evaluation that is about other candidates to None, and those of another training likewise, and every gap gives the reason. The process pages keep the figures of another training below their banner.
- **The dashboard's self-check for a NaN (Task 18)** walks the values of every figure; a None is a gap and a word in a name is never a NaN.
- **More warnings on the dashboard and the process pages (Tasks 18, 29 to 31):** a `development.json` of another training, settings that changed since the freeze, a dataset that is not the one of the results, and a 3D page built before the final test.
- **Every dropped run in a group with held-back runs loses its rating in the 3D data (Part F and Task 26)**, whatever rule dropped it; the plan said R11 only.
- **`resort_viewer.py` stops before it reads the map (Task 26)** when the map or the heights are not the files recorded in `difficulty_dataset.json`, or when `difficulty_model_data.csv` was not made from the present dataset.
- **Keys of the 3D page (Tasks 27 and 28).** In both fields Return takes the marked row, else the item whose id or whole label was typed, else the first row; an item whose name is exactly the text stands first.
- **The process pages of a quick run (Tasks 29 to 31)** show the commands of a quick run, without `--final-test`; the quoted docstrings stay as written, with a sentence above them.
- **The notes "this script changed after the data was made" (Task 29)** also stand on the pages without scripts of their own, see the amended sentence there.
- **The limit "The run beside its resort" (Tasks 19 and 31)** is worded as a condition that holds for any training, in place of the wording ruled in Task 19.

## Run times and resources (estimates unless marked measured)

| Step | Time | Notes |
|---|---|---|
| `elevation.py` rebuild | 13 min (measured) | 4.4 GB spare disk, 2.7 GB memory |
| `run_features.py` rebuild | 4 min (measured) | |
| `load_database.py` reload | 9 min (measured) | |
| `build_dataset.py` | a few minutes first time, under 1 min after | reads 14.2 M samples once, then uses its cache |
| `clean_dataset.py` | under 1 min | |
| `train_models.py` | 25-35 min on an idle machine | the forest search dominates; `--quick` a few minutes |
| `evaluate_models.py` | 8-10 min | bootstrap and sensitivity refits |
| `model_dashboard.py` | under 1 min | page about 6-8 MB |
| `resort_viewer.py` | 8-10 min without `--quick` (estimate); 3 min 9 s to 3 min 13 s with `--quick` (measured in Task 32); under 1 min when only the page changed | measured with `--quick`: 971 files, 90.1 MB in all, the largest 1.2 MB, 3.1 to 3.3 GB of memory; one process |
| `process_pages.py` | under 1 min | page under 1 MB |
| Test suite | 8 min 42 s (measured in Task 32 Step 3: 1,500 tests) | no real data, no database; one quick train, evaluate, dashboard and process pages run on 600 synthetic rows; the tests of the 3D page's scripts need the JavaScript engine of macOS and are skipped elsewhere |

## Self-review

- **Spec coverage:** item 1 -> Tasks 1-4; item 2 -> Tasks 5-8; item 3 -> Task 9; item 4 -> Tasks 10-17 and 20 (variable selection in Tasks 12 and 14, transformation and normalization in Tasks 11 and 14, model selection in Tasks 13 and 15, testing in Tasks 16-17 and 20, three candidates frozen in Task 15); item 5 -> Tasks 18-20 (accuracy ratio, MSE and RMSE are in sections 1 and 8). The owner's three additions of 2026-12-23: the 3D page -> Tasks 25-28 and 32; the shares of runs rated the same, harder, easier, within 1 and within 2 -> Tasks 22 and 24; the process pages -> Tasks 29-31. That the 3D page shows neither rating nor prediction of a held-back run is guarded by `test_before_the_opening_no_test_run_shows_a_rating_or_a_prediction`, `test_ratings_of_held_back_runs_change_nothing_in_the_files` and `test_a_quick_build_never_shows_a_real_test_run` (Task 26). "In a branch from main" -> Task 0.
- **Names used across tasks:** `BAND_COLUMNS` (= `SLOPE_BAND_COLUMNS` + `ALONG_BAND_COLUMNS`), `ELEVATION_TABLE_COLUMNS` (Tasks 1-3, 6, 8); `sample_weights`, `slope_bands` (Tasks 1, 6); `n_slope_samples`, `n_coverage_samples`, `map_link`, `lifecycle` (Tasks 6, 8, 9, 17); `group_id`, `trail_id`, `status`, `split`, `cv_fold_r1..r3`, `y`, `y6` (Tasks 7-9, 13-17); `test_set`, `quick_standins`, `test_set_labels` (Tasks 13, 16, 17); `feature_spec.json` keys `linear` / `linear_full` / `tree`, each with `columns`, `log`, `share`, `indicator`, `spline`, `categorical`, `monotone` (Tasks 11, 12, 14, 15); `candidates.json` keys `candidates`, `config_hash`, `data_signature`, `candidates_md5`, `openings`, `refreezes` (Tasks 13, 15, 16, 18); fixtures `model_frame`, `quick_model_dir` (Tasks 9, 13-19, 22-24, 30-32); `match_shares` (Tasks 22, 24); `within_two` (Tasks 22, 24, 28, 31); `PAGE_CSS`, `THEME_JS`, `top_bar`, `results_problem`, `opening_words`, `freeze_line`, `DIFFERENCE_COLORS`, `GROUND_CLASS_COLORS` (Tasks 23, 24, 27-32); the names in "Artifact schemas (Part F)" (Tasks 25-32).
- **Review Focus:** line 1 -> Tasks 1 and 6; line 2 -> Tasks 3, 8 (`test_mismatched_manifests_are_refused`) and 16 (`test_open_test_refuses_changed_data`); line 3 -> Tasks 7 and 10; line 4 -> Tasks 5, 8 and 9; line 5 -> Tasks 5 and 14.
- **Owner changes (2026-12-23):** along-the-run bands are now pipeline columns (sixteen band columns in all); a second, in-resort test set is held out trail by trail and reported beside the out-of-resort one; very short and flat runs are flagged, not dropped. Three checkers, each with a second reader, then read the changed plan: 25 findings confirmed and 5 added, all applied. The largest: the stored downhill direction is wrong on some runs drawn in several pieces, which would have zeroed their along-the-run bands (now taken per piece, owner decision 13); keeping flat runs left `aspect_spread` missing on 14 rows, which would have stopped the cleaning script; tiny straight runs would have been flagged as closed loops and tiny stubs dropped as duplicates; and several functions, files and dashboard sections still assumed one test set.
- **Second check:** three checkers then read the revised plan: one against every first-round finding, one recomputing every test value, one reading it as the engineers who build Tasks 13-19 separately. Their confirmed findings are applied: the toy frame for the information-value tests was too small for the 20-bin rule; mostly-zero variables were being judged on their raw values instead of the yes/no form the linear models use; dashboard tests were searching inside the embedded chart library; the quick-mode dashboard could not find the dataset files; the recommended model had no function or test; the freshness and lock checks now key on the data as well as the candidates; the group counts in the measured facts were corrected by a recount (909 groups, largest 4.0%).
- **Review applied:** the first draft was reviewed from five lenses with a second reader on each. All 57 findings were confirmed in full or in part and 20 more were added; none was refuted. The largest changes: a wrong expected value in the band test; the standard error used for choosing (paired, not per-model); the split method (`GroupKFold`, because `StratifiedGroupKFold` does not shuffle large groups); the test lock (data signature, openings history, refreeze); direction-free ascent and descent; geometry for the duplicate rule; one schema for the predictor lists and artifacts; threads instead of processes; quick mode for all three scripts so the test set is first opened by code that already ran; the slope-perturbation check was dropped because it cannot be computed consistently from per-run columns.
