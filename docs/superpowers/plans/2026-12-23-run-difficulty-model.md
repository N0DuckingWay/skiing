# Run Difficulty Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution model:** run this plan on Opus at x-high effort. The plan was reviewed on Opus at x-high effort (five reviewers, each checked by a second reader, then three checkers on the revised plan; every confirmed finding is applied).

**Goal:** Add slope-band shares to every run, build and clean a modeling dataset whose dependent variable is the current OSM difficulty rating, run a full model development and testing process that ends in three candidate models, and present everything in one dashboard.

**Architecture:** Part A extends the existing OSM pipeline (`elevation.py` -> `run_features.py` -> `load_database.py`) with sixteen length-weighted steepness-band columns: eight for the ground's own slope and eight for the slope along the run. Parts B-E add a new top-level package `difficulty_model/` (stage 2 of the roadmap) that reads the pipeline's GeoPackages, writes everything under `<data-dir>/model/`, and is split into dataset build, cleaning, development (variable analysis, tuning, selection), a single locked test evaluation, and a dashboard that only reads saved artifacts.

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

## Decisions the owner may want to overrule

These are the choices in this plan that change what the results mean. Each has a default; say so before execution if you want a different one.

1. **Target has 4 ordered classes.** `novice` + `easy` -> 0 easy; `intermediate` -> 1; `advanced` -> 2; `expert` + `extreme` -> 3 expert. `novice` (553 runs) sits inside `easy`'s slope range and `extreme` (181 runs) is too small to test on its own. A 6-level refit is reported as a sensitivity check.
2. **`freeride` (1,674) and unlabelled (1,250) runs are scored but not used for fitting or testing.** Freeride is a terrain type, not a step on the scale: 79% lie outside resort outlines and its steepness falls between advanced and expert.
3. **The data tables get both measures of steepness, eight columns each.** `slope_*` is the ground's own slope angle (`slope_deg`, the steepest direction at each point), the same measure the existing `slope_mean_deg` / `slope_p90_deg` use; a cat track across a 35 degree face counts as 35 degrees. `along_*` is the angle in the direction the run travels (`along_deg`); the same cat track counts as near 0, and stretches that climb count below 10. Along-the-run steepness can never exceed the ground slope at the same point.
4. **Two locked test sets, reported side by side.** Out-of-resort: whole resorts the models never saw (about 20% of runs, about 156 of the 779 groups that hold modelled runs). In-resort: about 15% of the trails at the other resorts, held out trail by trail. Models are chosen on out-of-resort cross-validation, because a model that leans on one resort's habits would not carry a consistent scale across resorts; every headline statistic, interval, confusion matrix, curve, calibration figure, model comparison, segment and sensitivity row is shown for both sets; the secondary analyses (what drives the model, bias by resort, the merged-class check, the effect of the largest group, and the drift of single predictors) use the out-of-resort set only and say so. A quick probe put the two about 1.4 points of accuracy apart (62.4% and 63.8%).
5. **The modeling code reads the GeoPackages, not PostGIS.** No Python database driver is installed and the GeoPackages are the documented hand-off files. `feature_id` is attached through `psql` when the database is reachable.
6. **Run names and geography (lat/lon, country) are never model inputs.** They are reported only as diagnostics of what they would add.
7. **Runs mapped only as areas get no slope bands and are not in the dataset** (2,133 run areas, about 1,990 of them labelled). Areas have no per-metre slope samples today; slope for areas is on the roadmap.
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
- Docs: `CLAUDE.md` and the READMEs are updated at the end of each part: Task 4 (Part A), Task 5 (layout, CI, test commands, environment), Task 9 (dataset and cleaning scripts), Task 21 (training, evaluation, dashboard, status). Commits in between are fine because the branch is one change.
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

**Dataset files:** `difficulty_model_data.csv`, `difficulty_cleaning.json` and `difficulty_dataset.json` always live in `<data-dir>/model/` (the build and clean scripts have no quick mode). Quick runs of the three later scripts read them from there; `load_artifacts` looks in `model_dir` and then in its parent when `model_dir.name == "quick"`. `difficulty_dataset.json` keys: `input_snapshot`, `inputs`, `rules_hash`, `rows_by_raw_label`, `groups` (`n_groups`, `largest_share`, `rebuilt`), `untagged_counts`, `feature_ids_attached`. `difficulty_cleaning.json` keys: `inputs`, `rules_hash`, `funnel` (per rule: `rule`, `action`, `n`, `n_by_class`), `status_counts`, `dropped_share_by_class`, `flag_counts`, `splits` (`seeds`, `fold_sizes`, `class_shares`, `largest_groups`, `rows_by_split`).

**Variable-analysis files:** `variable_analysis.csv`: one row per allowlisted variable with `block`, the `univariate_table` and `bivariate_table` columns, `expected_sign`, `cluster_tree`, `cluster_linear`, `vif`, and the final decision and reason per list. `binning.json`: per variable, the `monotone_bins` rows. `correlation.csv`: the Spearman matrix of the numeric allowlist. `selection_log.csv`: `list` (`both`, `tree` or `linear`), `variable`, `stage`, `decision`, `reason`, `cluster`, `vif`, covering the funnel and the later block joins, tree pruning, backward elimination and spline steps.

**`development.json` keys:** `leaderboard`, `pair_diff` (family x family RPS difference and SE), `gates`, `block_ablation`, `permutation_importance`, `transforms` (per predictor: lower cap, upper cap, steps), `proportional_odds`, `coefficient_stability`, `selection_stability`, `learning_curves`, `calibration` (per candidate, before and after temperature), `in_resort_cv` (per model, for `accuracy`, `ar`, `rps`, `rmse_score`: `grouped` = repeat-2 out-of-fold value, `in_resort` = value with whole trails held out, both over the pooled held-out rows, `gap` = in_resort - grouped), `covariate_shift_auc`, `train_metrics`, `recommended`, `splits` (copied from `difficulty_cleaning.json`), `versions`, `rules_hash`, `script_md5`, `inputs`.

**`metrics.json` keys:** `overall`, `intervals`, `per_class`, `confusion`, `deciles`, `curves` (ROC and CAP points per threshold, at most 500 each), `paired`, `mcnemar`, `agreement`, `calibration` (each of these ten is `{"out": ..., "in": ...}`, one entry per test set), `in_vs_out` (per model and headline metric: both values, the difference and its 95% interval), `stability`, `psi`, `interpretation`, `group_bias`, `merge_check`, `score_only`, `largest_group_effect`, `rules_hash`, `candidates_md5`. Unless a key says otherwise, the Task 17 analyses use the out-of-resort test set. `bootstrap.csv`, `segments.csv` and `sensitivity.csv` carry a `test_set` column (`out` or `in`; `pooled` for `leave_band_out`) and cover both.

**`all_metrics` keys:** `n`, `accuracy`, `balanced_accuracy`, `f1_macro`, `f1_weighted`, `within_one`, `gross_error`, `under_rate`, `over_rate`, `qwk`, `lwk`, `mcc`, `kendall_tau`, `ar`, `ar_threshold_0`, `ar_threshold_1`, `ar_threshold_2`, `ks_0`, `ks_1`, `ks_2`, `mse_score`, `rmse_score`, `mae_score`, `r2_score`, `mse_class`, `rmse_class`, `mae_class`, `rps`, `rps_skill`, `log_loss`, `brier`, `auc_ovr_macro`, `ece_0`, `ece_1`, `ece_2`.

## File structure

```
osm_data/elevation.py            modify: band maths, registration, self-check
osm_data/run_features.py         modify: copy the band columns, missing-column guard
osm_data/load_database.py        modify: band columns in the line views, missing-column guard
osm_data/tests/test_elevation.py, test_run_features.py   modify
osm_data/tests/test_load_database.py                      create
difficulty_model/
  README.md               user docs: what each script does, outputs, how to read the dashboard
  model_config.py         every constant: seeds, target map, blocks, thresholds, search spaces
  sample_features.py      pure functions: per-run features from its samples
  run_groups.py           pure functions: spatial groups, local-context features
  build_dataset.py        Part B script: joins GeoPackages -> difficulty_dataset.csv
  clean_dataset.py        Part C script: rules, review files, splits -> difficulty_model_data.csv
  model_metrics.py        pure functions: every metric and the group bootstrap
  ordinal_models.py       scikit-learn estimators and pipelines for B0-B2, F1-F6
  variable_analysis.py    univariate/bivariate analysis, clusters, VIF, selection funnel
  train_models.py         Part D script: development only; freezes three candidates
  evaluate_models.py      Part D script: opens the test set once; all test analyses
  model_dashboard.py      Part E script: artifacts -> one HTML file
  tests/conftest.py       shared fixtures: make_model_frame, quick_model_dir
  tests/test_model_config.py, test_sample_features.py, test_run_groups.py, test_build_dataset.py,
        test_clean_dataset.py, test_model_metrics.py, test_ordinal_models.py,
        test_variable_analysis.py, test_train_models.py, test_evaluate_models.py, test_model_dashboard.py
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
| R12 | `uphill` flag or `drop_m <= 0` | Flag `drawn_uphill` (ascent and descent were oriented downhill in Task 8) |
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
- Produces: `difficulty_model_dashboard.html`: one self-contained file, plotly.js embedded once (`plotly.offline.get_plotlyjs()`; each figure through `fig.to_html(full_html=False, include_plotlyjs=False)`), no network requests for assets (ordinary `<a href>` links to openstreetmap.org are allowed), light and dark themes, written with `tmp_path` / `finish`.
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

Outside the sandbox. Estimated 35-45 minutes in total. Everything up to here has run end to end on real data in quick mode, so the test set is opened only by code that has already worked.

- [ ] **Step 0:** Run `build_dataset.py` and `clean_dataset.py` once more with `--data-dir "$D"`. Code changed since Tasks 8-9, so either may rebuild; that must happen now, before training, never after the test set is opened. Run both a second time: each must report "up to date".
- [ ] **Step 1:** `python difficulty_model/train_models.py --data-dir "$D"`. Expected: `done:`; `candidates.json` lists three candidates from three different families; the printed gates are all "ok" or explained.
- [ ] **Step 2: Review before opening the test set.** Read `development.json`, `selection_log.csv` and the leaderboard. Stop and report to the owner instead of continuing if: a gate reports possible leakage; a candidate is no better than the slope rule; or the run stopped because fewer than three families had a valid score. Do not adjust anything after Step 3.
- [ ] **Step 3:** `python difficulty_model/evaluate_models.py --data-dir "$D" --final-test`. Expected: `done:`; `candidates.json` shows one completed opening.
- [ ] **Step 4: Sanity checks on `metrics.json`.** For each test set: B0 accuracy is within 2 points of the largest class share; every candidate's out-of-resort AR is within 0.05 of its out-of-fold AR, and the 95% interval of its AR difference in `in_vs_out` is not entirely below 0 (the two sets hold different resorts, so a difference of 0.02-0.04 either way is normal; an interval entirely below 0 points to a split or scoring mistake); the three threshold ARs are all positive; confusion-matrix rows sum to the class supports; the decile table's mean true class rises. Investigate any miss before trusting the dashboard; do not retrain to fix a number.
- [ ] **Step 5:** `python difficulty_model/model_dashboard.py --data-dir "$D"`. Repeat Task 19 Step 6 on the real page, and confirm the three candidate cards match `metrics.json`.
- [ ] **Step 6:** No commit (outputs are not tracked). Send the dashboard file to the owner and note the headline numbers for the README.

### Task 21: Documentation and final verification

**Files:**
- Modify: `CLAUDE.md`, `difficulty_model/README.md`, `osm_data/README.md`

- [ ] **Step 1: `CLAUDE.md`.** Status: move the difficulty model from "Not started" to "Done" as "first difficulty model: dataset, cleaning, three candidate models, dashboard", naming the hand-off files; add to Roadmap: steepness bands for run areas, the 6-level target, per-skier ratings, storing predictions in a `ratings` schema. Environment: scikit-learn, xgboost, statsmodels, plotly, jinja2, with measured run times and memory for the new scripts. Data pipeline: the remaining data-flow lines and one subsection each for `train_models.py`, `evaluate_models.py` and `model_dashboard.py` (inputs, outputs, definitions, self-checks, rebuild rule, flags, gotchas: the test lock, `--refreeze`, `--quick`, threads not processes).
- [ ] **Step 2: `difficulty_model/README.md`.** Purpose; run order with commands; every output file; the target definition and the owner decisions; cleaning rules table; split design; metric definitions; how to read the dashboard; measured results (headline numbers from Task 20) and limits; how to re-run after an OSM update (build and clean again, then `train_models.py --refreeze`, which is logged and shown on the dashboard).
- [ ] **Step 3: `osm_data/README.md`.** One paragraph pointing to `difficulty_model/README.md` from the section that lists the hand-off files.
- [ ] **Step 4: Verify everything.** Run in one go: `ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/`, `python -m compileall -q osm_data difficulty_model`, and `python -m pytest osm_data/tests difficulty_model/tests -q`. Expected: no findings, all tests pass. Then (outside the sandbox) run each of the five modeling scripts once more with `--data-dir "$D"` and no other flag; each must report that its output is up to date. `git status --short` must show no untracked source or test file.
- [ ] **Step 5: Commit** `git add CLAUDE.md osm_data difficulty_model && git commit -m "Document the difficulty model"`.
- [ ] **Step 6: Report to the owner:** the three candidates with their test statistics, the recommended model, anything a gate flagged, where the dashboard is, that `backup_pre_bands/` can be deleted after the merge, and that nothing has been pushed. Ask whether to push the branch and open a PR against `main`.

---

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
| Test suite | about 3-4 min | no real data, no database; one quick train, evaluate and dashboard run on 600 synthetic rows |

## Self-review

- **Spec coverage:** item 1 -> Tasks 1-4; item 2 -> Tasks 5-8; item 3 -> Task 9; item 4 -> Tasks 10-17 and 20 (variable selection in Tasks 12 and 14, transformation and normalization in Tasks 11 and 14, model selection in Tasks 13 and 15, testing in Tasks 16-17 and 20, three candidates frozen in Task 15); item 5 -> Tasks 18-20 (accuracy ratio, MSE and RMSE are in sections 1 and 8). "In a branch from main" -> Task 0.
- **Names used across tasks:** `BAND_COLUMNS` (= `SLOPE_BAND_COLUMNS` + `ALONG_BAND_COLUMNS`), `ELEVATION_TABLE_COLUMNS` (Tasks 1-3, 6, 8); `sample_weights`, `slope_bands` (Tasks 1, 6); `n_slope_samples`, `n_coverage_samples`, `map_link`, `lifecycle` (Tasks 6, 8, 9, 17); `group_id`, `trail_id`, `status`, `split`, `cv_fold_r1..r3`, `y`, `y6` (Tasks 7-9, 13-17); `test_set`, `quick_standins`, `test_set_labels` (Tasks 13, 16, 17); `feature_spec.json` keys `linear` / `linear_full` / `tree`, each with `columns`, `log`, `share`, `indicator`, `spline`, `categorical`, `monotone` (Tasks 11, 12, 14, 15); `candidates.json` keys `candidates`, `config_hash`, `data_signature`, `candidates_md5`, `openings`, `refreezes` (Tasks 13, 15, 16, 18); fixtures `model_frame`, `quick_model_dir` (Tasks 9, 13-19).
- **Review Focus:** line 1 -> Tasks 1 and 6; line 2 -> Tasks 3, 8 (`test_mismatched_manifests_are_refused`) and 16 (`test_open_test_refuses_changed_data`); line 3 -> Tasks 7 and 10; line 4 -> Tasks 5, 8 and 9; line 5 -> Tasks 5 and 14.
- **Owner changes (2026-12-23):** along-the-run bands are now pipeline columns (sixteen band columns in all); a second, in-resort test set is held out trail by trail and reported beside the out-of-resort one; very short and flat runs are flagged, not dropped. Three checkers, each with a second reader, then read the changed plan: 25 findings confirmed and 5 added, all applied. The largest: the stored downhill direction is wrong on some runs drawn in several pieces, which would have zeroed their along-the-run bands (now taken per piece, owner decision 13); keeping flat runs left `aspect_spread` missing on 14 rows, which would have stopped the cleaning script; tiny straight runs would have been flagged as closed loops and tiny stubs dropped as duplicates; and several functions, files and dashboard sections still assumed one test set.
- **Second check:** three checkers then read the revised plan: one against every first-round finding, one recomputing every test value, one reading it as the engineers who build Tasks 13-19 separately. Their confirmed findings are applied: the toy frame for the information-value tests was too small for the 20-bin rule; mostly-zero variables were being judged on their raw values instead of the yes/no form the linear models use; dashboard tests were searching inside the embedded chart library; the quick-mode dashboard could not find the dataset files; the recommended model had no function or test; the freshness and lock checks now key on the data as well as the candidates; the group counts in the measured facts were corrected by a recount (909 groups, largest 4.0%).
- **Review applied:** the first draft was reviewed from five lenses with a second reader on each. All 57 findings were confirmed in full or in part and 20 more were added; none was refuted. The largest changes: a wrong expected value in the band test; the standard error used for choosing (paired, not per-model); the split method (`GroupKFold`, because `StratifiedGroupKFold` does not shuffle large groups); the test lock (data signature, openings history, refreeze); direction-free ascent and descent; geometry for the duplicate rule; one schema for the predictor lists and artifacts; threads instead of processes; quick mode for all three scripts so the test set is first opened by code that already ran; the slope-perturbation check was dropped because it cannot be computed consistently from per-run columns.
