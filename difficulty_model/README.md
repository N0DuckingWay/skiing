# Run difficulty model

Learns how hard a downhill run is from its terrain. The training labels are the difficulty ratings mappers gave runs in OpenStreetMap; the predictors come from the files the OSM pipeline writes (slope, size, surroundings, tags). The result is three candidate models, tested on runs they never saw, and one dashboard page with every result.

**Status:** built, trained on run lines and run areas, and tested on 2026-12-25 and again on 2026-12-31, after a new training without the number of runs in a group as a predictor. The parts: the settings (`model_config.py`), the steepness figures worked out from the slope samples of each run line and run area (`sample_features.py`), the groups of neighbouring runs with each run's place in its group (`run_groups.py`), the scripts of steps 1 to 4 (`build_dataset.py`, `clean_dataset.py`, `train_models.py`, `evaluate_models.py`), the dashboard (`model_dashboard.py`), the metrics the models are judged by (`model_metrics.py`), the models themselves (`ordinal_models.py`), the choice of predictors (`variable_analysis.py`), a 3D page of every resort with its runs (`resort_viewer.py`, with the shapes in `resort_shapes.py`, the text of the page in `resort_page.py`, and in `what_if.py` what the page needs to rate runs as if at another resort), the script that puts the ratings into the database (`load_ratings.py`), the pages that say how it was all made (`process_pages.py`, with their words in `process_text.py`), and their tests. Runs that are mapped as an area are rated like run lines, and the results show the two apart as well as together. The 3D page shows both and counts them apart.

**Result of the second test** (recommended model, candidate 2; "slope rule" is baseline B1, which knows only how steep a run is):

| Test runs | Runs | Same rating | At most one class off | Slope rule, same rating |
|---|---|---|---|---|
| Resorts the model never saw | 5,880 | 67.5% | 98.3% | 59.9% |
| - run lines | 5,502 | 67.8% | 98.3% | 60.5% |
| - run areas | 378 | 61.9% | 97.9% | 51.3% |
| New trails at resorts it knows | 3,402 | 69.3% | 98.5% | 58.6% |

The figures for run areas at new resorts are uncertain (95% interval 54% to 68%), and lowest for areas that share no ground with a run line (55.6% of 126). Adding the areas to the training made no clear difference for run lines: trained on lines alone, the same model gives 67.6% of them their rating.

The same test runs were used both times, so the second test was not a first look. In the first one, on 2026-12-25, the recommended model gave 67.0% of the runs at new resorts and 69.2% of the new trails their rating. The new figures are 0.4 and 0.1 points higher, which is within chance (95% interval of the first difference: 0.3 points lower to 1.2 points higher).

## Requirements
Everything is in the `coding-projects` conda env: pandas, numpy, scipy, geopandas, scikit-learn, xgboost, statsmodels, joblib, plotly, jinja2 and pytest.

The scripts read the outputs of `osm_data/elevation.py` and `osm_data/run_features.py`, so run the OSM pipeline first (see `osm_data/README.md`).

## Run order
| Step | Script | What it does |
|---|---|---|
| 1 | `build_dataset.py` | Joins the pipeline's files into one table with a row per run: its rating and every candidate predictor |
| 2 | `clean_dataset.py` | Repairs, flags or drops doubtful runs, lists them for review with OSM links, and sets the test runs aside |
| 3 | `train_models.py` | Chooses predictors, tunes the models and fixes the three candidates, without looking at the test runs |
| 4 | `evaluate_models.py` | Scores the candidates once on both sets of test runs |
| 5 | `resort_viewer.py` | Draws every resort in 3D with its runs, each with its official rating beside what the models predict |
| 6 | `model_dashboard.py` | Puts all results on one HTML page |
| 7 | `group_page.py` | Compares the runs of groups with one resort with those of groups with several, on a page of its own |
| 8 | `load_ratings.py` | Copies the ratings of the recommended model into the database, by permanent id |
| 9 | `process_pages.py` | Writes the pages that document every step |

Run each from the repository root and always pass the data folder of the main checkout. Steps 1 to 3:

```bash
python difficulty_model/build_dataset.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
python difficulty_model/clean_dataset.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
python difficulty_model/train_models.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

The command of step 4 is not in this block, because it opens the test runs. It is in the section on step 4, with what to know before you run it.

Steps 5, 6, 7 and 9 make the pages, in this order, and each step has its command in its own section. Step 8 only needs step 4 and the database. The pages of steps 6 and 9 check whether the 3D page of step 5 shows the same models as they do.

All results go to `<data-dir>/model/`, which git ignores. A script does nothing when its inputs, the settings and its code are the same as last time. `--force` runs it anyway, and `--report` prints the summary without writing anything.

Run times on the full data:

- Step 1: 55 s, and 2.6 GB of memory when the per-run steepness figures are remade (memory measured before there were run areas). It writes 32,862 rows (30,729 run lines and 2,133 run areas) in 937 groups, the largest with 3.8% of the runs.
- Step 2: 11 to 16 s and 0.8 GB. It leaves 29,472 runs for modeling (20,190 for development, 5,880 in the out-of-resort test, 3,402 in the in-resort test), 1,922 of them run areas; 3,075 are only scored and 315 dropped.
- Step 3: 25 min 57 s with `--jobs 6` and 2.5 GB.
- Step 4: 2 min 27 s with `--jobs 6` and 1.0 GB.
- Step 5: 3 min 26 s and 2.3 GB. It writes 112 MB.
- Step 6: 7 s. The page has 9 MB.
- Step 7: 20 s. The page has 7 MB.
- Step 8: 10 s.
- Step 9: 3 s. The page has 0.5 MB.

## Target
The four classes the models predict, and the OSM ratings (`piste:difficulty`) each one holds:

| Class | OSM rating |
|---|---|
| 0 easy | `novice`, `easy` |
| 1 intermediate | `intermediate` |
| 2 advanced | `advanced` |
| 3 expert | `expert`, `extreme` |

`freeride` describes a kind of terrain, not a step on this scale. Freeride and unrated runs get a predicted difficulty but are never used to fit or test a model.

## Step 1: the dataset (`build_dataset.py`)
Reads three files of `<data-dir>/out/`: `ski_nature_merged.gpkg` (tags, lines and outlines), `ski_elevation.gpkg` (slope samples, and the paths down the run areas) and `run_features.gpkg` (surroundings and elevation figures). It asks the PostGIS database for the permanent id of each run line; without the database that column stays empty. Run areas have no such id.

| File | Contents |
|---|---|
| `difficulty_dataset.csv` | One row per downhill run line, then one per run area: its rating as mapped, ids and OSM links, and every candidate predictor |
| `difficulty_dataset.json` | Input files, settings hash, number of lines and areas, runs per rating, groups |
| `run_sample_features.csv/.json` | Steepness figures from the slope samples, kept so that they are measured only once |

The dataset has every column of `run_features.gpkg`. `mapped_as` says whether a row is a run line or a run area, and the predictor `is_area` says the same as 0 or 1. A run that is mapped both ways has a row for each, and nothing is passed from one to the other.

The figures of a run area mean something slightly different:

- The columns `slope_*`, `flat_pct`, the height range (`vertical_m`), the surroundings and the aspect are about its whole ground, so shares are shares of the ground.
- The columns `along_*` and `cross_*`, `fall_line_ratio`, `traverse_pct`, `uphill_pct`, the grades, the stretches (`steepest_*`, `longest_*`, `len_over_*`), `descent_m`, `ascent_share` and `sinuosity` are about one path down it. `length_m` is the length of that path, the same as `path_length_m`.
- Where the path gets stuck (flag `path_straight`), the slope along the run is measured on the whole ground in one straight direction, and `length_m` is the length of that straight line. The predictors in `model_config.PATH_PREDICTORS`, which need a path, are then empty.

Runs within 2 km of each other, or within 25 km when they belong to the same resort, form a **group** (`group_id`): a resort with its neighbours. The distance is measured between the starts, middles and ends of the runs; for a run area these are the points of the way down it, or a point on its ground if it has none.

## Step 2: cleaning and test runs (`clean_dataset.py`)
Reads `difficulty_dataset.csv`, and the run lines and run areas of `ski_nature_merged.gpkg` to find runs mapped twice and runs on the same ground. It stops if that file, or the code or settings of step 1 (any edit of `model_config.py` counts), changed since step 1: run step 1 again first.

| File | Contents |
|---|---|
| `difficulty_model_data.csv` | Every run and column of the dataset, plus the columns below |
| `difficulty_cleaning.json` | Runs per rule, status, flag and split; lines and areas per split; how many runs are on the same ground; dropped share per class; the random seeds used; rows of the review files |
| `difficulty_cleaning_review.csv/.html` | Every run that was dropped, repaired, only scored, merged from different ratings, or kept although it lies along a longer run, with links to openstreetmap.org |
| `difficulty_same_ground_review.csv/.html` | Every pair of runs on the same ground (see below), which must be on the same side of a split: both runs with links to openstreetmap.org, the metres of the line inside the area or, for two areas, the percent of the smaller one that both have, the resort, the group, the trail and the split. It never shows a rating |

Until the final test of these runs is done (`candidates.json` says so), `difficulty_cleaning_review` leaves out the ratings of the test runs, and of dropped runs in the groups of test runs, because such a run may be a test run mapped twice. The column `rating_note` marks these rows. Only that a dropped run is rated freeride is still shown, because that is no rating on the scale. Run the script again after the final test: it then puts the ratings in. If the dataset is built again and the modelled runs or their splits are no longer the same, the ratings are left out again, because some of the test runs were never tested. When only the review files are to be written again, or one of them is missing, the dataset and `difficulty_cleaning.json` stay as they are.

| Added column | Meaning |
|---|---|
| `status` | `model` (used to fit or test), `score_only` (gets a prediction only) or `dropped` |
| `drop_rule` | The rule that dropped the run |
| `y`, `y6` | The rating as class 0-3, and as one of six levels (novice 0 to extreme 5) |
| `very_short`, `short`, `very_long`, `flat`, `overlaps_longer_run`, `drawn_uphill`, `steep_flag`, `dem_coarse`, `mixed_sources`, `label_conflict`, `is_road`, `closed_loop`, `aspect_missing` | Flags, 0 or 1 (`dem_coarse` and `is_road` are in the dataset already) |
| `slope_p90_grp_rank` and the rest of block G in `model_config.py` | How steep, long and high the run is beside the others of its group. All runs that were not dropped count, also those of the test sets. Only their terrain is used, never their rating |
| `trail_id` | Runs of one group with the same name share it, and so do runs on the same ground (see below), so a trail can hold several names. Any other run without a name has its own |
| `area_on_line` | 1 for a run area on the same ground as a run line, else 0 |
| `split` | `dev`, `test` or `test_in` (see below); empty unless `status` is `model` |
| `cv_fold_r1`, `cv_fold_r2`, `cv_fold_r3` | Fold 0-4 of each `dev` run in three repeats |

### Cleaning rules
Applied in this order. A run is dropped by the first drop rule that matches, whether it is rated or not. A flagged run is kept.

| Rule | A run that ... | What happens |
|---|---|---|
| R01 | has a rating written with capitals or spaces, or a list of ratings | Repaired (the hardest of a list is taken) |
| R02 | has no rating | Only scored |
| R03 | is rated `freeride`. A merged run has the hardest rating of its pieces, and there `freeride` comes above every rating but `extreme`: so one piece tagged `freeride` makes the whole run count as freeride, unless another piece is `extreme` | Only scored |
| R04 | has a rating that is not on the OSM list | Dropped |
| R05 | is tagged abandoned, disused, proposed, razed or removed | Dropped |
| R06 | is shorter than 50 m | Flag `very_short` |
| R07 | has no heights for all or part of it, or fewer than 5 slope samples, or is a run area with no way down it (level ground) | Dropped |
| R08 | has less than 5 m of vertical | Flag `flat` |
| R09 | has heights from two height datums | Dropped |
| R10 | is steeper than 55 degrees over half its length (a run area: over half its ground) | Dropped |
| R11 | is a run line within 5 m of a longer line of its group for 90% of its length (for runs under 20 m: within a quarter of their length). A longer run that was itself dropped, by this rule or one above, does not count | No name, or the same name (small misspellings ignored): dropped as mapped twice; the longer run stays. Another name: kept, flag `overlaps_longer_run`, and listed for review as "kept; flagged" |
| R12 | is drawn uphill: its line does not end lower than it starts. The parts of a run that has several are stored in any order, so such a run counts as drawn uphill when its parts together climb more than they drop | Flag `drawn_uphill` |
| R13 | has a grade over 100% | Flag `steep_flag` |
| R14 | has heights from 10 m or 30 m data | Flag `dem_coarse` |
| R15 | has heights from more than one source | Flag `mixed_sources`; the 3D page warns that the height profile can step where two sources meet |
| R16 | was merged from pieces with different ratings | Flag `label_conflict`; the hardest rating is kept |
| R17 | is 50-100 m long, or longer than 5,000 m | Flag `short` or `very_long` |
| R18 | is also a road or path | Flag `is_road` |
| R19 | is a closed loop, or nearly one; never a run area without a path, which has no sinuosity for that reason | Flag `closed_loop` |
| R20 | is on ground too flat to face any direction | Neutral aspect values; flag `aspect_missing` |

A run area and the line down it are two ways to map a run, so neither is dropped as mapped twice. An area whose path gets stuck is kept, although it lacks the predictors that need a path.

No rule compares a rating with the terrain. A steep run rated easy stays as it is, because dropping such runs would make the models look better than they are.

### Test runs
Two sets of runs are set aside before any model is fitted:

- **Out-of-resort (`test`)**: about 20% of the runs, in whole groups. It shows how good a model is at a resort it never saw.
- **In-resort (`test_in`)**: 15% of the trails at the other resorts. It shows how good a model is on new trails of a resort it knows. All pieces of a named trail are on the same side, and every group keeps at least one development run.

A run area and a run line on the **same ground** are always on the same side, because a model that learned from one would know the answer for the other. They are on the same ground when 50 m of the line are inside the area or, if that is less, half of the line or half of the area's longer side. Two areas are when they share half of the smaller one. This also holds through others: all lines of one area are together, and so are two runs that only an unrated run joins.

The lines are divided first, as if there were no areas, so no line is held back because of an area. Then the areas follow:

- In the groups of the out-of-resort set they belong to that set.
- In the other groups they go where the lines on their ground are. If one of these lines is for development, all runs on that ground are, so the in-resort set loses a few lines.
- Of the areas (or sets of areas on the same ground) without a line whose status is `model`, 15% go to the in-resort set.
- A group without such a line is for development.

The other runs (`dev`) are for development. They are divided into five folds of whole groups, three times over. Each division tries one random seed after the other until every fold holds 15-25% of the runs, the share of each class is within 5 points of the overall share, and (for the development folds) every fold has at least 50 runs of each class.

## Step 3: training (`train_models.py`)
Reads `difficulty_model_data.csv` and `difficulty_cleaning.json`, and uses development runs only and, for one check, the runs without a rating. It stops if the code or settings of step 2 changed since step 2 (any edit of `model_config.py` counts): run step 2 again first. It chooses the predictors, tries settings for each kind of model, and fixes three candidates of different kinds. Three simple baselines are fitted beside them: the class shares (B0), the slope alone (B1), and the slope compared with nearby runs (B2).

| File | Contents |
|---|---|
| `candidates.json` | The three candidates and which one is recommended, frozen for the test; every time the test runs were looked at |
| `models/` | The candidates and baselines, fitted on all development runs. The files of B1 and B2 (and of F1, if it is a candidate) hold the ratings of those runs, because they keep the whole statsmodels result, so they are not for shipping as they are |
| `development.json` | Comparison of all models, checks, learning curves, calibration, whether each final fit converged, the inputs and versions used, and the md5 of every model file (`model_md5`) and of `oof_predictions.csv` (`oof_md5`) |
| `cv_results.csv` | Every setting tried, scored on each fold. `not_converged` is 1 where the fit stopped before its coefficients settled, and empty where it failed with an error |
| `oof_predictions.csv` | A prediction for every development run by models that did not see it |
| `feature_spec.json` | The predictors of each model and how they are prepared |
| `variable_analysis.csv`, `binning.json`, `binning_base.json`, `correlation.csv`, `selection_log.csv` | What is known about each predictor, and why it stayed or went |

| Option | Effect |
|---|---|
| `--quick` | Only shows that the script works: few settings, small models, results in `model/quick/`. They mean nothing. Takes 6 min 31 s and 1.4 GB of memory on the full data (13,156 development runs after its pretend test runs are set aside) |
| `--jobs` | Number of parallel threads |
| `--refreeze` | Trains again although the test runs were already looked at. This stays on record |

The linear models (F1 and F2) can't use predictors side by side that say nearly the same together. This is measured by the variance inflation factor (VIF), which must be under 5 for each. It is worked out from the values as measured (for a predictor that is nearly always 0: from whether it is above 0), before extreme values are capped and logarithms are taken, so the columns that a model is fitted on can have a higher one. While a VIF is over the limit, one predictor after the other is dropped: the weakest of those whose removal alone brings every VIF under the limit, even when its own VIF is fine. Only when no single removal is enough, the one with the highest VIF goes. The strongest predictor always stays; when only its VIF is too high, the one goes that lowers it most. `selection_log.csv` says for every dropped predictor which of these rules applied.

No model calls a class impossible. The random forest (F3), the XGBoost model per threshold (F5) and the ordered logits (F1, B1, B2) could give a class a probability of exactly 0, so 0.001 (`PROB_FLOOR`) is added to each of their probabilities before they are scaled to add up to 1. The others (B0, F2, F4, F6) don't need it.

Within a kind of model, the setting used is the simplest of the three best settings that is within one SE (standard error of the difference) of the best.

**The figures in `development.json` are slightly optimistic.** The settings are tuned on other folds than those of the comparison of all models. But the last choice, among the three best settings of each kind, and the choice of the candidates are made on the folds of that comparison, and the predictors are chosen on all development runs. In the first run on the real data, F4 (XGBoost) had a ranked probability score (RPS, lower is better) of 0.0849; with the predictors and the setting chosen again inside each fold it was 0.0855. Only the results on the test runs (step 4) are quoted as the performance of the models.

The settings tried are in `SEARCH_SPACES` of `model_config.py`. The range for the neural network's penalty (`alpha` of F6) was widened from 0.1 to 3 after the first development run, because the scores were still improving towards that limit. The test runs had not been looked at.

A kind of model is left out of the comparison only when none of its settings was fitted in every fold. The script stops without writing anything when a kind of model could not be fitted a single time, or when a baseline is missing a score. The ordered logit (F1) is an exception: when its only problem is that it did not converge, the training goes on, and the multinomial logit (F2) takes its place as the simple candidate. F2 also takes its place when it is better by more than one SE and F1 did not pass the check of its assumption (each predictor matters equally at every threshold between two classes). When that could not be checked because some threshold has no best fit, the log names the predictors, and the reason in `candidates.json` says so.

Once the test runs have been looked at, the script refuses to train again without `--refreeze`, because what they showed must not guide the next choice.

## Step 4: the test (`evaluate_models.py`)
Scores the three frozen candidates and the baselines on both sets of test runs, and works out how good they are, how sure that is, and whether they differ. Every result is given for both sets: `out` (out-of-resort) and `in` (in-resort).

| File | Contents |
|---|---|
| `test_predictions.csv` | The class probabilities of every test run, by each candidate and baseline. `raw_p0`..`raw_p3` are those before the temperature |
| `predictions_all_runs.csv` | Each candidate's probabilities, most probable class and expected score for every run that was not dropped. A development run has the prediction of a model that did not see it (`prediction_type` is `oof`), every other run that of the final model (`final`) |
| `bootstrap.csv` | The main metrics in 1,000 random draws of whole groups, from which the 95% intervals come |
| `segments.csv` | The results by kind of run: `mapped_as` (a line; an area on a line, which shares its ground with a run line; an area without a line), country, longitude, resolution of the heights, resort or not, size of the group, length, gladed, groomed, `ctx_missing` (the group is too small to compare the run with), every cleaning flag, and every resort with at least 20 test runs. Kinds with fewer than 30 test runs have no figures. Two rows per model are about `all runs`: "every run counts the same" is the usual result, "every group counts the same" the mean over the results of the groups, so that large resorts have no more weight than small ones |
| `sensitivity.csv` | The results when the candidates are fitted again on other runs, and those of the frozen candidates on the same runs (see below) |
| `difficulty_model_errors.csv/.html` | The 100 rated runs whose rating is furthest from the prediction of the recommended candidate, with links to openstreetmap.org and whether it is a `line` or an `area` (`mapped_as`). Some of these ratings are probably wrong in OSM |
| `metrics.json` | All other results: metrics and intervals, tables per class and per tenth of the score, curves, differences between the candidates, differences of each candidate to the simple rules B1 and B2 (`vs_baselines`), calibration, in-resort against out-of-resort, and the analyses below. `notes` says what to know about some of them |

| Option | Effect |
|---|---|
| `--final-test` | Opens the test runs and scores them. Without it nothing is scored; the script only says what it would do |
| `--force` | With `--final-test`: works the results out again although they are up to date |
| `--report` | Prints the stored summary; never opens the test runs |
| `--quick` | Only shows that the script works, after `train_models.py --quick`: it uses development runs that were left out there. The results mean nothing |

**The test runs are meant to be looked at once.** Run the command below only when the candidates are final and you have read the checks that step 3 printed about them. Each look is noted in `candidates.json`, and from then on `train_models.py` refuses to train again. The predictions are saved first, so when something later fails, or the code or a setting of an analysis changes, the script works on from the file and that is not another look. `config_hash` in `metrics.json` tells which settings the results were made with.

```bash
python difficulty_model/evaluate_models.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data" --final-test
```

Before the test runs are opened, the script stops if the data, the models or the out-of-fold predictions are not the ones that were frozen (the md5 of every model file and of `oof_predictions.csv` is compared), and, as long as no predictions are saved, also if the settings are not, or if `model_metrics.py`, `ordinal_models.py`, `variable_analysis.py`, `clean_dataset.py` or `model_config.py` was edited since the training: it names the files, and `train_models.py` must run again first. Without `--final-test` it tells you so beforehand. Two checks can only come later: that the new predictions are complete, before they are saved, and that the saved predictions are still what the models give the test runs now, before any result is worked out. The second one also finds a changed setting that reaches the predictions. Once the test runs have been looked at, restore what was changed: training again needs `--refreeze`, and the new candidates another look.

All results are about run lines and run areas together, but for the segment `mapped_as` and the refit `lines_only`. A run that is mapped and rated both ways, as a line and as an area on its ground, counts as two runs everywhere.

Three figures need care. `rps_skill` compares a model with always giving the class shares of the test runs themselves, so the baseline B0, which knows only those of the development runs, scores slightly under 0. McNemar's test counts runs as independent although runs of one resort are alike, so go by the paired differences. The intervals of `vs_baselines` are not corrected for the number of comparisons; and the check of step 3 that a candidate beats B1 by more than 2 standard errors was about the cross-validation, not about the test runs.

### Further analyses
In `metrics.json`. Those marked with * look at the out-of-resort test runs only.

| Key | What it answers |
|---|---|
| `stability` | Are the results on the test runs as good as in development? |
| `psi` | Do the scores and the predictors* have the same distribution as in development? Under 0.10 is stable, over 0.25 shifted. Predictors with missing values are compared where they have one, and the missing shares are given beside |
| `interpretation`* | What do the candidates go by? Coefficients of the simple candidate, how much worse each model gets when a predictor is shuffled, how the score changes with the six most important predictors, and the contributions inside the XGBoost models |
| `group_bias`* | Do some resorts rate harder than the model expects? `mean_residual` is the rating less the score, so above 0 means that the resort rates its runs harder than the model does. `icc` is the share of the errors that the runs of a resort have in common: the resort's way of rating, or something about the resort that the predictors miss, such as coarse heights or a resort that is only half mapped. It can't tell these apart. (`bias` in `segments.csv` has the opposite sign: score less rating) |
| `merge_check`* | Can the models tell `novice` from `easy`, and `expert` from `extreme`, which share a class? |
| `largest_group_effect`* | How much do the results depend on the largest group? |
| `score_only` | What do the models say about unrated and freeride runs? |

### Refits (`sensitivity.csv`)
Each check fits the three frozen configurations again, with the same settings, on the development runs that qualify, and scores the test runs that qualify. Every check has two rows per candidate and test set, told apart by the column `fit`:

- `refit`: the candidate fitted again.
- `frozen`: the candidate as it was frozen, measured on the same runs from its saved predictions. Nothing is fitted for it, and it is no new look at the test runs.

So the difference between the two rows shows what fitting without the other runs changes. A difference between a check and the results on all test runs is mostly due to the kind of run.

| `check` | Runs that qualify |
|---|---|
| `lines_only` | Mapped as a line. A `frozen` row better than the `refit` speaks for learning from the run areas as well, a worse one against it, and that is all it says about the areas: the settings, tree counts and temperatures were chosen with them, and the predictors of block G still count them. The difference has no interval, so a small one may be chance |
| `fine_dem_only` | No heights from 10 m or 30 m data |
| `no_label_conflict` | Merged pieces agree on the rating |
| `no_short_flat` | Neither `very_short` nor `flat` |
| `min_length_100` | At least 100 m long |
| `six_level` | All, with the six OSM ratings as classes. The figures of the refit are on another scale than all others, also than those of its `frozen` row, which has the four classes |
| `leave_band_out` | All, development and test runs together (`test_set` is `pooled`): fitted on three longitude bands, measured on the fourth (`left_out`). The `frozen` row takes the out-of-fold predictions for the development runs of that band; its `n_train` is the number of all development runs, although the models behind these predictions were fitted on about four fifths of them |

When the runs allow no fit, the figures are missing and `note` says why; the log says it too. The file has no rows when `model_config.py` changed since the candidates were frozen, because such refits would say nothing about them.

## Step 5: the 3D page (`resort_viewer.py`)
Draws every resort in 3D with its ground, runs, run areas and lifts, and sets the official rating of each run beside what the three candidates predict. The predictions it shows are those that steps 3 and 4 stored. Only for the field "Rate as if at" does it use the finished models themselves (`what_if.py`). It never fits a model.

**Lines and areas are counted apart.** A run that is mapped only as an area is drawn as an outline, with its rating, its predictions and the same panel as a line. The figures of the ground, the vertical and the surroundings are about the whole area; its length, its height profile and the figures along the run are about one way down it. Where no way down was found the panel says so and there is no profile. An area with a run line inside is not drawn, because that line stands for it, and neither is one over 500 m from every run line. The shares of a resort, the usual range of each figure and how often predictions as sure as the one shown were right are about lines or about areas, never both; for areas the last two come from the development areas that share no ground with a run line. So the shares differ from those of the dashboard, which counts all lines and areas together. Only the rank of a run beside its neighbours, and how many these are, count lines and areas; the page then says "runs and run areas".

It reads heights, as `elevation.py` does. So activate the conda env before you run it (`conda activate coding-projects`; it sets `PROJ_NETWORK=ON`), and make sure that `cdn.proj.org` can be reached. Otherwise heights on USGS data differ by up to 0.3 m.

```bash
PROJ_NETWORK=ON python difficulty_model/resort_viewer.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

| File | Contents |
|---|---|
| `difficulty_model_resorts.html` | The page. It opens in any browser without a network |
| `resorts/index.js` | The list of all resorts, and what they share |
| `resorts/as_if.js` | The finished models and the terrain of every group, loaded only when the field "Rate as if at" is used |
| `resorts/<key>.js` | One resort: its ground, runs, run areas and lifts |
| `resorts/ratings.csv` | The class each candidate gives each run on the page; the dashboard reads it |
| `resorts/manifest.json` | What it was built from, counts, times |

**Every rating on the page is by the finished model**, so a run has the same rating with the field "Rate as if at" empty or filled with its own resort. The finished models were trained on the development runs, so these agree with their official rating more often than a run at a new resort would (run lines, candidate 2: 75.0% instead of 66.4%). The page says so under its shares and in the panel of such a run; only the test runs show how accurate a model is. How sure a prediction is and how often such predictions were right is still counted from predictions by models that had not learned from the run. The database (step 8) holds the finished model's ratings too. The dashboard rates development runs by models that had not learned from them, so its rating of a development run can differ from the page's. Its list of the largest misses shows both.

The folder `resorts/` must stay beside the page, or the page has nothing to show. The links from and to the other three pages work as long as all four stay in one folder.

**Test runs stay hidden until the final test.** Until the final test of the present candidates is finished, neither the page nor its files hold the rating of a test run or a prediction for it. A dropped run whose group holds such test runs, lines or areas, shows no rating either, because it may be one of them mapped a second time; its panel says so. This is stricter than the review files of step 2, which still say of a dropped run that it is rated freeride.

The script stops and leaves the old files as they are, among others:

- when the map or the heights changed since step 1: run the steps again from step 1 first;
- when step 1 ran again and step 2 did not, so that the runs are those of an older dataset: run `clean_dataset.py` first;
- when a run line or a run area got lost: as many must be read as `difficulty_dataset.json` counts;
- when the results of the final test are not complete (`metrics.json`, `predictions_all_runs.csv` and `test_predictions.csv`), or the shares counted on the page, for lines and for areas, are not those of the finished model (development runs) or of the stored test predictions (test runs);
- when a finished model gives a run another prediction than `predictions_all_runs.csv` has;
- when fewer than half of the points of a resort's runs have known ground below them. Then the heights could not be read, most likely because `cdn.proj.org` was out of reach.

| Option | What it does |
|---|---|
| `--quick` | Works on the results of the smoke test in `model/quick/`, which mean nothing. The real test runs stay hidden there for good |
| `--resorts TEXT ...` | Builds only the resorts whose label contains one of the texts, for a quick look. They get a page of their own, `difficulty_model_resorts_part.html`, with its files in `resorts_part/`; the full page stays as it is |
| `--report` | Prints what a build would hold: the run lines and the runs mapped only as areas by kind, and the resorts with coarse ground. Writes nothing |
| `--force` | Builds everything again. Without it, files that are up to date are left alone, and when only the code of the page changed, only the page is written again |

**In a full build, run steps 5, 6, 7 and 9 in this order.** The dashboard and the process pages warn when the 3D page shows other models than the present candidates, or was built before their final test.

What the fields of the page do:

| Field | What it does |
|---|---|
| Resort | Type a part of the name and pick a resort. Return takes the row marked with the arrow keys, else the first one |
| Rate as if at | Rates the runs of the shown resort as if they lay at another one (see below). Clear the field to go back |
| Run | The same for a run, by its name or its OpenStreetMap id. The id also finds a run of another resort |
| Colour by | The model beside the official rating, the official rating, or the rating by the model |
| Model | Which of the three candidates |
| Official rating, Only runs the model rates differently | Show only some of the runs |
| Heights | Draws the heights 1, 1.5 or 2 times as large |
| Whole resort | Shows the whole resort again and clears the chosen run |
| Counted here | Below the view: whether the shares and the list of disagreements are about development runs or test runs, mapped as lines or only as areas. The four are never added up |

In the view:

- Drag to turn it, and drag with the right button to move it. The wheel zooms after a click into the view, until the pointer leaves it; before that it scrolls the page.
- Click a run to choose it. Its panel shows the official rating, what the model predicts and how far to trust that, its height profile, and how it compares with the runs around it.
- `n` and `p` step through the runs that the model rates differently, and `Esc` clears the chosen run. These keys do nothing while you type in a field.
- The address of the page names the chosen run (`#run=w123`) and the resort of "Rate as if at" (`&as=w456`), so a link opens them directly.

**Rate as if at.** The models know a run's terrain and how it compares with the runs around it. This field changes the second part:

- All ten predictors of block G are worked out as `run_groups.context_features` would with this one run added to the runs of the other resort: their vertical, the usual steepness and its spread, the ranks of the run, its distance from the middle, the height of its top, and whether there are too few runs to compare with. Runs move one at a time, never together.
- "Resort" means its group, as in the models: the resort and its neighbours. For two resorts of one group no run is rated differently there than here, and the page says so. A resort whose runs were all left out of the modeling can't be chosen.
- A run keeps its height above the lowest point of its own group, not its height above sea level.
- Everything else stays as it is: slope, length, surroundings and tags of the run.
- The colours, the counts, the list and the filter then compare the rating there with the rating here, both by the same finished model. It is the same rating as the one the page shows while the field is empty.
- Runs of every kind are rated there: development, test, unrated and freeride. Runs that were dropped have no prediction from any model, so they stay as they are.
- It does not show how strict the other resort is with its ratings, because the models don't know that. Nor does it show how often the models are right there, because nobody rated these runs there.

## Step 6: the dashboard (`model_dashboard.py`)
Puts the saved results on one page, `difficulty_model_dashboard.html`. It fits and scores nothing, so it can be run at any time and never touches the test runs.

```bash
python difficulty_model/model_dashboard.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

To open the built page in the browser (macOS), run `scripts/open_dashboard.sh`. It takes the data folder of the main checkout unless you give it another one as its argument, and it does not build the page.

The page is a single file that opens in any browser without a network, in a light or a dark theme (the button is in the bar at the top). The bar also links three more pages: "3D resorts", written by `resort_viewer.py` (step 5), "How it was made", written by `process_pages.py` (step 9), and "Resort groups", written by `group_page.py` (step 7). The line under the title says which models the page is about and how far the final test is. "How this was made" beside the title of a section opens the page of step 9 on that subject. All these links work as long as the pages stay in one folder. Click a column heading to sort a table. A table that is wider than its box says so and scrolls sideways. Each section can be collapsed with the button beside its heading; the list at the side marks the section in view, and picking one there opens it again. Where results exist for both sets of test runs, a switch at the top of the section shows one or the other. Where there is a set of figures per candidate, metric or predictor, buttons or a list let you pick one.

| Section | What it shows |
|---|---|
| 1. Summary | How many of the runs are run areas, a card per candidate and baseline with the main metrics on both sets of test runs, the recommended model and why, what to keep in mind, and how often each model gives the official rating. Warnings come first: a smoke test, development figures of another training or test results of other candidates than the present ones, a dataset or settings that changed since, a repeated test, replaced candidates, failed checks, or a 3D page that shows other models or was built before the final test (run step 5 again) |
| 2. Data and target | What the cleaning did, which rating becomes which class, the splits, and the groups of runs |
| 3. Steepness bands (Part A) | How much of a run lies in each band of steepness, by rating, for the slope of the ground and along the run, and what the bands add to the older slope figures |
| 4. Variable analysis | Every candidate predictor with what it says about the rating and why it was kept or dropped, a chart for each of them, which ones say the same, what each block of predictors is worth, and whether other runs would give the same choice |
| 5. Transformation and normalization | What is done to each predictor before a model sees it, and why |
| 6. Model development | The kinds of model and their settings, the comparison in cross-validation, learning curves, how the candidates were chosen, and how often each model gives the official rating of development runs |
| 7. Candidate specifications | Per candidate: its settings and predictors, the importance of the predictors, and how the score changes with them; for candidate 1, the benchmark, also its coefficients |
| 8. Test results | All metrics with intervals, both test sets side by side, how often each model gives the official rating, a harder or an easier one, confusion matrices, ROC and CAP curves, and the spread of the scores |
| 9. Calibration | Whether a probability of 70% comes true in 70% of the cases, predicted and rated class shares, and the temperature |
| 10. Model comparison | The differences between the candidates with intervals and p values, how much better each is than the simple rules B1 and B2, how often they agree, and how far the results fall from the runs fitted on to the test runs |
| 11. Stability and segments | Results by kind of run (run lines and run areas first) and by resort, known against new resorts, drift (PSI), the effect of the largest group, and the refits, each beside the frozen candidate on the same runs |
| 12. Errors | The 50 largest misses with links to OpenStreetMap and, for run lines, to the run in the 3D page ("3D"), each with the predicted class and, beside it, the class the 3D page shows (only when the 3D page is up to date), how often runs of each official rating are rated easier or harder, what the misses of a resort have in common, and doubtful ratings |
| 13. Unlabelled and freeride runs | What the models call the runs without a rating, and whether those are like the rated ones |
| 14. Limits, definitions and provenance | What the numbers do not show, the formula of every metric, and the data, settings, seeds and library versions behind the page |

"The official rating" on the page is the rating in OpenStreetMap, in the four classes (novice counts as easy, extreme as expert). A model gives a run its most probable class, and five shares compare the two: "Same rating", "Rated harder" and "Rated easier" add up to 100%; "Within 1" and "Within 2" are at most one or two classes off, the same rating included. "Within 2" says almost nothing, because it fails only when an easy run is called expert or the reverse. Development runs are counted from `oof_predictions.csv` and always shown apart from the test runs; their shares are slightly optimistic.

Before step 4 has run, the page shows the development and says "not available" or "not evaluated yet" where the test results will be. The same happens to results of an older `evaluate_models.py` that lack something the page needs: it names what is missing and asks you to run that script again. Test results of other candidates than the present ones, and development figures of another training, are not shown either, nor are those of which nobody can tell whose they are: their places say so and name what to do. Runs without a resort name appear under the resort that most runs of their group carry ("Snow Valley, runs without a resort name"), or as "unnamed area near" their latitude and longitude when no run of the group has one, because the group ids are new with every build of the dataset. When the dataset is not the file that the results were made from, a warning says so and groups go by their id alone. It names what to do: running step 4 again is enough when the file was only written again, and nothing is opened a second time. The page never shows where the files lie on your computer; the review files are links that work as long as the page stays in its folder. It is built again when a file it reads, the settings, the code or the version of plotly changed. `--force` builds it anyway, `--report` prints the main results without writing, and `--quick` shows the smoke test of the other scripts (in `model/quick/`), whose results mean nothing. The quick page takes only the dataset files from `model/`; results that are missing in `model/quick/` are "not available", even when the full run has them. A page of more than 12 MB is not written.

## Step 7: groups with one and with several resorts (`group_page.py`)
The models compare a run with its group: a resort with its neighbours. Some groups join several resorts; the largest runs from Park City to Snowbird. This page shows whether the runs of such groups differ from the runs of groups with one resort, in steepness or in any other variable, at the same official rating. It writes `difficulty_model_groups.html`, the tab "Resort groups", and fits and scores nothing.

```bash
python difficulty_model/group_page.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

| Part of the page | What it shows |
|---|---|
| What is compared | The three sets of groups with their runs, what to keep in mind, the groups with several resorts, and the resorts that count as one although the map gives them several names |
| Most important variables, across all difficulties | The official rating, and the ten variables of each candidate that make its ratings worse by the most when their values are shuffled among the test runs. A row per variable: how far the two sets lie apart over all runs, and at each rating. Choose a variable there to see its charts |
| One variable at one difficulty | Two fields: the variable and the official rating. A number gets one histogram with all sets in it and a Q-Q plot; a variable without an order, such as grooming, a pie per set, all in the same colours. Below them stand the verdict, the measures and the charts in numbers |

**The three sets.** One resort: all runs of the group that name a resort name the same one. Several resorts: they name more. No named resort: such groups are drawn but are in no measure. Nine groups in which the map calls one resort by several names count as one resort (`SAME_RESORT` in `group_stats.py`); that changes no group and no figure of a run.

**Two p values.** The usual one treats every run as a separate observation. The runs of a resort are alike, so it is far too small: it calls about 7 of 10 comparisons on this page different, the other one 1 of 100. The other one asks how often a difference at least as large comes about when whole groups get the labels "one resort" and "several resorts" at random. Labels are exchanged only within classes of size (limits at 30, 75, 150 and 250 rated runs), because larger resorts are steeper and groups with several resorts are larger. The verdict goes by this second one.

**What a verdict can say.** "Different", or "No clear difference". The second does not mean that the sets are the same: few groups have several resorts, so a small difference can't be told from chance. Variables that describe the group itself get no verdict, and those that compare a run with its group only get one for a single rating.

**The test runs are included** once the final test of the candidates is finished; before that, with `--quick`, and when the dataset is not the one that was tested, the page uses development runs only and says why. So if the page leads to another way of comparing runs with their group, the two test sets can't confirm that it is better.

Flags: `--data-dir`, `--force`, `--report` (prints the table at the top, writes nothing), `--quick` (the results of the smoke test in `model/quick/`). It takes about 20 s.

## Step 8: the ratings in the database (`load_ratings.py`)
Puts the rating of the recommended candidate for every run and run area into the local PostGIS database (see `osm_data/README.md`): the finished model's, as on the 3D page. It fits nothing and changes no file.

```bash
python difficulty_model/load_ratings.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

| In schema `ratings` | Contents |
|---|---|
| `models` | One row per training: which candidate is the recommended one, how often it was right in the final test (`accuracy_new_resorts`, `accuracy_new_trails`) and at most one class off (`within_one_*`), when it was frozen, tested and loaded, and of which moment the map was (`osm_snapshot`). |
| `run_ratings` | One row per training and run: `model_class` (0 to 3) and `model_difficulty` (its name), `model_score` (the expected class, such as 1.7), `p_easy` to `p_expert`, the official rating on the same scale (`official_class`, `official_difficulty`; empty for unrated and freeride runs), `prediction_type` and `split`. |
| `current_ratings` | A view of the training that was loaded last, for all runs that are on the map now, with their kind and name. Use this one. |

**Every rating is by the finished model**, so the database gives a run the same rating as the 3D page. The model learned from the official ratings of the development runs (`split` = `dev`), so these agree with their official rating more often than a run at a new resort would: for accuracy quote `models`, which holds the test, never a count over `run_ratings`. `prediction_type` is `final` for every run; only ratings loaded by an earlier version of the script can hold `oof` (by a model that never saw the run's group).

The runs that the model rates harder than their official rating, the largest differences first:

```sql
SELECT r.name, r.official_difficulty, r.model_difficulty, round(v.max_grade_pct) AS max_pct
FROM ratings.current_ratings AS r JOIN ski.runs AS v USING (feature_id)
WHERE r.model_class > r.official_class ORDER BY r.model_score - r.official_class DESC LIMIT 20;
```

For run areas join `ski.run_areas`. `ski.runs` has a column `difficulty` too: that is the rating as it is in OSM, with more words than the four classes, so compare `model_difficulty` with `official_difficulty`.

- **After a map update** the ratings stay with their runs, because they are stored by permanent id. A run that is gone is not in `current_ratings`; a new one has no rating until a model rates it; one that was redrawn keeps the rating of its old shape.
- **Loading again:** the script does nothing when these ratings are the last ones loaded. Another training is added beside the older ones, and `current_ratings` then shows it. The ids come from the log of the load of the ratings' own map, so this also works when the database holds a newer map by now.
- **It stops** and changes nothing when the final test is not finished, when the files are not all about the same candidates and runs, when the counts of the test or the predictions of the development runs come out different, when the model file is not that of the training or does not give the other runs their stored predictions, or when a run has no permanent id because its map was never loaded with this version of `load_database.py`, or only with the pieces of runs joined in another way. Never rebuild the dataset to get past such a stop: that would need a new training.

Flags: `--data-dir`, `--dbname` (default `skiing`), `--force`, `--report` (says what is loaded, writes nothing).

## Step 9: how it was made (`process_pages.py`)
Writes `difficulty_model_process.html`, which documents how the data and the results were made, one page per step. It reads what the other scripts recorded and changes nothing, so it can be run at any time.

```bash
python difficulty_model/process_pages.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

There are twenty-eight pages:

- an overview and the steps of the OSM pipeline, from the download of the map to the database;
- steps 1 to 3 above: the dataset with a definition of every predictor, its cleaning, the test runs, the choice of the predictors, their preparation, the models, the training, the candidates, and the correction of their probabilities;
- the results: the test, the further analyses, the 3D map, the agreement with the official rating with an example to count along, the comparison of groups with one and with several resorts, and the ratings in the database;
- about everything: what the numbers do not show, where all of it comes from (state of the map, every setting, seeds, hashes, versions, run times, and all commands in order), and what each measure means and how it is worked out.

The pages on the test, the further analyses and the agreement say how far the final test is. Until it is finished for the present candidates they explain the method and show no result.

At the top the pages warn, with the titles of the dashboard and in its words, of a smoke test, development figures of another training, test results of other candidates than the present ones, a dataset that is not the one of the results, and a 3D page that shows other models or was built before the final test. The dashboard has further warnings of its own, such as the one about a test that was repeated. Test results of other candidates are left out, and so are the links to their list of the largest errors. The same goes for results of which nobody can tell whose they are.

Every page of a step says what its step does and why, which files it reads and writes, its settings, the counts of the last run, what is checked, where the review files are and how to run it. Pick a step in the list at the side, or add its name to the address (`#merge`). Without JavaScript all pages stand one below the other.

No setting, count or other number in the sentences is typed by hand. (What a setting means is quoted from the comment beside it in the code, and such a comment may hold a number.)

- A setting or count is the one that the step recorded beside its data. When the code has another value today, the page shows both.
- A value that the record does not hold comes from the code as it is now and is marked with †.
- The settings in `model_config.py` are not recorded one by one, only their hash. While it is the same as when the data was made, the candidates were frozen or, for the pages on the test and the further analyses, the results were worked out, their values hold. When it is not, the page says so above the table of settings.
- A step without a record says so, and a value that a record lacks is "not recorded". That is not the same as 0: an older version of a script may not have counted it.
- A record that lacks a part which a table needs does not stop the build. The page then says so in the place of its tables and names the script to run again. When that is `train_models.py` and the test runs were opened, which that script refuses, it says what to do instead.

A page also says when its script changed after the data was made, as far as the record allows this to be compared. Its texts describe the script as it is now, so parts of them may then not hold for the data. And it says when its text was not compared with the script since the script changed. `--report` lists all of this and writes nothing. The page is written again when a record, a review file, a text or any script changed; `--force` writes it anyway. `--quick` documents the smoke test in `model/quick/`, and its pages show the commands of a smoke test. A page with a mistake (a number that was not filled in, a link to a step that does not exist, more than 4 MB) is not written, and the older one stays.

After you change a script, read its text in `process_text.py` against it. Then copy the line that `--report` prints into `CHECKED` in that file, and the note on the page goes away.

## Settings
`model_config.py` holds every setting that data, training and evaluation use: random seeds, the target classes, the lists of predictors a model may use, and the limits of the cleaning rules. What concerns only the dashboard (colours, names, the size limit) is at the top of `model_dashboard.py`, so that changing it never makes a new training necessary. The scripts record a hash of all of them, so they can tell when results were made with other settings.

## Tests
```bash
python -m pytest difficulty_model/tests
```

The tests need no real data. Those of `load_ratings.py` that load something make a temporary database on the local PostgreSQL server and remove it again; without a server they are skipped, so look for skipped tests before you rely on them.
