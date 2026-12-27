# Model Ratings in the Database Implementation Plan

> **For agentic workers:** Run and review this plan on Opus at x-high effort. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One database query returns a run or run area together with the difficulty model's rating of it, and that rating still finds its run after a map update.

**Architecture:** `feature_ids.py` gives run areas permanent ids too, as a third kind that never matches runs or lifts. A new script `difficulty_model/load_ratings.py` copies the stored predictions into a schema of its own, `ratings`, keyed by permanent id. `load_database.py` never touches that schema, so a reload of the map keeps the ratings.

**Tech Stack:** Python (pandas, scikit-learn for the confusion matrix), PostgreSQL 18 + PostGIS through `psql`, pytest.

**Spec:** the user's request of 2026-12-26 ("Do part 1": the ratings into the database, with permanent ids for run areas). Run routes keep having no id.

## Global Constraints

- Nothing is trained, scored or tested again. Do not edit `model_config.py`, `build_dataset.py`, `clean_dataset.py`, `train_models.py`, `evaluate_models.py`, `model_metrics.py`, `ordinal_models.py`, `variable_analysis.py`, `sample_features.py`, `run_groups.py` or `elevation.py`: their md5 is part of the records of the dataset and of the training.
- Run areas and run lines stay apart: never matched, linked or merged.
- Every decision about an id, except exact, stands in `feature_ids_review.csv/.html` with openstreetmap.org links.
- The ids of runs and lifts do not change (`feature_ids.py --report` on the live database: all exact).
- Google-style docstrings; maintained libraries instead of hand-written algorithms; no Python database package (`psql` only).
- `CLAUDE.md`, both READMEs, `process_text.py` and `CHECKED` change in the same commit as the code.

## Review Focus

1. A run line and a run area with the same `fid` (they are in different layers): each gets its own id in every view, no row is doubled.
2. A registry made before run areas had ids: its CHECK constraint refuses the new kind until it is widened.
3. Predictions of another training, or of another map than the one in the database: the script stops and changes nothing.
4. A map update after the ratings were loaded: the ratings stay, and a retired run is not in the view.
5. A second run of `load_ratings.py`: does nothing; with `--force` it replaces the rows and does not double them.

---

### Task 1: Permanent ids for run areas

**Files:** Modify `osm_data/feature_ids.py`, `osm_data/load_database.py`. Test `osm_data/tests/test_feature_ids.py`, `osm_data/tests/test_load_database.py`.

**Interfaces, produced:**
- `KINDS = ("run", "lift", "run_area")`, `LAYER_OF = {"run": "lines", "lift": "lines", "run_area": "multipolygons"}`.
- `NewFeature.size` (was `length_m`; metres for a line, square metres for an area; only breaks ties), properties `layer` and `osm_key` (= `members[0]`, by which `terrain.*` and the predictions name the same object).
- `members_of(merged_ids, own_key)`, own_key such as `"w123"` or `"r456"`.
- `osm.feature_ids(layer, fid, osm_key, feature_id, kind, ...)`, primary key `(layer, fid)`, unique `(layer, osm_key)`.
- `feature_id` in `ski.run_areas`, and for run areas in `ski.run_features`.

- [x] Tests: an area never takes the id of a line of the same OSM way (`w10` in use → `w10-2`); exact, overlap (the larger piece keeps the id), retired and name_shape for areas; a line and an area with the same fid both get a row; `views()` and `RUN_FEATURES_VIEW` join on layer; `REGISTRY_DDL` widens the constraint; `read_new_features` on a small GeoPackage with a line, a closed-way area, a relation area and a merged area.
- [x] Implement. `REGISTRY_DDL` drops and adds `features_kind_check` (repeatable). `apply_statements` reads names, details and shapes from both layers.
- [x] A registry that has ids but none of a kind: the review lists all new ones of it (2,133), so every area can be checked.

### Task 2: `difficulty_model/load_ratings.py`

**Files:** Create `difficulty_model/load_ratings.py`, `difficulty_model/tests/test_load_ratings.py`.

**Tables** (schema `ratings`, created if missing, never dropped):
- `ratings.models`, one row per candidate of a training: `candidates_md5`, `candidate` (1-3), `family`, `recommended`, `is_current`, `frozen_at`, `git_commit`, `tested_at`, `accuracy_new_resorts`, `within_one_new_resorts`, `accuracy_new_trails`, `within_one_new_trails`, `osm_snapshot`, `loaded_at`, `signature`. Primary key `(candidates_md5, candidate)`; a unique partial index allows one `is_current`, the recommended candidate of the training loaded last.
- `ratings.run_ratings`: `candidates_md5`, `candidate`, `feature_id` (references `registry.features`), `rating` (0-3), `difficulty` (`CLASS_NAMES`), `score`, `p_easy`, `p_intermediate`, `p_advanced`, `p_expert`, `prediction_type` (`oof`, `final`), `split` (`dev`, `test`, `test_in`, NULL for runs that were only scored). Primary key `(candidates_md5, candidate, feature_id)`, index on `feature_id`.
- `ratings.current_ratings`, a view: the current model's ratings of features that are active in the registry, with `kind`, `name` and `official_difficulty`. It reads only `ratings` and `registry`, so it never blocks the swap of `load_database.py`.

**Stops, before anything is written, when:**
- `candidates.json`, `metrics.json` or `predictions_all_runs.csv` is missing, the final test of the frozen candidates is not finished (`evaluate_models.was_scored`), or `metrics.json` is about others;
- the confusion matrices worked out from the predictions and `difficulty_model_data.csv` are not those of `metrics.json`, or the runs are not all that were not dropped;
- the database holds another map than the one the dataset was built from (`osm.load_info` against `difficulty_dataset.json`), or it has no ids for run areas yet: "Run osm_data/load_database.py first";
- a predicted run has no permanent id.

- [x] Tests without PostgreSQL for the table, the stops and the SQL text; tests with a temporary database when a server answers (skipped otherwise): load, repeat, `--force`, a second training, a retired run, a failed load that changes nothing.
- [x] Implement; one transaction; `--data-dir`, `--dbname`, `--force`, `--report`.

### Task 3: Texts

- [x] `process_text.py`: the page `database`, a new step `ratings` between `analyses` and `viewer`, the wrong sentence that every run has a permanent id, `CHECKED`. `CLAUDE.md`, `osm_data/README.md`, `difficulty_model/README.md`.

### Task 4: Check and load

- [x] All suites and `ruff`. Independent review of the diff.
- [x] Try the whole load in a database of its own, with a copy of the live registry. Then save a dump of the live registry, load the live database, load the ratings, compare counts with the files, rebuild the process pages.

---

## What the review of this plan changed

Where this list and the tasks above differ, this list is what was built.

- **Only the recommended candidate is stored**, not all three: `ratings.models` has a row per training (key `candidates_md5`), and the training loaded last is the current one. No flags or partial index.
- **Clear names:** `model_class`, `model_difficulty`, `model_score` beside `official_class`, `official_difficulty`, because `ski.runs.difficulty` is the raw OSM word.
- **Ids come from `registry.match_log`** for the map that the ratings are about, not from the map now in the database. So a lost schema or a changed script never leads to the advice to rebuild the dataset, which would need a new training. The comparison with `osm.load_info` is gone.
- **More checks:** `metrics.json` must be about these very files, the cleaned runs about the present dataset, and the predictions of the development runs those that the training left.
- **`osm.feature_ids` is now `osm.permanent_ids`**, so that a loader from before this change fails at its swap. It would otherwise close the members of every run area's id without an error.
- **Review files stay** when a load finds everything again exactly, and the first load of all samples every kind.
- **Shapes of areas** are compared by their outer outlines only: a new island is no new run.
- The process page `ratings` stands after `match`.
