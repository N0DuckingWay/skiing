# Rate Runs as if at Another Resort: Implementation Plan

> **For agentic workers:** Run and review this plan on Opus at x-high effort. REQUIRED SUB-SKILL: superpowers:executing-plans or superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A field "Rate as if at" on the 3D resorts page shows how the models would rate the runs of the shown resort if they lay at another one.

**Architecture:** The page is a file opened from disk, so nothing can call Python when a resort is picked. All 926 x 926 pairs of groups are too many to store. So a new module `what_if.py` exports the frozen models and the terrain of every group, and the page works the ratings out itself. Only the resort-related predictors change; what the other predictors add is worked out in Python as far as possible.

**Tech Stack:** Python (pandas, scikit-learn, xgboost), plain JavaScript in `resort_page.py`, pytest with the macOS JavaScript engine (`jsc`).

**Spec:** the user's request of 2026-12-27 ("add in a selector that allows the user to pretend that runs at one resort are being rated as if they're at another resort. This should impact all of the resort-related variables in the modelling dataset"), and the section "Decisions" below.

## Decisions

**1. The resort-related variables are block G of `model_config.BLOCKS`, all eleven:**

| Predictor | As if at the other resort |
|---|---|
| `grp_n_runs`, `grp_vertical_m`, `grp_slope_p90_median`, `grp_slope_p90_iqr` | Those of the other resort's group with this run added |
| `slope_p90_grp_rank`, `steepest_100m_grp_rank`, `length_grp_rank`, `vertical_grp_rank` | The rank of this run among the runs there |
| `slope_p90_grp_z` | Its distance from the median there |
| `ele_top_rel` | See decision 3 |
| `ctx_missing` | 1 if the group there has fewer than 8 runs with this one; the other ten are then missing |

Everything else stays: the run's own slope, size, tags and aspect, and what lies around it (forest, lifts, other runs), because the run itself does not change. `resort`, `group_id`, `lat`, `lon` and `country` are in the dataset, but no model uses them.

**2. Runs move one at a time.** Each run is compared with the real runs of the other resort plus itself, not with the others that move. The definition is: add the one run to the other group and call `run_groups.context_features`, the function that made the training data.

**3. Heights are measured from the base.** `ele_top_rel` depends on height above sea level. Taken literally, Mammoth's runs at Stowe would lie at 2.8 to 3.9 times the height of the mountain (training values are 0 to 1). So the run keeps its height above the lowest point of its own group. If it then rises above the other mountain, the vertical there grows with it, as decision 2 implies.

**4. "Resort" means its group, as in the model.** A group is a resort with its neighbours. Every resort on the page belongs to exactly one group. For two resorts of one group nothing changes, and the page says so. 11 of the 969 resorts lie in groups whose runs were all left out of the modeling; they can't be chosen.

**5. The rating "here" and the rating "there" are made by the same model.** Choosing another resort compares two ratings of a run: at its own resort ("here") and as if at the chosen one ("there"). They must differ only because of the resort, so both are worked out with the finished model, the one trained on all development runs.

- For test, unrated and freeride runs, "here" is the prediction the page shows today, because that already comes from the finished model.
- For development (training) runs it can differ from it. The page shows them a prediction by a copy of the model that was trained without their resort, so that it is a fair check of accuracy. Those copies were not kept, so they can't rate the run at another resort. The finished candidate 3 gives 12% of these runs another class than its copy did. Comparing "there" with the copy's prediction would show those 12% as an effect of the resort, which they are not.
- While no other resort is chosen, development runs keep the prediction they show today.

**Every run is shown, whatever it was used for.** Training, test, unrated and freeride runs all have a prediction on the page today, and all of them are rated "there" as well. The runs left out of the modeling (abandoned, no usable heights, mapped twice and so on) have no prediction from any model. They stay on the map, with their official rating if they have one, and the field does not change them.

**6. With another resort chosen, "differently" means differently from here.** Colours, counts, list, `n`/`p` and the filter compare the rating there with the rating here. The official rating stays visible. No accuracy is shown, because nobody rated these runs there.

**What this can't show:** the models know terrain, not how strict a resort is with its ratings. The page says that the field changes what a run is compared with, not the other resort's habits.

**Measured on the frozen models (candidate 3, clipped version of decision 3):** Jackson Hole's runs as if at Killington: 38% change class, on average 0.31 classes harder. Killington's at Jackson Hole: 31%, 0.26 easier. Vail's at Stowe: 4%. These are a rough check for Task 5, not exact targets.

## Global Constraints

- Nothing is trained, scored or tested again. Do not edit `model_config.py`, `build_dataset.py`, `clean_dataset.py`, `train_models.py`, `evaluate_models.py`, `model_metrics.py`, `ordinal_models.py`, `variable_analysis.py`, `sample_features.py`, `run_groups.py` or `elevation.py`: their md5 is part of the records of the dataset and of the training. New settings go to the top of `what_if.py`.
- The test lock holds: until the final test is finished, no file holds a prediction for a held-back run or what is needed to work one out.
- Without another resort chosen, the page shows exactly what it shows today.
- Run lines and run areas are counted apart, also here.
- Page and Python agree within 1e-6 on every probability.
- LOGIC_JS never touches the page. No line of the scripts has more than 130 characters (an existing test).
- Google-style docstrings. No new dependency.
- `CLAUDE.md`, `difficulty_model/README.md`, `process_text.py` and `CHECKED` change in the same pull request.

## Review Focus

1. A group of fewer than 7 runs is chosen, so under 8 with this one (249 of the 926 groups): the ratings use `ctx_missing = 1`, and the page says that there are too few runs there to compare with.
2. A run steeper, longer or higher than everything there: rank 1, `ele_top_rel` 1, never above.
3. A run area without `steepest_100m_deg`: that one rank is missing and the others are not; no "NaN" on the page.
4. An address that names a resort that does not exist, that can't be chosen, or the shown resort itself: the page opens as if none were chosen, with a note.
5. Only "Rate as if at" changes, from one resort to another: colours, tiles, list, `n`/`p` and panel all follow, and the camera stays. Quick changes while files load: the last choice wins.

## Files

| File | Change |
|---|---|
| `difficulty_model/what_if.py` | New: exports models, groups and the figures of each run |
| `difficulty_model/resort_viewer.py` | Writes `as_if.js` and a field per run; checks |
| `difficulty_model/resort_page.py` | LOGIC_JS: the arithmetic. PAGE_JS and PAGE: the field and what it changes |
| `difficulty_model/resort_shapes.py` | `GROUP_FIGURES`: label, unit and decimals of the eleven predictors |
| `difficulty_model/tests/test_what_if.py` | New: the export, and page against Python |
| `tests/test_resort_viewer.py`, `tests/test_resort_page.py` | More tests |

The name `as_if.js` matters: the viewer tests find resort files with `w*.js`, so no other file may start with `w` or `r`.

Size: about 25 MB more in `resorts/` (now 93 MB), if `x` is written as the shortest float32 text and `fixed` with 9 digits, and about 1.5 MB in `as_if.js`, which is loaded only when the field is first used.

---

### Task 1: Export what the page needs (`what_if.py`)

**Files:** Create `difficulty_model/what_if.py`, `difficulty_model/tests/test_what_if.py`.

**Interfaces, produced:**
- `GROUP_COLUMNS = tuple(mc.BLOCKS["G"])`, `SUPPORTED = ("F1", "F5", "F6")`.
- `export_model(saved: dict) -> dict | None`, where `saved` is what `candidate_N.joblib` holds (`model`, `temperature`, `family`). None for a family that is not in SUPPORTED. Otherwise one of:
  - F5: `{"kind": "trees", "floor", "temperature", "columns": [...], "thresholds": [{"base": <logit>, "trees": [{"f", "t", "d", "l", "r"}]}]}`. Per node: position in `columns` (-1 for a leaf), split or leaf value, 1 if a missing value goes left, left and right child. `columns` has the order of `model[0].get_feature_names_out()`.
  - F1 and F6: `{"kind": "logit" | "net", "temperature", "inputs": {<group column>: {"clip": [low, high] | None, "fill": number | None, "log": bool, "share": bool, "indicator": bool, "mean", "scale", "weights": [...]}}}`. F1 adds `cuts` and `floor`; F6 adds `out_weights` and `out_bias`.
- `tree_columns(saved_models) -> list[str]`: the columns of the F5 models outside block G, each once.
- `run_inputs(df, saved_models, wanted) -> list[dict | None]`, None for a run that is not in `wanted` (a boolean mask: the runs with a stored prediction). Nothing is predicted for the others; they only count for the lowest point of their group. Per run `{"x": [...], "fixed": [...], "own": [slope_p90_deg, steepest_100m_deg, length_m, vertical_m, top], "here": {"c": [...], "p": [[...]], "g": [...]}}`:
  - `x`: the tree columns outside block G, as float32, in the order of `tree_columns(saved_models)`.
  - `fixed`: per model the weighted sum of all prepared columns outside block G plus the intercept (1 number for F1, 32 for F6, null for F5).
  - `top`: `ele_max` less the lowest `ele_min` of the runs of its group that were not dropped (in 5 groups a dropped run lies lower). `own` keeps full precision.
  - `here`: classes and thousandths by the finished models at the run's own resort, rounded like `c` and `p` in `resort_viewer.run_facts`. `g`: the eleven values of the dataset, null where missing.
- `group_terrain(df) -> dict[str, dict]`: per `group_id` `{"s", "t", "l", "v"}` (sorted, without missing values), `"n"`, `"high"` (highest `ele_max` less lowest `ele_min`). Dropped runs do not count, as in `clean_dataset.py`.
- `shared(saved_models, df) -> dict`: `{"models", "columns", "groups", "min_runs": mc.MIN_GROUP_RUNS, "iqr_per_sd": mc.IQR_PER_SD, "z_limit": mc.GROUP_Z_LIMIT, "logit_clip": mc.LOGIT_CLIP}`.

- [ ] **Step 1: Write the failing tests** in `test_what_if.py`, on candidates F1, F5 and F6 fitted on the made-up dataset of `conftest.py` (module fixture, small settings from `mc.QUICK_PARAMS`):

```python
def test_the_fixed_part_and_the_group_part_give_the_model_back(models, runs):   # F1 and F6
    for saved in linear(models):
        z = saved["model"][0].transform(runs)
        assert fixed_part(saved, runs) + group_part(wi.export_model(saved), runs) == pytest.approx(first_sums(saved, z), abs=1e-6)

def test_here_is_the_finished_model_at_the_own_resort(models, runs):
    for m, saved in enumerate(models):
        assert [own["here"]["c"][m] for own in wi.run_inputs(runs, models, np.ones(len(runs), bool))] == list(saved["model"].predict_proba(runs).argmax(1))

def test_a_family_without_an_export_gives_none():
    assert wi.export_model({"family": "F4", "model": None, "temperature": None}) is None

def test_only_the_trees_the_model_uses_are_exported(early_stopped): ... # best_iteration + 1 per threshold
def test_dropped_runs_are_not_in_the_terrain_of_a_group(runs): ...    # one dropped run: n is one less than the rows
def test_missing_values_are_left_out_of_the_sorted_lists(runs): ...   # len(t) < n, no NaN
```

- [ ] **Step 2: Run them; they fail** with `No module named 'what_if'`.
- [ ] **Step 3: Implement.** Read the trees from `booster.save_raw("json")` (`left_children`, `right_children`, `split_indices`, `split_conditions`, `default_left`, `base_score`), not from a text dump, which rounds. `base` is the logit of `base_score`, which is a text with a list (`"[7.6681525E-1]"`). Write every split, leaf value and `base_score` as `float(np.float32(v))`: the JSON holds short decimals, and values often equal a split exactly. After early stopping export only the trees up to `best_iteration` (the frozen candidate has fixed counts). Read clip, fill, mean and scale from the fitted steps of the `ColumnTransformer`. Stop with a message if a tree has a categorical split.
- [ ] **Step 4: Run them; they pass.**
- [ ] **Step 5: Commit** "Export the frozen models for the 3D page".

### Task 2: The arithmetic on the page (LOGIC_JS)

**Files:** Modify `difficulty_model/resort_page.py` (LOGIC_JS). Test `tests/test_what_if.py`, `tests/test_resort_page.py`.

**Interfaces, produced:**
- `groupFigures(own, group, rules)` -> `{<column>: number | null}` for the eleven columns. `rules` is the object of `as_if.js`.
- `ratedAs(run, group, rules)` -> `{c, p, figures}`, `c[m]` null for a model without an export.
- `movedWay(run, group, rules)`, with `group` null for the run's own group (never `groupFigures` with the own group: that counts the run twice) -> a copy of the run with `c` and `p` there, `here: {c, p}`, `figures`, and `evidence` `"moved"` or `"moved_area"` (`""` without a prediction). With `group` null all three are those of `here`.
- `reference(run, m)`: `run.here ? run.here.c[m] : run.y`. `difference`, `crossTable`, `listRows` and `disagreements` use it instead of `run.y`.
- Texts for moved runs; `there` is the label of the chosen resort, null without one:
  - `verdict`: "Official: Easy. Candidate 3 at Killington: Advanced, one class harder than here (Intermediate)." Also for unrated and freeride runs, where `classes[run.y]` would crash today's code.
  - `kindText`: "Rated by the finished model, here and there, so that the two can be compared." instead of the text about the copy that never saw the resort.
  - `aboutRun` (tooltip and message): "Candidate 3 at Killington: Advanced", "Here: Intermediate".
  - `trustText`: "Nobody rated this run at Killington, so this cannot be checked."
  - `betweenModels` counts only models with a rating, and says nothing when there is one.
  - `notesOf` names the resorts of the other group as those the run is compared with. The warning `tiny_group` goes by the group there.
- `EVIDENCE` gets `moved: "rated there"` and `moved_area: "rated there (areas)"`.
- `AT_FIRST.as = null`; `readHash` reads it like `resort`.

- [ ] **Step 1: Write the oracle and the failing tests.** The oracle is the definition of decision 2, so it uses the training code:

```python
def as_if_at(live, key, group):
    """The run `key` with block G worked out as if it lay in `group`: added to it, with its base on the base there."""
    host, run = live[live["group_id"] == group], live[live["osm_key"] == key]
    lowest = live.loc[live["group_id"] == run["group_id"].iloc[0], "ele_min"].min()
    lift = host["ele_min"].min() - lowest
    run = run.assign(group_id=group, ele_min=run["ele_min"] + lift, ele_max=run["ele_max"] + lift)
    return run.assign(**rg.context_features(pd.concat([host, run])).iloc[[-1]])

@needs_jsc
def test_page_and_python_give_the_same_figures_and_probabilities(...):    # every run at 3 groups, all three models
    assert figures == pytest.approx(expected_figures, abs=1e-9, nan_ok=True)
    assert probabilities == pytest.approx(expected, abs=1e-6)
```

  For that test let the script print probabilities before rounding (`probabilitiesAs`, which `ratedAs` calls). Further tests, each against the same oracle: a group of 6 runs (7 with this one: `ctx_missing` 1, ten nulls), a group of 7 (8 with this one: compared), a run beyond everything there (ranks 1, `ele_top_rel` 1), a missing `steepest_100m_deg` (one null), equal values (average rank), a group whose quartiles are equal (z is 0 at the median, else ±4), a value equal to a split, a temperature of 1.3. In `test_resort_page.py`: `difference`, `counts`, `legendCounts` and `listRows` on moved ways compare with `here`; each text above, also for an unrated run and with a model without an export. Three existing tests compare whole dicts and get the new keys: `test_the_legend_counts_development_and_test_runs_apart`, `test_address`, `test_the_address_leaves_out_what_is_not_set`. All others pass unchanged.
- [ ] **Step 2: Run them; they fail** (`groupFigures` is not defined).
- [ ] **Step 3: Implement.** Quantiles interpolate linearly, as in pandas. A split goes left when `Math.fround(x) < t`, and `t` is a float32 already. With only one of the two rounded, a quarter of the runs were off, by up to 0.18; with both, by under 4e-7. F5: sigmoid per threshold, running minimum, differences, then floor. F6: ReLU, then softmax. Apply the temperature last, as `ordinal_models.apply_temperature` does. A class is the first highest probability.
- [ ] **Step 4: Run them; they pass.**
- [ ] **Step 5: Commit** "Rate a run as if at another resort, in the page's script".

### Task 3: The data files (`resort_viewer.py`)

**Files:** Modify `difficulty_model/resort_viewer.py`, `difficulty_model/resort_shapes.py`. Test `tests/test_resort_viewer.py`.

**Interfaces, produced:**
- `resorts/as_if.js` (`AS_IF_NAME`): `window.AS_IF=` and `what_if.shared(...)`.
- Per run in `<key>.js`: `wi`, the dict of `run_inputs`, or null where `c` is null. `index.js`: `group` per resort, `group_figures` (from `GROUP_FIGURES`), and per model `movable` (whether it has an export), and per resort `comparable` (whether its group has runs in `as_if.js`).

- [ ] **Step 1: Give the viewer tests real models.** `write_training` writes a few bytes of text as each model, and `write_results` stores random probabilities, so loading and the check of `here` would fail. Fit small F1, F5 and F6 models once per session, write them with joblib, and take the stored predictions of the test and score-only runs from them. The existing tests must pass before anything else changes.
- [ ] **Step 2: Write the failing tests:**
  - `closed`, `crashed` and `refrozen`: every held-back run has `wi` null; `SECRET_FIELDS` and the tests' own `SECRET` hold `wi`, and the test that puts a secret into a file gets a case with only `wi`.
  - `resort_files` leaves `as_if.js` out: a second build does nothing, and a missing `as_if.js` builds again.
  - `here` equals `c` and `p` for every run of `FINAL_KINDS`. A build whose model file gives other predictions than the stored ones stops with "the finished model gives another prediction than predictions_all_runs.csv".
  - A part build (`--resorts`) holds all groups, but only its own resorts can be chosen.
- [ ] **Step 3: Run them; they fail.**
- [ ] **Step 4: Implement.** Load the models after `ev.training_problem` has compared their md5. Add `what_if.py`, `ordinal_models.py` and `run_groups.py` to `rules()`. Compare `here` with the stored prediction within `SAME_PROBA` before anything is written. Correct the module docstring, which says that the script never predicts.
- [ ] **Step 5: Run them; they pass.**
- [ ] **Step 6: Commit** "Write the data for ratings as if at another resort".

### Task 4: The field and what it changes (PAGE_JS and PAGE)

**Files:** Modify `difficulty_model/resort_page.py`. Test `tests/test_resort_page.py` (with its stand-in for a browser).

The field stands after "Resort":

```
Resort            Rate as if at                 Run            Colour by                          Model
[Jackson Hole ]   [Killington, VT           ]   [all runs ]    [rating there beside rating here]  [Candidate 3]

! Every run here is rated as if it lay at Killington, VT (with its neighbours: 256 runs). Only what it is compared
  with changes, not the run and not how strict that resort is. Clear the field to go back.
```

- [ ] **Step 1: Write the failing tests:**
  - Choosing a resort loads `as_if.js` once, sets `&as=<key>`, and colours by `movedWay`. Emptying the field gives the same traces and texts as before.
  - The other resort stays chosen when a third one is opened. Opening the chosen one itself clears it, with the note "This is the resort itself, so nothing is compared." A change of the field is a step for Back (`another` in `show()`).
  - From Killington to Stowe without any other change: new rows in the list (`state.as` goes into the key of `fillList`), `n`/`p` follow them, and the camera stays.
  - `evidence` is chosen again whenever the field changes, in both directions; the list "Counted here" has names for `moved` and `moved_area`.
  - `as` unknown: note `There is no resort x.`; a resort that is not `comparable`: not in the list, and as an address "No run there can be compared with."; same group: note "Both are compared with the same runs, so nothing changes."
  - A group under 7 runs (`n + 1 < min_runs`): "There are too few runs there to compare with; the model then rates without a comparison."
  - `as_if.js` missing: a message, and the page stays as it was; when the page opens with such an address, it shows the resort without the other one. A second choice while the first loads: the last one wins (`ticket`).
  - The panel shows, per model, the rating there with its probabilities and "Here: <class>", the official rating as before, and a table "What changes" with the eleven predictors here and there. The rows of `RANKS` are left out of the table above it, because they are about here.
  - The headings of tiles, table, list (`COLUMNS`) and legend, the option "model beside official rating", the two box titles and the three small texts under the tiles say "there" and "here". Those that are fixed HTML today get ids. No text says "official" where the reference is `here`. `judgement` is empty.
  - A model that is not `movable` is disabled while a resort is chosen and left out of the panel. If it was the one shown, the first movable one takes its place, with a note. Without any movable model the field is disabled (so in today's quick results only F5 can be chosen).
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement.** Use the existing `combobox`. `show()` awaits `as_if.js` beside the resort file under the same `ticket`. Change the ways inside the same view object (`view.base` keeps them as loaded; `view.runs`, `view.areas`, `view.all`, `view.ways` hold the moved ones), because a new object sends the camera home. Do it only after the last `await` and the check of `ticket`. `show()` passes null as the group when `entry.group` is the same for both resorts. Escape nothing by hand: `make()` sets text.
- [ ] **Step 4: Run them; they pass.**
- [ ] **Step 5: Commit** "Add the field Rate as if at to the 3D page".

### Task 5: Texts, real data and a look at the page

**Files:** Modify `CLAUDE.md`, `difficulty_model/README.md`, `difficulty_model/process_text.py` (the `viewer` page and `CHECKED`).

- [ ] **Step 1: Texts.** README: the field in the table of step 5, decisions 1 to 6 in short, `as_if.js`. `CLAUDE.md`: layout, data flow, `resort_viewer.py` ("never fits; predicts only for this field"), tests. `process_text.py`: read the `viewer` page against the code, then copy the lines of `process_pages.py --report` into `CHECKED`.
- [ ] **Step 2: All tests and lint.** The test files do not depend on each other, so run them in four groups at the same time (each with its own `--basetemp`), and `ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/` beside them. Expected: everything passes, nothing is skipped for want of `jsc`.
- [ ] **Step 3: Page against Python on the real models.** Compare `probabilitiesAs` with `as_if_at` for 12 pairs of resorts, 50 random runs each, all three models. Include one group under 7 runs and the largest group. Split the pairs over four `jsc` processes; it should take under a minute. Expected: largest difference under 1e-6 and no other class.
- [ ] **Step 4: Build.** First two resorts (`--resorts "Jackson Hole" Killington`), then all, then steps 6 and 8. A real build needs `PROJ_NETWORK=ON` and `cdn.proj.org`, which Claude's sandbox blocks, so it needs the user's approval to run outside it. The full build takes about 3 min 15 s and replaces the page in the main checkout's data folder. Expected: self-checks pass, and `match` and `match_areas` in the manifest are the same as before.
- [ ] **Step 5: Look at it** in the browser: Jackson Hole as if at Killington (mostly harder, near 38%), the reverse (mostly easier), Vail as if at Stowe (few changes), a tiny resort, a run area, both themes, a narrow window, and the field cleared again.
- [ ] **Step 6: Commit** "Document the field Rate as if at".
