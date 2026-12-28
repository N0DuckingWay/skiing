# "Resort groups" tab: do runs in multi-resort groups differ from runs in single-resort groups?

**Run this plan with Opus at x-high effort. Review it with the same.** (This version includes the findings of one such review.)

## Context

The model ranks each run within its *group* (`group_id`): a resort plus its neighbours. Some groups join several resorts; the largest runs from Park City to Snowbird (1,257 runs) and hangs on one 1,962 m link. If runs in such groups differ from the rest, at the same official rating, ranking within the group may distort the predictors.

Outcome: a fourth tab in the dashboard's top bar with
- at the top, a table of similarity measures for the most important variables, across all difficulties;
- a variable dropdown and a difficulty dropdown;
- a combined histogram and a Q-Q plot (numerical), or side-by-side pies in the same colours (categorical);
- below them, the similarity measures for exactly that selection.

## Decisions

| Topic | Decision |
|---|---|
| Three sets | **Single**: 1 resort in the group. **Multi**: 2 or more. **No named resort**: 0, drawn as a third set but never tested *(your choice)* |
| Same resort, several names | Nine groups count as one resort *(your choice)*: Palisades Tahoe, Sun Valley, Loveland, Alpental/Summit West, Mount Bohemia, Sugarloaf, Pine Mountain, Val Saint-Côme, Ski Eldorado. A commented list `SAME_RESORT` in `group_stats.py`; it affects this page only, never `group_id` |
| Runs | All rated runs (`status == "model"`), test runs included *(your choice)*: multi 3,755 runs / 17 groups; single 22,118 / 486; no name 3,599 / 288 |
| Difficulty | All, Easy, Intermediate, Advanced, Expert: the official OSM rating in the project's four classes (`y`) |
| Variables | All columns of `model_config.BLOCKS` (88 numerical, 14 categorical) plus the official rating itself. `cliff_inside_pct` and `water_inside_pct` are 0 for every run: named in a note, left out |
| Most important | Official rating first, then the 10 most important predictors of each candidate (`metrics.json`, `interpretation.importance`), joined, best rank first: about 20 rows. Without usable results: top 15 by `iv_mean` in `variable_analysis.csv` |
| Where | Its own page. Results is at 9.4 of 12 MB, and its `choice` control handles one dropdown, not two |

**Because test runs are included:**
- The page obeys the test lock (`clean_dataset.final_test_done`). While the current candidates are untested, and in `--quick`, it uses development runs only and a banner says so.
- A fixed line says that a ranking change prompted by this page can't be confirmed on these test sets. The same goes into CLAUDE.md.

## The statistics

Usual p values mislead here: they treat runs as independent, but runs of one resort are alike, and there are only 17 multi-resort groups. Multi-resort groups are also larger, and larger resorts are steeper whatever their group. So the page shows two p values, and **the verdict uses the second**:

| `slope_p90_deg` | KS distance D | Could be chance alone, up to | p, runs independent | p, groups relabelled |
|---|---|---|---|---|
| All | 0.10 | 0.21 | practically 0 | 0.86 |
| Easy | 0.13 | 0.14 | practically 0 | 0.10 |
| Advanced | 0.14 | 0.29 | practically 0 | 0.78 |
| Expert | 0.15 | 0.32 | (small) | 0.89 |

(Prototype figures. They suggest that group size explains most of the gap, but the page decides, not this plan.)

| Measure | Numerical | Categorical | How |
|---|---|---|---|
| Kolmogorov-Smirnov D, p | yes | – | `scipy.stats.ks_2samp` |
| Pearson's chi-squared, df, p | 10 bins with equal shares (`mm.bin_edges`) | categories | `scipy.stats.chi2_contingency` |
| Cramér's V | yes | yes | `scipy.stats.contingency.association` |
| PSI | yes | yes | `mm.psi` / `mm.psi_of_shares`, single as reference |
| Medians, difference | yes | – | pandas |
| Group p and chance level | for D and V | for V | relabelling, below |

- **Relabelling:** 1,999 draws, fixed seed. Which groups are "multi" is shuffled only among groups of similar size (limits 30, 75, 150, 250 rated runs). `scipy.stats.permutation_test` can't shuffle within classes, so this is a short vectorised numpy function on a groups × bins count matrix; everything else stays with scipy. Without size classes chi-squared gave 15–27% false alarms at the 5% level; with them, both measures gave 3–6%.
- **Chance level:** the 95th percentile of the draws. V is relabelled, not raw chi-squared, which grows with the balance of the two sets.
- **Verdict:** from D for numerical and from V for categorical variables. "Different" when the group p is under 0.05, else "No clear difference". Never "the same": 17 groups can't show that. The largest size class has 4 groups on each side, and the page says so.
- **By construction:** block G describes the group itself. `GROUP_CONSTANTS` and `ctx_missing` get no verdict at all. The ranks, `slope_p90_grp_z` and `ele_top_rel` get one per difficulty but none for "All". These rows are marked.
- **"All" mixes in the ratings:** multi-resort groups have more expert runs. So the official rating is the first row, and the verdict column of the top table says at which of the four difficulties a variable differs.
- **Too little data:** under 30 runs or 5 groups on a side, or one single value: the reason instead of measures. Missing values are left out of numerical measures, with their share shown; in a categorical variable "missing" is a category.
- **Many tests:** a note says how many p values in the table would be under 0.05 by chance alone.

## Page layout

```
Results | 3D resorts | How it was made | Resort groups                 [Light or dark]
What the three sets are, with runs and groups      [notices: test runs; Park City-Snowbird is 30% of multi]

Most important variables, across all difficulties        (sortable; the variable's name shows it below)
Variable | D or V | Chance | p groups | p runs | Chi² | PSI |  Easy | Interm. | Adv. | Expert | Differs at
         └────────────── all difficulties ──────────────┘    └── D or V, group p below ──┘

Variable [p90_grade_pct v]  Difficulty [All v]      its definition
numerical:   [ histogram, 3 sets in one plot ]  [ Q-Q plot ]
categorical: [ pie: single ] [ pie: multi ] [ pie: no named resort ]

How alike are they?   verdict sentence
Measure | Value | Chance level | p groups | p runs | What it says

> The multi-resort groups: every group with its resorts and runs (folded)
```

- **Histogram:** shared bins; height = share of the set's own runs, because the sets differ in size. Single and multi are translucent bars, no named resort a grey outline. 10–40 bins between the 0.5th and 99.5th percentile; the end bins take the rest.
- **Q-Q plot:** percentiles 1–99 of single on x, of multi (filled) and no named resort (open) on y, with the line on which they would be alike.
- **Mostly zero:** 30 selections (such as `slope_50_90_pct` at Easy) have no width at all. When over half the runs are 0, both charts show the runs above 0 and a line gives each set's share of zeros. Tests always use all runs.
- **Pies:** fixed slice order and one colour per category; the shares also stand in a small table.
- **Dropdowns:** native `<select>`, variables grouped by block, important ones first. The choice is kept in the address (`#v=slope_p90_deg&d=2`).
- **Colours:** only six-digit keys of `DARK_COLORS` (the theme swap knows no others), translucency through `opacity`. Single `#257de0`, multi `ACCENT`, no name `COUNT`. Load the `dataviz` skill and run its validator on these and the pie colours, in both themes.

## Files

New in `difficulty_model/`:
- `group_stats.py`: sets, histograms, quantiles, counts, measures, relabelling, important variables. No file access.
- `group_page.py`: reads the files, holds HTML and JS, writes `difficulty_model_groups.html`. Same shape as the other page scripts: rules hash in a `<meta>`, self-checks before writing, `tmp_path` / `finish`, `--data-dir --force --report --quick`. `--report` prints the top table.
- `tests/test_group_stats.py`, `tests/test_group_page.py`.

Changed:
- `model_dashboard.py`: fourth entry in `PAGES`. The table styles, table macro and sorting script move out of `PAGE` into shared constants beside `PAGE_CSS`; the Results page must look the same as before.
- `process_text.py`: a new `Step` for the two scripts after "Agreement with the official rating", which also puts the command between `model_dashboard.py` and `process_pages.py`. `CHECKED` holds the md5 of every script: after the last code change, read the affected texts again and enter the new sums (`process_pages.py --report`).
- Tests that count three pages or list the scripts. `CLAUDE.md` and `difficulty_model/README.md`: script, output, build order, test-run caveat.

Reuse: `md.THEME_JS`, `top_bar`, `freeze_line`, `results_problem`, `TEMPLATE`, `BLOCK_NAMES`, `make_table`, `cell`; `process_text.PREDICTORS` for the definitions. When `md.results_problem` finds a problem, `metrics.json` counts as missing and the page shows that banner (rule "Results of other candidates are no results").

Python works everything out and JavaScript only picks and draws, from one JSON object of about 1.5 MB beside 5 MB of plotly. Settings stay in these two files: in `model_config.py` they would change `config_hash()` and force a new training.

## Steps

1. `git merge --ff-only origin/main` (this worktree is behind and has no `difficulty_model/`). Save this plan in `docs/superpowers/plans/`.
2. `group_stats.py`, tests first. Google-style docstrings that explain every argument and return value.
3. Shared table code out of `PAGE`; dashboard tests still pass.
4. `group_page.py`: data and self-checks, then HTML and JS. Logic that needs no page goes in a block of its own, tested with JSC like `resort_page.LOGIC_JS`.
5. Fourth tab, process step, docs, tests of the other pages.
6. Checks below, on a copy of the files. Commit only when asked.
7. Real build, **after** the 3D-page branch is merged (next section).

**Other session:** `claude/resort-rating-selector-3d-cdb8fa` built the 3D files now in `data/model/resorts/` and also edits `process_text.py`, `CLAUDE.md` and the README. Running `resort_viewer.py` from this branch would delete its files (`as_if.js` among them). So never run it from here, and build into a copy of `data/model/` until that branch is merged and merged into this one. Then run `resort_viewer.py`, `model_dashboard.py`, `group_page.py`, `process_pages.py`; before that the 3D page lacks the new tab.

## Verification

- **Tests:** `python -m pytest difficulty_model/tests`, files split over parallel runs; `ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/`. New tests:
  - 0, 1, 2 names; the same name twice; names in `SAME_RESORT`; each of them exists in the data;
  - D, chi-squared, V, PSI against direct library calls;
  - relabelling: no difference between made-up groups gives about 5% false alarms, also with unequal sizes; a real shift is found; labels never leave their size class; same seed, same result;
  - missing, constant, mostly-zero and too-small selections; histogram shares add up to 1;
  - test runs left out while the final test isn't done and in `--quick`; results of other candidates not used;
  - every variable has a definition and a block; every colour is in `DARK_COLORS`; the JS parses.
- **Real data:** the set sizes above, and for `slope_p90_deg` D 0.101 (All), 0.141 (Advanced), 0.150 (Expert). Aim for about a minute; above two, spread it with `joblib`, which training already uses.
- **By eye in the browser pane:** light and dark; a numerical, a mostly-zero, a categorical and a block G variable; every difficulty; a click in the table; reload with an address; a narrow window; no console errors; all four tabs.
