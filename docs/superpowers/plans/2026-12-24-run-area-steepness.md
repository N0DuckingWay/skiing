# Run Area Steepness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution model:** execute this plan with implementers and reviewers on Opus at xhigh effort, as the earlier plan was. Do not start Task 1 before the start condition under "Order and cost" is met.

**Goal:** Give the 2,133 downhill run areas the same steepness figures that run lines have, and give every run one column that says whether it is mapped as a line or as an area.

**Architecture:** `osm_data/elevation.py` lays a square grid over each run area, takes slope and aspect at each cell with the `Dem.sample` gradient that lines use, and weights each cell by how much of it lies inside the polygon. The "along" figures come from one path per area: the most downhill way from its highest tenth to its lowest tenth, traced on the same grid and measured by the function that measures run lines. Where that path gets stuck, the whole area is measured in the straight direction from its top to its bottom. The results fill the existing columns of `way_elevation` for the `run_area` rows, one new column holds the length of the path, and `run_features.py` and `load_database.py` pass them on. No model file changes.

**Tech Stack:** Python 3.11 (conda env `coding-projects`), numpy 2.4, scipy, exactextract 0.3, shapely, geopandas, pyogrio, rasterio, pytest, PostGIS. No new packages.

**Spec:** the owner's request, below. There is no separate design document; "The method for areas" is the design.

## The request

> create a plan to create the same steepness data for areas. in the plan, show me how each steepness data point is created for ways, and propose how we would calculate it for areas. put this information in a table in the plan. Part of the plan should be ensuring that there is also a data point for whether a run is an area or a line.

## Decisions of the owner

All six are decided, and the tasks below follow them.

1. **What "along the run" means for an area.** Decided by the owner on 2026-12-25: the most downhill path from the top 10% of the area to its bottom 10%, everywhere. It starts at the middle of the top tenth, follows the slope downhill, runs down along the outline where it would leave the area, and ends where it reaches the bottom tenth.
   - *Cost:* where run lines allow a check, the share over 20° is off by about 4 points on average on narrow areas (542 of the 1,665 narrow ones checked) and by about 15 on areas 100 m wide or more (60 of 468 checked). The straight direction everywhere gives 4 and 12. On strongly bent areas the path is better: 3.1 points against 4.3; on the other narrow ones worse: 4.3 against 3.6. For the areas that could not be checked the error is not known.
   - The wide areas hold 79% of the ground. There the path is one way down of many; use `slope_*` for the whole face. The figure also depends on the start: from up to 12 starts in the top tenth it spans 24 points on average (measured with paths that could climb out).
   - The path covers about three quarters of the area's height range, and `along_*` can be larger than `slope_*`. Both are explained in the method, point 3.
2. **When the path gets stuck.** Decided by the owner on 2026-12-25, in two steps: the path never climbs out of a hollow, and rises under 1 m along the outline do not count as climbing, so the path goes on past them. Where it still gets stuck, the area is measured in the straight direction from the middle of its top tenth to the middle of its bottom tenth, and gets the flag `path_straight`. Only the direction comes from that line. All the ground of the area is measured in it and weighted by area, as in the earlier version of this plan. The ground under the line alone would often lie outside a bent area (off by 8.2 points against 3.7 on narrow stuck areas).
   - This holds for 247 areas (12%, with 25% of the ground; 66 of them are wide). They have no `ele_start`, `ele_end`, `drop_m`, `ascent_m` and `descent_m`, because a direction is no path.
   - *What the rule does along the outline:* in a dip the path takes the lower way out, in either direction, and goes on if that climbs less than 1 m from the bottom of the dip. The ascent figures ignore height changes under 1 m too (`HYSTERESIS_M`). Every rise is judged on its own. For a handful of areas the rise is so close to 1 m that details of the measuring decide (reading the outline every 0.25 m instead of every metre gives 249 stuck areas instead of 247). Inside the area no rise is passed on purpose; ditches narrower than the 10 m gradient window are crossed.
   - *What it brings:* 221 areas get a path that would not have one if every rise stopped it; then 468 areas (22%) would get stuck. Of the 240 strongly bent areas, where the path helps most, 61 get stuck instead of 127, and their error falls from 3.5 to 3.1 points. Over all narrow areas (3.9) and on the wide ones (14.7 instead of 14.9) hardly anything changes.
   - *Cost:* these paths climb a little on their way. In all, 10 areas have over 1 m of ascent instead of 3; the most is 4.0 m, with or without the rule.
   - *Cost of the straight direction:* on narrow stuck areas the share over 20° is off by 3.7 points (86 checked, comparison with all lines, method point 3). Of the 66 wide ones only 7 could be checked: off by 17.2 points, and 9.1 too gentle on average. On a wide face the straight direction can run across the slope. `along_*` then reads far too gentle, near 0 if it runs straight across; use `slope_*` there. On 13 of the 66 it lies more than 40° from the main aspect: on average 33% over 20° along it, against 76% of the ground. The lowest today, among those with over 50% of the ground steeper than 20°, is 15% against 73%.
3. **The figures of wide areas.** Decided by the owner on 2026-12-25: they are kept, with the flag `path_wide` (100 m or more: 468 areas, 79% of the ground).
   - *Cost:* off by about 15 points where it could be checked. The alternative, leaving `along_*` and the other path figures of these areas empty, leaves 79% of the ground without them.
4. **When to do it.** Changed by the owner on 2026-12-25: now, before the final test of the difficulty model, because the areas are to become training data (all 1,924 rated ones). The models are trained again with them, and only then are the held-back runs looked at, once.
   - *Cost:* about 50 minutes of computing for this plan: a check run of `elevation.py` (about 10, an estimate) and about 40 of rebuilding. A new training (about 25 minutes) follows with the plan for the dataset. See "Order and cost".
5. **Storing the measured points of areas.** Decided by the owner on 2026-12-25: yes, as the new layers `area_samples` (cells of the ground), `area_path_samples` (points of the paths) and `area_paths` (the paths and straight lines).
   - *Cost:* 5.2 and 0.55 million points, about 1.1 GB in the file and 2 GB in the database (estimates). Without it, every later figure for areas needs a new run of `elevation.py` (about 20 minutes) and of all that follows.
6. **The name of the line-or-area column.** Decided by the owner on 2026-12-25: `mapped_as`, with the values `line` and `area`. Free now; a later change means another rebuild.

**Settled by the plan; say so if you want it otherwise:**

- The start is the ground of the top tenth nearest to its middle, because the middle itself can lie outside the area.
- The path takes steps of 2-5 m.
- "Stuck for multiple points in a row" means 50 m without getting 5 cm lower.
- The 1 m of a rise is measured from the lowest point of the dip to the highest point on the way out along the outline. The lower way out counts, also when it leads back past the place where the path came to the outline (9 areas).
- The edge of a hole counts as outline.
- Areas in separate pieces (11) and gaps in the heights also lead to the straight direction, if no path gets down.
- Level ground gets no path figures.

---

## The table: every steepness data point, for ways today and for areas

**How ways get their points ("line recipe").** `elevation.py:measure_lines` puts points along each part of the way in its UTM zone, as close together as the pixels of the finest DEM it crosses, within 1-30 m (`MIN_SPACING_M`, `MAX_SPACING_M`), and keeps every OSM vertex. Each point's height comes from the best source with data there, bilinear (`Dem.sample`). A point stands for half the step to each neighbour (`sample_weights`): its **length weight**. Only the kinds in `SAMPLE_KINDS` (run, run_route, lift) get slope figures.

**How areas would get theirs ("area recipe").** A square grid in the area's UTM zone, 5 m wide, or finer for areas under 25,000 m² so that they get about 1,000 cells (never under 1 m). Heights and gradient are taken at each cell's centre with the same functions. A cell stands for the square metres of it that lie inside the polygon (exactextract): its **area weight**. Holes and polygons of several parts need no special case.

**The path of an area.** For everything that needs a direction, one path is traced down the area (method, point 3) and measured with the line recipe. Where no path gets down (247 areas, flag `path_straight`), all cells of the area are measured in one straight direction instead, from its top to its bottom, weighted by area.

So an area has two kinds of figures. Those of the **ground** (`slope_*`, aspect) cover the whole area, weighted by square metres. Those of the **path** (`along_*`, `cross_p90_deg`, grades, ascent, descent) cover one way down it, weighted by metres. "Same" below means the same formula; the word before or after it says on what. **"Path" columns of a `path_straight` area** use the same formulas on its cells and the straight direction, unless the row says otherwise. An area that has heights but an empty `path_length_m` has no path figures at all. That means one of two things: the ground is level, or the path gets stuck and the middles of top and bottom are less than one cell apart (method, point 6). There is none today.

### Per point: layer `way_samples` for ways; new layers `area_samples` and `area_path_samples` for areas

| Data point | Ways today | Areas, proposed | Difference in meaning; open question |
|---|---|---|---|
| `z` (m) | `Dem.sample` at the point | Same: ground at the cell centre, path at its points | None. A centre at the rim can lie just outside the polygon |
| `slope_deg` (°) | `atan` of the ground gradient, from heights `SLOPE_HALF_M` = 5 m east, west, north and south, or one pixel away on coarser DEMs (`terrain_gradient`, `terrain_angles`) | Same functions, on ground and path | None |
| `aspect_deg` (° from true north) | Direction the ground faces, from the same gradient; empty under `FLAT_DEG` = 2° | Same, on ground and path | None |
| `heading_deg` (° from true north) | Direction of the line at the point, turned round for a part that ends higher than it starts (`grid_headings`, `measure_lines`) | Same, on the path only. `path_straight`: the one direction of the line in `area_paths` | The path's own direction; nobody has drawn it |
| `along_deg` (°, + = dropping) | Gradient projected on `heading_deg` (`terrain_angles`) | Same, on the path. `path_straight`: at the cells | Line: the way that was mapped. Area: the most downhill way. Decisions 1 and 2 |
| `cross_deg` (°, + = falls to the right) | Gradient across `heading_deg` | Same, on the path. `path_straight`: at the cells | Near 0 inside the area, because the path goes down the fall line; large where it follows the outline |
| `dist_m` (m) | Distance along the part | Same, on the path only | None |
| weight | Not stored; worked out from `dist_m` | Ground: `weight_m2`, stored. Path: as for ways | Ground: square metres instead of metres |

### Per way: `way_elevation`

Of the line figures made from slope samples, only the sixteen bands are weighted by length. `slope_mean_deg`, `slope_p90_deg`, `cross_p90_deg` and the aspect figures count every sample once, and `p90_grade_pct` counts every 20 m window once. For areas the figures of the ground are weighted by area; those of the path are made by the same code as a line's.

| Data point | Ways today | Areas, proposed | Difference in meaning; open question |
|---|---|---|---|
| `slope_mean_deg` (°) | Mean of `slope_deg`, every sample counted once (`terrain_summary`) | Ground: mean weighted by area | The line's mean is not weighted by length; with 1 m spacing that hardly matters |
| `slope_p90_deg` (°) | 90th percentile, every sample once | 90th percentile weighted by area | A tenth of the area is steeper, not a tenth of the samples |
| `slope_max_deg` (°) | Largest sample | Largest cell | Tends to read higher: an area has more points across its width, and cells at the rim take heights up to about 8 m outside it (on coarse data one pixel and up to about 3 m more), which adds 2.6° on average. The least comparable of the three |
| `cross_p90_deg` (°) | 90th percentile of \|`cross_deg`\|, every sample once | Path: same | Says how much the path follows the outline across the slope. `path_straight`: how far the ground falls sideways to the direction |
| `aspect_main_deg` (°), `aspect_main`, `aspect_spread` | Circular mean of `aspect_deg`, every sample once; its compass point; and 1 less the mean vector's length (0 = all one way, 1 = no main direction). Ground under 2° has no aspect and does not count | Same, weighted by area | Weighted by area, not per sample |
| `avg_grade_pct` (%) | \|start height - end height\| / length (`measure_line`). For a way of several parts (942 run lines, 35 of 47 run routes) the parts are stored in any order, so this means nothing there; the model uses another formula (next table) | Path: same. `path_straight`: 100 × mean of tan(`along_deg`), weighted by area, with its sign: negative if the direction led uphill (none today) | Reads 2.0 points higher than a line down the same area (536 areas compared, see the method) |
| `max_grade_pct` (%) | Largest grade, up or down, over a 20 m window that lies wholly inside one part (`window_grades`, `GRADE_WINDOW_M`); one end-to-end grade for a part under 20 m | Path: same. `path_straight`: over 20 m in the straight direction, centred on each cell, both ends inside the outline; where none fits, \|`avg_grade_pct`\| | Reads 2.6 points higher: 1.8 on areas with a path and 8.2 on `path_straight` areas, because there every line across the width is tried, not one |
| `p90_grade_pct` (%) | 90th percentile of those windows, one per sample, each counted once | Path: same. `path_straight`: the windows of the row above, weighted by area | Reads 1.2 points higher |
| `steep` flag | `max_grade_pct` over `STEEP_PCT` = 100%, never for lifts, whose profile is the ground under the cable (`line_flags`) | Same rule, on the path | 94 areas (4%) would have it, against 702 run lines (2%): 54 of the 1,886 with a path (3%) and 40 of the 247 `path_straight` ones (16%) |
| `ascent_m`, `descent_m` (m) | Climbs and drops along the profile resampled every `ASCENT_STEP_M` = 5 m, ignoring changes under `HYSTERESIS_M` = 1 m (`hysteresis_climb`), summed over the parts in the drawn direction, so the two are swapped for a run drawn uphill | Path: same. `path_straight`: empty | The path leaves out part of the top and the bottom tenth: it covers 77% of the area's height range in the middle case. `ascent_m` is 0 on nearly all of them (over 1 m on 10 areas), because the path climbs only to pass rises under 1 m along the outline, and ditches inside |
| `ele_start`, `ele_end`, `drop_m` (m), `heading_reversed` | First and last height, their difference, and whether the way ends higher. For a way of several parts (942 run lines, 35 of 47 run routes) the parts are stored in any order, so this means nothing there | Path: the first three the same. `path_straight`: empty. `heading_reversed` stays empty | Ends of the path, not of the area; the path has no drawn direction to turn round |
| `length_2d_m`, `length_3d_m` (m) | Geodesic length; length over the ground | Stay empty. New: `path_length_m`, the geodesic length of the path. `path_straight`: the distance between the middles of the two tenths, while a path ends where it first reaches the bottom tenth | The path is ours and not the run's length, so it gets its own name. In the middle case it is 0.77 of the area's longer side |
| `spacing_m`, `n_samples`, `nodata_samples` | Distance between the points along the way, their number, and how many have no height | Width of the grid, number of its cells, and cells without height. Empty for areas today | Describe the ground, not the path |
| `slope_10_20_pct` (%) | Share of length weight where 10 ≤ `slope_deg` < 20 (`slope_bands`) | Ground, same function: share of area weight | "28% of the area" instead of "28% of the run", for the eight `slope_*` bands |
| `slope_20_30_pct` (%) | 20 ≤ `slope_deg` < 30 | Same, by area | As above |
| `slope_30_40_pct` (%) | 30 ≤ `slope_deg` < 40 | Same, by area | As above |
| `slope_40_50_pct` (%) | 40 ≤ `slope_deg` < 50 | Same, by area | As above |
| `slope_50_90_pct` (%) | 50 ≤ `slope_deg` ≤ 90 | Same, by area | As above |
| `slope_over_20_pct` (%) | Sum of the bands from 20° up | Same | As above |
| `slope_over_30_pct` (%) | Sum of the bands from 30° up | Same | As above |
| `slope_over_40_pct` (%) | Sum of the bands from 40° up | Same | As above |
| `along_10_20_pct` (%) | Share of length weight where 10 ≤ `along_deg` < 20. Climbs and drops under 10° are in no band but count in the total | Path: same, share of the path's length. `path_straight`: share of the area | Line: how steep the mapped way is. Area: how steep the most downhill way is. With a path it can be larger than the `slope_*` share, which is about the whole ground; with `path_straight` never. On a wide area the path is one way of many. On a `path_straight` face it can read near 0 where the direction crosses the face. Decisions 1-3 |
| `along_20_30_pct` (%) | 20 ≤ `along_deg` < 30 | Path: same | As above |
| `along_30_40_pct` (%) | 30 ≤ `along_deg` < 40 | Path: same | As above |
| `along_40_50_pct` (%) | 40 ≤ `along_deg` < 50 | Path: same | As above |
| `along_50_90_pct` (%) | 50 ≤ `along_deg` ≤ 90 | Path: same | As above |
| `along_over_20_pct` (%) | Sum of the bands from 20° up | Path: same | As above |
| `along_over_30_pct` (%) | Sum of the bands from 30° up | Path: same | As above |
| `along_over_40_pct` (%) | Sum of the bands from 40° up | Path: same | As above |

### Per run, for the difficulty model only

Except for the last row, these exist only in `data/model/`, for run lines. **This plan does not compute them for areas.** The third column is the proposal for the day when areas join the model; all of it can be worked out from `area_samples` and `area_path_samples`. "Weighted" means by length for lines (`sample_features.py:run_sample_features`) and for paths, and by area for the ground. For `path_straight` areas the "path" figures come from the `along_deg` and `cross_deg` of their cells. The stretches (`steepest_*`, `longest_*`, `len_over_30_m`), `descent_m` and `ascent_share` stay empty there: they need a path. Whether a model can live with that gap is open.

| Data point | Ways today | Areas, proposed for later | Difference in meaning; open question |
|---|---|---|---|
| `slope_mean_deg`, `slope_p90_deg`, `slope_max_deg`, `cross_p90_deg`, `max_grade_pct`, `p90_grade_pct`, `aspect_spread` and the sixteen bands | Copied from `way_elevation` | Copied too | See above |
| `avg_grade_pct` (%) | Copied; for a run of several parts 100 × (larger - smaller of the stored `ascent_m` and `descent_m`) / `length_m`, because the stored value depends on the order of the parts (`build_dataset.py:derived_features`) | Copied | See above |
| `slope_0_10_pct` (%) | 100 - `slope_over_10_pct` | Ground: same | Share of area |
| `slope_over_10_pct` (%) | Weighted share with `slope_deg` ≥ 10 | Ground: same | Share of area |
| `along_under_10_pct` (%) | 100 - `along_over_10_pct`, so climbs are in it | Path: same | Share of the path |
| `along_over_10_pct` (%) | Weighted share with `along_deg` ≥ 10 | Path: same | Share of the path |
| `slope_p50_deg`, `slope_p75_deg`, `slope_p95_deg`, `slope_p99_deg` (°) | Weighted percentiles (`weighted_percentiles`) | Ground: same function | Of the area |
| `slope_sd_deg` (°) | Weighted standard deviation | Ground: same | Includes variation across the width |
| `along_p50_deg`, `along_p90_deg` (°) | Weighted percentiles of `along_deg` | Path: same | Of the path |
| `fall_line_ratio` (0-1) | Weighted mean of `along_deg` (climbs as 0) / weighted mean of `slope_deg`, at most 1 | Path: same, both means from the path | Line: how directly the run goes down. Area: near 1 by construction, lower where the path follows the outline |
| `traverse_pct` (%) | Share with `slope_deg` ≥ 15 and \|`along_deg`\| < 5 | Path: same | Only where the outline forces a traverse; a wide face skied across is not seen |
| `flat_pct` (%) | Share with `slope_deg` < 5 | Ground: same | Share of area |
| `uphill_pct` (%) | Share with `along_deg` < -2 | Path: same | 0 on most paths, a few percent (at most about 20%) where the path passes rises along the outline; on a `path_straight` area ground that rises toward its bottom |
| `cross_mean_abs_deg` (°) | Weighted mean of \|`cross_deg`\| | Path: same | As `cross_p90_deg`, also for `path_straight`: how far the ground falls sideways to the direction |
| `steepest_50m_deg`, `steepest_100m_deg`, `steepest_200m_deg` (°) | Highest weighted mean slope over any stretch that long within one part (`steepest_mean`). When no part is that long, the mean slope of the whole run (3%, 8% and 22% of run lines). The 50 m one is empty when the median sample spacing is over 10 m | Path: same functions | Steepest stretch of the path, not of the area. The path is shorter than the window in 113, 365 and 913 of the 1,886 areas with a path; there the mean slope of the whole path stands in |
| `steepest_100m_along_deg` (°) | Same rule, with `along_deg` | Path: same | As above |
| `longest_over_25_m`, `longest_over_30_m` (m) | Longest stretch of one part that steep, joining gaps under `BRIDGE_M` = 5 m (`longest_stretch`) | Path: same | As above |
| `len_over_30_m` (m) | Total length at 30° or more | Path: same | As above |
| `descent_m` (m), `ascent_share` (0-1) | `descent_m`: the larger of the stored `ascent_m` and `descent_m`. `ascent_share`: the smaller / their sum, 0 when both are 0 (`derived_features`) | Path: same | Of the path, which covers about three quarters of the height range |
| `vertical_m` (m) | `ele_max` - `ele_min` (`derived_features`) | Same | Of the whole area, not of the path |
| `northness`, `eastness` | Cosine and sine of `aspect_main_deg` | Same | None |
| `dem_coarse` (0/1) | 1 with the flag `coarse` | Same | None |
| `grp_slope_p90_median` (°) | Median `slope_p90_deg` of the run's group (`run_groups.py:context_features`) | Empty until areas join the dataset | Open: whether an area and a line through it may count twice in one group. Holds for all five |
| `grp_slope_p90_iqr` (°) | 75th less 25th percentile of `slope_p90_deg` in the group | Empty until then | As above |
| `slope_p90_grp_rank` (0-1) | Percentile rank of the run's `slope_p90_deg` in its group, 1 = steepest | Empty until then | As above |
| `slope_p90_grp_z` | (`slope_p90_deg` - group median) / (group's `grp_slope_p90_iqr` / 1.349), limited to ±4, 0 at the median | Empty until then | As above |
| `steepest_100m_grp_rank` (0-1) | Percentile rank of `steepest_100m_deg` in the group | Empty until then | As above |
| Length and share of each steepness class under the height profile (3D resort page only) | Worked out in the browser on the simplified line of the picture (`resort_page.py:bandLengths`): under 10°, 10-20, 20-30, 30-40, 40 or more, and climbs. Can differ from the bands above by several points | Possible from `area_paths` | The page stays as it is in this plan |

A **group** is the runs linked, directly or through others, by a start, middle or end point within 2 km, or within 25 km with the same resort name. (A group with over 5% of all runs is built again with 1 km.) Dropped runs do not count, every other run counts once whatever its length, and all five figures are empty for groups under 8 runs.

---

## The method for areas

**1. Grid and weights.** `exactextract` returns, for each grid cell, the share of it inside the polygon. The weights then add up to the polygon's area exactly (checked on all 2,133: within 0.000002%), even for a polygon smaller than one cell.

Why this grid width, measured on 1,133 areas of up to 15,000 m² on 1 m data, against a 1 m grid:

| Difference from a 1 m grid | 2 m grid | 5 m grid | 10 m grid |
|---|---|---|---|
| `slope_over_20_pct`, middle / 95th percentile (points) | 0.08 / 0.5 | 0.31 / 1.8 | 0.82 / 4.5 |
| `slope_p90_deg`, middle / 95th percentile (°) | 0.04 / 0.2 | 0.12 / 0.7 | 0.31 / 1.7 |
| `slope_max_deg`, middle / 95th percentile (°) | 0.2 / 1.1 | 0.8 / 3.2 | 1.6 / 6.0 |

The gradient itself spans 10 m, so a finer grid adds little; the 5 m error is largest on the smallest areas, and those get the finer grid. That gives 5.2 million cells, those partly inside included. The path is traced on the same grid.

*Rejected:* the DEM's own pixels. Sources differ in grid and pixel size, an area often spans several cells and sources, and at 1 m it means about 70 million pixels.

**2. Slope and aspect.** `terrain_gradient` through `Dem.sample`, unchanged. Cell edges, source priority and gaps then work as for lines, and a point on a line and a cell in an area at the same place get the same slope. *Rejected:* a raster gradient on the stored DEM cells (they overlap by one pixel only, so it breaks at every edge) and `gdaldem`-style slope (a 3 m baseline on 1 m data, against 10 m for lines).

Where an area crosses from one source to another (208 areas), a step in height can show as false steep ground, as on lines. The flag `mixed_sources` already marks them; nothing is smoothed.

**3. The path of an area.** `along_*`, the grades and the descent are measured on one path down the area, found from the heights and the outline alone. No run line is used.

1. *Top and bottom.* The highest and the lowest tenth of the ground, by area (weighted quantiles of the cell heights). When the two levels are under 0.1 m apart the area is level: it has no path, and all path figures stay empty.
2. *Start.* The cell of the top tenth inside the outline that lies nearest to the weighted middle of the top tenth. The middle itself can lie outside a bent area or between two summits.
3. *Down.* Steps of one grid cell, at least 2 m, against the gradient, which is read anew at each point (bilinear between cells). The gradient spans 10 m, so single bumps do not turn the path.
4. *Along the outline.* When a step would leave the area, the path follows the outline, a hole's edge included, always to its lower side, which is chosen anew at every point. At each point it first tries to go back inside. Past a low rise it goes as point 6 says.
5. *End.* The first point at or below the level of the bottom tenth, also in a dip or on the way out of one (point 6).
6. *Dips and stuck.* The path remembers a reference height, at first that of its start. When a point lies more than 5 cm under it, that point becomes the reference and the count starts again. After 50 m along the path without that, the path is caught: in a hollow, at a dip in the outline, or in a piece of the area that does not reach the bottom tenth. A missing height or gradient, or a gradient of exactly 0, also counts as caught.
   - *At the outline* (the lowest point reached lies within one step of it) it looks for the way out: from the bottom of the dip along the outline, in both directions, to the first point more than 5 cm lower than the bottom, or at the end level. The bottom is the lower of two points: the lowest one the path has reached, which can lie a little inside, and the lowest of the outline less than one step from it. If that is already at the end level, the path ends there. The way that climbs less counts. If it climbs less than 1 m, the path leaves out its steps to and fro in the dip, goes that way to the lower point, and starts again there with point 3 and a new count. This can happen several times (at most 5 today). The way out is 13 m long in the middle case and at most 80 m.
   - *Otherwise it is stuck:* inside the area, with a rise of 1 m or more, or without a lower point on that ring of the outline. The path is thrown away and the straight direction takes its place (below). If the two middles are less than one cell apart (a knoll with a moat, say), there is no direction either, and the path figures stay empty, as on level ground. None today.
   - *When a rise catches the path:* where the outline climbs for more than about one to two steps (roughly 2-10 m) before it goes down again, even when it climbs only a few centimetres. Shorter humps are stepped over, and humps narrower than about two steps can be whatever their height (at most 0.8 m today). Such a hump is in no `rise_m`. Until the 50 m are used up it goes to and fro between two points. Inside the area, ditches narrower than the 10 m gradient window are crossed (up to 1.9 m deep today).

The path then goes through `measure_lines`, the function that measures every run line. So its figures are made exactly like those of a line: points 1 m apart on 1 m data, weighted by length.

The path does not cover the whole drop: in the middle case 77% of the height between the lowest and the highest point of the area (90% of the areas: 61-89%).

**The straight direction (`path_straight`).** From the weighted middle of the top tenth to that of the bottom tenth. All cells of the area are measured in this direction and weighted by area. *Rejected:* measuring only the points on the straight line itself. On a bent area it leaves the run, and the figures are those of the ground beside it: on the narrow areas that get stuck it is off by 8.2 points, the direction by 3.7.

247 areas get stuck: 181 narrow and 66 wide ones, 61 of the 240 strongly bent ones among them. 183 get stuck at the outline and 64 inside, in a hollow. Of the 183, 95 stop at a rise of 1-2 m, 54 at one of 2-5 m, 27 at a higher one, and on 7 that ring of the outline has no lower point.

*How it was tested.* The run lines inside an area show how steep the skied way is. Their `along_over_20_pct` inside the area is what the area's figure should come close to. This is a check only; no figure of a line goes into an area. The recipe:

- Areas: `share_1m` = 1 in `way_elevation`.
- Lines: kind `run`; their `way_samples` points inside the outline, weighted with `sample_weights`, with a new piece wherever `seq` jumps. A line counts when it has more than 1 m inside. The share is worked out again from these points.
- One line: exactly one line counts, and its length inside is at least 70% of the area's longer side (of `shapely.minimum_rotated_rectangle`).
- All lines: the lines inside add up to at least the longer side. "Wide" means that area / longer side is 100 m or more.
- Error: mean absolute difference in points, every area counted once; in brackets the signed mean, + where the area reads steeper.

| Definition of "along" for an area | One line (541 areas) | All lines, narrow (542) | All lines, wide (60) |
|---|---|---|---|
| **Most downhill path past rises under 1 m along the outline, straight direction when stuck (chosen)** | **5.4 (+3.5)** | **3.9 (+3.0)** | **14.7 (+8.1)** |
| The same, but every rise along the outline stops it (the first form of the rule) | 5.4 (+3.5) | 3.9 (+3.0) | 14.9 (+7.6) |
| As chosen, ends of a twentieth | 4.9 (+2.7) | 3.6 (+2.9) | 14.4 (+4.6) |
| As chosen, ends of a fifth | 6.6 (+5.0) | 4.7 (+3.9) | 19.3 (+14.1) |
| The path, but it climbs out of hollows and dips over the lowest rim (rejected by the owner) | 5.3 (+3.5) | 3.7 (+2.9) | 15.1 (+7.0) |
| The straight direction everywhere | 4.4 (+2.1) | 3.8 (+2.7) | 11.9 (+4.4) |
| Smooth flow from top to bottom inside the outline, ends of a twentieth | 4.4 (+2.8) | 3.1 (+2.6) | 11.5 (+7.4) |
| The area's average downhill direction | 7.3 (+5.9) | 6.5 (+6.1) | 15.1 (+11.1) |
| Fall line at every point (`along` = `slope`) | 9.3 (+8.8) | 8.9 (+8.8) | 20.5 (+18.9) |
| *For scale: `slope_over_20_pct` against the line's, which needs no direction* | 5.8 (+3.7) | 6.4 (+5.6) | 8.6 (+2.4) |

**What this shows.**

- *Narrow areas:* about as good as the straight direction. On the 196 strongly bent ones (they fill under 30% of their rectangle) better: 3.1 points against 4.3 (95% interval of the difference 0.6 to 1.9). On the other 346 worse: 4.3 against 3.6 (0.3 to 1.2). On the bent ones it would be 2.6 if the path could climb out of everything, because a quarter of them (46) still get stuck.
- *Wide areas:* worse than the straight direction, by 2.7 points (95% interval 0.3 to 5.2). Only 60 of the 468 have enough line inside to compare, with 14% of their ground; the error lies between 11 and 20 depending on how much line is asked for. For the others, and for the 681 areas without a line, nothing is known.
- *The one-line areas* are mostly narrow strips (30 m wide in the middle, 8% of the ground), so the first column says little about bowls and faces.
- *Why (an interpretation):* mapped runs often cross a wide face, while the path takes the steepest way.
- *Settings:* 25 or 100 m instead of 50 change no figure of the table; steps half or twice as long at most 0.3 points. The number of stuck areas hardly depends on them either: 251 and 245 with 25 and 100 m, 248 and 242 with half and twice the step, 247 as planned. The size of the ends matters more; a tenth is the owner's choice, a twentieth would be slightly closer to the lines.
- *Start point:* from up to 12 other starts in the top tenth, the share over 20° ranges over 24 points on average on wide areas and 9 on narrow ones (measured with paths that could climb out).
- *What passing low rises changed* (measured 2026-12-25). If every rise stopped the path, 407 areas would get stuck at the outline. The lowest way out along the outline, in either direction, climbs less than 0.25 m on 115 of them, less than 0.5 m on 188 and less than 1 m on 264. All 264 now get past that dip, and 43 of them get stuck further down.

  | | Every rise stops the path | Rises under 1 m are passed (chosen) |
  |---|---|---|
  | Areas stuck | 468 (22%, 32% of the ground) | 247 (12%, 25%) |
  | Strongly bent areas stuck | 127 of 240 | 61 of 240 |
  | Points off, strongly bent narrow (196) | 3.5 (+3.0) | 3.1 (+2.6) |
  | Points off, other narrow (346) | 4.2 (+3.0) | 4.3 (+3.2) |

  The gain on the strongly bent areas is small but probably real (95% interval 0.1 to 0.9 points), and so is the loss on the others (0.0 to 0.3).
- *A path that keeps its side* was tried and rejected. It picks the lower side where it comes to the outline and keeps that side until a step leads back inside, over rises of any height; it is stuck after the same 50 m without a new low. 10% of the areas get stuck, but the path climbs up to 8 m.

**The width flag (`path_wide`).** Area / longer side of 100 m or more: 468 areas, 79% of the ground. It separates the weak figures from the good ones: 20.8 against 4.5 points with one line (29 and 512 areas), 14.7 against 3.9 with all lines (60 and 542).

**`along_*` can be larger than `slope_*` for an area.** One is a share of the path, the other of the ground, and the path seeks out the steep part. The share over 20° is larger along the path in 410 areas, by over 5 points in 174. For lines and for `path_straight` areas this can't happen, because both shares are of the same points. So that self-check stays for them.

**Grades.** 536 areas on 1 m data hold a whole run line: at least 90% of that line lies inside, and that part is at least 70% of the longer side. (If there are several, the longest counts, so this is another set than the 541.) Against that line's own stored grades, with (`descent_m` - `ascent_m`) / length as its average grade, the area reads higher by 2.0 points in `avg_grade_pct`, 2.6 in `max_grade_pct` and 1.2 in `p90_grade_pct`. The mean errors are 2.4, 4.4 and 2.6 points.

*Rejected:* the fall line at every cell (a copy of the `slope_*` columns); a centre line through the area (areas and lines stay separate, and 681 areas have no line).

**4. Coarse data.** 177 areas have heights from 7-30 m data. The recipe is the same: the gradient spans one pixel each way, so steep pitches are smoothed away, as on lines. The flag `coarse` stays; a new flag `few_pixels` marks areas under 20 pixels in size (28), whose shares rest on almost no information.

## The line-or-area data point

| Place | What says it today | What is missing |
|---|---|---|
| `way_elevation` | `kind` (`run`, `run_route`, `run_area` and six others), `layer` | One plain column |
| `run_features` | `kind`, `layer`, and `measure` (`length` or `area`) | The same |
| `ski.runs`, `ski.run_areas`, `ski.run_routes` | Only the name of the view | Any column |
| `difficulty_dataset.csv` | `kind` and `measure`, always `run` and `length` | The same |
| 3D resort page | Its own `kind` = `area` in the data files | Nothing; it is a list of page states, and stays |

New: **`mapped_as`** = `line` or `area`, in `way_elevation`, `run_features`, the three run views and `ski.run_features`. It means how the run is mapped in OSM. Polygons are `area`; lines and route relations are `line`. It reaches `difficulty_dataset.csv` without a code change, because `build_dataset.py` copies every `run_features` column. `kind` and `measure` stay, since other code reads them.

An OSM way that closes on itself counts as an area only with `area=yes` or a land-cover tag. 19 run lines are closed loops, 12 of them enclosing a shape under 60 m wide on average; some may be areas that lack the tag. They stay `line` and are listed in the review file.

## Measured facts

Measured 2026-12-24, read-only, on the data of the 2026-11-08 OSM snapshot with `PROJ_NETWORK=ON`. 423 stored sample heights were reproduced to within rounding. The figures of the path were measured on 2026-12-25 with a sketch of Tasks 1 and 2 that passes their tests. The scripts were scratch files and are not kept; the recipes are in this plan.

- 2,133 run areas, 99.0 km² in all; 11 have several parts, 8 have holes, 2 have invalid outlines; 83 pairs overlap; 194 have no name.
- Size: 5% are under 1,489 m², half under 12,813 m², 5% over 184,875 m²; the range is 15 m² to 2.8 km². Longer side: 295 m in the middle. Average width: 42 m in the middle as area / longer side, the measure behind "wide" in this plan (34 m as twice the area / perimeter).
- Pixels per area at the coarsest resolution used: 10,210 in the middle, 151 at the 5th percentile; 12 areas have under 10 and 69 under 50.
- 1,927 areas are wholly on 1 m data. 177 (30 km²) have some heights coarser than 7 m, 119 of them from 30 m data.
- 681 areas have no run line inside, 770 under 50 m of one (the earlier plan counted 785).
- Every area has heights and no cell lacked a slope. 1,016 areas have cells without an aspect (ground under 2°).
- Means over all areas: `slope_over_20_pct` 34.9, `along_over_20_pct` 28.5, `slope_over_30_pct` 12.1, `along_over_30_pct` 9.2.
- Paths: in 1,886 areas, 508 km in all, 208 m in the middle, 8 m to 2.7 km. 219 of them pass 1 to 5 rises. The other 247 areas have the straight direction. No path ends higher than it starts, and no direction leads uphill.
- Time: measuring all areas takes about 3 minutes of one core, paths included; writing the points in batches about 2 minutes. Expect 5-6 minutes more for `elevation.py` (estimate).
- Memory: no more than today's 2.3 GB; areas are handled one at a time and the largest has about 113,000 cells.
- Disk: the three new layers add about 1.1 GB to `ski_elevation.gpkg` (4.4 GB) and about 2 GB to the database (9.4 GB); estimates from the size per point of `way_samples`. 249 GB are free.

## Order and cost

**In this plan:** the steepness figures of run areas, `mapped_as`, and passing both on to `run_features.gpkg` and the database.

**In a plan of its own, right after this one:** the rated run areas as rows of the difficulty dataset, a new training, and then the final test. This plan does not touch the dataset's rows.

**Separate, later decisions:** steepness on the 3D page, permanent ids for areas, slope for other polygons (resorts, nordic areas).

| Step | Where | Time |
|---|---|---|
| 1. Write the code | Tasks 1-4 of this plan | |
| 2. Rebuild and prove that no line changed | Task 5: `elevation.py --report` ~10 min (estimate), `elevation.py` ~20, `run_features.py` 4, dataset and cleaning ~2, database ~12 | ~50 min |
| 3. Add the areas to the dataset, train again | The plan for the dataset | ~25 min of training |
| 4. Final test, once, then the pages | The same | known after the first run |

Three candidate models of an earlier training are frozen and `candidates.json` has no opening. They were trained without areas and are replaced in step 3. That is allowed without `--refreeze`, because the test sets have not been opened. **Never run `evaluate_models.py --final-test` in this plan:** it would use up the one look on models without the areas.

This plan changes no figure of a run line, and Task 5 proves it: the modeled runs of the dataset must be the same as before (`train_models.sign_data`), as long as the areas have not joined.

**Start condition:** `claude/run-difficulty-model` has no uncommitted work, and `candidates.json` has no opening. Branch `claude/run-area-steepness` from `claude/run-difficulty-model`, not from `main`, which has no `difficulty_model/` yet. Then bring over the latest version of this plan as the first commit:

```bash
git checkout claude/run-area-steepness-plan-a580e4 -- docs/superpowers/plans/2026-12-24-run-area-steepness.md
```

*Rejected:* a separate output file for areas, which would need no rebuild. The same columns would then live in two files, and every later stage would have to join them.

## Global Constraints

- Run area polygons and run centre lines stay separate: never linked or merged. An area must not take any figure from a line drawn through it, and no output may pair the two. The path of an area comes from the heights and its outline alone, and is kept in layers of its own.
- Every cleaning step that changes or drops features writes a review CSV/HTML with OSM ids and openstreetmap.org links. This plan changes no feature; it still writes a review file so the new figures can be checked.
- Python docstrings in Google style (`Args:`, `Returns:`), with tuple and dict returns explained. Module constants get a comment saying what they mean.
- Use maintained libraries (rasterio, exactextract, shapely, numpy, scipy) rather than hand-written standard algorithms. `downhill_path` is written by hand: none of the installed libraries traces a way down that follows a polygon's outline. Interpolation (scipy), geometry (shapely) and weights (exactextract) come from libraries.
- `CLAUDE.md` and the READMEs are updated in the same change as the code.
- Do not edit `osm_data/download_dem.py`, `osm_data/merge_features.py`, `difficulty_model/model_config.py`, or any other module that `train_models.rules()` or `evaluate_models.rules()` hashes. The only files of `difficulty_model/` this plan edits are `process_text.py`, `README.md` and tests.
- No figure of a run line, run route or lift may change.
- Real data: `/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data`, always passed with `--data-dir`. Only Task 5 writes there. Never run `train_models.py` or `evaluate_models.py --final-test` in this plan; never look at the ratings of rows whose split is `test` or `test_in`.
- Every command that reads real heights needs `PROJ_NETWORK=ON` with `cdn.proj.org` reachable. Without it heights differ slightly and no error is raised; where the host is blocked, transforms return `inf`. The tests need neither.
- Python: `/opt/miniconda3/envs/coding-projects/bin/python`. Lint: `ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/`.
- Commit after every task. The owner asked for a pull request once everything is done, training and final test included. No push before.

## Review Focus

1. **An area with a hole, or of several parts**: the hole counts for nothing and each part by its size (Task 1, `test_grid_weights_add_up_to_the_polygon`; Task 2, `test_area_bands_are_shares_of_area_across_parts`).
2. **A sliver or a polygon smaller than a cell** (the smallest is 15 m²): it still gets all sixteen bands (Task 2, `test_tiny_and_thin_areas_get_figures`).
3. **Level ground, a hollow, or separate pieces, where no way leads down**: level ground has no `along_*` and the self-check accepts it; hollow, rises of 1 m or more and pieces get the straight direction (Task 1, `test_path_does_not_climb`, `test_path_passes_rises_under_1_m_along_the_outline`, `test_separate_pieces_get_the_straight_line`, `test_a_knoll_in_a_moat_has_no_direction`; Task 2, `test_level_area_has_slope_but_no_path`, `test_stuck_area_is_measured_in_the_straight_direction`; Task 3, `test_self_check_of_areas`).
4. **An area partly outside the height data**: figures from the part with data, and no crash (Task 2, `test_area_partly_without_data`).
5. **An invalid outline (a bow-tie)**: repaired for measuring, as `measure_areas` does (Task 2, `test_invalid_outline_is_measured`).
6. **A slope that turns**: the path reads the downhill direction anew at every point (Task 1, `test_path_turns_with_the_slope`; Task 2, `test_path_follows_a_trough`, which also catches a `Surface` that is upside down).
7. **An outline that starts in the middle of the edge the path follows**: OSM rings can start anywhere (Task 1, `test_path_follows_the_outline_down`, `test_outline_exit_takes_the_lower_way_out`, `test_rise_does_not_depend_on_the_first_point_of_the_outline`).

## File Structure

- `osm_data/elevation.py`: all new measuring code, in a new section "run areas" after `measure_areas`. It stays in this file because it shares `Dem`, the gradient and the band functions, and the file is hashed as a whole.
- `osm_data/run_features.py`, `osm_data/load_database.py`: pass the columns on.
- `osm_data/tests/test_elevation.py`, `test_run_features.py`, `test_load_database.py`: tests.
- `difficulty_model/process_text.py`: words for the new flags and the elevation page, and `CHECKED`.
- `osm_data/README.md`, `difficulty_model/README.md`, `CLAUDE.md`: documentation.

---

### Task 1: Grid and path of an area

**Files:**
- Modify: `osm_data/elevation.py` (constants, new section "run areas")
- Test: `osm_data/tests/test_elevation.py`

**Interfaces:**
- Produces:
  - Constants, each with a comment and an entry in `rules()`:
    - `AREA_STEP_RANGE_M = (1.0, 5.0)`: narrowest and widest grid cell.
    - `AREA_MIN_CELLS = 1000`: about how many cells a small area gets.
    - `PATH_END_SHARE = 0.10`: share of the ground that counts as top and as bottom.
    - `PATH_MIN_DROP_M = 0.1`: with less between the two levels the area is level.
    - `PATH_STEP_RANGE_M = (2.0, 5.0)`: shortest and longest step of the path.
    - `PATH_PATIENCE_M = 50.0`: how far the path may go without getting lower before it is caught in a dip or a hollow.
    - `PATH_GAIN_M = 0.05`: how much lower a point must lie to count as lower.
    - `PATH_RISE_M = 1.0`: rises along the outline under this height are passed.
  - `area_step(area_m2: float) -> float`
  - `area_grid(poly: shapely.Geometry, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: x, y of the cell centres and the square metres of each cell inside `poly`, all in the polygon's CRS.
  - `class Surface(NamedTuple)`: `x0: float`, `y0: float` (centre of cell [0, 0]), `step: float`, and the arrays `z`, `gx`, `gy` (height and gradient, uphill, per metre), indexed [row to the north, column to the east]. Method `at(x, y) -> tuple[float, float, float]` (z, gx, gy, bilinear).
  - `downhill_path(surface: Surface, poly: shapely.Geometry, start: tuple[float, float], stop_z: float) -> tuple[np.ndarray, bool, float | None]`: the points visited, whether they got down (False: stuck), and a rise along the outline in metres. With a path that is the highest rise of its ways out, None without one or when none of them climbs; humps crossed by single steps are not in it. When stuck it is the rise that stopped it, None if it got stuck inside or its outline has no lower point.
  - `outline_exit(surface: Surface, poly: shapely.Geometry, points: np.ndarray, stop_z: float = -math.inf) -> tuple[float | None, np.ndarray | None]`: for the points of a caught path, how far the lower way out along the outline climbs, and its points, from the lowest position of the outline in the dip to the first point lower than all the path has reached, or at or under `stop_z`. Rise 0 and that one position when it is itself at or under `stop_z`. (None, None) when it is caught inside, or when that ring of the outline has no lower point.
  - `area_path(surface: Surface, poly: shapely.Geometry, x, y, z, weight) -> tuple[shapely.LineString | None, bool, float | None]`: the path, whether it is the straight line instead, and the rise `downhill_path` returns. The straight line has two points, with the mean heights of the two tenths as z. (None, False, None) for level ground, and for a stuck area whose two middles are less than one cell apart. x, y, z, weight are the cells of the grid with a height.

- [ ] **Step 1: Write the failing tests**

```python
def area(x0, y0, x1, y1):
    """A rectangle in the test planes' UTM grid, in metres from their corner."""
    return shapely.box(X0 + x0, Y0 + y0, X0 + x1, Y0 + y1)


def surface_of(poly, height, step=5.0):
    """A Surface over poly for a made-up height(x, y), and the arguments area_path takes."""
    x, y, weight = el.area_grid(poly, step)
    x0, y0 = x.min() - 2 * step, y.min() - 2 * step
    gx, gy = np.meshgrid(np.arange(x0, x.max() + 2.5 * step, step), np.arange(y0, y.max() + 2.5 * step, step))
    slope_x, slope_y = (height(gx + 5, gy) - height(gx - 5, gy)) / 10, (height(gx, gy + 5) - height(gx, gy - 5)) / 10
    return el.Surface(x0, y0, step, height(gx, gy), slope_x, slope_y), poly, x, y, height(x, y), weight


def test_area_step_is_finer_for_small_areas():
    assert el.area_step(100_000) == 5.0 and el.area_step(25_000) == 5.0
    assert el.area_step(4_000) == 2.0 and el.area_step(15) == 1.0


@pytest.mark.parametrize("poly", [
    area(100, 100, 300, 300).difference(area(150, 150, 250, 250)),                      # a hole
    shapely.union_all([area(0, 0, 50, 50), area(300, 300, 400, 320)]),                  # two parts
    area(100.3, 100.3, 102.8, 103.1),                                                   # 7 m2
    shapely.LineString([(X0 + 100, Y0 + 100), (X0 + 500, Y0 + 140)]).buffer(1.5)])      # 3 m wide
@pytest.mark.parametrize("step", [1.0, 5.0])
def test_grid_weights_add_up_to_the_polygon(poly, step):
    x, y, weight = el.area_grid(poly, step)
    assert weight.sum() == pytest.approx(poly.area, rel=1e-5)
    assert (weight > 0).all() and (weight <= step ** 2 * (1 + 1e-6)).all()
    assert np.average(x, weights=weight) == pytest.approx(poly.centroid.x, abs=step / 2)
    assert np.average(y, weights=weight) == pytest.approx(poly.centroid.y, abs=step / 2)


@pytest.fixture
def no_way_out(monkeypatch):
    """A path that gets caught stays caught, so that a way out can't hide a mistake in following the outline."""
    monkeypatch.setattr(el, "outline_exit", lambda *args, **kwargs: (None, None))


def test_path_goes_straight_down_a_plane():
    path, straight, _ = el.area_path(*surface_of(shapely.box(0, 0, 400, 100), lambda x, y: 0.7 * x))
    (xa, ya), *_, (xb, yb) = path.coords
    assert not straight and xa == pytest.approx(380, abs=5) and ya == pytest.approx(50, abs=5)     # middle of the top tenth
    assert yb == pytest.approx(ya) and 30 <= xb <= 42.5                                            # stops at the bottom tenth
    assert path.length == pytest.approx(xa - xb)


def test_path_turns_with_the_slope():
    # A trough along y = 20: the fall line bends toward it.
    path, straight, _ = el.area_path(*surface_of(shapely.box(0, 0, 400, 100), lambda x, y: 0.3 * x + 0.003 * (y - 20) ** 2))
    c = shapely.get_coordinates(path)
    assert not straight and c[0][1] > 35 and np.abs(c[-10:, 1] - 20).max() < 5


def test_path_starts_inside_the_area():
    # The middle of the top tenth lies in the notch.
    fork = shapely.box(0, 0, 400, 100).difference(shapely.box(300, 40, 400, 60))
    path, straight, _ = el.area_path(*surface_of(fork, lambda x, y: 0.3 * x))
    assert not straight and shapely.contains_xy(fork, *path.coords[0]) and path.coords[0][0] > 355


@pytest.mark.parametrize("track", [
    shapely.box(0, 0, 400, 10),
    # The same outline, but starting in the middle of the edge the path follows. Counter-clockwise, because
    # shapely wraps negative distances by itself, which would hide a missing modulo.
    shapely.Polygon([(200, 0), (400, 0), (400, 10), (0, 10), (0, 0)])])
def test_path_follows_the_outline_down(track, no_way_out):
    # A 10 m wide track across a steep slope: the fall line leaves it at once.
    path, straight, _ = el.area_path(*surface_of(track, lambda x, y: -0.1 * x + 0.7 * y))
    assert not straight and path.length == pytest.approx(311, abs=6) and path.coords[-1][0] > 300
    assert max(track.distance(shapely.Point(p)) for p in path.coords) < 1e-6


def test_path_comes_back_inside(no_way_out):
    # Falls to the west and a little to the north. The northern edge cuts in until x = 150, where the area widens again.
    face = shapely.Polygon([(0, 0), (400, 0), (400, 100), (200, 40), (150, 40), (150, 100), (0, 100)])
    path, straight, _ = el.area_path(*surface_of(face, lambda x, y: 0.3 * x - 0.1 * y))
    to_edge = shapely.distance(shapely.points(shapely.get_coordinates(path)), face.exterior)
    assert not straight and (to_edge[:-20] < 0.01).sum() > 10 and to_edge[-10:].min() > 10


def test_path_goes_round_a_bend_and_a_hole(no_way_out):
    ell = shapely.union_all([shapely.box(0, 0, 300, 40), shapely.box(0, 0, 40, 300)])
    path, straight, _ = el.area_path(*surface_of(ell, lambda x, y: 0.4 * y - 0.2 * x))
    assert not straight and ell.buffer(2.6).covers(path)                                     # a step may cut a corner
    ring = shapely.box(0, 0, 400, 100).difference(shapely.box(150, 20, 250, 80))
    path, straight, _ = el.area_path(*surface_of(ring, lambda x, y: 0.3 * x))
    assert not straight and ring.buffer(2.6).covers(path) and path.coords[-1][0] < 45
    assert np.hypot(*np.diff(shapely.get_coordinates(path), axis=0).T).max() < 10            # no jump from the hole to the outer outline


def hollow(x, y):
    """A slope down to the west with a hollow 30 m deep in the middle."""
    return 0.3 * x - 30 * np.exp(-((x - 200) ** 2 + (y - 50) ** 2) / 900)


def bump_at_the_edge(x, y):
    """A track across a steep slope with a rise of 1.7 m on its way down."""
    return -0.1 * x + 0.7 * y + 5 * np.exp(-((x - 200) / 20) ** 2)


def shallow_hollow(x, y):
    """A slope down to the west with a hollow under 1 m deep in the middle."""
    return 0.05 * x - 2.5 * np.exp(-((x - 200) ** 2 + (y - 50) ** 2) / 900)


def highest_rise(heights):
    """The largest climb above the lowest height so far, in heights in the order of the way down."""
    return (heights - np.minimum.accumulate(heights)).max()


# The boxes must not line up with the 5 m grid, so that the cells at the rim weigh less.
# Only rises along the outline may be passed: a hollow inside stops the path however shallow it is (decision 2).
@pytest.mark.parametrize("poly, height", [(shapely.box(0, 0, 398, 97), hollow),
                                          (shapely.box(0, 0, 398, 97), shallow_hollow),
                                          (shapely.box(0, 0, 400, 12), bump_at_the_edge)])
def test_path_does_not_climb(poly, height):
    surface, _, x, y, z, weight = args = surface_of(poly, height)
    path, straight, rise = el.area_path(*args)
    assert straight and len(path.coords) == 2
    low, high = np.quantile(z, [0.1, 0.9], weights=weight, method="inverted_cdf")
    for point, k in zip(path.coords, (z >= high, z <= low)):
        assert point == pytest.approx([np.average(v[k], weights=weight[k]) for v in (x, y, z)])
    assert not el.downhill_path(surface, poly, path.coords[0][:2], low)[1]
    if height is bump_at_the_edge:
        assert rise == pytest.approx(highest_rise(height(np.arange(0, 400), 0.0)), abs=0.07)
    else:
        assert rise is None                                             # stuck inside, not at the outline
        assert height is hollow or 0.1 < highest_rise(height(np.arange(397, 0, -1), 50.0)) < 1


def track_with_rises(*rises):
    """A track that falls to the east by 5% and has rises this high (m) on its way, each 20 m long, from x = 102.5 on every 90 m.

    The corners lie on cell centres, so that reading between the cells keeps the heights.
    """
    xs, zs = [0.0], [0.0]
    for k, rise in enumerate(rises):
        xs += [102.5 + 90 * k, 122.5 + 90 * k]
        zs += [zs[-1] - 0.05 * (xs[-2] - xs[-3]), zs[-1] - 0.05 * (xs[-2] - xs[-3]) + rise]
    xs, zs = [*xs, 400.0], [*zs, zs[-1] - 0.05 * (400 - xs[-1])]
    return lambda x, y: np.interp(x, xs, zs) + 0.7 * y


@pytest.mark.parametrize("rises, stuck", [((0.15,), False), ((0.8,), False), ((0.8, 0.4), False), ((1.4,), True), ((0.5, 1.4), True)])
def test_path_passes_rises_under_1_m_along_the_outline(rises, stuck, monkeypatch):
    calls, right = [], el.outline_exit
    monkeypatch.setattr(el, "outline_exit", lambda *args, **kwargs: calls.append(1) or right(*args, **kwargs))
    path, straight, rise = el.area_path(*surface_of(shapely.box(0, 0, 400, 12), track_with_rises(*rises)))
    assert straight == stuck and rise == pytest.approx(max(rises), abs=0.1)
    assert len(calls) == len(rises)                                     # one way out per rise, then the path goes on by itself
    if not stuck:
        x = shapely.get_coordinates(path)[:, 0]
        assert x[-1] > 90 * len(rises) + 40 and np.diff(x).min() > -4                    # goes on to the end; of the 5 m steps to and fro in the dip none is left
        assert path.length < 1.05 * (x[-1] - x[0]) + 12


def valley(x, y):
    """A valley across a track, 1 m deep on its eastern side and 3 m on its western side."""
    return np.interp(x, [0, 172.5, 202.5, 212.5, 400], [-10, 3, 0, 1, -10]) + 0.7 * y


def mirrored(x, y):
    """The same seen in a mirror: the lower way out leads west."""
    return valley(400 - x, y)


def valley_with_a_gap(x, y):
    """The same without heights on the lower way out."""
    return np.where((x > 214) & (x < 222), np.nan, valley(x, y))


def ring(first_x):
    """The track 400 x 12 m, counter-clockwise, with an outline that starts at this place of its lower edge."""
    return shapely.Polygon([(first_x, 0), (400, 0), (400, 12), (0, 12), (0, 0)])


# The true bottom lies between two points of the path. The rings that start in the dip or on the rise, and the mirror image,
# catch a search that stops at the first point of the outline or looks in its drawn direction only.
@pytest.mark.parametrize("poly, height, visited, rise, ahead", [
    (shapely.box(0, 0, 400, 12), valley, (200, 205), 1, 1), (ring(203), valley, (200, 205), 1, 1), (ring(210), valley, (200, 205), 1, 1),
    (shapely.box(0, 0, 400, 12), mirrored, (200, 195), 1, -1), (ring(190), mirrored, (200, 195), 1, -1),
    (shapely.box(0, 0, 400, 12), valley_with_a_gap, (200, 205), 3, -1),
    (shapely.box(0, 0, 400, 12), valley, (198.5, 207), 1, 1),               # the bottom lies nearly one step from the path's lowest point
    (shapely.box(0, 0, 400, 12), valley, (200, 205, 212.5), 1, 1)])         # the path's last point is not its lowest
def test_outline_exit_takes_the_lower_way_out(poly, height, visited, rise, ahead):
    surface = surface_of(poly, height)[0]
    found, way = el.outline_exit(surface, poly, np.array([(x, 0.0) for x in visited]))
    assert found == pytest.approx(rise, abs=0.1)
    z = np.array([surface.at(*p)[0] for p in way])
    assert z[-1] < z[0] - el.PATH_GAIN_M <= z[1:-1].min() and ahead * (way[-1][0] - way[0][0]) > 5     # ends at the first lower point
    assert shapely.distance(shapely.points(way), poly.exterior).max() < 1e-6                          # and stays on the outline


def test_way_out_ends_lower_than_the_path_has_been():
    # A hole 0.5 m deep lies 3 m inside the outline, which itself falls to the east by 1%. The first point of the outline
    # that is lower than the outline beside the hole is still higher than the hole: a path sent there comes back for ever.
    pit = lambda x, y: -0.01 * x + 0.02 * y - 0.5 * np.exp(-((x - 202.5) ** 2 + (y - 2.5) ** 2) / 8)
    poly = shapely.box(0, 0, 400, 100)
    surface = surface_of(poly, pit)[0]
    lowest = surface.at(202.5, 2.5)[0]
    rise, way = el.outline_exit(surface, poly, np.array([(197.5, 2.5), (202.5, 2.5)]))
    assert surface.at(*way[-1])[0] < lowest - el.PATH_GAIN_M
    assert rise == pytest.approx(max(surface.at(*p)[0] for p in way) - lowest) and rise > 0.1


def test_no_way_out_inside_the_area():
    face = shapely.box(0, 0, 400, 100)
    for y in (50.0, 7.5):                                               # in the middle, and between one and two steps from the outline
        assert el.outline_exit(surface_of(face, valley)[0], face, np.array([(202.5, y)])) == (None, None)


@pytest.mark.parametrize("first_x", [0, 50.3, 120.7, 250.5, 399.4])
def test_rise_does_not_depend_on_the_first_point_of_the_outline(first_x):
    surface, points = surface_of(ring(0), valley)[0], np.array([(200.2, 0.0), (205.2, 0.0)])
    assert el.outline_exit(surface, ring(first_x), points)[0] == pytest.approx(el.outline_exit(surface, ring(0), points)[0], abs=1e-6)


def test_way_out_along_the_edge_of_a_hole():
    poly = shapely.box(0, 0, 400, 100).difference(shapely.box(50, 40, 350, 60))
    surface = surface_of(poly, lambda x, y: valley(x, 0) + 0.7 * np.abs(y - 60))[0]
    rise, way = el.outline_exit(surface, poly, np.array([(200.0, 60.0), (205.0, 60.0)]))
    assert rise == pytest.approx(1, abs=0.1) and np.allclose(way[:, 1], 60)


def test_way_out_is_the_lower_one_not_the_shorter():
    # 3 m up over 30 m to the west, or 1 m up over 40 m to the east.
    track = shapely.box(0, 0, 400, 12)
    height = lambda x, y: np.interp(x, [0, 172.5, 202.5, 242.5, 400], [-40, 3, 0, 1, -10]) + 0.7 * y
    rise, way = el.outline_exit(surface_of(track, height)[0], track, np.array([(200.0, 0.0), (205.0, 0.0)]))
    assert rise == pytest.approx(1, abs=0.1) and way[-1][0] > way[0][0]


@pytest.mark.parametrize("step, grade, cross", [(5.0, 0.022, 0.63), (3.2, 0.007, 0.53)])
def test_low_hump_before_a_long_descent(step, grade, cross):
    # A hump of 0.2 m, one cell wide, then 40% down: the search for the bottom of the dip must not run on over it.
    c = (np.floor(100 / step) + 0.5) * step
    track = lambda x, y: np.interp(x, [0, c, c + step, 400], [grade * c, 0, 0.2, 0.2 - 0.4 * (400 - c - step)]) + cross * y
    path, straight, rise = el.area_path(*surface_of(shapely.box(0, 0, 400, 12), track, step))
    assert not straight and rise == pytest.approx(0.2, abs=0.05)
    assert np.hypot(*np.diff(shapely.get_coordinates(path), axis=0).T).max() < 10


def test_bottom_is_looked_for_once():
    # On a 1 m grid a hump 1 m wide lies within one step (2 m) of the lowest point, and the ground falls far beyond it.
    track = shapely.box(0, 0, 100.3, 6.3)
    height = lambda x, y: np.interp(x, [0, 50.5, 51.5, 100], [2, 0, 0.05, -19]) + 0.7 * y
    way = el.outline_exit(surface_of(track, height, step=1.0)[0], track, np.array([(50.5, 0.0)]))[1]
    assert abs(way[0][0] - 50.5) < 2


def test_path_ends_at_a_bottom_between_two_of_its_points():
    # A V across the track whose bottom lies under the end level. The path steps over it from one side to the other.
    track, height = shapely.box(0, 0, 400, 12), lambda x, y: np.interp(x, [0, 202.5, 400], [40, 0, 60]) + 0.7 * y
    surface = surface_of(track, height)[0]
    points, down, rise = el.downhill_path(surface, track, (100.0, 0.0), 0.3)
    assert down and surface.at(*points[-1])[0] <= 0.3 and rise is None  # no rise was passed


def test_way_out_stops_at_the_end_level():
    # Beyond the rise of 1 m the ground falls for a long way. Read every metre, the bottom of the dip is at 0.05 m.
    track = shapely.box(0, 0, 400, 12)
    surface = surface_of(track, valley)[0]
    z = [surface.at(*el.outline_exit(surface, track, np.array([(200.0, 0.0), (205.0, 0.0)]), stop)[1][-1])[0] for stop in (0.04, -9.0)]
    assert 0 < z[0] <= 0.04 and z[1] < 0
    # Here one of the positions is the bottom itself, at 0 m, and the only one under the end level: the path ends there.
    rise, way = el.outline_exit(surface, track, np.array([(198.5, 0.0), (207.0, 0.0)]), 0.05)
    assert rise == 0 and len(way) == 1 and way[0][0] == pytest.approx(202.5)


def test_stuck_inside_after_a_passed_rise_gives_no_rise():
    # A track with a rise of 0.5 m leads into a bowl with a deep hollow in its middle.
    poly, track = shapely.union_all([shapely.box(0, 0, 250, 12), shapely.box(250, -100, 450, 112)]), track_with_rises(0.5)

    def height(x, y):
        bowl = track(250.0, 0.0) - 0.15 * (x - 250) - 30 * np.exp(-((x - 350) ** 2 + (y - 6) ** 2) / 1200)
        return np.where(x < 250, track(x, np.maximum(y, 0)), bowl)
    points, down, rise = el.downhill_path(surface_of(poly, height)[0], poly, (22.5, 7.5), -1000.0)
    assert points[:, 0].max() > 300 and not down and rise is None


def test_settings_of_the_path():
    assert (el.PATH_PATIENCE_M, el.PATH_GAIN_M, el.PATH_RISE_M, el.PATH_STEP_RANGE_M) == (50.0, 0.05, 1.0, (2.0, 5.0))


@pytest.mark.parametrize("poly, grade, step", [(shapely.box(0, 0, 400, 100), 0.009, 5.0), (shapely.box(0, 0, 130, 30), 0.02, 2.0)])
def test_gentle_ground_is_not_stuck(poly, grade, step):
    # Each step brings less than PATH_GAIN_M, but the path goes down all the way.
    path, straight, _ = el.area_path(*surface_of(poly, lambda x, y: grade * x, step=step))
    assert not straight and path.length > 100


@pytest.mark.parametrize("width, stuck", [(30, False), (100, True)])
def test_path_gives_up_after_50_m_without_getting_lower(width, stuck):
    # A nearly level shelf that ends at x = 300 on the way down.
    shelf = lambda x, y: 0.3 * np.maximum(x - 300, 0) + 0.0005 * np.clip(x - 300, -width, 0) + 0.3 * np.minimum(x - 300 + width, 0)
    assert el.area_path(*surface_of(shapely.box(0, 0, 400, 100), shelf))[1] == stuck


def test_path_does_not_jump_where_the_ground_is_level():
    # An exactly level terrace has no downhill direction.
    poly, terrace = shapely.box(0, 0, 400, 100), lambda x, y: 0.3 * np.maximum(x - 250, 0) + 0.3 * np.minimum(x - 210, 0)
    points, down, _ = el.downhill_path(surface_of(poly, terrace)[0], poly, (380.0, 50.0), -50.0)
    assert not down and np.hypot(*np.diff(points, axis=0).T).max() < 10


def test_separate_pieces_get_the_straight_line():
    pair = shapely.union_all([shapely.box(0, 0, 50, 50), shapely.box(300, 0, 350, 50)])
    path, straight, rise = el.area_path(*surface_of(pair, lambda x, y: 0.3 * x))
    assert rise is None                                                 # the outline of the upper piece has no lower point
    assert straight and len(path.coords) == 2 and path.coords[0][0] > path.coords[1][0]


def test_level_ground_has_no_path_and_a_knoll_has_one():
    assert el.area_path(*surface_of(shapely.box(0, 0, 200, 200), lambda x, y: np.full(np.shape(x), 2500.0))) == (None, False, None)
    path, straight, _ = el.area_path(*surface_of(shapely.Point(0, 0).buffer(150), lambda x, y: -np.hypot(x, y)))
    assert not straight and path.length > 100


def test_a_knoll_in_a_moat_has_no_direction():
    # Stuck in the moat, and the middles of top and bottom nearly coincide. Half a metre off the grid, so that they are not equal.
    def moat(x, y):
        r = np.hypot(x - 0.5, y - 0.5)
        return -0.3 * r - 20 * np.exp(-((r - 60) / 10) ** 2)
    assert el.area_path(*surface_of(shapely.Point(0.5, 0.5).buffer(150), moat)) == (None, False, None)
```

- [ ] **Step 2: Run them and see them fail**

Run: `/opt/miniconda3/envs/coding-projects/bin/python -m pytest osm_data/tests/test_elevation.py -q -k "area_step or grid_weights or path or pieces or gentle or knoll or outline or way_out or rise or hump or bottom or settings"`
Expected: FAIL, `module 'elevation' has no attribute 'area_step'`

- [ ] **Step 3: Implement**

`area_step`: `sqrt(area_m2 / AREA_MIN_CELLS)` clipped to `AREA_STEP_RANGE_M`.

`area_grid`: the grid's edges are multiples of `step`, so the same polygon always gets the same cells. The weights come from exactextract; number the cells and read the numbers back. `frame` needs a CRS, any CRS, or exactextract 0.3 fails with `'NoneType' object has no attribute 'to_wkt'`:

```python
source = NumPyRasterSource(ids, xmin, ymin, xmax, ymax)      # ids: np.arange(rows * cols, dtype=np.int32), row 0 on top
found = exact_extract(source, frame, ["values", "coverage"], output="pandas").iloc[0]
```

`Surface.at`: `scipy.ndimage.map_coordinates(..., order=1, mode="nearest", prefilter=False)`. A missing height beside the point gives NaN.

`area_path`: the levels are `np.quantile(z, [PATH_END_SHARE, 1 - PATH_END_SHARE], weights=weight, method="inverted_cdf")`; level ground when they are under `PATH_MIN_DROP_M` apart. The start is the cell of the top tenth nearest to the weighted middle of the top tenth, among those whose centre is inside `poly` (all of them if none is). Without a path: the line between the weighted middles of the two tenths, their mean heights as z, or (None, False, None) when these are less than one cell apart. Repeated points are removed (`shapely.remove_repeated_points`).

`downhill_path`: with `step` = the grid's step clipped to `PATH_STEP_RANGE_M`, repeat until the height is at or under `stop_z`:

1. *Caught*: no height or no gradient here (missing, or a gradient of exactly 0), or `PATH_PATIENCE_M` used up. For the latter keep a reference height, at first that of the start. When a point lies more than `PATH_GAIN_M` under it, that point becomes the reference and the count starts again. After `PATH_PATIENCE_M` along the path without that: caught. (Do not compare with the lowest point so far: that moves with every step, and gentle ground would count as caught.) Then ask `outline_exit`, with `stop_z`:
   - A rise under `PATH_RISE_M`: cut the path off after its lowest point, add the points of the way out, and go on from the last of them, with its height as the new reference, a new count, and as if it came from inside.
   - Otherwise return the points as stuck.
2. *Otherwise* one step against the gradient, if the new point is inside `poly` (`shapely.contains_xy`).
3. *Otherwise* one step along the outline: move `step` along the ring to the side that is lower.
   - Each time the path comes from inside, it is projected anew on the nearest ring of `shapely.boundary(poly)`, whichever part or hole that ring belongs to. The foot need not be a point of its own.
   - A ring is closed: take the position along it modulo the ring's length. OSM outlines can start anywhere.
   - **The side is chosen anew at every point.** A path that keeps its side runs on past dips of any depth and climbs up to 8 m ("What this shows"). Low rises are passed by `outline_exit` only.

`outline_exit`: take the lowest point visited; (None, None) when it lies further than one step from the outline.

- *Heights:* read them along the nearest ring about every metre, counted from the foot of that point on the ring, not from the ring's first vertex. Otherwise the rise depends on where the outline happens to start.
- *Bottom:* the path's lowest point is seldom the true bottom of the dip, which lies between two of its points. The bottom is the lowest position of the ring **less than one step** (either way) from the foot. Do not round the step up, and **look for it once; do not move on from there**: a search that repeats slides over a low hump and on down the mountain (up to 231 m on the real areas). At or under `stop_z`: return it, with rise 0.
- *Its height* is the lower of that position's and the path's lowest point's, because the path can have been lower inside than the outline is beside it. **Without that the path can come back to the same dip for ever:** the way out would end above the path's lowest point (seen on one area with steps half as long).
- *Way out:* from that position along the ring in both directions (it is closed here too: positions modulo its length) to the first point more than `PATH_GAIN_M` under the bottom, or at or under `stop_z`. The rise is the highest height on the way less that of the bottom. The direction where the rise is smaller counts, however long it is; one without such a point, or with a missing height before it, does not.

The search always ends: every way out goes more than `PATH_GAIN_M` under all that was reached before, or to the end level, and between two of them lie at most `PATH_PATIENCE_M` without a new reference height.

- [ ] **Step 4: Run the tests**

Run: the command of Step 2, then the whole file `osm_data/tests/test_elevation.py`.
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add osm_data/elevation.py osm_data/tests/test_elevation.py
git commit -m "Lay a grid over run areas and trace the most downhill path"
```

### Task 2: Steepness figures of an area

**Files:**
- Modify: `osm_data/elevation.py`
- Test: `osm_data/tests/test_elevation.py`

**Interfaces:**
- Consumes: everything Task 1 produces; `Dem`, `terrain_gradient`, `terrain_angles`, `slope_bands`, `measure_lines`, `utm_epsg`, `transformer`, `polygonal`.
- Produces:
  - Constants, each with a comment: `PATH_WIDE_M = 100.0` (area / longer side from which an area is wide) and `FEW_PIXELS = 20` (height pixels under which the shares rest on almost nothing), both in `rules()`; `SINK_CELLS = 200_000` (cells collected before they are written; no effect on figures, so not in `rules()`).
  - `ground_summary(slope_deg: np.ndarray, aspect_deg: np.ndarray, weight: np.ndarray) -> dict`: `slope_mean_deg`, `slope_p90_deg`, `slope_max_deg`, the eight `slope_*` bands, `aspect_main_deg`, `aspect_main` and `aspect_spread` of an area from its cells.
  - `PATH_COLUMNS`: `ele_start`, `ele_end`, `drop_m`, `ascent_m`, `descent_m`, `avg_grade_pct`, `max_grade_pct`, `p90_grade_pct`, `cross_p90_deg` and `ALONG_BAND_COLUMNS`, the figures taken from the path.
  - `direction_grades(dem: Dem, poly: shapely.Geometry, x, y, epsg: int, bearing: float) -> np.ndarray`: grade in percent over `GRADE_WINDOW_M` in the straight direction (`bearing`: grid degrees), centred on each cell, positive dropping. NaN where a height is missing or an end of the window lies outside `poly` (`shapely.contains_xy`).
  - `direction_summary(along_deg: np.ndarray, cross_deg: np.ndarray, weight: np.ndarray, grades: np.ndarray) -> dict`: `ALONG_BAND_COLUMNS`, `cross_p90_deg` and the three grades of a `path_straight` area.
  - `measure_run_areas(ways: gpd.GeoDataFrame, dem: Dem, sink=None, path_sink=None) -> tuple[list[dict], list, dict]`: one dict per row of `ways` (all of kind `run_area`), one path per row, and a check.
    - Each dict has the columns of `ground_summary`, those of `PATH_COLUMNS` and `path_length_m` (if there is a path; without the heights and `ascent_m`, `descent_m` for the straight direction), `spacing_m`, `n_samples`, `nodata_samples` (of the grid), `rise_m` (the third value of `area_path`), and `extra_flags`, a list with any of `steep`, `path_straight`, `path_wide`, `few_pixels`.
    - The paths are 3D MultiLineStrings in lon/lat: as `measure_lines` returns them, or the straight line of two points. None without either.
    - The check is `{"n", "median_gap_deg", "p90_gap_deg", "rising_pct", "straight_pct", "passed"}`, explained in Step 3.
    - `sink` gets the cells of many areas together: whenever at least `SINK_CELLS` cells have been collected, and once at the end. (One call per area would open the GeoPackage 2,133 times and cost over 3 minutes.) It gets equal-length arrays `way`, `seq`, `lon`, `lat`, `weight_m2`, `z`, `slope_deg`, `aspect_deg`, `along_deg`, `cross_deg` (both NaN for areas with a path), `dem_source`. `seq` is the running number of the grid cell within its area, in the order `area_grid` returns them (row by row from the north-west), counted before cells without height are left out.
    - `path_sink` gets the points of the paths (none for the straight direction), with the arrays `measure_lines` gives its sink; `way` is the row in `ways`.

- [ ] **Step 1: Write the failing tests**

```python
def run_areas(*polys) -> gpd.GeoDataFrame:
    """Run areas from polygons in the test planes' UTM grid."""
    return gpd.GeoDataFrame({"kind": ["run_area"] * len(polys)}, geometry=list(polys), crs=dem_fixtures.UTM).to_crs(4326)


def one_tile(tmp_path, **coef) -> el.Dem:
    return make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", **coef), "usgs-1m", 2, "NAVD88")])


TAN35 = np.tan(np.radians(35))


def test_area_down_the_fall_line(tmp_path):
    ((r,), (path,), check) = el.measure_run_areas(run_areas(area(100, 250, 500, 340)), one_tile(tmp_path, a=TAN35, b=0.0))
    for c in ("slope_mean_deg", "slope_p90_deg", "slope_max_deg"):
        assert r[c] == pytest.approx(35, abs=0.02)
    for c in ("slope_30_40_pct", "slope_over_30_pct", "along_30_40_pct", "along_over_30_pct"):
        assert r[c] == pytest.approx(100)
    assert r["slope_over_40_pct"] == 0 and r["cross_p90_deg"] == pytest.approx(0, abs=0.2)
    for c in ("avg_grade_pct", "max_grade_pct", "p90_grade_pct"):
        assert r[c] == pytest.approx(100 * TAN35, abs=0.2)
    assert r["path_length_m"] == pytest.approx(340, abs=8) and r["ascent_m"] == 0
    assert r["drop_m"] == pytest.approx(TAN35 * r["path_length_m"], rel=0.002) and r["ele_start"] - r["ele_end"] == r["drop_m"]
    z = shapely.get_coordinates(path, include_z=True)[:, 2]
    assert (z[0], z[-1]) == (r["ele_start"], r["ele_end"])
    assert r["aspect_main"] == "W" and r["extra_flags"] == []
    assert check["n"] > 0 and check["median_gap_deg"] < 0.1 and check["rising_pct"] == 0 and check["straight_pct"] == 0
    # Nothing else of the path's own row may get in, such as its height range or sources.
    assert set(r) == {*el.ground_summary(*np.ones((3, 1))), *el.PATH_COLUMNS, "path_length_m", "spacing_m", "n_samples",
                      "nodata_samples", "rise_m", "extra_flags"}


def test_path_follows_a_trough(tmp_path):
    # Two planes that meet in a trough at Y0 + 300. Both also fall to the west, so the path runs into the trough and then along it.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "n.tif", y0=Y0 + 900, a=0.3, b=0.5, c=2500.0), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "s.tif", y0=Y0 + 300, a=0.3, b=-0.5, c=2800.0), "usgs-1m", 2, "NAVD88")])
    ((r,), (path,), _) = el.measure_run_areas(run_areas(area(100, 270, 500, 360)), dem)
    y = np.array(gpd.GeoSeries([path], crs=4326).to_crs(dem_fixtures.UTM).get_coordinates()["y"]) - Y0
    assert r["extra_flags"] == [] and y[0] > 325 and np.abs(y[-50:] - 300).max() < 6


def test_cat_track_is_gentle_along_and_steep_across(tmp_path):
    # 10 m wide, across a 35 degree face, dropping 0.1 per metre on its way north. Only the first step goes down the face.
    ((r,), _, _) = el.measure_run_areas(run_areas(area(300, 100, 310, 500)), one_tile(tmp_path, a=TAN35, b=-0.1))
    assert r["slope_30_40_pct"] == pytest.approx(100)
    assert r["along_over_20_pct"] < 4 and r["cross_p90_deg"] > 34 and r["avg_grade_pct"] < 15


def test_area_bands_are_shares_of_area_across_parts(tmp_path):
    dem = make_dem(tmp_path, [
        (write_plane(tmp_path / "a.tif", a=np.tan(np.radians(15)), b=0.0), "usgs-1m", 2, "NAVD88"),
        (steep_plane(tmp_path, "b.tif", x0=X0 + 2000), "usgs-1m", 2, "NAVD88")])
    parts = shapely.union_all([area(100, 100, 200, 200), area(2100, 100, 2200, 400)])
    ((r,), _, check) = el.measure_run_areas(run_areas(parts), dem)
    assert r["slope_10_20_pct"] == pytest.approx(25, abs=0.05) and r["slope_30_40_pct"] == pytest.approx(75, abs=0.05)
    assert r["slope_mean_deg"] == pytest.approx(30, abs=0.05)
    assert "path_straight" in r["extra_flags"] and check["straight_pct"] == 100
    assert r["along_10_20_pct"] == pytest.approx(25, abs=0.05) and r["along_30_40_pct"] == pytest.approx(75, abs=0.05)


def test_level_area_has_slope_but_no_path(tmp_path):
    ((r,), paths, _) = el.measure_run_areas(run_areas(area(100, 100, 300, 300)), one_tile(tmp_path, a=0.0, b=0.0))
    assert r["slope_max_deg"] == pytest.approx(0, abs=1e-3) and r["slope_over_20_pct"] == 0
    assert all(r.get(c) is None for c in [*el.PATH_COLUMNS, "path_length_m"])
    assert paths == [None] and r["extra_flags"] == []


def test_wide_area_is_flagged_and_still_measured(tmp_path):
    # 280 x 102 m, 280 x 98 m, and an L with arms 40 m wide; "wide" is area / longer side, not the shorter side of the rectangle.
    bent = shapely.union_all([area(100, 100, 400, 140), area(100, 100, 140, 400)])
    rows, _, _ = el.measure_run_areas(run_areas(area(100, 100, 380, 202), area(100, 300, 380, 398), bent), one_tile(tmp_path, a=TAN35, b=0.0))
    assert ["path_wide" in r["extra_flags"] for r in rows] == [True, False, False]
    assert all(r["along_over_30_pct"] == pytest.approx(100) for r in rows[:2])


def test_stuck_area_gets_the_other_flags_too(tmp_path):
    dem = one_tile(tmp_path, a=1.2, b=0.0, nan_box=(280, 0, 320, 600))
    ((r,), _, _) = el.measure_run_areas(run_areas(area(100, 200, 500, 340)), dem)
    assert r["extra_flags"] == ["steep", "path_straight", "path_wide"]


def test_path_of_a_wide_tilted_face(tmp_path):
    # Falls 27 degrees to the south and a little to the east: down the face first, then along its lower edge.
    ((r,), _, _) = el.measure_run_areas(run_areas(area(100, 200, 500, 350)), one_tile(tmp_path, a=-0.1, b=0.5))
    assert r["slope_over_20_pct"] == pytest.approx(100) and 40 < r["along_over_20_pct"] < 90


def test_bank_beside_an_area_does_not_make_it_steep(tmp_path):
    # 10% inside, 150% right behind the eastern edge.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", a=0.1, b=0.0), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "b.tif", x0=X0 + 600, a=1.5, b=0.0, c=1660.0), "usgs-1m", 2, "NAVD88")])
    ((r,), _, _) = el.measure_run_areas(run_areas(area(400, 250, 599, 300)), dem)
    assert r["max_grade_pct"] == pytest.approx(10, abs=0.2) and r["extra_flags"] == []


def test_steep_area_is_flagged(tmp_path):
    ((r,), _, _) = el.measure_run_areas(run_areas(area(100, 250, 500, 340)), one_tile(tmp_path, a=1.2, b=0.0))
    assert r["max_grade_pct"] == pytest.approx(120, abs=0.5) and r["extra_flags"] == ["steep"]


def test_tiny_and_thin_areas_get_figures(tmp_path):
    tiny = area(100.3, 100.3, 105.3, 103.3)
    thin = shapely.LineString([(X0 + 100, Y0 + 200), (X0 + 500, Y0 + 240)]).buffer(1.5)
    rows, _, _ = el.measure_run_areas(run_areas(tiny, thin), one_tile(tmp_path, a=TAN35, b=0.0))
    for r in rows:
        assert all(r[c] is not None for c in el.BAND_COLUMNS) and r["slope_30_40_pct"] == pytest.approx(100)


def test_ground_figures_are_weighted_and_skip_missing_values():
    nan = np.nan
    weight = np.array([85.0, 10.0, 5.0, 1000.0])        # the last cell has a height, but no angle
    out = el.ground_summary(np.array([10.0, 20, 30, nan]), np.array([90.0, 180, 180, nan]), weight)
    assert out["slope_mean_deg"] == pytest.approx(12) and out["slope_max_deg"] == 30 and out["slope_p90_deg"] == 20
    assert out["aspect_main_deg"] == pytest.approx(100.01, abs=0.01) and out["aspect_main"] == "E"
    assert out["slope_20_30_pct"] == pytest.approx(10) and out["slope_over_20_pct"] == pytest.approx(15)


def test_level_part_has_no_say_in_the_aspect(tmp_path):
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", a=0.0, b=0.0), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "b.tif", x0=X0 + 600, a=0.7, b=0.0, c=2080.0), "usgs-1m", 2, "NAVD88")])
    ((r,), _, _) = el.measure_run_areas(run_areas(area(400, 100, 800, 200)), dem)
    assert r["aspect_main"] == "W" and r["aspect_spread"] < 0.01
    assert r["slope_over_20_pct"] == pytest.approx(50, abs=2) and r["along_over_20_pct"] > 90      # half the ground, nearly all of the path


def test_check_sees_paths_and_directions_that_lead_uphill(tmp_path, monkeypatch):
    right, ways, dem = el.area_path, run_areas(area(100, 250, 500, 340)), one_tile(tmp_path, a=TAN35, b=0.0)
    monkeypatch.setattr(el, "area_path", lambda *args: (right(*args)[0].reverse(), False, 0.3))
    (r,), _, check = el.measure_run_areas(ways, dem)
    assert check["rising_pct"] == 100 and check["passed"] == 1 and r["rise_m"] == 0.3

    def upward(surface, poly, x, y, z, weight):
        return shapely.LineString([(x[k], y[k], z[k]) for k in (z.argmin(), z.argmax())]), True, 1.4
    monkeypatch.setattr(el, "area_path", upward)
    (r,), _, check = el.measure_run_areas(ways, dem)
    assert check["rising_pct"] == 100 and check["passed"] == 0 and r["rise_m"] == 1.4


def test_area_on_coarse_data(tmp_path):
    dem = make_dem(tmp_path, [(steep_plane(tmp_path, "c.tif", res=30, size=40), "mrdem-30", 9, "CGVD2013")])
    ((r,), _, check) = el.measure_run_areas(run_areas(area(300, 0, 450, 80)), dem)      # 13 pixels
    assert r["slope_30_40_pct"] == pytest.approx(100) and r["extra_flags"] == ["few_pixels"]
    assert check["n"] == 0 and check["median_gap_deg"] is None                          # nothing fine enough to compare


def test_area_partly_without_data(tmp_path):
    dem = one_tile(tmp_path, a=TAN35, b=0.0, nan_box=(0, 0, 300, 600))           # nothing west of X0 + 300
    got = []
    rows, paths, _ = el.measure_run_areas(run_areas(area(200, 250, 400, 350), area(50, 50, 150, 90)), dem, sink=got.append)
    r, none = rows
    assert r["slope_30_40_pct"] == pytest.approx(100) and 0 < r["nodata_samples"] < r["n_samples"]
    for c in ("slope_mean_deg", "slope_p90_deg", "slope_max_deg"):       # some cells have a height, but no slope
        assert r[c] == pytest.approx(35, abs=0.02)
    assert r["p90_grade_pct"] == pytest.approx(100 * TAN35, abs=0.2)
    assert none.get("slope_max_deg") is None and none["nodata_samples"] == none["n_samples"] and paths[1] is None
    seq = np.concatenate([s["seq"][s["way"] == 0] for s in got])     # counted before the cells without height are left out
    assert len(seq) == r["n_samples"] - r["nodata_samples"]
    assert seq[0] > 0 and seq[-1] == r["n_samples"] - 1              # no height in the north-west, but in the south-east


def test_stuck_area_is_measured_in_the_straight_direction(tmp_path):
    import pyproj
    # No height between 280 and 320 m, so no path gets across. The ground falls to the west and a little to the south.
    dem, cells, points = one_tile(tmp_path, a=0.5, b=0.1, nan_box=(280, 0, 320, 600)), [], []
    ((r,), (path,), check) = el.measure_run_areas(run_areas(area(100, 250, 500, 340)), dem, sink=cells.append, path_sink=points.append)
    assert r["extra_flags"] == ["path_straight"] and check["straight_pct"] == 100 and check["rising_pct"] == 0 and points == []
    (xa, ya, za), (xb, yb, zb) = shapely.get_coordinates(path.geoms[0], include_z=True)
    azimuth, _, length = pyproj.Geod(ellps="WGS84").inv(xa, ya, xb, yb)
    assert za > zb and r["path_length_m"] == pytest.approx(length)
    turn = np.radians(azimuth % 360 - true_bearing(X0 + 300, Y0 + 300, -0.5, -0.1))
    along, cross = np.hypot(0.5, 0.1) * np.cos(turn), np.hypot(0.5, 0.1) * np.sin(turn)
    for c in ("avg_grade_pct", "max_grade_pct", "p90_grade_pct"):
        assert r[c] == pytest.approx(100 * along, abs=0.3)
    assert r["cross_p90_deg"] == pytest.approx(np.degrees(np.arctan(abs(cross))), abs=0.2) and r["along_20_30_pct"] == pytest.approx(100)
    assert all(r.get(c) is None for c in ("ele_start", "ele_end", "drop_m", "ascent_m", "descent_m"))
    shown = np.isfinite(cells[0]["along_deg"])
    assert (shown == np.isfinite(cells[0]["slope_deg"])).all()                          # every cell, not those near the line
    assert np.allclose(cells[0]["along_deg"][shown], np.degrees(np.arctan(along)), atol=0.2)
    assert np.allclose(cells[0]["cross_deg"][shown], -np.degrees(np.arctan(cross)), atol=0.2)       # + = falls to the right


def test_figures_of_the_straight_direction_are_weighted_and_skip_missing_values():
    nan, weight = np.nan, np.array([85.0, 10.0, 5.0, 1000.0])
    along, cross = np.array([5.0, 10, 20, nan]), np.array([-4.0, 8, -25, nan])
    out = el.direction_summary(along, cross, weight, np.array([5.0, -15, 60, nan]))
    assert (out["cross_p90_deg"], out["p90_grade_pct"], out["max_grade_pct"]) == (8, 15, 60)
    assert out["avg_grade_pct"] == pytest.approx(100 * np.average(np.tan(np.radians([5, 10, 20])), weights=weight[:3]))
    assert out["along_10_20_pct"] == pytest.approx(10) and out["along_over_20_pct"] == pytest.approx(5)
    up = el.direction_summary(-along, cross, weight, np.array([-5.0, 15, -60, nan]))    # a direction that leads uphill
    assert up["avg_grade_pct"] == pytest.approx(-out["avg_grade_pct"]) and (up["p90_grade_pct"], up["max_grade_pct"]) == (15, 60)
    none = el.direction_summary(along, cross, weight, np.full(4, nan))                  # no 20 m window fits
    assert none["max_grade_pct"] == none["p90_grade_pct"] == pytest.approx(out["avg_grade_pct"])


def test_grade_windows_of_the_straight_direction_stay_inside(tmp_path):
    # 10% inside, 150% right behind the eastern edge.
    dem = make_dem(tmp_path, [(write_plane(tmp_path / "a.tif", a=0.1, b=0.0), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "b.tif", x0=X0 + 600, a=1.5, b=0.0, c=1660.0), "usgs-1m", 2, "NAVD88")])
    poly = area(400, 250, 599, 300)
    x, y, _ = el.area_grid(poly, 5.0)
    epsg = int(dem_fixtures.UTM.split(":")[1])
    grades = el.direction_grades(dem, poly, x, y, epsg, 270.0)
    near_an_end = (x < X0 + 410) | (x > X0 + 589)
    assert np.isnan(grades[near_an_end]).all() and np.allclose(grades[~near_an_end], 10, atol=0.1)


def test_no_run_area_is_no_error(tmp_path):
    got = []
    none = run_areas(area(0, 0, 9, 9)).iloc[:0]
    rows, paths, check = el.measure_run_areas(none, one_tile(tmp_path, a=TAN35, b=0.0), sink=got.append, path_sink=got.append)
    assert rows == [] and paths == [] and got == [] and check.pop("n") == 0 and set(check.values()) == {None}


def test_invalid_outline_is_measured(tmp_path):
    bow_tie = shapely.Polygon([(X0 + a, Y0 + b) for a, b in ((100, 100), (300, 200), (300, 100), (100, 200))])
    ((r,), _, _) = el.measure_run_areas(run_areas(bow_tie), one_tile(tmp_path, a=TAN35, b=0.0))
    assert r["slope_30_40_pct"] == pytest.approx(100)


def test_samples_hold_what_the_figures_were_made_from(tmp_path):
    import pyproj
    cells, points = [], []
    level, big, small = area(100, 400, 200, 430), area(100, 250, 500, 350), area(100, 100, 200, 130)
    dem = make_dem(tmp_path, [(steep_plane(tmp_path, "a.tif"), "usgs-1m", 2, "NAVD88"),
                              (write_plane(tmp_path / "b.tif", x0=X0 + 2000, a=0.0, b=0.0), "usgs-1m", 2, "NAVD88")])
    ways = run_areas(shapely.affinity.translate(level, 2000), big, small)          # the first has no path
    rows, _, _ = el.measure_run_areas(ways, dem, sink=cells.append, path_sink=points.append)
    assert len(cells) == 1                       # all areas in one batch
    for w in range(3):
        mine = cells[0]["way"] == w
        size = abs(pyproj.Geod(ellps="WGS84").geometry_area_perimeter(ways.geometry.iloc[w])[0])       # not the UTM area
        assert cells[0]["weight_m2"][mine].sum() == pytest.approx(size, rel=1e-5)
        assert np.isnan(cells[0]["along_deg"][mine]).all() and np.isnan(cells[0]["cross_deg"][mine]).all()      # no direction
        assert mine.sum() == rows[w]["n_samples"] - rows[w]["nodata_samples"] and (np.diff(cells[0]["seq"][mine]) > 0).all()
    way, dist = (np.concatenate([p[c] for p in points]) for c in ("way", "dist_m"))
    assert set(way) == {1, 2}
    for w in (1, 2):
        assert dist[way == w].max() == pytest.approx(rows[w]["path_length_m"], rel=1e-6)
```

- [ ] **Step 2: Run them and see them fail**

Run: `/opt/miniconda3/envs/coding-projects/bin/python -m pytest osm_data/tests/test_elevation.py -q`
Expected: FAIL, `module 'elevation' has no attribute 'measure_run_areas'`

- [ ] **Step 3: Implement the four functions**

- Order the areas along a Hilbert curve, as `measure_lines` does, so the DEM cells they need stay in memory. Repair each outline with `polygonal(shapely.make_valid(...))`, move it to the UTM zone of its centroid, and make its grid with `area_step`. Without any row the function returns empty lists and a check with `n` 0 and None for the rest, and never calls a sink (`hilbert_distance` fails on an empty frame).
- The `Surface` reaches further than the grid: heights and gradients at all cell centres within three steps of the outline, so that a point on the outline can be read between cells.
- Cells without a height count in `nodata_samples` and are left out of everything else.
- **`ground_summary` and `direction_summary` use for every figure only the cells with a finite value of its own angle, together with their weights,** as `terrain_summary` does. A cell can have a height but no slope (a neighbour height is missing) or no aspect (ground under `FLAT_DEG`, common on real areas). `np.percentile` and `np.average` return NaN as soon as one value is NaN.
- Percentiles: `np.percentile(..., weights=weight, method="inverted_cdf")`. Means: `np.average`. The bands: `slope_bands`, unchanged, with `weight` in place of lengths. Leave `terrain_summary` alone, or line figures could change.
- **The straight direction:** `terrain_angles` on the cells with the grid bearing of the line, then `direction_grades` and `direction_summary`. `avg_grade_pct` = 100 × weighted mean of tan(`along_deg`), with its sign; `max_grade_pct` and `p90_grade_pct` use the size of the grades, and when no window fits, both are the size of `avg_grade_pct`. `path_length_m` is the geodesic distance between the two points. The line does not go through `measure_lines`.
- **The paths:** collect them, turn them to lon/lat, and call `measure_lines` once on a frame of their own with the kind `run`. Copy `PATH_COLUMNS` from its rows, and `length_2d_m` as `path_length_m`. Nothing else is taken from them: heights range, sources and data flags of an area come from `measure_areas`. **Never add the paths to the frame of the real lines**: they would get into `way_samples` and `way_profiles`, and change the batches.
- `path_sink`: `measure_lines` numbers `way` within the frame of the paths; turn that into the row in `ways` first.
- `weight_m2` is the cell's weight scaled so that a whole area adds up to its geodesic area, as `dist_m` is scaled for lines.
- `path_wide`: area / longer side of `shapely.minimum_rotated_rectangle` (in UTM) at or over `PATH_WIDE_M`, only where there is a path or a straight direction. `few_pixels`: area / (coarsest pixel size used)² under `FEW_PIXELS`. `steep`: `max_grade_pct` over `STEEP_PCT`. The list has them in the order `steep`, `path_straight`, `path_wide`, `few_pixels`.
- The check: `n`, `median_gap_deg` and `p90_gap_deg` are those `measure_lines` returns for the paths (a wrong sign or swapped axes in the gradient). `rising_pct` is the share of the areas whose path or direction does not lead down (`drop_m` ≤ 0; `avg_grade_pct` ≤ 0 with `path_straight`), `straight_pct` the share with the straight direction, `passed` the number of areas whose path passed a rise along the outline (`rise_m` with a path; information only, no limit). A value with nothing to measure is None. Today: a median gap of 0.3-0.6°, 0%, 12% and 219.

- [ ] **Step 4: Run the tests**

Run: the command of Step 2. Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add osm_data/elevation.py osm_data/tests/test_elevation.py
git commit -m "Measure the steepness of run areas"
```

### Task 3: Write the figures, `mapped_as`, the samples and the review file

**Files:**
- Modify: `osm_data/elevation.py` (`ELEVATION_TABLE_COLUMNS`, `band_checks`, `self_checks`, `SampleWriter`, `review_rows`, `main`, `rules`, module docstring)
- Test: `osm_data/tests/test_elevation.py`

**Interfaces:**
- Consumes: `measure_run_areas` (Task 2).
- Produces:
  - Constants, each with a comment and an entry in `rules()`: `AREA_SAMPLE_KINDS = {"run_area"}` (kinds of polygon that get slope figures), `PATH_RISING_MAX_PCT = 1.0` and `PATH_STRAIGHT_MAX_PCT = 35.0` (limits of the area check, in percent of the areas).
  - `MAPPED_AS = {"lines": "line", "multilinestrings": "line", "multipolygons": "area"}` (GeoPackage layer to value).
  - `way_elevation` with the new columns `mapped_as` (after `kind`) and `path_length_m` (after `spacing_m`), and the columns of `ground_summary` and `PATH_COLUMNS` filled for kind `run_area`.
  - three layers in `ski_elevation.gpkg`, each with `layer`, `osm_key`, `kind`:
    - `area_samples`: `seq`, `weight_m2`, `z`, `slope_deg`, `aspect_deg`, `along_deg`, `cross_deg` (both only with `path_straight`), `dem_source`, and a point;
    - `area_path_samples`: the columns of `way_samples`, and a point;
    - `area_paths`: the path or the straight line, a 3D MultiLineString as in `way_profiles`. Areas with neither have no row.
  - `area_review_rows(table: pd.DataFrame, closed_lines: pd.DataFrame) -> list[dict]` (`table`: the rows of the run areas, with the columns `map_link`, `top_link`, `bottom_link` and `rise_m`, which `main` adds after the GeoPackage is written; `closed_lines`: the rows of the run lines that are closed loops, with the same columns) and the files `out/run_area_review.csv` and `.html`.
  - In the manifest's `summary`: `area_samples`, `area_path_samples`, `area_check`, `slope_band_mean_pct_areas`, `along_band_mean_pct_areas`.

- [ ] **Step 1: Write the failing tests**

```python
def test_area_columns_are_registered():
    assert {"path_length_m", *el.PATH_COLUMNS} <= set(el.ELEVATION_TABLE_COLUMNS)
    assert el.ELEVATION_TABLE_COLUMNS[-17:] == ["heading_reversed", *el.BAND_COLUMNS]
    assert el.MAPPED_AS == {"lines": "line", "multilinestrings": "line", "multipolygons": "area"}
    assert el.rules()["area_sample_kinds"] == ["run_area"]


AREA_ROW = {"layer": "multipolygons", "kind": "run_area", "mapped_as": "area", "path_length_m": 300.0}


def test_self_check_of_areas():
    along = dict.fromkeys(el.ALONG_BAND_COLUMNS)
    assert el.self_checks(band_table(**AREA_ROW), 1) == []
    assert el.self_checks(band_table(**AREA_ROW | {"path_length_m": None}, **along), 1) == []        # level ground
    assert any("along" in f for f in el.self_checks(band_table(**AREA_ROW, **along), 1))             # a path, but no bands
    assert any("mapped_as" in f for f in el.self_checks(band_table(**AREA_ROW | {"mapped_as": "line"}), 1))
    # Every run area with heights must have a slope; a resort outline has none.
    none = dict.fromkeys([*el.BAND_COLUMNS, "slope_max_deg", "path_length_m"])
    assert any("run area" in f for f in el.self_checks(band_table(**AREA_ROW | none), 1))
    assert el.self_checks(band_table(**AREA_ROW | none | {"kind": "resort"}), 1) == []


def test_only_an_area_may_be_steeper_along_than_its_ground():
    # Its path can lie in the steepest part. For a line both figures are about the same points.
    more = {"along_20_30_pct": 60.0, "along_over_20_pct": 60.0}
    assert el.self_checks(band_table(**AREA_ROW | more), 1) == []
    assert any("along_over_20_pct above" in f for f in el.self_checks(band_table(**more), 1))
    # In the straight direction both figures are about the same cells.
    assert any("along_over_20_pct above" in f for f in el.self_checks(band_table(**AREA_ROW | more | {"flags": "steep;path_straight"}), 1))
    assert el.self_checks(band_table(**AREA_ROW | {"flags": "steep;path_straight"}), 1) == []


def test_area_review_lists_areas_and_closed_lines(tmp_path):
    import pandas as pd
    links = {"name": "Bowl", "resort": "Alta", "map_link": "m", "top_link": "t", "bottom_link": "b"}
    row = lambda **c: pd.DataFrame([dict.fromkeys(el.ELEVATION_TABLE_COLUMNS) | band_table(**c).iloc[0].to_dict() | links])
    rows = el.area_review_rows(row(**AREA_ROW, osm_key="r7", flags="path_straight").assign(rise_m=1.425), row(osm_key="w8").assign(rise_m=None))
    el.write_csv(tmp_path / "a.csv", rows)              # fails when a row has a column that the first one lacks
    a, b = pd.read_csv(tmp_path / "a.csv", keep_default_na=False, dtype=str).to_dict("records")
    assert a["osm_link"] == "https://www.openstreetmap.org/relation/7" and a["note"] == "" and a["flags"] == "path_straight"
    assert float(a["rise_m"]) == 1.425 and float(a["slope_over_20_pct"]) == 55
    assert (a["kind"], b["kind"]) == ("run_area", "run")
    assert b["osm_link"] == "https://www.openstreetmap.org/way/8" and b["note"].startswith("closed line") and b["rise_m"] == ""


AREA_CHECK = {"n": 100, "median_gap_deg": 0.5, "p90_gap_deg": 2.3, "rising_pct": 0.0, "straight_pct": 12.0, "passed": 219}


@pytest.mark.parametrize("change", [{"median_gap_deg": 9.0},             # a wrong sign or swapped axes in the gradient
                                    {"rising_pct": 100.0},               # every path leads uphill
                                    {"straight_pct": 60.0}])             # the search for the way down fails
def test_area_checks_have_limits(change):
    t = band_table(**AREA_ROW)
    assert el.self_checks(t, 1, area_check=AREA_CHECK | {"rising_pct": 0.1}) == []      # one odd area is no failure
    assert any("run areas" in f for f in el.self_checks(t, 1, area_check=AREA_CHECK | change))
    assert el.self_checks(t, 1, area_check=dict.fromkeys(AREA_CHECK) | {"n": 0}) == []      # nothing to check
```

Give `band_table` the columns `kind`, `mapped_as` and `path_length_m` (for its run line: `run`, `line`, None). In `test_band_self_check_needs_bands_exactly_where_there_is_slope` the comment "a run area, for one" becomes "a way whose neighbour heights are missing, for one".

Add an end-to-end test, `test_main_writes_areas`: `main()` on a tiny merged GeoPackage with one run line, one run area over 100 m wide and one resort outline on a plane, called through `monkeypatch.setattr(sys, "argv", ...)`. The GeoPackage needs the layers `lines`, `multilinestrings`, `multipolygons` and `points`, empty ones included; without `points`, `check_ele_tags` stops. It asserts that:
- `way_elevation` has `mapped_as` = `line`, `area`, `area`, and no column `rise_m`;
- the run area has all sixteen bands and the resort outline none;
- the `flags` of the run area are `path_wide`, and `elevation_review.csv` has a row with that flag and a detail text that is not empty;
- `area_samples`, `area_path_samples` and `area_paths` have rows of the run area only, and `way_samples` and `way_profiles` rows of the line only;
- the `weight_m2` of the stored `area_samples` add up to the `area_m2` of the run area (relative error under 1e-6; weights rounded to 2 decimals would be off by about 1e-5);
- `run_area_review.csv` has one row, with an `osm_link` that starts with `https://www.openstreetmap.org/`, and the point of its `top_link` (`mlat`, `mlon`) lies higher on the plane than that of its `bottom_link`; its `avg_grade_pct` is that of `way_elevation`;
- the row and the samples of the line equal those of a second run without the run area.

A second one, `test_main_writes_a_stuck_area_and_a_level_one`: one run line and four run areas, one with a gap in the heights across it, one on level ground, and two with a path. (Without a run line `main` stops in `measure_lines`, because `hilbert_distance` fails on an empty frame; leave that function alone. With only one or two areas `straight_pct` would be over `PATH_STRAIGHT_MAX_PCT` and `main` would stop.) It asserts that the stuck area has the flag `path_straight`, `along_deg` in its rows of `area_samples`, a line of two points in `area_paths` and no row in `area_path_samples`, and that the level area has rows in `area_samples` and none in the two other layers.

- [ ] **Step 2: Run them and see them fail**

Run: `/opt/miniconda3/envs/coding-projects/bin/python -m pytest osm_data/tests/test_elevation.py -q`
Expected: FAIL on the new tests only

- [ ] **Step 3: Implement**

- `main`: after `measure_areas`, call `measure_run_areas` on the rows of `AREA_SAMPLE_KINDS`, merge each dict into its row, and append `extra_flags` to `flags`. After `write_output`, where `map_link` is added today, add `top_link` and `bottom_link` = `map_link(shapely.Point(...))` of the first and the last point of the path or the straight line, empty without either. Add `rise_m` there too, rounded to 3 decimals: it goes into the review file only, not into `way_elevation`. `write_output` also writes `area_paths`, with one row per run area that has a path or a straight line. Areas with neither (level ground) are left out, as `way_profiles` leaves out lines without heights, because the export to PostGIS fails on an empty geometry.
- `main`, after the table is built and before the return for `--report`: log a warning with the `osm_key` of every row of `AREA_SAMPLE_KINDS` that counts in `rising_pct`.
- **Gotcha:** `main` turns every column that is not in its list of text columns into numbers; `mapped_as` must be in that list or it becomes empty. A new column that is not in `ELEVATION_TABLE_COLUMNS` (or the leading `head` columns) is dropped without a message.
- `SampleWriter`: give it the name of the layer as an argument (`way_samples` by default), and use one more each for `area_samples` and `area_path_samples`. Angles, heights and metres are rounded to 2 decimals as today. `part`, `seq`, `dem_source` and `weight_m2` are left as they are (the weights of an area must add up to its area).
- `band_checks`: the `slope_*` bands must be there exactly where `slope_max_deg` is; the `along_*` bands exactly where `slope_max_deg` is for lines, and exactly where `path_length_m` is for areas. The rule that `along_over_X_pct` can't exceed `slope_over_X_pct` holds for lines (`mapped_as`) and for areas with the flag `path_straight` (one entry of the `;`-joined `flags`), so for every row but areas with a path.
- `self_checks(table, n_ways, along=None, area_check=None)`:
  - `mapped_as` must match `MAPPED_AS[layer]`, and every `run_area` row with heights must have `slope_max_deg`. Both run only inside the block that already guards `band_checks` (`if set(BAND_COLUMNS) <= set(table.columns)`), so the existing `test_self_checks`, whose table lacks these columns, stays as it is.
  - Limits of the area check: `median_gap_deg` at most `ALONG_CHECK_DEG`; `rising_pct` at most `PATH_RISING_MAX_PCT`; `straight_pct` at most `PATH_STRAIGHT_MAX_PCT`. The last two are shares because a single odd area must not stop the build; a mistake in the search moves many. Which areas rise is in the log, and both can be seen in `run_area_review.csv`.
  - A limit is tested only when its value is not None.
- `review_rows`: detail texts for `path_wide` ("wide area: along_* figures say little about the whole face; use slope_*"), `path_straight` ("the most downhill path gets stuck: whole area measured in the straight direction from top to bottom; on a wide face this can run across the slope, and along_* then reads far too gentle (near 0 at worst): use slope_*") and `few_pixels` ("only N height pixels in the area").
- `run_area_review.csv/.html`: one row per run area, whether flagged or not, with `flags`, `osm_key`, `kind` (`run_area`, or `run` for the closed lines below), `osm_link`, `map_link`, `top_link`, `bottom_link` (the two ends of its path or straight line), name, resort, `area_m2`, `dem_res_m`, `n_samples`, `slope_mean_deg`, `slope_p90_deg`, `avg_grade_pct`, `aspect_main`, `slope_over_20_pct`, `slope_over_30_pct`, `along_over_20_pct`, `along_over_30_pct`, `path_length_m`, `drop_m`, `ascent_m`, `rise_m`, `note`. The figures keep the decimals of `way_elevation`. `rise_m` is a rise along the outline. With a path it is the highest one on its ways out of dips (under 1 m), empty if none; humps crossed by single steps are not in it. With `path_straight` it is the one that stopped it (1 m or more), empty if it got stuck inside the area or if that ring of the outline has no lower point (7 today). After them one row per run line of one part that is a closed loop, with the `note` "closed line; may be an area without area=yes" (empty for run areas). Every row has every column, because `write_csv` takes its header from the first row. The page has the filters of `run_features_review.html`: one entry of `flags`, `kind`, and a text. Both files join the list that decides whether the output is up to date.

- [ ] **Step 4: Run all tests of the pipeline**

Run: `/opt/miniconda3/envs/coding-projects/bin/python -m pytest osm_data/tests -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add osm_data/elevation.py osm_data/tests/test_elevation.py
git commit -m "Store the steepness of run areas and whether a run is a line or an area"
```

### Task 4: Pass the columns on, and document

**Files:**
- Modify: `osm_data/run_features.py` (`read_runs`, `build_table`, `ELEVATION_COLUMNS`), `osm_data/load_database.py` (`TERRAIN_TABLES`, `LINE_ELEVATION`, `VIEW_PARTS`, `check_elevation_columns`, `load_terrain`), `difficulty_model/process_text.py`, `osm_data/README.md`, `difficulty_model/README.md`, `CLAUDE.md`
- Test: `osm_data/tests/test_run_features.py`, `osm_data/tests/test_load_database.py`, `difficulty_model/tests/test_build_dataset.py`

**Interfaces:**
- Consumes: the columns and the layer of Task 3.
- Produces: `run_features.mapped_as` (after `kind`), `path_length_m` (before `elevation_flags` and the bands; so also in `terrain.run_features` and `ski.run_features`); `p90_grade_pct` in `ski.runs`, `ski.run_routes` and `ski.lifts`; `mapped_as` in `ski.runs`, `ski.run_routes`, `ski.run_areas`, `ski.run_features`; `load_database.RUN_AREA_ELEVATION`; tables `terrain.area_samples`, `terrain.area_path_samples` and `terrain.area_paths`.

- [ ] **Step 1: Write the failing tests**

In `test_load_database.py`, replace the `run_areas` part of `test_line_views_carry_the_slope_bands` (only `resorts` still has no bands) and add:

```python
def test_run_area_view_carries_the_steepness():
    with_terrain, without = ld.views(True), ld.views(False)
    for col in ("slope_mean_deg", "slope_p90_deg", "p90_grade_pct", "descent_m", "path_length_m", *BAND_COLUMNS):
        assert f"e.{col}" in with_terrain["run_areas"] and f"NULL::float8 AS {col}" in without["run_areas"]
        assert f"e.{col}" not in with_terrain["resorts"]


def test_line_views_have_the_p90_grade_too():
    assert "e.p90_grade_pct" in ld.views(True)["runs"]          # so that runs and areas can be compared in the database


def test_run_views_say_line_or_area():
    for terrain in (True, False):           # known without any elevation data
        found = ld.views(terrain)
        assert "'line' AS mapped_as" in found["runs"] and "'line' AS mapped_as" in found["run_routes"]
        assert "'area' AS mapped_as" in found["run_areas"]


def test_missing_area_columns_stop_the_load(tmp_path):
    lines_only = list(ld.LINE_ELEVATION)
    with pytest.raises(SystemExit, match="path_length_m.*Run osm_data/elevation.py first"):
        ld.check_elevation_columns(elevation_gpkg(tmp_path / "old.gpkg", ["layer", "osm_key", *lines_only]))
```

The existing tests of `check_elevation_columns` build their complete table from `LINE_ELEVATION`; let them use the union with `RUN_AREA_ELEVATION`. In `test_run_features.py`: `mapped_as` and `path_length_m` are in `ELEVATION_COLUMNS`, whose last 17 entries stay the bands and `flags`; `build_table` puts `mapped_as` right after `kind` and nowhere else; an area row keeps its bands, `path_length_m` and `descent_m`. In `test_build_dataset.py`: the finished dataset has `mapped_as` = `line` in every row, and `mapped_as` is in no block of `model_config.BLOCKS`. For this give its helper `write_run_features` the values `mapped_as` = `line` and an empty `path_length_m`; it fills every other column of `ELEVATION_COLUMNS` with 1.0. `build_dataset.py` itself needs no change.

- [ ] **Step 2: Run them and see them fail**

Run: `/opt/miniconda3/envs/coding-projects/bin/python -m pytest osm_data/tests/test_load_database.py osm_data/tests/test_run_features.py difficulty_model/tests/test_build_dataset.py -q`
Expected: FAIL on the new tests

- [ ] **Step 3: Implement**

- `run_features.py`: `mapped_as` joins `ELEVATION_COLUMNS`, so the guard against old files covers it, but `build_table` writes it once, after `kind`. `path_length_m` joins it too, before the bands; only what is in that list is copied. The existing steepness columns need nothing: areas have rows there already.
- `path_length_m` is empty for run lines. `build_dataset.py` copies every column of `run_features`, so `difficulty_dataset.csv` and `difficulty_model_data.csv` get an empty column. It is in no block of `model_config.BLOCKS`, so no model uses it; say so in `difficulty_model/README.md`.
- `load_database.py`: `LINE_ELEVATION` gets `p90_grade_pct`. `RUN_AREA_ELEVATION` = `LINE_ELEVATION` without `heading_reversed`, plus `ele_mean` and `path_length_m`; `run_areas` uses it and `resorts` keeps `AREA_ELEVATION`. `mapped_as` is a constant in the select list of the three run views. `check_elevation_columns` checks both sets. `area_samples` and `area_path_samples` (`POINT`) and `area_paths` (`MULTILINESTRINGZ`) join `TERRAIN_TABLES`, with these indexes: `area_samples` (`layer`, `osm_key`, `seq`), `area_path_samples` (`layer`, `osm_key`, `part`, `seq`), `area_paths` (`layer`, `osm_key`), and one gist index on `geom` for each of the three; no geography index. (`area_samples` has no `part`: with the index of `way_samples` the load would stop.)
- `process_text.py`, no typed numbers in the texts:
  - Words for `flag:path_wide`, `flag:path_straight` and `flag:few_pixels`; how areas are measured and their path is found, with the settings.
  - `writes` and `review` of the elevation step get `out/run_area_review.html` and, after it, `out/run_area_review.csv` ("the same as a table" refers to the line before).
  - The check of the bands: those of the ground must be there for every way with a slope, those along the run for lines with a slope and for areas with a path. That a run is never steeper along its line than the ground holds for lines and for areas with `path_straight`. Add the area check.
  - "Steepness bands": shares of the length for lines; for run areas shares of the ground's area (slope) and of the path's length (along; with `path_straight` of the area too).
  - `CHECKED` gets the new md5 of `elevation.py`, `run_features.py` and `load_database.py` once their texts were read against the code.
- `osm_data/README.md`: the area recipe and the path, the new columns, layers and review file, the three flags, the views, and what `along_*` means for an area: the most downhill way, one of many on a wide area, or the straight direction when that way gets stuck; that it passes rises under 1 m along the outline, does not climb out of hollows, and crosses humps and ditches narrower than about two steps. Say of the straight direction: on a wide face the straight direction can run across the slope, and `along_*` then reads far too gentle (near 0 at worst); use `slope_*` there. Say too that an empty `path_length_m` on an area with heights means level ground, or a stuck area whose top and bottom have the same middle. Describe `rise_m` of the review file as Task 3 does. Remove the sentence that the bands are empty for run areas. `difficulty_model/README.md`: `mapped_as` in the dataset.
- `CLAUDE.md`: Status and Roadmap; `elevation.py` (area recipe, path, flags, checks; the gotchas that `along_*` of an area is about its path and `slope_*` about its ground, so the first can be larger, that both are weak on wide areas for judging how a run is skied, that on a wide face the straight direction of a `path_straight` area can run across the slope, so that `along_*` reads far too gentle (near 0 at worst) and `slope_*` is the one to use, and that the path picks the lower side of the outline anew at every point and passes only rises under `PATH_RISE_M` there, or it climbs past dips of any depth); `run_features.py`; `load_database.py`, with the gotcha that an older checkout can't load any more until the three new `terrain.area_*` tables are dropped (its swap stops and the live data stays); sizes and times under Environment; `docs/superpowers/plans/` now holds two plans.

- [ ] **Step 4: Run everything**

Run these at the same time, in separate shells:

```bash
/opt/miniconda3/envs/coding-projects/bin/python -m pytest osm_data/tests -q
```

```bash
/opt/miniconda3/envs/coding-projects/bin/python -m pytest difficulty_model/tests -q
```

```bash
ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/
```

Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add osm_data difficulty_model CLAUDE.md
git commit -m "Pass the steepness of run areas on to run_features and the database"
```

### Task 5: Rebuild the real data and prove that no line changed

**Files:** none in the repository, except measured times and counts in `CLAUDE.md` and `osm_data/README.md`.

This task overwrites the shared data and reloads the live database. The owner approved it on 2026-12-25, with the backup of Step 2 and the comparison of Step 4. **Stop and ask when Step 4 or 5 finds a difference.** Run it outside the command sandbox, with the conda env activated (so that `PROJ_NETWORK=ON`). `<data>` is `/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data`.

- [ ] **Step 1: Check the start condition, and look before writing**

`candidates.json` has an empty list of `openings`, and there is no `model/test_predictions.csv`.

Going back (below) only works with the scripts that made the present data. Check that these are the ones of the last commit before Task 1, in a checkout of that commit, without its data:

```bash
/opt/miniconda3/envs/coding-projects/bin/python -B -c "
import sys, json, pathlib
sys.path[:0] = ['osm_data', 'difficulty_model']
import elevation, run_features, build_dataset, clean_dataset, train_models
d = pathlib.Path('/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data')
record = lambda f: json.loads((d / f).read_text())
for module, f in ((elevation, 'out/ski_elevation.json'), (run_features, 'out/run_features.json'),
                  (build_dataset, 'model/difficulty_dataset.json'), (clean_dataset, 'model/difficulty_cleaning.json')):
    print(f, module.rules_hash() == record(f)['rules_hash'])
print('data', train_models.sign_data(d / 'model/difficulty_model_data.csv') == record('model/candidates.json')['data_signature'])"
```

Expected: five times `True` (so today). **Do not run the scripts themselves for this check:** without `--report` they rebuild whatever is not up to date. If one is `False`, find the commit that made the data and note that one in Step 2, or stop and ask the owner.

Then run `python osm_data/elevation.py --data-dir "<data>" --report`. Expected:
- no `SELF-CHECK FAILED`, and `along_slope_check` as in today's manifest (n 1,584,333, median 0.349);
- `area_check` with a median gap under 1°, `rising_pct` 0, `straight_pct` about 12 and `passed` about 219;
- about 468 `path_wide`, 247 `path_straight` and 28 `few_pixels`; `steep` about 842 in all (748 today plus about 94 areas, because the report counts all kinds together); band means of areas near those under "Measured facts".

- [ ] **Step 2: Back up, file times included**

Every later script recognises its inputs by path, size and time of last change, so a plain `cp` is not a backup. `-p` keeps the times; `-c` makes the copies take no space until a file changes (about 4.5 GB then).

```bash
cd "<data>" && mkdir backup_pre_areas && cp -cp out/ski_elevation.* out/run_features* out/elevation_review.* out/feature_ids_review.* backup_pre_areas/ && cp -cpR model backup_pre_areas/model
```

Note the commit that the present data was made with (checked in Step 1).

- [ ] **Step 3: Rebuild the two files**

`elevation.py`, then `run_features.py`, each with `--data-dir "<data>"`. Note times and sizes. **Do not load the database yet.**

- [ ] **Step 4: Compare with the backup**

With a script in the scratchpad. Expected: no difference in any of these (missing equals missing):
- `way_elevation` and `run_features`: every row that is not a `run_area`, in all old columns. For run areas, the old columns that had a value.
- `way_samples`: the same 16,896,977 rows with the same values in the same order (compare in blocks of a million rows).
- `way_profiles`: the same rows (`layer`, `osm_key`, `kind`) with identical geometry, heights included (compare the WKB).
- `run_feature_links`: the same rows and values, for run areas too.

The flags of run areas may only gain `steep` (about 94 areas), `path_wide`, `path_straight` and `few_pixels`. Any other difference: go back (below) and find the cause.

- [ ] **Step 5: Bring the model's files up to date, then the database**

`build_dataset.py`, then `clean_dataset.py`. Both work with the database as it is, because they need only the permanent ids. Then compare:

```bash
cd difficulty_model && /opt/miniconda3/envs/coding-projects/bin/python -c "
import json, pathlib, train_models as tm
d = pathlib.Path('/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data/model')
print(tm.sign_data(d / 'difficulty_model_data.csv') == json.loads((d / 'candidates.json').read_text())['data_signature'])"
```

Expected: `True`. If it is `False`, a run line changed: go back (below) and find the cause.

Only after `True`: `load_database.py`.

Leave the pages alone here, and run neither `train_models.py` nor `evaluate_models.py`. The pages would say "Results of another dataset", because the dataset file is new although its modeled runs are the same. They are built again after the new training.

**Going back.** A restore needs the old code too, because the records hold hashes of the scripts.
1. Check out the commit noted in Step 2 (`git switch --detach <commit>`).
2. Move the new files aside and copy the old ones back with their times. Copying over the new `model/` would leave new files behind. The rejected files stay in `rejected_areas_<time>/`, so that the cause can be looked for in them. `find` is used because `run_area_review.*` may not exist if `elevation.py` stopped early.

   ```bash
   cd "<data>" && new="rejected_areas_$(date +%Y%m%d_%H%M%S)" && mkdir -p "$new/out" \
     && find out -maxdepth 1 \( -name 'ski_elevation.*' -o -name 'run_features*' -o -name 'elevation_review.*' -o -name 'run_area_review.*' -o -name 'feature_ids_review.*' \) -exec mv {} "$new/out/" \; \
     && mv model "$new/" && cp -cp backup_pre_areas/*.* out/ && cp -cpR backup_pre_areas/model model
   ```
3. Only if the new load already ran: ask the owner, then `DROP TABLE IF EXISTS terrain.area_samples, terrain.area_path_samples, terrain.area_paths;` in the database `skiing`, and run the old `load_database.py`. The old loader does not know these tables and can't replace the schema `terrain` while they are there; the new loader refuses the old file.
4. Check, writing nothing, with `elevation.file_signature`: `out/ski_elevation.gpkg` equals `elevation` in `out/run_features.json`; `ski_elevation.gpkg` and `run_features.gpkg` equal the `inputs` of `model/difficulty_dataset.json`; `model/difficulty_model_data.csv` equals the `inputs` of `model/development.json`.

- [ ] **Step 6: Check the areas against the map**

- Repeat the one-line comparison by the recipe under "The method for areas", point 3, in a scratch script. Expected: 500-570 areas and a mean absolute difference of 4.8-6.0 points in `along_over_20_pct`. Repeat the comparison with all lines too: about 542 narrow and 60 wide areas, with errors near 3.9 and 14.7 points. Both check the finished code against the figures of this plan. They say nothing about the accuracy on areas without lines.
- Open ten areas from `run_area_review.html` on openstreetmap.org: two narrow, two bent, two wide faces, two on 30 m data, two with a hole or several parts. Path or line must start near the top and end near the bottom (`top_link`, `bottom_link`). Look at the same ten in `area_paths` (in QGIS, for example): a path must stay inside the outline to within a cell and be free of loops (in about 9 areas it goes back a little along the outline to pass a dip); a straight line may leave it.
- `SELECT mapped_as, count(*), count(slope_p90_deg) FROM ski.run_features GROUP BY 1;` Expected: `line` 30,776 and `area` 2,133, with no missing `slope_p90_deg`.

- [ ] **Step 7: Record and commit**

Put the measured times, sizes and counts into `CLAUDE.md` and `osm_data/README.md`, and commit. `backup_pre_areas/` stays until the plan for the dataset is done; then tell the owner that it and any `rejected_areas_*/` can be deleted.

```bash
git add CLAUDE.md osm_data/README.md
git commit -m "Record the first run with steepness for run areas"
```
