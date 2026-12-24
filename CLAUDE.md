# Skiing App

## Purpose
An **iOS app that helps skiers find useful information about the mountain they're on**:
- turn-by-turn directions around the mountain,
- slope (run) recommendations,
- current slope conditions,
- and more as the product grows.

Planned order of work:
1. **Dataset of ski runs and resorts** (in progress): built from OpenStreetMap for the US and Canada, plus elevation for every ski way from free USGS/NRCan/LidarBC/DOGAMI elevation models.
2. **Personalized run ratings and recommendations**: score runs for each skier (ability, preferences, terrain such as glades or groomed).
3. **Localized run condition information**: current conditions per run.
4. The iOS app itself. No app code exists yet.

Keep the dataset work in mind as the foundation: later stages (ratings, routing, conditions) will consume the cleaned runs, lifts and nature layers and their elevation, so output schemas matter.

## Keeping this file current (required)
This file must stay accurate. **Before finishing any task that changes the repo, update CLAUDE.md in the same change** if it affects anything below: scripts, CLI flags, output files or schemas, rules, tooling, CI, conventions, or project status/roadmap.
- Edit the relevant section; don't append changelog-style notes.
- Move finished roadmap items to "Status" and add new work to "Roadmap".
- When a script gains a new cleaning step, document it under "Data pipeline" and in `osm_data/README.md`.
- `scripts/check_claude_md.sh` is a Stop-hook script that reminds Claude once per turn when files changed but CLAUDE.md didn't. It must be registered as a `Stop` command hook in `.claude/settings.json` (`"$CLAUDE_PROJECT_DIR"/scripts/check_claude_md.sh`); if that entry is missing, add it. If nothing here needs changing, say so and move on.
- Facts derivable from code (every function name) don't belong here; record what is non-obvious: purpose, decisions, gotchas, how to run things.

## Status
- Done: download Geofabrik US + Canada OSM extracts and keep them current; extract downhill runs; extract all features within 10 mi of any run; first cleaning pass (`clean_features.py`) keeping ski and nature features; second cleaning pass (`merge_features.py`) joining features split across several OSM objects; elevation for every ski way (`download_dem.py` fetches free 1 m–30 m DEMs around ski ways, `elevation.py` measures profiles, drops, grades, plus terrain slope, aspect and downhill heading at every 1 m sample of runs and lifts, and steepness bands: the share of each run's length at 10-20, 20-30, ... degrees, for the ground's slope and along the run); per-run feature coverage (`run_features.py`: share of each downhill run inside and near forest, rock, grassland, glacier, water, cliffs, lifts, other runs, ... plus its elevation figures). `ski_nature_merged.gpkg`, `ski_elevation.gpkg` and `run_features.gpkg` are the current hand-off datasets for later stages; all three are loaded into a local PostGIS database (`load_database.py`), where every run and lift has a permanent `feature_id` (`feature_ids.py`, schema `registry`).
- Roadmap: permanent `feature_id`s for run areas and run routes (`ski.run_features` has NULL ids for them today), slope and aspect *around* runs, not just on them (rasters over the 300 m DEM buffer, for glades/off-piste and run areas), slope/aspect for nordic pistes and other routes (excluded today to save ~21 M samples), elevation for nature features (streams, forests; would need 10 m/30 m data, too large at 1 m), free lidar for the resorts still on coarse data (Alberta has none openly licensed today; recheck LidarBC coverage as new projects land).
- In progress: run difficulty/rating model (`difficulty_model/`): the scripts that build the modeling dataset, clean it and split it into development and test runs, train and choose the models, and score them on the test runs are written (the training has only had trial runs on the real data; the test sets have not been opened). Further analyses of the test results and the dashboard come next.
- Not started: personalization, conditions data, routing, iOS app.

## Repository layout
```
README.md                      one-line title ("# skiing")
CLAUDE.md                      this file
osm_data/                      OSM data pipeline
  README.md                    detailed user docs for the pipeline (keep in sync)
  common.py                    shared helpers
  download_osm.py              download/update Geofabrik extracts
  filter_near_runs.py          runs + 10-mile zone + features near runs
  clean_features.py            keep only ski and nature features
  merge_features.py            join features split across several OSM objects
  download_dem.py              fetch free DEM cells around every ski way
  elevation.py                 elevation profile, drop, grades, steepness bands per ski way
  run_features.py              per run: % inside / near each feature type, plus elevation
  load_database.py             load the merged data + elevation into local PostGIS
  feature_ids.py               permanent ids for runs and lifts (registry schema)
  check_outputs.py             sanity checks on filter output
  tests/                       pytest suite (merge_features, download_dem, elevation, feature_ids, run_features, load_database)
  osmconf.ini                  GDAL OSM driver config (project copy)
  data/                        GIT-IGNORED; multi-GB inputs and outputs (modeling outputs go in data/model/)
difficulty_model/              run difficulty model (roadmap stage 2), being built
  README.md                    user docs: purpose, run order (keep in sync)
  model_config.py              every setting: seeds, target classes, predictor lists, limits, config_hash()
  sample_features.py           per-run steepness figures from its way_samples, weighted by length (no file access)
  run_groups.py                groups of runs within 2 km or of one resort, and each run compared with its group (no file access)
  build_dataset.py             GeoPackages -> data/model/difficulty_dataset.csv: every run line with its rating and candidate predictors
  clean_dataset.py             difficulty_dataset.csv -> difficulty_model_data.csv: cleaning rules, flags, test sets, cross-validation folds
  model_metrics.py             every metric of the models (all_metrics, HEADLINE_METRICS), tables, curves, bootstrap over whole groups (no file access)
  ordinal_models.py            the models: three baselines and six families as scikit-learn pipelines (build_model); fit them with fit_model, which hands on the groups for early stopping (no file access)
  variable_analysis.py         describes each candidate predictor against the rating (bins, information value, accuracy ratio) and drops weak or repeated ones: selection_funnel gives the predictor lists of feature_spec.json and a log with the reasons; for linear models the strongest variable is never dropped for its VIF, the others give way (no file access)
  train_models.py              difficulty_model_data.csv -> candidates.json (three frozen candidates), models/*.joblib, development.json and more: chooses predictors, tunes the families, picks the candidates, on `dev` rows only
  evaluate_models.py           candidates.json + models/*.joblib -> test_predictions.csv, metrics.json and more: scores the frozen candidates on the two test sets once (--final-test), with intervals and comparisons
  tests/                       pytest suite (model_config, sample_features, run_groups, build_dataset, clean_dataset, model_metrics, ordinal_models, variable_analysis, train_models, evaluate_models); conftest.py holds the made-up dataset, predictor lists and candidates the tests share, and `quick_model_dir`, a data folder on which train_models.py and evaluate_models.py have run once with --quick
scripts/check_claude_md.sh     Stop-hook helper (CLAUDE.md freshness reminder)
.github/workflows/             ci.yml, claude.yml, claude-code-review.yml
.claude/settings.json          project hooks (Stop hook for CLAUDE.md freshness)
.claude/settings.local.json    local permissions (not shared)
```

## Environment
- Python from the `coding-projects` conda env: geopandas, shapely, pyogrio, numpy, pyosmium (for `pyosmium-up-to-date` and relation member lists), scipy and rapidfuzz (`merge_features.py`), rasterio, pystac-client and exactextract (elevation steps), pandas, scikit-learn, xgboost, statsmodels, joblib, plotly and jinja2 (`difficulty_model/`), pytest. Install from conda-forge only: `conda install -n coding-projects --override-channels -c conda-forge --freeze-installed <pkg>`; mixing in `defaults` makes the solver hang for an hour.
- **PROJ gotcha:** activating the conda env sets `PROJ_NETWORK=ON` (PROJ then fetches its datum grids from `cdn.proj.org`); calling the env's Python by its path leaves it off, and the two give different heights on USGS data. Measured on 360 runs against the stored `ski_elevation.gpkg`: off, 71 runs differ, by up to 0.29 m; on, all are identical. Every real run of `elevation.py` must have `PROJ_NETWORK=ON` with `cdn.proj.org` reachable. Never set it where that host is blocked, as in Claude's sandbox: the transforms then return `inf`.
- CLI tools: `osmium-tool` (`brew install osmium-tool`), GDAL (`ogr2ogr`), `curl`.
- Database: Homebrew `postgresql@18` + `postgis`, running as a `brew services` service on localhost:5432 (trust auth, database `skiing`, data under `/opt/homebrew/var/postgresql@18`). Claude's command sandbox may block the connection.
- Scripts import `common` directly, so run them as `python osm_data/<script>.py` (script dir is on `sys.path`). Modules in `difficulty_model/` import each other the same way and put `osm_data/` on `sys.path` to use its helpers, so module and test file names must be unique across the two folders.
- **Data directory**: keep real data in the main checkout, not a git worktree, so worktree cleanup doesn't delete it:
  `/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data`. Always pass `--data-dir` explicitly when working from a worktree (default is `osm_data/data` beside the script). Its `backup_pre_bands/` (4.5 GB) holds `ski_elevation.*`, `run_features.*` and their review files from before the steepness bands; it can be deleted once the branch `claude/run-difficulty-model` is merged.
- Disk: ~32 GB kept, ~55 GB peak while filtering (72 GB with `--keep-work`). First download ~19 GB. DEM cells in `data/dem/` add 10.4 GB (23,114 cells; first download ~2 h 15 min, mostly slow USGS catalog queries and 1 h 45 min of range reads; LidarBC + DOGAMI added 23 min); `ski_elevation.gpkg` ~4.4 GB (3.5 GB of it `way_samples`, 16.9 M points; `elevation.py` takes ~14 min, ~2.3 GB RAM); `run_features.py` takes ~4 min, ~0.9 GB RAM, writes `run_features.gpkg` 31 MB + ~40 MB review files; the database grows to ~9.4 GB (`terrain.way_samples` ~6 GB with indexes; a load takes ~10 min).
- Network hosts the elevation steps use: `tnmaccess.nationalmap.gov` (USGS catalog, often slow with 504s; requests retry), `prd-tnm.s3.amazonaws.com` (USGS COGs), `datacube.services.geo.ca` (NRCan STAC), `canelevation-dem.s3.ca-central-1.amazonaws.com` (NRCan COGs), `nrs.objectstore.gov.bc.ca` (LidarBC tile index and DEM tiles), `gis.dogami.oregon.gov` (DOGAMI image service), `cdn.proj.org` (PROJ grids). Scripts writing to the main checkout's data dir run outside Claude's sandbox.

## Data pipeline (`osm_data/`)
Data flow:
```
Geofabrik us + canada .osm.pbf  --download_osm.py-->  data/raw/
data/raw  --filter_near_runs.py-->  data/out/{runs.*, zone_10mi.gpkg, near_runs.osm.pbf, features_near_runs.gpkg, manifest.json}
features_near_runs.gpkg  --clean_features.py-->  data/out/{ski_nature.gpkg, ski_nature.json}
ski_nature.gpkg + near_runs.osm.pbf  --merge_features.py-->  data/out/{ski_nature_merged.gpkg, ski_nature_merged.json, merge_*.csv, merge_review.html}
ski_nature_merged.gpkg + USGS/NRCan/LidarBC COGs + DOGAMI image service  --download_dem.py-->  data/dem/{need_area.gpkg, <source>/<file>/x*_y*.tif, dem_index.gpkg, catalog.json, lidarbc_index.gpkg, manifest.json}, data/out/dem_coverage.csv
ski_nature_merged.gpkg + dem/  --elevation.py-->  data/out/{ski_elevation.gpkg, ski_elevation.json, elevation_review.csv, elevation_review.html}
ski_nature_merged.gpkg + ski_elevation.gpkg  --run_features.py-->  data/out/{run_features.gpkg, run_features.json, run_features_review.csv, run_features_review.html}
ski_nature_merged.gpkg + ski_elevation.gpkg + dem_index.gpkg + run_features.gpkg  --load_database.py (+ feature_ids.py)-->  PostGIS database "skiing" (schemas osm, terrain, ski, registry) + data/out/feature_ids_review.{csv,html}
data/out  --check_outputs.py-->  PASS/FAIL report (filter outputs only)
ski_nature_merged.gpkg + ski_elevation.gpkg + run_features.gpkg (+ registry in PostGIS)  --difficulty_model/build_dataset.py-->  data/model/{difficulty_dataset.csv, difficulty_dataset.json, run_sample_features.csv, run_sample_features.json}
difficulty_dataset.csv + ski_nature_merged.gpkg  --difficulty_model/clean_dataset.py-->  data/model/{difficulty_model_data.csv, difficulty_cleaning.json, difficulty_cleaning_review.csv, difficulty_cleaning_review.html}
difficulty_model_data.csv + difficulty_cleaning.json  --difficulty_model/train_models.py-->  data/model/{feature_spec.json, variable_analysis.csv, binning.json, binning_base.json, correlation.csv, selection_log.csv, cv_results.csv, oof_predictions.csv, models/*.joblib, development.json, candidates.json} (with --quick: in data/model/quick/)
candidates.json + feature_spec.json + development.json + models/*.joblib + oof_predictions.csv + difficulty_model_data.csv  --difficulty_model/evaluate_models.py-->  data/model/{test_predictions.csv, predictions_all_runs.csv, bootstrap.csv, metrics.json} + an opening in candidates.json (with --quick: in data/model/quick/, no opening)
```
`osm_id` / `osm_way_id` is the only OSM id that is stable across files; `fid` is a row number within one GeoPackage. For anything that can't be regenerated (user data, history, app references) use the registry's `feature_id`, which survives reloads and OSM splits/merges/redraws. The elevation outputs key rows by `layer` + `osm_key` (`w<way id>` for lines and closed-way polygons, `r<relation id>` for relations; same form as `merged_ids`). `input_snapshot` (the OSM snapshot time) is copied into every manifest.

### `download_osm.py`
- Downloads `north-america/us` and `north-america/canada` from Geofabrik, verified against `.md5`, resumable via `.part` files.
- Later runs use `pyosmium-up-to-date` (daily diffs, ~15 MB/day) and fall back to a fresh download if too old.
- **Both regions must end at the same snapshot time** (`osmium merge` only dedupes border objects with matching versions); it re-refreshes the laggard once, then exits.
- Flags: `--data-dir`, `--regions`, `--no-update`, `--force`.
- Writes `raw/manifest.json` (files, snapshot, last action).

### `filter_near_runs.py`
- "Runs" = `nwr/piste:type=downhill`. Output: runs, 10-mile zone, and every OSM feature with any part within 10 mi.
- Implemented as a small make-like `Pipeline` of `Target`s: a target is fresh if its files exist and are newer than the raw data; temp targets are deleted once no reader needs them (`--keep-work` disables). Resumable after interruption.
- Steps: merged -> runs -> zones -> pass1 -> areas -> big_ids -> pass2 -> near -> raw_gpkg -> features -> runs_gpkg.
- Buffers each run in its local UTM zone (accurate distances continent-wide); exact zone plus a coarse zone (+1 mi margin, simplified) for pass 1.
- Pass 1 `osmium extract --strategy smart` keeps everything with a point in the coarse zone. Pass 2 finds large areas (national forests, states) overlapping the zone without a node inside, and fetches them complete with `osmium getid -r`.
- Final trim keeps only features intersecting the exact zone (tiled for speed).
- Changing `--miles`, `--margin-miles`, filters or `osmconf.ini` requires `--force` (settings are compared against `manifest.json`).
- Flags: `--data-dir`, `--input` (single file, for testing), `--miles`, `--margin-miles`, `--force`, `--keep-work`.

### `clean_features.py`
- Reads `features_near_runs.gpkg` (never modified), writes `ski_nature.gpkg` (same layers/columns) and `ski_nature.json` (rules hash, per-layer and per-rule counts, clearcut stats).
- Keep rules are SQL built in `general_rules()`; a feature is kept if any matches: natural (not water bodies), piste, lifts, ski_areas, ski_access, ski_pois, ski_tags, ski_trails, cutlines, vegetation, waterways (lines/points only). Route relations are judged only by `ski_routes`. See `osm_data/README.md` for the full rule descriptions.
- Clearcuts are not forest: clearcut shapes are cut out of overlapping forest polygons (re-appended with new fids; `osm_id`/`osm_way_id` still identify them).
- Rebuilds only if the input is newer or the rules hash changed. `--report` prints per-rule match counts without writing; `--force` rebuilds.
- Gotchas: `other_tags` is single-quoted pseudo-JSON (needs SQLite 3.42+ JSON5); the `Layer.tag()` helper does a cheap `LIKE` before `json_extract`. GDAL turns `:` into `_` in column names (`piste:type` -> `piste_type`). `TEXT_KEYS` are excluded from the "tag says ski" rule so street names don't match.

### `merge_features.py`
- Reads `ski_nature.gpkg` plus `near_runs.osm.pbf` (relation member lists, which GeoPackages don't keep); neither is modified. Writes `ski_nature_merged.gpkg` (same layers/columns), `ski_nature_merged.json`, and the review outputs `merge_groups.csv` (after), `merge_pieces.csv` (before), `merge_near_misses.csv` (touching pairs not merged, and why) and `merge_review.html`.
- Merges only when **name + location + kind** all match: normalized names with small misspellings allowed (rapidfuzz OSA distance) but qualifier words (upper/lower, compass points, numbers, roman numerals) must agree; lines meet end-to-end within 15 m, polygons within 5 m; same kind of feature (wood = forest, grass = meadow = grassland, stream/river/flowline together; lifts need the same `aerialway` and meet end to end; side-by-side twin lifts stay apart).
- Relations: an unnamed way in exactly one named route/waterway relation inherits its name; a relation whose `lines` ways all carry its name is absorbed into them. Waterfalls stay separate.
- Attributes: hardest `piste:difficulty` wins, multi-value tags are combined, `gladed`/`lit`/`piste:snowmaking` are yes if any piece says yes, other conflicts go to the longest/largest piece. All recorded in `merge_conflicts`.
- New columns (all layers except `points`): `merge_group` (joins to `merge_groups.csv`), `merged_ids` (`w123;w456;r789`, representative first; the row keeps that piece's `osm_id`), `merged_count`, `merge_match`, `merge_conflicts`. Untouched rows keep their `ski_nature.gpkg` fid.
- Gotchas: the `lines` layer can now hold MultiLineStrings. Distances and lengths are geodesic (WGS84), not projected. Points and run areas vs run lines are never merged. Self-checks (lengths, areas, row counts, re-matching finds nothing) stop the script before writing if they fail.
- Rebuilds if an input is newer, a review file is missing, or the rules hash changed (it includes the script's own md5, so any edit to the script triggers a rebuild). Flags: `--data-dir`, `--force`, `--report` (prints what would merge, writes nothing).
- Tests: `python -m pytest osm_data/tests`.

### `download_dem.py`
- Ski ways = rows with `piste_type`, `aerialway` or `landuse=winter_sports` (lines, multilinestrings, multipolygons); `read_ski_ways`, `osm_key` and `way_kind` here are shared with `elevation.py`. Need area = ways + 300 m (downhill runs, run areas, run routes, lifts: room for later slope/aspect) or 30 m (other ski ways, resort outlines); about 5,700 km².
- Sources in priority order (`SOURCES`): USGS S1M 1 m, USGS 1 m projects, HRDEM 1 m, HRDEM 2 m, LidarBC 1 m (`lidarbc-1m`), DOGAMI 3 ft (`dogami-1m`), USGS Alaska 5 m IfSAR, USGS 1/3″ (~10 m), MRDEM-30. All free bare-earth DTMs. Catalogs: USGS TNM Access API, NRCan STAC (`dtm` asset), the LidarBC tile index shapefile, the DOGAMI image service's raster catalog. Within a source, newest file first.
- LidarBC: tile index = `index/update_<date>/lidar_dem_index_*.shp` in the public bucket `nrs.objectstore.gov.bc.ca/gdwuts` (newest dated folder; date separators vary). Its .dbf is ~300 MB, so it is downloaded once and kept slim as `dem/lidarbc_index.gpkg` (`--refresh` re-downloads); querying it remotely takes ~45 s per box. Only `open = 1` tiles (OGL-BC) and spacing ≤ 2 m (blank spacing kept). Tiles are tiled GeoTIFFs with overviews in UTM, read by range like the COGs. Datum CGVD2013 (provincial DEM spec).
- DOGAMI: no COG tiles (only 60,000 ft zip downloads), so `ImageService` makes the statewide `DIGITAL_TERRAIN_MODEL_MOSAIC` ImageServer look like a rasterio dataset: each cell is one `exportImage` on the service's own 3 ft grid (EPSG:6557, feet), nearest neighbour, `noData=-9999`; heights are converted ft → m (`Source.z_factor`) and cells stay in EPSG:6557 (`pixel_size_m` honours CRS units). The whole service is one catalog item; query cells' project outlines are unioned (`Catalog.items`). Its "ETag" is the newest project year. No formal licence is stated (free public data; credit DOGAMI / Oregon Lidar Consortium). The service sometimes drops a connection; requests retry.
- Alberta: no free, openly licensed lidar DEM (ABMI's 1 m DEM is non-commercial only; provincial lidar is sold through AltaLIS; nothing published for Banff National Park), so Alberta resorts stay on MRDEM-30.
- Fetches 2048-px cells (+1 px overlap) only where no better file has valid data yet (`Remaining`, a 0.1° grid of the uncovered area). Cells keep the source CRS/grid (never resampled), NaN = no data. Valid-data outlines are traced on all-valid 16 m blocks (conservative).
- Cells are masked: pixels more than 40 m outside the area a cell was fetched for are NaN (compresses to nothing), so disk follows the need area. Cell files are named by window (`x<col>_y<row>_<w>x<h>.tif`); a changed need area (manifest `need_hash`) refetches all cells.
- Catalogs are asked lazily: each source only about the 1° cells that better sources left uncovered.
- Gotchas: TNM is slow and often returns 504 (retries with backoff). TNM lists 1/3″ tiles only as dated copies under `historical/`, so `usgs-13` skips TNM and addresses `13/TIFF/current/<n..w...>/USGS_13_<name>.tif` directly (missing tiles 404 and are skipped). TNM labels Alaska GeoTIFFs "ArcGrid", so that source queries without `prodFormats`; others keep `prodFormats=GeoTIFF` (much faster). HRDEM/MRDEM items are 500 km tiles / one national file: never download whole files. Vertical datums differ (NAVD88 vs CGVD2013) and are not converted. Valid outlines fall back to pixel outlines when no 16 m block is fully valid, because GDAL's PGDUMP COPY writer fails on null geometries.
- Coverage (2026-11-29, `dem_coverage.csv`, which also counts area outlines; 83% of lines alone): 84% of ski-way length on 1 m data, 13% on 30 m, 0.7% on 10 m, 2% on 5 m. Oregon resorts ~99% 1 m (DOGAMI); Red Mountain, Apex, Silver Star 100% 1 m and Big White 37% (LidarBC). Still 30 m for lack of openly licensed lidar: Whistler Blackcomb, Mt Seymour (LidarBC has only valley floodplain tiles there, though the index lists whole 1:20k sheets), Sun Peaks (its 2019 project is `open = 0`), Mount Washington, all Alberta resorts. HRDEM 2 m outranks LidarBC per the source order; only ~11 km² of BC is affected.
- Review output: `out/dem_coverage.csv` (per resort, share of ski-way length at each resolution). Rebuilds when the merged GeoPackage is newer or settings/script changed; cells on disk are reused, stale ones deleted. Flags: `--data-dir`, `--buffer-m`, `--narrow-buffer-m`, `--sources`, `--report` (overviews only, approximate coverage, no downloads), `--refresh` (re-query catalogs, re-check ETags), `--force`.

### `elevation.py`
- Reads `ski_nature_merged.gpkg` + `dem/dem_index.gpkg`; writes `out/ski_elevation.gpkg` (`way_elevation`: one row per ski way, no geometry; `way_profiles`: 3D MultiLineStrings; `way_samples`: one point per profile sample of runs, run routes and lifts, with terrain slope/aspect), `ski_elevation.json` (includes the merged GeoPackage's path/size/mtime, checked by `load_database.py`), and review files `elevation_review.csv/.html` (one row per flag, with OSM links and profiles).
- Lines: densified in local UTM to the finest DEM pixel they cross, bilinear sampling per point from the best cell with data (`Dem.sample`). Polygons: exactextract min/max/mean, each part on its best cell. Lengths are geodesic. Ascent/descent use 1 m hysteresis on a 5 m resampled profile; grades over 20 m windows.
- Slope/aspect (`SAMPLE_KINDS` = run, run_route, lift): gradient from heights ±`SLOPE_HALF_M` (5 m, or ±1 pixel on coarser DEMs) east/west/north/south of each sample, through `Dem.sample` (so cell edges and source priority just work; cells overlap only 1 px, too little for a raster gradient). `aspect_deg`/`heading_deg` are from true north: the grid's convergence is measured per point by projecting a small true-north step, not looked up. `heading_deg` points downhill, decided for each part of a way on its own: the drawn direction unless that part ends higher than it starts (as lifts do). The parts of a merged way can be in any order, so one direction per way would count parts skied downhill as climbing (it moves `along_over_20_pct` by over 5 points on 20 of the 942 run lines of several parts). `heading_reversed` = 1 says that the way as a whole ends higher than it starts. `along_deg` + = dropping along the heading; `cross_deg` + = ground falls to the right of the heading. Samples are appended to the tmp GeoPackage batch by batch (`SampleWriter`) to keep memory flat. Self-check: on 1 m data the gradient's along-way angle must match the profile's own grade (median gap < 2°).
- Steepness bands (`BAND_COLUMNS`, for `SAMPLE_KINDS`): sixteen columns, each a share in percent of the way's length with a known slope. `slope_10_20_pct`, `slope_20_30_pct`, `slope_30_40_pct`, `slope_40_50_pct`, `slope_50_90_pct`, `slope_over_20_pct`, `slope_over_30_pct`, `slope_over_40_pct` use the ground's slope (`slope_deg`); the same eight named `along_*` use the signed `along_deg`, so stretches that climb or drop at under 10° are in no band but still count in the total. Bands are `[lo, hi)` (the last includes 90); "over X" = X or more = the sum of its bands; there is no 0-10 column. Weighted by length (`sample_weights`: half the step to each neighbour), unlike `slope_mean_deg`/`slope_p90_deg`, which count every sample once. NULL without slope samples and for polygons. On 10/30 m data short steep pitches are smoothed away. Length-weighted means over all runs: `slope_over_20_pct` 30.1, `along_over_20_pct` 21.1; the manifest's `slope_band_mean_pct_runs` and `along_band_mean_pct_runs` count every run once, so they differ a little.
- Gotcha: a new `way_elevation` column must be registered in `ELEVATION_TABLE_COLUMNS` or it is dropped without a message. To get it into the later files, also add it to `ELEVATION_COLUMNS` in `run_features.py` and `LINE_ELEVATION` in `load_database.py` (columns in `BAND_COLUMNS` reach all three by themselves).
- A lift's profile is the ground under the cable, so `steep` and grades mean nothing for lifts (no `steep` flag on lifts); its end heights do.
- Flags: `uphill` (downhill run end ≥ 5 m above start), `lift_reversed`, `steep` (> 100%, not lifts), `coarse` (any 10/30 m data), `mixed_sources`, `mixed_datum`, `partial_data`, `no_data`. Also compares OSM `ele` tags on peaks/saddles/stations with the DEM (stats in the manifest, > 25 m listed). Flags don't change any feature.
- Self-checks before writing: one row per ski way, unique `layer` + `osm_key`, heightless ways flagged `no_data`, heights within −100..6,200 m; `band_checks`: shares in 0..100, bands exactly where there is a `slope_max_deg`, and, within 0.01 points (`BAND_TOLERANCE_PCT`; shares are stored rounded), "over" = the sum of its bands and `along_over_X_pct` <= `slope_over_X_pct`. Rebuilds if an input is newer or the rules hash (includes the script md5) changed. Flags: `--data-dir`, `--force`, `--report`.

### `run_features.py`
- For every downhill run (`run` lines and `run_route` relations, length-weighted; `run_area` polygons, area-weighted by exact overlay) the share **inside** and **near** each feature type: forest (tree rows/`natural=tree` nodes near only), scrub, grassland, rock, glacier, wetland, ski_area, terrain_park, cliff (`natural=cliff` areas; lines/nodes near only), water (`natural=water` areas, sparse because cleaning drops most water bodies; waterway lines near only) (inside + near); lift, other_run, road_path (near only); plus `unmapped_pct` (in no land-cover polygon; cliff and water areas count as covered). Every tag test goes through `tag_in`/`tag_has`: a value must equal one whole entry of a `;`- or `,`-separated list (spaces ignored, case kept, `instr` not `LIKE` so `_` is literal), so `wood;scrub` counts as forest and scrub but `woodland` matches nothing; `other_run` uses the same rule as `download_dem.is_downhill`. Type definitions are SQL conditions per layer in `TYPES`.
- **Definitions (calibrated on the data; see `osm_data/README.md`):** inside = more than `EDGE_M` 5 m inside the type's dissolved polygons (centerlines along treelines land 0-5 m either side of the mapped edge, so that band is noise); near = within `NEAR_M` 30 m of a feature of the type and not inside (median run-area width 34 m, so ~17 m from centerline to run edge, plus noise and margin; most out-of-forest samples are 5-25 m from the treeline). Per type inside + near <= 100; across types shares overlap. Lines are sampled every 2 m in local UTM, each sample weighted by its own stretch.
- Outputs: `run_features.gpkg` (`run_features`: one row per run, no geometry, keyed `layer` + `osm_key`, shares plus elevation columns copied from `way_elevation` with `flags` renamed `elevation_flags`; `run_feature_links`: run x type x OSM feature amounts in m or m²), `run_features.json` (input signatures, rules hash, mean shares, calibration histograms), review `run_features_review.csv/.html` (one row per run with largest shares, linked features and OSM links; flags `forest_not_gladed`, `gladed_little_forest`, `not_measured`). Changes no features.
- Batches = runs grouped by 0.1° cell of their centre; features read per batch with a raw SQL query on the GeoPackage R-tree (one query per layer, CASE columns mark each type/role), clipped 200 m around the batch. Line samples use shapely `STRtree` prepared `dwithin`/`contains` (fast even for huge forests). Run areas leave out their own polygon; `other_run` leaves out the run and lines lying within 5 m of it all along (duplicates, a route's own member ways); run lines compare only with run lines, run areas only with run areas.
- The sixteen steepness bands are copied with the other elevation columns (NULL for run areas). Stale-file guard: it stops with "Run osm_data/elevation.py first" when `way_elevation` lacks any column of `ELEVATION_COLUMNS`, i.e. was written by an older `elevation.py`.
- Self-checks before writing: one row per run, unique keys, shares in 0..100, inside + near <= 100, measured length/area within 1% of `way_elevation`. Stops if `ski_elevation.gpkg` was built from a different merged GeoPackage. Rebuilds if an input is newer or the rules hash (includes the script md5) changed. Flags: `--data-dir`, `--force`, `--report` (writes nothing), `--bbox` (with `--report` only).

### `load_database.py`
- Loads `ski_nature_merged.gpkg` into PostGIS: schema `osm` (one table per layer, same fids; `load_info`; `feature_ids` = this load's fid -> permanent id), schema `terrain` (`way_elevation`, `way_profiles`, `way_samples`, `dem_tiles` from the elevation outputs; `run_features`, `run_feature_links` from `run_features.gpkg`) and views in schema `ski` (`runs`, `run_areas`, `run_routes`, `lifts`, `resorts`, and `run_features` = `terrain.run_features` + `feature_id` when run features were loaded), which LEFT JOIN elevation columns from `terrain.way_elevation` on `layer` + `osm_key` (NULL columns when there is no elevation data, so the views keep one shape); `runs` and `lifts` also carry `feature_id`. Later stages should query these. View definitions (including which `aerialway` values count as lifts) are `VIEW_PARTS`/`views()`/`LIFT_TYPES` in the script.
- Without `ski_elevation.gpkg` it loads without terrain (warning); if `ski_elevation.json` says it was built from a different merged GeoPackage, it stops. `run_features.gpkg` is loaded only if `run_features.json` matches both the merged GeoPackage and `ski_elevation.gpkg`; otherwise it loads without it (warning) and `ski.run_features` doesn't exist.
- The sixteen steepness bands are in `ski.runs`, `ski.run_routes` and `ski.lifts` (`LINE_ELEVATION`) and in `ski.run_features`; `ski.run_areas` and `ski.resorts` have none. Stale-file guard: it stops with "Run osm_data/elevation.py first" when `way_elevation` lacks any column of `LINE_ELEVATION`; without the check the load would fail only at the swap, after staging every table.
- Changes no features. Between staging and the swap it calls `feature_ids.assign()`; the registry updates run inside the swap transaction, and `feature_ids_review.*` is written after, next to the input GeoPackage whatever `--dbname` is (so for a test load pass `--input` in another folder, or it overwrites the live database's review files).
- Builds in schemas `osm_new` and `terrain_new`, then swaps both in one transaction. No `CASCADE`: outside objects depending on `osm` tables or `ski` views make the swap fail by design. Put app/ratings tables in their own schema; fids are not permanent keys.
- Gotchas: conda GDAL has no live PostgreSQL driver, so `ogr2ogr -f PGDUMP` is piped into `psql`. `other_tags` is converted from JSON5 to `jsonb` with SQLite `json()` on export. Quote `"natural"` in SQL.
- Skips if the inputs' size/mtime (merged GeoPackage and elevation files) and the hash of `load_database.py` + `feature_ids.py` match `osm.load_info` (so any edit to either script triggers a reload).
- Flags: `--data-dir`, `--input`, `--dbname`, `--force`.

### `feature_ids.py`
- Permanent ids for runs and lifts, kept in schema `registry` (created idempotently by the loader, never dropped): `features` (id, kind, status active/retired/merged, name, detail, first/last snapshot, `merged_into`, `split_from`, `last_geom`), `feature_members` (OSM objects per id with first/last snapshot; NULL last = current), `match_log` (every decision of every load).
- Ids are the representative OSM id the feature first appeared with (`w4271938`), suffixed `-2`, `-3` if ever used before; never reused, never changed, so don't parse them as OSM ids.
- Matching per kind (runs never match lifts), first rule wins: exact member set -> overlap (shared members >= `MIN_OVERLAP` 50% of the larger member set; split: id to the piece sharing most, ties to the longer; join: the id sharing most) -> history (same 50% against the members the id had at any one earlier load, read from `match_log`; members it still has don't count; revives retired ids) -> name_shape (same name via `merge_features.compare_names`, same lift type, Hausdorff <= `SHAPE_MATCH_M` 30 m) -> new. Unmatched active ids are retired.
- Split/join lineage is recorded separately from keeping the id, from all shared members: `split_from` if >= 50% of the new feature's own members came from the old id; `merged` + `merged_into` if >= 50% of an unmatched old id's members are in one new feature. Don't filter weak pairs before this step, or saved data loses its trail.
- `match()` is pure (tested in `tests/test_feature_ids.py`); reading/writing is separate. A line that is both a lift and a run counts as a lift.
- Review output: `out/feature_ids_review.csv`/`.html`, every non-exact decision with OSM links before/after (first load: a sample only).
- `--report` (with `--data-dir`, `--input`, `--dbname`) prints what the next load would decide; writes nothing.

### `check_outputs.py`
- Checks: counts, known resorts have runs, zone covers runs, zone edge distance, sampled exactness, pass-2 areas present, state polygons, `osmium check-refs`.
- Exactness/pass-2 checks need `filter_near_runs.py --keep-work`. State-outline check fails on single-state extracts (expected).
- Exits non-zero on failure.

### `osmconf.ini`
Project copy of GDAL's OSM config: more closed-way polygon keys, ski and land-cover tags promoted to real columns (`piste:*`, `gladed`, `aerialway`, `leaf_type`, `landcover`, `surface`, `ele`, ...). Every layer has `piste_type`. Its md5 is part of the filter settings.

### `common.py`
`DEFAULT_DATA_DIR`, `OSMCONF`, logging, `require_tools`, `run` (logs then runs), `tmp_path`/`finish` (write to `tmp_<name>` then rename atomically), `snapshot_time`, JSON helpers, `human_size`, plus GeoPackage helpers shared by the cleaning scripts (`connect_ro` opens read-only, `fid_range`, `polygonal`).

### Output layers
`points`, `lines`, `multilinestrings`, `multipolygons`, `other_relations`; common tags as columns, the rest in `other_tags`. Every GeoPackage in the pipeline uses these five layers.

## Difficulty model (`difficulty_model/`)
Predicts a run's difficulty (0 easy, 1 intermediate, 2 advanced, 3 expert) from its terrain; the training labels are the OSM ratings. Purpose, rules table and run order are in `difficulty_model/README.md`. Read the CSVs with `model_config.read_table`. Every setting and threshold is in `model_config.py`; `config_hash()` covers all its constants. The scripts below skip when the recorded input signatures and rules hash match (they compare signatures, not file times), print their summary with `--report` (writes nothing), and take `--data-dir` and `--force`.

### `build_dataset.py`
- One row per downhill run line of `run_features.gpkg`: the rating as mapped (`difficulty_raw`), ids and links, all `run_features` columns, and the predictors of `model_config.BLOCKS` except block G. Judges nothing and changes no run, so it has no review output.
- Three `run_features` columns are renamed because a predictor takes their name: `n_samples` -> `n_coverage_samples` (`n_slope_samples` is a different count), `descent_m` -> `descent_drawn_m`, `gladed` -> `gladed_tag`.
- `group_id` = runs linked, directly or through others, by lying within 2 km of each other, or within 25 km when they carry the same resort name (`run_groups.py`; a group with over 5% of all runs is rebuilt with 1 km). Ids are numbered per build, so they are not permanent keys.
- The figures from `way_samples` are cached in `run_sample_features.csv`, remade only when `ski_elevation.gpkg` or the code measuring them changes. `feature_id` comes from the database; without it the column is empty (warning; run again with `--force`).
- Stops if `run_features.gpkg` was built from other versions of its inputs, or if the steepness bands worked out from the samples differ from the stored ones.
- Takes 50 s and 1.6 GB RAM on the first run (909 groups, the largest with 4.0% of the runs).

### `clean_dataset.py`
- Gives every run a `status`: `model`, `score_only` (unrated or `freeride`: gets a prediction, never fits or tests a model) or `dropped` (`drop_rule` names the first drop rule that matched). No row is removed. Rules R01-R20 are in `RULES` in the script and in the README. **No rule looks at a rating and the terrain together**: a rating that seems wrong for its run is never a reason to drop or change it (`test_no_rule_reads_label_and_features_together`).
- Drop rules apply to `score_only` runs too. R11 (mapped twice) looks at runs that lie along a longer run of their group and drops the shorter one only if it is the same feature: it has no name, or `merge_features.compare_names` says the names match. A shorter run with another name is kept, flagged `overlaps_longer_run` and listed in the review as "kept; flagged". Runs are compared from longest to shortest, only with longer runs that no rule (R11 included) dropped, so the longer run stays and an abandoned run doesn't take its replacement with it.
- Block G (the run beside its group) is worked out here, over the runs that are not dropped.
- Splits: `test` = fold 0 of a `GroupKFold` over whole groups (resorts never seen); `test_in` = 15% of the trails of the other groups (new trails at known resorts; a trail = runs of one group and name); the rest is `dev`, with `cv_fold_r1..r3` from three more group splits. Each split takes the first seed whose folds are alike in size and classes (limits in `model_config.py`); the seeds used are in `difficulty_cleaning.json`. **Model development may only use `dev` rows**; the two test sets are for one final evaluation.
- Review output: `difficulty_cleaning_review.csv/.html`, one row per run and rule (R01-R05, R07, R09-R11, R16, R20) with OSM links; the rules that only set a flag are counted in `difficulty_cleaning.json`, with the funnel (for R11 the dropped runs only; the kept ones are in `flag_counts`) and the dropped share per class.
- Stops if the merged GeoPackage is not the one `difficulty_dataset.csv` was built from, if `build_dataset.rules_hash()` has changed since (so after any edit of `model_config.py` run `build_dataset.py` first), if no seed gives a usable split (the counts per rule are printed first), or if a self-check fails (e.g. a group on both sides of a split, a predictor missing that must not be).
- Takes 13 s and 0.5 GB RAM. Result: 27,550 runs for modeling, 2,866 score-only, 313 dropped; `dev` 18,745, `test` 5,502, `test_in` 3,303.

### `train_models.py`
- Twelve stages, listed in the module docstring, on `dev` rows only. `load_training_rows` never hands out test rows; `sign_data` reads them only to take the file's md5. Stages 1-5 (`build_feature_spec`) make the lists linear (F1), linear_full (F2) and tree (F3-F6) of `feature_spec.json`; blocks F (OSM tags) and G (local context) join only when they lower the RPS by more than one SE, X1 and X2 never. Stages 6-12 (`develop`) tune, choose one setting per family and three candidates of different families, and fit those and the baselines B0-B2 on all `dev` rows.
- Repeat 1 of the folds serves everything up to the tuning; the leaderboard, every SE after it and the out-of-fold predictions use repeats 2 and 3, so settings are not judged on the folds that picked them.
- Stops when `difficulty_cleaning.json` was made with other rules than those of `clean_dataset.py` now (also with `--quick` and `--report`): after an edit of `model_config.py` run `build_dataset.py` and `clean_dataset.py` first.
- A setting that fails in any fold is out; a family without a setting left is logged and stays in the leaderboard with `valid` false and a `note`. The run stops (`stop_on_failed_fits`) when not one fit of a family succeeded, which points to a mistake (XGBoost reports a senseless setting like data that allow no fit), or when a baseline failed in a final fold. Read settings from the JSON in `params`, never from a table that mixes them (3 becomes 3.0, which XGBoost refuses).
- An ordered logit (F1, B1, B2) that does not converge counts as a failed fit; F2 that stops at `max_iter` is scored all the same. Both are on record: `not_converged` in `cv_results.csv` (1 or 0; empty if the fit raised an error), its count per family in the leaderboard, and `converged` per final fit in `development.json`. It is read from the fitted model (`has_converged`), because warnings can't be caught safely on threads.
- **The test lock:** `candidates.json` holds the frozen candidates and `openings`, the record of every look at the test sets. Once there is one, training again stops with an error; only when nothing but this script was edited does it warn and exit normally, with everything left as it is. `--refreeze` trains all the same and keeps the history. The lock is checked before the training and again before the files are written. So finish every edit of `model_config.py` and the other modules before the test sets are opened.
- Gates (each candidate beats the slope rule B1 by over 2 SE; accuracy at most 0.75, above that a leak is likely) are printed and stored in `development.json`; a failed one stops nothing.
- `--quick` is a smoke test with results in `data/model/quick/` and a lock of its own: a quarter of the settings, small models, one repeat, and part of the `dev` rows set aside as pretend test runs (`quick_standins`). Its results mean nothing. On the real data it takes 6 min 31 s and 1.4 GB RAM (13,156 development runs after the pretend test runs are set aside).
- Fits run on joblib threads (`--jobs`), each on one core; never on processes. Files are written only after all stages, `candidates.json` last. Models are pickles: load them with the library versions in `development.json`.
- Also `--refreeze`. timing: to be measured on the first real run.

### `evaluate_models.py`
- Scores the three frozen candidates and B0-B2 on both test sets, called `out` (split `test`) and `in` (split `test_in`) in every result. **Only `--final-test` scores anything**; without it the script says whether the results are current and what `--final-test` would do.
- `open_test` notes an opening in `candidates.json` before a test run is scored; one opening covers both sets. `test_predictions.csv` is written next, then `complete_opening` closes the entry, then come the analyses. An opening that was never completed is reused after a crash. While the last opening is a completed one of the current `candidates_md5`, later runs (changed code or settings, `--force`) work on from the stored predictions and open nothing.
- Stops when the modelled runs changed since the freeze, or when `candidates.json`, `feature_spec.json` and `development.json` are not from one training; without `--final-test` it says so too. A changed `model_config.py` stops it only while there are no stored predictions of the frozen candidates. After that a setting of the analyses may change: the results are worked out with the present settings (warning; `config_hash` in `metrics.json` differs from the one in `candidates.json`). Once the test sets were opened, the way out of a stop is to restore what was frozen; training again needs `--refreeze` and a second look.
- Select test runs by the column `test_set` (`load_runs` adds it), never by `split`: with `--quick` it marks the stand-ins of `quick_standins`, and the real test rows are not even in the table.
- `predictions_all_runs.csv`: development runs carry their out-of-fold prediction (`prediction_type` `oof`), test and score-only runs that of the final model (`final`); dropped runs are not in it.
- `metrics.json`: `overall`, `intervals`, `per_class`, `confusion`, `deciles`, `curves`, `paired`, `mcnemar`, `agreement`, `calibration`, each by test set, and `in_vs_out`; `notes` says what to know about some of them (`rps_skill` compares with the class shares of the test runs, so B0 is slightly under 0; McNemar's test ignores that runs of a resort are alike). `p_holm` in `paired` is corrected over all 21 rows of a test set (3 pairs x 7 metrics), so it is strict; `distinguishable` looks at the uncorrected interval.
- Intervals come from 1,000 draws of whole groups (`bootstrap.csv`), about 1.5 min for both sets; the two sets have different seeds (`BOOTSTRAP_SEEDS`) so that their difference can be taken draw by draw. More threads don't speed them up.
- `--report` prints the stored summary and never opens the test sets, not even with `--final-test`. `--quick` (after `train_models.py --quick`) is a smoke test in `data/model/quick/` with 50 draws and no lock. timing: to be measured on the first real run.

## Data-cleaning preferences (from the project owner)
- **Every cleaning step that changes or merges features must also write a review output** (CSV/HTML) listing OSM identifiers (way/relation ids with openstreetmap.org links, plus map links) before and after, so changes can be verified on the OSM website.
- Treat `natural=wood`, `landuse=forest` and tree landcover as the same kind of thing; likewise `landuse=grass`, `landuse=meadow` and `natural=grassland`.
- "The same feature" = same name (minor misspellings ignored) + touching or very close location. For ski runs, when pieces disagree on difficulty, the hardest wins.
- Run area polygons and run centerlines stay separate (not linked or merged).

## Conventions
- Scripts are re-runnable and idempotent: skip when output is newer than input; write via `tmp_` file then rename; clean intermediates.
- Docs live next to code: update `osm_data/README.md` or `difficulty_model/README.md` whenever behavior, flags or outputs change.
- Never commit data (`*.osm.pbf`, `osm_data/data/`, indexes) or credentials (`proxyinfo.txt`).
- Tests: `python -m pytest osm_data/tests difficulty_model/tests`. `osm_data/tests` (merge_features, download_dem, elevation, feature_ids matching, run_features inside/near on synthetic shapes; the elevation tests use synthetic tilted-plane GeoTIFFs from `tests/dem_fixtures.py`, no network; load_database: the columns of the `ski` views and the guards against old elevation files, without PostgreSQL); `difficulty_model/tests` (label clean-up, predictor allowlist, config hash, per-run steepness figures on synthetic samples, run groups and local context on synthetic coordinates, a whole dataset build on three tiny GeoPackages, the cleaning rules, duplicate runs and splits, a whole cleaning run on a made-up dataset, the metrics against scipy, scikit-learn and hand calculations, every model family, the predictor selection, cross-validation, the rules that choose models, the test lock, tuning, one whole `--quick` training and evaluation run on made-up data, and the opening of the test sets on made-up data, with crashes and changed files; no real data, no database). `check_outputs.py` validates the filter outputs; cleaning steps and id changes are checked by hand through their review files. Only the load into PostGIS itself has no automated tests.

## CI and GitHub
- Default branch on GitHub (`N0DuckingWay/skiing`): `main`; open PRs against it. The repo setting "Automatically delete head branches" is on, so a PR's source branch is deleted on GitHub when it merges (local branches and worktrees are not touched). `ci.yml` runs on pushes to `main` and on PRs, with a size gate for PRs (PRs touching one file and 50 or fewer changed lines, clean merges of `main`, and workflow-only PRs skip).
  - Lint: `ruff check --isolated --select E4,E9,F osm_data/ difficulty_model/` (syntax errors, import placement, pyflakes). Run the same locally before pushing.
  - Test: only `python -m compileall -q osm_data difficulty_model`. The pytest suites (`osm_data/tests`, `difficulty_model/tests`) are not run in CI yet; run them locally.
- `claude.yml`: responds to `@claude` mentions on issues and PRs. `claude-code-review.yml`: automated PR review.
