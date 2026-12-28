# OSM data: ski runs and everything within 10 miles

Two scripts turn free OpenStreetMap data for the US and Canada into:
- every downhill ski run;
- every OSM feature of any type (land cover, water, lifts, roads, buildings, boundaries, …) with any part within 10 miles of a run.

## Requirements
The local database also needs PostgreSQL and PostGIS (see "Local database"). The rest is already in the `coding-projects` conda env:
- **osmium-tool:** command-line tool for filtering raw OSM files (`brew install osmium-tool`).
- **GDAL:** converts map file formats; its `ogr2ogr` command writes the GeoPackage layers.
- **Python packages:** geopandas, shapely (2.1 or newer, because `elevation.py` uses `shapely.orient_polygons`), pyogrio; `merge_features.py` also uses pyosmium, scipy and rapidfuzz, and its tests use pytest.
- **Elevation steps:** `download_dem.py` and `elevation.py` also use rasterio, pystac-client and exactextract. Install them from conda-forge only (mixing in the `defaults` channel makes the solver take an hour): `conda install -n coding-projects --override-channels -c conda-forge --freeze-installed rasterio pystac-client exactextract`.

## Run it
Keep the data in the main checkout, not in a git worktree, so it survives worktree cleanup:

```bash
python osm_data/download_osm.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

```bash
python osm_data/filter_near_runs.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

**Keeping the data current:** run the same two commands again.
- The first download pulls ~19 GB.
- After that, `download_osm.py` applies Geofabrik's daily change files instead: about 15 MB per day of changes (~11 MB US, ~4 MB Canada).
- If a file is too old to update that way, the script downloads a fresh copy.
- `--no-update` only fetches missing files; `--force` downloads fresh copies.

**Safe to rerun:**
- The filter only rebuilds what's older than the downloaded data, so a rerun with no new data does nothing.
- If the filter is interrupted, rerunning picks up where it stopped.
- `--force` rebuilds everything.

**Temporary files are deleted as soon as they're no longer needed.** For example, the merged US + Canada file (~19 GB) is gone before the GeoPackage step starts. Pass `--keep-work` to keep them; `check_outputs.py` needs them for two of its checks.

## What you get (`<data-dir>/out/`)
| File | Contents |
|---|---|
| `features_near_runs.gpkg` | Every feature with any part within 10 mi of a run. Layers: `points`, `lines`, `multilinestrings`, `multipolygons`, `other_relations`. |
| `runs.gpkg` | Downhill runs only (`piste_type = 'downhill'`), same layers. |
| `zone_10mi.gpkg` | The 10-mile zone around all runs. |
| `runs.osm.pbf`, `near_runs.osm.pbf` | The same data in raw OSM format, for tools like pyosmium. `near_runs` reaches slightly past 10 mi. |
| `manifest.json` | OSM snapshot date, settings, and feature counts per layer. |

Columns:
- Common tags are real columns: `name`, `natural`, `landuse`, `piste_type`, `piste_difficulty`, `aerialway`, `leaf_type`, `ele`, …
- GDAL turns `:` into `_` in column names, so the OSM tag `piste:type` becomes the column `piste_type`.
- Every other tag is in `other_tags` as JSON.
- See `osmconf.ini` for the full list.

Read a layer with:

```python
import geopandas as gpd
woods = gpd.read_file("out/features_near_runs.gpkg", layer="multipolygons", where="natural = 'wood' OR landuse = 'forest'")
```

## Cleaning: keep only ski and nature features
`clean_features.py` is the first cleaning step. It copies `features_near_runs.gpkg` into `out/ski_nature.gpkg`, keeping only skiing and natural features. Buildings, roads, street furniture, boundaries and transit are dropped. The source file is not changed.

```bash
python osm_data/clean_features.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

| File | Contents |
|---|---|
| `ski_nature.gpkg` | Same layers and columns as `features_near_runs.gpkg`, only the kept features. |
| `ski_nature.json` | Input snapshot, a hash of the rules, and counts per layer and per rule. |

A feature is kept if any of these match. The rules are in `general_rules()` in the script.
- **natural:** any `natural=*` tag: woods, wetlands, glaciers, peaks, single trees, cliffs, ridges, …
  - Except water bodies: `natural=water/bay/strait/lake/pond` areas, and the points that label them, are dropped.
- **piste:** any `piste:*` tag.
- **lifts:**
  - Every `aerialway=*` value: chair lifts, gondolas, T-bars, rope tows, magic carpets, stations, pylons, and also zip lines and goods lifts.
  - Lifecycle keys such as `proposed:aerialway` and `abandoned:aerialway`.
  - `railway=funicular`.
- **ski areas:** `landuse=winter_sports`, `site=piste`, `sport=*ski*` (not water skiing), `ski_resort=*`.
- **ski access:** `ski=*`, `xc_ski=*` and `ski:*=*` tags, unless the value is `no`.
- **ski POIs:** ski shops, ski rental and ski schools, alpine and wilderness huts, viewpoints.
- **ski tags:** any other tag whose value says skiing.
  - That means the word "ski" or "skiing" (not water skiing), or "piste", "nordic", "snowboard", "biathlon", "snow_cannon", "snowmaking" or "winter_sports".
  - This catches ski jumps, snow guns, lift buildings, snowmaking ponds, snowboard parks, biathlon ranges, nordic trail networks, abandoned ski areas, and values like `highway=piste`.
  - Names, notes, addresses, contacts and owners are not checked (`TEXT_KEYS`), so a bus stop on "Ski Hill Road" doesn't count.
- **ski trails:** paths, tracks, footways and bridleways whose name says they are ski trails.
  - Examples: "X-C Ski Trail", "Nordic Loop", "Piste de ski de fond 4", "Cat Track".
  - Road names ("Ski Hill Road", "Ski Area Access") and snowmobile trails ("Ski-Doo") don't count.
- **cutlines:** `man_made=cutline`, the straight clearings through forest (firebreaks, power-line and border cuts, some lift lines).
- **vegetation** (buildings excluded):
  - `landuse=forest/meadow/grass`.
  - Vegetation `landcover` values.
  - `leaf_type` or `wood` tags.
  - `wetland` tags for marshes, swamps and other wetland types.
- **waterways:** streams, rivers, rapids, waterfalls, flowlines, canals and ditches, as lines and points.
  - River areas are dropped with the other water; so are `water=*` tags on their own.
  - Dams, weirs, drains and pipes are dropped.
- **ski routes:** route relations get only this rule.
  - A route is kept if its `piste:type` includes a ski type: anything not in `NON_SKI_PISTE_TYPES`, such as downhill, nordic, skitour or traverse. Snowshoe, sled, fatbike and snowmobile routes are dropped.
  - A route with no `piste:type` is kept if it is a ski, piste or aerialway route.
  - Also kept: routes with ski access tags (`ski=designated`), and hiking, foot or horse routes named as ski trails. Bus and bike routes named after a ski area are not kept.

**Clearcuts are not forest.** In OSM a clearcut (`man_made=clearcut`, `landuse=logging`, `landcover=clearcut`) is often drawn on top of a larger wood or forest polygon.
- Clearcut shapes are cut out of the kept forest polygons (`landuse=forest`, `natural=wood`, tree landcover) that overlap them. A forest that lies entirely inside clearcuts is dropped.
  - Runs, resort areas and other ski features keep their shape, even when tagged as forest.
  - Cut forests are added back at the end, so they get new fids. `osm_id` / `osm_way_id` still identify them.
- A clearcut that is itself tagged as forest is dropped. A clearcut tagged as scrub or grassland is kept.
- Clearcuts on their own are not kept.
- `ski_nature.json` records how many forest polygons were cut and how much area was removed.

Not counted as lifts:
- `barrier=lift_gate` is a boom barrier at a car park.
- `conveying=*` is mostly escalators and moving walkways. Real magic carpets are tagged `aerialway=magic_carpet`.

**Safe to rerun:** it rebuilds only when `features_near_runs.gpkg` is newer than the output or the rules have changed. `--force` rebuilds anyway.

**Checking rule changes:** `--report` prints how many features each rule matches, per layer, without writing anything.

## Cleaning: merge split features
`merge_features.py` is the second cleaning step. OSM often stores one real thing as several objects: a run cut into pieces where it crosses a lift, a gondola drawn as two sections, a river cut into hundreds of ways, or a piste route relation drawn on top of its own ways. This step joins them into one feature, matching on **name + location**. It reads `ski_nature.gpkg`, plus `near_runs.osm.pbf` for relation member lists (the GeoPackage doesn't keep them). Neither input is changed.

```bash
python osm_data/merge_features.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

| File | Contents |
|---|---|
| `ski_nature_merged.gpkg` | Same layers and columns as `ski_nature.gpkg`; each merged feature is one row. Untouched rows keep their fid. |
| `ski_nature_merged.json` | Inputs, a hash of the rules, and counts per layer and per kind of feature. |
| `merge_groups.csv` | One row per merged feature (the "after"): its row in the output, the OSM objects it came from with openstreetmap.org links, a map link, names and difficulty before and after, and every attribute conflict with how it was resolved. |
| `merge_pieces.csv` | One row per source object (the "before"): OSM link, its fid in `ski_nature.gpkg`, name, kind and key tags, and its role (`representative`, `merged`, `name inherited`, `copy dropped`, `relation absorbed`). |
| `merge_near_misses.csv` | Pairs that touch but were *not* merged, with the reason (`qualifier differs`, `name too different`, `different kind`, `twin lifts`, `lifts touch mid-way`, `relation kept`). Use it to check nothing was missed. It also lists merged pieces that run side by side (`drawn twice?`, see below). |
| `merge_review.html` | The groups and near misses as one page you can filter, with clickable links. Open it in a browser. |

All links point at the objects as they were in the OSM snapshot. If an object changed since then, the History tab on its openstreetmap.org page shows the version used.

New columns on every layer except `points` (empty on untouched rows):
- `merge_group`: joins to `merge_groups.csv`.
- `merged_ids`: the source objects, e.g. `w123;w456;r789` (w = way, r = relation). The first is the one whose id the row keeps in `osm_id` / `osm_way_id`: the longest (or largest) piece.
- `merged_count`, `merge_match` (`exact`, `fuzzy` or `inherited`), `merge_conflicts` (JSON: each conflicting tag's values and the one chosen).

**The `lines` layer now holds both LineStrings and MultiLineStrings.** A run that forks, splits around trees and rejoins, or has a piece joining mid-run becomes one MultiLineString feature.

**When two features merge.** All of these must hold:
- **Names match.** Names are compared after normalizing accents, case, punctuation, spacing and possessives ("Cassidy's Traverse" = "Cassidy Traverse", "Bear Claw" = "Bearclaw"), and after expanding abbreviations ("U. Cruiser" = "Upper Cruiser").
  - Small misspellings are allowed: one letter in names of 8+ letters, two in names of 16+ ("Winnisook" = "Winisook").
  - Qualifier words must be the same: upper/lower/middle, north/south/east/west (and French equivalents), numbers, single letters and roman numerals. So "Upper White Lightning" ≠ "Lower White Lightning" and "Gondola I" ≠ "Gondola II".
  - `piste:name` is used when there is no `name`.
- **They touch.** For lines, an end of one is within 15 m of the other; any gap is closed with a short straight connector. For polygons, they are within 5 m or overlap.
  - Distances and lengths are measured on the ground (on the WGS84 ellipsoid), so 15 m is 15 m everywhere. A single map projection of North America would be off by up to 6% in the contiguous US, and more in the far north.
- **Same kind of feature:**
  - Ski pistes need a ski type in common (`nordic` merges with `nordic;hike`; downhill never merges with nordic).
  - Lifts need the same `aerialway` value and must meet end to end. A lift never merges with its station. Two lifts of similar length (within 80%) that run side by side, no more than 30 m apart, stay separate: twin rope tows, dual zip lines, or the two cables of a tram drawn in opposite directions, where only one pair of ends meets (the Sandia Peak Aerial Tramway).
  - Streams, rivers and flowlines (a river's path through a lake) merge with each other; other waterways need the same value. Waterfalls always stay separate, even when they are part of a river's relation.
  - Woods and forests (`natural=wood`, `landuse=forest`, tree landcover) merge with each other, as do grass, meadow and grassland. A merged polygon keeps every tag its pieces had.
  - Everything else needs the same main tag (`natural=cliff` with `natural=cliff`, …).
- **Unnamed features are never merged**, with one exception: an unnamed way in exactly one named route or waterway relation takes that relation's name.

**Relations.** If every way of a route or waterway relation that is in the `lines` layer carries the relation's name, the relation and those ways are the same feature. They become one row in `lines`, and the relation's ways that aren't in `lines` (untagged ways, or ways past the 10-mile zone) are added to its geometry, so a long river keeps its whole length. A waterway relation also takes in canal and ditch ways that carry its name, but a waterfall stays a feature of its own. Relations whose ways carry other names stay as they are: for example nordic loops built from shared, separately named trails. Leftover route relations with the same name that touch are merged with each other.

**Combining attributes:**
- The hardest `piste:difficulty` wins: novice < easy < intermediate < advanced < expert < freeride < extreme.
- Multi-value tags (`piste:type`, `piste:grooming`, `ref`, …) are combined, e.g. `classic` + `skating` → `classic;skating`.
- `gladed`, `lit` and `piste:snowmaking` are `yes` if any piece says yes.
- The name is the spelling covering the most length.
- Any other disagreement goes to the longest (or largest) piece.
- A tag only some pieces have is kept.

**Not changed:** points, and run areas vs. run lines (they're left as separate features).

**Lines drawn twice:**
- A line that lies within 3 m of another for 90% of its length is a copy: its tags are merged, but only the longer drawing is kept ("copy dropped"). Either both its ends are within 3 m too, or one is and it runs along the other line, as where a run was redrawn with a different end (Upper Buzzsaw).
- Pieces of one feature that run side by side further apart (80% of the shorter within 15 m, without rejoining) are both kept, and the pair is listed in `merge_near_misses.csv` as `drawn twice?`. Some are one thing drawn twice, such as a resort redrawn without deleting the old runs, or an imported creek beside a newer drawing. Others are real, such as tubing lanes, twin culverts and one-way ski tracks. Their shapes don't tell which, so fix the first kind in OSM itself. Until then, the merged length counts both drawings.

**Self-checks** (the script stops without writing if one fails):
- Merged lengths equal the pieces plus connectors, and merged areas lie between the largest piece and the sum of the pieces.
- Every replaced row is in exactly one merged feature.
- The row counts add up.
- Running the matching again on the result finds nothing left to merge.

**Safe to rerun:** it rebuilds only when an input is newer than the output or the script changed. `--force` rebuilds anyway, and `--report` prints what would be merged per kind of feature without writing anything.

**Tests:** `python -m pytest osm_data/tests` checks the name matching, attribute rules and linking on small examples.

## Elevation
Two steps give every ski way an elevation profile: `download_dem.py` fetches free elevation models (DEMs) around the ski ways, and `elevation.py` measures each way on them, run areas included. "Ski ways" are every line, route relation and polygon in `ski_nature_merged.gpkg` with `piste:type`, `aerialway` or `landuse=winter_sports`: runs of every piste type, lifts, run areas, run routes and resort outlines. Neither step changes `ski_nature_merged.gpkg`.

```bash
python osm_data/download_dem.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

```bash
python osm_data/elevation.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

Activate the conda env before you run `elevation.py` (`conda activate coding-projects`; it sets `PROJ_NETWORK=ON`), and make sure that `cdn.proj.org` can be reached. Otherwise heights on USGS data differ by up to 0.3 m.

### Sources
All are free, bare-earth terrain models (DTMs, not tree-top surface models), and only the parts near ski ways are downloaded: the USGS, NRCan and LidarBC files are tiled GeoTIFFs read by HTTP range requests, and the Oregon mosaic is read through its image service. Each place uses the best source that has data there:

| Priority | Source (`--sources` key) | Pixel | Where | Licence |
|---|---|---|---|---|
| 1 | USGS 3DEP seamless 1 m DEM, S1M (`usgs-s1m`) | 1 m | US, still being produced | public domain |
| 2 | USGS 3DEP 1 m DEMs by lidar project (`usgs-1m`) | 1 m | US, where S1M isn't out yet | public domain |
| 3 | NRCan HRDEM mosaic, 1 m (`hrdem-1m`) | 1 m | Canada, lidar areas | Open Government Licence – Canada |
| 4 | NRCan HRDEM mosaic, 2 m (`hrdem-2m`) | 2 m | Canada, lidar areas | Open Government Licence – Canada |
| 5 | LidarBC DEM tiles, GeoBC (`lidarbc-1m`) | 1 m | British Columbia, lidar areas | Open Government Licence – British Columbia |
| 6 | DOGAMI statewide lidar bare-earth mosaic (`dogami-1m`) | 3 ft (0.91 m) | Oregon, ~99% of the state | free public data, no licence stated |
| 7 | USGS 3DEP Alaska IfSAR DTM (`usgs-ak5m`) | 5 m | Alaska | public domain |
| 8 | USGS 3DEP 1/3 arc-second (`usgs-13`) | ~10 m | all of the US | public domain |
| 9 | NRCan MRDEM-30 DTM (`mrdem-30`) | 30 m | all of Canada | Open Government Licence – Canada |

- About 1 m is the finest useful grid: the lidar behind these models has a few ground points per square metre.
- Heights are in metres above the source's vertical datum, NAVD88 (US, including Oregon) or CGVD2013 (Canada, including LidarBC). They aren't converted between datums; a way measured on both is flagged `mixed_datum`. The Oregon mosaic is in feet and is converted to metres.
- NRCan, LidarBC and DOGAMI data need the credit lines stored in `dem/manifest.json` wherever they're shown.
- **LidarBC** publishes its DEM tiles in a public bucket (`nrs.objectstore.gov.bc.ca/gdwuts`) with an official tile index shapefile (`index/update_<date>/lidar_dem_index_*.shp`). The index is downloaded once (about 310 MB, ten seconds) and kept as `dem/lidarbc_index.gpkg` (46 MB); `--refresh` downloads it again. Only tiles the index marks as openly licensed (`open = 1`, all but about 1%) and no coarser than 2 m are used. Where projects overlap, the newest is used first.
- **DOGAMI** (Oregon Department of Geology and Mineral Industries) offers its statewide mosaic only as 60,000 ft zip downloads or as an ArcGIS image service. The script uses the service: each cell is one `exportImage` request on the mosaic's own 3 ft grid (Oregon Lambert, feet; nearest neighbour, so pixels are the mosaic's own values), and the cells stay in that CRS. Where projects overlap, the mosaic shows the newest. DOGAMI calls the data free to use but states no licence; credit DOGAMI and the Oregon Lidar Consortium.
- **Alberta** has no free, openly licensed lidar DEM to add: ABMI's 1 m bare-earth DEM is free only for non-commercial use, Government of Alberta lidar is sold through AltaLIS, and nothing is published for Banff National Park. Alberta resorts stay on MRDEM-30.
- **Coverage (2026-11-29, with LidarBC and DOGAMI):** 84% of ski-way length is measured on 1 m data (78% before the two provincial/state sources; `dem_coverage.csv` also counts the outlines of areas, and for lines alone the figure is 83%), 2% on 5 m, 0.7% on 10 m and 13% on 30 m; nothing is left without data. Oregon resorts went from 10 m to 1 m (Mt. Hood Meadows 99%, Mt. Bachelor 99%, Timberline 99%, Hoodoo 99%). In BC, Red Mountain (100%), Apex (100%) and Silver Star (100%, from 43%) are now on 1 m, and Big White is partly (37%): the 2024–25 LidarBC acquisition ends inside the resort. Still on 30 m, because no openly licensed lidar covers them: Whistler Blackcomb and Mt Seymour (LidarBC has only valley-floor floodplain tiles there), Sun Peaks (4%; the 2019 Thompson project is not openly licensed), Mount Washington, and all Alberta resorts (Banff Sunshine, Lake Louise, Norquay, Marmot Basin). The LidarBC index lists whole 1:20,000 sheets for some old projects whose data covers only part of the sheet, so the index alone overstates coverage; `dem_coverage.csv` measures what the cells actually hold.

### `download_dem.py`
- **Need area:** each ski way plus a buffer: 300 m (`--buffer-m`) around downhill runs, run areas, run routes and lifts, so slope and aspect around them can be computed later, and 30 m (`--narrow-buffer-m`) around other ski ways and resort outlines.
- **Catalogs:** the USGS TNM Access API, NRCan's STAC API, the LidarBC tile index and the DOGAMI image service's project list are asked, per 1° cell of the need area, which files overlap it (LidarBC and DOGAMI only inside BC and Oregon). Answers are cached in `dem/catalog.json`; `--refresh` asks again.
- **Cells:** each source file is read in cells of 1024 × 1024 pixels (plus 1 pixel of overlap, so sampling works at cell edges), and only cells that overlap the part of the need area no better file has covered are fetched. Cells keep the source's own grid and CRS and are never resampled; missing data is NaN.
- **Outputs** (under `<data-dir>`):

| File | Contents |
|---|---|
| `dem/need_area.gpkg` | The need area. |
| `dem/<source>/<file>/x<col>_y<row>_<width>x<height>.tif` | The cells, named after their pixel window in the source file. |
| `dem/lidarbc_index.gpkg` | Slim copy of the LidarBC tile index (address, date, pixel size, open flag, project per tile). |
| `dem/dem_index.gpkg` | One row per cell: path, source, priority, pixel size, vertical datum, source file, date and ETag; the geometry is the part of the cell with data (traced on 16 m blocks, never claiming data that isn't there). |
| `dem/manifest.json` | Settings, sources with licences and credit lines, counts, uncovered area. |
| `out/dem_coverage.csv` | Review file: per resort, the share of ski-way length covered at 1 m, 2 m, 5 m, 10 m, 30 m or not at all, with openstreetmap.org links. |

- **Cells are masked:** pixels more than 40 m outside the area a cell was fetched for are set to NaN, which compresses to almost nothing, so disk use follows the need area (5,700 km²) rather than the cells' full squares. A change to the need area (new ways, other buffers) therefore fetches the cells again.
- **USGS 1/3 arc-second tiles** are addressed directly by their 1° name (`13/TIFF/current/n44w111/…`): the TNM catalog lists only dated copies of them and is too slow to ask about every cell. Tiles that don't exist (sea, Canada) are skipped.
- **Safe to rerun:** it does nothing if the index is newer than the merged GeoPackage and the settings and script haven't changed. Cells already on disk are reused, so an interrupted run resumes. Cells no longer needed are deleted. `--refresh` re-checks each file's ETag (for DOGAMI: the year of its newest project) and fetches changed files again; `--force` re-plans; `--report` reads only low-resolution overviews and writes only an approximate `dem_coverage.csv`; `--sources` limits the sources.

### `elevation.py`
- **Lines** (runs, lifts, routes): each part is densified in its local UTM zone to the pixel size of the finest DEM it crosses (1 m in most places). Each point takes its height from the best source with data there, by bilinear interpolation in that cell's own grid.
- **Slope and aspect** (downhill runs, run routes and lifts): at every sample point, heights 5 m east, west, north and south of it (or one pixel away where the DEM is coarser than 5 m, so 30 m data isn't read finer than it is) give the ground's gradient over a 10 m baseline, roughly what a skier feels over a few turns. The offset heights come from the same best-source sampling as the profile, so cell edges and source changes don't matter. Results go to `way_samples` (one row per point) and summary columns in `way_elevation`.
  - `slope_deg`: the ground's steepest angle (fall line), whatever direction the run goes.
  - `aspect_deg`: the compass direction the ground faces (downhill), 0 = north, 90 = east, from **true** north (the UTM grid's tilt against true north, up to ~3°, is measured and removed). Empty where the ground is flatter than 2°.
  - `heading_deg`: the way's own direction at that point, **going downhill**, from true north. That is the drawn direction (OSM draws runs in the direction of travel), turned around where the part of the way that the point is on ends higher than it starts (a run drawn backwards, and lifts, which are drawn bottom to top). Each part is judged on its own, because the parts of a merged way can be in any order. `way_elevation.heading_reversed` is about the way as a whole: 1 if it ends higher than it starts.
  - `along_deg`: the ground angle along `heading_deg` (positive = dropping). On the fall line it equals `slope_deg`; on a traverse it is near 0.
  - `cross_deg`: the side-hill (off-camber) angle across the way: positive when the ground falls away to the right of someone facing `heading_deg`, negative to the left.
- **Steepness bands** (downhill runs, run routes and lifts): sixteen columns of `way_elevation` with the share of the way's length, in percent, at each steepness. There are two sets of eight, worked out from the same sample points:
  - `slope_10_20_pct`, `slope_20_30_pct`, `slope_30_40_pct`, `slope_40_50_pct`, `slope_50_90_pct`, `slope_over_20_pct`, `slope_over_30_pct`, `slope_over_40_pct`: the ground's own slope (`slope_deg`), whatever direction the way goes. A cat track across a 35° face counts as 35°.
  - `along_10_20_pct`, `along_20_30_pct`, `along_30_40_pct`, `along_40_50_pct`, `along_50_90_pct`, `along_over_20_pct`, `along_over_30_pct`, `along_over_40_pct`: the slope along the way in its downhill direction (`along_deg`). The same cat track counts as nearly flat. Stretches that climb, or that drop at less than 10°, are in no band, but their length still counts in the total.
  - A band includes its lower edge but not its upper one, so exactly 20° belongs to `20_30`; the last band includes 90°. "Over 20" means 20° or more: the sum of the bands from 20° up. Ground under 10° has no column, so the five bands of a set add up to 100% or less.
  - They are shares of the length with a known slope: each sample counts for half the distance to each of its neighbours. `slope_mean_deg` and `slope_p90_deg` count every sample once, whatever the distance between them.
  - Run areas have these columns too, but as shares of something else (see "Run areas" below). They are empty for a way without slope samples, and for all other polygons.
  - On 10 m and 30 m data (flag `coarse`) a slope is the average over 20 to 60 m of ground, so short steep pitches are smoothed away. A short run also has only a few samples there, so its shares move in big steps.
  - Weighted by length, 30.1% of all run length is on ground of 20° or more, and 21.1% drops at 20° or more along the run.
- **Polygons** (resorts, run areas): min, max and mean height, from `exactextract` (partial pixels weighted). Each part of a polygon is measured on the best source covering it.
- **Run areas** (`kind = run_area`: downhill runs mapped as a polygon) get the steepness figures of a line from the area alone. No run line drawn through it is looked at.
  - **The ground:** a square grid is laid over the area. Its cells are 5 m wide, narrower for areas under 25,000 m² so that they too get about 1,000 cells, but never under 1 m. Slope and aspect are measured at the centre of each cell, with heights 5 m to each side as for lines, and weighted by the square metres of the cell inside the area. This gives `slope_mean_deg`, `slope_p90_deg`, `slope_max_deg`, the eight `slope_*` bands (shares of the area's ground) and the aspect columns.
  - **The path:** `along_*`, `cross_p90_deg`, the grades, `ele_start`, `ele_end`, `drop_m`, `ascent_m` and `descent_m` describe one way down, the most downhill one. It starts in the highest tenth of the ground (by area), at the cell nearest to that tenth's middle, and ends at the first point as low as the lowest tenth. Each step (one cell, 2 to 5 m) goes straight down the slope. Where that would leave the area, the path follows the outline, a hole's edge included, to the lower side, chosen anew at every point. The path is then measured exactly like a run line, so its bands are shares of its length, `path_length_m`.
  - **What it passes and what stops it:** after 50 m without getting more than 5 cm lower the path is caught in a dip. At the outline it looks both ways for the next lower point and goes on if the way there climbs less than 1 m. It does not climb out of hollows inside the area. It steps over humps and ditches that are narrower than about two of its steps without noticing them.
  - **The straight direction** (flag `path_straight`): when the path gets stuck, all cells of the area are measured in the straight direction from the middle of the highest tenth to the middle of the lowest one. `along_*`, `cross_p90_deg` and the grades are then weighted by area (the bands are shares of the ground), `avg_grade_pct` is the mean grade of the ground in that direction, `path_length_m` is the distance between the two middles, and `ele_start`, `ele_end`, `drop_m`, `ascent_m` and `descent_m` are empty. **On a wide face the straight direction can run across the slope, and `along_*` then reads far too gentle (near 0 at worst). Use `slope_*` there.**
  - **No path at all:** an empty `path_length_m` on an area with heights means level ground (under 0.1 m between the two tenths), or a stuck area whose top and bottom have the same middle (less than one cell apart). All figures of the path are then empty, and those of the ground are there.
  - **How to read them:** `slope_*` is about all of the ground and `along_*` about one way down, so `along_over_20_pct` can be larger than `slope_over_20_pct` when the path lies in the steepest part. On a wide area (flag `path_wide`) the path is one way of many, and the ground includes parts a skier may never touch, so neither is a good measure of how hard the run is.
  - On the real data 1,886 of the 2,133 run areas have a path (219 of them pass a rise along the outline), and 247 are measured in the straight direction.
- **Outputs** (under `out/`):

| File | Contents |
|---|---|
| `ski_elevation.gpkg` | `way_elevation`: one row per ski way, no geometry. `way_profiles`: each line ski way as a 3D line (longitude, latitude, height). `way_samples`: one point per profile sample (1 m apart on 1 m data) of every downhill run, run route and lift that has a height there. `area_samples`: one point per grid cell of every run area that has a height there. `area_path_samples`: the samples of the paths down the run areas. `area_paths`: each of these paths as a 3D line, or the straight line of two points of an area with `path_straight`. These three layers are also there, without rows, when a map has no run area. All are keyed by `layer` + `osm_key` (`w123`, `r456`: the same form as `merged_ids`). |
| `ski_elevation.json` | Inputs (with the merged GeoPackage's size and time, which `load_database.py` checks), rules hash, counts, flags, the ele-tag check, and the mean of each steepness band over the runs (`slope_band_mean_pct_runs`, `along_band_mean_pct_runs`; every run counts once here, whatever its length) and over the run areas (`slope_band_mean_pct_areas`, `along_band_mean_pct_areas`). `area_check` holds the figures of the self-check of the run areas. |
| `elevation_review.csv`, `elevation_review.html` | One row per flag of each flagged way, and per mismatched ele tag, with openstreetmap.org and map links; the page also draws the profile of each line. |
| `run_area_review.csv`, `run_area_review.html` | One row per run area, flagged or not, with its steepness, an openstreetmap.org link, and map links to the area and to the top and bottom of its path or straight line. `rise_m` is a rise along the outline: with a path the highest one that it passed on its way out of a dip (under 1 m; empty if none), with `path_straight` the one that stopped it (1 m or more; empty if it got stuck inside the area, or if that ring of the outline has no lower point). Humps that single steps cross are not in it. Below them, one row per run line of one part that is a closed loop, because it may be an area that lacks `area=yes`. |

- **`way_elevation` columns:** `kind` (`run`, `piste`, `lift`, `run_route`, `route`, `resort`, `run_area`, `piste_area`, `lift_area`), `mapped_as` (`line` or `area`), `name`, `resort` (the resort outline it overlaps), `ele_start` and `ele_end` (in the direction the way is drawn; for a run area the top and bottom of its path), `ele_min`, `ele_max`, `ele_mean` (polygons), `drop_m` (start minus end), `ascent_m` and `descent_m` (ignoring wiggles under 1 m), `length_2d_m` (on the WGS84 ellipsoid) and `length_3d_m` (lines), `area_m2` (in the equal-area projection ESRI:102008, which is on NAD83) and `covered_share` (polygons), `avg_grade_pct` (start-to-end height difference over length), `max_grade_pct` and `p90_grade_pct` (over 20 m), `dem_source` (most used), `dem_sources`, `dem_res_m` (coarsest used), `share_1m`, `vertical_datum`, `spacing_m`, `path_length_m` (run areas: length of the path, or of the straight line), `n_samples`, `nodata_samples` (of a run area `spacing_m` is the width of its grid cells, and these two count cells), `flags`; and for runs, run routes, lifts and run areas: `slope_max_deg`, `slope_p90_deg`, `slope_mean_deg`, `cross_p90_deg` (90th percentile of the absolute side-hill angle), `aspect_main_deg` (circular mean of the aspects), `aspect_main` (`N`, `NE`, … `NW`), `aspect_spread` (0 = the whole way faces one direction, 1 = no main direction), `heading_reversed` (not for run areas) and the sixteen steepness bands (`slope_10_20_pct` to `along_over_40_pct`, listed above).
- **`way_samples` columns:** `layer`, `osm_key`, `kind`, `part` and `seq` (the point's part and its index in the densified part), `dist_m` (along the part, geodesic), `z`, `slope_deg`, `aspect_deg`, `heading_deg`, `along_deg`, `cross_deg`, `dem_source`; the geometry is the point. `slope_deg` and the angles are empty where a neighbouring height is missing (the edge of the data). `area_path_samples` has the same columns.
- **`area_samples` columns:** `layer`, `osm_key`, `kind`, `seq` (number of the cell in the area's grid, row by row from the north-west), `weight_m2` (square metres of the cell inside the area; with the cells without a height, which have no row, they add up to the size of the area on the WGS84 ellipsoid, which is not exactly its `area_m2`: see below), `z`, `slope_deg`, `aspect_deg`, `along_deg` and `cross_deg` (only for areas with `path_straight`, in the straight direction), `dem_source`; the geometry is the centre of the cell, which can lie just outside the area.
- **Two sizes of a run area:** `area_m2` of `way_elevation` (and of `run_features`, which copies it) is measured in the projection ESRI:102008, the sum of the area's `weight_m2` on the WGS84 ellipsoid. The projection is on NAD83, and with `PROJ_NETWORK=ON` PROJ gets from WGS84 to NAD83 through its grids in most places, which changes the size of an area a little; long straight edges change it too, because a straight line in the projection is not the shortest line on the ellipsoid. In the stored file the two differ by a median of 0.025 m² per run area (2 parts in a million), by at most 62 m² (an area of 1.5 km²), and by at most 0.035% (areas whose outline lies in two of PROJ's grids). Neither is wrong; compare neither with the other more closely than that. The steepness figures use only the shares of the weights, so this difference does not affect them. The `area_m2` of the views `ski.run_areas` and `ski.resorts` is a third figure, worked out by PostGIS on the ellipsoid.
- **Flags:** `uphill` (a downhill run whose end is 5 m or more above its start; OSM draws runs in the direction of travel), `lift_reversed` (a lift whose end is 5 m or more below its start; lifts are drawn bottom to top), `steep` (a ground grade over 100%: a couloir, or a DEM or drawing error; never set on lifts, whose profile is the ground under the cable), `coarse` (some heights from 10 m or 30 m data), `mixed_sources`, `mixed_datum`, `partial_data`, `no_data`. Three are for run areas only: `path_straight` (the path gets stuck, so the area is measured in the straight direction), `path_wide` (the area has a path or a straight direction and is 100 m wide or more on average, its size divided by the longer side of the smallest rectangle around it, so its path is one way down of many) and `few_pixels` (it covers under 20 pixels of its coarsest elevation model, so its shares rest on almost nothing). A run area whose heights only the grid finds, at the edge of the data, has `partial_data` and the steepness of the part with heights, but no `ele_min`, `ele_max` or `ele_mean`. Its `dem_source`, `dem_sources`, `dem_res_m`, `share_1m` and `vertical_datum` are empty too, and it never gets `coarse`, `mixed_sources` or `mixed_datum`, whatever its data (`area_samples` has the source of each cell). No feature is changed; the flags are for review on openstreetmap.org.
- **Ele-tag check:** peaks, saddles and lift stations with an OSM `ele` tag are compared with the DEM; the median and 90th-percentile differences go in the manifest, and differences over 25 m are listed for review.
- **Self-checks** (nothing is written if one fails): one row per ski way, `layer` + `osm_key` unique, `mapped_as` fits the layer, every way without heights flagged `no_data` (or `partial_data`, if it is a run area whose grid found heights), all heights between −100 and 6,200 m, and on 1 m data the along-way angle from the gradient agrees with the profile's own grade (median gap under 2°; catches axis, sign or heading mistakes). For the steepness bands: every share between 0 and 100%, `slope_*` present exactly where the way has a slope, `along_*` exactly where a line has a slope or a run area a `path_length_m`, each "over" share equal to the sum of its bands, and no more steep ground along the way than the ground itself has (the last two to within 0.01 points, because shares are stored rounded). The last one is not asked of run areas with a path. For run areas: a slope wherever there are heights, the same agreement of the two angles along their paths (median gap under 2° on 1 m data), at most 1% whose way down doesn't lead down, and at most 35% measured in the straight direction.
- **Safe to rerun:** it rebuilds only if an input is newer than the output or the script changed. `--force` rebuilds anyway; `--report` prints the summary and writes nothing.

**Tests:** `python -m pytest osm_data/tests` checks sampling, source priority, the profile measures, flags, polygon statistics, slope/aspect/heading (including the true-north correction far from a UTM zone's central meridian), the steepness bands, the grid and the path of run areas (hollows, dips and holes, level and stuck areas) and the download planning, on small synthetic rasters and made-up ground.

## Run features: what each run is inside of and near
`run_features.py` measures, for every downhill run, how much of it is **inside** each kind of feature (forest, rock, a terrain park, …) and how much is **near** one, and puts those shares in one table together with the run's elevation figures from `ski_elevation.gpkg`. Run it after `elevation.py` (about 4 minutes, 0.9 GB of memory):

```bash
python osm_data/run_features.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

**Runs measured:** every downhill run, with the same `layer` + `osm_key` as `way_elevation`: run lines (`kind = run`) and run route relations (`run_route`), measured along their length, and run areas (`run_area`), measured by area. Run areas and centerlines are still not linked to each other.

**Inside and near.** Two distances, set from the data (the counts are recalculated on every run and stored in `run_features.json`):
- **Inside** = more than **5 m** (`EDGE_M`) inside the type's polygons. Neighbouring polygons of the type are merged first, so the shared edge between two touching forests doesn't count. Most run centerlines that fall inside a forest are only 0–5 m inside: a run drawn along a treeline lands a few metres on either side of the mapped forest edge. That is mapping noise, so those first 5 m count as near, not inside.
- **Near** = within **30 m** (`NEAR_M`) of a feature of the type, and not inside it. Polygons count from their edge, lines and points from themselves. Mapped run areas are 34 m wide at the median (p25 22 m, p75 68 m), so a centerline is about 17 m from the run's edge. On run lines outside a forest, most samples are 5–25 m from the forest edge: the treeline beside the run. Across all 1.4 million samples measured outside forest on the first full run, the share in each 5 m band from the edge falls from 16% (5–10 m) and 14% (10–15 m) to 4% (25–30 m). Past 30 m it is about 2% per 5 m, and past 40 m about 1%: open terrain, no longer the run's edge. So 30 m means the feature is at the run's edge or just beyond it. Inside forests, the first 5 m from the edge hold 7.6% of the samples, against 4–5% in each 5 m band after that: the edge noise that `EDGE_M` removes.
- For each type, inside and near never overlap, so inside + near ≤ 100%. Across types they can: a stretch can be inside forest and near a stream at the same time.
- **How shares are weighted:** run lines are sampled every 2 m in their local UTM zone. Each sample stands for its own 2 m (the last piece of a line counts for less if it is shorter), so shares are shares of length. Run areas are measured exactly, as shares of their area: inside = the run's area within the type's polygons shrunk by 5 m; near = the run's area within 30 m of a feature of the type, minus inside.

**Feature types:**

| Type | OSM features | Measured |
|---|---|---|
| `forest` | `natural=wood`, `landuse=forest`, `landcover=trees` areas. Tree rows and single `natural=tree` nodes count for near only. Clearcuts were already cut out by `clean_features.py`. | inside + near |
| `scrub` | `natural=scrub/heath/shrubbery`, `landcover=scrub/shrubs` | inside + near |
| `grassland` | `landuse=grass/meadow`, `natural=grassland/grass/fell/tundra`, `landcover=grass` | inside + near |
| `rock` | `natural=bare_rock/scree/rock/stone/shingle/blockfield` areas | inside + near |
| `glacier` | `natural=glacier` | inside + near |
| `wetland` | `natural=wetland` | inside + near |
| `ski_area` | `landuse=winter_sports` (resort outlines) | inside + near |
| `terrain_park` | `piste:type=snow_park` areas (inside + near) and lines (near) | inside + near |
| `cliff` | `natural=cliff` areas (cliff faces you can ski across); lines and nodes count for near only | inside + near |
| `water` | `natural=water` areas (the few ponds and lakes `clean_features.py` keeps, such as snowmaking ponds, so this share is incomplete); `waterway=stream/river/ditch/canal/flowline/rapids` lines count for near only | inside + near |
| `lift` | `aerialway` lines that carry skiers (`load_database.LIFT_TYPES`) | near |
| `other_run` | other downhill runs: run lines are compared with other run lines, run areas with other run areas. The run itself never counts, and neither does a line lying within 5 m of it all along (a short duplicate piece, or a run route's own member ways). | near |
| `road_path` | `highway=track/path/footway/service` | near |

A feature matches a type if any entry of a listed tag value does: `natural=wood;scrub` (OSM lists, and `merge_features.py` joins differing values of merged pieces, with `;`; a few mappers use commas) counts as both forest and scrub. Entries must match whole, so `wood` never matches `woodland` or `driftwood`; spaces are ignored and case is kept. On today's data this adds 21 polygons (such as `wetland;water`, `wood;grassland`, `landcover=trees, grass`) and loses none.

`unmapped_pct` is the share of the run that lies inside none of the land-cover types (forest, scrub, grassland, rock, glacier, wetland, cliff, water): usually the open run itself, where OSM maps no land cover.

**Outputs** (under `out/`):

| File | Contents |
|---|---|
| `run_features.gpkg` | `run_features`: one row per run, no geometry (columns below). `run_feature_links`: one row per run, type and OSM feature: `run_layer`, `run_osm_key`, `type`, `feature_osm_key` (`n…`, `w…`, `r…`), `inside_m` and `near_m` for run lines, `inside_m2` and `near_m2` for run areas. A stretch near two features counts for both, so the links can add up to more than the run's share for that type. |
| `run_features.json` | Inputs (the merged GeoPackage's and `ski_elevation.gpkg`'s size and time, which `load_database.py` checks), rules hash, counts, length- and area-weighted mean shares, review flag counts, and the calibration counts: the share of line samples outside a forest within 5, 10, … 150 m of it, the share inside within those distances of its edge, and run-area width percentiles. |
| `run_features_review.csv`, `run_features_review.html` | One row per run: its largest shares, its main linked features and the run itself, with openstreetmap.org and map links, and flags: `forest_not_gladed` (more than 80% inside forest but not tagged `gladed=yes`: a glade run missing its tag, or a forest drawn over the run), `gladed_little_forest` (tagged gladed but less than 20% forest inside + near), `not_measured` (a run line with no length). |

**`run_features` columns:** `layer`, `osm_key`, `kind`, `mapped_as` (`line` or `area`), `measure` (`length` or `area`), `name`, `resort`, `gladed`, `length_m` (run lines and routes, on the WGS84 ellipsoid) or `area_m2` (run areas), `n_samples` (run lines); `<type>_inside_pct` for the types with areas and `<type>_near_pct` for every type, in percent; `unmapped_pct`; then the run's elevation from `way_elevation`: `ele_start`, `ele_end`, `ele_min`, `ele_max`, `ele_mean`, `drop_m`, `ascent_m`, `descent_m`, `length_3d_m`, `avg_grade_pct`, `max_grade_pct`, `p90_grade_pct`, `slope_mean_deg`, `slope_p90_deg`, `slope_max_deg`, `cross_p90_deg`, `aspect_main_deg`, `aspect_main`, `aspect_spread`, `dem_source`, `dem_res_m`, `share_1m`, `vertical_datum`, `path_length_m` (run areas only), the sixteen steepness bands (`slope_10_20_pct`, `slope_20_30_pct`, `slope_30_40_pct`, `slope_40_50_pct`, `slope_50_90_pct`, `slope_over_20_pct`, `slope_over_30_pct`, `slope_over_40_pct`, and the same eight starting with `along_`), `elevation_flags` (see Elevation). For run areas the steepness figures describe the ground and one way down it (see "Run areas" under Elevation); `length_m` and `length_3d_m` are empty.

- **How it runs:** runs are handled in batches by the 0.1° cell their centre is in. Each batch reads the features around its runs (plus 200 m) through the GeoPackage's spatial index, in the batch's UTM zone, and clips them 200 m out, far from every sample. Line samples are tested with shapely's prepared predicates (`dwithin`, `contains`), so even large forests stay fast.
- **Self-checks** (nothing is written if one fails): one row per run, `layer` + `osm_key` unique, every share between 0 and 100%, inside + near ≤ 100% per type, every run's measured length or area within 1% of `way_elevation`, and elevation rows present.
- **Safe to rerun:** it rebuilds only if an input is newer than the output or the script changed. `--force` rebuilds anyway. `--report` prints the summary and calibration and writes nothing; with `--bbox min_lon,min_lat,max_lon,max_lat` it measures only the runs whose centre is in that box (for a quick look). It stops if `ski_elevation.gpkg` was built from a different merged GeoPackage, or by an older `elevation.py` that didn't write every column it copies, such as the steepness bands: run `elevation.py` first.

**Tests:** `python -m pytest osm_data/tests` checks, on synthetic shapes: a run beside a forest edge is near, a run through a forest is inside, a run 3 m inside an edge is near, two touching forests leave no edge strip, a stream is near only, a run across a pond and a cliff face is inside them, tag lists such as `wood;scrub` or `trees, wood` match while `woodland`, `wood_chips` and `bare-rock` (for `bare_rock`) don't, `other_run` leaves out the run itself and its own pieces, a short last piece counts for less, a run area half inside a forest gets the right area shares, a run area is not inside its own polygon and keeps its steepness figures, and `mapped_as` says line or area.

## Resort names: which resort each run belongs to
`elevation.py` gives a run the name of the resort outline (`landuse=winter_sports`) that it touches. Some runs are drawn past the edge of the outline, and many resorts have no outline in OSM. `resort_names.py` keeps the names that are there and adds more:

```bash
python osm_data/resort_names.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

1. **`near_outline`:** a run without a resort takes the name of the nearest named outline within half a mile (804.672 m).
2. **`group_site`:** when no run of a whole group (runs within 2 km of each other, see `difficulty_model/README.md`) has a resort after that, the group takes the name of a ski site in OSM. That is a `site=piste` relation that holds runs of the group, or else a named point or area for a ski area (`sport=skiing` with `leisure=sports_centre` or no other use, or a `landuse=winter_sports` point) within 1,500 m of one of the runs. The site with the most runs of the group wins and names all of them.
3. **`openskidata`:** a run that still has no resort takes the name of the downhill ski area that [OpenSkiData](https://openskidata.org/) lists it under. Its runs come from OSM and carry their OSM ids, so they are matched by id (99% of our runs are in it), and a merged run goes by most of its pieces. This rule also **corrects `near_outline`**, which can pick the resort next door: when OpenSkiData has the runs *inside* the outline in one ski area and this run in another, the run gets the name of its own. The half-mile name stays when one of the two ski areas is unknown or their names are alike (rapidfuzz `token_set_ratio` of 80 or more).

**OpenSkiData files:** `data/openskidata/runs.csv` (91 MB) and `ski_areas.csv` (3.4 MB) from `https://tiles.openskimap.org/csv/`. The script downloads them when they are missing, and again with `--refresh` (they are remade daily; at most one download a day is allowed). They are under the ODbL: credit "OpenSkiData / OpenSkiMap.org, © OpenStreetMap contributors, Skimap.org", and share a database made with them under the same licence.

Terrain parks, tubing hills, ski jumps, nordic and cross-country centres, schools, rentals and the like are never used as a resort name (`NOT_A_RESORT`). Neither are single slopes (`leisure=pitch`), clubhouses, and relations called after their operator.

**Outputs** (under `out/`):

| File | Contents |
|---|---|
| `run_resorts.gpkg` | `run_resorts`: one row per run, run area and run route, no geometry: `layer`, `osm_key`, `kind`, `resort`, `resort_source` (`outline` for a name that was there already, `near_outline`, `group_site`, `openskidata`), `resort_osm_key` (the OSM object that has the name, `n…`, `w…` or `r…`; empty for `openskidata`), `resort_distance_m` (from the run to that object), `resort_closed` (1 if the name, the tags of the ski site or OpenSkiData say that the resort is no longer in use, else 0, so 0 is no proof that it is open), `openskidata_id` (the ski area OpenSkiData lists the run under, whatever rule named it; page: `https://openskimap.org/?obj=<id>`). |
| `run_resorts.json` | Inputs, rules, and the runs and groups without a resort before and after. |
| `run_resorts_review.csv`, `run_resorts_review.html` | Every name that was added, with links to the run and to the object the name comes from on openstreetmap.org or openskimap.org. `instead_of` is the half-mile name that OpenSkiData corrected. Flags: `closed` (the resort is no longer in use), `corrected` and `far` (over 5 km from the run). |

- **Result (2026-12-28):** 3,738 of the 5,958 runs without a resort gained a name: 229 by the first rule, 1,782 by the second and 1,727 by the third, of which 38 correct the first (23 runs of Donner Ski Ranch had been named after Sugar Bowl, 15 of Sky Tavern after Mount Rose). 237 of the 418 groups without a resort now have one. Of the 181 that are left (1,945 runs), 172 have no lift within 1 km and are mostly backcountry runs; 9 (83 runs) have one. Another 275 runs without a resort are in groups that have one. 325 runs belong to resorts marked as closed.
- **Not in the elevation or model files, on purpose:** `resort` in `way_elevation` and `run_features` (and so in `ski.run_features`) is still the outline alone. The difficulty model forms its groups with that column, and its test runs are whole groups, so other names could undo its test.
- **Safe to rerun:** it rebuilds only if the map, the OpenSkiData files or the script changed; it takes about 10 s. `--force` rebuilds anyway, `--refresh` downloads OpenSkiData again, `--report` prints the counts and writes nothing.

## Local database (PostGIS)
`load_database.py` loads `ski_nature_merged.gpkg`, and the elevation data, run features and resort names when they exist (`ski_elevation.gpkg`, `dem/dem_index.gpkg`, `run_features.gpkg` and `run_resorts.gpkg`), into a local PostgreSQL database with the PostGIS extension, so the data can be queried with SQL. The GeoPackages aren't changed, and no features are changed, dropped or merged on the way in.

**One-time setup** (installs PostgreSQL 18 and PostGIS, then runs the server in the background, also after restarts):

```bash
brew install postgresql@18 postgis
```

```bash
brew services start postgresql@18
```

**Load or reload** after the pipeline has produced new data (about 13 minutes, 11 GB):

```bash
python osm_data/load_database.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

**Open a SQL prompt:**

```bash
/opt/homebrew/bin/psql skiing
```

Desktop tools such as QGIS (to see the data on a map) connect to host `localhost`, port `5432`, database `skiing`, with your macOS user name and no password. Homebrew's setup accepts only connections from this Mac, and trusts all of them without a password.

### What's in it
| Schema | Contents |
|---|---|
| `osm` | `points`, `lines`, `multilinestrings`, `multipolygons`, `other_relations`: one table per GeoPackage layer, with the same `fid`s and columns. `load_info` records when it was loaded, the OSM snapshot, row counts and the input file. `run_resorts` is the table of `run_resorts.gpkg` (see "Resort names"), when it was loaded. |
| `terrain` | `way_elevation`, `way_profiles` and `way_samples` (indexed on `layer`, `osm_key`, `part`, `seq` and on the point, also as geography, so "samples within 20 m of here" with `ST_DWithin(geom::geography, …)` is fast), and `area_samples`, `area_path_samples` and `area_paths` (indexed on `layer`, `osm_key` and on `geom`), from `ski_elevation.gpkg` (see Elevation), `dem_tiles` (the DEM cells used, from `dem_index.gpkg`), and `run_features` and `run_feature_links` from `run_features.gpkg` (see "Run features"; indexed on `layer` + `osm_key`, `run_layer` + `run_osm_key` and `feature_osm_key`). Join them to the `osm` tables on `layer` + `osm_key`; the `ski` views already do. |
| `ski` | Views over those tables for common questions (below). |
| `registry` | Permanent ids for runs, run areas and lifts (see "Permanent ids" below). Never replaced by a reload. |
| `ratings` | What the difficulty model says about each run and run area. Not made by this script but by `difficulty_model/load_ratings.py` (see `difficulty_model/README.md`); a reload leaves it alone. |

Differences from the GeoPackage:
- `other_tags` and `merge_conflicts` are `jsonb`: `other_tags->>'aerialway:capacity'`.
- `merged_ids` is a text array: `merged_ids @> array['w4271938']` finds the merged feature containing an OSM way. Unmerged rows have no `merged_ids`; find them by `osm_id` (or `osm_way_id`).
- `natural` is a reserved word in SQL, so quote it: `"natural" = 'wood'`.
- Geometry is in `geom` (longitude/latitude, EPSG:4326).

| View | Rows | Contents |
|---|---|---|
| `ski.runs` | lines whose `piste:type` includes `downhill` | `name`, `difficulty`, `grooming`, `oneway`, `gladed`, `length_m`, `resort`, `resort_source`, `resort_closed` |
| `ski.run_areas` | downhill areas | `name`, `difficulty`, `grooming`, `gladed`, `area_m2`, `resort`, `resort_source`, `resort_closed` |
| `ski.run_routes` | downhill route relations not merged into their ways; they can overlap `ski.runs` | `name`, `difficulty`, `resort`, `resort_source`, `resort_closed` |
| `ski.lifts` | `aerialway` lines that carry skiers: cable car, gondola, mixed, chair, drag, T-bar, J-bar, platter, rope tow, magic carpet. Not stations, zip lines, goods lifts, proposed or abandoned lifts, `yes`/`unknown`, or funiculars. | `name`, `lift_type`, `length_m` |
| `ski.resorts` | `landuse=winter_sports` areas. Some real resorts have no such outline in OSM. | `name`, `area_m2` |
| `ski.run_features` | one per downhill run line, run route and run area (`terrain.run_features`); only when run features were loaded | every `run_features` column (`mapped_as`, shares inside and near each feature type, `unmapped_pct`, the run's elevation and steepness bands) plus `feature_id` (NULL for run routes, which have no permanent id yet); no geometry: join to `ski.runs` on `feature_id`, or to the `osm` tables on `layer` + `osm_key` |

The first five views also have `fid`, `osm_id`, `merged_ids`, `tags` (the `other_tags`) and `geom`, and elevation columns from `terrain.way_elevation`: `ski.runs`, `ski.run_routes` and `ski.lifts` get `ele_start`, `ele_end`, `ele_min`, `ele_max`, `drop_m`, `ascent_m`, `descent_m`, `avg_grade_pct`, `max_grade_pct`, `p90_grade_pct`, `dem_res_m`, `elevation_flags`, `slope_max_deg`, `slope_p90_deg`, `slope_mean_deg`, `cross_p90_deg`, `aspect_main_deg`, `aspect_main`, `aspect_spread`, `heading_reversed` and the sixteen steepness bands (`slope_10_20_pct`, `slope_20_30_pct`, `slope_30_40_pct`, `slope_40_50_pct`, `slope_50_90_pct`, `slope_over_20_pct`, `slope_over_30_pct`, `slope_over_40_pct`, and the same eight starting with `along_`; see Elevation); `ski.run_areas` gets the same without `heading_reversed`, plus `ele_mean` and `path_length_m`; `ski.resorts` gets `ele_min`, `ele_max`, `ele_mean`, `dem_res_m` and `elevation_flags`. They are NULL when the load had no elevation data. `ski.runs`, `ski.run_routes` and `ski.run_areas` say in `mapped_as` whether the run is mapped as a `line` or an `area`, also without elevation data. `ski.runs`, `ski.run_areas` and `ski.lifts` also have `feature_id`, the permanent id.

**Steepest black runs at a resort:**

```sql
SELECT run.name, round(run.max_grade_pct) AS max_pct, round(run.drop_m) AS drop_m
FROM ski.resorts AS resort
JOIN ski.runs AS run ON ST_Intersects(resort.geom, run.geom)
WHERE resort.name = 'Jackson Hole Mountain Resort' AND run.difficulty = 'advanced'
ORDER BY run.max_grade_pct DESC LIMIT 10;
```

**The runs of a resort** (`resort_source` says how a run got its resort, and `resort_closed = 1` that the resort is no longer in use; see "Resort names"). `resort` is NULL for runs of which no resort is known, and for all runs when `run_resorts.gpkg` was not loaded. Two resorts can have the same name, so look at the place too. The `resort` of `ski.run_features` is the older one, only from outlines:

```sql
SELECT difficulty, count(*), round(sum(length_m) / 1000) AS km
FROM ski.runs
WHERE resort = 'Ski Apache'
GROUP BY difficulty;
```

**Runs within 300 m of a position** (longitude first). Casting to `geography` gives distances in metres and uses an index:

```sql
SELECT name, difficulty,
       ST_Distance(geom::geography, ST_Point(-106.3742, 39.6061, 4326)::geography) AS metres
FROM ski.runs
WHERE ST_DWithin(geom::geography, ST_Point(-106.3742, 39.6061, 4326)::geography, 300)
ORDER BY metres;
```

**Tree-lined and gladed runs at a resort** (shares in percent):

```sql
SELECT name, kind, forest_inside_pct, forest_near_pct, rock_near_pct, slope_p90_deg
FROM ski.run_features
WHERE resort = 'Stowe Mountain Resort' AND forest_inside_pct + forest_near_pct > 80
ORDER BY forest_inside_pct DESC;
```

**Which lifts and streams a run passes** (Stowe's Liftline: 805 m of it beside one lift):

```sql
SELECT l.type, l.feature_osm_key, l.near_m
FROM terrain.run_feature_links AS l
JOIN ski.run_features AS r ON r.layer = l.run_layer AND r.osm_key = l.run_osm_key
WHERE r.feature_id = 'w84506957' AND l.type IN ('lift', 'water')
ORDER BY l.near_m DESC;
```

**Search by name, allowing misspellings:**

```sql
SELECT name, difficulty FROM ski.runs
WHERE name % 'Riva Ridg'
ORDER BY similarity(name, 'Riva Ridg') DESC;
```

### Reloading
- **Safe to rerun:** it does nothing if the database already holds this input and this version of the script. `--force` reloads anyway.
- **All or nothing:** the new data is built in staging schemas (`osm_new`, `terrain_new`), checked against the GeoPackage row counts, then swapped in at once. If anything fails, the old data stays. A failed load can leave the staging schemas taking up disk space; the next load removes them.
- **Elevation must match:** without `ski_elevation.gpkg` the load goes ahead without terrain data (a warning; the elevation columns are NULL). If `ski_elevation.gpkg` was built from a different `ski_nature_merged.gpkg`, or by an older `elevation.py` that didn't write every column the views need (such as the steepness bands or `path_length_m`), the load stops before it touches the database tables: run `elevation.py` first.
- **Run features must match too:** `run_features.gpkg` is loaded only if `run_features.json` says it was built from this `ski_nature_merged.gpkg` and this `ski_elevation.gpkg`. Otherwise (or if it is missing) the load goes ahead without `terrain.run_features`, `terrain.run_feature_links` and `ski.run_features`, with a warning: run `run_features.py` and reload.
- **Resort names too:** `run_resorts.gpkg` is loaded only if `run_resorts.json` says it was built from this `ski_nature_merged.gpkg`. It must also have `resort_closed`, which older versions of `resort_names.py` did not write. Otherwise `resort`, `resort_source` and `resort_closed` are NULL, with a warning: run `resort_names.py` and reload.
- **Versions from before the resort names** can't reload a database that holds `osm.run_resorts`: they don't know this table, so the swap stops and the data stays as it is. Drop that table and the views `ski.runs`, `ski.run_areas` and `ski.run_routes` first.
- **Your own tables belong in another schema.** A reload replaces the `osm` and `terrain` schemas and the views above. If something of yours depends on them (a view or a foreign key), the reload stops with an error naming it rather than deleting it; drop it, reload, then recreate it. Don't add your own objects inside `osm`.
- **Older versions of this script** (from before the run areas were measured) can't reload a database that holds `terrain.area_samples`, `terrain.area_path_samples` and `terrain.area_paths`: they don't know these tables, so the swap stops and the data stays as it is. Drop the three tables first.
- **A version from before run areas had ids** can't reload either: it doesn't know the table `osm.permanent_ids`, so the swap stops and nothing changes. Use the present version. Don't drop that table to get around it: the old script would then mark the OSM objects of every run area's id as gone.
- **Back up `registry` and `ratings`.** Everything else can be rebuilt from the files. The history of the ids can't, and the ratings only as long as the files of their training exist: `pg_dump -n registry -n ratings skiing > backup.sql`.
- `fid`s can change when the pipeline is rerun, so don't use them as permanent ids. Use `feature_id` (below).

Flags: `--data-dir`, `--input` (another GeoPackage), `--dbname` (default `skiing`), `--force`. To use another server, set the usual `PGHOST`, `PGPORT` and `PGUSER` variables.

### Permanent ids
Every run line, run area and lift gets a `feature_id` that stays the same across reloads, even when OSM mappers split, join or redraw it. Use it for anything that can't be rebuilt from OSM: skiers' saved runs, condition history, ids stored in the app. Data that is rebuilt on every load can keep using `osm_id`.

- **What an id looks like:** the OSM id the feature first appeared with, such as `w4271938`. If that id was ever used before, a suffix is added: `w4271938-2`. An id is never reused, and it doesn't change when its OSM objects do, so don't read it as an OSM id. A run mapped as a line and as an area has an id for each; nothing links the two. Look a feature's OSM objects up in `registry.feature_members`.
- **Where ids are kept:** the `registry` schema, which reloads update but never replace:

| Table | Contents |
|---|---|
| `registry.features` | One row per id: `kind` (`run`/`run_area`/`lift`), `status` (`active`, `retired`, `merged`), last known `name`, `detail` (difficulty or lift type), first and last OSM snapshot it was seen in, `merged_into`, `split_from`, and `last_geom`, its last known shape. |
| `registry.feature_members` | The OSM objects (`osm_type` `w`/`r`, `osm_id`) each id is made of, with the snapshot they were first and last part of it. `last_seen_snapshot` is empty while they still are. |
| `registry.match_log` | Every decision of every load, with the members before and after. The `history` rule reads it, so don't delete rows. |

`osm.permanent_ids` holds this load's `layer` + `fid` → `feature_id`, which the views join. A `fid` alone is not enough: lines and areas are numbered separately.

**How each load matches features to ids** (run lines only to run lines, run areas to run areas, lifts to lifts), in this order:
1. **exact:** the same OSM objects as the id's current members. Almost every feature on a reload.
2. **overlap:** shares at least 50% of current members (`MIN_OVERLAP`): shared members divided by the larger of the two member counts. A weaker overlap does not keep the id; the feature falls through to the later rules.
   - When a feature split, its id goes to the piece sharing the most members (ties: the longer or larger one).
   - When features were joined, the result keeps the id it shares the most with.
3. **history:** shares at least 50% of the objects the id had at some earlier load (`MIN_OVERLAP`, again divided by the larger of the two counts), such as a way that was deleted and restored. Objects the id still has don't count; `overlap` has already judged them. A retired feature that matches this way comes back.
4. **name_shape:** none of the above, but the same name (the spelling rules of the merge step), the same lift type for lifts, and every point within 30 m of the old shape. This catches one drawn again from scratch. Of a run area only the outer outline counts, so an island of trees added inside it changes nothing.
5. **new:** nothing matches, so a new id is made.

**Splits and joins** are recorded even when too little is shared to keep the id, so saved data can still follow a feature to where it went:
- A new id gets `split_from` (decision `split`) if at least 50% of the new feature's own objects came from that old id.
- An old id nothing matched becomes `merged`, with `merged_into` set, if at least 50% of its objects are now in that one feature.
- For example, a run of 4 ways split 3+1: the larger piece keeps the id and the smaller one gets `split_from`. Three 1-way runs joined into one: each is only a third of the result, so it gets a new id, and all three become `merged` into it. A 3-way run split into three single ways: none keeps the id, which is retired, and each piece gets `split_from`.

Any other active id that nothing matched becomes `retired`. Its row and history stay, so old references still resolve and `last_geom` shows where it was.

**Review files** (`out/feature_ids_review.csv` and `.html`): every decision except `exact`, and every retired or merged id, with openstreetmap.org links to the objects before and after and a map link. A load in which every decision is `exact` has nothing to list and leaves the files of the load before it. The first load of all lists only a sample of each kind, because every id is new.

Find a run by an OSM way it contains, now or in the past:

```sql
SELECT f.feature_id, f.status, f.name, m.last_seen_snapshot
FROM registry.feature_members AS m JOIN registry.features AS f USING (feature_id)
WHERE m.osm_type = 'w' AND m.osm_id = 4271938;
```

To see what the next load would decide without changing anything:

```bash
python osm_data/feature_ids.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data" --report
```

## How it works
1. **Download** (`download_osm.py`):
   - Fetches Geofabrik's `us` and `canada` extracts (~19 GB) and checks each against its `.md5`.
   - On later runs it updates them with `pyosmium-up-to-date` instead.
   - Confirms both are at the same snapshot time.
2. **Merge** (filter script, temporary): combines the two files so features that cross the border stay complete.
3. **Runs:** `osmium tags-filter` pulls out `piste:type=downhill`.
4. **Zones:**
   - Buffers runs by 10 mi, each in its local UTM projection, so distances are accurate everywhere.
   - Also draws a coarse 11-mile zone for the next step.
5. **Pass 1:** `osmium extract --strategy smart` keeps everything with a point inside the coarse zone. Multipolygon and boundary relations (forests, lakes, protected areas) are kept complete.
6. **Pass 2:**
   - Finds large areas that overlap the zone but have no point inside it, such as a national forest or the state around an inland resort.
   - Then fetches them complete with `osmium getid -r`.
7. **Trim:** converts to GeoPackage with GDAL and keeps only features that intersect the exact 10-mile zone.

## Cost (full US + Canada)
**Run features** (2026-12-25): `run_features.py` takes 4 min 4 s and 0.9 GB of memory for 32,909 runs in 1,113 batches, and writes `run_features.gpkg` (31 MB, 340,000 links) and review files of about 40 MB.

**Elevation and database** (2026-12-25): `elevation.py` takes 16 min 49 s and 2.6 GB of memory, and writes `ski_elevation.gpkg` (5.5 GB, most of it `way_samples`; the 5.2 million grid cells of the run areas and their paths add about 1.1 GB). `load_database.py` takes 13 min 15 s; the database then holds 11 GB.

**Elevation models** (first run, 2026-11-29): `download_dem.py` took about 2 h 15 min: half an hour of catalog queries (the USGS API often answers with 504 timeouts; requests retry) and 1 h 45 min of downloads. Adding LidarBC and DOGAMI took another 23 minutes (LidarBC: 844 cells, 390 MB; DOGAMI: 371 cells, 230 MB, about 2–3 s per exportImage). It keeps 10.4 GB in 23,114 cells under `dem/`. A rerun that only re-reads the cells takes about 30 minutes.

Measured on the first full run (snapshot 2026-11-08), on a 12-core Mac with 16 GB RAM.
- **Kept between runs:** 32 GB.
  - `raw/`: the two country files, 17.5 GB. They stay so they can be updated.
  - `out/`: results, 14 GB. Almost all of it is `features_near_runs.gpkg` (12.3 GB); `near_runs.osm.pbf` is 2.1 GB.
  - `work/`: about 5 MB after a run.
- **Peak while filtering:** roughly 55 GB, during pass 2. At that point the temporary merged file (17.5 GB), the candidate areas file (6.1 GB) and a node index all exist at once. With `--keep-work`, about 72 GB stays until a rerun without it cleans up.
- **While updating:** `pyosmium-up-to-date` briefly writes a second copy of the file it's updating (up to ~12 GB for the US).
- **Time:**
  - First download: 32 min (~10 MB/s).
  - Filter: 1 h 12 min. The longest step is pass 2's scan of 33 million candidate areas (36 min).
  - Checks: about 15 min.
  - Daily update: usually seconds, longer if Geofabrik is slow to respond.

## Checking the results
**Elevation**, checked on the first run: 200 random points on US ski ways match the USGS point elevation service (`epqs.nationalmap.gov`) to a median of 0.15 m on 1 m data (90% within 0.6 m) and 0.9 m on 10 m data. The Jackson Hole Aerial Tram rises 1,245 m between its OSM end points (about 1,260 m published, base to summit). OSM `ele` tags on 1,108 peaks and lift stations differ from the DEM by a median of 5.4 m. Review the flags in `out/elevation_review.html`.

**Steepness bands**, checked 2026-12-23: for 300 randomly picked runs, five of the sixteen columns were worked out again in SQL from the samples in `terrain.way_samples`. They match the stored ones to within 1.2 points (stored angles are rounded to 0.01°, so a sample at the edge of a band can land on the other side). Adding the bands changed no other column of `way_elevation`.

```bash
python osm_data/check_outputs.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```
For the full set of checks, run the filter with `--keep-work` first. Without it, the "exactness" and "pass 2" checks are skipped, because the files they compare against have been cleaned up.

This checks:
- Every run is inside the zone.
- The zone edge is 10 mi from the nearest run.
- In random samples, kept features are within 10 mi and dropped features are not.
- Large areas found by pass 2 reached the final file.
- State and province outlines are present.
- No way in the output is missing nodes.

When testing on a single-state Geofabrik extract, the state outline check usually fails. That's expected: those extracts cut off parts of the state's own border, so its shape can't be built. The full US file doesn't have this problem.

## Accuracy and known limitations
- **Distances:** accurate to about 50 m (0.3% of 10 mi). Circles are drawn with straight segments, and GEOS simplifies long lines slightly when buffering.
- **Long straight lines:** a plain line (not an area) can be missed if it crosses into the 10-mile zone along a segment longer than about a mile with no vertex inside the 11-mile margin, for example a very straight power line. Areas are not affected.
- **Broken areas:** areas that are broken in OSM itself, such as a forest outline with a gap, can't be built into shapes. They're counted in `work/area_errors.log`.
