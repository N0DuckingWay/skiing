"""The words of the process pages, which say how the data and the difficulty model were made.

process_pages.py turns them into a page per step. Every sentence of those pages is here and none is there, so
whoever changes a script finds all words about it in one place. No file is read or written here.

No number is typed in a text, neither in digits nor as a word from "three" upwards, because nobody would update
it. A text holds a placeholder instead, and process_pages.py fills it in:

    {merge_features.LINE_GAP_M}          a constant: the value that the record of the data holds, else today's
    {len(elevation.BAND_COLUMNS)}        how many entries a constant has
    {settings.miles}                     a place in the record (manifest) of the step

Nothing else may stand in the braces, not even a format such as ":g": a page with a brace left on it is not written.

Digits in a name are fine (R01, MRDEM-30, file names). Anything else with a number in it goes in backticks, which
the page shows as code: `1/3 arc-second`. In WORDS some texts also have slots such as {time}, which the code
fills in; they have no dot.

CHECKED holds, for every script, the md5 of the file whose text was last compared with it. After a change of a
script, read its text here against it, then write the new md5 (process_pages.py --report prints it).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Setting:
    """A setting of a step, shown with its value and what it means.

    Attributes:
        label: The name of the constant, or plain words where there is no constant.
        module: The module that holds the constant. Empty when only the record of the step knows the value.
        path: Where the record of the step holds the value, with dots between the names; a whole number is a place in
            a list ("rules.spacing_m.0"). Empty for a constant that is recorded under its own name in lower case, in
            "rules" or "settings", or not at all.
    """

    label: str
    module: str = ""
    path: str = ""


@dataclass(frozen=True)
class Step:
    """One page: a step of the work, or a subject such as the limits.

    Attributes:
        key: The address of the page ("#merge").
        title: Its heading.
        scripts: File names of the scripts and helpers it is about, without their folder.
        what: What the step does.
        why: Why it is done.
        reads: The files it reads: (path below the data folder, what it holds).
        writes: The files it writes, in the same form.
        manifest: Path of the record the step leaves, below the data folder, or None.
        settings: Its settings.
        facts: Counts of this run: (label, place of one value in the record). Lists are shown by process_pages.TABLES.
        checks: What the step makes sure of.
        review: Paths of the files that let a person check what it did.
        more: Further paragraphs, which are on no other page: (heading, text).
        compared: The record whose hash covers the scripts of this step, when it is not its own.
    """

    key: str
    title: str
    scripts: tuple[str, ...]
    what: str
    why: str
    reads: tuple[tuple[str, str], ...]
    writes: tuple[tuple[str, str], ...]
    manifest: str | None = None
    settings: tuple[Setting, ...] = ()
    facts: tuple[tuple[str, str], ...] = ()
    checks: tuple[str, ...] = ()
    review: tuple[str, ...] = ()
    more: tuple[tuple[str, str], ...] = ()
    compared: str | None = None


STEPS: tuple[Step, ...] = (
    Step(
        key="overview", title="Overview", scripts=("common.py",),
        what="These pages show how the data and the results were made: one page per step, in the order in which the steps are "
             "run. Each says what a step does and why, what it reads and writes, its settings, the counts of this run, and what "
             "was checked.",
        why="A rating is only worth as much as the data behind it. Whoever wants to rely on a number, or doubts it, can follow "
            "it back to the map from here.",
        reads=(), writes=(),
        more=(
            ("Where the numbers come from", "None of the numbers on these pages is typed by hand. Each script writes a record of "
             "its run beside its data, with its settings and counts, and the pages read these records. A value that a record "
             "does not hold is read from the code as it is today, and marked. The two can differ when a script was changed after "
             "it last ran; the page of the step then says so."),
            ("Words used here", "A run is a downhill ski run. A feature is anything on the map: a run, a lift, a forest, a "
             "stream. OSM is OpenStreetMap, the free map that all of this starts from. A tag is a note that a mapper attached to "
             "a feature, such as `piste:difficulty=easy`. A way is a line in OSM, and a relation is a list of ways that belong "
             "together, such as a route."),
            ("When a step is repeated", "The scripts can be run again at any time. One that finds its result up to date does "
             "nothing. A result is first written under another name and gets its own name only when it is complete, so an "
             "interrupted run never leaves half a file."),
        )),
    Step(
        key="download", title="Download the map", scripts=("download_osm.py",),
        what="Downloads the OpenStreetMap data of the US and Canada from Geofabrik, which offers it for free and renews it every "
             "day. The first time it fetches the whole files. After that it fetches only what changed and works it into them.",
        why="OpenStreetMap has the runs and lifts of both countries, with the difficulty ratings that the model learns from. "
            "Everything after this step is made from these files.",
        reads=(),
        writes=(("raw/us.osm.pbf", "the map of the US"), ("raw/canada.osm.pbf", "the map of Canada"),
                ("raw/manifest.json", "the record: the files, the moment they show the map at, and how each was refreshed")),
        manifest="raw/manifest.json",
        settings=(Setting("GEOFABRIK", "download_osm"), Setting("MAX_ATTEMPTS", "download_osm"),
                  Setting("MAX_UPDATE_ROUNDS", "download_osm")),
        facts=(("The files show the map as it was at", "snapshot"), ("Last refreshed", "updated")),
        checks=("A file that was downloaded whole must have the checksum that Geofabrik states for it. Otherwise it is "
                "downloaded again, up to {download_osm.MAX_ATTEMPTS} times in all.",
                "Both files must show the map at the same moment. If one is behind, it is refreshed once more; if they still "
                "differ, the script stops."),
        more=(
            ("Why both files must be of the same moment", "Features at the border are in both files. The next step puts the "
             "files together and keeps such a feature once, which works only when both hold the same version of it."),
            ("Licence", "The map data is © OpenStreetMap contributors, under the Open Database License. Whatever shows data from "
             "it must say so."),
        )),
    Step(
        key="filter", title="Keep what lies near a run", scripts=("filter_near_runs.py", "check_outputs.py"),
        what="Finds every downhill run, draws a zone of {settings.miles} miles around all of them, and keeps every feature that "
             "has any part inside this zone.",
        why="The downloaded files hold the whole of both countries. What matters here are the runs and what surrounds them: "
            "lifts, forests, cliffs, streams, paths. The zone is wide, so that nothing that belongs to a resort is lost.",
        reads=(("raw/us.osm.pbf", "the map of the US"), ("raw/canada.osm.pbf", "the map of Canada")),
        writes=(("out/runs.osm.pbf", "the runs, in the format of OSM"), ("out/runs.gpkg", "the runs, as map layers"),
                ("out/zone_10mi.gpkg", "the zone around the runs"),
                ("out/near_runs.osm.pbf", "everything near the runs, in the format of OSM"),
                ("out/features_near_runs.gpkg", "everything inside the zone, as map layers"),
                ("out/manifest.json", "the record: settings, moment of the map, counts")),
        manifest="out/manifest.json",
        settings=(Setting("Distance from a run, in miles", path="settings.miles"),
                  Setting("Extra width of the zone in the first pass, in miles", path="settings.margin_miles"),
                  Setting("Tag that makes a run", path="settings.run_filter"),
                  Setting("SIMPLIFY_DEG", "filter_near_runs"), Setting("SIMPLIFY_SLACK_M", "filter_near_runs"),
                  Setting("TILE_DEG", "filter_near_runs"), Setting("TOLERANCE_M", "check_outputs")),
        facts=(("The map as it was at", "input_snapshot"), ("Runs, run areas and run routes found", "run_geometries"),
               ("Separate parts of the zone", "zone_areas"), ("Areas looked at in the second pass", "pass2.areas_read"),
               ("Those large enough to be missed by the first pass", "pass2.large_areas"),
               ("Large areas that reach into the zone", "pass2.overlapping")),
        checks=("The files must show the map at the same moment, or the script stops.",
                "At least one run must be found, and at least one feature must lie inside the zone.",
                "When the settings are not those of the last run, the script stops and asks for `--force`, so that files made "
                "with different settings never lie side by side.",
                "`check_outputs.py` looks at the finished files. It is run by hand and only prints what it finds, PASS or FAIL. "
                "It writes no file, so this page cannot say how it went."),
        more=(
            ("Why there are two passes", "The first pass takes every feature that has a point inside a slightly wider, "
             "simplified zone. That misses large areas: a national forest can cover a whole resort without having a single point "
             "near it. So the second pass looks for large areas that overlap the zone and fetches them complete. At the end "
             "everything is trimmed to the exact zone."),
            ("Distances", "The zone is drawn around each run in the map projection of its own region, so that a mile is a mile "
             "in Alaska as well as in Vermont."),
            ("The layers", "The result has the layers of every map file after it: `points`, `lines`, `multilinestrings` "
             "(routes), `multipolygons` (areas) and `other_relations`."),
            ("What check_outputs.py looks at", "Whether well-known resorts have runs. Whether every run lies in the zone, and "
             "the edge of the zone lies {settings.miles} miles from the nearest run, give or take {check_outputs.TOLERANCE_M} m. "
             "Whether features picked at random were rightly kept or left out. Whether the large areas of the second pass and "
             "the outlines of states and provinces are there. And whether any line has lost a point. The checks of single "
             "features and of the second pass need the temporary files, which `filter_near_runs.py --keep-work` keeps."),
        )),
    Step(
        key="clean", title="Keep skiing and nature", scripts=("clean_features.py",),
        what="Keeps what has to do with skiing or with nature and drops the rest, such as houses, shops, streets and lakes. A "
             "feature stays if at least one of the rules below fits it. A feature that stays is not changed, with one exception: "
             "clearcuts are cut out of the forests around them.",
        why="Most of what lies near a run says nothing about the run. The smaller file is quicker to work with, and there is a "
            "rule for everything in it.",
        reads=(("out/features_near_runs.gpkg", "everything inside the zone"),),
        writes=(("out/ski_nature.gpkg", "the features that were kept, in the same layers"),
                ("out/ski_nature.json", "the record: counts per layer and per rule")),
        manifest="out/ski_nature.json",
        settings=(Setting("NON_SKI_PISTE_TYPES", "clean_features", "non_ski_piste_types"),
                  Setting("WATER_NATURAL", "clean_features", "dropped_water_natural"),
                  Setting("WATERWAYS", "clean_features", "waterways"), Setting("VEGETATION_LANDUSE", "clean_features"),
                  Setting("VEGETATION_LANDCOVER", "clean_features"), Setting("WETLANDS", "clean_features"),
                  Setting("SKI_VALUE_WORDS", "clean_features"), Setting("SKI_TRAIL_NAME_WORDS", "clean_features"),
                  Setting("NOT_SKI_TRAIL_NAME_WORDS", "clean_features")),
        facts=(("The map as it was at", "input_snapshot"), ("Clearcuts", "clearcuts.clearcut_areas"),
               ("Forests that lost a part to them", "clearcuts.forest_polygons_cut"),
               ("Forests that were clearcut as a whole", "clearcuts.forest_polygons_removed"),
               ("Forest taken away, in square kilometres", "clearcuts.forest_km2_removed")),
        checks=("Every layer of the new file must hold exactly as many features as the rules let through. Otherwise the script "
                "stops.",),
        more=(
            ("Clearcuts", "A clearcut is land on which the trees were felled. It is not forest, although it is often mapped on "
             "top of one. So a clearcut is not kept as forest, and its shape is cut out of the forests that overlap it. Runs, "
             "ski areas and other features that a ski rule keeps are never cut."),
            ("Water", "Streams and rivers are kept as lines. Lakes, ponds and bays are dropped, and so are rivers drawn as "
             "areas."),
            ("Routes", "A route has one rule of its own, whatever else fits it. Its `piste:type` must name a kind of skiing. If "
             "it has none, the route must be a ski or lift route, be open to skis, or have a name that says it is a ski trail. "
             "This keeps out the many hiking and bus routes that pass a resort."),
            ("No list to review", "This step only drops features and joins none, so it writes no list of changes. "
             "`clean_features.py --report` prints how many features each rule fits and writes nothing."),
        )),
    Step(
        key="merge", title="Join the pieces of one feature", scripts=("merge_features.py",),
        what="Joins features that are one thing in reality but several objects in OSM: a run cut in pieces at every lift "
             "crossing, a gondola drawn in two sections, a river made of many ways. Two pieces are joined only when their name, "
             "their place and their kind all match.",
        why="Without this step a run would be rated in pieces, and its length, its drop and its steepest part would be those of "
            "a piece.",
        reads=(("out/ski_nature.gpkg", "the features kept by the step before"),
               ("out/near_runs.osm.pbf", "which ways belong to which route")),
        writes=(("out/ski_nature_merged.gpkg", "the map after joining; every joined feature lists the OSM objects it is made of"),
                ("out/ski_nature_merged.json", "the record: rules and counts"),
                ("out/merge_review.html", "the joined features and the near misses, as a page that can be searched"),
                ("out/merge_groups.csv", "after: a line per joined feature"),
                ("out/merge_pieces.csv", "before: a line per object that went into one"),
                ("out/merge_near_misses.csv", "features that touch but were not joined, and why")),
        manifest="out/ski_nature_merged.json",
        settings=(Setting("LINE_GAP_M", "merge_features"), Setting("POLY_GAP_M", "merge_features"),
                  Setting("SHARED_NODE_M", "merge_features"), Setting("COPY_WITHIN_M", "merge_features"),
                  Setting("COPY_SHARE", "merge_features"), Setting("TWIN_LENGTH_RATIO", "merge_features"),
                  Setting("TWIN_APART_M", "merge_features"), Setting("TWIN_OVERLAP_SHARE", "merge_features"),
                  Setting("QUALIFIER_WORDS", "merge_features", "rules.qualifiers"), Setting("ABBREVIATIONS", "merge_features"),
                  Setting("DIFFICULTY_ORDER", "merge_features"), Setting("SEPARATE_WATERWAYS", "merge_features"),
                  Setting("METRIC_CRS", "merge_features"), Setting("AREA_CRS", "merge_features")),
        facts=(("The map as it was at", "input_snapshot"),
               ("Downhill runs that were in pieces", "summary.by_kind.lines piste:downhill.groups"),
               ("Pieces they were in", "summary.by_kind.lines piste:downhill.pieces"),
               ("Lines without a name that took the name of their route", "matching.lines.inherited_names"),
               ("Routes that were the same as their ways", "matching.lines.relations_absorbed"),
               ("Lines that were a second drawing of another", "matching.lines.copies_dropped"),
               ("Short links drawn where two pieces did not quite meet", "matching.lines.connectors")),
        checks=("A joined line must be as long as its pieces and the links between them, within "
                "{merge_features.LENGTH_TOLERANCE} of its length. A joined area must be at least as large as its largest piece "
                "and no larger than all pieces together.",
                "Looking for pieces a second time, in the result, must find none.",
                "No object may be part of two joined features.",
                "Every layer must have as many features as before, less the pieces, plus the joined features.",
                "If any of this fails, the map file is not written."),
        review=("out/merge_review.html", "out/merge_groups.csv", "out/merge_pieces.csv", "out/merge_near_misses.csv"),
        more=(
            ("The same name", "Capitals, accents, punctuation and common abbreviations make no difference (Mt and Mount). "
             "Neither does a small misspelling: a letter or two in longer names. But words that tell two runs apart must agree: "
             "upper and lower, the points of the compass, numbers and single letters. So Upper Cruiser and Lower Cruiser stay "
             "two runs."),
            ("The same place", "Of two lines, one must end within {merge_features.LINE_GAP_M} m of the other. Two areas must lie "
             "within {merge_features.POLY_GAP_M} m of each other. Distances are measured on the ground."),
            ("The same kind", "Downhill runs are joined with downhill runs, a chairlift with a chairlift, a stream with a river, "
             "a wood with a forest, grass with a meadow. Waterfalls stay on their own."),
            ("Lifts", "Two sections of a lift must meet end to end. Two lifts of the same name that run side by side, no more "
             "than {merge_features.TWIN_APART_M} m apart, are twins and stay two lifts."),
            ("A run drawn twice", "A line is taken for a second drawing of another when a share of at least "
             "{merge_features.COPY_SHARE} of its length lies within {merge_features.COPY_WITHIN_M} m of it. Its tags are kept "
             "and its line is dropped."),
            ("Routes", "A way without a name takes the name of its route, if it is in only one that has a name. A route whose "
             "ways all carry its name is the same thing as those ways, and is joined into them."),
            ("When the pieces disagree", "The hardest difficulty rating wins. Where a tag can hold several values, all are kept. "
             "A run is gladed, lit or has snowmaking if any piece says so. For everything else the longest or largest piece "
             "decides. Every disagreement is kept in the column `merge_conflicts`."),
            ("What is never joined", "Points, features without a name, and the area of a run with its line."),
        )),
    Step(
        key="dem", title="Download the heights", scripts=("download_dem.py",),
        what="Fetches the height of the ground around every run, lift and other ski way, from free elevation models of the US, "
             "Canada, British Columbia and Oregon. Every place gets the best model that has data there.",
        why="OSM is a flat map: it says where a run lies, not how steep it is. That can only be learned from the heights of the "
            "ground.",
        reads=(("out/ski_nature_merged.gpkg", "the ski ways, from the map after joining"),),
        writes=(("dem/need_area.gpkg", "the area that needs heights"),
                ("dem/dem_index.gpkg", "where each piece of a model lies and where it has data; the pieces are in folders beside "
                 "it"),
                ("dem/catalog.json", "the answers of the catalogs, kept so that they need not be asked again"),
                ("dem/lidarbc_index.gpkg", "the list of the tiles of British Columbia"),
                ("dem/manifest.json", "the record: settings, sources, counts"),
                ("out/dem_coverage.csv", "for every resort, how much of its ski ways is covered at which resolution")),
        manifest="dem/manifest.json",
        settings=(Setting("WIDE_BUFFER_M", "download_dem", "settings.buffer_m"),
                  Setting("NARROW_BUFFER_M", "download_dem", "settings.narrow_buffer_m"), Setting("CELL_PX", "download_dem"),
                  Setting("OVERLAP_PX", "download_dem"), Setting("VALID_BLOCK_M", "download_dem"),
                  Setting("KEEP_MARGIN_M", "download_dem"), Setting("LIDARBC_MAX_RES_M", "download_dem")),
        facts=(("The map as it was at", "input_snapshot"), ("Area that needs heights, in square kilometres", "need_area_km2"),
               ("Part of it without heights from any source, in square kilometres", "uncovered_km2"),
               ("Pieces of elevation models", "cells"), ("Their size on disk", "bytes")),
        checks=("The script stops when no source has heights for the area.",
                "It measures how much of the area no source covers, which is one of the counts above.",
                "A piece that is on disk is used again only if it was cut for the same area."),
        review=("out/dem_coverage.csv",),
        more=(
            ("Which model is used where", "The models are asked in the order of the table. A place is fetched from a model only "
             "where no better one has data, so the coarse ones fill the gaps. All of them show the bare ground, without trees "
             "and buildings."),
            ("Only what is needed", "The models cover whole countries. Only the pieces around the ski ways are copied, each up "
             "to {settings.cell_px} pixels wide and high. Runs and lifts get {download_dem.WIDE_BUFFER_M} m of ground on every "
             "side, other ski ways and the outlines of resorts {download_dem.NARROW_BUFFER_M} m."),
            ("Heights are not changed", "A piece keeps the grid of its model. Nothing is averaged or resampled; heights given in "
             "feet are converted to metres."),
            ("Two zero levels", "US models count heights from a zero level called `NAVD88`, Canadian ones from `CGVD2013`. The "
             "two are not converted into each other. Within one run this hardly ever matters, and the next step flags the few "
             "ways that have heights of both."),
            ("Where the data is coarse", "For some resorts there is no free, detailed model. Short steep pitches are smoothed "
             "away there, so their runs look gentler than they are. The review file says for every resort which resolution it "
             "has."),
            ("Run time", "The time above is that of the last run. Pieces that are on disk are kept, so a later run fetches only "
             "what is missing."),
        )),
    Step(
        key="elevation", title="Measure heights and slopes", scripts=("elevation.py",),
        what="Lays every ski way on the elevation models and measures it: heights, drop, ascent and descent, grades, and, for "
             "runs and lifts, the slope of the ground and the direction it faces at every point.",
        why="The difficulty model learns from these figures. They describe a run as a skier meets it: how steep it is, for how "
            "long, and whether the hill falls away to the side.",
        reads=(("out/ski_nature_merged.gpkg", "the ski ways"),
               ("dem/dem_index.gpkg", "the pieces of the elevation models")),
        writes=(("out/ski_elevation.gpkg", "a line of figures per ski way, their profiles, and every measured point"),
                ("out/ski_elevation.json", "the record: rules and counts"),
                ("out/elevation_review.html", "every flagged way with its profile and its link to OSM"),
                ("out/elevation_review.csv", "the same as a table")),
        manifest="out/ski_elevation.json",
        settings=(Setting("SAMPLE_KINDS", "elevation"), Setting("MIN_SPACING_M", "elevation", "rules.spacing_m.0"),
                  Setting("MAX_SPACING_M", "elevation", "rules.spacing_m.1"), Setting("SLOPE_HALF_M", "elevation"),
                  Setting("FLAT_DEG", "elevation"), Setting("SLOPE_BAND_EDGES", "elevation"),
                  Setting("SLOPE_OVER_DEG", "elevation"), Setting("GRADE_WINDOW_M", "elevation"),
                  Setting("ASCENT_STEP_M", "elevation"), Setting("HYSTERESIS_M", "elevation"), Setting("UPHILL_M", "elevation"),
                  Setting("LIFT_REVERSED_M", "elevation"), Setting("STEEP_PCT", "elevation"),
                  Setting("COARSE_RES_M", "elevation"), Setting("FINE_RES_M", "elevation"),
                  Setting("ELE_TAG_TOLERANCE_M", "elevation"), Setting("ELE_RANGE_M", "elevation")),
        facts=(("The map as it was at", "input_snapshot"), ("Ski ways measured", "summary.ways"),
               ("Those with heights", "summary.with_heights"), ("Run "
                "lines", "summary.by_kind.run"), ("Lifts", "summary.by_kind.lift"),
               ("Points with a slope", "summary.terrain_samples"),
               ("Points at which the slope was measured in two ways", "summary.along_slope_check.n"),
               ("Middle difference between the two, in degrees", "summary.along_slope_check.median_gap_deg"),
               ("Difference at the `90th percentile`, in degrees", "summary.along_slope_check.p90_gap_deg"),
               ("Peaks and lift stations whose height is also in OSM", "summary.ele_tags.points_compared"),
               ("Middle difference from OSM, in metres", "summary.ele_tags.median_abs_diff_m"),
               ("Difference from OSM at the `90th percentile`, in metres", "summary.ele_tags.p90_abs_diff_m"),
               ("Lines in the review files", "review_rows")),
        checks=("There must be one line of figures for every ski way.",
                "All heights must lie in the range of `ELE_RANGE_M`, and a way without heights must carry the flag `no_data`.",
                "The slope along a run is measured in two ways that share no formula: from the profile, and from the slope of "
                "the ground and the direction of the run. On fine data their middle difference must be under "
                "{elevation.ALONG_CHECK_DEG} degrees. A mistake in a direction or a sign would show here.",
                "The shares of the steepness bands must lie between none and all of the run, add up, and be there for exactly "
                "the ways that have a slope. A run can never be steeper along its line than the ground is.",
                "If any of this fails, nothing is written."),
        review=("out/elevation_review.html", "out/elevation_review.csv"),
        more=(
            ("From a line to a profile", "Points are set along the line as close together as the pixels of the elevation model, "
             "but never closer than {elevation.MIN_SPACING_M} m. The height of each comes from the best model that has data "
             "there."),
            ("Grades, ascent and descent", "A grade is the drop over {elevation.GRADE_WINDOW_M} m of the way, so a single bump "
             "does not count as steep. For ascent and descent, ups and downs smaller than {elevation.HYSTERESIS_M} m are "
             "ignored."),
            ("Slope and aspect", "The slope is the steepest angle of the ground at a point, whatever the direction of the run. "
             "It is worked out from the heights {elevation.SLOPE_HALF_M} m to each side; where the pixels are larger than that, "
             "from the next pixels. The aspect is the direction the ground faces, counted from true north. Ground under "
             "{elevation.FLAT_DEG} degrees faces nowhere, so its aspect stays empty."),
            ("The ground and the run", "A path that crosses a steep face is flat to ski, although the ground is steep. So two "
             "angles are kept. One is the slope of the ground (columns `slope_...`), the other the slope along the run (columns "
             "`along_...`). A further figure, `cross_...`, says how much the ground falls away to the side."),
            ("Steepness bands", "The bands say how much of a run is how steep, as a share of its length: once for the ground and "
             "once along the run, {len(elevation.BAND_COLUMNS)} columns in all. Stretches below the lowest band, and those along "
             "the run that climb, are in no band, so the shares need not add up to the whole run."),
            ("Which way is down", "OSM does not always draw a run from top to bottom. So every part of a run is taken to lead "
             "downhill, whichever way it was drawn."),
            ("Lifts", "The profile of a lift is that of the ground under its cable. Only the heights of its ends say something "
             "about the lift."),
            ("How to run it for real", "The conversion between map projections needs correction grids from the internet. Without "
             "them heights change slightly on some runs and no error is raised. That is why the command below switches them on "
             "with `PROJ_NETWORK=ON`."),
        )),
    Step(
        key="surroundings", title="Measure the surroundings", scripts=("run_features.py",),
        what="Measures for every run how much of it lies inside or near a forest, rock, a glacier, a cliff, water, a lift, "
             "another run and more, and puts the figures of the step before beside them.",
        why="A run through trees or beside a cliff is another run than one of the same slope in the open. These shares let the "
            "model, and later the app, see the difference.",
        reads=(("out/ski_nature_merged.gpkg", "the runs and everything around them"),
               ("out/ski_elevation.gpkg", "the heights and slopes of the runs")),
        writes=(("out/run_features.gpkg", "a line of shares per run, and which feature of the map each share comes from"),
                ("out/run_features.json", "the record: rules, mean shares, counts"),
                ("out/run_features_review.html", "every run with its largest shares and links to OSM"),
                ("out/run_features_review.csv", "the same as a table")),
        manifest="out/run_features.json",
        settings=(Setting("EDGE_M", "run_features"), Setting("NEAR_M", "run_features"), Setting("STEP_M", "run_features"),
                  Setting("RUN_KINDS", "run_features"), Setting("CELL_DEG", "run_features"),
                  Setting("CLIP_MARGIN_M", "run_features")),
        facts=(("The map as it was at", "input_snapshot"), ("Runs measured", "summary.runs"), ("Run "
                                                                                               "lines", "summary.by_kind.run"),
               ("Run areas", "summary.by_kind.run_area"), ("Run routes", "summary.by_kind.run_route"),
               ("Links between a run and a feature beside it", "summary.links"),
               ("Runs mostly in forest that are not tagged as gladed", "summary.review_flags.forest_not_gladed"),
               ("Runs tagged as gladed with little forest", "summary.review_flags.gladed_little_forest"),
               ("Middle width of a run area, in metres", "summary.calibration.run_area_width_m.p50")),
        checks=("There must be one line for every run.",
                "Every share must lie between none and all of the run, and for each type inside and near together must not be "
                "more than all of it.",
                "The length or area that was measured must agree with that of the step before, apart from a small tolerance.",
                "The heights must come from the same map file, or the script stops.",
                "If any of this fails, nothing is written."),
        review=("out/run_features_review.html", "out/run_features_review.csv"),
        more=(
            ("Inside and near", "Inside means more than {run_features.EDGE_M} m inside the area of a type. Near means within "
             "{run_features.NEAR_M} m of a feature of the type and not inside. For one type the two add up to the whole run at "
             "most. Shares of different types overlap: a run can be near a forest and near a lift at once."),
            ("Why these distances", "Runs and forest edges are drawn by hand. A run drawn along the trees therefore lies a few "
             "metres to either side of the mapped edge, by chance. So the first metres inside a forest count as near. The other "
             "limit follows from the width of the runs: half of all run areas are narrower than "
             "{summary.calibration.run_area_width_m.p50} m, so the trees beside a run are usually within half that distance of "
             "its middle line, and somewhat more where the map is inexact. The last table shows that most points outside a "
             "forest that have one in reach are that close to it."),
            ("How it is measured", "A run line gets a point every {run_features.STEP_M} m, and every point counts for its own "
             "stretch of the run. A run area is laid over the areas of each type exactly. Neighbouring areas of a type are first "
             "made one, so that the border between two forests does not count as an edge."),
            ("Other runs", "Run lines are compared with run lines and run areas with run areas. A second drawing of the same run "
             "does not count as another run."),
            ("What is not mapped", "In many resorts nobody has mapped what covers the ground. A share of zero for forest can "
             "mean that there is none, or that nobody drew it. The line `unmapped` of the table says how much of the runs lies "
             "on such ground."),
        )),
    Step(
        key="database", title="Load the database", scripts=("load_database.py", "feature_ids.py"),
        what="Loads the map, the heights and the surroundings into a database on this computer and gives every run and lift an "
             "id that never changes.",
        why="Later parts of the app need answers to questions such as which runs lie near a place, and a database gives them "
            "quickly. And what a skier saves about a run must still find that run after the map was updated, although OSM may "
            "have cut, joined or redrawn it.",
        reads=(("out/ski_nature_merged.gpkg", "the map after joining"), ("out/ski_elevation.gpkg", "heights and slopes"),
               ("dem/dem_index.gpkg", "the pieces of the elevation models"), ("out/run_features.gpkg", "the surroundings of the "
                "runs")),
        writes=(("out/feature_ids_review.html", "the decisions about ids that were not plain, with links to OSM"),
                ("out/feature_ids_review.csv", "the same as a table")),
        settings=(Setting("DEFAULT_DBNAME", "load_database"), Setting("LIFT_TYPES", "load_database"),
                  Setting("KINDS", "feature_ids"), Setting("MIN_OVERLAP", "feature_ids"),
                  Setting("SHAPE_MATCH_M", "feature_ids")),
        checks=("Every table must hold as many rows as its file.",
                "The heights must come from the same map file and hold every column that is needed, or the load stops. If the "
                "file with the surroundings does not belong to these files, it is left out with a warning.",
                "Everything is built beside the present database and takes its place in a single step. When a load fails, the "
                "database stays as it was."),
        review=("out/feature_ids_review.html", "out/feature_ids_review.csv"),
        more=(
            ("Where its record is", "This step leaves no record in the data folder, so this page has no counts. The database "
             "holds them: `osm.load_info` says what was loaded and from which files, and `registry.match_log` holds every "
             "decision about an id."),
            ("Permanent ids", "An id is the number of the OSM object that a run or lift first appeared with. It is never changed "
             "and never given to another one, so it is only a name and says nothing about the OSM object of today."),
            ("Runs that split or join", "When a run was cut in two, the piece that has most of the old one keeps the id, and the "
             "other gets a new id that says where it came from. When two runs became one, it keeps the id of the one it has most "
             "of, and the other id points to it. An id that nothing fits any more is retired, and can come back."),
            ("What the review files hold", "Every decision except those of the first rule. An empty table means that every run "
             "and lift was found again with exactly the same OSM objects. When the database is filled for the first time every "
             "id is new, and the files hold only a sample."),
        )),
)

WORDS: dict[str, str] = {
    # the page as a whole
    "page_title": "How it was made",
    "subtitle": "Built {time}. The numbers are those that the scripts recorded when they ran.",
    "steps": "Steps",
    "previous": "Previous",
    "next": "Next",
    "turn": "Previous and next step",
    "quick_title": "A smoke test, not results",
    "quick_text": "Everything from the training on comes from a --quick run: a smoke test, not results. It only proves that the "
                  "scripts work. The map data and the dataset are those of the full run.",
    "other_title": "Test numbers of other candidates",
    # the parts of every page
    "head_what": "What it does",
    "head_why": "Why",
    "head_files": "What it reads and writes",
    "head_settings": "Settings and rules",
    "head_counts": "Counts of this run",
    "head_checks": "What is checked",
    "head_review": "Files for review",
    "head_commands": "How to run it",
    "head_docstring": "In the words of the script",
    "reads": "It reads",
    "writes": "It writes",
    "no_reads": "It reads nothing from the data folder.",
    "no_checks": "This step has no checks of its own.",
    "no_review": "This step writes no file for review.",
    "review_missing": "missing or empty",
    "commands_note": "Run it from the main folder of the project, with the Python of the `coding-projects` environment.",
    "docstring": "{script}, as its code describes it",
    "command": 'python {folder}/{script} --data-dir "<data folder>"',
    "command_elevation.py": 'PROJ_NETWORK=ON python {folder}/{script} --data-dir "<data folder>"',
    "command_feature_ids.py": 'python {folder}/{script} --data-dir "<data folder>" --report',
    # what is said about a record, a value or a script
    "not_recorded": "not recorded",
    "no_record": "No record of this step was found ({path}).",
    "other_candidates": "The record of this step belongs to other candidates ({path}).",
    "from_manifest": "the record of the data",
    "from_code": "from today's code; the data file does not record it",
    "mark_note": "from today's code; the data file does not record it",
    "code_now": "the code now says {value}",
    "same_meaning": "see the line above",
    "script_same": "The scripts of this step are still those that made the data.",
    "script_changed": "Note: this script changed after the data was made. Settings that the record holds are shown as they were "
                      "then. The texts on this page, also those that say what a setting means, describe the script as it is now, "
                      "so parts of them may not hold for this data.",
    "script_not_compared": "Whether the scripts of this step changed since the data was made is not compared.",
    "stale": "{script}: this script changed since this text was last checked, so the text may be out of date.",
    "took": "The last run took {time} and finished {finished}.",
    "took_unknown": "Finished {finished}, run time not recorded.",
    "yes": "yes",
    "no": "no",
    # heads of the columns
    "col_file": "File",
    "col_holds": "What it holds",
    "col_setting": "Setting",
    "col_value": "Value",
    "col_meaning": "What it means",
    "col_source": "Where the value is from",
    "col_fact": "What was counted",
    "col_step": "Step",
    "col_reads": "Reads",
    "col_writes": "Writes",
    "col_region": "Region",
    "col_size": "Size",
    "col_snapshot": "The map as it was at",
    "col_action": "How it was refreshed",
    "col_downloaded": "Downloaded",
    "col_layer": "Layer",
    "col_read": "Read",
    "col_kept": "Kept",
    "col_share_kept": "Share kept",
    "col_rule": "Rule",
    "col_keeps": "What it keeps",
    "col_matches": "Features it fits",
    "col_before": "Before",
    "col_replaced": "Pieces joined",
    "col_merged": "Joined features",
    "col_after": "After",
    "col_reason": "Reason",
    "col_means": "What it means",
    "col_pairs": "Pairs",
    "col_model": "Model",
    "col_dataset": "Name in its catalog",
    "col_resolution": "Pixel, in metres",
    "col_datum": "Zero level",
    "col_licence": "Licence",
    "col_attribution": "Credit",
    "col_cells": "Pieces",
    "col_flag": "Flag",
    "col_ways": "Ways",
    "col_band": "Slope",
    "col_ground": "Of the ground",
    "col_along": "Along the run",
    "col_direction": "Direction",
    "col_runs": "Runs",
    "col_share": "Share",
    "col_km": "Length, in km",
    "col_type": "Type",
    "col_counts_as": "What counts as this type",
    "col_line_inside": "Lines: inside",
    "col_line_near": "Lines: near",
    "col_area_inside": "Areas: inside",
    "col_area_near": "Areas: near",
    "col_distance": "Up to this far from the edge, in metres",
    "col_outside": "Points outside the forest",
    "col_inside": "Points inside the forest",
    "col_schema": "Schema",
    # titles of the tables, and how to read them
    "chain_title": "The steps, from the map to the result",
    "chain_note": "What a step writes, a later one reads. Pick a step to see its page.",
    "regions_title": "The files",
    "layers_title": "Features read and kept, by layer",
    "keep_title": "The rules",
    "keep_note": "A feature can fit several rules, so the numbers add up to more than the features kept.",
    "merged_title": "Features before and after, by layer",
    "near_title": "Near misses: pairs that touch and were not joined",
    "near_note": "They are listed so that a person can check whether a pair should have been joined after all.",
    "sources_title": "The elevation models, best first",
    "bands_title": "How steep the runs are: mean share of a run in each band",
    "bands_note": "Every run line counts once, whatever its length. The lines with \"or more\" are sums of the bands above that "
                  "angle.",
    "band": "{low} to {high} degrees",
    "band_over": "{low} degrees or more",
    "flags_title": "What was flagged",
    "flags_note": "A flag changes nothing. It marks a way to look at in the review files.",
    "aspects_title": "Which way the runs face",
    "lengths_title": "Which elevation models the heights come from",
    "types_title": "Mean share of the runs, by type",
    "types_note": "Longer runs count for more here, and larger areas likewise: these are shares of all run lines together, and "
                  "of all run areas together.",
    "calibration_title": "How far points on runs are from the edge of a forest",
    "calibration_note": "Each column looks at the points that have an edge within the largest distance of the table, and says "
                        "which share of them has one within the distance of the line.",
    "schemas_title": "The parts of the database",
    "matching_title": "How a run or lift gets its id",
    "matching_note": "The rules are tried in this order for every run and lift of the new map, and the first that fits decides. "
                     "Runs are only compared with runs, and lifts with lifts.",
    # the rules of clean_features.py
    "keep:natural": "Anything tagged `natural`: woods, single trees, peaks, cliffs, rock, glaciers, wetlands. Not water bodies, "
                    "and not clearcuts that are mapped as forest.",
    "keep:piste": "Anything with a piste tag: runs of every kind, also trails for cross-country skiing and sledging.",
    "keep:lifts": "Lifts with their stations and pylons, also planned and abandoned ones, and funiculars.",
    "keep:ski_areas": "Outlines of ski areas, and places where the sport is skiing.",
    "keep:ski_access": "Anything that is open to skis (`ski`, `xc_ski`), unless the value is `no`.",
    "keep:ski_pois": "Ski shops, rentals, schools and car parks, mountain huts and viewpoints.",
    "keep:ski_tags": "Anything else with a tag that speaks of skiing: ski jumps, snow guns, snowboard and biathlon areas. Names, "
                     "addresses and descriptions are not searched, so Ski Hill Road is not kept for its name.",
    "keep:ski_trails": "Paths and tracks whose name says that they are ski trails.",
    "keep:cutlines": "Straight clearings through a forest, such as firebreaks and some lift lines.",
    "keep:vegetation": "Forest, meadow, grass and other plant cover, and wetlands. Not buildings that carry such a tag.",
    "keep:waterways": "Streams, rivers, waterfalls, canals and ditches, as lines and points.",
    "keep:ski_routes": "Routes: only those for skiing. No other rule applies to a route.",
    # why merge_features.py left a pair apart
    "near:qualifier differs": "The names are alike except for a word that tells two features apart, such as upper and lower, or "
                              "a number.",
    "near:name too different": "The names come close, but differ by more than a small misspelling.",
    "near:different kind": "The names match, but the kinds do not, such as a run and a path.",
    "near:lifts touch mid-way": "A lift ends beside the middle of another, so they are not two sections of one lift.",
    "near:twin lifts": "Two lifts of the same name side by side.",
    "near:relation kept": "A route that shares its name with some of its ways, but not with all of them.",
    "near:drawn twice?": "Two pieces of a joined feature lie side by side. Both were kept, but one may be a second drawing of "
                         "the other.",
    # the flags of elevation.py
    "flag:uphill": "A run that ends at least {elevation.UPHILL_M} m above its start.",
    "flag:lift_reversed": "A lift that ends at least {elevation.LIFT_REVERSED_M} m below its start.",
    "flag:steep": "A run or other ski way with a grade over {elevation.STEEP_PCT}%. Not used for lifts.",
    "flag:coarse": "Some heights come from a model with pixels of more than {elevation.COARSE_RES_M} m, which smooths short "
                   "steep pitches away.",
    "flag:mixed_sources": "The heights come from more than one model.",
    "flag:mixed_datum": "The heights are counted from two different zero levels.",
    "flag:partial_data": "A part of the way has no heights.",
    "flag:no_data": "The way has no heights at all.",
    "flag:ele_tag_mismatch": "A peak or lift station whose height in OSM is more than {elevation.ELE_TAG_TOLERANCE_M} m from the "
                             "measured one.",
    # the types of run_features.py
    "type:forest": "Woods, forests and tree cover. Rows of trees and single trees count as near only.",
    "type:scrub": "Scrub, heath and shrubs.",
    "type:grassland": "Grassland, meadows, grass, fell and tundra.",
    "type:rock": "Bare rock, scree, boulders and shingle.",
    "type:glacier": "Glaciers.",
    "type:wetland": "Wetlands.",
    "type:ski_area": "Outlines of ski areas.",
    "type:terrain_park": "Terrain parks. Those drawn as a line count as near only.",
    "type:cliff": "Cliffs. Those drawn as a line or a point count as near only.",
    "type:water": "Water. Streams, rivers and ditches count as near only. Most lakes were dropped by the cleaning.",
    "type:lift": "Lifts that carry skiers. Near only.",
    "type:other_run": "Other downhill runs. Near only.",
    "type:road_path": "Service roads, tracks, paths and footways. Near only.",
    "unmapped": "Ground that lies in no area of forest, scrub, grass, rock, ice, wetland, cliff or water: nobody has mapped what "
                "covers it.",
    # the database
    "schema:osm": "The map after joining, a table per layer, and a line on what was loaded.",
    "schema:terrain": "The heights, profiles and slopes of the ski ways, the pieces of the elevation models, and the "
                      "surroundings of the runs.",
    "schema:ski": "Views that are ready to use: runs, run areas, run routes, lifts and resorts with their heights, and the "
                  "surroundings of the runs.",
    "schema:registry": "The permanent ids and their history. A load adds to it and never replaces it.",
    "match:exact": "It is made of exactly the same OSM objects as before.",
    "match:overlap": "It shares a part of at least {feature_ids.MIN_OVERLAP} of its OSM objects with those of an id, counted on "
                     "the larger of the two sets.",
    "match:history": "It shares as many with those that an id had at an earlier load. An id that was retired can come back this "
                     "way.",
    "match:name_shape": "It has the same name, for a lift also the same type, and no point of its line is more than "
                        "{feature_ids.SHAPE_MATCH_M} m from the old line: it was drawn again.",
    "match:new": "Nothing fits: it gets a new id.",
}

CHECKED: dict[str, str] = {
    "common.py": "18bd1b43afbd057f3232aa03956c9a11",
    "download_osm.py": "ba81b512fdadafb7c3dcbf64bf8bdca3",
    "filter_near_runs.py": "216e2b26dce9efaf5e6dba6d1b04a55b",
    "check_outputs.py": "cc1a3fc12fe285bb8bb3b00c2ee3dd15",
    "clean_features.py": "2e53fe9820b1d12c17b257a16c4293aa",
    "merge_features.py": "0fbcd772b346aefdccf2c36bc1f89be0",
    "download_dem.py": "9d2fbe105c32883a143cbaacc5bf39d6",
    "elevation.py": "b07e2098ecbc897445f6edc8d41f2991",
    "run_features.py": "1a6dbf1ca62173224634ada63b5412c8",
    "load_database.py": "61d1a269373ff6307dff4d75c90304c0",
    "feature_ids.py": "ff537a0fd852e303eff7c19d1bdbd0cf",
}
