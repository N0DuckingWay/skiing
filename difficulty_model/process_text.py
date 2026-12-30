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

PREDICTORS defines every predictor and METRICS every measure of the results. Texts that belong to a setting, such as
those of the steepness bands, are made from the setting, so that they can't disagree with it. The formulas are those
of model_dashboard.py.

CHECKED holds, for every script, the md5 of the file whose text was last compared with it. After a change of a
script, read its text here against it, then write the new md5 (process_pages.py --report prints it).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import model_config as mc  # noqa: E402
import model_dashboard as md  # noqa: E402
from elevation import SLOPE_BAND_EDGES, SLOPE_OVER_DEG  # noqa: E402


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
        compared: The record whose hash covers the scripts of this step, when it is not its own, or when the scripts it is
            about are on the page of another step.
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


# In the order in which the scripts are run, which the page on provenance lists: no step reads what only a later one writes.
STEPS: tuple[Step, ...] = (
    Step(
        key="overview", title="Overview", scripts=("common.py",),
        what="These pages show how the data and the results were made: one page per step, in the order in which the steps are "
             "run. Each says what a step does and why, what it reads and writes, its settings, the counts of this run, and what "
             "was checked. The last pages are about all steps together: what the numbers do not show, the settings and commands, "
             "and what every measure means.",
        why="A rating is only worth as much as the data behind it. Whoever wants to rely on a number, or doubts it, can follow "
            "it back to the map from here.",
        reads=(), writes=(),
        more=(
            ("Where the numbers come from", "No value of a setting, no count and no number in a sentence is typed by hand here. "
             "Each script writes a record of its run beside its data, with its settings and counts, and the pages read these "
             "records. A value that a record does not hold is read from the code as it is today, and marked. The two can differ "
             "when a script was changed after it last ran; the page of the step then says so. What a setting means is quoted "
             "from the comments in the code."),
            ("Words used here", "A run is a downhill ski run. A feature is anything on the map: a run, a lift, a forest, a "
             "stream. OSM is OpenStreetMap, the free map that all of this starts from. A tag is a note that a mapper attached to "
             "a feature, such as `piste:difficulty=easy`. A way is a line in OSM, and a relation is a list of ways that belong "
             "together, such as a route."),
            ("When a step is repeated", "A script that finds its result up to date does nothing. The download is the exception: "
             "it fetches a newer map, and then all that is made from the map has to be made again. Do not do that once the test "
             "runs were opened; the page \"Data, settings and commands\" says why. A result is first written under another name "
             "and gets its own name only when it is complete, so an interrupted run never leaves half a file."),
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
            ("No list to review", "This step drops features and cuts clearcuts out of forests, and it writes no list of either. "
             "The record holds only the counts. `clean_features.py --report` prints how many features each rule fits and writes "
             "nothing."),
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
             "runs and lifts, the slope of the ground and the direction it faces at every point. A run that is mapped as an "
             "area gets the same figures, from its ground and from one way down it.",
        why="The difficulty model learns from these figures. They describe a run as a skier meets it: how steep it is, for how "
            "long, and whether the hill falls away to the side.",
        reads=(("out/ski_nature_merged.gpkg", "the ski ways"),
               ("dem/dem_index.gpkg", "the pieces of the elevation models")),
        writes=(("out/ski_elevation.gpkg", "a line of figures per ski way, their profiles, the ways down the run areas, and every "
                 "measured point"),
                ("out/ski_elevation.json", "the record: rules and counts"),
                ("out/elevation_review.html", "every flagged way with its profile and its link to OSM"),
                ("out/elevation_review.csv", "the same as a table"),
                ("out/run_area_review.html", "every run area with its steepness and links to the top and bottom of its way down, "
                 "then the run lines that are closed loops, because they may be areas"),
                ("out/run_area_review.csv", "the same as a table")),
        manifest="out/ski_elevation.json",
        settings=(Setting("SAMPLE_KINDS", "elevation"), Setting("MIN_SPACING_M", "elevation", "rules.spacing_m.0"),
                  Setting("MAX_SPACING_M", "elevation", "rules.spacing_m.1"), Setting("SLOPE_HALF_M", "elevation"),
                  Setting("FLAT_DEG", "elevation"), Setting("SLOPE_BAND_EDGES", "elevation"),
                  Setting("SLOPE_OVER_DEG", "elevation"), Setting("GRADE_WINDOW_M", "elevation"),
                  Setting("ASCENT_STEP_M", "elevation"), Setting("HYSTERESIS_M", "elevation"), Setting("UPHILL_M", "elevation"),
                  Setting("LIFT_REVERSED_M", "elevation"), Setting("STEEP_PCT", "elevation"),
                  Setting("COARSE_RES_M", "elevation"), Setting("FINE_RES_M", "elevation"),
                  Setting("ELE_TAG_TOLERANCE_M", "elevation"), Setting("ELE_RANGE_M", "elevation"),
                  Setting("AREA_SAMPLE_KINDS", "elevation"), Setting("AREA_STEP_RANGE_M", "elevation"),
                  Setting("AREA_MIN_CELLS", "elevation"), Setting("PATH_END_SHARE", "elevation"),
                  Setting("PATH_MIN_DROP_M", "elevation"), Setting("PATH_STEP_RANGE_M", "elevation"),
                  Setting("PATH_PATIENCE_M", "elevation"), Setting("PATH_GAIN_M", "elevation"),
                  Setting("PATH_RISE_M", "elevation"), Setting("PATH_WIDE_M", "elevation"), Setting("FEW_PIXELS", "elevation"),
                  Setting("PATH_RISING_MAX_PCT", "elevation"), Setting("PATH_STRAIGHT_MAX_PCT", "elevation")),
        facts=(("The map as it was at", "input_snapshot"), ("Ski ways measured", "summary.ways"),
               ("Those with heights", "summary.with_heights"),
               ("Run lines", "summary.by_kind.run"),
               ("Lifts", "summary.by_kind.lift"),
               ("Run areas", "summary.by_kind.run_area"),
               ("Points measured on run lines, run routes and lifts", "summary.terrain_samples"),
               ("Points at which the slope was measured in two ways", "summary.along_slope_check.n"),
               ("Middle difference between the two, in degrees", "summary.along_slope_check.median_gap_deg"),
               ("Difference at the `90th percentile`, in degrees", "summary.along_slope_check.p90_gap_deg"),
               ("Cells measured on the ground of run areas", "summary.area_samples"),
               ("Middle difference between the two slopes along the paths of the run areas, in degrees",
                "summary.area_check.median_gap_deg"),
               ("Run areas measured in the straight direction, in percent of those with a way down",
                "summary.area_check.straight_pct"),
               ("Peaks and lift stations whose height is also in OSM", "summary.ele_tags.points_compared"),
               ("Middle difference from OSM, in metres", "summary.ele_tags.median_abs_diff_m"),
               ("Difference from OSM at the `90th percentile`, in metres", "summary.ele_tags.p90_abs_diff_m"),
               ("Lines in the review files of the flagged ways", "review_rows")),
        checks=("There must be one line of figures for every ski way.",
                "All heights must lie in the range of `ELE_RANGE_M`, and a way without heights must carry the flag `no_data`, or "
                "`partial_data` if it is a run area of which only the grid found heights. A run area with heights must have a slope.",
                "The slope along a run is measured in two ways that share no formula: from the profile, and from the slope of "
                "the ground and the direction of the run. On fine data their middle difference must be under "
                "{elevation.ALONG_CHECK_DEG} degrees. A mistake in a direction or a sign would show here.",
                "The shares of the steepness bands must lie between none and all of the run, and add up. Those of the ground must "
                "be there for exactly the ways that have a slope. Those along the run must be there for exactly the lines that "
                "have a slope and the areas that have a way down.",
                "A run line can never be steeper along its course than the ground is, and neither can an area that is measured "
                "in the straight direction. This does not hold for an area with a path, which may lie in its steepest part.",
                "The slope along the paths of the run areas is measured in the same two ways, with the same limit. At most "
                "{elevation.PATH_RISING_MAX_PCT}% of the run areas may have a way down that does not lead down, and at most "
                "{elevation.PATH_STRAIGHT_MAX_PCT}% may be measured in the straight direction.",
                "If any of this fails, nothing is written."),
        review=("out/elevation_review.html", "out/elevation_review.csv", "out/run_area_review.html", "out/run_area_review.csv"),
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
            ("Steepness bands", "The bands say how much of a run is how steep: once for the ground and once along the run, "
             "{len(elevation.BAND_COLUMNS)} columns in all. For a run line both are shares of its length. For a run area those of "
             "the ground are shares of its ground, and those along the run are shares of the length of its path. Stretches below "
             "the lowest band, and those along the run that climb, are in no band, so the shares need not add up to the whole "
             "run."),
            ("Which way is down", "OSM does not always draw a run from top to bottom. So every part of a run line is taken to "
             "lead downhill, whichever way it was drawn."),
            ("The ground of a run area", "Some runs are mapped as an area and not as a line; the column `mapped_as` tells the two "
             "apart. A grid is laid over such an area, and the slope is measured in every cell. A cell counts for as much ground "
             "as it has inside the area. The cells of a small area are narrower, so that it gets about "
             "{elevation.AREA_MIN_CELLS} of them too, as far as `AREA_STEP_RANGE_M` allows."),
            ("The way down a run area", "An area does not say how it is skied. So its figures along the run describe one way "
             "down, the most downhill one. The path starts in the highest part of the ground and ends as soon as it is as "
             "low as the lowest; each of these parts is a share of {elevation.PATH_END_SHARE} of the ground. At every step it "
             "goes where the ground falls steepest, and where that leads out of the area, along the outline to the lower side. "
             "It is then measured like a run line. Lines that are drawn through the area are not looked at."),
            ("What stops the path", "The path does not climb out of a hollow. Along the outline it passes rises of less than "
             "{elevation.PATH_RISE_M} m. Humps and ditches that are narrower than about two of its steps it crosses without "
             "noticing them. If it gets no lower for {elevation.PATH_PATIENCE_M} m and finds no way on along the outline, it is "
             "stuck."),
            ("When the path gets stuck", "Then the whole ground is measured in the straight direction from the middle of the "
             "highest part to the middle of the lowest (flag `path_straight`). The bands along the run are shares of the ground "
             "too, and there are no heights of ends, no ascent and no descent. On a wide face this direction can run across the "
             "slope. The figures along the run are then far too gentle, near zero at worst, and those of the ground are the ones "
             "to use."),
            ("Areas without a way down", "Level ground has no way down. Neither has an area whose path gets stuck and whose "
             "highest and lowest parts have their middles in the same place. Their `path_length_m` is empty, and so are the "
             "figures along the run."),
            ("Wide run areas", "On a wide area the path is one way down of many, and the ground includes parts that a skier may "
             "never touch. So neither is a good measure of how hard such a run is. The flag `path_wide` marks the wide areas "
             "that have a way down."),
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
        facts=(("The map as it was at", "input_snapshot"), ("Runs measured", "summary.runs"),
               ("Run lines", "summary.by_kind.run"),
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
            ("Lines and areas", "The column `mapped_as` says whether a run is mapped as a line or as an area. The two are measured "
             "each on its own and never linked, also where a line runs through an area."),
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
        key="resorts", title="Name the resorts", scripts=("resort_names.py",),
        what="Gives runs that touch no named resort outline the name of the resort they most likely belong to, and says how each "
             "name was found. Names that are there already stay.",
        why="The elevation step gives a run the name of the resort outline that it touches. But some runs are drawn past the edge "
            "of the outline, and many resorts have no outline in OSM at all, only a point or a relation with their name.",
        reads=(("out/ski_nature_merged.gpkg", "the runs, the resort outlines, and the points, areas and relations of ski areas"),
               ("openskidata/runs.csv", "the runs of OpenSkiData, with their OSM ids and their ski areas"),
               ("openskidata/ski_areas.csv", "the ski areas of OpenSkiData, with their names and whether they are in use")),
        writes=(("out/run_resorts.gpkg", "a line per run: its resort, how the name was found, where it is from, and whether "
                 "the resort is closed"),
                ("out/run_resorts.json", "the record: rules and counts"),
                ("out/run_resorts_review.html", "every name that was added or corrected, by resort, with links to OSM and OpenSkiMap"),
                ("out/run_resorts_review.csv", "the same as a table, a line per run")),
        manifest="out/run_resorts.json",
        settings=(Setting("OUTLINE_REACH_M", "resort_names"), Setting("SITE_REACH_M", "resort_names"),
                  Setting("MEMBER_M", "resort_names"), Setting("FAR_M", "resort_names"),
                  Setting("SAME_NAME_SCORE", "resort_names")),
        facts=(("The map as it was at", "input_snapshot"), ("Runs, run areas and run routes", "summary.runs"),
               ("Without a resort before", "summary.runs_without_resort.before"),
               ("Without a resort after", "summary.runs_without_resort.after"),
               ("Named after an outline nearby", "summary.runs_by_source.near_outline"),
               ("Named after a ski site of their group", "summary.runs_by_source.group_site"),
               ("Named by OpenSkiData", "summary.runs_by_source.openskidata"),
               ("Of these, names of an outline nearby that were corrected", "summary.review_flags.corrected"),
               ("Groups of runs without a resort before", "summary.groups_without_resort.before"),
               ("Groups of runs without a resort after", "summary.groups_without_resort.after"),
               ("Runs that got the name of a closed resort", "summary.review_flags.closed")),
        checks=("There must be one line for every run.",
                "A name that was there already must not have changed.",
                "No run may be named after an outline that is out of reach.",
                "Every name must come with the OSM object or the ski area of OpenSkiData that it was taken from.",
                "If any of this fails, nothing is written."),
        review=("out/run_resorts_review.html", "out/run_resorts_review.csv"),
        more=(
            ("An outline nearby", "A run without a resort gets the name of the nearest named outline within "
             "{resort_names.OUTLINE_REACH_M} m, which is half a mile."),
            ("A ski site for a whole group", "A group is all runs that lie close together, as in the dataset. When none of them has "
             "a resort after the first rule, the group takes the name of a ski site: a relation of pistes that holds runs of the "
             "group, or else a point or area for a ski area within {resort_names.SITE_REACH_M} m of one of them. The site with the "
             "most runs of the group counts."),
            ("OpenSkiData", "OpenSkiData is a free list of ski areas and their runs, made from OSM and Skimap.org. Its runs carry "
             "their OSM ids, so ours can be looked up in it. A run that has no resort after the rules above gets the name of its "
             "ski area there."),
            ("A name that was wrong", "An outline nearby can be that of the resort next door. When OpenSkiData has the runs inside "
             "the outline in one ski area and this run in another, the run gets the name of its own. The name stays when one of the "
             "two ski areas is not known, or when their names are alike."),
            ("Closed resorts", "A run of a resort that is no longer in use keeps its resort and is marked as closed. That comes from "
             "the name, from the tags of the ski site or from OpenSkiData. A resort without such a mark can still be closed."),
            ("What is no resort", "Terrain parks, tubing hills, ski jumps, nordic centres, shops and the like never give a run "
             "their name. They are recognised by their name or their tags, so one with an unusual name can slip through."),
            ("The model does not use these names", "The groups of the difficulty model, and with them its test runs, were formed "
             "with the outlines alone. Other names could move runs to other groups, and the test would have to be made again. So "
             "the dataset keeps the names from the outlines, and the new ones are only in the database."),
        )),
    Step(
        key="database", title="Load the database", scripts=("load_database.py", "feature_ids.py"),
        what="Loads the map, the heights and the surroundings into a database on this computer and gives every run line, every "
             "run area and every lift an id that never changes. Run routes have none.",
        why="Later parts of the app need answers to questions such as which runs lie near a place, and a database gives them "
            "quickly. And what a skier saves about a run must still find that run after the map was updated, although OSM may "
            "have cut, joined or redrawn it.",
        reads=(("out/ski_nature_merged.gpkg", "the map after joining"), ("out/ski_elevation.gpkg", "heights and slopes"),
               ("dem/dem_index.gpkg", "the pieces of the elevation models"), ("out/run_features.gpkg", "the surroundings of the "
                "runs"), ("out/run_resorts.gpkg", "the resort of each run")),
        writes=(("out/feature_ids_review.html", "the decisions about ids that were not plain, with links to OSM"),
                ("out/feature_ids_review.csv", "the same as a table")),
        settings=(Setting("DEFAULT_DBNAME", "load_database"), Setting("LIFT_TYPES", "load_database"),
                  Setting("KINDS", "feature_ids"), Setting("MIN_OVERLAP", "feature_ids"),
                  Setting("SHAPE_MATCH_M", "feature_ids")),
        checks=("Every table must hold as many rows as its file.",
                "The heights must come from the same map file and hold every column that is needed, or the load stops. If the "
                "file with the surroundings does not belong to these files, it is left out with a warning. So is the file with "
                "the resorts when it is about another map.",
                "Everything is built beside the present database and takes its place in a single step. When a load fails, the "
                "database stays as it was."),
        review=("out/feature_ids_review.html", "out/feature_ids_review.csv"),
        more=(
            ("Where its record is", "This step leaves no record in the data folder, so this page has no counts. The database "
             "holds them: `osm.load_info` says what was loaded and from which files, and `registry.match_log` holds every "
             "decision about an id."),
            ("Permanent ids", "An id is the number of the OSM object that a run, run area or lift first appeared with. It is "
             "never changed and never given to another one, so it is only a name and says nothing about the OSM object of today. "
             "A run that is mapped as a line and as an area has an id for each, and nothing links the two."),
            ("Runs that split or join", "When a run was cut in two, the piece that has most of the old one keeps the id, and the "
             "other gets a new id that says where it came from. When two runs became one, it keeps the id of the one it has most "
             "of, and the other id points to it. An id that nothing fits any more is retired, and can come back."),
            ("What the review files hold", "Every decision of a load except those of the first rule. When a load finds "
             "everything again with exactly the same OSM objects, it has nothing to list and leaves the files of the load before "
             "it. When the database is filled for the first time every id is new, and the files hold only a sample."),
        )),
    Step(
        key="dataset", title="Build the dataset", scripts=("build_dataset.py", "sample_features.py", "run_groups.py"),
        what="Puts everything that is known about a run into one table: a row per downhill run, whether it is mapped as a line "
             "or as an area, with its rating as it is in OSM and the figures from which a model may learn. It judges nothing and "
             "leaves no run out.",
        why="To learn from a run, a model needs its rating and its terrain side by side. They are spread over several files: the "
            "tags are in the map, the slopes in the elevation file, and the surroundings in a file of their own.",
        reads=(("out/ski_nature_merged.gpkg", "the runs with their tags, lines and outlines"),
               ("out/ski_elevation.gpkg", "every measured point of the runs, and the paths down the run areas"),
               ("out/run_features.gpkg", "the surroundings of the runs, with the figures of the elevation step")),
        writes=(("model/difficulty_dataset.csv", "the table, a row per run"),
                ("model/difficulty_dataset.json", "the record: lines and areas, ratings, groups, counts"),
                ("model/run_sample_features.csv", "the steepness figures of every run, kept because measuring them is most of "
                 "the work"),
                ("model/run_sample_features.json", "which elevation file and code these figures were made with")),
        manifest="model/difficulty_dataset.json",
        settings=(Setting("TARGET_MAP", "model_config"), Setting("SCORE_ONLY_LABELS", "model_config"),
                  Setting("LABEL_KEY_PATTERN", "model_config"), Setting("GROUP_LINK_M", "model_config"),
                  Setting("NAME_LINK_M", "model_config"), Setting("MAX_GROUP_SHARE", "model_config"),
                  Setting("SLOPE_PERCENTILES", "model_config"), Setting("ALONG_PERCENTILES", "model_config"),
                  Setting("STEEPEST_WINDOWS_M", "model_config"), Setting("STEEPEST_ALONG_WINDOWS_M", "model_config"),
                  Setting("WINDOW_MAX_SPACING_M", "model_config"), Setting("LONGEST_OVER_DEG", "model_config"),
                  Setting("LENGTH_OVER_DEG", "model_config"), Setting("BRIDGE_M", "model_config"),
                  Setting("FLAT_SLOPE_DEG", "model_config"), Setting("UPHILL_ALONG_DEG", "model_config"),
                  Setting("TRAVERSE_SLOPE_DEG", "model_config"), Setting("TRAVERSE_ALONG_DEG", "model_config"),
                  Setting("CLOSED_LOOP_GAP_M", "model_config"), Setting("CLOSED_LOOP_RATIO", "model_config"),
                  Setting("NO_VALUES", "model_config"), Setting("GROOMING_TYPES", "model_config"),
                  Setting("CANADA_DATUM", "model_config"), Setting("CANADA_MIN_LAT", "model_config"),
                  Setting("CANADA_MIN_LON", "model_config")),
        facts=(("The map as it was at", "input_snapshot"), ("Runs", "rows"), ("Of these mapped as a line", "rows_by_mapped_as.line"),
               ("Of these mapped as an area", "rows_by_mapped_as.area"), ("Groups of runs", "groups.n_groups"),
               ("Largest group, as a share of all runs", "groups.largest_share"),
               ("Run lines without a permanent id", "without_feature_id")),
        checks=("The file with the surroundings must have been made from the same map and the same heights, or the script stops.",
                "The elevation file must hold the measurements of the run areas, or the script stops.",
                "There must be one row for every run line and every run area, none twice, none that is a lift, and each in a "
                "group.",
                "Every share must lie between none and all of the run. Rounding may add {model_config.SHARE_SLACK_PCT} "
                "percentage points.",
                "The steepness bands are worked out a second time, from the measured points, and compared with those of the "
                "elevation step. Their middle difference must be under {model_config.BAND_GAP_MEDIAN_PCT} percentage points, and "
                "only a share under {model_config.BAND_GAP_SHARE} of the runs may differ by more than "
                "{model_config.BAND_GAP_PCT}. This must hold for each kind of run by itself: the lines, the areas with a path, "
                "and the areas on which the path got stuck.",
                "If any of this fails, nothing is written."),
        more=(
            ("What a row is", "A row is a run after joining, so a run that was in pieces in OSM is one row. It is a run line or a "
             "run area, and the column `mapped_as` says which; the lines come first. A run that is mapped both ways has a row for "
             "each, with the rating and the tags of its own, and nothing is passed from one to the other. The run routes are not "
             "in the table. The table has the permanent ids of the lines only; those of the areas are in "
             "the database."),
            ("How groups are made", "Runs of one resort share the mountain and the habits of the people who rated them, so later "
             "steps must know which runs belong together. Two runs are in one group when a start, middle or end point of one "
             "lies within {model_config.GROUP_LINK_M} m of such a point of the other. If both carry the same resort name, "
             "{model_config.NAME_LINK_M} m are enough. For a run area the points are those of the way down it, or a point on its "
             "ground if it has none. Links form chains: runs that are linked through others are in one group "
             "too. A group that holds more than a share of {model_config.MAX_GROUP_SHARE} of all runs is made again with half "
             "the first distance. Groups get new numbers with every build, so a number is no permanent id."),
            ("From many points to one figure", "The elevation step measured every run at many points. Here they become figures "
             "about the whole run: how steep its steepest stretch is, how much of it is flat, whether it leads across the slope. "
             "The points are not evenly spaced, so each counts for the length it stands for. A stretch never leads from one part "
             "of a run into another. A run area was measured in the cells of a grid over its ground, where each cell counts for "
             "the ground it stands for, and along its path. The figures of the ground come from the cells, those along the run "
             "from the path. Where the path got stuck there is none, and these come from the cells too. What that means for each "
             "predictor is said above the tables of the predictors."),
            ("Runs without a class", "Runs without a rating and runs rated freeride get a prediction in the end, but they teach "
             "the models nothing and test nothing. Without a rating there is no answer to learn from or to compare with. "
             "Freeride says what kind of skiing it is, not how hard it is, so it has no place on the scale from easy to expert."),
            ("When a tag is missing", "Most runs have no tag that says whether they are lit, groomed or gladed. Such a run "
             "counts as one that is not, because a mapper hardly ever notes what a run does not have. For grooming there is a "
             "value of its own, `untagged`."),
            ("What may never be a predictor", "A model must judge the terrain. It must not recognise the run or read its rating. "
             "So these columns are never offered to one: {model_config.NEVER_COLUMNS}. Names, numbers and places would let a "
             "model learn resorts by heart. The rating, and what was made from it, would give the answer away. And some columns "
             "depend on the direction in which a mapper drew the line, or on the order in which the parts of a run are stored. "
             "Tags whose name speaks of a difficulty, a colour or a symbol can give the rating away as well, so a run that has "
             "one is marked and the tag is not read. What the place and the words in a name would be worth is measured on the "
             "page about choosing the predictors. No model uses them."),
        )),
    Step(
        key="cleaning", title="Clean the dataset", scripts=("clean_dataset.py",),
        what="Decides what every run is used for: to teach and test the models, only to get a prediction, or for nothing. It "
             "puts ratings that are written oddly right, flags what is doubtful, and works out how each run compares with its "
             "group. No row is removed; a run that is dropped stays in the table with the rule that dropped it.",
        why="A wrong height, or a run that no longer exists, teaches a model something false. Every such decision follows a rule "
            "that can be read here, and its effect can be checked run by run in the review files.",
        reads=(("model/difficulty_dataset.csv", "the table of the step before"),
               ("out/ski_nature_merged.gpkg", "the lines and outlines of the runs, to find those that are mapped twice or lie on "
                "the same ground")),
        writes=(("model/difficulty_model_data.csv", "the table with a status, flags, the comparison with the group, and the "
                 "split of the next page"),
                ("model/difficulty_cleaning.json", "the record: counts per rule, flag and split, and runs on the same ground"),
                ("model/difficulty_cleaning_review.html", "every run that a rule changed or dropped, with links to OSM"),
                ("model/difficulty_cleaning_review.csv", "the same as a table"),
                ("model/difficulty_same_ground_review.html", "every pair of runs on the same ground, with links to OSM"),
                ("model/difficulty_same_ground_review.csv", "the same pairs as a table")),
        manifest="model/difficulty_cleaning.json",
        settings=(Setting("LIFECYCLE_PREFIXES", "model_config"), Setting("VERY_SHORT_M", "model_config"),
                  Setting("FLAT_VERTICAL_M", "model_config"), Setting("MIN_SLOPE_SAMPLES", "model_config"),
                  Setting("SHORT_M", "model_config"), Setting("VERY_LONG_M", "model_config"),
                  Setting("MAX_MEDIAN_SLOPE_DEG", "model_config"), Setting("DUPLICATE_GAP_M", "model_config"),
                  Setting("DUPLICATE_GAP_SHARE", "model_config"), Setting("DUPLICATE_OVERLAP_SHARE", "model_config"),
                  Setting("GAP_PREDICTORS", "model_config"), Setting("MIN_GROUP_RUNS", "model_config"),
                  Setting("IQR_PER_SD", "model_config"), Setting("GROUP_Z_LIMIT", "model_config")),
        facts=(("The map as it was at", "input_snapshot"), ("Runs", "rows")),
        checks=("The dataset must have been built from this map file, with the settings and the code of today, or the script "
                "stops.",
                "There must be as many rows as before, each with a status, and a rule must be named for exactly the runs that "
                "were dropped.",
                "A run for the models must have a class and all predictors. Only these may be missing: "
                "{model_config.GAP_PREDICTORS}, and the comparison with the group. A run area whose path got stuck may also lack "
                "what needs a path: {model_config.PATH_PREDICTORS}.",
                "If any of this fails, nothing is written."),
        review=("model/difficulty_cleaning_review.html", "model/difficulty_cleaning_review.csv",
                "model/difficulty_same_ground_review.html", "model/difficulty_same_ground_review.csv"),
        more=(
            ("No rule looks at the rating and the terrain together", "A steep run that is rated easy may be rated wrongly, or it "
             "may just be an unusual run. Whoever drops or changes it teaches the models that there are no such runs, and makes "
             "every result look better than it is. So a rating that does not seem to fit the terrain is never a reason to drop "
             "or change a run."),
            ("Runs that are mapped twice", "A run line counts as a second drawing when a share of at least "
             "{model_config.DUPLICATE_OVERLAP_SHARE} of it lies within {model_config.DUPLICATE_GAP_M} m of a longer line of its "
             "group. For very short runs the distance is a share of {model_config.DUPLICATE_GAP_SHARE} of their own length. It "
             "is dropped only when it has no name or the same one. With another name it is kept and flagged. Lines are compared "
             "from the longest to the shortest, and only with lines that were kept. A run area is never a second drawing: the "
             "area and the line down it are different ways to map a run, with figures of their own, so both stay. How they are "
             "kept together is said on the next page."),
            ("Run areas", "The other rules hold for run areas too. An area on level ground has no way down, so R07 drops it. An "
             "area whose path got stuck is kept, although it lacks the predictors that need a path. It has no sinuosity either, "
             "but it does not count as a closed loop for that."),
            ("Runs that only get a prediction", "Runs without a rating and freeride runs get the status `score_only`. The rules "
             "that drop a run hold for them too. A run that was joined from several pieces has the hardest rating of them, and "
             "there freeride counts as harder than every other rating but extreme. So a run with a freeride piece counts as "
             "freeride and only gets a prediction, unless another piece is extreme."),
            ("A run beside its group", "Resorts rate their runs against each other, so it matters how steep a run is for its "
             "resort. Every run is therefore compared with the others of its group: by steepness, length and drop, and by where "
             "its top lies between the lowest and the highest point. Groups of fewer than {model_config.MIN_GROUP_RUNS} runs are "
             "too small for this, and their runs are marked instead. All runs that were not dropped count, lines and areas "
             "alike, also those of the test sets. Only their terrain is used, never their rating, and the terrain is known for "
             "every run that a model will judge."),
            ("What the review files hold", "The list of the rules has a line per run and rule, with the value before and after. "
             "Most rules that only set a flag are counted and not listed. R16 is listed, and so are the runs that R11 keeps. The "
             "list of the same ground has a line per pair: both runs, how much of the line lies in the area or how much of the "
             "smaller area both have, and the trail and the split they are in. What the same ground is, and why such runs are "
             "kept together, is said on the next page. That list never shows a rating."),
            ("Ratings that are not shown yet", "Nobody may see the rating of a test run before the final test is done. So until "
             "then the review files leave it out and say so in the line. The same holds for the dropped runs in a group with test "
             "runs, because one of them may be a test run that was mapped twice. Only that a dropped run is freeride is still "
             "said, because that is no rating on the scale. Whether the test is done, and with which runs, is on record in "
             "`model/candidates.json`. When the script is run again after it, it puts these ratings in and leaves the cleaned "
             "table and the record as they are. If the table was built anew since and other runs are in it or in the test sets, "
             "the ratings stay out, because some of these runs were never tested."),
        )),
    Step(
        key="splits", title="Set the test runs aside", scripts=(),
        what="Divides the runs that have a class into two test sets and the development runs, and the development runs into "
             "folds. The script of the step before does this too. It has a page of its own because every result depends on it.",
        why="A model that is scored on runs from which it has learned looks better than it is. So some runs are set aside before "
            "any model is trained, and are looked at only once, at the end.",
        reads=(), writes=(),
        manifest="model/difficulty_cleaning.json", compared="model/difficulty_cleaning.json",
        settings=(Setting("N_FOLDS", "model_config"), Setting("CV_SEEDS", "model_config"),
                  Setting("FOLD_SHARE_RANGE", "model_config"), Setting("MAX_CLASS_GAP", "model_config"),
                  Setting("MIN_FOLD_CLASS_ROWS", "model_config"), Setting("MAX_SPLIT_TRIES", "model_config"),
                  Setting("IN_RESORT_SHARE", "model_config"), Setting("AREA_LINK_M", "model_config"),
                  Setting("AREA_LINK_SHARE", "model_config")),
        facts=(("Pairs of a run area and another run on the same ground", "same_ground.pairs"),
               ("Run areas on the ground of a run line", "same_ground.areas_on_a_line"),
               ("Runs in the largest set on the same ground", "same_ground.largest_set"),
               ("Run areas for development", "splits.rows_by_mapped_as.dev.area"),
               ("Run areas in the out-of-resort test", "splits.rows_by_mapped_as.test.area"),
               ("Run areas in the in-resort test", "splits.rows_by_mapped_as.test_in.area")),
        checks=("No group may have runs in the out-of-resort test set and in another part.",
                "No trail may have runs in the in-resort test set and among the development runs, and every group of that test "
                "set must have development runs as well.",
                "The two runs of every pair on the same ground must be in one group and one trail and, if both have a class, in the "
                "same set and the same folds.",
                "Every development run must have a fold in each repeat, and no group may be divided over two folds.",
                "If any of this fails, nothing is written."),
        more=(
            ("Why whole groups", "Runs of one resort are alike: the same mountain, the same height data, the same people who "
             "rated them. If a model learned from some of them and was tested on the others, it could do well just by knowing "
             "the resort. So a group is never divided between learning and the out-of-resort test."),
            ("Why two test sets", "Two questions matter for the app. How good is a model at a resort that it never saw? The "
             "out-of-resort set answers this with whole groups. How good is it on a new trail of a resort that it knows? The "
             "in-resort set answers this with single trails, while the other trails of the same resorts are used for learning. "
             "The first is the stricter test."),
            ("What a trail is", "All runs of a group that have the same name are one trail, and a run without a name is a trail "
             "of its own. Runs on the same ground are one trail as well, so a trail can hold several names. The in-resort set is "
             "a share of {model_config.IN_RESORT_SHARE} of the trails outside the other test set, drawn at random."),
            ("The same ground", "Many runs are mapped both as a line and as an area. Both show the same slope, and often the same "
             "rating. A model that learned from one and was tested on the other would know the answer, so they must be on the "
             "same side. A run area and a run line are on the same ground when {model_config.AREA_LINK_M} m of the line lie in "
             "the area or, if that is less, a share of {model_config.AREA_LINK_SHARE} of the line or of the longer side of the "
             "area. Two areas are when they have that share of the smaller one in common. This holds through others too: the "
             "lines of an area belong together, and so do two runs that only an unrated run joins. Every pair is listed in "
             "`model/difficulty_same_ground_review.html`, with links to OSM."),
            ("How run areas follow the lines", "The lines are divided first, as if there were no areas, so no line is held back "
             "because of an area. An area in a group of the out-of-resort set belongs to that set. In the other groups it goes "
             "where the lines on its ground are. If some of these lines are for development and others were drawn for the "
             "in-resort test, all of them are for development, so that test has a few lines fewer than were drawn. Of the "
             "trails without a line that has a class, the same share is drawn for the in-resort test. A group without such a "
             "line is for development."),
            ("The folds", "The development runs are divided into {model_config.N_FOLDS} folds, again by whole groups. Each fold "
             "is held out in turn while a model learns from the others. This is done {len(model_config.CV_SEEDS)} times with "
             "different folds, called repeats, so that settings need not be chosen on the folds on which the models are compared "
             "in the end."),
            ("How the folds are drawn", "The groups are dealt to the folds at random. A draw is used only if every fold holds a "
             "share of the runs between two limits ({model_config.FOLD_SHARE_RANGE}), and if the share of each class differs "
             "from that of all runs by {model_config.MAX_CLASS_GAP} at most. A development fold must also hold "
             "{model_config.MIN_FOLD_CLASS_ROWS} runs of each class. Otherwise the next seed is tried. If "
             "{model_config.MAX_SPLIT_TRIES} seeds fail, the script stops. A seed is the number from which a random draw starts, "
             "so that it can be repeated exactly. No seed was chosen by how well a model does, because at this point there is no "
             "model."),
            ("In a smoke test", "A quick run of the training never touches the test sets. It sets some of the development runs "
             "aside and treats them as if they were the test runs. This page shows the real sets in either case."),
        )),
    Step(
        key="selection", title="Choose the predictors", scripts=("variable_analysis.py",),
        what="Goes from all candidate predictors to the lists that the models use. It drops what is mostly missing, what says "
             "nothing about the rating and what only repeats a stronger predictor, and it tries whole blocks of predictors to "
             "see what they are worth.",
        why="Many of the figures say nearly the same. With too many of them the weights of a linear model can no longer be read, "
            "and every weak one is another chance to learn what is only chance.",
        reads=(("model/difficulty_model_data.csv", "the development runs of the cleaned table"),),
        writes=(("model/feature_spec.json", "the finished lists, and how each predictor is prepared"),
                ("model/selection_log.csv", "every decision, with its reason"),
                ("model/variable_analysis.csv", "what is known about each candidate, a line each"),
                ("model/binning.json", "how the rating changes with each candidate, in a few steps"),
                ("model/binning_base.json", "the same in finer steps"),
                ("model/correlation.csv", "how strongly each two candidates go together")),
        manifest="model/feature_spec.json", compared="model/development.json",
        settings=(Setting("BASE_BINS", "model_config"), Setting("ZERO_BIN_SHARE", "model_config"),
                  Setting("CELL_EXTRA", "model_config"), Setting("MONOTONE_RHO", "model_config"),
                  Setting("MAX_MISSING_SHARE", "model_config"), Setting("MAX_ONE_VALUE_SHARE", "model_config"),
                  Setting("MIN_IV", "model_config"), Setting("MIN_UNIVARIATE_AR", "model_config"),
                  Setting("LEAKAGE_AR", "model_config"), Setting("STEEPNESS_BLOCKS", "model_config"),
                  Setting("TREE_CLUSTER_RHO", "model_config"), Setting("LINEAR_CLUSTER_RHO", "model_config"),
                  Setting("INDICATOR_ZERO_SHARE", "model_config"), Setting("VIF_LIMIT", "model_config"),
                  Setting("OPTIONAL_BLOCKS", "model_config"), Setting("DIAGNOSTIC_BLOCKS", "model_config"),
                  Setting("PROBE_COLUMNS", "model_config"), Setting("PERMUTATION_REPEATS", "model_config"),
                  Setting("MAX_P", "model_config"), Setting("MAX_RPS_LOSS", "model_config"),
                  Setting("MAX_LINEAR_PREDICTORS", "model_config")),
        checks=("Only predictors on the list of allowed ones may be in a finished list, or nothing is written.",
                "A predictor outside the steepness blocks that puts the runs in order almost perfectly on its own (an accuracy "
                "ratio over {model_config.LEAKAGE_AR}) must have been made from the ratings. The training stops then."),
        review=("model/selection_log.csv",),
        more=(
            ("How it is run", "This is the first part of the training. `train_models.py` runs it and writes its files at the "
             "end, together with all others, so there is no command for it alone. It uses development runs only."),
            ("How strong a predictor is", "The information value says how differently easy and hard runs are spread over the "
             "values of a predictor. The values are cut into {model_config.BASE_BINS} bins at most, and for each step of the "
             "scale (harder than easy, harder than intermediate, and so on) the runs above it are compared with those below, bin "
             "by bin. Zero means that the predictor says nothing. The accuracy ratio says how well this one predictor puts the "
             "runs in order: zero is chance, and one is perfect."),
            ("Predictors that repeat each other", "Predictors that go together closely form a cluster, and the strongest of each "
             "cluster stays. Linear models need more care, because a predictor can also repeat several others at once. The "
             "variance inflation factor (VIF) of a predictor is high when it can be worked out from all the others, and then its "
             "weight means little. It is worked out from the values as measured, or from above zero or not for a predictor that "
             "is nearly always zero, before extreme values are capped and logarithms are taken. So {model_config.VIF_LIMIT} is a "
             "limit for these values. The columns that a model is fitted on can have a higher one."),
            ("Which predictor goes for its VIF", "The strongest predictor that is left after the clusters is never dropped for "
             "its VIF, because otherwise it could be the first to go. As long as any VIF is over {model_config.VIF_LIMIT}, one "
             "predictor goes at a time, and the first of these rules that fits says which. If there are predictors whose removal "
             "alone brings every VIF down to the limit, the weakest of them goes, even when its own VIF is fine; so a stronger "
             "one can stay. If no single removal is enough, the one with the highest VIF goes. If the strongest predictor is the "
             "only one over the limit, the one goes whose removal lowers its VIF most. The log names the rule that was used."),
            ("What a block is worth", "Each block is taken out of the list for tree models or added to it, and XGBoost (F4) is "
             "scored again. This happens before any block can join and before the list is held against random numbers, so the "
             "figures are not about the finished lists. Blocks repeat each other, so one that hardly matters here may still do "
             "well alone. The last line starts from the slope summary alone and adds the steepness bands to it."),
            ("Random numbers as a yardstick", "{len(model_config.PROBE_COLUMNS)} columns of random numbers are put beside the "
             "predictors of the list for tree models. A predictor is as important as the RPS of held-out runs rises when its "
             "values are shuffled among them. One that is no more important than the best random column goes."),
        )),
    Step(
        key="transforms", title="Prepare the predictors", scripts=(),
        what="Brings the predictors into a form that linear models (F1, F2) and the neural network (F6) can use: extreme values "
             "are capped, gaps are filled, long tails are pulled in, and all are brought to one scale. The tree models (F3, F4 "
             "and F5) get the raw values.",
        why="A linear model gives every predictor a weight. A few extreme values could pull that weight away from what is right "
            "for most runs, and the weight of a length in metres could not be compared with that of a share. A tree only asks "
            "whether a value is above or below a limit, so it needs none of this. XGBoost can also deal with gaps by itself.",
        reads=(), writes=(),
        manifest="model/development.json", compared="model/development.json",
        settings=(Setting("CLIP_PERCENTILES", "model_config"), Setting("LOG_SKEW", "model_config"),
                  Setting("INDICATOR_ZERO_SHARE", "model_config"), Setting("SPLINE_SETTINGS", "model_config")),
        more=(
            ("Numbers", "Values beyond the percentiles {model_config.CLIP_PERCENTILES} are moved to them; the tables call these "
             "the caps. A gap gets the middle value of the other runs. A number that is no percentage, is never negative and "
             "has a skewness over {model_config.LOG_SKEW} is replaced by `log(1 + x)`, so that a few very long runs do not "
             "outweigh all others. Percentages become shares between zero and one. In the end every column is shifted and "
             "stretched to a mean of zero and a standard deviation of one, so that the weights can be compared."),
            ("Predictors that are mostly zero", "Some things are rare: most runs have no cliff near them. When a share of at "
             "least {model_config.INDICATOR_ZERO_SHARE} of the runs has zero, a linear model only sees whether the value is "
             "above zero. There is nothing to cap then, and a gap counts as not above zero."),
            ("Curves", "In the list of F1 a number can follow a curve instead of a straight line. It is then split into several "
             "smooth columns, whose weights say nothing one by one. Only the curve as a whole can be read."),
            ("Text", "A predictor that is a word, such as the kind of grooming, becomes one column per word. The first word has "
             "no column; the others are compared with it."),
            ("Whose values count", "Caps, middle values, means and standard deviations are taken from the runs that a model is "
             "fitted on, never from those it is scored on. The caps in the tables are those of all development runs, on which "
             "the final models are fitted."),
        )),
    Step(
        key="models", title="The models that were tried", scripts=("ordinal_models.py",),
        what="Tries several kinds of model on the same runs, from a rule with a single predictor to a neural network. Each gives "
             "every run a probability for each class.",
        why="A simple model can be read and explained, and a flexible one may be more accurate. Only a comparison shows whether "
            "the gain is worth it. The baselines show what is easy to achieve: a model that is no better has learned nothing of "
            "use.",
        reads=(), writes=(),
        compared="model/development.json",
        settings=(Setting("BASELINE_COLUMNS", "model_config"), Setting("FAMILY_LISTS", "model_config"),
                  Setting("FAMILY_PARAMS", "model_config"), Setting("SEARCH_BUDGETS", "model_config"),
                  Setting("QUICK_SEARCH_SHARE", "model_config"), Setting("LOGIT_MAX_ITER", "model_config"),
                  Setting("EARLY_STOP_SHARE", "model_config"), Setting("PROB_FLOOR", "model_config")),
        more=(
            ("How the settings are drawn", "The settings of F2 form a grid, and a full run tries all of them. For the other "
             "kinds they are drawn at random from the ranges in the table, but always the same ones. A setting that is drawn "
             "twice is tried once, so there can be fewer than planned. A quick run draws only a share of "
             "{model_config.QUICK_SEARCH_SHARE} of the planned number, also for F2."),
            ("What F5 guarantees on steeper runs", "When one of the steepness predictors that the rule covers grows and all "
             "others stay the same, the probability that the run is harder than a class never falls, whichever class that is. So "
             "the expected difficulty never falls either: that is the mean of the classes, each counted by its probability. Both "
             "hold before a temperature corrects the probabilities, and not always after it. The most probable class can still "
             "change to an easier one. When a run becomes less likely to be easy and more likely to be intermediate, for "
             "example, intermediate can overtake advanced. The rule covers these predictors, as far as the list for tree models "
             "has them: {model_config.MONOTONE_UP}. The other steepness figures in the list for tree models have no such rule. "
             "The other kinds of model usually learn from the runs that steeper is harder, but nothing holds them to it."),
            ("No class is impossible", "Some models can give a class a probability of exactly zero, for example a class that no "
             "tree has seen. If a run then turns out to be of that class, the model counts as infinitely wrong. So B1, B2, F1, "
             "F3 and F5 add {model_config.PROB_FLOOR} to the probability of every class and scale the sum back to one. The most "
             "probable class stays the same. The others need no such floor: B0 gives the shares of the classes, and the formula "
             "of F2, F4 and F6 never gives zero. The floor is kept in a fitted model, so a later change of the setting does not "
             "change what that model predicts."),
            ("When to stop learning", "F4 and F5 add tree after tree. A share of {model_config.EARLY_STOP_SHARE} of the groups "
             "they learn from is held back, and they stop when these are no longer predicted better. The final models are fitted "
             "on all development runs, with the middle number of trees of the folds."),
            ("A fit that does not settle", "An ordered logit (F1, B1, B2) finds its weights step by step, in "
             "{model_config.LOGIT_MAX_ITER} steps at most. One that has not settled by then counts as failed. F2 is scored all "
             "the same."),
        )),
    Step(
        key="tuning", title="Train and compare", scripts=("train_models.py",),
        what="Trains every kind of model with many settings, scores each on runs from which it has not learned, and chooses one "
             "setting per kind. It sees development runs only, and for a single check the terrain of the runs without a rating.",
        why="The settings decide how closely a model follows the runs it learns from. Too closely, and it learns their quirks; "
            "too loosely, and it misses what they have in common. Which setting is right shows only on runs that were held out.",
        reads=(("model/difficulty_model_data.csv", "the cleaned table"),
               ("model/difficulty_cleaning.json", "how the runs were split")),
        writes=(("model/cv_results.csv", "every setting that was tried, with its score on each fold"),
                ("model/oof_predictions.csv", "a prediction for every development run, by models that did not see it"),
                ("model/models/*.joblib", "the candidates and baselines, fitted on all development runs"),
                ("model/development.json", "the record: everything else about the training, with the fingerprints of the model "
                 "files, of the out-of-fold predictions and of the code")),
        manifest="model/development.json", compared="model/development.json",
        settings=(Setting("TOP_SETTINGS", "model_config"), Setting("FINAL_REPEATS", "model_config"),
                  Setting("LEARNING_SHARES", "model_config"), Setting("IN_RESORT_METRICS", "model_config"),
                  Setting("MAX_SHIFT_AUC", "model_config"), Setting("JOBS", "model_config"),
                  Setting("QUICK_REPEATS", "model_config"), Setting("QUICK_LEARNING_SHARES", "model_config"),
                  Setting("QUICK_PARAMS", "model_config")),
        checks=("The dataset must have been cleaned with the settings and the code of today, or the training stops.",
                "A setting that cannot be fitted in some fold is out, and a kind of model is out when all its settings are. When "
                "not a single fit of a kind succeeds, the training stops, because that points to a mistake. Fits of F1 that only "
                "did not settle never stop it: F1 is then left out, and F2 takes its place among the candidates.",
                "The training also stops when a baseline (B0, B1 or B2) has no score for a fold of the comparison, because every "
                "candidate is compared with the baselines.",
                "Every development run must have exactly one out-of-fold prediction of each saved model, and its probabilities "
                "must add up to one.",
                "The final fits of the ordered logits (F1, B1, B2) must have settled.",
                "If any of this fails, nothing is written."),
        more=(
            ("The score that decides", "The ranked probability score (RPS) looks at all probabilities of a run and not only at "
             "the most probable class. A model that expects an easy run to be expert is punished more than one that expects "
             "intermediate, and one that is unsure less than one that is sure and wrong. Zero is perfect, and lower is better. "
             "Predictors, settings and candidates are all chosen by it."),
            ("The standard error", "Two models are compared fold by fold on the same held-out runs. The standard error (SE) says "
             "how much the mean of these differences could change by chance. The folds share most of the runs they learn from, "
             "which would make the usual standard error too small, so it is enlarged by the correction of Nadeau and Bengio."),
            ("The simplest within one standard error", "The best setting of many is often the best by chance. So a kind of model "
             "gets the simplest of its settings that are at most one standard error worse than the best. Which one is simpler is "
             "decided parameter by parameter, in the order of the last table; the first difference decides. Of equally simple "
             "ones the better one is taken."),
            ("Which folds serve what", "The first repeat of the folds serves every choice up to the settings to try. The best "
             "{model_config.TOP_SETTINGS} settings of each kind are then scored on the repeats {model_config.FINAL_REPEATS}, and "
             "from these come all later comparisons with their standard errors. The first of them alone gives the out-of-fold "
             "predictions, the temperatures and the learning curves. So the search for settings is not judged on the folds it "
             "was made on. A quick run has the first repeat only and uses it for everything."),
            ("How far these figures can be trusted", "The predictors were chosen on all development runs, and the last choice "
             "between settings and between models was made on the folds that also give their scores. So the figures of the "
             "development are slightly too good. Only the results on the test runs say how good a model is."),
        )),
    Step(
        key="candidates", title="Choose the candidates", scripts=(),
        what="Chooses the models that go to the test, each for a reason of its own, recommends one of them, and freezes them. "
             "The training script does this as well.",
        why="Whoever scores many models on the test runs and keeps the best has chosen by the test, and its result then looks "
            "better than it is. So only a few models go there, and they are fixed before the test runs are looked at.",
        reads=(("model/difficulty_model_data.csv", "the development runs, on which the models are compared"),),
        writes=(("model/candidates.json", "the candidates with their settings and reasons, and a list of every look at "
                 "the test runs"),),
        manifest="model/candidates.json", compared="model/development.json",
        settings=(Setting("FAMILY_SIMPLICITY", "model_config"), Setting("PO_LIMIT_SE", "model_config"),
                  Setting("GATE_SE", "model_config"), Setting("MAX_CV_ACCURACY", "model_config")),
        facts=(("Frozen", "frozen_at"), ("Fingerprint of the candidates", "candidates_md5"),
               ("Version of the code in git", "git_commit")),
        checks=("Every candidate must pass the gates in the table above. A gate that fails stops nothing, but it is shown here "
                "and on the dashboard.",),
        more=(
            ("How the candidates are chosen", "The transparent benchmark is F1, the simplest kind. F2 takes its place when F1 "
             "has no valid score, or when F1 did not pass the check of its assumption and F2 is better by more than one standard "
             "error. The best performer is the kind with the lowest RPS among F3 to F6. The challenger is the one with the "
             "lowest RPS among those that are left. When others are within one standard error of it, F5 goes first, because it "
             "knows the order of the classes, and after it the simplest."),
            ("How one is recommended", "Of the candidates that are at most one standard error worse than the best of them, the "
             "simplest is recommended. Simplicity goes in this order: {model_config.FAMILY_SIMPLICITY}. So a more complicated "
             "model has to earn its place."),
            ("The assumption of F1", "F1 uses the same weights at every cut between two classes. To check this, each cut is also "
             "fitted on its own. Weights that differ by more than {model_config.PO_LIMIT_SE} standard errors do not pass. A cut "
             "that has no best fit cannot be checked, and that does not count as passed."),
            ("The gates", "A candidate must beat the slope rule (B1) by more than {model_config.GATE_SE} standard errors. And "
             "its accuracy at resorts that were held out must not be over {model_config.MAX_CV_ACCURACY}. People do not agree on "
             "ratings well enough for that, so it would mean that a predictor gives the rating away."),
            ("What frozen means", "The file holds the settings of each candidate and fingerprints of the data and of the "
             "settings file, so a later change is noticed. Every look at the test runs is noted in it. After the first look a "
             "new training stops, because results that were seen must not guide the next choice. It can be forced; the file then "
             "keeps the history, and the dashboard shows it."),
        )),
    Step(
        key="calibration", title="Correct the probabilities", scripts=(),
        what="Checks whether the probabilities of the candidates come true, and corrects them with a single number, the "
             "temperature, where that helps. The training script does this as well.",
        why="When a model says of many runs that they are expert with a probability of one half, about one half of them should "
            "be expert. Otherwise the app would sound surer, or less sure, than it can be.",
        reads=(), writes=(),
        manifest="model/development.json", compared="model/development.json",
        settings=(Setting("MAX_ECE", "model_config"), Setting("TEMPERATURE_RANGE", "model_config"),
                  Setting("QUANTILE_BINS", "model_config")),
        more=(
            ("What a temperature does", "A temperature above one makes all probabilities of a model less extreme, and one below "
             "one makes them more extreme. A temperature of exactly one changes nothing. The most probable class always stays "
             "the same."),
            ("When it is used", "Only when two things hold. The calibration error must be over {model_config.MAX_ECE} at some "
             "threshold, and the temperature must lower the log loss of runs that it was not fitted on. For this each fold is "
             "corrected with a temperature that was fitted on the others, and the errors after the correction are measured that "
             "way."),
            ("The measures", "The calibration error at a threshold, such as harder than easy, sorts the runs by their "
             "probability into {model_config.QUANTILE_BINS} bins of about equal size. In each bin the mean probability is "
             "compared with the share of the runs for which it came true. The log loss is high when a model gave the class that "
             "a run really has a low probability. The RPS is explained on the page about the training. For all of them lower is "
             "better."),
        )),
    Step(
        key="test", title="The test", scripts=("evaluate_models.py",),
        what="Scores the frozen candidates and the baselines on the runs that were set aside for it. There are two test sets: "
             "whole groups that no model has seen (out-of-resort), and new trails of groups of which the models know others "
             "(in-resort). It also says how much each result could change by chance.",
        why="The figures of the development are slightly too good, because every choice was made on the runs they come from. "
            "The test runs played no part in any choice, so they show how good a model really is. That holds for the first "
            "look only. Whoever changes a model after seeing the results has chosen by the test.",
        reads=(("model/candidates.json", "the frozen candidates"),
               ("model/models/*.joblib", "the candidates and baselines, as the training fitted them"),
               ("model/feature_spec.json", "the predictors each model uses"),
               ("model/development.json", "the fingerprints of the model files, of the out-of-fold predictions and of the code"),
               ("model/oof_predictions.csv", "the predictions for the development runs, to compare with"),
               ("model/difficulty_model_data.csv", "the cleaned table, with the test runs")),
        writes=(("model/test_predictions.csv", "the probabilities that every candidate and baseline gives each test run, "
                 "before and after the temperature"),
                ("model/predictions_all_runs.csv", "the predictions of the candidates for every run that was not dropped: "
                 "those of the development runs by models that did not see them, all others by the final models"),
                ("model/bootstrap.csv", "the main measures in every draw of the bootstrap"),
                ("model/segments.csv", "the results by kind of run and by resort"),
                ("model/sensitivity.csv", "the results of the candidates after they were fitted again on other runs, and "
                 "those of the frozen ones on the same runs"),
                ("model/difficulty_model_errors.csv", "the runs whose rating is furthest from the prediction, with links to OSM"),
                ("model/difficulty_model_errors.html", "the same runs as a page"),
                ("model/metrics.json", "the record: all other results"),
                ("model/candidates.json", "a note of every look at the test runs, which the script adds to the file")),
        manifest="model/metrics.json", compared="model/metrics.json",
        settings=(Setting("TEST_SETS", "model_config"), Setting("BOOTSTRAP_DRAWS", "model_config"),
                  Setting("BOOTSTRAP_SEEDS", "model_config"), Setting("INTERVAL_PERCENTILES", "model_config"),
                  Setting("QUICK_BOOTSTRAP_DRAWS", "model_config")),
        facts=(("Draws of the bootstrap", "bootstrap.draws"),),
        checks=("Before the test runs are opened: the modelled runs are those of the freeze, the settings have not changed "
                "since, and the candidates, the lists of predictors, the model files and the out-of-fold predictions come from "
                "one training. The scripts with the settings, the measures, the models, the choice of predictors and the "
                "cleaning are those of that training as well. Fingerprints of all these files are compared.",
                "Before the predictions are saved: every model has exactly one prediction for each test run, together with the "
                "rating that the dataset has, and its probabilities add up to one.",
                "Before any result is worked out: the saved predictions are those that the models give the test runs now.",
                "If one of these fails, the script stops and says why."),
        review=("model/difficulty_model_errors.csv", "model/difficulty_model_errors.html"),
        more=(
            ("The lock", "The script notes the opening of the test sets in `candidates.json` before it scores the first test "
             "run. One opening covers both sets. When the predictions are saved, it notes that as well, and only then it works "
             "out results. If it stops before, the next start goes on under the same opening. Once the predictions are saved, "
             "later starts, for example after a change of an analysis, work on from the file and open nothing. And from the "
             "first opening on the training refuses to train again, unless it is forced. A forced training keeps the list of "
             "all looks."),
            ("Run it once", "The test runs are opened only when the script is told to do so with an option of its own, which a "
             "quick run cannot be given. Without it the script says whether the results are up to date and what it would do. "
             "Finish every change of the settings and of the models before."),
            ("How much a result could change by chance", "The test runs are only a sample of all resorts. With other resorts "
             "in it every figure would be a little different. The bootstrap imitates this: each draw takes as many groups as "
             "there are, some of them several times and some not at all, and works out the main measures again from all runs "
             "of these groups. Whole groups are drawn, not single runs, because the runs of a resort are alike; drawn one by "
             "one, they would make the results look surer than they are. There are {model_config.BOOTSTRAP_DRAWS} draws, or "
             "{model_config.QUICK_BOOTSTRAP_DRAWS} in a quick run. The interval of a result covers the middle of them: it "
             "starts and ends at the percentiles {model_config.INTERVAL_PERCENTILES}."),
            ("Comparing two candidates", "A draw with difficult resorts makes all models look worse. So the difference between "
             "two candidates is taken within each draw, where both have the same runs. When the interval of the difference "
             "leaves out zero, the two count as distinguishable. The p-value is twice the share of the draws in which the "
             "difference is zero or has the rarer sign. One more such draw is added to them, so that it is never zero. Every "
             "two candidates are compared, and with several comparisons one can look like a real difference by chance. Holm's "
             "correction makes the p-values larger to allow for this. It is made within each measure and test set, because the "
             "models were chosen by the RPS: its comparisons are the ones that count, and those of the other measures only "
             "describe. Whether two candidates count as distinguishable goes by the interval, which is not corrected."),
            ("McNemar's test", "It asks whether one of two candidates gets more runs right. Runs that both get right or both "
             "get wrong say nothing about that. Of the others, about half should fall to each side if the two are equally "
             "good. The test takes the runs as independent, but the runs of a resort are not, so its p-values are too small. "
             "The comparison by whole groups is the one to go by."),
            ("New trails against new resorts", "The two test sets have no group in common, and their draws start from "
             "different seeds. So their difference can be taken draw by draw as well. It shows whether a new trail is easier to "
             "rate when the model knows the resort, and by how much. But the two sets hold different resorts, so part of the gap "
             "is the resorts themselves. The cross-validation makes the same comparison on the same runs, once with whole groups "
             "held out and once with single trails: `in_resort_cv` in `development.json`, which the dashboard shows beside this "
             "gap."),
        )),
    Step(
        key="analyses", title="A closer look at the results", scripts=(),
        what="Looks at where the models do well and where they do not, what they go by, and what the results depend on. The "
             "script of the test does this as well, after the main results.",
        why="A mean over all test runs can hide that a model fails on one kind of run, or that a single large resort decides "
            "the result. And a model whose reasons make no sense cannot be trusted at a new resort, however good its figures "
            "are.",
        reads=(("model/test_predictions.csv", "the predictions for the test runs"),
               ("model/oof_predictions.csv", "those for the development runs, by models that did not see them"),
               ("model/difficulty_model_data.csv", "what is known about each run"),
               ("model/candidates.json", "the settings with which the candidates are fitted again, and which of them is "
                "recommended"),
               ("model/models/*.joblib", "the candidates, to see what they go by"),
               ("model/feature_spec.json", "the predictors each candidate uses"),
               ("model/development.json", "the results of the training, to set beside those of the test")),
        writes=(("model/segments.csv", "the results by kind of run and by resort"),
                ("model/sensitivity.csv", "the results of the candidates after they were fitted again on other runs, and "
                 "those of the frozen ones on the same runs"),
                ("model/difficulty_model_errors.csv", "the runs whose rating is furthest from the prediction, with links to OSM"),
                ("model/difficulty_model_errors.html", "the same runs as a page")),
        manifest="model/metrics.json", compared="model/metrics.json",
        settings=(Setting("MIN_SEGMENT_RUNS", "model_config"), Setting("MIN_RESORT_RUNS", "model_config"),
                  Setting("SEGMENT_BANDS", "model_config"), Setting("PARTIAL_DEPENDENCE_PREDICTORS", "model_config"),
                  Setting("PARTIAL_DEPENDENCE_POINTS", "model_config"), Setting("PARTIAL_DEPENDENCE_PERCENTILES", "model_config"),
                  Setting("SENSITIVITY_MIN_LENGTH_M", "model_config"), Setting("TOP_ERRORS", "model_config")),
        checks=("A fit on other runs that fails because the runs allow none is shown without figures and with a note. One that "
                "fails because of a mistake in the settings stops the script before the results are written.",),
        review=("model/difficulty_model_errors.csv", "model/difficulty_model_errors.html"),
        more=(
            ("Kinds of runs", "Are the models as good on every kind of run? The test runs are split up by whether they are "
             "mapped as a line or as an area, by country, length, quality of the heights, size of their group, flags of the "
             "cleaning and more, and by resort. A run that is mapped and rated both ways counts twice, once as each. A kind "
             "needs at least {model_config.MIN_SEGMENT_RUNS} test runs to get figures, and a single resort "
             "{model_config.MIN_RESORT_RUNS}. The fewer runs there are, the rougher the figures, so only large gaps say "
             "something. The bias is the mean of the score less the rating: above zero, the model finds these runs harder than "
             "they are rated. Usually every run counts the same. One line lets every group count the same instead, which shows "
             "whether the large resorts carry the result."),
            ("As good as in the development?", "The main measures are set side by side for the runs that a model was fitted "
             "on, for the development runs when it did not see them, and for both test sets. The first are always too good. "
             "What counts is the step from the second to the test: a large fall would mean that the development promised too "
             "much."),
            ("The same kind of runs?", "A model is on safe ground when the new runs look like those it learned from. The "
             "population stability index (PSI) checks this. It sorts the expected scores of the development runs into "
             "{model_config.QUANTILE_BINS} bins of about equal size and compares the share of the other runs in each bin. Zero "
             "means no difference; the note on `stability` in the table above says from which value on runs count as shifted. "
             "The scores of the test runs, the unrated and the freeride runs are compared in this way, and within the "
             "development runs those of the two countries, and of fine and coarse heights. Every predictor is compared in the "
             "same way between the development runs and the out-of-resort test set. A shift does not make a model wrong, but it "
             "is a reason to look closer."),
            ("What a model relies on", "The values of one predictor are shuffled among the test runs, so that they say nothing "
             "any more. The rise of the RPS shows how much the model relied on them. This is done "
             "{model_config.PERMUTATION_REPEATS} times for each predictor, and the mean counts. Predictors that say nearly the "
             "same stand in for each other, so each of them looks less important than it is."),
            ("The effect of one predictor", "How does the prediction change with a predictor? Every test run is given the same "
             "value of it and keeps all its others, and the mean of the expected scores is noted. Then comes the next value, "
             "up to {model_config.PARTIAL_DEPENDENCE_POINTS} of them. A rising curve means that more of it makes a run harder "
             "for the model. This partial dependence is worked out for the {model_config.PARTIAL_DEPENDENCE_PREDICTORS} most "
             "important predictors of each candidate. It also mixes values that never occur together, such as a flat mean and "
             "a steep steepest part, so the ends of a curve are less certain than its middle."),
            ("Contributions", "How far does each predictor move the prediction for a run? For the candidates made with XGBoost "
             "(F4 and F5) the output of the model is divided fairly among the predictors; these are the SHAP values. Shown is "
             "their mean size over the test runs, without a direction, for each class of F4 and for each step of the scale of "
             "F5. They are measured before the output becomes a probability, so they can only be compared with each other."),
            ("The weights of the benchmark", "The first candidate is a weighted sum, so its weights can be read. When it is "
             "F1, each weight has a standard error that allows for the runs of a group being alike, and an odds ratio: by what "
             "factor the odds of being harder than a class grow when the predictor rises by one standard deviation. When it is "
             "F2, there is a weight per class, and one alone says little. Read the mean effect instead: how much the expected "
             "class rises, on average over the test runs, for a small rise of the predictor. It has no standard error."),
            ("Misses that a resort has in common", "Do some resorts rate harder than others? For each resort the mean of the "
             "rating less the score is worked out. Above zero, the resort rates its runs harder than the model does. That is the "
             "reverse of the bias above. The intraclass correlation says which share of the misses of a model the runs of a "
             "resort have in common. That is the resort's way of rating, or something about the resort that the predictors "
             "miss, such as coarse heights or a resort that is only half mapped; the figure cannot tell these apart. About zero "
             "means none, and one would mean that a model misses all runs of a resort by the same amount."),
            ("Fitted again on other runs", "How much do the results depend on which runs were used? Each candidate keeps its "
             "frozen settings and is fitted again on a part of the development runs only, then tested on the test runs of the "
             "same kind. No setting is chosen again. Beside each of these results the file has that of the frozen candidate on "
             "the same runs (`fit` is `frozen`), from its saved predictions. If the two are close, doubtful runs did not "
             "decide the result. In the check with all ratings of OSM as classes the scale is longer, so its figures cannot be "
             "compared with the others. Each candidate is also fitted again on the run lines only and tested on lines, because "
             "the run areas could spoil what the models learn about lines; if they did, that fit gives the better results. It "
             "leaves out no more than the learning from areas: the settings were chosen with them, and what compares a run with "
             "its group still counts them. None of these differences has an interval, so a small one may be chance. The "
             "last check fits on test runs as well, which is why it comes after their predictions were saved. A predictor that "
             "is the same for all runs of a part is left out of the fit."),
            ("Ratings that share a class", "The class easy holds `novice` and `easy`, and expert holds `expert` and `extreme`. "
             "Does the model see a difference that it was never told of? The AUC says how often the score is higher for the "
             "harder one of two such runs. One half is chance. Well above it, the class does hide a difference."),
            ("The largest group", "Does one large resort decide the result? The main measures are worked out with and without "
             "the largest group of the out-of-resort test set. If they hardly differ, it does not."),
            ("Runs without a rating", "Unrated and freeride runs get a prediction that nobody can check. `covariate_shift_auc` "
             "says how well a model can tell unrated runs from rated ones by their predictors: at one half not at all, and the "
             "closer to one, the more the models have to guess outside of what they learned. The share of each predicted class "
             "and the mean score are set beside those of the development runs."),
            ("The largest errors", "Of all rated runs, also those of the development, the {model_config.TOP_ERRORS} whose "
             "rating is furthest from the expected score of the recommended candidate are listed, with links to look them up "
             "in OSM. Some are mistakes of the model and some are mistakes on the map. The list changes nothing: no rating is "
             "corrected because a model disagrees."),
        )),
    Step(
        key="viewer", title="The 3D map of the resorts", scripts=("resort_viewer.py", "resort_shapes.py", "resort_page.py", "what_if.py"),
        what="Draws every resort in 3D with its ground, runs, run areas and lifts, and sets the official rating of each run "
             "beside what the candidates predict.",
        why="A table cannot show why a run is as hard as it is. On its own ground and among its neighbours one sees at a "
            "glance whether a prediction makes sense, and whether a rating does.",
        reads=(("model/difficulty_model_data.csv", "the runs with their figures and ratings"),
               ("model/difficulty_dataset.json", "the record of the dataset: from which map and heights it was made, and "
                "how many run lines and run areas it has"),
               ("model/difficulty_cleaning.json", "the record of the cleaning: from which dataset the runs were made"),
               ("model/difficulty_dataset.csv", "that dataset; only its size and time are looked at"),
               ("model/candidates.json", "the frozen candidates, and how far their test is"),
               ("model/feature_spec.json", "the predictors each candidate uses"),
               ("model/development.json", "the fingerprints of the model files and of the out-of-fold predictions"),
               ("model/oof_predictions.csv", "the predictions for the development runs, to say how often one that sure is right"),
               ("model/predictions_all_runs.csv", "the predictions for all other runs"),
               ("model/models/*.joblib", "the finished candidates, whose ratings the page shows"),
               ("model/test_predictions.csv", "the predictions of the test, to check the shares of agreement"),
               ("model/metrics.json", "the record of the test: whether it was a test of these candidates"),
               ("out/ski_nature_merged.gpkg", "the outlines of the run areas, the lifts, and names of ski areas and peaks"),
               ("out/ski_elevation.gpkg", "the lines of the runs and lifts and the ways down the run areas, with their heights"),
               ("out/features_near_runs.gpkg", "the outlines of the states and provinces"),
               ("dem/dem_index.gpkg", "the elevation models, for the ground")),
        writes=(("model/difficulty_model_resorts.html", "the page"),
                ("model/resorts/index.js", "a list of all resorts, and what they share"),
                ("model/resorts/as_if.js", "the finished candidates and the terrain of every group, for the field \"Rate as if "
                 "at\""),
                ("model/resorts/*.js", "a file per resort with its ground, runs, run areas and lifts"),
                ("model/resorts/ratings.csv", "the class each candidate gives each run on the page, for the dashboard"),
                ("model/resorts/manifest.json", "the record")),
        manifest="model/resorts/manifest.json",
        settings=(Setting("JOIN_REACH_M", "resort_shapes"), Setting("NAME_REACH_M", "resort_shapes"),
                  Setting("PEAK_REACH_M", "resort_shapes"), Setting("AREA_LINE_M", "resort_shapes"),
                  Setting("LIFT_REACH_M", "resort_shapes"), Setting("MARGIN_M", "resort_shapes"),
                  Setting("OUTLINE_M", "resort_shapes"), Setting("PROFILE_M", "resort_shapes"),
                  Setting("MIN_STEP_M", "resort_shapes"), Setting("GRID_CELLS", "resort_shapes"),
                  Setting("FINE_STEP_M", "resort_shapes"), Setting("MAX_GRID_CELLS", "resort_shapes"),
                  Setting("RANGE_QUANTILES", "resort_viewer"), Setting("TRUST_EDGES", "resort_viewer")),
        facts=(("Resorts", "entries"), ("Run lines shown", "runs"),
               ("Runs without a resort name, shown at the nearest resort", "runs_nearby"),
               ("Runs that are mapped only as an area, shown as outlines", "areas_shown"),
               ("Runs that are mapped only as an area and too far from any resort to be shown", "areas_far"),
               ("Lines of runs and lifts that were left out because they have no heights", "lines_without_heights"),
               ("Size of the data files", "bytes")),
        checks=("The map and the heights must be the ones that the dataset was made from. Otherwise the page would show new "
                "lines with the figures of the old ones.",
                "The runs must have been cleaned from the dataset as it is now. Otherwise they would still be those of an older "
                "map.",
                "As long as the final test is not finished, no file may hold the rating of a test run, a prediction for it or "
                "anything else that gives them away. A run that was left out may not show its rating either when its group "
                "holds test runs, also when these are all run areas, and whatever rule left it out: it may be a test run mapped "
                "a second time.",
                "As many run lines and run areas must be read as the record of the dataset counts, so that none gets lost.",
                "Every run line that has heights and every run area that is to be shown must be in exactly one file, with a line "
                "that can be drawn.",
                "The shares of agreement counted from the files must be those that the finished candidates give the development "
                "runs and that the test stored for the test runs, for the lines and for the areas.",
                "The finished candidates must give the runs that they rated the stored predictions once more. Otherwise the page "
                "would show the ratings of another model than the one that was tested.",
                "In every resort at least a share of {resort_viewer.MIN_GROUND} of the points of its runs must have known "
                "ground below them. Otherwise the elevation models could not be read properly.",
                "No two resorts may have the same name on the page, and no file may have more than {resort_viewer.MAX_FILE_MB} "
                "MB.",
                "The new files are built in a folder of their own. If a check fails, the old ones stay as they are."),
        more=(
            ("Where everything comes from", "The ground is measured on the elevation models. The lines of the runs and lifts, "
             "with their heights, are those of the elevation step. Every rating on the page is by the finished candidates, "
             "so that a run has one rating at its own resort. They were trained on the development runs, so these agree with "
             "their official rating more often than runs that are new to a model, and the page says so. How often a "
             "prediction of some sureness is right is counted from the stored predictions of models that were trained "
             "without the run's group. This script fits no model."),
            ("Rating runs as if they lay at another resort", "Some predictors compare a run with the runs around it, such as "
             "its rank by steepness. The field \"Rate as if at\" works these out anew, as if the run lay at the chosen resort: "
             "among the runs of that resort and its neighbours, with this one run added. Each run is moved alone. All other "
             "predictors stay, because the run itself does not change. Its top keeps its height above the lowest point of its "
             "own group. When there are fewer than {model_config.MIN_GROUP_RUNS} runs to compare with, itself included, the "
             "candidates rate it without a comparison, as they do for a small resort."),
            ("What that rating is compared with", "With the rating at the run's own resort by the same finished candidate, so "
             "that the two differ only because of the resort. It is the rating that the page shows while the field is "
             "empty. Nobody rated these runs at the other resort, so the page shows no share of right ratings then. The candidates know the "
             "terrain of a resort and not how strict it is with its ratings, so the field says nothing about that."),
            ("What a resort is", "All runs of one group that carry the same resort name. A run without one joins the resort of "
             "the nearest named run of its group, if that is within {resort_shapes.JOIN_REACH_M} m, and says so. What is left "
             "of a group without a name is a resort of its own. It is called after a mapped ski area within "
             "{resort_shapes.NAME_REACH_M} m of one of its runs, or else after the nearest peak within "
             "{resort_shapes.PEAK_REACH_M} m, or else after its position."),
            ("Runs that are only areas", "Some runs are mapped as an area without a line. An area counts as such when it has "
             "less than {resort_shapes.AREA_LINE_M} m of run line inside. It is drawn at the resort of the nearest run within "
             "{resort_shapes.JOIN_REACH_M} m, as an outline, with its rating and the predictions like a line. Its height profile "
             "is that of one way down it. An area on which no way down was found has none. An area with more run line "
             "inside is not drawn, because that line stands for it, and neither is one that is farther from every run."),
            ("What is counted", "Lines and areas are never counted together. That holds for the shares of agreement, for the "
             "usual range of each figure and for how often predictions as sure as the one shown were right. For the areas the "
             "last two come from the development areas that share no ground with a run line, because nearly all areas shown are "
             "of that kind and the models do worse on them. The dashboard counts all lines and areas together, so its "
             "shares differ. The rank of a run in its group and the size of that group come from the dataset, and they count lines and "
             "areas."),
            ("What is simplified", "The lines have far more points than a picture needs. Each is thinned out twice: as seen "
             "from above, where it may move by {resort_shapes.OUTLINE_M} m, and as a height profile, where it may move by "
             "{resort_shapes.PROFILE_M} m. A point stays if one of the two needs it. Between the points that are left the "
             "height is mostly off by less than a metre, and by a few metres in the worst case. The figures of a run are those "
             "of the dataset, measured on the full line. Only the profile and the steepness shares below it come from the "
             "thinned line."),
            ("How fine the ground is", "The ground is a square grid of heights that reaches {resort_shapes.MARGIN_M} m beyond "
             "the outermost run or lift. Small resorts have a point every {resort_shapes.MIN_STEP_M} m. The larger a resort, "
             "the wider the step, up to {resort_shapes.FINE_STEP_M} m. It gets wider still only where one side would otherwise "
             "need more than {resort_shapes.MAX_GRID_CELLS} cells. Between two points of the grid a short steep pitch can "
             "vanish from the picture, but not from the figures of the run."),
            ("What a gap in the ground means", "Heights were fetched only around the ski ways. Where none are known the ground "
             "has a gap. It is no hole and no cliff. Gaps are not filled, because invented ground would look like measured "
             "ground."),
            ("What the page keeps back", "Until the final test of the candidates is finished, the page shows neither the "
             "rating of a test run nor a prediction for it. A run that the cleaning dropped shows no rating either when its "
             "group holds test runs, lines or areas. It may be one of them, mapped a second time, and which run it repeats is "
             "not stored. Its panel says why the rating is missing. This is stricter than the review files of the cleaning, "
             "which still say of a dropped run that it is freeride. No such rating or prediction, nor what is needed to "
             "work one out, is in the data files of the page, because whoever has a file can read it. The page of a quick run keeps the real test runs back for "
             "good."),
            ("How to run it for real", "The ground is measured as in the elevation step, so this script needs the same "
             "correction grids from the internet. Activate the conda env before you run it (`conda activate "
             "coding-projects`; it sets `PROJ_NETWORK=ON`), and make sure that `cdn.proj.org` can be reached. Otherwise "
             "heights on USGS data differ slightly."),
        )),
    Step(
        key="match", title="Agreement with the official rating", scripts=("model_metrics.py", "model_dashboard.py"),
        what="Counts how often a model gives a run its official rating, a harder or an easier one, and how often it is at most "
             "one or two classes off. The dashboard shows these shares together with all other results.",
        why="These shares need no statistics to be understood. They also show to which side a model errs, which matters more "
            "to a skier than an error as such: a run that is harder than announced can be dangerous.",
        reads=(("model/metrics.json", "the results of the test, with a count of the runs by official and predicted class"),
               ("model/oof_predictions.csv", "the predictions for the development runs, for their shares on the dashboard"),
               ("model/difficulty_dataset.json", "the record of the dataset, for the dashboard"),
               ("model/difficulty_cleaning.json", "the record of the cleaning, for the dashboard"),
               ("model/*.json", "the records and lists of the training, for the dashboard"),
               ("model/*.csv", "the other tables of the training and the test, for the dashboard"),
               ("model/resorts/manifest.json", "the record of the 3D map, to see whether it shows the same models and their "
                "test"),
               ("model/resorts/ratings.csv", "the class the 3D map shows, set beside the predicted one in the list of the "
                "largest misses")),
        writes=(("model/difficulty_model_dashboard.html", "the dashboard: all results on one page"),),
        manifest="model/metrics.json", compared="model/metrics.json",
        checks=("The dashboard is not written when it would have more than {model_dashboard.MAX_PAGE_MB} MB, when a line of a "
                "chart has more than {model_dashboard.MAX_POINTS} points or a value that is no number, or when a chart or "
                "table does not say how to read it.",),
        more=(
            ("What is compared", "The official rating is the one in OSM, in the classes of the model. A model gives every "
             "class a probability, and only the most probable class counts here. How sure the model was does not show, so a "
             "miss by a hair counts like a gross one. The other measures look at the probabilities."),
            ("How to read the shares", "The same, a harder and an easier rating add up to all runs. The shares within one and "
             "within two classes include the runs that got their official rating. The last of them says next to nothing, "
             "because it leaves out only the easy runs that are called expert, and the reverse."),
            ("Compare models, not classes", "The scale limits to which side a model can err. An easy run cannot be called "
             "easier, and an expert run cannot be called harder. So these shares depend on how many runs of each class there "
             "are. They compare models on the same runs, but not one class or one resort with another."),
            ("Development runs and test runs", "The dashboard shows these shares for development runs too, from predictions by "
             "models that did not see them. They are slightly too good, and they are never added to those of the test."),
            ("Lines and areas", "The models learn from runs mapped as lines and from runs mapped as areas, and the shares here "
             "and on the dashboard count both. The 3D map counts lines and areas apart and leaves out the areas that a line "
             "stands for, so its shares differ from these."),
            ("One place for every measure", "All measures are worked out in `model_metrics.py`, from the training to the "
             "pages, so that a name means the same everywhere. The dashboard reads saved files only. It fits and scores "
             "nothing."),
        )),
    Step(
        key="groups", title="Compare groups with one and with several resorts", scripts=("group_stats.py", "group_page.py"),
        what="Compares the runs of groups that join several resorts with the runs of groups with one resort. For every variable, and "
             "at every official rating, the page Resort groups shows how the values are spread in both and measures how alike they "
             "are.",
        why="The models compare a run with the other runs of its group, a resort with its neighbours. Some groups join several "
            "resorts. If the runs in such groups were different ones at the same rating, to be steep for its group would mean "
            "something else there.",
        reads=(("model/difficulty_model_data.csv", "the runs with their variables, official ratings, groups and resort names"),
               ("model/candidates.json", "whether the final test is finished"),
               ("model/metrics.json", "which variables matter most to the candidates"),
               ("model/variable_analysis.csv", "which variables say most about the rating, while there are no results of the test"),
               ("model/development.json", "from which training the results are, for a warning")),
        writes=(("model/difficulty_model_groups.html", "the page Resort groups"),),
        settings=(Setting("SIZE_LIMITS", "group_stats"), Setting("DRAWS", "group_stats"), Setting("DRAW_SEED", "group_stats"),
                  Setting("ALPHA", "group_stats"), Setting("MIN_RUNS", "group_stats"), Setting("MIN_GROUPS", "group_stats"),
                  Setting("CHI2_BINS", "group_stats"), Setting("KS_BINS", "group_stats")),
        checks=("Every variable must be there for all runs and for each rating, and the runs of the ratings must add up to all runs.",
                "The shares of a histogram and of a pie must add up to all runs that are drawn.",
                "A value of a categorical variable that has no name on the page stops the build.",
                "The page is not written when it would have more than {group_page.MAX_PAGE_MB} MB."),
        more=(
            ("The sets of groups", "A group has one resort when all its runs that name a resort name the same one, and several "
             "when they name more. All runs count for this, also those without a rating. The map calls some resorts by several "
             "names, such as the two sides of a resort. They count as one here; the list is `SAME_RESORT` in `group_stats.py`. "
             "It changes no group and no figure of a run. Groups in which no run names a resort are drawn as a set of their own and "
             "are in no measure. The names are those of the dataset, which come from the outlines of the resorts. So such a group can "
             "still have got a name in the database, in the step that names the resorts."),
            ("Which runs are compared", "All rated runs that were not dropped, the test runs included, but only once the final test "
             "of the candidates is finished. Before that, in a smoke test, and when the dataset is not the one that was tested, "
             "development runs only. Because the test runs are included, a change to the comparison within the group that this page "
             "suggests cannot be confirmed on the test sets any more."),
            ("The measures", "For numbers the Kolmogorov-Smirnov distance: the largest gap between the two sets in the share of runs "
             "below any one value. For all variables Pearson's chi-squared, Cramér's V and the population stability index. They "
             "compare shares: of the categories, or of up to {group_stats.CHI2_BINS} bins. The bins are as equal in size as runs with "
             "the same value allow, which stay in one bin. All are worked out by scipy, but for the last one, which is that of the "
             "dashboard: its bins are made from the groups with one resort alone."),
            ("Why there are two p values", "The usual one treats every run as a separate observation. The runs of a resort are "
             "alike, so it is far too small and calls most variables different. The other one asks how often a difference at least "
             "as large comes about when the labels \"one resort\" and \"several resorts\" are dealt to whole groups at random, "
             "{group_stats.DRAWS} times. Groups with several resorts are larger, and larger resorts are steeper. So the labels are "
             "only exchanged within classes of size, counted in rated runs of all ratings together. A new class starts at each of these "
             "numbers of runs: {group_stats.SIZE_LIMITS}. The verdict goes by "
             "this second one: by the distance for numbers and by Cramér's V for categories."),
            ("What a verdict can say", "\"Different\" means that chance alone gives a difference this large less often than "
             "{group_stats.ALPHA} of the time, as a share. \"No clear difference\" does not mean that the sets are the same: few groups "
             "have several resorts, so a small difference cannot be told from chance. Many variables and ratings are compared, so "
             "a few of them look different by chance."),
            ("Where there is no verdict", "Some variables describe the group itself, such as its number of runs: {group_stats.GROUP_FIGURES}. "
             "They differ by what the sets are. Others compare a run with its group: {group_stats.WITHIN_GROUP_FIGURES}. How these are "
             "spread over all ratings together comes from the way they are worked out, so they get a verdict for one rating at a time "
             "only."),
            ("The charts", "The bars of a histogram lie between the percentiles {group_stats.SHOWN_RANGE} of all runs that are drawn, and "
             "the first and the last bar take the rest. When more than half of the runs are at zero, both charts leave these runs out, "
             "and the page says what share they are. The measures always count all runs with a value. The Q-Q plot "
             "needs {group_stats.MIN_RUNS} runs to draw of both sets that are compared."),
            ("Which variables are at the top", "The official rating, and then the {group_page.TOP_PREDICTORS} predictors of each candidate "
             "whose shuffling made its test results worse by the most. Without results of the test for the present candidates these are "
             "the {group_page.TOP_STRONGEST} variables with the highest information value on the development runs."),
        )),
    Step(
        key="ratings", title="Put the ratings into the database", scripts=("load_ratings.py",),
        what="Puts what the recommended candidate predicts for every run and run area into the database of the map, each under "
             "the permanent id of its run.",
        why="The predictions are in a file that names a run by its OSM object, which can change with the next map. In the "
            "database one question gives a run with its place, its heights and its rating, and the rating stays with its run when "
            "the map is updated.",
        reads=(("model/candidates.json", "which candidate is recommended, and whether its test is finished"),
               ("model/development.json", "the fingerprint of the model file"),
               ("model/models/*.joblib", "the recommended candidate, which rates the development runs"),
               ("model/metrics.json", "the results of the test, to make sure that the predictions are those that were tested"),
               ("model/predictions_all_runs.csv", "the predictions"),
               ("model/oof_predictions.csv", "the predictions for the development runs, as the training left them"),
               ("model/difficulty_model_data.csv", "the runs with their official ratings and their part in the test"),
               ("model/difficulty_cleaning.json", "from which dataset these runs were cleaned"),
               ("model/difficulty_dataset.csv", "that dataset; only its size and time are looked at"),
               ("model/difficulty_dataset.json", "of which moment the map was")),
        writes=(),
        checks=("The final test of the candidates must be finished, and all files must be about the same candidates and runs.",
                "The counts of the final test are worked out again from the predictions and must be the same.",
                "Every stored prediction for a development run must be the one that the training left.",
                "The model file must be the one of this training, and must give every other run its stored prediction: then it is the "
                "model that was tested.",
                "Every run must have a permanent id from the map that the ratings are about. It is looked up by all OSM objects that "
                "the run is made of, so a rating cannot land on another run that begins with the same one.",
                "Everything is written in a single step. If any of this fails, the ratings in the database stay as they were."),
        more=(
            ("What is stored", "For each run the most probable class, the expected class as a number between the classes, the "
             "probability of every class, and the official rating on the same scale, which is empty for a run without one. "
             "`ratings.current_ratings` shows this for all runs that are on the map today. `ratings.models` says how good the "
             "model was in its test."),
            ("How a prediction was made", "Every rating is by the finished model, so it is the same as on the 3D map. A development "
             "run is one that the model learned from, its official rating included, so such runs agree with their official rating "
             "more often than runs at a resort the model never saw. The column `split` tells which runs these are. How often the "
             "model is right is what the test says, never a count over this table."),
            ("When the map is updated", "The ratings stay as they are and are found by the permanent id. A run that is no longer "
             "on the map is not shown, and a new one has no rating until a model rates it. A run that was redrawn keeps the "
             "rating it got for its old shape; the column `osm_snapshot` says of which moment the map was."),
            ("Where its record is", "This step leaves no record in the data folder, so this page has no counts. The table "
             "`ratings.models` says which training was loaded, when, and from which files. The results of a smoke test are never "
             "loaded."),
        )),
    Step(
        key="limits", title="What the numbers do not show", scripts=(),
        what="Names what to keep in mind before relying on a prediction or a result.",
        why="Every figure on these pages answers one narrow question. Most mistakes come from reading more into it.",
        reads=(), writes=(),
        settings=(Setting("MIN_GROUP_RUNS", "model_config"),),
        more=(
            ("A rating is a convention", "Each resort rates its runs against each other, by its own custom. A model learns the "
             "average custom. So even a perfect model would disagree with many ratings, and a disagreement is no proof that "
             "either is wrong."),
            ("What is not in the data", "Snow, grooming on the day, moguls, ice and crowds. The prediction is about the "
             "terrain. Tags for glades and grooming come from mappers, and a run without such a tag may still be gladed or "
             "groomed."),
            ("Run areas", "Run areas are rated too, by the same models as run lines. Their figures describe their ground and one "
             "way down, which need not be the way they are skied, and where no way down was found the figures about it are "
             "missing. A run that is mapped and rated both ways counts twice, in the training and in the results. The 3D page "
             "shows such a run once, as its line."),
            ("Runs that get no prediction", "Those that the cleaning dropped: runs without heights for all or part of their "
             "length or with too few measured points, out of use, with heights from different zero levels, too steep to be "
             "true, drawn twice as a line, or with a rating that nobody knows, and run areas on level ground, which have no way "
             "down. The page about the cleaning counts them."),
            ("Figures of the development", "They are slightly too good. The predictors were chosen on all development runs, "
             "and the last choice between settings and between candidates was made on the folds that also give their scores. "
             "Only the results on the test runs say how good a model is."),
            ("Steepness bands", "The {len(elevation.BAND_COLUMNS)} columns with the share of a run in each steepness band "
             "describe the same slopes as the slope summary, which holds `p90_grade_pct`, the steepness of the steepest parts. "
             "So a band that is strong on its own need not make a model better. Whether the bands do is what the trials with "
             "block B answer, in the table of the blocks on the page about choosing the predictors: once they are taken out of "
             "the list for tree models, and once they are added to the slope summary alone. For describing a run they are good "
             "in any case."),
            ("One figure at a time", "Only the cumulative boosted model (F5) guarantees that more steepness never lowers the "
             "expected difficulty, as long as one of the steepness figures the rule covers grows and the others stay, and "
             "before a temperature. The most probable class can still change to an easier one. F2 and F4 give no such "
             "guarantee. F2 is explained by average effects on the expected class, not by its coefficients per class."),
            ("The run beside its resort", "The figures of block G compare a run with the other runs of its resort. So the "
             "whole resort must be mapped first, and a prediction can change when runs are added. Groups under "
             "{model_config.MIN_GROUP_RUNS} runs get no such figures (`ctx_missing`). Some of them are the same for all runs "
             "of a resort. So a model that uses these predictors can recognise a resort it has seen, which can help it "
             "only there."),
            ("The check of proportional odds", "The rows of one curve or one category belong together and cannot be read one "
             "by one. A row that could not be estimated says \"not estimable\" and never \"passes\"."),
            ("Stability of the choice", "How often a predictor was chosen again is counted on the lists as they are before the "
             "tree list is pruned and before the backward elimination."),
            ("Runs without a rating", "All predictions for runs without a rating are extrapolation: these runs can differ from "
             "the rated ones. `covariate_shift_auc` says how much."),
            ("Two names for one thing", "`p90_grade_pct` and `along_p90_deg` measure the same thing in two ways: as a grade "
             "over a stretch, and as an angle at every point. So chance can decide which of them leads a list. Read both as "
             "\"steepness along the run\"."),
            ("Files of the models", "The files of B1 and B2, and of F1, when it is a candidate, hold the ratings of the "
             "development runs they were fitted on. Do not hand them on as they are."),
        )),
    Step(
        key="provenance", title="Data, settings and commands", scripts=("model_config.py", "process_text.py", "process_pages.py"),
        what="Lists what it takes to make the results again: the state of the map, all settings of the model, the seeds, the "
             "versions of the libraries, and the commands in their order.",
        why="A result that nobody can make again cannot be checked. And when two results differ, this page shows whether the "
            "data, the settings or the code was another.",
        reads=(("raw/manifest.json", "the record of the download"), ("out/*.json", "the records of the steps on the map"),
               ("dem/manifest.json", "the record of the elevation models"),
               ("model/difficulty_dataset.json", "the record of the dataset"),
               ("model/difficulty_cleaning.json", "the record of the cleaning"),
               ("model/*.json", "the records of the training and the test"),
               ("model/*.csv", "some tables of the training"),
               ("model/resorts/manifest.json", "the record of the 3D map")),
        writes=(("model/difficulty_model_process.html", "these pages"),),
        manifest="model/candidates.json",
        settings=tuple(Setting(name, "model_config") for name in vars(mc) if name.isupper()),
        facts=(("Candidates frozen", "frozen_at"), ("Version of the code in git at the freeze", "git_commit"),
               ("Fingerprint of the candidates", "candidates_md5"), ("Fingerprint of the modelled runs", "data_signature"),
               ("Hash of the settings at the freeze", "config_hash")),
        checks=("The pages are not written when a number in a text could not be filled in, when a link leads to a page that "
                "does not exist, or when the file would have more than {process_pages.MAX_PAGE_MB} MB.",),
        more=(
            ("How a change is noticed", "Most scripts store a hash of their settings and their code beside their data, and the "
             "size and time of the files they read. When such a script is started again and all of this is the same, it does "
             "nothing. All settings of the model are in one file, so any change there counts for every step from the dataset "
             "on: build and clean the dataset again before the next training."),
            ("Why seeds", "Whatever is drawn at random, such as the test groups, the folds, the settings to try and the draws "
             "of the bootstrap, starts from a seed. The same seed gives the same draw. With the same files, settings and "
             "versions the results come out the same again."),
            ("How these pages stay true", "The words are written by hand and the numbers are not. For every script the pages "
             "know the fingerprint of the file that its text was last compared with. When the script has changed since, its "
             "page says so."),
        )),
    Step(
        key="glossary", title="Every measure explained", scripts=(),
        what="Says of every measure in the results what it means, whether higher or lower is better, and how it is worked out.",
        why="Each measure answers a question of its own, and none of them tells everything.",
        reads=(), writes=(),
        more=(
            ("Which ones count", "The models were chosen by the RPS. The main measures, which have an interval in the results "
             "of the test, are {model_metrics.HEADLINE_METRICS}, by their names in the files."),
            ("AUC and accuracy ratio", "The AUC is about a question with yes or no, such as whether a run is harder than easy. "
             "Of all pairs of a run with yes and a run with no, it is the share in which the first has the higher value; ties "
             "count one half. One half is chance and one is perfect. The accuracy ratio stretches this scale so that chance is "
             "zero and perfect is one; below zero the order is more often wrong than right."),
            ("The class and the score", "The class is the most probable one. The score is the mean of the classes, each "
             "counted by its probability, so it can lie between two of them. A model that wavers between two classes has a "
             "score between them, but still has to name one class. That is why the measures of the class and of the score can "
             "disagree."),
        )),
)


def steepness_texts() -> dict[str, str]:
    """Define the predictors whose names hold a limit of a band, a percentile or the length of a stretch.

    Returns:
        Name of the predictor -> its definition, for all that the settings give.
    """
    ground, along = "Share of the run's length on ground", "Share of the run's length that drops"
    line, stored = "along the line of the run", "In percent, from the elevation step."
    points, lowest = "worked out from the measured points", f"{SLOPE_BAND_EDGES[0]:g}"
    bands = [(f"{low:g}", f"{high:g}") for low, high in zip(SLOPE_BAND_EDGES, SLOPE_BAND_EDGES[1:])]
    texts = {}
    for low, high in bands:
        texts |= {f"slope_{low}_{high}_pct": f"{ground} of {low} to {high} degrees. {stored}",
                  f"along_{low}_{high}_pct": f"{along} at {low} to {high} degrees {line}. {stored}"}
    for over in (f"{deg:g}" for deg in SLOPE_OVER_DEG):
        texts |= {f"slope_over_{over}_pct": f"{ground} of {over} degrees or more. {stored}",
                  f"along_over_{over}_pct": f"{along} at {over} degrees or more {line}. {stored}"}
    texts |= {f"slope_0_{lowest}_pct": f"{ground} under {lowest} degrees. In percent, {points}.",
              f"slope_over_{lowest}_pct": f"{ground} of {lowest} degrees or more. In percent, {points}.",
              f"along_under_{lowest}_pct": f"Share of the run's length that drops at less than {lowest} degrees {line}, is level "
                                           f"or climbs. In percent, {points}.",
              f"along_over_{lowest}_pct": f"{along} at {lowest} degrees or more {line}. In percent, {points}."}
    texts |= {f"slope_p{p}_deg": f"{p}% of the run's length is on ground that is no steeper than this. In degrees, {points}."
              for p in mc.SLOPE_PERCENTILES}
    texts |= {f"along_p{p}_deg": f"{p}% of the run's length drops no more steeply than this {line}. In degrees, {points}."
              for p in mc.ALONG_PERCENTILES}
    texts |= {f"steepest_{m}m_deg": f"Mean slope of the ground on the steepest {m} m of the run, or on all of it when no part is "
                                    f"that long. In degrees, {points}." for m in mc.STEEPEST_WINDOWS_M}
    texts |= {f"steepest_{m}m_along_deg": f"Mean drop {line} on the {m} m where it drops most steeply. In degrees, {points}."
              for m in mc.STEEPEST_ALONG_WINDOWS_M}
    texts |= {f"longest_over_{deg}_m": f"Length of the longest stretch on ground of {deg} degrees or more. A gentler piece "
                                       f"shorter than {{model_config.BRIDGE_M}} m does not end it. In metres, {points}."
              for deg in mc.LONGEST_OVER_DEG}
    return texts | {f"len_over_{deg}_m": f"Length on ground of {deg} degrees or more, all stretches together. In metres, "
                                         f"{points}." for deg in mc.LENGTH_OVER_DEG}


def surroundings_texts() -> dict[str, str]:
    """Define the shares of a run inside and near each type of feature, as run_features.py measures them."""
    source = "In percent of its length, from the step that measures the surroundings."
    types = {"forest": "forest", "scrub": "scrub", "grassland": "grassland", "rock": "bare rock or scree", "glacier": "a glacier",
             "wetland": "a wetland", "terrain_park": "a terrain park", "cliff": "a cliff area", "water": "water"}
    beside = {"cliff": "a cliff", "water": "water or a stream", "lift": "a lift", "other_run": "another run",
              "road_path": "a service road, track or path"}
    texts = {f"{name}_inside_pct": f"Share of the run inside {words}. {source}" for name, words in types.items()}
    texts |= {f"{name}_near_pct": f"Share of the run within {{run_features.NEAR_M}} m of {words}"
                                  f"{', but not inside it' if name in types else ''}. {source}"
              for name, words in (types | beside).items()}
    return texts | {
        "unmapped_pct": f"Share of the run on ground of which nobody has mapped what covers it. {source}",
        "forest_total_pct": f"Share of the run inside or near forest: the two shares added up. {source}"}


PREDICTORS: dict[str, str] = {  # every predictor of model_config.BLOCKS -> what it measures, its unit and where it comes from
    # A: the slope summary
    "slope_mean_deg": "Mean slope of the ground under the run. In degrees, from the elevation step.",
    "slope_p90_deg": "90% of the measured points have ground that is no steeper than this. In degrees, from the elevation step.",
    "slope_max_deg": "Slope of the ground at the steepest point. In degrees, from the elevation step.",
    "cross_p90_deg": "How much the ground falls away to the side, left or right: 90% of the measured points have no more than "
                     "this. In degrees, from the elevation step.",
    "max_grade_pct": "Steepest grade over any {elevation.GRADE_WINDOW_M} m of the run. In percent, from the elevation step.",
    "p90_grade_pct": "90% of the grades over {elevation.GRADE_WINDOW_M} m are no steeper than this. In percent, from the "
                     "elevation step.",
    "avg_grade_pct": "Difference in height between the two ends of the run, over its length. The parts of a run that has "
                     "several are stored in any order, so there it is what all parts drop less what they climb, over their "
                     "length. In percent, from the elevation step.",
    # B, and the part of C that depends on a setting
    **steepness_texts(),
    # C: figures from the measured points
    "slope_sd_deg": "How much the slope of the ground varies along the run: its standard deviation. In degrees, worked out from "
                    "the measured points.",
    "fall_line_ratio": "Whether the run leads straight down: one if it does, zero if it only crosses the slope or climbs. A "
                       "ratio, worked out from the measured points. Missing on level ground.",
    "traverse_pct": "Share of the run that crosses a slope: ground of {model_config.TRAVERSE_SLOPE_DEG} degrees or more, on "
                    "which the run itself drops or climbs by less than {model_config.TRAVERSE_ALONG_DEG}. In percent, worked out "
                    "from the measured points.",
    "flat_pct": "Share of the run on ground under {model_config.FLAT_SLOPE_DEG} degrees. In percent, worked out from the "
                "measured points.",
    "uphill_pct": "Share of the run that climbs: its slope along the line of the run is under {model_config.UPHILL_ALONG_DEG} "
                  "degrees, where a negative slope means climbing. In percent, worked out from the measured points.",
    "cross_mean_abs_deg": "How much the ground falls away to the side on average, left or right. In degrees, worked out from the "
                          "measured points.",
    # D: size and shape
    "length_m": "Length of the run. In metres, from the elevation step.",
    "vertical_m": "Highest point of the run less its lowest. In metres, worked out from the figures of the elevation step.",
    "descent_m": "All drops of the run added up. If the line climbs more than it drops, it was drawn uphill, and the climbs are "
                 "taken. In metres, worked out from the figures of the elevation step.",
    "ascent_share": "How much of all ups and downs is climbing. A share from zero to one, worked out from the figures of the "
                    "elevation step.",
    "sinuosity": "Length of the run over the straight distance between its farthest ends, so one for a straight run. A ratio, "
                 "worked out from the line on the map. Missing for a closed loop.",
    "n_parts": "Number of separate parts of the line, more than one where joined pieces do not make a single line. A count, from "
               "the measured points.",
    # E: the surroundings
    **surroundings_texts(),
    # F: tags
    "gladed": "Whether it is tagged as a run through trees. One or zero, from the tag `gladed` in OSM.",
    "grooming_cat": "How it is groomed: classic, mogul, backcountry, other or untagged. A word, from the tag `piste:grooming` in "
                    "OSM.",
    "lit": "Whether it is tagged as lit. One or zero, from the tags `lit` and `piste:lit` in OSM.",
    "oneway": "Whether it is tagged as one-way. One or zero, from the tags `oneway` and `piste:oneway` in OSM.",
    "is_road": "Whether it is a road or path as well. One or zero, from the tag `highway` in OSM.",
    # G: the run beside its group
    "grp_n_runs": "Number of runs in the group of the run. A count, worked out by the cleaning.",
    "grp_vertical_m": "Highest point of all runs of the group less the lowest. In metres, worked out by the cleaning.",
    "grp_slope_p90_median": "Middle value of `slope_p90_deg` in the group: how steep its runs usually are. In degrees, worked "
                            "out by the cleaning.",
    "grp_slope_p90_iqr": "How much `slope_p90_deg` differs within the group: the width of the middle half of its values. In "
                         "degrees, worked out by the cleaning.",
    "slope_p90_grp_rank": "Rank of the run in its group by `slope_p90_deg`. A share up to one, which is the steepest run, worked "
                          "out by the cleaning.",
    "slope_p90_grp_z": "How far its `slope_p90_deg` is from the middle value of the group. In standard deviations of the group, "
                       "at most {model_config.GROUP_Z_LIMIT} either way, worked out by the cleaning.",
    "steepest_100m_grp_rank": "Rank of the run in its group by `steepest_100m_deg`. A share up to one, worked out by the "
                              "cleaning.",
    "length_grp_rank": "Rank of the run in its group by length. A share up to one, which is the longest run, worked out by the "
                       "cleaning.",
    "vertical_grp_rank": "Rank of the run in its group by `vertical_m`. A share up to one, worked out by the cleaning.",
    "ele_top_rel": "Where its highest point lies between the lowest and the highest point of the group. A share from zero, the "
                   "lowest, to one, worked out by the cleaning.",
    "ctx_missing": "Whether the group is too small to compare with, under {model_config.MIN_GROUP_RUNS} runs. The other figures "
                   "of this block are missing then. One or zero, worked out by the cleaning.",
    # H: how good the heights are
    "dem_coarse": "Whether some heights come from a coarse elevation model, on which short steep pitches are smoothed away. One "
                  "or zero, from the flag `coarse` of the elevation step.",
    # I: which way the ground faces
    "northness": "How much the ground faces north: one for north, minus one for south. A number, worked out from the main "
                 "direction that the elevation step found.",
    "eastness": "How much the ground faces east: one for east, minus one for west. A number, worked out from the main direction "
                "that the elevation step found.",
    "aspect_spread": "Whether the ground faces one way all along the run (zero) or every way (one). A number, from the elevation "
                     "step.",
    # J: line or area
    "is_area": "Whether the run is mapped as an area and not as a line. One or zero, from the column `mapped_as` of the elevation "
               "step.",
    # X1: where the run is
    "lat": "Latitude of the point halfway along the run. In degrees, from the line on the map.",
    "lon": "Longitude of the point halfway along the run. In degrees, from the line on the map.",
    "country": "US or Canada. A word, worked out from the zero level of the heights and the place.",
    # X2: words in the name
    **{name: f"Whether its name has one of these words: {', '.join(words)}. One or zero, from the tag `name` in OSM."
       for name, words in mc.NAME_KEYWORDS.items()},
}


def metric_texts() -> dict[str, tuple[str, str]]:
    """Explain every measure of the results.

    Returns:
        Key of model_metrics.METRIC_KEYS, or psi, se or match -> (what it says, in one sentence; how it is worked out). The
        formulas are those of the dashboard, with its symbols (WORDS["symbols"]).
    """
    cuts = list(enumerate(mc.CLASS_NAMES[:-1]))             # the questions "harder than ..?"
    says = {
        "n": "How many runs the other figures are about.",
        "accuracy": "How often the most probable class is the official rating.",
        "within_one": "How often the most probable class is the official rating or a class next to it.",
        "within_two": "How often it is at most two classes off, which fails only when an easy run is called expert or the "
                      "reverse.",
        "over_rate": "How often the model rates a run harder than it is officially rated.",
        "under_rate": "How often the model rates a run easier than it is officially rated.",
        "gross_error": "How often the model is more than one class off.",
        "balanced_accuracy": "The accuracy if every class counted the same, however many runs it has.",
        "f1_macro": "How well the classes are found and how rarely they are given wrongly, in one figure, where every class "
                    "counts the same.",
        "f1_weighted": "The same, but a class with more runs counts for more.",
        "rps": "How far the probabilities are from the official class, where a class further away counts as a larger miss; the "
               "models were chosen by it.",
        "rps_skill": "Which part of the RPS a model saves compared with giving every run the class shares of these very runs.",
        "log_loss": "How little the model expected the official classes: it is high when they had low probabilities.",
        "brier": "How far the probabilities are from the official class when the order of the classes is ignored.",
        "ar": "How well the score puts the runs in the order of their ratings: 0 is chance, 1 is perfect.",
        **{f"ar_threshold_{k}": f"The same for a single question: is a run harder than {name}?" for k, name in cuts},
        "auc_ovr_macro": "How well each class is told from all others by its own probability, as a mean over the classes.",
        **{f"ks_{k}": f"How far apart the model keeps the runs that are harder than {name} and the others, at the probability "
                      "that parts them best." for k, name in cuts},
        "kendall_tau": "How much more often the score puts two runs in the order of their ratings than in the reverse.",
        "mse_score": "The mean squared distance between the official class and the score, so that one large miss weighs more "
                     "than many small ones.",
        "rmse_score": "The typical distance between the official class and the score, in classes.",
        "mae_score": "The mean distance between the official class and the score, in classes.",
        "r2_score": "Which part of the differences between the ratings the score explains; at 0 the model is no better than "
                    "the mean rating.",
        "mse_class": "As the MSE, with the most probable class in place of the score.",
        "rmse_class": "As the RMSE, with the most probable class in place of the score.",
        "mae_class": "As the MAE, with the most probable class in place of the score.",
        "qwk": "How much better the classes agree than chance would have it, where a miss by two classes counts twice as much "
               "as two misses by one.",
        "lwk": "The same, where a miss by two classes counts as much as two misses by one.",
        "mcc": "How closely the predicted and the official classes go together when the order of the classes is ignored.",
        **{f"ece_{k}": f"How far the probability of being harder than {name} is from the share of runs for which it comes true."
           for k, name in cuts},
        "psi": "How differently a figure is spread in two sets of runs: at 0 there is no difference.",
        "se": "How much a figure from the folds, such as the difference between two models, could be off by chance.",
        "match": "How often a model gives the official rating, a harder or an easier one, and how often it is at most one or "
                 "two classes off."}
    shares = [(name, MATCH_METRICS[key]) for name, key, _ in md.MATCH_COLUMNS if key in MATCH_METRICS]
    formulas = md.FORMULAS | {
        "psi": md.MEASURES["Population stability index (PSI)"], "se": md.MEASURES["Standard error in cross-validation"],
        "match": "; ".join(f"{name}: {md.FORMULAS[metric]}" for name, metric in shares)}
    return {key: (words, formulas[key]) for key, words in says.items()}


# the shares of agreement by their name in model_metrics.match_shares -> their key among the metrics
MATCH_METRICS = {"same": "accuracy", "harder": "over_rate", "easier": "under_rate", "within_one": "within_one",
                 "within_two": "within_two"}
METRICS: dict[str, tuple[str, str]] = metric_texts()        # measure -> (what it says, its formula)

WORDS: dict[str, str] = {
    # the page as a whole
    "page_title": "How it was made",
    "subtitle": "Built {time}. The numbers are those that the scripts recorded when they ran.",
    "steps": "Steps",
    "previous": "Previous",
    "next": "Next",
    "turn": "Previous and next step",
    "quick_text": "Everything from the training on comes from a --quick run: a smoke test, not results. It only proves that the "
                  "scripts work. The map data and the dataset are those of the full run.",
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
    "review_of_others": "belongs to other candidates",
    "commands_note": "Run it from the main folder of the project, with the Python of the `coding-projects` environment.",
    "docstring": "{script}, as its code describes it",
    "docstrings_quick": "These texts are quoted as they are written, so they describe the full run too. A command with "
                        "`--final-test` opens the real test sets, which a quick run never does.",
    "command": 'python {folder}/{script} --data-dir "<data folder>"',
    "command_elevation.py": 'PROJ_NETWORK=ON python {folder}/{script} --data-dir "<data folder>"',
    "command_resort_viewer.py": 'PROJ_NETWORK=ON python {folder}/{script} --data-dir "<data folder>"',
    "command_feature_ids.py": 'python {folder}/{script} --data-dir "<data folder>" --report',
    "command_evaluate_models.py": 'python {folder}/{script} --data-dir "<data folder>" --final-test',
    "quick_command": "{command} --quick",
    # what is said about a record, a value or a script
    "not_recorded": "not recorded",
    "no_record": "No record of this step was found ({path}).",
    "other_candidates": "The record of this step belongs to other candidates ({path}).",
    "tables_missing": "The tables of this step are not shown, because a file that they are made from lacks a part that they "
                      "need",                   # the way out follows: the next text, or that of evaluate_models.refusal
    "run_script_again": "Run {script} again, and then the steps after it.",
    "from_manifest": "the record of the data",
    "from_code": "from today's code; the data file does not record it",
    "mark_note": "from today's code; the data file does not record it",
    "code_now": "the code now says {value}",
    "same_meaning": "see the line above",
    "script_same": "The scripts of this step are still those that made the data.",
    "script_changed": "Note: this script changed after the data was made. Settings that the record holds are shown as they were "
                      "then. The texts on this page, also those that say what a setting means, describe the script as it is now, "
                      "so parts of them may not hold for this data.",
    "scripts_behind_changed": "Note: the scripts behind this page changed after the data was made. Settings that the record "
                              "holds are shown as they were then. The texts on this page, also those that say what a setting "
                              "means, describe the scripts as they are now, so parts of them may not hold for this data.",
    "script_not_compared": "Whether the scripts of this step changed since the data was made is not compared.",
    "stale": "{script}: this script changed since this text was last checked, so the text may be out of date.",
    "took": "The last run took {time} and finished {finished}.",
    "took_unknown": "Finished {finished}, run time not recorded.",
    "opened_and_took": "The test runs were opened {opened}, and their predictions were saved {saved}. The last run that worked "
                       "out results from these predictions took {time} and finished {finished}.",
    "opened_and_took_unknown": "The test runs were opened {opened}, and their predictions were saved {saved}. The last run that "
                               "worked out results from these predictions finished {finished}; how long it took is not recorded.",
    "yes": "yes",
    "no": "no",
    "skipped": "skipped in quick mode",
    "nan": "no data",
    "from_hash": "the code, whose settings have not changed since",
    "settings_changed": md.SETTINGS_CHANGED,
    "settings_changed_data": "Settings changed since this data was made; the values below are today's.",
    "settings_changed_results": "Settings changed since these results were worked out; the values below are today's.",
    "opening_unknown": "How far the final test is, is not recorded.",
    "setting:MONOTONE_UP": "steepness predictors with a rule in F5: when one of them grows and the others stay, the expected "
                           "difficulty never falls (before a temperature); the most probable class can still become an easier "
                           "one",
    "setting:SEGMENT_BANDS": "kinds of runs made from a number: the name of each band and the value that it ends below; the last "
                             "band has no end",
    "setting:AREA_LINK_M": "a run area and a run line are on the same ground when this many metres of the line are inside the area",
    "setting:AREA_LINK_SHARE": "for a short line or a small area this share of the line, or of the longer side of the area, is "
                               "enough; two areas are on the same ground when they have this share of the smaller one in common",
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
    "col_run_lines": "Run lines",
    "col_run_areas": "Run areas shown",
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
    "col_rating": "Rating as mapped",
    "col_class": "Class",
    "col_predictor": "Predictor",
    "col_untagged": "Runs without the tag",
    "col_defined": "What it measures",
    "col_missing": "Missing for this share of the development runs",
    "col_used": "Used by",
    "col_status": "Status",
    "col_left": "Runs left",
    "col_done": "What happens",
    "col_dropped_share": "Share dropped",
    "col_part": "Part",
    "col_easy": "Easy",
    "col_intermediate": "Intermediate",
    "col_advanced": "Advanced",
    "col_expert": "Expert",
    "col_repeat": "Repeat",
    "col_fold": "Fold",
    "col_draw": "What was drawn",
    "col_first_seed": "First seed tried",
    "col_seed": "Seed used",
    "col_group": "Group",
    "col_stage": "Stage",
    "col_list": "List",
    "col_dropped": "Dropped",
    "col_threshold": "What is dropped",
    "col_block": "Block",
    "col_change": "Change",
    "col_n_predictors": "Predictors",
    "col_rps_before": "RPS before",
    "col_rps": "RPS",
    "col_difference": "Difference",
    "col_se": "Standard error",
    "col_result": "Result",
    "col_names": "Which",
    "col_steps": "What is done to it",
    "col_lower_cap": "Lower cap",
    "col_upper_cap": "Upper cap",
    "col_why": "Why",
    "col_family": "Id",
    "col_name": "Name",
    "col_how": "How it works",
    "col_uses": "Predictors it uses",
    "col_space": "What is tried",
    "col_budget": "Settings to draw in a full run",
    "col_tried": "Different settings tried",
    "col_number": "No.",
    "col_folds": "On which runs",
    "col_simpler": "Which setting is simpler, first things first",
    "col_tuning_fits": "Fits while searching",
    "col_final_fits": "Fits for the comparison",
    "col_unsettled": "Fits that did not settle",
    "col_candidate": "Candidate",
    "col_params": "Settings",
    "col_trees": "Trees",
    "col_temperature": "Temperature",
    "col_recommended": "Recommended",
    "col_to_best": "RPS above the best candidate",
    "col_within": "At most one standard error worse",
    "col_gate": "Gate",
    "col_limit": "Limit",
    "col_corrected": "Used",
    "col_measure": "Error",
    "col_error_before": "Before",
    "col_error_after": "After",
    "col_opened": "Opened",
    "col_saved": "Predictions saved",
    "col_present": "Of the present candidates",
    "col_key": "Name in the files",
    "col_about": "About",
    "col_note": "What to know",
    "col_kind": "Kind",
    "col_badge": "What the page calls it",
    "col_check": "Check",
    "col_which": "Runs",
    "col_formula": "How it is worked out",
    "col_better": "Better",
    "col_measure_name": "Measure",
    "col_test_set": "Test set",
    "col_official": "Official rating",
    "col_where": "Where they are in the table above",
    "col_warning": "Warning",
    "col_resort": "Resort",
    "col_grid_step": "Step of the grid, in metres",
    "col_record": "Record",
    "col_steps_of": "Pages about it",
    "col_took": "Time it took",
    "col_finished": "Finished",
    "col_what": "What",
    "col_hash": "Hash of its scripts",
    "col_same_today": "The same today",
    "col_library": "Library",
    "col_version": "Version",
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
    "matching_title": "How a run, run area or lift gets its id",
    "matching_note": "The rules are tried in this order for everything on the new map that gets an id, and the first that fits "
                     "decides. Run lines are only compared with run lines, run areas with run areas, and lifts with lifts.",
    "ratings_title": "From rating to class",
    "ratings_note": "OSM has more ratings than the model has classes. Ratings that say nearly the same share a class.",
    "no_class": "none, predicted only",
    "no_rating": "no rating",
    "other_spellings": "other spellings",
    "put_right": "put right by R01",
    "unknown_ratings": "unknown ratings",
    "class_unknown": "none, dropped by R04",
    "untagged_title": "Runs without a tag",
    "untagged_note": "They count as not gladed, not lit and so on; for grooming they have a value of their own.",
    "predictors_title": "The predictors",
    "predictors_note": "All figures that may help to predict a rating, by block. A model uses only some of them; the page about "
                       "choosing the predictors shows how the lists came about. The share that is missing was measured on the "
                       "development runs.",
    "predictors_of_areas": "The definitions are worded for a run line. For a run area, the columns `slope_...`, `flat_pct`, the "
                           "surroundings, the direction the ground faces and the highest and lowest point are about its whole "
                           "ground, and a \"share of the run's length\" is a share of that ground. The rest is about its path "
                           "down: the length is that of the path, the ends are where the path starts and ends, and a share is a "
                           "share of its length. Where the path gets stuck, the length is that of the straight line that takes "
                           "its place. The slope along the run, the slope to the side and the grades are then measured on the "
                           "whole ground in the direction of this line, and a share is a share of the ground again. These are "
                           "missing then: {model_config.PATH_PREDICTORS}. Latitude and longitude are those of a point on the "
                           "ground.",
    "not_analysed": "not analysed",
    "never_used": "never a predictor",
    "used_by_none": "none",
    "statuses_title": "What became of the runs",
    "rules_title": "The rules",
    "rules_note": "They are applied in this order. Runs left are those with a rating on the scale that no rule has dropped, "
                  "counted rule by rule. The first row shows all runs; unrated runs leave the count at {unrated} and freeride "
                  "runs at {freeride}. R11 counts the runs it dropped; those it kept have a flag in the next table.",
    "doubts_title": "The flags",
    "doubts_note": "A flag changes nothing. It marks a run whose rating or terrain may be less certain, so that the results can "
                   "be looked at with and without such runs. Runs that were dropped have their flags too.",
    "dropped_title": "Share of the runs dropped, by class",
    "dropped_note": "If one class lost far more runs than the others, the models would see a crooked picture of it.",
    "splits_title": "The parts, and the share of each class in them",
    "splits_note": "The classes should have about the same share in every part.",
    "folds_title": "The folds of the development runs",
    "seeds_title": "The seeds",
    "seeds_note": "A used seed above the first one means that the draws before it were not even enough. The trails of the "
                  "in-resort test set are drawn once, with the first seed of the first line.",
    "seed_test": "Out-of-resort test set",
    "seed_repeat": "Development folds, repeat {repeat}",
    "groups_title": "The largest groups of each part",
    "groups_note": "The numbers of the groups are given anew with every build of the dataset.",
    "funnel_title": "The stages, in order",
    "funnel_note": "A line per stage and list. In the first stages one list serves all models; later linear models and tree "
                   "models have lists of their own. A stage that had nothing to do has a dash.",
    "blocks_title": "What each block is worth",
    "blocks_note": "RPS of XGBoost (F4) on held-out development runs, {folds}. Lower is better, so a difference above zero means "
                   "that the list is worse after the change.",
    "taken_out": "taken out",
    "added": "added",
    "joins": "joins the lists",
    "joins_not": "does not join",
    "joins_never": "only measured",
    "lists_title": "The finished lists",
    "prepared:linear": "This is the list of F1.",
    "prepared:linear_full": "This is the list of F2.",
    "prepared:tree": "Only the neural network (F6) gets this list in the form shown here. F3, F4 and F5 use the same predictors "
                     "with their raw values and gaps.",
    "families_title": "Baselines and models",
    "tried_title": "The settings that were tried",
    "tried_note": "What is not listed here is the same for every try; see `FAMILY_PARAMS` above.",
    "stages_title": "The stages",
    "stages_note": "One run of the script goes through all of them. Everything is about development runs, and every score is "
                   "that of runs that the model did not see.",
    "fits_title": "How often each model was fitted",
    "order_title": "Which setting is simpler",
    "order_note": "For the rule of the simplest within one standard error.",
    "smaller": "{name}: smaller is simpler",
    "larger": "{name}: larger is simpler",
    "nothing_to_tune": "nothing to tune",
    "held_out_together": "all held-out runs of repeat {repeat} together",
    "candidates_title": "The candidates",
    "candidates_note": "The RPS in a reason is that of held-out development runs, {folds}. Lower is better.",
    "recommended_title": "Why one is recommended",
    "recommended_note": "The simplest comes first. RPS on held-out development runs, {folds}. The recommended candidate is the "
                        "first that is at most one standard error worse than the best.",
    "gates_title": "The gates",
    "gates_note": "Figures of held-out development runs, {folds}.",
    "passed": "passed",
    "failed_because": "failed: {message}",
    "temperatures_title": "The temperatures",
    "errors_title": "The errors before and after a correction",
    "errors_note": "Out-of-fold predictions of the development runs: {together}. So the RPS can differ slightly from that on the "
                   "page about the candidates, which is a {folds}. After means after the correction, also where it was not used "
                   "in the end because it did not help or was not needed.",
    "openings_title": "Every look at the test runs",
    "openings_note": "Only the first look was blind. What was changed after it may have been changed because of what it showed.",
    "results_title": "What is in metrics.json",
    "results_note": "Most of it is there once per test set: `out` is the out-of-resort test set and `in` the in-resort one.",
    "notes_title": "What to know about some of the figures",
    "notes_note": "As the evaluation wrote it into its record.",
    "notes_from_code": "From today's code, because there is no record.",
    "kinds_title": "The kinds of runs",
    "kinds_note": "The results of each are in `segments.csv` and on the dashboard. Where a kind is a yes or no, both sides get "
                  "figures. `mapped_as` tells run lines, run areas that share their ground with a run line (area on a line) "
                  "and all other run areas (area without a line) apart.",
    "checks_title": "The runs on which the candidates are fitted again",
    "shares_title": "The shares",
    "shares_note": "y is the official class and h the most probable class of the model, both as numbers: {classes}.",
    "example_title": "An example to count along",
    "example_note": "{model}, on the out-of-resort test set, {n} runs. Each line holds the runs of an official rating, and "
                    "each column those that the model gave a class.",
    "counted_title": "How the shares come from this table",
    "every_share_title": "The shares of all candidates",
    "where:same": "on the diagonal, where line and column are the same class",
    "where:harder": "to the right of the diagonal",
    "where:easier": "to the left of the diagonal",
    "where:within_one": "on the diagonal and right beside it, on both sides",
    "where:within_two": "everywhere but in the corners top right and bottom left",
    "run_kinds_title": "The kinds of run",
    "run_kinds_note": "What the page says about each run, so that a reader knows what a comparison with its rating is worth. The "
                      "areas are the runs that are mapped only as an area.",
    "kind_dropped": "Left out of the modeling. The page names the rule of the cleaning that dropped the run.",
    "warnings_title": "What the page warns about",
    "warnings_note": "These notes stand beside a run to which they apply.",
    "coarse_ground_title": "Resorts whose ground is coarser than usual",
    "coarse_ground_note": "They are so large that the usual step would need too many cells.",
    "facts_title": "The data, the hashes and the seeds",
    "map_of": "The map as it was at",
    "hash_now": "Hash of the settings today",
    "seed_base": "Base seed",
    "seed_bootstrap": "Draws of the bootstrap, {test_set} test set",
    "hashes_title": "Are the scripts still the same?",
    "hashes_note": "The hash that each record holds of the scripts and settings that made it, set beside that of today.",
    "versions_title": "Versions of the libraries",
    "versions_note": "The models were trained with these. Load the saved models with the same ones.",
    "times_title": "How long each step took",
    "times_note": "Each record holds the times of the last run of its script. For metrics.json that can be a run that worked on "
                  "from the saved predictions. Once the test runs were opened, the page about the test says when.",
    "all_commands_title": "All commands, in order",
    "all_commands_note": "Each needs the results of those before it. A step that is started again does nothing while its files, "
                         "settings and code are the same. The exception is the download, which fetches what has changed on the "
                         "map since. When a step makes its files anew, the steps that use them must be run again as well.",
    "all_commands_test": "The command with `--final-test` is meant to be run once: it opens the test runs, and only the first "
                         "look is blind. From then on the training refuses to train again, unless `--refreeze` forces it, which "
                         "stays on record. And when the modelled runs have changed, they no longer fit the frozen models, and "
                         "`evaluate_models.py` stops. So finish the download and every other change before the test.",
    "all_commands_quick": "These are the commands of a quick run. The scripts with `--quick` have a folder of their own for "
                          "what they make, `model/quick/`; the map and the dataset are those of the full run. They test on "
                          "development runs that were set aside, so the real test sets stay closed, and their results mean "
                          "nothing.",
    "all_commands_heights": "Activate the conda env before you run `elevation.py` or `resort_viewer.py` (`conda activate "
                            "coding-projects`; it sets `PROJ_NETWORK=ON`), and make sure that `cdn.proj.org` can be reached. "
                            "Otherwise heights on USGS data differ slightly.",
    "measures_title": "The measures",
    "symbols": "The symbols in the formulas: y is the official class as a number ({classes}), p_k the predicted probability of "
               "class k, s = Σ k·p_k the expected score, and h the class with the highest probability. P(y > k) is the sum of "
               "the probabilities of all classes harder than k. Means are over the runs.",
    "other_measures_title": "Other measures",
    "other_measures_note": "As the dashboard defines them; the page that they speak of is the dashboard.",
    "measure:psi": "PSI",
    "measure:se": "SE",
    "measure:match": "Shares of agreement",
    # the parts of metrics.json
    "result:overall": "Every measure of every candidate and baseline. The glossary explains each.",
    "result:intervals": "The interval of every main measure, from the bootstrap.",
    "result:per_class": "Per class: which part of its runs the model finds, and which part of the runs it puts there belong "
                        "there.",
    "result:confusion": "How many runs of each official class every model gave each class.",
    "result:deciles": "The runs sorted by their score and cut into parts of equal size, with the mean score and the mean "
                      "rating of each part.",
    "result:curves": "The points of the ROC and CAP curves, which show how well a model ranks the runs.",
    "result:paired": "The difference between every two candidates in each main measure, with its interval and p-values.",
    "result:vs_baselines": "The difference of each candidate to the simple rules B1 and B2 in each main measure, with its "
                           "interval.",
    "result:mcnemar": "How many runs only one of two candidates gets right, and whether that is more than chance.",
    "result:agreement": "How often two candidates give a run the same class.",
    "result:calibration": "Whether what a model calls likely happens as often as it says, at every step of the scale.",
    "result:in_vs_out": "How much better or worse the results on new trails of known resorts are than those at new resorts.",
    "result:notes": "What to know about some of the figures. They are in the table on this page and on the next one.",
    "result:stability": "The main measures on the runs a model was fitted on, on the development runs it did not see, and on "
                        "both test sets.",
    "result:psi": "How differently the scores and the predictors are spread in other runs than in those of the development.",
    "result:interpretation": "What the candidates go by: the weights of the first one, the importance of the predictors, the "
                             "effect of the most important ones, and contributions.",
    "result:group_bias": "Per resort, how much harder or easier it rates than the model does, and which share of all misses "
                         "the runs of a resort have in common.",
    "result:merge_check": "Whether the score tells the ratings apart that share a class.",
    "result:largest_group_effect": "The main measures with and without the largest group.",
    "result:score_only": "What the candidates say about runs without a rating, and how unlike the others these runs are.",
    "result:bootstrap": "How many draws there were, and the seed for each test set.",
    "result:candidates_md5": "The fingerprint of the candidates that were tested.",
    "result:inputs": "Size and time of the files that were read.",
    "result:config_hash": "The hash of the settings with which the results were worked out.",
    "result:rules_hash": "The hash of the settings and of the code.",
    "result:quick": "Whether this was a smoke test.",
    "result:started": "When the run that worked out these results started. It can be a later one than the run that opened the "
                      "test runs; when that was stands in `candidates.json`.",
    "result:finished": "When the run that worked out these results finished.",
    # more names in the tables of the analyses than the dashboard has
    "segment:resort": "Every resort with enough test runs",
    "segment:all runs": "All test runs together: once every run counts the same, and once every group does",
    "check:leave_band_out": "All runs with a rating, but for one band of longitude at a time, on which they are tested",
    # the blocks of predictors
    "block:A": "What the elevation step says about the whole run.",
    "block:B": "How much of the run is how steep, once for the ground and once along the run.",
    "block:C": "Figures that the elevation step does not have, worked out from every measured point of the run.",
    "block:D": "How long the run is, how far it drops, and what its line looks like.",
    "block:E": "What lies around the run. The limits for inside and near are on the page about the surroundings.",
    "block:F": "What mappers noted about the run besides its rating. Such notes are often missing.",
    "block:G": "How the run compares with the others of its resort. Resorts rate their runs against each other.",
    "block:H": "How good the heights are.",
    "block:I": "Which way the ground faces. The sun and the wind change the snow, but not the terrain.",
    "block:J": "Whether the run is mapped as a line or as an area. The figures of an area mean something slightly different, and "
               "this lets a model take that into account.",
    "block:X1": "Where the run is. A model must not learn resorts by heart, so these are never used. What they would add is only "
                "measured, on the page about choosing the predictors.",
    "block:X2": "Words in the name. A name can give the rating away, so these are never used either. What they would add is only "
                "measured.",
    # what became of a run in clean_dataset.py
    "status:model": "Has a class and no fault: it teaches or tests the models.",
    "status:score_only": "Has no class, because it has no rating or is rated freeride: it only gets a prediction.",
    "status:dropped": "A rule dropped it: it teaches nothing, tests nothing and gets no prediction.",
    "done:repair": "put right",
    "done:score_only": "only gets a prediction",
    "done:drop": "dropped",
    "done:flag": "flagged",
    "doubt:very_short": "Shorter than {model_config.VERY_SHORT_M} m.",
    "doubt:flat": "Less than {model_config.FLAT_VERTICAL_M} m between its highest and its lowest point.",
    "doubt:overlaps_longer_run": "A run line that lies along a longer line of another name.",
    "doubt:drawn_uphill": "The line does not end lower than it starts, or its parts, if it has several, climb more than they "
                          "drop: it was drawn uphill.",
    "doubt:steep_flag": "Has a grade over {elevation.STEEP_PCT}%.",
    "doubt:dem_coarse": "Some heights come from a coarse elevation model.",
    "doubt:mixed_sources": "The heights come from more than one elevation model.",
    "doubt:label_conflict": "Its pieces had different ratings. The hardest was kept.",
    "doubt:short": "At least {model_config.VERY_SHORT_M} m long, but shorter than {model_config.SHORT_M} m.",
    "doubt:very_long": "Longer than {model_config.VERY_LONG_M} m.",
    "doubt:is_road": "Is a road or path as well.",
    "doubt:closed_loop": "Ends about where it starts, so it has no sinuosity.",
    "doubt:aspect_missing": "The ground is so flat that it faces nowhere. Its direction is set to neutral values.",
    "split:dev": "Development: the models learn from these runs, and every choice is made on them.",
    "split:test": "Out-of-resort test: whole groups that no model has seen.",
    "split:test_in": "In-resort test: trails of groups of which the models know other trails.",
    # the stages of selection_log.csv, by stage and list
    "stage:allowlist/both": "What is not on the list of allowed predictors. The blocks {model_config.OPTIONAL_BLOCKS} come "
                            "later, as whole blocks.",
    "stage:quality/both": "What is missing for more than a share of {model_config.MAX_MISSING_SHARE} of the runs, or has the "
                          "same value for more than {model_config.MAX_ONE_VALUE_SHARE} of them.",
    "stage:power/both": "What says next to nothing about the rating: a mean information value under {model_config.MIN_IV} and an "
                        "accuracy ratio under {model_config.MIN_UNIVARIATE_AR}, both at once.",
    "stage:redundancy/tree": "All but the strongest of each cluster with a correlation over {model_config.TREE_CLUSTER_RHO}.",
    "stage:redundancy/linear": "The single steepness bands, because linear models use the shares over an angle. What does not "
                               "rise or fall steadily with the rating (rank correlation under {model_config.MONOTONE_RHO} over "
                               "the bins) or goes against the expected direction. All but the strongest of each cluster with a "
                               "correlation over {model_config.LINEAR_CLUSTER_RHO}. Then one at a time until no VIF is over "
                               "{model_config.VIF_LIMIT}.",
    "stage:block join/both": "Each of the blocks {model_config.OPTIONAL_BLOCKS} that does not lower the RPS by more than one "
                             "standard error.",
    "stage:redundancy with blocks/linear": "The same as for the list of the linear models before, once more, because a block has "
                                           "joined it.",
    "stage:pruning/tree": "What is no more important to XGBoost (F4) than the best of {len(model_config.PROBE_COLUMNS)} columns "
                          "of random numbers, unless the list is worse by more than one standard error without all of these.",
    "stage:backward elimination/linear": "For F1 only: one at a time what has the wrong sign or a p-value over "
                                         "{model_config.MAX_P}, as long as the RPS rises by {model_config.MAX_RPS_LOSS} at most. "
                                         "More go if over {model_config.MAX_LINEAR_PREDICTORS} are left.",
    "stage:spline/linear": "Nothing. For F1 only: a predictor gets a curve instead of a straight line when that lowers the RPS "
                           "by more than one standard error.",
    # the baselines and the kinds of model
    "family:B0": "Gives every run the shares that the classes have among the runs it learned from, whatever the terrain.",
    "family:B1": "An ordered logit with a single predictor, `slope_p90_deg`: a rule that looks only at how steep the steep part "
                 "of a run is.",
    "family:B2": "An ordered logit with a single predictor, `slope_p90_grp_rank`: how steep the run is among the runs of its "
                 "group.",
    "family:F1": "One weighted sum of the predictors says how hard a run is, and a cut between each two classes divides this "
                 "scale. Every weight can be read. The same weights must do for every cut.",
    "family:F2": "A weighted sum for each class. The larger the sum, the more probable the class. It does not know that the "
                 "classes have an order. Large weights cost something, so that weak predictors get small ones or none.",
    "family:F3": "The mean of many decision trees. Each is grown on a random part of the runs and looks at a random part of the "
                 "predictors at every fork.",
    "family:F4": "Many small decision trees, one after the other, each correcting the mistakes of those before it. A single "
                 "model gives the probabilities of all classes.",
    "family:F5": "The same kind of trees, but a model of its own for every step of the scale: is the run harder than easy, "
                 "harder than intermediate, and so on. A step can't be more probable than the one below it; where it comes out "
                 "so, it is lowered. When one of the steepness predictors named below grows, the answer may not fall.",
    "family:F6": "A small neural network: layers of weighted sums with a bend in between, which can follow any curve. How long "
                 "it learns is one of its settings.",
    # the stages of train_models.py, and the runs each looks at
    "train:1": "Describe every candidate predictor, and drop the weak ones and those that repeat others.",
    "train:2": "Take each block of predictors out or add it, to see what it is worth. The blocks "
               "{model_config.OPTIONAL_BLOCKS} join only if they help.",
    "train:3": "Drop from the list for tree models what is no better than random numbers.",
    "train:4": "Shorten the list of F1, and look for curves.",
    "train:5": "Repeat the choice of the predictors on parts of the runs, to see how much it depends on them.",
    "train:6": "Try many settings of every kind of model that has some.",
    "train:7": "Score the best {model_config.TOP_SETTINGS} settings of each kind, F1 and the baselines again, and choose one "
               "setting per kind.",
    "train:8": "Check the assumption of F1: the same weights at every cut between two classes.",
    "train:9": "Choose the candidates, and correct their probabilities where that helps.",
    "train:10": "Fit the candidates on fewer runs, to see whether more runs would make them better.",
    "train:11": "See whether new trails of known resorts are easier, and whether the runs without a rating look different.",
    "train:12": "Fit the candidates and the baselines on all development runs, and freeze the candidates.",
    "folds:1": "all development runs",
    "folds:2": "{first}",
    "folds:3": "{first}",
    "folds:4": "{first}; signs and p-values from all development runs",
    "folds:5": "the runs outside each fold of the first repeat",
    "folds:6": "{first}",
    "folds:7": "{final}",
    "folds:8": "all development runs",
    "folds:9": "the scores from which the settings were chosen; for the correction out-of-fold predictions, {together}",
    "folds:10": "{second}",
    "folds:11": "folds of whole trails; for the comparison also the runs without a rating, but only their terrain",
    "folds:12": "all development runs",
    # the gates of train_models.py
    "gate:better than the slope rule": "Its RPS less that of the slope rule (B1). It must be below the limit, which is "
                                       "{model_config.GATE_SE} standard errors under zero.",
    "gate:no sign of leakage": "Its accuracy at resorts that were held out. It must not be over the limit: that would be too "
                               "good to be true.",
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
    "flag:steep": "A run or other ski way with a grade over {elevation.STEEP_PCT}%, for a run area on its way down. Not used for "
                  "lifts.",
    "flag:coarse": "Some heights come from a model with pixels of more than {elevation.COARSE_RES_M} m, which smooths short "
                   "steep pitches away.",
    "flag:mixed_sources": "The heights come from more than one model.",
    "flag:mixed_datum": "The heights are counted from two different zero levels.",
    "flag:partial_data": "A part of the way has no heights.",
    "flag:no_data": "The way has no heights at all.",
    "flag:path_straight": "A run area whose path down gets stuck. Its ground was measured in the straight direction from top to "
                          "bottom instead.",
    "flag:path_wide": "A run area that has a way down and is {elevation.PATH_WIDE_M} m wide or more on average, so its path is one "
                      "way down of many.",
    "flag:few_pixels": "A run area that covers fewer than {elevation.FEW_PIXELS} pixels of its coarsest elevation model, so its "
                       "figures rest on almost nothing.",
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
    "schema:osm": "The map after joining, a table per layer, the resort of each run, and a line on what was loaded.",
    "schema:terrain": "The heights, profiles and slopes of the ski ways, the measured ground of the run areas and the ways down "
                      "them, the pieces of the elevation models, and the surroundings of the runs.",
    "schema:ski": "Views that are ready to use: runs, run areas, run routes and lifts with their heights and steepness, the runs "
                  "also with their resort, resorts with their heights, and the surroundings of the runs.",
    "schema:registry": "The permanent ids and their history. A load adds to it and never replaces it.",
    "schema:ratings": "What the recommended model says about every run and run area. A step of its own fills it, and a load of "
                      "the map leaves it alone.",
    "match:exact": "It is made of exactly the same OSM objects as before.",
    "match:overlap": "It shares a part of at least {feature_ids.MIN_OVERLAP} of its OSM objects with those of an id, counted on "
                     "the larger of the two sets.",
    "match:history": "It shares as many with those that an id had at an earlier load. An id that was retired can come back this "
                     "way.",
    "match:name_shape": "It has the same name, for a lift also the same type, and no point of its line or outline is "
                        "more than {feature_ids.SHAPE_MATCH_M} m from the old one: it was drawn again. Holes in a run area do "
                        "not count.",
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
    "elevation.py": "6f6d81e217c5795e7d2193f3c2822bb6",
    "run_features.py": "f4734f6f96b9d6b78884834e40dcbb2f",
    "resort_names.py": "00314d779ecaad9eb332a8c18582529b",
    "load_database.py": "9be9fa6bd932b479dab57c3bf17f9405",
    "feature_ids.py": "6c5139dc4a4a7f01971ab8b0243375bc",
    "build_dataset.py": "505e1676c05377c7957a793f92c8a9b8",
    "sample_features.py": "648e4ff5d60fb6e779b413cb74a4bb4e",
    "run_groups.py": "447c64418202264e1aedf08c66d4234a",
    "clean_dataset.py": "900cdd4a734759efdb18e1cfbfab5550",
    "variable_analysis.py": "f4ba1a55040f7ed96ae402e4c7d3fb98",
    "ordinal_models.py": "554738ca1b06ea94787816ecf6cbe43b",
    "train_models.py": "82d705f3b448680a85fab832b2247ed3",
    "model_metrics.py": "8f04910b1ec22ed5a2ab80af36230601",
    "evaluate_models.py": "f5a756bc172c676d5620fd89c65b1b93",
    "model_dashboard.py": "a9c2a6774a7373d96f9a74dc19286ead",
    "resort_viewer.py": "c2d52991bb3bffe88bc170421ee31413",
    "resort_shapes.py": "4ad6a9d00ce1472a972c758d10704fbf",
    "resort_page.py": "66e370b98a7a271321b34131d610ce54",
    "what_if.py": "9ad2b6e2d560748d69031d00a8cd3ca8",
    "model_config.py": "9dc7fe20fbe500f26959c2c7deb8cc34",
    "group_stats.py": "1ccad72d16cf997226dca4cf137a2ec4",
    "group_page.py": "c93b4b1426bb6c35b5cbeee10806608a",
    "load_ratings.py": "6c2865d906dc78bd2ce08eb140750993",
    "process_pages.py": "125459416cb765045ba1219144e88971",
}
