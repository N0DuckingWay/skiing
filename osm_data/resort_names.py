#!/usr/bin/env python3
"""Name the resort of downhill runs that touch no named resort outline.

elevation.py gives a run the name of the landuse=winter_sports outline that it touches. Many
resorts have no such outline in OpenStreetMap, or one that some of their runs lie outside of.
This step keeps every name that is there and adds more, by two rules:

    near_outline   the run lies within OUTLINE_REACH_M (half a mile) of a named outline. The
                   nearest one counts.
    group_site     no run of the whole group (difficulty_model/run_groups.py: runs within 2 km
                   of each other) has a resort after that, but OpenStreetMap has a named ski
                   site there: a site=piste relation that holds runs of the group, or a point
                   or area for a ski area within SITE_REACH_M of one. The site with the most
                   runs of the group names all of them; relations go first.

Names of things that are no downhill resort (terrain parks, tubing hills, ski jumps, nordic
centres, shops) are never added; see NOT_A_RESORT.

Reads <data-dir>/out/ski_nature_merged.gpkg, which is not changed. Writes, in the same folder:

    run_resorts.gpkg          table run_resorts, one row per run, run area and run route: layer,
                              osm_key, kind, resort, resort_source ("outline" for a name that was
                              there already, or the rule), resort_osm_key (the object that has
                              the name) and resort_distance_m
    run_resorts.json          input, settings and counts
    run_resorts_review.csv    one row per run that gained a name, with OpenStreetMap links
    run_resorts_review.html   the same by resort, with filters

The resort names in ski_elevation.gpkg and run_features.gpkg stay as they are on purpose: the
difficulty model forms its groups, and so its test sets, with them. load_database.py takes the
names of this step into ski.runs, ski.run_areas and ski.run_routes.

Typical usage example:

    python osm_data/resort_names.py --data-dir "/path/to/osm_data/data"

A build is skipped when the output is newer than the input and the settings are the same.
--force builds anyway; --report prints the counts and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from contextlib import closing
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "difficulty_model"))

import run_groups  # noqa: E402
from common import (DEFAULT_DATA_DIR, connect_ro, finish, log, now_iso, read_json, setup_logging, tmp_path,  # noqa: E402
                    write_json)
from download_dem import quiet_libraries, read_ski_ways, resort_of, text  # noqa: E402
from elevation import file_signature  # noqa: E402
from merge_features import METRIC_CRS, ground_distance, map_link, stretch, write_csv  # noqa: E402
from run_features import RUN_KINDS, link_for  # noqa: E402

OUTLINE_REACH_M = 804.672   # half a mile: a run this near to a named outline belongs to its resort
SITE_REACH_M = 1_500        # a point or area for a ski area stands for runs this near
MEMBER_M = 5                # a run is part of a relation when its middle is this near to a member of the relation
FAR_M = 5_000               # a run named after a site farther away than this is flagged for review

# Names of things that are no downhill resort. "Nordic" alone is not enough: Nordic Valley and
# Nordic Mountain are downhill resorts. The last part is for names that only say what is done there.
NOT_A_RESORT = re.compile(
    r"\bterrain park|\btub(e|ing)\b|\bsled|\btoboggan|\bsnow ?play\b|\bski jump|\bbiathlon|\bcross[- ]?country\b|"
    r"\bnordic\b(?! (mountain|valley))|\bskate park|\btraining area|\brentals?\b|\bshop\b|\bschool\b|"
    r"^(ski de montagne|hors[- ]piste|ski touring|backcountry)$", re.IGNORECASE)
# Names that say that the place is no longer in use.
CLOSED_NAME = re.compile(r"\bformer\b|\bclosed\b|\babandoned\b|\bferm[ée]e?\b", re.IGNORECASE)
SKI_SPORTS = {"skiing", "ski", "alpine_skiing", "downhill_skiing"}      # sport=* values of a downhill ski area
SITE_LAND = {"winter_sports", "recreation_ground"}      # landuse=* values that a ski area may have
OTHER_USES = ("leisure", "landuse", "building", "shop", "amenity", "tourism")   # tags that make a ski object something else
SITE_TAGS = ("sport", "site", "operator", "abandoned", "disused", *OTHER_USES)

OUTPUT_COLUMNS = ["resort", "resort_source", "resort_osm_key", "resort_distance_m"]


def rules() -> dict:
    """The settings that decide the result, for the manifest."""
    here = Path(__file__)
    return {
        "outline_reach_m": OUTLINE_REACH_M, "site_reach_m": SITE_REACH_M, "member_m": MEMBER_M, "far_m": FAR_M,
        "not_a_resort": NOT_A_RESORT.pattern, "ski_sports": sorted(SKI_SPORTS), "site_land": sorted(SITE_LAND),
        "script_md5": hashlib.md5(here.read_bytes() + Path(run_groups.__file__).read_bytes()).hexdigest(),
    }


def rules_hash() -> str:
    """A hash of rules(), to tell whether the output is from these settings."""
    return hashlib.md5(json.dumps(rules(), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- what counts as a resort

def not_a_resort(name: str) -> bool:
    """Whether a name is that of something other than a downhill resort, such as a tubing hill."""
    return NOT_A_RESORT.search(name) is not None


def is_ski_site(tags: dict[str, str]) -> bool:
    """Whether the tags of a point or area say that it stands for a ski area.

    Args:
        tags: The tags the object has, of those in SITE_TAGS.

    Returns:
        True for landuse=winter_sports, and for a skiing object that is a sports centre, lies on
        SITE_LAND or is nothing else. A pitch (one slope or a jump), a shop or a clubhouse is none.
    """
    if tags.get("landuse") == "winter_sports":
        return True
    if not SKI_SPORTS & set((tags.get("sport") or "").replace(" ", "").split(";")) or tags.get("shop"):
        return False
    return (tags.get("leisure") == "sports_centre" or tags.get("landuse") in SITE_LAND
            or not any(tags.get(key) for key in OTHER_USES))


# ---------------------------------------------------------------- the two rules

def near_pairs(things: gpd.GeoSeries, runs: gpd.GeoSeries, reach_m: float) -> pd.DataFrame:
    """Find the runs near each of some places.

    Args:
        things: Outlines or sites, in EPSG:4326.
        runs: Runs (or points on them), in EPSG:4326.
        reach_m: Largest distance on the ground, in metres.

    Returns:
        One row per pair within reach: thing and run (positions in the two arguments) and
        distance_m, 0 where they touch.
    """
    a, b = (np.asarray(g.to_crs(METRIC_CRS).array) for g in (things, runs))
    if not len(a) or not len(b):
        return pd.DataFrame({"thing": np.array([], int), "run": np.array([], int), "distance_m": np.array([], float)})
    # The projection stretches distances a little, so search somewhat farther and measure on the ground.
    thing, run = shapely.STRtree(b).query(a, predicate="dwithin", distance=reach_m * stretch(things.array) * 1.02)
    pairs = pd.DataFrame({"thing": thing, "run": run,
                          "distance_m": ground_distance(a[thing], b[run]) if len(thing) else np.array([], float)})
    return pairs[pairs["distance_m"] <= reach_m].reset_index(drop=True)


def middles(runs: gpd.GeoSeries) -> gpd.GeoSeries:
    """The point halfway along each line, and a point inside each area."""
    shapes = np.asarray(runs.array)
    is_area = np.isin(shapely.get_type_id(shapes), [3, 6])      # Polygon, MultiPolygon
    points = np.where(is_area, shapely.point_on_surface(shapes), None)
    points[~is_area] = shapely.line_interpolate_point(shapes[~is_area], 0.5, normalized=True)
    return gpd.GeoSeries(points, crs=runs.crs)


def site_of_groups(runs: gpd.GeoDataFrame, sites: gpd.GeoDataFrame) -> pd.Series:
    """Choose the ski site that names each group of runs.

    Args:
        runs: Runs with the column group; only groups that have no resort.
        sites: What read_sites returned.

    Returns:
        group -> position of its site. Relations that hold runs of the group go before points and
        areas; then the most runs, the shortest mean distance and the smaller osm_key count.
        Groups without a site are left out.
    """
    is_relation = sites["relation"].to_numpy(bool)
    pairs = pd.concat([
        near_pairs(sites.geometry[is_relation], middles(runs.geometry), MEMBER_M).assign(points=False),
        near_pairs(sites.geometry[~is_relation], runs.geometry, SITE_REACH_M).assign(points=True)], ignore_index=True)
    at = np.where(pairs["points"].astype(bool), pairs["thing"].map(dict(enumerate(np.flatnonzero(~is_relation)))),
                  pairs["thing"].map(dict(enumerate(np.flatnonzero(is_relation)))))
    pairs = pairs.assign(site=at.astype(int), group=runs["group"].to_numpy()[pairs["run"].astype(int)])
    found = pairs.groupby(["group", "site"]).agg(points=("points", "first"), n=("run", "size"), distance_m=("distance_m", "mean"))
    found = found.reset_index().assign(key=lambda f: sites["osm_key"].to_numpy()[f["site"]])
    found = found.sort_values(["group", "points", "n", "distance_m", "key"], ascending=[True, True, False, True, True])
    return found.drop_duplicates("group").set_index("group")["site"]


def add_names(runs: gpd.GeoDataFrame, outlines: gpd.GeoDataFrame, sites: gpd.GeoDataFrame) -> pd.DataFrame:
    """Give runs without a resort one, by the two rules of the module docstring.

    Args:
        runs: The runs in EPSG:4326, with group, outline (the resort name a run has already, or
            None) and outline_key (the outline that gave it).
        outlines: All resort outlines in EPSG:4326, with name (None for some) and osm_key.
        sites: What read_sites returned.

    Returns:
        A table with the index of runs and OUTPUT_COLUMNS, None (or NaN) for runs that still have
        no resort. A name that is there already is never changed.
    """
    runs = runs.reset_index(drop=True)
    named = runs["outline"].notna()
    out = pd.DataFrame({"resort": runs["outline"], "resort_source": pd.Series(np.where(named, "outline", None), dtype=object),
                        "resort_osm_key": runs["outline_key"].where(named, None), "resort_distance_m": np.where(named, 0.0, np.nan)})

    usable = outlines[np.array([isinstance(n, str) and not not_a_resort(n) for n in outlines["name"]], dtype=bool)]
    bare = np.flatnonzero(~named)
    pairs = near_pairs(usable.geometry, runs.geometry.iloc[bare], OUTLINE_REACH_M)
    pairs = pairs.assign(run=bare[pairs["run"]]).sort_values(["run", "distance_m", "thing"]).drop_duplicates("run")
    chosen = usable.iloc[pairs["thing"]]
    out.loc[pairs["run"], OUTPUT_COLUMNS] = pd.DataFrame({
        "resort": chosen["name"].to_numpy(), "resort_source": "near_outline", "resort_osm_key": chosen["osm_key"].to_numpy(),
        "resort_distance_m": pairs["distance_m"].to_numpy()}, index=pairs["run"].to_numpy())

    without = runs[~out["resort"].notna().groupby(runs["group"]).transform("any")]
    if len(without) and len(sites):
        site = without["group"].map(site_of_groups(without, sites)).dropna().astype(int)
        chosen = sites.iloc[site]
        distance = ground_distance(np.asarray(chosen.geometry.to_crs(METRIC_CRS).array),
                                   np.asarray(runs.geometry.loc[site.index].to_crs(METRIC_CRS).array)) if len(site) else []
        out.loc[site.index, OUTPUT_COLUMNS] = pd.DataFrame({
            "resort": chosen["name"].to_numpy(), "resort_source": "group_site", "resort_osm_key": chosen["osm_key"].to_numpy(),
            "resort_distance_m": distance}, index=site.index)
    return out.astype({c: object for c in OUTPUT_COLUMNS[:3]}).where(out.notna(), None).astype({"resort_distance_m": float})


# ---------------------------------------------------------------- reading

def read_sites(src: Path) -> gpd.GeoDataFrame:
    """Read the named objects that stand for a ski area without being an outline.

    Args:
        src: ski_nature_merged.gpkg.

    Returns:
        One row per site=piste relation, and per point or area that is_ski_site accepts, in
        EPSG:4326: name, osm_key, geometry, relation (True for relations) and closed (True if its
        name or tags say that it is no longer in use). Left out are NOT_A_RESORT names, resort
        outlines, and relations called after their operator, such as a federation.
    """
    parts = []
    for layer, prefix in (("other_relations", "r"), ("points", "n"), ("multipolygons", None)):
        with closing(connect_ro(src)) as con:
            columns = {row[1] for row in con.execute(f'PRAGMA table_info("{layer}")')}
            wanted = [f'"{tag}"' if tag in columns else f"json_extract(other_tags, '$.\"{tag}\"')" for tag in SITE_TAGS]
            where = "name IS NOT NULL" + (" AND landuse IS NOT 'winter_sports'" if layer == "multipolygons" else "")
            likely = " OR ".join([*("sport LIKE '%ski%'" for _ in [0] if "sport" in columns),
                                  "other_tags LIKE '%ski%'", "other_tags LIKE '%winter_sports%'", "other_tags LIKE '%piste%'"])
            ids = "osm_id, osm_way_id" if layer == "multipolygons" else "osm_id, NULL"
            rows = con.execute(f'SELECT fid, name, {ids}, {", ".join(wanted)} FROM "{layer}" WHERE {where} AND ({likely})').fetchall()
        keep = {}
        for fid, name, osm_id, way_id, *values in rows:
            tags = {tag: str(value) for tag, value in zip(SITE_TAGS, values) if value is not None}
            wanted_kind = tags.get("site") == "piste" and name != tags.get("operator") if prefix == "r" else is_ski_site(tags)
            if wanted_kind and not not_a_resort(name):
                closed = CLOSED_NAME.search(name) is not None or "yes" in (tags.get("abandoned"), tags.get("disused"))
                key = f"{prefix}{osm_id}" if prefix else f"r{osm_id}" if osm_id else f"w{way_id}"
                keep[fid] = {"name": name, "osm_key": key, "relation": prefix == "r", "closed": closed}
        if keep:
            shapes = pyogrio.read_dataframe(src, layer=layer, fids=list(keep), columns=[], fid_as_index=True)
            parts.append(shapes.join(pd.DataFrame.from_dict(keep, orient="index")))
    if not parts:
        return gpd.GeoDataFrame({"name": [], "osm_key": [], "relation": [], "closed": []}, geometry=[], crs=4326)
    sites = pd.concat(parts, ignore_index=True)
    return sites[~(sites.geometry.isna() | sites.geometry.is_empty)].reset_index(drop=True)


def group_points(runs: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The points by which run_groups.assign_groups links runs: both ends and the middle.

    Args:
        runs: The runs in EPSG:4326.

    Returns:
        A (points, run_index) tuple as assign_groups takes it. The ends of an area are its
        northernmost and southernmost point. (The difficulty model takes the ends of the path down
        it, which needs elevation data, so its groups can differ a little.)
    """
    points, middle = [], shapely.get_coordinates(middles(runs.geometry).array)
    for shape, centre in zip(runs.geometry, middle):
        parts = shapely.get_parts(shape)
        xy = shapely.get_coordinates(shape if shape.geom_type.endswith("Polygon")
                                     else [shapely.get_point(parts, 0), shapely.get_point(parts, -1)])
        points += [xy[xy[:, 1].argmin()], centre, xy[xy[:, 1].argmax()]]
    return np.array(points), np.repeat(np.arange(len(runs)), 3)


def read_runs(src: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Read the runs with the resort and group they have, and the resort outlines.

    Args:
        src: ski_nature_merged.gpkg.

    Returns:
        A (runs, outlines) tuple. runs has one row per run, run area and run route: layer, osm_key,
        kind, name, outline, outline_key, group and geometry. outlines has name and osm_key.
    """
    ways = read_ski_ways(src)
    at, outlines = resort_of(ways)
    names = np.array([text(n) for n in outlines["name"]] + [None], dtype=object)       # -1, for no outline, takes the last
    keys = np.array([*outlines["osm_key"], None], dtype=object)
    ways = ways.assign(outline=names[at], outline_key=keys[at])
    runs = gpd.GeoDataFrame(ways[ways["kind"].isin(RUN_KINDS)].reset_index(drop=True), geometry="geometry", crs=4326)
    runs["group"], summary = run_groups.assign_groups(*group_points(runs), runs["outline"])
    log.info("%s runs in %s groups", f"{len(runs):,}", f"{summary['n_groups']:,}")
    return runs, gpd.GeoDataFrame(outlines.assign(name=names[:-1]), geometry="geometry", crs=4326)


# ---------------------------------------------------------------- review

def review_rows(runs: gpd.GeoDataFrame, found: pd.DataFrame, sites: gpd.GeoDataFrame) -> list[dict]:
    """One review row for every run that gained a resort.

    Args:
        runs: The runs given to add_names, with name.
        found: What it returned.
        sites: The ski sites.

    Returns:
        The rows of run_resorts_review.csv, sorted by rule and resort. flags has "closed" (the site
        is no longer in use) and "far" (it is over FAR_M from the run).
    """
    closed = set(sites.loc[sites["closed"].astype(bool), "osm_key"])
    sizes = runs["group"].map(runs["group"].value_counts())
    rows = []
    for run, size, new in zip(runs.itertuples(), sizes, found.itertuples()):
        if new.resort is None or new.resort_source == "outline":
            continue
        flags = [flag for flag, on in (("closed", new.resort_osm_key in closed), ("far", new.resort_distance_m > FAR_M)) if on]
        rows.append({
            "rule": new.resort_source, "resort_before": "", "resort_after": new.resort, "flags": ";".join(flags),
            "source_key": new.resort_osm_key, "source_link": link_for(new.resort_osm_key),
            "distance_m": round(new.resort_distance_m), "layer": run.layer, "osm_key": run.osm_key,
            "run_name": text(run.name) or "", "osm_link": link_for(run.osm_key), "map_link": map_link(run.geometry),
            "group": f"g{run.group}", "group_runs": int(size)})
    return sorted(rows, key=lambda r: (r["rule"], r["resort_after"], r["osm_key"]))


# Template for run_resorts_review.html. __DATA__ becomes {"meta": text, "rows": rows}; the page puts the runs of one
# resort, rule and group together.
REVIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Resort names review</title>
<style>
:root{--bg:#fff;--fg:#1d1d1f;--muted:#6e6e73;--line:#e5e5ea;--accent:#0a66c2;--chip:#f2f2f7}
@media (prefers-color-scheme:dark){:root{--bg:#1c1c1e;--fg:#f2f2f7;--muted:#a1a1a6;--line:#3a3a3c;--accent:#64a8ff;--chip:#2c2c2e}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,sans-serif}
header{padding:16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg)}
h1{font-size:18px;margin:0 0 8px} .meta{color:var(--muted);font-size:12px}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
input,select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
input{flex:1;min-width:200px}
main{padding:0 16px 32px;overflow-x:auto}
table{border-collapse:collapse;width:100%;margin-top:8px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted)} td.n{text-align:right;font-variant-numeric:tabular-nums}
a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
.chip{display:inline-block;padding:1px 6px;border-radius:10px;background:var(--chip);font-size:12px;margin:1px 2px 1px 0}
</style></head><body>
<header><h1>Resort names review</h1><div class="meta" id="meta"></div>
<div class="controls"><select id="rule"><option value="">Both rules</option><option>group_site</option><option>near_outline</option></select>
<select id="flag"><option value="">Flagged or not</option><option>closed</option><option>far</option></select>
<input id="q" type="search" placeholder="Filter by resort, run or OSM id..."></div>
<div class="meta" id="count"></div></header>
<main><table><thead><tr><th>Resort given</th><th>Rule</th><th>Flags</th><th>Name comes from</th><th>Map</th><th>Runs named</th>
<th>Runs in group</th><th>Farthest run</th><th>Runs</th></tr></thead><tbody id="body"></tbody></table></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);const $=id=>document.getElementById(id);
$('meta').textContent=D.meta;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const link=(u,t)=>`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`;
const sets=new Map();
for(const r of D.rows){const k=[r.rule,r.source_key,r.group].join('|');if(!sets.has(k))sets.set(k,[]);sets.get(k).push(r);}
const all=[...sets.values()].sort((a,b)=>b.length-a.length);
function render(){const rule=$('rule').value,flag=$('flag').value,q=$('q').value.toLowerCase();
 const shown=all.filter(s=>(!rule||s[0].rule===rule)&&(!flag||s.some(r=>r.flags.split(';').includes(flag)))&&(!q||JSON.stringify(s).toLowerCase().includes(q)));
 $('body').innerHTML=shown.map(s=>{const f=s[0],flags=[...new Set(s.flatMap(r=>r.flags?r.flags.split(';'):[]))];
  return `<tr><td>${esc(f.resort_after)}</td><td>${esc(f.rule)}</td><td>${flags.map(x=>`<span class="chip">${esc(x)}</span>`).join('')}</td>
 <td>${link(f.source_link,f.source_key)}</td><td>${link(f.map_link,'map')}</td><td class="n">${s.length}</td><td class="n">${f.group_runs}</td>
 <td class="n">${Math.max(...s.map(r=>r.distance_m)).toLocaleString()} m</td>
 <td><details><summary>show</summary>${s.map(r=>`<span class="chip">${link(r.osm_link,r.run_name||r.osm_key)}</span>`).join('')}</details></td></tr>`}).join('');
 $('count').textContent=`${shown.length.toLocaleString()} resorts and groups, ${shown.reduce((n,s)=>n+s.length,0).toLocaleString()} runs`;}
for(const id of ['rule','flag','q'])$(id).oninput=render;render();
</script></body></html>
"""


# ---------------------------------------------------------------- main

def summarize(runs: gpd.GeoDataFrame, found: pd.DataFrame, rows: list[dict]) -> dict:
    """Count runs and groups with a resort before and after, for the manifest and --report."""
    groups = pd.DataFrame({"group": runs["group"], "before": runs["outline"].notna(), "after": found["resort"].notna()})
    any_run = groups.groupby("group")[["before", "after"]].any()
    return {
        "runs": len(runs), "groups": len(any_run),
        "runs_without_resort": {c: int((~groups[c]).sum()) for c in ("before", "after")},
        "groups_without_resort": {c: int((~any_run[c]).sum()) for c in ("before", "after")},
        "runs_by_source": found["resort_source"].fillna("(none)").value_counts().to_dict(),
        "review_flags": {flag: sum(flag in r["flags"].split(";") for r in rows) for flag in ("closed", "far")},
    }


def self_checks(runs: gpd.GeoDataFrame, found: pd.DataFrame) -> list[str]:
    """Look for results that can't be right.

    Returns:
        What is wrong, one text each; an empty list if nothing is.
    """
    fails, had = [], runs["outline"].notna()
    if len(found) != len(runs) or runs[["layer", "osm_key"]].duplicated().any():
        fails.append("not exactly one row per run")
    if (found["resort"][had] != runs["outline"][had]).any():
        fails.append("a resort name that was there already has changed")
    if (found["resort_distance_m"][found["resort_source"] == "near_outline"] > OUTLINE_REACH_M).any():
        fails.append("a run is named after an outline out of reach")
    if found["resort"].notna().ne(found["resort_osm_key"].notna()).any():
        fails.append("a resort name without the object that it comes from")
    return fails


def main() -> None:
    """Run the step from the command line (options in the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help=f"where data is stored (default: {DEFAULT_DATA_DIR})")
    ap.add_argument("--force", action="store_true", help="rebuild even if the output is up to date")
    ap.add_argument("--report", action="store_true", help="print the counts; write nothing")
    args = ap.parse_args()
    setup_logging()
    quiet_libraries()

    out = args.data_dir.resolve() / "out"
    src, dst, manifest_path = out / "ski_nature_merged.gpkg", out / "run_resorts.gpkg", out / "run_resorts.json"
    review = [out / "run_resorts_review.csv", out / "run_resorts_review.html"]
    if not src.exists():
        sys.exit(f"Missing {src}. Run osm_data/merge_features.py first.")
    previous = read_json(manifest_path) or {}
    if (not (args.force or args.report) and dst.exists() and all(f.exists() for f in review)
            and previous.get("input") == file_signature(src) and previous.get("rules_hash") == rules_hash()):
        log.info("%s is up to date (use --force to rebuild)", dst.name)
        return

    started = now_iso()
    runs, outlines = read_runs(src)
    sites = read_sites(src)
    found = add_names(runs, outlines, sites)
    rows = review_rows(runs, found, sites)
    summary = summarize(runs, found, rows)
    print(json.dumps(summary, indent=2))
    failures = self_checks(runs, found)
    for f in failures:
        print("SELF-CHECK FAILED:", f)
    if failures:
        sys.exit("Self-checks failed; nothing written.")
    if args.report:
        return

    tmp = tmp_path(dst)
    tmp.unlink(missing_ok=True)
    pyogrio.write_dataframe(pd.concat([runs[["layer", "osm_key", "kind"]], found], axis=1), tmp, layer="run_resorts")
    finish(tmp, dst)
    write_csv(review[0], rows)
    snapshot = (read_json(out / "ski_nature_merged.json") or {}).get("input_snapshot")
    meta = (f"OSM snapshot {snapshot or 'unknown'}. {len(rows):,} runs gained a resort name. near_outline = within half a mile of "
            f"a named outline; group_site = a ski point, area or relation names a whole group that had no resort. "
            f"Links open the objects on openstreetmap.org.")
    tmp = tmp_path(review[1])
    data = json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False).replace("</", "<\\/")
    tmp.write_text(REVIEW_HTML.replace("__DATA__", data), encoding="utf-8")
    finish(tmp, review[1])
    write_json(manifest_path, {
        "input": file_signature(src), "input_snapshot": snapshot, "rules_hash": rules_hash(),
        "rules": {k: v for k, v in rules().items() if k != "script_md5"}, "summary": summary,
        "started": started, "finished": now_iso()})


if __name__ == "__main__":
    main()
