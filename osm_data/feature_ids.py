#!/usr/bin/env python3
"""Give every ski run, lift and run area a permanent id that survives database reloads.

Each load of the database replaces the osm schema, and fids, even the osm_id of a merged
feature, can change between builds. Things that can't be rebuilt from OpenStreetMap
(skiers' saved runs, condition history, ids cached in the app) need an id that stays the
same. This module keeps those ids in the registry schema, which loads never replace:

    registry.features         one row per permanent id: kind (run, lift or run_area),
                              status (active, retired, merged), name, detail (difficulty or lift
                              type), first and last snapshot seen, merged_into, split_from
                              and the last known shape.
    registry.feature_members  the OSM objects each feature is made of, with the snapshots
                              they were first and last part of it (last is NULL while they
                              still are).
    registry.match_log        every decision of every load: the audit trail.

load_database.py calls assign() between staging and the swap, and applies the result in the
same transaction as the swap (apply_statements), so a failed load changes nothing.

Each run, lift or run area in the new data is matched to an existing id by these rules, in order:
    exact       the same set of OSM objects as the id's current members.
    overlap     shares at least MIN_OVERLAP (50%) of current members, counted against the
                larger of the two member sets. When an old feature split, its id goes to the
                piece sharing the most members (ties: the longer or larger piece). When old features
                were joined, the new feature keeps the id it shares the most with.
    history     shares at least MIN_OVERLAP of the members an active or retired feature had
                at some earlier load, counted against the larger of the two member sets (a
                way that was restored, for example). Members it still has don't count:
                overlap has already judged those. A retired feature that matches comes back.
    name_shape  none of the above, but the same name (spelling rules of merge_features.py),
                the same lift type for lifts, and every point within SHAPE_MATCH_M of the
                old shape: a feature that was drawn again.
    new         a new id: the feature's first OSM id (w4271938), with -2, -3, ... added if
                that id was ever used before. Ids are never reused.
An active id that nothing matched is retired. Runs only match runs, lifts only lifts and run
areas only run areas: a run drawn as a line and an area on the same ground are two features,
each with its own id. Run routes have none.

Splits and joins are recorded even when too little is shared to keep the id, so saved data
can still follow a feature to where it went:
    split_from  set on a new id if at least MIN_OVERLAP of the new feature's own members
                came from that old id (rule "split").
    merged_into set on an old id nothing matched if at least MIN_OVERLAP of its members are
                now in that one feature; the old id becomes merged instead of retired.

Every decision except exact is written to <data-dir>/out/feature_ids_review.csv and
feature_ids_review.html, with openstreetmap.org links before and after. A load in which every
decision is exact leaves the files of the last load that had others.

Typical usage example:

    python osm_data/feature_ids.py --data-dir "/path/to/osm_data/data" --report

--report prints what the next load would decide, without changing anything.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyogrio
import shapely

from common import DEFAULT_DATA_DIR, finish, log, read_json, setup_logging, tmp_path
from download_dem import osm_key
from merge_features import (
    GEOD,
    compare_names,
    ground_length,
    map_link,
    name_key,
    osm_link,
    present,
    stretch,
    to_metric,
    write_csv,
)

# The kinds of feature that get ids, in the order they are matched. A run is a line and a
# run_area a polygon; they never match each other.
KINDS = ("run", "lift", "run_area")
# The layer (and table of the osm schema) that holds each kind. A fid is unique only within it.
LAYER_OF = {"run": "lines", "lift": "lines", "run_area": "multipolygons"}
# How far (metres, on the ground) a redrawn feature may lie from its old shape: every
# point of each must be this close to the other (Hausdorff distance).
SHAPE_MATCH_M = 30.0
# Smallest share of members an old and a new feature must have in common to match by
# overlap or history: shared members / the larger of the two member counts. For history
# the old count is the members the id had at one earlier load. Also the smallest share of
# a piece's own members for split_from, and of an old id's members for merged_into.
MIN_OVERLAP = 0.5
# Rows of each kind in the review file on the first load, when every feature is new.
BOOTSTRAP_SAMPLE = 200
# OSM type letters used in merged_ids and member lists.
OSM_TYPES = {"n": "node", "w": "way", "r": "relation"}

# The registry schema. Created once and never dropped; see the module docs. The last statement
# lets a registry that was made before run areas had ids take them.
REGISTRY_DDL = """
CREATE SCHEMA IF NOT EXISTS registry;
CREATE TABLE IF NOT EXISTS registry.features (
    feature_id text PRIMARY KEY,
    kind text NOT NULL,
    status text NOT NULL CHECK (status IN ('active', 'retired', 'merged')),
    name text,
    detail text,
    first_seen_snapshot timestamptz NOT NULL,
    last_seen_snapshot timestamptz NOT NULL,
    merged_into text REFERENCES registry.features DEFERRABLE INITIALLY DEFERRED,
    split_from text REFERENCES registry.features DEFERRABLE INITIALLY DEFERRED,
    last_geom geometry(Geometry, 4326)
);
CREATE TABLE IF NOT EXISTS registry.feature_members (
    feature_id text NOT NULL REFERENCES registry.features DEFERRABLE INITIALLY DEFERRED,
    osm_type char(1) NOT NULL CHECK (osm_type IN ('n', 'w', 'r')),
    osm_id bigint NOT NULL,
    first_seen_snapshot timestamptz NOT NULL,
    last_seen_snapshot timestamptz,
    PRIMARY KEY (feature_id, osm_type, osm_id, first_seen_snapshot)
);
CREATE INDEX IF NOT EXISTS feature_members_osm ON registry.feature_members (osm_type, osm_id);
CREATE TABLE IF NOT EXISTS registry.match_log (
    loaded_at timestamptz NOT NULL,
    osm_snapshot timestamptz,
    feature_id text NOT NULL,
    kind text NOT NULL,
    rule text NOT NULL,
    old_members text[],
    new_members text[],
    note text
);
CREATE INDEX IF NOT EXISTS match_log_feature ON registry.match_log (feature_id);
""" + f"""
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = 'registry.features'::regclass
                   AND conname = 'features_kind_check' AND pg_get_constraintdef(oid) LIKE '%{KINDS[-1]}%') THEN
        ALTER TABLE registry.features DROP CONSTRAINT IF EXISTS features_kind_check,
            ADD CONSTRAINT features_kind_check CHECK (kind IN ({", ".join(f"'{kind}'" for kind in KINDS)}));
    END IF;
END $$;
"""

# Where assign() stages its decisions. permanent_ids is renamed to osm.permanent_ids with the
# rest of the staging schema and joined by the ski views; osm_key is the OSM object a row stands
# for, as in the terrain tables;
# id_old_changes is dropped once applied.
# It was called feature_ids before run areas had ids. An older checkout doesn't know the new
# name, so its load fails at the swap and changes nothing. Under the old name it would close
# the members of every run area, which it doesn't know either.
STAGING_DDL = """
CREATE TABLE {s}.permanent_ids (
    layer text NOT NULL,
    fid bigint NOT NULL,
    osm_key text NOT NULL,
    feature_id text NOT NULL UNIQUE,
    kind text NOT NULL,
    rule text NOT NULL,
    note text,
    split_from text,
    is_new boolean NOT NULL,
    members text[] NOT NULL,
    old_members text[],
    PRIMARY KEY (layer, fid),
    UNIQUE (layer, osm_key)
);
CREATE TABLE {s}.id_old_changes (
    feature_id text PRIMARY KEY,
    kind text NOT NULL,
    status text NOT NULL,
    merged_into text,
    rule text NOT NULL,
    note text,
    old_members text[],
    new_members text[]
);
"""


# ---------------------------------------------------------------- data

@dataclass
class NewFeature:
    """A run, lift or run area in the data being loaded.

    Attributes:
        kind: "run", "lift" or "run_area".
        fid: Its row in the layer of its kind (LAYER_OF; the same fid in the osm schema).
        members: Its OSM objects as "w123" / "r456", the representative (longest or largest
            piece) first. An unmerged feature has one member.
        name: Its name, or None.
        detail: Difficulty for a run or run area, lift type for a lift, or None.
        size: Length on the ground in metres, or for a run area its square metres. Only
            compared within a kind, to decide between pieces that share equally much.
        geom: Shapely geometry in EPSG:4326.
    """

    kind: str
    fid: int
    members: tuple
    name: str | None
    detail: str | None
    size: float
    geom: object = None

    @property
    def layer(self) -> str:
        """The layer its row is in."""
        return LAYER_OF[self.kind]

    @property
    def osm_key(self) -> str:
        """The OSM object its row stands for: the representative, whose osm_id the row keeps."""
        return self.members[0]

    @property
    def member_set(self) -> frozenset:
        """The members as a set, for comparing regardless of order.

        Returns:
            The members.
        """
        return frozenset(self.members)


@dataclass
class OldFeature:
    """An id already in registry.features.

    Attributes:
        feature_id: The permanent id.
        kind: "run", "lift" or "run_area".
        status: "active", "retired" or "merged".
        current: Its current members ("w123"); empty unless active.
        earlier: The member sets it had at earlier loads, in any order. May include the
            current one.
        name: Last known name, or None.
        detail: Last known difficulty or lift type, or None.
        geom: Last known shape (EPSG:4326), or None.
    """

    feature_id: str
    kind: str
    status: str
    current: frozenset
    earlier: tuple = ()
    name: str | None = None
    detail: str | None = None
    geom: object = None

    @property
    def past(self) -> frozenset:
        """Every member it ever had and doesn't have now.

        Returns:
            The members.
        """
        return frozenset().union(*self.earlier) - self.current


@dataclass
class Assignment:
    """The id given to one new feature.

    Attributes:
        feature: The new feature.
        feature_id: Its permanent id.
        rule: exact, overlap, history, name_shape, new or split.
        note: Details for the review file.
        is_new: True if the id was minted by this load.
        split_from: For a split piece, the id it split from.
        old_members: The members the id had before ("" for new ids).
        old_name: The id's previous name, for the review file.
        old_geom: The id's previous shape, for the review file.
    """

    feature: NewFeature
    feature_id: str
    rule: str
    note: str = ""
    is_new: bool = False
    split_from: str | None = None
    old_members: frozenset = frozenset()
    old_name: str | None = None
    old_geom: object = None


@dataclass
class OldChange:
    """An existing id that lost all its members in this load.

    Attributes:
        old: The id as it was.
        status: "retired" or "merged".
        merged_into: For merged ids, the id that took over its members.
        note: Details for the review file.
        new_members: For merged ids, the members of the feature it went into.
    """

    old: OldFeature
    status: str
    merged_into: str | None = None
    note: str = ""
    new_members: frozenset = frozenset()


@dataclass
class Result:
    """Everything one load decided.

    Attributes:
        assignments: One per new feature.
        old_changes: Ids retired or merged by this load.
        bootstrap: True if the registry was empty, so every id is new.
    """

    assignments: list = field(default_factory=list)
    old_changes: list = field(default_factory=list)
    bootstrap: bool = False

    def counts(self) -> dict[str, dict[str, int]]:
        """Count decisions by kind and rule, for logs and --report.

        Returns:
            {kind: {rule: count}}, including "retired" and "merged" for old ids.
        """
        out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for a in self.assignments:
            out[a.feature.kind][a.rule] += 1
        for c in self.old_changes:
            out[c.old.kind][c.status] += 1
        return {k: dict(v) for k, v in out.items()}


# ---------------------------------------------------------------- matching

def mint(rep: str, taken: set) -> str:
    """Make a new permanent id from a feature's representative OSM object.

    Args:
        rep: The representative member, such as "w4271938".
        taken: Every id ever used. The new id is added to it.

    Returns:
        rep itself, or rep with "-2", "-3", ... if that was already used.
    """
    fid, n = rep, 1
    while fid in taken:
        n += 1
        fid = f"{rep}-{n}"
    taken.add(fid)
    return fid


def shape_distance_m(a, b) -> float:
    """Measure how far apart two shapes are, as the largest gap between them.

    This is the Hausdorff distance (every point of each shape is at most this far from
    the other), measured in the North America Lambert projection and corrected to metres
    on the ground with its scale factor. Of polygons only the outer outlines count, so an
    island of trees that somebody adds to a run area doesn't make it another one.

    Args:
        a: A shapely geometry in EPSG:4326.
        b: A shapely geometry in EPSG:4326.

    Returns:
        The distance in metres.
    """
    ma, mb = to_metric([outline(a), outline(b)])
    return float(shapely.hausdorff_distance(ma, mb) / stretch(np.array([a]))[0])


def outline(geom):
    """Reduce a polygon to its outer rings; any other shape stays as it is.

    Args:
        geom: A shapely geometry.

    Returns:
        A MultiLineString for a polygon or multipolygon, else geom.
    """
    if geom.geom_type not in ("Polygon", "MultiPolygon"):
        return geom
    return shapely.multilinestrings(shapely.get_exterior_ring(shapely.get_parts(geom)))


def _greedy(pairs: dict, size: dict) -> list[tuple[int, str, int]]:
    """Pair new features with old ids, most shared members first.

    Args:
        pairs: {(new index, old id): shared member count}.
        size: {new index: length or area}, to break ties toward the larger piece.

    Returns:
        (new index, old id, shared count) for each pair taken; each index and id is used
        at most once.
    """
    order = sorted(pairs.items(), key=lambda kv: (-kv[1], -size[kv[0][0]], kv[0][1], kv[0][0]))
    used_new, used_old, out = set(), set(), []
    for (i, oid), n in order:
        if i not in used_new and oid not in used_old:
            used_new.add(i)
            used_old.add(oid)
            out.append((i, oid, n))
    return out


def match(new: list[NewFeature], old: list[OldFeature], taken: set) -> Result:
    """Decide the permanent id of every new feature, and what happens to old ids.

    Pure function: reads nothing and writes nothing, so it can be tested on small cases.

    Args:
        new: The runs, lifts and run areas being loaded.
        old: Every id in the registry (any status).
        taken: Every id ever used. New ids are added to it.

    Returns:
        The assignments and changes to old ids.
    """
    result = Result(bootstrap=not old)
    for kind in KINDS:
        _match_kind([n for n in new if n.kind == kind], [o for o in old if o.kind == kind],
                    taken, result)
    return result


def _match_kind(news: list[NewFeature], olds: list[OldFeature], taken: set, result: Result) -> None:
    """Match the new features of one kind to old ids and record the outcome.

    Applies the rules in order (exact, overlap, history, name_shape, new); a feature or id
    that an earlier rule has taken is not offered to a later one. Splits and joins are
    recorded from all shared members, not only from pairs strong enough to match by
    overlap. A piece of an old id that another feature kept gets a new id with split_from
    set and skips history and name_shape. Old ids that went into another feature become
    merged; other active ids nothing matched are retired. See the module docs for the
    rules in full.

    Args:
        news: The new features of a single kind.
        olds: The registry ids of that same kind, in any status.
        taken: Every id ever used. Ids minted here are added to it.
        result: Filled in place. Assignments are appended in fid order, and merged or
            retired old ids are appended to old_changes.
    """
    by_id = {o.feature_id: o for o in olds}
    size = {i: n.size for i, n in enumerate(news)}
    done: dict[int, Assignment] = {}
    used: set[str] = set()

    def take(i: int, o: OldFeature, rule: str, note: str = "") -> None:
        """Give old id o to new feature i, so later rules offer neither again.

        Args:
            i: Index of the new feature in news.
            o: The old id it keeps.
            rule: The rule that matched them.
            note: Details for the review file.
        """
        done[i] = Assignment(news[i], o.feature_id, rule, note, old_members=o.current or o.past,
                             old_name=o.name, old_geom=o.geom)
        used.add(o.feature_id)

    # Shared current members between new features and active ids.
    holder = defaultdict(list)
    for o in olds:
        if o.status == "active":
            for m in o.current:
                holder[m].append(o.feature_id)
    shared: dict[tuple[int, str], int] = defaultdict(int)
    for i, n in enumerate(news):
        for m in n.member_set:
            for oid in holder.get(m, ()):
                shared[(i, oid)] += 1
    # per_new and per_old hold every shared pair, for splits and joins. Only strong pairs
    # (at least MIN_OVERLAP of the larger side) may keep an id.
    per_new, per_old = defaultdict(dict), defaultdict(dict)
    for (i, oid), c in shared.items():
        per_new[i][oid] = c
        per_old[oid][i] = c
    strong = {(i, oid): c for (i, oid), c in shared.items()
              if c / max(len(news[i].member_set), len(by_id[oid].current)) >= MIN_OVERLAP}

    # 1. exact
    for i, n in enumerate(news):
        for oid in per_new[i]:
            if oid not in used and by_id[oid].current == n.member_set:
                take(i, by_id[oid], "exact")
                break

    # 2. overlap, then splits and merges
    open_pairs = {k: c for k, c in strong.items() if k[0] not in done and k[1] not in used}
    for i, oid, _ in _greedy(open_pairs, size):
        notes = []
        if len(per_old[oid]) > 1:
            tie = sum(c == per_old[oid][i] for c in per_old[oid].values()) > 1
            notes.append(f"split into {len(per_old[oid])} features; kept by the "
                         + ("largest of the pieces sharing the most" if tie else "piece sharing the most"))
        if len(per_new[i]) > 1:
            others = sorted(o for o in per_new[i] if o != oid)
            notes.append("joined with " + ", ".join(others))
        take(i, by_id[oid], "overlap", "; ".join(notes))
    # The old id each remaining new feature is a piece of, if at least MIN_OVERLAP of its own
    # members came from there.
    split_from = {}
    for i, n in enumerate(news):
        if i not in done and per_new[i]:
            src = max(per_new[i], key=lambda oid: (per_new[i][oid], oid))
            if per_new[i][src] / len(n.member_set) >= MIN_OVERLAP:
                split_from[i] = src
    # Pieces of an id that another feature kept are settled: they get a new id in step 5.
    settled = {i for i, src in split_from.items() if src in used}

    def mark_merged() -> None:
        """Mark free active ids merged if at least MIN_OVERLAP of them is in one matched feature."""
        for oid, news_of in per_old.items():
            if oid in used:
                continue
            best = max((i for i in news_of if i in done), key=lambda i: (news_of[i], size[i]), default=None)
            if best is None or news_of[best] / len(by_id[oid].current) < MIN_OVERLAP:
                continue
            target = done[best]
            result.old_changes.append(OldChange(by_id[oid], "merged", target.feature_id,
                                                f"merged into {target.feature_id}", target.feature.member_set))
            used.add(oid)

    mark_merged()

    # 3. history: ids still free (active or retired) that had at least MIN_OVERLAP of these
    # members at some earlier load. Members an id has now don't count (see past).
    free = [o for o in olds if o.feature_id not in used and o.status in ("active", "retired")]
    past_holder = defaultdict(list)
    for o in free:
        for m in o.past:
            past_holder[m].append(o.feature_id)
    hist: dict[tuple[int, str], int] = defaultdict(int)
    for i, n in enumerate(news):
        if i in done or i in settled:
            continue
        for oid in {oid for m in n.member_set for oid in past_holder.get(m, ())}:
            for had in by_id[oid].earlier:
                c = len((n.member_set & had) - by_id[oid].current)
                if c / max(len(n.member_set), len(had)) >= MIN_OVERLAP:
                    hist[(i, oid)] = max(hist[(i, oid)], c)
    for i, oid, _ in _greedy(hist, size):
        o = by_id[oid]
        take(i, o, "history", "came back" if o.status == "retired" else "")

    # 4. name_shape: drawn again with new OSM ids
    free = [o for o in olds if o.feature_id not in used and o.status in ("active", "retired")
            and o.geom is not None and name_key(o.name) is not None]
    todo = [i for i, n in enumerate(news) if i not in done and i not in settled
            and n.geom is not None and name_key(n.name) is not None]
    if free and todo:
        tree = shapely.STRtree(to_metric([o.geom for o in free]))
        new_m = to_metric([news[i].geom for i in todo])
        # Search a little wider than SHAPE_MATCH_M: the projection stretches distances by
        # up to ~11% in the north (see merge_features.stretch).
        cand: dict[tuple[int, str], float] = {}
        for i, gm in zip(todo, new_m):
            n = news[i]
            for j in tree.query(gm, predicate="dwithin", distance=SHAPE_MATCH_M * 1.2):
                o = free[int(j)]
                if compare_names(name_key(n.name), name_key(o.name))[0] is None:
                    continue
                if n.kind == "lift" and (n.detail or "") != (o.detail or ""):
                    continue
                d = shape_distance_m(n.geom, o.geom)
                if d <= SHAPE_MATCH_M:
                    cand[(i, o.feature_id)] = d
        for (i, oid), d in sorted(cand.items(), key=lambda kv: (kv[1], kv[0][1], kv[0][0])):
            if i in done or oid in used:
                continue
            o = by_id[oid]
            note = f"drawn again; {d:.0f} m from the old shape"
            take(i, o, "name_shape", note + ("; came back" if o.status == "retired" else ""))

    # 5. new ids, minted in fid order so reruns give the same ids
    for i in sorted((i for i in range(len(news)) if i not in done), key=lambda i: news[i].fid):
        n = news[i]
        fid = mint(n.members[0], taken)
        note = "" if fid == n.members[0] else f"{n.members[0]} was already used as an id"
        if i in split_from:
            src = by_id[split_from[i]]
            done[i] = Assignment(n, fid, "split", "; ".join(x for x in (f"split from {src.feature_id}", note) if x),
                                 is_new=True, split_from=src.feature_id, old_members=src.current,
                                 old_name=src.name, old_geom=src.geom)
        else:
            done[i] = Assignment(n, fid, "new", note, is_new=True)

    # Ids that went into a feature matched or minted since step 2 are merged; the active
    # ids then left are retired.
    mark_merged()
    for o in olds:
        if o.status == "active" and o.feature_id not in used:
            result.old_changes.append(OldChange(o, "retired", note="not found in this load"))

    result.assignments.extend(done[i] for i in sorted(done, key=lambda i: news[i].fid))


# ---------------------------------------------------------------- reading

def members_of(merged_ids, own_key: str) -> tuple:
    """List the OpenStreetMap objects a run, lift or run area is made of, the representative first.

    A feature can be one OSM object, or several ways and relations that
    merge_features.py joined into one. Each OSM object is written as a type letter
    plus its OSM id: "w" for a way, "r" for a relation, "n" for a node (so "w4271938" is
    way 4271938 on openstreetmap.org). These strings are the "members" that the matching
    rules compare between loads, and they become the rows of registry.feature_members.

    Args:
        merged_ids: The merged_ids column written by merge_features.py: the members of a
            merged feature separated by ";" ("w1;w2;r3"), the representative (the longest
            piece, whose osm_id the row keeps) first. None or NaN if the row was never
            merged.
        own_key: The row's own OSM object ("w123", "r456"; see download_dem.osm_key). Used
            only when merged_ids is empty, because then the feature is that single object.

    Returns:
        The members as a tuple of strings such as "w123". The first is the representative,
        which also names a new permanent id. A feature that was never merged has exactly
        one member, own_key.
    """
    if present(merged_ids) and str(merged_ids).strip():
        return tuple(m for m in str(merged_ids).split(";") if m)
    return (own_key,)


def is_downhill(piste_type) -> bool:
    """Check whether a piste:type value includes downhill ("downhill;sled" does).

    Args:
        piste_type: The piste_type column, or None/NaN if not set.

    Returns:
        True if one of its ;-separated values is downhill.
    """
    return present(piste_type) and "downhill" in str(piste_type).replace(" ", "").split(";")


def read_new_features(gpkg: Path, lift_types: list[str]) -> list[NewFeature]:
    """Read the runs, lifts and run areas from the GeoPackage being loaded.

    These are the rows of ski.runs, ski.lifts and ski.run_areas. A line that is both a lift
    and a run is counted as a lift, so every row gets one id.

    Args:
        gpkg: ski_nature_merged.gpkg.
        lift_types: aerialway values that count as lifts (load_database.LIFT_TYPES).

    Returns:
        The features: those of the lines layer in fid order, then the run areas in fid order.
    """
    quoted = ", ".join(f"'{t}'" for t in lift_types)
    columns = ["osm_id", "name", "piste_name", "piste_type", "piste_difficulty", "aerialway", "merged_ids"]
    out = []
    for layer, extra, where, measure in (
            ("lines", [], f"piste_type LIKE '%downhill%' OR aerialway IN ({quoted})", ground_length),
            ("multipolygons", ["osm_way_id"], "piste_type LIKE '%downhill%'", ground_area)):
        df = pyogrio.read_dataframe(gpkg, layer=layer, fid_as_index=True, columns=columns + extra, where=where)
        found = []
        for (fid, row), geom, size in zip(df.iterrows(), df.geometry.values, measure(df.geometry.values)):
            if layer == "lines" and row["aerialway"] in lift_types:
                kind, detail = "lift", row["aerialway"]
            elif is_downhill(row["piste_type"]):
                kind = "run" if layer == "lines" else "run_area"
                detail = row["piste_difficulty"] if present(row["piste_difficulty"]) else None
            else:
                continue
            name = row["name"] if present(row["name"]) else (row["piste_name"] if present(row["piste_name"]) else None)
            members = members_of(row["merged_ids"], osm_key(layer, row["osm_id"], row.get("osm_way_id")))
            found.append(NewFeature(kind, int(fid), members, name, detail, float(size), geom))
        out += sorted(found, key=lambda n: n.fid)
    return out


def ground_area(geoms) -> np.ndarray:
    """Measure polygons on the ground, on the WGS84 ellipsoid.

    Args:
        geoms: Shapely polygons or multipolygons in EPSG:4326.

    Returns:
        Their areas in square metres.
    """
    return np.array([abs(GEOD.geometry_area_perimeter(g)[0]) for g in shapely.orient_polygons(list(geoms))], dtype=float)


def copy_out(psql_cmd: list[str], query: str) -> list[list[str]]:
    """Run a query and return its rows, read as CSV so any text survives.

    Args:
        psql_cmd: The psql command line (load_database.psql_cmd).
        query: A SELECT.

    Returns:
        The rows, each a list of strings ("" for NULL).
    """
    res = subprocess.run(psql_cmd + ["-f", "-"], input=f"COPY ({query}) TO STDOUT WITH (FORMAT csv);",
                         capture_output=True, text=True)
    if res.returncode:
        sys.exit(f"psql failed:\n{res.stderr.strip()}")
    return list(csv.reader(io.StringIO(res.stdout)))


def read_registry(psql_cmd: list[str]) -> tuple[list[OldFeature], set]:
    """Read every id in the registry with its current and earlier members.

    The earlier member sets come from match_log, which has each load's exact set;
    feature_members alone can't tell which members were there together when two loads had
    the same snapshot.

    Args:
        psql_cmd: The psql command line.

    Returns:
        (features, taken): the ids as OldFeatures, and the set of every id ever used.
        Both are empty if the registry doesn't exist yet.
    """
    if copy_out(psql_cmd, "SELECT to_regclass('registry.features')") in ([], [[""]]):
        return [], set()
    rows = copy_out(psql_cmd, """
        SELECT f.feature_id, f.kind, f.status, f.name, f.detail, ST_AsText(f.last_geom),
               array_to_string(array_agg(m.osm_type || m.osm_id) FILTER (WHERE m.last_seen_snapshot IS NULL), ';')
        FROM registry.features f LEFT JOIN registry.feature_members m USING (feature_id)
        GROUP BY f.feature_id""")
    # Only ids that ever lost a member need their earlier sets. The new_members of retired and
    # merged decisions belong to another feature (or none).
    earlier = defaultdict(set)
    for fid, members in copy_out(psql_cmd, """
            SELECT DISTINCT feature_id, array_to_string(new_members, ';') FROM registry.match_log
            WHERE rule NOT IN ('retired', 'merged') AND feature_id IN
                  (SELECT feature_id FROM registry.feature_members WHERE last_seen_snapshot IS NOT NULL)"""):
        earlier[fid].add(frozenset(m for m in members.split(";") if m))
    out = []
    for fid, kind, status, name, detail, wkt, cur in rows:
        out.append(OldFeature(fid, kind, status, frozenset(m for m in cur.split(";") if m),
                              tuple(earlier.get(fid, ())), name or None, detail or None,
                              shapely.from_wkt(wkt) if wkt else None))
    return out, {o.feature_id for o in out}


# ---------------------------------------------------------------- writing

def pg_array(members) -> str:
    """Format members as a PostgreSQL array literal.

    Args:
        members: OSM objects such as "w123".

    Returns:
        A text[] literal such as "{w1,w2}".
    """
    return "{" + ",".join(members) + "}"


def staging_copy_script(result: Result, staging: str) -> str:
    """Build the SQL that creates the staging tables and copies the decisions into them.

    Args:
        result: What match() decided.
        staging: The staging schema (load_database.STAGING).

    Returns:
        An SQL script for psql, with the rows inline after each COPY.
    """
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for a in result.assignments:
        w.writerow([a.feature.layer, a.feature.fid, a.feature.osm_key, a.feature_id, a.feature.kind, a.rule, a.note, a.split_from or "",
                    "t" if a.is_new else "f", pg_array(a.feature.members), pg_array(sorted(a.old_members))])
    assigned = buf.getvalue()
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for c in result.old_changes:
        w.writerow([c.old.feature_id, c.old.kind, c.status, c.merged_into or "", c.status, c.note,
                    pg_array(sorted(c.old.current)), pg_array(sorted(c.new_members))])
    changed = buf.getvalue()
    return (STAGING_DDL.format(s=staging)
            + f"COPY {staging}.permanent_ids FROM STDIN WITH (FORMAT csv);\n{assigned}\\.\n"
            + f"COPY {staging}.id_old_changes FROM STDIN WITH (FORMAT csv, NULL '');\n{changed}\\.\n"
            + f"UPDATE {staging}.permanent_ids SET split_from = NULL WHERE split_from = '';\n"
            + f"ANALYZE {staging}.permanent_ids;\n")


def apply_statements(staging: str, snapshot_sql: str) -> list[str]:
    """Build the SQL that writes the staged decisions into the registry.

    Runs inside load_database.swap_in's transaction, before the staging schema is renamed.

    Args:
        staging: The staging schema.
        snapshot_sql: SQL expression for this load's OSM snapshot time.

    Returns:
        SQL statements, in order.
    """
    s, snap = staging, snapshot_sql
    name = "coalesce(a.name, a.piste_name)"
    detail = "CASE a.kind WHEN 'lift' THEN a.aerialway ELSE a.piste_difficulty END"
    # The rows of the map with an id, from every layer that has any.
    rows = " UNION ALL ".join(
        f"SELECT i.*, t.name, t.piste_name, t.piste_difficulty, t.aerialway, t.geom "
        f"FROM {s}.permanent_ids i JOIN {s}.{layer} t ON i.layer = '{layer}' AND i.fid = t.fid"
        for layer in dict.fromkeys(LAYER_OF.values()))
    member = "(m.osm_type || m.osm_id)"
    return [
        # Members that left their feature: last seen in the feature's previous snapshot.
        f"""UPDATE registry.feature_members m SET last_seen_snapshot = f.last_seen_snapshot
            FROM registry.features f
            WHERE m.feature_id = f.feature_id AND m.last_seen_snapshot IS NULL
              AND NOT EXISTS (SELECT 1 FROM {s}.permanent_ids a
                              WHERE a.feature_id = m.feature_id AND {member} = ANY (a.members));""",
        f"""UPDATE registry.features f
            SET status = 'active', merged_into = NULL, name = {name}, detail = {detail},
                last_seen_snapshot = {snap}, last_geom = a.geom
            FROM ({rows}) a
            WHERE f.feature_id = a.feature_id AND NOT a.is_new;""",
        f"""INSERT INTO registry.features (feature_id, kind, status, name, detail, first_seen_snapshot,
                                           last_seen_snapshot, split_from, last_geom)
            SELECT a.feature_id, a.kind, 'active', {name}, {detail}, {snap}, {snap}, a.split_from, a.geom
            FROM ({rows}) a WHERE a.is_new;""",
        f"""UPDATE registry.features f SET status = c.status, merged_into = nullif(c.merged_into, '')
            FROM {s}.id_old_changes c WHERE f.feature_id = c.feature_id;""",
        f"""INSERT INTO registry.feature_members (feature_id, osm_type, osm_id, first_seen_snapshot)
            SELECT a.feature_id, left(x, 1), substr(x, 2)::bigint, {snap}
            FROM {s}.permanent_ids a, unnest(a.members) AS x
            WHERE NOT EXISTS (SELECT 1 FROM registry.feature_members m
                              WHERE m.feature_id = a.feature_id AND m.last_seen_snapshot IS NULL
                                AND {member} = x)
            ON CONFLICT (feature_id, osm_type, osm_id, first_seen_snapshot)
            DO UPDATE SET last_seen_snapshot = NULL;""",
        f"""INSERT INTO registry.match_log
            SELECT now(), {snap}, feature_id, kind, rule, old_members, members, nullif(note, '')
            FROM {s}.permanent_ids;""",
        f"""INSERT INTO registry.match_log
            SELECT now(), {snap}, feature_id, kind, rule, old_members, new_members, nullif(note, '')
            FROM {s}.id_old_changes;""",
        f"DROP TABLE {s}.id_old_changes;",
    ]


def links(members) -> str:
    """List the openstreetmap.org pages of a feature's members.

    Args:
        members: OSM objects such as "w123".

    Returns:
        The links, sorted by member and separated by spaces.
    """
    return " ".join(osm_link(OSM_TYPES[m[0]], int(m[1:])) for m in sorted(members))


def review_rows(result: Result) -> list[dict]:
    """Build the review file rows: every decision except exact.

    On the first load (every id new) only BOOTSTRAP_SAMPLE rows of each kind are kept.

    Args:
        result: What match() decided.

    Returns:
        One dict per row, column name to value.
    """
    rows = []
    for a in result.assignments:
        if a.rule == "exact":
            continue
        n = a.feature
        rows.append({"rule": a.rule, "kind": n.kind, "feature_id": a.feature_id,
                     "name_before": a.old_name or "", "name_after": n.name or "", "detail": n.detail or "",
                     "split_from": a.split_from or "", "merged_into": "", "note": a.note,
                     "members_before": ";".join(sorted(a.old_members)), "members_after": ";".join(n.members),
                     "links_before": links(a.old_members), "links_after": links(n.members),
                     "map_link": map_link(n.geom)})
    for c in result.old_changes:
        o = c.old
        rows.append({"rule": c.status, "kind": o.kind, "feature_id": o.feature_id,
                     "name_before": o.name or "", "name_after": "", "detail": o.detail or "",
                     "split_from": "", "merged_into": c.merged_into or "", "note": c.note,
                     "members_before": ";".join(sorted(o.current)), "members_after": ";".join(sorted(c.new_members)),
                     "links_before": links(o.current), "links_after": links(c.new_members),
                     "map_link": map_link(o.geom)})
    if result.bootstrap:
        rows = [row for kind in KINDS for row in [r for r in rows if r["kind"] == kind][:BOOTSTRAP_SAMPLE]]
    return rows


REVIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Feature id review</title>
<style>
:root{--bg:#fff;--fg:#1d1d1f;--muted:#6e6e73;--line:#e5e5ea;--accent:#0a66c2;--chip:#f2f2f7}
@media (prefers-color-scheme:dark){:root{--bg:#1c1c1e;--fg:#f2f2f7;--muted:#a1a1a6;--line:#3a3a3c;--accent:#64a8ff;--chip:#2c2c2e}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,sans-serif}
header{padding:16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg)}
h1{font-size:18px;margin:0 0 8px} .meta{color:var(--muted);font-size:12px}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
input,select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
input{flex:1;min-width:200px} main{padding:0 16px 32px;overflow-x:auto}
table{border-collapse:collapse;width:100%;margin-top:8px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted)} a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
.chip{display:inline-block;padding:1px 6px;border-radius:10px;background:var(--chip);font-size:12px}
.links a{margin-right:6px;white-space:nowrap}
</style></head><body>
<header><h1>Feature id review</h1><div class="meta" id="meta"></div>
<div class="controls"><select id="rule"><option value="">All decisions</option></select>
<select id="kind"><option value="">All kinds</option><option>run</option><option>lift</option><option>run_area</option></select>
<input id="q" type="search" placeholder="Filter by id, name, OSM id, note..."></div>
<div class="meta" id="count"></div></header>
<main><table><thead><tr><th>Decision</th><th>Kind</th><th>Id</th><th>Name before</th><th>Name after</th>
<th>Before</th><th>After</th><th>Split from / merged into</th><th>Note</th><th>Map</th></tr></thead><tbody id="body"></tbody></table></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);const LIMIT=500;const $=id=>document.getElementById(id);
$('meta').textContent=D.meta;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const T={w:'way',r:'relation',n:'node'};
const osm=ms=>'<span class="links">'+(ms?ms.split(';'):[]).map(m=>`<a href="https://www.openstreetmap.org/${T[m[0]]}/${m.slice(1)}" target="_blank" rel="noopener">${esc(m)}</a>`).join('')+'</span>';
$('rule').innerHTML+=[...new Set(D.rows.map(r=>r.rule))].sort().map(v=>`<option>${esc(v)}</option>`).join('');
function render(){const k=$('kind').value,r=$('rule').value,q=$('q').value.toLowerCase();
 const rows=D.rows.filter(x=>(!k||x.kind===k)&&(!r||x.rule===r)&&(!q||JSON.stringify(x).toLowerCase().includes(q)));
 $('body').innerHTML=rows.slice(0,LIMIT).map(x=>`<tr><td><span class="chip">${esc(x.rule)}</span></td><td>${esc(x.kind)}</td><td>${esc(x.feature_id)}</td>
 <td>${esc(x.name_before)}</td><td>${esc(x.name_after)}</td><td>${osm(x.members_before)}</td><td>${osm(x.members_after)}</td>
 <td>${esc(x.split_from||x.merged_into)}</td><td>${esc(x.note)}</td><td>${x.map_link?`<a href="${esc(x.map_link)}" target="_blank" rel="noopener">map</a>`:''}</td></tr>`).join('');
 $('count').textContent=`${rows.length.toLocaleString()} rows`+(rows.length>LIMIT?` (showing the first ${LIMIT}; filter to narrow down)`:'');}
for(const id of ['rule','kind','q'])$(id).oninput=render;render();
</script></body></html>
"""


def write_review(out: Path, result: Result, snapshot: str | None) -> int:
    """Write feature_ids_review.csv and feature_ids_review.html, unless there is nothing to review.

    When every feature was found again exactly, the files stay as they are, so that the last
    decisions that need a look can still be found after the same map was loaded again.

    Args:
        out: The output directory.
        result: What match() decided.
        snapshot: OSM snapshot time, shown on the page.

    Returns:
        The number of rows written; 0 if the files were left alone.
    """
    rows = review_rows(result)
    if not rows and all((out / f"feature_ids_review.{kind}").exists() for kind in ("csv", "html")):
        return 0
    write_csv(out / "feature_ids_review.csv", rows)
    counts = "; ".join(f"{k}: " + ", ".join(f"{n:,} {r}" for r, n in sorted(v.items()))
                       for k, v in result.counts().items())
    meta = f"OSM snapshot {snapshot or 'unknown'}. {counts}."
    if result.bootstrap:
        meta += f" First load: every id is new, so only {len(rows)} sample rows are listed."
    data = {"meta": meta, "rows": [{k: r[k] for k in r if not k.startswith("links_")} for r in rows]}
    tmp = tmp_path(out / "feature_ids_review.html")
    tmp.write_text(REVIEW_HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                   encoding="utf-8")
    finish(tmp, out / "feature_ids_review.html")
    return len(rows)


# ---------------------------------------------------------------- entry points

def assign(gpkg: Path, psql_cmd: list[str], lift_types: list[str]) -> Result:
    """Match the GeoPackage's runs, lifts and run areas against the registry.

    Args:
        gpkg: The GeoPackage being loaded.
        psql_cmd: The psql command line.
        lift_types: aerialway values that count as lifts.

    Returns:
        What match() decided.
    """
    new = read_new_features(gpkg, lift_types)
    old, taken = read_registry(psql_cmd)
    log.info("matching %s runs, lifts and run areas against %s registry ids", f"{len(new):,}", f"{len(old):,}")
    result = match(new, old, taken)
    for kind, c in result.counts().items():
        log.info("  %-8s %s", kind, ", ".join(f"{n:,} {r}" for r, n in sorted(c.items())))
    return result


def main() -> None:
    """Print what the next load would decide (--report). Changes nothing.

    Reads the command line; see --help for the flags.
    """
    from load_database import DEFAULT_DBNAME, INPUT_NAME, LIFT_TYPES, find_tool, psql_cmd

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="data folder (default: %(default)s)")
    parser.add_argument("--input", type=Path, help=f"GeoPackage (default: <data-dir>/out/{INPUT_NAME})")
    parser.add_argument("--dbname", default=DEFAULT_DBNAME, help="database name (default: %(default)s)")
    parser.add_argument("--report", action="store_true", help="print the decisions (the only mode)")
    args = parser.parse_args()
    setup_logging()
    gpkg = args.input or args.data_dir / "out" / INPUT_NAME
    result = assign(gpkg, psql_cmd(find_tool("psql"), args.dbname), LIFT_TYPES)
    snapshot = (read_json(gpkg.with_suffix(".json")) or {}).get("input_snapshot")
    print(json.dumps({"snapshot": snapshot, "decisions": result.counts()}, indent=2))


if __name__ == "__main__":
    main()
