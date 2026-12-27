"""Tests for feature_ids.py: how runs, lifts and run areas keep their permanent ids across loads.

Run with:  python -m pytest osm_data/tests
"""

import sys
from pathlib import Path

import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import db_fixtures as dbf  # noqa: E402
import feature_ids as fi  # noqa: E402

# A line near Vail, about 1.1 km long, and a copy about 10 m east of it.
LINE = shapely.LineString([(-106.374, 39.606), (-106.374, 39.616)])
NEARBY = shapely.LineString([(-106.37388, 39.606), (-106.37388, 39.616)])
FAR = shapely.LineString([(-106.36, 39.606), (-106.36, 39.616)])
# A run area of about 170 x 220 m, and a copy about 10 m east of it.
AREA = shapely.MultiPolygon([shapely.box(-106.374, 39.606, -106.372, 39.608)])
AREA_NEARBY = shapely.MultiPolygon([shapely.box(-106.37388, 39.606, -106.37188, 39.608)])


def new(fid, *members, name="Cougar", kind="run", detail="advanced", size=1000.0, geom=LINE):
    """Make a NewFeature for a test.

    Args:
        fid: Its fid.
        *members: Its OSM members, representative first ("w1", "r2").
        name: Its name.
        kind: "run", "lift" or "run_area".
        detail: Difficulty or lift type.
        size: Length in metres, or area in square metres.
        geom: Its shape.

    Returns:
        The NewFeature.
    """
    return fi.NewFeature(kind, fid, tuple(members), name, detail, size, geom)


def old(feature_id, *current, past=(), earlier=(), status="active", name="Cougar", kind="run", detail="advanced",
        geom=LINE):
    """Make an OldFeature (a registry id) for a test.

    Args:
        feature_id: The id.
        *current: Its current members.
        past: The members it had together at an earlier load.
        earlier: Several earlier member sets, instead of past.
        status: active, retired or merged.
        name: Last known name.
        kind: "run", "lift" or "run_area".
        detail: Difficulty or lift type.
        geom: Last known shape.

    Returns:
        The OldFeature.
    """
    sets = tuple(frozenset(s) for s in (earlier or ([past] if past else [])))
    return fi.OldFeature(feature_id, kind, status, frozenset(current), sets, name, detail, geom)


def ids(result):
    """Summarize the assignments for easy checks.

    Args:
        result: What match() returned.

    Returns:
        {fid: (feature_id, rule)}.
    """
    return {a.feature.fid: (a.feature_id, a.rule) for a in result.assignments}


def changes(result):
    """Summarize the changes to old ids for easy checks.

    Args:
        result: What match() returned.

    Returns:
        {feature_id: (status, merged_into)}.
    """
    return {c.old.feature_id: (c.status, c.merged_into) for c in result.old_changes}


def run_match(news, olds):
    """Run match() with the taken set built from the old ids.

    Args:
        news: The new features.
        olds: The registry ids.

    Returns:
        The Result.
    """
    return fi.match(news, olds, {o.feature_id for o in olds})


def test_bootstrap_mints_ids_from_first_member():
    """With an empty registry, every id is the feature's first member."""
    r = run_match([new(1, "w10"), new(2, "w20", "w21")], [])
    assert r.bootstrap
    assert ids(r) == {1: ("w10", "new"), 2: ("w20", "new")}


def test_exact_keeps_id():
    """The same members keep the id."""
    r = run_match([new(1, "w10", "w11")], [old("w10", "w10", "w11")])
    assert ids(r) == {1: ("w10", "exact")}
    assert not r.old_changes


def test_exact_ignores_member_order():
    """The same members in another order still match exactly."""
    # The representative changed (a different piece is now the longest); the set didn't.
    r = run_match([new(1, "w11", "w10")], [old("w10", "w10", "w11")])
    assert ids(r) == {1: ("w10", "exact")}


def test_overlap_keeps_id_when_a_piece_is_added():
    """A feature that gains a way keeps its id."""
    r = run_match([new(1, "w10", "w12")], [old("w10", "w10")])
    assert ids(r) == {1: ("w10", "overlap")}


def test_split_gives_id_to_longer_piece_and_suffixes_the_clash():
    """On an even split the longer piece keeps the id and the other gets a suffixed one."""
    # Cougar was w4271938 + w9900001. Both pieces share one member; the longer keeps the id.
    olds = [old("w4271938", "w4271938", "w9900001")]
    news = [new(1, "w9900001", name="Upper Cougar", size=812),
            new(2, "w4271938", name="Lower Cougar", size=655)]
    r = run_match(news, olds)
    assert ids(r) == {1: ("w4271938", "overlap"), 2: ("w4271938-2", "split")}
    lower = next(a for a in r.assignments if a.feature.fid == 2)
    assert lower.split_from == "w4271938" and lower.is_new


def test_merge_keeps_id_sharing_most_and_marks_the_other_merged():
    """A join keeps the id sharing the most, and the other id points to it."""
    olds = [old("w6002400", "w6002400", "w6002401"), old("w6002417", "w6002417")]
    r = run_match([new(1, "w6002400", "w6002401", "w6002417", name="Ridge Run")], olds)
    assert ids(r) == {1: ("w6002400", "overlap")}
    assert changes(r) == {"w6002417": ("merged", "w6002400")}


def test_overlap_needs_half_the_larger_member_set():
    """One shared member out of ten is not a match; five out of ten is."""
    members = [f"w{n}" for n in range(100, 110)]
    weak = run_match([new(1, "w100", name="Other")], [old("w100", *members)])
    assert ids(weak)[1][1] != "overlap"
    assert changes(weak) == {"w100": ("retired", None)}
    half = run_match([new(1, *members[:5], name="Other")], [old("w100", *members)])
    assert ids(half) == {1: ("w100", "overlap")}


def test_merge_tie_keeps_the_lower_id():
    """When each old id is half of the joined feature, the lower one is kept."""
    olds = [old("w1", "w1", "w2"), old("w3", "w3", "w4")]
    r = run_match([new(1, "w1", "w2", "w3", "w4", name="Ridge Run")], olds)
    assert ids(r) == {1: ("w1", "overlap")}
    assert changes(r) == {"w3": ("merged", "w1")}


def test_small_split_piece_keeps_split_from():
    """A piece with under 50% of the old members gets a new id, but still says where it came from."""
    olds = [old("w1", "w1", "w2", "w3", "w4")]
    r = run_match([new(1, "w1", "w2", "w3"), new(2, "w4", name="Lower Cougar")], olds)
    assert ids(r) == {1: ("w1", "overlap"), 2: ("w4", "split")}
    assert r.assignments[1].split_from == "w1"
    assert "split into 2 features" in r.assignments[0].note
    assert not r.old_changes


def test_even_three_way_split_retires_the_id_but_records_it():
    """No piece has 50%, so none keeps the id; all three say they split from it."""
    r = run_match([new(n, f"w{n}", name=f"Piece {n}", geom=FAR) for n in (1, 2, 3)], [old("w1", "w1", "w2", "w3")])
    assert ids(r) == {1: ("w1-2", "split"), 2: ("w2", "split"), 3: ("w3", "split")}
    assert {a.split_from for a in r.assignments} == {"w1"}
    assert changes(r) == {"w1": ("retired", None)}


def test_join_of_three_gets_a_new_id_the_old_ids_point_to():
    """No old id is 50% of the joined feature, so it gets a new id and all three merge into it."""
    olds = [old(f"w{n}", f"w{n}", name=f"Part {n}") for n in (1, 2, 3)]
    r = run_match([new(1, "w1", "w2", "w3", name="Whole", geom=FAR)], olds)
    assert ids(r) == {1: ("w1-2", "new")}
    assert changes(r) == {f"w{n}": ("merged", "w1-2") for n in (1, 2, 3)}


def test_piece_mostly_from_elsewhere_is_not_a_split():
    """Sharing one way of four with an old id is too little to be called a piece of it."""
    r = run_match([new(1, "w1"), new(2, "w2", "w7", "w8", "w9", name="Other", geom=FAR)], [old("w1", "w1", "w2")])
    assert ids(r) == {1: ("w1", "overlap"), 2: ("w2", "new")}
    assert r.assignments[1].split_from is None


def test_weak_overlap_cannot_match_through_history():
    """A current member that had left and come back doesn't get around the 50% minimum."""
    members = [f"w{n}" for n in range(100, 110)]
    r = run_match([new(1, "w100", name="Other", geom=FAR)], [old("w100", *members, past=("w100",))])
    assert ids(r) == {1: ("w100-2", "split")}
    assert changes(r) == {"w100": ("retired", None)}


def test_weak_overlap_can_still_match_by_name_and_shape():
    """A run whose other ways were replaced keeps its id if its name and shape are the same."""
    r = run_match([new(1, "w1", "w8", "w9", geom=NEARBY)], [old("w1", "w1", "w2", "w3")])
    assert ids(r) == {1: ("w1", "name_shape")}
    assert not r.old_changes


def test_missing_feature_is_retired():
    """An id none of whose members are in the load is retired."""
    r = run_match([new(1, "w10")], [old("w10", "w10"), old("w5118220", "w5118220", name="Bunny Hop")])
    assert changes(r) == {"w5118220": ("retired", None)}


def test_history_brings_back_a_retired_feature():
    """A restored way brings its retired id back."""
    olds = [old("w30", past=("w30",), status="retired")]
    r = run_match([new(1, "w30")], olds)
    assert ids(r) == {1: ("w30", "history")}
    assert "came back" in r.assignments[0].note


def test_history_needs_half_the_larger_member_set():
    """One former member out of ten doesn't bring an id back; five out of ten does."""
    members = [f"w{n}" for n in range(100, 110)]
    olds = [old("w100", past=members, status="retired")]
    assert ids(run_match([new(1, "w100", name="Other", geom=FAR)], olds)) == {1: ("w100-2", "new")}
    assert ids(run_match([new(1, *members[:5], name="Other", geom=FAR)], olds)) == {1: ("w100", "history")}
    # The new feature can be the larger one: 1 of its 10 members is too little as well.
    olds = [old("w100", past=("w100",), status="retired")]
    assert ids(run_match([new(1, *members, name="Other", geom=FAR)], olds)) == {1: ("w100-2", "new")}


def test_history_judges_each_earlier_member_set_on_its_own():
    """An id remade from new ways several times comes back for any one of its earlier sets."""
    olds = [old("w1", earlier=[("w1",), ("w2",), ("w3",), ("w4",)], status="retired")]
    assert ids(run_match([new(1, "w3", name="Other", geom=FAR)], olds)) == {1: ("w1", "history")}
    # Two ways that were never in it together don't add up.
    olds = [old("w1", earlier=[("w1", "w5", "w6"), ("w2", "w7", "w8")], status="retired")]
    assert ids(run_match([new(1, "w1", "w2", name="Other", geom=FAR)], olds)) == {1: ("w1-2", "new")}


def test_history_of_an_active_id():
    """An active id whose new ways vanished goes back to the way it had before."""
    olds = [old("w30", "w31", earlier=[("w30",), ("w31",)])]
    assert ids(run_match([new(1, "w30", name="Other", geom=FAR)], olds)) == {1: ("w30", "history")}


def test_current_members_win_over_history():
    """An id that holds a way now wins over one that used to."""
    # w40 used to be part of w30 but is now part of w40's own feature.
    olds = [old("w30", "w31", past=("w40",)), old("w40", "w40", name="Other")]
    r = run_match([new(1, "w40", name="Other")], olds)
    assert ids(r) == {1: ("w40", "exact")}


def test_redrawn_feature_matches_by_name_and_shape():
    """A lift redrawn with a new way keeps its id."""
    olds = [old("w7730015", "w7730015", kind="lift", name="Ptarmigan Express", detail="chair_lift")]
    news = [new(1, "w9912345", kind="lift", name="Ptarmigan Express", detail="chair_lift", geom=NEARBY)]
    r = run_match(news, olds)
    assert ids(r) == {1: ("w7730015", "name_shape")}
    assert not r.old_changes


def test_name_shape_needs_the_shape_to_be_close():
    """The same name somewhere else is a different feature."""
    olds = [old("w7730015", "w7730015", kind="lift", name="Ptarmigan Express", detail="chair_lift")]
    news = [new(1, "w9912345", kind="lift", name="Ptarmigan Express", detail="chair_lift", geom=FAR)]
    r = run_match(news, olds)
    assert ids(r) == {1: ("w9912345", "new")}
    assert changes(r) == {"w7730015": ("retired", None)}


def test_name_shape_respects_qualifiers_and_lift_type():
    """Upper and Lower, or different lift types, never match by shape."""
    olds = [old("w1", "w1", name="Upper Cougar"),
            old("w2", "w2", kind="lift", name="Summit", detail="t-bar")]
    news = [new(10, "w11", name="Lower Cougar", geom=NEARBY),
            new(20, "w21", kind="lift", name="Summit", detail="chair_lift", geom=NEARBY)]
    r = run_match(news, olds)
    assert ids(r) == {10: ("w11", "new"), 20: ("w21", "new")}


def test_runs_never_match_lifts():
    """A lift never takes a run's id, even with the same OSM way."""
    r = run_match([new(1, "w10", kind="lift", detail="chair_lift")], [old("w10", "w10", kind="run")])
    assert ids(r) == {1: ("w10-2", "new")}
    assert changes(r) == {"w10": ("retired", None)}


def test_ids_are_never_reused():
    """An id that was ever used is not given to another feature."""
    # w10 was retired long ago; a new, unrelated feature starting at w10 gets w10-2.
    olds = [old("w10", past=("w10",), status="merged")]
    r = run_match([new(1, "w10", name="Something Else", geom=FAR)], olds)
    assert ids(r) == {1: ("w10-2", "new")}


def test_mint_suffixes():
    """mint() adds -2, -3, ... to ids already taken."""
    taken = {"w1", "w1-2"}
    assert fi.mint("w1", taken) == "w1-3"
    assert fi.mint("w2", taken) == "w2"
    assert {"w1-3", "w2"} <= taken


def test_members_of():
    """members_of() reads merged_ids, or falls back to the row's own object."""
    assert fi.members_of("w5;w3;r9", "w5") == ("w5", "w3", "r9")
    assert fi.members_of(None, "r42") == ("r42",)
    assert fi.members_of(float("nan"), "w42") == ("w42",)


def area(fid, *members, **options):
    """Make a new run area (see new)."""
    return new(fid, *members, **({"kind": "run_area", "geom": AREA} | options))


def old_area(feature_id, *current, **options):
    """Make a registry id of a run area (see old)."""
    return old(feature_id, *current, **({"kind": "run_area", "geom": AREA} | options))


def test_run_areas_never_match_runs():
    """A way that was a run line and is now an area gets a new id, whatever its name and place."""
    r = run_match([area(1, "w10")], [old("w10", "w10", geom=AREA)])
    assert ids(r) == {1: ("w10-2", "new")} and changes(r) == {"w10": ("retired", None)}
    r = run_match([new(1, "w10", geom=AREA)], [old_area("w10", "w10")])
    assert ids(r) == {1: ("w10-2", "new")} and changes(r) == {"w10": ("retired", None)}


def test_run_areas_keep_their_ids_like_lines():
    """The rules by OSM objects are the same for areas; on an even split the larger piece keeps the id."""
    olds = [old_area("w10", "w10"), old_area("w20", "w20", "r21"), old_area("w30", "w30", name="Gone")]
    news = [area(1, "w10"), area(2, "r21", name="North", size=500), area(3, "w20", name="South", size=900)]
    r = run_match(news, olds)
    assert ids(r) == {1: ("w10", "exact"), 2: ("r21", "split"), 3: ("w20", "overlap")}
    assert changes(r) == {"w30": ("retired", None)}
    assert next(a for a in r.assignments if a.feature.fid == 3).note.endswith("kept by the largest of the pieces sharing the most")


def test_redrawn_run_area_matches_by_name_and_shape():
    """An area drawn again close to its old outline keeps its id; another size of it does not count as close."""
    assert ids(run_match([area(1, "w11", geom=AREA_NEARBY)], [old_area("w10", "w10")])) == {1: ("w10", "name_shape")}
    inside = shapely.MultiPolygon([shapely.box(-106.3735, 39.6065, -106.3725, 39.6075)])
    assert ids(run_match([area(1, "w11", geom=inside)], [old_area("w10", "w10")])) == {1: ("w11", "new")}


def test_island_in_a_run_area_does_not_make_it_another_one():
    """Only the outer outline counts for the shape: an island usually turns the way into a relation."""
    island = AREA.difference(shapely.box(-106.3735, 39.6065, -106.3725, 39.6075))
    assert ids(run_match([area(1, "r11", geom=island)], [old_area("w10", "w10")])) == {1: ("w10", "name_shape")}


def test_first_load_samples_every_kind():
    """On the first load of all, each kind has its own sample in the review file."""
    news = [new(i, f"w{i}", name=None) for i in range(1, fi.BOOTSTRAP_SAMPLE + 10)] + [area(1, "r1"), area(2, "r2")]
    kinds = [row["kind"] for row in fi.review_rows(run_match(news, []))]
    assert (kinds.count("run"), kinds.count("run_area")) == (fi.BOOTSTRAP_SAMPLE, 2)


def test_first_run_areas_of_a_registry_are_all_listed():
    """When runs have ids already and areas get theirs, every area is in the review file, not a sample."""
    count = fi.BOOTSTRAP_SAMPLE + 5
    r = run_match([new(1, "w1"), *(area(i, f"w{i}", name=None) for i in range(2, 2 + count))], [old("w1", "w1")])
    assert not r.bootstrap and len(fi.review_rows(r)) == count


def test_layer_and_key_of_a_feature():
    """layer and osm_key name a feature as the terrain tables do."""
    assert (new(1, "w5", "w6").layer, new(1, "w5", "w6").osm_key) == ("lines", "w5")
    assert area(1, "r7", "w8").layer == "multipolygons" and area(1, "r7", "w8").osm_key == "r7"
    assert set(fi.LAYER_OF) == set(fi.KINDS)


def test_reads_runs_lifts_and_run_areas(tmp_path):
    """Lines and areas are read from their layers; a closed way and a relation are named by their own ids."""
    gpkg = dbf.write_map(tmp_path / "map.gpkg", lines=[
        {"osm_id": "1", "geometry": LINE, "piste_type": "downhill", "piste_difficulty": "easy", "piste_name": "Blue"},
        {"osm_id": "2", "geometry": LINE, "piste_type": "nordic"},
        {"osm_id": "3", "geometry": LINE, "aerialway": "gondola", "name": "Lift"}], areas=[
        {"osm_way_id": "4", "geometry": AREA, "piste_type": "downhill;sled", "piste_difficulty": "expert", "name": "Bowl"},
        {"osm_id": "5", "geometry": AREA, "piste_type": "downhill", "merged_ids": "r5;w6"},
        {"osm_way_id": "7", "geometry": AREA, "landuse": "winter_sports", "piste_type": "nordic"}])
    found = fi.read_new_features(gpkg, ["gondola"])
    assert [(n.kind, n.fid, n.members, n.name, n.detail) for n in found] == [
        ("run", 1, ("w1",), "Blue", "easy"), ("lift", 3, ("w3",), "Lift", "gondola"),
        ("run_area", 1, ("w4",), "Bowl", "expert"), ("run_area", 2, ("r5", "w6"), None, None)]
    assert 1000 < found[0].size < 1200 and 35000 < found[2].size < 42000        # metres, and square metres


def test_review_rows_skip_exact_and_list_changes():
    """The review file lists everything except exact matches."""
    olds = [old("w10", "w10"), old("w20", "w20", name="Gone")]
    r = run_match([new(1, "w10"), new(2, "w30", name="Fresh", geom=FAR)], olds)
    rows = fi.review_rows(r)
    assert sorted((x["rule"], x["feature_id"]) for x in rows) == [("new", "w30"), ("retired", "w20")]
    assert "openstreetmap.org/way/20" in next(x for x in rows if x["rule"] == "retired")["links_before"]
