"""Tests for load_ratings.py: its tables, what stops it, and, with a running PostgreSQL server, a whole
load into a database of its own.

Run with:  python -m pytest difficulty_model/tests
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "osm_data"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "osm_data" / "tests"))

import build_dataset  # noqa: E402
import db_fixtures as dbf  # noqa: E402
import evaluate_models as ev  # noqa: E402
import feature_ids  # noqa: E402
import load_database as ld  # noqa: E402
import load_ratings as lr  # noqa: E402
import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import train_models as tm  # noqa: E402
from elevation import file_signature  # noqa: E402

# Eight runs of the map: six lines (w1 .. w6) and two areas (w7, r8). w6 is dropped.
KEYS = [f"w{i}" for i in range(1, 8)] + ["r8"]
MERGED = [None, "w2;w20;w21", *[None] * 5, "r8;w80"]        # w2 and r8 were joined from pieces
SPLITS = ["dev", "test", "test_in", None, "dev", None, "test", "test_in"]
Y = [0, 1, 2, None, 3, None, 3, 1]


class SaysModel:
    """A stand-in for a finished candidate: each run gets the class that its column "says" names."""

    classes_ = np.arange(4)

    def predict_proba(self, runs: pd.DataFrame) -> np.ndarray:
        """0.7 for the class named in "says", 0.1 for each other one."""
        proba = np.full((len(runs), 4), 0.1)
        proba[np.arange(len(runs)), runs["says"].to_numpy(int)] = 0.7
        return proba


def make_results(data: Path, md5: str = "aaa", shift: int = 0) -> Path:
    """Write what a finished training and test of the eight runs leave behind.

    Args:
        data: The data folder.
        md5: The key of the training.
        shift: Moves the predicted classes, so that another training gives other ratings.

    Returns:
        The model folder.
    """
    folder = mc.model_dir(data)
    folder.mkdir(exist_ok=True)
    status = ["score_only" if s is None else "model" for s in SPLITS]        # w4, and w6 before it is dropped
    status[5] = "dropped"
    runs = pd.DataFrame({"osm_key": KEYS, "status": status, "split": SPLITS, "y": Y, "is_area": [0] * 6 + [1, 1],
                         "merged_ids": MERGED})
    kept = runs[runs["status"] != "dropped"]
    runs["says"] = 0
    runs.loc[kept.index, "says"] = (np.arange(len(kept)) + 3 + shift + (kept["split"] == "dev").to_numpy()) % 4
    runs.to_csv(folder / lr.DATA_NAME, index=False)
    (folder / "models").mkdir(exist_ok=True)
    model = folder / tm.model_file("candidate_3")
    joblib.dump({"model": SaysModel(), "temperature": None}, model)
    (folder / "development.json").write_text(json.dumps(
        {"candidates_md5": md5, "model_md5": build_dataset.code_md5(model)}))
    table = kept[["osm_key"]].assign(feature_id=None, status=kept["status"], split=kept["split"],
                                     prediction_type=np.where(kept["split"] == "dev", "oof", "final"))
    for number in (1, 2, 3):
        chosen = (np.arange(len(kept)) + number + shift) % 4
        proba = np.full((len(kept), 4), 0.1)
        proba[np.arange(len(kept)), chosen] = 0.7
        table = table.assign(**{f"candidate_{number}_p{k}": proba[:, k] for k in range(4)},
                             **{f"candidate_{number}_class": chosen, f"candidate_{number}_score": proba @ np.arange(4)})
    table.to_csv(folder / lr.ALL_RUNS_NAME, index=False)
    tested = {name: (kept["split"] == split).to_numpy() for split, name in mc.TEST_SETS.items()}
    names = [f"candidate_{number}" for number in (1, 2, 3)]
    dev = table[table["split"] == "dev"]
    pd.concat([dev[["osm_key"]].assign(model=n, **{f"p{k}": dev[f"{n}_p{k}"] for k in range(4)}) for n in names]).to_csv(
        folder / lr.OOF_NAME, index=False)
    metrics = {
        "candidates_md5": md5, "inputs": ev.input_signatures(folder, folder / lr.DATA_NAME),
        "overall": {s: {n: {"accuracy": 0.5, "within_one": 0.9} for n in [*names, "B1"]} for s in tested},
        "confusion": {s: {n: mm.confusion(kept.loc[rows, "y"].astype(int).to_numpy(),
                                          table.loc[rows, [f"{n}_p{k}" for k in range(4)]].to_numpy()).tolist() for n in names}
                         | {"B1": [[0] * 4] * 4} for s, rows in tested.items()}}
    frozen = {"candidates_md5": md5, "recommended": 3, "frozen_at": "2026-01-02T00:00:00+00:00", "git_commit": "abc",
              "candidates": [{"slot": n, "family": f"F{n}"} for n in (1, 2, 3)],
              "openings": [{"candidates_md5": md5, "opened_at": "2026-01-03T00:00:00+00:00",
                            "completed_at": "2026-01-03T00:00:01+00:00"}]}
    dataset = folder / "difficulty_dataset.csv"
    dataset.write_text("made up")
    for name, content in {
            "metrics": metrics, "candidates": frozen,
            "difficulty_cleaning": {"inputs": {"difficulty_dataset": file_signature(dataset)}},
            "difficulty_dataset": {"input_snapshot": dbf.SNAPSHOT}}.items():
        (folder / f"{name}.json").write_text(json.dumps(content))
    return folder


def make_map(data: Path, without: str = "", snapshot: str = dbf.SNAPSHOT, merged: dict[str, str] | None = None) -> Path:
    """Write the map of the eight runs.

    Args:
        data: The data folder.
        without: The key of a run that is not on it.
        snapshot: The moment the map is of.
        merged: Other merged_ids than those of MERGED, by key.

    Returns:
        The GeoPackage.
    """
    (data / "out").mkdir(parents=True, exist_ok=True)
    lines, areas = [], []
    for i, key in enumerate(KEYS):
        x = -106.0 + 0.01 * i
        row = {"piste_type": "downhill", "name": f"Run {key}", "piste_difficulty": "easy",
               "merged_ids": (merged or {}).get(key, MERGED[i])}
        if key == without:
            continue
        if i < 6:
            lines.append(row | {"osm_id": key[1:], "geometry": shapely.LineString([(x, 39.6), (x, 39.61)])})
        else:
            areas.append(row | {"osm_way_id" if key[0] == "w" else "osm_id": key[1:], "geometry": dbf.square(x, 39.6)})
    return dbf.write_map(data / "out" / ld.INPUT_NAME, lines, areas, snapshot)


@pytest.fixture
def data(tmp_path) -> Path:
    """A data folder with the map and the results of a finished test."""
    make_map(tmp_path)
    make_results(tmp_path)
    return tmp_path


def edit(path: Path, **changes) -> None:
    """Change keys of a JSON file."""
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


# ---------------------------------------------------------------- without a database

def tables(folder: Path) -> list[pd.DataFrame]:
    """The predictions, those of the training, and the runs."""
    return [mc.read_table(folder / name) for name in (lr.ALL_RUNS_NAME, lr.OOF_NAME, lr.DATA_NAME)]


def test_rating_table_has_a_row_per_run(data):
    predictions, _, runs = tables(mc.model_dir(data))
    table = lr.rating_table(predictions, runs, "candidate_3")
    assert table["members"].tolist() == ["{w1}", "{w2,w20,w21}", "{w3}", "{w4}", "{w5}", "{w7}", "{r8,w80}"]
    table = table.set_index(predictions["osm_key"])
    assert table["kind"].to_dict() == {**dict.fromkeys(["w1", "w2", "w3", "w4", "w5"], "run"), "w7": "run_area", "r8": "run_area"}
    first = table.loc["w1"]
    assert (first["model_class"], first["model_difficulty"], first["p_expert"], first["prediction_type"]) == (3, "expert", 0.7, "oof")
    assert first["model_score"] == pytest.approx(0.1 + 0.2 + 2.1)
    assert (first["official_class"], first["official_difficulty"], first["split"]) == (0, "easy", "dev")
    assert table.loc["w4", ["official_class", "official_difficulty", "split"]].isna().all()      # it has no rating in OSM


def test_model_row_is_about_the_recommended_candidate(data):
    folder = mc.model_dir(data)
    frozen, metrics, snapshot = lr.read_results(folder)
    metrics["overall"]["out"]["candidate_3"]["accuracy"] = 0.7
    row = lr.model_row(frozen, metrics)
    assert (row["candidate"], row["family"], snapshot) == (3, "F3", dbf.SNAPSHOT)
    assert [row[f"accuracy_{place}"] for place in ("new_resorts", "new_trails")] == [0.7, 0.5] and row["within_one_new_trails"] == 0.9


def test_files_that_are_not_of_one_piece_stop_it(data):
    folder = mc.model_dir(data)
    lr.read_results(folder)
    for name, change, reason in (
            ("metrics.json", {"candidates_md5": "bbb"}, "other candidates or other runs"),
            ("metrics.json", {"inputs": {}}, "other candidates or other runs"),
            ("candidates.json", {"openings": []}, "not finished"),
            ("difficulty_cleaning.json", {"inputs": {}}, "from which map")):
        before = (folder / name).read_text()
        edit(folder / name, **change)
        with pytest.raises(SystemExit, match=reason):
            lr.read_results(folder)
        (folder / name).write_text(before)
    (folder / lr.ALL_RUNS_NAME).unlink()
    with pytest.raises(SystemExit, match=f"{lr.ALL_RUNS_NAME}.*Don't build the dataset again"):
        lr.read_results(folder)
    edit(folder / "candidates.json", openings=[])               # then it is the test that is missing, not a file
    with pytest.raises(SystemExit, match="not finished"):
        lr.read_results(folder)


def test_predictions_that_are_not_those_of_the_test_stop_it(data):
    folder = mc.model_dir(data)
    predictions, oof, runs = tables(folder)
    metrics = json.loads((folder / "metrics.json").read_text())
    lr.check_results(predictions, oof, runs, metrics, "candidate_2")
    columns = [f"candidate_2_p{k}" for k in range(4)]

    def turned(split: str) -> pd.DataFrame:
        """The predictions with other probabilities for the runs of a split."""
        rows, wrong = predictions["split"] == split, predictions.copy()
        wrong.loc[rows, columns] = predictions.loc[rows, columns[1:] + columns[:1]].to_numpy()
        return wrong

    for wrong, reason in ((turned("test"), "not from the test"), (turned("test_in"), "not from the test"),
                          (turned("dev"), "development runs"), (predictions.assign(prediction_type="final"), "development runs"),
                          (predictions.iloc[1:], "not about the runs"),
                          (pd.concat([predictions, predictions.iloc[:1]]), "not about the runs"),
                          (predictions.assign(candidate_2_score=np.nan), "without a prediction")):
        with pytest.raises(SystemExit, match=reason):
            lr.check_results(wrong, oof, runs, metrics, "candidate_2")


def test_development_runs_get_the_rating_of_the_finished_model(data):
    folder = mc.model_dir(data)
    predictions, _, runs = tables(folder)
    frozen = json.loads((folder / "candidates.json").read_text())
    before = predictions.copy()
    saved = lr.load_finished_model(folder, frozen, "candidate_3")
    got = lr.with_finished_model(predictions, runs, saved, "candidate_3")
    pd.testing.assert_frame_equal(predictions, before)                          # the file's table is left as it is
    dev = got["split"] == "dev"
    assert got.loc[dev, "osm_key"].tolist() == ["w1", "w5"]
    assert got.loc[dev, "candidate_3_class"].tolist() == [0, 0]                 # out of fold they were 3 and 3
    assert got.loc[dev, [f"candidate_3_p{k}" for k in range(4)]].to_numpy().tolist() == [[0.7, 0.1, 0.1, 0.1]] * 2
    assert got.loc[dev, "candidate_3_score"].tolist() == pytest.approx([0.1 + 0.2 + 0.3] * 2)
    assert set(got["prediction_type"]) == {"final"}
    others = [column for column in got if not column.startswith("candidate_3_") and column != "prediction_type"]
    pd.testing.assert_frame_equal(got[others], before[others])
    pd.testing.assert_frame_equal(got[~dev].drop(columns="prediction_type"), before[~dev].drop(columns="prediction_type"),
                                  check_dtype=False)


def test_a_model_that_is_not_the_tested_one_stops_it(data):
    folder = mc.model_dir(data)
    predictions, _, runs = tables(folder)
    frozen = json.loads((folder / "candidates.json").read_text())
    saved = lr.load_finished_model(folder, frozen, "candidate_3")
    other = runs.assign(says=(runs["says"] + 1) % 4)        # now the test runs get other ratings than the stored ones
    with pytest.raises(SystemExit, match="not the model that was tested"):
        lr.with_finished_model(predictions, other, saved, "candidate_3")


def test_a_model_file_of_another_training_is_not_opened(data):
    folder = mc.model_dir(data)
    frozen = json.loads((folder / "candidates.json").read_text())
    for name, change in (("development.json", {"model_md5": {}}), ("development.json", {"candidates_md5": "bbb"})):
        before = (folder / name).read_text()
        edit(folder / name, **change)
        with pytest.raises(SystemExit, match="not that of this training"):
            lr.load_finished_model(folder, frozen, "candidate_3")
        (folder / name).write_text(before)
    (folder / tm.model_file("candidate_3")).unlink()
    with pytest.raises(SystemExit, match="candidate_3.joblib"):
        lr.read_results(folder)


# ---------------------------------------------------------------- with a database

def load_map(data: Path, dbname: str, monkeypatch) -> None:
    """Load the map into the database, as load_database.py does."""
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", ["load_database.py", "--data-dir", str(data), "--dbname", dbname])
        ld.main()


def run(data: Path, dbname: str, *flags: str) -> None:
    """Run load_ratings.py."""
    lr.main(["--data-dir", str(data), "--dbname", dbname, *flags])


CURRENT = ("SELECT feature_id, kind, name, official_difficulty, model_difficulty, prediction_type FROM ratings.current_ratings "
           "ORDER BY 1")


@dbf.needs_database
def test_whole_load(data, monkeypatch, capsys, caplog):
    caplog.set_level("INFO")
    with dbf.temp_database() as name:
        load_map(data, name, monkeypatch)
        run(data, name, "--report")
        assert "no ratings yet" in capsys.readouterr().out
        run(data, name)
        rows = dbf.query(name, CURRENT)
        assert [row[0] for row in rows] == ["r8", "w1", "w2", "w3", "w4", "w5", "w7"]      # w6 was dropped
        assert rows[0] == ["r8", "run_area", "Run r8", "intermediate", "intermediate", "final"]
        assert rows[1] == ["w1", "run", "Run w1", "easy", "easy", "final"] and rows[4][3] == ""
        assert dbf.query(name, "SELECT candidate, family FROM ratings.models") == [["3", "F3"]]
        assert dbf.query(name, "SELECT count(*) FROM ski.run_areas JOIN ratings.current_ratings USING (feature_id)") == [["2"]]

        loaded = dbf.query(name, "SELECT loaded_at FROM ratings.models")
        run(data, name)                                             # nothing to do
        assert dbf.query(name, "SELECT loaded_at FROM ratings.models") == loaded and "already up to date" in caplog.text
        run(data, name, "--force")                                  # the same rows again, none twice
        assert dbf.query(name, CURRENT) == rows and dbf.query(name, "SELECT count(*) FROM ratings.run_ratings") == [["7"]]
        capsys.readouterr()
        run(data, name, "--report")
        report = capsys.readouterr().out
        assert "without a rating: 1" in report and "\n  up to date" in report

        make_results(data, md5="bbb", shift=1)                      # another training: its ratings count now
        run(data, name)
        assert {row[0]: row[4] for row in dbf.query(name, CURRENT)}["w1"] == "intermediate"
        assert dbf.query(name, "SELECT candidates_md5, count(*) FROM ratings.run_ratings GROUP BY 1 ORDER BY 1") == [
            ["aaa", "7"], ["bbb", "7"]]

        edit(mc.model_dir(data) / "candidates.json", openings=[])       # the report says what is loaded all the same
        capsys.readouterr()
        with pytest.raises(SystemExit, match="not finished"):
            run(data, name, "--report")
        assert "Ratings in the database" in capsys.readouterr().out


@dbf.needs_database
def test_map_update_keeps_the_ratings_and_they_can_still_be_loaded(data, monkeypatch):
    with dbf.temp_database() as name:
        load_map(data, name, monkeypatch)
        run(data, name)
        make_map(data, without="w2", snapshot="2026-02-01T00:00:00Z")
        load_map(data, name, monkeypatch)                           # the view of the ratings doesn't stop the swap
        rows = dbf.query(name, CURRENT)
        assert [row[0] for row in rows] == ["r8", "w1", "w3", "w4", "w5", "w7"]     # w2 is retired: kept, but not shown
        dbf.query(name, "DROP SCHEMA ratings CASCADE")
        run(data, name)                                             # the ids come from the log of the older map
        assert dbf.query(name, CURRENT) == rows
        assert dbf.query(name, "SELECT count(*) FROM ratings.run_ratings WHERE feature_id = 'w2'") == [["1"]]


@dbf.needs_database
def test_a_run_without_an_id_changes_nothing(data, monkeypatch):
    with dbf.temp_database() as name:
        load_map(data, name, monkeypatch)
        run(data, name)
        before = dbf.query(name, "SELECT * FROM ratings.current_ratings ORDER BY 1")
        make_results(data, md5="bbb", shift=1)
        dbf.query(name, "DELETE FROM registry.match_log WHERE feature_id = 'r8'")
        with pytest.raises(SystemExit, match="no permanent id: r8"):
            run(data, name)
        assert dbf.query(name, "SELECT * FROM ratings.current_ratings ORDER BY 1") == before


@dbf.needs_database
def test_a_map_that_was_never_loaded_with_ids_of_areas_is_refused(data, monkeypatch):
    with dbf.temp_database() as name:
        ld.ensure_database(ld.find_tool("psql"), name)
        with pytest.raises(SystemExit, match="kind run, run_area for the map of"):
            run(data, name)
        with monkeypatch.context() as patch:
            patch.setattr(feature_ids, "KINDS", ("run", "lift"))
            load_map(data, name, monkeypatch)
        with pytest.raises(SystemExit, match="kind run_area for the map of"):
            run(data, name)


@dbf.needs_database
def test_the_same_map_with_other_pieces_joined_never_moves_a_rating(data, monkeypatch):
    """A run is known by all its members: after another merge its first member can belong to another run."""
    with dbf.temp_database() as name:
        load_map(data, name, monkeypatch)
        run(data, name)
        before = dbf.query(name, CURRENT)
        make_map(data, merged={"w2": "w2", "w3": "w3;w20;w21;w1"}, without="w1")       # the same moment, joined in another way
        load_map(data, name, monkeypatch)
        assert dbf.query(name, "SELECT count(*) FROM registry.match_log WHERE new_members[1] = 'w2'") == [["2"]]
        dbf.query(name, "DROP SCHEMA ratings CASCADE")
        run(data, name)                                         # the log still knows the runs that were rated
        assert dbf.query(name, "SELECT count(*) FROM ratings.run_ratings") == [["7"]]
        ids = dict(dbf.query(name, "SELECT new_members, feature_id FROM registry.match_log WHERE rule = 'new' "
                                   "AND new_members[1] = 'w2' ORDER BY loaded_at LIMIT 1"))
        assert list(ids) == ["{w2,w20,w21}"]
        rated = dbf.query(name, f"SELECT model_difficulty FROM ratings.run_ratings WHERE feature_id = '{ids['{w2,w20,w21}']}'")
        assert rated == [[row[4]] for row in before if row[0] == "w2"]


@dbf.needs_database
def test_a_map_that_was_only_loaded_with_other_pieces_joined_is_refused(data, monkeypatch):
    make_map(data, merged={"w2": "w2"})
    with dbf.temp_database() as name:
        load_map(data, name, monkeypatch)
        with pytest.raises(SystemExit, match="no permanent id: w2"):
            run(data, name)
        assert dbf.query(name, "SELECT to_regclass('ratings.models')") == []        # not even the schema is left behind
