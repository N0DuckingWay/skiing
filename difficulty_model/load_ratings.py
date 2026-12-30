"""Copy the ratings of the difficulty model into the database, where they are found by permanent id.

evaluate_models.py leaves the prediction for every run and run area in a file. This script copies those of the
recommended model into the local PostGIS database, so that one query gives a run together with the model's rating.
It fits nothing and changes no file.

A development run is rated by the finished model, as on the 3D resort page, not with its stored out-of-fold
prediction. The finished model was fitted on these runs (split "dev"), so it agrees with their official rating more
often than with that of a new run: for accuracy quote the test (ratings.models), never a count over the table. All
other runs get the stored prediction, which the finished model must reproduce, or nothing is written.

Reads <data-dir>/model/{candidates.json, development.json, metrics.json, predictions_all_runs.csv,
oof_predictions.csv, difficulty_model_data.csv, difficulty_dataset.json, difficulty_cleaning.json} and the model
file of the recommended candidate in models/. Writes the schema "ratings":

    ratings.models           one row per training: which of its candidates is the recommended one, how good that was in
                             the final test, when it was frozen, tested and loaded, and the moment of the map it rated.
    ratings.run_ratings      one row per training and run: the most probable class (model_class 0 to 3,
                             model_difficulty in words), the expected class (model_score), the four probabilities, the
                             official rating on the same scale (empty for unrated and freeride runs), the split, and
                             how the prediction was made: always "final", by the finished model (ratings that an
                             earlier version loaded can hold "oof", by a copy that never saw the run's group).
    ratings.current_ratings  a view: the ratings of the training that was loaded last, for all runs and run areas that
                             are on the map, with their kind and name.

The key is feature_id, the permanent id of feature_ids.py, so ratings stay with their run when the map is updated:
load_database.py never touches this schema. A rating is about the run as it was on the map of osm_snapshot, also when
the run was redrawn since, and a run that is new on the map has none.

    SELECT r.name, r.official_difficulty, r.model_difficulty, r.model_score, v.length_m
    FROM ratings.current_ratings r JOIN ski.runs v USING (feature_id);

The files name a run by the OSM objects it is made of. Which permanent id exactly these objects had together on the map
of the ratings is in the log of registry (match_log), so the ratings can be loaded as long as that map was once loaded,
also after newer ones.

The ratings of an earlier training stay in the tables and are replaced only by those of the same training. Everything
is written in one transaction. The script stops, and writes nothing, unless the predictions, the final test and the
runs belong together (read_results, check_results) and every run has an id.

No feature is changed, dropped or merged here, so there is no review output.

Typical usage example:

    python difficulty_model/load_ratings.py --data-dir "/path/to/osm_data/data"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osm_data"))

import build_dataset  # noqa: E402
import evaluate_models as ev  # noqa: E402
import model_config as mc  # noqa: E402
import model_metrics as mm  # noqa: E402
import train_models as tm  # noqa: E402
import what_if as wi  # noqa: E402
from common import DEFAULT_DATA_DIR, log, read_json, setup_logging  # noqa: E402
from elevation import file_signature  # noqa: E402
from feature_ids import members_of, pg_array  # noqa: E402
from load_database import DEFAULT_DBNAME, find_tool, literal, require_server, same_file, sql  # noqa: E402

ALL_RUNS_NAME = "predictions_all_runs.csv"      # what evaluate_models.py predicts for every run
OOF_NAME = "oof_predictions.csv"                # the predictions of the development runs, as the training left them
DATA_NAME = "difficulty_model_data.csv"         # the runs these predictions are about
KINDS = ("run", "run_area")                     # kinds of permanent id that get a rating; position = is_area
P_COLUMNS = tuple(f"p_{name}" for name in mc.CLASS_NAMES)       # the probabilities, by class
SAME_PROBA = 1e-9                               # largest difference between a probability and its copy in another file
SAME_MODEL_PROBA = 1e-6                         # and between a stored probability and what the finished model gives now

RESTORE = ("The ratings are not loaded. Restore the files as they were at the final test. Don't build the dataset again for "
           "this: that would need a new training.")

SCHEMA_DDL = f"""
CREATE SCHEMA IF NOT EXISTS ratings;
CREATE TABLE IF NOT EXISTS ratings.models (
    candidates_md5 text PRIMARY KEY,
    candidate smallint NOT NULL,
    family text NOT NULL,
    frozen_at timestamptz NOT NULL,
    git_commit text,
    tested_at timestamptz NOT NULL,
    accuracy_new_resorts float8 NOT NULL,
    within_one_new_resorts float8 NOT NULL,
    accuracy_new_trails float8 NOT NULL,
    within_one_new_trails float8 NOT NULL,
    osm_snapshot timestamptz NOT NULL,
    loaded_at timestamptz NOT NULL,
    signature jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS ratings.run_ratings (
    candidates_md5 text NOT NULL REFERENCES ratings.models ON DELETE CASCADE,
    feature_id text NOT NULL REFERENCES registry.features,
    model_class smallint NOT NULL CHECK (model_class BETWEEN 0 AND {len(mc.CLASS_NAMES) - 1}),
    model_difficulty text NOT NULL,
    model_score float8 NOT NULL,
    {" ".join(f"{column} float8 NOT NULL," for column in P_COLUMNS)}
    official_class smallint,
    official_difficulty text,
    prediction_type text NOT NULL CHECK (prediction_type IN ('oof', 'final')),
    split text,
    PRIMARY KEY (candidates_md5, feature_id)
);
CREATE INDEX IF NOT EXISTS run_ratings_feature ON ratings.run_ratings (feature_id);
CREATE OR REPLACE VIEW ratings.current_ratings AS
    SELECT r.feature_id, f.kind, f.name, r.model_class, r.model_difficulty, r.model_score,
           {", ".join(f"r.{column}" for column in P_COLUMNS)},
           r.official_class, r.official_difficulty, r.prediction_type, r.split, m.osm_snapshot, r.candidates_md5
    FROM ratings.run_ratings r
    JOIN (SELECT * FROM ratings.models ORDER BY loaded_at DESC LIMIT 1) m USING (candidates_md5)
    JOIN registry.features f USING (feature_id)
    WHERE f.status = 'active';
"""


# ---------------------------------------------------------------- the results of the model

def read_results(folder: Path) -> tuple[dict, dict, str]:
    """Read the frozen candidates and their final test, and make sure that all files are of one piece.

    Args:
        folder: The model folder.

    Returns:
        A tuple (frozen, metrics, snapshot): the content of candidates.json and of metrics.json, and the moment of the
        map that the runs are from.

    Raises:
        SystemExit: A file is missing, the final test of the candidates is not finished, metrics.json is about other
            candidates or other runs, or the runs are not those of the present dataset.
    """
    needed = ("candidates.json", "metrics.json", ALL_RUNS_NAME, OOF_NAME, DATA_NAME, "difficulty_cleaning.json",
              "difficulty_dataset.json", "difficulty_dataset.csv")
    missing = [name for name in needed if not (folder / name).exists()]
    if "candidates.json" in missing:
        sys.exit(f"{folder} has no candidates.json, so there is no model whose ratings could be loaded.")
    frozen = read_json(folder / "candidates.json")
    if not ev.was_scored(frozen):
        sys.exit("The final test of the candidates in candidates.json is not finished, so they have no ratings to load.")
    model = tm.model_file(f"candidate_{frozen['recommended']}")
    missing += [name for name in ("development.json", model) if not (folder / name).exists()]
    if missing:
        sys.exit(f"{folder} has no {', '.join(missing)}. {RESTORE}")
    metrics = read_json(folder / "metrics.json")
    if (metrics.get("candidates_md5") != frozen["candidates_md5"]
            or metrics.get("inputs") != ev.input_signatures(folder, folder / DATA_NAME)):
        sys.exit("metrics.json is about other candidates or other runs than the files beside it. " + RESTORE)
    cleaned = (read_json(folder / "difficulty_cleaning.json").get("inputs") or {}).get("difficulty_dataset") or {}
    if not same_file(cleaned, folder / "difficulty_dataset.csv"):
        sys.exit(f"{DATA_NAME} was not made from the present difficulty_dataset.csv, so nobody can tell from which map the "
                 "rated runs are. " + RESTORE)
    return frozen, metrics, read_json(folder / "difficulty_dataset.json")["input_snapshot"]


def check_results(predictions: pd.DataFrame, oof: pd.DataFrame, runs: pd.DataFrame, metrics: dict, name: str) -> None:
    """Stop unless the predictions are those of the training and of the final test, for exactly the runs of the dataset.

    For the test runs the counts of right and wrong ratings are worked out again and compared with those in
    metrics.json. For the development runs every probability is compared with the one that the training left.

    Args:
        predictions: The table of predictions_all_runs.csv.
        oof: The table of oof_predictions.csv.
        runs: The table of difficulty_model_data.csv.
        metrics: The content of metrics.json.
        name: The candidate whose ratings are loaded, such as "candidate_3".

    Raises:
        SystemExit: The runs differ, a prediction is missing or not the stored one, or the counts differ.
    """
    kept = runs[runs["status"] != "dropped"].set_index("osm_key")
    if predictions["osm_key"].duplicated().any() or set(predictions["osm_key"]) != set(kept.index):
        sys.exit(f"{ALL_RUNS_NAME} is not about the runs of {DATA_NAME}.")
    if predictions.filter(regex=f"^{name}_").isna().any(axis=None):
        sys.exit(f"{ALL_RUNS_NAME} has runs without a prediction.")
    split = kept.loc[predictions["osm_key"], "split"]
    proba = predictions.set_index("osm_key")[[f"{name}_{column}" for column in ev.PROBA]]
    for of_split, test_set in mc.TEST_SETS.items():
        of_set = (split == of_split).to_numpy()
        y = kept.loc[proba.index[of_set], "y"].astype(int).to_numpy()
        if mm.confusion(y, proba[of_set].to_numpy()).tolist() != metrics["confusion"][test_set][name]:
            sys.exit(f"{ALL_RUNS_NAME} is not from the test that metrics.json describes.")
    dev = (split == "dev").to_numpy()
    trained = oof[oof["model"] == name].set_index("osm_key")[ev.PROBA].reindex(proba.index[dev])
    if ((predictions["prediction_type"] == "oof").to_numpy() != dev).any() or not np.isclose(
            proba[dev].to_numpy(), trained.to_numpy(), rtol=0, atol=SAME_PROBA).all():
        sys.exit(f"{ALL_RUNS_NAME} does not give the development runs the predictions of {OOF_NAME}.")


def load_finished_model(folder: Path, frozen: dict, name: str) -> dict:
    """Load the finished model of a candidate, after making sure that the file is that of the frozen training.

    Args:
        folder: The model folder.
        frozen: The content of candidates.json.
        name: The candidate, such as "candidate_3".

    Returns:
        What the file holds: model, temperature, family and columns.

    Raises:
        SystemExit: development.json is of another training, or the file is not the one it names.
    """
    path = folder / tm.model_file(name)
    development = read_json(folder / "development.json")
    if (development.get("candidates_md5") != frozen["candidates_md5"]
            or (development.get("model_md5") or {}).get(path.name) != build_dataset.code_md5(path)[path.name]):
        sys.exit(f"{path.name} is not that of this training. " + RESTORE)
    return joblib.load(path)


def with_finished_model(predictions: pd.DataFrame, runs: pd.DataFrame, saved: dict, name: str) -> pd.DataFrame:
    """Give the development runs the rating of the finished model, as the 3D resort page shows it.

    Their stored predictions are out-of-fold, by copies of the model. For every other run the finished model must
    give what is stored, which shows that it is the model that was tested.

    Args:
        predictions: The table of predictions_all_runs.csv.
        runs: The table of difficulty_model_data.csv.
        saved: What load_finished_model returned.
        name: The candidate.

    Returns:
        A copy of predictions in which the development runs have the probabilities, class and score of the finished
        model, and prediction_type "final".

    Raises:
        SystemExit: The finished model gives another run than a development run another prediction than the stored one.
    """
    columns = [f"{name}_{column}" for column in ev.PROBA]
    proba = wi.finished_probabilities(saved, runs.set_index("osm_key").loc[predictions["osm_key"]])
    dev = (predictions["split"] == "dev").to_numpy()
    if not np.isclose(proba[~dev], predictions.loc[~dev, columns].to_numpy(), rtol=0, atol=SAME_MODEL_PROBA).all():
        sys.exit(f"{tm.model_file(name)} is not the model that was tested: it does not give the predictions of "
                 f"{ALL_RUNS_NAME}. " + RESTORE)
    table = predictions.copy()
    table.loc[dev, columns] = proba[dev]
    table.loc[dev, f"{name}_class"] = mm.hard_class(proba[dev])
    table.loc[dev, f"{name}_score"] = mm.expected_score(proba[dev])
    table.loc[dev, "prediction_type"] = "final"
    return table


def model_row(frozen: dict, metrics: dict) -> dict:
    """Describe the recommended candidate and how good it was in the final test.

    Args:
        frozen: The content of candidates.json.
        metrics: The content of metrics.json.

    Returns:
        The columns of ratings.models that these files know: the shares of test runs with the official rating
        (accuracy_*) or at most one class off (within_one_*) are given at resorts the model never saw (*_new_resorts)
        and on new trails of known resorts (*_new_trails).
    """
    number = frozen["recommended"]
    family = next(candidate["family"] for candidate in frozen["candidates"] if candidate["slot"] == number)
    return {"candidates_md5": frozen["candidates_md5"], "candidate": number, "family": family, "frozen_at": frozen["frozen_at"],
            "git_commit": frozen["git_commit"], "tested_at": frozen["openings"][-1]["completed_at"]} | {
        f"{measure}_{place}": metrics["overall"][test_set][f"candidate_{number}"][measure]
        for place, test_set in (("new_resorts", "out"), ("new_trails", "in")) for measure in ("accuracy", "within_one")}


def rating_table(predictions: pd.DataFrame, runs: pd.DataFrame, name: str) -> pd.DataFrame:
    """Turn the predictions into the rows of the database.

    Args:
        predictions: The table of predictions_all_runs.csv.
        runs: The table of difficulty_model_data.csv.
        name: The candidate whose ratings are loaded.

    Returns:
        One row per run: kind and members (the OSM objects it is made of, as a PostgreSQL array), by which the registry
        knows it, and the columns of ratings.run_ratings without candidates_md5 and feature_id.
    """
    words = dict(enumerate(mc.CLASS_NAMES))
    of_run = runs[["osm_key", "merged_ids", "is_area", "y", "split"]].set_index("osm_key").loc[predictions["osm_key"]]
    of_run = of_run.reset_index()
    rating, official = predictions[f"{name}_class"].astype(int), of_run["y"].astype("Int64")
    return pd.DataFrame({
        "kind": np.array(KINDS)[of_run["is_area"].to_numpy(int)],
        "members": [pg_array(members_of(*run)) for run in zip(of_run["merged_ids"], of_run["osm_key"])],
        "model_class": rating, "model_difficulty": rating.map(words), "model_score": predictions[f"{name}_score"],
        **{column: predictions[f"{name}_{p}"] for column, p in zip(P_COLUMNS, ev.PROBA)},
        "official_class": official, "official_difficulty": official.map(words),
        "prediction_type": predictions["prediction_type"], "split": of_run["split"]})


# ---------------------------------------------------------------- the database

def ids_query(snapshot: str) -> str:
    """The query for the permanent id of each run on one map.

    The same moment of OSM can have been loaded with the pieces of a run joined in different ways. So a run is known by
    all its members, never by the first alone: another run could begin with the same one.

    Args:
        snapshot: The moment of the map.

    Returns:
        A SELECT of kind, members and feature_id. When the same run was loaded several times, the last load counts.
    """
    return f"""SELECT DISTINCT ON (kind, new_members) kind, new_members AS members, feature_id
        FROM registry.match_log
        WHERE osm_snapshot = {literal(snapshot)} AND rule NOT IN ('retired', 'merged')
          AND kind IN ({", ".join(map(literal, KINDS))})
        ORDER BY kind, new_members, loaded_at DESC"""


def check_ids(psql: str, dbname: str, snapshot: str, needed: set[str]) -> None:
    """Stop unless the map of the ratings was loaded, with ids for all kinds of run in it.

    Args:
        psql: Path to psql.
        dbname: Name of the database.
        snapshot: The moment of the map.
        needed: The kinds of the rated runs.

    Raises:
        SystemExit: A kind has no ids for this map, or there is no registry at all.
    """
    known = set()
    if sql(psql, dbname, "SELECT to_regclass('registry.match_log');"):
        known = set(sql(psql, dbname, f"SELECT DISTINCT kind FROM ({ids_query(snapshot)}) ids;").splitlines())
    if needed - known:
        sys.exit(f"The database {dbname} has no permanent ids of the kind {', '.join(sorted(needed - known))} for the map of "
                 f"{snapshot}, which the ratings are about. Load that map with osm_data/load_database.py first.")


def load_script(model: dict, ratings: pd.DataFrame) -> str:
    """Build the SQL that writes a training and its ratings, in one transaction.

    Args:
        model: The row of ratings.models without loaded_at.
        ratings: The table of rating_table.

    Returns:
        An SQL script for psql, with the ratings inline after COPY. It ends with an error, and so without any change,
        when a run has no permanent id.
    """
    values = {name: "NULL" if value is None else literal(value if isinstance(value, str) else json.dumps(value))
              for name, value in model.items()}
    rows = ratings.to_csv(index=False, header=False, lineterminator="\n")        # an empty cell becomes NULL
    columns = ", ".join(column for column in ratings.columns if column not in ("kind", "members"))
    return f"""
SET client_min_messages = warning;
BEGIN;
{SCHEMA_DDL}
CREATE TEMP TABLE new_ratings ON COMMIT DROP AS
    SELECT ''::text AS kind, '{{}}'::text[] AS members, * FROM ratings.run_ratings WITH NO DATA;
COPY new_ratings ({', '.join(ratings.columns)}) FROM STDIN WITH (FORMAT csv);
{rows}\\.
UPDATE new_ratings n SET feature_id = ids.feature_id FROM ({ids_query(model["osm_snapshot"])}) ids
    WHERE ids.kind = n.kind AND ids.members = n.members;
DO $$
DECLARE lost text;
BEGIN
    SELECT string_agg(members[1], ', ') INTO lost FROM new_ratings WHERE feature_id IS NULL;
    IF lost IS NOT NULL THEN RAISE EXCEPTION 'the map that the ratings are about was never loaded with these runs, so they have no permanent id: %', left(lost, 300); END IF;
END $$;
DELETE FROM ratings.models WHERE candidates_md5 = {values["candidates_md5"]};
INSERT INTO ratings.models ({", ".join(values)}, loaded_at) VALUES ({", ".join(values.values())}, clock_timestamp());
INSERT INTO ratings.run_ratings (candidates_md5, feature_id, {columns})
    SELECT {values["candidates_md5"]}, feature_id, {columns} FROM new_ratings;
COMMIT;
ANALYZE ratings.models;
ANALYZE ratings.run_ratings;
"""


def current_signature(psql: str, dbname: str) -> dict | None:
    """What the ratings that were loaded last were loaded from, or None if there are none."""
    if not sql(psql, dbname, "SELECT to_regclass('ratings.models');"):
        return None
    stored = sql(psql, dbname, "SELECT signature FROM ratings.models ORDER BY loaded_at DESC LIMIT 1;")
    return json.loads(stored) if stored else None


def summary(psql: str, dbname: str) -> str:
    """Describe the current ratings in the database: how many there are, by kind of feature and difficulty."""
    if not sql(psql, dbname, "SELECT to_regclass('ratings.current_ratings');"):
        return f"The database {dbname} has no ratings yet."
    lines = [f"Ratings in the database {dbname}:"]
    for kind in KINDS:
        counts = dict(row.split("|") for row in sql(
            psql, dbname, "SELECT model_difficulty, count(*) FROM ratings.current_ratings "
                          f"WHERE kind = {literal(kind)} GROUP BY 1;").splitlines())
        parts = ", ".join(f"{int(counts.get(name, 0)):,} {name}" for name in mc.CLASS_NAMES)
        lines.append(f"  {kind:<8} {sum(map(int, counts.values())):>7,}: {parts}")
    unrated = sql(psql, dbname, "SELECT count(*) FROM registry.features f WHERE status = 'active' AND kind IN "
                                f"({', '.join(map(literal, KINDS))}) AND NOT EXISTS "
                                "(SELECT 1 FROM ratings.current_ratings r WHERE r.feature_id = f.feature_id);")
    return "\n".join([*lines, f"  without a rating: {int(unrated):,}"])


def main(argv: list[str] | None = None) -> None:
    """Load the ratings, unless they are in the database already.

    Args:
        argv: The command line without the program name; None for that of the process.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="data folder (default: %(default)s)")
    parser.add_argument("--dbname", default=DEFAULT_DBNAME, help="database name (default: %(default)s)")
    parser.add_argument("--force", action="store_true", help="load even if the database is up to date")
    parser.add_argument("--report", action="store_true", help="print what the database holds; writes nothing")
    args = parser.parse_args(argv)
    setup_logging()
    folder = mc.model_dir(args.data_dir)
    require_server()
    psql = find_tool("psql")
    if args.report:
        print(summary(psql, args.dbname))
    frozen, metrics, snapshot = read_results(folder)
    signature = {name: file_signature(folder / name) for name in (ALL_RUNS_NAME, DATA_NAME)} | {
        "candidates_md5": frozen["candidates_md5"], "script_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest()}
    current = current_signature(psql, args.dbname) == signature
    if args.report:
        print("  up to date" if current else "  not up to date with the files")
        return
    if current and not args.force:
        log.info("the ratings in database %s are already up to date", args.dbname)
        return

    name = f"candidate_{frozen['recommended']}"
    predictions, oof, runs = (mc.read_table(folder / file) for file in (ALL_RUNS_NAME, OOF_NAME, DATA_NAME))
    check_results(predictions, oof, runs, metrics, name)
    predictions = with_finished_model(predictions, runs, load_finished_model(folder, frozen, name), name)
    ratings = rating_table(predictions, runs, name)
    check_ids(psql, args.dbname, snapshot, set(ratings["kind"]))
    sql(psql, args.dbname, load_script(
        model_row(frozen, metrics) | {"osm_snapshot": snapshot, "signature": signature}, ratings))
    log.info("loaded the ratings of %s runs and run areas by %s", f"{len(ratings):,}", name)
    for line in summary(psql, args.dbname).splitlines():
        log.info("%s", line)


if __name__ == "__main__":
    main()
