# Run difficulty model

Learns how hard a downhill run is from its terrain. The training labels are the difficulty ratings mappers gave runs in OpenStreetMap; the predictors come from the files the OSM pipeline writes (slope, size, surroundings, tags). The result is three candidate models, tested on runs they never saw, and one dashboard page with every result.

**Status:** being built. So far there are the settings (`model_config.py`), the steepness figures worked out from each run's slope samples (`sample_features.py`), the groups of neighbouring runs with each run's place in its group (`run_groups.py`), the first script (`build_dataset.py`) and their tests; the other scripts below are added one by one.

## Requirements
Everything is in the `coding-projects` conda env: pandas, numpy, scipy, geopandas, scikit-learn, xgboost, statsmodels, joblib, plotly, jinja2 and pytest.

The scripts read the outputs of `osm_data/elevation.py` and `osm_data/run_features.py`, so run the OSM pipeline first (see `osm_data/README.md`).

## Run order
| Step | Script | What it does |
|---|---|---|
| 1 | `build_dataset.py` | Joins the pipeline's files into one table with a row per run: its rating and every candidate predictor |
| 2 | `clean_dataset.py` | Repairs, flags or drops doubtful runs, lists them for review with OSM links, and sets the test runs aside |
| 3 | `train_models.py` | Chooses predictors, tunes the models and fixes the three candidates, without looking at the test runs |
| 4 | `evaluate_models.py` | Scores the candidates once on both sets of test runs |
| 5 | `model_dashboard.py` | Puts all results on one HTML page |

Run each from the repository root and always pass the data folder of the main checkout:

```bash
python difficulty_model/build_dataset.py --data-dir "/Users/zdhoffman/Coding Projects/Skiing App/osm_data/data"
```

All results go to `<data-dir>/model/`, which git ignores.

## Target
The four classes the models predict, and the OSM ratings (`piste:difficulty`) each one holds:

| Class | OSM rating |
|---|---|
| 0 easy | `novice`, `easy` |
| 1 intermediate | `intermediate` |
| 2 advanced | `advanced` |
| 3 expert | `expert`, `extreme` |

`freeride` describes a kind of terrain, not a step on this scale. Freeride and unrated runs get a predicted difficulty but are never used to fit or test a model.

## Settings
`model_config.py` holds every setting: random seeds, the target classes, the lists of predictors a model may use, and the limits of the cleaning rules. The scripts record a hash of all of them, so they can tell when results were made with other settings.

## Tests
```bash
python -m pytest difficulty_model/tests
```

The tests need no real data and no database.
