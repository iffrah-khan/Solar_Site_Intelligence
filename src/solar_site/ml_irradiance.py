"""Phase 10B monthly irradiance regression for Solar Site Intelligence.

Reads the native NASA POWER tables only. Does not read the 5 km candidate
table, MCDA scores, or the dashboard. Does not write back to data/processed/.

Approved run, after review:

    .venv\\Scripts\\python.exe src\\solar_site\\ml_irradiance.py

The frozen specification is docs/ML_METHODOLOGY.md. This script does not
search hyperparameters, does not run the optional longitude block, E4 cut 3,
or the E7 source dummy, and does not let E3 or E6 change the E2 fit.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from power_analysis import latitude_band


ROOT = Path(__file__).resolve().parents[2]
MONTHLY_PATH = ROOT / "data" / "processed" / "solar_monthly.csv"
INVENTORY_PATH = ROOT / "data" / "processed" / "power_cell_inventory.csv"
BOUNDARY_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0.geojson"
OUT_DIR = ROOT / "outputs" / "ml"
FIGURE_DIR = OUT_DIR / "figures"
REPORT_PATH = ROOT / "docs" / "ML_RESULTS.md"

SEED = 42
N_E2 = 18
N_FOLDS = 6
FOLD_SIZE = 11
N_PERMUTATIONS = 10
COMPLETE_YEAR_MAX = 2025
PARTIAL_YEAR = 2026
PARTIAL_MONTHS = (1, 2, 3, 4, 5, 6, 7)
PRIMARY_FEATURES = ("latitude", "longitude", "month_sin", "month_cos")
ELEVATION_FEATURE = "api_geometry_elevation"
E6_FEATURES = PRIMARY_FEATURES + (ELEVATION_FEATURE,)
TARGET = "allsky_sfc_sw_dwn"
REGRESSORS = ("linear_regression", "decision_tree", "random_forest")
SPATIAL_MODELS = ("b0_global_mean", "b1_month_climatology") + REGRESSORS
CHRONO_MODELS = SPATIAL_MODELS + ("b3_cell_month_climatology", "b4_persistence")
EXPECTED_MONTHLY_ROWS = 42924
EXPECTED_CELLS = 84
EXPECTED_MONTHS_PER_CELL = 511
EXPECTED_COMPLETE_ROWS = 42336
EXPECTED_PARTIAL_ROWS = 588
EXPECTED_BANDS = {"south": 27, "central": 35, "north": 22}
DISCLAIMER = (
    "Preliminary reconstruction of native 1° NASA POWER monthly means. "
    "Not a 5 km irradiance measurement, climate forecast, engineering feasibility class, "
    "or power-generation estimate."
)


def file_fingerprint(path: Path) -> dict:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {"path": path.as_posix(), "bytes": path.stat().st_size, "md5": digest.hexdigest()}


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, MSE, RMSE and R² on one evaluation set. R² uses that set's mean."""
    observed = np.asarray(y_true, dtype=np.float64)
    predicted = np.asarray(y_pred, dtype=np.float64)
    if observed.shape != predicted.shape or observed.ndim != 1:
        raise RuntimeError("Metric inputs must be one-dimensional arrays of equal length.")
    if observed.size == 0:
        raise RuntimeError("Cannot score an empty evaluation set.")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise RuntimeError("Metric inputs contain a non-finite value.")
    error = observed - predicted
    mae = float(np.mean(np.abs(error)))
    mse = float(np.mean(error ** 2))
    ss_tot = float(np.sum((observed - np.mean(observed)) ** 2))
    r2 = float("nan") if ss_tot == 0.0 else float(1.0 - np.sum(error ** 2) / ss_tot)
    return {
        "n_rows": int(observed.size),
        "mae": mae,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2,
    }


def sample_sd(values) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size < 2:
        return float("nan")
    return float(np.std(array, ddof=1))


def new_regressor(name: str):
    if name == "linear_regression":
        return LinearRegression()
    if name == "decision_tree":
        return DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=SEED)
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=5,
            random_state=SEED,
            n_jobs=1,
        )
    raise KeyError(name)


def load_modeling_frame() -> pd.DataFrame:
    """Load, join and validate the two source tables. Does not write them."""
    monthly = pd.read_csv(MONTHLY_PATH)
    inventory = pd.read_csv(INVENTORY_PATH)
    monthly_columns = {
        "power_cell_id",
        "latitude",
        "longitude",
        "year",
        "month",
        TARGET,
        "sources",
        "units",
        "parameter",
    }
    missing = monthly_columns - set(monthly.columns)
    if missing:
        raise RuntimeError(f"solar_monthly.csv is missing columns: {sorted(missing)}")
    if "power_cell_id" not in inventory.columns or ELEVATION_FEATURE not in inventory.columns:
        raise RuntimeError("power_cell_inventory.csv is missing the cell id or elevation coordinate.")
    if len(monthly) != EXPECTED_MONTHLY_ROWS or monthly["power_cell_id"].nunique() != EXPECTED_CELLS:
        raise RuntimeError("Monthly row count or unique cell count does not match the frozen population.")
    if len(inventory) != EXPECTED_CELLS or inventory["power_cell_id"].nunique() != EXPECTED_CELLS:
        raise RuntimeError("Inventory cell count is not 84.")
    if monthly.duplicated(["power_cell_id", "year", "month"]).any():
        raise RuntimeError("Duplicate cell-month rows are present.")
    if monthly[TARGET].isna().any() or monthly["power_cell_id"].isna().any():
        raise RuntimeError("A solar target or cell id is missing. No imputation is allowed.")
    if inventory[ELEVATION_FEATURE].isna().any():
        raise RuntimeError("An inventory elevation coordinate is missing.")
    if set(monthly["power_cell_id"]) != set(inventory["power_cell_id"]):
        raise RuntimeError("Monthly cells and inventory cells do not match on power_cell_id.")

    frame = monthly.merge(
        inventory[["power_cell_id", ELEVATION_FEATURE]],
        on="power_cell_id",
        how="left",
        validate="many_to_one",
    )
    if frame[ELEVATION_FEATURE].isna().any():
        raise RuntimeError("Elevation join left a cell without an elevation coordinate.")
    frame["power_cell_id"] = frame["power_cell_id"].astype(str)
    frame["latitude"] = frame["latitude"].astype(np.float64)
    frame["longitude"] = frame["longitude"].astype(np.float64)
    frame["year"] = frame["year"].astype(int)
    frame["month"] = frame["month"].astype(int)
    frame[TARGET] = frame[TARGET].astype(np.float64)
    frame[ELEVATION_FEATURE] = frame[ELEVATION_FEATURE].astype(np.float64)
    frame["sources"] = frame["sources"].astype(str)
    frame["latitude_band"] = frame["latitude"].map(latitude_band)

    counts = frame.groupby("power_cell_id").size()
    if not (counts == EXPECTED_MONTHS_PER_CELL).all():
        raise RuntimeError("Not every cell has 511 months.")
    coordinate_counts = frame.groupby("power_cell_id")[["latitude", "longitude"]].nunique()
    if (coordinate_counts > 1).any().any():
        raise RuntimeError("A cell has more than one centre coordinate.")
    if int((frame["year"] <= COMPLETE_YEAR_MAX).sum()) != EXPECTED_COMPLETE_ROWS:
        raise RuntimeError("Complete-year row count is not 42336.")
    partial = frame[frame["year"] == PARTIAL_YEAR]
    if len(partial) != EXPECTED_PARTIAL_ROWS or set(partial["month"]) != set(PARTIAL_MONTHS):
        raise RuntimeError("2026 is not exactly January–July for every cell.")
    if frame["year"].min() != 1984 or frame["year"].max() != 2026:
        raise RuntimeError("Year coverage is not 1984–2026.")
    early = frame[frame["year"] <= 2000]
    later = frame[frame["year"] >= 2001]
    if set(early["sources"]) != {"SRB"} or set(later["sources"]) != {"SYN1DEG"}:
        raise RuntimeError("Source labels do not match SRB through 2000 and SYN1DEG from 2001.")
    band_counts = frame.drop_duplicates("power_cell_id")["latitude_band"].value_counts().to_dict()
    if band_counts != EXPECTED_BANDS:
        raise RuntimeError(f"Latitude-band counts are {band_counts}, not {EXPECTED_BANDS}.")
    if not np.isfinite(frame[TARGET]).all():
        raise RuntimeError("A solar target is non-finite.")

    radians = 2.0 * np.pi * frame["month"].to_numpy(dtype=np.float64) / 12.0
    frame["month_sin"] = np.sin(radians)
    frame["month_cos"] = np.cos(radians)
    return frame.sort_values(["power_cell_id", "year", "month"], kind="mergesort").reset_index(drop=True)


def assign_cell_split(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort cell ids, permute with RandomState(42), then lock 18 and six folds of 11."""
    cells = (
        frame.loc[frame["year"] <= COMPLETE_YEAR_MAX, ["power_cell_id", "latitude", "longitude", "latitude_band"]]
        .drop_duplicates("power_cell_id")
        .sort_values("power_cell_id", kind="mergesort")
        .reset_index(drop=True)
    )
    if len(cells) != EXPECTED_CELLS:
        raise RuntimeError("Complete-year cell count is not 84.")
    ordered = cells["power_cell_id"].tolist()
    if ordered != sorted(ordered):
        raise RuntimeError("Cell ids were not sorted before the seeded permutation.")
    permuted = np.random.RandomState(SEED).permutation(np.array(ordered, dtype=object))
    permuted = [str(cell_id) for cell_id in permuted]
    if len(permuted) != EXPECTED_CELLS or len(set(permuted)) != EXPECTED_CELLS:
        raise RuntimeError("Seeded permutation did not return the 84 cell ids once.")
    e2_ids = permuted[:N_E2]
    e1_ids = permuted[N_E2:]
    if len(e1_ids) != N_FOLDS * FOLD_SIZE:
        raise RuntimeError("E1 does not contain 66 cells.")
    rows = []
    lookup = cells.set_index("power_cell_id")
    for index, cell_id in enumerate(permuted):
        role = "e2" if index < N_E2 else "e1"
        fold = "" if role == "e2" else str((index - N_E2) // FOLD_SIZE + 1)
        info = lookup.loc[cell_id]
        rows.append(
            {
                "power_cell_id": cell_id,
                "latitude": float(info["latitude"]),
                "longitude": float(info["longitude"]),
                "latitude_band": str(info["latitude_band"]),
                "role": role,
                "fold": fold,
                "permutation_index": index,
                "random_state": SEED,
            }
        )
    return pd.DataFrame(rows)


def assert_cell_split(split: pd.DataFrame, frame: pd.DataFrame) -> None:
    e1 = split[split["role"] == "e1"]
    e2 = split[split["role"] == "e2"]
    if len(e2) != N_E2 or len(e1) != N_FOLDS * FOLD_SIZE:
        raise RuntimeError("E2/E1 sizes are not 18 and 66.")
    if set(e1["power_cell_id"]) & set(e2["power_cell_id"]):
        raise RuntimeError("An E2 cell is also in E1.")
    if set(split["power_cell_id"]) != set(frame["power_cell_id"]):
        raise RuntimeError("The split does not cover every POWER cell.")
    if split["power_cell_id"].duplicated().any():
        raise RuntimeError("The split repeats a cell id.")
    if e2["fold"].ne("").any():
        raise RuntimeError("An E2 cell was assigned an E1 fold.")
    for fold in range(1, N_FOLDS + 1):
        members = e1[e1["fold"] == str(fold)]
        if len(members) != FOLD_SIZE:
            raise RuntimeError(f"Fold {fold} does not contain 11 cells.")
    if e1["fold"].nunique() != N_FOLDS:
        raise RuntimeError("E1 does not have six folds.")
    # Consecutive blocks of the post-E2 permutation order.
    e1_ordered = e1.sort_values("permutation_index", kind="mergesort")
    expected_folds = [str(index // FOLD_SIZE + 1) for index in range(len(e1_ordered))]
    if e1_ordered["fold"].tolist() != expected_folds:
        raise RuntimeError("E1 folds are not consecutive blocks of 11 in permutation order.")


def assert_no_partial_year(frame: pd.DataFrame, label: str) -> None:
    if (frame["year"] > COMPLETE_YEAR_MAX).any():
        raise RuntimeError(f"{label} contains a 2026 row. Primary fitting must not use it.")


def matrix(frame: pd.DataFrame, features: tuple[str, ...]) -> np.ndarray:
    if tuple(features) not in {PRIMARY_FEATURES, E6_FEATURES}:
        raise RuntimeError(f"Refusing an unapproved feature set: {features}")
    values = frame.loc[:, list(features)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError("A model matrix contains a non-finite feature.")
    return values


def fit_regressors(train: pd.DataFrame, features: tuple[str, ...]) -> dict:
    assert_no_partial_year(train, "training frame")
    predictors = matrix(train, features)
    target = train[TARGET].to_numpy(dtype=np.float64)
    fitted = {}
    for name in REGRESSORS:
        model = new_regressor(name)
        model.fit(predictors, target)
        fitted[name] = model
    return fitted


def predict_b0(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return np.full(len(test), float(train[TARGET].mean()), dtype=np.float64)


def predict_b1(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    means = train.groupby("month", sort=True)[TARGET].mean()
    predicted = test["month"].map(means)
    if predicted.isna().any():
        raise RuntimeError("B1 is missing a calendar month in the training set.")
    return predicted.to_numpy(dtype=np.float64)


def predict_b3(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    means = train.groupby(["power_cell_id", "month"], sort=False)[TARGET].mean()
    index = pd.MultiIndex.from_arrays([test["power_cell_id"], test["month"]])
    predicted = means.reindex(index)
    if predicted.isna().any():
        raise RuntimeError("B3 is missing a cell-month mean. It is only defined for chronological splits.")
    return predicted.to_numpy(dtype=np.float64)


def previous_keys(frame: pd.DataFrame) -> pd.DataFrame:
    year = frame["year"].to_numpy(dtype=int)
    month = frame["month"].to_numpy(dtype=int)
    previous_year = np.where(month == 1, year - 1, year)
    previous_month = np.where(month == 1, 12, month - 1)
    return pd.DataFrame(
        {
            "power_cell_id": frame["power_cell_id"].to_numpy(),
            "year": previous_year,
            "month": previous_month,
        }
    )


def predict_b4(test: pd.DataFrame, observed: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Observed previous month. The first test January uses the last training December."""
    lookup = observed.set_index(["power_cell_id", "year", "month"])[TARGET]
    keys = previous_keys(test)
    index = pd.MultiIndex.from_frame(keys)
    predicted = lookup.reindex(index)
    if predicted.isna().any():
        raise RuntimeError("B4 is missing an observed previous month.")
    test_keys = set(zip(test["year"].tolist(), test["month"].tolist()))
    bridge = [pair not in test_keys for pair in zip(keys["year"].tolist(), keys["month"].tolist())]
    return predicted.to_numpy(dtype=np.float64), int(sum(bridge))


def prediction_table(test: pd.DataFrame, yhat, model: str, split: str, fold: str = "") -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "power_cell_id": test["power_cell_id"].to_numpy(),
            "latitude": test["latitude"].to_numpy(dtype=np.float64),
            "longitude": test["longitude"].to_numpy(dtype=np.float64),
            "latitude_band": test["latitude_band"].to_numpy(),
            "year": test["year"].to_numpy(dtype=int),
            "month": test["month"].to_numpy(dtype=int),
            "sources": test["sources"].to_numpy(),
            "y": test[TARGET].to_numpy(dtype=np.float64),
            "yhat": np.asarray(yhat, dtype=np.float64),
            "model": model,
            "split": split,
            "fold": fold,
        }
    )
    if not np.isfinite(table["yhat"]).all():
        raise RuntimeError(f"{model} produced a non-finite prediction on {split}.")
    return table


def spatial_predictions(train: pd.DataFrame, test: pd.DataFrame, features: tuple[str, ...], split: str, fold: str = ""):
    fitted = fit_regressors(train, features)
    predictors = matrix(test, features)
    tables = [
        prediction_table(test, predict_b0(train, test), "b0_global_mean", split, fold),
        prediction_table(test, predict_b1(train, test), "b1_month_climatology", split, fold),
    ]
    for name in REGRESSORS:
        tables.append(prediction_table(test, fitted[name].predict(predictors), name, split, fold))
    return pd.concat(tables, ignore_index=True), fitted


def metric_rows_from_predictions(predictions: pd.DataFrame, experiment: str, notes: str = "", subset: str = "") -> list[dict]:
    rows = []
    has_folds = predictions["fold"].astype(str).ne("").any()
    for model, part in predictions.groupby("model", sort=False):
        if has_folds:
            fold_stats = []
            for fold, fold_part in part.groupby("fold", sort=True):
                stats = regression_metrics(fold_part["y"], fold_part["yhat"])
                fold_stats.append(stats)
                rows.append(
                    metric_record(
                        experiment,
                        model,
                        "fold",
                        stats,
                        fold=str(fold),
                        subset=subset,
                        n_cells=int(fold_part["power_cell_id"].nunique()),
                        notes=notes,
                    )
                )
            rows.append(summary_metric_record(experiment, model, "fold_mean", fold_stats, subset, notes, how="mean"))
            rows.append(summary_metric_record(experiment, model, "fold_sample_sd", fold_stats, subset, notes, how="sd"))
        pooled = regression_metrics(part["y"], part["yhat"])
        rows.append(
            metric_record(
                experiment,
                model,
                "pooled",
                pooled,
                subset=subset,
                n_cells=int(part["power_cell_id"].nunique()),
                notes=notes,
            )
        )
        sources = sorted(part["sources"].unique())
        if len(sources) > 1:
            for source in sources:
                source_part = part[part["sources"] == source]
                stats = regression_metrics(source_part["y"], source_part["yhat"])
                rows.append(
                    metric_record(
                        experiment,
                        model,
                        "pooled_by_source",
                        stats,
                        source=source,
                        subset=subset,
                        n_cells=int(source_part["power_cell_id"].nunique()),
                        notes=notes,
                    )
                )
    return rows


def summary_metric_record(experiment, model, scope, fold_stats, subset, notes, how: str) -> dict:
    record = {
        "experiment": experiment,
        "model": model,
        "scope": scope,
        "fold": "",
        "source": "",
        "subset": subset,
        "n_rows": len(fold_stats),
        "n_cells": "",
        "notes": notes,
    }
    for metric_name in ("mae", "mse", "rmse", "r2"):
        values = [item[metric_name] for item in fold_stats]
        record[metric_name] = float(np.mean(values)) if how == "mean" else sample_sd(values)
    return record


def metric_record(experiment, model, scope, stats, fold="", source="", subset="", n_cells="", notes="") -> dict:
    return {
        "experiment": experiment,
        "model": model,
        "scope": scope,
        "fold": fold,
        "source": source,
        "subset": subset,
        "n_rows": stats["n_rows"],
        "n_cells": n_cells,
        "mae": stats["mae"],
        "mse": stats["mse"],
        "rmse": stats["rmse"],
        "r2": stats["r2"],
        "notes": notes,
    }


def cell_mean_records(predictions: pd.DataFrame, experiment: str, expected_months: int, notes: str, subset: str = "") -> list[dict]:
    """Matched complete-year means. This is not a second sample of locations."""
    rows = []
    for model, part in predictions.groupby("model", sort=False):
        counts = part.groupby("power_cell_id").size()
        if not (counts == expected_months).all():
            raise RuntimeError(f"{experiment} / {model} does not score the same months for every cell.")
        means = part.groupby("power_cell_id", sort=False)[["y", "yhat"]].mean()
        stats = regression_metrics(means["y"], means["yhat"])
        rows.append(
            {
                "experiment": experiment,
                "model": model,
                "scope": "cell_mean_diagnostic",
                "subset": subset,
                "n_cells": int(len(means)),
                "mae": stats["mae"],
                "mse": stats["mse"],
                "rmse": stats["rmse"],
                "r2": stats["r2"],
                "notes": notes,
            }
        )
    return rows


def run_e0(complete: pd.DataFrame, e1_ids: set[str], e2_ids: set[str]) -> list[dict]:
    population = complete[complete["power_cell_id"].isin(e1_ids)].sort_values(
        ["power_cell_id", "year", "month"], kind="mergesort"
    )
    assert_no_partial_year(population, "E0")
    if set(population["power_cell_id"]) & e2_ids:
        raise RuntimeError("E0 included an E2 cell.")
    train, test = train_test_split(population, test_size=0.2, random_state=SEED, shuffle=True)
    if abs(len(test) / len(population) - 0.2) > 0.01:
        raise RuntimeError("E0 test fraction is not 20 percent.")
    model = new_regressor("random_forest")
    model.fit(matrix(train, PRIMARY_FEATURES), train[TARGET].to_numpy(dtype=np.float64))
    predicted = model.predict(matrix(test, PRIMARY_FEATURES))
    table = prediction_table(test, predicted, "random_forest", "e0_random_row")
    notes = "Leakage-control row split of the 66 E1 cells. Not a spatial generalization result."
    return metric_rows_from_predictions(table, "e0", notes)


def run_e1(complete: pd.DataFrame, split: pd.DataFrame):
    e1 = split[split["role"] == "e1"]
    tables = []
    fitted_by_fold = {}
    for fold in [str(number) for number in range(1, N_FOLDS + 1)]:
        test_ids = set(e1.loc[e1["fold"] == fold, "power_cell_id"])
        train_ids = set(e1.loc[e1["fold"] != fold, "power_cell_id"])
        if test_ids & train_ids or len(test_ids) != FOLD_SIZE:
            raise RuntimeError(f"E1 fold {fold} is not a disjoint block of 11.")
        train = complete[complete["power_cell_id"].isin(train_ids)]
        test = complete[complete["power_cell_id"].isin(test_ids)]
        assert_no_partial_year(train, f"E1 train fold {fold}")
        table, fitted = spatial_predictions(train, test, PRIMARY_FEATURES, "e1_grouped_fold", fold)
        tables.append(table)
        fitted_by_fold[fold] = (fitted, test)
    predictions = pd.concat(tables, ignore_index=True)
    if predictions["power_cell_id"].nunique() != N_FOLDS * FOLD_SIZE:
        raise RuntimeError("E1 out-of-fold predictions do not cover the 66 cells once.")
    notes = "Held-out-cell evaluation inside the national grid. Neighbours may remain in training. linear_regression is B2."
    metrics = metric_rows_from_predictions(predictions, "e1", notes)
    cell_metrics = cell_mean_records(
        predictions,
        "e1",
        expected_months=EXPECTED_COMPLETE_ROWS // EXPECTED_CELLS,
        notes="Matched complete-year means of the same out-of-fold months. Not an independent location sample.",
    )
    return metrics, cell_metrics, predictions, fitted_by_fold


def run_e2(complete: pd.DataFrame, split: pd.DataFrame):
    e1_ids = set(split.loc[split["role"] == "e1", "power_cell_id"])
    e2_ids = set(split.loc[split["role"] == "e2", "power_cell_id"])
    train = complete[complete["power_cell_id"].isin(e1_ids)]
    test = complete[complete["power_cell_id"].isin(e2_ids)]
    assert_no_partial_year(train, "E2 train")
    predictions, fitted = spatial_predictions(train, test, PRIMARY_FEATURES, "e2_spatial_holdout")
    notes = "Locked 18-cell holdout scored once. Not used for tuning, feature selection, or model ranking."
    metrics = metric_rows_from_predictions(predictions, "e2", notes)
    cell_metrics = cell_mean_records(
        predictions,
        "e2",
        expected_months=EXPECTED_COMPLETE_ROWS // EXPECTED_CELLS,
        notes="Matched complete-year means for the 18 locked cells only. Not mixed with the E1 pairs.",
    )
    return metrics, cell_metrics, predictions, fitted, train


def run_e3(complete: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """84-cell regional stress test. Its fits are discarded and cannot alter E2."""
    metrics = []
    cell_metrics = []
    notes = {
        "south": "Outer-band spatial extrapolation. E3 does not select models or change E2.",
        "north": "Outer-band spatial extrapolation. E3 does not select models or change E2.",
        "central": "Interpolation across an omitted interior band, not strict extrapolation. E3 does not change E2.",
    }
    for held_out in ("south", "central", "north"):
        test = complete[complete["latitude_band"] == held_out]
        train = complete[complete["latitude_band"] != held_out]
        if set(train["power_cell_id"]) & set(test["power_cell_id"]) or train["power_cell_id"].nunique() + test["power_cell_id"].nunique() != EXPECTED_CELLS:
            raise RuntimeError(f"E3 {held_out} rotation is not a partition of the 84 cells.")
        predictions, _fitted = spatial_predictions(train, test, PRIMARY_FEATURES, f"e3_holdout_{held_out}")
        del _fitted
        label = f"e3_{held_out}"
        metrics.extend(metric_rows_from_predictions(predictions, label, notes[held_out]))
        cell_metrics.extend(
            cell_mean_records(
                predictions,
                label,
                expected_months=EXPECTED_COMPLETE_ROWS // EXPECTED_CELLS,
                notes=notes[held_out] + " Cell-mean diagnostic of this rotation only.",
                subset=held_out,
            )
        )
    return metrics, cell_metrics


def run_e4(complete: pd.DataFrame) -> list[dict]:
    cuts = (
        (
            "e4_cut1",
            1984,
            2000,
            2001,
            2025,
            "Combined archive-and-period transfer. A change in error is not attributed to the SRB/SYN1DEG join alone.",
        ),
        (
            "e4_cut2",
            1984,
            2015,
            2016,
            2025,
            "Period transfer. The test window is SYN1DEG. The training window mixes SRB and SYN1DEG.",
        ),
    )
    rows = []
    for name, train_start, train_end, test_start, test_end, notes in cuts:
        train = complete[(complete["year"] >= train_start) & (complete["year"] <= train_end)]
        test = complete[(complete["year"] >= test_start) & (complete["year"] <= test_end)]
        assert_no_partial_year(train, name)
        assert_no_partial_year(test, name)
        if train["power_cell_id"].nunique() != EXPECTED_CELLS or test["power_cell_id"].nunique() != EXPECTED_CELLS:
            raise RuntimeError(f"{name} does not keep all 84 cells on both sides.")
        predictions, _fitted = spatial_predictions(train, test, PRIMARY_FEATURES, name)
        del _fitted
        b3 = prediction_table(test, predict_b3(train, test), "b3_cell_month_climatology", name)
        b4_values, bridge_rows = predict_b4(test, complete)
        if bridge_rows != EXPECTED_CELLS:
            raise RuntimeError(f"{name} B4 bridge count is {bridge_rows}, not one December bridge per cell.")
        b4 = prediction_table(test, b4_values, "b4_persistence", name)
        all_predictions = pd.concat([predictions, b3, b4], ignore_index=True)
        b4_note = (
            notes
            + " B4 uses the observed previous month. January of the first test year uses December of the last training year."
        )
        rows.extend(metric_rows_from_predictions(all_predictions, name, b4_note))
    return rows


def run_e5(partial: pd.DataFrame, complete: pd.DataFrame, fitted: dict, train: pd.DataFrame, split: pd.DataFrame) -> list[dict]:
    """Score the already fitted E2 models. Do not refit and do not annualize."""
    rows = []
    reference = complete[(complete["year"] >= 2016) & (complete["year"] <= 2025) & (complete["month"].isin(PARTIAL_MONTHS))]
    windows = (
        ("e5_2026_jan_jul", partial, "Unseen January–July 2026 months. Not an annual mean and not used for model selection."),
        ("e5_2016_2025_jan_jul", reference, "Same calendar months in 2016–2025, for comparison with 2026. Not an annual mean."),
    )
    groups = (
        ("e1_66", set(split.loc[split["role"] == "e1", "power_cell_id"])),
        ("e2_18", set(split.loc[split["role"] == "e2", "power_cell_id"])),
    )
    b1_means = train.groupby("month")[TARGET].mean()
    for experiment, window, base_note in windows:
        if set(window["month"]) != set(PARTIAL_MONTHS):
            raise RuntimeError(f"{experiment} is not limited to January–July.")
        for subset, cell_ids in groups:
            test = window[window["power_cell_id"].isin(cell_ids)]
            if test["power_cell_id"].nunique() != len(cell_ids):
                raise RuntimeError(f"{experiment} is missing a cell from {subset}.")
            in_sample = subset == "e1_66" and experiment == "e5_2016_2025_jan_jul"
            note = base_note
            if in_sample:
                note += " For the 66 E1 cells these months are inside the E2 training years."
            elif subset == "e2_18":
                note += " The 18 cells were not in the E2 training fit."
            else:
                note += " The 66 cells were in the E2 training locations, but these 2026 months were not."
            tables = [
                prediction_table(test, np.full(len(test), float(train[TARGET].mean())), "b0_global_mean", experiment),
                prediction_table(test, test["month"].map(b1_means).to_numpy(dtype=np.float64), "b1_month_climatology", experiment),
            ]
            predictors = matrix(test, PRIMARY_FEATURES)
            for name in REGRESSORS:
                tables.append(prediction_table(test, fitted[name].predict(predictors), name, experiment))
            rows.extend(metric_rows_from_predictions(pd.concat(tables, ignore_index=True), experiment, note, subset=subset))
    return rows


def permute_column(test: pd.DataFrame, feature: str, rng: np.random.RandomState) -> np.ndarray:
    values = test[feature].to_numpy(dtype=np.float64).copy()
    if feature in {"latitude", "longitude", ELEVATION_FEATURE}:
        cells = test["power_cell_id"].drop_duplicates().tolist()
        cell_values = test.groupby("power_cell_id", sort=False)[feature].first().loc[cells].to_numpy(dtype=np.float64).copy()
        rng.shuffle(cell_values)
        mapping = dict(zip(cells, cell_values))
        return test["power_cell_id"].map(mapping).to_numpy(dtype=np.float64)
    rng.shuffle(values)
    return values


def permutation_importance(fitted_by_fold: dict, features: tuple[str, ...], experiment: str) -> pd.DataFrame:
    """Held-out E1 folds only. Geographic features move by cell; month harmonics move by row."""
    records = []
    for fold, (fitted, test) in fitted_by_fold.items():
        rng = np.random.RandomState(SEED + int(fold))
        for model_name in REGRESSORS:
            model = fitted[model_name]
            base_matrix = matrix(test, features)
            baseline = regression_metrics(test[TARGET], model.predict(base_matrix))["mae"]
            for feature in features:
                increases = []
                column = list(features).index(feature)
                for repeat in range(1, N_PERMUTATIONS + 1):
                    scrambled = base_matrix.copy()
                    scrambled[:, column] = permute_column(test, feature, rng)
                    score = regression_metrics(test[TARGET], model.predict(scrambled))["mae"]
                    increase = score - baseline
                    increases.append(increase)
                    records.append(
                        {
                            "experiment": experiment,
                            "model": model_name,
                            "feature": feature,
                            "fold": fold,
                            "repeat": repeat,
                            "summary": "",
                            "baseline_mae": baseline,
                            "permuted_mae": score,
                            "mae_increase": increase,
                        }
                    )
                records.append(
                    {
                        "experiment": experiment,
                        "model": model_name,
                        "feature": feature,
                        "fold": fold,
                        "repeat": "",
                        "summary": "fold_mean",
                        "baseline_mae": baseline,
                        "permuted_mae": "",
                        "mae_increase": float(np.mean(increases)),
                    }
                )
    detail = pd.DataFrame(records)
    summary_rows = []
    fold_means = detail[detail["summary"] == "fold_mean"]
    for (experiment_name, model, feature), part in fold_means.groupby(["experiment", "model", "feature"], sort=False):
        increases = part["mae_increase"].to_numpy(dtype=np.float64)
        summary_rows.append(
            {
                "experiment": experiment_name,
                "model": model,
                "feature": feature,
                "fold": "",
                "repeat": "",
                "summary": "across_folds_mean",
                "baseline_mae": "",
                "permuted_mae": "",
                "mae_increase": float(np.mean(increases)),
            }
        )
        summary_rows.append(
            {
                "experiment": experiment_name,
                "model": model,
                "feature": feature,
                "fold": "",
                "repeat": "",
                "summary": "across_folds_sample_sd",
                "baseline_mae": "",
                "permuted_mae": "",
                "mae_increase": sample_sd(increases),
            }
        )
    return pd.concat([detail, pd.DataFrame(summary_rows)], ignore_index=True)


def run_e6(complete: pd.DataFrame, split: pd.DataFrame, primary_metrics: pd.DataFrame) -> pd.DataFrame:
    """Same six E1 folds with elevation added. No permutation importance and no E2 refit."""
    e1 = split[split["role"] == "e1"]
    tables = []
    for fold in [str(number) for number in range(1, N_FOLDS + 1)]:
        test_ids = set(e1.loc[e1["fold"] == fold, "power_cell_id"])
        train_ids = set(e1.loc[e1["fold"] != fold, "power_cell_id"])
        train = complete[complete["power_cell_id"].isin(train_ids)]
        test = complete[complete["power_cell_id"].isin(test_ids)]
        fitted = fit_regressors(train, E6_FEATURES)
        predictors = matrix(test, E6_FEATURES)
        fold_tables = []
        for name in REGRESSORS:
            fold_tables.append(prediction_table(test, fitted[name].predict(predictors), name, "e6_elevation", fold))
        tables.append(pd.concat(fold_tables, ignore_index=True))
    predictions = pd.concat(tables, ignore_index=True)
    notes = "E6 adds api_geometry_elevation on the same E1 folds. It does not change the primary feature set or the E2 fit."
    metrics = metric_rows_from_predictions(predictions, "e6", notes)
    return elevation_comparison(primary_metrics, pd.DataFrame(metrics))


def elevation_comparison(primary_metrics: pd.DataFrame, elevation_metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "scope", "fold", "source"]
    left = primary_metrics[(primary_metrics["experiment"] == "e1") & (primary_metrics["model"].isin(REGRESSORS))]
    right = elevation_metrics[elevation_metrics["model"].isin(REGRESSORS)]
    merged = left.merge(right, on=keys, how="inner", suffixes=("_primary", "_elevation"))
    if merged.empty:
        raise RuntimeError("E6 could not be aligned with the primary E1 metrics.")
    rows = []
    for row in merged.itertuples(index=False):
        rows.append(
            {
                "model": row.model,
                "scope": row.scope,
                "fold": row.fold,
                "source": row.source,
                "mae_primary": row.mae_primary,
                "mse_primary": row.mse_primary,
                "rmse_primary": row.rmse_primary,
                "r2_primary": row.r2_primary,
                "mae_elevation": row.mae_elevation,
                "mse_elevation": row.mse_elevation,
                "rmse_elevation": row.rmse_elevation,
                "r2_elevation": row.r2_elevation,
                "mae_difference": float(row.mae_elevation) - float(row.mae_primary),
                "notes": "Difference is elevation minus primary. E6 does not replace the four-feature E2 model.",
            }
        )
    return pd.DataFrame(rows)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def draw_boundary(axis) -> None:
    if not BOUNDARY_PATH.exists():
        return
    from matplotlib.collections import LineCollection

    from collect_nasa_power_monthly import load_polygons

    polygons, _properties = load_polygons(BOUNDARY_PATH)
    segments = []
    for rings in polygons:
        for ring in rings:
            if len(ring) < 2:
                continue
            coords = np.asarray(ring, dtype=np.float64)
            segments.append(np.stack([coords[:-1], coords[1:]], axis=1))
    if segments:
        axis.add_collection(LineCollection(np.concatenate(segments, axis=0), colors="#4a4a4a", linewidths=0.4, zorder=1))


def cell_monthly_mae(predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    part = predictions[predictions["model"] == model].copy()
    part["abs_error"] = (part["y"] - part["yhat"]).abs()
    return part.groupby("power_cell_id", sort=False).agg(
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        mae=("abs_error", "mean"),
    )


def save_mae_map(path: Path, predictions: pd.DataFrame, model: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = cell_monthly_mae(predictions, model)
    figure = plt.figure(figsize=(8.4, 8.8))
    axis = figure.add_axes([0.10, 0.14, 0.74, 0.76])
    color_axis = figure.add_axes([0.86, 0.14, 0.03, 0.76])
    draw_boundary(axis)
    points = axis.scatter(cells["longitude"], cells["latitude"], c=cells["mae"], s=28, cmap="viridis", zorder=2)
    bar = figure.colorbar(points, cax=color_axis)
    bar.set_label("Monthly MAE (kWh/m²/day)")
    axis.set_title(title)
    axis.set_xlabel("Longitude (degrees east, WGS84)")
    axis.set_ylabel("Latitude (degrees north, WGS84)")
    axis.set_xlim(60.2, 78.0)
    axis.set_ylim(23.2, 37.6)
    axis.set_aspect("equal", adjustable="box")
    figure.text(0.10, 0.02, DISCLAIMER, fontsize=7)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_figures(e0_metrics, e1_predictions, e2_predictions, e4_predictions, importance) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for model, label in (
        ("linear_regression", "Linear regression (B2)"),
        ("decision_tree", "Decision tree"),
        ("random_forest", "Random forest"),
    ):
        map_e1 = FIGURE_DIR / f"map_e1_oof_mae_{model}.png"
        map_e2 = FIGURE_DIR / f"map_e2_mae_{model}.png"
        save_mae_map(map_e1, e1_predictions, model, f"E1 out-of-fold monthly MAE\n{label}. Native 1° cells, not 5 km irradiance.")
        save_mae_map(map_e2, e2_predictions, model, f"E2 holdout monthly MAE\n{label}. Native 1° cells, not 5 km irradiance.")
        written.extend([map_e1.name, map_e2.name])

        part = e2_predictions[e2_predictions["model"] == model]
        figure = plt.figure(figsize=(6.4, 6.2))
        axis = figure.add_axes([0.14, 0.14, 0.78, 0.76])
        colors = {"south": "#d73027", "central": "#fee090", "north": "#4575b4"}
        for band, color in colors.items():
            band_part = part[part["latitude_band"] == band]
            axis.scatter(band_part["y"], band_part["yhat"], s=8, alpha=0.25, c=color, linewidths=0, label=band)
        limits = [float(min(part["y"].min(), part["yhat"].min())), float(max(part["y"].max(), part["yhat"].max()))]
        axis.plot(limits, limits, color="#333333", linewidth=0.8)
        axis.set_xlabel("Observed monthly mean (kWh/m²/day)")
        axis.set_ylabel("Predicted monthly mean (kWh/m²/day)")
        axis.set_title(f"E2 predicted versus observed\n{label}")
        axis.legend(title="Latitude band", fontsize=8)
        figure.text(0.14, 0.02, DISCLAIMER, fontsize=7)
        figure.savefig(FIGURE_DIR / f"e2_predicted_vs_actual_{model}.png", dpi=140)
        plt.close(figure)
        written.append(f"e2_predicted_vs_actual_{model}.png")

        residual = part["y"].to_numpy(dtype=np.float64) - part["yhat"].to_numpy(dtype=np.float64)
        figure = plt.figure(figsize=(7.2, 4.6))
        axis = figure.add_axes([0.12, 0.16, 0.82, 0.72])
        by_year = part.assign(residual=residual).groupby("year")["residual"].mean()
        axis.plot(by_year.index, by_year.values, color="#b2182b")
        axis.axvline(2001, color="#2166ac", linestyle="--", label="2001 archive join")
        axis.set_xlabel("Year")
        axis.set_ylabel("Mean residual (kWh/m²/day)")
        axis.set_title(f"E2 residual versus year\n{label}. Combined period-and-archive structure, not climate.")
        axis.legend(fontsize=8)
        figure.savefig(FIGURE_DIR / f"e2_residual_vs_year_{model}.png", dpi=140)
        plt.close(figure)
        written.append(f"e2_residual_vs_year_{model}.png")

        figure = plt.figure(figsize=(7.2, 4.6))
        axis = figure.add_axes([0.12, 0.16, 0.82, 0.72])
        month_frame = part.assign(residual=residual)
        axis.boxplot(
            [month_frame.loc[month_frame["month"] == month, "residual"].to_numpy() for month in range(1, 13)],
            tick_labels=list(range(1, 13)),
        )
        axis.set_xlabel("Month")
        axis.set_ylabel("Residual (kWh/m²/day)")
        axis.set_title(f"E2 residual versus month\n{label}")
        figure.savefig(FIGURE_DIR / f"e2_residual_vs_month_{model}.png", dpi=140)
        plt.close(figure)
        written.append(f"e2_residual_vs_month_{model}.png")

        figure = plt.figure(figsize=(7.2, 4.6))
        axis = figure.add_axes([0.12, 0.16, 0.82, 0.72])
        for source, color in (("SRB", "#762a83"), ("SYN1DEG", "#1b7837")):
            source_residual = residual[part["sources"].to_numpy() == source]
            axis.hist(source_residual, bins=40, alpha=0.45, color=color, label=source)
        axis.set_xlabel("Residual (kWh/m²/day)")
        axis.set_ylabel("E2 monthly rows")
        axis.set_title(f"E2 residuals by source label\n{label}")
        axis.legend(fontsize=8)
        figure.savefig(FIGURE_DIR / f"e2_residual_hist_source_{model}.png", dpi=140)
        plt.close(figure)
        written.append(f"e2_residual_hist_source_{model}.png")

    first_cell = e2_predictions["power_cell_id"].iloc[0]
    lag_part = e2_predictions[(e2_predictions["model"] == "linear_regression") & (e2_predictions["power_cell_id"] == first_cell)].sort_values(["year", "month"])
    lag_residual = lag_part["y"].to_numpy(dtype=np.float64) - lag_part["yhat"].to_numpy(dtype=np.float64)
    figure = plt.figure(figsize=(6.2, 6.0))
    axis = figure.add_axes([0.14, 0.14, 0.78, 0.76])
    axis.scatter(lag_residual[:-1], lag_residual[1:], s=12, c="#b2182b", linewidths=0)
    axis.set_xlabel("Residual at month t-1")
    axis.set_ylabel("Residual at month t")
    axis.set_title(f"E2 residual lag, one held-out cell\n{first_cell}, linear regression")
    figure.savefig(FIGURE_DIR / "e2_residual_lag_one_cell.png", dpi=140)
    plt.close(figure)
    written.append("e2_residual_lag_one_cell.png")

    summary = importance[(importance["experiment"] == "e1") & (importance["summary"] == "across_folds_mean")]
    spread = importance[(importance["experiment"] == "e1") & (importance["summary"] == "across_folds_sample_sd")]
    figure = plt.figure(figsize=(8.0, 4.8))
    axis = figure.add_axes([0.28, 0.14, 0.66, 0.76])
    labels = []
    centers = []
    errors = []
    for row in summary.itertuples(index=False):
        match = spread[(spread["model"] == row.model) & (spread["feature"] == row.feature)]
        labels.append(f"{row.model}\n{row.feature}")
        centers.append(float(row.mae_increase))
        errors.append(float(match["mae_increase"].iloc[0]))
    axis.barh(labels, centers, xerr=errors, color="#762a83")
    axis.set_xlabel("MAE increase when permuted (kWh/m²/day)")
    axis.set_title("E1 permutation importance\nModel reliance on held-out folds, not causation")
    figure.savefig(FIGURE_DIR / "e1_permutation_importance.png", dpi=140)
    plt.close(figure)
    written.append("e1_permutation_importance.png")

    figure = plt.figure(figsize=(6.2, 4.4))
    axis = figure.add_axes([0.16, 0.16, 0.76, 0.72])
    axis.bar(
        ["E0 row split", "E1 grouped cells"],
        [pooled_value(e0_metrics, "e0", "random_forest", "mae"), pooled_value(e0_metrics, "e1", "random_forest", "mae")],
        color=["#b2182b", "#2166ac"],
    )
    axis.set_ylabel("Random forest monthly MAE (kWh/m²/day)")
    axis.set_title("Leakage control versus grouped cells\nE0 is not the generalization result")
    figure.savefig(FIGURE_DIR / "e0_vs_e1_random_forest_mae.png", dpi=140)
    plt.close(figure)
    written.append("e0_vs_e1_random_forest_mae.png")
    _ = e4_predictions
    return written


def pooled_value(metrics: pd.DataFrame, experiment: str, model: str, metric: str, subset: str = "") -> float:
    query = (
        (metrics["experiment"] == experiment)
        & (metrics["model"] == model)
        & (metrics["scope"] == "pooled")
        & (metrics["source"].astype(str).isin(["", "nan"]))
    )
    if subset:
        query = query & (metrics["subset"] == subset)
    else:
        query = query & (metrics["subset"].astype(str).isin(["", "nan"]))
    rows = metrics.loc[query]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one pooled row for {experiment} / {model} / {subset}, found {len(rows)}.")
    return float(rows.iloc[0][metric])


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    align = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, align]
    for row in frame.itertuples(index=False):
        values = []
        for column in columns:
            value = getattr(row, column)
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def blank_label(series: pd.Series) -> pd.Series:
    return series.astype(str).isin(["", "nan"])


def write_report(split, monthly_metrics, cell_metrics, importance, elevation_metrics, fingerprints, versions) -> None:
    metric_columns = ["model", "scope", "fold", "n_rows", "n_cells", "mae", "mse", "rmse", "r2"]

    def mae(experiment, model, subset=""):
        return pooled_value(monthly_metrics, experiment, model, "mae", subset)

    def monthly_view(experiment: str, scopes: tuple[str, ...], subset: str = ""):
        view = monthly_metrics[monthly_metrics["experiment"] == experiment]
        view = view[view["scope"].isin(scopes) & blank_label(view["source"])]
        if subset:
            view = view[view["subset"] == subset]
        else:
            view = view[blank_label(view["subset"])]
        if view.empty:
            raise RuntimeError(f"Report table is empty for {experiment} / {subset} / {scopes}.")
        return view[metric_columns]

    def cell_view(experiment: str):
        view = cell_metrics[cell_metrics["experiment"] == experiment]
        if view.empty:
            raise RuntimeError(f"Cell-mean table is empty for {experiment}.")
        return view[["model", "n_cells", "mae", "mse", "rmse", "r2"]]

    e1_order = monthly_view("e1", ("pooled",))
    best = e1_order.sort_values("mae", kind="mergesort").iloc[0]
    lines = [
        "# ML results (Phase 10B)",
        "",
        DISCLAIMER,
        "",
        "The regressors predict native 1° monthly `ALLSKY_SFC_SW_DWN`. They do not predict MCDA suitability and they were not fit on 5 km candidate rows.",
        "",
        "## Environment and data",
        "",
        (
            f"Python runtime packages: numpy {versions['numpy']}, pandas {versions['pandas']}, "
            f"matplotlib {versions['matplotlib']}, scikit-learn {versions['sklearn']}. "
            f"Random state {SEED}. Primary features: {', '.join(PRIMARY_FEATURES)}. Raw month is not a feature."
        ),
        "",
        f"Monthly rows {EXPECTED_MONTHLY_ROWS}. Cells {EXPECTED_CELLS}. Complete years 1984–2025: {EXPECTED_COMPLETE_ROWS} rows. 2026 January–July: {EXPECTED_PARTIAL_ROWS} rows, excluded from primary fitting.",
        "",
        f"Source fingerprints: monthly MD5 {fingerprints['monthly']['md5']}; inventory MD5 {fingerprints['inventory']['md5']}.",
        "",
        "## Split",
        "",
        "Cell ids were sorted, then permuted with `numpy.random.RandomState(42)`. The first 18 are the locked E2 holdout. The remaining 66 form six consecutive folds of 11.",
        "",
        f"E1 cells {int((split['role'] == 'e1').sum())}. E2 cells {int((split['role'] == 'e2').sum())}.",
        "",
        "E1 band counts: "
        + ", ".join(
            f"{band} {int((part['latitude_band'] == band).sum())}"
            for band, part in (("south", split[split['role'] == 'e1']), ("central", split[split['role'] == 'e1']), ("north", split[split['role'] == 'e1']))
        )
        + ".",
        "",
        "E2 band counts: "
        + ", ".join(
            f"{band} {int((split.loc[split['role'] == 'e2', 'latitude_band'] == band).sum())}"
            for band in ("south", "central", "north")
        )
        + ".",
        "",
        "## Model settings",
        "",
        "Linear regression has no regularisation and implements B2. Decision tree: `max_depth=8`, `min_samples_leaf=20`, `random_state=42`. Random forest: `n_estimators=200`, `max_depth=None`, `min_samples_leaf=5`, `random_state=42`, `n_jobs=1`. No search was run.",
        "",
        "B0 is the training-set mean. B1 is the training-set mean by calendar month. B3, used only in E4, is the training mean by cell and month. B4, used only in E4, is the observed previous month. January of the first E4 test year uses December of the last training year for that cell.",
        "",
        "## E0 leakage control",
        "",
        f"Random forest monthly MAE on the 80/20 row split of the 66 cells: {mae('e0', 'random_forest'):.4f}. E1 pooled monthly MAE for the same model: {mae('e1', 'random_forest'):.4f}. E0 is not the generalization result.",
        "",
        "## E1 grouped cells",
        "",
        "Headline monthly metrics are the six fold scores, their mean and sample standard deviation, and the pooled out-of-fold score. Neighbours of a test cell may remain in training.",
        "",
        markdown_table(
            monthly_view("e1", ("fold", "fold_mean", "fold_sample_sd", "pooled")),
            metric_columns,
        ),
        "",
        f"On E1 pooled monthly MAE, the lowest value is {float(best['mae']):.4f} for `{best['model']}`. That comparison uses E1 only. E2 was not used to select or rank a model.",
        "",
        f"Decision tree minus B1: {mae('e1', 'decision_tree') - mae('e1', 'b1_month_climatology'):.4f} kWh/m²/day. Random forest minus B1: {mae('e1', 'random_forest') - mae('e1', 'b1_month_climatology'):.4f}. Random forest minus linear/B2: {mae('e1', 'random_forest') - mae('e1', 'linear_regression'):.4f}. A gap near 0.01 is not a practical win against a seasonal amplitude of about 3.7.",
        "",
        "E1 cell-mean diagnostic. Each pair averages the same complete-year out-of-fold months. These 66 pairs are not new solar measurements.",
        "",
        markdown_table(cell_view("e1"), ["model", "n_cells", "mae", "mse", "rmse", "r2"]),
        "",
        "## E2 locked holdout",
        "",
        "Scored once with the four primary features. This table is not a model ranking. E3 and E6 did not change this fit.",
        "",
        "E2 monthly metrics:",
        "",
        markdown_table(monthly_view("e2", ("pooled",)), metric_columns),
        "",
        "E2 cell-mean diagnostic (18 pairs):",
        "",
        markdown_table(cell_view("e2"), ["model", "n_cells", "mae", "mse", "rmse", "r2"]),
        "",
        "## E3 regional stress test",
        "",
        "E3 did not select features, settings, or the E2 result.",
        "",
        "### South holdout: outer-band spatial extrapolation",
        "",
        markdown_table(monthly_view("e3_south", ("pooled",)), metric_columns),
        "",
        markdown_table(cell_view("e3_south"), ["model", "n_cells", "mae", "mse", "rmse", "r2"]),
        "",
        "### Central holdout: interpolation across an omitted interior band",
        "",
        "This rotation is not strict extrapolation. Training cells remain on both sides of the held-out band.",
        "",
        markdown_table(monthly_view("e3_central", ("pooled",)), metric_columns),
        "",
        markdown_table(cell_view("e3_central"), ["model", "n_cells", "mae", "mse", "rmse", "r2"]),
        "",
        "### North holdout: outer-band spatial extrapolation",
        "",
        markdown_table(monthly_view("e3_north", ("pooled",)), metric_columns),
        "",
        markdown_table(cell_view("e3_north"), ["model", "n_cells", "mae", "mse", "rmse", "r2"]),
        "",
        "## E4 chronological diagnostics",
        "",
        "### Cut 1, train 1984–2000 and test 2001–2025",
        "",
        "Combined archive-and-period transfer. A change in error is not attributed to the SRB/SYN1DEG join alone and is not a climate-change estimate. B3 and B4 are included.",
        "",
        markdown_table(monthly_view("e4_cut1", ("pooled",)), metric_columns),
        "",
        "### Cut 2, train 1984–2015 and test 2016–2025",
        "",
        "Period transfer. The test window is SYN1DEG and the training window mixes archives. B3 and B4 are included. January 2016 uses the observed December 2015 value for B4.",
        "",
        markdown_table(monthly_view("e4_cut2", ("pooled",)), metric_columns),
        "",
        "## E5 January–July 2026",
        "",
        "The models fitted for E2, trained on the 66 cells and complete years 1984–2025, are scored without refitting. Results are not annualized and are not used to choose a model. The 66-cell and 18-cell subsets are separate.",
        "",
        "### 2026 January–July, 66 E1 cells",
        "",
        "These cells were in the E2 training locations. The 2026 months were not in the training rows.",
        "",
        markdown_table(monthly_view("e5_2026_jan_jul", ("pooled",), "e1_66"), metric_columns),
        "",
        "### 2026 January–July, 18 E2 cells",
        "",
        "These cells were not in the E2 training fit.",
        "",
        markdown_table(monthly_view("e5_2026_jan_jul", ("pooled",), "e2_18"), metric_columns),
        "",
        "### January–July 2016–2025 comparison, 66 E1 cells",
        "",
        "Same calendar months as the 2026 diagnostic. For these 66 cells the months fall inside the E2 training years, so this block is an in-sample comparison, not a holdout.",
        "",
        markdown_table(monthly_view("e5_2016_2025_jan_jul", ("pooled",), "e1_66"), metric_columns),
        "",
        "### January–July 2016–2025 comparison, 18 E2 cells",
        "",
        markdown_table(monthly_view("e5_2016_2025_jan_jul", ("pooled",), "e2_18"), metric_columns),
        "",
        "## E6 elevation",
        "",
        "Elevation is not in the primary feature set. The difference is the elevation-model score minus the primary four-feature score on the same E1 folds. This comparison does not change E2.",
        "",
    ]
    e6_view = elevation_metrics[elevation_metrics["scope"].isin(("fold", "fold_mean", "fold_sample_sd", "pooled")) & blank_label(elevation_metrics["source"])]
    if e6_view.empty:
        raise RuntimeError("E6 comparison table is empty.")
    lines.append(
        markdown_table(
            e6_view[
                [
                    "model",
                    "scope",
                    "fold",
                    "mae_primary",
                    "mae_elevation",
                    "mae_difference",
                    "rmse_primary",
                    "rmse_elevation",
                    "r2_primary",
                    "r2_elevation",
                ]
            ],
            [
                "model",
                "scope",
                "fold",
                "mae_primary",
                "mae_elevation",
                "mae_difference",
                "rmse_primary",
                "rmse_elevation",
                "r2_primary",
                "r2_elevation",
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Permutation importance",
            "",
            "The required importance experiment is E1 only. It is the increase in held-out E1 MAE after 10 permutations. Latitude and longitude are permuted at `power_cell_id` level. `month_sin` and `month_cos` are permuted by row. E6 does not add a second importance run. This is model reliance under E1, not a physical cause. Correlated latitude and longitude can move importance between those two columns.",
            "",
        ]
    )
    importance_mean = importance[(importance["experiment"] == "e1") & (importance["summary"] == "across_folds_mean")]
    importance_sd = importance[(importance["experiment"] == "e1") & (importance["summary"] == "across_folds_sample_sd")]
    if importance_mean.empty or importance_sd.empty:
        raise RuntimeError("E1 permutation summary is missing from the report inputs.")
    if set(importance["experiment"].unique()) != {"e1"}:
        raise RuntimeError("Permutation importance passed to the report is not limited to E1.")
    importance_table = importance_mean.merge(
        importance_sd[["model", "feature", "mae_increase"]],
        on=["model", "feature"],
        suffixes=("_mean", "_sample_sd"),
    )
    lines.append(
        markdown_table(
            importance_table[["model", "feature", "mae_increase_mean", "mae_increase_sample_sd"]],
            ["model", "feature", "mae_increase_mean", "mae_increase_sample_sd"],
        )
    )
    lines.extend(
        [
            "",
            "## Limits",
            "",
            "There are 84 native POWER cells, not 42,924 independent sites. Grouped folds can still train on a neighbour of a test cell. SRB and SYN1DEG are different archives. No meteorological predictor is in the feature set, so a monsoon-year anomaly remains in the residual. High monthly R² can mean the model learned the seasonal cycle.",
            "",
            "Outputs: `outputs/ml/`.",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def package_versions() -> dict:
    import matplotlib
    import sklearn

    return {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "sklearn": sklearn.__version__,
    }


def main() -> None:
    fingerprints = {"monthly": file_fingerprint(MONTHLY_PATH), "inventory": file_fingerprint(INVENTORY_PATH)}
    frame = load_modeling_frame()
    split = assign_cell_split(frame)
    assert_cell_split(split, frame)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "split_e1_e2.csv", split)

    complete = frame[frame["year"] <= COMPLETE_YEAR_MAX].copy()
    partial = frame[frame["year"] == PARTIAL_YEAR].copy()
    e1_ids = set(split.loc[split["role"] == "e1", "power_cell_id"])
    e2_ids = set(split.loc[split["role"] == "e2", "power_cell_id"])

    e0_metrics = run_e0(complete, e1_ids, e2_ids)
    e1_metrics, e1_cells, e1_predictions, e1_folds = run_e1(complete, split)
    e1_importance = permutation_importance(e1_folds, PRIMARY_FEATURES, "e1")
    e2_metrics, e2_cells, e2_predictions, e2_fitted, e2_train = run_e2(complete, split)
    e5_metrics = run_e5(partial, complete, e2_fitted, e2_train, split)
    e3_metrics, e3_cells = run_e3(complete)
    e4_metrics = run_e4(complete)
    elevation_metrics = run_e6(complete, split, pd.DataFrame(e1_metrics))

    monthly_metrics = pd.DataFrame(e0_metrics + e1_metrics + e2_metrics + e3_metrics + e4_metrics + e5_metrics)
    cell_metrics = pd.DataFrame(e1_cells + e2_cells + e3_cells)
    importance = e1_importance
    versions = package_versions()
    monthly_metrics["sklearn_version"] = versions["sklearn"]

    write_csv(OUT_DIR / "metrics_monthly.csv", monthly_metrics)
    write_csv(OUT_DIR / "metrics_cell_mean.csv", cell_metrics)
    write_csv(OUT_DIR / "predictions_e1_oof.csv", e1_predictions)
    write_csv(OUT_DIR / "predictions_e2.csv", e2_predictions)
    write_csv(OUT_DIR / "permutation_importance_e1.csv", importance)
    write_csv(OUT_DIR / "metrics_e6_elevation.csv", elevation_metrics)
    save_figures(monthly_metrics, e1_predictions, e2_predictions, None, importance)
    write_report(split, monthly_metrics, cell_metrics, importance, elevation_metrics, fingerprints, versions)

    if file_fingerprint(MONTHLY_PATH) != fingerprints["monthly"] or file_fingerprint(INVENTORY_PATH) != fingerprints["inventory"]:
        raise RuntimeError("A source CSV changed during the ML run.")
    print(f"Wrote ML outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
