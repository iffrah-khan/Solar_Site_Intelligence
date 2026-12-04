"""Solar-resource screening dashboard.

Screening calculations live in site_screening.py. This file displays them and
the saved ML result tables. It does not retrain models.

Run from the project root:

    .venv\\Scripts\\python.exe -m streamlit run src\\solar_site\\dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from solar_site.dashboard_data import (
    LANDCOVER_LABELS,
    audit_summary,
    candidate_count,
    candidate_frame,
    category_summary,
    filter_candidates,
    landcover_table,
    power_squares,
    sensitivity_figures,
)
from solar_site.dashboard_maps import pakistan_deck, selected_property
from solar_site.dashboard_story import STAGES, evaluation_panel
from solar_site.dashboard_theme import (
    EARTH,
    FOREST,
    MUTED,
    OCHRE,
    OLIVE,
    PAPER,
    SAGE,
    SAND,
    TERRACOTTA,
    TEXT,
    hero,
    inject,
    legend,
    render_cover,
    style_axes,
)
from solar_site.site_screening import ROOT, ScreeningError, ScreeningIndex

MAP_PATH = ROOT / "outputs" / "eda" / "01_cell_mean_map.png"
ML_DIR = ROOT / "outputs" / "ml"
SEASON_ORDER = ("winter", "spring", "summer", "autumn")
IRRADIANCE_UNIT = "kWh/m²/day"
REGRESSOR_ORDER = ("linear_regression", "decision_tree", "random_forest")
SPATIAL_MODEL_ORDER = ("b0_global_mean", "b1_month_climatology") + REGRESSOR_ORDER
CHRONO_MODEL_ORDER = SPATIAL_MODEL_ORDER + ("b3_cell_month_climatology", "b4_persistence")
FEATURE_ORDER = ("latitude", "longitude", "month_sin", "month_cos")
MODEL_LABELS = {
    "b0_global_mean": "B0 global mean",
    "b1_month_climatology": "B1 month climatology",
    "linear_regression": "Linear regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "b3_cell_month_climatology": "B3 cell-month climatology",
    "b4_persistence": "B4 persistence",
}
E3_ROTATIONS = (
    ("e3_south", "South holdout: outer-band spatial extrapolation"),
    ("e3_central", "Central holdout: interpolation across an omitted interior band, not strict extrapolation"),
    ("e3_north", "North holdout: outer-band spatial extrapolation"),
)


@st.cache_resource
def get_index() -> ScreeningIndex:
    return ScreeningIndex.load()


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _season_chart(profiles: list[dict], labels: list[str]):
    figure, axis = plt.subplots(figsize=(7.2, 3.4))
    seasons = SEASON_ORDER
    width = 0.36 if len(profiles) > 1 else 0.55
    colors = (EARTH, FOREST)
    for index, (profile, label) in enumerate(zip(profiles, labels)):
        lookup = {row["season"]: row["mean"] for row in profile["seasonal_means"]}
        values = [lookup[name] for name in seasons]
        positions = [step + (index - (len(profiles) - 1) / 2) * width for step in range(len(seasons))]
        axis.bar(positions, values, width=width, color=colors[index % len(colors)], label=label)
    axis.set_xticks(range(len(seasons)), [name.capitalize() for name in seasons])
    axis.set_ylabel(profiles[0]["units"])
    axis.set_xlabel("Season")
    axis.set_title("Complete-season mean irradiance")
    axis.set_ylim(0, max(row["mean"] for profile in profiles for row in profile["seasonal_means"]) + 1)
    if len(profiles) > 1:
        axis.legend(frameon=False)
    style_axes(figure, axis)
    figure.tight_layout()
    return figure


def _month_chart(profile: dict):
    figure, axis = plt.subplots(figsize=(7.2, 3.4))
    names = [row["month_name"][:3] for row in profile["monthly_means"]]
    values = [row["mean"] for row in profile["monthly_means"]]
    axis.plot(names, values, color=EARTH, marker="o")
    axis.set_ylabel(profile["units"])
    axis.set_xlabel("Calendar month, complete years only")
    axis.set_title(f"Monthly mean at {profile['power_cell_id']}")
    axis.set_ylim(0, max(values) + 1.5)
    style_axes(figure, axis)
    figure.tight_layout()
    return figure


def _show_profile(profile: dict) -> None:
    left, right = st.columns(2)
    left.metric("Complete-year mean", _fmt(profile["mean_complete_years"]))
    right.metric(
        "Solar-resource rank",
        f"{profile['rank']} of {profile['cell_count']}",
        help="Rank 1 has the highest complete-year mean. This is not a suitability score.",
    )
    st.caption(
        f"{profile['latitude']}°N, {profile['longitude']}°E · {profile['latitude_band']} latitude band · "
        f"{profile['units']}"
    )
    variability, partial = st.columns(2)
    variability.metric(
        "Year-to-year variability",
        _fmt(profile["interannual_coefficient_of_variation"], 3),
        help=profile.get("variability_formula", ""),
    )
    partial.metric(
        "Jan–Jul 2026 mean",
        _fmt(profile["mean_partial_2026_jan_jul"]),
        help="Seven months only. Not used in the rank.",
    )
    chart_left, chart_right = st.columns(2)
    with chart_left:
        figure = _season_chart([profile], [profile["power_cell_id"]])
        st.pyplot(figure)
        plt.close(figure)
    with chart_right:
        figure = _month_chart(profile)
        st.pyplot(figure)
        plt.close(figure)


def missing_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> list[str]:
    return [name for name in columns if name not in frame.columns]


def _is_blank(series: pd.Series) -> pd.Series:
    return series.isna() | series.astype(str).str.strip().isin(["", "nan", "None"])


def _fmt_metric(value: float) -> str:
    return f"{float(value):.4f}"


@st.cache_data(show_spinner=False)
def _read_ml_csv(path_str: str, modified_ns: int, usecols: tuple[str, ...] | None) -> pd.DataFrame:
    del modified_ns
    return pd.read_csv(path_str, usecols=list(usecols) if usecols else None)


def load_ml_frame(filename: str, usecols: tuple[str, ...] | None = None) -> pd.DataFrame | None:
    """Read one saved ML table. Missing files stay missing; nothing is recomputed."""
    path = ML_DIR / filename
    if not path.is_file():
        return None
    return _read_ml_csv(str(path.resolve()), path.stat().st_mtime_ns, usecols)


def select_monthly_metrics(
    frame: pd.DataFrame,
    experiment: str,
    *,
    scope: str = "pooled",
    subset: str | None = None,
    models: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Pooled or fold rows with a blank source label. Subset is matched exactly when given."""
    view = frame[(frame["experiment"] == experiment) & (frame["scope"] == scope)].copy()
    view = view[_is_blank(view["source"])]
    if subset is None:
        view = view[_is_blank(view["subset"])]
    else:
        view = view[view["subset"] == subset]
    if models is not None:
        order = {name: index for index, name in enumerate(models)}
        view = view[view["model"].isin(models)].copy()
        view["_order"] = view["model"].map(order)
        view = view.sort_values("_order", kind="mergesort").drop(columns="_order")
    return view.reset_index(drop=True)


def metric_display_rows(view: pd.DataFrame) -> list[dict]:
    rows = []
    for record in view.itertuples(index=False):
        cells = "" if pd.isna(record.n_cells) else int(record.n_cells)
        rows.append(
            {
                "Model": MODEL_LABELS.get(record.model, str(record.model)),
                "Rows": int(record.n_rows),
                "Cells": cells,
                "MAE": _fmt_metric(record.mae),
                "RMSE": _fmt_metric(record.rmse),
                "R²": _fmt_metric(record.r2),
            }
        )
    return rows


def split_summary(frame: pd.DataFrame) -> dict:
    e1 = frame[frame["role"] == "e1"]
    e2 = frame[frame["role"] == "e2"]
    sizes = [int(size) for size in e1.groupby("fold", dropna=True).size().tolist()]
    return {
        "e1_cells": int(len(e1)),
        "e2_cells": int(len(e2)),
        "n_folds": int(e1["fold"].nunique(dropna=True)),
        "fold_sizes": sizes,
    }


def model_mae(view: pd.DataFrame, model: str) -> float | None:
    matched = view.loc[view["model"] == model, "mae"]
    if matched.empty:
        return None
    return float(matched.iloc[0])


def _forest_lowest_in_every_rotation(monthly: pd.DataFrame) -> bool:
    for experiment, _title in E3_ROTATIONS:
        view = select_monthly_metrics(monthly, experiment, models=SPATIAL_MODEL_ORDER)
        if view.empty or "random_forest" not in set(view["model"]):
            return False
        maes = view.set_index("model")["mae"].astype(float)
        if float(maes["random_forest"]) > float(maes.min()):
            return False
    return True


def north_has_highest_mae(monthly: pd.DataFrame) -> bool:
    """True when every shared model's North monthly MAE is above South and Central."""
    by_rotation = {}
    for experiment, _title in E3_ROTATIONS:
        view = select_monthly_metrics(monthly, experiment, models=SPATIAL_MODEL_ORDER)
        if view.empty:
            return False
        by_rotation[experiment] = view.set_index("model")["mae"]
    models = set(by_rotation["e3_south"].index) & set(by_rotation["e3_central"].index) & set(by_rotation["e3_north"].index)
    if not models:
        return False
    return all(
        float(by_rotation["e3_north"][model]) > float(by_rotation["e3_south"][model])
        and float(by_rotation["e3_north"][model]) > float(by_rotation["e3_central"][model])
        for model in models
    )


def select_e6_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    view = frame[(frame["scope"] == "pooled") & _is_blank(frame["source"])].copy()
    order = {name: index for index, name in enumerate(REGRESSOR_ORDER)}
    view = view[view["model"].isin(REGRESSOR_ORDER)].copy()
    view["_order"] = view["model"].map(order)
    return view.sort_values("_order", kind="mergesort").drop(columns="_order").reset_index(drop=True)


def select_importance_summary(frame: pd.DataFrame) -> pd.DataFrame:
    mean = frame[(frame["experiment"] == "e1") & (frame["summary"] == "across_folds_mean")][
        ["model", "feature", "mae_increase"]
    ].rename(columns={"mae_increase": "mae_increase_mean"})
    deviation = frame[(frame["experiment"] == "e1") & (frame["summary"] == "across_folds_sample_sd")][
        ["model", "feature", "mae_increase"]
    ].rename(columns={"mae_increase": "mae_increase_sample_sd"})
    merged = mean.merge(deviation, on=["model", "feature"], how="inner")
    model_order = {name: index for index, name in enumerate(REGRESSOR_ORDER)}
    feature_order = {name: index for index, name in enumerate(FEATURE_ORDER)}
    merged["_model"] = merged["model"].map(model_order)
    merged["_feature"] = merged["feature"].map(feature_order)
    return merged.sort_values(["_model", "_feature"], kind="mergesort").drop(columns=["_model", "_feature"]).reset_index(drop=True)


def _warn_missing(filename: str) -> None:
    st.warning(f"`outputs/ml/{filename}` was not found. This section is omitted until that saved file is present.")


def _warn_columns(filename: str, columns: list[str]) -> None:
    st.warning(
        f"`outputs/ml/{filename}` is missing columns: {', '.join(columns)}. This section was not drawn from that file."
    )


def _show_metric_cards(view: pd.DataFrame, model: str, prefix: str) -> None:
    matched = view.loc[view["model"] == model]
    if matched.empty:
        st.warning(f"No `{model}` row is available for {prefix}.")
        return
    record = matched.iloc[0]
    mae, rmse, r2 = st.columns(3)
    mae.metric(f"{prefix} MAE", _fmt_metric(record["mae"]), help=IRRADIANCE_UNIT)
    rmse.metric(f"{prefix} RMSE", _fmt_metric(record["rmse"]), help=IRRADIANCE_UNIT)
    r2.metric(f"{prefix} R²", _fmt_metric(record["r2"]))


def _show_metric_table(view: pd.DataFrame, empty_message: str) -> None:
    if view.empty:
        st.warning(empty_message)
        return
    st.dataframe(metric_display_rows(view), hide_index=True, width="stretch")


def _ml_intro() -> None:
    st.subheader("What the model predicts")
    st.write(
        "The target is NASA POWER monthly `ALLSKY_SFC_SW_DWN` irradiance, in kWh/m²/day. "
        "The dataset has 84 native POWER cells and monthly observations from January 1984 to July 2026. "
        "Primary features are latitude, longitude, `month_sin`, and `month_cos`. "
        "The primary model is a Random Forest regressor."
    )
    st.write(
        "The task is to estimate monthly irradiance at spatially held-out locations. "
        "It is not a forecast of future years, and it is not an MCDA suitability score. "
        "Scores stay at the native POWER cell resolution. The 5 km candidate cells are not independent irradiance observations."
    )


def _ml_performance(monthly: pd.DataFrame, split: pd.DataFrame | None) -> None:
    st.subheader("Main model performance")
    e1 = select_monthly_metrics(monthly, "e1", scope="pooled", models=SPATIAL_MODEL_ORDER)
    e1_sd = select_monthly_metrics(monthly, "e1", scope="fold_sample_sd", models=REGRESSOR_ORDER)
    e2 = select_monthly_metrics(monthly, "e2", scope="pooled", models=SPATIAL_MODEL_ORDER)
    e2_cells = "The locked E2 cells"
    fold_clause = "Grouped cross-validation holds out whole `power_cell_id` values."
    if split is not None and not missing_columns(split, ("role", "fold")):
        counts = split_summary(split)
        e2_cells = f"The {counts['e2_cells']} locked E2 cells"
        if counts["fold_sizes"] and len(set(counts["fold_sizes"])) == 1:
            fold_clause = (
                f"{counts['n_folds']}-fold grouped cross-validation. "
                f"Each fold holds out {counts['fold_sizes'][0]} of the {counts['e1_cells']} E1 cells."
            )
        else:
            sizes = ", ".join(str(size) for size in counts["fold_sizes"])
            fold_clause = f"{counts['n_folds']} grouped folds with sizes {sizes}."
    st.markdown("**E1, grouped by `power_cell_id`**")
    st.caption(
        f"{fold_clause} Neighbours of a test cell may remain in training. "
        "E1 is the model comparison. E2 stayed a separate spatial holdout and was not used to rank models."
    )
    _show_metric_cards(e1, "random_forest", "Random Forest, E1 pooled")
    st.caption(
        "Random Forest is identified here because it is the primary model. "
        "The table includes the seasonal baselines and the other regressors. "
        "On E1 pooled monthly MAE it is the lowest of these rows; that statement is E1 only."
    )
    _show_metric_table(e1, "E1 pooled monthly metrics are not in the saved file.")
    forest_sd = e1_sd.loc[e1_sd["model"] == "random_forest", "mae"]
    if not forest_sd.empty:
        st.caption(
            "Random Forest sample standard deviation of the six fold MAEs: "
            f"{_fmt_metric(forest_sd.iloc[0])} {IRRADIANCE_UNIT}."
        )
    st.markdown("**E2, locked spatial holdout**")
    st.caption(f"{e2_cells} were scored once. These figures were not used to choose the model or the features.")
    _show_metric_cards(e2, "random_forest", "Random Forest, E2")
    _show_metric_table(e2, "E2 pooled monthly metrics are not in the saved file.")


def _ml_regional(monthly: pd.DataFrame) -> None:
    st.subheader("Regional transfer evaluation — E3")
    st.caption(
        "South and North are outer-band spatial extrapolation tests. "
        "Central is interpolation across an omitted interior band, not strict extrapolation. "
        "E3 did not influence feature selection, model selection, hyperparameters, or E2."
    )
    if north_has_highest_mae(monthly):
        st.caption(
            "North is the weakest regional transfer result: every model in these tables has a higher pooled monthly MAE there than in the South or Central holdout."
        )
    for experiment, title in E3_ROTATIONS:
        st.markdown(f"**{title}**")
        view = select_monthly_metrics(monthly, experiment, models=SPATIAL_MODEL_ORDER)
        _show_metric_table(view, f"No pooled rows for {experiment}.")
    if not _forest_lowest_in_every_rotation(monthly):
        st.caption("Random Forest is not the lowest-MAE model in every rotation. Read each table on its own.")


def _ml_chronological(monthly: pd.DataFrame) -> None:
    st.subheader("Chronological diagnostics — E4")
    st.caption(
        "These are chronological transfer diagnostics, not climate-change estimates. "
        "Do not attribute the full first-cut difference to the SRB/SYN1DEG transition alone. "
        "Random Forest does not beat every baseline."
    )
    cuts = (
        ("e4_cut1", "Cut 1: train 1984–2000, test 2001–2025. Combined archive-and-period transfer."),
        ("e4_cut2", "Cut 2: train 1984–2015, test 2016–2025. Period transfer. The test window is SYN1DEG and the training window mixes archives."),
    )
    for experiment, title in cuts:
        st.markdown(f"**{title}**")
        view = select_monthly_metrics(monthly, experiment, models=CHRONO_MODEL_ORDER)
        _show_metric_table(view, f"No pooled rows for {experiment}.")
        forest = model_mae(view, "random_forest")
        climatology = model_mae(view, "b3_cell_month_climatology")
        if forest is not None and climatology is not None and climatology < forest:
            gap = round(forest, 4) - round(climatology, 4)
            st.caption(
                "B3 cell-month climatology marginally outperforms Random Forest on pooled monthly MAE "
                f"({_fmt_metric(climatology)} versus {_fmt_metric(forest)} {IRRADIANCE_UNIT}). "
                f"The difference is approximately {gap:.4f} {IRRADIANCE_UNIT} and is practically negligible."
            )


def _ml_year_2026(monthly: pd.DataFrame) -> None:
    st.subheader("2026 diagnostic — E5")
    st.caption(
        "January–July only. These seven months are not an annual mean, not a future forecast, and not a model-selection result. "
        "The 66-cell and 18-cell subsets are separate."
    )
    blocks = (
        (
            "e5_2026_jan_jul",
            "e1_66",
            "January–July 2026, 66 E1 cells",
            "These cells were in the E2 training locations. The 2026 months were not in the training rows. This is not an independent spatial test.",
        ),
        (
            "e5_2026_jan_jul",
            "e2_18",
            "January–July 2026, 18 E2 cells",
            "These cells were not in the E2 training fit. The window is still only seven months.",
        ),
    )
    for experiment, subset, title, note in blocks:
        st.markdown(f"**{title}**")
        st.caption(note)
        view = select_monthly_metrics(monthly, experiment, subset=subset, models=SPATIAL_MODEL_ORDER)
        _show_metric_table(view, f"No rows for {experiment} / {subset}.")
    st.markdown("**Historical reference, January–July 2016–2025**")
    st.caption(
        "Same calendar months as the 2026 diagnostic, kept apart from it. "
        "For the 66 E1 cells these months fall inside the E2 training years, so that block is an in-sample reference, not a holdout. "
        "The 18-cell block uses the locked cells. Neither block is a forecast."
    )
    reference = (
        ("e1_66", "66 E1 cells, in-sample reference"),
        ("e2_18", "18 E2 cells, same calendar months"),
    )
    for subset, title in reference:
        st.markdown(f"**{title}**")
        view = select_monthly_metrics(monthly, "e5_2016_2025_jan_jul", subset=subset, models=SPATIAL_MODEL_ORDER)
        _show_metric_table(view, f"No historical reference rows for {subset}.")


def _ml_elevation(frame: pd.DataFrame | None) -> None:
    st.subheader("Elevation sensitivity — E6")
    st.caption(
        "Elevation is an exploratory sensitivity check. It is not part of the frozen primary four-feature model, and this comparison does not change E2. "
        "Difference is elevation MAE minus primary MAE, in kWh/m²/day."
    )
    filename = "metrics_e6_elevation.csv"
    if frame is None:
        _warn_missing(filename)
        return
    required = ("model", "scope", "source", "mae_primary", "mae_elevation", "rmse_primary", "rmse_elevation", "mae_difference")
    missing = missing_columns(frame, required)
    if missing:
        _warn_columns(filename, missing)
        return
    view = select_e6_comparison(frame)
    if view.empty:
        st.warning("The elevation file has no pooled comparison rows.")
        return
    rows = []
    for record in view.itertuples(index=False):
        rows.append(
            {
                "Model": MODEL_LABELS.get(record.model, str(record.model)),
                "Primary MAE": _fmt_metric(record.mae_primary),
                "Elevation MAE": _fmt_metric(record.mae_elevation),
                "Primary RMSE": _fmt_metric(record.rmse_primary),
                "Elevation RMSE": _fmt_metric(record.rmse_elevation),
                "MAE difference": _fmt_metric(record.mae_difference),
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")


def _importance_chart(summary: pd.DataFrame):
    forest = summary[summary["model"] == "random_forest"]
    if forest.empty:
        return None
    labels = [str(feature) for feature in forest["feature"]]
    values = [float(value) for value in forest["mae_increase_mean"]]
    errors = [float(value) for value in forest["mae_increase_sample_sd"]]
    figure, axis = plt.subplots(figsize=(7.2, 3.4))
    axis.barh(labels, values, xerr=errors, color=EARTH, ecolor=MUTED, capsize=3)
    axis.invert_yaxis()
    axis.set_xlabel(f"Increase in held-out E1 MAE ({IRRADIANCE_UNIT})")
    axis.set_ylabel("Feature")
    axis.set_title("Random Forest permutation importance, E1")
    style_axes(figure, axis)
    figure.subplots_adjust(left=0.18, right=0.97, bottom=0.18, top=0.88)
    return figure


def _ml_importance(frame: pd.DataFrame | None) -> None:
    st.subheader("Feature importance")
    st.caption(
        "Importance is predictive reliance under the held-out E1 folds, not a physical cause. "
        "`month_sin` and `month_cos` jointly encode seasonality. "
        "Latitude and longitude were permuted by unique cell. The cyclic month features were permuted by row."
    )
    filename = "permutation_importance_e1.csv"
    if frame is None:
        _warn_missing(filename)
        return
    required = ("experiment", "model", "feature", "summary", "mae_increase")
    missing = missing_columns(frame, required)
    if missing:
        _warn_columns(filename, missing)
        return
    summary = select_importance_summary(frame)
    if summary.empty:
        st.warning("The importance file has no E1 across-fold summary.")
        return
    figure = _importance_chart(summary)
    if figure is not None:
        st.pyplot(figure)
        plt.close(figure)
    rows = [
        {
            "Model": MODEL_LABELS.get(record.model, str(record.model)),
            "Feature": record.feature,
            "Mean MAE increase": _fmt_metric(record.mae_increase_mean),
            "Sample SD": _fmt_metric(record.mae_increase_sample_sd),
        }
        for record in summary.itertuples(index=False)
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"Mean increase in held-out E1 MAE across the six folds, {IRRADIANCE_UNIT}. Error bars on the chart are the sample standard deviation.")


def _prediction_chart(frame: pd.DataFrame, title: str):
    observed = frame["y"].to_numpy(dtype=float)
    predicted = frame["yhat"].to_numpy(dtype=float)
    low = float(min(observed.min(), predicted.min()))
    high = float(max(observed.max(), predicted.max()))
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.scatter(observed, predicted, s=6, alpha=0.25, color=EARTH, linewidths=0, rasterized=True)
    axis.plot([low, high], [low, high], color=FOREST, linewidth=1.2, label="1:1")
    axis.set_xlabel(f"Observed ({IRRADIANCE_UNIT})")
    axis.set_ylabel(f"Predicted ({IRRADIANCE_UNIT})")
    axis.set_title(title)
    axis.legend(frameon=False, loc="upper left")
    style_axes(figure, axis)
    figure.subplots_adjust(left=0.14, right=0.98, bottom=0.16, top=0.88)
    return figure


def _ml_scatter() -> None:
    st.subheader("Observed versus predicted")
    st.caption(
        "Each point is one monthly Random Forest prediction. "
        "E1 points are out-of-fold. E2 points are the locked 18-cell holdout. "
        "The green line is a 1:1 reference, not a fitted trend."
    )
    files = (
        ("predictions_e1_oof.csv", "E1 out-of-fold, Random Forest"),
        ("predictions_e2.csv", "E2 held-out, Random Forest"),
    )
    loaded = []
    for filename, title in files:
        frame = load_ml_frame(filename, ("y", "yhat", "model", "split"))
        if frame is None:
            _warn_missing(filename)
            continue
        missing = missing_columns(frame, ("y", "yhat", "model"))
        if missing:
            _warn_columns(filename, missing)
            continue
        forest = frame.loc[frame["model"] == "random_forest", ["y", "yhat"]].dropna()
        if forest.empty or not pd.api.types.is_numeric_dtype(forest["y"]) or not pd.api.types.is_numeric_dtype(forest["yhat"]):
            st.warning(f"`outputs/ml/{filename}` has no usable Random Forest observed and predicted columns. The chart for that file is omitted.")
            continue
        loaded.append((forest, title))
    for forest, title in loaded:
        figure = _prediction_chart(forest, title)
        st.pyplot(figure)
        plt.close(figure)
        st.caption(f"{title}: {len(forest):,} monthly points.")


def _style_chart(chart: alt.Chart, height: int = 280) -> alt.Chart:
    return (
        chart.properties(background=PAPER, height=height)
        .configure_view(strokeWidth=0, fill=PAPER)
        .configure_axis(
            labelColor=TEXT,
            titleColor=MUTED,
            gridColor="#2A6574",
            labelFontSize=12,
            titleFontSize=12,
        )
        .configure_legend(labelColor=TEXT, titleColor=MUTED, labelFontSize=12)
    )


def _bar_frame(view: pd.DataFrame, experiment_label: str | None = None) -> pd.DataFrame:
    frame = view.copy()
    frame["Model"] = frame["model"].map(MODEL_LABELS).fillna(frame["model"])
    frame["MAE"] = frame["mae"].astype(float)
    frame["RMSE"] = frame["rmse"].astype(float)
    frame["R²"] = frame["r2"].astype(float)
    if experiment_label:
        frame["Experiment"] = experiment_label
    return frame


def _ml_charts(monthly: pd.DataFrame) -> None:
    st.markdown("**Model comparison**")
    st.caption("Interactive charts of the saved pooled monthly MAE. They do not change the tables below.")
    e1 = _bar_frame(select_monthly_metrics(monthly, "e1", models=SPATIAL_MODEL_ORDER))
    e1_chart = (
        alt.Chart(e1)
        .mark_bar()
        .encode(
            x=alt.X("MAE:Q", title="E1 pooled monthly MAE (kWh/m²/day)"),
            y=alt.Y("Model:N", sort=[MODEL_LABELS[name] for name in SPATIAL_MODEL_ORDER], title=None),
            color=alt.condition(alt.datum.model == "random_forest", alt.value(EARTH), alt.value(FOREST)),
            tooltip=["Model", alt.Tooltip("MAE:Q", format=".4f"), alt.Tooltip("RMSE:Q", format=".4f"), alt.Tooltip("R²:Q", format=".4f")],
        )
    )
    e3_parts = []
    for experiment, title in E3_ROTATIONS:
        part = _bar_frame(select_monthly_metrics(monthly, experiment, models=SPATIAL_MODEL_ORDER), title.split(":")[0])
        e3_parts.append(part)
    e3 = pd.concat(e3_parts, ignore_index=True)
    e3_chart = (
        alt.Chart(e3)
        .mark_bar()
        .encode(
            x=alt.X("MAE:Q", title="E3 pooled monthly MAE (kWh/m²/day)"),
            y=alt.Y("Model:N", sort=[MODEL_LABELS[name] for name in SPATIAL_MODEL_ORDER], title=None),
            color=alt.Color(
                "Experiment:N",
                title=None,
                scale=alt.Scale(
                    domain=["South holdout", "Central holdout", "North holdout"],
                    range=[OCHRE, OLIVE, TERRACOTTA],
                ),
                legend=alt.Legend(orient="bottom"),
            ),
            xOffset="Experiment:N",
            tooltip=["Experiment", "Model", alt.Tooltip("MAE:Q", format=".4f")],
        )
    )
    e4_parts = [
        _bar_frame(select_monthly_metrics(monthly, "e4_cut1", models=CHRONO_MODEL_ORDER), "Cut 1"),
        _bar_frame(select_monthly_metrics(monthly, "e4_cut2", models=CHRONO_MODEL_ORDER), "Cut 2"),
    ]
    e4 = pd.concat(e4_parts, ignore_index=True)
    e4_chart = (
        alt.Chart(e4)
        .mark_bar()
        .encode(
            x=alt.X("MAE:Q", title="E4 pooled monthly MAE (kWh/m²/day)"),
            y=alt.Y("Model:N", sort=[MODEL_LABELS[name] for name in CHRONO_MODEL_ORDER], title=None),
            color=alt.Color(
                "Experiment:N",
                title=None,
                scale=alt.Scale(domain=["Cut 1", "Cut 2"], range=[OCHRE, OLIVE]),
                legend=alt.Legend(orient="bottom"),
            ),
            xOffset="Experiment:N",
            tooltip=["Experiment", "Model", alt.Tooltip("MAE:Q", format=".4f")],
        )
    )
    left, right = st.columns(2)
    with left:
        st.altair_chart(_style_chart(e1_chart), width="stretch")
    with right:
        st.altair_chart(_style_chart(e3_chart, height=320), width="stretch")
    st.altair_chart(_style_chart(e4_chart, height=360), width="stretch")
    st.caption(
        "North is the weakest E3 rotation. Central is interpolation across an omitted interior, not strict extrapolation. "
        "In both E4 cuts, B3 cell-month climatology is about 0.0001 kWh/m²/day lower in MAE than Random Forest. That gap is practically negligible, and Random Forest does not beat every baseline."
    )


def render_ml_results() -> None:
    hero(
        "Saved outputs",
        "ML intelligence",
        "Figures below are read from outputs/ml. This page does not retrain models or rerun the experiments.",
    )
    evaluation_panel("ml")
    _ml_intro()
    monthly = load_ml_frame("metrics_monthly.csv")
    monthly_ok = False
    if monthly is None:
        _warn_missing("metrics_monthly.csv")
    else:
        missing = missing_columns(
            monthly,
            ("experiment", "model", "scope", "source", "subset", "n_rows", "n_cells", "mae", "rmse", "r2"),
        )
        if missing:
            _warn_columns("metrics_monthly.csv", missing)
        else:
            monthly_ok = True
    if monthly_ok:
        split = load_ml_frame("split_e1_e2.csv")
        if split is None:
            _warn_missing("split_e1_e2.csv")
        _ml_charts(monthly)
        _ml_performance(monthly, split)
        _ml_regional(monthly)
        _ml_chronological(monthly)
        _ml_year_2026(monthly)
    _ml_elevation(load_ml_frame("metrics_e6_elevation.csv"))
    _ml_importance(load_ml_frame("permutation_importance_e1.csv"))
    _ml_scatter()
    st.caption(
        "Limits: 84 native POWER cells, not 5 km sites. Grouped folds can still train on a neighbour of a test cell. "
        "A high monthly R² can mean the model learned the seasonal cycle. "
        "Nothing on this tab is a climate forecast, an engineering feasibility class, or a power-generation estimate."
    )


def _draw_map(candidates, color_column: str, power, show_power: bool, key: str):
    try:
        event = st.pydeck_chart(
            pakistan_deck(candidates, color_column, power, show_power),
            height=640,
            width="stretch",
            on_select="rerun",
            selection_mode="single-object",
            key=key,
        )
    except Exception as exc:
        st.warning(f"The interactive map could not be drawn ({exc}). The dark Carto basemap also needs a network connection.")
        if MAP_PATH.is_file() and show_power:
            st.image(str(MAP_PATH), caption="Saved native POWER cell map. Values were not interpolated.")
        return None
    return event


def _map_controls(frame: pd.DataFrame, prefix: str):
    nonce = st.session_state.setdefault("filter_nonce", 0)
    low = float(frame["mcda_score_w0"].min())
    high = float(frame["mcda_score_w0"].max())
    categories, bands, scores = st.columns(3)
    chosen_categories = categories.multiselect(
        "Suitability",
        ["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
        key=f"{prefix}-cat-{nonce}",
    )
    chosen_bands = bands.multiselect(
        "Latitude band",
        ["south", "central", "north"],
        default=["south", "central", "north"],
        key=f"{prefix}-band-{nonce}",
    )
    score_range = scores.slider(
        "W0 score",
        min_value=low,
        max_value=high,
        value=(low, high),
        key=f"{prefix}-score-{nonce}",
    )
    layer_col, power_col, reset_col = st.columns([2, 1, 1])
    layer = layer_col.radio(
        "Candidate layer",
        ["Suitability", "Terrain", "Road proximity"],
        horizontal=True,
        key=f"{prefix}-layer-{nonce}",
    )
    show_power = power_col.checkbox("Native POWER cells", value=False, key=f"{prefix}-power-{nonce}")
    if reset_col.button("Reset filters", key=f"{prefix}-reset"):
        st.session_state.filter_nonce = nonce + 1
        st.rerun()
    color = {"Suitability": "color_category", "Terrain": "color_slope", "Road proximity": "color_road"}[layer]
    return chosen_categories, chosen_bands, score_range, color, show_power, layer


def _apply_layer(view: pd.DataFrame, layer: str) -> pd.DataFrame:
    if layer == "Terrain":
        kept = view[pd.to_numeric(view["slope_mean_deg"], errors="coerce").notna()]
        skipped = len(view) - len(kept)
        if skipped:
            st.caption(f"{skipped} cells have no slope value and are omitted from the terrain layer. Missing slope is not drawn as zero.")
        return kept
    if layer == "Road proximity":
        kept = view[pd.to_numeric(view["road_score"], errors="coerce").notna()]
        skipped = len(view) - len(kept)
        if skipped:
            st.caption(f"{skipped} cells have no road score and are omitted. Missing proximity is not drawn as zero.")
        return kept
    return view


def _legend_for(layer: str, show_power: bool) -> None:
    if layer == "Suitability":
        items = [("High", EARTH), ("Medium", FOREST), ("Low", SAGE)]
    elif layer == "Terrain":
        items = [("Lower mean slope", FOREST), ("Higher mean slope", EARTH)]
    else:
        items = [("Lower OSM road score", SAGE), ("Higher OSM road score", EARTH)]
    if show_power:
        items.append(("Native 1° POWER outline", EARTH))
    legend(items)


def _candidate_details(frame: pd.DataFrame, candidate_id: str) -> None:
    matched = frame.loc[frame["candidate_id"] == candidate_id]
    if matched.empty:
        st.warning(f"No scored candidate with id {candidate_id}.")
        return
    row = matched.iloc[0]
    score, category, rank, solar = st.columns(4)
    score.metric("W0 score", f"{float(row['mcda_score_w0']):.2f}")
    category.metric("Category", str(row["suitability_category"]))
    rank.metric("W0 rank", f"{int(row['rank_w0']):,}")
    solar.metric(
        "Inherited solar",
        f"{float(row['solar_mean_complete_years']):.3f}",
        help="Complete-year mean copied from the parent 1° POWER cell. Not an independent 5 km observation. kWh/m²/day.",
    )
    st.caption(
        f"{row['candidate_id']} · {float(row['center_latitude']):.3f}°N, {float(row['center_longitude']):.3f}°E · "
        f"{row['latitude_band']} band · parent {row['power_cell_id']} · "
        f"included area {float(row['included_area_km2']):.2f} km²"
    )
    components = pd.DataFrame(
        {
            "Component": ["Solar", "Terrain", "Land cover", "Road proximity"],
            "Score": [
                float(row["solar_score"]),
                float(row["terrain_score"]),
                float(row["landcover_score"]),
                float(row["road_score"]),
            ],
        }
    )
    weights = pd.DataFrame(
        {
            "Scenario": ["W0 equal", "W1 solar-leaning", "W2 terrain and land cover", "W3 road-leaning"],
            "Stored score": [
                float(row["mcda_score_w0"]),
                float(row["mcda_score_w1"]),
                float(row["mcda_score_w2"]),
                float(row["mcda_score_w3"]),
            ],
        }
    )
    left, right = st.columns(2)
    with left:
        st.markdown("**Component scores**")
        st.altair_chart(
            _style_chart(
                alt.Chart(components)
                .mark_bar(color=FOREST)
                .encode(x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("Component:N", sort=None, title=None), tooltip=["Component", alt.Tooltip("Score:Q", format=".3f")])
            ),
            width="stretch",
        )
    with right:
        st.markdown("**Stored weight scenarios**")
        st.caption("W0 is 0.25 each. W1 is 0.40/0.25/0.20/0.15. W2 is 0.20/0.35/0.30/0.15. W3 is 0.25/0.20/0.20/0.35. These values are read from the saved score file.")
        st.altair_chart(
            _style_chart(
                alt.Chart(weights)
                .mark_bar(color=EARTH)
                .encode(x=alt.X("Stored score:Q"), y=alt.Y("Scenario:N", sort=None, title=None), tooltip=["Scenario", alt.Tooltip("Stored score:Q", format=".2f")])
            ),
            width="stretch",
        )
    flags = []
    if _flag(row["boundary_cell"]):
        flags.append("boundary cell")
    if _flag(row["incomplete_terrain"]):
        flags.append("incomplete terrain coverage")
    if _flag(row["low_terrain_coverage"]):
        flags.append("low terrain coverage")
    if _flag(row["high_excluded_landcover"]):
        flags.append("high excluded land-cover fraction")
    coverage = row["terrain_valid_coverage_percent"]
    coverage_text = "not available" if pd.isna(coverage) else f"{float(coverage):.1f}%"
    st.caption(
        "Quality flags: " + (", ".join(flags) if flags else "none of the saved warning flags") + f". Terrain coverage {coverage_text}. "
        f"OSM distances — major {_km_text(row['dist_major_m'])}, primary {_km_text(row['dist_primary_m'])}, "
        f"secondary {_km_text(row['dist_secondary_m'])}, tertiary {_km_text(row['dist_tertiary_m'])}. "
        "Road distance is OSM proximity, not verified physical or legal access."
    )
    land = landcover_table()
    if land is None:
        st.caption("Land-cover proportions were not found in the national feature table.")
        return
    classes = land.loc[land["candidate_id"] == candidate_id]
    if classes.empty:
        st.caption("This candidate has no land-cover row in the feature table.")
        return
    portions = []
    source = classes.iloc[0]
    for column, label in LANDCOVER_LABELS.items():
        if column not in source or pd.isna(source[column]):
            continue
        portions.append({"Class": label, "Proportion": float(source[column])})
    if portions:
        st.markdown("**Land-cover composition**")
        st.altair_chart(
            _style_chart(
                alt.Chart(pd.DataFrame(portions))
                .mark_bar(color=FOREST)
                .encode(
                    x=alt.X("Proportion:Q", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("Class:N", sort="-x", title=None),
                    tooltip=["Class", alt.Tooltip("Proportion:Q", format=".3f")],
                )
            ),
            width="stretch",
        )


def _flag(value) -> bool:
    if value is None or pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _km_text(value) -> str:
    if value is None or pd.isna(value):
        return "not available"
    return f"{float(value) / 1000:.1f} km"


def _band_means(ranked: list[dict]) -> pd.DataFrame:
    rows = []
    for band in ("south", "central", "north"):
        members = [row for row in ranked if row["latitude_band"] == band]
        if not members:
            continue
        rows.append(
            {
                "Band": band,
                "Cells": len(members),
                "Mean of cell means": sum(row["mean_complete_years"] for row in members) / len(members),
            }
        )
    return pd.DataFrame(rows)


def _render_workflow() -> None:
    st.markdown("**Lifecycle**")
    st.caption("Each stage keeps one saved result. Open it in the section where that work is shown.")
    for row in (STAGES[:4], STAGES[4:]):
        columns = st.columns(4)
        for column, stage in zip(columns, row):
            with column:
                st.markdown(
                    (
                        '<div class="ssi-stage">'
                        f'<p class="ssi-stage-no">{stage["n"]}</p>'
                        f'<h3>{stage["title"]}</h3>'
                        f'<p>{stage["statistic"]}</p>'
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )
                with st.expander("Stage notes", expanded=False):
                    st.markdown(f"**Question.** {stage['question']}")
                    st.markdown(f"**Sources.** {stage['sources']}")
                    st.markdown(f"**Processing.** {stage['processing']}")
                    st.markdown(f"**Output.** {stage['output']}")
                    st.markdown(f"**Limit.** {stage['limit']}")
                if st.button(stage["page"], key=f"stage-{stage['title']}"):
                    st.session_state["goto"] = stage["page"]
                    st.rerun()


def _render_quality(overview: dict) -> None:
    audit = audit_summary()
    sensitive = sensitivity_figures()
    st.markdown("**Coverage and exclusions**")
    one, two, three, four = st.columns(4)
    one.metric("Monthly POWER rows", f"{overview['monthly_row_count']:,}")
    two.metric("Native locations", overview["cell_count"])
    three.metric("Candidate cells", f"{candidate_count() or 0:,}")
    four.metric("Audit rows", "—" if audit is None else f"{audit['rows']:,}")
    if audit is not None:
        status = ", ".join(f"{name.replace('_', ' ')} {count:,}" for name, count in sorted(audit["by_status"].items()))
        st.caption(f"Unscored audit file: {status}. These rows are not on the suitability map.")
    if sensitive is not None:
        st.caption(
            f"{sensitive['incomplete_terrain']:,} scored cells are flagged incomplete terrain and stay in the primary ranking when slope is present. "
            f"{sensitive['removed_when_low_coverage_excluded']:,} leave that ranking only in the low-coverage exclusion."
        )
    st.caption(
        "Record counts are not location counts: 42,924 monthly rows describe 84 POWER cells. "
        "OSM distances are proximity, not verified access. W0 weights are heuristic. "
        "1984–2000 are SRB and 2001 onward are SYN1DEG."
    )


def _page_overview(index: ScreeningIndex, overview: dict, candidates: pd.DataFrame | None, power) -> None:
    hero(
        "Solar Site Intelligence",
        "Mapping Pakistan's Solar Potential",
        "A national screening of inherited solar resource, terrain, land cover and road proximity. "
        "Five-kilometre candidates carry their parent 1° POWER value. They are not independent solar observations.",
    )
    evaluation_panel("overview")
    total = candidate_count()
    scored = 0 if candidates is None else len(candidates)
    one, two, three, four = st.columns(4)
    one.metric("Candidate cells", "—" if total is None else f"{total:,}")
    two.metric("MCDA-scored cells", f"{scored:,}")
    three.metric("Native POWER cells", overview["cell_count"])
    four.metric(
        "Historical mean irradiance",
        f"{_fmt(overview['national_mean_complete_years'], 3)}",
        help=f"Mean of the {overview['cell_count']} native cell means, kWh/m²/day. Complete years only.",
    )
    if candidates is None:
        st.warning("`outputs/mcda/pakistan_mcda_scores.csv` was not found, so the suitability map is omitted.")
        _draw_map(None, "color_category", power, True, "overview-power-only")
    else:
        categories, bands, score_range, color, show_power, layer = _map_controls(candidates, "overview")
        view = _apply_layer(filter_candidates(candidates, categories, bands, score_range[0], score_range[1]), layer)
        _legend_for(layer, show_power)
        geometry = "5 km Albers squares" if len(view) <= 2500 else "candidate-cell centres"
        st.caption(
            f"{len(view):,} {geometry} in view. "
            "Above 2,500 cells the map uses centres so it stays responsive; a tighter filter draws the real 5 km squares. "
            "The dark basemap is Carto Dark Matter and needs a network connection. The Pakistan outline is geoBoundaries ADM0."
        )
        _draw_map(view, color, power, show_power, "overview-map")
    left, right = st.columns(2)
    summary = category_summary()
    with left:
        st.markdown("**Suitability**")
        if summary is not None and {"suitability_category", "cells"}.issubset(summary.columns):
            chart = (
                alt.Chart(summary)
                .mark_bar()
                .encode(
                    x=alt.X("cells:Q", title="Scored cells"),
                    y=alt.Y("suitability_category:N", title=None, sort=["High", "Medium", "Low"]),
                    color=alt.Color(
                        "suitability_category:N",
                        scale=alt.Scale(domain=["High", "Medium", "Low"], range=[EARTH, FOREST, SAGE]),
                        legend=None,
                    ),
                    tooltip=["suitability_category", "cells", alt.Tooltip("w0_mean:Q", format=".2f", title="Mean W0")],
                )
            )
            st.altair_chart(_style_chart(chart), width="stretch")
    with right:
        st.markdown("**Native solar by latitude band**")
        bands = _band_means(index.ranked_locations())
        if not bands.empty:
            st.altair_chart(
                _style_chart(
                    alt.Chart(bands)
                    .mark_bar(color=EARTH)
                    .encode(
                        x=alt.X("Mean of cell means:Q", title="kWh/m²/day"),
                        y=alt.Y("Band:N", sort=["south", "central", "north"], title=None),
                        tooltip=["Band", "Cells", alt.Tooltip("Mean of cell means:Q", format=".3f")],
                    )
                ),
                width="stretch",
            )
            st.caption("Mean of the native cell means. South ≤ 27.5°, Central through 31.5°, North above that.")
    _render_workflow()
    _render_quality(overview)


def _national_climate(overview: dict, ranked: list[dict]) -> None:
    months = pd.DataFrame(overview["monthly_means"])
    seasons = pd.DataFrame(overview["seasonal_means"])
    left, right = st.columns(2)
    with left:
        st.markdown("**National monthly climatology**")
        st.caption("Mean across the 84 native cells. This is the existing national profile, not a new average of the 5 km grid.")
        if not months.empty:
            st.altair_chart(
                _style_chart(
                    alt.Chart(months)
                    .mark_line(color=EARTH, point=True)
                    .encode(
                        x=alt.X("month_name:N", sort=[row["month_name"] for row in overview["monthly_means"]], title=None),
                        y=alt.Y("mean:Q", title="kWh/m²/day"),
                        tooltip=["month_name", alt.Tooltip("mean:Q", format=".3f")],
                    )
                ),
                width="stretch",
            )
    with right:
        st.markdown("**Seasons**")
        if not seasons.empty:
            st.altair_chart(
                _style_chart(
                    alt.Chart(seasons)
                    .mark_bar(color=FOREST)
                    .encode(
                        x=alt.X("season:N", sort=["winter", "spring", "summer", "autumn"], title=None),
                        y=alt.Y("mean:Q", title="kWh/m²/day"),
                        tooltip=["season", alt.Tooltip("mean:Q", format=".3f")],
                    )
                ),
                width="stretch",
            )
    means = pd.DataFrame({"Mean": [row["mean_complete_years"] for row in ranked]})
    st.markdown("**Distribution of the 84 complete-year means**")
    st.altair_chart(
        _style_chart(
            alt.Chart(means)
            .mark_bar(color=EARTH)
            .encode(
                x=alt.X("Mean:Q", bin=alt.Bin(maxbins=12), title="Complete-year mean (kWh/m²/day)"),
                y=alt.Y("count()", title="Native cells"),
            )
        ),
        width="stretch",
    )


def _page_solar(index: ScreeningIndex, overview: dict, power) -> None:
    hero(
        "Native 1° POWER",
        "Solar resource",
        "Eighty-four native NASA POWER cells. Complete-year means use 1984–2025. "
        "January–July 2026 is shown separately and is not an annual mean.",
    )
    evaluation_panel("solar")
    ranked = index.ranked_locations()
    labels = {row["power_cell_id"]: f"#{row['rank']}  {row['power_cell_id']}  ({_fmt(row['mean_complete_years'], 3)})" for row in ranked}
    ids = [row["power_cell_id"] for row in ranked]
    legend([("Lower complete-year irradiance", SAGE), ("Higher complete-year irradiance", EARTH)])
    st.caption("These squares are the native 1° POWER cells around the API centres. Unit: kWh/m²/day. They are not 5 km candidates.")
    event = _draw_map(None, "color_category", power, True, "solar-map")
    clicked = selected_property(event, "power-cells", "power_cell_id")
    if clicked in labels and clicked != st.session_state.get("solar-click"):
        st.session_state["solar-click"] = clicked
        st.session_state["solar-cell"] = clicked
    if "solar-cell" not in st.session_state:
        st.session_state["solar-cell"] = ids[0]
    choice = st.selectbox("POWER cell", options=ids, format_func=lambda cell: labels[cell], key="solar-cell")
    typed = st.text_input("Or type a location ID", value="", placeholder="PWR_24.5_67.5")
    try:
        _show_profile(index.location_profile((typed.strip() or choice)))
    except ScreeningError as exc:
        st.error(str(exc))
    _national_climate(overview, ranked)
    band_rows = _band_means(ranked)
    if not band_rows.empty:
        st.markdown("**Latitude bands**")
        st.caption("Each bar is the mean of the native cell means already used for ranking. South is latitude ≤ 27.5°, Central is above 27.5° through 31.5°, and North is above 31.5°.")
        st.altair_chart(
            _style_chart(
                alt.Chart(pd.DataFrame(band_rows))
                .mark_bar(color=EARTH)
                .encode(
                    x=alt.X("Mean of cell means:Q", title="kWh/m²/day"),
                    y=alt.Y("Band:N", sort=["south", "central", "north"], title=None),
                    tooltip=["Band", "Cells", alt.Tooltip("Mean of cell means:Q", format=".3f")],
                )
            ),
            width="stretch",
        )
    with st.expander("All native cells by rank"):
        st.caption(overview["rank_note"] + " " + overview["disclaimer"])
        st.dataframe(
            [
                {
                    "Rank": row["rank"],
                    "Cell": row["power_cell_id"],
                    "Latitude": row["latitude"],
                    "Longitude": row["longitude"],
                    "Band": row["latitude_band"],
                    f"Mean {overview['complete_year_start']}–{overview['complete_year_end']}": round(row["mean_complete_years"], 4),
                    "Year-to-year CV": round(row["interannual_coefficient_of_variation"], 4),
                }
                for row in ranked
            ],
            hide_index=True,
            width="stretch",
        )
        st.write(overview["variability_formula"])
    with st.expander("Compare two native POWER cells"):
        first = st.selectbox("Cell A", options=ids, index=0, key="power-a")
        second = st.selectbox("Cell B", options=ids, index=min(1, len(ids) - 1), key="power-b")
        try:
            comparison = index.compare(first, second)
        except ScreeningError as exc:
            st.error(str(exc))
        else:
            st.metric("Difference in complete-year mean (A − B)", _fmt(comparison["mean_difference_a_minus_b"]), help=comparison["note"])
            figure = _season_chart(
                [comparison["location_a"], comparison["location_b"]],
                [comparison["location_a"]["power_cell_id"], comparison["location_b"]["power_cell_id"]],
            )
            st.pyplot(figure)
            plt.close(figure)


def _weight_diagram() -> None:
    st.markdown("**How a W0 score is formed**")
    st.caption(
        "W0 stores an equal 0.25 weight on solar, terrain, land cover and road proximity. "
        "W1 is 0.40/0.25/0.20/0.15, W2 is 0.20/0.35/0.30/0.15, and W3 is 0.25/0.20/0.20/0.35. "
        "These are the saved weights. Nothing is recalculated on this page."
    )
    weights = pd.DataFrame(
        {"Criterion": ["Solar", "Terrain", "Land cover", "Road proximity"], "W0 weight": [0.25, 0.25, 0.25, 0.25]}
    )
    st.altair_chart(
        _style_chart(
            alt.Chart(weights)
            .mark_bar(color=FOREST)
            .encode(
                x=alt.X("W0 weight:Q", scale=alt.Scale(domain=[0, 0.5]), title=None),
                y=alt.Y("Criterion:N", sort=None, title=None),
                tooltip=["Criterion", "W0 weight"],
            )
        ),
        width="stretch",
    )


def _page_suitability(candidates: pd.DataFrame | None, power) -> None:
    hero(
        "Heuristic MCDA",
        "Site suitability",
        "MCDA is a preliminary screening score with heuristic weights. It is not a certified engineering feasibility assessment. "
        "W0 is the equal-weight composite already stored in the score file.",
    )
    evaluation_panel("suitability")
    if candidates is None:
        st.warning("`outputs/mcda/pakistan_mcda_scores.csv` was not found.")
        return
    summary = category_summary()
    if summary is not None:
        st.dataframe(summary, hide_index=True, width="stretch")
    _weight_diagram()
    categories, bands, score_range, color, show_power, layer = _map_controls(candidates, "suitability")
    view = _apply_layer(filter_candidates(candidates, categories, bands, score_range[0], score_range[1]), layer)
    _legend_for(layer, show_power)
    event = _draw_map(view, color, power, show_power, "suitability-map")
    clicked = selected_property(event, "candidates", "candidate_id")
    options = view.sort_values("rank_w0")
    if options.empty:
        st.warning("No scored cells match these filters.")
        return
    id_list = options["candidate_id"].tolist()
    labels = {
        row.candidate_id: f"#{int(row.rank_w0)}  {row.candidate_id}  {row.suitability_category}  {float(row.mcda_score_w0):.1f}"
        for row in options.itertuples(index=False)
    }
    if clicked in labels and clicked != st.session_state.get("suitability-click"):
        st.session_state["suitability-click"] = clicked
        st.session_state["suitability-choice"] = clicked
    if st.session_state.get("suitability-choice") not in labels:
        st.session_state["suitability-choice"] = id_list[0]
    choice = st.selectbox("Scored candidate", options=id_list, format_func=lambda item: labels[item], key="suitability-choice")
    _candidate_details(candidates, choice)
    sensitive = sensitivity_figures()
    if sensitive is not None:
        st.markdown("**Saved sensitivity**")
        left, middle, right = st.columns(3)
        left.metric("Bare-class 0.60 category changes", f"{sensitive['bare60_category_changes']:,}")
        middle.metric("Mean W0 change, bare 0.60", f"{sensitive['bare60_mean_score_change']:.3f}")
        right.metric("Incomplete-terrain cells in the sensitivity file", f"{sensitive['incomplete_terrain']:,}")
        st.caption(
            f"{sensitive['removed_when_low_coverage_excluded']:,} scored cells leave the ranking when low terrain coverage is excluded. "
            "These figures are summaries of `pakistan_mcda_sensitivity.csv`. The weights were not recalculated here."
        )
    flagged = int(candidates["incomplete_terrain"].fillna(False).astype(bool).sum())
    st.caption(
        f"The scored table contains {flagged:,} cells flagged incomplete_terrain. "
        "They stay in the primary ranking when a slope value is present. Audit rows are excluded from this map."
    )


def _choice_list(frame: pd.DataFrame, query: str, selected: list[str]) -> list[str]:
    view = frame
    text = query.strip().lower()
    if text:
        view = frame[frame["candidate_id"].str.lower().str.contains(text, regex=False)]
    else:
        view = frame.nsmallest(300, "rank_w0")
    ids = view["candidate_id"].tolist()
    for item in selected:
        if item not in ids and item in set(frame["candidate_id"]):
            ids.append(item)
    return ids


def _page_compare(candidates: pd.DataFrame | None) -> None:
    hero(
        "Side by side",
        "Compare locations",
        "Comparison uses scored 5 km candidates. Solar values shown here are inherited from the parent POWER cell.",
    )
    evaluation_panel("compare")
    if candidates is None:
        st.warning("`outputs/mcda/pakistan_mcda_scores.csv` was not found.")
        return
    query = st.text_input("Filter the lists", value="", placeholder="C5K_-40_10")
    remembered = [item for item in st.session_state.get("compare-ids", []) if isinstance(item, str)]
    options = _choice_list(candidates, query, remembered)
    if len(options) < 2:
        st.warning("Enter a candidate id that exists in the scored table, or clear the filter.")
        return
    labels = {
        row.candidate_id: f"#{int(row.rank_w0)}  {row.candidate_id}  {row.suitability_category}  W0 {float(row.mcda_score_w0):.1f}"
        for row in candidates.loc[candidates["candidate_id"].isin(options)].itertuples(index=False)
    }
    first_col, second_col, third_col = st.columns(3)
    first = first_col.selectbox("Candidate A", options=options, index=0, format_func=lambda item: labels.get(item, item))
    second_index = 1 if len(options) > 1 else 0
    second = second_col.selectbox("Candidate B", options=options, index=second_index, format_func=lambda item: labels.get(item, item))
    third = third_col.selectbox("Candidate C (optional)", options=["—"] + options, index=0, format_func=lambda item: item if item == "—" else labels.get(item, item))
    chosen = [first, second] + ([] if third == "—" else [third])
    st.session_state["compare-ids"] = chosen
    if len(set(chosen)) < 2:
        st.warning("Choose at least two different candidates.")
        return
    rows = candidates.loc[candidates["candidate_id"].isin(chosen)].copy()
    rows["_order"] = rows["candidate_id"].map({name: index for index, name in enumerate(chosen)})
    rows = rows.sort_values("_order")
    table = []
    for row in rows.itertuples(index=False):
        table.append(
            {
                "Candidate": row.candidate_id,
                "Category": row.suitability_category,
                "W0": round(float(row.mcda_score_w0), 2),
                "W0 rank": int(row.rank_w0),
                "Inherited solar": round(float(row.solar_mean_complete_years), 3),
                "Parent POWER cell": row.power_cell_id,
                "Mean slope (°)": None if pd.isna(row.slope_mean_deg) else round(float(row.slope_mean_deg), 2),
                "Slope below 10° (%)": None if pd.isna(row.slope_percent_below_10deg) else round(float(row.slope_percent_below_10deg), 1),
                "Road score": round(float(row.road_score), 3),
                "Major road (km)": None if pd.isna(row.dist_major_m) else round(float(row.dist_major_m) / 1000, 1),
                "Incomplete terrain": _flag(row.incomplete_terrain),
                "High excluded land cover": _flag(row.high_excluded_landcover),
            }
        )
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Inherited solar is kWh/m²/day from the parent 1° cell. Blank slope or road cells were left blank rather than filled with zero. OSM proximity is not verified access.")
    long = rows.melt(
        id_vars=["candidate_id"],
        value_vars=["solar_score", "terrain_score", "landcover_score", "road_score"],
        var_name="Component",
        value_name="Score",
    )
    long["Component"] = long["Component"].map(
        {
            "solar_score": "Solar",
            "terrain_score": "Terrain",
            "landcover_score": "Land cover",
            "road_score": "Road proximity",
        }
    )
    st.altair_chart(
        _style_chart(
            alt.Chart(long)
            .mark_bar()
            .encode(
                x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("candidate_id:N", title=None),
                color=alt.Color(
                    "Component:N",
                    scale=alt.Scale(
                        domain=["Solar", "Terrain", "Land cover", "Road proximity"],
                        range=[OCHRE, OLIVE, TERRACOTTA, SAND],
                    ),
                    legend=alt.Legend(orient="bottom", title=None, columns=4),
                ),
                xOffset="Component:N",
                tooltip=["candidate_id", "Component", alt.Tooltip("Score:Q", format=".3f")],
            )
        ),
        width="stretch",
    )
    land = landcover_table()
    if land is None:
        return
    classes = land.loc[land["candidate_id"].isin(chosen)]
    if classes.empty:
        return
    portions = []
    for row in classes.itertuples(index=False):
        for column, label in LANDCOVER_LABELS.items():
            value = getattr(row, column)
            if pd.notna(value):
                portions.append({"Candidate": row.candidate_id, "Class": label, "Proportion": float(value)})
    if portions:
        st.markdown("**Land-cover composition**")
        st.altair_chart(
            _style_chart(
                alt.Chart(pd.DataFrame(portions))
                .mark_bar()
                .encode(
                    x=alt.X("Proportion:Q", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("Class:N", title=None),
                    color=alt.Color(
                        "Candidate:N",
                        scale=alt.Scale(range=[OCHRE, OLIVE, TERRACOTTA]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    xOffset="Candidate:N",
                    tooltip=["Candidate", "Class", alt.Tooltip("Proportion:Q", format=".3f")],
                )
            ),
            width="stretch",
        )


def _page_methodology(overview: dict) -> None:
    hero(
        "Project record",
        "Methodology",
        "How the screen was assembled: native solar resource, a 5 km constraint grid, heuristic MCDA, and saved monthly models.",
    )
    evaluation_panel("methodology")
    _render_quality(overview)
    st.markdown("**Objective**")
    st.write(
        "Screen Pakistan for preliminary solar-resource context and candidate-cell constraints. "
        "The regressors estimate native 1° monthly ALLSKY_SFC_SW_DWN. They do not score MCDA suitability, and they were not fit on 5 km rows."
    )
    st.markdown("**Data sources**")
    st.write(
        "NASA POWER monthly ALLSKY_SFC_SW_DWN for 84 cells inside geoBoundaries Pakistan ADM0 (PAK-ADM0-80972501), January 1984–July 2026. "
        "SRTM supplies elevation and slope. ESA WorldCover supplies land-cover class proportions. "
        "OpenStreetMap supplies road proximity. The analysis boundary is the geoBoundaries ADM0 file, not the Geofabrik extract outline."
    )
    st.markdown("**Integration**")
    st.write(
        "Candidate cells are a 5 km grid in a Pakistan Albers projection. "
        f"The national feature table has {candidate_count() or '—'} cells. "
        "Cells under 1 km² inside the boundary stay in an audit file and are not ranked. "
        "Each candidate inherits the complete-year mean of its parent POWER cell. That copy is not a 5 km irradiance measurement."
    )
    st.markdown("**MCDA**")
    st.write(
        "The saved W0 score is an equal-weight composite of solar, terrain, land-cover and road component scores. "
        "W1, W2 and W3 are stored weight variants. Categories are High, Medium and Low from the W0 tertiles. "
        "Bare-class 0.60 and the low-coverage exclusion are sensitivity results, not a second primary ranking. "
        "This is a heuristic screening method, not an engineering permit or a buildability class."
    )
    st.markdown("**Machine learning**")
    st.write(
        "The primary model is a Random Forest using latitude, longitude, month sine and month cosine. "
        "E1 is six-fold grouped cross-validation on 66 cells. E2 is a locked 18-cell spatial holdout and was not used to choose the model. "
        "E3 tests regional transfer: South and North are outer-band extrapolation, and Central is interpolation across an omitted interior. North is the weakest of those rotations. "
        "E4 compares chronological cuts with B3 and B4. B3 is about 0.0001 kWh/m²/day lower in pooled monthly MAE than Random Forest in both cuts. "
        "E5 scores January–July 2026 only, separately for the 66 and the 18, and is not a forecast. "
        "E6 adds elevation as a sensitivity check. Elevation is not in the primary feature set. "
        "Permutation importance measures predictive reliance, not a physical cause."
    )
    st.markdown("**Limits**")
    st.write(
        f"There are {overview['cell_count']} native POWER cells and {overview['monthly_row_count']:,} monthly rows, not one observation per 5 km cell. "
        "Grouped folds can still train on a neighbour of a test cell. "
        "A high monthly R² can mean the seasonal cycle was learned. "
        "OSM proximity is not verified access. No result here is a climate forecast, a feasibility certificate, or a power-generation estimate."
    )


def main() -> None:
    st.set_page_config(page_title="Solar Site Intelligence", layout="wide", initial_sidebar_state="expanded")
    if not st.session_state.get("entered"):
        inject(cover=True)
        render_cover()
        return
    inject()
    index = get_index()
    overview = index.overview()
    candidates = candidate_frame()
    power = power_squares(index.ranked_locations())
    pages = ["Overview", "Solar Resource", "Site Suitability", "ML Intelligence", "Compare Locations", "Methodology"]
    pending = st.session_state.get("goto")
    if pending in pages:
        st.session_state["section"] = pending
        del st.session_state["goto"]
    st.sidebar.markdown("**Solar Site Intelligence**")
    st.sidebar.caption("Pakistan solar screening. 5 km candidates inherit 1° POWER irradiance.")
    if st.sidebar.button("Back to cover"):
        st.session_state["entered"] = False
        st.rerun()
    st.sidebar.toggle("Evaluation Mode", key="evaluation_mode")
    page = st.sidebar.radio("Sections", pages, key="section")
    if page == "Overview":
        _page_overview(index, overview, candidates, power)
    elif page == "Solar Resource":
        _page_solar(index, overview, power)
    elif page == "Site Suitability":
        _page_suitability(candidates, power)
    elif page == "ML Intelligence":
        render_ml_results()
    elif page == "Compare Locations":
        _page_compare(candidates)
    else:
        _page_methodology(overview)
    st.divider()
    st.caption(
        "Source: NASA Langley Research Center POWER project. "
        f"Parameter {overview['parameter']}. "
        "1984–2000 are labeled SRB and 2001 onward are labeled SYN1DEG. "
        "Boundary: geoBoundaries Pakistan ADM0, PAK-ADM0-80972501. "
        "A solar-resource rank is not an MCDA suitability score."
    )


if __name__ == "__main__":
    main()

