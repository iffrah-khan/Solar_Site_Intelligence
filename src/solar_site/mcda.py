"""Phase 9B MCDA scoring for Solar Site Intelligence.

Reads the national candidate table as a source file only. Does not write to
data/processed/integration/. Does not download data. Does not train models.

    .venv\\Scripts\\python.exe src\\solar_site\\mcda.py
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from collect_nasa_power_monthly import load_polygons


ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "data" / "processed" / "integration" / "pakistan_candidate_features.csv"
BOUNDARY_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0.geojson"
OUT_DIR = ROOT / "outputs" / "mcda"
REPORT_PATH = ROOT / "docs" / "MCDA_IMPLEMENTATION_REPORT.md"

CLASS_POINTS = {
    10: 0.10,
    20: 0.50,
    30: 0.45,
    40: 0.20,
    50: 0.00,
    60: 0.80,
    70: 0.00,
    80: 0.00,
    90: 0.00,
    95: 0.00,
    100: 0.15,
}
CLASS_FIELDS = {
    10: "lc_10_tree_proportion",
    20: "lc_20_shrub_proportion",
    30: "lc_30_grass_proportion",
    40: "lc_40_crop_proportion",
    50: "lc_50_built_proportion",
    60: "lc_60_bare_proportion",
    70: "lc_70_snow_proportion",
    80: "lc_80_water_proportion",
    90: "lc_90_wetland_proportion",
    95: "lc_95_mangrove_proportion",
    100: "lc_100_moss_proportion",
}
EXCLUDED_CODES = (50, 70, 80, 90, 95)
CONDITIONAL_CODES = (10, 20, 30, 40, 100)
WEIGHTS = {
    "w0": {"solar": 0.25, "terrain": 0.25, "landcover": 0.25, "road": 0.25},
    "w1": {"solar": 0.40, "terrain": 0.25, "landcover": 0.20, "road": 0.15},
    "w2": {"solar": 0.20, "terrain": 0.35, "landcover": 0.30, "road": 0.15},
    "w3": {"solar": 0.25, "terrain": 0.20, "landcover": 0.20, "road": 0.35},
}
ROAD_GROUP_WEIGHTS = {"major": 0.40, "primary": 0.30, "secondary": 0.20, "tertiary": 0.10}
QUANTILE_LOW = 1.0 / 3.0
QUANTILE_HIGH = 2.0 / 3.0
FRACTION_TOLERANCE = 1e-5


def file_fingerprint(path: Path) -> dict:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {"path": path.as_posix(), "bytes": path.stat().st_size, "md5": digest.hexdigest()}


def clip01(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 1.0)


def solar_score(ghi: np.ndarray) -> np.ndarray:
    return clip01((ghi - 4.0) / 2.0)


def terrain_score(percent_below_10: np.ndarray) -> np.ndarray:
    return clip01(percent_below_10 / 100.0)


def landcover_score(frame: pd.DataFrame, points: dict[int, float]) -> np.ndarray:
    total = np.zeros(len(frame), dtype=np.float64)
    for code, field in CLASS_FIELDS.items():
        total += frame[field].to_numpy(dtype=np.float64) * points[code]
    return clip01(total)


def road_distance_score(distance_m: np.ndarray) -> np.ndarray:
    distance = np.asarray(distance_m, dtype=np.float64)
    score = np.zeros(distance.shape, dtype=np.float64)
    missing = ~np.isfinite(distance)
    first = distance <= 2000.0
    second = (distance > 2000.0) & (distance <= 10_000.0)
    third = (distance > 10_000.0) & (distance <= 25_000.0)
    fourth = (distance > 25_000.0) & (distance <= 50_000.0)
    score[first] = 1.00
    score[second] = 1.00 + (distance[second] - 2000.0) / 8000.0 * (0.70 - 1.00)
    score[third] = 0.70 + (distance[third] - 10_000.0) / 15_000.0 * (0.30 - 0.70)
    score[fourth] = 0.30 + (distance[fourth] - 25_000.0) / 25_000.0 * (0.00 - 0.30)
    score[missing] = np.nan
    return score


def combine_road_score(frame: pd.DataFrame) -> np.ndarray:
    return clip01(
        ROAD_GROUP_WEIGHTS["major"] * road_distance_score(frame["dist_major_m"])
        + ROAD_GROUP_WEIGHTS["primary"] * road_distance_score(frame["dist_primary_m"])
        + ROAD_GROUP_WEIGHTS["secondary"] * road_distance_score(frame["dist_secondary_m"])
        + ROAD_GROUP_WEIGHTS["tertiary"] * road_distance_score(frame["dist_tertiary_m"])
    )


def composite(solar, terrain, landcover, road, weights: dict[str, float]) -> np.ndarray:
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-12:
        raise RuntimeError(f"Weights sum to {total}, not 1.")
    return 100.0 * (
        weights["solar"] * solar
        + weights["terrain"] * terrain
        + weights["landcover"] * landcover
        + weights["road"] * road
    )


def tertile_cuts(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    q33 = float(np.quantile(finite, QUANTILE_LOW, method="linear"))
    q67 = float(np.quantile(finite, QUANTILE_HIGH, method="linear"))
    return q33, q67


def tertile_labels(values: np.ndarray, q33: float, q67: float) -> np.ndarray:
    labels = np.full(values.shape, "Medium", dtype=object)
    labels[values > q67] = "High"
    labels[values < q33] = "Low"
    labels[~np.isfinite(values)] = ""
    return labels


def spearman(left: pd.Series, right: pd.Series) -> float:
    return float(left.rank(method="average").corr(right.rank(method="average"), method="pearson"))


def ranks_descending(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-values, kind="mergesort")
    ranks = np.empty(values.shape, dtype=np.int64)
    sorted_values = values[order]
    start = 0
    for index in range(1, values.size + 1):
        if index == values.size or sorted_values[index] != sorted_values[start]:
            ranks[order[start:index]] = start + 1
            start = index
    return ranks


def category_counts(labels: np.ndarray) -> dict[str, int]:
    return {name: int((labels == name).sum()) for name in ("High", "Medium", "Low")}


def draw_boundary(axis, polygons) -> None:
    segments = []
    for rings in polygons:
        for ring in rings:
            if len(ring) < 2:
                continue
            coords = np.asarray(ring, dtype=np.float64)
            segments.append(np.stack([coords[:-1], coords[1:]], axis=1))
    if not segments:
        return
    lines = LineCollection(np.concatenate(segments, axis=0), colors="#4a4a4a", linewidths=0.4, zorder=3)
    axis.add_collection(lines)


def save_map(path: Path, lon, lat, color, polygons, title: str, label: str, cmap, vmin=None, vmax=None, categorical=False, categories=None) -> None:
    figure = plt.figure(figsize=(8.6, 9.2))
    axis = figure.add_axes([0.10, 0.14, 0.72, 0.78])
    color_axis = figure.add_axes([0.84, 0.14, 0.03, 0.78])
    draw_boundary(axis, polygons)
    if categorical:
        names = ["High", "Medium", "Low"]
        palette = {"High": "#b2182b", "Medium": "#f4a582", "Low": "#2166ac"}
        for name in names:
            mask = color == name
            axis.scatter(lon[mask], lat[mask], s=1.8, c=palette[name], linewidths=0, zorder=2, label=name)
        color_axis.axis("off")
        axis.legend(loc="lower left", markerscale=6, frameon=True, title="W0 screening label")
    else:
        points = axis.scatter(lon, lat, c=color, s=1.6, cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0, zorder=2)
        bar = figure.colorbar(points, cax=color_axis)
        bar.set_label(label)
    axis.set_title(title)
    axis.set_xlabel("Longitude (degrees east, WGS84)")
    axis.set_ylabel("Latitude (degrees north, WGS84)")
    axis.set_xlim(60.2, 78.0)
    axis.set_ylim(23.2, 37.6)
    axis.set_aspect("equal", adjustable="box")
    figure.text(
        0.10,
        0.02,
        "Preliminary screening of 5 km candidate cells. Not construction approval, land availability, or legal access.",
        fontsize=8,
    )
    figure.savefig(path, dpi=140)
    plt.close(figure)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def main() -> None:
    started_fingerprint = file_fingerprint(SOURCE_PATH)
    source = pd.read_csv(SOURCE_PATH)
    if source["candidate_id"].duplicated().any():
        raise RuntimeError("Source table has duplicate candidate IDs.")
    national_n = len(source)
    screened_mask = source["eligible_for_screening"] & source["power_cell_in_inventory"]
    screened = source.loc[screened_mask].copy()
    if len(screened) != 32_712:
        raise RuntimeError(f"Screened population is {len(screened)}, not 32712.")

    required = [
        "solar_mean_complete_years",
        "slope_percent_below_10deg",
        *[CLASS_FIELDS[code] for code in CLASS_FIELDS],
        "dist_major_m",
        "dist_primary_m",
        "dist_secondary_m",
        "dist_tertiary_m",
    ]
    if screened[required].isna().any().any():
        raise RuntimeError("A required MCDA input is missing inside the 32712-cell set.")

    solar = solar_score(screened["solar_mean_complete_years"].to_numpy(dtype=np.float64))
    terrain = terrain_score(screened["slope_percent_below_10deg"].to_numpy(dtype=np.float64))
    landcover = landcover_score(screened, CLASS_POINTS)
    points_bare60 = dict(CLASS_POINTS)
    points_bare60[60] = 0.60
    landcover_bare60 = landcover_score(screened, points_bare60)
    road = combine_road_score(screened)
    group_scores = {
        "major": road_distance_score(screened["dist_major_m"]),
        "primary": road_distance_score(screened["dist_primary_m"]),
        "secondary": road_distance_score(screened["dist_secondary_m"]),
        "tertiary": road_distance_score(screened["dist_tertiary_m"]),
    }

    scores = {key: composite(solar, terrain, landcover, road, weights) for key, weights in WEIGHTS.items()}
    scores_bare60 = {key: composite(solar, terrain, landcover_bare60, road, weights) for key, weights in WEIGHTS.items()}

    q33, q67 = tertile_cuts(scores["w0"])
    category = tertile_labels(scores["w0"], q33, q67)
    rank_w0 = ranks_descending(scores["w0"])
    categories = {key: tertile_labels(values, *tertile_cuts(values)) for key, values in scores.items()}
    ranks = {key: ranks_descending(values) for key, values in scores.items()}
    q33_bare60, q67_bare60 = tertile_cuts(scores_bare60["w0"])
    category_bare60 = tertile_labels(scores_bare60["w0"], q33_bare60, q67_bare60)
    rank_bare60 = ranks_descending(scores_bare60["w0"])

    excluded = sum(screened[CLASS_FIELDS[code]].to_numpy(dtype=np.float64) for code in EXCLUDED_CODES)
    conditional = sum(screened[CLASS_FIELDS[code]].to_numpy(dtype=np.float64) for code in CONDITIONAL_CODES)
    compatible = screened[CLASS_FIELDS[60]].to_numpy(dtype=np.float64)
    coverage = screened["terrain_valid_coverage_percent"].to_numpy(dtype=np.float64)
    incomplete_terrain = coverage < 50.0
    low_terrain = (coverage >= 50.0) & (coverage < 95.0)

    keep_eight = ~incomplete_terrain
    w0_wo8 = scores["w0"][keep_eight]
    q33_wo8, q67_wo8 = tertile_cuts(w0_wo8)
    category_wo8_full = np.full(len(screened), "", dtype=object)
    category_wo8_full[keep_eight] = tertile_labels(w0_wo8, q33_wo8, q67_wo8)
    rank_wo8_full = np.full(len(screened), 0, dtype=np.int64)
    rank_wo8_full[keep_eight] = ranks_descending(w0_wo8)

    scored = pd.DataFrame(
        {
            "candidate_id": screened["candidate_id"].to_numpy(),
            "grid_ix": screened["grid_ix"].to_numpy(),
            "grid_iy": screened["grid_iy"].to_numpy(),
            "center_longitude": screened["center_longitude"].to_numpy(),
            "center_latitude": screened["center_latitude"].to_numpy(),
            "analysis_longitude": screened["analysis_longitude"].to_numpy(),
            "analysis_latitude": screened["analysis_latitude"].to_numpy(),
            "included_area_km2": screened["included_area_km2"].to_numpy(),
            "included_fraction": screened["included_fraction"].to_numpy(),
            "boundary_cell": screened["boundary_cell"].to_numpy(),
            "power_cell_id": screened["power_cell_id"].to_numpy(),
            "solar_mean_complete_years": screened["solar_mean_complete_years"].to_numpy(),
            "solar_complete_month_count": screened["solar_complete_month_count"].to_numpy(),
            "slope_percent_below_10deg": screened["slope_percent_below_10deg"].to_numpy(),
            "slope_mean_deg": screened["slope_mean_deg"].to_numpy(),
            "terrain_valid_coverage_percent": coverage,
            "dist_major_m": screened["dist_major_m"].to_numpy(),
            "dist_primary_m": screened["dist_primary_m"].to_numpy(),
            "dist_secondary_m": screened["dist_secondary_m"].to_numpy(),
            "dist_tertiary_m": screened["dist_tertiary_m"].to_numpy(),
            "solar_score": solar,
            "terrain_score": terrain,
            "landcover_score": landcover,
            "road_score": road,
            "road_score_major": group_scores["major"],
            "road_score_primary": group_scores["primary"],
            "road_score_secondary": group_scores["secondary"],
            "road_score_tertiary": group_scores["tertiary"],
            "mcda_score_w0": scores["w0"],
            "mcda_score_w1": scores["w1"],
            "mcda_score_w2": scores["w2"],
            "mcda_score_w3": scores["w3"],
            "rank_w0": rank_w0,
            "rank_w1": ranks["w1"],
            "rank_w2": ranks["w2"],
            "rank_w3": ranks["w3"],
            "suitability_category": category,
            "excluded_class_fraction": excluded,
            "conditional_class_fraction": conditional,
            "compatible_class_fraction": compatible,
            "excluded_ge_10": excluded >= 0.10,
            "excluded_ge_20": excluded >= 0.20,
            "excluded_ge_50": excluded >= 0.50,
            "high_excluded_landcover": excluded >= 0.20,
            "incomplete_terrain": incomplete_terrain,
            "low_terrain_coverage": low_terrain,
        }
    )
    scored = scored.sort_values(["rank_w0", "candidate_id"], kind="mergesort").reset_index(drop=True)

    audit_rows = []
    outside = source.loc[~screened_mask]
    for row in outside.itertuples(index=False):
        if not row.eligible_for_screening:
            status = "ineligible_small_area"
            reason = "included_area_km2 is below 1 km2. Not ranked. Solar was not imputed."
        else:
            status = "missing_solar_parent"
            reason = "POWER parent is not in the 84-cell inventory. Solar left blank. No neighbour copied."
        audit_rows.append(
            {
                "candidate_id": row.candidate_id,
                "eligible_for_screening": row.eligible_for_screening,
                "power_cell_in_inventory": row.power_cell_in_inventory,
                "included_area_km2": row.included_area_km2,
                "power_cell_id": row.power_cell_id,
                "solar_mean_complete_years": row.solar_mean_complete_years,
                "analysis_longitude": row.analysis_longitude,
                "analysis_latitude": row.analysis_latitude,
                "in_primary_ranking": False,
                "status": status,
                "reason": reason,
            }
        )
    audit = pd.DataFrame(audit_rows).sort_values(["status", "candidate_id"], kind="mergesort")

    sensitivity = pd.DataFrame(
        {
            "candidate_id": screened["candidate_id"].to_numpy(),
            "mcda_score_w0": scores["w0"],
            "rank_w0": rank_w0,
            "suitability_category_w0": category,
            "mcda_score_w1": scores["w1"],
            "rank_w1": ranks["w1"],
            "suitability_category_w1": categories["w1"],
            "mcda_score_w2": scores["w2"],
            "rank_w2": ranks["w2"],
            "suitability_category_w2": categories["w2"],
            "mcda_score_w3": scores["w3"],
            "rank_w3": ranks["w3"],
            "suitability_category_w3": categories["w3"],
            "landcover_score_bare80": landcover,
            "landcover_score_bare60": landcover_bare60,
            "mcda_score_w0_bare60": scores_bare60["w0"],
            "rank_w0_bare60": rank_bare60,
            "suitability_category_w0_bare60": category_bare60,
            "w0_rank_change_bare60": rank_bare60 - rank_w0,
            "w0_score_change_bare60": scores_bare60["w0"] - scores["w0"],
            "category_changed_bare60": category_bare60 != category,
            "incomplete_terrain": incomplete_terrain,
            "in_ranking_excluding_low_coverage": keep_eight,
            "rank_w0_excluding_low_coverage": rank_wo8_full,
            "suitability_category_excluding_low_coverage": category_wo8_full,
        }
    )
    sensitivity = sensitivity.sort_values(["rank_w0", "candidate_id"], kind="mergesort").reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores_path = OUT_DIR / "pakistan_mcda_scores.csv"
    audit_path = OUT_DIR / "pakistan_mcda_audit.csv"
    sensitivity_path = OUT_DIR / "pakistan_mcda_sensitivity.csv"
    write_csv(scores_path, scored)
    write_csv(audit_path, audit)
    write_csv(sensitivity_path, sensitivity)

    polygons, _properties = load_polygons(BOUNDARY_PATH)
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white", "savefig.facecolor": "white"})
    lon = scored["analysis_longitude"].to_numpy()
    lat = scored["analysis_latitude"].to_numpy()
    save_map(
        OUT_DIR / "map_w0_score.png",
        lon,
        lat,
        scored["mcda_score_w0"].to_numpy(),
        polygons,
        "W0 equal-weight screening score (0-100)\n5 km candidates, Pakistan",
        "W0 score (0-100)\npreliminary screening",
        "YlOrRd",
        vmin=0,
        vmax=100,
    )
    save_map(
        OUT_DIR / "map_w0_category.png",
        lon,
        lat,
        scored["suitability_category"].to_numpy(),
        polygons,
        "W0 screening labels (tertiles of W0)\nHigh / Medium / Low are relative, not feasibility",
        "",
        "coolwarm",
        categorical=True,
    )
    figure = plt.figure(figsize=(7.4, 4.6))
    axis = figure.add_axes([0.12, 0.16, 0.82, 0.74])
    axis.hist(scored["mcda_score_w0"], bins=40, color="#d6604d", edgecolor="white")
    axis.axvline(q33, color="#2166ac", linestyle="--", label=f"q33 = {q33:.3f}")
    axis.axvline(q67, color="#4dac26", linestyle="--", label=f"q67 = {q67:.3f}")
    axis.set_xlabel("W0 composite (0-100)")
    axis.set_ylabel("Candidate cells")
    axis.set_title("Distribution of the equal-weight screening score")
    axis.legend(fontsize=8)
    figure.text(0.12, 0.02, "Labels are tertiles of this distribution. They are not engineering classes.", fontsize=8)
    figure.savefig(OUT_DIR / "hist_w0_score.png", dpi=140)
    plt.close(figure)

    figure = plt.figure(figsize=(6.6, 6.0))
    axis = figure.add_axes([0.14, 0.14, 0.80, 0.78])
    axis.scatter(scored["solar_mean_complete_years"], scored["mcda_score_w0"], s=3, alpha=0.25, c="#b2182b", linewidths=0)
    axis.set_xlabel("Complete-year GHI (kWh/m2/day), 1984-2025")
    axis.set_ylabel("W0 composite (0-100)")
    axis.set_title("Solar resource is not the suitability score")
    figure.savefig(OUT_DIR / "scatter_solar_vs_w0.png", dpi=140)
    plt.close(figure)

    ended_fingerprint = file_fingerprint(SOURCE_PATH)
    if ended_fingerprint != started_fingerprint:
        raise RuntimeError("The national candidate table changed during MCDA.")

    checks = validate(
        source,
        scored,
        audit,
        sensitivity,
        solar,
        terrain,
        landcover,
        road,
        scores,
        national_n,
        q33,
        q67,
        incomplete_terrain,
        excluded,
        conditional,
        compatible,
        started_fingerprint,
    )
    (OUT_DIR / "pakistan_mcda_validation.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    write_category_table(scored)
    write_report(scored, audit, sensitivity, checks, q33, q67, q33_bare60, q67_bare60, q33_wo8, q67_wo8)
    print(f"Scored {len(scored)} candidates. Audit {len(audit)} rows. Wrote {OUT_DIR}")


def validate(source, scored, audit, sensitivity, solar, terrain, landcover, road, scores, national_n, q33, q67, incomplete_terrain, excluded, conditional, compatible, fingerprint) -> dict:
    if len(scored) != 32_712:
        raise RuntimeError("Primary score table is not 32712 rows.")
    if scored["candidate_id"].duplicated().any():
        raise RuntimeError("Duplicate IDs in the score table.")
    if set(scored["candidate_id"]) & set(audit["candidate_id"]):
        raise RuntimeError("A candidate is in both the score table and the audit table.")
    if len(scored) + len(audit) != national_n:
        raise RuntimeError("Score and audit rows do not account for the national table.")
    for column in ("solar_score", "terrain_score", "landcover_score", "road_score"):
        values = scored[column].to_numpy()
        if values.size != len(scored) or np.isnan(values).any():
            raise RuntimeError(f"{column} has missing values.")
        if values.min() < -1e-12 or values.max() > 1.0 + 1e-12:
            raise RuntimeError(f"{column} is outside [0, 1].")
    for column in ("mcda_score_w0", "mcda_score_w1", "mcda_score_w2", "mcda_score_w3"):
        values = scored[column].to_numpy()
        if np.isnan(values).any() or values.min() < -1e-12 or values.max() > 100.0 + 1e-12:
            raise RuntimeError(f"{column} is outside [0, 100].")
    for name, weights in WEIGHTS.items():
        if abs(sum(weights.values()) - 1.0) > 1e-12:
            raise RuntimeError(f"{name} weights do not sum to 1.")
    fraction_sum = excluded + conditional + compatible
    if np.abs(fraction_sum - 1.0).max() > FRACTION_TOLERANCE:
        raise RuntimeError("Land-cover fractions do not sum to 1.")
    if int(incomplete_terrain.sum()) != 8:
        raise RuntimeError(f"Incomplete-terrain flag count is {int(incomplete_terrain.sum())}, not 8.")
    if (scored.loc[scored["incomplete_terrain"], "slope_percent_below_10deg"].isna()).any():
        raise RuntimeError("An incomplete-terrain cell is missing the required slope field.")
    if audit["status"].value_counts().to_dict() != {"missing_solar_parent": 2704, "ineligible_small_area": 250}:
        raise RuntimeError(f"Unexpected audit counts: {audit['status'].value_counts().to_dict()}")
    if (scored["suitability_category"] == "").any():
        raise RuntimeError("A screened cell has no category.")
    high = scored["mcda_score_w0"] > q67
    low = scored["mcda_score_w0"] < q33
    medium = ~high & ~low
    if not np.array_equal(high.to_numpy(), (scored["suitability_category"] == "High").to_numpy()):
        raise RuntimeError("High labels do not match W0 > q67.")
    if not np.array_equal(low.to_numpy(), (scored["suitability_category"] == "Low").to_numpy()):
        raise RuntimeError("Low labels do not match W0 < q33.")
    if not np.array_equal(medium.to_numpy(), (scored["suitability_category"] == "Medium").to_numpy()):
        raise RuntimeError("Medium labels do not match the tie rule.")
    rebuilt = 100.0 * (0.25 * solar + 0.25 * terrain + 0.25 * landcover + 0.25 * road)
    if np.max(np.abs(rebuilt - scores["w0"])) > 1e-9:
        raise RuntimeError("W0 does not match the equal-weight formula.")
    return {
        "national_rows": national_n,
        "scored_rows": int(len(scored)),
        "audit_rows": int(len(audit)),
        "audit_missing_solar": 2704,
        "audit_ineligible_area": 250,
        "duplicate_ids": 0,
        "required_scores_missing": 0,
        "criterion_min": {name: float(scored[name].min()) for name in ("solar_score", "terrain_score", "landcover_score", "road_score")},
        "criterion_max": {name: float(scored[name].max()) for name in ("solar_score", "terrain_score", "landcover_score", "road_score")},
        "w0_min": float(scored["mcda_score_w0"].min()),
        "w0_max": float(scored["mcda_score_w0"].max()),
        "w0_mean": float(scored["mcda_score_w0"].mean()),
        "w0_median": float(scored["mcda_score_w0"].median()),
        "q33": q33,
        "q67": q67,
        "quantile_method": "numpy.quantile method=linear at 1/3 and 2/3",
        "tie_rule": "W0 > q67 High; W0 < q33 Low; W0 == q33 or q67 Medium",
        "category_counts": category_counts(scored["suitability_category"].to_numpy()),
        "high_with_excluded_flag": int(((scored["suitability_category"] == "High") & scored["high_excluded_landcover"]).sum()),
        "incomplete_terrain_in_ranking": int(scored["incomplete_terrain"].sum()),
        "low_terrain_coverage": int(scored["low_terrain_coverage"].sum()),
        "fraction_sum_max_abs_error": float(np.abs(fraction_sum - 1.0).max()),
        "source_fingerprint": fingerprint,
        "spearman_w0_w1": spearman(scored["mcda_score_w0"], scored["mcda_score_w1"]),
        "spearman_w0_w2": spearman(scored["mcda_score_w0"], scored["mcda_score_w2"]),
        "spearman_w0_w3": spearman(scored["mcda_score_w0"], scored["mcda_score_w3"]),
        "spearman_w0_solar": spearman(scored["mcda_score_w0"], scored["solar_mean_complete_years"]),
        "top1000_overlap_w1": int(len(set(scored.nsmallest(1000, "rank_w0")["candidate_id"]) & set(scored.nsmallest(1000, "rank_w1")["candidate_id"]))),
        "top1000_overlap_w2": int(len(set(scored.nsmallest(1000, "rank_w0")["candidate_id"]) & set(scored.nsmallest(1000, "rank_w2")["candidate_id"]))),
        "top1000_overlap_w3": int(len(set(scored.nsmallest(1000, "rank_w0")["candidate_id"]) & set(scored.nsmallest(1000, "rank_w3")["candidate_id"]))),
        "bare60_category_changes": int((sensitivity["category_changed_bare60"]).sum()),
        "bare60_mean_abs_rank_change": float(sensitivity["w0_rank_change_bare60"].abs().mean()),
        "bare60_mean_score_change": float(sensitivity["w0_score_change_bare60"].mean()),
        "wo8_category_changes_among_kept": int(
            (
                (sensitivity["in_ranking_excluding_low_coverage"])
                & (sensitivity["suitability_category_w0"] != sensitivity["suitability_category_excluding_low_coverage"])
            ).sum()
        ),
        "weights": WEIGHTS,
        "class_points": CLASS_POINTS,
        "passed": True,
    }


def write_category_table(scored: pd.DataFrame) -> None:
    rows = []
    for name in ("High", "Medium", "Low"):
        part = scored[scored["suitability_category"] == name]
        rows.append(
            {
                "suitability_category": name,
                "cells": len(part),
                "included_area_km2": float(part["included_area_km2"].sum()),
                "w0_mean": float(part["mcda_score_w0"].mean()),
                "w0_min": float(part["mcda_score_w0"].min()),
                "w0_max": float(part["mcda_score_w0"].max()),
                "solar_mean": float(part["solar_mean_complete_years"].mean()),
                "terrain_score_mean": float(part["terrain_score"].mean()),
                "landcover_score_mean": float(part["landcover_score"].mean()),
                "road_score_mean": float(part["road_score"].mean()),
                "bare_proportion_mean": float(part["compatible_class_fraction"].mean()),
                "excluded_flag_cells": int(part["high_excluded_landcover"].sum()),
            }
        )
    write_csv(OUT_DIR / "pakistan_mcda_category_summary.csv", pd.DataFrame(rows))


def write_report(scored, audit, sensitivity, checks, q33, q67, q33_bare60, q67_bare60, q33_wo8, q67_wo8) -> None:
    high = scored[scored["suitability_category"] == "High"]
    low = scored[scored["suitability_category"] == "Low"]
    top = scored.nsmallest(10, "rank_w0")
    bottom = scored.nlargest(10, "rank_w0")
    eight = scored[scored["incomplete_terrain"]]
    aligned = sensitivity.set_index("candidate_id").loc[scored["candidate_id"]]
    change_w1 = int((aligned["suitability_category_w1"].to_numpy() != scored["suitability_category"].to_numpy()).sum())
    change_w2 = int((aligned["suitability_category_w2"].to_numpy() != scored["suitability_category"].to_numpy()).sum())
    change_w3 = int((aligned["suitability_category_w3"].to_numpy() != scored["suitability_category"].to_numpy()).sum())
    high_parents = high["power_cell_id"].nunique()
    high_south = float(high["analysis_latitude"].median())
    low_south = float(low["analysis_latitude"].median())
    lines = [
        "# MCDA implementation report (Phase 9B)",
        "",
        "This is a preliminary screening of 5 km candidate cells in Pakistan. It is not construction approval, land availability, grid connection, or an engineering feasibility class. The national candidate feature table was opened read-only and was the same size and MD5 after the run.",
        "",
        f"Command: `.venv\\Scripts\\python.exe src\\solar_site\\mcda.py`",
        "",
        "## Population",
        "",
        f"National rows: {checks['national_rows']}. Primary ranking: **{checks['scored_rows']}** cells with `eligible_for_screening` and `power_cell_in_inventory`. Audit: **{checks['audit_rows']}** rows ({checks['audit_missing_solar']} missing POWER parent, {checks['audit_ineligible_area']} small-area ineligible). The two outputs are disjoint and together match the national table.",
        "",
        "No solar value was interpolated. No slope NoData was treated as 0°. Eight ranked cells have `terrain_valid_coverage_percent` below 50. They have a measured `slope_percent_below_10deg` and remain in the primary ranking with `incomplete_terrain` true.",
        "",
        "## Formulas",
        "",
        "```",
        "solar_score     = clip((solar_mean_complete_years - 4.0) / 2.0, 0, 1)",
        "terrain_score   = slope_percent_below_10deg / 100",
        "landcover_score = Σ p_c × s_c   (approved class points; bare/sparse = 0.80)",
        "road_score      = 0.40 f(major) + 0.30 f(primary) + 0.20 f(secondary) + 0.10 f(tertiary)",
        "MCDA_w          = 100 × (w_s solar + w_t terrain + w_l landcover + w_r road)",
        "```",
        "",
        "W0 = 0.25 each. W1 = 0.40 / 0.25 / 0.20 / 0.15. W2 = 0.20 / 0.35 / 0.30 / 0.15. W3 = 0.25 / 0.20 / 0.20 / 0.35. Each sums to 1.00. Road is one criterion.",
        "",
        f"W0 tertiles use `numpy.quantile(..., method='linear')` at 1/3 and 2/3. q33 = {q33:.6f}. q67 = {q67:.6f}. High if W0 > q67. Low if W0 < q33. Values equal to a cut are Medium.",
        "",
        "## National W0 results",
        "",
        f"W0 ranges from {checks['w0_min']:.3f} to {checks['w0_max']:.3f}. Mean {checks['w0_mean']:.3f}. Median {checks['w0_median']:.3f}.",
        "",
        f"High: {checks['category_counts']['High']} cells. Medium: {checks['category_counts']['Medium']} cells. Low: {checks['category_counts']['Low']} cells. Medium can exceed one third because ties at q33 and q67 stay Medium.",
        "",
        f"High-category median latitude {high_south:.2f} N. Low-category median latitude {low_south:.2f} N. High cells use {high_parents} distinct POWER parents, so the top tertile is not a single 1° cell.",
        "",
        f"High cells with excluded-class fraction ≥ 0.20: {checks['high_with_excluded_flag']}. Those cells are still ranked. The flag is not a legal finding.",
        "",
        "Highest W0 cells (rank 1 is best):",
        "",
        top_table(top),
        "",
        "Lowest W0 cells:",
        "",
        top_table(bottom),
        "",
        "High scores concentrate where complete-year GHI is strong, a large share of valid slope is below 10°, and WorldCover is mostly bare/sparse or shrub, with through-network roads not extremely remote. Low scores concentrate on steep ground, snow/ice or water fractions, and/or weak road-group scores. That is a map of the formula, not a list of sites to build.",
        "",
        f"Spearman correlation of W0 with complete-year GHI is {checks['spearman_w0_solar']:.3f}. Solar resource and the composite are related and are not the same ranking.",
        "",
        "## Sensitivity",
        "",
        f"W1 (solar emphasis) vs W0: Spearman {checks['spearman_w0_w1']:.3f}. Top-1,000 overlap {checks['top1000_overlap_w1']}/1000. Category label changes vs W0 tertiles of each scenario: {change_w1}.",
        "",
        f"W2 (terrain and land-cover emphasis) vs W0: Spearman {checks['spearman_w0_w2']:.3f}. Top-1,000 overlap {checks['top1000_overlap_w2']}/1000. Category changes: {change_w2}.",
        "",
        f"W3 (road emphasis) vs W0: Spearman {checks['spearman_w0_w3']:.3f}. Top-1,000 overlap {checks['top1000_overlap_w3']}/1000. Category changes: {change_w3}.",
        "",
        f"Bare/sparse points 0.60 instead of 0.80: mean W0 change {checks['bare60_mean_score_change']:.3f} (the land-cover term can only fall or stay). Mean absolute rank change {checks['bare60_mean_abs_rank_change']:.1f}. Category changes {checks['bare60_category_changes']}. q33 = {q33_bare60:.6f}, q67 = {q67_bare60:.6f}. This does not replace the approved 0.80 baseline.",
        "",
        f"Excluding the eight incomplete-terrain cells: 32,704 remain. q33 = {q33_wo8:.6f}, q67 = {q67_wo8:.6f}. Category labels among the kept cells that differ from the full-set W0 label: {checks['wo8_category_changes_among_kept']}. Inclusion of the eight cells does not rewrite the national tertiles in a large way. The eight cells themselves stay in the primary ranking.",
        "",
        eight_block(eight),
        "",
        "## Maps and files",
        "",
        f"- Scores: `{scores_path_rel()}`",
        f"- Audit: `{audit_path_rel()}`",
        f"- Sensitivity: `{sensitivity_path_rel()}`",
        f"- Category summary: `outputs/mcda/pakistan_mcda_category_summary.csv`",
        f"- Validation: `outputs/mcda/pakistan_mcda_validation.json`",
        "- Maps: `outputs/mcda/map_w0_score.png`, `outputs/mcda/map_w0_category.png`",
        "- Other figures: `outputs/mcda/hist_w0_score.png`, `outputs/mcda/scatter_solar_vs_w0.png`",
        "",
        f"Source fingerprint after the run: {checks['source_fingerprint']['bytes']} bytes, MD5 {checks['source_fingerprint']['md5']}.",
        "",
        "## Validation",
        "",
        "Passed: 32,712 scored rows; 0 duplicate IDs; 0 missing required criterion scores; all criterion scores in [0, 1]; all composites in [0, 100]; weights sum to 1; land-cover fractions sum to 1 within 1e-5; source table unchanged; audit and ranked sets disjoint and complete.",
        "",
        "## Assumptions and limits",
        "",
        "5 km is not the solar resolution. Anchors 4.0 and 6.0 kWh/m²/day are screening assumptions. Slope 10° is a screening cutoff. Land-cover points are a team judgment. Bare/sparse 0.80 is not suitability. Mapped road distance is not access. No protected-area, cadastral, or transmission layer is included. OSM mapping density varies. High / Medium / Low are tertiles of W0 in this national set only.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def scores_path_rel() -> str:
    return "outputs/mcda/pakistan_mcda_scores.csv"


def audit_path_rel() -> str:
    return "outputs/mcda/pakistan_mcda_audit.csv"


def sensitivity_path_rel() -> str:
    return "outputs/mcda/pakistan_mcda_sensitivity.csv"


def top_table(frame: pd.DataFrame) -> str:
    header = "| Rank | ID | W0 | Category | GHI | Terrain | Land cover | Road | Lon | Lat |"
    align = "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|"
    rows = [header, align]
    for row in frame.itertuples(index=False):
        rows.append(
            f"| {int(row.rank_w0)} | {row.candidate_id} | {row.mcda_score_w0:.2f} | {row.suitability_category} | "
            f"{row.solar_mean_complete_years:.3f} | {row.terrain_score:.3f} | {row.landcover_score:.3f} | "
            f"{row.road_score:.3f} | {row.analysis_longitude:.3f} | {row.analysis_latitude:.3f} |"
        )
    return "\n".join(rows)


def eight_block(eight: pd.DataFrame) -> str:
    if eight.empty:
        return "No incomplete-terrain cells were found."
    lines = [
        "The eight incomplete-terrain cells in the primary ranking:",
        "",
        top_table(eight.sort_values("rank_w0")),
        "",
        "These cells are not labelled as missing slope. Their `slope_percent_below_10deg` is present and was scored.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
