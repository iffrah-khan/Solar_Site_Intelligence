"""Evaluation notes. Figures here are the saved project results, not new calculations."""

from __future__ import annotations

BRIEFS = {
    "overview": {
        "Looking at": (
            "The national screening surface: 35,666 candidate cells of 5 km, of which 32,712 have a saved MCDA score, "
            "and 84 native NASA POWER cells. The map colours are suitability categories, not a new solar measurement."
        ),
        "What we did": (
            "NASA POWER, SRTM, ESA WorldCover and OSM were integrated onto one Pakistan grid, then screened with a "
            "heuristic MCDA. A separate Random Forest estimates native monthly irradiance."
        ),
        "Why this way": (
            "A national pass has to stay honest about resolution. Solar observations exist only at about 1°. "
            "The 5 km cells are places to compare constraints, so they inherit the parent POWER value."
        ),
        "What the results say": (
            "The mean of the 84 complete-year cell means is 5.432 kWh/m²/day. "
            "High, Medium and Low each contain 10,904 scored cells. "
            "2,954 candidates were left in the audit file and are not on the suitability map."
        ),
        "Limits": (
            "This is preliminary screening. It is not a feasibility certificate, a power-generation estimate, "
            "or an independent 5 km irradiance map."
        ),
    },
    "solar": {
        "Looking at": (
            "The 84 native POWER cells. Each square is the 1° footprint around the API centre. "
            "Complete-year means use 1984–2025. January–July 2026 is shown apart from that mean."
        ),
        "What we did": (
            "Monthly ALLSKY_SFC_SW_DWN was collected for every cell inside the geoBoundaries ADM0 outline, "
            "then summarised with the existing location-profile and ranking methods."
        ),
        "Why this way": (
            "The API centre is the cell centre, and the native spacing is 1°. "
            "Ranking on the complete-year mean keeps the partial 2026 window out of the rank."
        ),
        "What the results say": (
            "The highest complete-year mean is PWR_30.5_66.5 at 6.119 kWh/m²/day, rank 1 of 84. "
            "Its January–July 2026 mean is 6.308 and is not an annual value."
        ),
        "Limits": (
            "A solar-resource rank is not an MCDA score. "
            "Neighbouring 1° cells are not independent 5 km observations."
        ),
    },
    "suitability": {
        "Looking at": (
            "Saved W0 scores for 32,712 candidates. W0 is an equal-weight composite of solar, terrain, "
            "land cover and road proximity. High, Medium and Low are tertiles of that saved score."
        ),
        "What we did": (
            "The MCDA was run once and written to the score, category, audit and sensitivity files. "
            "This page reads those files. It does not rescore cells or change weights."
        ),
        "Why this way": (
            "Equal weights are a transparent baseline. W1, W2 and W3 are stored alternatives. "
            "The bare-class 0.60 case and the low-coverage exclusion are sensitivity checks, not a second ranking."
        ),
        "What the results say": (
            "Each category has 10,904 cells. Rank 1 is C5K_-40_10 with W0 93.34, inheriting 6.119 kWh/m²/day "
            "from PWR_30.5_66.5. The bare-class 0.60 test changes 5,644 categories and moves mean W0 by −2.580. "
            "Eight incomplete-terrain cells stay in the primary ranking."
        ),
        "Limits": (
            "Heuristic weights are not an engineering design. OSM distance is proximity, not verified access. "
            "Missing slope is omitted rather than treated as zero."
        ),
    },
    "ml": {
        "Looking at": (
            "Saved experiments for monthly ALLSKY_SFC_SW_DWN at the 84 native cells. "
            "The primary model is a Random Forest on latitude, longitude, month sine and month cosine."
        ),
        "What we did": (
            "E1 is six-fold grouped cross-validation on 66 cells. E2 scores a locked 18-cell holdout once. "
            "E3, E4, E5 and E6 are transfer and sensitivity checks. None of them were used to retune the model here."
        ),
        "Why this way": (
            "Holding out whole cells tests spatial transfer. A random row split would leak the seasonal cycle "
            "and the same location into both sides."
        ),
        "What the results say": (
            "E1 pooled Random Forest MAE is 0.2941 kWh/m²/day (R² 0.9149). "
            "E2 MAE is 0.2779 (R² 0.9315) and was not used to rank models. "
            "North is the weakest E3 rotation. Central is interpolation across an omitted interior, not strict extrapolation. "
            "In both E4 cuts, B3 is about 0.0001 kWh/m²/day lower in MAE than Random Forest."
        ),
        "Limits": (
            "E5 is a seven-month diagnostic, not a forecast. Elevation in E6 is exploratory and is not in the primary model. "
            "Permutation importance is predictive reliance, not a physical cause. A high monthly R² can mean the seasonal cycle was learned."
        ),
    },
    "compare": {
        "Looking at": (
            "Two or three scored 5 km candidates, side by side. Solar values are the inherited parent POWER means."
        ),
        "What we did": (
            "The page reads the saved score row and the land-cover proportions for the selected ids. "
            "It does not mix those inherited values with a separate native-cell ranking."
        ),
        "Why this way": (
            "A live comparison is the fastest way to show that a high W0 can come from different mixes of "
            "solar, terrain, land cover and road proximity."
        ),
        "What the results say": (
            "The default pair is the top of the saved W0 list. Both inherit the same parent cell when they "
            "fall inside one 1° POWER footprint, so their solar values match even when slope and land cover differ."
        ),
        "Limits": (
            "Shared inherited solar is not evidence of a 5 km measurement. "
            "Road kilometres are OSM proximity, not a confirmed route onto the site."
        ),
    },
    "methodology": {
        "Looking at": (
            "The path from the screening question to the saved tables: collection, cleaning, integration, "
            "MCDA, spatial validation, and the limits of each source."
        ),
        "What we did": (
            "Each stage used a documented source and wrote a file the dashboard now reads. "
            "The dashboard does not rerun collection, the MCDA, or model training."
        ),
        "Why this way": (
            "Separating the 1° solar observations from the 5 km constraint grid keeps the resolution claim accurate. "
            "Grouped cell holdout keeps the irradiance test spatial."
        ),
        "What the results say": (
            "42,924 monthly rows describe 84 locations. 35,666 candidates were integrated. "
            "32,712 were scored. The audit file holds the other 2,954."
        ),
        "Limits": (
            "Partial boundary cells, missing POWER parents, incomplete terrain, the SRB to SYN1DEG transition, "
            "heuristic weights, and unverified OSM proximity are all part of the result, not footnotes to hide."
        ),
    },
}

STAGES = (
    {
        "n": "01",
        "title": "Problem",
        "page": "Overview",
        "question": "Where can a national screen start without treating 5 km cells as solar stations?",
        "sources": "The screening question. No new measurements.",
        "processing": "Solar resource stays at the native POWER cells. Candidates carry constraints.",
        "output": "Scope for a preliminary screen, not a suitability classifier.",
        "statistic": "Irradiance is modelled at 84 native cells, not as a 5 km field.",
        "limit": "The result is context for screening, not a build decision.",
    },
    {
        "n": "02",
        "title": "Collection",
        "page": "Methodology",
        "question": "Which public sources can describe resource, terrain, cover and roads?",
        "sources": "NASA POWER, SRTM, ESA WorldCover, OSM, geoBoundaries ADM0.",
        "processing": "Monthly ALLSKY_SFC_SW_DWN was requested at the 84 cell centres inside the boundary.",
        "output": "Raw archives and the monthly table the dashboard reads.",
        "statistic": "84 cells and 42,924 monthly rows, January 1984–July 2026.",
        "limit": "Those rows are repeated months at 84 places, not 42,924 locations.",
    },
    {
        "n": "03",
        "title": "Cleaning",
        "page": "Solar Resource",
        "question": "Which months belong in an annual mean?",
        "sources": "The monthly POWER table.",
        "processing": "Complete years 1984–2025 are separated from the partial 2026 window.",
        "output": "Complete-year cell means used for ranking.",
        "statistic": "2026 is January–July only and stays out of the annual rank.",
        "limit": "The 2026 mean is a seven-month diagnostic, not an annual value.",
    },
    {
        "n": "04",
        "title": "Exploration",
        "page": "Solar Resource",
        "question": "How does the native resource vary across Pakistan?",
        "sources": "84 cell means, months, seasons and latitude bands.",
        "processing": "Existing location profiles and the complete-year rank. Nothing is recomputed here.",
        "output": "Ranked native cells and the national climatology.",
        "statistic": "National mean 5.432. Highest cell PWR_30.5_66.5 at 6.119.",
        "limit": "A solar-resource rank is not an MCDA suitability score.",
    },
    {
        "n": "05",
        "title": "Integration",
        "page": "Site Suitability",
        "question": "How do terrain, cover and roads meet the coarse solar grid?",
        "sources": "5 km Albers cells, parent POWER id, SRTM, WorldCover, OSM.",
        "processing": "Each candidate inherits its parent complete-year mean.",
        "output": "The national feature table.",
        "statistic": "35,666 candidates. The inherited value is not a new solar observation.",
        "limit": "Cells under 1 km² inside the boundary are audited, not ranked.",
    },
    {
        "n": "06",
        "title": "MCDA",
        "page": "Site Suitability",
        "question": "How can four heuristic criteria produce a first-pass rank?",
        "sources": "Saved solar, terrain, land-cover and road component scores.",
        "processing": "W0 uses equal weights of 0.25. Categories are tertiles of that saved score.",
        "output": "Scores, categories, the audit file and the sensitivity file.",
        "statistic": "32,712 scored. 10,904 in each category. 2,954 audit rows.",
        "limit": "Weights are heuristic. OSM distance is proximity, not verified access.",
    },
    {
        "n": "07",
        "title": "ML validation",
        "page": "ML Intelligence",
        "question": "Can monthly irradiance be estimated at held-out native cells?",
        "sources": "Latitude, longitude, month sine and month cosine on the 84 cells.",
        "processing": "Random Forest. E1 groups six folds on 66 cells. E2 scores 18 cells once.",
        "output": "Saved E1–E6 tables. This page does not retrain.",
        "statistic": "E1 MAE 0.2941. E2 MAE 0.2779. North is the weakest transfer.",
        "limit": "E2 was not used to choose the model. E5 is not a forecast.",
    },
    {
        "n": "08",
        "title": "Interpretation",
        "page": "Compare Locations",
        "question": "What should an evaluator compare on two real candidates?",
        "sources": "Saved W0 rows, parent POWER ids and land-cover proportions.",
        "processing": "Side-by-side reading of the stored fields.",
        "output": "The comparison view in this application.",
        "statistic": "Maps and comparisons read the saved files. They do not retrain or rescore.",
        "limit": "Shared inherited solar only means the cells sit in one POWER footprint.",
    },
)

_PROMPTS = (
    ("Looking at", "What are we looking at?"),
    ("What we did", "What did we do?"),
    ("Why this way", "Why did we do it?"),
    ("What the results say", "What did we discover?"),
    ("Limits", "What are the limitations?"),
)


def evaluation_panel(page_key: str) -> None:
    import streamlit as st

    if not st.session_state.get("evaluation_mode"):
        return
    brief = BRIEFS[page_key]
    st.markdown('<p class="ssi-kicker">Evaluation</p>', unsafe_allow_html=True)
    for key, title in _PROMPTS:
        with st.expander(title, expanded=False, key=f"eval-{page_key}-{key}"):
            st.write(brief[key])
