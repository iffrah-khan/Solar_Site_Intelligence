# National candidate features

This table is the 5 km candidate layer designed in `docs/INTEGRATION_DESIGN.md` and checked against `docs/INTEGRATION_PILOT_REPORT.md`. It is not a suitability score. Bare or sparse vegetation is a land-cover proportion, not a decision that the cell is suitable. A road distance is the distance to a mapped way, not proof of legal or physical access.

Rows: 35666. Columns: 52. The final assembly from checkpoints took 0.2 minutes and peaked at 296 MB. The measured build was 86 minutes for the WorldCover block pass, 3 minutes for both terrain passes, and 8 minutes for the six road-distance indexes. The highest working set observed during those stages was 352 MB, while the local-road index was in memory.

Eligible for screening, at least 1 km2 of included land: 35416. Kept but ineligible: 250. Cells with an included fraction of at least 0.98: 33832. Cells below that fraction: 1834. Two cells intersect the boundary and contain no WorldCover pixel centre, so their included area is zero; they stay in the table and are ineligible.

Included land area sums to 866214.62 km2, the same national total as the WorldCover class-area pass. Cells with included fraction at least 0.98 range from 24.502 to 25.0444 km2. That range is the sum of WGS84 pixel areas whose centres fall in the Albers cell, so it is not exactly 25.000 km2. The smallest included area is 0.000000 km2.

POWER parents with no inventory record: 2800 cells across 34 parent ids (PWR_23.5_67.5, PWR_24.5_66.5, PWR_24.5_71.5, PWR_25.5_61.5, PWR_25.5_66.5, PWR_26.5_61.5, PWR_26.5_70.5, PWR_27.5_62.5, PWR_27.5_70.5, PWR_27.5_71.5, PWR_28.5_61.5, PWR_28.5_72.5, PWR_29.5_60.5, PWR_29.5_62.5, PWR_29.5_63.5, PWR_29.5_73.5, PWR_30.5_74.5, PWR_31.5_66.5, PWR_31.5_67.5, PWR_32.5_75.5, PWR_33.5_69.5, PWR_33.5_74.5, PWR_34.5_69.5, PWR_34.5_70.5, PWR_34.5_74.5, PWR_34.5_75.5, PWR_34.5_76.5, PWR_34.5_77.5, PWR_35.5_71.5, PWR_35.5_77.5, PWR_36.5_71.5, PWR_36.5_76.5, PWR_37.5_74.5, PWR_37.5_75.5). These parents are missing because the 1 degree cell centre lies outside the ADM0 outline. The 5 km cells that fall in them are spread around the national edge, from 60.89 E to 77.12 E and 23.81 N to 37.06 N. Their solar fields are blank. No neighbouring value was copied.

Road groups with no segment in the network: 0 cells.

Pilot overlap: 34 of 34 ids, of which 2 are clipped by the pilot read window. On the cells the pilot read completely, the largest gaps were 0.000000 km2 of area, 0.00000041 solar units, 0.0000 degrees of mean slope, 0.0050 degrees of median slope, 0.000000 of a land-cover proportion, and 0.031 m of road distance. Solar parents were compared for every overlapping cell.

The slope median uses a 0.01 degree histogram inside the degree that contains the median rank, because the machine had about 1.4 GB free and could not hold every slope sample. The mean and the percentages below 5, 10, and 15 degrees are exact area weights. Percentages use valid slope area only. Twelve cells contain no terrain post, and 55 have no measured slope; those means stay blank and missing slope is not treated as flat. Missing slope lowers `terrain_valid_coverage_percent` where posts exist but are NoData.

Road groups: major is motorway, trunk, and their links; primary, secondary, and tertiary include their links; local is unclassified, residential, living_street, service, and road; track is track. Distances are uncapped. The pilot blanked distances beyond 30 km, and every overlapping pilot distance was inside that radius.

Features: `data/processed/integration/pakistan_candidate_features.csv`. Metadata: `data/processed/integration/pakistan_candidate_features_metadata.json`.
