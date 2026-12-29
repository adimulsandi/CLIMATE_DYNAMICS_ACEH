# Reproduction check for the publication-code candidate

## Scope and results

A fresh isolated copy of this code was executed against the authorized source workbook using Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8 and openpyxl 3.1.5. The data were kept outside the distributed code archive. The run used `--skip-stl` because statsmodels was not installed in the verification environment.

- The 11 input-integrity checks passed; 1,224 observations and 200 aligned aggregation-year/weighting combinations.
- Independent variance decomposition and all numerical stages for aggregation, regression, antecedent-window and robustness analysis completed.
- All 11 main table CSVs and 3 supplementary table CSVs were generated from recalculated values. Their dimensions, column labels and all 875 data cells agreed with the archived manuscript-candidate exports (as rounded for publication; numeric comparison tolerates equivalent string representations).
- Figures 2 and S1 were independently regenerated as 600 dpi PNG and vector PDF. Their plotting data and rendered layout were checked.
- Figure 1 and STL.csv are not independently regenerated in this environment. The original STL call and plotted components are retained in stage 15, including 36 observations/year, spans 13/61/37, robust fitting, 2 inner and 15 outer iterations. A full run in an environment with compatible statsmodels remains necessary to verify that figure.
- Upstream measurement, product provenance and legal access conditions have not been verified. The code begins from the supplied combined workbook, not the original observation or reanalysis products.

## Differences from the archived research pipeline

Original analysis functions and numerical settings were retained for the reproduced results. The stage 06 private team-table comparison was removed, while the associations, robust errors and specification analyses were regenerated. The variance routine extracts the original covariance calculation into an independent script. Internal document and checkpoint wrappers are not required; the runner performs analysis in order and the export script reproduces the final table transformations. Stage 13 retains both figure calculations but not a Word draft; stage 14 retains validation and tabulated results but not a Word draft. Stage 15 retains diagnostic and STL calculations, separates optional STL, and avoids document generation. Extra interim figures not in the final manuscript are not included in the public pipeline.

## Release limitation

This is a candidate for author review, not an archival final release or a declaration that permission for redistribution has been granted. The actual final release should repeat the full workflow, including STL, and be checked against the version of the manuscript ultimately submitted. Do not commit the authorized workbook, derived data, generated outputs, confidential review materials, or author-specific internal documents.

## Full reproduction test - 2026-12-30

The complete publication pipeline was successfully executed
on Windows using Python 3.12 and statsmodels 0.15.0.

- All input-integrity checks passed.
- The full workflow, including STL decomposition, completed.
- All 14 CSV tables and three PNG/PDF figure pairs were generated.
- The reported key numerical results matched the previous analysis
  at the reported precision.
- The Git working tree remained clean after execution.
- Final visual inspection and manuscript alignment remain pending.
- Restricted research data and generated outputs were not committed.

