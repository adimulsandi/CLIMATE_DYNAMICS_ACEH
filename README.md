[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25772777.svg)](https://doi.org/10.5281/zenodo.25772777)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25772778.svg)](https://doi.org/10.5281/zenodo.25772778)

# Climate dynamics and seasonal rainfall in Aceh Besar

Reproducibility code for *Seasonal climate associations and the limits of antecedent rainfall prediction in Aceh Besar, Indonesia* (manuscript under revision for Climate Dynamics).

This research-code candidate reproduces the analyses from the combined dasarian workbook covering January 1991–December 2024, not the creation of the upstream observation or climate-index products. It separates calendar-year accounting, contiguous seasonal windows, contemporaneous association, controlled aggregation experiments and retrospective antecedent prediction.

## Input data

The rainfall and climate-index data are **not included**. See [DATA/README.md](DATA/README.md) for the required authorized workbook, worksheet, schema and limitations. Input data and all generated results are ignored by Git. Do not add them to the public repository without authorization.

## Environment and execution

Use Python 3.12 in an isolated environment. The numerical requirements in `requirements.txt` use the versions exercised in the independent reproduction check, with a compatible statsmodels range for the STL figure. The full figure workflow requires statsmodels. Fonts may differ slightly across machines.

Windows PowerShell (from repository root):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_reproduction.py
```

On Linux/WSL (from repository root, using Python 3.12):

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_reproduction.py
```

Scripts discover the project root from their location; no absolute machine-specific paths are required. A reproduction requires the authorized workbook at the specified path. The runner exits nonzero at the first failed step. It may overwrite analysis outputs in this repository's local OUTPUT; use a separate directory for a new independent run and preserve earlier results. If statsmodels is unavailable, `python run_reproduction.py --skip-stl` calculates the complete tables and Figures 2 and S1, but does **not** draw Figure 1 or produce the STL decomposition CSV. The default run is the full workflow.

## Script map

| Analysis | Files / directory | Exhibits |
|---|---|---|
| Integrity and seasonal aggregation | P01_DATA_AUDIT, 01–02 | Inputs to all analyses |
| Observed variance and covariance allocation | P03_VARIANCE/variance_decomposition.py | Tables 3–4 |
| Concurrent associations and slope comparisons | P04_REGRESSION, 06–08 | Tables 5–6, sensitivity results, Fig. S1 source |
| Controlled aggregation and error budgets | P05_AGGREGATION, 03–04 | Tables 7–9, paired contrasts and sensitivities |
| Antecedent prediction, bootstrap, figure generation | P06, 10–13 (design/models/report helpers) | Table 10, Fig. 2, Table S1 and Fig. S1 |
| Robustness and alternate specifications | P07/14_validation.py | Table 11 and Table S2 |
| Rainfall summary, MK/Sen/Pettitt, STL | P08/15_statistics.py | Tables 1–2, Table S3, Fig. 1 |
| Exhibit formatting and export | PUBLICATION/export_exhibits.py | All 14 CSV tables and 3 PNG/PDF figure pairs |

Run order follows `run_reproduction.py`; statement of script number is not the same as package number. The original archive has additional scripts for interim figures, metadata compilation, reviewer responses, document layout and checkpoints, which are intentionally excluded.

## Outputs

On successful full execution:

- `OUTPUT/PUBLICATION/Tables/Table01.csv` through `Table11.csv`.
- `OUTPUT/PUBLICATION/Tables/TableS1.csv` through `TableS3.csv`.
- `OUTPUT/PUBLICATION/Figures/Fig1.png`, `Fig2.png`, `FigS1.png` and corresponding vector PDFs (600 dpi raster copies).
- Additional local predictions, diagnostic tables, bootstrap results and audit logs in `OUTPUT/TABLES` and `OUTPUT/LOGS`.

The public repository is intended to contain only source code and documentation, not the generated data tables or figures. Reported figure/table numbering refers to the current revision candidate; it should be reconciled with any further revision at publication. The source code is released under the MIT License. No distribution licence for the research data is granted.

## Analytical scope

The primary aggregation uses equal-dasarian climate-index means and calendar rainfall sums. Calendar R1 joins January with October–December in the same year; antecedent R1 spans October of the preceding year through January of the labelled year. Earlier predictors are not asserted to be operationally available because historical release dates remain unknown. Only expanding forward validation respects strict chronology. The other holdouts are retrospective sensitivity analyses. The pairwise resampling intervals share test years and condition on fitted estimates. NumPy random seeds and archived analysis parameters have been retained.

For the code preparation and verification performed for this candidate, see [REPRODUCTION_CHECK.md](REPRODUCTION_CHECK.md). Independent verification of data provenance and permission to redistribute the input remain outside the scope of the numerical workflow.
