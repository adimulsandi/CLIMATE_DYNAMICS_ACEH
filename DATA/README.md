# Data access and input format

No source observations or upstream climate index data are distributed in this repository. The analysis uses an author-supplied, combined historical series for Aceh Besar (January 1991–December 2024). Obtain the workbook through the authors and authorized data providers, subject to applicable access conditions. The record is attributed to BMKG and the climate index series are supplied under the listed column labels. Exact climate-index product versions, transformations, station details and historical release dates remain to be confirmed; this repository does not establish upstream provenance or operational availability.

Place the authorized workbook locally at `DATA/RAW/Aceh_1_DataDasarian.xlsx`, worksheet `DASARIAN`. Do not commit it to Git. No download code for the underlying inputs is provided.

Expected schema:

| Column | Description |
|---|---|
| TanggalDasarian | Date of start of interval (1st, 11th, 21st) |
| Tahun | Calendar year |
| Bulan | Calendar month (1–12) |
| Dasarian | Sequential dasarian in calendar year (1–36) |
| CH | Rainfall accumulated over the interval (mm; supplied-data convention) |
| NINO_3.4 | Supplied Niño-3.4 index |
| DMI | Supplied Dipole Mode Index |
| AUSMI | Supplied Australian Monsoon Index |
| WNPMI | Supplied Western North Pacific Monsoon Index |
| IMI | Supplied Indian Monsoon Index |

Expected grid: 1,224 unique records (36 per year, 3 per month). The numerical scale of the stored climate indices is preserved. The primary index average is equal-dasarian; actual-day weighting is a sensitivity conditional on interval-mean indices. Values must be finite and rainfall nonnegative. Stage 01 validates these properties and records the input SHA-256; it cannot validate the original measurement or data-generation workflow.
