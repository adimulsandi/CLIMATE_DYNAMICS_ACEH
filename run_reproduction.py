#!/usr/bin/env python3
"""Run analysis and export manuscript exhibits from an authorized local workbook."""
from pathlib import Path
import argparse
import importlib.util
import os
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--skip-stl", action="store_true", help="Reproduce tables and Figures 2/S1, but not the STL Figure 1.")
args = parser.parse_args()
root = Path(__file__).resolve().parent
os.chdir(root)
raw = root / "DATA/RAW/Aceh_1_DataDasarian.xlsx"
if not raw.is_file():
    sys.exit("Required authorized workbook missing: DATA/RAW/Aceh_1_DataDasarian.xlsx. Read DATA/README.md.")
deps = ["numpy", "pandas", "scipy", "matplotlib", "openpyxl"]
if not args.skip_stl: deps.append("statsmodels")
missing = [m for m in deps if importlib.util.find_spec(m) is None]
if missing: sys.exit("Missing dependencies: " + ", ".join(missing) + ". Install requirements.txt in a separate environment.")
for k in range(1,9):
    for d in ["TABLES","LOGS","FIGURES"]:
        (root/"OUTPUT"/d/f"P{k:02}").mkdir(parents=True,exist_ok=True)

# Numbered scripts preserve the archived names and dependencies. P03 and
# export_exhibits.py replace the internal document/checkpoint wrappers.
steps = [
" P01_DATA_AUDIT/01_data_audit.py",
" P01_DATA_AUDIT/02_prepare_aggregation.py",
" P03_VARIANCE/variance_decomposition.py",
" P05_AGGREGATION/03_run_aggregation_experiments.py",
" P05_AGGREGATION/04_p05_uncertainty_sensitivity.py",
" P04_REGRESSION/06_p04_coefficient_audit.py",
" P04_REGRESSION/07_p04_signal_mechanism.py",
" P04_REGRESSION/08_p04_model_sensitivity.py",
" P06/10_p06_prepare_lagged_predictors.py",
" P06/11_p06_run_lagged_experiments.py",
" P06/12_p06_uncertainty_sensitivity.py",
" P06/13_p06_publication_figures.py",
" P07/14_validation.py",
" P08/15_statistics.py",
" PUBLICATION/export_exhibits.py",
]
for step in steps:
    path = root/"SCRIPTS"/step.strip()
    opts = ["--skip-stl"] if args.skip_stl and path.name in ("15_statistics.py", "export_exhibits.py") else []
    print(f"\n=== Running {path.relative_to(root)} ===", flush=True)
    try: subprocess.run([sys.executable,str(path),*opts],cwd=root,check=True)
    except subprocess.CalledProcessError as e: sys.exit(f"FAILED {path.name} (exit {e.returncode}). No subsequent steps run.")
print("Finished. Inspect OUTPUT/PUBLICATION. Data and generated outputs are ignored by Git.")
