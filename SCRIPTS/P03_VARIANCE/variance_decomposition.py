"""Observed rainfall variance allocation; no fitted model is used.
Standalone extraction of the archived P01/P10 variance computation."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
target = root / "OUTPUT/TABLES/P03"
target.mkdir(parents=True, exist_ok=True)
season = ["R1", "R2", "D1", "D2"]
a = pd.read_csv(root / "DATA/PROCESSED/Aceh_Seasonal.csv").query("Weighting == 'equal_dasarian'")
ann = pd.read_csv(root / "DATA/PROCESSED/Aceh_Annual.csv").query("Weighting == 'equal_dasarian'")
result = []
for basis, g in a.groupby("Basis"):
    w = g.pivot(index="Year", columns="Season", values="Rainfall_mm")[season]
    y = w.sum(axis=1)
    expected = ann[ann.Basis == basis].set_index("Year").Rainfall_mm.reindex(w.index)
    assert not w.isna().any().any() and np.allclose(y, expected, rtol=0, atol=1e-8)
    c = w.cov()
    variance = y.var(ddof=1)
    share = c.sum(axis=1) / variance * 100
    assert np.isclose(c.to_numpy().sum(), variance) and np.isclose(share.sum(), 100)
    result.append([basis, len(w), variance, *share])
    if basis == "Calendar":
        c["share"] = share
        c.rename_axis("Season").to_csv(target / "verified.csv")
        print(c)
pd.DataFrame(result, columns=["Basis", "n", "Variance", *season]).to_csv(target / "boundaries.csv", index=False)
