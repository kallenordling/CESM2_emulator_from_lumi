#!/usr/bin/env python3
"""Global-mean TREFHT decomposition of a full component-model eval (train-components).

For every components_<exp>.npz in EVAL_DIR (written by eval_aero.py with
COMPONENT_FULL_EVAL=1) this writes the area-weighted global mean of each term,
in degC relative to the component baseline C (CESM2 training hist 1850-1900):

    model:  ghg, aaer, bmb, ee  = 21 * s*mean_K(f_c)          (from the npz)
            total               = member mean of TREFHT_<exp>.nc - (21 C + 4.5)
            int                 = total - (ghg + aaer + bmb + ee)
    cesm2:  ghg, aaer, bmb, ee  = 21 * (M_c - C)              (component_targets mean_<c>.nc,
                                                               only for the hist / ssp370 years)
            total               = cesm_anom_degC from global_mean_anomaly.csv
            int                 = total - sum of the four

SF experiments present as TREFHT_<sf>.nc are written as a single-term row (the
model output IS that component). TREFHT normalisation is (T - 4.5) / 21
(NORM_FN in data/component_targets.py). Run where the eval lives (LUMI):

    python analysis/component_decomp.py EVAL_DIR COMPONENT_DIR OUT.csv
"""
import csv
import glob
import os
import sys

import numpy as np
import xarray as xr

SF = ("ghg", "aaer", "bmb", "ee")
A, B = 21.0, 4.5                       # TREFHT: degC = A * norm + B

ev, cdir, out = sys.argv[1:4]
base = xr.open_dataset(os.path.join(cdir, "baseline.nc"))["TREFHT"].values
lat = xr.open_dataset(os.path.join(cdir, "baseline.nc"))["lat"].values
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, base.shape[-1]))
gm = lambda a: (a * w).sum((-2, -1)) / w.sum()
C_degC = gm(A * base + B)

M = {}
for c in SF:
    with xr.open_dataset(os.path.join(cdir, f"mean_{c}.nc")) as d:
        M[c] = (d["year"].values.astype(int), A * (gm(d["TREFHT"].values) - gm(base)),
                d.attrs.get("synthetic_from", None) or d.attrs.get("synthetic", None))

cesm_tot = {}
p = os.path.join(ev, "global_mean_anomaly.csv")
if os.path.exists(p):
    for r in csv.DictReader(open(p)):
        if r["cesm_anom_degC"] not in ("", "nan"):
            cesm_tot[(r["experiment"], int(r["year"]))] = float(r["cesm_anom_degC"])


def model_total(exp):
    with xr.open_dataset(os.path.join(ev, f"TREFHT_{exp}.nc")) as d:
        v = [k for k in d.data_vars if k.endswith("_model")][0]
        x = d[v].mean("member").values
        return d["year"].values.astype(int), gm(x) - C_degC


rows = []
for f in sorted(glob.glob(os.path.join(ev, "components_*.npz"))):
    exp = os.path.basename(f)[len("components_"):-4]
    z = np.load(f)
    yrs = z["years"].astype(int)
    parts = {c: A * gm(z[c][:, 0]) for c in SF}
    ty, tot = model_total(exp)
    assert np.array_equal(ty, yrs), (exp, ty[:3], yrs[:3])
    for i, y in enumerate(yrs):
        r = dict(exp=exp, year=y, source="model", **{c: parts[c][i] for c in SF})
        r["total"] = tot[i]
        r["int"] = tot[i] - sum(parts[c][i] for c in SF)
        rows.append(r)
        if exp in ("hist", "ssp370") and (exp, y) in cesm_tot:
            cc = {}
            for c in SF:
                my, mv, _ = M[c]
                j = np.where(my == y)[0]
                cc[c] = float(mv[j[0]]) if len(j) else np.nan
            t = cesm_tot[(exp, y)]
            rows.append(dict(exp=exp, year=y, source="cesm2", **cc, total=t,
                             int=t - sum(cc.values())))
    print(f"{exp}: {len(yrs)} years; last year ghg {parts['ghg'][-1]:+.2f} aaer {parts['aaer'][-1]:+.2f} "
          f"bmb {parts['bmb'][-1]:+.2f} ee {parts['ee'][-1]:+.2f} int {rows[-1 if exp not in ('hist','ssp370') else -2]['int']:+.2f} "
          f"total {tot[-1]:+.2f}")

for c in SF:                       # the SF experiments themselves (model output = that component)
    p = os.path.join(ev, f"TREFHT_{c}.nc")
    if not os.path.exists(p):
        continue
    ty, tot = model_total(c)
    for i, y in enumerate(ty):
        rows.append(dict(exp=c, year=y, source="model", **{k: (tot[i] if k == c else 0.0) for k in SF},
                         int=0.0, total=tot[i]))
        my, mv, _ = M[c]
        j = np.where(my == y)[0]
        if len(j):
            rows.append(dict(exp=c, year=y, source="cesm2", **{k: (float(mv[j[0]]) if k == c else 0.0) for k in SF},
                             int=0.0, total=float(mv[j[0]])))

with open(out, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=["exp", "year", "source", *SF, "int", "total"])
    wr.writeheader()
    for r in rows:
        wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
print("wrote", out, len(rows), "rows")
