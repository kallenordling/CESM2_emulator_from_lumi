#!/usr/bin/env python3
"""Working attribution: B's learned SF pieces + an ANALYTIC interaction term (2026-12-08).

The component model's four SF pieces (ghg, aaer, bmb, ee) match their CESM2-SF runs;
its learned int does not generalise off the hist->ssp370 path (warm in ssp126/xaer).
analysis/extrapolation_checks.py showed the GHG x aerosol form passes both on-path
and off-path, so int is replaced by

    int_v(x, t) = P_v(x) * q(t),      q(t) = ghg_gm(t) * (-aaer_gm(t))   [degC^2]

Rule of the final version ("hybrid", the default): the NETWORK gives the maps and the
weather, CESM2-fitted FORMULAS give the global amplitudes:
  ghg: amplitude g(X) = a*X^p (X = cumulative CO2 / ssp370-2050, fitted to the CESM2 GHG-SF
       mean 1850-2050, analysis/extrapolation_checks.py); the correction g - ghg_gm is
       spread with CESM2's GHG pattern (per-cell regression on G).
  int: amplitude c*q with c = gm(P); the map is the LEARNED int rescaled to it
       (its shape tracks the post-2050 state, e.g. Arctic sea-ice loss, which a fixed P
       extrapolated from <= 2050 does not), fixed P where the learned gm < 0.05 degC.
--mode fixed uses int = P*q and the model's ghg unchanged (first version).

  P_v   per-cell regression (through 0) of CESM2's int map,
        int = ALL - sum_k (M_k - C), on CESM2's q, over 1850-2050 (training members;
        TREFHT and, when the series file has it, PRECT in normalised units)
  q(t)  from the EMULATOR's own global-mean ghg and aaer pieces of each experiment

Experiment total = C + ghg + aaer + bmb + ee + int_new. The members keep their
weather: member_new = member_old + (int_new - int_old_mean) (not written here).

Writes into --out:
  attribution_gm.csv     exp, year, source (model | cesm2), ghg aaer bmb ee int total, int_old
                         (degC; plot with analysis/plot_component_decomp.py)
  int_pattern.nc         P_TREFHT (degC per degC^2), P_PRECT (norm units per degC^2)
  attribution_checks.txt global decadal bias old vs new; hist/ssp370 map scores vs CESM2 ALL

    python analysis/fixed_int_attribution.py --data ~/mnt/lumi_sc3/emulator_data \
        --series analysis/interaction_out/interaction_series_v2.npz \
        --eval .../full_ep0661_emafix --truth .../global_mean_anomaly.csv --out DIR
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

import extrapolation_checks as XC

DEGC = 21.0
SF = ("ghg", "aaer", "bmb", "ee")
FIT = (1850, 2050)
EXPS = ("hist", "ssp370", "ssp245", "ssp126", "xaer", "ssp370-126aer")


def gm_fn(lat, nlon):
    w = np.cos(np.deg2rad(lat))
    w = w / (w.sum() * nlon)
    return lambda f: np.tensordot(f, w, axes=([-2], [0])).sum(-1)


def pattern_corr(a, b, w2):
    a = a - np.sum(w2 * a)
    b = b - np.sum(w2 * b)
    return float(np.sum(w2 * a * b) / np.sqrt(np.sum(w2 * a * a) * np.sum(w2 * b * b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("hybrid", "fixed"), default="hybrid")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = []

    # ── CESM2 int maps and the fit ───────────────────────────────────────────
    S = dict(np.load(a.series))
    yrs = S["years"].astype(int)
    with xr.open_dataset(f"{a.data}/component_targets/baseline.nc") as b:
        lat, lon = b["lat"].values, b["lon"].values
        C = {v: b[v].values.astype(np.float64) for v in ("TREFHT", "PRECT")}
    gm = gm_fn(lat, len(lon))
    w2 = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    w2 = w2 / w2.sum()
    allmap = {"TREFHT": S["all_map_norm_TREFHT"] if "all_map_norm_TREFHT" in S else S["all_map_degC"] / DEGC}
    if "all_map_norm_PRECT" in S:
        allmap["PRECT"] = S["all_map_norm_PRECT"]
    vars_ = list(allmap)
    M = {}
    for k in SF:
        with xr.open_dataset(f"{a.data}/component_targets/mean_{k}.nc") as m:
            assert np.array_equal(m["year"].values.astype(int), np.arange(1850, 2051))
            M[k] = {v: m[v].values.astype(np.float64) - C[v][None] for v in vars_}
    n = 201                                                  # 1850-2050
    assert yrs[0] == 1850 and yrs[n - 1] == 2050
    ghg_c = gm(M["ghg"]["TREFHT"]) * DEGC
    aer_c = gm(M["aaer"]["TREFHT"]) * DEGC
    q_c = ghg_c * -aer_c
    P = {}
    for v in vars_:
        INT = allmap[v][:n].astype(np.float64) - sum(M[k][v] for k in SF)
        P[v] = np.tensordot(q_c, INT, axes=(0, 0)) / np.sum(q_c ** 2)
        resid = INT - q_c[:, None, None] * P[v][None]
        scale = DEGC if v == "TREFHT" else 1.0
        int_gm = gm(INT) * scale
        rep.append(f"[fit] {v}: P global mean {gm(P[v]) * scale:+.4f} per degC^2; CESM2 int gm "
                   f"2000s {int_gm[150:160].mean():+.3f} 2040s {int_gm[190:200].mean():+.3f}; fitted "
                   f"{(gm(P[v]) * scale * q_c)[150:160].mean():+.3f} / {(gm(P[v]) * scale * q_c)[190:200].mean():+.3f}; "
                   f"2040s map corr fit vs CESM2 {pattern_corr(P[v] * q_c[190:200].mean(), INT[190:200].mean(0), w2):.3f}")
    # GHG pattern (per degC of GHG global warming) and the power law g(X)
    Pg = {v: np.tensordot(ghg_c, M["ghg"][v], axes=(0, 0)) / np.sum(ghg_c ** 2) for v in vars_}
    co2 = XC.scen_series(a.data, "CO2")
    ref = co2["ssp370"][2050]
    Xg = np.array([co2["ghg"][y] for y in range(1850, 2051)]) / ref
    (pa, pp), _ = curve_fit(lambda X, a_, p_: a_ * np.abs(X) ** p_, Xg, ghg_c, p0=[2.5, 0.7], maxfev=20000)
    rep.append(f"[fit] ghg power law g = {pa:.3f} * X^{pp:.3f}; GHG pattern gm "
               f"{gm(Pg['TREFHT']) * DEGC:.3f} degC per degC (TREFHT; 1 by construction)")
    cond_of = {"hist": "hist", "ssp370": "ssp370", "ssp245": "ssp245", "ssp126": "ssp126",
               "xaer": "xaer", "ssp370-126aer": "ssp370-126aer"}
    xr.Dataset({f"P_{v}": (("lat", "lon"), (P[v] * (DEGC if v == "TREFHT" else 1.0)).astype(np.float32))
                for v in vars_}, coords=dict(lat=lat, lon=lon),
               attrs=dict(description="int = P * ghg_gm*(-aaer_gm); TREFHT degC per degC^2, PRECT "
                                      "normalised (standardised log1p) per degC^2; fit 1850-2050 CESM2 "
                                      "training members", built_by="analysis/fixed_int_attribution.py")
               ).to_netcdf(os.path.join(a.out, "int_pattern.nc"))

    # ── apply to the emulator's pieces ───────────────────────────────────────
    truth = defaultdict(dict)
    for r in csv.DictReader(open(a.truth)):
        truth[r["experiment"]][int(r["year"])] = float(r["cesm_anom_degC"])
    rows = []
    maps = {}
    for exp in EXPS:
        f = os.path.join(a.eval, f"components_{exp}.npz")
        if not os.path.exists(f):
            rep.append(f"[skip] {exp}: no {f}")
            continue
        z = np.load(f)
        ey = z["years"].astype(int)
        tv = list(z["target_vars"])
        iT = tv.index("TREFHT")
        pc = {k: gm(z[k][:, iT].astype(np.float64)) * DEGC for k in (*SF, "int")}
        cP = gm(P["TREFHT"]) * DEGC
        if a.mode == "hybrid":
            X = np.array([co2[cond_of[exp]][y] for y in ey]) / ref
            g_new = pa * np.abs(X) ** pp
            dg = g_new - pc["ghg"]                       # spread with the CESM2 GHG pattern
        else:
            g_new, dg = pc["ghg"], np.zeros(len(ey))
        q = g_new * -pc["aaer"]
        int_new = cP * q
        use_ratio = (pc["int"] > 0.05) if a.mode == "hybrid" else np.zeros(len(ey), bool)
        ratio = np.where(use_ratio, int_new / np.where(use_ratio, pc["int"], 1.0), 0.0)
        tot = g_new + pc["aaer"] + pc["bmb"] + pc["ee"] + int_new
        for i, y in enumerate(ey):
            rows.append(dict(exp=exp, year=y, source="model", ghg=g_new[i], aaer=pc["aaer"][i],
                             bmb=pc["bmb"][i], ee=pc["ee"][i], int=int_new[i], total=tot[i],
                             int_old=pc["int"][i], ghg_old=pc["ghg"][i]))
        # decadal maps for the on-path map check
        if exp in ("hist", "ssp370"):
            for v in vars_:
                iv = tv.index(v)
                # Pg: normalised units per degC of GHG global warming; dg in degC
                ghg_map = z["ghg"][:, iv].astype(np.float64) + dg[:, None, None] * Pg[v][None]
                int_map = np.where(use_ratio[:, None, None], z["int"][:, iv] * ratio[:, None, None],
                                   (q / 1.0)[:, None, None] * P[v][None])
                sf_rest = sum(z[k][:, iv].astype(np.float64) for k in ("aaer", "bmb", "ee"))
                new = ghg_map + sf_rest + int_map
                old = z["ghg"][:, iv] + sf_rest + z["int"][:, iv]
                for d0 in ((1980, 2000) if exp == "hist" else (2020, 2040, 2060, 2090)):
                    m = (ey >= d0) & (ey <= d0 + 9)
                    if m.sum() < 10:
                        continue
                    maps[(v, d0)] = (new[m].mean(0), old[m].mean(0), z["int"][m, iv].mean(0),
                                     int_map[m].mean(0))
    # CESM2 rows: SF means (<=2050), int, total = truth csv
    for exp in ("hist", "ssp370"):
        for i, y in enumerate(range(1850, 2051)):
            if (exp == "hist") != (y <= 2014):
                continue
            sfv = {k: float(gm(M[k]["TREFHT"][i]) * DEGC) for k in SF}
            allv = float(gm(allmap["TREFHT"][i]) * DEGC)
            rows.append(dict(exp=exp, year=y, source="cesm2", **sfv, int=allv - sum(sfv.values()),
                             total=truth[exp].get(y, np.nan), int_old=""))
    with open(os.path.join(a.out, "attribution_gm.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["exp", "year", "source", *SF, "int", "total", "int_old",
                                            "ghg_old"], restval="")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    # ── global decadal bias, old learned int vs analytic int ─────────────────
    rep.append(f"\n[global] mode={a.mode}: decadal bias vs CESM2 held-out members (degC); old = B as "
               f"trained (learned ghg + int), new = formula amplitudes")
    want = dict(hist=(1950, 1980, 2000), ssp370=(2020, 2040, 2060, 2090), ssp245=(2020, 2050, 2090),
                ssp126=(2020, 2050, 2090), xaer=(1960, 2000, 2040), **{"ssp370-126aer": (2040, 2070)})
    by = defaultdict(dict)
    for r in rows:
        if r["source"] == "model":
            by[r["exp"]][r["year"]] = r
    for exp, decs in want.items():
        if exp not in by:
            continue
        parts = []
        for d0 in decs:
            ys = [y for y in range(d0, d0 + 10) if y in by[exp] and y in truth[exp]]
            if not ys:
                continue
            tr = np.mean([truth[exp][y] for y in ys])
            old = np.mean([by[exp][y]["total"] - by[exp][y]["int"] + by[exp][y]["int_old"]
                           - by[exp][y]["ghg"] + by[exp][y]["ghg_old"] for y in ys])
            new = np.mean([by[exp][y]["total"] for y in ys])
            io = np.mean([by[exp][y]["int_old"] for y in ys])
            ino = np.mean([by[exp][y]["int"] for y in ys])
            go = np.mean([by[exp][y]["ghg_old"] for y in ys])
            gn = np.mean([by[exp][y]["ghg"] for y in ys])
            parts.append(f"{d0}s old {old - tr:+.2f} new {new - tr:+.2f} (ghg {go:+.2f}->{gn:+.2f}, "
                         f"int {io:+.2f}->{ino:+.2f})")
        rep.append(f"  {exp:14s} " + " | ".join(parts))

    # ── on-path maps vs CESM2 ALL (training members) ─────────────────────────
    rep.append("\n[maps] hist/ssp370 decadal mean vs CESM2 ALL ensemble mean (training members); "
               "RMSE in degC (TREFHT) / norm units (PRECT)")
    for (v, d0), (new, old, iold, inew) in sorted(maps.items()):
        i0 = d0 - 1850
        tr = allmap[v][i0:i0 + 10].astype(np.float64).mean(0)
        sc = DEGC if v == "TREFHT" else 1.0
        rm = lambda x: float(np.sqrt(np.sum(w2 * (x - tr) ** 2)) * sc)
        line = (f"  {v:6s} {d0}s  total RMSE old {rm(old):.3f} new {rm(new):.3f} | corr old "
                f"{pattern_corr(old, tr, w2):.3f} new {pattern_corr(new, tr, w2):.3f}")
        if d0 <= 2040:
            ic = allmap[v][i0:i0 + 10].astype(np.float64).mean(0) - sum(M[k][v][i0:i0 + 10].mean(0) for k in SF)
            line += (f" | int corr vs CESM2 int: old {pattern_corr(iold, ic, w2):.3f} "
                     f"new {pattern_corr(inew, ic, w2):.3f}")
        rep.append(line)
    txt = "\n".join(rep)
    print(txt)
    open(os.path.join(a.out, "attribution_checks.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
