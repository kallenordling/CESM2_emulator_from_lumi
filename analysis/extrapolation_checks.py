#!/usr/bin/env python3
"""Can a components model trained to 2050 extrapolate to 2100? Checks on CESM2 data only.

Step 1 of the "train to 2050" plan (2026-12-08). Nothing here touches the emulator
except check 4, which borrows the B2100 ep661 aaer piece where CESM2 has no truth.

  1  g:   is the GHG-only global response one function of cumulative CO2?
          fit 1850-2020 on the GHG SF training-member mean, test 2021-2050 on the
          same mean AND on the held-out GHG members.
  2  P:   is the GHG warming pattern stable? per-cell regression on G over
          1850-2020, predict the 2041-2050 map; TREFHT and PRECT; PRECT also with a
          second (CO2) predictor. Compared with the decadal-mean noise floor.
  3  int: which form of the interaction holds? int = ALL - ghg - aaer - bmb - ee
          (training members, 1850-2050). fit 1850-2020, test 2021-2050 and on xaer
          (no anthropogenic aerosols: int_xaer = xaer - ghg - bmb - ee).
  4  combined: ghg from g(cumCO2) + aaer (CESM2 SF mean <= 2050, else emulator)
          + bmb/ee + int form, summed, vs the CESM2 totals of ssp370, ssp245,
          ssp126 and RAMIP.

Inputs (all existing):
  analysis/interaction_out/interaction_series.npz   (analysis/interaction_series.py)
  $D/component_targets/{baseline,mean_ghg}.nc
  $D/emissions_*_co2fix_bbv.nc                       (cond, global sums)
  --truth   eval global_mean_anomaly.csv (CESM2 held-out members, per exp/year)
  --pieces  component_decomp_gm.csv of a component eval (model rows: aaer)

    python analysis/extrapolation_checks.py --data ~/mnt/lumi_sc3/emulator_data \
        --truth .../global_mean_anomaly.csv --pieces .../component_decomp_gm.csv --out DIR
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

DEGC = 21.0
FIT = (1850, 2020)
TEST = (2021, 2050)
HERE = os.path.dirname(os.path.abspath(__file__))


# ── inputs ───────────────────────────────────────────────────────────────────
def cond_global(D, stem, var):
    f = [x for x in glob.glob(f"{D}/emissions_{stem}*co2fix_bbv.nc") if "to2100" not in x
         and "comp-" not in x]
    assert len(f) == 1, (stem, f)
    with xr.open_dataset(f[0]) as ds:
        return dict(zip(ds["year"].values.astype(int), ds[var].sum(("lat", "lon")).values.astype(float)))


def scen_series(D, var):
    """Global cond sums per scenario, hist prepended to the SSPs (years -> value)."""
    h = cond_global(D, "hist_only", var)
    out = {"hist": h}
    for name, stem in [("ghg", "ghg_only"), ("xaer", "xaer_only")]:
        out[name] = cond_global(D, stem, var)
    for name, stem in [("ssp370", "ssp370_only"), ("ssp245", "ssp245_only"),
                       ("ssp126", "ssp126_only"), ("ssp370-126aer", "ssp370co2_ssp126aer_bc_2015-2079")]:
        out[name] = {**h, **cond_global(D, stem, var)}
    return out


def read_csv_series(path, key_exp, key_val, filt=None):
    d = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if filt and not filt(r):
            continue
        v = r[key_val]
        if v not in ("", "nan"):
            d[r[key_exp]][int(r["year"])] = float(v)
    return d


def arr(dct, years):
    return np.array([dct.get(int(y), np.nan) for y in years], dtype=float)


def dec(years, x, lo, hi):
    m = (years >= lo) & (years <= hi)
    return np.nanmean(x[m])


def rmse(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def decadal(years, x, lo, hi):
    return np.array([dec(years, x, d, d + 9) for d in range(lo, hi + 1, 10)])


def lsq(X, y):
    m = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    c, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
    return c


# ── check 1: g(cumCO2) ───────────────────────────────────────────────────────
def check_g(S, co2, truth, rep):
    yrs = S["years"]
    yr = yrs[yrs <= 2050]
    G = S["ghg"][: len(yr)]
    X = arr(co2["ghg"], yr) / co2["ssp370"][2050]          # 1.0 = ssp370's 2050 level
    Gho = arr(truth["ghg"], yr)                             # held-out GHG members
    fit = (yr >= FIT[0]) & (yr <= FIT[1])
    tst = (yr >= TEST[0]) & (yr <= TEST[1])
    forms = {
        "a*X (TCRE, through 0)":      lambda X: np.c_[X],
        "a*X + b":                    lambda X: np.c_[X, np.ones_like(X)],
        "a*X + b*X^2 (no extrap.)":   lambda X: np.c_[X, X ** 2],
    }
    res = {}
    rep.append("\n== CHECK 1: GHG-only global response vs cumulative CO2 (X = 1 at ssp370 2050)")
    rep.append(f"   fit {FIT[0]}-{FIT[1]}, test {TEST[0]}-{TEST[1]}; decadal RMSE in degC")
    rep.append(f"   {'form':28s} {'coef':>22s} {'fit':>6s} {'test':>6s} {'test(held-out)':>15s} {'G@2050':>7s} {'G@X=2.09':>9s}")
    for name, F in forms.items():
        c = lsq(F(X)[fit], G[fit])
        p = F(X) @ c
        r_fit = rmse(decadal(yr, p, 1850, 2011), decadal(yr, G, 1850, 2011))
        r_tst = rmse(decadal(yr, p, 2021, 2041), decadal(yr, G, 2021, 2041))
        r_ho = rmse(decadal(yr, p, 2021, 2041), decadal(yr, Gho, 2021, 2041))
        g2100 = float((F(np.array([2.09])) @ c)[0])
        res[name] = dict(coef=c.tolist(), rmse_fit=r_fit, rmse_test=r_tst, rmse_test_heldout=r_ho,
                         g2050=float(p[-1]), g_at_ssp370_2100=g2100)
        rep.append(f"   {name:28s} {np.array2string(c, precision=3):>22s} {r_fit:6.3f} {r_tst:6.3f} "
                   f"{r_ho:15.3f} {p[-1]:7.2f} {g2100:9.2f}")
    nl = {"a*X^p (power)": (lambda X, a, p: a * np.abs(X) ** p, [2.5, 0.7]),
          "a*ln(1+b*X)": (lambda X, a, b: a * np.log1p(b * X), [2, 5]),
          "a*(1-exp(-b*X)) (saturating)": (lambda X, a, b: a * (1 - np.exp(-b * X)), [3, 1])}
    for name, (F, p0) in nl.items():
        c, _ = curve_fit(F, X[fit], G[fit], p0=p0, maxfev=20000)
        p = F(X, *c)
        r_fit = rmse(decadal(yr, p, 1850, 2011), decadal(yr, G, 1850, 2011))
        r_tst = rmse(decadal(yr, p, 2021, 2041), decadal(yr, G, 2021, 2041))
        r_ho = rmse(decadal(yr, p, 2021, 2041), decadal(yr, Gho, 2021, 2041))
        g2100 = float(F(2.09, *c))
        res[name] = dict(coef=c.tolist(), rmse_fit=r_fit, rmse_test=r_tst, rmse_test_heldout=r_ho,
                         g2050=float(p[-1]), g_at_ssp370_2100=g2100)
        rep.append(f"   {name:28s} {np.array2string(c, precision=3):>22s} {r_fit:6.3f} {r_tst:6.3f} "
                   f"{r_ho:15.3f} {p[-1]:7.2f} {g2100:9.2f}")
    # the plan trains to 2050: the law it would use is fitted on everything up to 2050
    al = (yr >= 1850) & (yr <= 2050)
    c50, _ = curve_fit(nl["a*X^p (power)"][0], X[al], G[al], p0=[2.5, 0.7], maxfev=20000)
    res["power_fit_to_2050"] = dict(coef=c50.tolist())
    for lo in (1950, 1980):
        w_ = (yr >= lo) & (yr <= 2050)
        cw, _ = curve_fit(nl["a*X^p (power)"][0], X[w_], G[w_], p0=[2.5, 0.7], maxfev=20000)
        res[f"power_fit_{lo}-2050"] = dict(coef=cw.tolist(), g_at_ssp370_2100=float(cw[0] * 2.09 ** cw[1]))
    rep.append(f"   power law fitted 1850-2050 (used in check 4): a={c50[0]:.3f} p={c50[1]:.3f} -> "
               f"G@X=1.38 {c50[0] * 1.38 ** c50[1]:.2f}, G@X=2.09 {c50[0] * 2.09 ** c50[1]:.2f}; window "
               f"sensitivity: 1950-2050 -> {res['power_fit_1950-2050']['g_at_ssp370_2100']:.2f}, "
               f"1980-2050 -> {res['power_fit_1980-2050']['g_at_ssp370_2100']:.2f} at X=2.09")
    rep.append(f"   CESM2 GHG 2041-50 mean: train-members {dec(yr, G, 2041, 2050):.2f}, "
               f"held-out {dec(yr, Gho, 2041, 2050):.2f} degC")
    return res, X, G


# ── check 2: pattern stability ───────────────────────────────────────────────
def check_pattern(D, G_years, G, co2X, rep):
    with xr.open_dataset(f"{D}/component_targets/baseline.nc") as b:
        C = {v: b[v].values.astype(np.float64) for v in ("TREFHT", "PRECT")}
        lat = b["lat"].values
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, C["TREFHT"].shape[1]))
    w = w / w.sum()
    with xr.open_dataset(f"{D}/component_targets/mean_ghg.nc") as m:
        yrs = m["year"].values.astype(int)
        A = {v: m[v].values.astype(np.float64) - C[v][None] for v in ("TREFHT", "PRECT")}
    assert np.array_equal(yrs, G_years[: len(yrs)])
    fit = (yrs >= FIT[0]) & (yrs <= FIT[1])
    tgt = (yrs >= 2041) & (yrs <= 2050)
    res = {}
    rep.append("\n== CHECK 2: GHG pattern stability, predict the 2041-2050 mean map from a 1850-2020 fit")
    rep.append("   (the true G is used, so this is the PATTERN error alone; norm units, TREFHT x21 = degC)")
    rep.append(f"   {'var / predictors':30s} {'corr':>6s} {'RMSE':>7s} {'noise':>7s} {'signal':>7s}")
    pw = lambda a, b: float(np.sum(w * (a - np.sum(w * a)) * (b - np.sum(w * b))) /
                            np.sqrt(np.sum(w * (a - np.sum(w * a)) ** 2) * np.sum(w * (b - np.sum(w * b)) ** 2)))
    for v in ("TREFHT", "PRECT"):
        Y = A[v].reshape(len(yrs), -1)
        cases = {"G": np.c_[G[: len(yrs)]]}
        if v == "PRECT":
            cases["G + cumCO2"] = np.c_[G[: len(yrs)], co2X[: len(yrs)]]
        truth = Y[tgt].mean(0)
        for cn, Xp in cases.items():
            c, *_ = np.linalg.lstsq(Xp[fit], Y[fit], rcond=None)
            resid = Y[fit] - Xp[fit] @ c
            noise = np.sqrt(np.sum(w.ravel() * resid.var(0) / tgt.sum()))   # decadal-mean noise floor
            pred = (Xp[tgt] @ c).mean(0)
            err = np.sqrt(np.sum(w.ravel() * (pred - truth) ** 2))
            sig = np.sqrt(np.sum(w.ravel() * truth ** 2))
            r = pw(pred.reshape(w.shape), truth.reshape(w.shape))
            res[f"{v}:{cn}"] = dict(corr=r, rmse=float(err), noise=float(noise), signal=float(sig))
            rep.append(f"   {v + ' / ' + cn:30s} {r:6.3f} {err:7.4f} {noise:7.4f} {sig:7.4f}")
        # drift: pattern fitted early vs late
        e = (yrs >= 1850) & (yrs <= 2000)
        l = (yrs >= 2001) & (yrs <= 2050)
        Pe = np.linalg.lstsq(np.c_[G[: len(yrs)]][e], Y[e], rcond=None)[0][0]
        Pl = np.linalg.lstsq(np.c_[G[: len(yrs)]][l], Y[l], rcond=None)[0][0]
        rd = pw(Pe.reshape(w.shape), Pl.reshape(w.shape))
        res[f"{v}:drift_corr_1850-2000_vs_2001-2050"] = rd
        rep.append(f"   {v}: pattern 1850-2000 vs 2001-2050 corr {rd:.3f}, "
                   f"global ratio late/early {np.sum(w.ravel() * Pl) / np.sum(w.ravel() * Pe):.3f}")
    return res


# ── check 3: int form ────────────────────────────────────────────────────────
def int_forms():
    return {
        "k*ghg":                  lambda d: np.c_[d["ghg"]],
        "c*ghg*(-aaer)":          lambda d: np.c_[d["ghg"] * -d["aaer"]],
        "k*ghg + c*ghg*(-aaer)":  lambda d: np.c_[d["ghg"], d["ghg"] * -d["aaer"]],
        "c*(-aaer)":              lambda d: np.c_[-d["aaer"]],
        "k*cumCO2":               lambda d: np.c_[d["X"]],
        "c*cumCO2*SUL":           lambda d: np.c_[d["X"] * d["SUL"]],
        "zero (no int)":          lambda d: np.zeros((len(d["ghg"]), 1)),
    }


def check_int(S, co2, sul, truth, rep):
    yrs = S["years"]
    n = int(np.sum(yrs <= 2050))
    yr = yrs[:n]
    ref = co2["ssp370"][2050]
    sref = max(sul["ssp370"].values())
    d = dict(ghg=S["ghg"][:n], aaer=S["aaer"][:n], bmb=S["bmb"][:n], ee=S["ee"][:n],
             X=arr(co2["ssp370"], yr) / ref, SUL=arr(sul["ssp370"], yr) / sref)
    INT = S["all"][:n] - d["ghg"] - d["aaer"] - d["bmb"] - d["ee"]
    # xaer: no anthropogenic aerosols -> aaer = 0 by construction
    xa = arr(truth["xaer"], yr)
    INTx = xa - d["ghg"] - d["bmb"] - d["ee"]
    dx = dict(d, aaer=np.zeros(n), X=arr(co2["xaer"], yr) / ref, SUL=arr(sul["xaer"], yr) / sref)
    fit = (yr >= FIT[0]) & (yr <= FIT[1])
    res = {}
    rep.append("\n== CHECK 3: interaction int = ALL - ghg - aaer - bmb - ee (training members)")
    rep.append(f"   CESM2 int decadal: " + " ".join(f"{y0}s {dec(yr, INT, y0, y0 + 9):+.2f}"
                                                  for y0 in (1950, 1980, 2000, 2020, 2040)))
    rep.append(f"   CESM2 xaer int (xaer - ghg - bmb - ee): " +
               " ".join(f"{y0}s {dec(yr, INTx, y0, y0 + 9):+.2f}" for y0 in (1960, 1980, 2000, 2020, 2040)))
    rep.append(f"   {'form':24s} {'coef':>22s} {'fit':>6s} {'test':>6s} {'xaer':>6s} {'xaer 2041-50 pred/true':>24s}")
    for name, F in int_forms().items():
        Xf = F(d)
        c = lsq(Xf[fit], INT[fit]) if Xf.any() else np.zeros(Xf.shape[1])
        p = Xf @ c
        px = F(dx) @ c
        r_fit = rmse(decadal(yr, p, 1850, 2011), decadal(yr, INT, 1850, 2011))
        r_tst = rmse(decadal(yr, p, 2021, 2041), decadal(yr, INT, 2021, 2041))
        r_x = rmse(decadal(yr, px, 1920, 2041), decadal(yr, INTx, 1920, 2041))
        al = yr <= 2050
        c50 = lsq(Xf[al], INT[al]) if Xf.any() else np.zeros(Xf.shape[1])
        res[name] = dict(coef=c.tolist(), coef_to2050=c50.tolist(), rmse_fit=r_fit, rmse_test=r_tst, rmse_xaer=r_x)
        rep.append(f"   {name:24s} {np.array2string(c, precision=3):>22s} {r_fit:6.3f} {r_tst:6.3f} {r_x:6.3f} "
                   f"{dec(yr, px, 2041, 2050):+11.2f} / {dec(yr, INTx, 2041, 2050):+.2f}")
    return res, d


# ── check 4: combined global totals ──────────────────────────────────────────
def check_combined(S, co2, sul, truth, pieces, g_res, int_res, rep):
    yrs = np.arange(1850, 2101)
    ref = co2["ssp370"][2050]
    sref = max(sul["ssp370"].values())
    n50 = int(np.sum(S["years"] <= 2050))
    cesm = {k: np.r_[S[k][:n50], np.full(len(yrs) - n50, np.nan)] for k in ("aaer", "bmb", "ee")}
    held = {k: float(np.nanmean(cesm[k][(yrs >= 2041) & (yrs <= 2050)])) for k in ("bmb", "ee")}
    ga, gp = g_res["power_fit_to_2050"]["coef"]
    res = {}
    rep.append("\n== CHECK 4: summed pieces vs CESM2 totals (decadal, degC)")
    rep.append(f"   ghg = {ga:.3f}*X^{gp:.3f} (power law fitted 1850-2050); int forms refitted 1850-2050; bmb, ee = CESM2 SF means to 2050, then "
               f"held at 2041-50 (bmb {held['bmb']:+.2f}, ee {held['ee']:+.2f});")
    rep.append("   aaer = CESM2 AAER SF mean for hist/ssp370 <= 2050, else the B2100 ep661 aaer piece")
    for exp, lo, hi in [("ssp370", 2051, 2100), ("ssp245", 2015, 2100), ("ssp126", 2015, 2100),
                        ("ssp370-126aer", 2015, 2079)]:
        X = arr(co2[exp], yrs) / ref
        SUL = arr(sul[exp], yrs) / sref
        ghg = ga * np.abs(X) ** gp
        aer_m = arr(pieces[exp]["aaer"], yrs) if exp in pieces else np.full(len(yrs), np.nan)
        if exp == "ssp370":
            aaer = np.where(yrs <= 2050, cesm["aaer"], aer_m)
        else:
            aaer = np.where(yrs <= 2014, cesm["aaer"], aer_m)
        bmb = np.where(yrs <= 2050, cesm["bmb"], held["bmb"])
        ee = np.where(yrs <= 2050, cesm["ee"], held["ee"])
        tr = arr(truth[exp], yrs)
        base = ghg + aaer + bmb + ee
        dd = dict(ghg=ghg, aaer=aaer, X=X, SUL=SUL)
        rows = {}
        for name in ("zero (no int)", "k*ghg", "c*ghg*(-aaer)", "c*(-aaer)", "k*ghg + c*ghg*(-aaer)", "c*cumCO2*SUL"):
            c = np.array(int_res[name]["coef_to2050"])
            ip = int_forms()[name](dd) @ c if c.size and np.any(c) else np.zeros(len(yrs))
            tot = base + ip
            rows[name] = {f"{d0}s": float(dec(yrs, tot, d0, d0 + 9) - dec(yrs, tr, d0, d0 + 9))
                          for d0 in range(lo // 10 * 10, hi // 10 * 10 + 1, 10)
                          if np.isfinite(dec(yrs, tr, d0, d0 + 9))}
        res[exp] = rows
        decs = list(next(iter(rows.values())).keys())
        show = [k for k in decs if k in ("2020s", "2040s", "2060s", "2070s", "2090s")]
        rep.append(f"   {exp} (bias = pieces - CESM2):  " + "  ".join(
            f"{k} truth {dec(yrs, tr, int(k[:4]), int(k[:4]) + 9):+.2f}" for k in show))
        for name, r in rows.items():
            rep.append(f"      {name:24s} " + "  ".join(f"{k} {r[k]:+.2f}" for k in show))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--series", default=os.path.join(HERE, "interaction_out", "interaction_series.npz"))
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pieces", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = dict(np.load(a.series))
    co2 = scen_series(a.data, "CO2")
    sul = scen_series(a.data, "SUL")
    truth = read_csv_series(a.truth, "experiment", "cesm_anom_degC")
    pieces = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(a.pieces)):
        if r["source"] == "model":
            for t in ("ghg", "aaer", "bmb", "ee", "int"):
                if r[t] not in ("", "nan"):
                    pieces[r["exp"]][t][int(r["year"])] = float(r[t])
    rep = [f"extrapolation checks (CESM2 only; fit {FIT}, test {TEST})"]
    rep.append(f"cumCO2 relative to ssp370 2050: ssp370 2100 {co2['ssp370'][2100] / co2['ssp370'][2050]:.2f}, "
               f"ssp245 2100 {co2['ssp245'][2100] / co2['ssp370'][2050]:.2f}, "
               f"ssp126 2100 {co2['ssp126'][2100] / co2['ssp370'][2050]:.2f}, "
               f"GHG-run 2050 {co2['ghg'][2050] / co2['ssp370'][2050]:.2f}")
    g_res, X, G = check_g(S, co2, truth, rep)
    p_res = check_pattern(a.data, S["years"], S["ghg"], X, rep)
    i_res, _ = check_int(S, co2, sul, truth, rep)
    c_res = check_combined(S, co2, sul, truth, pieces, g_res, i_res, rep)
    txt = "\n".join(rep)
    print(txt)
    open(os.path.join(a.out, "extrapolation_checks.txt"), "w").write(txt + "\n")
    json.dump(dict(g=g_res, pattern=p_res, int=i_res, combined=c_res),
              open(os.path.join(a.out, "extrapolation_checks.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
