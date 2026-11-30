#!/usr/bin/env python3
"""Extend the SF ensemble means past 2050 along ssp370 (branch train-components, 2100 arm).

CESM2 has single-forcing runs only to 2050, but ssp370 (ALL) runs to 2100. To
train ssp370 to 2100 and still learn the interaction term, the SF means after
2050 are estimated, and the int target is the ALL member minus their sum.

The split rule (analysis/plot_interaction_normalisation.py): the global-mean
GHG-aerosol residual R2 = ALL - GHG - AAER is close to a CONSTANT FRACTION of
the GHG response, R2 = k * GHG (k fitted through the origin over --fit years;
out of sample 1960-2020 -> 2021-2050 it is off by +0.04 K, every
emission-based normaliser by +0.12..0.24 K). With AAER, BMB and EE held at
their --ref mean after 2050 (AAER does not track global SUL: SUL fell 23%
since 1980 while AAER cooling grew), the ALL increment splits as

    G(y) = G_ref + (ALL_s(y) - ALL_s,ref) / (1 + k)      (global mean, degC)

ALL_s = cubic fit of the ALL ensemble mean over --all-fit years (removes the
20-member weather noise); anchored at --ref so nothing jumps at 2050. The GHG
MAP follows by pattern scaling: per cell and variable, the slope P of the GHG
ensemble mean on G over --pattern years, M_ghg(y) = M_ghg,ref + P (G(y) - G_ref).

Writes into --out-dir: baseline.nc (copied), mean_<c>.nc for 1850-2100 (years
<= 2050 byte-identical values; later years flagged in attrs), summary.json;
and --ghg-cond-out: the GHG cond file extended with ssp370's comp-ghg cond.

    python data/extend_component_means.py --data-config configs/config_data_components.yaml \
        --src $D/component_targets --out-dir $D/component_targets_2100 \
        --ghg-cond $D/emissions_ghg_only_timefixed_bc_co2fix_bbv.nc \
        --ssp370-comp-ghg $D/emissions_ssp370_only_timefixed_bc_co2fix_comp-ghg_bbv.nc \
        --ghg-cond-out $D/emissions_ghg_only_timefixed_bc_co2fix_to2100_bbv.nc
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
import xarray as xr
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lumi_paths as L                                            # noqa: E402
from data.build_component_targets import read_member             # noqa: E402
from data.component_targets import SF_COMPONENTS                 # noqa: E402

DEGC = 21.0   # TREFHT normalisation (T - 4.5) / 21


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-config", required=True)
    ap.add_argument("--src", required=True, help="component_targets dir (1850-2050)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ghg-cond", required=True)
    ap.add_argument("--ssp370-comp-ghg", required=True)
    ap.add_argument("--ghg-cond-out", required=True)
    ap.add_argument("--to", type=int, default=2100)
    ap.add_argument("--k", type=float, default=None, help="default: fitted")
    ap.add_argument("--fit", nargs=2, type=int, default=[1960, 2050])
    ap.add_argument("--pattern", nargs=2, type=int, default=[1980, 2050])
    ap.add_argument("--ref", nargs=2, type=int, default=[2041, 2050])
    ap.add_argument("--all-fit", nargs=2, type=int, default=[2021, 2100])
    a = ap.parse_args()

    cfg = L.resolve_cfg(OmegaConf.load(a.data_config))
    tv = list(cfg.target_vars)
    iT = tv.index("TREFHT")
    exps = {}
    for e in cfg.experiment_configs:
        exps.setdefault(e.scenario_name, e)

    with xr.open_dataset(os.path.join(a.src, "baseline.nc")) as b:
        C = np.stack([b[v].values for v in tv]).astype(np.float64)
        lat, lon = b["lat"].values, b["lon"].values
    w = np.cos(np.deg2rad(lat))
    w = w / (w.sum() * len(lon))
    gm = lambda f: np.tensordot(f, w, axes=([-2], [0])).sum(-1)

    means, myears = {}, None
    for c in SF_COMPONENTS:
        with xr.open_dataset(os.path.join(a.src, f"mean_{c}.nc")) as m:
            y = m["year"].values.astype(int)
            means[c] = np.stack([m[v].values for v in tv]).astype(np.float64)   # [V, Y, H, W]
        if myears is None:
            myears = y
        elif not np.array_equal(y, myears):
            raise SystemExit(f"mean_{c}: years differ from the other components")
    if myears[-1] >= a.to:
        raise SystemExit(f"{a.src} already reaches {myears[-1]}")
    g = {c: gm(means[c][iT] - C[iT]) * DEGC for c in SF_COMPONENTS}            # [Y] degC

    # ALL: ensemble mean of the hist + ssp370 TRAINING members (global TREFHT)
    years = np.arange(myears[0], a.to + 1)
    acc, cnt = np.zeros(len(years)), np.zeros(len(years))
    for scen in ("hist", "ssp370"):
        e = exps[scen]
        for mem in e.realizations:
            yrs, x, _, _ = read_member(list(e.data_dir), mem, tv, e.time_dim)
            k_ = np.isin(years, yrs)
            acc[k_] += gm(x[iT][np.isin(yrs, years)] - C[iT]) * DEGC
            cnt[k_] += 1
            print(f"[ALL] {scen} {mem}", flush=True)
    if (cnt == 0).any():
        raise SystemExit(f"ALL missing for years {years[cnt == 0][:5]}")
    ALL = acc / cnt

    sel = lambda yy, lo, hi: (yy >= lo) & (yy <= hi)
    on = np.isin(years, myears)
    R2 = ALL[on] - g["ghg"] - g["aaer"]
    f = sel(myears, *a.fit)
    k_fit = float(np.sum(R2[f] * g["ghg"][f]) / np.sum(g["ghg"][f] ** 2))
    k = k_fit if a.k is None else a.k
    print(f"[SPLIT] k fitted {k_fit:.4f} over {a.fit}; using k = {k:.4f}")

    af = sel(years, *a.all_fit)
    poly = np.polyfit(years[af], ALL[af], 3)
    ALLs = np.polyval(poly, years)
    rref_y, rref_m = sel(years, *a.ref), sel(myears, *a.ref)
    G_ref = float(g["ghg"][rref_m].mean())
    new = years[years > myears[-1]]
    G_new = G_ref + (ALLs[np.isin(years, new)] - ALLs[rref_y].mean()) / (1.0 + k)
    resid = float(np.sqrt(np.mean((ALL[af] - ALLs[af]) ** 2)))
    print(f"[SPLIT] ALL cubic fit {a.all_fit}: rms resid {resid:.3f} K; "
          f"G {G_ref:.2f} (ref) -> {G_new[-1]:.2f} K in {new[-1]}")

    # GHG pattern: per cell & variable slope on G over the pattern years
    p = sel(myears, *a.pattern)
    gp = g["ghg"][p] - g["ghg"][p].mean()
    Mp = means["ghg"][:, p] - means["ghg"][:, p].mean(1, keepdims=True)
    P = np.tensordot(Mp, gp, axes=([1], [0])) / np.sum(gp ** 2)                # [V, H, W]
    pg = float(gm(P[iT]) * DEGC)
    print(f"[PATTERN] GHG pattern global mean (TREFHT) {pg:.3f} degC per degC of G "
          f"(should be ~1)")

    os.makedirs(a.out_dir, exist_ok=True)
    shutil.copy2(os.path.join(a.src, "baseline.nc"), os.path.join(a.out_dir, "baseline.nc"))
    out_years = np.concatenate([myears, new]).astype(np.int32)
    ext = {}
    for c in SF_COMPONENTS:
        ref = means[c][:, rref_m].mean(1)                                          # [V, H, W]
        if c == "ghg":
            add = ref[:, None] + P[:, None] * (G_new - G_ref)[None, :, None, None]
            how = (f"pattern-scaled: M_ref({a.ref}) + P * (G - G_ref), P = slope on G over "
                   f"{a.pattern}; G from ALL = (1+k) G + held AAER/BMB/EE, k={k:.4f}")
        else:
            add = np.repeat(ref[:, None], len(new), axis=1)
            how = f"held at the {a.ref} mean"
        full = np.concatenate([means[c], add], axis=1).astype(np.float32)
        ext[c] = full
        ds = xr.Dataset({v: (("year", "lat", "lon"), full[i]) for i, v in enumerate(tv)},
                        coords=dict(year=out_years, lat=lat, lon=lon))
        with xr.open_dataset(os.path.join(a.src, f"mean_{c}.nc")) as m:
            ds.attrs = dict(m.attrs)
        ds.attrs.update(synthetic_from=int(new[0]), synthetic_method=how,
                        built_by="data/extend_component_means.py")
        tmp = os.path.join(a.out_dir, f"mean_{c}.nc.tmp")
        ds.to_netcdf(tmp)
        os.replace(tmp, os.path.join(a.out_dir, f"mean_{c}.nc"))
        print(f"wrote mean_{c}.nc ({out_years[0]}-{out_years[-1]})")

    # implied split, global mean
    gx = {c: gm(ext[c][iT].astype(np.float64) - C[iT]) * DEGC for c in SF_COMPONENTS}
    rows = []
    for lo in range(2001, a.to, 10):
        yy = sel(out_years, lo, lo + 9)
        al = float(ALL[np.isin(years, out_years[yy])].mean())
        parts = {c: float(gx[c][yy].mean()) for c in SF_COMPONENTS}
        rows.append(dict(decade=lo, ALL=al, **parts, int=al - sum(parts.values()),
                         R2=al - parts["ghg"] - parts["aaer"]))
        print(f"[SPLIT] {lo}-{lo + 9}: ALL {al:.2f}  " +
              "  ".join(f"{c} {parts[c]:+.2f}" for c in SF_COMPONENTS) +
              f"  int {rows[-1]['int']:+.2f}  R2/GHG {rows[-1]['R2'] / parts['ghg']:.2f}")

    # GHG cond: SF GHG cond to its last year + ssp370 comp-ghg cond after it
    G0 = xr.open_dataset(a.ghg_cond)
    S1 = xr.open_dataset(a.ssp370_comp_ghg)
    over = np.intersect1d(G0["year"].values, S1["year"].values)
    for ch in G0.data_vars:
        x0, x1 = G0[ch].sel(year=over).values, S1[ch].sel(year=over).values
        d = float(np.abs(x0 - x1).max() / max(np.abs(x0).max(), 1e-30))
        if d > 1e-6:
            raise SystemExit(f"GHG cond and ssp370 comp-ghg differ on {ch} over "
                             f"{over[0]}-{over[-1]}: {d:.2e}")
    tail = S1.sel(year=S1["year"].values[(S1["year"].values > G0["year"].values.max())
                                          & (S1["year"].values <= a.to)])
    ext_c = xr.concat([G0, tail[list(G0.data_vars)]], dim="year")
    ext_c.attrs = dict(G0.attrs)
    ext_c.attrs.update(extended_by="data/extend_component_means.py",
                       extension=f"years > {int(G0['year'].values.max())} from "
                                 f"{os.path.basename(a.ssp370_comp_ghg)}")
    ext_c.to_netcdf(a.ghg_cond_out + ".tmp")
    os.replace(a.ghg_cond_out + ".tmp", a.ghg_cond_out)
    print(f"wrote {a.ghg_cond_out} ({int(ext_c['year'].values[0])}-{int(ext_c['year'].values[-1])}), "
          f"overlap {over[0]}-{over[-1]} identical")

    with open(os.path.join(a.out_dir, "summary.json"), "w") as fh:
        json.dump(dict(k=k, k_fit=k_fit, fit=a.fit, pattern=a.pattern, ref=a.ref,
                       all_fit=a.all_fit, all_fit_rms=resid, ghg_pattern_global=pg,
                       G_ref=G_ref, G_end=float(G_new[-1]), split=rows,
                       src=os.path.abspath(a.src)), fh, indent=1)


if __name__ == "__main__":
    main()
