#!/usr/bin/env python3
"""CESM2 GHG-aerosol interaction R = ALL - GHG - AAER, global-mean TREFHT (branch train-components).

Everything is taken from the TRAINING members the component model sees, in the
model's normalised space (x21 = degC for TREFHT), relative to C = the 1850-1900
mean of the hist training members (data/component_targets.py):

    ALL   ensemble mean of the hist (1850-2014) + ssp370 (2015-2100) training members
    GHG, AAER, BMB, EE   component_targets/mean_<c>.nc (1850-2050)

Writes --out (npz): years, global-mean anomalies of each, global emission sums
(CO2 cumulative, SUL, BC) of hist+ssp370, and the per-year ALL ensemble-mean
TREFHT map (for pattern work later).

    python analysis/interaction_series.py --data-config configs/config_data_components.yaml \
        --out /scratch/project_462001765/analysis/interaction_series.npz
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import xarray as xr
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lumi_paths as L                                            # noqa: E402
from data.build_component_targets import read_member             # noqa: E402
from data.component_targets import SF_COMPONENTS                 # noqa: E402

DEGC = 21.0   # TREFHT normalisation (T - 4.5) / 21


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = L.resolve_cfg(OmegaConf.load(a.data_config))
    tvars = list(cfg.target_vars)
    iT = tvars.index("TREFHT")
    exps = {}
    for e in cfg.experiment_configs:          # first entry per name = the TRAIN block
        exps.setdefault(e.scenario_name, e)
    cdir = cfg.component_dir
    t0 = time.time()

    with xr.open_dataset(os.path.join(cdir, "baseline.nc")) as b:
        C = b["TREFHT"].values.astype(np.float64)
        Call = np.stack([b[v].values.astype(np.float64) for v in tvars])
        lat = b["lat"].values
    w = np.cos(np.deg2rad(lat))
    w = w / (w.sum() * C.shape[-1])
    gm = lambda f: np.tensordot(f, w, axes=([-2], [0])).sum(-1)   # (..., H, W) -> (...)

    years = np.arange(1850, 2101)
    out = dict(years=years)
    for comp in SF_COMPONENTS:
        with xr.open_dataset(os.path.join(cdir, f"mean_{comp}.nc")) as m:
            y = m["year"].values.astype(int)
            s = np.full(len(years), np.nan)
            s[np.isin(years, y)] = gm(m["TREFHT"].values - C) * DEGC
        out[comp] = s
        print(f"[SF] {comp} {y[0]}-{y[-1]}", flush=True)

    acc = np.zeros((len(years),) + Call.shape)
    cnt = np.zeros(len(years))
    for scen in ("hist", "ssp370"):
        e = exps[scen]
        for mem in e.realizations:
            yrs, x, _, _ = read_member(list(e.data_dir), mem, tvars, e.time_dim)
            k = np.searchsorted(years, yrs)
            acc[k] += np.moveaxis(x, 0, 1)          # [vars, T, H, W] -> [T, vars, H, W]
            cnt[k] += 1
            print(f"[ALL] {scen} {mem}: {yrs[0]}-{yrs[-1]}  ({time.time() - t0:.0f}s)", flush=True)
    allmap_all = acc / cnt[:, None, None, None]
    allmap = allmap_all[:, iT]
    # every target var, normalised space minus C (PRECT: standardised log1p units)
    for i, v in enumerate(tvars):
        out[f"all_map_norm_{v}"] = (allmap_all[:, i] - Call[i]).astype(np.float32)
    out["all"] = gm(allmap - C) * DEGC
    out["n_all"] = cnt
    out["all_map_degC"] = ((allmap - C) * DEGC).astype(np.float32)
    out["lat"], out["lon"] = lat, None

    D = L.DATA
    for ch in ("CO2", "SUL", "BC"):
        s = np.full(len(years), np.nan)
        for stem in ("hist", "ssp370"):
            with xr.open_dataset(f"{D}/emissions_{stem}_only_timefixed_bc_co2fix_bbv.nc") as ds:
                y = ds["year"].values.astype(int)
                s[np.searchsorted(years, y)] = ds[ch].sum(("lat", "lon")).values
        out[f"emis_{ch}"] = s
    out.pop("lon")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, **out)
    print(f"wrote {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
