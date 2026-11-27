#!/usr/bin/env python3
"""Build the arrays behind the additive component targets (branch train-components).

Writes, into --out-dir:
    baseline.nc       C: 1850-1900 mean of the LENS2 hist TRAINING members,
                      in the model's normalised space; attrs scale_<VAR>
    mean_<comp>.nc    per-year ensemble mean of the TRAINING members of the
                      CESM2-SF run behind each component (ghg, aaer, bmb, ee),
                      normalised space, every year the run has (1850-2050)
    summary.json      member lists, scales, per-component target RMS

Members and data paths come from the data config, so the means use exactly the
members the model trains on (validation members stay out of the int target).

Scale s per variable = area-weighted RMS of (x - C) pooled over every SF
member-year, so the SF targets sit near unit RMS. The int-target RMS (with that
scale) is measured on --int-check members and reported, not used.

Run on LUMI (reads ~65 members x 201 years x 2 vars):
    python data/build_component_targets.py \
        --data-config configs/config_data_components.yaml \
        --out-dir /scratch/project_462001765/emulator_data/component_targets
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import xarray as xr
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lumi_paths as L                                           # noqa: E402
from data.climate_dataset import PREPROCESS_FN, NORM_FN          # noqa: E402
from data.component_targets import SF_COMPONENTS                 # noqa: E402


def read_member(data_dirs, member, target_vars, time_dim):
    """Normalised [n_vars, T, H, W] float32 + int years + lat, like ClimateDataset."""
    per = []
    for v, d in zip(target_vars, data_dirs):
        ds = xr.open_mfdataset(os.path.join(d, member, "*.nc"), combine="by_coords"
                               ).sortby(time_dim)
        da = ds[v]
        tv = da[time_dim].values
        yrs = (np.array([int(str(t)[:4]) for t in tv]) if hasattr(tv[0], "year")
               else tv.astype(int))
        x = NORM_FN[v](PREPROCESS_FN[v](da.values.astype(np.float64)))
        per.append((yrs, x.astype(np.float32), ds["lat"].values, ds["lon"].values))
        ds.close()
    y0 = per[0][0]
    for yrs, *_ in per[1:]:
        if not np.array_equal(yrs, y0):
            raise ValueError(f"{member}: time axes differ across target-var trees")
    return y0, np.stack([p[1] for p in per]), per[0][2], per[0][3]


def write(path, fields, target_vars, lat, lon, years=None, attrs=None):
    dims = ("lat", "lon") if years is None else ("year", "lat", "lon")
    coords = dict(lat=lat, lon=lon)
    if years is not None:
        coords["year"] = years.astype(np.int32)
    ds = xr.Dataset({v: (dims, fields[i].astype(np.float32)) for i, v in enumerate(target_vars)},
                    coords=coords, attrs=attrs or {})
    tmp = path + ".tmp"
    ds.to_netcdf(tmp)
    os.replace(tmp, path)
    print(f"wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--baseline", nargs=2, type=int, default=[1850, 1900])
    ap.add_argument("--int-check", type=int, default=2,
                    help="hist and ssp370 members used to report the int-target RMS")
    args = ap.parse_args()

    cfg = L.resolve_cfg(OmegaConf.load(args.data_config))
    tvars = list(cfg.target_vars)
    exps = {e.scenario_name: e for e in cfg.experiment_configs}
    comp_of = {e.scenario_name: e.get("component") for e in cfg.experiment_configs}
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    # ── C: hist training members, baseline years ─────────────────────────────
    h = exps["hist"]
    acc, n = None, 0
    for m in h.realizations:
        yrs, x, lat, lon = read_member(list(h.data_dir), m, tvars, h.time_dim)
        sel = (yrs >= args.baseline[0]) & (yrs <= args.baseline[1])
        s = x[:, sel].astype(np.float64).sum(1)
        acc = s if acc is None else acc + s
        n += int(sel.sum())
        print(f"[C] hist {m}: {int(sel.sum())} yrs  ({time.time() - t0:.0f}s)", flush=True)
    C = (acc / n).astype(np.float32)                                   # [V, H, W]
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    w = w / w.sum()

    # ── M_k: SF training members per component ───────────────────────────────
    sq = np.zeros(len(tvars)); nsq = 0
    summary = dict(target_vars=tvars, baseline_years=args.baseline,
                   baseline_members=list(h.realizations), components={})
    means = {}
    for comp in SF_COMPONENTS:
        names = [k for k, c in comp_of.items() if c == comp]
        if len(names) != 1:
            raise SystemExit(f"component {comp}: expected one scenario, got {names}")
        e = exps[names[0]]
        acc, cnt, yrs0 = None, 0, None
        for m in e.realizations:
            yrs, x, _, _ = read_member(list(e.data_dir), m, tvars, e.time_dim)
            if yrs0 is None:
                yrs0 = yrs
            elif not np.array_equal(yrs, yrs0):
                raise SystemExit(f"{names[0]} {m}: years differ from the first member")
            acc = x.astype(np.float64) if acc is None else acc + x
            cnt += 1
            a = x - C[:, None]
            sq += np.einsum("vthw,hw->v", a.astype(np.float64) ** 2, w)
            nsq += x.shape[1]
            print(f"[M] {comp} ({names[0]}) {m}: {yrs[0]}-{yrs[-1]}  ({time.time() - t0:.0f}s)",
                  flush=True)
        M = (acc / cnt).astype(np.float32)                              # [V, Y, H, W]
        means[comp] = (yrs0, M)
        summary["components"][comp] = dict(scenario=names[0], members=list(e.realizations),
                                           years=[int(yrs0[0]), int(yrs0[-1])])
    scale = np.sqrt(sq / nsq)
    print("[SCALE] " + ", ".join(f"{v}={s:.5f}" for v, s in zip(tvars, scale)), flush=True)

    attrs = {f"scale_{v}": float(s) for v, s in zip(tvars, scale)}
    attrs.update(built_by="data/build_component_targets.py",
                 data_config=os.path.abspath(args.data_config),
                 description="C = 1850-1900 mean of LENS2 hist training members, "
                             "normalised model space (climate_dataset NORM_FN)")
    write(os.path.join(args.out_dir, "baseline.nc"), C, tvars, lat, lon, attrs=attrs)
    for comp, (yrs, M) in means.items():
        write(os.path.join(args.out_dir, f"mean_{comp}.nc"), M, tvars, lat, lon, years=yrs,
              attrs=dict(component=comp, members=",".join(summary["components"][comp]["members"]),
                         description="per-year ensemble mean, normalised model space"))

    # ── report: RMS of every target with the chosen scale ───────────────────
    rms = {}
    for comp in SF_COMPONENTS:
        yrs, M = means[comp]
        rms[comp] = [float(np.sqrt(np.einsum("thw,hw->", (M[i] - C[i]) ** 2, w) / len(yrs))) / s
                     for i, s in enumerate(scale)]
    common = sorted(set.intersection(*[set(means[k][0].tolist()) for k in SF_COMPONENTS]))
    for scen in ("hist", "ssp370"):
        e = exps.get(scen)
        if e is None:
            continue
        r2, k = np.zeros(len(tvars)), 0
        for m in list(e.realizations)[: args.int_check]:
            yrs, x, _, _ = read_member(list(e.data_dir), m, tvars, e.time_dim)
            keep = np.isin(yrs, common)
            y = x[:, keep] - C[:, None]
            for comp in SF_COMPONENTS:
                my, M = means[comp]
                y = y - (M[:, np.searchsorted(my, yrs[keep])] - C[:, None])
            r2 += np.einsum("vthw,hw->v", y.astype(np.float64) ** 2, w)
            k += int(keep.sum())
        rms[f"int({scen})"] = [float(np.sqrt(r2[i] / k)) / s for i, s in enumerate(scale)] if k else None
    summary.update(scale=dict(zip(tvars, map(float, scale))),
                   target_rms_member_mean_or_int=rms,
                   note="SF rows: RMS of the scaled ENSEMBLE-MEAN anomaly (forced signal); "
                        "int rows: RMS of the scaled per-member int target (signal + weather)")
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(rms, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
