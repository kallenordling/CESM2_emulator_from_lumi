#!/usr/bin/env python3
"""Per-component cond files for a scenario (branch train-components).

A component model is asked for each forcing component under the cond that
component's CESM2-SF run had, built from the scenario S:

  component  CO2     SUL / BC (anthro + open burning)         VOLC
  ghg        S       anthro 1850 + burning 1850               1850-2014 mean
  aaer       1850    anthro S    + burning 1850               1850-2014 mean
  bmb        1850    anthro 1850 + burning S                  1850-2014 mean
  ee         1850    anthro 1850 + burning 1850               S
  int        S       S                                        S

which is exactly how the training cond of the SF runs was built
(data/add_openburning_cond.py, data/add_volcanic_channel.py): GHG/AAER/BMB hold
VOLC at the 1850-2014 mean (piControl convention), AAER excludes burning, EE
is the 1850 state plus volcanic.

Burning of S = S_bbv - S_anthro (the _bbv file's SUL/BC are totals; the
*_bc_co2fix.nc file next to it is the anthro part). Smoothing and min/max
normalisation come later and are linear per channel, so the split commutes.

--verify checks the recipe against the training cond files over the years they
share: hist (1850-2014) and ssp370 (2015-2050) must reproduce
emissions_{ghg,aaer,ee}_only_timefixed_bc_co2fix_bbv.nc; bmb differs by design
(CESM2-SF BMB used SMOOTHED burning 1990-2020, LENS2 the raw series) and the
difference is reported, not failed.

    python data/build_component_cond.py --bbv-dir ~/data_staging/bbv_rebuild \
        --anthro-dir ~/data_staging/bc_rebuild --bb-dir ~/data_staging/bb_rebuild \
        --out-dir ~/data_staging/comp_cond --verify \
        hist ssp370 ssp126 ssp245 ramip xaer
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.component_targets import COMPONENTS  # noqa: E402

STEM = {
    "hist": "emissions_hist_only_timefixed_bc_co2fix",
    "ssp370": "emissions_ssp370_only_timefixed_bc_co2fix",
    "ssp126": "emissions_ssp126_only_timefixed_bc_co2fix",
    "ssp245": "emissions_ssp245_only_timefixed_bc_co2fix",
    "ramip": "emissions_ssp370co2_ssp126aer_bc_2015-2079_co2fix",
    "xaer": "emissions_xaer_only_timefixed_bc_co2fix",
}
PI_ANTHRO = "emissions_pi1850_const_bc_co2fix.nc"
PI_BB = "emissions_pi1850_const_bc_co2fix_bb.nc"
VOLC_MEAN_FROM = "emissions_ghg_only_timefixed_bc_co2fix_bbv.nc"
CHANNELS = ("CO2", "SUL", "BC", "VOLC")


def comp_path(bbv_file: str, comp: str, out_dir: str | None = None) -> str:
    """Where the component cond of a scenario's _bbv cond file lives (eval uses this)."""
    base = os.path.basename(bbv_file)
    if not base.endswith("_bbv.nc"):
        raise ValueError(f"{bbv_file}: expected a *_bbv.nc cond file")
    name = base[: -len("_bbv.nc")] + f"_comp-{comp}_bbv.nc"
    return os.path.join(out_dir or os.path.dirname(bbv_file), name)


def _const(ds, var, n):
    a = ds[var].isel(year=0).values
    return np.broadcast_to(a, (n,) + a.shape)


def _open(path):
    """Cond files name the time axis 'year' or 'time' (the RAMIP anthro file); use 'year'."""
    ds = xr.open_dataset(path)
    return ds.rename({"time": "year"}) if "time" in ds.dims and "year" not in ds.dims else ds


def build(scen, a):
    S = _open(os.path.join(a.bbv_dir, STEM[scen] + "_bbv.nc"))
    SA = _open(os.path.join(a.anthro_dir, STEM[scen] + ".nc"))
    PA = _open(os.path.join(a.anthro_dir, PI_ANTHRO))
    PB = _open(os.path.join(a.bb_dir, PI_BB))
    VM = _open(os.path.join(a.bbv_dir, VOLC_MEAN_FROM))
    yrs = S["year"].values
    if not np.array_equal(SA["year"].values, yrs):
        raise SystemExit(f"{scen}: anthro and _bbv files have different years")
    n = len(yrs)
    v = VM["VOLC"].values
    if np.abs(v - v[0]).max() > 0:
        raise SystemExit(f"{VOLC_MEAN_FROM}: VOLC is not constant in time")
    volc_mean = np.broadcast_to(v[0], (n,) + v.shape[1:])
    co2_pi = _const(PA, "CO2", n)
    if np.abs(_const(PB, "CO2", n) - co2_pi).max() > 0:
        raise SystemExit("pi1850 anthro and _bb files disagree on CO2")
    fields = {}
    for ch in ("SUL", "BC"):
        pa, pb = _const(PA, ch, n), _const(PB, ch, n)
        s_tot, s_ant = S[ch].values, SA[ch].values
        fields[ch] = dict(ghg=pb, aaer=s_ant + (pb - pa), bmb=pa + (s_tot - s_ant),
                          ee=pb, int=s_tot)
    fields["CO2"] = dict(ghg=S["CO2"].values, aaer=co2_pi, bmb=co2_pi, ee=co2_pi,
                         int=S["CO2"].values)
    fields["VOLC"] = dict(ghg=volc_mean, aaer=volc_mean, bmb=volc_mean,
                          ee=S["VOLC"].values, int=S["VOLC"].values)
    out = {}
    for comp in COMPONENTS:
        ds = xr.Dataset({ch: (S[ch].dims, np.ascontiguousarray(fields[ch][comp]).astype(S[ch].dtype))
                         for ch in CHANNELS}, coords=S.coords)
        for ch in CHANNELS:
            ds[ch].attrs = S[ch].attrs
        ds.attrs = dict(S.attrs)
        ds.attrs.update(component=comp, component_of=os.path.basename(STEM[scen] + "_bbv.nc"),
                        built_by="data/build_component_cond.py",
                        component_recipe=__doc__.split("\n\n")[1].strip())
        out[comp] = ds
    return out, yrs


def verify(scen, out, yrs, a):
    lo, hi = (1850, 2014) if scen == "hist" else (2015, 2050)
    keep = (yrs >= lo) & (yrs <= hi)
    print(f"[VERIFY] {scen} {lo}-{hi} vs the SF training cond files")
    ok = True
    for comp in ("ghg", "aaer", "bmb", "ee"):
        ref = _open(os.path.join(a.bbv_dir, f"emissions_{comp}_only_timefixed_bc_co2fix_bbv.nc"))
        r = ref.sel(year=yrs[keep])
        for ch in CHANNELS:
            x = out[comp][ch].values[keep]
            y = r[ch].values
            scale = max(float(np.abs(y).max()), 1e-30)
            d = float(np.abs(x - y).max()) / scale
            tag = "OK" if d < 1e-6 else ("DIFF (expected: smoothed burning)" if comp == "bmb" and ch in ("SUL", "BC") else "FAIL")
            if tag == "FAIL":
                ok = False
            if d >= 1e-6 or ch == "CO2":
                bad = np.where(np.abs(x - y).reshape(len(x), -1).max(1) / scale >= 1e-6)[0]
                span = f" years {yrs[keep][bad[0]]}-{yrs[keep][bad[-1]]}" if len(bad) else ""
                print(f"   {comp:4s} {ch:4s} max rel diff {d:.2e}{span}  {tag}")
        ref.close()
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenarios", nargs="+", choices=sorted(STEM))
    ap.add_argument("--bbv-dir", required=True)
    ap.add_argument("--anthro-dir", required=True)
    ap.add_argument("--bb-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    good = True
    for scen in a.scenarios:
        out, yrs = build(scen, a)
        if a.verify and scen in ("hist", "ssp370"):
            good &= verify(scen, out, yrs, a)
        for comp, ds in out.items():
            p = comp_path(os.path.join(a.bbv_dir, STEM[scen] + "_bbv.nc"), comp, a.out_dir)
            ds.to_netcdf(p + ".tmp")
            os.replace(p + ".tmp", p)
            print(f"wrote {p}")
    if not good:
        raise SystemExit("verification FAILED")


if __name__ == "__main__":
    main()
