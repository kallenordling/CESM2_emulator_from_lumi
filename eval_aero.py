#!/usr/bin/env python3
"""eval_aero.py
==============
Evaluate the multi-experiment CESM2 aerosol emulator.

Loads the latest checkpoint from runs/, generates temperature time series
for all 4 experiments (hist, ssp370, aaer, ghg), and produces:
  1. global_mean_anomaly.png  — area-weighted global mean anomaly (re 1850–1900)
     for all experiments, model vs CESM2 ensemble member
  2. anomaly_maps_<scenario>.png — spatial anomaly maps at key years per experiment

Run from the project root:
    python eval_aero.py [--runs-dir /path/to/runs] [--output-dir eval_output]
"""

import lumi_paths as L
import argparse
import contextlib
import os
import re
import sys
import glob

import numpy as np
import torch
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
from scipy import stats
from omegaconf import OmegaConf
from hydra.utils import instantiate
from ema_pytorch import EMA
from tqdm import tqdm

# ── project imports ────────────────────────────────────────────────────────────
from data.climate_dataset import (
    ClimateDataset,
    normalize,
    DENORM_FN,
    PREPROCESS_FN,
)
from custom_diffusers.continuous_ddpm import ContinuousDDPM
from models.video_net import UNetModel3D

# ── paths ──────────────────────────────────────────────────────────────────────
PROJ_ROOT   = f"{L.REPO}"
SCRATCH     = f"{L.DATA}"
RUNS_DIR    = os.path.join(PROJ_ROOT, "runs")
DATA_ROOT   = os.path.join(SCRATCH, "training_data/TREFHT")
PRECT_ROOT  = os.path.join(SCRATCH, "training_data/PRECT")
EMIS_DIR    = SCRATCH
CONFIG_PATH = "configs/config_aero.yaml"

# ── experiment definitions ─────────────────────────────────────────────────────
EXPERIMENTS = [
    dict(
        name         = "hist",
        # CESM2 reference = pre-built multi-member annual file (member dim) under
        # cmip6/; load_cesm2_ensemble reads all members at once (realizations
        # ignored). historical.nc = 11 members, 1850-2014.
        data_dir     = os.path.join(SCRATCH, "cmip6", "historical.nc"),
        cond_file    = os.path.join(EMIS_DIR, "emissions_hist_only_timefixed_bc_co2fix_bbv.nc"),
        realizations = [],                   # ignored: single-file ensemble
        time_dim     = "time",
        target_var   = "tas",                # cmip6 ref files store 'tas' (not TREFHT)
        map_years    = [1900, 2000, 2014],   # last available year instead of 2100
        gen_cost     = 165,                  # ~year span; for shard load-balancing
        color        = "#1f77b4",
    ),
    dict(
        name         = "ssp370",
        data_dir     = os.path.join(SCRATCH, "cmip6", "ssp370.nc"),  # 3-member annual ref
        cond_file    = os.path.join(EMIS_DIR, "emissions_ssp370_only_timefixed_bc_co2fix_bbv.nc"),
        realizations = [],                   # ignored: single-file ensemble
        time_dim     = "time",
        target_var   = "tas",                # cmip6 ref files store 'tas' (not TREFHT)
        map_years    = [2015, 2050, 2100],
        gen_cost     = 86,                   # ~year span; for shard load-balancing
        color        = "#d62728",
    ),
    dict(
        name         = "ssp126",
        # CESM2 ssp126 monthly tas (K), native 192x288 grid (= model grid, no
        # regrid). Multi-member ensemble: data_dir/<realization>/*.nc, each
        # member's two time-halves concatenated by_coords in the loader.
        # Only full-coverage members (2015-2100) are included — r11 is partial
        # (2065-2100) and would truncate the ensemble via year-intersection.
        data_dir     = os.path.join(SCRATCH, "cmip6", "ssp126.nc"),  # 3-member annual ref
        # ssp126-only cond file (2015–2100); cumulative CO2 still integrated
        # from 1850 so magnitudes match the training distribution.
        # CO2-FIXED build (concat_and_regrid_ssp126.py): drops the spurious
        # "+ hist_endpoint" ramp so cumulative CO2 plateaus ~2070 (late slope
        # +6.7→−0.5 /yr) instead of climbing to 2100. See
        # ssp126_co2_cond_construction_bug. Old file: emissions_ssp126_only_timefixed.nc
        cond_file    = os.path.join(EMIS_DIR, "emissions_ssp126_only_timefixed_bc_co2fix_bbv.nc"),
        realizations = ["r4i1p1f1", "r10i1p1f1"],
        time_dim     = "time",
        target_var   = "tas",
        map_years    = [2015, 2050, 2100],
        gen_cost     = 86,                   # ~year span; for shard load-balancing
        color        = "#9467bd",
    ),
    dict(
        name         = "ssp245",
        # CESM2 ssp245 monthly tas (K), native 192x288 grid (= model grid).
        # 3-member ensemble (r4/r10/r11, all full 2015-2100) symlinked into
        # CESM2_ssp245_ens/<member>/ (build_ssp126_ensemble.py --experiment ssp245
        # --out-name CESM2_ssp245_ens). Intermediate (SSP2-4.5) forcing scenario.
        data_dir     = os.path.join(SCRATCH, "cmip6", "ssp245.nc"),  # 3-member annual ref
        # ssp245-only cond file (2015–2100), CO2-FIXED build (no spurious ramp;
        # concat_and_regrid_ssp126.py --scenarios ssp245). Cumulative CO2 still
        # integrated from 1850 so magnitudes match the training distribution.
        cond_file    = os.path.join(EMIS_DIR, "emissions_ssp245_only_timefixed_bc_co2fix_bbv.nc"),
        realizations = ["r4i1p1f1", "r10i1p1f1", "r11i1p1f1"],
        time_dim     = "time",
        target_var   = "tas",
        map_years    = [2015, 2050, 2100],
        gen_cost     = 86,                   # ~year span; for shard load-balancing
        color        = "#17becf",
    ),
    # ── CMIP7 ScenarioMIP ─────────────────────────────────────────────────
    # MODEL-ONLY, and not by omission: CESM2 has no CMIP7 ScenarioMIP runs, so
    # there is no reference ensemble to score against and never will be from
    # this archive. These entries exist to push the emulator onto forcing paths
    # built by a different pipeline (CEDS-CMIP-2025 historical, IIASA scenarios,
    # branch year 2024 instead of 2015) and see what it produces.
    #
    # Their historical half is NOT the one the model trained on. CMIP6-era hist
    # BC is CEDS-2017 and CMIP7's is CEDS-2025 — the two disagree by ~37% across
    # the whole post-1950 record (both correct for their own family; see
    # bc_ceds_vintage_mismatch). The cond file here starts at 2024 and carries
    # cumulative CO2 integrated from 1850 through CMIP7's own historical, so the
    # emulator is handed a CO2 axis consistent with CMIP7 and an aerosol history
    # it never saw. Read these runs as an OOD probe, not as a validated forecast.
    dict(
        name         = "h_cmip7",
        data_dir     = None,                 # no CESM2 reference exists
        model_only   = True,
        # train-openburning: NO _bb version exists for CMIP7 (its SUL/BC are
        # anthro only), so this model sees CMIP7 with burning missing.
        # Build one before trusting h/vl results from this branch.
        cond_file    = os.path.join(EMIS_DIR, "emissions_h_cmip7_only_timefixed_bc.nc"),
        realizations = [],
        time_dim     = "time",
        target_var   = "tas",
        map_years    = [2024, 2050, 2100],
        gen_cost     = 77,                   # 2024-2100
        color        = "#7d3c98",
    ),
    dict(
        name         = "vl_cmip7",
        data_dir     = None,                 # no CESM2 reference exists
        model_only   = True,
        cond_file    = os.path.join(EMIS_DIR, "emissions_vl_cmip7_only_timefixed_bc.nc"),
        realizations = [],
        time_dim     = "time",
        target_var   = "tas",
        map_years    = [2024, 2050, 2100],
        gen_cost     = 77,                   # 2024-2100
        color        = "#148f77",
    ),
    dict(
        name         = "ssp370-126aer",
        # RAMIP-design experiment: ssp370's CO2 with ssp126's aerosols, i.e.
        # maximum greenhouse forcing with the aerosol mask removed. By 2100 the
        # cond file carries 12x less SUL and 7x less BC than ssp370 at identical
        # CO2, so the emulator should run WARMER than its own ssp370 run; that
        # offset is the result the experiment exists to measure.
        #
        # NOT IN PROJECTIONS, deliberately: the TCRE panels plot against
        # cumulative CO2, which is ssp370's here, so this scenario would overlay
        # ssp370 rather than add information.
        #
        # REFERENCE IS A SINGLE MEMBER (r1i1p1f1, RAMIP activity, 2015-2079),
        # built into the standard annual layout by
        # scripts/build_cmip6_annual_ref.py. With n=1 there is no CESM2 spread:
        # anything derived from inter-member variance is degenerate, and the
        # residual is dominated by that one realization's internal variability.
        # Do not read significance into this comparison.
        data_dir     = os.path.join(SCRATCH, "cmip6", "ssp370-126aer.nc"),
        # WINDOWED cond file (2015-2079). eval_aero takes the generation years
        # off the cond file's time axis (build_cond_tensor), so capping it here
        # is what keeps the emulator inside the RAMIP window instead of
        # generating 21 years the reference cannot cover.
        # Full-length 2015-2100 build: emissions_ssp370co2_ssp126aer_bc.nc
        # CO2-FIXED rebuild (2026-08-19). This file MUST share ssp370's CO2 axis:
        # the result is 126aer MINUS ssp370, so any difference in the CO2 channel
        # leaks straight into what is reported as an aerosol-removal signal. The
        # pre-fix hybrid carried the doubled ssp370 CO2 (965.3 vs 704.3 at 2050),
        # so pairing it with a fixed ssp370 would have contaminated the RAMIP
        # comparison with a 261 Gt CO2 offset growing to 471 Gt by 2079.
        # Old file: emissions_ssp370co2_ssp126aer_bc_2015-2079.nc
        cond_file    = os.path.join(
            EMIS_DIR, "emissions_ssp370co2_ssp126aer_bc_2015-2079_co2fix_bbv.nc"),
        realizations = [],                   # ignored: single-file ensemble
        time_dim     = "time",
        target_var   = "tas",
        map_years    = [2015, 2050, 2079],
        gen_cost     = 65,                   # ~year span; for shard load-balancing
        color        = "#8c564b",
    ),
    dict(
        name         = "aaer",
        data_dir     = os.path.join(DATA_ROOT, "AAER"),
        cond_file    = os.path.join(EMIS_DIR, "emissions_aaer_only_timefixed_bc_co2fix_bbv.nc"),
        realizations = ["001", "002", "003", "004", "005",
                        "006", "007", "008", "009", "010"],
        time_dim     = "time",
        map_years    = [1900, 2000, 2050],
        gen_cost     = 201,                  # ~year span; for shard load-balancing
        color        = "#ff7f0e",
    ),
    dict(
        name         = "ghg",
        data_dir     = os.path.join(DATA_ROOT, "GHG"),
        cond_file    = os.path.join(EMIS_DIR, "emissions_ghg_only_timefixed_bc_co2fix_bbv.nc"),
        realizations = ["001", "002", "003", "004", "005",
                        "006", "007", "008", "009", "010"],
        time_dim     = "time",
        map_years    = [1900, 2000, 2050],
        gen_cost     = 201,                  # ~year span; for shard load-balancing
        color        = "#2ca02c",
    ),
    # ── CESM2-SF experiments added with the open-burning cond set ─────────────
    # bmb and xaer are TRAINING scenarios on this branch (members 001-012 and
    # 001-008); the reference here is the full ensemble, as for aaer/ghg.
    # ee is ALSO a training scenario (101-112) since the VOLC channel; its
    # solar/land use/ozone forcing is still invisible to the cond.
    # Cond files: data/add_openburning_cond.py.
    dict(
        name         = "bmb",
        data_dir     = os.path.join(DATA_ROOT, "BMB"),
        cond_file    = os.path.join(EMIS_DIR, "emissions_bmb_only_timefixed_bc_co2fix_bbv.nc"),
        realizations = [f"{i:03d}" for i in range(1, 16)],
        time_dim     = "time",
        map_years    = [1900, 2000, 2050],
        gen_cost     = 201,
        color        = "#bcbd22",
    ),
    dict(
        name         = "ee",
        data_dir     = os.path.join(DATA_ROOT, "EE"),
        cond_file    = os.path.join(EMIS_DIR, "emissions_ee_only_timefixed_bc_co2fix_bbv.nc"),
        realizations = [f"{i}" for i in range(101, 116)],
        time_dim     = "time",
        map_years    = [1900, 2000, 2050],
        gen_cost     = 201,
        color        = "#7f7f7f",
    ),
    dict(
        name         = "xaer",
        data_dir     = os.path.join(DATA_ROOT, "xAER"),
        cond_file    = os.path.join(EMIS_DIR, "emissions_xaer_only_timefixed_bc_co2fix_bbv.nc"),
        realizations = [f"{i:03d}" for i in range(1, 11)],
        time_dim     = "time",
        map_years    = [1950, 2000, 2050],
        gen_cost     = 131,                  # 1920-2050
        color        = "#e377c2",
    ),
]

BASELINE_START = 1850
BASELINE_END   = 1900

# ── precipitation (PRECT) reference — CESM2 training trees ────────────────────
# cmip6/ has no precip files, so the PRECT output channel is evaluated against
# the CESM2 PRECT training trees (annual means, m/s, native f09 grid — same
# member-dir/chunk layout as training_data/TREFHT). ssp126/ssp245 have no CESM2
# PRECT data → model-only precip plots for those scenarios.
# LENS2 members: a 5-member subset (loading all 30 would dominate eval I/O);
# excludes the held-out validation member LE2-1231.001.
_PRECT_LENS2_MEMBERS = ["LE2-1001.001", "LE2-1011.001", "LE2-1021.002",
                        "LE2-1031.002", "LE2-1041.003"]
PRECT_REFS = {
    "hist":   dict(data_dir=os.path.join(PRECT_ROOT, "hist"),
                   realizations=_PRECT_LENS2_MEMBERS, time_dim="time"),
    "ssp370": dict(data_dir=os.path.join(PRECT_ROOT, "ssp370"),
                   realizations=_PRECT_LENS2_MEMBERS, time_dim="time"),
    "aaer":   dict(data_dir=os.path.join(PRECT_ROOT, "AAER"),
                   realizations=["001", "002", "003", "004", "005",
                                 "006", "007", "008", "009", "010"],
                   time_dim="time"),
    "ghg":    dict(data_dir=os.path.join(PRECT_ROOT, "GHG"),
                   realizations=["001", "002", "003", "004", "005",
                                 "006", "007", "008", "009", "010"],
                   time_dim="time"),
    "bmb":    dict(data_dir=os.path.join(PRECT_ROOT, "BMB"),
                   realizations=[f"{i:03d}" for i in range(1, 16)], time_dim="time"),
    "ee":     dict(data_dir=os.path.join(PRECT_ROOT, "EE"),
                   realizations=[f"{i}" for i in range(101, 116)], time_dim="time"),
    "xaer":   dict(data_dir=os.path.join(PRECT_ROOT, "xAER"),
                   realizations=[f"{i:03d}" for i in range(1, 11)], time_dim="time"),
}
# Precip anomaly map colour ranges (mm/day). Regional 10-yr-mean precip
# anomalies are O(1) mm/day even under strong forcing.
PRECIP_VMAX_ANOM = 2.0
PRECIP_VMAX_DIFF = 1.0

# ── normalized (multiplicative) bias diagnostic ──────────────────────────────
# A bias that is a constant FRACTION of local warming peaks at the poles purely
# because the poles warm ~2× more (real polar amplification) — so a uniform
# multiplicative over-sensitivity renders as a fake "polar mode" on the
# absolute-°C bias map. The normalized field  (model/cesm - 1)  separates the
# two cases: uniform overshoot → flat % sheet; genuine polar excess → a
# high-latitude ring ON TOP of the sheet.
# Threshold: only divide where CESM2 warming is comfortably above internal
# variability. 0.25 K sits below mid-century warming everywhere yet masks the
# low-warming bands / early decades where the ratio explodes on near-zero
# denominators.
NORM_BIAS_MIN_WARMING = 0.25     # K; mask |cesm anom| below this before dividing
NORM_BIAS_VMAX_PCT    = 50.0     # symmetric ± colour range for the % panel
NORM_BIAS_POLAR_LAT   = 60.0     # |lat| > this → polar band
NORM_BIAS_TROPIC_LAT  = 30.0     # |lat| < this → tropical band

# Two training members used as an internal-variability reference.
# Their ΔT difference is shown as a grey band on bias panels so the
# reader can judge whether model bias is within natural variability.
# Must NOT overlap with the held-out validation member (LE2-1231.001).
REF_REALIZATIONS = {
    "hist":   ["LE2-1011.001", "LE2-1021.002"],
    "ssp370": ["LE2-1011.001", "LE2-1021.002"],
}
# CMIP6 multimodel-mean global-mean tas anomaly time series (cmip6/*_mmm.nc).
# Already GLOBAL MEANS and already ~anomaly re 1850-1900. Drawn as a dotted
# reference line on the global-mean plot.
MMM_FILES = {
    "hist":   "historical_mmm.nc",
    "ssp126": "ssp126_mmm.nc",
    "ssp245": "ssp245_mmm.nc",
    "ssp370": "ssp370_mmm.nc",
}
_mmm_baseline = None   # cached historical_mmm 1850-1900 mean
SAMPLE_STEPS   = 50           # fewer steps than training → faster inference
BATCH_SIZE     = 16           # years per GPU batch
N_ENSEMBLE     = 5            # diffusion samples per experiment (ensemble-MEAN model
                             # field, matched to the multi-member CESM2 reference).
                             # N=1 gave a single noisy realization → large random
                             # patcorr/GMbias swings between checkpoints (aaer 0.08↔0.80,
                             # ssp370 +0.42↔+0.89) that swamped real A/B effects.
COND_VARS      = ["CO2", "SUL"]   # overridden from config_data.yaml cond_vars in main()
TARGET_VAR     = "TREFHT"          # overridden from --target-var in main()
LAT  = None   # set from first conditioning file in main()
LON  = None   # set from first conditioning file in main()

NULL_COND = -1.0   # CFG null value (pre-industrial baseline under normalisation)

# Per-channel anti-guidance scales (< 1.0 reduces overcounting, 1.0 = no change).
# Set both to 1.0 to disable and use direct conditioning (original behaviour).
GUIDANCE_CO2 = 1.0
GUIDANCE_SUL = 1.0
GUIDANCE_BC  = 1.0   # 3rd cond channel (BC); 1.0 = direct conditioning (no anti-guidance)

# Time windows for spatial IG maps, keyed by experiment name
IG_WINDOWS = {
    "hist":   [(1920, 1960, "1920–1960"), (1960, 1990, "1960–1990"), (1990, 2014, "1990–2014")],
    "ssp370": [(2020, 2050, "2020–2050"), (2050, 2080, "2050–2080"), (2080, 2100, "2080–2100")],
    "ssp126": [(2020, 2050, "2020–2050"), (2050, 2080, "2050–2080"), (2080, 2100, "2080–2100")],
    "ssp245": [(2020, 2050, "2020–2050"), (2050, 2080, "2050–2080"), (2080, 2100, "2080–2100")],
    "aaer":   [(1920, 1960, "1920–1960"), (1960, 1990, "1960–1990"), (1990, 2100, "1990–2100")],
    "ghg":    [(1920, 1970, "1920–1970"), (1970, 2020, "1970–2020"), (2050, 2100, "2050–2100")],
}

# Representative output locations for Option-C IG (name, lat°N, lon°E)
OUTPUT_LOCATIONS = [
    ("Arctic",     85,   0),
    ("N.America",  45, 260),
    ("Europe",     50,  10),
    ("E.Asia",     35, 120),
    ("Tropics",     0, 170),
    ("Antarctic", -70,   0),
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_latest_checkpoint(runs_dir: str) -> str:
    """Return path to the highest-epoch checkpoint in runs_dir."""
    paths = [p for p in glob.glob(os.path.join(runs_dir, "*.pt"))
             if not p.endswith("_best.pt")]
    if not paths:
        raise FileNotFoundError(f"No checkpoints found in {runs_dir}")

    def _epoch(p):
        m = re.search(r"_(\d+)\.pt$", os.path.basename(p))
        return int(m.group(1)) if m else -1

    best = max(paths, key=_epoch)
    print(f"[CHECKPOINT] Using: {best}  (epoch {_epoch(best)})")
    return best


def load_model(ckpt_path: str, config_path: str, device: torch.device):
    """Load UNet model from checkpoint and restore its cond anchors."""
    cfg = L.resolve_cfg(OmegaConf.load(config_path))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # train-components: the checkpoint says whether the model predicts additive
    # forcing components (and how to invert them); the model is built to match,
    # whatever the model config's component_classes says.
    global COMPONENTS_REC
    COMPONENTS_REC = ckpt.get("COMPONENTS")
    if COMPONENTS_REC and COMPONENTS_REC.get("layout") == "channels":
        # train-components10: no label; n_vars*5 channels in and out, whatever
        # the model config (the run overrode them on the command line)
        model: UNetModel3D = instantiate(
            cfg.model, component_classes=0,
            in_channels=int(COMPONENTS_REC["in_channels"]),
            out_channels=int(COMPONENTS_REC["out_channels"]))
    else:
        n_cls = len(COMPONENTS_REC["components"]) if COMPONENTS_REC else 0
        model: UNetModel3D = instantiate(cfg.model, component_classes=n_cls)
    if COMPONENTS_REC:
        print(f"[COMPONENTS] component model: {COMPONENTS_REC['components']}  "
              f"scale={COMPONENTS_REC['scale']}  dir={COMPONENTS_REC['dir']}")

    print(f"[MODEL] Checkpoint keys: {list(ckpt.keys())}")
    print(f"[MODEL] Global step: {ckpt.get('Global Step', 'n/a')}")

    missing, unexpected = model.load_state_dict(ckpt["EMA"], strict=False)
    if missing:
        print(f"[MODEL] {len(missing)} missing keys — zero-initialised")
        for k in missing[:5]:
            print(f"  {k}")
    if unexpected:
        print(f"[MODEL] {len(unexpected)} unexpected keys (old arch)")

    model = model.to(device).eval()
    # The conditioning pipeline is smooth -> min/max normalise. A checkpoint
    # trained with any of the variants removed on 2026-10-01 cannot be
    # reproduced by this build, and evaluating it anyway would normalise its
    # cond channels differently from training WITHOUT failing -- the failure
    # mode that invalidated a whole set of evals before. So refuse it.
    #
    # Checked on CONTENT, not on key presence: an mmlin checkpoint still
    # carries a COND_NORM dict (the raw-path anchors, unused here) and a PCA
    # dict whose bases are all None, so testing `ckpt.get("PCA")` for
    # truthiness rejects exactly the checkpoints this build is FOR.
    _bad = {}
    if (ckpt.get("COND_TRANSFORM") or "minmax") != "minmax":
        _bad["COND_TRANSFORM"] = ckpt["COND_TRANSFORM"]
    if (ckpt.get("COND_ORDER") or "normalize_last") != "normalize_last":
        _bad["COND_ORDER"] = ckpt["COND_ORDER"]
    _pca = ckpt.get("PCA") or {}
    _bases = [_pca.get("cond"), _pca.get("target")]
    for _e in (_pca.get("per_scenario") or {}).values():
        _bases += [_e.get("cond"), _e.get("target")]
    if any(b is not None for b in _bases):
        _bad["PCA"] = "fitted bases present"
    if _bad:
        raise SystemExit(
            f"[COND-GUARD] this checkpoint was trained with a conditioning "
            f"pipeline this build no longer implements: {_bad}. Evaluating it "
            f"here would silently normalise cond differently from training. "
            f"Check out a commit before the 2026-10-01 cleanup to evaluate it."
        )

    anc = ckpt.get("COND_ANCHORS")
    if anc and anc != "all4":
        from data.climate_dataset import set_anchor_scenarios
        set_anchor_scenarios(anc)
    from data.climate_dataset import set_processed_minmax_override
    pnorm = ckpt.get("COND_PROCESSED_NORM")
    if pnorm:
        set_processed_minmax_override(pnorm)
        print("[COND] using checkpoint-persisted anchors: "
              + ", ".join(f"{k}=({v[0]:.3e}, {v[1]:.3e})"
                          for k, v in pnorm.items()), flush=True)
    else:
        # CLEAR any override a previously loaded checkpoint set in this
        # process, and say so: refitting is only correct if this eval's cond
        # files and sigma match training exactly.
        set_processed_minmax_override(None)
        print("[COND] WARNING: checkpoint has no COND_PROCESSED_NORM — anchors "
              "will be REFIT from the reference files. Correct only if the "
              "cond files and cond_smooth_sigma match training exactly.")
    print(f"[COND] eval code: {os.path.abspath(__file__)}")

    return model, None


def extract_years(coord_vals) -> np.ndarray:
    """Extract integer years from cftime or integer coordinate array."""
    if hasattr(coord_vals[0], "year"):
        return np.array([int(str(v)[:4]) for v in coord_vals])
    return np.asarray(coord_vals, dtype=int)


def _ckpt_sigma(path):
    """cond_smooth_sigma persisted by training, or None for older checkpoints."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        v = ck.get("COND_SIGMA")
        return None if v is None else [float(x) for x in v]
    except Exception:                                            # noqa: BLE001
        return None


def build_cond_tensor(cond_file: str, cond_vars: list, time_dim: str,
                      cond_smooth_sigma=None, cond_smooth_method="gaussian"):
    """Load, smooth and min/max normalise the conditioning data.

    The smoothing must mirror the training-side pipeline in ClimateDataset
    exactly — otherwise the model is fed raw, spiky inventory fields at
    inference that it never saw in training, and it imprints the grid-scale
    texture (shipping lanes, flight paths) onto the output. The anchors come
    from the checkpoint (COND_PROCESSED_NORM), not from a refit.

    Returns:
        cond_tensor : torch.Tensor  (n_vars, T, H, W)
        years       : np.ndarray    (T,) integer years
        lat         : np.ndarray    (H,) latitude values from file
        lon         : np.ndarray    (W,) longitude values from file
    """
    raw = xr.open_dataset(cond_file)
    # Some cond files (e.g. emissions_ghg_only_timefixed.nc) store the time axis
    # as 'year'; the training-side loader renames it on open (78d5364).
    # Mirror that here so downstream stacking/chunking can rely on `time_dim`.
    if time_dim not in raw.dims and "year" in raw.dims:
        raw = raw.rename({"year": time_dim})
    raw = raw[cond_vars].chunk({time_dim: -1})
    # RAW values here: normalisation runs after smoothing, below.
    norm = raw[cond_vars]

    lat = norm["lat"].values.astype(np.float64)
    lon = norm["lon"].values.astype(np.float64)

    # to_stacked_array needs ("var", time_dim, "lat", "lon")
    stacked = norm.to_stacked_array("var", sample_dims=[time_dim, "lon", "lat"])
    stacked = stacked.transpose("var", time_dim, "lat", "lon")
    cond_tensor = torch.tensor(stacked.values, dtype=torch.float32)

    years = extract_years(norm[time_dim].values)

    # ── Spatial smoothing on conditioning (before normalisation) ─────────────
    # Reuse ClimateDataset's exact smoothing (data/climate_dataset.py) so eval
    # feeds the model the same denoised cond it trained on — same method
    # (gaussian/median) and per-channel sigma.
    if cond_smooth_sigma is not None:
        from data.climate_dataset import smooth_cond_spatial
        sigmas = ([float(cond_smooth_sigma)] * len(cond_vars)
                  if isinstance(cond_smooth_sigma, (int, float))
                  else [float(s) for s in cond_smooth_sigma])
        arr = smooth_cond_spatial(cond_tensor.numpy(), sigmas,
                                  cond_smooth_method, cond_vars)
        cond_tensor = torch.from_numpy(arr).contiguous()

    # ── Normalisation, AFTER smoothing, mirroring ClimateDataset ─────────────
    from data.climate_dataset import normalize_tensor_cond
    sig = (None if cond_smooth_sigma is None else
           ([float(cond_smooth_sigma)] * len(cond_vars)
            if isinstance(cond_smooth_sigma, (int, float))
            else [float(s_) for s_ in cond_smooth_sigma]))
    cond_tensor = normalize_tensor_cond(cond_tensor, cond_vars, sig).contiguous()

    raw.close()
    return cond_tensor, years, lat, lon


def generate_timeseries(
    model: UNetModel3D,
    scheduler: ContinuousDDPM,
    cond_tensor: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    sample_steps: int,
    batch_size: int = 16,
    seed: int | None = None,
    guidance_co2: float = 1.0,
    guidance_sul: float = 1.0,
    guidance_bc: float = 1.0,
    force_cfg: bool = False,
    autocast_dtype: torch.dtype | None = None,
    out_channels: int = 1,
    target_channel: int | None = 0,
    component: int | None = None,
) -> np.ndarray:
    """Diffusion sampling for every year in cond_tensor.

    component: train-components label (data/component_targets.COMPONENTS
        index); None for an ordinary model. Not combinable with CFG.

    Args:
        cond_tensor: (n_cond, T, H, W) normalised conditioning on CPU
        seed: optional RNG seed for reproducible ensemble members
        guidance_co2: per-channel CFG scale for CO2 (< 1.0 = anti-guidance)
        guidance_sul: per-channel CFG scale for SUL (< 1.0 = anti-guidance)
        guidance_bc:  per-channel CFG scale for BC (only used when cond has a
            3rd channel). formula:
                pred = pred_null + w_co2*(pred_co2 - pred_null)
                                 + w_sul*(pred_sul - pred_null)
                                 + w_bc *(pred_bc  - pred_null)
            All 1.0 → direct conditioning (original behaviour, 1 forward pass).
        out_channels:   number of diffusion target channels the model denoises
            jointly (TREFHT=1, TREFHT+PRECT=2).
        target_channel: which output channel to RETURN (0=TREFHT, 1=PRECT).
            None → return ALL channels (T, C, H, W) so one sampling pass can
            feed both the TREFHT and PRECT evaluations.
    Returns:
        numpy array (T, H, W) for ``target_channel``, or (T, C, H, W) when
        ``target_channel is None`` — in *normalised* model space
    """
    use_cfg = (force_cfg or (guidance_co2 != 1.0) or (guidance_sul != 1.0)
               or (guidance_bc != 1.0))
    if use_cfg and component is not None:
        raise SystemExit("component models are sampled without CFG: leave the "
                         "guidance scales at 1.0 and drop --force-cfg")

    if seed is not None:
        torch.manual_seed(seed)
    n_cond, T, H, W = cond_tensor.shape
    scheduler.set_timesteps(sample_steps)
    steps = torch.linspace(1.0, 0.0, sample_steps + 1, device=device)

    results = []
    for i in tqdm(range(0, T, batch_size), desc="  generating batches"):
        chunk = cond_tensor[:, i: i + batch_size]          # (C, B, H, W)
        B = chunk.shape[1]
        # model expects (B, C, 1, H, W)
        cond_b = chunk.permute(1, 0, 2, 3).unsqueeze(2).to(device=device, dtype=dtype)
        # Diffusion denoises ALL target channels jointly; we select target_channel
        # for the return after sampling.
        gen    = torch.randn(B, out_channels, 1, H, W, device=device, dtype=dtype)

        if use_cfg:
            # Per-channel "only" conditionings: keep one channel, null the rest.
            cond_co2_only = cond_b.clone()
            cond_co2_only[:, 1:] = NULL_COND         # keep CO2 (ch0), null aerosols
            cond_sul_only = cond_b.clone()
            cond_sul_only[:, 0] = NULL_COND          # CO2 nulled
            if n_cond >= 3:
                cond_sul_only[:, 2:] = NULL_COND     # also null BC → keep only SUL
            # Ordered list of (cond, weight) for the additive CFG decomposition.
            cfg_conds   = [cond_co2_only, cond_sul_only]
            cfg_weights = [guidance_co2, guidance_sul]
            if n_cond >= 3:
                cond_bc_only = cond_b.clone()
                cond_bc_only[:, 0:2] = NULL_COND     # keep only BC (ch2)
                cond_bc_only[:, 3:] = NULL_COND      # (null VOLC too)
                cfg_conds.append(cond_bc_only)
                cfg_weights.append(guidance_bc)
            if n_cond >= 4:
                # VOLC (ch3) has no guidance knob: weight 1 keeps its plain
                # conditional contribution in the additive decomposition,
                # which would otherwise drop the channel whenever CFG is on.
                cond_volc_only = cond_b.clone()
                cond_volc_only[:, 0:3] = NULL_COND
                cfg_conds.append(cond_volc_only)
                cfg_weights.append(1.0)
            cond_null = torch.full_like(cond_b, NULL_COND)
            n_pass = len(cfg_conds) + 1              # + the null pass

        # Mixed-precision context: ops auto-cast to autocast_dtype where the
        # backend supports it; unsupported ones (e.g. Conv3d shapes MIOpen
        # lacks a bf16 kernel for) fall back to fp32 cleanly inside the
        # autocast region — no hard dtype mismatch.
        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=autocast_dtype)
            if autocast_dtype is not None
            else contextlib.nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            for step_idx, t_idx in enumerate(scheduler.timesteps):
                t = scheduler.log_snr(steps[t_idx]).expand(B).to(dtype)
                if use_cfg:
                    # Batch the N CFG conditionings into ONE forward of n_pass*B
                    # (concat along batch) instead of separate launches. The UNet
                    # has no cross-batch ops (no batchnorm / cross-batch attention),
                    # so per-sample outputs are identical to running the passes
                    # separately — just one kernel launch.
                    gen_r = gen.repeat(n_pass, 1, 1, 1, 1)
                    t_r   = t.repeat(n_pass)
                    cond_r = torch.cat(cfg_conds + [cond_null], dim=0)
                    preds  = model(gen_r, t_r, cond_map=cond_r).split(B, dim=0)
                    pred_null = preds[-1]
                    pred = pred_null
                    for p_only, w in zip(preds[:-1], cfg_weights):
                        pred = pred + w * (p_only - pred_null)
                else:
                    pred = (model(gen, t, cond_map=cond_b) if component is None
                            else model(gen, t, cond_map=cond_b, component=component))
                # Scheduler step expects fp32; autocast may return bf16, so
                # cast pred back to gen's dtype before the update.
                gen  = scheduler.step(pred.to(gen.dtype), timestep=t_idx, sample=gen).prev_sample

        # Select the requested target channel; squeeze the (now leading) time dim.
        # gen: (B, out_channels, 1, H, W) → [:, target_channel] → (B, 1, H, W).
        if target_channel is None:
            results.append(gen.squeeze(2).cpu().float())                  # (B, C, H, W)
        else:
            results.append(gen[:, target_channel].squeeze(1).cpu().float())   # (B, H, W)

    return torch.cat(results, dim=0).numpy()   # (T, H, W) or (T, C, H, W)


COMPONENTS_REC = None   # set by load_model from the checkpoint's COMPONENTS entry


def _component_generator(exp, cond_tensor, model, scheduler, device, dtype, args,
                         autocast_dt, out_channels, target_channel,
                         cond_smooth_sigma, cond_smooth_method):
    """train-components: returns member(m) -> normalised field, like generate_timeseries.

    SF experiments (ghg/aaer/bmb/ee) ARE one component: member = C + s * f_X,
    sampled under the experiment's own cond. Every other experiment is the sum
        C + s * (mean_K f_ghg + mean_K f_aer + mean_K f_bmb + mean_K f_ee + f_int)
    with each SF component under its own cond (data/build_component_cond.py),
    averaged over --component-samples draws so that only f_int (one draw per
    member) carries the weather -- summing five single draws would carry five
    weathers. The component means are saved as components_<exp>.npz.
    """
    from data.component_targets import COMPONENTS, SF_COMPONENTS
    from data.build_component_cond import comp_path
    rec = COMPONENTS_REC
    with xr.open_dataset(os.path.join(rec["dir"], "baseline.nc")) as b:
        C = np.stack([b[v].values for v in rec["target_vars"]]).astype(np.float32)
    scale = np.asarray(rec["scale"], dtype=np.float32)
    shape_c = (1, -1, 1, 1)                      # (T, C, H, W) channel axis 1

    def sample(cond, comp, seed):
        return generate_timeseries(
            model, scheduler, cond, device, dtype, args.sample_steps, args.batch_size,
            seed=seed, autocast_dtype=autocast_dt, out_channels=out_channels,
            target_channel=None, component=COMPONENTS.index(comp))   # (T, C, H, W)

    def finish(total):
        x = total * scale.reshape(shape_c) + C[None]
        return x if target_channel is None else x[:, target_channel]

    name = exp["name"]
    parts = _component_parts_dir(args.output_dir)

    def keep(comp, m, piece):
        """Save one member's stochastic piece (s * f, normalised) for the
        decomposition rank 0 writes after reassembly (write_component_decomposition).
        Written before the member-shard part file, so rank 0 -- which waits for
        those -- always finds every member's piece on disk."""
        _atomic_savez(os.path.join(parts, f"{name}_{comp}_m{m:03d}.npz"),
                      piece=(piece * scale.reshape(shape_c)).astype(np.float32))

    if rec.get("layout") == "channels":
        from data.component_targets import split_channels
        nv = len(rec["target_vars"])
        print(f"  [COMPONENTS10] {name}: one pass of {rec['in_channels']} channels "
              f"per member under the scenario cond")

        def channel_member(m):
            g = generate_timeseries(
                model, scheduler, cond_tensor, device, dtype, args.sample_steps,
                args.batch_size, seed=m, autocast_dtype=autocast_dt,
                out_channels=int(rec["out_channels"]), target_channel=None)
            pieces = split_channels(g, nv, channel_axis=1)          # each (T, V, H, W)
            for c, f in pieces.items():
                keep(c, m, f)
            return finish(sum(pieces.values()))
        return channel_member

    if name in SF_COMPONENTS:
        print(f"  [COMPONENTS] {name}: single component under its own cond")

        def sf_member(m):
            f = sample(cond_tensor, name, seed=m)
            keep(name, m, f)
            return finish(f)
        return sf_member

    cdir = args.component_cond_dir
    for comp in COMPONENTS:      # fail before any sampling, not after four components
        f = comp_path(exp["cond_file"], comp, cdir)
        if not os.path.exists(f):
            raise FileNotFoundError(f)
    means = {}
    for k, comp in enumerate(SF_COMPONENTS):
        f = comp_path(exp["cond_file"], comp, cdir)
        ct, cyears, _, _ = build_cond_tensor(f, COND_VARS, exp["time_dim"],
                                             cond_smooth_sigma, cond_smooth_method)
        if ct.shape != cond_tensor.shape:
            raise SystemExit(f"{f}: shape {tuple(ct.shape)} != scenario cond "
                             f"{tuple(cond_tensor.shape)}")
        acc = None
        for j in range(args.component_samples):
            print(f"  [COMPONENTS] {name}: {comp} sample {j + 1}/{args.component_samples}")
            g = sample(ct, comp, seed=1_000_003 * (k + 1) + j)
            acc = g if acc is None else acc + g
        means[comp] = acc / args.component_samples
    fint = comp_path(exp["cond_file"], "int", cdir)
    ct_int, _, _, _ = build_cond_tensor(fint, COND_VARS, exp["time_dim"],
                                        cond_smooth_sigma, cond_smooth_method)
    if not torch.equal(ct_int, cond_tensor):
        raise SystemExit(f"{fint} differs from the scenario cond {exp['cond_file']}")
    forced = sum(means.values())
    # The forced means go to the parts dir; components_<name>.npz is written once,
    # complete with int, by write_component_decomposition on rank 0. (Every shard
    # rank computes these means, with the same seeds, so any rank's copy will do.)
    _atomic_savez(os.path.join(parts, f"{name}_forced.npz"), years=cyears,
                  **{c: (v * scale.reshape(shape_c)).astype(np.float32)
                     for c, v in means.items()})

    def composite_member(m):
        f_int = sample(cond_tensor, "int", seed=m)
        keep("int", m, f_int)
        return finish(forced + f_int)
    return composite_member


def _component_parts_dir(output_dir):
    d = os.path.join(output_dir, "_shards", "components")
    os.makedirs(d, exist_ok=True)
    return d


def _atomic_savez(path, **arrays):
    """np.savez via a temp name + rename, so a reader never sees half a file.
    The temp name must end in .npz or np.savez appends one and the rename misses."""
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def write_component_decomposition(name, cond_years, member_ids, out_dir,
                                  cesm_years=None, cesm_anom=None):
    """Decomposed output for ONE experiment of a component model.

    Every experiment gets the same three files, so they can be compared directly:
      components_<name>.npz            ensemble-mean field of each piece (ghg, aaer,
                                       bmb, ee, int; normalised space, (T, var, H, W)),
                                       the stochastic piece's per-member global means,
                                       and the baseline C
      components_<name>_globalmean.csv year x variable x component, normalised AND
                                       physical (degC, mm/day)
      components_<name>.png            the pieces against their sum and CESM2

    A single-forcing experiment (ghg/aaer/bmb/ee) IS one piece, so the others are
    absent there, not zero. For a composite experiment the four forced pieces are
    means over --component-samples draws and int is the mean over members, the
    only piece that carries weather.

    PHYSICAL UNITS. A piece's physical value is gmean(DENORM(C + piece)) -
    gmean(DENORM(C)): what that piece alone would do to the 1850-1900 baseline.
    For TREFHT DENORM is affine, so this is exact and the pieces add up to the
    total. For PRECT DENORM is expm1 of a log, so the pieces do NOT add up in
    mm/day -- only in normalised units; the 'sum' row is computed from the summed
    normalised field, not by adding the mm/day rows.
    """
    from data.component_targets import COMPONENTS, SF_COMPONENTS
    rec = COMPONENTS_REC
    tv = list(rec["target_vars"])
    parts = _component_parts_dir(out_dir)
    with xr.open_dataset(os.path.join(rec["dir"], "baseline.nc")) as b:
        C = np.stack([b[v].values for v in tv]).astype(np.float32)          # (V, H, W)

    channels = rec.get("layout") == "channels"
    pieces = {}
    if channels:
        # 10-channel model: every piece comes from every member's single pass
        stochs = list(rec["components"])
    else:
        stochs = ["int" if name not in SF_COMPONENTS else name]
        if name not in SF_COMPONENTS:
            with np.load(os.path.join(parts, f"{name}_forced.npz")) as z:
                for c in SF_COMPONENTS:
                    pieces[c] = z[c]
    got = [m for m in member_ids
           if all(os.path.exists(os.path.join(parts, f"{name}_{c}_m{m:03d}.npz"))
                  for c in stochs)]
    for m in sorted(set(member_ids) - set(got)):
        print(f"  [COMPONENTS] WARNING: member {m} lacks a {'/'.join(stochs)} piece")
    if not got:
        print(f"  [COMPONENTS] {name}: no {'/'.join(stochs)} pieces on disk; "
              "decomposition skipped")
        return
    draws = {}
    for c in stochs:
        arr = []
        for m in got:
            with np.load(os.path.join(parts, f"{name}_{c}_m{m:03d}.npz")) as z:
                arr.append(z["piece"])
        draws[c] = np.stack(arr)                               # (N, T, V, H, W)
        pieces[c] = draws[c].mean(axis=0)
    order = [c for c in (rec["components"] if channels else COMPONENTS) if c in pieces]
    total = sum(pieces[c] for c in order)                     # (T, V, H, W)

    def gm(x):                                                 # (..., H, W) -> (...)
        return area_weighted_gmean(x, LAT)

    def phys(piece, vi):                                       # (T, H, W) -> (T,)
        f = DENORM_FN[tv[vi]]
        return gm(f(C[vi][None] + piece)) - gm(f(C[vi][None]))

    _atomic_savez(
        os.path.join(out_dir, f"components_{name}.npz"),
        years=cond_years, target_vars=np.array(tv), components=np.array(order),
        member_ids=np.array(got), C=C,
        note=("normalised-space pieces s*f, ensemble means; field = C + sum. "
              "TREFHT degC = 21*x (+4.5 for absolute); PRECT is standardised "
              "log1p, additive only in these units"),
        **pieces, **{f"{c}_members_gmean": gm(d) for c, d in draws.items()})   # (N, T, V)

    rows = []
    for vi, var in enumerate(tv):
        unit = "degC" if var == "TREFHT" else "mm/day"
        for c in order + ["sum"]:
            fld = total if c == "sum" else pieces[c]
            nv, pv = gm(fld[:, vi]), phys(fld[:, vi], vi)
            sd = (gm(draws[c][:, :, vi]).std(axis=0, ddof=1) if c in draws and len(got) > 1
                  else np.full(len(cond_years), np.nan))
            for t, y in enumerate(cond_years):
                rows.append(f"{int(y)},{var},{c},{nv[t]:.6g},{pv[t]:.6g},{unit},"
                            f"{'' if np.isnan(sd[t]) else f'{sd[t]:.6g}'}")
    csv = os.path.join(out_dir, f"components_{name}_globalmean.csv")
    with open(csv, "w") as fh:
        fh.write("year,variable,component,value_norm,value_phys,unit_phys,"
                 "member_sd_norm\n" + "\n".join(rows) + "\n")

    colors = {"ghg": "#c0392b", "aaer": "#2471a3", "bmb": "#e08e0b", "ee": "#7d3c98",
              "int": "#148f77", "others": "#7d3c98", "residual": "#148f77"}
    fig, axes = plt.subplots(1, len(tv), figsize=(6.2 * len(tv), 4.2), squeeze=False)
    for vi, (var, ax) in enumerate(zip(tv, axes[0])):
        for c in order:
            ax.plot(cond_years, phys(pieces[c][:, vi], vi), color=colors[c], lw=1.4,
                    label=c + (f" (mean of {len(got)} members)" if c in draws else ""))
        if len(got) > 1:
            for c, d in draws.items():
                ms = np.stack([phys(x[:, vi], vi) for x in d])
                ax.fill_between(cond_years, ms.min(0), ms.max(0), color=colors[c],
                                alpha=0.15, lw=0)
        ax.plot(cond_years, phys(total[:, vi], vi), color="k", lw=2, label="sum (model)")
        if var == "TREFHT" and cesm_anom is not None:
            ax.plot(cesm_years, cesm_anom, color="0.5", lw=1.4, ls="--",
                    label="CESM2 (vs held-out 1850-1900)")
        ax.axhline(0, color="0.4", lw=0.6)
        ax.set_title(f"{var}" + ("" if var == "TREFHT" else
                     "  (pieces not additive in mm/day)"), fontsize=10)
        ax.set_ylabel("degC" if var == "TREFHT" else "mm/day")
        ax.set_xlabel("year"); ax.grid(alpha=0.25)
    axes[0][0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(f"{name}: decomposition into forcing components, "
                 "global mean relative to the 1850-1900 baseline C", fontsize=11)
    fig.tight_layout()
    png = os.path.join(out_dir, f"components_{name}.png")
    fig.savefig(png, dpi=130); plt.close(fig)

    for p in glob.glob(os.path.join(parts, f"{name}_*.npz")):
        os.remove(p)
    print(f"  [COMPONENTS] {name}: decomposition ({', '.join(order)}; "
          f"{len(got)} member(s)) -> {os.path.basename(csv)}, {os.path.basename(png)}")


def load_cesm2_annual_single(data_dir: str, realization: str, time_dim: str,
                              target_var: str = TARGET_VAR,
                              convert: str = "K_to_C") -> tuple:
    """Load CESM2 `target_var` for one realization, return (years, data array).

    data shape: (T, lat, lon), in °C (convert="K_to_C") or mm/day
    (convert="ms_to_mmday", for PRECT stored in m/s).

    If `data_dir` is a direct .nc file path, it is opened as-is and `realization`
    is ignored (useful for pre-regridded single-member files).
    """
    if os.path.isfile(data_dir):
        path = data_dir
    else:
        path = os.path.join(data_dir, realization, "*.nc")
    ds = xr.open_mfdataset(path, combine="by_coords",
                           chunks={time_dim: 50})[target_var]

    if convert == "K_to_C":
        ds = ds - 273.15
    elif convert == "ms_to_mmday":
        ds = ds * 8.64e7          # m/s → mm/day (×1000 m→mm, ×86400 s→day)
    else:
        raise ValueError(f"unknown convert={convert!r}")

    # Resample to annual mean if sub-annual (monthly/daily)
    if time_dim == "time":
        try:
            ds_annual = ds.resample(time="YE").mean().compute()
            years = extract_years(ds_annual.time.values)
            data  = ds_annual.values.astype(np.float32)         # (T, lat, lon)
        except Exception:
            # fallback: assume already annual
            ds.load()
            years = extract_years(ds[time_dim].values)
            data  = ds.values.astype(np.float32)
    else:
        ds.load()
        years = extract_years(ds[time_dim].values)
        data  = ds.values.astype(np.float32)

    return years, data


def load_cesm2_ensemble(data_dir: str, realizations: list, time_dim: str,
                         target_var: str = TARGET_VAR,
                         convert: str = "K_to_C") -> tuple:
    """Load CESM2 `target_var` for multiple realizations.

    Returns:
        years           : np.ndarray (T,) — years from first successfully loaded member
        cesm_ensemble   : np.ndarray (N, T, lat, lon) — all members on common years
    """
    # Pre-built ensemble file with a `member` dim (annual, model grid), e.g.
    # cmip6/historical.nc, ssp126.nc, ssp245.nc, ssp370.nc. Load all members at
    # once — already annual (no monthly resample), and `realizations` is ignored.
    if os.path.isfile(data_dir):
        ds = xr.open_dataset(data_dir)
        if "member" in ds.dims:
            ydim = "year" if "year" in ds[target_var].dims else time_dim
            scale, offset = ((1.0, -273.15) if convert == "K_to_C"
                             else (8.64e7, 0.0))
            tas = (ds[target_var] * scale + offset).transpose("member", ydim, "lat", "lon")
            years = extract_years(ds[ydim].values)
            arr = tas.values.astype(np.float32)              # (N, T, lat, lon)
            ds.close()
            print(f"    [REF] {os.path.basename(data_dir)}: {arr.shape[0]} members, "
                  f"{years[0]}-{years[-1]} (annual, single-file ensemble)")
            return years, arr
        ds.close()

    members = []
    common_years = None
    for real in realizations:
        try:
            yrs, data = load_cesm2_annual_single(data_dir, real, time_dim,
                                                 target_var, convert)
            if common_years is None:
                common_years = yrs
                members.append(data)
            else:
                # align to common years
                common, idx_c, idx_m = np.intersect1d(common_years, yrs, return_indices=True)
                members = [m[idx_c] for m in members]
                members.append(data[idx_m])
                common_years = common
        except Exception as e:
            print(f"    WARNING: could not load realization {real}: {e}")

    if not members:
        raise FileNotFoundError(f"No CESM2 members loaded from {data_dir}")

    return common_years, np.stack(members, axis=0)   # (N, T, lat, lon)


def area_weighted_gmean(data: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Area-weighted global mean.  data: (..., H, W), lat: (H,)."""
    w = np.cos(np.deg2rad(lat))[:, np.newaxis]           # (H, 1)
    w /= w.mean()
    return (data * w).mean(axis=(-2, -1))                # (...,)


def load_co2_global_annual(cond_file: str, time_dim: str, lat: np.ndarray) -> tuple:
    """Load raw (un-normalised) CO2 field and return the global annual total.

    The cond files store CO2 with units "Gt CO2 / year / gridpoint" — each
    gridcell already holds its own contribution, so the correct global total
    is a plain sum over (lat, lon), not an area-weighted mean. Cumulative
    sum over time then yields cumulative GtCO2, which is the physical axis
    used in TCRE diagrams.

    Returns
    -------
    years      : np.ndarray (T,)  integer years
    co2_annual : np.ndarray (T,)  global annual CO2 emissions (Gt CO2 / year)
    """
    ds = xr.open_dataset(cond_file)
    if time_dim not in ds.dims and "year" in ds.dims:
        ds = ds.rename({"year": time_dim})
    if "CO2" not in ds:
        ds.close()
        return None, None
    co2 = ds["CO2"].values.astype(np.float64)   # (T, H, W), GtCO2/yr/gridpoint
    years = extract_years(ds[time_dim].values)
    ds.close()
    co2_annual = co2.sum(axis=(-2, -1))          # (T,) GtCO2/yr globally
    return years, co2_annual


def plot_tcre(results: dict, out_path: str):
    """Plot ΔT vs cumulative CO2 (TCRE diagram) for hist + projections.

    X-axis : cumulative CO2 (area-weighted global mean of raw CO2 field,
             cumsummed from the start of the hist record). Each projection
             scenario gets its own hist+projection cumulative trajectory,
             so ssp370 and ssp126 diverge from the shared hist segment.
    Y-axis : global-mean temperature anomaly re 1850–1900.

    Solid lines  = model ensemble mean  (shaded spread when N > 1).
    Dashed lines = CESM2 ensemble mean  (shaded spread when N > 1).
    Linear regression slopes annotated for model and CESM2 per projection.
    """
    PROJECTIONS = [p for p in ("ssp370", "ssp126", "ssp245",
                               "h_cmip7", "vl_cmip7")
                   if p in results and results[p].get("co2_annual") is not None]

    if "hist" not in results or not PROJECTIONS:
        print("[TCRE] Need hist + at least one projection with co2_annual — skipping.")
        return

    # ── build per-projection cumulative CO2 lookup (hist + projection) ───
    # Each projection gets its own lookup so ssp370 and ssp126 share the
    # hist segment (1850-2014) and diverge from 2015 onwards.
    lookups = {}   # proj_name -> {year_int: cum_co2}
    for proj in PROJECTIONS:
        parts_y, parts_c = [], []
        for sc in ("hist", proj):
            d = results.get(sc, {})
            if d.get("co2_annual") is None:
                continue
            parts_y.append(d["co2_years"])
            parts_c.append(d["co2_annual"])
        if not parts_y:
            continue
        all_y = np.concatenate(parts_y)
        all_c = np.concatenate(parts_c)
        # dedupe any overlapping years, keeping the first occurrence (hist wins
        # on the 1850-2014 range by order of concatenation)
        _, keep_idx = np.unique(all_y, return_index=True)
        keep_idx = np.sort(keep_idx)
        all_y, all_c = all_y[keep_idx], all_c[keep_idx]
        order = np.argsort(all_y)
        all_y, all_c = all_y[order], all_c[order]
        lookups[proj] = dict(zip(all_y.astype(int), np.cumsum(all_c)))

    if not lookups:
        print("[TCRE] Could not build any cumulative CO2 lookup — skipping.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    ax_main, ax_bias = axes

    def get_cumco2(years, proj):
        return np.array([lookups[proj].get(int(y), np.nan) for y in years])

    # Any projection's lookup gives the same cumulative on hist's 1850-2014
    # range (shared segment), so pick the first for hist plotting.
    hist_proj = PROJECTIONS[0]

    # ── per-scenario plot ─────────────────────────────────────────────────
    # Draw hist once (shared segment), then each projection against its own
    # lookup so the X-axis accurately reflects that scenario's cumulative CO2.
    scenario_plot_list = [("hist", hist_proj)] + [(p, p) for p in PROJECTIONS]

    for sc, lookup_key in scenario_plot_list:
        d = results.get(sc)
        if d is None:
            continue
        c = d["color"]
        gen_ens  = d["gen_anom_ens"]          # (N_gen, T)
        gen_years = d["gen_years"]
        gen_mean = gen_ens.mean(axis=0)        # (T,)
        N_gen    = gen_ens.shape[0]

        cumco2 = get_cumco2(gen_years, lookup_key)
        valid  = ~np.isnan(cumco2)

        if N_gen == 1:
            ax_main.plot(cumco2[valid], gen_mean[valid], color=c, lw=1.8,
                         label=f"{sc} model")
        else:
            lo = gen_ens[:, valid].min(axis=0)
            hi = gen_ens[:, valid].max(axis=0)
            ax_main.fill_between(cumco2[valid], lo, hi, color=c, alpha=0.18)
            ax_main.plot(cumco2[valid], gen_mean[valid], color=c, lw=1.8,
                         label=f"{sc} model (N={N_gen})")

        if d.get("cesm_anom") is not None:
            cesm_ens   = d["cesm_anom_ens"]      # (N_cesm, T)
            cesm_mean  = d["cesm_anom"]           # (T,)
            cesm_years = d["cesm_years"]
            N_cesm     = cesm_ens.shape[0]

            cumco2_c = get_cumco2(cesm_years, lookup_key)
            valid_c  = ~np.isnan(cumco2_c)

            if N_cesm == 1:
                ax_main.plot(cumco2_c[valid_c], cesm_mean[valid_c],
                             color=c, lw=1.8, ls="--", alpha=0.8,
                             label=f"{sc} CESM2")
            else:
                lo_c = cesm_ens[:, valid_c].min(axis=0)
                hi_c = cesm_ens[:, valid_c].max(axis=0)
                ax_main.fill_between(cumco2_c[valid_c], lo_c, hi_c,
                                     facecolor=c, alpha=0.10, lw=0)
                ax_main.fill_between(cumco2_c[valid_c], lo_c, hi_c,
                                     facecolor="none", hatch="///",
                                     edgecolor=c, alpha=0.4, lw=0)
                ax_main.plot(cumco2_c[valid_c], cesm_mean[valid_c],
                             color=c, lw=1.8, ls="--", alpha=0.8,
                             label=f"{sc} CESM2 (N={N_cesm})")

            # bias panel: model − CESM2 on common years
            common_y, ig, ic = np.intersect1d(gen_years, cesm_years,
                                               return_indices=True)
            cumco2_common = get_cumco2(common_y, lookup_key)
            valid_b = ~np.isnan(cumco2_common)
            diff = gen_mean[ig] - cesm_mean[ic]
            ax_bias.plot(cumco2_common[valid_b], diff[valid_b],
                         color=c, lw=1.5, label=f"{sc}")
            if N_gen > 1:
                dlo = gen_ens[:, ig][:, valid_b].min(axis=0) - cesm_mean[ic][valid_b]
                dhi = gen_ens[:, ig][:, valid_b].max(axis=0) - cesm_mean[ic][valid_b]
                ax_bias.fill_between(cumco2_common[valid_b], dlo, dhi,
                                     color=c, alpha=0.15)

    # ── regression summary per projection (hist + projection combined) ────
    def _combined_regression(proj, key_ens, key_years):
        xs, ys = [], []
        for sc in ("hist", proj):
            d = results.get(sc)
            if d is None or d.get(key_ens) is None:
                continue
            yr = d[key_years]
            en = d[key_ens].mean(axis=0)
            cc = get_cumco2(yr, proj)
            v  = ~np.isnan(cc)
            xs.append(cc[v]);  ys.append(en[v])
        if not xs:
            return None, None
        xs = np.concatenate(xs);  ys = np.concatenate(ys)
        return np.polyfit(xs, ys, 1)

    fit_line_styles = {"ssp370": "-", "ssp126": "-.", "ssp245": "--"}
    for proj in PROJECTIONS:
        m_slope, m_int = _combined_regression(proj, "gen_anom_ens", "gen_years")
        c_slope, c_int = _combined_regression(proj, "cesm_anom_ens", "cesm_years")
        # x range: span of this projection's cumulative-CO2 trajectory
        xs_p = np.fromiter(lookups[proj].values(), dtype=float)
        x_range = np.array([xs_p.min(), xs_p.max()])
        ls = fit_line_styles.get(proj, ":")
        if m_slope is not None:
            ax_main.plot(x_range, m_slope * x_range + m_int,
                         color="k", lw=1.2, ls=ls,
                         label=f"Model fit {proj}  slope={m_slope:.4f}")
        if c_slope is not None:
            ax_main.plot(x_range, c_slope * x_range + c_int,
                         color="0.4", lw=1.2, ls=ls,
                         label=f"CESM2 fit {proj}  slope={c_slope:.4f}")
        # print the ratio so the user can read systemic TCRE bias scenario-by-scenario
        if m_slope is not None and c_slope is not None and c_slope != 0:
            print(f"  [TCRE] {proj}: model/CESM2 slope ratio = "
                  f"{m_slope / c_slope:.3f}  "
                  f"(model {m_slope:.4f}, CESM2 {c_slope:.4f})")

    ax_main.axhline(0, color="k", lw=0.6, ls=":")
    ax_main.set_xlabel("Cumulative CO₂ emissions (GtCO₂)")
    ax_main.set_ylabel("Global-mean TREFHT anomaly re 1850–1900 (°C)")
    proj_title = " + ".join(PROJECTIONS)
    ax_main.set_title(f"TCRE — ΔT vs cumulative CO₂  (hist + {proj_title})")
    ax_main.legend(fontsize=7, ncol=2)
    ax_main.grid(True, alpha=0.25)

    # grey ±|member diff| band on TCRE bias panel (internal variability reference)
    ref_band_drawn_tcre = False
    for sc, lookup_key in scenario_plot_list:
        d = results.get(sc)
        if d is None or d.get("ref_diff") is None or d.get("ref_years") is None:
            continue
        ry  = d["ref_years"]
        rd  = np.abs(d["ref_diff"])
        cc  = get_cumco2(ry, lookup_key)
        v   = ~np.isnan(cc)
        if v.any():
            label = "±|member diff| (nat. var.)" if not ref_band_drawn_tcre else None
            ax_bias.fill_between(cc[v], -rd[v], rd[v], color="grey", alpha=0.20,
                                 zorder=0, label=label)
            ref_band_drawn_tcre = True

    ax_bias.axhline(0, color="k", lw=0.9)
    ax_bias.set_xlabel("Cumulative CO₂ emissions (GtCO₂)")
    ax_bias.set_ylabel("Bias: model − CESM2 (°C)")
    ax_bias.set_title("TCRE bias")
    ax_bias.legend(fontsize=8)
    ax_bias.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  → saved {out_path}")

    # ── Structured summary: per-scenario + combined slopes, for training log ──
    def _standalone_regression(sc, key_ens, key_years):
        d = results.get(sc)
        if d is None or d.get(key_ens) is None:
            return None, None, 0
        yr = d[key_years]
        en = d[key_ens].mean(axis=0)
        lookup_key = sc if sc in lookups else (PROJECTIONS[0] if PROJECTIONS else None)
        if lookup_key is None:
            return None, None, 0
        cc = get_cumco2(yr, lookup_key)
        v  = ~np.isnan(cc)
        if v.sum() < 5:
            return None, None, 0
        a, b = np.polyfit(cc[v], en[v], 1)
        return float(a), float(b), int(v.sum())

    # Build a standalone ghg cumulative-CO2 lookup if ghg data are present,
    # so its TCRE slope is computed against its own cumCO2 trajectory.
    if "ghg" in results and results["ghg"].get("co2_annual") is not None:
        d = results["ghg"]
        gy = np.asarray(d["co2_years"]).astype(int)
        gc = np.asarray(d["co2_annual"])
        order = np.argsort(gy)
        gy, gc = gy[order], gc[order]
        lookups["ghg"] = dict(zip(gy, np.cumsum(gc)))

    summary = {"per_scenario": {}, "combined": {}}
    for sc in ("hist", "ssp370", "ssp126", "ssp245", "ghg"):
        if sc not in results:
            continue
        ms, _, n_m = _standalone_regression(sc, "gen_anom_ens", "gen_years")
        cs, _, n_c = _standalone_regression(sc, "cesm_anom_ens", "cesm_years")
        if ms is None or cs is None or cs == 0:
            continue
        summary["per_scenario"][sc] = {
            "model_slope": ms,
            "cesm_slope":  cs,
            "ratio":       ms / cs,
            "bias_pct":    100.0 * (ms / cs - 1.0),
            "n_points":    max(n_m, n_c),
        }
    for proj in PROJECTIONS:
        ms, _ = _combined_regression(proj, "gen_anom_ens", "gen_years")
        cs, _ = _combined_regression(proj, "cesm_anom_ens", "cesm_years")
        if ms is None or cs is None or cs == 0:
            continue
        summary["combined"][f"hist+{proj}"] = {
            "model_slope": float(ms),
            "cesm_slope":  float(cs),
            "ratio":       float(ms / cs),
            "bias_pct":    float(100.0 * (ms / cs - 1.0)),
        }

    # Grep-friendly block for log scraping by the trainer
    print("[TCRE SUMMARY]")
    for sc, s in summary["per_scenario"].items():
        print(f"  [TCRE] {sc:12s} model={s['model_slope']:.4f}  "
              f"CESM2={s['cesm_slope']:.4f}  ratio={s['ratio']:.3f}  "
              f"bias={s['bias_pct']:+.1f}%  N={s['n_points']}")
    for sc, s in summary["combined"].items():
        print(f"  [TCRE] {sc:12s} model={s['model_slope']:.4f}  "
              f"CESM2={s['cesm_slope']:.4f}  ratio={s['ratio']:.3f}  "
              f"bias={s['bias_pct']:+.1f}%")

    try:
        import json
        summary_path = os.path.join(os.path.dirname(out_path), "tcre_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  → saved {summary_path}")
    except Exception as e:
        print(f"  [TCRE] WARNING: failed to write tcre_summary.json: {e}")


def compute_ig_per_output_location(
    model: UNetModel3D,
    scheduler: ContinuousDDPM,
    cond_tensor: torch.Tensor,
    lat: np.ndarray,
    lon: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    years: np.ndarray,
    windows: list,
    output_locations: list = OUTPUT_LOCATIONS,
    n_ig_steps: int = 20,
    batch_size: int = 4,
    t_proxy: float = 0.2,
    seed: int = 42,
) -> dict:
    """Compute Integrated Gradients of T at each output location w.r.t. conditioning.

    For each output location (lat_o, lon_o), computes IG of the predicted
    temperature at that specific grid cell w.r.t. CO2 and SUL conditioning maps.

    The resulting attribution map answers: "which conditioning grid points drive
    the temperature prediction at this output location?" — i.e., the model's
    implicit teleconnection from forcing to local temperature.

    One backward pass per output location per IG step, so cost scales as
    K × n_ig_steps × T rather than H×W × n_ig_steps × T.

    Returns
    -------
    dict[location_name][window_label] = {
        "co2": (H, W),    # mean |IG| from CO2 conditioning
        "sul": (H, W),    # mean |IG| from SUL conditioning
        "lat_idx": int,
        "lon_idx": int,
    }
    """
    _, T_total, H, W = cond_tensor.shape

    # Snap output locations to nearest grid cell
    loc_indices = []
    for loc_name, lat_o, lon_o in output_locations:
        lat_idx = int(np.argmin(np.abs(lat - lat_o)))
        lon_idx = int(np.argmin(np.abs(lon - lon_o)))
        loc_indices.append((loc_name, lat_idx, lon_idx))
        print(f"  [IG loc] {loc_name:12s}: grid ({lat_idx:3d},{lon_idx:3d})"
              f" = ({lat[lat_idx]:+6.1f}°N, {lon[lon_idx]:+7.1f}°E)")

    K = len(loc_indices)

    # Running (T, H, W) IG accumulator per location and channel
    ig_raw = {
        loc_name: {
            "co2": np.zeros((T_total, H, W), dtype=np.float32),
            "sul": np.zeros((T_total, H, W), dtype=np.float32),
        }
        for loc_name, _, _ in loc_indices
    }

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    for t_start in tqdm(range(0, T_total, batch_size), desc="  IG batches"):
        t_end = min(t_start + batch_size, T_total)
        B = t_end - t_start

        cond_actual = (
            cond_tensor[:, t_start:t_end]    # (2, B, H, W)
            .permute(1, 0, 2, 3)             # (B, 2, H, W)
            .unsqueeze(2)                    # (B, 2, 1, H, W)
            .to(device=device, dtype=dtype)
        )
        cond_null_b = torch.full_like(cond_actual, NULL_COND)
        delta = cond_actual - cond_null_b    # (B, 2, 1, H, W)

        noise   = torch.randn(B, 1, 1, H, W, device=device, dtype=dtype, generator=rng)
        t_val   = torch.full((B,), t_proxy, device=device, dtype=dtype)
        log_snr = scheduler.log_snr(t_val)
        x_clean = torch.zeros(B, 1, 1, H, W, device=device, dtype=dtype)
        x_noisy = scheduler.add_noise(x_clean, noise, log_snr).detach()
        log_snr = log_snr.detach()

        # Gradient accumulators: (B, H, W) per location and channel
        sum_grads = {
            loc_name: {
                "co2": torch.zeros(B, H, W, device=device, dtype=dtype),
                "sul": torch.zeros(B, H, W, device=device, dtype=dtype),
            }
            for loc_name, _, _ in loc_indices
        }

        for k in range(1, n_ig_steps + 1):
            alpha = k / n_ig_steps
            cond_k = (cond_null_b + alpha * delta).detach().requires_grad_(True)

            v_pred  = model(x_noisy, log_snr, cond_map=cond_k)
            pred_x0 = scheduler.predict_start_from_v(x_noisy, log_snr, v_pred)
            pred_map = pred_x0.squeeze(1).squeeze(1)    # (B, H, W)

            # One backward per output location; retain graph for all but the last
            for i, (loc_name, lat_idx, lon_idx) in enumerate(loc_indices):
                T_local = pred_map[:, lat_idx, lon_idx]   # (B,)
                retain  = (i < K - 1)
                grads   = torch.autograd.grad(
                    T_local.sum(), cond_k, retain_graph=retain
                )[0]    # (B, 2, 1, H, W)
                sum_grads[loc_name]["co2"] += grads[:, 0, 0]
                sum_grads[loc_name]["sul"] += grads[:, 1, 0]

        delta_co2 = delta[:, 0, 0].detach()    # (B, H, W)
        delta_sul = delta[:, 1, 0].detach()

        for loc_name, _, _ in loc_indices:
            ig_raw[loc_name]["co2"][t_start:t_end] = (
                delta_co2 * (sum_grads[loc_name]["co2"] / n_ig_steps)
            ).cpu().numpy()
            ig_raw[loc_name]["sul"][t_start:t_end] = (
                delta_sul * (sum_grads[loc_name]["sul"] / n_ig_steps)
            ).cpu().numpy()

    # Average |IG| over time windows
    result = {}
    for loc_name, lat_idx, lon_idx in loc_indices:
        result[loc_name] = {}
        for y_start, y_end, label in windows:
            mask = (years >= y_start) & (years <= y_end)
            if not mask.any():
                continue
            result[loc_name][label] = {
                "co2":     np.abs(ig_raw[loc_name]["co2"][mask]).mean(axis=0),
                "sul":     np.abs(ig_raw[loc_name]["sul"][mask]).mean(axis=0),
                "lat_idx": lat_idx,
                "lon_idx": lon_idx,
            }
    return result


def compute_saliency_per_output_location(
    model: UNetModel3D,
    scheduler: ContinuousDDPM,
    cond_tensor: torch.Tensor,
    lat: np.ndarray,
    lon: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    years: np.ndarray,
    windows: list,
    output_locations: list = OUTPUT_LOCATIONS,
    batch_size: int = 4,
    t_proxy: float = 0.2,
    seed: int = 42,
) -> dict:
    """Compute saliency maps of T at each output location w.r.t. conditioning.

    Saliency = |∂T(lat_o, lon_o) / ∂cond| evaluated at the actual conditioning
    (no baseline interpolation). Much faster than IG — one forward + K backward
    passes per batch — but can saturate in flat regions of the input space.

    Returns same dict structure as compute_ig_per_output_location.
    """
    _, T_total, H, W = cond_tensor.shape

    loc_indices = []
    for loc_name, lat_o, lon_o in output_locations:
        lat_idx = int(np.argmin(np.abs(lat - lat_o)))
        lon_idx = int(np.argmin(np.abs(lon - lon_o)))
        loc_indices.append((loc_name, lat_idx, lon_idx))
        print(f"  [SAL loc] {loc_name:12s}: grid ({lat_idx:3d},{lon_idx:3d})"
              f" = ({lat[lat_idx]:+6.1f}°N, {lon[lon_idx]:+7.1f}°E)")

    K = len(loc_indices)

    sal_raw = {
        loc_name: {
            "co2": np.zeros((T_total, H, W), dtype=np.float32),
            "sul": np.zeros((T_total, H, W), dtype=np.float32),
        }
        for loc_name, _, _ in loc_indices
    }

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    for t_start in tqdm(range(0, T_total, batch_size), desc="  Saliency batches"):
        t_end = min(t_start + batch_size, T_total)
        B = t_end - t_start

        cond_actual = (
            cond_tensor[:, t_start:t_end]
            .permute(1, 0, 2, 3)
            .unsqueeze(2)
            .to(device=device, dtype=dtype)
        ).detach().requires_grad_(True)

        noise   = torch.randn(B, 1, 1, H, W, device=device, dtype=dtype, generator=rng)
        t_val   = torch.full((B,), t_proxy, device=device, dtype=dtype)
        log_snr = scheduler.log_snr(t_val)
        x_clean = torch.zeros(B, 1, 1, H, W, device=device, dtype=dtype)
        x_noisy = scheduler.add_noise(x_clean, noise, log_snr).detach()
        log_snr = log_snr.detach()

        v_pred   = model(x_noisy, log_snr, cond_map=cond_actual)
        pred_x0  = scheduler.predict_start_from_v(x_noisy, log_snr, v_pred)
        pred_map = pred_x0.squeeze(1).squeeze(1)    # (B, H, W)

        for i, (loc_name, lat_idx, lon_idx) in enumerate(loc_indices):
            T_local = pred_map[:, lat_idx, lon_idx]   # (B,)
            retain  = (i < K - 1)
            grads   = torch.autograd.grad(
                T_local.sum(), cond_actual, retain_graph=retain
            )[0]    # (B, 2, 1, H, W)
            sal_raw[loc_name]["co2"][t_start:t_end] = grads[:, 0, 0].detach().abs().cpu().numpy()
            sal_raw[loc_name]["sul"][t_start:t_end] = grads[:, 1, 0].detach().abs().cpu().numpy()

    result = {}
    for loc_name, lat_idx, lon_idx in loc_indices:
        result[loc_name] = {}
        for y_start, y_end, label in windows:
            mask = (years >= y_start) & (years <= y_end)
            if not mask.any():
                continue
            result[loc_name][label] = {
                "co2":     sal_raw[loc_name]["co2"][mask].mean(axis=0),
                "sul":     sal_raw[loc_name]["sul"][mask].mean(axis=0),
                "lat_idx": lat_idx,
                "lon_idx": lon_idx,
            }
    return result


def compute_baseline(gmean: np.ndarray, years: np.ndarray,
                     start=BASELINE_START, end=BASELINE_END) -> float:
    mask = (years >= start) & (years <= end)
    if not mask.any():
        raise ValueError(f"No years in [{start},{end}] for baseline")
    return float(gmean[mask].mean())


# ─────────────────────────────────────────────────────────────────────────────
# NetCDF output
# ─────────────────────────────────────────────────────────────────────────────

def save_netcdf(
    name: str,
    gen_ensemble: np.ndarray,
    gen_years: np.ndarray,
    out_path: str,
    ckpt_path: str,
    var: str = "TREFHT",
    units: str = "degC",
):
    """Save the emulator's raw output: absolute fields, one map per year.

    Variables written (prefix = `var`, e.g. TREFHT or PRECT)
    -----------------
    {var}_model   (member, year, lat, lon)  — absolute, in `units`

    THAT IS THE WHOLE FILE. No anomalies, no global means, no ensemble means,
    no CESM2 reference. Every one of those is a reduction of this array that an
    analysis script can do for itself in a line:

        anomaly      = da - da.sel(year=slice(1850, 1900)).mean()
        global mean  = da.weighted(np.cos(np.deg2rad(da.lat))).mean(("lat","lon"))
        ensemble mean= da.mean("member")

    Writing them here instead fixed a baseline period, a weighting and a
    reference ensemble into the file, so a script that wanted different ones had
    to ignore most of it — and the file carried four copies of the same data.

    The CESM2 reference is deliberately absent: it is not model output, it does
    not change between evaluations, and it is already on disk in the training
    tree and under cmip6/. Analysis scripts read it from there.
    """
    n_members = gen_ensemble.shape[0]
    ds = xr.Dataset(
        {
            f"{var}_model": xr.DataArray(
                gen_ensemble,
                dims=["member", "year", "lat", "lon"],
                coords={"member": np.arange(1, n_members + 1),
                        "year": gen_years, "lat": LAT, "lon": LON},
                attrs={"units": units,
                       "long_name": f"Emulated {var}, absolute, all members"}),
        },
        attrs={
            "experiment":       name,
            "checkpoint":       os.path.basename(ckpt_path),
            "n_model_ensemble": n_members,
            "description":      "CESM2 aerosol emulator output — absolute fields",
        },
    )
    ds.to_netcdf(out_path)
    print(f"  → saved {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def load_mmm_anomaly(scenario: str):
    """CMIP6 multimodel-mean global-mean tas anomaly (re 1850-1900) for a scenario.

    The cmip6/*_mmm.nc files are pre-computed GLOBAL MEANS (tas(time), monthly)
    and already ~anomalies re 1850-1900; we re-subtract the historical_mmm
    1850-1900 mean for exactness. Returns (years, anom) or None if unavailable.
    """
    global _mmm_baseline
    fn = MMM_FILES.get(scenario)
    if fn is None:
        return None
    path = os.path.join(SCRATCH, "cmip6", fn)
    if not os.path.isfile(path):
        return None

    def _annual(p):
        ds = xr.open_dataset(p)
        t = ds["tas"]
        if "time" in t.dims:
            t = t.resample(time="YE").mean()
            yrs = extract_years(t["time"].values)
        else:
            ydim = "year" if "year" in t.dims else list(t.dims)[0]
            yrs = extract_years(ds[ydim].values)
        vals = np.asarray(t.values, dtype=float).reshape(len(yrs))
        ds.close()
        return yrs, vals

    try:
        if _mmm_baseline is None:
            hy, hv = _annual(os.path.join(SCRATCH, "cmip6", MMM_FILES["hist"]))
            m = (hy >= BASELINE_START) & (hy <= BASELINE_END)
            _mmm_baseline = float(hv[m].mean()) if m.any() else 0.0
        yrs, vals = _annual(path)
        return yrs, vals - _mmm_baseline
    except Exception as e:
        print(f"  [MMM] could not load {fn}: {e}")
        return None


def plot_timeseries(results: dict, out_path: str,
                    var: str = "TREFHT", units: str = "°C",
                    title_word: str = "temperature",
                    include_mmm: bool = True):
    """results[name] = dict(gen_anom, cesm_anom, gen_years, cesm_years, color)

    Top panel : anomaly time series — model (solid) vs CESM2 member (dashed)
    Bottom panel : bias = model − CESM2 on common years

    var/units/title_word label the axes; include_mmm draws the CMIP6
    multimodel-mean overlay (tas-only — disable for precip).
    """
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    for name, d in results.items():
        c = d["color"]
        gen_anom_ens  = d["gen_anom_ens"]            # (N_ENS, T)
        gen_anom_mean = gen_anom_ens.mean(axis=0)    # (T,)
        gen_years     = d["gen_years"]
        N_gen = gen_anom_ens.shape[0]

        if N_gen == 1:
            # Single member — just draw the line, no spread
            ax_top.plot(gen_years, gen_anom_mean, color=c, lw=2.0,
                        label=f"{name} (model)")
        else:
            # Multiple members — shaded min/max spread + mean
            gen_lo = gen_anom_ens.min(axis=0)
            gen_hi = gen_anom_ens.max(axis=0)
            ax_top.fill_between(gen_years, gen_lo, gen_hi, color=c, alpha=0.18)
            ax_top.plot(gen_years, gen_anom_mean, color=c, lw=2.0,
                        label=f"{name} (model mean ± spread, N={N_gen})")

        # CMIP6 multimodel-mean reference (dotted, scenario colour)
        mmm = load_mmm_anomaly(name) if include_mmm else None
        if mmm is not None:
            my, ma = mmm
            ax_top.plot(my, ma, color=c, lw=1.3, ls=":", alpha=0.9,
                        label=f"{name} (CMIP6 MMM)")

        if d.get("cesm_anom") is not None:
            cesm_anom_ens  = d["cesm_anom_ens"]    # (N_CESM, T)
            cesm_anom_mean = d["cesm_anom"]          # (T,)
            cesm_years     = d["cesm_years"]
            N_cesm = cesm_anom_ens.shape[0]

            if N_cesm == 1:
                ax_top.plot(cesm_years, cesm_anom_mean, color=c, lw=2.0,
                            ls="--", alpha=0.8, label=f"{name} (CESM2)")
            else:
                cesm_lo = cesm_anom_ens.min(axis=0)
                cesm_hi = cesm_anom_ens.max(axis=0)
                ax_top.fill_between(cesm_years, cesm_lo, cesm_hi,
                                    facecolor=c, alpha=0.10, lw=0)
                ax_top.fill_between(cesm_years, cesm_lo, cesm_hi,
                                    facecolor="none", hatch="///",
                                    edgecolor=c, alpha=0.4, lw=0)
                ax_top.plot(cesm_years, cesm_anom_mean, color=c, lw=2.0,
                            ls="--", alpha=0.8,
                            label=f"{name} (CESM2 mean ± spread, N={N_cesm})")

            common, idx_gen, idx_cs = np.intersect1d(
                gen_years, cesm_years, return_indices=True
            )
            # bias: model ensemble mean vs CESM2 ensemble mean
            diff_mean = gen_anom_mean[idx_gen] - cesm_anom_mean[idx_cs]
            ax_bot.plot(common, diff_mean, color=c, lw=1.5, label=name)
            # shade model spread around bias
            if N_gen > 1:
                diff_lo = gen_anom_ens[:, idx_gen].min(axis=0) - cesm_anom_mean[idx_cs]
                diff_hi = gen_anom_ens[:, idx_gen].max(axis=0) - cesm_anom_mean[idx_cs]
                ax_bot.fill_between(common, diff_lo, diff_hi, alpha=0.15, color=c)

    # grey ±|member diff| band on bias panel (internal variability reference)
    ref_band_drawn = False
    for name, d in results.items():
        if d.get("ref_diff") is not None and d.get("ref_years") is not None:
            rd = np.abs(d["ref_diff"])
            ry = d["ref_years"]
            label = "±|member diff| (nat. var.)" if not ref_band_drawn else None
            ax_bot.fill_between(ry, -rd, rd, color="grey", alpha=0.20,
                                zorder=0, label=label)
            ref_band_drawn = True

    n_gen_label = gen_anom_ens.shape[0] if results else 1
    ax_top.axhline(0, color="k", lw=0.6, ls=":")
    ax_top.axvspan(BASELINE_START, BASELINE_END, color="grey", alpha=0.12, label="baseline period")
    ax_top.set_xlabel("")
    ax_top.set_ylabel(f"{var} anomaly ({units})")
    ax_top.set_title(
        f"Global-mean {title_word} anomaly vs 1850–1900  "
        f"(model solid, CESM2 dashed — {n_gen_label}-member ensemble)"
    )
    ax_top.legend(fontsize=8, ncol=2)
    ax_top.grid(True, alpha=0.25)

    ax_bot.axhline(0, color="k", lw=0.9)
    ax_bot.axvspan(BASELINE_START, BASELINE_END, color="grey", alpha=0.12)
    ax_bot.set_xlabel("Year")
    ax_bot.set_ylabel(f"Bias: model − CESM2 ({units})")
    ax_bot.set_title(
        "Model bias relative to CESM2 ensemble mean"
        + (" (shaded = model min/max spread)" if n_gen_label > 1 else "")
    )
    ax_bot.legend(fontsize=8, ncol=2)
    ax_bot.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  → saved {out_path}")


def save_csv(results: dict, out_path: str, unit_tag: str = "degC"):
    """Save global-mean anomaly and bias to a CSV file.

    Columns: experiment, year, model_anom_<unit_tag>, cesm_anom_<unit_tag>,
    bias_<unit_tag> (unit_tag: degC for TREFHT, mmday for PRECT).
    bias = model_anom - cesm_anom on common years; NaN where CESM2 unavailable.
    """
    import csv
    rows = []
    for name, d in results.items():
        gen_anom_mean = d["gen_anom_ens"].mean(axis=0)   # (T,)
        gen_years     = d["gen_years"]

        if d.get("cesm_anom") is not None:
            cesm_anom_mean = d["cesm_anom"]
            cesm_years     = d["cesm_years"]
            common, idx_gen, idx_cs = np.intersect1d(
                gen_years, cesm_years, return_indices=True
            )
            cesm_lookup = {int(yr): float(cesm_anom_mean[i])
                           for yr, i in zip(common, idx_cs)}
        else:
            cesm_lookup = {}

        for i, yr in enumerate(gen_years):
            yr = int(yr)
            model_anom = float(gen_anom_mean[i])
            cesm_anom  = cesm_lookup.get(yr, float("nan"))
            bias       = model_anom - cesm_anom if not np.isnan(cesm_anom) else float("nan")
            rows.append({
                "experiment":     name,
                "year":           yr,
                f"model_anom_{unit_tag}": round(model_anom, 4),
                f"cesm_anom_{unit_tag}":  round(cesm_anom, 4) if not np.isnan(cesm_anom) else "",
                f"bias_{unit_tag}":       round(bias, 4)       if not np.isnan(bias)      else "",
            })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["experiment", "year", f"model_anom_{unit_tag}",
                           f"cesm_anom_{unit_tag}", f"bias_{unit_tag}"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"  → saved {out_path}")


def save_decadal_csv(results: dict, out_path: str, unit_tag: str = "degC",
                     include_mmm: bool = True):
    """Decadal means of the global-mean anomaly per experiment.

    Columns: experiment, decade, model_anom_<unit_tag>, cesm_anom_<unit_tag>,
             bias_<unit_tag>, mmm_anom_<unit_tag>, n_years.
    `decade` is the start year (e.g. 2050 = mean over 2050-2059); edge decades
    may be partial — `n_years` gives the count averaged. bias = model - cesm.
    include_mmm: CMIP6 multimodel-mean column (tas-only — disable for precip).
    """
    import csv
    from collections import defaultdict
    rows = []
    for name, d in results.items():
        gen_anom_mean = d["gen_anom_ens"].mean(axis=0)   # (T,)
        gen_years     = d["gen_years"]

        cesm_lookup = {}
        if d.get("cesm_anom") is not None:
            common, idx_gen, idx_cs = np.intersect1d(
                gen_years, d["cesm_years"], return_indices=True
            )
            cesm_lookup = {int(yr): float(d["cesm_anom"][i])
                           for yr, i in zip(common, idx_cs)}

        mmm_lookup = {}
        mmm = load_mmm_anomaly(name) if include_mmm else None
        if mmm is not None:
            mmm_lookup = {int(y): float(a) for y, a in zip(mmm[0], mmm[1])}

        acc = defaultdict(lambda: {"m": [], "c": [], "mmm": []})
        for i, yr in enumerate(gen_years):
            yr = int(yr)
            dec = (yr // 10) * 10
            acc[dec]["m"].append(float(gen_anom_mean[i]))
            if yr in cesm_lookup:
                acc[dec]["c"].append(cesm_lookup[yr])
            if yr in mmm_lookup:
                acc[dec]["mmm"].append(mmm_lookup[yr])

        for dec in sorted(acc):
            a = acc[dec]
            m  = float(np.mean(a["m"]))
            c  = float(np.mean(a["c"]))   if a["c"]   else float("nan")
            mm = float(np.mean(a["mmm"])) if a["mmm"] else float("nan")
            bias = m - c if not np.isnan(c) else float("nan")
            rows.append({
                "experiment":      name,
                "decade":          dec,
                f"model_anom_{unit_tag}": round(m, 4),
                f"cesm_anom_{unit_tag}":  round(c, 4)    if not np.isnan(c)    else "",
                f"bias_{unit_tag}":       round(bias, 4) if not np.isnan(bias) else "",
                f"mmm_anom_{unit_tag}":   round(mm, 4)   if not np.isnan(mm)   else "",
                "n_years":         len(a["m"]),
            })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["experiment", "decade", f"model_anom_{unit_tag}",
                           f"cesm_anom_{unit_tag}", f"bias_{unit_tag}",
                           f"mmm_anom_{unit_tag}", "n_years"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"  → saved {out_path}")


def _nearest_year(years: np.ndarray, target: int) -> int:
    """Return the year in `years` closest to `target`."""
    idx = np.argmin(np.abs(years - target))
    return int(years[idx])


def _window_indices(years: np.ndarray, target: int, window: int = 10):
    """Indices of years inside a `window`-year span centered on `target`.
    For even windows, span is [target - window//2 + 1, target + window//2]
    (clipped to the available range)."""
    half = window // 2
    lo = target - half + 1
    hi = target + half
    mask = (years >= lo) & (years <= hi)
    idx = np.where(mask)[0]
    if idx.size == 0:
        idx = np.array([int(np.argmin(np.abs(years - target)))])
    return idx


def _normalized_bias_field(anom_gen: np.ndarray, anom_cs: np.ndarray):
    """Normalized multiplicative bias  (model/cesm - 1) * 100  [%].

    Both inputs are ENSEMBLE-MEAN window-mean anomaly fields (H, W); the mean
    is taken BEFORE the ratio so internal variability does not blow up the
    denominator (per-member ratios explode on near-zero cells). Cells where
    |cesm anom| < NORM_BIAS_MIN_WARMING are masked (np.nan) to avoid
    divide-by-near-zero in low-warming bands / early decades.

    Returns a masked-float (H, W) percent field (np.nan where masked).
    """
    valid = np.abs(anom_cs) >= NORM_BIAS_MIN_WARMING
    out = np.full(anom_cs.shape, np.nan, dtype=np.float64)
    out[valid] = (anom_gen[valid] / anom_cs[valid] - 1.0) * 100.0
    return out


def _normalized_bias_bands(pct_field: np.ndarray, lat: np.ndarray):
    """Area-weighted (cos-lat) mean of the masked % field over polar / tropical
    bands.  Reuses the same cos-lat weighting as area_weighted_gmean, but
    restricted to a latitude band and skipping masked (np.nan) cells.

    Returns dict with polar_pct / tropical_pct / polar_minus_tropical_pct
    (values are None if a band has no valid cells).
    """
    w = np.cos(np.deg2rad(lat))[:, np.newaxis]           # (H, 1), as in area_weighted_gmean
    w = w / w.mean()
    w_full = np.broadcast_to(w, pct_field.shape)

    def _band_mean(band_mask_1d):
        m = band_mask_1d[:, np.newaxis] & np.isfinite(pct_field)
        wsum = float(w_full[m].sum())
        if wsum <= 0.0:
            return None
        return float((pct_field[m] * w_full[m]).sum() / wsum)

    polar    = _band_mean(np.abs(lat) > NORM_BIAS_POLAR_LAT)
    tropical = _band_mean(np.abs(lat) < NORM_BIAS_TROPIC_LAT)
    pmt = (polar - tropical) if (polar is not None and tropical is not None) else None
    return {
        "polar_pct":               polar,
        "tropical_pct":            tropical,
        "polar_minus_tropical_pct": pmt,
        "min_warming_K":           NORM_BIAS_MIN_WARMING,
        "polar_lat":               NORM_BIAS_POLAR_LAT,
        "tropical_lat":            NORM_BIAS_TROPIC_LAT,
    }


def safe_plot(fn, *args, **kwargs):
    """Run a plotting function; never let it abort the run.

    WHY THIS EXISTS: the per-experiment loop writes TREFHT_*.nc, THEN plots,
    THEN writes PRECT_*.nc. On 2026-08-13 a cartopy/shapely incompatibility
    raised inside plot_anomaly_maps (GEOSException from _draw_gridliner) and
    killed the process between those two writes, so a ~5 h 25-member
    ssp370-126aer run produced its temperature file and silently lost the
    precipitation field that had already been generated and was sitting in RAM.

    Figures are cheap and reproducible from the NetCDF (replot_eval.py); the
    samples are not. A plotting failure is therefore logged and stepped over,
    not raised.
    """
    import traceback
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        label = getattr(fn, "__name__", str(fn))
        print(f"  [PLOT-FAIL] {label}: {type(exc).__name__}: {exc}")
        print(f"  [PLOT-FAIL] continuing — NetCDF output is unaffected; "
              f"re-plot later with replot_eval.py")
        traceback.print_exc()
        return None


def plot_anomaly_maps(name: str, gen_data: np.ndarray, gen_years: np.ndarray,
                      baseline_map: np.ndarray, map_years: list,
                      cesm_data: np.ndarray | None, cesm_years: np.ndarray | None,
                      out_path: str,
                      gen_ensemble: np.ndarray | None = None,
                      cesm_ensemble: np.ndarray | None = None,
                      var: str = "TREFHT",
                      units: str = "°C",
                      cmap=None,
                      vmax_anom: float = 4.0,
                      vmax_diff: float = 2.0,
                      do_norm_bias: bool = True):
    """Spatial anomaly maps at requested years.

    gen_data    : (T, H, W)       generated field ensemble mean [`units`]
    baseline_map: (H, W)          time-mean over 1850-1900 from hist
    gen_ensemble : (N, T, H, W)   individual model members (optional)
    cesm_ensemble: (M, T, H, W)   individual CESM2 members (optional)
    var/units/cmap/vmax_*         : field label, unit label, colormap and
                                    symmetric colour ranges (TREFHT defaults;
                                    PRECT uses BrBG + mm/day ranges)
    do_norm_bias : the normalized multiplicative-bias diagnostic only makes
                   sense for warming fields — disabled for precip

    Rows:
      0 — Model anomaly  (re 1850-1900)
      1 — CESM2 anomaly  (re 1850-1900)   [only if cesm_data provided]
      2 — Difference: Model − CESM2        [only if cesm_data provided]
          Stippling marks grid cells where the difference is statistically
          significant (Welch t-test p < 0.05 across ensemble members),
          i.e. not explained by natural climate variability.
    """
    has_cesm = (cesm_data is not None) and (cesm_years is not None)
    n_cols = len(map_years)
    n_rows = 3 if has_cesm else 1
    row_labels = ["Model"]
    if has_cesm:
        row_labels += ["CESM2", "Model − CESM2"]

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 3.5 * n_rows),
        subplot_kw={"projection": ccrs.PlateCarree()},
        squeeze=False,
    )

    if cmap is None:
        cmap = plt.cm.RdBu_r
    norm_anom = mcolors.TwoSlopeNorm(vcenter=0, vmin=-vmax_anom, vmax=vmax_anom)
    norm_diff = mcolors.TwoSlopeNorm(vcenter=0, vmin=-vmax_diff, vmax=vmax_diff)

    def _plot_panel(ax, data, norm, title):
        data_cyc, lon_cyc = add_cyclic_point(data, coord=LON)
        da = xr.DataArray(
            data_cyc, dims=["lat", "lon"],
            coords={"lat": LAT, "lon": lon_cyc},
            attrs={"units": units},
        )
        da.plot.pcolormesh(
            ax=ax, cmap=cmap, norm=norm,
            transform=ccrs.PlateCarree(),
            add_colorbar=True,
            cbar_kwargs={"label": units, "shrink": 0.75},
        )
        ax.add_feature(cfeature.COASTLINE, lw=0.5)
        ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3,
                          color="grey", alpha=0.5, linestyle="--")
        gl.top_labels   = False
        gl.right_labels = False
        ax.set_title(title, fontsize=9)
        # Global mean annotation in bottom-right corner
        gmean = float(area_weighted_gmean(data[np.newaxis], LAT)[0])
        ax.text(0.98, 0.03, f"GM: {gmean:+.2f}{units}",
                transform=ax.transAxes, fontsize=7.5, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="none"))

    win = 10
    for col, yr_target in enumerate(map_years):
        idx_gen = _window_indices(gen_years, yr_target, win)
        win_gen = (int(gen_years[idx_gen[0]]), int(gen_years[idx_gen[-1]]))
        anom_gen = gen_data[idx_gen].mean(axis=0) - baseline_map  # (H, W)

        _plot_panel(axes[0, col], anom_gen, norm_anom,
                    f"{name} model  ({win_gen[0]}–{win_gen[1]})")

        if has_cesm:
            idx_cs = _window_indices(cesm_years, yr_target, win)
            win_cs = (int(cesm_years[idx_cs[0]]), int(cesm_years[idx_cs[-1]]))
            anom_cs = cesm_data[idx_cs].mean(axis=0) - baseline_map

            _plot_panel(axes[1, col], anom_cs, norm_anom,
                        f"{name} CESM2  ({win_cs[0]}–{win_cs[1]})")
            _plot_panel(axes[2, col], anom_gen - anom_cs, norm_diff,
                        f"Model − CESM2  ({win_gen[0]}–{win_gen[1]})")

            # Stipple where difference is significant vs natural variability
            if gen_ensemble is not None and cesm_ensemble is not None:
                # Per-member window-mean anomalies: (N, H, W) and (M, H, W)
                gen_members  = gen_ensemble[:, idx_gen].mean(axis=1)  - baseline_map
                cesm_members = cesm_ensemble[:, idx_cs].mean(axis=1) - baseline_map
                # Welch's t-test at each grid point
                _, pvals = stats.ttest_ind(gen_members, cesm_members,
                                           axis=0, equal_var=False)       # (H, W)
                sig_mask = pvals < 0.05
                # Overlay stipple dots on significant grid cells
                lon_idx, lat_idx = np.meshgrid(np.arange(sig_mask.shape[1]),
                                               np.arange(sig_mask.shape[0]))
                sig_lats = LAT[lat_idx[sig_mask]]
                sig_lons = LON[lon_idx[sig_mask]]
                ax_diff = axes[2, col]
                plot_kw = dict(color="k", s=0.3, alpha=0.5, linewidths=0, rasterized=True)
                ax_diff.scatter(sig_lons, sig_lats, transform=ccrs.PlateCarree(),
                                zorder=5, **plot_kw)

    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=10)

    fig.suptitle(f"{var} anomaly vs 1850–1900 — {name} (10-yr mean centered on target)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  → saved {out_path}")

    # ── ADDITIVE: normalized (multiplicative) bias diagnostic ────────────────
    # Strictly separate figure + sibling JSON so the existing anomaly_maps_*.png
    # and tcre_summary.json stay byte-for-byte unchanged. Scalars are computed
    # on the LATEST window (the late-period warming where multiplicative
    # over-sensitivity is largest and the ratio is best conditioned).
    norm_scalars = None
    if has_cesm and do_norm_bias:
        try:
            fig_n, axes_n = plt.subplots(
                1, n_cols,
                figsize=(5 * n_cols, 3.5),
                subplot_kw={"projection": ccrs.PlateCarree()},
                squeeze=False,
            )
            norm_pct = mcolors.TwoSlopeNorm(
                vcenter=0, vmin=-NORM_BIAS_VMAX_PCT, vmax=NORM_BIAS_VMAX_PCT)

            def _plot_pct(ax, data, title):
                # Mirrors _plot_panel's RdBu_r/TwoSlopeNorm idiom but labels in
                # % (not °C) and annotates a cos-lat band split instead of a GM.
                data_cyc, lon_cyc = add_cyclic_point(data, coord=LON)
                da = xr.DataArray(data_cyc, dims=["lat", "lon"],
                                  coords={"lat": LAT, "lon": lon_cyc})
                da.plot.pcolormesh(
                    ax=ax, cmap=cmap, norm=norm_pct,
                    transform=ccrs.PlateCarree(), add_colorbar=True,
                    cbar_kwargs={"label": "%", "shrink": 0.75})
                ax.add_feature(cfeature.COASTLINE, lw=0.5)
                ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
                gl = ax.gridlines(draw_labels=True, linewidth=0.3,
                                  color="grey", alpha=0.5, linestyle="--")
                gl.top_labels   = False
                gl.right_labels = False
                ax.set_title(title, fontsize=9)

            for col, yr_target in enumerate(map_years):
                idx_gen = _window_indices(gen_years, yr_target, win)
                idx_cs  = _window_indices(cesm_years, yr_target, win)
                win_gen = (int(gen_years[idx_gen[0]]), int(gen_years[idx_gen[-1]]))
                anom_gen = gen_data[idx_gen].mean(axis=0) - baseline_map     # (H, W)
                anom_cs  = cesm_data[idx_cs].mean(axis=0) - baseline_map     # (H, W)
                pct = _normalized_bias_field(anom_gen, anom_cs)             # (H, W) % w/ nan
                bands = _normalized_bias_bands(pct, LAT)
                _plot_pct(axes_n[0, col],
                          pct, f"{name} (model/CESM2−1)  ({win_gen[0]}–{win_gen[1]})")
                # annotate the numeric artifact-vs-genuine split per window
                if bands["polar_minus_tropical_pct"] is not None:
                    axes_n[0, col].text(
                        0.98, 0.03,
                        f"P−T: {bands['polar_minus_tropical_pct']:+.1f}%",
                        transform=axes_n[0, col].transAxes, fontsize=7.5,
                        ha="right", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  alpha=0.7, ec="none"))
                # scalars from the latest window column
                if col == n_cols - 1:
                    norm_scalars = bands
                    norm_scalars["window"] = list(win_gen)
            axes_n[0, 0].set_ylabel("Norm. bias [%]", fontsize=10)
            fig_n.suptitle(
                f"Normalized multiplicative bias (model/CESM2 − 1) [%] — {name}\n"
                f"(masked where |CESM2 anom| < {NORM_BIAS_MIN_WARMING:g} K; "
                "flat sheet = uniform over-sensitivity, polar ring = genuine excess)",
                fontsize=11)
            fig_n.tight_layout()
            norm_out = os.path.join(os.path.dirname(out_path),
                                    f"normalized_bias_{name}.png")
            fig_n.savefig(norm_out, dpi=150)
            plt.close(fig_n)
            print(f"  → saved {norm_out}")
        except Exception as e:
            print(f"  [NORMBIAS] WARNING: skipping normalized-bias diagnostic "
                  f"for {name}: {e}")
            norm_scalars = None

    return norm_scalars


def _plot_loc_attribution(name: str, results: dict, out_path_prefix: str,
                          method: str, cbar_label: str):
    """Shared plot helper for per-location attribution maps (IG or saliency).

    One figure per output location saved as {out_path_prefix}_{loc_name}.png.
    Rows: CO2, SUL, raw difference (|CO2|-|SUL|), normalised ratio.
    Columns: one per time window.  ★ marks the output location on every panel.
    """
    if not results:
        print(f"  [{method}] No results to plot for {name}, skipping.")
        return

    for loc_name, window_data in results.items():
        windows = list(window_data.keys())
        if not windows:
            continue

        n_cols = len(windows)
        n_rows = 4   # CO2 | SUL | raw diff | normalised ratio

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(5 * n_cols, 3.5 * n_rows),
            subplot_kw={"projection": ccrs.PlateCarree()},
            squeeze=False,
        )

        # Shared colour scale per channel (98th percentile across all windows)
        vmax_co2 = max(
            np.percentile(window_data[w]["co2"], 98) for w in windows
        )
        vmax_sul = max(
            np.percentile(window_data[w]["sul"], 98) for w in windows
        )
        vmax_co2 = max(vmax_co2, 1e-9)
        vmax_sul = max(vmax_sul, 1e-9)

        # Shared symmetric colour scale for raw difference
        diffs = [window_data[w]["co2"] - window_data[w]["sul"] for w in windows]
        vmax_diff = max(np.percentile(np.abs(d), 98) for d in diffs)
        vmax_diff = max(vmax_diff, 1e-9)

        lat_idx = window_data[windows[0]]["lat_idx"]
        lon_idx = window_data[windows[0]]["lon_idx"]
        out_lat = float(LAT[lat_idx])
        out_lon = float(LON[lon_idx])

        def _star(ax):
            ax.plot(out_lon, out_lat, transform=ccrs.PlateCarree(),
                    marker="*", color="blue", markersize=12,
                    markeredgecolor="white", markeredgewidth=0.8,
                    zorder=10, linestyle="none")

        def _gridlines(ax):
            gl = ax.gridlines(draw_labels=True, linewidth=0.3,
                              color="grey", alpha=0.5, linestyle="--")
            gl.top_labels   = False
            gl.right_labels = False

        def _plot_map(ax, data, vmax, title):
            data_cyc, lon_cyc = add_cyclic_point(data, coord=LON)
            da = xr.DataArray(data_cyc, dims=["lat", "lon"],
                              coords={"lat": LAT, "lon": lon_cyc})
            da.plot.pcolormesh(ax=ax, cmap="YlOrRd", vmin=0, vmax=vmax,
                               transform=ccrs.PlateCarree(), add_colorbar=True,
                               cbar_kwargs={"label": cbar_label, "shrink": 0.75})
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            _gridlines(ax)
            ax.set_title(title, fontsize=9)
            _star(ax)

        def _plot_div(ax, data, vmax, title, cbar_lbl):
            data_cyc, lon_cyc = add_cyclic_point(data, coord=LON)
            da = xr.DataArray(data_cyc, dims=["lat", "lon"],
                              coords={"lat": LAT, "lon": lon_cyc})
            da.plot.pcolormesh(ax=ax, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                               transform=ccrs.PlateCarree(), add_colorbar=True,
                               cbar_kwargs={"label": cbar_lbl, "shrink": 0.75})
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            _gridlines(ax)
            ax.set_title(title, fontsize=9)
            _star(ax)

        for col, window in enumerate(windows):
            co2 = window_data[window]["co2"]
            sul = window_data[window]["sul"]
            raw_diff  = co2 - sul
            denom     = co2 + sul
            norm_ratio = np.where(denom > 1e-12, raw_diff / denom, 0.0)

            _plot_map(axes[0, col], co2, vmax_co2,
                      f"CO2 → {loc_name}\n{window}")
            _plot_map(axes[1, col], sul, vmax_sul,
                      f"SUL → {loc_name}\n{window}")
            _plot_div(axes[2, col], raw_diff, vmax_diff,
                      f"|CO2|−|SUL| → {loc_name}\n{window}",
                      f"Δ{cbar_label}  (red=CO2 dom.)")
            _plot_div(axes[3, col], norm_ratio, 1.0,
                      f"(|CO2|−|SUL|)/(|CO2|+|SUL|) → {loc_name}\n{window}",
                      "ratio  (red=CO2, blue=SUL)")

        axes[0, 0].set_ylabel("CO2",         fontsize=10)
        axes[1, 0].set_ylabel("SUL",         fontsize=10)
        axes[2, 0].set_ylabel("Raw diff",    fontsize=10)
        axes[3, 0].set_ylabel("Norm. ratio", fontsize=10)

        fig.suptitle(
            f"{method} → T at {loc_name} ({out_lat:+.1f}°N, {out_lon:.1f}°E)"
            f" — {name}\n"
            "(★ = output location; red = CO2 dominates, blue = SUL dominates)",
            fontsize=11,
        )
        fig.tight_layout()
        out_path = f"{out_path_prefix}_{loc_name}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  → saved {out_path}")


def plot_ig_per_location(name: str, ig_results: dict, out_path_prefix: str):
    """Plot IG attribution maps per output location."""
    _plot_loc_attribution(name, ig_results, out_path_prefix,
                          method="Integrated Gradients", cbar_label="|IG attr.|")


def plot_saliency_per_location(name: str, sal_results: dict, out_path_prefix: str):
    """Plot saliency maps per output location."""
    _plot_loc_attribution(name, sal_results, out_path_prefix,
                          method="Saliency", cbar_label="|∂T/∂cond|")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # COND_VARS / TARGET_VAR are module-level defaults overridden below from
    # config_data.yaml (cond_vars) and --target-var. Declared global up front so
    # the argparse default reference and the later reassignment agree.
    global COND_VARS, TARGET_VAR
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir",    default=RUNS_DIR)
    parser.add_argument("--checkpoint",  default=None,
                        help="Path to a specific checkpoint file. "
                             "Overrides --runs-dir / find_latest_checkpoint.")
    parser.add_argument("--output-dir",  default="${LUMI_EVAL_OUT}")
    parser.add_argument("--model-config", default=CONFIG_PATH,
                        help="Path to the model/trainer config yaml (default: "
                             "configs/config_aero.yaml). Override for checkpoints "
                             "trained with a different model.{in,out,cond}_channels "
                             "(e.g. an A/B arm with a different channel set) — the "
                             "checkpoint itself doesn't store its architecture, so "
                             "this must match what the checkpoint was trained with.")
    parser.add_argument("--data-config", default="configs/config_data.yaml",
                        help="Path to the data config yaml (default: "
                             "configs/config_data.yaml). Override to match "
                             "--model-config for checkpoints trained with a "
                             "different target_vars/cond_vars set.")
    parser.add_argument("--sample-steps",  type=int, default=SAMPLE_STEPS)
    parser.add_argument("--batch-size",    type=int, default=BATCH_SIZE)
    parser.add_argument("--ig-n-steps",    type=int, default=30,
                        help="IG interpolation steps (more = more accurate, slower)")
    parser.add_argument("--ig-batch-size", type=int, default=8,
                        help="Years per GPU batch for IG (keep small to avoid OOM)")
    parser.add_argument("--skip-ig",            action="store_true", default=True,
                        help="Skip spatial IG attribution maps (saves time/memory; default: True)")
    parser.add_argument("--skip-saliency",      action="store_true", default=True,
                        help="Skip saliency maps (saves time/memory; default: True)")
    parser.add_argument("--run-xai",            action="store_true",
                        help="Run all XAI figures (IG + saliency); off by default")
    parser.add_argument("--saliency-batch-size", type=int, default=8,
                        help="Years per GPU batch for saliency (default: 8)")
    parser.add_argument("--guidance-co2", type=float, default=GUIDANCE_CO2,
                        help="Per-channel CFG scale for CO2 (default: %(default)s). "
                             "< 1.0 reduces CO2 warming contribution; enables 3-pass CFG.")
    parser.add_argument("--guidance-sul", type=float, default=GUIDANCE_SUL,
                        help="Per-channel CFG scale for SUL (default: %(default)s). "
                             "> 1.0 amplifies aerosol cooling; enables 3-pass CFG.")
    parser.add_argument("--guidance-bc", type=float, default=GUIDANCE_BC,
                        help="Per-channel CFG scale for BC (default: %(default)s). "
                             "Only applied when the model has a 3rd cond channel; "
                             "!= 1.0 enables the 4-pass CFG decomposition.")
    parser.add_argument("--null-bc", action="store_true",
                        help="Set the BC cond channel (ch2) to the null value (-1.0) "
                             "for the whole eval, in a single joint forward pass. "
                             "This matches the training-time cfg_bc_drop conditioning "
                             "exactly (in-distribution), unlike --guidance-bc 0.0 which "
                             "goes through the additive CFG decomposition. A/B against "
                             "a default eval of the same checkpoint to isolate BC's "
                             "inference-time contribution.")
    parser.add_argument("--target-var", default=TARGET_VAR,
                        help="Which model OUTPUT channel to evaluate "
                             "(default: %(default)s). Must be one of target_vars in "
                             "config_data.yaml; selects the diffusion output channel "
                             "and the matching per-channel denormalisation.")
    parser.add_argument("--skip-precip", action="store_true",
                        help="Skip the PRECT side-evaluation (PRECT_*.nc, "
                             "anomaly_maps_prect_*, global_mean_anomaly_precip.*) "
                             "that otherwise runs automatically when the model "
                             "has a PRECT output channel.")
    parser.add_argument("--force-cfg", action="store_true",
                        help="Always use the 3-pass CFG decomposition even when both "
                             "guidance scales are 1.0.  Useful to isolate the bias from "
                             "the additive decomposition vs the guidance scale values.")
    parser.add_argument("--component-samples", type=int,
                        default=int(os.environ.get("COMPONENT_SAMPLES", 10)),
                        help="train-components models only: samples averaged per "
                             "SF component (ghg/aaer/bmb/ee) to get its forced "
                             "response; each member then adds one int sample. "
                             "Env default COMPONENT_SAMPLES (run_eval_aero.sh has no "
                             "passthrough for new flags).")
    parser.add_argument("--component-full", action="store_true",
                        default=os.environ.get("COMPONENT_FULL_EVAL", "0") == "1",
                        help="train-components models only: also evaluate the composite "
                             "experiments (hist, SSPs, RAMIP, xAER). Each costs "
                             "4*K + members sampling passes instead of members, so the "
                             "routine watcher evals (4 h limit) skip them. Env default "
                             "COMPONENT_FULL_EVAL=1.")
    parser.add_argument("--component-cond-dir", default=None,
                        help="train-components models only: folder with the "
                             "*_comp-<c>_bbv.nc cond files (data/build_component_cond.py); "
                             "default = the folder of each experiment's cond_file.")
    parser.add_argument("--members", type=int, default=N_ENSEMBLE,
                        help="Number of diffusion ensemble members to generate per "
                             "experiment (default: %(default)s).  More members give "
                             "a better estimate of model spread but take longer.")
    parser.add_argument("--export", default=None,
                        help="SLURM-style key=value pairs, e.g. 'members=10'.  "
                             "Parsed for 'members=N'; --members takes precedence.")
    parser.add_argument("--experiments", nargs="+", default=None,
                        metavar="NAME",
                        help="Only run these experiments by name (e.g. ssp126). "
                             "Default: all of "
                             f"{[e['name'] for e in EXPERIMENTS]}. "
                             "Baseline is still taken from hist CESM2 ensemble.")
    parser.add_argument("--fp32", action="store_true",
                        help="Force float32 inference (default: bf16). "
                             "Use to A/B against bf16 if precision is suspect.")
    parser.add_argument("--shard-rank", type=int,
                        default=int(os.environ.get("SLURM_PROCID", 0)),
                        help="Index of this shard among --n-shards. "
                             "Defaults to $SLURM_PROCID so srun --ntasks=N gives "
                             "automatic experiment-level parallelism.")
    parser.add_argument("--n-shards",   type=int,
                        default=int(os.environ.get("SLURM_NTASKS", 1)),
                        help="Total number of shards. Each shard runs the "
                             "subset experiments_to_run[rank::n_shards]. "
                             "Defaults to $SLURM_NTASKS.")
    args = parser.parse_args()

    # Parse --export="members=N" if --members was not set explicitly
    if args.export:
        for token in args.export.split(","):
            token = token.strip()
            if token.startswith("members="):
                try:
                    args.members = int(token.split("=", 1)[1])
                except ValueError:
                    pass
    if args.run_xai:
        args.skip_ig       = False
        args.skip_saliency = False

    os.makedirs(args.output_dir, exist_ok=True)

    # Sharded LUMI runs override ROCR_VISIBLE_DEVICES per rank, which can race
    # with SLURM's own GPU binding and leave torch.cuda.is_available()==False
    # on some ranks (e.g. ranks 0/1/3 in job 18580141 silently fell back to CPU
    # → Conv3D still ran but bf16 autocast on CPU produced abnormal outputs
    # that broke downstream save).  Fail loudly so the eval restarts under a
    # correct binding instead of producing partial output.
    if not torch.cuda.is_available():
        rocr = os.environ.get("ROCR_VISIBLE_DEVICES", "<unset>")
        hipv = os.environ.get("HIP_VISIBLE_DEVICES",  "<unset>")
        procid = os.environ.get("SLURM_PROCID",  "<unset>")
        localid = os.environ.get("SLURM_LOCALID", "<unset>")
        sys.exit(f"[FATAL] torch.cuda.is_available()=False — refusing to run "
                 f"eval on CPU.  SLURM_PROCID={procid}  SLURM_LOCALID={localid}  "
                 f"ROCR_VISIBLE_DEVICES={rocr}  HIP_VISIBLE_DEVICES={hipv}")
    device = torch.device("cuda")
    # Mixed-precision inference via torch.autocast: model + tensors stay fp32,
    # individual ops are auto-cast to bf16 where supported and fall back to
    # fp32 where MIOpen lacks a bf16 kernel (e.g. some Conv3d shapes on
    # MI250x).  Casting the *whole* model to bf16 instead triggers a hard
    # dtype-mismatch crash when MIOpen falls back silently.
    # --fp32 disables autocast entirely for A/B testing.
    dtype       = torch.float32
    autocast_dt = None if args.fp32 else torch.bfloat16
    print(f"[DEVICE] {device}  dtype={dtype}  autocast={autocast_dt}")

    # ── load model ─────────────────────────────────────────────────────────
    ckpt_path = args.checkpoint if args.checkpoint else find_latest_checkpoint(args.runs_dir)
    model, _ = load_model(ckpt_path, args.model_config, device)
    model = model.to(dtype)

    cfg = L.resolve_cfg(OmegaConf.load(args.model_config))
    data_cfg = L.resolve_cfg(OmegaConf.load(args.data_config))
    # GUARD: the checkpoint is trained with a specific smoothing sigma that
    # lives in the DATA CONFIG, not the checkpoint. Passing the wrong one (or,
    # as happened 2026-09-29, passing an env var the launcher does not read, so
    # the DEFAULT config silently applied) evaluates the model on conditioning
    # it never saw: two 9-hour 25-member evals came back with r=0.18 and PRECT
    # RMSE 6269 mm/day. Fail loudly instead.
    _sig = data_cfg.get("cond_smooth_sigma", None)
    _sig = OmegaConf.to_container(_sig, resolve=True) if _sig is not None else None
    _ck_sig = _ckpt_sigma(ckpt_path)
    if _ck_sig is not None:
        # Authoritative: compare against what training actually used. This is
        # what makes a deliberate PER-CHANNEL sigma (CO2=0, SUL=BC=4) legal
        # while still catching the wrong data config.
        if _sig is None or [float(x) for x in _sig] != [float(x) for x in _ck_sig]:
            raise SystemExit(
                f"[COND-GUARD] the checkpoint trained with "
                f"cond_smooth_sigma={_ck_sig} but the data config says {_sig}. "
                f"Pass the config this arm was trained with "
                f"(note: DATA_CONFIG, not EVAL_DATA_CONFIG)."
            )
        print(f"[COND] cond_smooth_sigma={_ck_sig} (matches checkpoint)")
    elif _sig is not None and len(set(map(float, _sig))) != 1:
        # Pre-COND_SIGMA checkpoint: fall back to the uniformity heuristic,
        # which is all those arms allow. They were all trained uniform.
        raise SystemExit(
            f"[COND-GUARD] the data config has cond_smooth_sigma={_sig}, but "
            f"this checkpoint predates COND_SIGMA and those arms trained with "
            f"a UNIFORM sigma. Pass "
            f"DATA_CONFIG=configs/config_data_ybias_BCprect_nopca.yaml "
            f"(note: DATA_CONFIG, not EVAL_DATA_CONFIG)."
        )

    # Mirror the training-side cond smoothing (data/climate_dataset.py). PCA is
    # loaded from the checkpoint and is currently absent, but the Gaussian
    # smoothing is deterministic and reproducible here from config alone — it
    # removes the inventory texture the model would otherwise imprint.
    _cs = data_cfg.get("cond_smooth_sigma", None)
    COND_SMOOTH_SIGMA = OmegaConf.to_container(_cs, resolve=True) if _cs is not None else None
    COND_SMOOTH_METHOD = data_cfg.get("cond_smooth_method", "gaussian")
    print(f"[COND] cond_smooth_sigma={COND_SMOOTH_SIGMA} method={COND_SMOOTH_METHOD}")

    # ── Conditioning vars must match the model's cond_channels (CO2, SUL[, BC]) ─
    _cv = data_cfg.get("cond_vars", None)
    if _cv is not None:
        COND_VARS = OmegaConf.to_container(_cv, resolve=True)
    print(f"[COND] cond_vars={COND_VARS}")

    # ── Output channel selection (TREFHT=0, PRECT=1, …) ────────────────────────
    # The diffusion process denoises ALL target channels jointly; --target-var
    # picks which one we evaluate + the matching per-channel denormalisation.
    OUT_CHANNELS = int(cfg.model.get("out_channels", 1))
    if COMPONENTS_REC and COMPONENTS_REC.get("layout") == "channels":
        # 10-channel model: the generator sums the components back to n_vars
        # channels, so TARGET_CHANNEL / PRECT checks below see the field's vars
        OUT_CHANNELS = len(COMPONENTS_REC["target_vars"])
    _tv = data_cfg.get("target_vars", None)
    target_vars = OmegaConf.to_container(_tv, resolve=True) if _tv is not None else [TARGET_VAR]
    TARGET_VAR = args.target_var
    if TARGET_VAR not in target_vars:
        sys.exit(f"[FATAL] --target-var {TARGET_VAR!r} not in config target_vars "
                 f"{target_vars}")
    TARGET_CHANNEL = target_vars.index(TARGET_VAR)
    if TARGET_CHANNEL >= OUT_CHANNELS:
        sys.exit(f"[FATAL] target channel {TARGET_CHANNEL} ({TARGET_VAR}) >= model "
                 f"out_channels {OUT_CHANNELS}")
    denorm_fn = DENORM_FN[TARGET_VAR]
    print(f"[TARGET] var={TARGET_VAR} channel={TARGET_CHANNEL}/{OUT_CHANNELS} "
          f"(denorm via DENORM_FN['{TARGET_VAR}'])")
    if TARGET_VAR != "TREFHT":
        # The TREFHT-anchored metrics (tas baseline_map, TCRE, normalized bias)
        # would silently produce temperature-labelled garbage for a PRECT-led
        # pass. PRECT is instead evaluated ALONGSIDE the default TREFHT pass
        # (same sampling; separate PRECT_*.nc / anomaly_maps_prect_* /
        # global_mean_anomaly_precip outputs) — just run without --target-var.
        sys.exit(f"[FATAL] --target-var {TARGET_VAR!r}: the primary eval pass "
                 f"is TREFHT-anchored. Precip is evaluated automatically in "
                 f"the default pass when the model has a PRECT channel "
                 f"(disable with --skip-precip).")

    # ── precipitation channel: evaluated alongside TREFHT from the SAME
    # sampling pass (the diffusion denoises all channels jointly, so keeping
    # the PRECT channel is free). Reference = CESM2 PRECT training trees
    # (PRECT_REFS); ssp126/ssp245 have none → model-only precip plots.
    EVAL_PRECIP = (not args.skip_precip and "PRECT" in target_vars
                   and target_vars.index("PRECT") < OUT_CHANNELS
                   and target_vars.index("PRECT") != TARGET_CHANNEL)
    PRECT_CHANNEL = target_vars.index("PRECT") if EVAL_PRECIP else None
    print(f"[PRECIP] eval_precip={EVAL_PRECIP}"
          + (f" (channel {PRECT_CHANNEL})" if EVAL_PRECIP else ""))
    scheduler: ContinuousDDPM = instantiate(cfg.scheduler)

    # ── compute hist baseline map (H, W) for anomaly reference ─────────────
    print("\n[BASELINE] Loading hist CESM2 ensemble to compute 1850–1900 mean …")
    hist_exp = next(e for e in EXPERIMENTS if e["name"] == "hist")
    try:
        cesm_hist_years, cesm_hist_ens = load_cesm2_ensemble(
            hist_exp["data_dir"], hist_exp["realizations"], hist_exp["time_dim"],
            hist_exp.get("target_var", TARGET_VAR),
        )
        cesm_hist_data = cesm_hist_ens.mean(axis=0)   # ensemble mean (T, H, W)
        mask_bl = (cesm_hist_years >= BASELINE_START) & (cesm_hist_years <= BASELINE_END)
        baseline_map = cesm_hist_data[mask_bl].mean(axis=0)       # (H, W)  in °C
        print(f"  baseline map  mean={baseline_map.mean():.2f}°C  std={baseline_map.std():.2f}°C"
              f"  (from {cesm_hist_ens.shape[0]} members)")
    except Exception as exc:
        print(f"  WARNING: could not load CESM2 hist data ({exc})")
        print("  Will use model-generated hist 1850–1900 mean as baseline instead.")
        baseline_map = None   # computed later from generated hist

    # ── precip baseline map (mm/day) from the CESM2 PRECT hist tree ─────────
    precip_baseline_map = None
    if EVAL_PRECIP:
        print("\n[BASELINE] Loading hist CESM2 PRECT ensemble for 1850–1900 mean …")
        pref = PRECT_REFS["hist"]
        try:
            pr_yrs, pr_ens = load_cesm2_ensemble(
                pref["data_dir"], pref["realizations"], pref["time_dim"],
                "PRECT", convert="ms_to_mmday",
            )
            pr_mask = (pr_yrs >= BASELINE_START) & (pr_yrs <= BASELINE_END)
            precip_baseline_map = pr_ens.mean(axis=0)[pr_mask].mean(axis=0)  # (H, W)
            print(f"  precip baseline map  mean={precip_baseline_map.mean():.3f} mm/day"
                  f"  (from {pr_ens.shape[0]} members)")
            del pr_ens
        except Exception as exc:
            print(f"  WARNING: could not load CESM2 PRECT hist data ({exc})")
            print("  Will use model-generated hist 1850–1900 precip mean instead.")

    # ── loop over experiments ───────────────────────────────────────────────
    timeseries_results = {}

    if args.experiments:
        wanted = set(args.experiments)
        unknown = wanted - {e["name"] for e in EXPERIMENTS}
        if unknown:
            sys.exit(f"ERROR: unknown experiment name(s): {sorted(unknown)}. "
                     f"Known: {[e['name'] for e in EXPERIMENTS]}")
        experiments_to_run = [e for e in EXPERIMENTS if e["name"] in wanted]
        print(f"\n[FILTER] Running only: {[e['name'] for e in experiments_to_run]}")
    else:
        experiments_to_run = EXPERIMENTS

    # ── Shard experiments across srun tasks for multi-GPU eval ───────────────
    # Cost-balanced assignment (replaces the old experiments_to_run[rank::n].
    # The naive stride gave rank 0 indices [0, n, …] — for the 5-experiment /
    # 4-shard case that was hist+ghg, i.e. the two LONGEST runs serially, while
    # rank 0 is also the only rank that aggregates + writes the combined plots
    # (global_mean_anomaly / tcre / tcre_summary.json). Rank 0 then blew the
    # walltime mid-generation and none of the aggregate plots were produced.
    #
    # Instead: greedy longest-processing-time bin-packing by gen_cost (~year
    # span), then hand the LIGHTEST bin to rank 0 so the aggregator finishes its
    # own work first and only has to wait briefly on the others before plotting.
    # All shards still compute the hist CESM2 baseline independently above
    # (cheap, keeps shards IPC-free).
    # WHEN THERE ARE FEWER EXPERIMENTS THAN RANKS, SHARD BY MEMBER INSTEAD.
    # Experiment-sharding cannot use more ranks than there are experiments, so a
    # single-experiment eval leaves n-1 ranks with empty bins while one rank does
    # everything. Observed on job 21263403 (hist only, 6 ranks, 200 steps): five
    # ranks wrote 0-experiment pickles within seconds and rank 5 ran alone for
    # 9.5 h at 57 min/member, while rank 0's 3 h aggregation deadline expired
    # long before it finished — so the run cost 6x the wall time it needed AND
    # lost the merged CSV/plots. The narrower the --experiments filter, the worse
    # it gets, which is precisely backwards.
    #
    # Member sharding is exact, not approximate: members are i.i.d. draws
    # differing only in `seed=m`, so splitting them across ranks and
    # concatenating in member order reproduces the single-rank result bit for
    # bit. Each rank writes its members to _shards/parts and rank 0 reassembles
    # before any statistics are computed, so everything downstream is untouched.
    member_shard = (args.n_shards > 1
                    and len(experiments_to_run) < args.n_shards
                    and args.members >= args.n_shards
                    and os.environ.get("SHARD_MEMBERS", "1") != "0")
    my_members = list(range(args.members))
    if member_shard:
        my_members = list(range(args.shard_rank, args.members, args.n_shards))
        print(f"[SHARD] member-sharding ON: {len(experiments_to_run)} experiment(s) "
              f"< {args.n_shards} ranks")
        print(f"[SHARD] rank={args.shard_rank} generating members "
              f"{[m + 1 for m in my_members]} of {args.members}")
    elif args.n_shards > 1 and len(experiments_to_run) < args.n_shards:
        print(f"[SHARD] NOTE: {len(experiments_to_run)} experiment(s) across "
              f"{args.n_shards} ranks — {args.n_shards - len(experiments_to_run)} "
              f"rank(s) will idle. Member sharding was not applied "
              f"(members={args.members}, SHARD_MEMBERS="
              f"{os.environ.get('SHARD_MEMBERS', '1')}).")

    if args.n_shards > 1 and not member_shard:
        all_names = [e["name"] for e in experiments_to_run]
        bins = [[] for _ in range(args.n_shards)]
        loads = [0] * args.n_shards
        for exp in sorted(experiments_to_run,
                          key=lambda e: e.get("gen_cost", 1), reverse=True):
            j = min(range(args.n_shards), key=lambda i: loads[i])
            bins[j].append(exp)
            loads[j] += exp.get("gen_cost", 1)
        # Lightest bin → rank 0 (the aggregator); rest by descending load.
        order = sorted(range(args.n_shards), key=lambda i: loads[i])
        experiments_to_run = bins[order[args.shard_rank]]
        print(f"[SHARD] rank={args.shard_rank}/{args.n_shards} "
              f"running={[e['name'] for e in experiments_to_run]} "
              f"(cost={sum(e.get('gen_cost', 1) for e in experiments_to_run)}, "
              f"of {all_names})")

    for exp in experiments_to_run:
        name = exp["name"]
        print(f"\n{'='*60}")
        print(f"[EXP] {name}")

        # -- conditioning --------------------------------------------------
        print("  Building conditioning tensor …")
        try:
            cond_tensor, cond_years, lat_file, lon_file = build_cond_tensor(
                exp["cond_file"], COND_VARS, exp["time_dim"],
                COND_SMOOTH_SIGMA, COND_SMOOTH_METHOD,
            )
        except Exception as e:
            print(f"  SKIP (conditioning failed): {e}")
            continue

        if args.null_bc:
            if cond_tensor.shape[0] < 3:
                sys.exit(f"--null-bc: cond tensor has {cond_tensor.shape[0]} "
                         f"channels, expected a BC channel at index 2.")
            cond_tensor[2] = NULL_COND
            print("  [NULL-BC] cond channel 2 (BC) set to NULL_COND "
                  f"({NULL_COND}) — single-pass, training-drop-equivalent")

        # Use actual lat/lon from first successfully loaded file
        global LAT, LON
        if LAT is None:
            LAT, LON = lat_file, lon_file
            print(f"  [COORDS] lat {LAT[0]:.2f}…{LAT[-1]:.2f} ({len(LAT)})"
                  f"  lon {LON[0]:.2f}…{LON[-1]:.2f} ({len(LON)})")

        print(f"  Conditioning: {cond_years[0]}–{cond_years[-1]}"
              f"  shape={tuple(cond_tensor.shape)}")

        # -- generation: ensemble of args.members members --------------------
        print(f"  Generating ensemble of {args.members} members "
              f"({len(cond_years)} years each, "
              f"batch={args.batch_size}, steps={args.sample_steps}) …")
        members = []
        members_pr = []
        comp_gen = None
        if COMPONENTS_REC:
            from data.component_targets import SF_COMPONENTS as _SF
            if (COMPONENTS_REC.get("layout") != "channels"
                    and name not in _SF and not args.component_full):
                print(f"  SKIP (composite experiment of a component model: "
                      f"{4 * args.component_samples + args.members} sampling passes; "
                      f"run with COMPONENT_FULL_EVAL=1 / --component-full)")
                continue
            try:
                comp_gen = _component_generator(
                    exp, cond_tensor, model, scheduler, device, dtype, args, autocast_dt,
                    OUT_CHANNELS, None if EVAL_PRECIP else TARGET_CHANNEL,
                    COND_SMOOTH_SIGMA, COND_SMOOTH_METHOD)
            except (FileNotFoundError, ValueError) as e:
                print(f"  SKIP (no component cond files; run "
                      f"data/build_component_cond.py): {e}")
                continue
        for m in my_members:
            print(f"    member {m + 1}/{args.members} …")
            gen_norm = comp_gen(m) if comp_gen is not None else generate_timeseries(
                model, scheduler, cond_tensor,
                device, dtype, args.sample_steps, args.batch_size, seed=m,
                guidance_co2=args.guidance_co2, guidance_sul=args.guidance_sul,
                guidance_bc=args.guidance_bc,
                force_cfg=args.force_cfg,
                autocast_dtype=autocast_dt,
                out_channels=OUT_CHANNELS,
                # keep ALL channels when the PRECT side-eval rides this pass
                target_channel=None if EVAL_PRECIP else TARGET_CHANNEL,
            )
            # Per-channel denormalisation: TREFHT → °C (×21 +4.5), PRECT → mm/day
            # (expm1). Identical to the old `*21+4.5` when TARGET_VAR == TREFHT.
            if EVAL_PRECIP:
                members.append(denorm_fn(gen_norm[:, TARGET_CHANNEL]))
                members_pr.append(DENORM_FN["PRECT"](gen_norm[:, PRECT_CHANNEL]))
            else:
                members.append(denorm_fn(gen_norm))

        # -- member-shard reassembly ----------------------------------------
        # Each rank saves the members it generated; rank 0 waits for the rest
        # and concatenates IN MEMBER ORDER so the result is identical to a
        # single-rank run. Non-zero ranks are finished with this experiment
        # once their part is on disk.
        if member_shard:
            part_dir = os.path.join(args.output_dir, "_shards", "parts")
            os.makedirs(part_dir, exist_ok=True)
            part = os.path.join(part_dir, f"{name}_rank{args.shard_rank}.npz")
            # Write-then-rename: rank 0 polls for these files, and must never
            # see a half-written one and treat it as complete. The .npz suffix
            # on the temp name is required — np.savez appends .npz otherwise,
            # and the rename would then chase the wrong path.
            tmp = part + ".tmp.npz"
            np.savez(tmp,
                     ids=np.array(my_members, dtype=np.int32),
                     members=np.stack(members, axis=0),
                     members_pr=(np.stack(members_pr, axis=0) if members_pr
                                 else np.zeros(0, dtype=np.float32)))
            os.replace(tmp, part)
            print(f"  [SHARD] rank={args.shard_rank} wrote {len(members)} member(s) "
                  f"→ {os.path.basename(part)}")

            if args.shard_rank != 0:
                print(f"  [SHARD] rank={args.shard_rank} done with {name}; "
                      f"rank 0 reassembles")
                continue

            import time      # module-level `time` is not imported in this file;
                             # the only other use imports it locally too (the
                             # rank-0 pickle aggregation), and that import runs
                             # LATER than this code. Without this line rank 0
                             # NameErrors here — after hours of generation.
            expect = [os.path.join(part_dir, f"{name}_rank{r}.npz")
                      for r in range(args.n_shards)]
            # Generation dominates the runtime, so the deadline must cover a
            # full member-block, not a fixed guess. 57 min/member at 200 steps
            # was what broke the old 3 h experiment-level deadline.
            deadline = time.time() + 6 * 3600
            while True:
                missing = [p for p in expect if not os.path.exists(p)]
                if not missing or time.time() > deadline:
                    break
                time.sleep(20)
            if missing:
                print(f"  [SHARD] WARNING: timed out waiting for "
                      f"{[os.path.basename(p) for p in missing]} — "
                      f"reassembling {name} from the parts that arrived. "
                      f"THE ENSEMBLE WILL BE SMALLER THAN --members REQUESTED.")

            got = {}
            got_pr = {}
            for p in expect:
                if not os.path.exists(p):
                    continue
                with np.load(p) as z:
                    for k, i in enumerate(z["ids"]):
                        got[int(i)] = z["members"][k]
                        if z["members_pr"].size:
                            got_pr[int(i)] = z["members_pr"][k]
            members = [got[i] for i in sorted(got)]
            members_pr = [got_pr[i] for i in sorted(got_pr)]
            print(f"  [SHARD] reassembled {len(members)} member(s) for {name} "
                  f"from {args.n_shards} rank(s)")

        gen_ensemble = np.stack(members, axis=0)     # (N_ENS, T, H, W)
        gen_celsius  = gen_ensemble.mean(axis=0)     # (T, H, W) ensemble mean

        # -- model baseline (ensemble mean 1850-1900) ------------------------
        mask_bl = (cond_years >= BASELINE_START) & (cond_years <= BASELINE_END)
        gen_baseline_map = gen_celsius[mask_bl].mean(axis=0) if mask_bl.any() else None
        if gen_baseline_map is not None:
            print(f"  [MODEL BASELINE]  mean={gen_baseline_map.mean():.2f}°C"
                  f"  std={gen_baseline_map.std():.2f}°C")

        # -- if CESM2 baseline not yet set, fall back to model hist ---------
        if baseline_map is None and name == "hist":
            baseline_map = gen_baseline_map
            print(f"  [BASELINE set from model hist]  mean={baseline_map.mean():.2f}°C")

        # -- CESM2 actual data (ensemble) ----------------------------------
        cesm_years_exp, cesm_data_exp, cesm_ens_exp = None, None, None
        try:
            cesm_years_exp, cesm_ens_exp = load_cesm2_ensemble(
                exp["data_dir"], exp["realizations"], exp["time_dim"],
                exp.get("target_var", TARGET_VAR),
            )
            cesm_data_exp = cesm_ens_exp.mean(axis=0)   # (T, H, W) ensemble mean
            print(f"  CESM2: {cesm_years_exp[0]}–{cesm_years_exp[-1]}"
                  f"  ({cesm_ens_exp.shape[0]} members)")
        except Exception as e:
            import traceback
            print(f"  [WARN] CESM2 data NOT loaded for {name!r} "
                  f"(data_dir={exp['data_dir']}): {type(e).__name__}: {e}")
            traceback.print_exc()
            # If user asked for this experiment explicitly, fail loudly instead
            # of silently producing a TREFHT_<name>.nc with no CESM2 reference.
            # model_only scenarios are exempt: having no reference is their
            # defining property, not a load failure to shout about.
            if args.experiments and name in args.experiments \
                    and not exp.get("model_only"):
                raise RuntimeError(
                    f"CESM2 load failed for explicit experiment {name!r}; "
                    f"refusing to write NetCDF without reference data"
                ) from e

        # -- save NetCDF ---------------------------------------------------
        if baseline_map is not None:
            # Prefix by TARGET_VAR so a --target-var PRECT pass writes PRECT_*.nc
            # instead of clobbering the TREFHT outputs (default stays TREFHT_*.nc).
            nc_out = os.path.join(args.output_dir, f"{TARGET_VAR}_{name}.nc")
            print(f"  Saving NetCDF …")
            save_netcdf(
                name             = name,
                gen_ensemble     = gen_ensemble,
                gen_years        = cond_years,
                out_path         = nc_out,
                ckpt_path        = ckpt_path,
            )

        # -- anomaly maps --------------------------------------------------
        norm_bias_scalars = None
        if baseline_map is not None:
            map_out = os.path.join(args.output_dir, f"anomaly_maps_{name}.png")
            print(f"  Plotting anomaly maps …")
            norm_bias_scalars = safe_plot(
                plot_anomaly_maps,
                name         = name,
                gen_data     = gen_celsius,
                gen_years    = cond_years,
                baseline_map = baseline_map,
                map_years    = exp["map_years"],
                cesm_data    = cesm_data_exp,
                cesm_years   = cesm_years_exp,
                out_path     = map_out,
                gen_ensemble = gen_ensemble,
                cesm_ensemble= cesm_ens_exp,
            )

        # -- global-mean anomaly per ensemble member -------------------------
        if baseline_map is not None:
            bl_scalar = float(area_weighted_gmean(baseline_map[np.newaxis], LAT)[0])
        else:
            gen_gmean_tmp = area_weighted_gmean(gen_celsius, LAT)
            bl_scalar = float(gen_gmean_tmp[(cond_years >= BASELINE_START) &
                                            (cond_years <= BASELINE_END)].mean())

        # (N_ENS, T) — one global-mean anomaly time series per member
        gen_anom_ens = np.stack(
            [area_weighted_gmean(gen_ensemble[m], LAT) - bl_scalar
             for m in range(gen_ensemble.shape[0])],
            axis=0,
        )

        cesm_anom_ens = cesm_anom = cesm_years_out = None
        if cesm_ens_exp is not None:
            # (N_CESM, T) global-mean anomaly per CESM2 member
            cesm_anom_ens = np.stack(
                [area_weighted_gmean(cesm_ens_exp[m], LAT) - bl_scalar
                 for m in range(cesm_ens_exp.shape[0])],
                axis=0,
            )
            cesm_anom     = cesm_anom_ens.mean(axis=0)   # ensemble mean
            cesm_years_out = cesm_years_exp

        # -- component model: decomposed output for this experiment ----------
        # Here, not in the generator: only now has this rank every member (the
        # member shards are reassembled above; other ranks have `continue`d).
        if comp_gen is not None:
            safe_plot(write_component_decomposition, name, cond_years,
                      list(range(args.members)), args.output_dir,
                      cesm_years=cesm_years_out, cesm_anom=cesm_anom)

        # -- precipitation channel: separate PRECT nc + maps + timeseries ----
        # Mirrors the TREFHT flow above in mm/day. Reference = CESM2 PRECT
        # training trees (PRECT_REFS); scenarios without one (ssp126/ssp245)
        # get model-only panels, like TREFHT does when its reference fails.
        precip_entry = None
        if EVAL_PRECIP:
            gen_ens_pr = np.stack(members_pr, axis=0)    # (N_ENS, T, H, W)
            gen_pr     = gen_ens_pr.mean(axis=0)         # (T, H, W)

            gen_baseline_pr = gen_pr[mask_bl].mean(axis=0) if mask_bl.any() else None
            if precip_baseline_map is None and name == "hist" \
                    and gen_baseline_pr is not None:
                precip_baseline_map = gen_baseline_pr
                print(f"  [PRECIP BASELINE set from model hist]  "
                      f"mean={precip_baseline_map.mean():.3f} mm/day")

            cesm_years_pr, cesm_ens_pr, cesm_pr = None, None, None
            pref = PRECT_REFS.get(name)
            if pref is not None:
                try:
                    cesm_years_pr, cesm_ens_pr = load_cesm2_ensemble(
                        pref["data_dir"], pref["realizations"], pref["time_dim"],
                        "PRECT", convert="ms_to_mmday",
                    )
                    cesm_pr = cesm_ens_pr.mean(axis=0)   # (T, H, W)
                    print(f"  CESM2 PRECT: {cesm_years_pr[0]}–{cesm_years_pr[-1]}"
                          f"  ({cesm_ens_pr.shape[0]} members)")
                except Exception as e:
                    print(f"  [WARN] CESM2 PRECT NOT loaded for {name!r} "
                          f"(data_dir={pref['data_dir']}): {type(e).__name__}: {e}")
            else:
                print(f"  [PRECIP] no CESM2 PRECT reference for {name!r} "
                      f"— model-only precip plots")

            if precip_baseline_map is not None:
                nc_out_pr = os.path.join(args.output_dir, f"PRECT_{name}.nc")
                print(f"  Saving PRECT NetCDF …")
                save_netcdf(
                    name             = name,
                    gen_ensemble     = gen_ens_pr,
                    gen_years        = cond_years,
                    out_path         = nc_out_pr,
                    ckpt_path        = ckpt_path,
                    var              = "PRECT",
                    units            = "mm/day",
                )

                map_out_pr = os.path.join(args.output_dir,
                                          f"anomaly_maps_prect_{name}.png")
                print(f"  Plotting PRECT anomaly maps …")
                safe_plot(
                    plot_anomaly_maps,
                    name         = name,
                    gen_data     = gen_pr,
                    gen_years    = cond_years,
                    baseline_map = precip_baseline_map,
                    map_years    = exp["map_years"],
                    cesm_data    = cesm_pr,
                    cesm_years   = cesm_years_pr,
                    out_path     = map_out_pr,
                    gen_ensemble = gen_ens_pr,
                    cesm_ensemble= cesm_ens_pr,
                    var          = "PRECT",
                    units        = "mm/day",
                    cmap         = plt.cm.BrBG,   # brown=drying, green=wetting
                    vmax_anom    = PRECIP_VMAX_ANOM,
                    vmax_diff    = PRECIP_VMAX_DIFF,
                    do_norm_bias = False,
                )

                bl_scalar_pr = float(area_weighted_gmean(
                    precip_baseline_map[np.newaxis], LAT)[0])
                gen_anom_ens_pr = np.stack(
                    [area_weighted_gmean(gen_ens_pr[m], LAT) - bl_scalar_pr
                     for m in range(gen_ens_pr.shape[0])],
                    axis=0,
                )
                cesm_anom_ens_pr = cesm_anom_pr = None
                if cesm_ens_pr is not None:
                    cesm_anom_ens_pr = np.stack(
                        [area_weighted_gmean(cesm_ens_pr[m], LAT) - bl_scalar_pr
                         for m in range(cesm_ens_pr.shape[0])],
                        axis=0,
                    )
                    cesm_anom_pr = cesm_anom_ens_pr.mean(axis=0)
                # nested under the experiment entry → travels through the
                # shard pickle merge for free (same trick as norm_bias)
                precip_entry = dict(
                    gen_anom_ens  = gen_anom_ens_pr,
                    gen_years     = cond_years,
                    cesm_anom_ens = cesm_anom_ens_pr,
                    cesm_anom     = cesm_anom_pr,
                    cesm_years    = cesm_years_pr,
                    color         = exp["color"],
                )
            del gen_ens_pr, gen_pr, cesm_ens_pr, cesm_pr

        # -- spatial IG attribution maps (per output location) ----------------
        if not args.skip_ig and name in IG_WINDOWS:
            print(f"  Computing per-location IG maps "
                  f"(n_ig_steps={args.ig_n_steps}, batch={args.ig_batch_size}) …")
            # Disable model parameter gradients — only cond gradients needed
            for p in model.parameters():
                p.requires_grad_(False)
            ig_maps = compute_ig_per_output_location(
                model            = model,
                scheduler        = scheduler,
                cond_tensor      = cond_tensor,
                lat              = LAT,
                lon              = LON,
                device           = device,
                dtype            = dtype,
                years            = cond_years,
                windows          = IG_WINDOWS[name],
                output_locations = OUTPUT_LOCATIONS,
                n_ig_steps       = args.ig_n_steps,
                batch_size       = args.ig_batch_size,
            )
            # Re-enable gradients for any subsequent training calls
            for p in model.parameters():
                p.requires_grad_(True)
            ig_prefix = os.path.join(args.output_dir, f"ig_loc_{name}")
            plot_ig_per_location(name, ig_maps, ig_prefix)

        # -- saliency maps (per output location) ------------------------------
        if not args.skip_saliency and name in IG_WINDOWS:
            print(f"  Computing per-location saliency maps "
                  f"(batch={args.saliency_batch_size}) …")
            for p in model.parameters():
                p.requires_grad_(False)
            sal_maps = compute_saliency_per_output_location(
                model            = model,
                scheduler        = scheduler,
                cond_tensor      = cond_tensor,
                lat              = LAT,
                lon              = LON,
                device           = device,
                dtype            = dtype,
                years            = cond_years,
                windows          = IG_WINDOWS[name],
                output_locations = OUTPUT_LOCATIONS,
                batch_size       = args.saliency_batch_size,
            )
            for p in model.parameters():
                p.requires_grad_(True)
            sal_prefix = os.path.join(args.output_dir, f"saliency_loc_{name}")
            plot_saliency_per_location(name, sal_maps, sal_prefix)

        # -- raw CO2 for TCRE plot (hist + projection scenarios) -------------
        co2_years_raw = co2_annual_raw = None
        if name in ("hist", "ssp370", "ssp126") and LAT is not None:
            co2_years_raw, co2_annual_raw = load_co2_global_annual(
                exp["cond_file"], exp["time_dim"], LAT
            )

        # -- internal-variability reference (hist / ssp370 only) ------------
        # Load two training members and compute their ΔT difference so that
        # the bias panels can show a ±|member-diff| grey band for context.
        ref_diff = ref_years_out = None
        if name in REF_REALIZATIONS and LAT is not None:
            try:
                ref_y, ref_ens = load_cesm2_ensemble(
                    exp["data_dir"], REF_REALIZATIONS[name], exp["time_dim"],
                    exp.get("target_var", TARGET_VAR),
                )
                ref_anom_ens = np.stack(
                    [area_weighted_gmean(ref_ens[m], LAT) - bl_scalar
                     for m in range(ref_ens.shape[0])],
                    axis=0,
                )  # (2, T)
                ref_diff     = ref_anom_ens[0] - ref_anom_ens[1]   # (T,)
                ref_years_out = ref_y
                print(f"  [REF] internal-variability diff  rms={np.sqrt((ref_diff**2).mean()):.3f}°C")
            except Exception as exc:
                print(f"  [REF] could not load reference members: {exc}")

        timeseries_results[name] = dict(
            gen_anom_ens  = gen_anom_ens,
            gen_years     = cond_years,
            cesm_anom_ens = cesm_anom_ens,
            cesm_anom     = cesm_anom,
            cesm_years    = cesm_years_out,
            color         = exp["color"],
            co2_years     = co2_years_raw,
            co2_annual    = co2_annual_raw,
            ref_diff      = ref_diff,
            ref_years     = ref_years_out,
            norm_bias     = norm_bias_scalars,   # ADDITIVE: travels through the
                                                 # shard pickle merge for free
            precip        = precip_entry,        # PRECT side-eval (None if off /
                                                 # no baseline)
        )

    # ── combined time series plot ──────────────────────────────────────────
    # ALWAYS produce global_mean_anomaly.{png,csv} — including for an
    # --experiments-filtered run (e.g. a focused ssp126 re-eval), so the
    # per-year global-mean trajectory is never silently dropped.
    #
    # When sharded across ranks, each rank only holds its own subset, so it
    # dumps its (possibly EMPTY) subset to a per-rank pickle and rank 0 merges
    # all shards before plotting. Writing even empty pickles is what lets a
    # filtered run — which leaves some ranks with no experiments — finish
    # without rank 0 waiting out the 30-min deadline for the missing pickles.
    #
    # The TCRE plot + normalized-bias summary need the full hist+projections
    # set, so they stay gated on a non-filtered (full) run; use replot_eval.py
    # to regenerate combined plots from all TREFHT_*.nc in output_dir.
    if args.n_shards > 1:
        import pickle, time
        # Stamp shard pickles with the SLURM job id so a REUSED output_dir's
        # leftover _shards/ from a PREVIOUS run can't make rank 0 think every
        # rank is already done and merge prematurely — which silently dropped the
        # slowest rank's experiments (hist+ssp245) from the plot. All srun tasks
        # of one job share SLURM_JOB_ID, so this is consistent across ranks.
        run_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
        shard_dir = os.path.join(args.output_dir, "_shards")
        os.makedirs(shard_dir, exist_ok=True)
        shard_pkl = os.path.join(shard_dir, f"rank{args.shard_rank}_{run_tag}.pkl")
        tmp_pkl = shard_pkl + ".tmp"
        with open(tmp_pkl, "wb") as f:
            pickle.dump(timeseries_results, f)          # may be {} on empty ranks
        os.replace(tmp_pkl, shard_pkl)
        print(f"[SHARD] rank={args.shard_rank} wrote {shard_pkl} "
              f"({len(timeseries_results)} experiment(s))")

        if args.shard_rank != 0:
            print(f"[SHARD] rank={args.shard_rank} done; rank 0 will aggregate")
        else:
            expected = [os.path.join(shard_dir, f"rank{r}_{run_tag}.pkl")
                        for r in range(args.n_shards)]
            # 3h (well within the 4h eval walltime). Must cover the FULL
            # generation time of the slowest data rank, because under an
            # --experiments filter the aggregator (rank 0) is handed the
            # lightest/empty bin and therefore idles for the entire generation
            # of the one busy rank (~40 min for 5 members) — a 30-min deadline
            # timed out before that rank wrote its pickle, dropping the CSV.
            deadline = time.time() + 10800  # 3 h
            while True:
                missing = [p for p in expected if not os.path.exists(p)]
                if not missing:
                    break
                if time.time() > deadline:
                    print(f"[SHARD] timeout waiting for {missing} — "
                          f"aggregating partial results")
                    break
                time.sleep(15)

            merged = {}
            for p in expected:
                if not os.path.exists(p):
                    continue
                with open(p, "rb") as f:
                    merged.update(pickle.load(f))
            print(f"[SHARD] rank 0 merged experiments: {list(merged)}")
            timeseries_results = merged

    if args.shard_rank == 0 or args.n_shards == 1:
        if timeseries_results:
            ts_out  = os.path.join(args.output_dir, "global_mean_anomaly.png")
            csv_out = os.path.join(args.output_dir, "global_mean_anomaly.csv")
            print(f"\n[PLOT] Time series → {ts_out}")
            safe_plot(plot_timeseries, timeseries_results, ts_out)
            print(f"[CSV]  Global anomaly + bias → {csv_out}")
            save_csv(timeseries_results, csv_out)

            dec_out = os.path.join(args.output_dir, "global_mean_anomaly_decadal.csv")
            print(f"[CSV]  Decadal means → {dec_out}")
            save_decadal_csv(timeseries_results, dec_out)

            # ── precip: separate combined timeseries + CSVs (mm/day) ────────
            pr_results = {n: d["precip"] for n, d in timeseries_results.items()
                          if isinstance(d, dict) and d.get("precip") is not None}
            if pr_results:
                ts_pr  = os.path.join(args.output_dir, "global_mean_anomaly_precip.png")
                csv_pr = os.path.join(args.output_dir, "global_mean_anomaly_precip.csv")
                dec_pr = os.path.join(args.output_dir,
                                      "global_mean_anomaly_precip_decadal.csv")
                print(f"[PLOT] Precip time series → {ts_pr}")
                safe_plot(plot_timeseries, pr_results, ts_pr, var="PRECT", units="mm/day",
                                title_word="precipitation", include_mmm=False)
                print(f"[CSV]  Precip global anomaly + bias → {csv_pr}")
                save_csv(pr_results, csv_pr, unit_tag="mmday")
                print(f"[CSV]  Precip decadal means → {dec_pr}")
                save_decadal_csv(pr_results, dec_pr, unit_tag="mmday",
                                 include_mmm=False)

            # Separate bias-over-time figures, built from the CSVs just written.
            try:
                from eval_bias_plot import plot_bias_dir
                plot_bias_dir(args.output_dir)
            except Exception as e:   # a plot must never fail the eval
                print(f"[BIAS] bias plot failed: {e!r}")

            # TCRE + normalized-bias need hist + projections → full runs only.
            if not args.experiments:
                tcre_out = os.path.join(args.output_dir, "tcre.png")
                print(f"[PLOT] TCRE → {tcre_out}")
                safe_plot(plot_tcre, timeseries_results, tcre_out)

                # ── ADDITIVE: normalized multiplicative-bias scalars (sibling JSON).
                # Kept OUT of tcre_summary.json so that file stays byte-for-byte
                # unchanged; tcre_summary holds global-mean TCRE slopes while these
                # are spatial band scalars produced in the per-experiment loop.
                nb_summary = {sc: d["norm_bias"]
                              for sc, d in timeseries_results.items()
                              if isinstance(d, dict) and d.get("norm_bias") is not None}
                if nb_summary:
                    try:
                        import json
                        nb_path = os.path.join(args.output_dir,
                                               "normalized_bias_summary.json")
                        with open(nb_path, "w") as f:
                            json.dump(nb_summary, f, indent=2)
                        print(f"[NORMBIAS] → saved {nb_path}")
                    except Exception as e:
                        print(f"[NORMBIAS] WARNING: failed to write "
                              f"normalized_bias_summary.json: {e}")
        else:
            print("[PLOT] No timeseries results — skipping global-mean plot")

    print("\n[DONE] All outputs saved to:", args.output_dir)


if __name__ == "__main__":
    main()
