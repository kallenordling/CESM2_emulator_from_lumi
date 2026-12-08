"""Additive forcing-component targets (branch train-components).

The model does NOT learn the climate field. Each training sample asks for ONE
forcing component, chosen by an explicit component label:

    ghg   <- CESM2-SF GHG  member:  f_GHG = (x - C) / s
    aaer  <- CESM2-SF AAER member:  f_AER = (x - C) / s
    bmb   <- CESM2-SF BMB  member:  f_BMB = (x - C) / s
    ee    <- CESM2-SF EE   member:  f_EE  = (x - C) / s
    int   <- LENS2 hist / ssp370 member (ALL forcing):
             f_int = (x - C - sum_k (M_k(year) - C)) / s

    x    : the member's field in the model's normalised space (climate_dataset
           NORM_FN: TREFHT (T-4.5)/21, PRECT standardised log1p(mm/day))
    C    : 1850-1900 mean of the LENS2 hist TRAINING members, same space
    M_k  : ensemble mean over the TRAINING members of SF run k, per year
    s    : per-variable scale, so the targets sit near unit variance as the
           diffusion schedule assumes (anomalies are ~20x smaller than the
           absolute normalised field)

Inference reverses it:  x = C + s * (f_GHG + f_AER + f_BMB + f_EE + f_int),
each component sampled under ITS OWN cond (data/build_component_cond.py).

f_int is the interaction plus whatever the SF runs do not span (solar, ozone,
land use outside EE's response, BMB's smoothed-vs-raw burning). It exists
only where all four SF runs exist: 1850-2050. ssp370 after 2050 has no
target and is not trained on.

PRECT is decomposed in the normalised (log1p) space: the sum is additive in
log(1 + P), i.e. multiplicative in 1 + P. TREFHT's transform is affine, so its
sum is additive in degC.

All arrays live in ONE directory written by data/build_component_targets.py:
    baseline.nc       C   (vars = target vars, dims lat, lon), attrs scale_<VAR>
    mean_<comp>.nc    M_k (vars = target vars, dims year, lat, lon)
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import xarray as xr

# Fixed order = the component label the model is conditioned on. Never reorder:
# a checkpoint's embedding rows are indexed by it.
COMPONENTS = ("ghg", "aaer", "bmb", "ee", "int")
SF_COMPONENTS = COMPONENTS[:-1]


def component_id(name: str) -> int:
    if name not in COMPONENTS:
        raise ValueError(f"unknown component {name!r}; expected one of {COMPONENTS}")
    return COMPONENTS.index(name)


_CACHE: dict = {}


def load_component_dir(path: str, target_vars: list[str]) -> dict:
    """Read baseline + per-component means once per process.

    Returns dict(C=[n_vars, H, W] float32 tensor, scale=[n_vars] tensor,
                 means={comp: (years ndarray, [n_vars, Y, H, W] tensor)}).
    """
    key = (os.path.abspath(path), tuple(target_vars))
    if key in _CACHE:
        return _CACHE[key]
    bpath = os.path.join(path, "baseline.nc")
    if not os.path.exists(bpath):
        raise FileNotFoundError(
            f"{bpath} missing: run data/build_component_targets.py first")
    with xr.open_dataset(bpath) as b:
        C = torch.tensor(np.stack([b[v].values for v in target_vars]), dtype=torch.float32)
        missing = [v for v in target_vars if f"scale_{v}" not in b.attrs]
        if missing:
            raise ValueError(f"{bpath} has no scale attr for {missing}")
        scale = torch.tensor([float(b.attrs[f"scale_{v}"]) for v in target_vars],
                             dtype=torch.float32)
    means = {}
    for comp in SF_COMPONENTS:
        mpath = os.path.join(path, f"mean_{comp}.nc")
        with xr.open_dataset(mpath) as m:
            yrs = m["year"].values.astype(int)
            arr = torch.tensor(np.stack([m[v].values for v in target_vars]),
                               dtype=torch.float32)          # [n_vars, Y, H, W]
        if arr.shape[2:] != C.shape[1:]:
            raise ValueError(f"{mpath} grid {tuple(arr.shape[2:])} != baseline {tuple(C.shape[1:])}")
        means[comp] = (yrs, arr)
    out = dict(C=C, scale=scale, means=means, path=os.path.abspath(path))
    _CACHE[key] = out
    return out


def _rows(years_have: np.ndarray, years_want: np.ndarray, what: str) -> np.ndarray:
    pos = {int(y): i for i, y in enumerate(years_have)}
    bad = [int(y) for y in years_want if int(y) not in pos]
    if bad:
        raise ValueError(
            f"{what}: no SF ensemble mean for years {bad[:5]}{'...' if len(bad) > 5 else ''} "
            f"(have {years_have.min()}-{years_have.max()}). The int target exists only "
            f"where all SF runs do; cap the scenario with year_cap.")
    return np.array([pos[int(y)] for y in years_want])


def to_component_target(x: torch.Tensor, years: np.ndarray, component: str,
                        comp: dict) -> torch.Tensor:
    """x: [n_vars, T, H, W] normalised field -> component target, same shape."""
    C = comp["C"][:, None]                                   # [n_vars, 1, H, W]
    y = x - C
    if component == "int":
        for k in SF_COMPONENTS:
            yrs, arr = comp["means"][k]
            y = y - (arr[:, _rows(yrs, years, f"int target, mean_{k}")] - C)
    elif component not in SF_COMPONENTS:
        raise ValueError(f"unknown component {component!r}")
    return y / comp["scale"].view(-1, 1, 1, 1)


def from_component_sum(total: np.ndarray, C: np.ndarray, scale: np.ndarray,
                       channel_axis: int) -> np.ndarray:
    """Sum of component outputs (model space) -> normalised field x.

    total: any array with the target-var channel on `channel_axis`;
    C: [n_vars, H, W]; scale: [n_vars].
    """
    shape = [1] * total.ndim
    shape[channel_axis] = -1
    # C goes on channel_axis with (H, W) on the last two axes
    cshape = [1] * total.ndim
    cshape[channel_axis] = C.shape[0]
    cshape[-2], cshape[-1] = C.shape[-2], C.shape[-1]
    return total * scale.reshape(shape) + C.reshape(cshape)


def ckpt_record(comp: dict, target_vars: list[str]) -> dict:
    """What a checkpoint stores so eval can invert the targets without the config."""
    return dict(components=list(COMPONENTS), target_vars=list(target_vars),
                dir=comp["path"], scale=[float(s) for s in comp["scale"]])


def resolve_dir(path: Optional[str]) -> Optional[str]:
    if path in (None, "", "null"):
        return None
    return os.path.expandvars(os.path.expanduser(str(path)))


# ═════════════════════════════════════════════════════════════════════════════
# 10-channel layout (branch train-components10)
# ═════════════════════════════════════════════════════════════════════════════
# ONE forward pass outputs every component of every target var, no label:
#
#     channel = var_index * 5 + component_index      (var-major)
#     TREFHT: ghg aaer bmb others residual | PRECT: ghg aaer bmb others residual
#
# Every training sample supervises all channels, from its own run:
#
#     run          ghg        aaer        bmb        others      residual
#     ALL (hist,   M_ghg-C    M_aaer-C    M_bmb-C    M_ee-C      x-C-sum(M_k-C)
#      ssp370)                                                   (interaction+weather)
#     SF run k     M_k-C in k's own channel, 0 in the other three  x-M_k (weather)
#
# all divided by s. The channels sum to (x-C)/s for every run, so the field is
# C + s * sum(channels) in one pass. "others" is CESM2's EE ("everything else":
# land use, ozone, solar, volcanic) under its paper name. residual is trained on
# the SF runs too, where it carries no interaction: that is what tells the
# model the interaction vanishes without aerosols, which the label model (int
# trained on ALL runs only) never saw.
CHANNEL_COMPONENTS = ("ghg", "aaer", "bmb", "others", "residual")
_CHANNEL_SOURCE = {"ghg": "ghg", "aaer": "aaer", "bmb": "bmb", "others": "ee"}
TARGET_KINDS = ("all",) + SF_COMPONENTS      # what a training run is


def n_channels(n_vars: int) -> int:
    return n_vars * len(CHANNEL_COMPONENTS)


def to_channel_target(x: torch.Tensor, years: np.ndarray, kind: str,
                      comp: dict) -> torch.Tensor:
    """x: [n_vars, T, H, W] normalised field -> [n_vars*5, T, H, W] (var-major)."""
    if kind not in TARGET_KINDS:
        raise ValueError(f"unknown target_kind {kind!r}; expected one of {TARGET_KINDS}")
    C = comp["C"][:, None]                                   # [V, 1, H, W]

    def forced(src):
        yrs, arr = comp["means"][src]
        return arr[:, _rows(yrs, years, f"{kind} target, mean_{src}")] - C

    y = x - C
    pieces = []
    if kind == "all":
        residual = y
        for c in CHANNEL_COMPONENTS[:-1]:
            f = forced(_CHANNEL_SOURCE[c])
            pieces.append(f)
            residual = residual - f
    else:
        f = forced(kind)
        residual = y - f
        pieces = [f if _CHANNEL_SOURCE[c] == kind else torch.zeros_like(f)
                  for c in CHANNEL_COMPONENTS[:-1]]
    pieces.append(residual)
    out = torch.stack(pieces, dim=1) / comp["scale"].view(-1, 1, 1, 1, 1)   # [V, 5, T, H, W]
    return out.reshape(-1, *out.shape[2:])


def split_channels(gen: np.ndarray, n_vars: int, channel_axis: int = 1) -> dict:
    """Model output with n_vars*5 channels -> {component: array with n_vars there}."""
    g = np.moveaxis(gen, channel_axis, 0)
    g = g.reshape(n_vars, len(CHANNEL_COMPONENTS), *g.shape[1:])
    return {c: np.moveaxis(g[:, i], 0, channel_axis)
            for i, c in enumerate(CHANNEL_COMPONENTS)}


def ckpt_record_channels(comp: dict, target_vars: list[str]) -> dict:
    """Checkpoint record of a 10-channel model; eval builds the model from it."""
    n = n_channels(len(target_vars))
    return dict(layout="channels", components=list(CHANNEL_COMPONENTS),
                target_vars=list(target_vars), dir=comp["path"],
                scale=[float(s) for s in comp["scale"]],
                in_channels=n, out_channels=n)
