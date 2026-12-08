#!/usr/bin/env python3
"""Global-mean bias (model - CESM2) over time, one panel per experiment.

Reads the per-year CSV eval_aero.py writes (global_mean_anomaly.csv or
global_mean_anomaly_precip.csv; columns experiment, year, ..., bias_<unit>)
so it can also be re-run on any existing eval folder:

    python eval_bias_plot.py <eval_dir> [<eval_dir> ...]

writes <eval_dir>/global_mean_bias.png (+ global_mean_bias_precip.png).
No torch import, so it is cheap to run anywhere.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

ORDER = ["ghg", "aaer", "bmb", "ee", "int", "hist", "ssp370", "ssp245", "ssp126",
         "ssp370-126aer", "xaer"]
INK, MUTED, GRID = "#1f2933", "#7b8794", "#d9dee3"
LINE = "#2f5d8a"


def _read(csv_path):
    rows = defaultdict(lambda: ([], []))
    with open(csv_path) as f:
        r = csv.DictReader(f)
        bcol = next(c for c in r.fieldnames if c.startswith("bias_"))
        unit = bcol[len("bias_"):]
        for row in r:
            b = row[bcol]
            if b in ("", "nan"):
                continue
            yrs, vals = rows[row["experiment"]]
            yrs.append(int(row["year"]))
            vals.append(float(b))
    return {k: (np.array(y), np.array(v)) for k, (y, v) in rows.items()}, unit


def _running(y, x, n=11):
    """Centred n-year running mean on the (possibly gappy) year axis."""
    out = np.full_like(x, np.nan, dtype=float)
    h = n // 2
    for i, yr in enumerate(y):
        m = (y >= yr - h) & (y <= yr + h)
        if m.sum() >= n * 0.8:
            out[i] = x[m].mean()
    return out


def plot_bias_from_csv(csv_path, out_png, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, unit = _read(csv_path)
    if not data:
        print(f"[BIAS] no bias values in {csv_path}; skipped")
        return
    names = [n for n in ORDER if n in data] + sorted(n for n in data if n not in ORDER)
    units = {"degC": "°C", "mmday": "mm/day"}.get(unit, unit)

    ncol = 4 if len(names) > 6 else 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.5 * nrow),
                             sharey=True, squeeze=False, constrained_layout=True)
    lim = max(np.nanmax(np.abs(v)) for _, v in data.values())
    lim = max(lim * 1.08, 0.1 if unit == "degC" else 0.01)

    for ax, n in zip(axes.flat, names):
        y, v = data[n]
        ax.axhline(0, color=MUTED, lw=0.9)
        for x in (2015, 2050):
            if y.min() < x < y.max():
                ax.axvline(x, color=GRID, lw=0.9, ls=":")
        ax.plot(y, v, color=LINE, lw=0.8, alpha=0.35)
        ax.plot(y, _running(y, v), color=LINE, lw=2)
        last = v[y >= y.max() - 9].mean()
        ax.set_title(f"{n}   last decade {last:+.2f} {units}", fontsize=9.5,
                     color=INK, loc="left")
        ax.set_ylim(-lim, lim)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.tick_params(labelsize=8, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"bias ({units})", fontsize=9, color=INK)

    fig.suptitle(title or "Global-mean bias, model − CESM2 "
                 "(thin: annual, bold: 11-yr running mean)", fontsize=11, color=INK)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"[BIAS] {out_png}")


def plot_bias_dir(eval_dir, title=None):
    for src, dst in (("global_mean_anomaly.csv", "global_mean_bias.png"),
                     ("global_mean_anomaly_precip.csv", "global_mean_bias_precip.png")):
        p = os.path.join(eval_dir, src)
        if os.path.exists(p):
            plot_bias_from_csv(p, os.path.join(eval_dir, dst), title)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        plot_bias_dir(d)
