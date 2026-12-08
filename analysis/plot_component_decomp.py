#!/usr/bin/env python3
"""Plot the global-mean component decomposition written by component_decomp.py.

    python analysis/plot_component_decomp.py component_decomp_gm.csv OUT.png [title]

Panels: hist+ssp370 (1850-2100, CESM2 terms dashed where they exist), ssp245,
ssp126, xaer, RAMIP ssp370-126aer, and the RAMIP aerosol-removal signal
(ssp370-126aer minus ssp370) split by term. Model SF terms are K-sample means;
int and total carry weather, so they are shown as 5-yr running means.
"""
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TERMS = ("ghg", "aaer", "bmb", "ee", "int")
COL = dict(ghg="#c0392b", aaer="#2471a3", bmb="#b7950b", ee="#7d3c98", int="#148f77",
           total="#1f1f1f")
LAB = dict(ghg="f_ghg", aaer="f_aer", bmb="f_bmb", ee="f_ee", int="f_int (interaction)",
           total="total")
INK, MUTED, GRID = "#1f2933", "#7b8794", "#e1e5ea"

src, out = sys.argv[1], sys.argv[2]
title = sys.argv[3] if len(sys.argv) > 3 else "Component decomposition, global-mean TREFHT"
D = defaultdict(lambda: defaultdict(dict))       # D[(exp, source)][term][year]
for r in csv.DictReader(open(src)):
    for t in (*TERMS, "total"):
        D[(r["exp"], r["source"])][t][int(r["year"])] = float(r[t]) if r[t] not in ("", "nan") else np.nan


def series(exp, source, term, run=1):
    d = D.get((exp, source), {}).get(term, {})
    if not d:
        return np.array([]), np.array([])
    y = np.array(sorted(d))
    v = np.array([d[k] for k in y])
    if run > 1:
        h = run // 2
        v = np.array([np.nanmean(v[max(0, i - h):i + h + 1]) for i in range(len(v))])
    return y, v


def joined(exps, source, term, run=1):
    ys, vs = [], []
    for e in exps:
        y, v = series(e, source, term, run)
        ys.append(y); vs.append(v)
    return np.concatenate(ys) if ys else np.array([]), np.concatenate(vs) if vs else np.array([])


def style(ax, ttl):
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_title(ttl, fontsize=10, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(labelsize=8, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


panels = [("hist + ssp370", ("hist", "ssp370")), ("ssp245", ("ssp245",)),
          ("ssp126", ("ssp126",)), ("xaer (all but aerosols)", ("xaer",)),
          ("RAMIP ssp370-126aer", ("ssp370-126aer",))]
panels = [p for p in panels if any((e, "model") in D for e in p[1])]
fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
axl = axes.flat
for ax, (ttl, exps) in zip(axl, panels):
    for t in TERMS + ("total",):
        run = 5 if t in ("int", "total") else 1
        y, v = joined(exps, "model", t, run)
        ax.plot(y, v, color=COL[t], lw=2.2 if t == "total" else 1.6, label=LAB[t])
        y, v = joined(exps, "cesm2", t, run)
        if len(y):
            ax.plot(y, v, color=COL[t], lw=1.2, ls="--", alpha=0.85)
    if exps == ("hist", "ssp370"):
        ax.axvspan(2050.5, 2100, color=GRID, alpha=0.5, lw=0)
        ax.text(2075, ax.get_ylim()[1] * 0.92, "CESM2 split\nextrapolated", ha="center",
                fontsize=7.5, color=MUTED, va="top")
    style(ax, ttl)
    ax.set_ylabel("°C vs 1850–1900", fontsize=8.5, color=INK)

# RAMIP aerosol-removal signal by term
ax = list(axes.flat)[len(panels)] if len(panels) < 6 else None
if ax is not None and ("ssp370-126aer", "model") in D and ("ssp370", "model") in D:
    for t in TERMS + ("total",):
        y1, v1 = series("ssp370-126aer", "model", t, 5 if t in ("int", "total") else 1)
        y0, v0 = series("ssp370", "model", t, 5 if t in ("int", "total") else 1)
        common, i1, i0 = np.intersect1d(y1, y0, return_indices=True)
        ax.plot(common, v1[i1] - v0[i0], color=COL[t], lw=2.2 if t == "total" else 1.6)
    ramip_c = {y: v for y, v in zip(*series("ssp370-126aer", "cesm2", "total"))}
    style(ax, "RAMIP signal by term (ssp370-126aer − ssp370)")
    ax.set_ylabel("°C", fontsize=8.5, color=INK)
for a in list(axes.flat)[len(panels) + 1:]:
    a.set_visible(False)

h, l = list(axes.flat)[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color=INK, ls="--", lw=1.2)); l.append("CESM2 (dashed)")
fig.legend(h, l, loc="outside lower center", ncol=7, frameon=False, fontsize=9)
fig.suptitle(title, fontsize=12, color=INK)
fig.savefig(out, dpi=140)
print("wrote", out)
