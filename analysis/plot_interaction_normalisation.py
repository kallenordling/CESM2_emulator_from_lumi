#!/usr/bin/env python3
"""Plot the CESM2 GHG-aerosol interaction and search for a normalisation that keeps it constant.

    R2 = ALL - GHG - AAER            (classic two-forcing residual)
    R4 = ALL - GHG - AAER - BMB - EE (= the model's int target, forced part)

Candidates N(t); a good one makes R / N flat in time, so that R after 2050
(where no SF runs exist) can be carried as  R(t) = k * N(t)  with k fitted
on 1960-2050. Flatness = coefficient of variation of the decadal ratio over
1960-2049 and its linear trend relative to the mean.

    python analysis/plot_interaction_normalisation.py interaction_series.npz out_dir
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

z = np.load(sys.argv[1])
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
yr = z["years"]
G, A, B, E, ALL = (z[k] for k in ("ghg", "aaer", "bmb", "ee", "all"))
co2, sul = z["emis_CO2"], z["emis_SUL"]
R2 = ALL - G - A
R4 = ALL - G - A - B - E


def run(x, n=11):
    k = np.ones(n) / n
    y = np.convolve(np.nan_to_num(x), k, "same")
    m = np.convolve(np.isfinite(x).astype(float), k, "same")
    y = np.where(m > 0.999, y / np.maximum(m, 1e-9), np.nan)
    return y


def dec(x, lo=1960, hi=2049):
    d = np.arange(lo, hi + 1, 10)
    return d, np.array([np.nanmean(x[(yr >= a) & (yr < a + 10)]) for a in d])


# normalisers; emission ones are known for every scenario at inference
cands = {
    "GHG": G,
    "|AAER|": -A,
    "GHG x |AAER|": G * (-A),
    "GHG + AAER (net)": G + A,
    "ALL": ALL,
    "cum CO2": co2,
    "SUL": sul,
    "cum CO2 x SUL": co2 * sul,
}

lines = []
res = {}
for rname, R in (("R2", R2), ("R4", R4)):
    for name, N in cands.items():
        d, rr = dec(R)
        _, nn = dec(N)
        ratio = rr / nn
        cv = np.std(ratio) / abs(np.mean(ratio))
        tr = np.polyfit(d, ratio, 1)[0] * 90 / abs(np.mean(ratio))   # change 1960->2049, rel.
        k = np.sum(rr * nn) / np.sum(nn * nn)                        # least-squares R = k N
        rms = np.sqrt(np.mean((rr - k * nn) ** 2))
        res[(rname, name)] = (cv, tr, k, rms, d, ratio)
        lines.append(f"{rname:3s} / {name:18s} CV {cv:5.2f}  trend {tr:+6.2f}  "
                     f"fit-RMS {rms:.3f} K  k={k:.4g}")
txt = "\n".join(lines)
print(txt)
open(os.path.join(out, "interaction_normalisation.txt"), "w").write(txt + "\n")

# ── figure ────────────────────────────────────────────────────────────────
C = dict(all="#1f1f1f", ghg="#c0392b", aaer="#2471a3", bmb="#a04000", ee="#7d3c98",
         sum2="#c0392b", R2="#117a65", R4="#b9770e")
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)

a = ax[0]
for key, s, lab in (("all", ALL, "ALL (hist+ssp370)"), ("ghg", G, "GHG"), ("aaer", A, "AAER"),
                    ("bmb", B, "BMB"), ("ee", E, "EE")):
    a.plot(yr, s, color=C[key], lw=0.6, alpha=0.3)
    a.plot(yr, run(s), color=C[key], lw=2, label=lab)
a.plot(yr, run(G + A), color="#566573", lw=1.6, ls="--", label="GHG + AAER")
a.axhline(0, color="#999", lw=0.6)
a.axvline(2050, color="#999", lw=0.8, ls=":")
a.set(title="(a) CESM2 global-mean TREFHT, training members", xlabel="year", ylabel="K vs 1850-1900")
a.legend(fontsize=8, frameon=False)

a = ax[1]
for key, R, lab in (("R2", R2, "R2 = ALL - GHG - AAER"), ("R4", R4, "R4 = ALL - sum of 4 SF (int)")):
    a.plot(yr, R, color=C[key], lw=0.6, alpha=0.3)
    a.plot(yr, run(R), color=C[key], lw=2, label=lab)
a.axhline(0, color="#999", lw=0.6)
a.set(title="(b) interaction residual (11-yr running mean)", xlabel="year", ylabel="K")
a.set_xlim(1850, 2050)
a.legend(fontsize=8, frameon=False)

a = ax[2]
order = ["GHG", "GHG x |AAER|", "cum CO2 x SUL", "cum CO2", "|AAER|"]
cmap = plt.get_cmap("tab10")
for i, name in enumerate(order):
    cv, tr, k, rms, d, ratio = res[("R2", name)]
    a.plot(d + 5, ratio / np.mean(ratio), "-o", ms=4, lw=2.2 if i == 0 else 1.3,
           color=cmap(i), label=f"R2 / {name}  (CV {cv:.2f})")
a.axhline(1, color="#999", lw=0.8)
a.set(title="(c) R2 / N, decadal, / its 1960-2049 mean\n(flat = constant)",
      xlabel="decade", ylabel="ratio / mean")
a.set_ylim(0, 2)
a.legend(fontsize=7.5, frameon=False, ncol=1)

for f in ("png", "pdf"):
    fig.savefig(os.path.join(out, f"interaction_normalisation.{f}"), dpi=150)
print("wrote", os.path.join(out, "interaction_normalisation.png"))
