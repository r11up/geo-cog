"""Post-hoc diagnostic (declared 29 Nov 2026 after the reproduction check failed): spectral exponent of the
Chen, He and Yu (2016) in-situ EEG under alternative definitions, from the saved spectra of the Kaggle kernel
geocog-insitu-spectra. For each definition: group means at exposure ('post') and at the wall-facing eyes-open
baseline ('open'), the participant-level Welch t at exposure, the published-style electrode-paired t at exposure,
and the group difference in change (exposure minus baseline). Not a test of the paper's question; it locates the
definition behind the published 1.62 (nature) vs 1.54 (urban).

    ~/.venvs/urbeeg/bin/python -I scripts/insitu_exponent_check.py <spectra.npz> <out dir>
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RANGES = [(2, 45), (1, 45), (0.5, 50), (1, 50), (1, 64), (5, 45), (1, 40)]
SPECTRA = ["welch_median", "welch_mean", "pgram"]


def fit_exponent(f, p, lo, hi, spacing):
    """Minus the least-squares slope of log10 power on log10 frequency over [lo, hi], per channel.
    spacing 'linear' uses the spectrum's own (linear) bins; 'log' first interpolates onto 60 log-spaced points."""
    m = (f >= lo) & (f <= hi) & (f > 0)
    lf, lp = np.log10(f[m]), np.log10(p[:, m])
    if spacing == "log":
        grid = np.linspace(lf.min(), lf.max(), 60)
        lp = np.array([np.interp(grid, lf, row) for row in lp])
        lf = grid
    return -np.polyfit(lf, lp.T, 1)[0]


def main():
    npz, outdir = sys.argv[1], Path(sys.argv[2])
    d = np.load(npz, allow_pickle=False)
    keys = [k.split("|") for k in d["keys"]]
    meta = pd.DataFrame(keys, columns=["group", "pid", "period"]).astype({"pid": int})
    rsd = d["robust_sd"]
    bad = (rsd > 100) | (rsd > 3 * np.median(rsd, axis=1, keepdims=True))
    thr = 3 * np.median(np.median(rsd, axis=1))
    noisy = np.median(rsd, axis=1) > thr
    rows = []
    for spec in SPECTRA:
        f = d["f_pgram"] if spec == "pgram" else d["f_welch"]
        P = d[spec].astype(float)
        for lo, hi in RANGES:
            for spacing in ("linear", "log"):
                for qc in (True, False):
                    ex = np.array([fit_exponent(f, P[i], lo, hi, spacing) for i in range(len(P))])
                    if qc:
                        ex = np.where(bad, np.nan, ex)
                        ex[noisy] = np.nan
                    g = pd.DataFrame(ex, columns=[f"c{j}" for j in range(ex.shape[1])])
                    g = pd.concat([meta, g], axis=1)
                    g["glob"] = g.filter(like="c").mean(axis=1)
                    w = g.set_index(["group", "pid", "period"])["glob"].unstack("period")
                    post, base = w["post"].dropna(), w["open"].dropna()
                    chg = (w["post"] - w["open"]).dropna()
                    t, p = stats.ttest_ind(post.xs("nature"), post.xs("urban"), equal_var=False)
                    tc, pc = stats.ttest_ind(chg.xs("nature"), chg.xs("urban"), equal_var=False)
                    chn = g[g.period == "post"].groupby("group")[[f"c{j}" for j in range(ex.shape[1])]].mean()
                    te, pe = stats.ttest_rel(chn.loc["nature"], chn.loc["urban"])
                    rows.append({"spectrum": spec, "lo": lo, "hi": hi, "spacing": spacing, "qc": qc,
                                 "post_nature": post.xs("nature").mean(), "post_urban": post.xs("urban").mean(),
                                 "open_nature": base.xs("nature").mean(), "open_urban": base.xs("urban").mean(),
                                 "t_post": t, "p_post": p, "t_electrode_paired": te, "p_electrode_paired": pe,
                                 "change_diff": chg.xs("nature").mean() - chg.xs("urban").mean(), "p_change": pc})
    res = pd.DataFrame(rows)
    res["dist_to_published"] = np.hypot(res.post_nature - 1.62, res.post_urban - 1.54)
    out = outdir / f"insitu_exponent_check_{datetime.now():%Y%m%d_%H%M}"
    out.mkdir(parents=True)
    res.to_csv(out / "definitions.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.sort_values("dist_to_published").head(12).round(3).to_string(index=False))
    print("\nnature > urban at exposure in", int((res.post_nature > res.post_urban).sum()), "of", len(res),
          "definitions; gap also at baseline (same sign) in",
          int((np.sign(res.post_nature - res.post_urban) == np.sign(res.open_nature - res.open_urban)).sum()))
    print("saved", out)


if __name__ == "__main__":
    main()
