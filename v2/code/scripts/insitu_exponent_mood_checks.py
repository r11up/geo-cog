"""Post-hoc checks (declared 29 Nov 2026 before computing) of the reproduced correlations between the matched-estimator
global exponent (mean-averaged Welch, 1-45 Hz, linear bins, no quality rules) and the change in fatigue and vigour:
(a) partial for site, (b) the exponent of the wall-facing eyes-open baseline, recorded before the view.

    ~/.venvs/urbeeg/bin/python -I scripts/insitu_exponent_mood_checks.py <spectra.npz> <questionnaire csv> <out dir>
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

npz, quest, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
d = np.load(npz, allow_pickle=False)
f, P = d["f_welch"], d["welch_mean"].astype(float)
m = (f >= 1) & (f <= 45)
rows = []
for key, p in zip(d["keys"], P):
    g, pid, per = key.split("|")
    ex = -np.polyfit(np.log10(f[m]), np.log10(p[:, m]).T, 1)[0]
    rows.append({"group": g, "pid": int(pid), "period": per, "exponent": float(ex.mean())})
E = pd.DataFrame(rows).set_index(["group", "pid", "period"])["exponent"].unstack("period")
q = pd.read_csv(quest, encoding="utf-8-sig")
q["group"] = q["Group"].map({1: "nature", 2: "urban"})
q["pid"] = q["ID"].str.extract(r"(\d+)$")[0].astype(int)
q = q.set_index(["group", "pid"])


def partial_r(x, y, g):
    G = np.column_stack([np.ones(len(g)), g])
    res = lambda v: v - G @ np.linalg.lstsq(G, v, rcond=None)[0]
    r = np.corrcoef(res(x), res(y))[0, 1]
    n = len(x)
    t = r * np.sqrt((n - 3) / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), n - 3)


out = []
for s in ("Fatigue", "Vigor"):
    dq = pd.to_numeric(q[f"Post{s}"], errors="coerce") - pd.to_numeric(q[f"Pre{s}"], errors="coerce")
    for per, label in (("post", "exposure"), ("open", "baseline")):
        j = pd.concat([E[per].rename("x"), dq.rename("y")], axis=1, join="inner").dropna()
        g = (j.index.get_level_values("group") == "nature").astype(float)
        r, p = stats.pearsonr(j.x, j.y)
        rp, pp = partial_r(j.x.to_numpy(), j.y.to_numpy(), g)
        out.append({"measure": s.lower(), "exponent_of": label, "n": len(j), "r": r, "p": p,
                    "r_partial_site": rp, "p_partial_site": pp})
res = pd.DataFrame(out)
o = outdir / f"insitu_exponent_mood_checks_{datetime.now():%Y%m%d_%H%M}"
o.mkdir(parents=True)
res.to_csv(o / "summary.csv", index=False)
print(res.round(3).to_string(index=False))
print("saved", o)
