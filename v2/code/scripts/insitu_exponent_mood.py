"""Post-hoc re-test (declared 29 Nov 2026 before computing): the published correlations of the global spectral
exponent during exposure with the change in fatigue and vigour (Chen, He and Yu 2016: r = -0.410 and 0.442), with the
estimator that recovered the published exponent values (mean-averaged Welch spectrum, 1-45 Hz, linear frequency bins,
no quality rules, mean over the 14 channels). Pearson r over the participants.

    ~/.venvs/urbeeg/bin/python -I scripts/insitu_exponent_mood.py <spectra.npz> <questionnaire csv> <out dir>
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
    if per != "post":
        continue
    ex = -np.polyfit(np.log10(f[m]), np.log10(p[:, m]).T, 1)[0]
    rows.append({"group": g, "pid": int(pid), "exponent": float(ex.mean())})
E = pd.DataFrame(rows).set_index(["group", "pid"])
q = pd.read_csv(quest, encoding="utf-8-sig")
q["group"] = q["Group"].map({1: "nature", 2: "urban"})
q["pid"] = q["ID"].str.extract(r"(\d+)$")[0].astype(int)
q = q.set_index(["group", "pid"])
out = []
for s, pub_r, pub_p in (("Fatigue", -0.410, 0.020), ("Vigor", 0.442, 0.011)):
    dq = pd.to_numeric(q[f"Post{s}"], errors="coerce") - pd.to_numeric(q[f"Pre{s}"], errors="coerce")
    j = pd.concat([E["exponent"], dq.rename("change")], axis=1, join="inner").dropna()
    r, p = stats.pearsonr(j["exponent"], j["change"])
    out.append({"measure": s.lower(), "n": len(j), "r": r, "p": p, "published_r": pub_r, "published_p": pub_p,
                "estimator": "welch_mean 1-45 Hz linear, no QC"})
res = pd.DataFrame(out)
o = outdir / f"insitu_exponent_mood_{datetime.now():%Y%m%d_%H%M}"
o.mkdir(parents=True)
res.to_csv(o / "summary.csv", index=False)
print(res.round(3).to_string(index=False))
print("check: exposure exponent means", E.groupby(level="group").exponent.mean().round(2).to_dict())
print("saved", o)
