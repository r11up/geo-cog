"""In-situ nature versus urban EEG (Chen, He and Yu 2016, PeerJ 4:e2210; data: Zenodo 10.5281/zenodo.55847, CC0).

Participant-level analysis declared in the analysis plan (in-situ exposure, section C) before it was run:
  C0  data check: eyes-closed minus eyes-open occipital alpha in the wall-facing baseline (alpha blocking);
  C1  reproduction: global spectral exponent during exposure, nature vs urban (participant-level test,
      plus the published electrode-paired test);
  C2  primary: exposure minus same-site baseline (view excluded) for global log alpha, theta, beta power and
      the spectral exponent, nature vs urban; permutation p, Holm over the four;
  C3  decoding of the site from participant-level features (exposure, baseline, exposure minus baseline),
      repeated stratified 4-fold cross-validation over participants, label-permutation p;
  C4  mood: POMS change by group, its association with EEG change (partial for group) and the published
      exponent-mood correlations; site measurements and restorativeness by group.
Quality rules (declared after an outcome-blind scan): a channel is bad in a period if its robust SD exceeds
100 uV or 3 x the file's median; a period is dropped if its median channel robust SD exceeds 3 x the median over
all files. Variants: main (rules applied), s0 as deposited, s1 last 10 min of exposure, s2 average reference.

    python -I insitu_chen2016.py --data <folder with the extracted deposit> --out <results folder>
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

SEED = 20261129
FS = 128
CH = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
BANDS = {"delta": (1, 4), "theta": (5, 8), "alpha": (9, 12), "beta": (13, 25), "gamma": (26, 45)}  # as in the paper
FIT = (2.0, 45.0)              # log-log fit range for the spectral exponent
PRIMARY = ["alpha", "theta", "beta", "exponent"]
N_PERM_GROUP, N_BOOT_GROUP = 10000, 10000
N_REPEATS, N_PERM_DEC, N_BOOT = 50, 1000, 2000


# ----------------------------------------------------------------------------------------------- spectra
def spectrum(x):
    """Welch spectrum per channel: 2 s Hann windows, 50% overlap, median over windows (robust to residual
    artefacts). x: (channels, samples) in microvolts."""
    f, p = signal.welch(x, fs=FS, window="hann", nperseg=2 * FS, noverlap=FS, axis=-1, average="median")
    return f, p


def spectral_features(x):
    """Log10 band power per channel and band, relative band power, and the spectral exponent per channel
    (minus the slope of log10 power on log10 frequency over FIT, as in the paper's 1/f analysis)."""
    f, p = spectrum(x)
    tot = (f >= 1) & (f <= 45)
    out = {}
    for b, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f <= hi)
        bp = p[:, m].mean(axis=1)
        out[f"log_{b}"] = np.log10(bp)
        out[f"rel_{b}"] = p[:, m].sum(axis=1) / p[:, tot].sum(axis=1)
    m = (f >= FIT[0]) & (f <= FIT[1])
    lf, lp = np.log10(f[m]), np.log10(p[:, m])
    out["exponent"] = -np.polyfit(lf, lp.T, 1)[0]
    return out


def feature_vector(feat):
    """70 log band powers (14 channels x 5 bands) and 14 channel exponents, in a fixed order."""
    parts = [feat[f"log_{b}"] for b in BANDS] + [feat["exponent"]]
    return np.concatenate(parts)


def feature_names():
    return [f"log_{b}_{c}" for b in BANDS for c in CH] + [f"exponent_{c}" for c in CH]


# ----------------------------------------------------------------------------------------------- statistics
def hedges_g(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    j = 1 - 3 / (4 * (na + nb) - 9)
    return j * (a.mean() - b.mean()) / sp


def group_test(a, b, rng, n_perm=None, n_boot=None):
    """Nature (a) minus urban (b): mean difference, Welch t and p, permutation p (two-sided, mean
    difference, participant labels permuted), Hedges g, 95% bootstrap interval of the difference
    (resampling within group)."""
    n_perm, n_boot = n_perm or N_PERM_GROUP, n_boot or N_BOOT_GROUP
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    t, p_t = stats.ttest_ind(a, b, equal_var=False)
    pool, na = np.concatenate([a, b]), len(a)
    null = np.empty(n_perm)
    for i in range(n_perm):
        s = rng.permutation(pool)
        null[i] = s[:na].mean() - s[na:].mean()
    p_perm = (1 + np.sum(np.abs(null) >= abs(d) - 1e-12)) / (n_perm + 1)
    boot = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)])
    g = hedges_g(a, b)
    return {"n_nature": len(a), "n_urban": len(b), "mean_nature": a.mean(), "mean_urban": b.mean(),
            "diff": d, "ci95_lo": np.percentile(boot, 2.5), "ci95_hi": np.percentile(boot, 97.5),
            "welch_t": t, "p_welch": p_t, "p_perm": p_perm, "hedges_g": g}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


# ----------------------------------------------------------------------------------------------- decoding
def cv_scores(X, y, n_repeats, seed):
    """Out-of-fold probability of 'nature' per participant, averaged over repeats of stratified 4-fold
    cross-validation; scaling fitted on training folds only."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    prob, cnt = np.zeros(len(y)), np.zeros(len(y))
    cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=n_repeats, random_state=seed)
    for tr, te in cv.split(X, y):
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(C=1.0, max_iter=5000))
        clf.fit(X[tr], y[tr])
        prob[te] += clf.predict_proba(X[te])[:, 1]
        cnt[te] += 1
    return prob / cnt


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def decode(X, y, rng, seed):
    """AUC of the averaged out-of-fold scores, label-permutation p (whole cross-validation rerun per
    permutation), 95% stratified bootstrap interval over participants, balanced accuracy at 0.5."""
    from joblib import Parallel, delayed
    s = cv_scores(X, y, N_REPEATS, seed)
    obs = auc(y, s)
    perms = [rng.permutation(y) for _ in range(N_PERM_DEC)]
    null = np.array(Parallel(n_jobs=-1)(delayed(lambda yp: auc(yp, cv_scores(X, yp, N_REPEATS, seed)))(yp)
                                        for yp in perms))
    p = (1 + np.sum(null >= obs - 1e-12)) / (N_PERM_DEC + 1)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    boot = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        boot.append(auc(y[idx], s[idx]))
    bacc = 0.5 * (np.mean(s[y == 1] >= 0.5) + np.mean(s[y == 0] < 0.5))
    return {"auc": obs, "ci95_lo": np.percentile(boot, 2.5), "ci95_hi": np.percentile(boot, 97.5),
            "p_perm": p, "null_mean": null.mean(), "null_95": np.percentile(null, 95), "balanced_acc": bacc}, s


def sha(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- data
PERIODS = ("open", "close", "post")


def group_of(folder):
    s = folder.lower()
    if "built" in s or "urban" in s:
        return "urban"
    if "natur" in s or "green" in s:
        return "nature"
    raise ValueError(f"cannot tell the group of folder {folder!r}")


def index_files(root):
    """{(group, participant id, period): path}. Prefers 'NNperiod_ICA_remove.txt'; the deposit also has a few
    copies named 'NNperiod ICA_remove.txt' (space), used only when the underscore name is missing."""
    import re
    found = {}
    for p in sorted(Path(root).rglob("*.txt")):
        m = re.match(r"^(\d+)\s*(open|close|post)[ _]ICA_remove\.txt$", p.name, re.I)
        if not m:
            continue
        key = (group_of(p.parent.name), int(m.group(1)), m.group(2).lower())
        if key not in found or "_ICA" in p.name:
            found[key] = p
    return found


_CACHE = {}


def load(path):
    """Text file -> (14, samples) float array in the deposit's units (cached: three variants reuse it)."""
    if path in _CACHE:
        return _CACHE[path]
    x = pd.read_csv(path, sep=r"\s+", header=None, dtype=float).to_numpy()
    if x.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D table, got {x.shape}")
    if x.shape[1] == len(CH):
        x = x.T
    elif x.shape[0] != len(CH):
        raise ValueError(f"{path}: no axis of length {len(CH)} in {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: non-finite values")
    _CACHE[path] = x
    return x


def robust_sd(x):
    """1.4826 x median absolute deviation per channel."""
    return 1.4826 * np.median(np.abs(x - np.median(x, axis=1, keepdims=True)), axis=1)


def bad_channels(rsd):
    """Declared channel rule: robust SD > 100 uV or > 3 x the file's median channel robust SD."""
    return (rsd > 100) | (rsd > 3 * np.median(rsd))


def qc_scan(files):
    """Median channel robust SD of every file (as deposited, full length); the period threshold is 3 x the median
    of these over all files."""
    rows = []
    for (g, pid, per), path in sorted(files.items()):
        rsd = robust_sd(load(path))
        rows.append({"group": g, "pid": pid, "period": per, "med_rsd": float(np.median(rsd)),
                     "max_rsd": float(rsd.max()), "bad": ",".join(np.array(CH)[bad_channels(rsd)])})
    qc = pd.DataFrame(rows)
    return qc, 3 * float(qc.med_rsd.median())


def participant_table(files, qc=True, car=False, last_sec=None, period_thr=None):
    """One row per participant and period with per-channel and global values (bad channels missing), plus the
    84-feature vector per period (bad channels missing)."""
    rows, vecs = [], {}
    for (g, pid, per), path in sorted(files.items()):
        x = load(path)
        if last_sec is not None and per == "post":
            x = x[:, -int(last_sec * FS):]
        n = x.shape[1]
        r = {"group": g, "pid": pid, "period": per, "n_sec": n / FS, "excluded": ""}
        rsd = robust_sd(x)
        bad = bad_channels(rsd) if qc else np.zeros(len(CH), bool)
        r.update(med_rsd=float(np.median(rsd)), n_bad=int(bad.sum()), bad=",".join(np.array(CH)[bad]))
        if n < 60 * FS:
            r["excluded"] = "under 60 s"
        elif qc and period_thr is not None and np.median(rsd) > period_thr:
            r["excluded"] = "noisy period"
        if r["excluded"]:
            rows.append(r)
            continue
        if car:
            x = x - x[~bad].mean(axis=0, keepdims=True)
        feat = spectral_features(x)
        for k in feat:
            if k.startswith(("log_", "exponent")):
                feat[k] = np.where(bad, np.nan, feat[k])
        for b in BANDS:
            r[f"g_log_{b}"] = float(np.nanmean(feat[f"log_{b}"]))
            for i, c in enumerate(CH):
                r[f"log_{b}_{c}"] = float(feat[f"log_{b}"][i])
        r["g_exponent"] = float(np.nanmean(feat["exponent"]))
        for i, c in enumerate(CH):
            r[f"exponent_{c}"] = float(feat["exponent"][i])
        rows.append(r)
        vecs[(g, pid, per)] = feature_vector(feat)
    return pd.DataFrame(rows), vecs


def change(wide, prefix, a, b, chans=CH):
    """Per participant: mean over channels good in both periods of (period a minus period b)."""
    d = pd.concat([wide[(f"{prefix}_{c}", a)] - wide[(f"{prefix}_{c}", b)] for c in chans], axis=1)
    return d.mean(axis=1, skipna=True).dropna()


def by_group(v):
    return v.xs("nature", level="group"), v.xs("urban", level="group")


def analyse(tab, vecs, rng, do_decode=True, q=None):
    out = {}
    ok = tab[tab.excluded == ""]
    cols = [c for c in ok.columns if c.startswith(("g_", "log_", "exponent_"))]
    wide = ok.set_index(["group", "pid", "period"])[cols].unstack("period")
    # C0: alpha blocking (eyes closed minus eyes open, O1/O2 good in both)
    out["C0"] = {}
    d = change(wide, "log_alpha", "close", "open", ["O1", "O2"])
    t, p = stats.ttest_1samp(d, 0)
    out["C0"] = {"n": int(len(d)), "mean_ec_minus_eo": float(d.mean()), "t": float(t), "p": float(p),
                 "n_positive": int((d > 0).sum())}
    # C1: exposure exponent, participant level and electrode-paired (as published)
    e = wide[("g_exponent", "post")].dropna()
    out["C1_participant"] = group_test(*by_group(e), rng)
    chn = np.array([[wide[(f"exponent_{c}", "post")].xs(g, level="group").mean() for c in CH]
                    for g in ("nature", "urban")])
    t, p = stats.ttest_rel(chn[0], chn[1])
    out["C1_electrode_paired"] = {"mean_nature": float(chn[0].mean()), "mean_urban": float(chn[1].mean()),
                                  "t": float(t), "df": len(CH) - 1, "p": float(p)}
    # C2: exposure minus same-site eyes-open baseline
    c2, chg = [], {}
    for name in PRIMARY + ["delta", "gamma"]:
        prefix = "exponent" if name == "exponent" else f"log_{name}"
        d = change(wide, prefix, "post", "open")
        chg[name] = d
        r = group_test(*by_group(d), rng)
        col = "g_exponent" if name == "exponent" else f"g_log_{name}"
        for per in ("open", "post"):                       # descriptive: each period alone
            v = wide[(col, per)].dropna()
            r[f"{per}_mean_nature"], r[f"{per}_mean_urban"] = (float(x.mean()) for x in by_group(v))
        r["measure"] = name if name in PRIMARY else name + " (secondary)"
        c2.append(r)
    c2 = pd.DataFrame(c2)
    prim = c2.measure.isin(PRIMARY)
    c2.loc[prim, "p_holm"] = holm(c2.loc[prim, "p_perm"].to_numpy())
    out["C2"] = c2
    # C4: mood and site measurements
    if q is not None:
        out.update(analyse_mood(chg, e, q, rng))
    # C3: decoding (same participants for the three inputs)
    if do_decode:
        keys = sorted({(g, pid) for (g, pid, per) in vecs})
        both = [k for k in keys if (k[0], k[1], "open") in vecs and (k[0], k[1], "post") in vecs]
        y = np.array([1 if g == "nature" else 0 for g, _ in both])
        X = {"E": np.array([vecs[(g, p, "post")] for g, p in both]),
             "B": np.array([vecs[(g, p, "open")] for g, p in both])}
        X["E_minus_B"] = X["E"] - X["B"]
        res, scores = [], {}
        for name in ("E_minus_B", "E", "B"):
            r, s_ = decode(X[name], y, rng, SEED)
            r.update(input=name, n=len(y), n_missing_cells=int(np.isnan(X[name]).sum()))
            res.append(r)
            scores[name] = s_
            print(f"  decoding {name}: AUC {r['auc']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] p {r['p_perm']:.4f}",
                  flush=True)
        i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
        for a in ("E_minus_B", "E"):                       # paired AUC difference against B, bootstrap over people
            bd = []
            for _ in range(N_BOOT):
                idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
                bd.append(auc(y[idx], scores[a][idx]) - auc(y[idx], scores["B"][idx]))
            res.append({"input": f"{a} minus B (AUC difference)", "n": len(y),
                        "auc": auc(y, scores[a]) - auc(y, scores["B"]),
                        "ci95_lo": np.percentile(bd, 2.5), "ci95_hi": np.percentile(bd, 97.5)})
        out["C3"] = pd.DataFrame(res)
        out["C3_scores"] = pd.DataFrame({"group": [g for g, _ in both], "pid": [p for _, p in both],
                                         **{f"score_{k}": v for k, v in scores.items()}})
    return out


# ----------------------------------------------------------------------------------------------- mood (C4)
POMS = ["Tense", "Anger", "Fatigue", "Depress", "Vigor", "Confusion", "Esteem", "TMD"]
SITE = ["Temp_D", "RHumidity", "MSound", "MWind"]
PRS = ["Fascination", "Coherence", "BeingAway", "Compatibility"]


def load_quest(path):
    """Questionnaire indexed by (group, number): N01 -> ('nature', 1), BE09 -> ('urban', 9). The number is taken
    to be the EEG file number (declared assumption, checked by C4c)."""
    q = pd.read_csv(path, encoding="utf-8-sig")
    q["group"] = q["Group"].map({1: "nature", 2: "urban"})
    q["pid"] = q["ID"].str.extract(r"(\d+)$")[0].astype(int)
    for c in SITE + PRS + [f"{w}{s}" for w in ("Pre", "Post") for s in POMS]:
        q[c] = pd.to_numeric(q[c], errors="coerce")
    for s in POMS:
        q[f"d_{s}"] = q[f"Post{s}"] - q[f"Pre{s}"]
    return q.set_index(["group", "pid"]).sort_index()


def partial_spearman(x, y, g):
    """Spearman correlation of x and y partial for the binary group g: ranks residualised on g, then Pearson;
    p from t with n - 3 df."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    G = np.column_stack([np.ones(len(g)), g])
    res = lambda v: v - G @ np.linalg.lstsq(G, v, rcond=None)[0]
    r = np.corrcoef(res(rx), res(ry))[0, 1]
    n = len(x)
    t = r * np.sqrt((n - 3) / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), n - 3)


def analyse_mood(chg, expo, q, rng):
    out = {}
    # C4a: POMS change by group; PRS and site measurements by group (descriptive)
    rows = []
    for s in POMS:
        v = q[f"d_{s}"].dropna()
        r = group_test(*by_group(v), rng)
        r["measure"] = f"POMS {s} change"
        rows.append(r)
    for s in PRS + SITE:
        v = q[s].dropna()
        if v.index.get_level_values("group").nunique() < 2:
            continue
        r = group_test(*by_group(v), rng, n_perm=2000, n_boot=2000)
        r["measure"] = s
        rows.append(r)
    out["C4a"] = pd.DataFrame(rows)
    # C4b: EEG change vs TMD change, partial for group
    rows = []
    for name in PRIMARY:
        j = pd.concat([chg[name].rename("eeg"), q["d_TMD"]], axis=1, join="inner").dropna()
        g = (j.index.get_level_values("group") == "nature").astype(float)
        r, p = partial_spearman(j["eeg"].to_numpy(), j["d_TMD"].to_numpy(), g)
        rp, pp = stats.spearmanr(j["eeg"], j["d_TMD"])
        row = {"measure": name, "n": len(j), "rho_partial_group": r, "p_partial": p, "rho_pooled": rp, "p_pooled": pp}
        for grp in ("nature", "urban"):
            jj = j.xs(grp, level="group")
            row[f"rho_{grp}"], row[f"p_{grp}"] = stats.spearmanr(jj["eeg"], jj["d_TMD"])
        rows.append(row)
    c4b = pd.DataFrame(rows)
    c4b["p_holm"] = holm(c4b["p_partial"].to_numpy())
    out["C4b"] = c4b
    # C4c: published check, global exposure exponent vs fatigue and vigor change (Pearson, pooled)
    rows = []
    for s, pub in (("Fatigue", -0.410), ("Vigor", 0.442)):
        j = pd.concat([expo.rename("exponent"), q[f"d_{s}"]], axis=1, join="inner").dropna()
        r, p = stats.pearsonr(j["exponent"], j[f"d_{s}"])
        rows.append({"measure": f"exponent vs {s} change", "n": len(j), "r": r, "p": p, "published_r": pub})
    out["C4c"] = pd.DataFrame(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--quest", help="questionnaire CSV (reduced copy)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-decode", action="store_true", help="skip C3 (quick check)")
    ap.add_argument("--smoke", action="store_true", help="few permutations, for testing the code path only")
    a = ap.parse_args()
    if a.smoke:
        global N_PERM_GROUP, N_BOOT_GROUP, N_REPEATS, N_PERM_DEC, N_BOOT
        N_PERM_GROUP, N_BOOT_GROUP, N_REPEATS, N_PERM_DEC, N_BOOT = 200, 200, 3, 10, 100
    t0 = time.time()
    out = Path(a.out) / f"insitu_chen2016_{datetime.now():%Y%m%d_%H%M}"
    out.mkdir(parents=True)
    files = index_files(a.data)
    inv = pd.DataFrame([{"group": g, "pid": p, "period": per, "file": str(Path(f).relative_to(a.data))}
                        for (g, p, per), f in sorted(files.items())])
    inv.to_csv(out / "inventory.csv", index=False)
    print(inv.groupby(["group", "period"]).size().unstack(), flush=True)
    other = sorted(str(p.relative_to(a.data)) for p in Path(a.data).rglob("*")
                   if p.is_file() and not p.name.lower().endswith("ica_remove.txt"))
    (out / "other_files.txt").write_text("\n".join(other))
    meta = {"script": Path(__file__).name, "script_md5": sha(__file__), "start": datetime.now().isoformat(),
            "python": sys.version, "platform": platform.platform(), "seed": SEED, "fs": FS, "bands": BANDS,
            "fit": FIT, "n_perm_group": N_PERM_GROUP, "n_repeats": N_REPEATS, "n_perm_decoding": N_PERM_DEC,
            "n_boot": N_BOOT, "smoke": a.smoke, "n_files": len(files), "other_files": other}
    q = load_quest(a.quest) if a.quest else None
    if q is not None:
        meta["quest_md5"] = sha(a.quest)
        meta["quest_n"] = int(len(q))
    summary = {}
    qc_tab, thr = qc_scan(files)
    qc_tab.to_csv(out / "qc_files.csv", index=False)
    meta["period_threshold_uV"] = thr
    print(f"period threshold {thr:.1f} uV; flagged:", qc_tab[qc_tab.med_rsd > thr][["group", "pid", "period"]]
          .to_dict("records"), flush=True)
    for label, qc, car, last in (("main", True, False, None), ("s0_asdeposited", False, False, None),
                                 ("s1_last10min", True, False, 600), ("s2_car", True, True, None)):
        print(f"[{label}] features ...", flush=True)
        rng = np.random.default_rng(SEED)
        tab, vecs = participant_table(files, qc=qc, car=car, last_sec=last, period_thr=thr)
        tab.to_csv(out / f"features_{label}.csv", index=False)
        np.savez_compressed(out / f"vectors_{label}.npz", names=np.array(feature_names()),
                            keys=np.array([f"{g}|{p}|{per}" for g, p, per in vecs]),
                            X=np.array(list(vecs.values())))
        res = analyse(tab, vecs, rng, do_decode=not a.no_decode, q=q)
        for k, v in res.items():
            if isinstance(v, pd.DataFrame):
                v.to_csv(out / f"{k}_{label}.csv", index=False)
            else:
                summary[f"{k}_{label}"] = v
        print(json.dumps({k: v for k, v in summary.items() if k.endswith(label)}, indent=1, default=float),
              flush=True)
        for k in ("C2", "C4a", "C4b", "C4c", "C3"):
            if k in res:
                print(f"--- {k} [{label}]", flush=True)
                print(res[k].round(4).to_string(index=False), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    meta["end"] = datetime.now().isoformat()
    meta["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print("saved", out, "in", meta["minutes"], "min", flush=True)


# ---------------------------------------------------------------- Kaggle entry point (source md5 3a9430ef02c5d1859e47bd8bacb5ad70)
if __name__ == "__main__":
    import glob, os, zipfile
    hits = glob.glob("/kaggle/input/**/questionnaire_reduced.csv", recursive=True)
    if not hits:
        os.system("find /kaggle/input -maxdepth 4 | head -50")
        raise SystemExit("questionnaire_reduced.csv not found under /kaggle/input")
    root = os.path.dirname(hits[0])
    data = root
    zips = glob.glob(os.path.join(root, "*.zip"))
    if zips and not glob.glob(os.path.join(root, "**", "*post_ICA_remove.txt"), recursive=True):
        data = "/kaggle/working/data"
        for z in zips:
            zipfile.ZipFile(z).extractall(data)
    print("data:", data, "| questionnaire:", hits[0], flush=True)
    sys.argv = [sys.argv[0], "--data", data, "--quest", hits[0], "--out", "/kaggle/working/results"]
    main()
