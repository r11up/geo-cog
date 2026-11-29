"""Spectra of every file of the Chen, He and Yu (2016) in-situ EEG deposit, saved for post-hoc checks of the
spectral-exponent definition (declared 29 Nov 2026 after the reproduction check failed). Saves, per file and channel:
Welch spectra (2 s Hann, 50% overlap; median and mean over windows), and the whole-recording periodogram (Hann taper)
averaged into 0.25 Hz bins, plus the robust channel SD used by the quality rules."""
import glob
import os
import re
import time

import numpy as np
import pandas as pd
from scipy import signal

FS = 128
t0 = time.time()
hits = glob.glob("/kaggle/input/**/questionnaire_reduced.csv", recursive=True)
root = os.path.dirname(hits[0])
files = {}
for p in sorted(glob.glob(os.path.join(root, "**", "*.txt"), recursive=True)):
    name = os.path.basename(p)
    m = re.match(r"^(\d+)\s*(open|close|post)[ _]ICA_remove\.txt$", name, re.I)
    if not m:
        continue
    folder = os.path.basename(os.path.dirname(p)).lower()
    g = "urban" if "built" in folder else "nature"
    key = (g, int(m.group(1)), m.group(2).lower())
    if key not in files or "_ICA" in name:
        files[key] = p
print(len(files), "files", flush=True)
keys, wmed, wmean, pgram, rsd, nsec = [], [], [], [], [], []
edges = np.arange(0, 64.25, 0.25)
for (g, pid, per), p in sorted(files.items()):
    x = pd.read_csv(p, sep=r"\s+", header=None, dtype=float).to_numpy().T
    f, pm = signal.welch(x, fs=FS, window="hann", nperseg=2 * FS, noverlap=FS, axis=-1, average="median")
    _, pa = signal.welch(x, fs=FS, window="hann", nperseg=2 * FS, noverlap=FS, axis=-1, average="mean")
    fp, pp = signal.periodogram(x, fs=FS, window="hann", axis=-1)
    idx = np.digitize(fp, edges) - 1
    pb = np.stack([pp[:, idx == k].mean(axis=1) for k in range(len(edges) - 1)], axis=1)
    keys.append(f"{g}|{pid}|{per}")
    wmed.append(pm); wmean.append(pa); pgram.append(pb)
    rsd.append(1.4826 * np.median(np.abs(x - np.median(x, axis=1, keepdims=True)), axis=1))
    nsec.append(x.shape[1] / FS)
os.makedirs("/kaggle/working/results", exist_ok=True)
np.savez_compressed("/kaggle/working/results/spectra.npz", keys=np.array(keys), f_welch=f,
                    welch_median=np.array(wmed, dtype=np.float32), welch_mean=np.array(wmean, dtype=np.float32),
                    f_pgram=(edges[:-1] + 0.125), pgram=np.array(pgram, dtype=np.float32),
                    robust_sd=np.array(rsd), n_sec=np.array(nsec))
print("saved spectra for", len(keys), "files in", round(time.time() - t0), "s", flush=True)
