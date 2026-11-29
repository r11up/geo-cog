"""Graphic for the Study 3 row of Figure 1: what the seat at each in-situ site looked onto, as reported by the
dataset's creators (Chen, He and Yu 2016, PeerJ 4:e2210): greenery and water 89% and buildings and paving 4% at the
garden; 8% and 56% at the traffic island; the rest (sky and other surfaces) shown in grey.

    ~/.venvs/urbeeg/bin/python -I figures/graphics/make_insitu_assets.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "assets"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9})
SITES = [("garden", 89, 4), ("traffic island", 8, 56)]
f, a = plt.subplots(figsize=(2.6, 1.0))
for i, (name, green, built) in enumerate(SITES):
    y = 1 - i
    a.barh(y, green, color="#1baf7a", edgecolor="white", height=0.72)
    a.barh(y, built, left=green, color="#eb6834", edgecolor="white", height=0.72)
    a.barh(y, 100 - green - built, left=green + built, color="#C9CED6", edgecolor="white", height=0.72)
a.set_xlim(0, 100); a.set_ylim(-0.5, 1.5); a.axis("off")
f.savefig(OUT / "insitu_sites.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT / "insitu_sites.png")
