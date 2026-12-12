"""Density picture of "Final Presentation.pptx" (slide 3): one CT slice of a development TB patient with the mean density of two squares.
CT number to density: rho = 1000 + HU in kg/m3 (air 0, water 1000), a good approximation for lung and soft tissue.
Writes fig_deck_density.png, drawn at its size on the slide, so the font sizes are the real ones. CPU only."""
import os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/../src")
from zip_load import case_index, load_case_zip

CASE, SLICE = "TB/TB_625", 124                                    # same example slice as in the report
N, AIR, SOLID = 26, (150, 135), (365, 285)                        # side of the squares in pixels; left top corners (x, y)
X0, X1, Y0, Y1 = 84, 424, 96, 362                                 # part of the slice that is shown
AMBER, RUST = "#f2c94c", "#ff7a50"
plt.rcParams.update({"font.family": "Calibri", "text.color": "black"})

zp = os.environ.get("ARCHIVE_ZIP") or HERE + "/../../archive.zip"
vol, sp = load_case_zip(zp, case_index(zp)[CASE]); rho = vol[SLICE].astype(float) + 1000
val = {k: rho[y:y + N, x:x + N].mean() for k, (x, y) in {"air": AIR, "solid": SOLID}.items()}
print({k: round(v) for k, v in val.items()}, "kg/m3 | square side", round(N * sp[1], 1), "mm")

W, H = 7.8, 4.7; ih = 4.62; iw = ih * (X1 - X0) / (Y1 - Y0)
fig = plt.figure(figsize=(W, H)); a = fig.add_axes([0, (H - ih) / 2 / H, iw / W, ih / H])
im = a.imshow(rho, cmap="gray", vmin=0, vmax=1400); a.set_xlim(X0, X1); a.set_ylim(Y1, Y0); a.axis("off")
for (x, y), c in ((AIR, AMBER), (SOLID, RUST)): a.add_patch(Rectangle((x, y), N, N, fill=False, ec=c, lw=4))
lab = dict(fontsize=19, fontweight="bold", va="center", linespacing=1.1, bbox=dict(boxstyle="round,pad=.25", fc="black", ec="none", alpha=.88))
a.text(AIR[0] + N + 7, AIR[1] + N / 2, f"Lung with air\nabout {round(val['air'], -2):,.0f}", color=AMBER, ha="left", **lab)
a.plot([262, SOLID[0]], [232, SOLID[1]], color=RUST, lw=3)        # from the label (over the heart, where it hides no lung) to the square
a.text(262, 222, f"Diseased patch\nabout {round(val['solid'], -2):,.0f}", color=RUST, ha="center", zorder=5, **lab)

b = fig.add_axes([(iw + .14) / W, .5 / H, .3 / W, (H - 1.12) / H]); b.imshow(np.linspace(1400, 0, 256)[:, None], cmap="gray", aspect="auto", extent=[0, 1, 0, 1400], vmin=0, vmax=1400)
b.set_xticks([]); b.yaxis.tick_right(); b.set_yticks([0, 1000], ["0\nair", "1,000\nwater"], fontsize=18); b.tick_params(length=5, width=1.2)
fig.text((iw + .14) / W, 1 - .28 / H, "Density, kg/m³", fontsize=18, fontweight="bold", ha="left", va="center")
fig.savefig(HERE + "/fig_deck_density.png", dpi=250, facecolor="white"); print("written fig_deck_density.png")
