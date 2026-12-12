"""Example images for the deck, rebuilt from the saved 64x64 lung tiles (output/patches_grid_ts2):
fig_deck_training.png  one TB and one NTM development patient: a lung slice rebuilt from its tiles + six of its tiles
fig_deck_testcases.png four of the 371 test patients with their final score (rank of the clinical + image score among the 371)
Cases were picked by eye from contact sheets for visible disease; the 10 test patients whose scan is stored twice are excluded."""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") + "/"
OUT = os.environ.get("OUTPUT_DIR", R + "output")
plt.rcParams.update({"font.family": "Calibri", "text.color": "black", "font.size": 13})


def load(case):
    z = np.load(f"{OUT}/patches_grid_ts2/{case}.npz")
    return z["patches"], z["slice_idx"], z["tile_rc"].astype(int)


def rebuild(P, zi, rc, s, pad=16):
    """lung slice rebuilt from its tiles, cropped to the tiles' bounding box (+16 px of margin)"""
    n = max(int(rc.max()) + 1, 8)
    c = np.zeros((n * 64, n * 64), np.uint8)
    r = rc[zi == s]
    for p, (a, b) in zip(P[zi == s], r):
        c[a * 64:(a + 1) * 64, b * 64:(b + 1) * 64] = p
    c = np.pad(c, pad)
    c = c[r[:, 0].min() * 64:(r[:, 0].max() + 1) * 64 + 2 * pad, r[:, 1].min() * 64:(r[:, 1].max() + 1) * 64 + 2 * pad]
    # pad with black to a common 4:3 shape so all panels line up
    h, w = c.shape
    if w / h < 4 / 3:
        d = int(round(h * 4 / 3)) - w; c = np.pad(c, ((0, 0), (d // 2, d - d // 2)))
    else:
        d = int(round(w * 3 / 4)) - h; c = np.pad(c, ((d // 2, d - d // 2), (0, 0)))
    return c


def tiles(P, zi, s, k=6):
    T = P[zi == s]
    order = np.argsort([-t.std() for t in T])[:3 * k:3]  # high-structure tiles, spread out
    return T[order]


def panel(fig, W, H, x, y, w, h, img):
    """image at a fixed place, in inches from the top left corner"""
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H]); ax.imshow(img, cmap="gray", vmin=0, vmax=255, aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
    for q in ax.spines.values(): q.set_visible(False)


def training_figure():
    """drawn at its size on the slide, so the font sizes are the real ones"""
    cases = [("TB_TB_625", 124, "TB"), ("NTM_Case_351", 149, "NTM")]; W, H = 6.2, 3.95
    fig = plt.figure(figsize=(W, H)); t = lambda x, y, q, **k: fig.text(x / W, 1 - y / H, q, ha="center", va="center", **k)
    t(1.62, .19, "Lung crop", fontsize=20, fontweight="bold"); t(4.65, .19, "Training squares", fontsize=20, fontweight="bold")
    for i, (case, s, lab) in enumerate(cases):
        P, zi, rc = load(case); y = .42 + i * 1.79
        t(.19, y + .86, lab, fontsize=22, fontweight="bold", rotation=90); panel(fig, W, H, .45, y, 2.3, 1.72, rebuild(P, zi, rc, s))
        for j, q in enumerate(tiles(P, zi, s)): panel(fig, W, H, 3.33 + (j % 3) * .89, y + (j // 3) * .88, .84, .84, q)
    fig.savefig(R + "report/fig_deck_training.png", dpi=300, facecolor="white")


def test_figure():
    sc = pd.read_csv(R + "results/final_v2/test_scores.csv")
    sc["score"] = (sc["clinical + image"].rank(pct=True) * 100).round().astype(int)
    S = sc.set_index("case")["score"]
    cases = [("NTM_Case_062", 101, "NTM patient", "right"), ("TB_TB_823", 165, "TB patient", "right"),
             ("NTM_Case_066", 103, "NTM patient", "missed"), ("TB_TB_329", 74, "TB patient", "false alarm")]
    W, H = 9.0, 2.72; fig = plt.figure(figsize=(W, H))
    for i, (case, s, lab, verdict) in enumerate(cases):
        P, zi, rc = load(case); x = i * 2.28; t = lambda y, q, **k: fig.text((x + 1.08) / W, 1 - y / H, q, ha="center", va="center", **k)
        t(.19, lab, fontsize=21, fontweight="bold"); panel(fig, W, H, x, .4, 2.16, 1.62, rebuild(P, zi, rc, s))
        t(2.22, f"NTM score {S[case]}", fontsize=20); t(2.53, verdict, fontsize=20, fontweight="bold")
    fig.savefig(R + "report/fig_deck_testcases.png", dpi=300, facecolor="white")
    print(S[[c[0] for c in cases]].to_dict())


if __name__ == "__main__":
    training_figure()
    test_figure()
