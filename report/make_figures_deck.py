"""Graphs of the deck, drawn with matplotlib at the size they have on the slide (1 inch here = 1 inch there), so every font size below is the real size on the screen.
Nothing is smaller than 17 pt, so the graphs can be read from the back of the room. All numbers are read from ../results and ../output.
  fig_deck_score.png     slide 5, step 4: scores of all squares of one patient and their average (cross-validated, the network was not trained on this patient)
  fig_deck_calendar.png  slide 6: scans per month of each disease
  fig_deck_results.png   slide 7: both locked tests with 95 % intervals"""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..") + "/"; OUT = os.environ.get("OUTPUT_DIR", R + "output")
TB, NTM, NAVY, GREY, GRID = "#0b5563", "#d9480f", "#1f3864", "#b3b3b3", "#d9d9d9"
plt.rcParams.update({"font.family": "Calibri", "font.size": 18, "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
                     "axes.linewidth": 1.4, "xtick.major.width": 1.4, "ytick.major.width": 1.4, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(f"{HERE}/{name}.png", dpi=300, facecolor="white"); plt.close(fig); print("written:", name)


def score_figure(case="NTM_Case_351"):
    assert case not in set(pd.read_csv(R + "results/duplicate_scans.csv").case)
    for k in range(5):
        z = np.load(f"{OUT}/v2_img/resnet18_month_s0_p0/oof_fold{k}.npz")
        if case in z.files: p = 1 / (1 + np.exp(-z[case].astype(float)))
    n, e = np.histogram(p, 10, (0, 1)); mid = (e[:-1] + e[1:]) / 2; print(f"{case}: {len(p)} squares, average {p.mean():.3f}")
    fig, ax = plt.subplots(figsize=(2.15, 1.85)); fig.subplots_adjust(left=.04, right=.96, top=.80, bottom=.2)
    ax.bar(mid, n, width=.085, color=[TB if m < .5 else NTM for m in mid]); ax.axvline(p.mean(), color="black", lw=3.5, ymax=1.0)
    ax.text(p.mean(), n.max() * 1.1, "average", ha="center", va="bottom", fontsize=18, fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, n.max() * 1.08); ax.set_yticks([]); ax.set_xticks([]); ax.spines["left"].set_visible(False)
    ax.text(0, -n.max() * .05, "TB", ha="left", va="top", fontsize=18, fontweight="bold"); ax.text(1, -n.max() * .05, "NTM", ha="right", va="top", fontsize=18, fontweight="bold")
    save(fig, "fig_deck_score")


def calendar_figure():
    a = pd.read_csv(OUT + "/acq_headers.csv"); a["y"] = a.key.str.startswith("NTM").astype(int); g = a[a.is_GE].copy()
    g["ym"] = pd.PeriodIndex((g.year.astype(int).astype(str) + "-" + g.month.astype(int).astype(str).str.zfill(2)).values, freq="M")
    mo = pd.period_range("2014-01", "2019-12", freq="M"); c = g.groupby(["ym", "y"]).size().unstack(fill_value=0).reindex(mo, fill_value=0); assert int(c.values.sum()) == 1078
    w = (g.ym >= pd.Period("2017-11")) & (g.ym <= pd.Period("2018-12")); tb_in, ntm_in = int((w & (g.y == 0)).sum()), int((w & (g.y == 1)).sum()); tb_out, ntm_out = int((~w & (g.y == 0)).sum()), int((~w & (g.y == 1)).sum())
    print(f"inside the 14 months: {tb_in} TB, {ntm_in} NTM = {tb_in / (tb_in + ntm_in):.1%} TB; outside: {tb_out} TB, {ntm_out} NTM = {ntm_out / (tb_out + ntm_out):.1%} NTM; TB inside {tb_in / (tb_in + tb_out):.1%}")
    pos = lambda q: list(mo).index(pd.Period(q)); x = np.arange(len(mo)); i0, i1 = pos("2017-11") - .5, pos("2018-12") + .5
    fig, ax = plt.subplots(figsize=(9.0, 2.45)); fig.subplots_adjust(left=.085, right=.995, top=.985, bottom=.14)
    ax.axvspan(i0, i1, color="#ffe9a8", lw=0, zorder=0); ax.bar(x, c[1], color=NTM, width=.86, zorder=2); ax.bar(x, -c[0], color=TB, width=.86, zorder=2); ax.axhline(0, color="black", lw=1.4, zorder=3)
    ax.set_xlim(-.5, len(mo) - .5); ax.set_ylim(-92, 40); ax.set_yticks([-80, -40, 0], ["80", "40", "0"]); ax.set_ylabel("Scans per month", fontsize=17, labelpad=2)
    ax.set_xticks([pos(f"{y}-01") - .5 for y in range(2014, 2020)], []); ax.tick_params(axis="x", length=6)
    for y in range(2014, 2020): ax.text(pos(f"{y}-06") + .5, -97, str(y), ha="center", va="top", fontsize=18)
    ax.text(.6, 20, "NTM", fontsize=22, fontweight="bold", va="center"); ax.text(.6, -24, "TB", fontsize=22, fontweight="bold", va="center")
    ax.text((i0 + i1) / 2, 30, f"{tb_in / (tb_in + ntm_in):.0%} are TB", ha="center", va="center", fontsize=19, fontweight="bold")
    ax.text(i0 / 2 + 6, -58, f"Outside the yellow part:\n{ntm_out / (tb_out + ntm_out):.0%} are NTM", ha="center", va="center", fontsize=19, fontweight="bold", linespacing=1.1)
    save(fig, "fig_deck_calendar")


def results_figure():
    r = pd.read_csv(R + "results/results.csv").set_index("id"); f = pd.read_csv(R + "results/final_v2_test.csv"); f = f[f.subset == "all"].set_index("model")
    first = [tuple(r.loc[k, ["wm_auc", "wm_lo", "wm_hi"]]) for k in ("T127-clin", "T127-img", "T127-both")]; final = [tuple(f.loc[k, ["auc", "lo", "hi"]]) for k in ("clinical", "image", "clinical + image")]
    fig, ax = plt.subplots(figsize=(9.0, 3.25)); fig.subplots_adjust(left=.1, right=.995, top=.865, bottom=.115); w = .36
    ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for off, rows, col, ink, lab in ((-w / 2 - .01, first, GREY, "black", "First test (127 patients)"), (w / 2 + .01, final, NAVY, "white", "Final test (371 patients)")):
        for i, (a, lo, hi) in enumerate(rows):
            ax.bar(i + off, a - .5, bottom=.5, width=w, color=col, label=lab if i == 0 else None, zorder=2); print(lab, i, round(a, 3), round(lo, 3), round(hi, 3))
            ax.plot([i + off] * 2, [lo, hi], color="black", lw=2.6, zorder=3, solid_capstyle="butt", path_effects=[pe.withStroke(linewidth=5, foreground="white")])
            ax.text(i + off, .506, f"{a:.2f}", ha="center", va="bottom", fontsize=26, fontweight="bold", color=ink, zorder=4)
    ax.set_xticks(range(3), ["Age, sex, symptoms", "CT image", "Both together"], fontsize=21, fontweight="bold"); ax.tick_params(axis="x", length=0, pad=5)
    ax.set_xlim(-.5, 2.5); ax.set_ylim(.5, .9); ax.set_yticks([.5, .6, .7, .8, .9]); ax.set_ylabel("Same-month AUC", fontsize=19)
    ax.legend(loc="lower center", bbox_to_anchor=(.48, .97), ncol=2, frameon=False, fontsize=19, handlelength=1.1, handleheight=.9, handletextpad=.5, columnspacing=2.2, borderpad=0)
    save(fig, "fig_deck_results")


if __name__ == "__main__":
    score_figure(); calendar_figure(); results_figure()
