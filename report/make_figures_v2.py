"""Figures for the updated report and deck, built from code/results and code/output (no numbers typed by hand)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

R = "../"                                   # the report folder sits next to results/ and output/ in the repository
TEAL, ORANGE, INK, MUTED, GRID, GREY, RED = "#0b5563", "#d9480f", "#000000", "#5b6b73", "#e3e8ea", "#9aa7ad", "#d62828"
TXT = "#000000"                             # all text in the figures is black

# ------------------------------------------------------------------ data
acq = pd.read_csv(R + "output/acq_headers.csv"); acq["y"] = acq.key.str.startswith("NTM").astype(int)
ge = acq[acq.is_GE].copy(); ge["ym"] = pd.PeriodIndex((ge.year.astype(int).astype(str) + "-" + ge.month.astype(int).astype(str).str.zfill(2)).values, freq="M")
months = pd.period_range("2014-04", "2019-04", freq="M")
cnt = ge.groupby(["ym", "y"]).size().unstack(fill_value=0).reindex(months, fill_value=0).rename(columns={0: "TB", 1: "NTM"})
win = (ge.ym >= pd.Period("2017-11")) & (ge.ym <= pd.Period("2018-12"))
tb_in = int(((ge.y == 0) & win).sum()); tb_all = int((ge.y == 0).sum()); ntm_in = int(((ge.y == 1) & win).sum()); ntm_all = int((ge.y == 1).sum())
print(f"TB in Nov2017-Dec2018 window: {tb_in}/{tb_all} = {tb_in/tb_all:.0%};  NTM in window: {ntm_in}/{ntm_all} = {ntm_in/ntm_all:.0%}")
res = pd.read_csv(R + "results/results.csv").set_index("id")

# ------------------------------------------------------------------ panel A: calendar
def calendar(ax, small=False):
    x = np.arange(len(months))
    ax.bar(x, cnt.NTM.values, color=ORANGE, width=.8, label="NTM"); ax.bar(x, -cnt.TB.values, color=TEAL, width=.8, label="TB")
    i0, i1 = list(months).index(pd.Period("2017-11")), list(months).index(pd.Period("2018-12"))
    ax.axvspan(i0 - .5, i1 + .5, color="#f2c94c", alpha=.18, lw=0)
    ax.axhline(0, color=INK, lw=.6)
    ticks = [i for i, m in enumerate(months) if m.month == 1]
    ax.set_xticks(ticks); ax.set_xticklabels([str(months[i].year) for i in ticks], fontsize=7 if small else 11, color=TXT)
    yt = np.arange(-80, 81, 40); ax.set_yticks(yt); ax.set_yticklabels([str(abs(v)) for v in yt], fontsize=7 if small else 11, color=TXT)
    ax.set_ylim(-95, 28); ax.tick_params(length=0)
    ax.set_xlabel("Month of the scan (GE scanner)", fontsize=7.5 if small else 12, color=INK, labelpad=3)
    ax.set_ylabel("Patients per month", fontsize=7.5 if small else 12, color=INK, labelpad=3)
    for s in ax.spines.values(): s.set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=.5); ax.set_axisbelow(True)
    ax.text((i0 + i1) / 2, 17 if small else 18, f"{tb_in/tb_all:.0%} of TB scans", ha="center", fontsize=7 if small else 12, color=TXT, fontweight="bold")
    ax.text(3, 22, "NTM (up)", fontsize=7 if small else 12, color=TXT, fontweight="bold"); ax.text(3, -88, "TB (down)", fontsize=7 if small else 12, color=TXT, fontweight="bold")

# ------------------------------------------------------------------ panel B: pooled vs within-month
rows = [("G486-acq", "Date and scan settings\nonly (no image at all)"), ("G486-img", "Image program"), ("G486-clin", "Age, sex, symptoms"),
        ("G486-both", "Image + age, sex,\nsymptoms"), ("P324-d121", "Earlier mixed-scanner\nimage program (best)")]
def dumbbell(ax, small=False, plain=False):
    ys = np.arange(len(rows))[::-1]
    for yy, (rid, lab) in zip(ys, rows):
        r = res.loc[rid]; ax.plot([r.wm_auc, r.auc], [yy, yy], color=GRID, lw=3 if small else 4, zorder=1, solid_capstyle="round")
        ax.plot([r.wm_lo, r.wm_hi], [yy, yy], color=TEAL, lw=1.3 if small else 1.8, zorder=2, alpha=.9)
        ax.scatter(r.auc, yy, s=34 if small else 90, color=GREY, zorder=3, edgecolor="white", linewidth=1)
        ax.scatter(r.wm_auc, yy, s=40 if small else 100, color=TEAL, zorder=4, edgecolor="white", linewidth=1)
        ax.text(max(r.auc, r.wm_hi) + .012, yy, f"{r.auc:.2f}", va="center", ha="left", fontsize=7 if small else 12, color=TXT)
        ax.text(r.wm_auc, yy + .33, f"{r.wm_auc:.2f}", va="bottom", ha="center", fontsize=7 if small else 12, color=TXT, fontweight="bold")
    ax.axvline(.5, color=INK, lw=.8, ls=(0, (3, 3))); ax.text(.505, -.52, "coin flip", fontsize=6.5 if small else 11, color=INK, va="bottom")
    ax.set_yticks(ys); ax.set_yticklabels([l for _, l in rows], fontsize=7 if small else 12, color=INK)
    ax.set_xlim(.45, .92); ax.set_ylim(-.6, len(rows) - .1); ax.set_xticks([.5, .6, .7, .8, .9]); ax.tick_params(length=0); ax.tick_params(axis="x", labelsize=7 if small else 11, colors=TXT)
    ax.set_xlabel("Score (0.5 = coin flip, 1.0 = perfect)" if plain else "AUC (0.5 = coin flip, 1.0 = perfect)", fontsize=7.5 if small else 12, color=INK, labelpad=3)
    for s in ax.spines.values(): s.set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=.5); ax.set_axisbelow(True)
    h = [Line2D([], [], marker="o", color="w", markerfacecolor=GREY, markersize=6 if small else 10, label="date allowed to help"),
         Line2D([], [], marker="o", color="w", markerfacecolor=TEAL, markersize=6 if small else 10, label="fair test (same-month patients only)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.42, -0.2 if small else -0.17), ncol=2, fontsize=6.3 if small else 11, frameon=False, handletextpad=.1, columnspacing=1.0)

# report: one wide two-panel figure
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=300, gridspec_kw=dict(width_ratios=[1, 1.12], wspace=1.0), facecolor="white")
calendar(a, True); dumbbell(b, True); a.set_title("A. The two diseases were scanned at different times", fontsize=7.8, color=INK, fontweight="bold", loc="left")
b.set_title("B. Scores drop once the date cannot help", fontsize=7.8, color=INK, fontweight="bold", loc="left")
fig.savefig("fig_report_main.png", facecolor="white", bbox_inches="tight", pad_inches=.04); plt.close(fig)

# older deck figure (the graphs of the current deck are drawn by make_figures_deck.py)
fig, b = plt.subplots(figsize=(8.6, 4.2), dpi=250, facecolor="white"); dumbbell(b, plain=True)
fig.savefig("fig_deck_fair.png", facecolor="white", bbox_inches="tight", pad_inches=.05); plt.close(fig)

# slide 3: one dot per patient, real GE-scanner image scores, wrong answers in red
o = pd.read_csv(R + "results/oof/G486-img.csv"); wrong = (o.p > .5) != (o.y == 1)
print(f"G486 image program: {wrong.sum()} of {len(o)} patients on the wrong side of 0.5 (TB wrong {int(wrong[o.y==0].sum())}/{int((o.y==0).sum())}, NTM wrong {int(wrong[o.y==1].sum())}/{int((o.y==1).sum())})")
fig, ax = plt.subplots(figsize=(3.7, 3.3), dpi=300, facecolor="white"); r = np.random.default_rng(0); xj = np.where(o.y == 1, 1, 0) + r.uniform(-.26, .26, len(o))
ax.scatter(xj[~wrong], o.p[~wrong], s=7, color=TEAL, alpha=.75, edgecolor="none"); ax.scatter(xj[wrong], o.p[wrong], s=9, color=RED, alpha=.95, edgecolor="none", zorder=3)
ax.axhline(.5, color=MUTED, lw=.8, ls=(0, (3, 2))); ax.set_xlim(-.55, 1.55); ax.set_ylim(0, 1)
ax.set_xticks([0, 1]); ax.set_xticklabels(["TB", "NTM"], fontsize=10, color=INK, fontweight="bold"); ax.set_yticks([0, .5, 1]); ax.set_yticklabels(["0", "0.5", "1"], fontsize=9, color=TXT); ax.tick_params(length=0)
ax.set_xlabel("Patient's real disease", fontsize=9.5, color=INK, labelpad=3); ax.set_ylabel("Score from the program\n0 = looks like TB, 1 = looks like NTM", fontsize=8, color=INK, labelpad=3)
ax.set_title(f"Each dot = one patient (red = wrong answer: {wrong.sum()} of {len(o)})", fontsize=8.6, color=INK, fontweight="bold", pad=6)
for s in ax.spines.values(): s.set_visible(False)
fig.savefig("img_step4_v4.png", facecolor="white", bbox_inches="tight", pad_inches=.04); plt.close(fig)
print("figures written")

# ------------------------------------------------------------------ report figure 2: every image variant, fair score with interval
var = [("G486-img", "GE 486: ResNet-18, all lung tiles"), ("G486-les", "GE 486: ResNet-18, automatic lesion tiles"), ("P324-r18", "Mixed 324: ResNet-18, classical lung outline"),
       ("P324-r18ts", "Mixed 324: ResNet-18, TotalSegmentator outline"), ("P324-d121", "Mixed 324: DenseNet-121"), ("P324-cnn", "Mixed 324: custom CNN from scratch")]
ref = [("G486-clin", "Reference: age, sex, symptoms (GE 486)"), ("G486-both", "Reference: image + age, sex, symptoms")]
fig, ax = plt.subplots(figsize=(7.0, 2.35), dpi=300, facecolor="white")
allr = var + ref; ys = np.arange(len(allr))[::-1]
for yy, (rid, lab) in zip(ys, allr):
    r = res.loc[rid]; col = TEAL if (rid, lab) in var else ORANGE
    ax.plot([r.wm_lo, r.wm_hi], [yy, yy], color=col, lw=1.8, alpha=.85, solid_capstyle="round"); ax.scatter(r.wm_auc, yy, s=46, color=col, zorder=3, edgecolor="white", linewidth=1)
    ax.text(.84, yy, f"{r.wm_auc:.2f}", va="center", ha="right", fontsize=7.5, color=TXT, fontweight="bold")
ax.axvline(.5, color=INK, lw=.8, ls=(0, (3, 3))); ax.text(.503, -.62, "coin flip", fontsize=6.8, color=INK, va="bottom")
ax.axhspan(len(ref) - .5 - 1 + 0.0, len(ref) - .5 - 1 + 0.0, color="w")
ax.set_yticks(ys); ax.set_yticklabels([l for _, l in allr], fontsize=7.2, color=INK); ax.set_xlim(.45, .86); ax.set_ylim(-.7, len(allr) - .4)
ax.set_xticks([.5, .6, .7, .8]); ax.tick_params(length=0); ax.tick_params(axis="x", labelsize=7.2, colors=TXT)
ax.set_xlabel("Within-month AUC with 95% interval (same-month patients only)", fontsize=7.6, color=INK, labelpad=3)
for s in ax.spines.values(): s.set_visible(False)
ax.xaxis.grid(True, color=GRID, lw=.5); ax.set_axisbelow(True)
fig.savefig("fig_report_variants.png", facecolor="white", bbox_inches="tight", pad_inches=.04); plt.close(fig)
print("variants figure written")

# ------------------------------------------------------------------ round 2 (split v2, 671 development patients): every new program and ensemble, fair score with interval
import os, sys
sys.path.insert(0, os.path.abspath(R + "src"))
import splits, eval_v2 as ev, final_eval_v2 as fe
from evalkit import strat_auc_ci
from sklearn.metrics import roc_auc_score
d2 = splits.dev2(); y2, mo2, cs = d2.y.values, d2.month.values, d2.case.values
zs = lambda v: (v - v.mean()) / v.std()
oofp = lambda i: ev.load(i).set_index("case").reindex(cs).p.values
A2 = zs(ev.logit(oofp("A"))); C2 = zs(ev.logit(oofp("C_mean"))); J2 = zs(ev.logit(oofp("J_mean"))); M2 = zs(oofp("M_bag"))
C2s = np.mean([fe.oof_scores(t, cs, "mean") for t in ("resnet18_month_s0_p0", "resnet18_month_s1_p0")], axis=0)
rows2 = [("Age, sex, 12 symptoms", A2, MUTED), ("Square program (ResNet-18)", C2, TEAL), ("Slice program (new: whole slice)", J2, TEAL), ("Attention program (new)", M2, TEAL),
         ("Boosting: XGBoost on all scores", oofp("SX"), GREY), ("Boosting chain: regression, forest, CatBoost", oofp("BX"), GREY),
         ("Symptoms + all three image programs", A2 + zs(np.mean([C2, J2, M2], axis=0)), GREY), ("Chosen: symptoms + square program", A2 + zs(C2s), ORANGE)]
st2 = [(lab, *strat_auc_ci(y2, p, mo2, 2000), col) for lab, p, col in rows2]
for lab, a, lo, hi, _ in st2: print(f"round 2 dev  {lab:46s} {a:.3f} [{lo:.3f}, {hi:.3f}]")
tst = pd.read_csv(R + "results/final_v2/test_scores.csv")
for k in ("clinical", "image", "clinical + image"): print(f"round 2 test pooled AUC {k:18s} {roc_auc_score(tst.y, tst[k]):.3f}")


def round2(ax, small=False):
    ys = np.arange(len(st2))[::-1]; chosen = st2[-1][1]
    ax.axvline(chosen, color=ORANGE, lw=.8, ls=(0, (1, 2)), zorder=0)
    for yy, (lab, a, lo, hi, col) in zip(ys, st2):
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.8 if small else 2.6, alpha=.9, solid_capstyle="round")
        ax.scatter(a, yy, s=46 if small else 110, color=col, zorder=3, edgecolor="white", linewidth=1)
        ax.text(.852, yy, f"{a:.3f}", va="center", ha="right", fontsize=7.5 if small else 12, color=TXT, fontweight="bold")
    ax.axvline(.5, color=INK, lw=.8, ls=(0, (3, 3))); ax.text(.503, -.62, "coin flip", fontsize=6.8 if small else 11, color=INK, va="bottom")
    ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in st2], fontsize=7.2 if small else 12, color=INK)
    for t, s in zip(ax.get_yticklabels(), st2):
        if s[4] == ORANGE: t.set_fontweight("bold")
    ax.set_xlim(.45, .855); ax.set_ylim(-.7, len(st2) - .4); ax.set_xticks([.5, .6, .7, .8]); ax.tick_params(length=0); ax.tick_params(axis="x", labelsize=7.2 if small else 11, colors=TXT)
    ax.set_xlabel("Fair score (within-month AUC) with 95% interval" if small else "Fair score (0.5 = coin flip, 1.0 = perfect), with 95% range", fontsize=7.6 if small else 12, color=INK, labelpad=3)
    for s in ax.spines.values(): s.set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=.5); ax.set_axisbelow(True)


fig, ax = plt.subplots(figsize=(7.0, 2.35), dpi=300, facecolor="white"); round2(ax, True)
fig.savefig("fig_report_round2.png", facecolor="white", bbox_inches="tight", pad_inches=.04); plt.close(fig)
fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=250, facecolor="white"); round2(ax)
fig.savefig("fig_deck_round2.png", facecolor="white", bbox_inches="tight", pad_inches=.05); plt.close(fig)
print("round 2 figures written")
