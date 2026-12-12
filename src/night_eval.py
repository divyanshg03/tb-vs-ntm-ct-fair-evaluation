"""Scoreboard for the selection of the plan-v2 addendum (2026-11-30). Dev out-of-fold predictions only; prints whatever is available. Usage: python night_eval.py
Stack score = z(logit clinical) + z(image), image = mean of the standardised scores of the listed image components (no fitted weights)."""
import os, sys
import numpy as np
import splits, eval_v2 as ev
from evalkit import strat_auc_ci, strat_paired_diff

d = splits.dev2(); y, mo = d.y.values, d.month.values
z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)
PROB = {"A", "K", "KG", "AG"}                                   # files that hold probabilities; *_mean files also do, the other pooled image files hold logits


def col(i):
    f = f"{ev.RES}/oof_v2/{i}.csv"
    if not os.path.exists(f): return None
    p = ev.load(i).set_index("case").reindex(d.case).p.values
    if np.isnan(p).any(): return None                             # incomplete (not all five folds yet)
    return z(ev.logit(p)) if (i in PROB or i.endswith("_mean")) else z(p)


def img(ids):
    c = [col(i) for i in ids]; return None if any(v is None for v in c) else z(np.mean(c, axis=0))


def show(name, p):
    a = strat_auc_ci(y, p, mo, 2000); print(f"  {name:34s} {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]", flush=True)


def diff(name, p, q):
    x = strat_paired_diff(y, p, q, mo, 2000); print(f"  {name:34s} {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}] p={x[3]:.3f}  {'CLEARS rule 2' if x[1] > 0 else 'does not clear rule 2'}", flush=True)


if __name__ == "__main__":
    print(f"dev: {len(d)} patients, {int(y.sum())} NTM"); A = col("A")
    print("single components"); 
    for i in ["A", "K", "KG", "C_mean", "C_top25", "J_mean", "J_top25", "M_bag", "M_inst_mean", "C1_mean", "J1_mean", "J2_mean"]:
        if col(i) is not None: show(i, col(i))
    print("clinical: K minus A")
    if col("K") is not None: diff("K - A", col("K"), A)
    print("sequential path (each line: new stack minus current stack)")
    steps = [("A+C_mean  minus A", ["C_mean"], None), ("A+C_top25 minus A+C_mean", ["C_top25"], ["C_mean"]), ("A+{C_mean,J} minus A+C_mean", ["C_mean", "J_mean"], ["C_mean"]),
             ("A+{C_top25,J} minus A+C_top25", ["C_top25", "J_mean"], ["C_top25"]), ("A+J minus A", ["J_mean"], None),
             ("A+{C_mean,J,M} minus A+{C_mean,J}", ["C_mean", "J_mean", "M_bag"], ["C_mean", "J_mean"]), ("A+{C_mean,M} minus A+C_mean", ["C_mean", "M_bag"], ["C_mean"]),
             ("A+M minus A", ["M_bag"], None), ("SUMMARY A+{C_mean,J,M} minus A", ["C_mean", "J_mean", "M_bag"], None)]
    for name, new, cur in steps:
        n = img(new); c = img(cur) if cur else None
        if n is None or (cur and c is None): continue
        show("stack A+{" + ",".join(new) + "}", A + n); diff(name, A + n, A + c if cur else A)
    print("image only, averaged"); 
    for ids in (["C_mean", "J_mean"], ["C_mean", "J_mean", "M_bag"], ["C_top25", "J_mean"]):
        if img(ids) is not None: show("image{" + ",".join(ids) + "}", img(ids))
