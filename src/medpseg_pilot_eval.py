"""Evaluation of the MEDPSeg pilot (plan v2, component H3) on the 120 exploratory patients (60 NTM / 60 TB of the v1 dev set): within-month AUC with a stratified bootstrap interval for every
MEDPSeg-derived feature, and the pre-registered decision (docs/PLAN_V2.md): H3 continues to all dev patients only if at least one of the six pre-specified summary features has an interval that excludes 0.5
AND a point estimate >= 0.62 or <= 0.38. Dev patients only; no test labels are loaded."""
import os, json
import numpy as np, pandas as pd
from dotenv import load_dotenv
import splits
from evalkit import strat_auc_ci, n_pairs
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]
PRE = ["mp_les_frac", "mp_cons_frac", "mp_ggo_frac", "mp_airway_frac", "mp_airway_periph_frac", "mp_les_upper_share"]

d = splits.dev(); pilot = set(pd.read_csv(f"{OUT}/cohort_medpseg_pilot.csv").case)
d = d[d.case.isin(pilot) & d.case.map(lambda c: os.path.exists(f"{OUT}/medpseg_feats/{c}.json"))].reset_index(drop=True)
F = pd.DataFrame([json.load(open(f"{OUT}/medpseg_feats/{c}.json")) for c in d.case]).apply(pd.to_numeric, errors="coerce")
y, mo = d.y.values, d.month.values
print(f"MEDPSeg pilot: {len(d)} patients ({int(y.sum())} NTM / {int((1 - y).sum())} TB), {n_pairs(y, mo)} within-month pairs")
print(f"QC: Dice between MEDPSeg lung and our lung mask: median {F.mp_lung_dice.median():.3f}, min {F.mp_lung_dice.min():.3f}")
rows = []
for k in F.columns:
    if F[k].std() == 0 or k == "mp_lung_dice":
        continue
    a, lo, hi = strat_auc_ci(y, F[k].fillna(F[k].median()).values, mo, 1000)
    rows.append(dict(feature=k, prespecified=k in PRE, within_month_auc=a, lo=lo, hi=hi, higher_in="NTM" if a >= .5 else "TB"))
R = pd.DataFrame(rows); R["strength"] = (R.within_month_auc - .5).abs(); R = R.sort_values("strength", ascending=False).drop(columns="strength")
print("\npre-specified summary features:"); print(R[R.prespecified].round(3).to_string(index=False))
print("\nstrongest of all features (exploratory):"); print(R.head(8).round(3).to_string(index=False))
P = R[R.prespecified]
ok = P[((P.lo > .5) | (P.hi < .5)) & ((P.within_month_auc >= .62) | (P.within_month_auc <= .38))]
print("\nDECISION (pre-registered rule):", "CONTINUE H3 on all dev patients: " + ", ".join(ok.feature) if len(ok) else "H3 DROPPED: no pre-specified feature meets the rule")
R.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "medpseg_pilot_univariate.csv"), index=False)
