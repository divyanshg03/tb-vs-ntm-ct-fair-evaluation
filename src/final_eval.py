"""FINAL evaluation on the locked temporal test (127 patients, months >= 2018-09). Run it ONCE, at the very end:
    ALLOW_LOCKED_TEST=1 python final_eval.py            the real thing (writes results/final_test.csv, final_test_differences.csv, results/final/*.csv)
    python final_eval.py --dry-run                      plumbing check on DEV only: 'test' = dev fold 0 of partition fold_s0, training on the other dev folds;
                                                        the locked test is never loaded and nothing is written to results/final_test*.csv
Pre-specified models (settings fixed on dev; nothing here is tuned on the test):
  clinical        logistic regression (C=0.3, balanced) on age, sex and the 12 symptom flags
  image           ResNet-18 patient score from final_image.py (trained on dev only)
  lobe            logistic regression (C=0.3) on the 12 pre-specified lobe features (lobe_eval.SMALL)           [only if lobe features exist for the test patients]
  clinical+image  logistic regression (C=0.3) on clinical features + logit(image score); training rows use the dev OUT-OF-FOLD image scores
  clinical+lobe   logistic regression (C=0.2) on clinical + 12 lobe features
  clinical+lobe+image
Metric: within-month AUC with a stratified bootstrap interval (evalkit); paired differences (stratified bootstrap) against clinical. Pooled AUC is printed only as
a reminder of how much the calendar inflates it."""
import os, sys, ast, json, warnings
import numpy as np, pandas as pd
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evalkit import strat_auc_ci, strat_paired_diff, n_pairs
from patient_index import load_clinical, SYM
import splits
warnings.filterwarnings("ignore")
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]; RES = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(f"{RES}/final", exist_ok=True)
DRY = "--dry-run" in sys.argv
pd.set_option("display.width", 200)

# the 12 pre-specified lobe features, read from lobe_eval.py so the two scripts cannot drift apart
SMALL = next(ast.literal_eval(n.value) for n in ast.parse(open(os.path.join(os.path.dirname(__file__), "lobe_eval.py"), encoding="utf-8").read()).body
             if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SMALL")
assert len(SMALL) == 12


def lobe_table(cases):
    rows = []
    for c in cases:
        f = f"{OUT}/lobe_feats/{c}.json"
        rows.append(json.load(open(f)) if os.path.exists(f) else {})
    F = pd.DataFrame(rows)
    return F.reindex(columns=SMALL).apply(pd.to_numeric, errors="coerce")


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


dev = splits.dev()
if DRY:
    te = dev[dev["fold_s0"] == 0].reset_index(drop=True); tr = dev[dev["fold_s0"] != 0].reset_index(drop=True)
    print(f"DRY RUN on dev only: train {len(tr)} / 'test' {len(te)} (dev fold 0); the locked test is not loaded")
else:
    tr = dev; te = splits.locked_test().reset_index(drop=True)          # raises PermissionError unless ALLOW_LOCKED_TEST=1
    print(f"FINAL: train on all {len(tr)} dev patients, evaluate on {len(te)} locked-test patients (NTM {int(te.y.sum())} / TB {int((1-te.y).sum())}), "
          f"{n_pairs(te.y.values, te.month.values)} within-month pairs")

clin = load_clinical().set_index("case")
def C(d):
    return clin.reindex(d.case)[["Age", "male"] + SYM].reset_index(drop=True)
Ctr, Cte = C(tr), C(te); med = Ctr.median(); Ctr, Cte = Ctr.fillna(med), Cte.fillna(med)

# image scores: out-of-fold for dev rows, final-model scores for test rows
oof = pd.read_csv(f"{RES}/oof/DEV-image-resnet18.csv").set_index("case")["p"]
Itr = logit(oof.reindex(tr.case).values)
if DRY:
    Ite = logit(oof.reindex(te.case).values)
else:
    Ite = logit(pd.read_csv(f"{RES}/final/image_resnet18_test.csv").set_index("case")["p"].reindex(te.case).values)
Ptr, Pte = (Ctr.assign(image=Itr), Cte.assign(image=Ite))

# lobe features (training medians for imputation)
Ltr = lobe_table(tr.case); Lte = lobe_table(te.case)
have_lobe = Lte.notna().all(axis=1).mean() > 0.99 and Ltr.notna().all(axis=1).mean() > 0.9
if have_lobe:
    lm = Ltr.median(); Ltr, Lte = Ltr.fillna(lm), Lte.fillna(lm)
else:
    print("lobe features are not available for all test patients: lobe models are skipped")


def lr(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000))


def fit_predict(Xtr, Xte, c):
    return lr(c).fit(Xtr.reset_index(drop=True), tr.y.values).predict_proba(Xte.reset_index(drop=True))[:, 1]


S = {"clinical": fit_predict(Ctr, Cte, 0.3), "image": 1 / (1 + np.exp(-Ite)), "clinical+image": fit_predict(Ptr, Pte, 0.3)}
if have_lobe:
    S["lobe (12 features)"] = fit_predict(Ltr, Lte, 0.3)
    S["clinical+lobe"] = fit_predict(pd.concat([Ctr, Ltr], axis=1), pd.concat([Cte, Lte], axis=1), 0.2)
    S["clinical+lobe+image"] = fit_predict(pd.concat([Ptr, Ltr], axis=1), pd.concat([Pte, Lte], axis=1), 0.2)

y, mo = te.y.values, te.month.values
rows = []
for k, p in S.items():
    a, lo, hi = strat_auc_ci(y, p, mo, 2000)
    rows.append(dict(model=k, within_month_auc=a, lo=lo, hi=hi, pooled_auc=roc_auc_score(y, p), n=len(y), pairs=n_pairs(y, mo)))
    pd.DataFrame({"case": te.case, "y": y, "month": mo, "p": p}).to_csv(f"{RES}/final/{'dry_' if DRY else ''}{k.replace(' ', '_').replace('+', '_plus_').replace('(', '').replace(')', '')}_scores.csv", index=False)
R = pd.DataFrame(rows)
print("\nwithin-month AUC (95 % interval); pooled AUC shown only to illustrate calendar inflation"); print(R.round(3).to_string(index=False))
pairs = [("image", "clinical"), ("clinical+image", "clinical")] + ([("lobe (12 features)", "clinical"), ("clinical+lobe", "clinical"), ("clinical+lobe+image", "clinical+image")] if have_lobe else [])
D = []
for a_, b_ in pairs:
    d, lo, hi, pv = strat_paired_diff(y, S[a_], S[b_], mo, 2000, seed=1); D.append(dict(a=a_, b=b_, diff=d, lo=lo, hi=hi, p=pv))
    print(f"  {a_}  minus  {b_}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  p={pv:.3f}")
if not DRY:
    R.to_csv(f"{RES}/final_test.csv", index=False); pd.DataFrame(D).to_csv(f"{RES}/final_test_differences.csv", index=False)
    print("\nwritten: results/final_test.csv, results/final_test_differences.csv. This was the single use of the locked test.")
