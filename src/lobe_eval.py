"""Do per-lobe CT features carry real signal, once the calendar is controlled? DEV patients only (splits.dev()); the locked test is never loaded here.
Pre-specified feature set SMALL (12 features, fixed BEFORE looking at any lobe result); the remaining features are explored with a stronger penalty and
reported as exploratory. Metric: within-month AUC with bootstrap interval (evalkit); paired differences against the clinical-only model.
Run again whenever more patients have been processed by lobe_pass.py (uses whatever is finished). Outputs: results/lobe_univariate.csv, results/lobe_models.csv"""
import os, json, warnings
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evalkit import strat_auc, strat_auc_ci, strat_paired_diff, n_pairs
from patient_index import load_clinical, SYM
import splits
warnings.filterwarnings("ignore")
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]; RES = os.environ.get("RESULTS_DIR") or os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(f"{RES}/oof", exist_ok=True)  # RESULTS_DIR only for tests
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 120)

SMALL = ["LUL_share_abn", "LLL_share_abn", "RUL_share_abn", "RML_share_abn", "RLL_share_abn", "upper_share_abn", "RML_ling_vs_apical_abn",
         "lung_frac_abn", "lung_frac_cons", "lung_frac_ggo", "lung_frac_emph", "lung_vol_ml"]

dev = splits.dev()
have = [c for c in dev.case if os.path.exists(f"{OUT}/lobe_feats/{c}.json")]
d = dev[dev.case.isin(have)].reset_index(drop=True)
F = pd.DataFrame([json.load(open(f"{OUT}/lobe_feats/{c}.json")) for c in d.case])
F = F[[c for c in F.columns if not isinstance(F[c].iloc[0], list)]].apply(pd.to_numeric, errors="coerce")
F = F.fillna(F.median())
y, st = d.y.values, d.month.values
print(f"dev patients with lobe features: {len(d)} of {len(dev)} (NTM {int(y.sum())} / TB {int((1-y).sum())}); {n_pairs(y, st)} within-month pairs")
if len(d) < 60 or y.sum() < 15:
    raise SystemExit("too few processed patients for a meaningful evaluation; run again later")
clin = d[["case"]].merge(load_clinical(), on="case", how="left")
C = clin[["Age", "male"] + SYM].copy(); C = C.fillna(C.median())
ALL = [c for c in F.columns if c not in SMALL and F[c].std() > 0]

# ---- univariate: does any single lobe feature separate NTM from TB within the same month? ------------------------------------------------------
rows = []
for c in SMALL + ALL:
    if F[c].std() == 0:
        continue
    a, lo, hi = strat_auc_ci(y, F[c].values, st, 500)
    rows.append(dict(feature=c, prespecified=c in SMALL, within_month_auc=a, lo=lo, hi=hi, higher_in="NTM" if a >= .5 else "TB", sig=(lo > .5) or (hi < .5)))
U = pd.DataFrame(rows); U["strength"] = (U.within_month_auc - .5).abs(); U = U.sort_values("strength", ascending=False).drop(columns="strength")
U.to_csv(f"{RES}/lobe_univariate.csv", index=False)
print("\nstrongest single features (within-month AUC; pre-specified ones marked; 'sig' = interval excludes 0.5, but ~70 features were tried):")
print(U.head(12).round(3).to_string(index=False))
print("\npre-specified location features:")
print(U[U.prespecified].set_index("feature").loc[[c for c in SMALL if c in set(U.feature)], ["within_month_auc", "lo", "hi", "higher_in"]].round(3).to_string())


# ---- models: repeated 5-fold on dev (five partitions), OOF predictions averaged over partitions ------------------------------------------------
def lr(c):
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000))


def oof(make, X):
    X = X.reset_index(drop=True); P = []
    for s in range(5):
        f = d[f"fold_s{s}"].values; p = np.zeros(len(d))
        for k in range(5):
            tr, te = f != k, f == k
            p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        P.append(p)
    return np.mean(P, axis=0)


sets = {"clinical (age, sex, 12 symptoms)": (C, lr(0.3)), "lobe features, 12 pre-specified": (F[SMALL], lr(0.3)),
        "lobe features, all (exploratory)": (F[ALL + SMALL], lr(0.02)), "clinical + 12 lobe features": (pd.concat([C, F[SMALL]], axis=1), lr(0.2)),
        "clinical + all lobe features (exploratory)": (pd.concat([C, F[ALL + SMALL]], axis=1), lr(0.02))}
P = {k: oof(m, X) for k, (X, m) in sets.items()}
rows = []
for k, p in P.items():
    a, lo, hi = strat_auc_ci(y, p, st, 1000); rows.append(dict(model=k, within_month_auc=a, lo=lo, hi=hi))
    pd.DataFrame({"case": d.case, "y": y, "month": st, "p": p}).to_csv(f"{RES}/oof/DEV-lobe-{len(rows)}.csv", index=False)
M = pd.DataFrame(rows); print("\nmodels (dev, repeated 5-fold, within-month AUC):"); print(M.round(3).to_string(index=False))
diffs = []
for a_, b_ in (("clinical + 12 lobe features", "clinical (age, sex, 12 symptoms)"), ("clinical + all lobe features (exploratory)", "clinical (age, sex, 12 symptoms)"),
               ("lobe features, 12 pre-specified", "clinical (age, sex, 12 symptoms)")):
    x = strat_paired_diff(y, P[a_], P[b_], st, 1000); diffs.append(dict(a=a_, b=b_, diff=x[0], lo=x[1], hi=x[2], p=x[3]))
    print(f"  {a_}  minus  {b_}: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]  p={x[3]:.3f}")
M.to_csv(f"{RES}/lobe_models.csv", index=False); pd.DataFrame(diffs).to_csv(f"{RES}/lobe_differences.csv", index=False)
print("\nreading guide: a lobe feature set helps only if 'clinical + 12 lobe features minus clinical' has an interval above 0.")
