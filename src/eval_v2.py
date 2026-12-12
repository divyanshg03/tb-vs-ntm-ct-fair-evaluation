"""Plan v2 harness (docs/PLAN_V2.md): out-of-fold predictions of the tabular / embedding components on the DEV patients (splits.dev2()), five stratified 5-fold partitions
(fold_s0..fold_s4, identical for every model), month-matched sample weights, regularisation chosen by an inner cross-validation inside the training folds only, and paired
within-month comparisons (evalkit). The test patients are never loaded here.
Components:  A clinical (age, sex, 12 symptoms)   E CT-FM embeddings (global + 5 lobes)   F Merlin embeddings   G CT-derived features (body habitus + per-lobe disease features)
             H neural-net lesion marks (seg_extra.py: nodules, effusion, airway / vessel volumes)
Usage:  python eval_v2.py A|E|F|G ...            -> results/oof_v2/<id>.csv (case, y, month, p) and one line with the within-month AUC
        python eval_v2.py compare X Y            -> paired difference X - Y (within-month AUC, 95 % stratified bootstrap interval)
        python eval_v2.py stack A E G ...        -> equal-weight average of the standardised logits of the listed components, scored the same way (no fitting)
Image-model OOF files (case, p) can be dropped into results/oof_v2/ and compared the same way."""
import os, sys, json, warnings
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
OUT = os.environ["OUTPUT_DIR"]; RES = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(f"{RES}/oof_v2", exist_ok=True)


def month_weights(y, month):
    """w = n_month / (2 n_(class, month)): inside every month both classes carry the same total weight, so the date cannot predict the label in training."""
    df = pd.DataFrame({"y": y, "m": month}); n_m = df.groupby("m").y.transform("size"); n_cm = df.groupby(["m", "y"]).y.transform("size")
    return (n_m / (2.0 * n_cm)).values


def features(comp, d):
    cases = d.case.values
    if comp == "A":
        c = load_clinical().set_index("case").reindex(cases); X = c[["Age", "male"] + SYM].copy(); return X.fillna(X.median()).values.astype(float)
    if comp == "K": return features("A", d)                 # K / KG: the same inputs as A / AG, modelled with gradient-boosted trees (addendum 2026-11-30)
    if comp == "KG": return features("AG", d)
    if comp == "AG":                                          # clinical + CT-derived features together (one logistic regression)
        return np.hstack([features("A", d), features("G", d)])
    if comp in ("G", "H"):                                  # G: lobe + body features (lobe_pass); H: neural-net lesion marks (seg_extra: nodules, effusion, airways, vessels)
        rows = [json.load(open(f"{OUT}/{'lobe_feats' if comp == 'G' else 'seg_extra'}/{c}.json")) for c in cases]
        F = pd.DataFrame(rows); F = F[[k for k in F.columns if not isinstance(F[k].iloc[0], list)]].apply(pd.to_numeric, errors="coerce")
        F = F.loc[:, F.std() > 0]; return F.fillna(F.median()).values.astype(float)
    if comp == "E2":                                          # COLIPRI: pooled vector + lung-token mean + lung-token 90th percentile (fm_colipri.py)
        return np.stack([np.concatenate([(z := np.load(f"{OUT}/fm_colipri_cache/{c}.npz"))["pooled"], z["lung_mean"], z["lung_p90"]]) for c in cases]).astype(float)
    if comp in ("E", "F"):
        name = {"E": "ctfm", "F": "merlin"}[comp]; X = []
        for c in cases:
            z = np.load(f"{OUT}/fm_{name}_cache/{c}.npz"); X.append(np.concatenate([z[k].ravel() for k in sorted(z.files)]))
        return np.stack(X).astype(float)
    raise SystemExit("component must be A, AG, K, KG, E, E2, F, G or H")


def fit_lr(X, y, month, w, Cs):
    """L2 logistic regression with month-matched weights; C chosen by a 4-fold inner CV (within-month AUC of the inner out-of-fold scores) on the training data only."""
    mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    if len(Cs) == 1:
        return mk(Cs[0]).fit(X, y, logisticregression__sample_weight=w)
    inner = np.zeros((len(Cs), len(y)))
    for tr, te in StratifiedKFold(4, shuffle=True, random_state=0).split(X, y):
        for i, C in enumerate(Cs):
            inner[i, te] = mk(C).fit(X[tr], y[tr], logisticregression__sample_weight=w[tr]).predict_proba(X[te])[:, 1]
    best = max(range(len(Cs)), key=lambda i: np.nan_to_num(strat_auc(y, inner[i], month), nan=0.5))
    return mk(Cs[best]).fit(X, y, logisticregression__sample_weight=w)


def oof(comp, d, partitions=range(5)):
    X = features(comp, d); y, mo = d.y.values, d.month.values; w = month_weights(y, mo)
    if comp in ("K", "KG"):
        import xgboost; P = []
        for s in partitions:
            f = d[f"fold_s{s}"].values; p = np.zeros(len(d))
            for k in range(5):
                tr, te = f != k, f == k
                m = xgboost.XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, n_jobs=4, random_state=s, tree_method="hist", device="cpu")
                p[te] = m.fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
            P.append(p)
        return np.mean(P, axis=0)
    Cs = {"A": [0.03, 0.3, 3.0], "AG": [0.003, 0.03, 0.3], "G": [0.003, 0.03, 0.3], "H": [0.003, 0.03, 0.3], "E": [0.0003, 0.003, 0.03], "E2": [0.0003, 0.003, 0.03], "F": [0.0003, 0.003, 0.03]}[comp]
    P = []
    for s in partitions:
        f = d[f"fold_s{s}"].values; p = np.zeros(len(d))
        for k in range(5):
            tr, te = f != k, f == k
            p[te] = fit_lr(X[tr], y[tr], mo[tr], w[tr], Cs).predict_proba(X[te])[:, 1]
        P.append(p)
    return np.mean(P, axis=0)


def save(comp_id, d, p):
    pd.DataFrame({"case": d.case, "y": d.y, "month": d.month, "p": p}).to_csv(f"{RES}/oof_v2/{comp_id}.csv", index=False)


def load(comp_id):
    return pd.read_csv(f"{RES}/oof_v2/{comp_id}.csv")


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


if __name__ == "__main__":
    d = splits.dev2(); cmd = sys.argv[1]
    if cmd == "compare":
        a, b = load(sys.argv[2]), load(sys.argv[3]); m = a.merge(b, on=["case", "y", "month"], suffixes=("_a", "_b"))
        x = strat_paired_diff(m.y.values, m.p_a.values, m.p_b.values, m.month.values, 2000)
        print(f"{sys.argv[2]} minus {sys.argv[3]}: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]  p={x[3]:.3f}  (n={len(m)}, pairs={n_pairs(m.y.values, m.month.values)})")
    elif cmd == "stack":
        ids = sys.argv[2:]; Z = []
        for i in ids:
            r = load(i).set_index("case").reindex(d.case); z = logit(r.p.values); Z.append((z - z.mean()) / z.std())
        p = 1 / (1 + np.exp(-np.mean(Z, axis=0))); name = "stack_" + "+".join(ids); save(name, d, p)
        a, lo, hi = strat_auc_ci(d.y.values, p, d.month.values, 1000); print(f"{name}: within-month AUC {a:.3f} [{lo:.3f}, {hi:.3f}]")
    else:
        for comp in sys.argv[1:]:
            p = oof(comp, d); save(comp, d, p)
            a, lo, hi = strat_auc_ci(d.y.values, p, d.month.values, 1000)
            print(f"{comp}: within-month AUC {a:.3f} [{lo:.3f}, {hi:.3f}] on {len(d)} dev patients ({int(d.y.sum())} NTM), {n_pairs(d.y.values, d.month.values)} pairs", flush=True)
