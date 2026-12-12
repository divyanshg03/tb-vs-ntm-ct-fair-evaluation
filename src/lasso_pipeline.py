"""The paper's feature-selection pipeline (Zheng et al. 2026, Front Med) applied to DEEP features instead of PyRadiomics:
Pearson filter (p<0.05) -> LASSO (10-fold CV, lambda = largest penalty within 1 SE of the best deviance) -> 5 models:
Z-score LR / RF / QDA, Yeo-Johnson LR, Yeo-Johnson LR + LDA. Selection is done INSIDE each training fold (no leakage).
Features per case: mean and max over all patch embeddings (2048 + 2048); ids 0-2047 = mean, 2048-4095 = max."""
import os, glob, warnings
import numpy as np
from collections import Counter
from dotenv import load_dotenv
from scipy.stats import pearsonr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA, QuadraticDiscriminantAnalysis as QDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PowerTransformer
warnings.filterwarnings("ignore")
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT, SET = os.environ["OUTPUT_DIR"], os.environ.get("SET", "")

FEAT = os.environ.get("FEAT", "deep")  # "deep" = ResNet embeddings, "hand" = named radiomics-style features
files = sorted(glob.glob(f"{OUT}/{'features' if FEAT == 'deep' else 'handcrafted'}{SET}/*.npy"))
y = np.array([os.path.basename(f).startswith("NTM") for f in files], int)
D = 2048 if FEAT == "deep" else len(__import__("json").load(open(f"{OUT}/handcrafted_names.json")))
NAMES = None if FEAT == "deep" else __import__("json").load(open(f"{OUT}/handcrafted_names.json"))
X = np.stack([np.concatenate([a.mean(0), a.max(0)]) for a in (np.load(f).astype(np.float32).reshape(-1, D) for f in files)])
print(f"{FEAT} set='{SET}' {len(y)} cases, {X.shape[1]} features", flush=True)


def fname(i):
    return f"{'mean' if i < D else 'max'}_{NAMES[i % D]}" if NAMES else f"{'mean' if i < D else 'max '}-pooled dim {i % D}"


def select(Xtr, ytr):
    """Pearson p<0.05 filter, then LASSO with the 1-SE rule. Returns (indices, coefficients)."""
    sd = Xtr.std(0)
    keep = np.flatnonzero(sd > 1e-6)
    Z = (Xtr[:, keep] - Xtr[:, keep].mean(0)) / sd[keep]
    n = len(ytr); yc = (ytr - ytr.mean()) / ytr.std()
    r = Z.T @ yc / n                                    # Pearson r
    t = r * np.sqrt((n - 2) / np.maximum(1 - r ** 2, 1e-12))
    from scipy.stats import t as tdist
    keep = keep[2 * tdist.sf(np.abs(t), n - 2) < 0.05]
    if len(keep) < 2:
        return keep, np.ones(len(keep))
    sc = StandardScaler().fit(Xtr[:, keep]); Zs = sc.transform(Xtr[:, keep])
    cv = LogisticRegressionCV(Cs=np.logspace(-3, 0, 15), cv=StratifiedKFold(10, shuffle=True, random_state=0), penalty="l1",
                              solver="liblinear", scoring="neg_log_loss", class_weight="balanced", max_iter=500).fit(Zs, ytr)
    s = cv.scores_[1]; m, se = s.mean(0), s.std(0) / np.sqrt(s.shape[0])
    ok = np.flatnonzero(m >= m.max() - se[m.argmax()])
    C = cv.Cs_[ok.min()]                                 # smallest C (strongest penalty) within 1 SE
    lasso = LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced").fit(Zs, ytr)
    nz = np.flatnonzero(lasso.coef_[0] != 0)
    if len(nz) == 0:                                      # fall back to best-deviance C
        lasso = LogisticRegression(penalty="l1", solver="liblinear", C=cv.Cs_[m.argmax()], class_weight="balanced").fit(Zs, ytr)
        nz = np.flatnonzero(lasso.coef_[0] != 0)
    return keep[nz], lasso.coef_[0][nz]


models = {
    "Z_LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
    "Z_RF": lambda: make_pipeline(StandardScaler(), RandomForestClassifier(300, random_state=0, class_weight="balanced")),
    "Z_QDA": lambda: make_pipeline(StandardScaler(), QDA(reg_param=0.5)),
    "YJ_LR": lambda: make_pipeline(PowerTransformer(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
    "YJ_LR_LDA": lambda: make_pipeline(PowerTransformer(), LDA(solver="eigen", shrinkage="auto")),
}
res = {k: [] for k in models}; sizes, freq, coefs = [], Counter(), {}
for seed in range(3):
    p = {k: np.zeros(len(y)) for k in models}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        idx, co = select(X[tr], y[tr]); sizes.append(len(idx)); freq.update(idx.tolist())
        for i, c in zip(idx, co): coefs.setdefault(int(i), []).append(float(c))
        for k, mk in models.items():
            p[k][te] = mk().fit(X[tr][:, idx], y[tr]).predict_proba(X[te][:, idx])[:, 1]
    for k in models:
        res[k].append((roc_auc_score(y, p[k]), balanced_accuracy_score(y, p[k] > .5)))
    print(f"seed {seed} done, features kept so far (mean per fold) {np.mean(sizes):.0f}", flush=True)
print(f"\nLASSO kept {np.mean(sizes):.0f} features per fold on average (min {min(sizes)}, max {max(sizes)})")
for k, r in res.items():
    r = np.array(r)
    print(f"{k:10s} AUC={r[:, 0].mean():.3f}+-{r[:, 0].std():.3f}  bal.acc={r[:, 1].mean():.3f}+-{r[:, 1].std():.3f}")
print("\nMost often selected deep features (out of 15 folds), with mean LASSO coefficient (standardised; + = NTM):")
for i, c in freq.most_common(10):
    print(f"  {fname(i):45s} selected {c}/15 folds, coef {np.mean(coefs[i]):+.3f}")
