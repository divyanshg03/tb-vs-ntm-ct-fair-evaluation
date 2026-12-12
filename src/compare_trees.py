"""Gradient-boosted trees (XGBoost, CatBoost; both on GPU) vs the existing models, on identical CV splits
(5 repeats x 5-fold, random_state=seed, same as classify.py). Input: per-case pooled patch features (mean+max)."""
import os, glob
import numpy as np
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]; SET = os.environ.get("SET", "")  # "" = random patches, "_lesion" = lesion-focused

files = sorted(glob.glob(f"{OUT}/features{SET}/*.npy"))
y = np.array([os.path.basename(f).startswith("NTM") for f in files], int)
X = [np.load(f).astype(np.float32).reshape(-1, 2048) for f in files]
pooled = np.stack([np.concatenate([x.mean(0), x.max(0)]) for x in X])

models = {
    "logreg": lambda: LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced"),
    "xgboost": lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.3, device="cuda", tree_method="hist", verbosity=0),
    "catboost": lambda: CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05,
                                           task_type="GPU", verbose=0, random_seed=0),
}
res = {k: [] for k in models}
for seed in range(5):
    p = {k: np.zeros(len(y)) for k in models}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(pooled, y):
        sc = StandardScaler().fit(pooled[tr])
        for k, mk in models.items():
            p[k][te] = mk().fit(sc.transform(pooled[tr]), y[tr]).predict_proba(sc.transform(pooled[te]))[:, 1]
    for k in models:
        res[k].append((roc_auc_score(y, p[k]), balanced_accuracy_score(y, p[k] > .5)))
    print("seed", seed, {k: round(v[-1][0], 3) for k, v in res.items()}, flush=True)
for k, r in res.items():
    r = np.array(r)
    print(f"{k:10s} AUC={r[:, 0].mean():.3f}+-{r[:, 0].std():.3f}  bal.acc={r[:, 1].mean():.3f}+-{r[:, 1].std():.3f}")
