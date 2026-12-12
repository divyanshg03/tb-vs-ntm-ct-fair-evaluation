"""What does the deep model look at? A logistic regression on mean-pooled deep features is linear in the patches, so each patch
gets an exact contribution score (w . standardised embedding). Scores are out-of-fold (a patch is scored by a model that never saw
its case). They are then correlated with named radiomics-style features and the extreme patches are drawn."""
import os, glob, json
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT, SET = os.environ["OUTPUT_DIR"], os.environ.get("SET", "")
names = json.load(open(f"{OUT}/handcrafted_names.json"))

fe = sorted(glob.glob(f"{OUT}/features{SET}/*.npy"))
E = [np.load(f).astype(np.float32).reshape(-1, 2048) for f in fe]
H = [np.load(f.replace("features", "handcrafted")).reshape(-1, len(names)) for f in fe]
P = [np.load(f.replace("features", "patches").replace(".npy", ".npz"))["patches"].reshape(-1, 64, 64) for f in fe]
y = np.array([os.path.basename(f).startswith("NTM") for f in fe], int)
cm = np.stack([e.mean(0) for e in E])

score, case_p = [None] * len(y), np.zeros(len(y))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(cm, y):
    sc = StandardScaler().fit(cm[tr])
    lr = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(sc.transform(cm[tr]), y[tr])
    case_p[te] = lr.predict_proba(sc.transform(cm[te]))[:, 1]
    mu = None
    raw = [E[i] @ (lr.coef_[0] / sc.scale_) for i in te]           # linear patch contribution (up to a per-fold constant)
    allr = np.concatenate(raw); m, s = allr.mean(), allr.std()
    for i, r in zip(te, raw):
        score[i] = (r - m) / s                                       # z-scored within fold so folds are comparable
print(f"mean-pooled linear model, OOF case AUC = {roc_auc_score(y, case_p):.3f}")

S = np.concatenate(score); F = np.concatenate(H); cls = np.concatenate([[yy] * len(e) for yy, e in zip(y, E)])
Pall = np.concatenate(P)
print(f"{len(S)} patches. Patch score by TRUE class: NTM cases mean {S[cls == 1].mean():+.3f}, TB cases mean {S[cls == 0].mean():+.3f}")
for q in (100, 1000):
    top, bot = np.argsort(-S)[:q], np.argsort(S)[:q]
    print(f"  top-{q} most NTM-like patches: {cls[top].mean()*100:.0f}% come from true NTM cases;  top-{q} most TB-like: {(1-cls[bot]).mean()*100:.0f}% from true TB cases (chance 50%)")

rho = np.array([spearmanr(S, F[:, j])[0] for j in range(F.shape[1])])
print("\nNamed features most associated with the deep model's NTM-vs-TB patch score (Spearman rho):")
for j in np.argsort(-np.abs(rho))[:10]:
    print(f"  {names[j]:30s} rho={rho[j]:+.3f}   (class diff: NTM-case mean {F[cls == 1, j].mean():.3g} vs TB-case mean {F[cls == 0, j].mean():.3g})")

fig, ax = plt.subplots(1, 2, figsize=(14, 7.5))
for a, idx, t in ((ax[0], np.argsort(-S)[:24], "most NTM-like patches"), (ax[1], np.argsort(S)[:24], "most TB-like patches")):
    grid = np.concatenate([np.concatenate(list(Pall[idx[r * 6:(r + 1) * 6]]), 1) for r in range(4)], 0)
    a.imshow(grid, cmap="gray", vmin=0, vmax=255); a.axis("off")
    a.set_title(f"{t} (true NTM: {cls[idx].sum()}/24)")
plt.savefig(f"{OUT}/interpret{SET}.png", dpi=75, bbox_inches="tight"); print("saved", f"{OUT}/interpret{SET}.png")
