"""Step 3: case-level TB vs NTM from patch features. Patch batches -> per-slice pooling -> case vector.
Reports stratified 5-fold CV (case = patient, so no patient leakage) for logistic regression on pooled features
and for a GPU attention-MIL model over all patches of a case."""
import os, glob
import numpy as np, torch, torch.nn as nn
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT, DEV = os.environ["OUTPUT_DIR"], torch.device("cuda"); SET = os.environ.get("SET", "")

files = sorted(glob.glob(f"{OUT}/features{SET}/*.npy"))
X = [np.load(f).astype(np.float32).reshape(-1, 2048) for f in files]  # all patches of a case
y = np.array([f.split(os.sep)[-1].startswith("NTM") for f in files], int)
print(f"{len(files)} cases, NTM={y.sum()} TB={(1 - y).sum()}")
pooled = np.stack([np.concatenate([x.mean(0), x.max(0)]) for x in X])


class MIL(nn.Module):  # gated attention pooling over a bag of patches
    def __init__(s, d=2048, h=128):
        super().__init__()
        s.proj = nn.Sequential(nn.Dropout(.5), nn.Linear(d, h), nn.ReLU())
        s.a, s.b, s.w = nn.Linear(h, 64), nn.Linear(h, 64), nn.Linear(64, 1)
        s.out = nn.Linear(h, 1)

    def forward(s, x):
        h = s.proj(x)
        a = torch.softmax(s.w(torch.tanh(s.a(h)) * torch.sigmoid(s.b(h))), 0)
        return s.out((a * h).sum(0))


def fit_mil(Xtr, ytr, Xte, epochs=40, seed=0):
    torch.manual_seed(seed)
    m = MIL().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=1e-2)
    bags = [torch.from_numpy(x).to(DEV) for x in Xtr]
    rng = np.random.default_rng(seed)  # created once: building it inside the epoch loop replayed the SAME patient order every epoch
    for _ in range(epochs):
        m.train()
        for i in rng.permutation(len(bags)):
            loss = nn.functional.binary_cross_entropy_with_logits(m(bags[i]), torch.tensor([float(ytr[i])], device=DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return np.array([torch.sigmoid(m(torch.from_numpy(x).to(DEV))).item() for x in Xte])


res = {"pooled LR": [], "attention MIL": [], "average": []}
for seed in range(5):  # repeat CV over different splits: 100 cases is small, one split is noisy
    pl, pm = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(pooled, y):
        sc = StandardScaler().fit(pooled[tr])
        lr = LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced").fit(sc.transform(pooled[tr]), y[tr])
        pl[te] = lr.predict_proba(sc.transform(pooled[te]))[:, 1]
        pm[te] = fit_mil([X[i] for i in tr], y[tr], [X[i] for i in te], seed=seed)
    for name, p in [("pooled LR", pl), ("attention MIL", pm), ("average", (pl + pm) / 2)]:
        res[name].append((roc_auc_score(y, p), balanced_accuracy_score(y, p > .5)))
for name, r in res.items():
    r = np.array(r)
    print(f"{name:14s} AUC={r[:, 0].mean():.3f}+-{r[:, 0].std():.3f}  bal.acc={r[:, 1].mean():.3f}+-{r[:, 1].std():.3f}")
