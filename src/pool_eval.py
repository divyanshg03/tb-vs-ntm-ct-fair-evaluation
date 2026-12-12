"""Patient-level scores from the saved out-of-fold TILE logits of train_v2.py (component C and its lesion-focused variant H2):
  mean      mean tile probability (the v1 rule)
  top25     mean logit of the 25 % highest-scoring tiles of the patient (the tiles the network marks as most NTM-like: the machine-found lesion tiles)
  bottom25  mean logit of the 25 % lowest-scoring tiles (the most TB-like tiles)
  dist      logistic regression (month-matched weights, inner CV for C) on the distribution of the tile logits: mean, sd, quantiles 5..95, top/bottom-k means, share of tiles above
            thresholds, tile count; scored with the five stratified partitions fold_s* (second level; the tile logits themselves are out-of-fold)
Usage: python pool_eval.py <tag> <id> [pilot]     writes results/oof_v2/<id>_<pool>.csv and prints the within-month AUC of every pooling rule ('pilot' = the 279 v1-dev patients)"""
import os, sys
import numpy as np, pandas as pd
from dotenv import load_dotenv
import splits, eval_v2 as ev
from evalkit import strat_auc_ci
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]


def load_oof_logits(tag):
    out = {}
    for k in range(5):
        z = np.load(f"{OUT}/v2_img/{tag}/oof_fold{k}.npz"); out.update({c: z[c].astype(np.float32) for c in z.files})
    return out


def load_mil(tag):
    out = {}
    for k in range(5):
        z = np.load(f"{OUT}/v2_img/{tag}/oof_fold{k}.npz")
        for key in z.files:
            if key.endswith("|bag"):
                c = key[:-4]; out[c] = (float(z[key]), z[c + "|att"].astype(np.float32), z[c + "|tl"].astype(np.float32))
    return out


def topk(l, q, high=True):
    k = max(int(np.ceil(len(l) * q)), 1); s = np.sort(l); return float(s[-k:].mean() if high else s[:k].mean())


def summary(l):
    qs = np.percentile(l, [5, 10, 25, 50, 75, 90, 95])
    return np.array([l.mean(), l.std(), *qs, topk(l, .05), topk(l, .25), topk(l, .05, False), topk(l, .25, False), (l > 0).mean(), (l > 1).mean(), (l < -1).mean(), np.log(len(l))])


if __name__ == "__main__":
    tag, rid = sys.argv[1], sys.argv[2]; pilot = len(sys.argv) > 3 and sys.argv[3] == "pilot"
    d = splits.dev() if pilot else splits.dev2()
    if "_mil" in tag:                                          # attention-MIL: bag logit = patient score; instance logits / attention give lesion-focused alternatives
        M = load_mil(tag); d = d[d.case.isin(M)].reset_index(drop=True); y, mo = d.y.values, d.month.values
        sc = {"bag": [M[c][0] for c in d.case], "inst_mean": [float((1 / (1 + np.exp(-M[c][2]))).mean()) for c in d.case], "inst_top25": [topk(M[c][2], .25) for c in d.case],
              "att_weighted": [float((M[c][1] * M[c][2]).sum()) for c in d.case]}
        print(f"{tag}: bag outputs for {len(d)} patients ({int(d.y.sum())} NTM)")
        for name, p in sc.items():
            p = np.asarray(p, float); ev.save(f"{rid}_{name}", d, p); a, lo, hi = strat_auc_ci(y, p, mo, 1000); print(f"  {rid}_{name:12s} within-month AUC {a:.3f} [{lo:.3f}, {hi:.3f}]")
        sys.exit(0)
    L = load_oof_logits(tag); d = d[d.case.isin(L)].reset_index(drop=True)
    print(f"{tag}: tile logits for {len(d)} patients ({int(d.y.sum())} NTM)")
    scores = {"mean": [float((1 / (1 + np.exp(-L[c]))).mean()) for c in d.case], "top25": [topk(L[c], .25) for c in d.case], "bottom25": [topk(L[c], .25, False) for c in d.case],
              "median": [float(np.median(L[c])) for c in d.case]}
    S = np.stack([summary(L[c]) for c in d.case]); y, mo = d.y.values, d.month.values; w = ev.month_weights(y, mo); P = []
    for s in range(5):
        f = d[f"fold_s{s}"].values; p = np.zeros(len(d))
        for k in range(5):
            tr, te = f != k, f == k
            p[te] = ev.fit_lr(S[tr], y[tr], mo[tr], w[tr], [0.003, 0.03, 0.3]).predict_proba(S[te])[:, 1]
        P.append(p)
    scores["dist"] = np.mean(P, axis=0)
    for name, p in scores.items():
        p = np.asarray(p, float); ev.save(f"{rid}_{name}", d, p); a, lo, hi = strat_auc_ci(y, p, mo, 1000)
        print(f"  {rid}_{name:8s} within-month AUC {a:.3f} [{lo:.3f}, {hi:.3f}]")
