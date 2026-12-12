"""Fitted ensembles of the plan-v2 addendum 2026-12-01: SX (XGBoost) and SL (logistic regression) on clinical variables + image scores, vs the equal-weight stack A + C_mean. Dev only."""
import numpy as np, xgboost
import splits, eval_v2 as ev, final_eval_v2 as fe
from evalkit import strat_auc_ci, strat_paired_diff

if __name__ == "__main__":
    d = splits.dev2(); y, mo = d.y.values, d.month.values; w = ev.month_weights(y, mo); cs = d.case.values; z = lambda v: (v - v.mean()) / v.std()
    C = np.mean([fe.oof_scores(t, cs, "mean") for t in ("resnet18_month_s0_p0", "resnet18_month_s1_p0")], axis=0)
    J = np.mean([fe.oof_scores(t, cs, "mean") for t in ("slice25d_r18_month_s0_p0", "slice25d_r18_month_s1_p0")], axis=0)
    M = fe.oof_scores("resnet18_month_s0_p0_mil", cs, "bag")
    X = np.hstack([ev.features("A", d), np.stack([z(C), z(J), z(M)], 1)]); A = z(ev.logit(ev.load("A").set_index("case").reindex(cs).p.values))
    ref = A + z(C); out = {"SX": [], "SL": []}
    for s in range(5):
        f = d[f"fold_s{s}"].values; px = np.zeros(len(d)); pl = np.zeros(len(d))
        for k in range(5):
            tr, te = f != k, f == k
            px[te] = xgboost.XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, n_jobs=4, random_state=s, tree_method="hist").fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
            pl[te] = ev.fit_lr(X[tr], y[tr], mo[tr], w[tr], [0.03, 0.3, 3.0]).predict_proba(X[te])[:, 1]
        out["SX"].append(px); out["SL"].append(pl)
    def show(n, p): a = strat_auc_ci(y, p, mo, 2000); print(f"{n:38s} {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]")
    show("equal-weight A + C_mean (2 seeds)", ref); show("equal-weight A + {C,J,M} (seeds avg)", A + z(z(C) + z(J) + z(M)))
    for n, P in out.items():
        p = np.mean(P, axis=0); ev.save(n, d, p); show(n, p); x = strat_paired_diff(y, p, ref, mo, 2000)
        print(f"   {n} minus A + C_mean: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}] p={x[3]:.3f}  {'CLEARS rule 2' if x[1] > 0 else 'does not clear rule 2'}")
