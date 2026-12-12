"""Plan-v2 addendum 2026-12-01 10:35: decision tree, AdaBoost, gradient boosting, XGBoost - alone, averaged, and as an error-correcting chain. Dev only."""
import numpy as np, xgboost
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier, GradientBoostingRegressor
import splits, eval_v2 as ev, final_eval_v2 as fe
from evalkit import strat_auc_ci, strat_paired_diff
sig = lambda f: 1 / (1 + np.exp(-f))
CLF = {"decision tree": lambda s: DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=s),
       "AdaBoost": lambda s: AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, learning_rate=0.5, random_state=s),
       "gradient boosting": lambda s: GradientBoostingClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=s),
       "XGBoost": lambda s: xgboost.XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, n_jobs=4, random_state=s, tree_method="hist")}
REG = [lambda s: AdaBoostRegressor(DecisionTreeRegressor(max_depth=1), n_estimators=200, learning_rate=0.5, random_state=s),
       lambda s: GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=s),
       lambda s: xgboost.XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, n_jobs=4, random_state=s, tree_method="hist")]

if __name__ == "__main__":
    d = splits.dev2(); y, mo = d.y.values, d.month.values; w = ev.month_weights(y, mo); cs = d.case.values; z = lambda v: (v - v.mean()) / v.std()
    C = np.mean([fe.oof_scores(t, cs, "mean") for t in ("resnet18_month_s0_p0", "resnet18_month_s1_p0")], axis=0)
    J = np.mean([fe.oof_scores(t, cs, "mean") for t in ("slice25d_r18_month_s0_p0", "slice25d_r18_month_s1_p0")], axis=0)
    M = fe.oof_scores("resnet18_month_s0_p0_mil", cs, "bag"); Xc = ev.features("A", d); Xx = np.hstack([Xc, np.stack([z(C), z(J), z(M)], 1)])
    A = z(ev.logit(ev.load("A").set_index("case").reindex(cs).p.values)); ref = A + z(C)
    for label, X, base, bname in (("CLINICAL ONLY", Xc, A, "A"), ("CLINICAL + 3 IMAGE SCORES", Xx, ref, "A + C_mean")):
        names = list(CLF) + ["chain: tree -> AdaBoost -> gradient boosting -> XGBoost"]; S = {n: np.zeros((5, len(d))) for n in names}
        for s in range(5):
            f = d[f"fold_s{s}"].values
            for k in range(5):
                tr, te = f != k, f == k
                for n, mk in CLF.items():
                    S[n][s, te] = ev.logit(mk(s).fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1])
                m = CLF["decision tree"](s).fit(X[tr], y[tr], sample_weight=w[tr]); ftr = ev.logit(m.predict_proba(X[tr])[:, 1]); fte = ev.logit(m.predict_proba(X[te])[:, 1])
                for mk in REG:
                    r = mk(s).fit(X[tr], y[tr] - sig(ftr), sample_weight=w[tr]); ftr = ftr + 2 * r.predict(X[tr]); fte = fte + 2 * r.predict(X[te])
                S[names[-1]][s, te] = fte
        P = {n: v.mean(0) for n, v in S.items()}; P["plain average of the four"] = np.mean([z(P[n]) for n in CLF], axis=0)
        a = strat_auc_ci(y, base, mo, 2000); print(f"\n{label}   reference {bname}: {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]", flush=True)
        for n, p in P.items():
            a = strat_auc_ci(y, p, mo, 2000); x = strat_paired_diff(y, p, base, mo, 2000)
            print(f"  {n:56s} {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]  minus reference {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]  {'CLEARS' if x[1] > 0 else 'no'}", flush=True)
