"""Heterogeneous boosting chain of the plan-v2 addendum 2026-12-01 10:05: logistic regression -> random forest on its errors -> CatBoost on the remaining errors. Dev only."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
import splits, eval_v2 as ev, final_eval_v2 as fe
from evalkit import strat_auc_ci, strat_paired_diff
sig = lambda f: 1 / (1 + np.exp(-f))


def chain(Xtr, ytr, motr, wtr, Xte, seed):
    """returns the test logits after stage 1, 2 and 3"""
    m1 = ev.fit_lr(Xtr, ytr, motr, wtr, [0.03, 0.3, 3.0]); f_tr = ev.logit(m1.predict_proba(Xtr)[:, 1]); f_te = ev.logit(m1.predict_proba(Xte)[:, 1]); out = [f_te.copy()]
    for mk in (lambda: RandomForestRegressor(300, max_depth=3, min_samples_leaf=10, n_jobs=4, random_state=seed),
               lambda: CatBoostRegressor(iterations=200, depth=2, learning_rate=0.05, verbose=0, random_seed=seed, thread_count=4)):
        m = mk().fit(Xtr, ytr - sig(f_tr), sample_weight=wtr); f_tr = f_tr + 2 * m.predict(Xtr); f_te = f_te + 2 * m.predict(Xte); out.append(f_te.copy())
    return out


if __name__ == "__main__":
    d = splits.dev2(); y, mo = d.y.values, d.month.values; w = ev.month_weights(y, mo); cs = d.case.values; z = lambda v: (v - v.mean()) / v.std()
    C = np.mean([fe.oof_scores(t, cs, "mean") for t in ("resnet18_month_s0_p0", "resnet18_month_s1_p0")], axis=0)
    J = np.mean([fe.oof_scores(t, cs, "mean") for t in ("slice25d_r18_month_s0_p0", "slice25d_r18_month_s1_p0")], axis=0)
    M = fe.oof_scores("resnet18_month_s0_p0_mil", cs, "bag"); Xc = ev.features("A", d); Xx = np.hstack([Xc, np.stack([z(C), z(J), z(M)], 1)])
    A = z(ev.logit(ev.load("A").set_index("case").reindex(cs).p.values)); ref = A + z(C)
    def show(n, p): a = strat_auc_ci(y, p, mo, 2000); print(f"{n:44s} {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]", flush=True)
    def diff(n, p, q): x = strat_paired_diff(y, p, q, mo, 2000); print(f"   {n}: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}] p={x[3]:.3f}  {'CLEARS rule 2' if x[1] > 0 else 'does not clear rule 2'}", flush=True)
    R = {}
    for name, X in (("BC", Xc), ("BX", Xx)):
        S = np.zeros((3, 5, len(d)))
        for s in range(5):
            f = d[f"fold_s{s}"].values
            for k in range(5):
                tr, te = f != k, f == k; o = chain(X[tr], y[tr], mo[tr], w[tr], X[te], s)
                for i in range(3): S[i, s, te] = o[i]
        R[name] = S.mean(1)
        for i, lab in enumerate(("stage 1 logistic regression", "stage 2 + random forest", "stage 3 + CatBoost")): show(f"{name} {lab}", R[name][i])
        ev.save(name, d, sig(R[name][2]))
    show("A (reference clinical)", A); diff("BC minus A", R["BC"][2], A)
    show("equal-weight A + C_mean (reference stack)", ref); show("BC + C_mean (equal weight)", z(R["BC"][2]) + z(C)); diff("(BC + C_mean) minus (A + C_mean)", z(R["BC"][2]) + z(C), ref)
    diff("BX minus (A + C_mean)", R["BX"][2], ref)
