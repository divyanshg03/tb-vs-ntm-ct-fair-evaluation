"""FINAL evaluation of plan v2 on the v2 temporal test (371 patients scanned 2018-09 or later; 127 of them were already evaluated once with the v1 models: for them a SECOND look).
Run ONCE, after the stack has been chosen on dev (docs/PLAN_V2.md addendum 2026-11-30) and the test-patient outputs of the final image models exist (train_v2.py / train_slice.py 'test').
    ALLOW_TEST2=1 python final_eval_v2.py C_mean=resnet18_month_s0_p0+resnet18_month_s1_p0 J_mean=slice25d_r18_month_s0_p0     the real thing; refuses to run twice
    python final_eval_v2.py --dry-run <same arguments>     plumbing check on DEV only: 'test' = dev fold 0, scored with the out-of-fold outputs; the test is never loaded
Arguments: one per selected image component, <component>_<pooling>=<tag>[+<tag of another seed> ...]; pooling mean | top25 | bag. No argument = clinical alone.
Fixed rules: clinical = month-matched logistic regression (component A) fitted on all dev patients; a component with several seeds = mean of the seeds' patient scores (logit scale);
every score is standardised with the mean and sd of its DEV out-of-fold scores; image = mean of the standardised components; stack = z(clinical) + z(image).
Reported: within-month AUC with 95 % stratified bootstrap interval on all test patients and on the fresh ones (never evaluated before), paired differences against clinical."""
import os, sys, json
import numpy as np, pandas as pd
import splits, eval_v2 as ev
from evalkit import strat_auc_ci, strat_paired_diff, n_pairs
OUT = ev.OUT; RES = ev.RES; DRY = "--dry-run" in sys.argv
SPEC = dict(a.split("=") for a in sys.argv[1:] if "=" in a)


def pooled(z, case, how):
    if how == "bag": return float(z[case + "|bag"])
    l = z[case].astype(np.float32)
    if how == "mean": p = float((1 / (1 + np.exp(-l))).mean()); return float(ev.logit(p))
    if how == "top25": k = max(int(np.ceil(len(l) * .25)), 1); return float(np.sort(l)[-k:].mean())
    raise SystemExit(f"unknown pooling {how}")


def oof_scores(tag, cases, how):
    s = {}
    for k in range(5):
        z = np.load(f"{OUT}/v2_img/{tag}/oof_fold{k}.npz"); s.update({c: pooled(z, c, how) for c in cases if (c + "|bag" if how == "bag" else c) in z.files})
    return np.array([s[c] for c in cases])


def test_scores(tag, cases, how):
    z = np.load(f"{OUT}/v2_img/{tag}/test_logits.npz"); return np.array([pooled(z, c, how) for c in cases])


if __name__ == "__main__":
    dev = splits.dev2(); done = f"{RES}/final_v2_test.csv"
    if DRY:
        te = dev[dev.fold_s0 == 0].reset_index(drop=True); tr = dev[dev.fold_s0 != 0].reset_index(drop=True); te["fresh"] = (np.arange(len(te)) % 2)
        print("DRY RUN on dev only (pseudo-test = dev fold 0; image scores are the out-of-fold ones). Nothing is written.")
    else:
        if os.path.exists(done): raise SystemExit(f"{done} exists: the v2 test has been used. It is not run a second time.")
        te = splits.test2(); tr = dev                                                    # PermissionError unless ALLOW_TEST2=1
    y, mo = te.y.values, te.month.values
    # clinical: fitted on the training patients, standardised with the dev out-of-fold logits (results/oof_v2/A.csv, written by eval_v2.py A)
    Xtr, Xte = ev.features("A", tr), ev.features("A", te); w = ev.month_weights(tr.y.values, tr.month.values)
    m = ev.fit_lr(Xtr, tr.y.values, tr.month.values, w, [0.03, 0.3, 3.0]); a_oof = ev.logit(ev.load("A").set_index("case").reindex(dev.case).p.values)
    zA = (ev.logit(m.predict_proba(Xte)[:, 1]) - a_oof.mean()) / a_oof.std(); S = {"clinical": zA}
    comp_dev, comp_te = [], []
    for name, tags in SPEC.items():
        how = name.split("_", 1)[1]; tags = tags.split("+")
        d_ = np.mean([oof_scores(t, dev.case.values, how) for t in tags], axis=0)
        t_ = np.mean([(oof_scores if DRY else test_scores)(t, te.case.values, how) for t in tags], axis=0)
        comp_dev.append((d_ - d_.mean()) / d_.std()); comp_te.append((t_ - d_.mean()) / d_.std()); S[name] = comp_te[-1]
    if SPEC:
        i_dev = np.mean(comp_dev, axis=0); S["image"] = (np.mean(comp_te, axis=0) - i_dev.mean()) / i_dev.std(); S["clinical + image"] = zA + S["image"]
    rows = []
    for sub, mask in (("all", np.ones(len(te), bool)), ("fresh", te.fresh.values == 1)):
        print(f"\n{sub}: {int(mask.sum())} patients, {int(y[mask].sum())} NTM, {n_pairs(y[mask], mo[mask])} within-month pairs")
        for name, s in S.items():
            a = strat_auc_ci(y[mask], s[mask], mo[mask], 2000); r = dict(subset=sub, model=name, n=int(mask.sum()), auc=a[0], lo=a[1], hi=a[2])
            if name != "clinical":
                x = strat_paired_diff(y[mask], s[mask], zA[mask], mo[mask], 2000); r.update(diff_vs_clinical=x[0], diff_lo=x[1], diff_hi=x[2], diff_p=x[3])
            rows.append(r)
            print(f"  {name:20s} {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]" + (f"   minus clinical {r['diff_vs_clinical']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] p={r['diff_p']:.3f}" if name != "clinical" else ""))
    if not DRY:
        pd.DataFrame(rows).to_csv(done, index=False); os.makedirs(f"{RES}/final_v2", exist_ok=True)
        pd.DataFrame({"case": te.case, "y": y, "month": mo, "fresh": te.fresh, **S}).to_csv(f"{RES}/final_v2/test_scores.csv", index=False)
        json.dump(SPEC, open(f"{RES}/final_v2/spec.json", "w")); print(f"\nwritten: {done}")
