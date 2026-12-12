"""Frozen split v2 on ALL 1,078 GE-scanner patients (243 NTM / 835 TB). RUN ONCE; splits/ge1078_split.csv is committed and must not be edited.
Why: v1 (splits/ge486_split.csv) used a 486-patient cohort that left 592 TB scans of the same scanner unused. Same logic as v1 (docs/DATA_NOTES.md): scan date alone predicts the
disease, so the metric is the within-month AUC and only months that contain both classes can be scored.
  period dev2   scanned before 2018-09     period test2  scanned 2018-09 or later (a temporal hold-out)
  role2  'dev'  /'test'            patients in months that contain BOTH classes inside their period: used for training and scoring
  role2  'dev_unmatched'/'test_unmatched'   patients in single-class months: never scored; NOT used for training either (a model trained on them could learn 'early years = NTM')
  old_role: role in the v1 split. 127 patients of test2 ('locked_test') were already evaluated once with the v1 models: test2 is therefore a SECOND LOOK for them; 'fresh' marks the
            test2 patients that were never evaluated. Results on test2 are reported for all of test2 and for the fresh patients.
  fold_s0..fold_s4: five different stratified 5-fold partitions of the 'dev' patients (strata = month x class), the same for every model so that comparisons are paired."""
import os
import numpy as np, pandas as pd

H = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "output", "acq_headers.csv"))
ge = H[H.is_GE == 1].copy()
ge["month"] = ge.year.astype(int).astype(str) + "-" + ge.month.astype(int).astype(str).str.zfill(2)
ge["y"] = ge.case.str.startswith("NTM").astype(int)
ge["period"] = np.where(ge.month < "2018-09", "dev2", "test2")
g = ge.groupby(["period", "month"]).y.agg(["min", "max"])
mixed = {(p, m) for (p, m), r in g.iterrows() if r["min"] == 0 and r["max"] == 1}
ge["matched"] = [(p, m) in mixed for p, m in zip(ge.period, ge.month)]
ge["role2"] = np.where(ge.period == "dev2", np.where(ge.matched, "dev", "dev_unmatched"), np.where(ge.matched, "test", "test_unmatched"))
old = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "splits", "ge486_split.csv")).set_index("case")
ge["old_role"] = ge.case.map(old.role).fillna("not in v1 cohort")
ge["fresh"] = (ge.old_role != "locked_test").astype(int)
out = ge[["case", "y", "month", "period", "role2", "old_role", "fresh"]].copy().reset_index(drop=True)
for s in range(5):
    fold = np.full(len(out), -1)
    rng = np.random.default_rng(100 + s); off = int(rng.integers(0, 5))
    for (_, _), idx in out[out.role2 == "dev"].groupby(["month", "y"]).groups.items():
        idx = np.array(idx); rng.shuffle(idx)
        for i in idx:
            fold[i] = off % 5; off += 1                              # round-robin across strata keeps every fold balanced in month and class
    out[f"fold_s{s}"] = fold
path = os.path.join(os.path.dirname(__file__), "..", "splits", "ge1078_split.csv")
assert not os.path.exists(path), "frozen split already exists; do not regenerate"
out.to_csv(path, index=False)
print(out.groupby(["role2", "y"]).size().unstack(fill_value=0).rename(columns={0: "TB", 1: "NTM"}))
print(out[out.role2 == "test"].groupby(["fresh", "y"]).size().unstack(fill_value=0).rename(columns={0: "TB", 1: "NTM"}).rename_axis("test2 fresh (1) / seen in v1 (0)"))
d = out[out.role2 == "dev"]; print("dev fold sizes (partition 0):", d.groupby("fold_s0").size().to_dict(), "| NTM per fold:", d[d.y == 1].groupby("fold_s0").size().to_dict())
