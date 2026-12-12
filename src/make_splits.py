"""Create the frozen benchmark split. RUN ONCE; the result (splits/ge486_split.csv) is committed to git and must not be edited.

Why this design (see docs/DATA_NOTES.md): scan date alone predicts NTM vs TB with AUC ~0.80 in the GE-scanner data, so the benchmark metric is the
WITHIN-MONTH AUC (evalkit.strat_auc) and only months that contain both classes can be scored.
  role 'dev'          months with both classes, scanned BEFORE 2018-09: used for every model choice, with repeated 5-fold CV (folds below)
  role 'locked_test'  months with both classes, scanned 2018-09 or later (a temporal hold-out): evaluated ONCE, at the very end, with models whose
                      settings were fixed on dev only. Loading it requires ALLOW_LOCKED_TEST=1 (splits.py).
  role 'extra_train'  NTM scanned in months with no TB at all: cannot form within-month pairs, so never scored (may be added to training data).
Earlier experiments on the 486 cohort already looked at all 486 patients (list in docs/DATA_NOTES.md): they set the baselines, not the final models."""
import os
import numpy as np, pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import StratifiedKFold

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]; SPL = os.path.join(os.path.dirname(__file__), "..", "splits"); os.makedirs(SPL, exist_ok=True)
TEST_FROM = "2018-09"

acq = pd.read_csv(f"{OUT}/acq_headers.csv")
acq["y"] = acq.key.str.startswith("NTM").astype(int)
acq["month"] = acq.year.astype(int).astype(str) + "-" + acq.month.astype(int).astype(str).str.zfill(2)
d = acq[acq.case.isin(set(pd.read_csv(f"{OUT}/cohort_ge.csv").case))][["case", "y", "month", "day_index"]].sort_values("case").reset_index(drop=True)
both = {m for m, g in d.groupby("month") if g.y.nunique() == 2}
d["role"] = np.where(~d.month.isin(both), "extra_train", np.where(d.month >= TEST_FROM, "locked_test", "dev"))
dev = d[d.role == "dev"]
for s in range(5):                                          # five different 5-fold partitions of the dev patients (repeated CV)
    d[f"fold_s{s}"] = -1
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1000 + s).split(dev, dev.y)):
        d.loc[dev.index[te], f"fold_s{s}"] = k
d.drop(columns="day_index").to_csv(f"{SPL}/ge486_split.csv", index=False)
open(f"{SPL}/README.txt", "w").write(__doc__ + "\n")
d[d.role.isin(["dev", "locked_test"])][["case"]].assign(cls=lambda x: x.case.str.split("_").str[0]).to_csv(f"{OUT}/cohort_lobe.csv", index=False)

print(d.groupby("role").y.agg(NTM="sum", n="size").assign(TB=lambda x: x.n - x.NTM))
for r in ("dev", "locked_test"):
    g = d[d.role == r]; pairs = sum(int(m.y.sum()) * int((1 - m.y).sum()) for _, m in g.groupby("month"))
    print(f"{r}: {len(g)} patients, {g.month.nunique()} months, {pairs} within-month pairs")
print("patients needing lobe features (dev + locked test):", int(d.role.isin(["dev", "locked_test"]).sum()), "-> output/cohort_lobe.csv")
