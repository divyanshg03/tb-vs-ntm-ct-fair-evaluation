"""Step 3: add clinical data (age, sex, 12 symptoms from PatientIndex.xlsx). Same 324 patients, same 5 folds (seed 0).
Image score = out-of-fold patient score averaged over the 3 patch-wise CNNs (each test patient's score came from models that never saw it).
Also: a scanner-only baseline, and every number again inside GE BrightSpeed only (where the scanner shortcut cannot help)."""
import os
import numpy as np, pandas as pd
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]

d = pd.read_csv(f"{OUT}/diagnose_cases.csv")
idx = pd.read_excel(os.environ["PATIENT_INDEX"], sheet_name=None)
clin = pd.concat([idx["NTM"].assign(cls="NTM"), idx["TB"].assign(cls="TB")])
clin["case"] = clin["cls"] + "_" + clin["Number"].astype(str)
SYM = ["Chest pain", "Cough", "Expectoration", "Fever", "Chest tightness", "Haemoptysis", "Gasp", "Dyspnoea", "Chills", "Fatigue", "Night sweats", "Weight loss"]
clin[SYM] = clin[SYM].apply(pd.to_numeric, errors="coerce").fillna(0)
d = d.drop(columns=["Age", "Gender"]).merge(clin[["case", "Age", "Gender"] + SYM], on="case", how="left")
d["male"] = (d.Gender == 1).astype(float); d["Age"] = d.Age.fillna(d.Age.median())
d["non_GE"] = (d.model != "BrightSpeed").astype(float)
d["img"] = d.mean_p
print(f"missing clinical rows: {d[SYM].isna().any(axis=1).sum()} | NTM median age {d[d.y==1].Age.median():.0f}, TB {d[d.y==0].Age.median():.0f}")

sets = {"scanner only (shortcut baseline)": ["non_GE"],
        "clinical only (age, sex, symptoms)": ["Age", "male"] + SYM,
        "image only (patch-wise CNNs)": ["img"],
        "image + clinical": ["img", "Age", "male"] + SYM}


def cv(cols, sub):
    p = np.full(len(d), np.nan)
    for k in range(5):
        tr, te = (d.fold != k) & sub, (d.fold == k) & sub
        if cols == ["img"]:
            p[te] = d.loc[te, "img"]; continue                     # already out-of-fold
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")).fit(d.loc[tr, cols], d.loc[tr, "y"])
        p[te] = m.predict_proba(d.loc[te, cols])[:, 1]
    return p


ge = (d.model == "BrightSpeed").values
rows = []
for name, cols in sets.items():
    p = cv(cols, np.ones(len(d), bool))
    pg = cv(cols, ge) if cols != ["non_GE"] else np.full(len(d), np.nan)
    folds = [roc_auc_score(d.y[d.fold == k], p[d.fold == k]) for k in range(5)]
    rows.append(dict(model=name, AUC_all324=roc_auc_score(d.y, p), fold2=folds[2],
                     AUC_GE_only=np.nan if cols == ["non_GE"] else roc_auc_score(d.y[ge], pg[ge])))
print(pd.DataFrame(rows).round(3).to_string(index=False))
m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")).fit(d[["Age", "male"] + SYM], d.y)
coef = pd.Series(m[-1].coef_[0], index=["Age", "male"] + SYM).sort_values(key=abs, ascending=False)
print("\nclinical model weights (standardised; + points to NTM):", coef.head(6).round(2).to_dict())
d[["case", "y", "fold", "model", "img", "Age", "male"] + SYM].to_csv(f"{OUT}/clinical_merged.csv", index=False)
