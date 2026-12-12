"""GE-only cohort (486 patients, one scanner, 243 NTM / 243 TB): image score (ResNet-18 on TotalSegmentator tiles, out-of-fold) vs clinical
vs image + clinical, on the same 5 patient-level folds the CNN used (StratifiedKFold seed 0 over the sorted case list)."""
import os
import numpy as np, pandas as pd
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]
TAG = os.environ.get("IMG_TAG", "resnet18_ts_ge")                      # e.g. resnet18_ts_ge_lesion
cases = np.load(f"{OUT}/patchwise_{TAG}_cases.npy"); img = np.load(f"{OUT}/patchwise_{TAG}_case_p.npy")
print("image score:", TAG)
d = pd.DataFrame({"case": cases, "img": img}); d["y"] = d.case.str.startswith("NTM").astype(int)
d["fold"] = 0
for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(d.case, d.y)):
    d.loc[te, "fold"] = k
idx = pd.read_excel(os.environ["PATIENT_INDEX"], sheet_name=None)
clin = pd.concat([idx["NTM"].assign(cls="NTM"), idx["TB"].assign(cls="TB")]); clin["case"] = clin["cls"] + "_" + clin["Number"].astype(str)
SYM = ["Chest pain", "Cough", "Expectoration", "Fever", "Chest tightness", "Haemoptysis", "Gasp", "Dyspnoea", "Chills", "Fatigue", "Night sweats", "Weight loss"]
clin[SYM] = clin[SYM].apply(pd.to_numeric, errors="coerce").fillna(0)
d = d.merge(clin[["case", "Age", "Gender"] + SYM], on="case", how="left"); d["male"] = (d.Gender == 1).astype(float); d["Age"] = d.Age.fillna(d.Age.median())
print(f"GE-only cohort: {len(d)} patients (NTM {d.y.sum()}, TB {len(d)-d.y.sum()}); missing clinical: {d.Gender.isna().sum()}")
res = []
for name, cols in {"image (ResNet-18, TotalSegmentator tiles)": ["img"], "clinical (age, sex, symptoms)": ["Age", "male"] + SYM,
                   "image + clinical": ["img", "Age", "male"] + SYM}.items():
    p = np.zeros(len(d))
    for k in range(5):
        tr, te = d.fold != k, d.fold == k
        if cols == ["img"]: p[te] = d.img[te]; continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")).fit(d.loc[tr, cols], d.y[tr])
        p[te] = m.predict_proba(d.loc[te, cols])[:, 1]
    res.append(dict(model=name, AUC=roc_auc_score(d.y, p), bal_acc=balanced_accuracy_score(d.y, p > .5),
                    per_fold=" ".join(f"{roc_auc_score(d.y[d.fold == k], p[d.fold == k]):.2f}" for k in range(5))))
print(pd.DataFrame(res).round(3).to_string(index=False))
