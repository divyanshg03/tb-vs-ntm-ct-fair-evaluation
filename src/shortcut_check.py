"""Shortcut audit INSIDE the GE-scanner data (CPU only, runs in about a minute).
Part A  dataset level: how well does each acquisition field ALONE (year, software version, dose, protocol ...) predict NTM vs TB?
Part B  does the image score / clinical score still carry signal after the acquisition variables are accounted for?
Labels are used here, so this is an audit of the DATA, not a model choice; model selection and the final test stay separate (see splits/).
Outputs: results/shortcut_univariate.csv, results/shortcut_incremental.csv (small, tracked in git)."""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "4")      # small data: few threads are faster and leave RAM/CPU for other work
import numpy as np, pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from evalkit import auc_ci, paired_diff, fmt
from patient_index import load_clinical, SYM
warnings.filterwarnings("ignore")
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]; RES = os.path.join(os.path.dirname(__file__), "..", "results")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)

acq = pd.read_csv(f"{OUT}/acq_headers.csv")
coh = {"GE all 1078": pd.read_csv(f"{OUT}/cohort_ge_all.csv").case, "GE cohort 486": pd.read_csv(f"{OUT}/cohort_ge.csv").case}
NUM = ["year", "month", "day_index", "hour", "n_slices", "z_extent_mm", "pix_mm", "KVP", "XRayTubeCurrent", "ExposureTime", "Exposure", "SpiralPitchFactor",
       "TableHeight", "ReconstructionDiameter", "DataCollectionDiameter", "SliceThickness", "RescaleIntercept", "WindowCenter", "WindowWidth", "SeriesNumber", "AcquisitionNumber"]
CAT = ["SoftwareVersions", "ProtocolName", "SeriesDescription", "StudyDescription", "InstitutionName", "StationName", "FilterType", "PatientPosition", "ScanOptions",
       "ConvolutionKernel", "ContrastBolusAgent", "ScanOptions"]
GROUPS = {"time-related": ["year", "month", "day_index", "SoftwareVersions", "InstitutionName", "SeriesNumber", "AcquisitionNumber"],
          "dose / protocol": ["KVP", "XRayTubeCurrent", "ExposureTime", "Exposure", "SpiralPitchFactor", "ProtocolName", "FilterType", "TableHeight", "SeriesDescription", "StudyDescription", "hour"],
          "geometry": ["n_slices", "z_extent_mm", "pix_mm", "ReconstructionDiameter", "DataCollectionDiameter", "SliceThickness", "WindowCenter", "WindowWidth", "RescaleIntercept"]}
for c in NUM:
    acq[c] = pd.to_numeric(acq[c], errors="coerce")
acq["y"] = acq.key.str.startswith("NTM").astype(int)
SEEDS = (0, 1, 2)


def cv_oof(make, X, y, seeds=SEEDS):
    """Repeated stratified 5-fold; returns list of OOF prediction vectors (one per seed)."""
    outs = []
    for s in seeds:
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            m = make().fit(X.iloc[tr] if hasattr(X, "iloc") else X[tr], y[tr])
            p[te] = m.predict_proba(X.iloc[te] if hasattr(X, "iloc") else X[te])[:, 1]
        outs.append(p)
    return outs


def hgb():
    return HistGradientBoostingClassifier(max_depth=3, max_iter=60, learning_rate=0.1, min_samples_leaf=15, l2_regularization=1.0,
                                          class_weight="balanced", early_stopping=False, random_state=0)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def onehot(s, min_count=5):
    s = s.astype(str).fillna("none"); vc = s.value_counts()
    s = s.where(s.map(vc) >= min_count, "other")
    return pd.get_dummies(s, dtype=float)


# ---------------------------------------------------------------- Part A
rows = []
for name, cases in coh.items():
    a = acq[acq.case.isin(set(cases))].reset_index(drop=True); y = a.y.values
    print(f"\n===== {name}: {len(a)} patients, NTM {y.sum()} / TB {(1-y).sum()} =====")
    def record(var, kind, X, make):
        oof = cv_oof(make, X, y)
        m = float(np.mean([roc_auc_score(y, p) for p in oof])); _, lo, hi = auc_ci(y, oof[0], 1000)
        rows.append(dict(cohort=name, variable=var, kind=kind, auc=m, ci_lo=lo, ci_hi=hi, n_values=int(a[var].nunique()) if var in a else np.nan))
    for v in NUM:
        if a[v].nunique() > 1:
            record(v, "numeric (GBM)", a[[v]], hgb)
    for v in dict.fromkeys(CAT):
        if a[v].astype(str).nunique() > 1:
            record(v, "categorical (LR)", onehot(a[v]), lr)
    # groups and everything
    num_all = [v for v in NUM if a[v].nunique() > 1]
    def design(cols):
        parts = [a[[c for c in cols if c in NUM and a[c].nunique() > 1]]]
        for c in cols:
            if c in CAT and a[c].astype(str).nunique() > 1:
                parts.append(onehot(a[c]).add_prefix(c + "="))
        return pd.concat(parts, axis=1)
    for g, cols in GROUPS.items():
        record(f"GROUP: {g}", "group (GBM)", design(cols), hgb)
    allcols = sum(GROUPS.values(), [])
    record("GROUP: all acquisition fields", "group (GBM)", design(allcols), hgb)
    # reference: clinical fields from the DICOM header (not an acquisition shortcut, shown for scale)
    a["male_dicom"] = (a.PatientSex.astype(str) == "M").astype(float)
    record("dicom_age (clinical, for scale)", "numeric (GBM)", a[["dicom_age"]], hgb)
    print(pd.DataFrame([r for r in rows if r["cohort"] == name]).sort_values("auc", ascending=False).head(14)[["variable", "kind", "auc", "ci_lo", "ci_hi"]].round(3).to_string(index=False))
res = pd.DataFrame(rows); os.makedirs(RES, exist_ok=True); res.to_csv(f"{RES}/shortcut_univariate.csv", index=False)

# ---------------------------------------------------------------- Part B (486 cohort, uses the saved out-of-fold image scores)
print("\n\n===== Part B: does the image score survive accounting for acquisition variables? (GE cohort 486) =====")
cases = np.load(f"{OUT}/patchwise_resnet18_ts_ge_cases.npy"); img = np.load(f"{OUT}/patchwise_resnet18_ts_ge_case_p.npy")
d = pd.DataFrame({"case": cases, "img": img}).merge(acq, on="case").merge(load_clinical(), on="case", how="left")
d["logit_img"] = np.log(np.clip(d.img, 1e-4, 1 - 1e-4) / (1 - np.clip(d.img, 1e-4, 1 - 1e-4)))
y = d.y.values; print(len(d), "patients; image-only OOF AUC", round(roc_auc_score(y, d.img), 3), "| missing clinical:", int(d.Age.isna().sum()))
yr = d.year.copy(); d["yr_grp"] = np.where(yr <= 2016, "<=2016", np.where(yr == 2017, "2017", np.where(yr == 2018, "2018", "2019")))
print("\nclass mix per year group:\n", pd.crosstab(d.yr_grp, d.y.map({0: "TB", 1: "NTM"})))
print("\nimage-score AUC WITHIN year groups (a year shortcut cannot help inside a group):")
for g, s in d.groupby("yr_grp"):
    if s.y.nunique() == 2 and s.y.value_counts().min() >= 8:
        a_, lo, hi = auc_ci(s.y.values, s.img.values, 1000); print(f"  {g:7s} n={len(s):3d} (NTM {int(s.y.sum())}/TB {int((1-s.y).sum())}): AUC {fmt(a_, lo, hi)}")
    else:
        print(f"  {g:7s} n={len(s):3d} (NTM {int(s.y.sum())}/TB {int((1-s.y).sum())}): too few of one class to score")
s = d[d.yr_grp.isin(["2017", "2018"])]; a_, lo, hi = auc_ci(s.y.values, s.img.values, 1000)
print(f"  2017+2018 pooled n={len(s)} (NTM {int(s.y.sum())}/TB {int((1-s.y).sum())}): AUC {fmt(a_, lo, hi)}")
d["age_band"] = pd.cut(d.Age, [0, 45, 60, 120], labels=["<=45", "46-60", ">60"])
print("\nimage-score AUC WITHIN age bands:")
for g, s in d.groupby("age_band"):
    if s.y.nunique() == 2 and s.y.value_counts().min() >= 8:
        a_, lo, hi = auc_ci(s.y.values, s.img.values, 1000); print(f"  {g:6s} n={len(s):3d} (NTM {int(s.y.sum())}/TB {int((1-s.y).sum())}): AUC {fmt(a_, lo, hi)}")
print("Spearman(image score, age) within TB:", round(d[d.y == 0][["img", "Age"]].corr(method="spearman").iloc[0, 1], 3), "| within NTM:", round(d[d.y == 1][["img", "Age"]].corr(method="spearman").iloc[0, 1], 3))

nuis = pd.concat([pd.get_dummies(d.yr_grp, dtype=float).add_prefix("yr="), (d.InstitutionName.astype(str) == "TIANJIN HAIHE HOSPITAL").astype(float).rename("inst_noGX"),
                  d[["XRayTubeCurrent", "ExposureTime", "Exposure", "ReconstructionDiameter"]].fillna(d[["XRayTubeCurrent", "ExposureTime", "Exposure", "ReconstructionDiameter"]].median())], axis=1)
clin = d[["Age", "male"] + SYM].fillna(0)
sets = {"nuisance only (year, department, dose)": nuis, "clinical only": clin, "image only": d[["logit_img"]],
        "nuisance + clinical": pd.concat([nuis, clin], axis=1), "nuisance + image": pd.concat([nuis, d[["logit_img"]]], axis=1),
        "clinical + image": pd.concat([clin, d[["logit_img"]]], axis=1), "nuisance + clinical + image": pd.concat([nuis, clin, d[["logit_img"]]], axis=1)}
oofs = {k: cv_oof(lr, X.reset_index(drop=True), y)[0] for k, X in sets.items()}      # seed 0 folds, identical for every model => paired comparison
inc = []
for k, p in oofs.items():
    a_, lo, hi = auc_ci(y, p, 1000); inc.append(dict(model=k, auc=a_, ci_lo=lo, ci_hi=hi)); print(f"  {k:40s} AUC {fmt(a_, lo, hi)}")
print("\npaired differences (positive = first model better):")
for a_, b_ in (("nuisance + clinical + image", "nuisance + clinical"), ("nuisance + image", "nuisance only (year, department, dose)"), ("clinical + image", "clinical only")):
    pa = oofs[a_]; pb = oofs[b_] if b_ in oofs else oofs[[k for k in oofs if k.startswith(b_)][0]]
    dd, lo, hi, pv = paired_diff(y, pa, pb, 1000); print(f"  {a_}  minus  {b_}: {dd:+.3f} [{lo:+.3f}, {hi:+.3f}]  p={pv:.3f}")
    inc.append(dict(model=f"DIFF {a_} - {b_}", auc=dd, ci_lo=lo, ci_hi=hi, p=pv))
pd.DataFrame(inc).to_csv(f"{RES}/shortcut_incremental.csv", index=False)
print("\nsaved results/shortcut_univariate.csv and results/shortcut_incremental.csv")
