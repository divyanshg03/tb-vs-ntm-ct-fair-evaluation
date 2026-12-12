"""Re-score existing results with the WITHIN-MONTH AUC (each NTM patient is compared only with TB patients scanned in the same month; see evalkit.strat_auc).
Part A  residual shortcuts: which acquisition fields still predict NTM vs TB once the scan month is held fixed?
Part B  GE cohort (486): image / lesion / clinical / acquisition / combined models, pooled vs within-month AUC, with bootstrap intervals and paired differences.
Part C  the old mixed-scanner CNN results (324 cases): within scanner-and-month AUC.
CPU only. Outputs: results/stratified_residual_shortcuts.csv, results/stratified_models.csv, results/oof/G486-*.csv"""
import os, warnings
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evalkit import auc_ci, strat_auc, strat_auc_ci, strat_paired_diff, n_pairs
from patient_index import load_clinical, SYM
warnings.filterwarnings("ignore")
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]; RES = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(f"{RES}/oof", exist_ok=True)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 120)

acq = pd.read_csv(f"{OUT}/acq_headers.csv")
acq["y"] = acq.key.str.startswith("NTM").astype(int)
acq["month_id"] = acq.year.astype(int).astype(str) + "-" + acq.month.astype(int).astype(str).str.zfill(2)
NUM = ["day_index", "hour", "n_slices", "z_extent_mm", "pix_mm", "KVP", "XRayTubeCurrent", "ExposureTime", "Exposure", "SpiralPitchFactor", "TableHeight", "ReconstructionDiameter",
       "DataCollectionDiameter", "SliceThickness", "RescaleIntercept", "WindowCenter", "WindowWidth", "SeriesNumber", "AcquisitionNumber", "dicom_age"]
CAT = ["SoftwareVersions", "ProtocolName", "SeriesDescription", "StudyDescription", "InstitutionName", "StationName", "FilterType", "PatientPosition", "ScanOptions", "ConvolutionKernel", "ContrastBolusAgent"]
for c in NUM:
    acq[c] = pd.to_numeric(acq[c], errors="coerce")


def hgb():
    return HistGradientBoostingClassifier(max_depth=3, max_iter=60, learning_rate=0.1, min_samples_leaf=15, l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=0)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def oof(make, X, y, seed=0):
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        p[te] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return p


def onehot(s, min_count=5):
    s = s.astype(str); s = s.where(s.map(s.value_counts()) >= min_count, "other"); return pd.get_dummies(s, dtype=float)


# ------------------------------------------------------------------------------------------------------------------------------ Part A
ge = acq[acq.is_GE].reset_index(drop=True); y = ge.y.values; strata = ge.month_id.values
SKIP_A = os.environ.get("SKIP_A") == "1"      # SKIP_A=1 re-runs only parts B and C (about a minute) and keeps the saved part-A table
if not SKIP_A:
    print(f"===== Part A: GE scanner, {len(ge)} patients ({y.sum()} NTM / {(1-y).sum()} TB); {n_pairs(y, strata)} within-month (NTM, TB) pairs in {len(set(s for s in np.unique(strata) if 0 < y[strata==s].sum() < (strata==s).sum()))} months with both classes")
    rows = []
    def rec(name, X, make):
        p = oof(make, X, y); a = auc_ci(y, p, 500); s = strat_auc_ci(y, p, strata, 500)
        rows.append(dict(variable=name, pooled_auc=a[0], within_month_auc=s[0], wm_lo=s[1], wm_hi=s[2]))
    for v in NUM:
        if ge[v].nunique() > 1: rec(v, ge[[v]], hgb)
    for v in CAT:
        if ge[v].astype(str).nunique() > 1: rec(v, onehot(ge[v]), lr)
    dose = ["KVP", "XRayTubeCurrent", "ExposureTime", "Exposure", "SpiralPitchFactor", "TableHeight"]
    geom = ["n_slices", "z_extent_mm", "pix_mm", "ReconstructionDiameter", "SliceThickness", "WindowCenter", "WindowWidth"]
    rec("GROUP dose/exposure fields", ge[[c for c in dose if ge[c].nunique() > 1]], hgb)
    rec("GROUP geometry fields", ge[[c for c in geom if ge[c].nunique() > 1]], hgb)
    rec("GROUP all numeric acquisition fields", ge[[c for c in NUM if c not in ("dicom_age",) and ge[c].nunique() > 1]], hgb)
    A = pd.DataFrame(rows).sort_values("within_month_auc", ascending=False)
    A.to_csv(f"{RES}/stratified_residual_shortcuts.csv", index=False)
    print(A.head(16).round(3).to_string(index=False))
    print("(a field is a residual shortcut if its within-month AUC interval stays above 0.5)")


# ------------------------------------------------------------------------------------------------------------------------------ Part B
print("\n===== Part B: GE cohort 486, saved out-of-fold image scores =====")
def load_img(tag):
    return pd.DataFrame({"case": np.load(f"{OUT}/patchwise_{tag}_cases.npy"), tag: np.load(f"{OUT}/patchwise_{tag}_case_p.npy")})
d = load_img("resnet18_ts_ge").merge(load_img("resnet18_ts_ge_lesion_es"), on="case").merge(acq, on="case").merge(load_clinical(), on="case", how="left")
d = d.sort_values("case").reset_index(drop=True) if False else d
yy = d.y.values; st = d.month_id.values
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
d["img"] = logit(d.resnet18_ts_ge); d["img_les"] = logit(d.resnet18_ts_ge_lesion_es)
yr = d.year; d["yr_grp"] = np.where(yr <= 2016, "<=2016", np.where(yr == 2017, "2017", np.where(yr == 2018, "2018", "2019")))
med = d[["XRayTubeCurrent", "ExposureTime", "Exposure", "ReconstructionDiameter"]].median()
nuis = pd.concat([pd.get_dummies(d.yr_grp, dtype=float).add_prefix("yr="), (d.InstitutionName.astype(str) == "TIANJIN HAIHE HOSPITAL").astype(float).rename("inst_noGX"),
                  d[["XRayTubeCurrent", "ExposureTime", "Exposure", "ReconstructionDiameter"]].fillna(med)], axis=1)
clin = d[["Age", "male"] + SYM].fillna(0)
X = {"image (ResNet-18, all lung tiles)": d[["img"]], "image (lesion tiles only)": d[["img_les"]], "clinical (age, sex, 12 symptoms)": clin, "acquisition only (year, department, dose)": nuis,
     "clinical + image": pd.concat([clin, d[["img"]]], axis=1), "acquisition + clinical": pd.concat([nuis, clin], axis=1), "acquisition + clinical + image": pd.concat([nuis, clin, d[["img"]]], axis=1)}
P = {}
for k, M in X.items():
    P[k] = d[M.columns[0]].values if k.startswith("image") else oof(lr, M.reset_index(drop=True), yy)
months_both = [s for s in np.unique(st) if 0 < yy[st == s].sum() < (st == s).sum()]
inc = np.isin(st, months_both)
print(f"{len(d)} patients; {inc.sum()} of them (NTM {int(yy[inc].sum())} / TB {int((1-yy[inc]).sum())}) sit in {len(months_both)} months that contain both classes; {n_pairs(yy, st)} within-month pairs")
SLUG = {"image (ResNet-18, all lung tiles)": "image_all", "image (lesion tiles only)": "image_lesion", "clinical (age, sex, 12 symptoms)": "clinical",
        "acquisition only (year, department, dose)": "acquisition", "clinical + image": "clinical_plus_image", "acquisition + clinical": "acquisition_plus_clinical",
        "acquisition + clinical + image": "acquisition_plus_clinical_plus_image"}
out = []
for k, p in P.items():
    a = auc_ci(yy, p, 1000); s = strat_auc_ci(yy, p, st, 1000)
    out.append(dict(model=k, pooled_auc=a[0], pooled_lo=a[1], pooled_hi=a[2], within_month_auc=s[0], wm_lo=s[1], wm_hi=s[2]))
    pd.DataFrame({"case": d.case, "y": yy, "month": st, "p": p}).to_csv(f"{RES}/oof/G486-{SLUG[k]}.csv", index=False)
B = pd.DataFrame(out); print(B.round(3).to_string(index=False))
print("\npaired differences in within-month AUC (positive = first better):")
dif = []
for a_, b_ in (("clinical + image", "clinical (age, sex, 12 symptoms)"), ("acquisition + clinical + image", "acquisition + clinical"), ("clinical (age, sex, 12 symptoms)", "acquisition only (year, department, dose)"),
               ("image (ResNet-18, all lung tiles)", "image (lesion tiles only)")):
    x = strat_paired_diff(yy, P[a_], P[b_], st, 1000); dif.append(dict(a=a_, b=b_, diff=x[0], lo=x[1], hi=x[2], p=x[3]))
    print(f"  {a_}  minus  {b_}: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]  p={x[3]:.3f}")
B.to_csv(f"{RES}/stratified_models.csv", index=False); pd.DataFrame(dif).to_csv(f"{RES}/stratified_differences.csv", index=False)
print("\nage / sex inside months: median age NTM vs TB within the same months:", d[inc].groupby("y").Age.median().to_dict())

# ------------------------------------------------------------------------------------------------------------------------------ Part C
print("\n===== Part C: old mixed-scanner CNN results (324 cases), strata = scanner x month =====")
dc = pd.read_csv(f"{OUT}/diagnose_cases.csv")[["case", "y"]].merge(acq[["case", "month_id", "is_GE"]], on="case")
dc["stratum"] = dc.is_GE.astype(str) + "_" + dc.month_id
for rid, f in (("ResNet-18 tiles (classical mask)", "patchwise_resnet18_case_p.npy"), ("custom CNN tiles", "patchwise_custom_case_p.npy"), ("DenseNet-121 tiles", "patchwise_densenet121_case_p.npy")):
    p = np.load(f"{OUT}/{f}"); a = auc_ci(dc.y.values, p, 1000); s = strat_auc_ci(dc.y.values, p, dc.stratum.values, 1000)
    print(f"  {rid:34s} pooled {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]   within scanner+month {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}]   pairs {n_pairs(dc.y.values, dc.stratum.values)}")
