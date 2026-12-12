"""Step 1: why is fold 2 hard? Rebuild the CV folds, collect every patch-wise model's out-of-fold patient scores, and check whether fold 2's
failures share scanner / acquisition / clinical traits. CPU only; reads one DICOM header per patient from archive.zip."""
import os, glob, zipfile, io
import numpy as np, pandas as pd, pydicom
from dotenv import load_dotenv
from scipy.stats import mannwhitneyu, fisher_exact
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]
pd.set_option("display.width", 200)

files = sorted(glob.glob(f"{OUT}/patches_grid/*.npz"))
names = [os.path.basename(f)[:-4] for f in files]
y = np.array([n.startswith("NTM") for n in names], int)
fold = np.zeros(len(y), int)
for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(names, y)):
    fold[te] = k
models = ["resnet18", "custom", "densenet121"]
df = pd.DataFrame({"case": names, "y": y, "fold": fold, **{m: np.load(f"{OUT}/patchwise_{m}_case_p.npy") for m in models}})
df["mean_p"] = df[models].mean(axis=1)
df["wrong"] = ((df.mean_p > .5).astype(int) != df.y)
df["n_tiles"] = [len(np.load(f)["slice_idx"]) for f in files]

zf = zipfile.ZipFile(os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip"))
first = {}
for n in zf.namelist():
    if n.endswith(".dcm"):
        k = n.rsplit("/", 1)[0]; first.setdefault(k, []).append(n)
rows = []
for c in names:
    cls, case = c.split("_", 1); mem = first[f"{cls}/{case}"]
    h = pydicom.dcmread(io.BytesIO(zf.read(mem[0])), stop_before_pixels=True)
    g = lambda k: str(getattr(h, k, "")).strip()
    rows.append(dict(case=c, n_slices=len(mem), maker=g("Manufacturer"), model=g("ManufacturerModelName"), kernel=g("ConvolutionKernel"),
                     kvp=g("KVP"), thick=g("SliceThickness"), pix=round(float(h.PixelSpacing[0]), 3), contrast=g("ContrastBolusAgent") or "none",
                     inst=g("InstitutionName")))
df = df.merge(pd.DataFrame(rows), on="case")

idx = pd.read_excel(os.environ["PATIENT_INDEX"], sheet_name=None)
clin = pd.concat([idx["NTM"].assign(cls="NTM"), idx["TB"].assign(cls="TB")])
clin["case"] = clin["cls"] + "_" + clin["Number"].astype(str)
sym = [c for c in clin.columns if c not in ("Number", "Gender", "Age", "Annotation Status", "Strain Type", "cls", "case")]
clin["n_symptoms"] = clin[sym].apply(pd.to_numeric, errors="coerce").fillna(0).sum(1)
df = df.merge(clin[["case", "Age", "Gender", "n_symptoms", "Strain Type"]], on="case", how="left")
df.to_csv(f"{OUT}/diagnose_cases.csv", index=False)

print("== AUC per fold, per model")
print(pd.DataFrame({m: [roc_auc_score(df[df.fold == k].y, df[df.fold == k][m]) for k in range(5)] for m in models + ["mean_p"]}).round(3).to_string())
f2 = df[df.fold == 2]
print(f"\n== fold 2: {len(f2)} patients, wrong (mean score on wrong side of 0.5): {f2.wrong.sum()}  vs other folds: {df[df.fold != 2].wrong.mean()*len(f2):.1f} expected")
print("   wrong by class:", f2.groupby('y').wrong.sum().rename({0: 'TB', 1: 'NTM'}).to_dict(), "| other folds:", df[df.fold != 2].groupby('y').wrong.mean().round(2).rename({0: 'TB', 1: 'NTM'}).to_dict())
w = df[models].gt(.5).astype(int).ne(df.y, axis=0)
print("   do models fail on the SAME patients? patients wrong in all 3 models:", int(w.all(axis=1).sum()), "| in exactly 1:", int((w.sum(axis=1) == 1).sum()), "| total wrong-any:", int(w.any(axis=1).sum()))
print(f"   NTM score separation inside fold 2: NTM mean {f2[f2.y==1].mean_p.mean():.2f} vs TB mean {f2[f2.y==0].mean_p.mean():.2f};  other folds NTM {df[(df.fold!=2)&(df.y==1)].mean_p.mean():.2f} TB {df[(df.fold!=2)&(df.y==0)].mean_p.mean():.2f}")

print("\n== Is fold 2 different from the other folds? (numbers: medians; p from Mann-Whitney / Fisher)")
for col in ("Age", "n_symptoms", "n_tiles", "n_slices", "pix"):
    a, b = pd.to_numeric(f2[col], errors="coerce").dropna(), pd.to_numeric(df[df.fold != 2][col], errors="coerce").dropna()
    print(f"   {col:11s} fold2 {a.median():8.2f}  others {b.median():8.2f}   p={mannwhitneyu(a, b).pvalue:.3f}")
for col in ("maker", "model", "kernel", "kvp", "thick", "contrast", "inst", "Gender"):
    ct = pd.crosstab(df[col].astype(str), df.fold == 2)
    if len(ct) > 1:
        print(f"   {col}: " + "; ".join(f"{i}: {r[True]} in fold2 / {r[False]} others" for i, r in ct.iterrows()))
print("\n== What do the WRONG patients (all folds) have in common? wrong vs right")
for col in ("Age", "n_symptoms", "n_tiles", "n_slices"):
    a, b = pd.to_numeric(df[df.wrong][col], errors="coerce").dropna(), pd.to_numeric(df[~df.wrong][col], errors="coerce").dropna()
    print(f"   {col:11s} wrong {a.median():8.2f}  right {b.median():8.2f}   p={mannwhitneyu(a, b).pvalue:.3f}")
for col in ("kernel", "thick", "model", "Strain Type"):
    ct = pd.crosstab(df[col].astype(str), df.wrong)
    if len(ct) > 1:
        print(f"   {col}: " + "; ".join(f"{i}: {r.get(True,0)}/{r.sum()} wrong" for i, r in ct.iterrows()))
print("\n== Fold 2 worst patients")
print(f2.assign(err=(f2.y - f2.mean_p).abs()).sort_values("err", ascending=False)[["case", "y", "mean_p", "Age", "Gender", "n_symptoms", "n_tiles", "kernel", "thick", "Strain Type"]].head(10).round(2).to_string(index=False))
