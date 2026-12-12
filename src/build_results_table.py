"""Build results/results.csv: ONE table of every experiment run so far, with provenance.
Each row's number is verified against the log it came from (the script stops if a snippet is not found), so nothing is typed in from memory.
Rows without a saved log are marked 'console only'. Out-of-fold predictions that exist are re-scored with bootstrap intervals (evalkit)
and copied to results/oof/ so any later comparison can be paired.
validity:  'inflated'   = mixed-scanner data, the scanner (and scan year) gives the disease away; do not quote as performance
           'GE-only'    = one scanner, but the SCAN MONTH still separates the classes (AUC ~0.80 from the date alone, docs/DATA_NOTES.md): read wm_auc,
                          the within-month AUC (each NTM compared only with TB scanned in the same month), not the pooled auc
Re-run after every new experiment: add a row to ROWS (or call log_result.append) and run this file."""
import os, re
import numpy as np, pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import StratifiedKFold
from evalkit import auc_ci, fold_auc, strat_auc_ci, n_pairs

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]; RES = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(f"{RES}/oof", exist_ok=True)


def text(name):
    b = open(f"{OUT}/{name}", "rb").read()
    t = b.decode("utf-16", errors="ignore") if b"\x00" in b[:200] else b.decode("utf-8-sig", errors="ignore")
    return re.sub(r"[ \t]+", " ", t.replace("\r", ""))


def chk(src, snippet):
    if src.startswith("console only"):
        return src
    assert re.sub(r"[ \t]+", " ", snippet) in text(src), f"{src}: snippet not found: {snippet}"
    return src


MIX, GE = "inflated", "GE-only"
rows = []


def add(rid, cohort, mix, n, inp, model, valid, auc, src, snippet="", bal=np.nan, spread=np.nan, validity=None, note=""):
    rows.append(dict(id=rid, cohort=cohort, scanner_mix=mix, n_patients=n, input=inp, model=model, validation=valid, auc=auc, auc_ci_lo=np.nan, auc_ci_hi=np.nan,
                     spread=spread, bal_acc=bal, validity=validity or (MIX if mix == "mixed" else GE), source=chk(src, snippet) if snippet or src.startswith("console") else src, notes=note))


# ---- early 100-case set (first experiments; console output only, never saved to a file) -------------------------------------------------------
C = "console only (not saved)"
for model, a, b in (("pooled logistic regression", .875, .850), ("attention MIL (pre-fix)", .882, .830), ("average of the two", .894, .840)):
    add("E100-" + model[:6], "first 100 cases", "mixed", 100, "random 16 patches/slice, frozen ResNet-50", model, "5-fold by patient, 1 split", a, C, bal=b)
for model, a, s, b in (("pooled logistic regression", .890, .012, .856), ("attention MIL (pre-fix)", .881, .017, .812), ("average of the two", .898, .010, .828), ("XGBoost", .876, .009, .822), ("CatBoost", .866, .009, .810)):
    add("E100r-" + model[:6], "first 100 cases", "mixed", 100, "random 16 patches/slice, frozen ResNet-50", model, "5-fold by patient x 5 repeats", a, C, bal=b, spread=s)
add("E100-bigmlp", "first 100 cases", "mixed", 100, "random patches, frozen ResNet-50", "509M-parameter 66-block transformer from scratch", "5-fold, 1 split, 25 epochs", .826, "big_net_100cases.log", "BigMIL 5-fold (seed 0): AUC=0.826", bal=.840)

# ---- mixed-scanner 324 -----------------------------------------------------------------------------------------------------------------------
for name, a, s, b, snip in (("logistic regression", .818, .009, .762, "logreg AUC=0.818+-0.009 bal.acc=0.762"), ("XGBoost", .823, .009, .760, "xgboost AUC=0.823+-0.009 bal.acc=0.760"),
                            ("CatBoost", .826, .007, .765, "catboost AUC=0.826+-0.007 bal.acc=0.765"), ("attention MIL (pre-fix)", .803, .012, .680, "attention MIL AUC=0.803+-0.012 bal.acc=0.680")):
    add("M324r-" + name[:6], "324 mixed", "mixed", 324, "random patches, frozen ResNet-50 pooled", name, "5-fold by patient x 5 repeats", a, "small324.log", snip, bal=b, spread=s)
for name, a, s, b, snip in (("logistic regression", .826, .006, .764, "logreg AUC=0.826+-0.006 bal.acc=0.764"), ("XGBoost", .841, .004, .764, "xgboost AUC=0.841+-0.004 bal.acc=0.764"),
                            ("CatBoost", .842, .010, .773, "catboost AUC=0.842+-0.010 bal.acc=0.773"), ("attention MIL (pre-fix)", .796, .014, .688, "attention MIL AUC=0.796+-0.014 bal.acc=0.688")):
    add("M324l-" + name[:6], "324 mixed", "mixed", 324, "lesion-scored patches (HU rule), frozen ResNet-50 pooled", name, "5-fold by patient x 5 repeats", a, "small_lesion.log", snip, bal=b, spread=s)
for tag, log, inp in (("r", "lasso.log", "random patches"), ("l", "lasso_lesion.log", "lesion-scored patches")):
    for m, a, s, b in (("Z-score LR", .766 if tag == "r" else .820, .016 if tag == "r" else .006, .720 if tag == "r" else .743), ("Z-score RF", .805 if tag == "r" else .826, .005 if tag == "r" else .003, .759 if tag == "r" else .746),
                       ("Z-score QDA", .785 if tag == "r" else .804, .008 if tag == "r" else .006, .728 if tag == "r" else .723), ("Yeo-Johnson LR", .768 if tag == "r" else .819, .019 if tag == "r" else .005, .717 if tag == "r" else .752),
                       ("Yeo-Johnson LDA", .785 if tag == "r" else .825, .012 if tag == "r" else .004, .741 if tag == "r" else .748)):
        key = {"Z-score LR": "Z_LR", "Z-score RF": "Z_RF", "Z-score QDA": "Z_QDA", "Yeo-Johnson LR": "YJ_LR", "Yeo-Johnson LDA": "YJ_LR_LDA"}[m]
        add(f"L324{tag}-{key}", "324 mixed", "mixed", 324, f"{inp}, deep features after Pearson+LASSO (paper's recipe)", m, "5-fold by patient x 3 repeats, selection inside folds", a, log, f"{key:<10} AUC={a:.3f}+-{s:.3f}".replace(f"{key:<10}", key.ljust(10)), bal=b, spread=s)
for tag, log, inp, a, b in (("r", "big_net.log", "random patches", .810, .778), ("l", "big_net_lesion.log", "lesion-scored patches", .816, .735)):
    add("B324" + tag, "324 mixed", "mixed", 324, inp + ", frozen ResNet-50", "509M-parameter 66-block transformer from scratch", "5-fold by patient, 1 split, 12 epochs", a, log, f"BigMIL 5-fold (seed 0): AUC={a:.3f}", bal=b)
for rid, name, a, b, log, snip in (("P324-r18", "ResNet-18 (ImageNet), tiles", .813, .775, "patchwise_resnet18.log", "RESULT resnet18: patient-level AUC=0.813 bal.acc=0.775"),
                                   ("P324-cnn", "custom 5-stage CNN from scratch, tiles", .801, .762, "patchwise_custom.log", "RESULT custom: patient-level AUC=0.801 bal.acc=0.762"),
                                   ("P324-d121", "DenseNet-121 (ImageNet), tiles", .818, .772, "patchwise_densenet121.log", "RESULT densenet121: patient-level AUC=0.818 bal.acc=0.772"),
                                   ("P324-r18ts", "ResNet-18 (ImageNet), tiles, TotalSegmentator mask", .805, .778, "patchwise_resnet18_ts.log", "RESULT resnet18: patient-level AUC=0.805 bal.acc=0.778")):
    add(rid, "324 mixed", "mixed", 324, "full 8x8 tile grid, classical mask" if "ts" not in rid else "full 8x8 tile grid, TotalSegmentator mask", name, "5-fold by patient, patient score = mean tile probability", a, log, snip, bal=b)
# clinical + scanner baselines on the mixed 324 set (from clinical.py console output of 2026-11-09)
for name, a in (("scanner model only (shortcut baseline)", .716), ("clinical only (age, sex, 12 symptoms)", .734), ("image only (3 CNNs averaged)", .811), ("image + clinical", .823)):
    add("C324-" + name[:7], "324 mixed", "mixed", 324, name.split(" (")[0], "logistic regression", "5-fold by patient, folds of the CNN run", a, C, note="scanner alone already reaches 0.716: the headline of this set is a shortcut")
for name, a in (("clinical only", .677), ("image only (CNN trained on mixed data, scored on GE patients only)", .632), ("image + clinical", .674)):
    add("C324ge-" + name[:7], "324 mixed, GE patients only (223)", "GE", 223, name.split(" (")[0], "logistic regression", "5-fold by patient", a, C, note="within-scanner score of models that were trained with the shortcut")

# ---- GE-only cohort (486) ----------------------------------------------------------------------------------------------------------------------
add("G486-img", "GE cohort 486", "GE", 486, "full 8x8 tile grid, TotalSegmentator mask", "ResNet-18 (ImageNet), tiles", "5-fold by patient, 15 epochs fixed", .700, "patchwise_resnet18_ts_ge.log", "RESULT resnet18: patient-level AUC=0.700 bal.acc=0.648", bal=.648)
add("G486-clin", "GE cohort 486", "GE", 486, "age, sex, 12 symptoms", "logistic regression", "same folds as the CNN", .713, "ge_eval.log", "clinical (age, sex, symptoms) 0.713 0.667", bal=.667)
add("G486-both", "GE cohort 486", "GE", 486, "image score + clinical", "logistic regression stack", "same folds as the CNN", .751, "ge_eval.log", "image + clinical 0.751 0.687", bal=.687)
add("G486-les", "GE cohort 486", "GE", 486, "automatic lesion tiles only (HU rule), TotalSegmentator mask", "ResNet-18 (ImageNet), lesion tiles", "5-fold by patient, early stopping on an inner 15% split", .674, "patchwise_resnet18_ts_ge_lesion_es.log", "RESULT resnet18: patient-level AUC=0.674 bal.acc=0.626", bal=.626,
    note="chosen epochs differed per fold (1,1,3,4,8); fold scores 0.76 0.70 0.71 0.61 0.70")
add("G486-les+c", "GE cohort 486", "GE", 486, "lesion-tile image score + clinical", "logistic regression stack", "same folds", .734, "ge_eval_lesion_es.log", "image + clinical 0.734 0.693", bal=.693)

res = pd.DataFrame(rows)

# ---- bootstrap intervals for every result whose out-of-fold predictions were saved ------------------------------------------------------------
def oof_sets():
    d324 = pd.read_csv(f"{OUT}/diagnose_cases.csv")
    names324 = d324.case.values; y324 = (np.array([n.startswith("NTM") for n in names324])).astype(int)
    fold324 = d324.fold.values
    out = {"P324-r18": ("patchwise_resnet18_case_p.npy", names324), "P324-cnn": ("patchwise_custom_case_p.npy", names324), "P324-d121": ("patchwise_densenet121_case_p.npy", names324)}
    got = {}
    for rid, (f, names) in out.items():
        p = np.load(f"{OUT}/{f}"); y = np.array([n.startswith("NTM") for n in names]).astype(int); got[rid] = (names, y, p, fold324)
    for rid, base in (("P324-r18ts", "patchwise_resnet18_ts"), ("G486-img", "patchwise_resnet18_ts_ge"), ("G486-les", "patchwise_resnet18_ts_ge_lesion_es")):
        names = np.load(f"{OUT}/{base}_cases.npy"); p = np.load(f"{OUT}/{base}_case_p.npy"); y = np.array([str(n).startswith("NTM") for n in names]).astype(int)
        fold = np.zeros(len(y), int)
        for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(names, y)):
            fold[te] = k
        got[rid] = (names, y, p, fold)
    return got


for rid, (names, y, p, fold) in oof_sets().items():
    a, lo, hi = auc_ci(y, p, 2000)
    i = res.index[res.id == rid][0]
    res.loc[i, ["auc_ci_lo", "auc_ci_hi"]] = [lo, hi]
    m, s = fold_auc(y, p, fold)
    res.loc[i, "notes"] = (str(res.loc[i, "notes"]) + f" | pooled AUC {a:.3f}, mean of fold AUCs {m:.3f} +- {s:.3f}").strip(" |")
    pd.DataFrame({"case": names, "y": y, "fold": fold, "p": p}).to_csv(f"{RES}/oof/{rid}.csv", index=False)

# ---- within-month AUC next to the pooled AUC, plus the calendar-only baselines ------------------------------------------------------------------
acq = pd.read_csv(f"{OUT}/acq_headers.csv"); acq["month_id"] = acq.year.astype(int).astype(str) + "-" + acq.month.astype(int).astype(str).str.zfill(2)
month = dict(zip(acq.case, acq.month_id)); is_ge = dict(zip(acq.case, acq.is_GE))
for c in ("wm_auc", "wm_lo", "wm_hi", "wm_pairs"):
    res[c] = np.nan


def attach(rid, names, y, p, strata):
    a, lo, hi = auc_ci(y, p, 2000); w, wlo, whi = strat_auc_ci(y, p, strata, 2000)
    i = res.index[res.id == rid][0]
    res.loc[i, ["auc_ci_lo", "auc_ci_hi", "wm_auc", "wm_lo", "wm_hi", "wm_pairs"]] = [lo, hi, w, wlo, whi, n_pairs(y, strata)]


for rid, (names, y, p, fold) in oof_sets().items():
    strata = np.array([(f"{is_ge[c]}_" if rid.startswith("P324") else "") + month[c] for c in names])
    attach(rid, names, y, p, strata)
extra = (("G486-clin", "G486-clinical.csv"), ("G486-both", "G486-clinical_plus_image.csv"))
for rid, f in extra:
    o = pd.read_csv(f"{RES}/oof/{f}"); attach(rid, o.case.values, o.y.values, o.p.values, o.month.values)
for rid, f, inp, model, note in (("G486-acq", "G486-acquisition.csv", "acquisition fields only (scan year, department, dose, exposure)", "logistic regression",
                                  "BASELINE: what the calendar and protocol alone earn; a model must beat this on wm_auc"),
                                 ("G486-acq+clin", "G486-acquisition_plus_clinical.csv", "acquisition fields + age, sex, symptoms", "logistic regression", "baseline"),
                                 ("G486-acq+clin+img", "G486-acquisition_plus_clinical_plus_image.csv", "acquisition + clinical + image score", "logistic regression", "baseline")):
    o = pd.read_csv(f"{RES}/oof/{f}")
    res.loc[len(res)] = dict(id=rid, cohort="GE cohort 486", scanner_mix="GE", n_patients=len(o), input=inp, model=model, validation="5-fold by patient (seed 0)", auc=np.nan, validity="GE-only",
                             source="results/oof/" + f, notes=note)
    res.loc[res.index[-1], "auc"] = auc_ci(o.y.values, o.p.values, 10)[0]
    attach(rid, o.case.values, o.y.values, o.p.values, o.month.values)

# ---- frozen-split results (2026-11-22): dev-only models and the single locked-test evaluation. Every number is checked against its log.
def frozen_row(rid, cohort, n, inp, model, valid, wm, lo, hi, pairs, src, snippet, pooled=np.nan, validity="dev", note=""):
    chk(src, snippet)
    res.loc[len(res)] = dict(id=rid, cohort=cohort, scanner_mix="GE", n_patients=n, input=inp, model=model, validation=valid, auc=pooled, validity=validity, source=src, notes=note,
                             wm_auc=wm, wm_lo=lo, wm_hi=hi, wm_pairs=pairs)


DEVV = "frozen dev split: repeated 5-fold by patient (partition fold_s0 for the image model)"
frozen_row("D279-clin", "GE dev 279", 279, "age, sex, 12 symptoms", "logistic regression", DEVV, .657, .583, .729, 1164, "lobe_eval.log", "clinical (age, sex, 12 symptoms) 0.657 0.583 0.729")
frozen_row("D279-lobe12", "GE dev 279", 279, "12 pre-specified per-lobe CT features", "logistic regression", DEVV, .590, .503, .672, 1164, "lobe_eval.log", "lobe features, 12 pre-specified 0.590 0.503 0.672",
           note="no gain over clinical: clinical + lobe minus clinical = +0.020 (-0.033 to +0.070); rejected, not used in the final models")
frozen_row("D279-clin+lobe", "GE dev 279", 279, "clinical + 12 lobe features", "logistic regression", DEVV, .677, .598, .754, 1164, "lobe_eval.log", "clinical + 12 lobe features 0.677 0.598 0.754")
frozen_row("D279-img", "GE dev 279", 279, "full 8x8 tile grid, TotalSegmentator mask", "ResNet-18 (ImageNet), tiles", DEVV, .675, .594, .750, 1164, "final_image_dev.log",
           "DEV out-of-fold image model: pooled AUC 0.714 | within-month AUC 0.675 [0.594, 0.750]", pooled=.714, note="out-of-fold scores in results/oof/DEV-image-resnet18.csv")
TEST = "single use of the locked temporal test (months 2018-09 or later), models trained on dev only"
for rid, name, inp, model, wm, lo, hi, pooled, snip in (
        ("T127-clin", "clinical", "age, sex, 12 symptoms", "logistic regression", .698, .572, .814, .706, "clinical 0.698 0.572 0.814 0.706 127 641"),
        ("T127-img", "image", "full 8x8 tile grid, TotalSegmentator mask", "ResNet-18 (ImageNet), tiles; trained on dev only", .746, .631, .850, .720, "image 0.746 0.631 0.850 0.720 127 641"),
        ("T127-both", "clinical+image", "clinical + logit of the image score", "logistic regression", .754, .635, .863, .744, "clinical+image 0.754 0.635 0.863 0.744 127 641")):
    frozen_row(rid, "GE locked test 127", 127, inp, model, TEST, wm, lo, hi, 641, "final_test.log", snip, pooled=pooled, validity="locked-test",
               note="paired differences: image - clinical +0.048 (-0.037 to +0.133); clinical+image - clinical +0.055 (-0.005 to +0.115); results/final_test_differences.csv")
res["benchmark_role"] = np.where(res.validity == "inflated", "do not quote", "baseline (calendar-confounded; quote wm_auc)")
res.loc[res.validity == "dev", "benchmark_role"] = "dev (frozen split, model selection only)"
res.loc[res.validity == "locked-test", "benchmark_role"] = "FINAL benchmark (locked test, used once): quote this"

res.to_csv(f"{RES}/results.csv", index=False)
print(res[res.wm_auc.notna()][["id", "model", "auc", "wm_auc", "wm_lo", "wm_hi", "wm_pairs"]].round(3).to_string(max_colwidth=46))
print("\n", len(res), "rows; OOF predictions saved for", len(list(os.scandir(f'{RES}/oof'))), "experiments")
