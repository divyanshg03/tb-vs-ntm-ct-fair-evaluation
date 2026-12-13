# TB vs NTM lung disease on chest CT

Goal: tell pulmonary tuberculosis (TB) from nontuberculous mycobacterial lung disease (NTM-PD) on chest CT, and say honestly how well it can be done on the public
Tianjin Haihe dataset (Sci Data 2025;12:533; 430 NTM and 871 TB scans). Reference paper in the project folder: Zheng et al. 2026, Front Med (radiomics, external AUC 0.823).

## Where we stand (2026-12-01)
| | pooled AUC | **within-month AUC** (the fair one) |
|---|---|---|
| first 100 patients, random split | 0.89 | not measurable |
| 324 patients, mixed scanners, best model | 0.84 | 0.61 to 0.66 (CNNs) |
| GE scanner only, 486 patients: image (ResNet-18) | 0.70 | 0.645 (0.58 to 0.71) |
| GE scanner only: clinical (age, sex, 12 symptoms) | 0.71 | 0.685 (0.62 to 0.75) |
| GE scanner only: image + clinical | 0.75 | 0.715 (0.65 to 0.78) |
| **Locked test, 127 new patients (single use)**: image | 0.72 | **0.746 (0.63 to 0.85)** |
| Locked test: clinical (age, sex, symptoms) | 0.71 | **0.698 (0.57 to 0.81)** |
| Locked test: image + clinical | 0.74 | **0.754 (0.64 to 0.86)** |
| **Test v2, 371 patients from 2018-09 (single use, 2026-12-01; the 127 included)**: image (ResNet-18 tiles, 2 seeds) | 0.67 | **0.726 (0.63 to 0.81)** |
| Test v2: clinical | 0.64 | **0.711 (0.61 to 0.80)** |
| Test v2: image + clinical (equal-weight sum of standardised scores) | 0.70 | **0.766 (0.66 to 0.86)**; minus clinical +0.055 (+0.006 to +0.109) |

Why the difference: the diseases were scanned in different periods. On the GE scanner, almost all scans before Oct 2017 and after Dec 2018 are NTM and almost all scans in between are TB,
so the scan date alone gives AUC 0.80 and all acquisition fields 0.82 (`docs/DATA_NOTES.md`). The within-month AUC compares each NTM patient only with TB patients scanned in the same month,
so the calendar cannot help (a calendar-only score gets exactly 0.50). On it, acquisition fields fall to chance (0.55) and the best honest result is about 0.7 +- 0.06; the single-use locked test confirms 0.70 to 0.75 (+-0.11, 127 patients). Per-lobe features added nothing (+0.02, interval -0.03 to +0.07).

## Layout
```
src/            all scripts (one purpose each; docstring at the top says what and how)
results/        results.csv (every experiment, with its source log), oof/ (out-of-fold predictions), shortcut_*.csv, stratified_*.csv
splits/         the FROZEN benchmark split (dev 279 patients / locked temporal test 127). Do not edit.
docs/           DATA_NOTES.md (what is wrong with the data), CHECKLIST.md (rules before quoting a number)
launchers/      the one-off PowerShell chains used for the long runs so far (historical record)
output/         big artefacts (patches, features, masks, logs); git-ignored, regenerable
requirements.txt  Python 3.13 environment (.venv, git-ignored)
```
Large inputs: `D:\BTP_PROJ_AFM\archive.zip` (72 GB DICOMs, read in place by `src/zip_load.py`), `dataset_subset/PatientIndex.xlsx`. Open-source model weights live on `E:\AI_Models\`.

## Frozen decisions (do not add models without a written reason)
- Image model: ResNet-18 (ImageNet) trained on 64x64 lung tiles, patient score = mean tile probability (`src/train_patchwise.py`).
- Clinical model: logistic regression on age, sex, 12 symptoms (`src/patient_index.py` for the cleaned table).
- Extra signal tested and rejected on dev: per-lobe disease features (`src/lobe_features.py`, `src/lobe_pass.py`, `src/lobe_eval.py`): clinical + 12 lobe features minus clinical = +0.020 (-0.033 to +0.070), so they are NOT in the final models;
  CT foundation-model features were not pursued (rule: only if lobe features show signal). Details: `docs/DATA_NOTES.md` section 7.
- Final evaluation (written down BEFORE the locked test was opened, 2026-11-22): models trained on the 279 dev patients only: clinical (logistic regression), image (ResNet-18, `src/final_image.py`), clinical + image (logistic regression on the clinical
  features and the logit of the dev out-of-fold image score). Metric: within-month AUC with 95 % bootstrap interval, paired differences against clinical, on the 127 locked-test patients (46 NTM / 81 TB, months 2018-09 or later).
  Run once: `ALLOW_LOCKED_TEST=1 python src/final_image.py test` then `ALLOW_LOCKED_TEST=1 python src/final_eval.py` (`--dry-run` checks the plumbing on dev only). Whatever comes out is reported; nothing is re-tuned afterwards.
- Metric: within-month AUC with bootstrap interval (`src/evalkit.py`); splits: `src/splits.py`.

## Plan v2 (2026-11-22): raising the fair score
Written down before any v2 model was evaluated: `docs/PLAN_V2.md` (split `splits/ge1078_split.csv` on all 1,078 GE patients, candidate list, decision rules). The v1 test is a spent resource; v2 test (371 patients) contains the 127 already-seen ones as a flagged second look.
Done 2026-12-01 (`docs/PLAN_V2_RESULTS.md`): on the 671 dev patients the tile CNN (0.648), a new slice-context CNN (`src/train_slice.py`, 0.675) and attention-MIL (0.642) all score alike; clinical + tile CNN (0.695) was selected by the pre-written rule, and sixteen fitted ensembles (XGBoost, AdaBoost, gradient boosting, decision trees, boosting chains; `src/stack_fit.py`, `src/boost_chain.py`, `src/boost_four.py`) did not beat that plain average.
The v2 test was opened once (`src/final_eval_v2.py`, `results/final_v2_test.csv`); it is now spent too, so a new clean test needs new data (a second hospital).

Duplicate scans (found 2026-12-02, `docs/DATA_NOTES.md` section 9, `results/duplicate_scans.csv`): 9 scans of the GE cohort are stored twice in the public archive, once as NTM and once as TB (4 pairs in dev, 5 pairs in the v2 test). Without the 10 test patients clinical + image is 0.757 (0.653 to 0.859) instead of 0.766. Drop both members of every pair before any retraining.

## Reproducing
```
python src/acq_headers.py          # DICOM header table (1 min)
python src/shortcut_check.py       # which non-image fields predict the disease
python src/rescore_stratified.py   # within-month re-scoring
python src/build_results_table.py  # results/results.csv from the logs
```
Provenance warning: scripts were edited in place before the first commit (`git log` starts 2026-11-21), so older results are only approximately tied to the code.

## Running on another machine (Linux GPU node)
Code: this repository. Derived data (the essential part of `output/`, about 2 GB): public Hugging Face dataset `divyanshg03/tb-vs-ntm-ct-fair-evaluation-data` (commands in `docs/PROJECT_GUIDE.md` and `docs/START_HERE.md`). Machine-specific paths are environment variables (`src/paths.py`: BTP_CACHE, AI_MODELS; ARCHIVE_ZIP, OUTPUT_DIR, PATIENT_INDEX in `.env`). The raw CT archive is on Kaggle (`damianhan/dicom-dataset`, CC BY 4.0); some of its DICOM headers carry birth dates and accession numbers, so do not re-publish it.

## Known limits
Single hospital, single collection window for TB, internal validation only; no lesion annotations (the public release lists none); clinical data limited to age, sex and 12 symptoms.

## Authors
Two students of one B.Tech project, [@divyanshg03](https://github.com/divyanshg03) and [@Venkatesh1410](https://github.com/Venkatesh1410), worked on it together throughout.

## About this public copy
A single-commit copy (2026-12-12) of the project repository. Left out: the full thesis and the review deck (they carry personal details) and the scripts that upload to private storage. Everything needed to read, check and rerun the experiments is here: code, frozen splits, every result table and log, the plan with its decision rules (`docs/PLAN_V2.md`) and the lessons (`docs/LEARNINGS.md`). Please cite the dataset paper (Sci Data 2025;12:533). The code is under the MIT licence (`LICENSE`); the derived data are CC BY 4.0 like the original dataset.
