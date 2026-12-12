# Data notes (checked 2026-11-21)

Everything here is measured on our local copy of the public "Mycobacterial CT Imaging Dataset" (Tianjin Haihe Hospital; Sci Data 2025;12:533; Kaggle damianhan/dicom-dataset).
Scripts: `src/acq_headers.py`, `src/shortcut_check.py`, `src/rescore_stratified.py`. Tables: `results/shortcut_*.csv`, `results/stratified_*.csv`.

## 1. What the archive contains
- 1,301 chest CTs: 430 NTM, 871 TB. Scanner: GE BrightSpeed 1,078 (243 NTM / 835 TB), Toshiba/Canon Aquilion 174 (149 NTM / 25 TB), Siemens SOMATOM 49 (38 NTM / 11 TB).
- Our copy has only the DICOM scans and `PatientIndex.xlsx`. The public Kaggle release also has 3D NIfTI versions and, reportedly, doctor-drawn lesion masks for 240 patients. We checked 2026-11-14: the nifti-dataset listing (1,301 volumes + 3 scripts) contains NO annotation files, so the masks are not publicly downloadable; they would have to be requested from the authors (corresponding address in the Sci Data paper).
- The second Kaggle dataset, `damianhan/nifti-dataset` (checked again 2026-11-23, file listing summed), holds the SAME 1,301 patients (871 TB, 430 NTM) as preprocessed 3D volumes: uncompressed `.nii` files of 1 mm isotropic voxels, 50 to 270 MB each, **198 GB unpacked** (Kaggle lists 65.5 GB compressed), plus 3 preprocessing scripts. The values are the lung window (level -600 HU, width 1500, i.e. -1350 to +150 HU) scaled to [0, 1]; on Case_001 (391 x 391 x 310 voxels) 21.7 % of the voxels are exactly 0 (air) and 3.4 % exactly 1 (everything above +150 HU is clipped). The DICOM header (scan date, scanner) is gone. It adds no patients and no lesion masks (its subtitle says "... and Annotation Dataset", but the listing has no annotation files), so the pipeline keeps using the DICOM archive (raw HU plus headers).
- Licence: both Kaggle datasets are CC BY 4.0 (Kaggle metadata, 2026-11-23; the Sci Data paper says the same for all versions). Derived data may therefore be shared with attribution (cite Sci Data 2025;12:533).
- Anonymisation of the DICOM headers is incomplete (40 randomly sampled files, 2026-11-28): names, patient IDs, addresses and phone numbers were empty, but 3 files carried a birth date and all 40 an accession number. The derived data holds none of these fields. Keep copies of the raw scans private.

## 2. Patient index problems (no effect on any reported result)
- NTM sheet: no rows for Case_226 / Case_227; two conflicting rows (different age and species) each for Case_252 / Case_253. The correct row cannot be recovered, so `src/patient_index.py` drops both rows of the ambiguous IDs.
- TB sheet: 3 blank rows and a legend line typed in the ID column.
- All four affected scans are on non-GE scanners and were never in the 324-, 486- or 1,078-patient working sets; `output/clinical_merged.csv` has no duplicated rows. Use `patient_index.load_clinical()` for any new work.

## 3. THE main finding: the diseases were scanned in different periods
Scan date (DICOM StudyDate) of the GE scans, per month (NTM / TB):
- before Oct 2017: almost only NTM (about 1 to 13 NTM per month, 0 to 5 TB);
- Nov 2017 to Dec 2018: almost only TB (4 to 24 % of scans are NTM);
- Jan to Apr 2019: almost only NTM again.
So TB is essentially one 14-month collection window; NTM is spread from 2014 to 2024 (non-GE NTM: 2019 to 2024).

How well do fields that say nothing about the lungs predict the disease? (GE patients, cross-validated AUC, `results/shortcut_univariate.csv`)

| Predictor (no image used) | 1,078 GE patients | 486-patient cohort |
|---|---|---|
| scan date (days) | 0.813 | 0.801 |
| scan year | 0.750 | 0.753 |
| all acquisition fields together | 0.827 | 0.822 |
| dose / exposure fields | 0.603 | 0.614 |
| geometry fields | 0.577 | 0.569 |
| scanner model (all scanners, 324 set) | 0.716 | |

Consequences:
1. Every pooled AUC measured on this data is inflated by the calendar. The scanner shortcut found earlier (in the 324-patient set 92 % of non-GE scans are NTM; 84 % in the whole archive) is one instance of the same problem.
2. The fair metric is the WITHIN-MONTH AUC (`evalkit.strat_auc`): each NTM patient is compared only with TB patients scanned in the same month. A calendar-only score gets exactly 0.50 on it (unit-tested). After conditioning on month, all acquisition fields together fall to 0.548 (0.493 to 0.600), so no second shortcut remains (`results/stratified_residual_shortcuts.csv`).

## 4. Honest numbers (GE cohort of 486, 406 of whom sit in months that contain both classes: 163 NTM, 243 TB, 1,805 pairs)
| Model | pooled AUC | within-month AUC (95 % interval) |
|---|---|---|
| image: ResNet-18 on all lung tiles | 0.700 | 0.645 (0.576 to 0.707) |
| image: ResNet-18 on automatic lesion tiles | 0.674 | 0.647 (0.579 to 0.712) |
| clinical: age, sex, 12 symptoms | 0.713 | 0.685 (0.622 to 0.748) |
| acquisition fields only | 0.795 | 0.555 (0.490 to 0.618) |
| clinical + image | 0.751 | 0.715 (0.647 to 0.778) |

- clinical + image minus clinical alone: +0.030 (-0.012 to +0.069), not distinguishable from zero.
- The old mixed-scanner CNN results (pooled 0.80 to 0.82) fall to 0.61 to 0.66 within scanner and month (`results/stratified_models.csv`, rescore log).
- Are the intervals honest? `src/calib_check.py` (log `output/calib_check.log`) feeds pure-noise scores through the real dev structure (279 patients, 16 months, 117 NTM) 150 times. The true spread of the within-month AUC of noise is 0.045, so a correct 95 % interval is about 0.177 wide. Our bootstrap (resampling inside every month-and-class cell) gives width 0.168 and a false-alarm rate of 6.0 % (nominal 5 %, simulation error +-1.8 %); a class-stratified patient bootstrap gives 3.3 % and a plain patient bootstrap 4.7 %. So the quoted intervals are about right, perhaps 5 % too narrow; they do not include the uncertainty from re-training the model.
- Other nuisance: the image score follows age (Spearman 0.37 within TB, 0.53 within NTM) and is weakest for patients 45 or younger (0.59). NTM patients are older (median 58 against 47 within the same months), which is a real clinical difference but means "age" is partly what the image model measures.

## 5. Consequences for the published literature (hypothesis, not verified)
Studies that use this archive with random splits and report AUC 0.79 to 0.90 almost certainly profit from the calendar and scanner shortcuts, because none of them reports scan date or scanner per class. We could not check their code. What we can say is that our own pooled number moves from 0.84 to 0.65 once the calendar is controlled.

## 6. Rules that follow
- Never quote a pooled AUC from this archive without the within-month AUC next to it.
- The frozen split is `splits/ge486_split.csv` (see `splits/README.txt`): dev (279 patients, months before 2018-09) and a locked temporal test (127 patients, 2018-09 onward) evaluated once at the very end.
- Earlier experiments on the 486 cohort looked at all 486 patients (classical vs TotalSegmentator mask, all-lung vs lesion tiles, 15 fixed epochs, early stopping on inner splits). They are baselines, not final models. The final models are re-trained on dev only.

## 7. Per-lobe features and the dev-only image model (2026-11-22, dev patients only: 279 patients, 117 NTM / 162 TB, 1,164 within-month pairs)
Pass: TotalSegmentator 3 mm model on our own lung crop, CPU only (`src/lobe_pass.py`, features in `output/lobe_feats/`, cropped CTs cached on E:). A bug cost half the time: nnU-Net started about
15 'spawn' worker processes per patient (TotalSegmentator patches nnU-Net lazily and overwrote our single-process patch); fixed in `src/seg_ts_fast.py` (identical labels, 36 s instead of 55 s per patient) and the pass ran as 2 parallel shards.
Quality control: 2 of 279 segmentations failed (NTM_Case_081, NTM_Case_429: 552 ml and 17 ml of lung) because the lung air is connected to the outside air, so our crop missed the lungs. A class-blind anatomical
rule (less than 1,500 ml of lung found -> segment the whole CT) re-did them correctly; the evaluation before and after the fix is the same (+0.019 and +0.020 below; `results/lobe_*_before_qc.csv`).
Eleven more patients have a very small right middle lobe (< 3 % of the lung) and three (TB_057, TB_151, TB_786) have implausible lobe shares (probably destroyed or collapsed lung); all were kept.

| Model (dev, repeated 5-fold, within-month AUC) | AUC (95 % interval) |
|---|---|
| clinical: age, sex, 12 symptoms | 0.657 (0.583 to 0.729) |
| 12 pre-specified lobe features alone | 0.590 (0.503 to 0.672) |
| all 70 lobe features (exploratory, strong penalty) | 0.649 (0.566 to 0.728) |
| clinical + 12 lobe features | 0.677 (0.598 to 0.754) |
| image (ResNet-18, out-of-fold, one partition; `src/final_image.py dev`) | 0.675 (0.594 to 0.750); pooled 0.714 |

- clinical + 12 lobe features minus clinical: **+0.020 (-0.033 to +0.070), p = 0.44**: the lobe features add nothing measurable. Exploratory all-features version: +0.023 (-0.053 to +0.101).
- The classic location signs do not separate the diseases within a month: right-middle-lobe share of abnormal tissue 0.532 (0.445 to 0.620), upper-lobe share 0.482 (0.402 to 0.567). The strongest single feature is the emphysema fraction
  (lung_frac_emph 0.618, 0.540 to 0.685, higher in NTM), which overlaps with age (NTM patients are older); about 70 features were tried, so treat it as a lead, not a finding.
- Pre-registered rule: lobe features enter the final model only if the interval of 'clinical + 12 lobe features minus clinical' is above 0. It is not, so no lobe features in the final model, the 127 locked-test patients were not
  segmented, and no CT foundation-model features were extracted (README: only if lobe features show signal).
- Calibration of the bootstrap intervals: see section 4 (`src/calib_check.py`).

## 8. Final evaluation on the locked temporal test (2026-11-22, single use)
The protocol was written into the README and committed before the test was opened (commit c3a1e59). Models trained on the 279 dev patients only: clinical logistic regression, ResNet-18 image model (`src/final_image.py`), and
clinical + image logistic regression (dev rows use the out-of-fold image score). Test: 127 patients (46 NTM / 81 TB) scanned 2018-09 or later, 641 within-month pairs. Script `src/final_eval.py`, log `output/final_test.log`,
tables `results/final_test.csv`, `results/final_test_differences.csv`.

| Model | within-month AUC (95 % interval) | pooled AUC |
|---|---|---|
| clinical: age, sex, 12 symptoms | 0.698 (0.572 to 0.814) | 0.706 |
| image: ResNet-18 on lung tiles | 0.746 (0.631 to 0.850) | 0.720 |
| clinical + image | 0.754 (0.635 to 0.863) | 0.744 |

- image minus clinical: +0.048 (-0.037 to +0.133), p = 0.26. clinical + image minus clinical: +0.055 (-0.005 to +0.115), p = 0.07.
- Reading: the image model carries real signal (lower end of its interval 0.63, well above 0.5) and is at least as good as age, sex and symptoms. Adding the image to the clinical data gains about 0.05, but the interval includes 0:
  suggestive, not established. The test values are a little higher than the dev estimates (image 0.675, clinical 0.657) but all intervals overlap widely (+-0.06 on dev, +-0.11 on test), so the difference cannot be told from chance.
- Pooled and within-month AUC are close on this window because both diseases were scanned side by side in these months, so the calendar gives little away here.
- The honest level to quote for this dataset: within-month AUC about 0.70 to 0.75 with an uncertainty of +-0.11 on 127 patients. Nothing was changed after seeing these numbers.

## 9. The same scan stored twice, once as NTM and once as TB (found 2026-12-02)
While picking example images for the deck we found two test patients with identical images. A hash of every patient's saved lung tiles (`output/patches_grid_ts2`, all 1,078 GE patients) finds 9 such pairs: in each pair an NTM case and a TB case have byte-identical tiles (the DICOM acquisition fields match too), while their clinical records (age, sex, symptoms) differ. List: `results/duplicate_scans.csv`.
- Every pair sits in one month and on one side of the split (4 pairs in dev, 5 pairs = 10 patients in the v2 test), so there is no leak between training and test. It is label noise: the same image is labelled both ways.
- Sensitivity check on the saved v2 test scores (post hoc, nothing re-tuned; the pre-registered numbers stay the reported ones): without the 10 test patients (361 left, 72 NTM) within-month AUC clinical 0.696 (0.599 to 0.793), image 0.719 (0.622 to 0.811), clinical + image 0.757 (0.653 to 0.859); clinical + image minus clinical +0.060 (+0.001 to +0.121). All 371: 0.711, 0.726, 0.766, +0.055.
- Rule: drop both members of every pair before any retraining; only the GE cohort was checked, the other scanners were not.
