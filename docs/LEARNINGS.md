# What we learned (project TB vs NTM on chest CT, 2026-11-21 to 2026-12-12)

One page per topic, written so that a person who was not there can use it. Numbers are within-month AUCs (see `docs/PROJECT_GUIDE.md`) unless stated otherwise; sources are named so that every claim can be checked.

## 1. About the data
- **The calendar is a shortcut.** On the GE scanner 811 of 835 TB scans were made in 14 months (Nov 2017 to Dec 2018); NTM scans are spread over 2014 to 2019. Scan date alone: AUC 0.81; all acquisition fields: 0.83; after conditioning on the month: 0.55 (0.49 to 0.60), so no second shortcut remains (`docs/DATA_NOTES.md` sections 3-4, `results/shortcut_*.csv`, `results/stratified_*.csv`).
- **The scanner is the same shortcut in another form.** In the first 324-patient mixed-scanner set 92 % of the non-GE scans were NTM. Restricting to one scanner removed it; the calendar was the deeper cause.
- **Our headline was wrong three times, each time found only after it was reported:** 0.89 (first 100 patients, a small-sample optimum), 0.84 (scanner shortcut), 0.75 (calendar shortcut). Honest level on this data: 0.65 to 0.77, with intervals of +-0.06 (dev) to +-0.10 (test). `docs/CHECKLIST.md` is the list of checks that came out of it.
- **Nine scans are stored twice with opposite labels** (`results/duplicate_scans.csv`, `docs/DATA_NOTES.md` section 9). Found by accident while picking example images; a hash of every patient's saved tiles finds them. Always hash images for duplicates before making a split.
- **The "annotated lesions" of the dataset paper are not in the public download** (240 cases are described; the file listing of both Kaggle datasets has no annotation files). The 198 GB NIfTI dataset holds the same patients, clipped to a lung window, without dates: it adds no patients.
- **Anonymisation is incomplete:** names and IDs are empty, but some headers carry a birth date and every sampled header an accession number. Treat the raw data as private. Both Kaggle datasets are CC BY 4.0.
- **Clinical data is limited to age, sex and 12 symptoms.** NTM patients are older (median 58 against 47 within the same months), so the image model partly measures age (Spearman 0.37 within TB, 0.53 within NTM).

## 2. About the metric
- Within-month AUC: pair every NTM patient only with TB patients of the same month; a calendar-only score gets exactly 0.50 (unit-tested). Stratified bootstrap inside every month-and-class cell: 6.0 % false alarms at a nominal 5 % (`src/calib_check.py`), i.e. the intervals are about 5 % too narrow, and they leave out the variance of re-training.
- Compare models only with PAIRED differences on identical predictions; "different" means the difference interval excludes 0.
- With 130 NTM patients the interval is about +-0.06; with 77 NTM patients about +-0.10; the "fresh" 244 test patients have only 43 comparable pairs, so their numbers say almost nothing.
- Folds are noisy: about 25 NTM per fold, fold scores swing by +-0.12 (an early fold gave 0.79, the next 0.56). Never report one fold.

## 3. About the models (all on the 671 dev patients; sources `docs/PLAN_V2_RESULTS.md`, `results/results.csv`)
| what | within-month AUC | verdict |
|---|---|---|
| clinical logistic regression (age, sex, 12 symptoms) | 0.641 | strong baseline: every image result must be shown next to it |
| ResNet-18 on 64x64 lung tiles, mean tile probability (C) | 0.648 | the image model of the final stack |
| slice-context CNN (J, whole slice as 3-channel input) | 0.675 | best single image model, not significantly better than C |
| attention-MIL CNN (M) | 0.642 | same level |
| clinical + C (equal weights) | 0.695 | selected by the pre-written rule (+0.052, +0.007 to +0.099) |
| clinical + C + J + M | 0.709 | not used: the rule had already selected C |
| per-lobe and body features, CT-FM embeddings | 0.553 to 0.59 | no gain (+0.020, -0.033 to +0.070) |
| XGBoost on clinical data | 0.603 | worse than logistic regression |
| sixteen fitted ensembles (stacking, boosting chains, trees) | 0.571 to 0.699 | none beat the plain average |
- Three different image architectures reach 0.64 to 0.68 and agree: the limit is the data (130 NTM patients), not the model. Training on half of the patients did not lower the score; month-matching and lesion-focused pooling (top 25 % tiles) changed nothing.
- The image adds about +0.05 to the clinical data. On the 371-patient test the gain is +0.055 (+0.006 to +0.109); on the 127-patient first test it was +0.055 (-0.005 to +0.115).
- Training rule that mattered conceptually: month-matched sample weights, w = n_month / (2 x n_(class, month)), so that inside every month both classes weigh the same and the network gains nothing from learning the date.
- Tried and dropped on cost, not on results: TotalSegmentator nodule/effusion/vessel tasks (more than 5 minutes per patient), MEDPSeg and COLIPRI (never run at scale).

## 4. About the working method (this is what made the final number believable)
- **Write the plan before the evaluation.** `docs/PLAN_V2.md` lists candidates and decision rules and every addendum is dated and committed before its components were evaluated. Rule 2: a component enters only if the paired interval is entirely above 0.
- **A locked test is used once.** Both tests are spent, the second also contains the 127 patients of the first (a flagged second look). Whatever came out was reported, including the small "fresh" subset.
- **Keep a log for every number**, and rebuild the results table from the logs (`src/build_results_table.py`); an independent audit of 248 claims in the report found 14 mistakes, all fixed.
- **Say what the number is not:** single hospital, single scanner, one collection window for TB, internal validation only.
- Early optimism is common: look at every fold, every seed, and the baseline next to the model.

## 5. About running it (machine lessons)
- 16 GB RAM is the limit: run lung segmentation in at most 2 shards, one training job at a time; Windows reached its memory commit limit during the heavy runs. Never size a page file from "usage" alone, look at the commit charge.
- TotalSegmentator patches nnU-Net lazily and starts about 15 worker processes per call; `src/seg_ts_fast.py` fixes this and must be imported first. Every script that starts processes needs `if __name__ == "__main__":` (a missing guard once exhausted the memory).
- `lobe_pass.py` skips patients it has already processed, so it does not rebuild the 61 GB of cached crops; use `rebuild_crops.py` (checked: the rebuilt crops reproduce the stored lung features exactly).
- The 72 GB archive is read in place (`src/zip_load.py`); lossless-JPEG decoding is the cost (about 15 s per patient). A transient cuDNN error killed a GPU run once: use retry wrappers (`launchers/run_py_retry.ps1`).
- Library traps: pandas 3 `groupby.apply` drops the grouping column; `str.replace` can silently change nothing (assert the match count).
- Hugging Face: a free account holds 100 GB of private data; upload very large files in parts (we used 73 parts of 1 GB with checksums and a restartable uploader); uploads can hang silently, so use a stall watchdog and make them resumable. Brief Wi-Fi drops caused most of the slowdowns, and after nine days without a restart Windows held 5 GB of kernel memory (probably a leaking driver) until the laptop was restarted.

## 6. About presenting the work
- Lead with the date problem and the fair metric; the 0.766 is the corrected number, 0.84 is the inflated one. Quote the interval every time.
- What is NOT new (checked in the full text of six papers on 2026-12-02): testing on later patients (Li et al. 2025 tested on 59 later patients of the same hospital); using one scanner type per hospital (Zheng et al.). What we could not find in those papers: the scan-date finding, the same-month AUC for this task, and a plan written before the test.
- Do not call the date effect "instrument drift": on the GE scanner the software, 120 kV and kernel stayed the same over the years; the problem is confounding by the scan period.
- For examiners from mechanical engineering: Hounsfield units are a physical density measurement (density = 1000 + HU kg/m3); a CT of a patient is industrial CT / non-destructive testing; "same-month comparison" is blocking in the design of experiments; the classifier is a fault-diagnosis model. Density is the property; stiffness and strength were never measured.
- Operating point on the test (threshold from dev): sensitivity 53 %, specificity 76 %, accuracy 71 %, while always answering "TB" gives 79 %: the model is a second opinion, not a diagnosis.
