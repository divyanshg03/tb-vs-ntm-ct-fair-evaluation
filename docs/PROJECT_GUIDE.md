# Project guide: TB vs NTM lung disease on chest CT (final state, 2026-12-12)

The essentials for anyone who joins or takes over the work: what was done, the rules that keep the numbers honest, where everything is and how to run it. Read this first, then `docs/LEARNINGS.md`.
The project is a two-person B.Tech project. Explain results in plain language, give every number with its interval, and say so when a result is uncertain, negative or missing.

## The project in 8 lines
1. Task: tell pulmonary tuberculosis (TB) from nontuberculous mycobacterial lung disease (NTM-PD) on a chest CT. Data: public Tianjin Haihe dataset (Sci Data 2025;12:533), 1,301 CTs (430 NTM / 871 TB). Working cohort: the 1,078 CTs of ONE scanner (GE BrightSpeed: 243 NTM / 835 TB).
2. Key finding: the scan date alone predicts the disease (AUC 0.80), because 97 % of the GE TB scans were made between Nov 2017 and Dec 2018 while NTM scans are spread over 2014 to 2019. Every ordinary ("pooled") AUC on this data is inflated by the calendar.
3. The fair metric is the **within-month AUC**: each NTM patient is compared only with TB patients scanned in the same month (a calendar-only score gets exactly 0.50), with a stratified bootstrap 95 % interval; differences between models are PAIRED on identical predictions (`src/evalkit.py`).
4. Models: clinical logistic regression (age, sex, 12 symptoms); image = ResNet-18 on 64x64 lung tiles (patient score = mean tile probability, 2 seeds, month-matched sample weights); final model = sum of the two standardised scores. Lungs are found automatically (TotalSegmentator); nothing is drawn by hand.
5. Final result (test v2, opened ONCE on 2026-12-01; 371 patients, 77 NTM; `results/final_v2_test.csv`, `docs/PLAN_V2_RESULTS.md`): clinical 0.711 (0.613 to 0.802), image 0.726 (0.629 to 0.813), clinical + image **0.766 (0.659 to 0.863)**; gain over clinical +0.055 (+0.006 to +0.109). First locked test (127 patients, 2026-11-22): 0.698 / 0.746 / 0.754.
6. Nine scans are stored twice in the public archive with opposite labels (`results/duplicate_scans.csv`). Without those 10 test patients: 0.696 / 0.719 / 0.757, gain +0.060. The pre-registered 0.766 stays the headline; the other is a sensitivity check.
7. Honest reading: the image adds about +0.05 to the clinical data; the limit is the data (130 NTM patients for development), not the model; it is not good enough for a clinic (at one cut-off it finds 41 of 77 NTM and 223 of 294 TB).
8. Both tests are spent. A new clean test needs new data (another hospital or a later period). A report and a deck exist but are not part of this public copy.

## Rules (each exists because breaking it once cost a wrong headline: AUC 0.89 was a small-sample optimum, 0.84 a scanner shortcut, 0.75 a calendar shortcut)
1. Never quote a pooled AUC without the within-month AUC and an interval next to it, and never in a title or headline.
2. The splits in `splits/` are frozen. Develop and choose on the dev patients only (`splits.dev2()`: 671 patients, 130 NTM). The two tests are spent: do not evaluate, tune or train on them. `final_eval_v2.py` refuses to run twice; do not work around that.
3. Write the plan and the decision rule into `docs/PLAN_V2.md` (as an addendum, committed) BEFORE evaluating anything new. A component enters a stack only if the paired difference interval is entirely above 0 (rule 2 of that file). Report what comes out, including lower numbers.
4. Drop both members of the 9 duplicate pairs before any retraining. Hash images to look for duplicates before making any new split.
5. Every number must come from a saved log or table (`results/`, `output/*.log`, `src/build_results_table.py`). Never invent, round up or recall numbers from memory; anything run without a saved log does not count.
6. Fit preprocessing and feature selection inside the training folds only. With about 25 NTM patients per fold, one fold swings by +-0.12: judge by all folds, and use at least 3 seeds before claiming an image-model gain.
7. Privacy: the raw DICOM headers still carry some birth dates and hospital accession numbers (as published). Keep the raw data in private places, never commit `.env`, tokens or raw data, never paste patient-level data into a public service.
8. Agree with the project team before installing new packages or downloading new model weights.

## Repository map
```
src/        scripts, each starts with a docstring (what, how). Key ones:
            evalkit.py (metrics, bootstrap, paired differences)   splits.py (frozen splits; dev2(), test2() needs ALLOW_TEST2=1)
            eval_v2.py (clinical and other components, stacks, paired comparisons)   train_v2.py (tile CNN; MODE=mil for attention-MIL)   train_slice.py (slice-context CNN)
            stack_fit.py, boost_chain.py, boost_four.py (fitted ensembles, none beat the plain average)   final_eval_v2.py (the single-use test: SPENT)   night_eval.py (scoreboard)
            lobe_pass.py (lungs, lobes, tiles)   rebuild_crops.py   zip_load.py (reads the 72 GB archive in place)   patient_index.py (clean clinical table)   build_results_table.py
splits/     ge486_split.csv (v1), ge1078_split.csv (v2), README.txt
results/    results.csv (every experiment with its log), final_v2_test.csv, final_test.csv, duplicate_scans.csv, shortcut_*.csv, stratified_*.csv, oof_v2/ (out-of-fold scores), ensembles_dev/
docs/       DATA_NOTES.md (what is wrong with the data, sections 1-9)   PLAN_V2.md (the contract: candidates, decision rules, addenda)   PLAN_V2_RESULTS.md (results log)
            CHECKLIST.md (before any number goes into a report)   LEARNINGS.md (what we learned)   START_HERE.md (for a newcomer)   HANDOVER.md (infrastructure details; its status table is from 2026-11-22)
            research/methods_review.md (literature review of methods)
report/     BTP_Progress_Report.pdf (2 pages), the figures and the scripts that draw them (report/README.md)
launchers/  Windows PowerShell launchers (history)
output/     large derived data, git-ignored: download it (below)
```

## Set-up (Python 3.11 to 3.13)
```
git clone https://github.com/divyanshg03/tb-vs-ntm-ct-fair-evaluation btp && cd btp
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # a pip freeze of a Windows laptop (torch 2.11+cu128): install the torch build that fits your machine first and drop its pin
cp .env.example .env                # then edit the paths (OUTPUT_DIR, PATIENT_INDEX, ARCHIVE_ZIP, BTP_CACHE, AI_MODELS)
hf download divyanshg03/tb-vs-ntm-ct-fair-evaluation-data --repo-type dataset --local-dir output     # derived data, about 2 GB (public)
cd src && python eval_v2.py A       # sanity check: dev within-month AUC of the clinical model, about 0.64 (0.58 to 0.71)
```
The raw CT archive (72 GB, only needed to re-run the lung segmentation or `rebuild_crops.py`) is public on Kaggle (`damianhan/dicom-dataset`, CC BY 4.0).
The cached lung crops (61 GB) are not stored anywhere: `python rebuild_crops.py cohort_ge1078.csv` rebuilds them (needs the archive; `lobe_pass.py` skips patients it has already processed).
The figures of the report are built from `results/` and `output/` (`report/README.md`).

## Open work (nothing is required; the project is complete)
1. A clean test on new data (another hospital or a later period): the only way to confirm 0.77.
2. Doctor-drawn lesion outlines: the dataset paper lists 240 annotated cases, but the public download has none; ask the authors.
3. Re-run the dev experiments without the 9 duplicate pairs (a sensitivity analysis; add it to the plan first).
4. Never run: COLIPRI and MEDPSeg features (installed on the project laptop, deferred on cost), a 3D CNN on the 1 mm NIfTI volumes (`damianhan/nifti-dataset`, 198 GB, no new patients), a bigger GPU (a node with an A100 was prepared for it, but all reported results come from the laptop).

## Working notes
- Hardware used: laptop with an RTX 4060 and 16 GB RAM. One ResNet-18 fold takes about 31 minutes; lung segmentation about 36 s per patient on the CPU; decoding the DICOMs about 15 s per patient. Scripts that start processes need `if __name__ == "__main__":`.
- Long jobs: run detached, log to a file, make them resumable; check memory first.
- Working style: plain language (the audience are non-specialists), intervals with every number, short status updates during long runs, negative results reported as plainly as positive ones.
