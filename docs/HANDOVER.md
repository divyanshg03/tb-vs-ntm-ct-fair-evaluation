# Handover: continuing on a Linux GPU node (A100)

> **Status of this file (2026-12-12):** written on 2026-11-22 for a GPU node. The infrastructure parts (set-up, raw-archive download, pitfalls, repository map) are still valid. The status table in section 2 and the task list in section 4 are OUTDATED: the project finished on 2026-12-01 (final test done, report and deck written). Current state: `docs/PROJECT_GUIDE.md`, `docs/PLAN_V2_RESULTS.md`, `docs/LEARNINGS.md`; for a new person: `docs/START_HERE.md`.

Everything needed is on GitHub (code, docs, small result files) and in the public Hugging Face dataset `divyanshg03/tb-vs-ntm-ct-fair-evaluation-data` (the essential part of the derived data, about 2 GB: everything the v2 experiments and the final test need).
The raw CT archive (72 GB) is public on Kaggle (`kaggle datasets download -d damianhan/dicom-dataset`, CC BY 4.0). It is needed only to re-run the segmentation pass or to rebuild the cached lung crops (`src/rebuild_crops.py`, see section 4); the crops (61 GB) are stored nowhere. Some DICOM headers carry a birth date or an accession number, so do not re-publish the raw files. A second Kaggle dataset, `damianhan/nifti-dataset` (198 GB unpacked), holds the same 1,301 patients as lung-window NIfTI volumes: no new patients, no lesion masks, no DICOM headers (see `docs/DATA_NOTES.md` section 1); the planned steps do not need it.

## 1. The project in ten lines
- Task: tell pulmonary TB from non-tuberculous mycobacterial lung disease (NTM-PD) on chest CT. Data: public Tianjin Haihe dataset (Sci Data 2025;12:533), 1,301 CTs (430 NTM / 871 TB); working cohort = all 1,078 scans of one scanner (GE BrightSpeed: 243 NTM / 835 TB).
- THE finding: on that scanner 97 % of the TB scans were made Nov 2017 to Dec 2018 while NTM scans are spread over 2014-2019, so scan date alone gives AUC 0.80. Every pooled AUC on this archive is calendar-inflated (our own earlier 0.84 was). The fair metric is the **within-month AUC** (`src/evalkit.py strat_auc`: each NTM patient is compared only with TB patients of the same scan month; a calendar-only score gets exactly 0.50), always with a stratified bootstrap interval and PAIRED differences on the same out-of-fold predictions.
- Honest level so far: within-month AUC about 0.65 to 0.75 (+-0.06 to 0.11), image model and clinical data (age, sex, 12 symptoms) about equal.
- Splits (frozen, never edit): `splits/ge486_split.csv` (v1; its test of 127 patients was opened ONCE on 2026-11-22: image 0.746 (0.631 to 0.850), clinical 0.698 (0.572 to 0.814), both 0.754 (0.635 to 0.863)) and `splits/ge1078_split.csv` (v2, all 1,078 patients: dev 671 = 130 NTM / 541 TB in months before 2018-09; test 371 = 77 NTM / 294 TB from 2018-09, which contains the 127 already-seen patients, so it is a flagged SECOND LOOK; access needs `ALLOW_TEST2=1`; 5 stratified fold partitions `fold_s0..4` for dev).
- Plan v2 (`docs/PLAN_V2.md`) is the contract: candidate components A to I, decision rule 2 (a component is selected only if adding it raises the paired within-month AUC with an interval entirely above 0), final stack fitted on dev and evaluated ONCE on test. Running results are in `docs/PLAN_V2_RESULTS.md`. Plan changes must be written there BEFORE evaluating.

## 2. State at hand-over (2026-11-22 20:30, everything stopped)
**Update 2026-12-02: this section and section 4 are out of date.** Plan v2 was finished on 2026-12-01 and its test set has been used (`docs/PLAN_V2_RESULTS.md`, README): do not run it again. Nine scans are stored twice with opposite labels (`results/duplicate_scans.csv`, `docs/DATA_NOTES.md` section 9): drop both members of every pair before any new training.

| item | state |
|---|---|
| segmentation + features + v2 tiles (`src/lobe_pass.py`) | 1,061 of 1,078 patients done (all 671 dev). 17 test-period patients missing (cohort_ge1078 minus `output/patches_grid_ts2`): re-run the pass (needs the zip). |
| A clinical, month-matched logistic regression | dev AUC 0.641 (0.581 to 0.706) |
| G / A+G CT-derived features (lobe, emphysema, body habitus) | 0.553 / 0.624: no gain (rule 2: not selected) |
| C tile CNN (ResNet-18, 15 epochs, month-matched weights), 5-fold CV on dev | folds 0-2 saved in `output/v2_img/resnet18_month_s0_p0`; folds 3-4 missing. On folds 0-2 (402 patients): 0.660 mean tile probability, 0.698 mean of the 25 % most abnormal tiles; clinical 0.705 on the same patients. Fold-to-fold swings of +-0.12 (about 25 NTM per fold). |
| learning curve (v1 dev, half of the training patients) | no loss (0.682 vs 0.663): more patients of the same kind did not help the tile CNN |
| H2b attention-MIL CNN (`MODE=mil`) | code written and smoke-tested, not run |
| E CT-FM frozen embeddings | early look 0.553 on v1 dev (weak); embeddings exist for 307 patients |
| E2 COLIPRI (patch tokens pooled in the lung) | `src/fm_colipri.py` works (10 s per patient on the laptop), 64 patients embedded |
| H3 MEDPSeg (GGO, consolidation, airway, vessel masks) | installed and working (`src/medpseg_extract.py`), pilot on 120 patients (`output/cohort_medpseg_pilot.csv`) not run; pre-registered continue/drop rule in the plan |
| H1 TotalSegmentator nodules / effusion / vessels | dropped on cost (more than 5 min per patient on the laptop) - on an A100 this may be affordable again; if you run it, write that into the plan first |
| v2 final evaluation | NOT written: `src/final_eval.py` is the v1 template (trains on dev, one run on the locked test, dry-run mode). A v2 version must use `splits.dev2()`/`splits.test2()`, report all of test and the fresh subset (`fresh == 1`), and be run once. |

## 3. Set-up on the node
```bash
git clone https://github.com/divyanshg03/tb-vs-ntm-ct-fair-evaluation btp && cd btp
python -m venv .venv && . .venv/bin/activate                      # python 3.11-3.13; torch with CUDA 12.x first, then the rest
pip install -r requirements.txt                                   # a pip freeze of the laptop (Windows, torch 2.11+cu128): drop the torch/torchvision pins and install the CUDA build that matches the node, ignore Windows-only packages if pip complains
hf download divyanshg03/tb-vs-ntm-ct-fair-evaluation-data --repo-type dataset --local-dir output       # derived data (essential part of output/)
export OUTPUT_DIR=$PWD/output PATIENT_INDEX=$PWD/output/data/clinical_clean.csv
export BTP_CACHE=/data/btp/lung_crops AI_MODELS=/data/models ARCHIVE_ZIP=/data/btp/archive.zip   # only needed to re-run the segmentation pass / foundation models
cd src && python eval_v2.py A                                      # must print about 0.641 (0.581 to 0.706): proves data + splits + code agree
```
Machine-specific paths live in `src/paths.py` (environment variables, see the docstring); launchers in `launchers/*.ps1` are Windows PowerShell and are only a historical record: `src/v2_queue.py` is the portable replacement (an idempotent sequential queue; stages can also be run by hand).
`.env` (copy `.env.example`) is read by python-dotenv; the environment variables above override nothing in it except what they name.

## 4. What to run next (in this order)
1. Finish component C: `ARCH=resnet18 WEIGHTS=month MODE=tile SEED=0 PART=0 python train_v2.py cv` (skips saved folds), then `python pool_eval.py resnet18_month_s0_p0 C`, `python eval_v2.py compare C_mean A`, `compare C_top25 C_mean`.
2. Ensembles (component D): other seeds (`SEED=1,2`), DenseNet-121 (`ARCH=densenet121`), 5 partitions if affordable (`PART=1..4`); average OOF scores with `eval_v2.py stack`.
3. Attention-MIL: `MODE=mil ... python train_v2.py cv`, then `python pool_eval.py resnet18_month_s0_p0_mil M`.
4. COLIPRI: first rebuild the lung crops, which items 4 and 5 read and which are in neither repository (`lobe_pass.py` skips patients it has already processed, so it does not rebuild them): `python rebuild_crops.py cohort_ge1078.csv` (decoding only, no segmentation; about 20 s per patient and process on the laptop; `SHARD=k/n` runs several side by side). Then `python fm_colipri.py cohort_ge1078.csv` (preprocessing is CPU-bound: run several processes on different cohort files), then `python eval_v2.py E2`.
5. MEDPSeg pilot: `python medpseg_extract.py cohort_medpseg_pilot.csv 120 10`, `python medpseg_pilot_eval.py` (prints the pre-registered DECISION). MEDPSeg needs its own environment (it pins torch < 2.9): `launchers/setup_medpseg.sh`; the laptop patch that sets its DataLoader workers to 0 is not needed on a node with plenty of RAM. Optional: Pillar-0 (gated on Hugging Face: access must be requested) looked best in an independent benchmark.
6. Build the stack by rule 2 (`eval_v2.py`, components in the order A, E/E2/F/G, C/D, H2/H3), fit on dev, run the v2 final evaluation ONCE with `ALLOW_TEST2=1`, then update `results/results.csv` (`src/build_results_table.py`), the README table, `docs/PLAN_V2_RESULTS.md`, and the report/deck in `report/`.

## 5. A100 tips (not yet done, the laptop was the bottleneck)
- `train_v2.py` loads the tiles as CPU uint8 tensors and builds each batch with a Python loop: the GPU waited for the CPU. On the node put all tiles on the GPU (1.7 GB), use bf16, and run several seeds/folds in parallel (an A100 holds many 3 GB trainings). If you change the recipe (batch size, epochs, learning rate), say so in the plan first.
- `lobe_pass.py`: `SEG_DEVICE=gpu` runs TotalSegmentator on the GPU (about 10 s per patient); `SHARD=k/n` splits the work; `PRIORITY=cohort_dev2.csv` puts dev patients first.
- MEDPSeg: about 2 min per patient on the loaded laptop; on an A100 run 3-4 processes in parallel.

## 6. Pitfalls we hit (so you do not)
- TotalSegmentator patches nnU-Net lazily and starts about 15 'spawn' worker processes per call, each re-importing torch; `src/seg_ts_fast.py` imports `totalsegmentator.nnunet` first and installs a single-process predictor. Keep that import order.
- Any script that spawns processes needs `if __name__ == "__main__":` (a missing guard once exhausted 16 GB of RAM).
- Never quote a pooled AUC without the within-month AUC next to it; never choose anything on the locked tests; the v1 test is spent, v2 test is a second look.
- Edits with `str.replace` can silently do nothing: assert the match count.
- Pandas 3 changes: `groupby.apply` drops the grouping column.
- The 72 GB zip is read in place (`src/zip_load.py`, JPEG-lossless decoding is the cost, about 15 s per patient).

## 7. Working style
Plain-language explanations (the results are presented to non-specialists), honest reporting of negative results and of uncertainty (always intervals), a short status update about every 10 minutes during long runs, models and downloads kept in a dedicated models folder (`AI_MODELS`), and no new packages or weight downloads without the project team's approval (COLIPRI and MEDPSeg were approved).

## 8. Repository map
`src/` code (docstrings say what each script does); `splits/` frozen splits; `results/` results table, out-of-fold predictions, bootstrap tables; `docs/` DATA_NOTES (what is wrong with the data), PLAN_V2, PLAN_V2_RESULTS, CHECKLIST, this file; `launchers/` Windows launch scripts (history); `report/` the 2-page report, the 6-slide deck and their build scripts; `requirements.txt`.
