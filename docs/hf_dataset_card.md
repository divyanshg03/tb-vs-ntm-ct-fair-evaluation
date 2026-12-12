---
license: cc-by-4.0
pretty_name: TB vs NTM chest CT - derived data of a fair-evaluation study
task_categories:
- image-classification
tags:
- medical
- computed-tomography
- tuberculosis
- nontuberculous-mycobacteria
size_categories:
- 1K<n<10K
---
# Derived data: TB vs NTM-PD on chest CT

Everything here is **derived** from the public "Mycobacterial CT Imaging Dataset" (Tianjin Haihe Hospital; Scientific Data 2025;12:533; Kaggle `damianhan/dicom-dataset`): image tiles, lobe labels, features, split files, saved model outputs and logs.
Code, plan and results: https://github.com/divyanshg03/tb-vs-ntm-ct-fair-evaluation (start with `docs/PROJECT_GUIDE.md` and `docs/START_HERE.md`).
Authors: [@divyanshg03](https://github.com/divyanshg03) and [@Venkatesh1410](https://github.com/Venkatesh1410).
**Licence: the original datasets (Kaggle `damianhan/dicom-dataset` and `damianhan/nifti-dataset`) are CC BY 4.0, so derived data may be shared with attribution to the original authors (see the citation below).** No raw DICOM files are included: they are on Kaggle, and some of their headers carry birth dates and accession numbers, so please do not re-publish them. The case ids (`NTM_Case_001`, `TB_TB_001`, ...) are the dataset's own ids; scan months come from the DICOM headers of the public data.

This is the essential part of the folder `output/` of the code repository (about 2 GB):
```
hf download divyanshg03/tb-vs-ntm-ct-fair-evaluation-data --repo-type dataset --local-dir output
```
| folder / file | content |
|---|---|
| `data/clinical_clean.csv` | cleaned clinical table (age, sex, 12 symptoms, species; 1,297 usable cases) derived from the dataset's PatientIndex.xlsx |
| `acq_headers.csv`, `cohort_*.csv`, other `*.csv` | one DICOM header per patient (scanner, scan date, dose ...), and patient lists |
| `patches_grid_ts2/` | **tiles**, 1,061 patients: `patches` uint8 [N,64,64] grid tiles of the lungs (TotalSegmentator lung mask of our cropped pipeline), `slice_idx`, `tile_rc`, `lung_frac`, `spacing` |
| `lobes_crop/` | lobe labels (1 LUL, 2 LLL, 3 RUL, 4 RML, 5 RLL) in the frame of the cropped CT |
| `lobe_feats/`, `lobe_feats_before_qc/` | per-lobe disease/emphysema features and body-habitus features (json per patient) |
| `fm_ctfm_cache/`, `fm_colipri_cache/` | frozen foundation-model embeddings (CT-FM, COLIPRI; partial: 307 and 64 patients) |
| `v2_img/` | saved outputs of the month-matched image models: tile CNN (2 seeds), slice-context CNN (2 seeds), attention-MIL, and the pilots |
| `final_image/` | the first-round image model trained on the development patients (45 MB) and its out-of-fold scores |
| `seg_extra/` | outputs of three extra TotalSegmentator tasks (nodules, effusion, vessels) on 3 benchmark patients |
| `*.log`, `*.json`, `*.txt` | logs and small files; `results/results.csv` of the code repository is checked against the logs |

**Known problem (found 2026-12-02): the same scan stored twice.** In the public archive 9 scans of the GE BrightSpeed cohort are stored both as an NTM case and as a TB case, with different clinical records, so their tiles here are identical but carry opposite labels. Pairs (NTM / TB): 317/116, 362/450, 359/523, 413/290 (development set of split v2); 217/152, 313/038, 371/029, 350/307, 052/264 (test set). The correct labels are not known: drop both members of every pair before training. Only the GE scanner was checked.

Not included: the raw archive (72 GB, public on Kaggle), the cached lung crops (61 GB; rebuilt from the archive by `src/rebuild_crops.py`), the tiles and features of the first experiments, model weights of public tools.

Please cite the original dataset: Scientific Data 2025;12:533 (Mycobacterial CT Imaging Dataset, Tianjin Haihe Hospital).
