# Start here (for a teammate who takes over or joins the work)

The project is complete: the final test is done, the report and the deck exist. This page tells you what to read, what to get, and what to try first.

## 1. Read, in this order (about 30 minutes)
1. `README.md`: the results table and the frozen decisions.
2. `docs/LEARNINGS.md`: what we learned, what failed, what is safe to claim and what is not.
3. `report/BTP_Progress_Report.pdf`: the 2-page progress report (comparison with the reference paper, both tests).
4. Only if you will run or change experiments: `docs/DATA_NOTES.md`, `docs/PLAN_V2.md`, `docs/PLAN_V2_RESULTS.md`, `docs/CHECKLIST.md`.

## 2. What to get, and from where
| what | where | size |
|---|---|---|
| code, docs, results | this GitHub repository | 12 MB |
| derived data (lung tiles, features, saved scores): needed to run anything beyond reading | public Hugging Face dataset `divyanshg03/tb-vs-ntm-ct-fair-evaluation-data` | 2 GB |
| raw CT scans: only to re-segment lungs or run `rebuild_crops.py` | Kaggle `damianhan/dicom-dataset` (public, CC BY 4.0) | 72 GB |

Tokens and `.env` stay on your machine; never put them in the repository.

## 3. First hour
1. Set up as in `docs/PROJECT_GUIDE.md` ("Set-up"), then `cd src && python eval_v2.py A` (clinical model on the dev patients: about 0.64).
2. `python night_eval.py` (about 4 minutes, from the saved scores in `results/oof_v2/`): prints the dev table of the final selection, for example "A+C_mean minus A: +0.052 (+0.007 to +0.099), clears rule 2".
3. Open `results/final_v2_test.csv` and find the numbers of the report (0.711, 0.726, 0.766).
4. Open `results/duplicate_scans.csv` (9 scans stored twice with opposite labels) and read `docs/DATA_NOTES.md` sections 3 and 9.

## 4. Things not to do
- Do not run `final_eval_v2.py` again, and do not look at the test patients to choose anything: both tests are spent.
- Do not quote a pooled AUC without the within-month AUC next to it.
- Do not add a model or change a split without first writing the plan into `docs/PLAN_V2.md`.
- Do not put the raw scans, tokens or `.env` anywhere public; the raw headers still contain some birth dates.
- Do not trust the status table in `docs/HANDOVER.md` (it is from 2026-11-22); `docs/PROJECT_GUIDE.md` and `docs/PLAN_V2_RESULTS.md` are current.
