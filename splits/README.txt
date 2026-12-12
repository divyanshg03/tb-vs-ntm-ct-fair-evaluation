Create the frozen benchmark split. RUN ONCE; the result (splits/ge486_split.csv) is committed to git and must not be edited.

Why this design (see docs/DATA_NOTES.md): scan date alone predicts NTM vs TB with AUC ~0.80 in the GE-scanner data, so the benchmark metric is the
WITHIN-MONTH AUC (evalkit.strat_auc) and only months that contain both classes can be scored.
  role 'dev'          months with both classes, scanned BEFORE 2018-09: used for every model choice, with repeated 5-fold CV (folds below)
  role 'locked_test'  months with both classes, scanned 2018-09 or later (a temporal hold-out): evaluated ONCE, at the very end, with models whose
                      settings were fixed on dev only. Loading it requires ALLOW_LOCKED_TEST=1 (splits.py).
  role 'extra_train'  NTM scanned in months with no TB at all: cannot form within-month pairs, so never scored (may be added to training data).
Earlier experiments on the 486 cohort already looked at all 486 patients (list in docs/DATA_NOTES.md): they set the baselines, not the final models.
