# Checklist before ANY number goes into a report, slide or message

Learned the hard way: the first headline (AUC 0.89) was a small-sample optimum; the next (0.84) was a scanner shortcut; the next (0.75) was a calendar shortcut. Each was found only after it had been reported.

1. **Cohort table first.** Patients per class by scanner, by scan month and by age band. If a column splits the classes unevenly, it is a candidate shortcut.
2. **Baselines next to every model.** Report, on the same patients and folds: (a) acquisition-fields-only, (b) clinical-only. A model that does not beat them on the within-month AUC has shown nothing.
3. **Primary metric = within-month AUC** (`evalkit.strat_auc_ci`). The pooled AUC may be shown, but never alone and never in a title, slide headline or summary line.
4. **Every number has an interval** (patient-level bootstrap, `evalkit`). Two models differ only if the paired difference interval (`strat_paired_diff`) excludes 0. With ~120 NTM patients the interval is about +-0.06; do not interpret smaller gaps.
5. **Splits.** Patient-level only. Use `splits.dev()` and its folds for every choice. `splits.locked_test()` is used once, at the end, for models whose settings were fixed on dev; report it next to the dev result even if it is worse.
6. **No tuning on the test fold.** Epochs, thresholds, feature sets and model type are fixed before looking at a fold's score. No per-fold early stopping on tiny inner sets (it picked epochs 1 to 8 on 73-patient check sets). Report pooled and mean-of-fold results together.
7. **Preprocessing and feature selection are fitted inside the training folds only.**
8. **Seeds.** Image models: at least 3 seeds before claiming a gain; classical models: repeated CV (`fold_s0..fold_s4`).
9. **Log it.** Add the row to `results/results.csv` (script: `src/build_results_table.py`) with its source log. Anything run without a saved log does not count as a result.
10. **Say what the number is not.** State the limits in the same sentence: single hospital, single scanner, one collection window, internal validation.
