# Plan v2: running results log (dev patients only; the test is untouched)
Everything here is a within-month AUC with a 95 % stratified bootstrap interval; paired differences use the same out-of-fold predictions. Written as results arrive; decisions follow `docs/PLAN_V2.md`.

## 2026-11-22, development set of split v2 (671 patients, 130 NTM, 4,021 within-month pairs)
| id | component | within-month AUC | note |
|---|---|---|---|
| A | clinical (age, sex, 12 symptoms), month-matched logistic regression | 0.641 (0.581 to 0.706) | baseline. Single variables: age 0.596, fatigue 0.587, weight loss 0.578 |
| G | CT-derived features (86 lobe + body-habitus features), logistic regression | 0.553 (0.481 to 0.627) | worse than A (-0.089, -0.192 to +0.009) |
| A+G | clinical + CT-derived features | 0.624 (0.555 to 0.698) | minus A: -0.017 (-0.091 to +0.051): **G is not selected (rule 2)** |

- Body-habitus features (width, front-back diameter, area, fat and soft-tissue area at mid-lung level): single-feature AUCs 0.46 to 0.54, no signal.
- Strongest single CT features: emphysema fractions (RUL 0.634, whole lung 0.622, LUL 0.615; higher in NTM), partly the age effect. About 90 features were looked at, so these are leads, not findings.

## Pilots on the 279 patients of the v1 dev set (planning only)
| experiment | within-month AUC | vs reference |
|---|---|---|
| v1 image model (global class weights, mean tile probability) | 0.675 (0.594 to 0.750) | reference |
| month-matched weights, mean tile probability | 0.663 (0.586 to 0.741) | -0.012 (-0.046 to +0.021) |
| ... scored with the mean of its 25 % most abnormal tiles | 0.666 (0.584 to 0.745) | +0.003 vs month-matched mean (-0.040 to +0.047) |
| ... logistic regression on the distribution of tile scores | 0.641 (0.562 to 0.720) | worse |
| month-matched, trained on HALF of the training patients (learning curve) | 0.682 (0.603 to 0.749) | +0.019 vs all patients (-0.029 to +0.066) |
| frozen CT-FM pooled embeddings (global + 5 lobes), L2 logistic regression | 0.553 (0.462 to 0.643) | clinical 0.651 on the same patients |

Reading: halving the training patients did not lower the score, so more patients of the same kind are unlikely to lift the tile CNN much; month-matching and lesion-focused pooling did not change it.

## Decisions on cost grounds (written in the plan before the features were evaluated)
- H1 (TotalSegmentator nodules / effusion / vessels): more than 5 minutes per patient on this machine, dropped.
- H3 (MEDPSeg, installed with the project team's approval): about 2 minutes per patient, so run first on a 120-patient pilot with a pre-registered continue/drop rule.

## 2026-12-01, night run (dev 671, 130 NTM; written BEFORE the test was opened)
| id | component | within-month AUC | decision (rules of the addenda in PLAN_V2.md) |
|---|---|---|---|
| A | clinical, logistic regression | 0.641 (0.576 to 0.705) | baseline |
| K / KG | XGBoost on clinical / clinical + CT-derived | 0.603 / 0.652 | K minus A -0.039 (-0.095 to +0.018): not selected |
| C | tile CNN, mean tile probability (seed 0 / seed 1) | 0.648 (0.575 to 0.718) / 0.649 | A + C minus A +0.052 (+0.007 to +0.099): **selected** |
| H2a | C scored with its top 25 % tiles | 0.669 | stack +0.003 (-0.018 to +0.025) vs mean rule: not selected |
| J | slice-context CNN (seed 0 / seed 1) | 0.675 (0.600 to 0.745) / 0.672 | best single image model; A + J minus A +0.054 (+0.003 to +0.107); on top of A + C: +0.011 (-0.018 to +0.039): not selected |
| M | attention-MIL, bag logit | 0.642 (0.573 to 0.714) | +0.005 on top: not selected |
| | A + C_mean (seeds averaged), equal weights | 0.695 (0.630 to 0.754) | **final stack** |
| | A + {C, J, M}, equal weights | 0.709 (0.642 to 0.771) | summary test vs A +0.067 (+0.021 to +0.117); not the final stack because the sequential path selected C |
| SX / SL | fitted stacks: XGBoost / logistic regression on clinical + 3 image scores | 0.687 / 0.698 | -0.008 / +0.003 vs final stack: not selected |
| BC / BX | chain logistic regression -> random forest -> CatBoost (clinical / + image scores) | 0.627 / 0.699 | not selected |
| | decision tree, AdaBoost, gradient boosting, XGBoost, their average, their chain | clinical 0.571 to 0.624; with image scores 0.643 to 0.685 | all below the references: not selected |

Reading: three different image architectures reach 0.64 to 0.68 and agree with each other; no way of combining them beats the plain average. The image adds about +0.05 to the clinical data.
Final model for the test: z(clinical A) + z(C mean-pooled, seeds 0 and 1). `python final_eval_v2.py C_mean=resnet18_month_s0_p0+resnet18_month_s1_p0`

## FINAL TEST v2 (opened once, 2026-12-01 10:55; `results/final_v2_test.csv`, log `output/final_v2_test.log`)
| model | all 371 test patients (77 NTM, 2,027 within-month pairs; 127 are a second look) | fresh 244 (31 NTM, only 43 pairs) |
|---|---|---|
| clinical | 0.711 (0.613 to 0.802) | 0.558 (0.372 to 0.791) |
| image (tile CNN, 2 seeds) | 0.726 (0.629 to 0.813) | 0.628 (0.465 to 0.791) |
| clinical + image | **0.766 (0.659 to 0.863)** | 0.767 (0.581 to 0.930) |
| clinical + image minus clinical | +0.055 (+0.006 to +0.109), p = 0.026 | +0.209 (+0.023 to +0.395), p = 0.045 |
The fresh subset has only 43 comparable pairs: its numbers are very uncertain. The test is now used; it is not run again.
