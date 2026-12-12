# Plan v2: raising the fair score (written 2026-11-22, BEFORE any v2 model was evaluated)

Goal: raise the within-month AUC above the 0.70 to 0.75 we measured (locked test v1, +-0.11). Every claim below is checked only with the fair metric of `docs/DATA_NOTES.md`.

## Data and split (frozen: `src/make_splits_v2.py` -> `splits/ge1078_split.csv`)
- All 1,078 GE-scanner patients (243 NTM / 835 TB). The v1 cohort used only 486 of them.
- dev (scanned before 2018-09, months with both classes): 671 patients (130 NTM / 541 TB), five stratified 5-fold partitions `fold_s0..4` (strata month x class, same for every model, so comparisons are paired).
- test (scanned 2018-09 or later, months with both classes): 371 patients (77 NTM / 294 TB). **It contains the 127 patients that were already evaluated once with the v1 models (46 NTM / 81 TB): for them this is a second look.**
  `fresh` marks the 244 never-evaluated patients (31 NTM / 213 TB). Results are reported for all of test and for the fresh subset. Access needs `ALLOW_TEST2=1`; it is used once, at the end.
- 36 NTM in single-class months before 2018-09 are neither scored nor used for training (a model could learn "early years = NTM").
- Training rule for every model: dev patients only, and **month-matched**: a model never sees a training distribution in which the date predicts the disease. For models with sample weights each patient gets
  w = n_month / (2 * n_(class, month)), so that inside every month both classes have the same total weight.

## Preprocessing (uniform, label-blind)
v2 tiles for everybody (`patches_grid_ts2`, cut with the lung mask of the same pipeline), lung crops cached on E:, CT-FM embeddings of crops resampled to 1.5 mm isotropic, Merlin with its own mandatory preprocessing.

## Candidate components (the complete list; nothing else is tried without a written reason added here first)
| id | component | trained on |
|---|---|---|
| A | clinical: logistic regression, age + sex + 12 symptoms (baseline) | dev |
| B | image, v1 recipe: ResNet-18 on v2 tiles, global class weights, mean pooling | dev |
| C | image, month-matched weights (B plus the rule above) | dev |
| D | image ensemble: C with 3 seeds, averaged (DenseNet-121 added only if it helps C on dev) | dev |
| E | CT-FM embeddings (global + 5 lobes) -> L2 logistic regression | dev |
| F | Merlin embeddings -> L2 logistic regression | dev |
| G | CT-derived features: body habitus, per-lobe disease/emphysema features -> logistic regression | dev |
| H | lesion-map features from neural-net segmentation (machine-made proxies, no doctor-drawn masks exist). H1: TotalSegmentator nnU-Net tasks `lung_nodules` (nodule count/volume), `pleural_pericard_effusion` (effusion volume) and `lung_vessels` (airway lumen and wall, arteries, veins; peripheral-airway fraction as a bronchiectasis proxy), run on the cached lung crops; H2a: lesion-focused scoring of the tile CNN (mean of its 25 % most abnormal tiles; distribution of the tile scores); H2b: attention-MIL CNN (ResNet-18 tile encoder + gated attention over 48 sampled tiles per patient, patient-level month-matched loss; the attention weights are the network's own lesion marks) | dev |
| E2 | COLIPRI (Microsoft, MIT; installed 2026-11-22 with the project team's approval): pooled vector + patch tokens pooled inside the lung mask (mean and 90th percentile) -> L2 logistic regression | dev |
| H3 | MEDPSeg (MIT; own environment on E:, installed with the project team's approval): ground-glass, consolidation, airway and artery masks -> volume / per-lobe / peripheral-airway features -> logistic regression (machine-made proxies, COVID-trained, never checked on TB or NTM) | dev |
| I | stack: logistic regression on clinical features + logits of the out-of-fold scores of the selected components | dev |

Added 2026-11-22 before evaluating H: the early look at E (CT-FM pooled embeddings, 279 v1-dev patients, planning only) gave 0.553 (0.462 to 0.643), below clinical 0.651 and the v1 image model 0.675; E is still evaluated on dev as listed, but no further foundation-model work is planned unless a candidate clears rule 2.

Added 2026-11-22 15:50, before any H1 feature was evaluated: the benchmark of the three TotalSegmentator tasks (nodules, effusion, vessels) on 3 cached crops took a median 132 s, 104 s and 86 s per patient on this machine (3 patients, 2 CPU shards running; first patient dominated by weight downloads to E:), i.e. more than 5 minutes per patient: 90 hours for 1,078 patients. H1 is therefore dropped on cost grounds, not on results; H2a and H2b stay.

Added 2026-11-22 16:55, before any H3 feature was looked at: MEDPSeg takes about 2 minutes per patient on this machine under load (about 20 hours for the 671 dev patients), so H3 first runs on a balanced exploratory subset of 120 patients of the v1 dev set (60 NTM / 60 TB, seeded draw, `output/cohort_medpseg_pilot.csv`). Six summary features are fixed in advance: mp_les_frac, mp_cons_frac, mp_ggo_frac, mp_airway_frac, mp_airway_periph_frac, mp_les_upper_share. H3 continues to all dev patients only if at least one of them has a within-month AUC whose 95 % interval excludes 0.5 and whose point estimate is at least 0.62 or at most 0.38 (six tests, so a lone borderline result does not count); otherwise H3 is dropped.

## Decision rules (fixed now)
1. Metric: within-month AUC, 95 % stratified bootstrap interval (`src/evalkit.py`); differences are paired on the same out-of-fold predictions.
2. A component is **selected** only if adding it to the current stack raises the within-month AUC with a paired interval entirely above 0. Components are tried in the order A, E/E2/F/G, C/D, H2/H3; the first
   stack is A alone. Hyperparameters are chosen by inner cross-validation inside the training folds only.
3. The final stack is fitted on all dev patients and evaluated once on test. Nothing is changed afterwards; whatever comes out is reported, including a lower number than v1.
4. If no component clears rule 2, the answer is "this data cannot be pushed further with these methods", and the next step is new data (lesion masks from the authors, a second hospital).

## What this plan does not do
It does not tune on test, does not pool test patients into training, does not drop a candidate after seeing test, and does not claim improvements that fail rule 2. Machine-made lesion maps are proxies;
nobody has checked them against doctors' outlines.

## Addendum 2026-11-30 (written 22:55, BEFORE any of J, K or M was evaluated; folds 3-4 of C were still training)
Seen so far (planning only, folds 0-2 of C = 402 dev patients, equal-weight stack): A 0.705; A + C_mean 0.750 (+0.045, -0.017 to +0.104); A + C_top25 0.770 (+0.065, +0.000 to +0.129).
The top-25 % rule was looked at next to the mean rule, so it stays what the plan already calls it: candidate H2a, tested against the mean rule.

Audit of everything tried so far (results/results.csv, src/): frozen ResNet-50 features with logistic regression / XGBoost / CatBoost / attention-MIL / a 500M transformer (v1 era,
calendar-inflated), hand-made radiomics + LASSO, tile CNNs (ResNet-18, DenseNet-121, custom), lesion-tile CNN, lobe and body features, CT-FM embeddings, clinical logistic regression.
Every image model so far sees isolated 64x64 tiles (4.8 cm) without knowing where in the chest they lie; the review (docs/research/methods_review.md, row 'spatial context', experiment 7)
ranks that gap 'high'. Never tried: a model that sees the whole slice, an end-to-end MIL model, trees on the v2 tabular data.

New candidate components (nothing new is downloaded or installed; ImageNet ResNet-18 weights are already on E:)
| id | component | trained on |
|---|---|---|
| J | slice-context CNN ('2.5D'): each of the up to 40 stored slices is put together again from its tiles (tile_rc gives the grid position; tiles outside the lung stay black), reduced to 256x256, and fed with its two neighbouring stored slices as 3 channels to an ImageNet ResNet-18. The network sees both lungs at once (left/right, front/back, upper/lower: the RML/lingula vs apical patterns). No flips (they would destroy left/right); small shift/scale/rotation and intensity jitter; 15 epochs, 16 slices per patient and epoch, batch 48, AdamW + OneCycle as in C, month-matched weights. Patient score = mean slice probability (`src/train_slice.py`). | dev |
| K | clinical data with gradient-boosted trees (XGBoost, fixed: 200 trees, depth 2, learning rate 0.05, subsample 0.8, month-matched weights; no tuning): can use combinations such as age x sex that the logistic regression cannot. KG = the same on clinical + CT-derived features. | dev |
| M | = H2b attention-MIL (already in the plan), patient score = bag logit | dev |

Selection tonight (rule 2 unchanged: paired within-month difference with the interval entirely above 0; dev out-of-fold predictions only)
- Stack score = z(logit clinical) + z(image), image = mean of the standardised scores of the selected image components (so the clinical part keeps half of the weight); no fitted weights.
- Order: clinical = A (K replaces A only if K minus A clears rule 2); then C_mean; then H2a (C_top25 replaces C_mean only if the stack with it beats the stack with C_mean by rule 2); then J; then M.
- One pre-specified summary test in addition, because sequential tests of correlated image models have little power: (A + image{C_mean, J, M}) minus A. If the sequential path selects no image
  component but this test clears rule 2, the final stack is A + image{C_mean, J, M}.
- Extra seeds of a selected image component are averaged into it (component D of the plan) without a further test.
- If nothing clears rule 2, the final model is clinical alone and that is what is reported (rule 4).

Not done tonight, on cost grounds and before any result: E2 COLIPRI and H3 MEDPSeg (the lung crops were deleted on 2026-11-28; rebuilding them and the inference do not fit into one night next
to the CNN runs on one 8 GB GPU and 16 GB of RAM); 3D CNN on whole volumes and full PyRadiomics (need all crops plus weights / an environment the project team has not approved).

Final evaluation: `src/final_eval_v2.py`, final models trained on all 671 dev patients, standardisation constants taken from the dev out-of-fold scores, test opened ONCE (all 371 and the fresh 244).

## Addendum 2026-12-01 09:50 (on the project team's request "use a proper ensemble - boosting maybe"; written BEFORE any fitted ensemble was evaluated; the test is still unopened)
Known at this point (dev, 671): A 0.641; C_mean 0.648; J_mean 0.675; M_bag 0.642; equal-weight A + C_mean 0.693 (selected by the sequential path); A + {C_mean, J, M} 0.709.
Two fitted ensembles ('stacking') are compared with the selected equal-weight stack A + C_mean, on the dev out-of-fold predictions:
- SX (boosting): XGBoost (fixed: 200 trees, depth 2, learning rate 0.05, subsample 0.8, month-matched weights; no tuning) on the 14 clinical variables + the three image scores
  (C mean-pooled logit averaged over seeds 0 and 1, J the same, M bag logit).
- SL: L2 logistic regression on the same inputs (C from 0.03 / 0.3 / 3 by inner cross-validation), month-matched weights.
Both are scored with the five partitions fold_s0..4 (second-level cross-validation; the image scores themselves are out-of-fold from partition 0, the usual stacking set-up).
Rule: a fitted ensemble replaces the equal-weight stack only if its paired within-month difference against A + C_mean has an interval entirely above 0 (rule 2); if both do, the higher one.
Otherwise the final model stays A + C_mean (seeds averaged), and the fitted ensembles are reported as tried.

## Addendum 2026-12-01 10:05 (project team's request: a boosting ensemble of at least 3 different algorithms, each learning from the mistakes of the previous one; written BEFORE it was evaluated; test unopened)
Known: SX 0.687 and SL 0.698 did not beat the equal-weight stack A + C_mean (0.695).
Heterogeneous boosting chain (stage-wise gradient boosting on the logit scale, month-matched weights, everything fixed, no tuning):
  stage 1  L2 logistic regression (as component A) -> logit f1
  stage 2  random forest regressor (300 trees, depth 3, at least 10 patients per leaf) fitted to the errors y - sigmoid(f1) of the training patients -> f2 = f1 + 2 * r2
  stage 3  CatBoost regressor (200 trees, depth 2, learning rate 0.05) fitted to the errors y - sigmoid(f2) -> f3 = f2 + 2 * r3
  (factor 2: an error on the probability scale is at most a quarter of the same step on the logit scale near p = 0.5; half of that full step is taken as shrinkage.)
Two versions: BC = the chain on the 14 clinical variables (replaces A if BC minus A clears rule 2; then the stack is BC + C_mean);
BX = the chain on clinical variables + the three image scores (replaces the final stack if BX minus (A + C_mean) clears rule 2). Five partitions, as before.
This is the fourth and fifth fitted alternative tested against the same reference; each further test raises the chance of a false gain, so no more ensemble variants after this one.

## Addendum 2026-12-01 10:35 (project team's explicit request: "try out decision trees, xgboost and adaboost ... include gradient boosting as well"; overrides the 'no more variants' line above; written BEFORE evaluation; test unopened)
Four algorithms, fixed settings, month-matched weights, no tuning: decision tree (depth 3, at least 20 patients per leaf), AdaBoost (200 depth-1 trees, learning rate 0.5),
gradient boosting (sklearn, 200 trees, depth 2, learning rate 0.05, subsample 0.8), XGBoost (as K). Each is evaluated (a) alone on the 14 clinical variables, (b) alone on clinical variables + the
three image scores, and (c) as a chain in which each learns from the errors of the previous one: decision tree -> AdaBoost -> gradient boosting -> XGBoost (regressors on the errors
y - sigmoid(f), step factor 2 as before; the first stage is the decision-tree classifier), on inputs (a) and (b); plus (d) the plain average of the four models' logits.
Same rule: a clinical-only version replaces A only if it beats A by rule 2; a version with image scores replaces the final stack only if it beats A + C_mean by rule 2.
These are tests number 6 onwards against the same two references: a single narrow pass would be treated as suggestive, not as a selection, unless its interval clears 0 by a clear margin (lower end >= +0.01).
