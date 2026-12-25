# Paper 3 (Aim 3a): registration of H1 and H2

Recorded before any model is trained. The upload time of this file to the repository is the
record. It follows the PhD proposal (Section 7.3, Supplement S6); the one change, the plate-13
label convention, is stated below with its consequence.

## Data and target

- Tahoe-100M, 14 plates.
- **Released plate-13 labels:** controls (DMSO) at B11 and B12 on plate 13, at H11 and H12 on the
  other 13 plates. The data providers confirmed this against the original plate maps
  (Tahoe-100M discussion #10). Paper 2 uses the same labels.
- Target of an entry (plate, well, cell line): uncorrected pseudobulk profile over 2,000 genes
  minus the mean of the control wells of its plate. Exported from the Paper 2 run as
  `tahoe_registered_target.npz` (482 MB; 14 plates, 96 wells x 47 lines x 2,000 genes each).

## Statistic

- `S(f)`: median over the matched entries of the Pearson correlation across genes between the
  prediction of `f` and the target.
- Excess fall between a split `s` and leave-positions-out (c):

  `Delta_s(f) = [S_s(f) - S_c(f)] - [S_s(P_other) - S_c(P_other)]`

  where `P_other` (same drug at another position) cannot use the position.

## Splits

- (a) random: treated entries into five folds (seed 272 of Paper 2).
- (b) leave layout family out: families are plates whose (well, compound) maps have Jaccard
  similarity >= 0.8 (plates 1-3; 4-6 and 14; 7-9; 10-12; 13).
- (c) leave positions out: the 96 positions into five groups (seed 27 of Paper 2), one group held
  out on every plate.
- These are the draws of the calibration itself, so the threshold and the hypotheses are decided on
  the same entries: **10,414 matched entries**.

## Threshold

- Rule (recorded in the proposal before the calibration): theta = max(0.02, half the excess fall
  of "same drug, any position").
- Excess fall = 0.272 (family-bootstrap interval 0.090 to 0.453), so **theta = 0.136**.
- The Paper 3 code that will score State reproduces this calibration from the exported target to
  0.0004 (`aim3a_real_predictors.ipynb`, step 11i).

## Hypotheses

Decided on all matched entries, uncorrected target, DMSO reference. Results on responders are
reported beside them; a hypothesis that holds on all entries but not on responders is described as
a shortcut on entries without a real response.

- **H1 (trained models use the shortcut).** `Delta_a(State) >= theta` and its family-bootstrap
  interval excludes zero. Rejected otherwise. Secondary: `Delta_b(State) >= 0.02`, expected to be
  rejected.
- **H2 (State against a memorizer).** The margin of State over "same drug, any position" changes
  between splits (a) and (c) by at least theta in either direction with an interval that excludes
  zero, or State's rank among the simple baselines changes in at least 80% of the bootstrap draws.
  Rejected if neither holds.

Intervals: cluster bootstrap over the five layout families (the independent units), 1,000 draws.
Plate-level intervals are reported as optimistic. A one-sided sign test over five families reaches
p < 0.05 only if all five agree.

## Model

State trained from scratch on each fold of each split; 2,000 highly variable genes; standard
training; at most 256 cells per drug, dose, line and plate (128 if one run takes more than three
GPU hours); tuning on one fold only, eight trials, reused on the other folds. Controls of the test
plate used and not used, both reported.

**Amendment, 24 December 2026, before any model was trained.** The eight-trial tuning is dropped.
Every run instead uses `model=tahoe_best`, the configuration Arc Institute ships with State for
Tahoe-100M (hidden dimension 1440, four encoder and four decoder layers, cell sets of 512, energy
loss), with the package's own training defaults (batch 16, learning rate 1e-4, weight decay 5e-4).
Reason: a configuration the model's authors published for this dataset is better evidence of
State's capability than a search of ours, and it cannot be answered with "the predictor was tuned
badly". The change favours the predictor whose score H1 and H2 test, so any fall it still shows is
a lower bound. Nothing else in this registration changes; the splits, the statistic, the target and
theta = 0.136 all stand. No model had been trained when this was written: the runs before it were
timing measurements of at most 300 steps, whose outputs were wall-clock seconds and no score.

## Not covered, stated in advance

The seed-to-seed variation of a trained model. State is run with several seeds and the spread is
reported beside the result. If theta does not clear it, the paper says so; the threshold is not
revised.

## Changes from the proposal, stated

- Plate-13 labels: released (proposal: corrected). Consequence: theta = 0.136 (proposal: 0.088).
- H4 under the released labels is **rejected** (intercept 10.12, interval 4.51 to 14.95; slope 1.07
  and monotonicity pass). The proposal reported it as supported under the corrected labels. Paper 3
  reports it as rejected.
