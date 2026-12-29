# Recorded before the leave-positions-out run of State

Date: 2026-12-29. Screen: Tahoe-100M. Paper: Aim 3, design-aware evaluation.

This note is written and committed **before** State is trained or scored under
leave-positions-out, split (c). It records a measurement and an arithmetic
consequence that were both available from the random-split run alone, so that
neither can later be mistaken for a result read off the split-(c) run, and so
that the limitation of the registered threshold is on the record ahead of the
decision it governs.

## 1. What was measured

### 1.1 The reliability of a 256-cell target

Each entry of the State datasets carries at most 256 cells. On plate 1, the
cells of every (well, cell line) entry were split at random into two halves of
about 127 cells, a target was built from each half under the registered
construction, and the two were correlated across the 2000 registered genes.

    median correlation between halves, about 127 cells each      0.336
    Spearman-Brown step up to 256 cells against 256 cells        0.503
    implied correlation of one 256-cell estimate with the truth  0.709

As a check of that figure rather than of the arithmetic, the 256-cell
pseudobulk was scored directly against the registered target, which is built
from every cell of the well:

    256-cell pseudobulk against the registered target            0.708

0.709 predicted, 0.708 observed. The agreement between the two pipelines is
therefore limited by the cell count and by nothing else. No defect was found in
the gene set, the gene order, the reference or the grouping key.

### 1.2 The pooling order

The registered target and the model's input differ in more than the base of the
logarithm. Pooled as the mean of the logarithm the rebuild scores 0.708 against
the registered target; pooled as the logarithm of the mean it scores 0.730. The
registered target is the second. The difference, 0.022, is small beside the
sampling term above, and the manuscript now states it rather than appealing to
a constant factor.

## 2. State under the random split

Fold 0, six epochs, `tahoe_best`, the registered gene list, scored against the
registered target on the matched entries.

    State                                        0.0228   (n = 1324)
    same drug, other position                    0.1134
    same drug, any position                      0.3754
    position and cell line only, no drug         0.5067
    cell-line mean                               0.3977

State reaches three per cent of the 0.709 that a perfect 256-cell estimate
would reach.

## 3. The arithmetic of H1, before the run

The registered statistic is

    Delta_a(f) = [S_a(f) - S_c(f)] - [S_a(P_other) - S_c(P_other)]

and H1 is accepted when Delta_a(State) >= theta = 0.136 with a family bootstrap
interval excluding zero.

On the matched entries the control predictor's fall between the two splits is

    S_a(P_other) - S_c(P_other) = -0.0049

so Delta_a(State) is within 0.005 of S_a(State) - S_c(State). With
S_a(State) = 0.0228, reaching theta requires

    S_c(State) <= 0.0228 - 0.136 + (-0.0049) = -0.1083

that is, a negative median correlation under leave-positions-out. No run can
return that.

The cause is the scale of the threshold and not the hypothesis. theta was fixed
as half the **absolute** excess fall of a predictor that itself scores 0.3754 in
these units. For that predictor theta is about a third of its score; for a model
scoring 0.0228 it is about five times its score. An absolute threshold
calibrated on one predictor does not transfer to another whose level differs by
an order of magnitude.

This was not foreseen in the registration. It is recorded here rather than
repaired, because repairing it after seeing S_a(State) would convert a
pre-registered test into a test chosen to pass.

## 4. What this note does not decide

The split-(c) run is still worth making, and will be made with the same six
epochs and the same configuration, for three things this note cannot supply:
the value of Delta_a rather than a bound on it, the fractional fall of State
between the two splits, and the change in State's margin over the same drug at
any position, which is the quantity H2 is decided on.

Nothing in section 3 is to be read as a result of that run.

## 5. Reproduction

    results_position_vs_plate/state_free_check.npz      per-entry correlations
    results_position_vs_plate/plate1_reliability.npz    the split-half halves
    results_position_vs_plate/registered_meta.parquet   the entry grid

The rebuild of the registered folds was checked against the split generator's
own per-row aliasing column and agrees to 1.1e-16, and the compound name agrees
with the plate map on 100 per cent of joined rows.
