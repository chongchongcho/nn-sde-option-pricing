# Reproduction guide

## Scope

This archive separates three different tasks:

| Level | Task | Available in this archive? | Required material |
|---|---|---|---|
| L1 | Inspect and trace the paper’s final numbers | Yes | The 19 final CSV files in `reproduction/outputs/finish/` |
| L2 | Reaggregate descriptors and redraw the four paper figures | Yes | Existing V4/V5/V5b/A3f CSV files and the supplied scripts |
| L3 | Recompute quote-level pricing errors, raw-price counts, or transfer shards | Yes, via the full computational workflow | Raw inputs and code; the workflow regenerates all checkpoints and intermediate tables |

A3e daily errors and raw-price F2 counts are aggregated from quote-level prices produced by the repricing stage, so they are not back-calculated from A3a/A3f summaries: nonlinear RMSE aggregation and differing seed-marginalization orders prevent such inversion. The final A3e and F2 CSVs are the published result source; a full rerun regenerates them together with the underlying quote-level table.

A from-scratch run regenerates all checkpoints and intermediate tables as part of a full training and pricing experiment. No experiment was run while preparing this archive. Results may vary with library versions, hardware, parallel reduction order, and stochastic training even when seeds are fixed.

## Code map

| File | Role |
|---|---|
| `nn_engine.py` | Data contexts, folds, neural path states, Euler–Maruyama simulation, and pricing |
| `smile_lib.py` | Common-grid smile construction, inversion, and descriptors |
| `verify_formulas.py` | Formula, parity, carry, and implementation checks |
| `calibrate_baselines_v3.py` | BS-Cal and GJR–GARCH calibration |
| `calibrate_heston512_v3.py` | Heston calibration with GL-512 on `u in [0,400]` |
| `train_seed_weights_v3.py` | Weight seeds 42, 202, and 777 |
| `build_carry_table_v3.py` | Previous-panel-day carry curves with source-date audit |
| `reprice_v3.py` | Sharded common-grid repricing; MC seeds 12345, 23456, and 34567 |
| `merge_shards_v3.py` | Merge V3 shards and check date coverage |
| `analyze_rmse_v3.py` | A3a–A3f price-error and paired-comparison outputs |
| `gen_descriptors_v3.py` | V4/V5/V5b/V5c smile outputs |
| `sensitivity_v3.py` | Descriptor sensitivity outputs |
| `arb_violations_v3.py` | Raw-price numerical counts, including fixed-maturity butterfly checks |
| `transfer_cross_v3.py` | Restricted cross-underlying transfer shards |
| `analyze_transfer_v3.py` | Transfer matrices and paired diagnostics |
| `run_all_v3.sh` | Main computational workflow |
| `run_supplement_v3.sh` | Descriptor, raw-price, and transfer supplements |

The paper uses only the fixed-maturity convexity and simulated-forward/intrinsic-value diagnostics. It does not use a calendar-arbitrage comparison or a composite model-cleanliness ranking. Extra code paths retained for engineering traceability are not automatically paper evidence.

## Aggregation order used in the manuscript

### Main price table and paired tests: A3e

For each model and pricing date:

1. Pool quote errors across all available weight and Monte Carlo seeds.
2. Compute one daily RMSE over the pooled quote errors.
3. Average daily RMSE values across dates with equal date weights.
4. Compute paired tests on the resulting same-date model RMSE series.
5. Apply Benjamini–Hochberg FDR control across the 50 A3e comparisons.

Tables 3 and 4 therefore use identical daily levels.

### Seed diagnostics: A3a and A3f

A3a first computes daily RMSE separately for each weight-seed × MC-seed combination and then averages the nine combination means. Because square roots and averaging do not commute, A3a levels need not equal A3e. A3f is a weight-seed stability diagnostic with a different internal pooling order; it is not a source of standard deviations for the A3e main table.

A3b and A3c use the same daily-first, seed-marginalized order as A3e for their bucketed evaluations.

### Smile descriptors

Market and model smiles use the same verified strike grid, forward coordinate, inversion routine, and descriptor code. Neural descriptor statistics in the main figures use V5b: compute statistics within each weight seed, then average across weight seeds. `sign_hit` must be read together with `sign_hit_base`, amplitude, and daily correlation. Dominant-sign agreement is not daily directional prediction.

## Immediate, non-training commands

From the repository root:

```bash
# Regenerate V5/V5b/V5c from the supplied V4 detail file.
cd reproduction
python gen_descriptors_v3.py --from-v4
cd ..

# Redraw the paper figures without training or repricing.
python paper/overleaf/figure_sources/make_fig1_framework.py
python paper/overleaf/figure_sources/make_fig2_seed_accuracy.py reproduction/outputs/finish/A3f_seed_stability.csv
python paper/overleaf/figure_sources/make_fig3_fig4_smile.py reproduction/outputs/finish
```

## Full computational workflow

Only run these commands if you intend to perform the full experiment:

```bash
cd reproduction
python -m pip install -r ../requirements.txt
bash run_all_v3.sh
bash run_supplement_v3.sh
```

The shell drivers use working-directory-relative paths, so run them from `reproduction/`. They create logs, shards, model weights, and final outputs there. Default sharding can be controlled with the environment variables documented at the top of each shell script.

The included `outputs/table_calibrated_params.csv` is a 19-fold calibration cache required by the supplied baseline script. It is an execution input, not a substitute for the final five-panel result CSVs.

## Generated checkpoints and intermediate tables

The training stage writes the three weight-seed directories, and the repricing stage
writes sharded quote-level rows that are merged into `V3_eval_detail.csv` before the
analysis scripts run. These are workflow outputs rather than external inputs: the
archive ships no pretrained weights, and a full rerun creates them from the raw inputs
under the fixed seeds. Every final table in `outputs/finish/` is regenerated by the same
workflow. `docs/DATA_AVAILABILITY.md` lists the producer and downstream use of each
generated file.
