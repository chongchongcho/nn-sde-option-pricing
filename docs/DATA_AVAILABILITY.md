# Data availability and reproduction inputs

This document records what the replication archive contains, how each result file is
computed, and how a reader regenerates any intermediate output. It is written for a
reader encountering the project for the first time.

## Raw inputs

`reproduction/data/` contains the 12 input CSV files:

| Files | Content |
|---|---|
| `panel_510050.csv`, `panel_510300.csv`, `panel_510500.csv`, `panel_588000.csv`, `panel_588080.csv` | Daily listed ETF option panels |
| `underlying_510050.csv`, `underlying_510300.csv`, `underlying_510500.csv`, `underlying_588000.csv`, `underlying_588080.csv` | Unadjusted underlying histories |
| `etf_dividends.csv` | Cash-dividend records |
| `gov10y_cn_us.csv` | Chinese and US ten-year government-bond yields; pricing uses the Chinese series |

Option-panel fields include `date`, `SECURITY_ID`, `opt_close`, `opt_volume`, `cp`,
`strike`, `expiry`, `spot`, `cgb10y`, `T`, and `moneyness`. Underlying-price and
cash-dividend series are sourced from Sina; the option panels and rate series follow
the terms of their original providers.

## Study design and filtering

- Pricing dates are approximately biweekly, formed by taking every tenth panel date.
- Price comparison uses quote records on the common repricing grid; it does not apply
  the smile-construction filters indiscriminately.
- For parity, carry, and smile construction, nonpositive closes are excluded, at least
  four clean call–put pairs are required, and parity outliers with relative
  median-forward deviation above 0.15% are removed.
- For duplicate contract generations at the same date, maturity, call/put flag, and
  strike, the largest-volume record is used in the parity/smile construction.
- Carry curves use maturities with at least 20 trading days and previous-panel-day
  information, under the unified `t−1` carry protocol.
- The five test panels contain 19 folds, 413 underlying–pricing dates, and 37,644 quote
  records. The last fold of each STAR panel contains seven pricing dates.

## Final result tables

`reproduction/outputs/finish/` contains the 19 final CSV files. These are the single
result source for the five-panel manuscript:

```text
A3a_accuracy_fivepanel.csv      A3b_rmse_by_T.csv
A3c_rmse_by_moneyness.csv       A3d_carry_effect.csv
A3e_model_cmp.csv               A3f_seed_stability.csv
F2_arb_violations.csv           F6_transfer_matrix.csv
F6_transfer_rmse.csv            F7_e6b_params.csv
R24_split_half_reliability.csv  V0_verification_report.csv
V1_carry_table.csv              V4_descriptors_by_date.csv
V5_descriptor_summary.csv       V5b_seed_descriptor_stability.csv
V5c_descriptor_termstructure.csv
V6_sensitivity.csv              V6_sensitivity_raw.csv
```

Historical three-panel outputs and pilot outputs are isolated in `pilot/` and are not
inputs to these tables.

### Computation conventions

| Item | Convention |
|---|---|
| Daily RMSE (A3e, Tables 3–4) | Pool quote errors across all weight and MC seeds for one date, take one daily RMSE, then average daily values with equal date weight |
| Paired tests | Same-date model RMSE series; Benjamini–Hochberg FDR across all 50 A3e comparisons |
| A3a | Daily RMSE computed separately for each of the nine weight-seed × MC-seed combinations, then averaged; levels need not equal A3e |
| A3f | Weight-seed stability diagnostic with a different pooling order; not a source of A3e standard deviations |
| A3b / A3c | Same daily-first, seed-marginalized order as A3e, bucketed by distinct maturity or moneyness |
| MAPE | Restricted to quotes with market price at least 0.02 CNY |
| Neural descriptor statistics (main figures) | V5b: compute within each weight seed, then average across weight seeds |
| `sign_hit` | Read together with `sign_hit_base`, amplitude, and daily correlation; dominant-sign agreement is not daily directional prediction |
| Figure 4 amplitude ratios | V5b `amp_ratio_mean` (cross-weight-seed mean), not the pooled V5c `amp_ratio_far` |
| F2 butterfly counts | Raw common-path Monte Carlo prices, strict `1e-6` slope tolerance; fixed-maturity payoff convexity holds path by path |
| Heston | GL-512 converged pricer on `u in [0,400]`, 19 fold-specific calibrations in `F7_e6b_params.csv` |
| Carry | Strictly `t−1`: `q_prev` from the previous panel day, `F_prev = S·exp((r−q_prev)T)`, with `src_date` audit |

## Calibration cache

`reproduction/outputs/table_calibrated_params.csv` is the 19-fold BS-Cal and
GJR–GARCH calibration cache used by `calibrate_baselines_v3.py`. It is an execution
input to the workflow, not a paper result source.

## Generated intermediate outputs

The workflow produces its own intermediate outputs; they are not external inputs to
the archive. `bash reproduction/run_all_v3.sh` and `bash reproduction/run_supplement_v3.sh`
generate, in order:

| Output | Producer | Downstream use |
|---|---|---|
| `outputs/models/`, `outputs/models_s202/`, `outputs/models_s777/` | `train_seed_weights_v3.py` (seeds 42/202/777) | Neural checkpoints read by `reprice_v3.py` and `transfer_cross_v3.py` |
| `outputs/finish/V3_shard_*.csv`, `outputs/finish/V3_parts/` | `reprice_v3.py` (sharded, resumable) | Merged by `merge_shards_v3.py` |
| `outputs/finish/V3_eval_detail.csv` | `merge_shards_v3.py` / `reprice_v3.py` | Quote-level source for A3-series errors, V4 descriptors, raw-price F2 counts, and the F6 transfer diagonal |
| `outputs/finish/F6_shard_*.csv` + `.meta.json`, `F6_parts/` | `transfer_cross_v3.py` | Merged by `analyze_transfer_v3.py` |
| `outputs/finish/F6_transfer_detail.csv`, `F6_transfer_ratio.csv` | `analyze_transfer_v3.py` | Detailed transfer diagnostics; the published matrix and paired-test table are already in `finish/` |
| `outputs/finish/figs_v3/` | `make_figures_v3.py` | Publication figures |

All training seeds (42/202/777), Monte Carlo seeds (12345/23456/34567), folding rules,
and sharding parameters are fixed in the code, so the training stage recreates every
checkpoint from the raw inputs. `V3_eval_detail.csv` is an *output* of the repricing
stage: `reprice_v3.py` writes it, and no script reads it as an upstream input. A reader
who runs the full workflow therefore regenerates all checkpoints, intermediate tables,
and the 19 final tables together; no pretrained weight file has to be supplied.

If a full rerun adds new generated files, refresh the checksum manifest from the
repository root with `bash scripts/refresh_manifest.sh`.

The scripts are resumable: shard caches let an interrupted run continue without
recomputing completed tasks. Do not delete caches unless a fresh run is intended.

## Reproduction levels

| Level | Task | Command / material |
|---|---|---|
| L1 | Inspect and trace every published number | The 19 final CSV files in `reproduction/outputs/finish/` |
| L2 | Reaggregate descriptors and redraw figures | `python gen_descriptors_v3.py --from-v4` plus the three figure scripts; no training or repricing |
| L3 | Full computational rerun from raw inputs | `bash run_all_v3.sh` then `bash run_supplement_v3.sh`; regenerates all checkpoints, intermediate tables, and final results |

`docs/REPRODUCTION.md` records the aggregation order in full and lists the exact
commands for each level.

## Data rights and citation

Redistribution of the option panels, underlying histories, dividend records, and rate
series follows the terms of the original source data. The manuscript is cited via
`CITATION.cff`. Code and data licensing terms are set by the authors in the repository
settings. Repository URLs, DOIs, and arXiv identifiers are added to `CITATION.cff`
once issued.
