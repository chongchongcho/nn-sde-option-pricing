# Manuscript-to-result map

This document maps **every empirical element of the submitted manuscript** (29 pages,
Tables 1–13, Figures 1–4, Appendices A–H) to the file and command in this repository
that reproduces it. Unless stated otherwise, paths are relative to
`reproduction/outputs/finish/`.

Three reproduction levels are used below:

| Level | Meaning |
|---|---|
| **L1** | Read the published CSV directly; the number is already there |
| **L2** | Reaggregate or redraw from the supplied CSVs, without training or repricing |
| **L3** | Full computational rerun (`bash run_all_v3.sh` then `bash run_supplement_v3.sh`), which regenerates checkpoints, intermediate tables, and all final CSVs |

## Main text

| Manuscript item | Data | Package file | Level / convention |
|---|---|---|---|
| Abstract, §4.3 sample scale | 5 panels, 19 folds, 413 underlying–pricing dates, 37,644 evaluated quotes | `A3a_accuracy_fivepanel.csv` (`n_quotes` for `BS-Cal`, summed = 37,644); `V1_carry_table.csv` (unique `panel,date` = 413); `F7_e6b_params.csv` (19 folds) | L1 |
| Table 1 | Estimation objects, information sets, within-fold updating | `README.md`, `nn_engine.py` (`NN_VARIANTS`), `reprice_v3.py` | Definitional; no numeric result |
| Table 2 | Folds, dates, quotes, first/last test date, carry extrapolation %, last-fold days | `A3a_accuracy_fivepanel.csv` (`n_quotes`); `V1_carry_table.csv` (`date`, `fold`, `extrap`); `F7_e6b_params.csv` | L1. `Carry extrap.` is the per-panel mean of `V1.extrap` × 100 (57.95%–62.50%) |
| **Table 3** | Out-of-sample price RMSE by panel, 8 models | **`A3e_model_cmp.csv`** | **L1, but read the right column.** Use rows with `model_a == "NN-FC-mdd"`: `rmse_a` is the NN-FC-mdd level and each `rmse_b` is one comparison model. Errors are pooled within a date across all seeds, one daily RMSE is taken, and dates are equally weighted. **Do not use `A3a`** here: A3a averages nine weight-seed × MC-seed combination means, giving different NN levels (e.g. 510050 NN-FC 0.01541 in A3a vs 0.01556 in Table 3) |
| **Table 4** | Daily paired RMSE comparisons, gap %, raw p and BH q | `A3e_model_cmp.csv` (`gap_rel`, `p_value`) | L1/L2. BH q is computed across all **50** A3e comparisons; 3 of the 20 displayed rows remain significant. Nonsignificance is not equivalence |
| Figure 2 | Weight-seed variation in neural pricing accuracy | `A3f_seed_stability.csv` | L1; redraw with `python paper/overleaf/figure_sources/make_fig2_seed_accuracy.py A3f_seed_stability.csv`. Seed-specific daily-RMSE levels are a stability diagnostic, not averaged into Table 3 |
| **Table 5** | Market smile-descriptor means (ATM, RR, BF, SLOPE, SKEW_ex) with bracketed bucket counts | `V4_descriptors_by_date.csv`; `V5_descriptor_summary.csv` (`mkt_mean`, `n`) | L1/L2. Published means are **weighted by the available bucket counts `n`**, not a simple average across buckets. Example: 510500 SLOPE is −0.1009 weighted vs −0.0985 unweighted. Reaggregate with `python gen_descriptors_v3.py --from-v4` |
| Figure 3 | Far-maturity directional-smile diagnostics (RR / SKEW_ex sign agreement, benchmark, daily correlation) | `V5_descriptor_summary.csv` (GARCH, Heston: `sign_hit`, `sign_hit_base`, `corr`); `V5b_seed_descriptor_stability.csv` (NN-FC-mdd: `sign_hit_mean`, `sign_hit_base`, cross-weight-seed mean) | L1/L2. `sign_hit` **must** be read together with `sign_hit_base`: on 588000 the benchmarks are 0.9577 (RR) and 0.8250 (SKEW_ex), essentially matching the neural rates; on 588080 they are equal. High dominant-sign agreement is not daily directional prediction (daily correlations are weak) |
| **Figure 4** | Maturity-resolved SKEW_ex amplitude ratios, four neural variants, all five panels | **`V5b_seed_descriptor_stability.csv`** (`amp_ratio_mean` for `bucket` in near/next/far, `descriptor == "SKEW"`) | L1/L2. **Not `V5c_descriptor_termstructure.csv`.** Figure 4 averages statistics within each weight seed first (`amp_ratio_mean`); V5c pools first (`amp_ratio_far`). Example, 510500 far: 0.9805 / 1.2060 / 1.0318 / 1.0709 in V5b vs 1.0384 / 1.2983 / 1.1059 / 1.1950 in V5c. Error bars are cross-weight-seed SDs, not confidence intervals |
| §5.4, Appendix E | Butterfly and intrinsic-value threshold counts and per-mille rates for NN-FC-mdd | `F2_arb_violations.csv` | L1. Counts are pooled across three weight seeds, computed from raw common-path Monte Carlo prices at a strict `1e-6` slope tolerance before IV inversion or interpolation. Butterfly and intrinsic categories have different denominators and are **not** combined into a composite score |
| §6, §7 | Conditional interpretations (no universal neural superiority; prior–market sign match) | Derived from Tables 3–5, 8 and Figures 3–4 | Interpretive; no additional data file |

`Figure 1` is a theory-to-evidence schematic with no empirical input; redraw with
`python paper/overleaf/figure_sources/make_fig1_framework.py`.

## Appendices

| Appendix | Manuscript item | Package file | Level / convention |
|---|---|---|---|
| A, B, C | Lemma 1 proof, time-order bounds for third-moment components, regularity of the discrete pricing engine | No experimental data. `V0_verification_report.csv` records the formula/parity/carry/final verification gate (21 checks: 18 PASS, 3 SKIP; the Edgeworth/Gram–Charlier bridge is one of the informational skips) | Theoretical |
| D | **Table 6** (RMSE by maturity and moneyness, 3 models); A3a/A3f seed diagnostics; carry-effect audit | `A3b_rmse_by_T.csv`, `A3c_rmse_by_moneyness.csv`, `A3a_accuracy_fivepanel.csv`, `A3f_seed_stability.csv`, `A3d_carry_effect.csv`, `V0_verification_report.csv` | L1. A3b ranks **distinct maturities** within each `(panel,date)` (near/next/far); A3c uses `|k_prev|` thresholds 0.05 and 0.12 (ATM/mid/wing). Both use the same daily-first, seed-marginalized order as A3e |
| D | **Table 7** (descriptor reliability and reconstruction sensitivity) | `R24_split_half_reliability.csv`, `V6_sensitivity.csv`, `V6_sensitivity_raw.csv` | L1. Split-half reliability uses Spearman–Brown; sensitivity ratios use the `Market` rows of V6. SLOPE is auxiliary because of its reliability |
| E | **Table 8** (raw-price numerical checks for NN-FC-mdd) | `F2_arb_violations.csv` | L1. See §5.4 above; the displayed subset keeps only NN-FC-mdd and excludes calendar and composite rankings |
| F | **Table 9** (restricted cross-underlying transfer RMSE matrices) | `F6_transfer_matrix.csv`, `F6_transfer_rmse.csv` | L1. Restricted protocol: NN-FC-mdd only, each target's last fold, 3 weight seeds, 1 MC seed, as-of source folds, target `q_prev`, diagonal restricted to the same target dates. Not comparable with full seed-marginalized daily RMSE |
| F | **Table 10** (fold-specific Heston GL-512 parameters) | `F7_e6b_params.csv` | L1. 19 rows `(panel, fold, v0, theta, kappa, xi, rho)`; recalibrated on `u in [0,400]` |
| G | **Table 11** (vega-weighting diagnostic) | `A3a_accuracy_fivepanel.csv` | L1. Positive change denotes higher RMSE for `NN-FC-mdd@v` than `NN-FC-mdd` under the A3a per-combination protocol; do not splice onto A3e main levels. Loss definition in `paper/overleaf/sections/` Appendix G and `nn_engine.py` |
| H | **Table 12** (pilot architecture comparison), **Table 13** (NN-Surf counterexample) | `pilot/outputs/table_architecture.csv`, `pilot/outputs/eval_detail.csv`, `pilot/` figures | L1, isolated. Historical pilot uses only 510300 with 37 pricing dates; its arbitrage-violation definition is specific to the pilot and is **not** comparable with the five-panel F2 rates. No pilot number enters a five-panel table |
| — | Descriptor term structure (complementary, not a figure source) | `V5c_descriptor_termstructure.csv` | L1/L2. Pooled `amp_ratio_near/next/far`, `sign_hit_*`, `rmse_*`. Distinct from the V5b cross-weight-seed statistics used in Figure 4 |

## Key numbers in the running text

| Statement | Source |
|---|---|
| 19 folds / 413 dates / 37,644 quotes | `A3a`, `V1`, `F7` (Table 2) |
| GJR–GARCH lowest RMSE on 510050/510300/510500; NN-FC-dd lowest on 588000; NN-FC lowest on 588080 | `A3e_model_cmp.csv` via Table 3 |
| One significant adverse comparison (510300 vs GARCH) and two within-neural improvements after BH | `A3e_model_cmp.csv` (Table 4) |
| 510500 negative skew (SLOPE ≈ −0.1009); 588000/588080 positive (≈ 0.1679 / 0.1589) | `V5_descriptor_summary.csv` (Table 5) |
| GARCH RR/SKEW_ex sign agreement 0.2500/0.3500 on 588000 vs NN-FC-mdd 0.9438/0.8250 | `V5_descriptor_summary.csv`, `V5b_seed_descriptor_stability.csv` (Figure 3) |
| 588000 majority-sign benchmarks 0.9577 / 0.8250; weak daily correlations | `V5_descriptor_summary.csv` (`sign_hit_base`, `corr`) |
| 510500 far amplitude 0.9805 / 1.2060 / 1.0318 / 1.0709; 510050 far 4.3212 / 3.1503 / 3.1056 / 3.5281 | `V5b_seed_descriptor_stability.csv` (`amp_ratio_mean`, far, SKEW) |
| Butterfly counts 30/95/61/63/10; rates 2.05–11.78 per 1,000; intrinsic 16.90–38.05 per 1,000 | `F2_arb_violations.csv` |
| Carry extrapolation 57.95%–62.50%; strictly `t−1` carry with `src_date` audit | `V1_carry_table.csv`, `A3d_carry_effect.csv` |
| 21 verification checks, 18 PASS, 3 SKIP; Heston GL-512 butterfly count 0 | `V0_verification_report.csv`, `F2_arb_violations.csv` |
| 4,225-parameter fully connected network | `nn_engine.py` (`NN_BASE`), Appendix H |

## Reproduction commands

```bash
# L2: reaggregate V5/V5b/V5c from the supplied V4 detail, no training
cd reproduction
python gen_descriptors_v3.py --from-v4
cd ..
python paper/overleaf/figure_sources/make_fig1_framework.py
python paper/overleaf/figure_sources/make_fig2_seed_accuracy.py reproduction/outputs/finish/A3f_seed_stability.csv
python paper/overleaf/figure_sources/make_fig3_fig4_smile.py reproduction/outputs/finish

# L3: full rerun (regenerates checkpoints, V3_eval_detail, and all 19 final CSVs)
cd reproduction
bash run_all_v3.sh
bash run_supplement_v3.sh
```

See `docs/REPRODUCTION.md` for the aggregation order and `docs/DATA_AVAILABILITY.md`
for the producer and downstream use of every generated file.

## Conventions that are easy to confuse

1. **A3a vs A3e.** A3a averages nine `(wseed × mcseed)` combination means; A3e pools
   errors within a date first. Table 3 and Table 4 use A3e levels. A3a/A3f are
   diagnostics and are not substituted into the main table.
2. **Table 5 weighting.** Market means are weighted by `n`; a simple cross-bucket
   average reproduces different values.
3. **Figure 4 uses V5b, not V5c.** V5b averages within weight seed before pooling;
   V5c pools first. Both files are in the archive but only V5b matches Figure 4.
4. **`sign_hit` needs `sign_hit_base`.** On the positive-skew STAR panels the neural
   rates are close to the majority-sign benchmark, so dominant-sign agreement is not
   evidence of daily directional prediction.
5. **F2 categories have different denominators.** Butterfly checks, calendar checks,
   and intrinsic-value checks are counted per 1,000 checks / quote keys respectively;
   they are never summed into a composite model-cleanliness score. Small butterfly
   residuals are finite-precision evaluation artifacts under a strict `1e-6` tolerance,
   not executable arbitrage profits.
6. **Pilot isolation.** `pilot/` is unchanged historical material; none of its numbers
   enters a five-panel table, and its violation definition is not comparable with F2.
