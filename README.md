# Path-Dependent Neural Volatility for Chinese ETF Options

Research archive for **“Path-Dependent Neural Volatility for Chinese ETF Options: Pricing and Smile Reproduction”** by Xuanchong Guo and Ziyue Fan.

The project learns a scalar, path-dependent volatility function and prices every contract by risk-neutral Monte Carlo expectations on common underlying paths. The empirical study compares five Chinese ETF option panels using price RMSE and distinct smile-shape diagnostics. The results support panel-dependent interpretations, not universal neural superiority, exclusive mechanism identification, or day-by-day directional prediction.

If you downloaded the repository as a ZIP, extract `reproduction.zip` first
to obtain the `reproduction/` directory before following the commands below.
## Repository map

```text
reproduction/                 Executable five-panel experiment project
  data/                       12 supplied input CSV files
  outputs/finish/             19 final five-panel result CSV files
  outputs/                      Calibration cache and generated intermediate outputs
  *.py, *.sh, *.ipynb          Pricing, training, analysis, and verification code
paper/
  overleaf/                   Anonymous English manuscript, sections, vector figures
  chinese/                    Chinese reading manuscript
submission/jcf/               Editable cover letter, title page, legends, vector figures
pilot/                        Unchanged historical pilot code, data, weights, and results
docs/                         Data availability, aggregation, reproduction, and submission guides
CITATION.cff                  Author and manuscript metadata
requirements.txt              Python dependencies
```

## What can be reproduced immediately

- **Result inspection:** all 19 final CSV files used by the five-panel paper are in `reproduction/outputs/finish/`.
- **Descriptor aggregation:** `V4_descriptors_by_date.csv` supports the documented `--from-v4` aggregation route.
- **Paper figures:** the four manuscript figures can be regenerated from the supplied final CSV files; Figure 1 is a schematic and needs no data.
- **Manuscript compilation:** the English and Chinese LaTeX projects are self-contained. The English default is anonymous for journal submission.

## Reproduction scope

The archive contains the 12 raw input CSVs, the complete reproducibility code with fixed
training and Monte Carlo seeds, all calibration caches, and the 19 final result tables
underlying every figure and table in the manuscript. `docs/RESULTS.md` maps each
manuscript table and figure to its result file, and `docs/REPRODUCTION.md` records the
aggregation order and the exact commands for each reproduction level.

Neural checkpoints, quote-level repricing tables, and transfer shards are generated
from the raw inputs by `run_all_v3.sh` and `run_supplement_v3.sh`; they are workflow
outputs, not external inputs. The archive therefore does not ship pretrained weights
and does not require any downloaded checkpoint: the training stage recreates them
with the fixed seeds in the code. `docs/DATA_AVAILABILITY.md` records the producer and
downstream use of every generated file.

## Environment

The supplied experiment documentation used Python 3.11 with NumPy, pandas, SciPy, PyTorch (CPU is sufficient), and Matplotlib. Install the listed dependencies in your own environment:

```bash
python -m pip install -r requirements.txt
```

No experiment was run while preparing this archive. Only existing files were checked, existing summary results were redrawn, and documents were compiled.

## Build the papers

For the anonymous English manuscript:

```bash
cd paper/overleaf
pdflatex main.tex
pdflatex main.tex
```

For the Chinese reading manuscript:

```bash
cd paper/chinese
pdflatex main.tex
pdflatex main.tex
```

For an author-identified arXiv preprint, use the separate author-version ZIP delivered with this archive (its `main.tex` is already set to `\anonymousfalse` and contains both authors). Equivalently, change `\anonymoustrue` to `\anonymousfalse` in `paper/overleaf/main.tex` before compiling. Keep the journal-submission PDF anonymous.

## Regenerate the four paper figures from existing results

Run from the repository root:

```bash
python paper/overleaf/figure_sources/make_fig1_framework.py
python paper/overleaf/figure_sources/make_fig2_seed_accuracy.py reproduction/outputs/finish/A3f_seed_stability.csv
python paper/overleaf/figure_sources/make_fig3_fig4_smile.py reproduction/outputs/finish
```

These commands redraw existing results; they do not train models or reprice options.

## Five-panel computational workflow

The authoritative script entry points are:

```bash
cd reproduction
bash run_all_v3.sh
bash run_supplement_v3.sh
```

These are computationally expensive research workflows, not packaging checks. They train networks, reprice options, and regenerate all checkpoints, intermediate tables, and final results. Read `docs/REPRODUCTION.md` first for the aggregation order and the exact commands for each reproduction level. The scripts are resumable and write shard caches; do not delete caches unless you intentionally want a fresh run.

## Pilot isolation

`pilot/` is a historical design record retained without changing its experimental files. It covers architecture checks and the contract-conditioned NN-Surf counterexample. Its numbers are not inputs to the five-panel main tables. Checkpoint-cache directories were excluded; the pilot code, data, model files, result CSVs, and figures are retained.

## Data availability

The repository includes the 12 raw input CSVs, the complete reproducibility code with
fixed training and Monte Carlo seeds, all calibration caches, and the 19 final result
tables underlying every figure and table in the manuscript. Intermediate repricing
tables and network checkpoints are produced by the supplied workflow; all random seeds
used in training and Monte Carlo pricing are fixed in the code. If a full rerun adds
new generated files, refresh `MANIFEST.sha256` with `bash scripts/refresh_manifest.sh`.

Redistribution of the option panels, underlying histories, dividend records, and rate
series follows the terms of the source data. Code and data licensing terms are set by
the authors in the repository settings. Please cite the accompanying manuscript using
`CITATION.cff`.

## Citation

Use `CITATION.cff` or cite the manuscript by title and authors. No DOI, arXiv identifier, or repository URL is assumed before those identifiers are actually issued.
