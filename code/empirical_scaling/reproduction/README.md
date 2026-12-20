# Original comparative-analysis source code

The December 2026 analysis was originally produced in five packages. The Python files in this directory are the recovered original scripts, unmodified; the numerical source extracts and generation-time and archaeal tables are those used in the original calculations. The parent directory contains the final archived tables, and the manuscript figure input CSVs are in `../../../pnas/Figures/empirical/data/` (relative to this directory). The stage-specific READMEs document original source provenance, units, assumptions, and limitations.

## Reproduce the analysis

Install Python 3 and the packages in `requirements.txt`. Run the following from the repository root in a new working directory, so the archived figures and CSVs are not overwritten.

```bash
python -m pip install -r code/empirical_scaling/reproduction/requirements.txt
work=$(mktemp -d)
cp -R code/empirical_scaling/reproduction/. "$work/"
cd "$work"
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

python mutation_rates/build_dataset.py
python mutation_adjustments/analyze.py
python mutation_adjustments/plot.py
cp mutation_adjustments/adjusted_mutation_rates.csv mutation_robustness/

# Obtain the precise upstream phylogeny directly from its source.
curl -fL https://raw.githubusercontent.com/Yiguan/mutation_literature/d8c28f142336158ebe2db0b4f336967b686682cc/filtered_unique_species.nwk -o mutation_robustness/tree.nwk
test "$(git hash-object mutation_robustness/tree.nwk)" = 48ea927716f813f596eeab13b375c77c15caa5bd || exit 1
python mutation_robustness/analyze.py
python mutation_robustness/plot.py

python mutation_dynamics/analyze.py

mkdir -p empirical_updated/analysis_inputs/mutation_rates
mkdir -p empirical_updated/analysis_inputs/mutation_robustness
cp mutation_rates/mutation_rate_estimates.csv mutation_rates/mutation_rate_taxa.csv empirical_updated/analysis_inputs/mutation_rates/
cp mutation_robustness/matched_taxa.csv mutation_robustness/regressions.csv empirical_updated/analysis_inputs/mutation_robustness/
python empirical_updated/update_dataset.py
python empirical_updated/build_plot_data.py
```

The last two commands reproduce the 169-taxon table, prokaryote regression and numerical figure inputs. The original manuscript figure uses the preserved PGFPlots source and plot-input tables; layout-only adjustments to these files occurred after the exploratory plotting scripts. The upstream phylogeny is not redistributed in this repository. Source extracts contain taxon-level numerical facts from cited public publications/compilations, not raw genomes or complete original spreadsheets; upstream data terms continue to apply.

## Verification of the recovered code

On December 20, 2026, we reran dataset construction, the LTEE and yeast analyses, archaeal dataset augmentation and the final figure-data generation, using the original saved phylogenetic-regression and matched-taxa outputs for the latter two steps. All 35 compared CSVs matched the December 2 package numerically (relative tolerance 1e-9, absolute tolerance 1e-13). The generation-time adjustment and PGLS/bootstrap stages could not be rerun in that environment because statsmodels and Biopython were unavailable; their original scripts and the archived outputs are provided. The full pipeline should be run in an environment with the listed dependencies to verify these stages afresh.
