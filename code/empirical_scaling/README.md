# Comparative mutation-rate analysis

This directory contains the numerical inputs and outputs underlying the empirical support section, Figure 2, and the supplementary methods and results of the manuscript.

## Data and provenance

- `mutation_rate_estimates_original.csv`: original 410 source estimates.
- `archaeal_additions.csv`: three additional published archaeal estimates, including reference genome lengths and source citations.
- `mutation_rate_taxa_complete.csv`: 169 taxa with matched rates and genome sizes.
- `matched_taxa.csv`: analysis-ready taxon-level data, including generation durations and phylogenetic matches where available.
- Phylogeny used for eukaryotic PGLS: [filtered_unique_species.nwk](https://github.com/Yiguan/mutation_literature/blob/d8c28f142336158ebe2db0b4f336967b686682cc/filtered_unique_species.nwk) from Wang and Obbard's publicly accessible compilation. The exact upstream file has Git blob SHA `48ea927716f813f596eeab13b375c77c15caa5bd`; it can be retrieved from the pinned upstream URL rather than redistributed here.
- `regressions.csv`, `leave_one_group_out.csv`, `within_group.csv`, `prokaryote_regressions.csv`, `adjustment_regressions.csv`: regression estimates, intervals and sensitivity analyses. See the supplementary text for the model specifications, bootstrap procedure and interpretation.
- LTEE and yeast tables: longitudinal observations and calculated summaries; see `longitudinal_README.md` for provenance and distinctions between measured mutation rates and synonymous accumulation.

The 169-taxon dataset incorporates 29 bacteria, three archaea, 27 viruses, and 110 eukaryotes. Of the latter, 104 have usable generation durations. These are taxon-level summaries, not independent measurements of every underlying estimate. Viral and cellular mutation-rate units are retained as specified in the supplementary methods. Annual normalization is a separate descriptive analysis and is not equivalent to a per-replication rate.

## Figure and manuscript

Build the standalone Figure 2 from the repository root:

```sh
cd pnas/Figures/empirical
latexmk -pdf empirical_figure.tex
```

The native PGFPlots source reads the CSVs in `pnas/Figures/empirical/data/`. Those plot-ready tables preserve the reported numerical fits, confidence intervals and observations. The archived regression output and analysis-ready data are provided separately to permit independent numerical verification. The original fitting, bootstrap, preprocessing and longitudinal scripts have been recovered. See [reproduction/README.md](reproduction/README.md) for the complete analysis recipe and verification status; the standalone figure build uses the archived outputs directly.

## Source datasets

Wang and Obbard's updated [eukaryotic mutation-rate compilation](https://github.com/Yiguan/mutation_literature), the [Peck and Lauring source compilation](https://github.com/lauringlab/JVI_Gem_2018), published cellular and archaeal studies, and the source-level citations and locators in `mutation_rate_estimates_original.csv` and `archaeal_additions.csv` document the input provenance. See `longitudinal_README.md` for LTEE and yeast provenance.

## Annual-rate estimand

The manuscript compares directly annualized mutation rates (per-generation rate divided by generation duration in years), following Bergeron et al. (2023) and Lewin & Eyre-Walker (2025; doi:10.1093/molbev/msaf069). The earlier exploratory joint regressions are retained in the archived CSVs for transparency, including the rejection of the restriction beta = -1 and gamma = 1. They are not used to estimate calendar-time rates or plotted in Figure 2.
