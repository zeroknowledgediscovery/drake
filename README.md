# Drake's rule: Escape from Typicality

Reproducibility materials for **Escape from Typicality: The Information Geometry of Drake's Rule and Why One Mutation per Genome Can Maximize Evolutionary Discovery**.

The expanded archive retains the original simulation code and adds the numerical and figure-generation materials supporting the comparative mutation-rate analysis, longitudinal evidence, and modifier-evolution robustness checks.

## Contents

| Location | Contents |
| --- | --- |
| `code/pycode/` | Original discovery and sequence simulations |
| `code/evolvability/` | Mutation-rate modifier simulation, robustness script, and baseline robustness summaries; see `ROBUSTNESS.md` |
| `code/genomes_compression/` | Previously archived processed genome-compression statistics |
| `code/empirical_scaling/` | Source-level and taxon-level comparative mutation-rate data, ordinary and phylogenetic regression outputs, sensitivity analyses, longitudinal LTEE/yeast tables, and original recovered analysis scripts in `reproduction/` |
| `code/historical_entropy_mutation/` | Parsed historical numerical records and reuse audit (not independent modern observations) |
| `pnas/Figures/` | Plot-ready data, standalone plotting sources, and compiled figure-only PDFs for Figures 1 and 2 |

## Build the figures

Install a TeX distribution containing LaTeX, PGFPlots, TikZ, xcolor, and standalone. From the repository root:

```sh
(cd pnas && latexmk -pdf figure1.tex)
(cd pnas/Figures/empirical && latexmk -pdf empirical_figure.tex)
```

The figure builders use the archived CSVs and do not require raw sequence data. The version used in the December 2026 manuscript is preserved in `pnas/Figures/compiled/` as figure-only PDFs. See the directory READMEs and the supplementary methods of the study for interpretation and provenance. The original comparative fitting, bootstrap, preprocessing and longitudinal analysis scripts are available in [the reproduction directory](code/empirical_scaling/reproduction/README.md), together with a reproducibility recipe and verification notes. The upstream phylogenetic tree is referenced at a pinned source commit in `code/empirical_scaling/README.md`.

## Data access and provenance

Original genetic sequences were obtained from GISAID (subject to its Database Access Agreement) and NCBI GenBank/RefSeq. Raw sequences are not redistributed here. Comparative literature datasets and derived records are identified in the empirical README and source-level CSVs. Third-party data remain subject to their original terms and attribution requirements.

Earlier code archive: [Zenodo 10.5281/zenodo.19195921](https://doi.org/10.5281/zenodo.19195921). This repository update is intended to support an expanded, separately versioned archive.

The repository's original software license is retained (see `LICENSE`); this does not override third-party source data terms.
