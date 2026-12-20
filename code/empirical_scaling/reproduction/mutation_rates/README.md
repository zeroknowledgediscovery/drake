# Comparative spontaneous single-nucleotide mutation rates

First integrated release: 2026-12-01. This is a literature-derived working dataset for testing mutation-rate versus genome-size relationships; it is not an exhaustive census of every published mutation-rate measurement.

## Files

- `mutation_rate_estimates.csv`: 410 source records, including overlapping historical estimates; filter `eligible_for_species_summary` for records used in the representative table.
- `mutation_rate_taxa.csv`: 221 named taxa (species, subspecies harmonized where unambiguous, and a small number of genus-level taxa); one row per canonical taxon and biological rate unit. Median of eligible estimates, with range and source record IDs.
- `mutation_rate_taxa_complete.csv`: 166 taxa with positive genome size and mutation rate (29 bacterial, 27 viral, 110 eukaryotic).
- `excluded_summary_records.csv`: records retained for traceability but not counted in the representative summary.
- `raw/`: source-table extracts used in this build (not full original publications or spreadsheets).
- `build_dataset.py`: deterministic, standard-library-only rebuild from the extracts. Run `python build_dataset.py` after unzipping.

## Source provenance and extraction

1. Wang Y, Obbard DJ. Experimental estimates of germline mutation rate in eukaryotes: a phylogenetic meta-analysis. *Evolution Letters* 7 (2023), 216–226. https://doi.org/10.1093/evlett/qrad027. Updated database https://github.com/Yiguan/mutation_literature/blob/master/eukaryotic_mutDB_v20261026.xlsx (file SHA 359dd6c179ca8a9fe02121d0b625f1458dd84dbe; version dated 2026-10-26; README describes coverage through August 2026). Extracted 321 positive `snp` estimates with unit `bp/generation` across 167 reported taxa from `mutate_rate`. Genome sizes from `gs_gt` in Mb. Each estimate has original worksheet row number. Original sheet contains 559 data rows, including indels and other time units; these were outside the current point-mutation analysis. Genome sizes were available in the workbook for 109 of the 167 taxa. A few missing sizes were recovered from the same canonical taxon or Lynch 2016. No imputation of unavailable genome sizes. The original workbook contains uncertainty, sample size, study ID, and full citation fields; this initial extract retains point estimates, method and row locators, not those additional fields. Use the original workbook for a formal meta-analysis. `MA` = mutation accumulation; `PO` = parent–offspring; `SFS` = site frequency spectrum. MA/PO are eligible for the taxon summary; the single SFS and records without a documented MA/PO method are retained but excluded from that summary.
2. Peck KM, Lauring AS. Complexities of Viral Mutation Rates. *J Virol* 92 (2018). https://doi.org/10.1128/JVI.01031-17. https://github.com/lauringlab/JVI_Gem_2018/blob/master/Figure_1_mu_and_K_data.csv. All 27 non-missing positive `mu` rows extracted (genome length `G` in kb); viral evolutionary rate `K` (per year) is excluded. Rate unit is substitutions per nucleotide per cell infection, as defined in the article's Figure 1. Original class labels and primary references retained. The extracted CSV is a subset of the original columns and rows, not the original file.
3. Lynch et al. Genetic drift, selection and the evolution of the mutation rate. *Nature Reviews Genetics* 17 (2016), 704–714. https://doi.org/10.1038/nrg.2016.104. Source compilation via Peck/Lauring: https://github.com/lauringlab/JVI_Gem_2018/blob/master/Lynch_2016_mu_data.csv. All 35 rows retained; `G` and `G_coding` in Mb. This includes bacteria and cellular eukaryotes. Older compiled values excluded from the taxon summary if the same taxon is available in the newer database or Pan 2022, to reduce double counting. Historical measurements remain in the estimates file.
4. Pan J et al. Rates of Mutations and Transcript Errors in the Foodborne Pathogen Salmonella enterica subsp. enterica. *Mol Biol Evol* 39 (2022), msac081. https://doi.org/10.1093/molbev/msac081. Table 1 (page 3), 27 reported bacterial records. The table gives genome-wide base-substitution rate and its confidence limits in units of 10^-4 per genome per generation, and genome length in Mb. Converted to per-site rates by dividing the genomic rate by length in bases. Prior Salmonella estimate retained but not used in summary, favoring the larger 2022 pooled study. Mesoplasma florum has a reported size of 7.93 Mb in Table 1 but 0.79 Mb in Lynch 2016; both records are preserved, and the legacy 0.79 Mb record is used in the summary pending verification of this discrepancy. The published Pan table is available at https://pmc.ncbi.nlm.nih.gov/articles/PMC9040049/ .

## Field definitions

- `taxon_reported`, `taxon`: source label and conservative canonical label (the build script lists explicit mappings). Genus-level or provisional taxon names are retained; a complete taxonomic reconciliation remains to be done.
- `domain`, `group`: broad organism category and source grouping, not a curated phylogeny.
- `mu_per_site`: spontaneous base-substitution estimate per nucleotide site per the indicated `rate_unit`.
- `rate_unit`: cellular/organismal generation or viral cell infection. These are not interchangeable with a round of genome copying. Unicellular generation and multicellular germline generation also have distinct biological meanings. No conversion was assumed.
- `genome_bp`, `coding_bp`: reported genome and coding lengths in bp. Coding sizes are sparse and sometimes from a different assembly than the rate estimate; coding size provenance is recorded in the notes.
- `T_genome` = `mu_per_site * genome_bp` (haploid/reference sequence). This is the expected number of single-base mutations in that sequence per the indicated biological time unit.
- `T_coding` = `mu_per_site * coding_bp` (uniform-rate extrapolation to coding sequence, not a directly estimated coding-specific mutation rate).
- `T_lower`, `T_upper`: genomic mutation-rate confidence limits where extracted (Pan et al.). Empty elsewhere does not indicate zero uncertainty.
- `method`, `estimate_level`, `source`, `source_url`, `source_locator`, `primary_reference`, `genome_size_source`, `genome_size_note`: audit fields.
- `eligible_for_species_summary`: 1 means used in the simple representative taxon summary. This is not a guarantee of independent underlying studies; individual MA/PO estimates may overlap, and a formal synthesis should account for study clustering and phylogenetic dependence.
- `size_available`: 1 means genome size exists. Missing values are empty.
- In taxon tables, `mu_median`, `mu_min`, `mu_max`, `n_estimates`, `record_ids`: descriptive aggregation over eligible estimates. `genome_bp` is the median available reported size; `T_genome` is product of median rate and representative genome size. No confidence interval is inferred from the range.

## Remaining acquisition and verification

- Lynch et al. (2023), The divergence of mutation rates and spectra across the Tree of Life, https://doi.org/10.15252/embr.202357561, Dataset EV1: the actual supplementary spreadsheet could not be retrieved in this environment. This is a high-priority source, especially for 38 prokaryotic taxa and archaea. Do not claim these data are incorporated.
- Bergeron et al. (2023), https://doi.org/10.1038/s41586-023-05752-y: incorporated through the updated Wang/Obbard database where reported, not independently re-added. The original 68-species data and genome sizes should be reconciled and missing values completed from their supplement.
- 55 of the 221 representative taxa lack genome size. Resolve against traceable assembly accession/size (e.g. NCBI) and preserve genome compartment and ploidy. The current complete-case file omits these 55.
- More recent virus-specific studies and viral round-of-copying data, newer prokaryotic studies, and archaea should be incorporated. Do not mix annual evolutionary substitution rates with direct mutation rates.
- This release includes a manual transfer of the extracted source fields to the local build environment, checked for counts, unique source rows, and arithmetic. Before publication, compare all fields to the original machine-readable files and extend taxonomic and primary-study deduplication; the confidence interval and study metadata in the eukaryotic workbook have not yet been imported.
