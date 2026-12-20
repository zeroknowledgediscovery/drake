# Historical entropy-rate / mutation-rate analysis (2014–2015)

Historical archive derived from an earlier laboratory analysis (2014–2015), not a replacement for the current comparative mutation-rate dataset. Only the parsed numerical results and reuse audit are distributed here. No primary genome sequences, individual-level data or historical manuscript drafts are included.

## Files

- `historical_records.csv`
- `reuse_audit.csv`: principal candidate taxa and overlap with the 221-taxon compilation (166 complete) assembled December 2026.
- `candidate_additions.csv`: direct modern archaeal measurements and the indirect Buchnera lower bound.

The parsed table contains 138 records from Figures/mutve.dat, preserving both historical rate columns where an exact identifier match exists in manyspecies.dat. Three exact-identifier rows disagree: poliovirus, measles, Neurospora crassa. Nine rows are unmatched, including two HIV entries. Entropy is archived for reproducibility, not used in the current scaling analysis. Historical strain-level entries repeatedly assign the same published species-level mutation rate and must not be treated as independent measurements. No genome lengths appear in the core source tables.

Before inclusion, confirm matching genome lengths, mutation type, time unit and study provenance. Keep per-strand-copying viral rates distinct from per-cell-infection rates. These historical records are not merged into the primary empirical regression dataset.

## References

- Lynch (2010), Evolution of the mutation rate. https://doi.org/10.1016/j.tig.2010.05.003
- Sanjuan et al. (2010), Viral mutation rates. https://doi.org/10.1128/JVI.00694-10
- Drake (1991), A constant rate of spontaneous mutation in DNA-based microbes. https://doi.org/10.1073/pnas.88.16.7160
- Drake (1993), Rates of spontaneous mutation among RNA viruses. https://doi.org/10.1073/pnas.90.9.4171
- Grogan et al. (2001), Genetic fidelity under harsh conditions. https://doi.org/10.1073/pnas.141113098
- Moran et al. (2009), The dynamics and time scale of ongoing genomic erosion in symbiotic bacteria. https://pubmed.ncbi.nlm.nih.gov/19150844/
- Haloferax volcanii MA-WGS (2020). https://pmc.ncbi.nlm.nih.gov/articles/PMC7404244/
- Halobacterium salinarum MA-WGS (2023). https://pmc.ncbi.nlm.nih.gov/articles/PMC9997560/
