from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import linregress,t
p=Path(__file__).resolve().parent
r=p/'analysis_inputs/mutation_rates'; q=p/'analysis_inputs/mutation_robustness'; out=p/'updated_data';out.mkdir(exist_ok=True)
a=pd.read_csv(p/'archaeal_additions.csv'); d=pd.read_csv(q/'matched_taxa.csv'); est=pd.read_csv(r/'mutation_rate_estimates.csv'); taxa=pd.read_csv(r/'mutation_rate_taxa.csv');
assert not set(a.taxon)&set(taxa.taxon)
rows=[]; erows=[]
for i,x in a.iterrows():
    mu=x.mu_per_site;n=x.genome_bp;rid=f'ARCH{i+1:02d}'
    row=dict(taxon=x.taxon,domain='Archaea',group='archaea',rate_unit='per_site_per_generation',n_estimates=1,mu_median=mu,mu_min=mu,mu_max=mu,genome_bp=n,T_genome=n*mu,n_with_genome_bp=1,methods='MA-WGS',sources=x.source,record_ids=rid,taxon_reported=x.taxon+' '+x.strain,taxgroup='archaea',ln=np.log10(n),lm=np.log10(mu),regime='Archaea',tree_match='not applicable')
    rows.append(row)
    erows.append(dict(record_id=rid,taxon_reported=x.taxon+' '+x.strain,taxon=x.taxon,domain='Archaea',group='archaea',mu_per_site=mu,rate_unit='per_site_per_generation',genome_bp=n,T_genome=n*mu,method='MA-WGS',estimate_level='reported estimate',source=x.source,source_url=x.source_url,source_locator='Results; base substitutions',primary_reference=x.source,genome_size_source=x.genome_source_url,genome_size_note=x.note,eligible_for_species_summary=1,size_available=1))
new=pd.DataFrame(rows);d=pd.concat([d,new],ignore_index=True);taxa=pd.concat([taxa,new.reindex(columns=taxa.columns)],ignore_index=True);est=pd.concat([est,pd.DataFrame(erows)],ignore_index=True)
d.to_csv(out/'matched_taxa.csv',index=False);taxa.to_csv(out/'mutation_rate_taxa.csv',index=False);taxa[taxa.genome_bp.notna() & (taxa.genome_bp>0)].to_csv(out/'mutation_rate_taxa_complete.csv',index=False);est.to_csv(out/'mutation_rate_estimates.csv',index=False)
def fit(name,s):
    f=linregress(np.log10(s.genome_bp),np.log10(s.mu_median)); ci=t.ppf(.975,len(s)-2)*f.stderr
    return dict(model=name,n=len(s),beta=f.slope,low=f.slope-ci,high=f.slope+ci,intercept=f.intercept,r_squared=f.rvalue**2,median_T=s.T_genome.median())
b=d[d.regime=='Bacteria']; ar=d[d.regime=='Archaea'];pr=d[d.regime.isin(['Bacteria','Archaea'])]; no=pr[pr.taxon!='Thermococcus eurythermalis']; raw=pr.copy();idx=raw.taxon=='Thermococcus eurythermalis';raw.loc[idx,'mu_median']=8.501e-9;raw.loc[idx,'T_genome']=raw.loc[idx,'mu_median']*raw.loc[idx,'genome_bp']
res=[fit('Bacteria',b),fit('Prokaryotes',pr),fit('Prokaryotes (unfiltered Thermococcus rate)',raw),fit('Prokaryotes (leave out Thermococcus)',no),fit('Archaea (descriptive only)',ar)]
# Historical Buchnera estimate is a lower bound, not an exact direct rate. Treat as a scenario only.
buch=pd.DataFrame([dict(taxon='Buchnera aphidicola',genome_bp=640000,mu_median=4e-9,T_genome=640000*4e-9)])
res.append(fit('Prokaryotes + Buchnera lower-bound scenario',pd.concat([pr,buch],ignore_index=True)))
pd.DataFrame(res).to_csv(out/'prokaryote_regressions.csv',index=False);print(pd.DataFrame(res).to_string(index=False));print('estimates',len(est),'taxa',len(taxa),'complete',len(d),'annual',d.mu_year.notna().sum())
