from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import linregress
import sys
# Optional positional argument: directory containing the existing analysis CSVs.
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/"analysis_inputs"
out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
d=pd.read_csv(Path(__file__).resolve().parent/'updated_data/matched_taxa.csv')
r=pd.read_csv(root/'mutation_robustness/regressions.csv')
groups={'rna':'RNA viruses','dna':'DNA viruses','retro':'Reverse-transcribing viruses','bact':'Bacteria','uni':'Unicellular eukaryotes','multi':'Multicellular eukaryotes'}
rng=np.random.default_rng(1841)
fits={}; slopes=[]; med=[]
for j,(key,name) in enumerate(groups.items()):
    s=d[d.regime==name].copy();s['jitter']=j+rng.uniform(-.22,.22,len(s));s[['taxon','genome_bp','mu_median','mu_year','T_genome','jitter']].to_csv(out/f'{key}.csv',index=False,na_rep='nan')
    f=linregress(np.log10(s.genome_bp),np.log10(s.mu_median));from scipy.stats import t
    ci=t.ppf(.975,len(s)-2)*f.stderr
    slopes.append(dict(row=j,group=name,method='OLS',n=len(s),beta=f.slope,low=f.slope-ci,high=f.slope+ci))
    x=np.array([s.genome_bp.min(),s.genome_bp.max()]);fits[f'x_{key}']=x;fits[f'y_{key}']=10**(f.intercept+f.slope*np.log10(x)); med.append(dict(row=j,median=s.T_genome.median()))
# Archaea shown as independent markers; the pooled prokaryotic fit is a nested comparison.
ar=d[d.regime=='Archaea'].copy();ar['jitter']=6
ar[['taxon','genome_bp','mu_median','mu_year','T_genome','jitter']].to_csv(out/'arch.csv',index=False,na_rep='nan')
pr=d[d.regime.isin(['Bacteria','Archaea'])];f=linregress(np.log10(pr.genome_bp),np.log10(pr.mu_median));ci=t.ppf(.975,len(pr)-2)*f.stderr
slopes.append(dict(row=6,group='Prokaryotes',method='OLS',n=len(pr),beta=f.slope,low=f.slope-ci,high=f.slope+ci))
x=np.array([pr.genome_bp.min(),pr.genome_bp.max()]);fits['x_prok']=x;fits['y_prok']=10**(f.intercept+f.slope*np.log10(x))
for k,(name,method) in enumerate([('All eukaryotes','OLS full matched'),('All eukaryotes','PGLS strict'),('Multicellular','OLS full matched'),('Multicellular','PGLS strict')],7):
    a=r[(r.subset==name)&(r.model=='Annual')&(r.method==method)].iloc[0];slopes.append(dict(row=k,group=name+' / year',method=method,n=a.n,beta=a.beta,low=a.low,high=a.high))
    if k<9:
        x=np.array([d.mu_year.notna().pipe(lambda m:d.loc[m,'genome_bp'].min()),d.loc[d.mu_year.notna(),'genome_bp'].max()]);key='annual_ols' if k==7 else 'annual_pgls';fits[f'x_{key}']=x;fits[f'y_{key}']=10**(a.intercept+a.beta*np.log10(x))
pd.DataFrame(fits).to_csv(out/'fits.csv',index=False)
a=pd.DataFrame(slopes);a['minus']=a.beta-a.low;a['plus']=a.high-a.beta;a.to_csv(out/'slopes.csv',index=False)
for i,s in a.iterrows():
    s.to_frame().T.to_csv(out/f'slope_{i}.csv',index=False)
pd.DataFrame(med).to_csv(out/'medians.csv',index=False)
print(a.to_string(index=False));print('Total taxa',len(d),'annual',d.mu_year.notna().sum())
