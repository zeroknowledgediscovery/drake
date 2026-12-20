from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import linregress
root=Path(__file__).resolve().parent
D=pd.read_csv(root.parent/'mutation_rates/mutation_rate_taxa_complete.csv')
G=pd.read_csv(root/'generation_times.tsv',sep='\t')
# Use canonicalization already applied in the integrated dataset; use exact species-level time for Canis lupus, retain original time table.
G=G[~G.taxon_reported.eq('Canis lupus familiaris')].copy()
G['taxon']=G.taxon_reported.replace({'Ceratotherium simum simum':'Ceratotherium simum','Cervus elaphus yarkandensis':'Cervus elaphus','Gallus gallus domesticus':'Gallus gallus','Saimiri boliviensis boliviensis':'Saimiri boliviensis','Tupaia chinensis belangeri':'Tupaia belangeri'})
assert G.taxon.is_unique
G.loc[G.generation_years<=0,'generation_years']=np.nan
D=D.merge(G,on='taxon',how='left',validate='one_to_one')
D['generation_time_source']=np.where(D.generation_years.notna(),'Wang_Obbard_DB_2026 gs_gt, Gt_Year','')
D['mu_year']=D.mu_median/D.generation_years
D['T_year']=D.mu_year*D.genome_bp
D['T_coding_year']=D.mu_year*D.coding_bp
# Previously discussed estimates: illustrative sex-averaged division counts; not newly collected.
D['germline_divisions']=D.taxon.map({'Drosophila melanogaster':36,'Mus musculus':43.5,'Homo sapiens':216})
D['mu_division_approx']=D.mu_median/D.germline_divisions
D['T_division_approx']=D.mu_division_approx*D.genome_bp
D['T_coding_division_approx']=D.mu_division_approx*D.coding_bp
D['ln']=np.log10(D.genome_bp);D['lm']=np.log10(D.mu_median);D['lg']=np.log10(D.generation_years);D['lc']=np.log10(D.coding_bp);D['ly']=np.log10(D.mu_year);D['ld']=np.log10(D.mu_division_approx)
D['taxgroup']=D.group.str.strip().replace({'human':'primates'})
E=D[D.domain.eq('Eukaryota')].copy(); M=E[~E.group.eq('unicellular')].copy()
R=[]
def fit(z,label,formula,x='ln',panel='',subset=''):
    f=smf.ols(formula,z,missing='drop').fit()
    ci=f.conf_int(); row=dict(panel=panel,subset=subset,model=label,n=int(f.nobs),slope=f.params[x],low=ci.loc[x,0],high=ci.loc[x,1],p_slope_zero=f.pvalues[x],p_slope_minus1=float(f.t_test(f'{x} = -1').pvalue),generation_coefficient=f.params.get('lg',np.nan),generation_low=ci.loc['lg',0] if 'lg' in ci.index else np.nan,generation_high=ci.loc['lg',1] if 'lg' in ci.index else np.nan,r_squared=f.rsquared,formula=formula)
    R.append(row);return f
for z,subset in [(E,'All eukaryotes'),(M,'Multicellular')]:
    fit(z,'Unadjusted (full)','lm ~ ln',panel='Full',subset=subset)
    fit(z,'Taxon-group intercepts (full)','lm ~ ln + C(taxgroup)',panel='Full',subset=subset)
    t=z.dropna(subset=['lg']);
    for label,formula in [('Unadjusted','lm ~ ln'),('Taxon-group intercepts','lm ~ ln + C(taxgroup)'),('Generation time covariate','lm ~ ln + lg'),('Time + taxon-group intercepts','lm ~ ln + lg + C(taxgroup)'),('Per year','ly ~ ln'),('Per year + taxon-group intercepts','ly ~ ln + C(taxgroup)')]: fit(t,label,formula,panel='Time-matched',subset=subset)
    c=z.dropna(subset=['lc']);
    for zz,suf in [(c,''),(c[c.taxon.ne('Neurospora crassa')],' excluding N. crassa')]:
        fit(zz,'Total genome'+suf,'lm ~ ln',panel='Coding-matched',subset=subset)
        fit(zz,'Coding genome'+suf,'lm ~ lc',x='lc',panel='Coding-matched',subset=subset)
    both=c.dropna(subset=['lg']);
    for x,lab in [('ln','Total'),('lc','Coding')]:
        fit(both,lab+' genome, per generation',f'lm ~ {x}',x=x,panel='Time+coding-matched',subset=subset)
        fit(both,lab+' genome, time covariate',f'lm ~ {x} + lg',x=x,panel='Time+coding-matched',subset=subset)
        fit(both,lab+' genome, per year',f'ly ~ {x}',x=x,panel='Time+coding-matched',subset=subset)
# 3 species: purely illustrative per-division conversion, do not present CIs as robust.
three=M.dropna(subset=['ld'])
for x,lab in [('ln','Total'),('lc','Coding')]:
    fit(three,lab+' genome, per generation',f'lm ~ {x}',x=x,panel='Division illustration',subset='Three species')
    fit(three,lab+' genome, per division',f'ld ~ {x}',x=x,panel='Division illustration',subset='Three species')
res=pd.DataFrame(R);res.to_csv(root/'adjustment_regressions.csv',index=False)
D.drop(columns=['ln','lm','lg','lc','ly','ld']).to_csv(root/'adjusted_mutation_rates.csv',index=False)
print(res[['panel','subset','model','n','slope','low','high','generation_coefficient','generation_low','generation_high','p_slope_minus1']].round(3).to_string(index=False))
print('\nDivision illustrations\n',three[['taxon','genome_bp','coding_bp','mu_median','germline_divisions','mu_division_approx','T_division_approx','T_coding_division_approx']].to_string(index=False))
print('\nGeneration times missing in multicellular:',M.loc[M.lg.isna(),'taxon'].tolist())
