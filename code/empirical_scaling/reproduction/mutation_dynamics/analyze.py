import numpy as np
import pandas as pd
from scipy.stats import linregress, binomtest
import matplotlib.pyplot as plt
from pathlib import Path
out=Path(__file__).resolve().parent
# Tenaillon et al. 2016, MutationTypesThroughTime.txt, syn column.
# Entries are the two sampled clones at each time, in source order.
# Source: https://zenodo.org/records/5004468/files/MutationTypesThroughTime.txt?download=1
counts={
'Ara+1':[(1,1),(1,2),(4,3),(5,6),(7,8)],
'Ara+2':[(0,0),(0,0),(0,2),(1,0),(0,0)],
'Ara+3':[(77,89),(220,215),(292,289),(389,389),(450,407)],
'Ara+4':[(0,0),(1,1),(1,2),(3,2),(2,2)],
'Ara+5':[(0,0),(3,3),(2,2),(4,4),(5,4)],
'Ara+6':[(62,79),(140,163),(214,211),(267,227),(293,286)],
'Ara-1':[(1,1),(0,0),(46,57),(82,112),(153,162)],
'Ara-2':[(87,95),(164,161),(232,162),(271,291),(262,291)],
'Ara-3':[(0,0),(1,1),(2,4),(86,6),(178,194)],
'Ara-4':[(68,79),(182,170),(252,237),(298,303),(349,346)],
'Ara-5':[(3,2),(2,2),(3,2),(3,4),(3,4)],
'Ara-6':[(1,1),(2,1),(2,3),(2,4),(3,4)]}
early={'Ara+3','Ara+6','Ara-2','Ara-4'}
late={'Ara-1','Ara-3'}
rows=[]
for pop, pairs in counts.items():
    group='Early hypermutator' if pop in early else 'Late hypermutator' if pop in late else 'Nonmutator'
    for j,(g,pair) in enumerate(zip([10000,20000,30000,40000,50000],pairs)):
        for k,c in enumerate(pair): rows.append((pop,group,g,k+1,c))
df=pd.DataFrame(rows,columns=['population','group','generation','clone_source_order','synonymous_count'])
df.to_csv(out/'ltee_synonymous_counts.csv',index=False)
means=df.groupby(['population','group','generation'],as_index=False).synonymous_count.mean()
wide=means.pivot(index=['population','group'],columns='generation',values='synonymous_count').reset_index()
wide['early_syn_per_1000_gen']=(wide[20000]-wide[10000])/10
wide['late_syn_per_1000_gen']=(wide[50000]-wide[30000])/20
wide['late_over_early']=wide['late_syn_per_1000_gen']/wide['early_syn_per_1000_gen'].where(wide['early_syn_per_1000_gen']>0)
wide['percent_reduction']=100*(1-wide['late_over_early'])
wide.to_csv(out/'ltee_window_rates.csv',index=False)
print(wide.to_string(index=False))
print(wide.groupby('group')[['early_syn_per_1000_gen','late_syn_per_1000_gen']].mean())
a=wide[wide.group=='Early hypermutator']; print('early hypermutator ratio mean',a.late_over_early.mean(),'median',a.late_over_early.median(),'one sided sign',binomtest((a.late_over_early<1).sum(),len(a),.5,alternative='greater').pvalue)
# Published genomic estimates Wielgoss et al. 2013, table 2. Ancestor estimate cited in text.
trans=pd.DataFrame({'background':['Ancestor','mutT','mutT mutY-E','mutT mutY-L'],'origin_generation':[0,21612,26769,30821],'T':[.00041,.061,.027,.039],'T_low':[np.nan,.049,.023,.030],'T_high':[np.nan,.088,.032,.048],'genetic_load':[np.nan,.013,.0073,.0093]})
trans.to_csv(out/'ltee_genotype_mutation_rates.csv',index=False)
# Liu & Zhang 2019 Fig 2A & Fig 3A: approximate visually digitized means.
# Exact printed SNV values for YPD and LiCl; remaining entries approximate.
yeast=pd.DataFrame({'medium':['YPD','CuSO4','YNB','YPX','LiCl','YPL','NaCl'],'growth_per_hour':[.440,.446,.363,.330,.263,.252,.246],'mu_per_division':[1.95e-10,2.28e-10,3.31e-10,2.20e-10,6.97e-10,2.91e-10,4.67e-10]})
yeast['generation_hours']=np.log(2)/yeast.growth_per_hour
yeast['mu_per_year']=yeast.mu_per_division*24*365.25/yeast.generation_hours
yeast.to_csv(out/'yeast_approximate_figure_values.csv',index=False)
for y in ['mu_per_division','mu_per_year']:
    fit=linregress(np.log(yeast.generation_hours),np.log(yeast[y])); print(y,'range ratio',yeast[y].max()/yeast[y].min(),'log SD',np.log(yeast[y]).std(),'beta',fit.slope,'p',fit.pvalue)
# Exact ratios reported in paper, not digitized.
fold=pd.DataFrame({'mutation_type':['SNV','Small indel','Segmental duplication/deletion','Chromosome gain/loss'],'per_generation_fold':[3.6,8.4,36.2,35.6],'per_year_fold':[2.6,5,25.7,25.3]})
fold['log_range_reduction_pct']=100*(1-np.log(fold.per_year_fold)/np.log(fold.per_generation_fold));fold.to_csv(out/'yeast_published_fold_ranges.csv',index=False)
print(fold.to_string(index=False))
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelweight':'bold','figure.dpi':120})
# Two clearly distinct panels as separate plot files.
fig,ax=plt.subplots(figsize=(8,5))
for pop,sub in means.groupby('population'):
    ax.plot(sub.generation/1000,sub.synonymous_count,marker='o',label=pop)
ax.set_yscale('symlog',linthresh=1);ax.set(xlabel='Evolutionary time (thousands of generations)',ylabel='Synonymous differences from ancestor',title='LTEE: 12 bacterial populations, two clones per time point');ax.legend(ncol=3,fontsize=9,frameon=False);fig.tight_layout();fig.savefig(out/'ltee_trajectories.png',dpi=220);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,4.6))
for _,r in a.iterrows():
    ax.plot([0,1],[r.early_syn_per_1000_gen,r.late_syn_per_1000_gen],marker='o',label=r.population)
ax.set_xticks([0,1],['10–20k generations','30–50k generations']);ax.set_xlim(-.2,1.2);ax.set(ylabel='Synonymous differences / 1,000 generations',title='Four populations already hypermutable at 10k');ax.legend(frameon=False,ncol=2);fig.tight_layout();fig.savefig(out/'ltee_early_late.png',dpi=220);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8)); x=np.arange(len(fold));w=.34
ax.bar(x-w/2,fold.per_generation_fold,w,label='Per generation');ax.bar(x+w/2,fold.per_year_fold,w,label='Per year');ax.set_yscale('log');ax.set_xticks(x,['SNV','Small indel','Segmental\nchanges','Chromosome\nchanges']);ax.set_ylabel('Maximum / minimum rate across media');ax.set_title('Yeast: time normalization reduces mutation-rate variation');ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/'yeast_normalization.png',dpi=220);plt.close(fig)
