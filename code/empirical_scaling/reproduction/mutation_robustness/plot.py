from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'matched_taxa.csv');r=pd.read_csv(p/'regressions.csv');loo=pd.read_csv(p/'leave_one_group_out.csv')
plt.rcParams.update({'font.size':10,'axes.labelweight':'bold','axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','font.family':'DejaVu Sans'})
order=['RNA viruses','DNA viruses','Reverse-transcribing viruses','Bacteria','Unicellular eukaryotes','Multicellular eukaryotes']
colors=dict(zip(order,plt.rcParams['axes.prop_cycle'].by_key()['color']))
short=['RNA viruses','DNA viruses','Reverse-transcribing','Bacteria','Unicellular euk.','Multicellular euk.']

def fetch(sub,model,method):return r[(r.subset==sub)&(r.model==model)&(r.method==method)].iloc[0]
def fit_line(ax,z,xx,yy,c,ls='-',lw=1.4):
 b,a=np.polyfit(np.log10(z[xx]),np.log10(z[yy]),1);x=np.geomspace(z[xx].min(),z[xx].max(),100);ax.plot(x,10**a*x**b,c=c,ls=ls,lw=lw)
def panel(ax,label,title): ax.set_title(label+'  '+title,loc='left',fontweight='bold',fontsize=12,pad=12)
fig,axs=plt.subplots(2,2,figsize=(13.6,10.1),gridspec_kw={'width_ratios':[1,1.1]},layout='constrained')
a,b,c,e=axs.flat
for g,s in zip(order,short):
 z=d[d.regime==g];a.scatter(z.genome_bp,z.mu_median,s=23,c=colors[g],alpha=.74,label=f'{s} ({len(z)})',edgecolors='none');fit_line(a,z,'genome_bp','mu_median',colors[g])
x=np.geomspace(d.genome_bp.min(),d.genome_bp.max(),300)
for val,ls in [(1,'--'),(.0033,':')]:a.plot(x,val/x,ls,c='.25',lw=1.3,label=f'T = {val:g}')
a.set(xscale='log',yscale='log',xlabel='Genome length (bp)',ylabel='Mutation rate per site per reported unit');a.legend(fontsize=7.7,ncol=2,loc='upper right',frameon=False);panel(a,'a','Mutation rates across 166 taxa')
z=d[(d.domain=='Eukaryota')&(d.generation_years>0)].copy()
for g in order[-2:]:
 q=z[z.regime==g];b.scatter(q.genome_bp,q.mu_year,c=colors[g],s=26,alpha=.75,edgecolors='none',label=f'{g} ({len(q)})')
fit_line(b,z,'genome_bp','mu_year','.15',lw=2);v=fetch('All eukaryotes','Annual','PGLS strict');q=z[z.tree_match.isin(['exact','subspecies'])];x=np.geomspace(q.genome_bp.min(),q.genome_bp.max(),100);b.plot(x,10**v.intercept*x**v.beta,'--',c='.25',lw=1.7,label=f'Phylogenetic fit: β = {v.beta:.2f}')
b.plot([],[],c='.15',lw=2,label='OLS fit: β = −1.08');b.set(xscale='log',yscale='log',xlabel='Genome length (bp)',ylabel='Mutation rate per site per year');b.legend(fontsize=8,loc='upper right',frameon=False);panel(b,'b','Annual rates in 104 eukaryotic taxa')
rows=[]
for g,s in zip(order,short):rows.append((s,fetch(g,'Generation','OLS reported unit'),colors[g]))
for s,sub in [('All euk. / yr','All eukaryotes'),('Multicellular / yr','Multicellular')]:rows.append((s,fetch(sub,'Annual','PGLS strict'),'.15'))
c.axvline(-1,ls='--',c='.25',lw=1.3);c.axvline(0,ls=':',c='.55',lw=1);c.set_xlim(-4.65,3.75)
for i,(lab,v,col) in enumerate(rows):
 y=len(rows)-1-i;c.errorbar(v.beta,y,xerr=[[v.beta-v.low],[v.high-v.beta]],fmt='o',color=col,capsize=3,ms=5,lw=1.6);c.text(2.32,y,f'{v.beta:+.2f} [{v.low:+.2f}, {v.high:+.2f}]',fontsize=8,va='center',ha='left',clip_on=False)
c.set_yticks(range(len(rows)),[f'{lab} ({v.n})' for lab,v,col in rows][::-1]);c.set_xticks([-4,-3,-2,-1,0,1,2]);c.set_xlabel('Scaling exponent β (95% CI)');c.set_ylim(-.6,len(rows)-.4);panel(c,'c','Scaling exponents by biological regime')
# raw intensity distribution, not annual T
rng=np.random.default_rng(14)
for i,g in enumerate(order):
 q=d[d.regime==g];e.scatter(q.T_genome,i+rng.uniform(-.20,.20,len(q)),c=colors[g],s=19,alpha=.67,edgecolors='none');m=q.T_genome.median();e.plot([m,m],[i-.31,i+.31],c=colors[g],lw=3)
for val,ls in [(1,'--'),(.0033,':')]:e.axvline(val,ls=ls,c='.25',lw=1.4)
e.set(yticks=range(len(order)),yticklabels=short,xscale='log',xlabel='Mutations per genome per reported unit',ylim=(-.6,len(order)-.4));e.invert_yaxis();e.legend(handles=[Line2D([0],[0],c='.25',ls='--',label='T = 1'),Line2D([0],[0],c='.25',ls=':',label='T = 0.0033'),Line2D([0],[0],c='.25',lw=3,label='Group median')],frameon=False,fontsize=8,loc='upper right');panel(e,'d','Genomic mutation intensities')
for ext in ['png','svg']:fig.savefig(p/f'empirical_scaling.{ext}',dpi=260,bbox_inches='tight')
plt.close(fig)
# sensitivity: same strict subset comparison, extended mapping, freely fitted time
fig,(a,b)=plt.subplots(1,2,figsize=(12.8,6.3),layout='constrained',gridspec_kw={'width_ratios':[1.12,1]})
rows=[]
for sub in ['All eukaryotes','Multicellular','Animals only']:
 for model,method,lab in [('Generation','PGLS strict','Per generation'),('Annual','PGLS strict','Per year'),('Annual','PGLS extended','Per year, extended'),('Joint','PGLS strict','Free time exponent')]:rows.append((sub,lab,fetch(sub,model,method)))
for i,(sub,lab,v) in enumerate(rows):
 y=len(rows)-1-i;col=colors[order[-1]] if sub=='Multicellular' else colors[order[-2]] if sub=='All eukaryotes' else '.35';a.errorbar(v.beta,y,xerr=[[v.beta-v.low],[v.high-v.beta]],fmt='o',color=col,capsize=3,ms=5);a.text(1.0,y,f'{v.beta:+.2f}',va='center',fontsize=9)
a.axvline(-1,c='.3',ls='--');a.axvline(0,c='.5',ls=':');a.set(yticks=range(len(rows)),yticklabels=[f'{sub}: {lab} ({v.n})' for sub,lab,v in rows][::-1],xlabel='Genome-size exponent β (95% CI)',xlim=(-2.1,1.35));panel(a,'a','Phylogenetic model sensitivity')
for i,sub in enumerate(['All eukaryotes','Multicellular','Animals only']):
 for j,model in enumerate(['Annual','Joint']):
  q=loo[(loo.subset==sub)&(loo.model==model)&(loo.method=='PGLS strict')];y=5-i*2-j;b.scatter(q.beta,np.full(len(q),y)+rng.uniform(-.13,.13,len(q)),s=24,alpha=.7,label=None);v=fetch(sub,model,'PGLS strict');b.plot(v.beta,y,'D',c='.2',ms=6)
b.axvline(-1,c='.3',ls='--');b.axvline(0,c='.5',ls=':');b.set(yticks=range(6),yticklabels=[f'{sub}: {model}' for sub in ['All eukaryotes','Multicellular','Animals only'] for model in ['Annual','Joint']][::-1],xlabel='Genome-size exponent after excluding a group',xlim=(-1.6,.6));b.legend(handles=[Line2D([0],[0],marker='D',c='.2',ls='',label='Full fit'),Line2D([0],[0],marker='o',c='.45',ls='',label='Leave-one-group-out')],frameon=False,fontsize=9,loc='lower left');panel(b,'b','Robustness to taxonomic composition')
for ext in ['png','svg']:fig.savefig(p/f'phylogenetic_sensitivity.{ext}',dpi=260,bbox_inches='tight')
