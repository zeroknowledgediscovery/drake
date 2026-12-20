from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import linregress
p=Path(__file__).resolve().parent
D=pd.read_csv(p/'adjusted_mutation_rates.csv');R=pd.read_csv(p/'adjustment_regressions.csv'); E=D[(D.domain=='Eukaryota')&D.generation_years.notna()].copy()
E['category']=np.where(E.group.eq('unicellular'),'Unicellular','Multicellular')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.labelweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1,'svg.fonttype':'none','xtick.direction':'out','ytick.direction':'out'})
fig=plt.figure(figsize=(15.6,7.2));gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.3],left=.065,right=.95,bottom=.21,top=.85,wspace=.42)
colors={'Unicellular':'#0072B2','Multicellular':'#D55E00'}
for i,(col,title,ylabel) in enumerate([('mu_median','Per organismal generation','Per-site mutation rate / generation'),('mu_year','Per year','Per-site mutation rate / year')]):
    ax=fig.add_subplot(gs[0,i])
    for g,sub in E.groupby('category'):
        ax.scatter(sub.genome_bp,sub[col],s=29,alpha=.8,edgecolor='white',lw=.4,color=colors[g],label=f'{g} ({len(sub)})')
    for g,sub in [('All',E),('Multicellular',E[E.category.eq('Multicellular')])]:
        r=linregress(np.log10(sub.genome_bp),np.log10(sub[col])); xx=np.geomspace(sub.genome_bp.min(),sub.genome_bp.max(),100)
        ax.plot(xx,10**r.intercept*xx**r.slope,color='#222222' if g=='All' else colors[g],lw=2,ls='-' if g=='All' else '--')
    ax.set(xscale='log',yscale='log',xlim=(7e6,5e9),xlabel='Genome length (bp)',ylabel=ylabel);ax.grid(alpha=.15,which='major');ax.set_title(f'{chr(97+i)}  {title}',loc='left',fontweight='bold',pad=10)
    if i==0: ax.legend(loc='upper left',fontsize=8,frameon=False)
    ss=R[(R.panel=='Time-matched')&(R.subset=='All eukaryotes')&(R.model==('Unadjusted' if i==0 else 'Per year'))].iloc[0]
    ax.text(.04,.04,rf'Pooled $\beta$ = {ss.slope:+.2f}',transform=ax.transAxes,fontsize=12,fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=3))
ax=fig.add_subplot(gs[0,2]); ax.set_title('c  Estimated scaling exponents',loc='left',fontweight='bold',pad=10)
models=['Unadjusted','Generation time covariate','Time + taxon-group intercepts','Per year','Per year + taxon-group intercepts']
labels=['Per generation','Time covariate','Time + groups','Per year','Annual + groups']
ax.axvline(-1,color='#222222',ls='--',lw=1.4);ax.axvline(0,color='#aaaaaa',lw=.8)
for j,m in enumerate(models):
    for subset,off,c in [('All eukaryotes',.12,'#222222'),('Multicellular',-.12,colors['Multicellular'])]:
        r=R[(R.panel=='Time-matched')&(R.subset==subset)&(R.model==m)].iloc[0];y=len(models)-1-j+off
        ax.errorbar(r.slope,y,xerr=[[r.slope-r.low],[r.high-r.slope]],fmt='o',color=c,ms=5.5,lw=1.7,capsize=3)
ax.set_yticks(range(len(models)),labels[::-1],fontsize=8.5);ax.tick_params(axis='y',length=0,pad=5);ax.set(xlim=(-1.55,1.02),ylim=(-.55,4.65),xlabel=r'Scaling exponent, $\beta$');ax.grid(axis='x',alpha=.15)
ax.text(-1,4.51,'−1',fontsize=9,ha='center',va='bottom',bbox=dict(facecolor='white',edgecolor='none',pad=1))
ax.legend(handles=[Line2D([],[],color='#222222',marker='o',label='All eukaryotes (104)'),Line2D([],[],color=colors['Multicellular'],marker='o',label='Multicellular (93)')],fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.29),ncol=1,frameon=False)
fig.suptitle('Generation-time normalization reverses the apparent scaling in eukaryotes',fontsize=16,fontweight='bold',y=.96)
fig.text(.065,.075,'Same 104 eukaryotic taxa in panels a and b. Black lines: pooled fit; orange dashed lines: multicellular fit.\nAnnual rates are derived by dividing per-generation rates by reported generation time (years); not direct per-division measurements.\nIntervals: conventional OLS 95% CIs; taxon-group intercepts are not phylogenetic correction.',fontsize=9,color='#444444',va='top')
for ext in ['png','svg']:
    fig.savefig(p/f'generation_time_scaling.{ext}',dpi=230,bbox_inches='tight',pad_inches=.2)
