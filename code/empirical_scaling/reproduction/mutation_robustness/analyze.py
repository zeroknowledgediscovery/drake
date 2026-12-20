from pathlib import Path
import numpy as np,pandas as pd
from Bio import Phylo
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import minimize_scalar
from scipy.stats import t,f
import statsmodels.api as sm
ROOT=Path(__file__).resolve().parent
D=pd.read_csv(ROOT/'adjusted_mutation_rates.csv')
D['ln']=np.log10(D.genome_bp);D['lm']=np.log10(D.mu_median);D['lg']=np.log10(D.generation_years);D['ly']=D.lm-D.lg
D['regime']=D.apply(lambda x: ('Reverse-transcribing viruses' if 'retro' in x.group.lower() else 'RNA viruses' if 'rna' in x.group.lower() else 'DNA viruses') if x.domain=='Virus' else 'Bacteria' if x.domain=='Bacteria' else 'Unicellular eukaryotes' if x.group=='unicellular' else 'Multicellular eukaryotes',axis=1)
# retain source classification for primary comparison, including Ectocarpus as unicellular; sensitivity moves it.
T=Phylo.read(ROOT/'tree.nwk','newick');tips={x.name.replace('_',' '):x for x in T.get_terminals()}; depths=T.depths();height=max(depths[x] for x in tips.values())
proxy={'Amphilophus':'Amphilophus labiatus','Bombus terrestris':'Bombus','Brassica rapa':'Brassica juncea','Cervus elaphus':'Cervus hanglu','Emiliania huxleyi':'Emiliania','Giraffa camelopardalis':'Giraffa reticulata','Gyps fulvus':'Gyps','Heliconius melpomene':'Heliconius ethilla','Oryza sativa':'Oryza longistaminata','Pelecanus crispus':'Pelecanus occidentalis','Pristionchus pacificus':'Pristionchus','Zea mays':'Zea diploperennis','Homo sapiens':'Homo sapiens neanderthalensis'}
# human proxy conservatively omitted in strict match; wolf choice is consistent with earlier generation-time mapping.
subspecies={'Canis lupus':'Canis lupus lupus'}
for x in D[D.domain=='Eukaryota'].taxon:
 if x not in tips and x not in proxy and x not in subspecies:
  m=[y for y in tips if y.startswith(x+' ')]
  if len(m)==1: subspecies[x]=m[0]
D['tree_tip']=D.taxon.map(lambda x:x if x in tips else subspecies.get(x,proxy.get(x,'')))
D['tree_match']=D.apply(lambda x:'exact' if x.taxon in tips else 'subspecies' if x.taxon in subspecies else 'proxy' if x.taxon in proxy else 'missing',axis=1)
D.to_csv(ROOT/'matched_taxa.csv',index=False)
# Brownian correlation (shared root-to-MRCA length, ultrametric)
TT=list(tips); idx={v:i for i,v in enumerate(TT)}; C=np.eye(len(TT))
for i in range(len(TT)):
 for j in range(i): C[i,j]=C[j,i]=depths[T.common_ancestor(tips[TT[i]],tips[TT[j]])]/height
# design: univariate annual or generation; joint generation time free
rng=np.random.default_rng(87302)
def design(d,model):
 cols=['ln']+(['lg'] if model=='Joint' else [])
 return np.column_stack([np.ones(len(d)),d[cols].values]),d['ly' if model=='Annual' else 'lm'].values

def fit(X,y,C=None,lam_fixed=None):
 n,k=X.shape
 def calc(lam,full=False):
  if C is None: x,z=X,y;ld=0.
  else:
   L=cholesky((1-lam)*np.eye(n)+lam*C,lower=True);x=solve_triangular(L,X,lower=True);z=solve_triangular(L,y,lower=True);ld=2*np.log(L.diagonal()).sum()
  b=np.linalg.lstsq(x,z,rcond=None)[0];rss=np.sum((z-x@b)**2);ll=-.5*(n*(np.log(2*np.pi*rss/n)+1)+ld)
  if not full:return -ll
  cov=np.linalg.inv(x.T@x)*rss/(n-k);se=np.sqrt(np.diag(cov));q=t.ppf(.975,n-k);p1=2*t.sf(abs((b[1]+1)/se[1]),n-k);p0=2*t.sf(abs(b[1]/se[1]),n-k)
  pj=np.nan
  if k==3:
   delta=b[1:]-[-1,1];pj=f.sf(delta@np.linalg.solve(cov[1:,1:],delta)/2,2,n-k)
  return dict(beta=b[1],low=b[1]-q*se[1],high=b[1]+q*se[1],gamma=b[2] if k==3 else np.nan,gamma_low=b[2]-q*se[2] if k==3 else np.nan,gamma_high=b[2]+q*se[2] if k==3 else np.nan,lambda_ml=lam if C is not None else np.nan,p_beta_minus1=p1,p_beta_zero=p0,p_joint_theory=pj,intercept=b[0],loglik=ll,coef=b,rss=rss)
 if C is None:lam=0
 elif lam_fixed is not None:lam=lam_fixed
 else:
  opt=minimize_scalar(calc,bounds=(0,.999999),method='bounded',options={'xatol':1e-6});lam=min([0.,opt.x,.999999],key=calc)
 return calc(lam,True)
def covar(d):
 ids=[idx[v] for v in d.tree_tip];return C[np.ix_(ids,ids)]

def record(d,model,method,subset,boot=0):
 X,y=design(d,model); cc=covar(d) if method.startswith('PGLS') else None;v=fit(X,y,cc); b=v.pop('coef');rss=v.pop('rss');out=dict(subset=subset,model=model,method=method,n=len(d),**v)
 if boot:
  samples=[]
  if cc is None:
   for i in range(boot):
    ix=rng.integers(0,len(d),len(d));xx=X[ix]; yy=y[ix]
    if np.linalg.matrix_rank(xx)==xx.shape[1]:samples.append(np.linalg.lstsq(xx,yy,rcond=None)[0][1])
  else:
   L=cholesky((1-v['lambda_ml'])*np.eye(len(d))+v['lambda_ml']*cc,lower=True);sig=np.sqrt(rss/(len(d)-X.shape[1]))
   for i in range(boot):
    yy=X@b+sig*L@rng.standard_normal(len(d));samples.append(fit(X,yy,cc)['beta'])
  out['boot_low'],out['boot_high']=np.quantile(samples,[.025,.975]);out['boot_reps']=len(samples)
 return out
rows=[];leave=[];within=[]
e=D[D.domain=='Eukaryota'].copy(); m=e[e.generation_years>0];
for name,sub in [('All eukaryotes',m),('Multicellular',m[m.regime=='Multicellular eukaryotes']),('Animals only',m[m.group.isin(['arthropods','worm','human','primates','mammals','birds','fish','reptiles','Echinodermata'])])]:
 for model in ['Generation','Annual','Joint']:
  rows.append(record(sub,model,'OLS full matched',name,3000))
  for strict in [True,False]:
   z=sub[sub.tree_match.isin(['exact','subspecies'] if strict else ['exact','subspecies','proxy'])]
   label='strict' if strict else 'extended'
   rows.append(record(z,model,'OLS '+label,name))
   rows.append(record(z,model,'PGLS '+label,name,400 if strict else 0))
  # original taxon groups for comparison
  X,y=design(sub,model);X=np.column_stack([X,pd.get_dummies(sub.taxgroup,drop_first=True,dtype=float).values]);v=sm.OLS(y,X).fit();ci=v.conf_int();rows.append(dict(subset=name,model=model,method='OLS taxon intercepts',n=len(sub),beta=v.params[1],low=ci[1,0],high=ci[1,1],gamma=v.params[2] if model=='Joint' else np.nan,gamma_low=ci[2,0] if model=='Joint' else np.nan,gamma_high=ci[2,1] if model=='Joint' else np.nan,p_beta_minus1=2*t.sf(abs((v.params[1]+1)/v.bse[1]),v.df_resid)))
 for g in sorted(sub.taxgroup.unique()):
  z=sub[sub.taxgroup!=g];q=z[z.tree_match.isin(['exact','subspecies'])]
  for model in ['Annual','Joint']:
   for zz,method in [(z,'OLS'),(q,'PGLS strict')]:
    v=record(zz,model,method,name);v['excluded_group']=g;leave.append(v)
 for g,z in sub.groupby('taxgroup'):
  if len(z)>=5:
   for model in ['Generation','Annual','Joint']:
    if np.linalg.matrix_rank(design(z,model)[0])==design(z,model)[0].shape[1]:within.append(record(z,model,'OLS',g))
for name,sub in D.groupby('regime'):
 rows.append(record(sub,'Generation','OLS reported unit',name,3000))
# sensitivity of Ectocarpus reclassification and extreme Neurospora (full generation only)
for label,sub in [('Multicellular + Ectocarpus',m[(m.regime=='Multicellular eukaryotes')|(m.taxon=='Ectocarpus siliculosus')]),('Full multicellular without N. crassa',e[(e.regime=='Multicellular eukaryotes')&(e.taxon!='Neurospora crassa')])]:
 for model in (['Generation','Annual','Joint'] if sub.lg.notna().all() else ['Generation']):rows.append(record(sub,model,'OLS sensitivity',label,3000))
for name,df in [('regressions',rows),('leave_one_group_out',leave),('within_group',within)]:pd.DataFrame(df).to_csv(ROOT/(name+'.csv'),index=False)
print(pd.DataFrame(rows).query("subset in ['All eukaryotes','Multicellular','Animals only'] and method in ['OLS full matched','PGLS strict','PGLS extended']")[['subset','model','method','n','beta','low','high','gamma','lambda_ml','boot_low','boot_high','p_joint_theory']].round(3).to_string(index=False))
print('LEAVE OUT RANGES');print(pd.DataFrame(leave).groupby(['subset','model','method']).beta.agg(['min','max']).round(3))
print('groups'); print(pd.DataFrame(rows).query("method=='OLS reported unit'")[['subset','n','beta','low','high','boot_low','boot_high']].round(3))
