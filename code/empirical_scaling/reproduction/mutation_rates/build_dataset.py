#!/usr/bin/env python3
"""Rebuild the supplied harmonized CSV files from the archived extracts.
No external dependencies; run from any directory. All sizes are base pairs.
"""
from pathlib import Path
import csv, math, statistics, collections
P=Path(__file__).resolve().parent
RAW=P/'raw'
EUK='https://github.com/Yiguan/mutation_literature/blob/master/eukaryotic_mutDB_v20261026.xlsx'
VIR='https://github.com/lauringlab/JVI_Gem_2018/blob/master/Figure_1_mu_and_K_data.csv'
LEG='https://github.com/lauringlab/JVI_Gem_2018/blob/master/Lynch_2016_mu_data.csv'
PAN='https://doi.org/10.1093/molbev/msac081'

def get_csv(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))

def put_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def canonical(s):
    # Preserve reported taxa; collapse only unmistakable author suffixes / infraspecific labels.
    return {'Oryza sativa L.':'Oryza sativa','Solanum tuberosum L.':'Solanum tuberosum',
            'Canis lupus familiaris':'Canis lupus','Ceratotherium simum simum':'Ceratotherium simum',
            'Cervus elaphus yarkandensis':'Cervus elaphus','Gallus gallus domesticus':'Gallus gallus',
            'Saimiri boliviensis boliviensis':'Saimiri boliviensis',
            'Tupaia chinensis belangeri':'Tupaia belangeri',
            'Salmonella typhimurium':'Salmonella enterica'}.get(s,s)

rows=[]
legacy=get_csv(RAW/'lynch2016.csv')
leg_by_name={canonical(r['species']):r for r in legacy}
# Eukaryotic source size mapping; missing sizes may use the same named species from legacy source.
euk=[line.split('|') for line in (RAW/'euk_extract.tsv').read_text().splitlines() if line.strip()]
assert len(euk)==167 and sum(len(r[3].split(';')) for r in euk)==321
sizes={canonical(s):(float(g)*1e6,EUK,'gs_gt') for s,group,g,entries in euk if g}

def fmt(x): return '' if x is None else f'{x:.12g}' if isinstance(x,float) else x

def add(name,domain,group,mu,n,coding,unit,method,source,source_url,locator,size_source,size_note='',reference='',level='individual estimate',use=True):
    assert mu>0 and (n is None or n>0)
    row=dict(record_id=f'MR{len(rows)+1:04d}',taxon_reported=name,taxon=canonical(name),domain=domain,group=group,
             mu_per_site=fmt(mu),rate_unit=unit,genome_bp=fmt(n),coding_bp=fmt(coding),T_genome=fmt(mu*n if n else None),
             T_coding=fmt(mu*coding if coding else None),method=method,estimate_level=level,source=source,
             source_url=source_url,source_locator=locator,primary_reference=reference,genome_size_source=size_source,
             genome_size_note=size_note,eligible_for_species_summary=int(use),size_available=int(n is not None))
    rows.append(row)

for s,g,mb,entries in euk:
    k=canonical(s); leg=leg_by_name.get(k)
    if mb: n=float(mb)*1e6; src=EUK; note='gs_gt sheet; genome assembly size (Mb)'
    elif k in sizes: n,src,_=sizes[k]; note='gs_gt sheet; size transferred from matching canonical taxon'
    elif leg: n=float(leg['G'])*1e6;src=LEG;note='Genome size from matching taxon in Lynch 2016 compilation'
    else: n=None;src='';note='Missing positive genome size in retrieved sources'
    # coding genome from older source kept separate: a different reference assembly may have been used.
    coding=float(leg['G_coding'])*1e6 if leg else None
    if coding: note+='; coding size from Lynch 2016 compilation'
    for entry in entries.split(';'):
        rr,mu,method=entry.split(':')
        # Only direct MA and PO estimates used in main species summary.
        add(s,'Eukaryota',g,float(mu),n,coding,'per_site_per_generation',method,'Wang_Obbard_DB_2026',EUK,
            f'mutate_rate!row {rr}',src,note,level='reported estimate',use=method in ('MA','PO'))
for j,r in enumerate(legacy,2):
    s=r['species'];g=r['group'];d='Bacteria' if g=='eubacteria' else 'Eukaryota'
    # Keep all legacy records, but avoid counting re-aggregated eukaryotic data alongside modern individual estimates.
    use=d=='Bacteria' or canonical(s) not in {canonical(x[0]) for x in euk}
    add(s,d,g,float(r['mu']),float(r['G'])*1e6,float(r['G_coding'])*1e6,'per_site_per_generation','compiled','Lynch_2016_via_Peck_Lauring',LEG,
        f'CSV row {j}',LEG,'G and G_coding in Mb',level='compiled taxon estimate',use=use)
for r in get_csv(RAW/'viral_extract.csv'):
    add(r['virus'],'Virus',r['group'],float(r['mu']),float(r['G'])*1000,None,'per_site_per_cell_infection','compiled','Peck_Lauring_2018',VIR,
        f"virus={r['virus']}; family={r['family']}",VIR,'G in kb',r['reference'],level='compiled virus estimate')
# Pan et al. 2022 Table 1, includes genome-wide spontaneous base substitutions in MA-WGS.
# The table reports T in units of 1e-4 per genome per generation; derive per-site rates.
# Do not include overlapping literature summaries twice. Retain all source rows for audit.
pan=get_csv(RAW/'pan2022_table1.csv')
pan_primary={canonical(r['species']) for r in pan if r['species']!='Mesoplasma florum'}
for r in rows:
    if r['domain']=='Bacteria' and r['source']=='Lynch_2016_via_Peck_Lauring' and r['taxon'] in pan_primary:
        r['eligible_for_species_summary']=0
for i,r in enumerate(pan,1):
    s=r['species']; n=float(r['genome_Mb'])*1e6;T=float(r['T_x1e4'])*1e-4
    leg=leg_by_name.get(canonical(s)); coding=float(leg['G_coding'])*1e6 if leg else None
    note='Reported genome Mb; per-site mu derived from genomic BPS rate; coding size, if present, from Lynch 2016'
    use=True
    if s=='Salmonella enterica' and r['reference']!='This study':
        use=False;note+='; earlier estimate excluded in favor of updated pooled result'
    if s=='Mesoplasma florum':
        use=False;note+='; reported 7.93 Mb conflicts with 0.79 Mb in Lynch 2016; retain legacy estimate for summary pending verification'
    add(s,'Bacteria','eubacteria',T/n,n,coding,'per_site_per_generation','MA-WGS','Pan_et_al_2022_table1',PAN,
        f'Table 1 data row {i}',PAN,note,r['reference'],level='compiled taxon estimate',use=use)
    rows[-1]['T_lower']=fmt(float(r['lower_x1e4'])*1e-4);rows[-1]['T_upper']=fmt(float(r['upper_x1e4'])*1e-4)
# Preserve reported genomic interval for rows that have one, with empty fields otherwise.
for r in rows:
    r.setdefault('T_lower','');r.setdefault('T_upper','')
put_csv(P/'mutation_rate_estimates.csv',rows)

# A species-level sensitivity view (one taxon per unit; median of direct estimates).
# This is not a phylogenetically corrected meta-analysis; keep MA and PO distinguished in the estimates file.
groups=collections.defaultdict(list)
for r in rows:
    if r['eligible_for_species_summary']:groups[(r['domain'],r['taxon'],r['rate_unit'])].append(r)
summary=[]
for (d,s,u),a in sorted(groups.items()):
    mus=[float(r['mu_per_site']) for r in a]; ns=[float(r['genome_bp']) for r in a if r['genome_bp']!=''];cs=[float(r['coding_bp']) for r in a if r['coding_bp']!=''];
    # Source-specific assembly sizes retained individually. Median reported size is exploratory representative length.
    mu=statistics.median(mus);n=statistics.median(ns) if ns else None;c=statistics.median(cs) if cs else None
    summary.append(dict(taxon=s,domain=d,group=';'.join(sorted(set(r['group'] for r in a))),rate_unit=u,
                        n_estimates=len(a),mu_median=fmt(mu),mu_min=fmt(min(mus)),mu_max=fmt(max(mus)),genome_bp=fmt(n),coding_bp=fmt(c),
                        T_genome=fmt(mu*n if n else None),T_coding=fmt(mu*c if c else None),n_with_genome_bp=len(ns),
                        methods=';'.join(sorted({r['method'] for r in a})),sources=';'.join(sorted({r['source'] for r in a})),
                        record_ids=';'.join(r['record_id'] for r in a)))
put_csv(P/'mutation_rate_taxa.csv',summary)
put_csv(P/'mutation_rate_taxa_complete.csv',[r for r in summary if r['genome_bp']!=''])
# All name matches and aggregate overlap explicitly documented.
put_csv(P/'excluded_summary_records.csv',[r for r in rows if not r['eligible_for_species_summary']])
print('records',len(rows),'taxa',len(summary),'complete taxa',sum(bool(r['genome_bp']) for r in summary))
for d in sorted({r['domain'] for r in summary}):
    a=[r for r in summary if r['domain']==d];b=[r for r in a if r['T_genome']!=''];print(d,len(a),len(b), 'median T',statistics.median(float(r['T_genome']) for r in b), 'min/max',min(float(r['T_genome']) for r in b),max(float(r['T_genome']) for r in b))
print('raw sources',collections.Counter(r['source'] for r in rows));print('missing sizes',sum(not r['size_available'] for r in rows))
