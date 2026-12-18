import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.expanduser('~/georag/checkpoints/results')
# Dataset of the run: v1.1 pipeline copy written by scripts/run_experiments.py
# (use '~/georag/GEOQUERYCA_DATASET_JUNE_FINAL.csv' for the October-2026 run).
DATASET     = os.path.expanduser(os.environ.get('GEOQUERYCA_CSV', '~/georag/GEOQUERYCA_DATASET_v1.1_pipeline.csv'))
FIG_DIR     = os.path.expanduser('~/georag/ppt_figures')
os.makedirs(FIG_DIR, exist_ok=True)

NAVY='#15314B'; TEAL='#0E8C7F'; HERO='#13A89A'; SLATE='#7E97B8'; MUTE='#6B7C90'; GRIDC='#E4E9F0'
plt.rcParams.update({'savefig.dpi':300,'font.family':'DejaVu Sans','axes.titlecolor':NAVY,'axes.labelcolor':NAVY,'text.color':'#1B2A3A','xtick.color':MUTE,'ytick.color':MUTE})

def style(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#C7D0DC'); ax.spines['bottom'].set_color('#C7D0DC')
    ax.yaxis.grid(True,color=GRIDC,lw=1.1); ax.set_axisbelow(True)

def haversine_km(lat1,lon1,lat2,lon2):
    R=6371.0088
    p1,p2=np.radians(lat1),np.radians(lat2)
    dp=np.radians(lat2-lat1); dl=np.radians(lon2-lon1)
    a=np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(a,0,1)))

ds = pd.read_csv(DATASET)
ds['Latitude']=pd.to_numeric(ds['Latitude'],errors='coerce')
ds['Longitude']=pd.to_numeric(ds['Longitude'],errors='coerce')
coord=(ds.dropna(subset=['Latitude','Longitude']).drop_duplicates('Monument').set_index('Monument')[['Latitude','Longitude']])
COORD={k:(v['Latitude'],v['Longitude']) for k,v in coord.iterrows()}
print(f'KB coordinates available for {len(COORD)} monuments')

def latlon(name):
    return COORD[name] if name in COORD else (np.nan,np.nan)

TIERS=[(1,'<=1 km'),(5,'<=5 km'),(10,'<=10 km'),(25,'<=25 km'),(50,'<=50 km'),(100,'<=100 km'),(161,'<=161 km')]

def geo_eval(df,name):
    gt=df['GT'].map(latlon); pr=df['Pred'].fillna('').map(latlon)
    gla=np.array([x[0] for x in gt]); glo=np.array([x[1] for x in gt])
    pla=np.array([x[0] for x in pr]); plo=np.array([x[1] for x in pr])
    valid=~(np.isnan(gla)|np.isnan(pla))
    dist=np.full(len(df),np.nan)
    dist[valid]=haversine_km(gla[valid],glo[valid],pla[valid],plo[valid])
    n=len(df)
    row={'system':name,'N':n,'resolved':int(valid.sum()),'median_km':np.nanmedian(dist),'mean_km':np.nanmean(dist)}
    for km,_ in TIERS:
        hit=np.zeros(n,bool); hit[valid]=dist[valid]<=km
        row[f'Acc@{km}km']=hit.mean()
    return row,dist[valid]

SYS=['georag_v5','georag_v4','me5_large','llm_zeroshot']
rows=[]; dist_main=None
for s in SYS:
    f=os.path.join(RESULTS_DIR,f'results_{s}.csv')
    if not os.path.exists(f): continue
    df=pd.read_csv(f)
    if 'GT' not in df.columns or 'Pred' not in df.columns: continue
    r,dd=geo_eval(df,s); rows.append(r)
    if s=='georag_v5': dist_main=dd

G=pd.DataFrame(rows)
G.to_csv(os.path.join(RESULTS_DIR,'geo_accuracy_summary.csv'),index=False)
print('\nGeocoding accuracy summary:')
cols=['system','N','resolved','median_km','mean_km']+[f'Acc@{k}km' for k,_ in TIERS]
print(G[cols].to_string(index=False))

main=G[G['system']=='georag_v5'].iloc[0]
fig,ax=plt.subplots(figsize=(11,6.4))
labs=[t[1] for t in TIERS]; vals=[main[f'Acc@{k}km'] for k,_ in TIERS]; x=np.arange(len(TIERS))
ax.bar(x,vals,color=HERO,edgecolor='white',width=0.62,zorder=3)
for xi,v in zip(x,vals): ax.text(xi,v+0.012,f'{v*100:.1f}%',ha='center',fontsize=11,fontweight='bold',color=NAVY)
ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=11)
ax.set_ylabel('Cumulative accuracy',fontsize=13,fontweight='bold'); ax.set_ylim(0,1.0)
ax.set_title('GeoRAG - Geocoding Accuracy by Distance Tolerance\n(predicted vs ground-truth coordinates, N=2,001)',fontsize=15,fontweight='bold',pad=14)
style(ax)
ax.text(0.5,-0.16,f'Median error: {main["median_km"]:.1f} km   .   {main["Acc@1km"]*100:.1f}% within 1 km of truth',transform=ax.transAxes,ha='center',fontsize=10,color=MUTE,style='italic')
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR,'08_geocoding_accuracy.png'),bbox_inches='tight',facecolor='white'); plt.close(fig)

fig,ax=plt.subplots(figsize=(10.5,6.4))
dd=np.sort(dist_main[~np.isnan(dist_main)]); dd=np.clip(dd,0.01,None); cdf=np.arange(1,len(dd)+1)/len(dd)
ax.plot(dd,cdf,lw=2.6,color=HERO); ax.fill_between(dd,cdf,alpha=0.12,color=HERO)
for km in [1,10,100]:
    ax.axvline(km,color=SLATE,ls=':',lw=1.2,alpha=0.7); ax.text(km,0.04,f'{km} km',rotation=90,fontsize=8,color=MUTE,va='bottom')
ax.set_xscale('log'); ax.set_xlim(0.05,2e4)
ax.set_xlabel('Geodesic error (km, log scale)',fontsize=13,fontweight='bold')
ax.set_ylabel('Cumulative fraction of queries',fontsize=13,fontweight='bold'); ax.set_ylim(0,1.0)
ax.set_title('GeoRAG - Geocoding Error Distribution (CDF)',fontsize=15,fontweight='bold',pad=12)
style(ax); fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR,'09_error_cdf.png'),bbox_inches='tight',facecolor='white'); plt.close(fig)

print('\nDone. Figures 08 and 09 written to',FIG_DIR)
