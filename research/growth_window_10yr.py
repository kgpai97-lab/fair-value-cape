"""
Test TRAILING 10-YEAR earnings-growth average (the Bogle Occam's-razor
convention cited in Davis et al. (2018)) vs our EXPANDING-since-1871
average, holding everything else fixed on the mean-targeted 6-var VAR(3).

Defensible under the project's "consistency with cited literature": the
10-yr trailing average is the growth convention of Bogle & Nolan [2015], which
Davis et al. (2018) adapt -- NOT a window selected on realized RMSE.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

LAGS=3; SHRINK=1.0; CAP=0.5; HORIZON=120
OOS=pd.Timestamp('1960-01-01'); OOS85=pd.Timestamp('1985-01-01')
EVAL_END=pd.Timestamp('2006-12-01'); TRAIN_START=pd.Timestamp('1926-01-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout']=np.log(df['div_payout']).clip(upper=CAP)
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')
px=c['sp500_price']; div_m=c['dividend']/12.0; mtr=(px+div_m)/px.shift(1)-1.0
def fwd(m,h=HORIZON):
    o=pd.Series(index=m.index,dtype=float); val=m.values
    for i in range(len(val)-h):
        w=val[i+1:i+1+h]
        if not np.isnan(w).any(): o.iloc[i]=np.prod(1+w)**0.1-1
    return o
target_ret=fwd(mtr); nom_earn=c['earnings_lag6']

v=pd.DataFrame({'date':df['date']})
v['log_cape_yield']=np.log(df['CAPE_Yield_lag_adjusted']); v['bond_yield']=df['bond yield']
v['yoy_cpi']=df['yoy_cpi_lag2']; v['log_equity_vol']=np.log(df['price vol real'])
v['log_bond_yield_vol']=np.log(df['bond_yield_delta_vol']); v['log_payout']=df['log_payout']
v['cape_raw']=df['CAPE_lag_adjusted']; v=v.set_index('date'); v['nom_earn']=nom_earn.reindex(v.index)
SIX=['log_cape_yield','bond_yield','yoy_cpi','log_equity_vol','log_bond_yield_vol','log_payout']
v=v.dropna(subset=SIX+['cape_raw'])

def fit_t(vals,mu,lags,sh):
    n,k=vals.shape; dev=vals-mu; X=np.empty((n-lags,lags*k))
    for lag in range(lags): X[:,lag*k:(lag+1)*k]=dev[lags-1-lag:n-1-lag]
    return np.linalg.lstsq(X,dev[lags:],rcond=None)[0]*sh
def fc_t(vals,co,mu,steps,lags):
    hist=list(vals[-lags:]); out=[]
    for _ in range(steps):
        lg=np.asarray(hist[-lags:][::-1]); p=mu+(lg-mu).ravel()@co; out.append(p); hist.append(p)
    return np.asarray(out)

def egrow(s, mode):
    s=s.dropna()
    if mode=='trailing10': s=s.iloc[-121:]      # 10yr = 120 months + endpoint
    if len(s)<24: return 0.045
    return (s.iloc[-1]/s.iloc[0])**(12/(len(s)-1))-1

def run(growth_mode):
    rows=[]; gvals=[]
    for o in v.index[(v.index>=OOS)&(v.index<=EVAL_END)]:
        tr=v.loc[TRAIN_START:o,SIX].dropna()
        if len(tr)<LAGS+20: continue
        vals=tr.values; mu=vals.mean(axis=0); co=fit_t(vals,mu,LAGS,SHRINK)
        fc=fc_t(vals,co,mu,HORIZON,LAGS); ey=np.exp(fc[:,0]); pe=1/ey
        pp=np.exp(fc[:,SIX.index('log_payout')]); cn=v.loc[o,'cape_raw']
        if pd.isna(cn) or cn<=0: continue
        g=egrow(v.loc[:o,'nom_earn'], growth_mode); gm=(1+g)**(1/12)-1
        pf=np.concatenate([[float(cn)],pe]); mr=np.empty(HORIZON)
        for t in range(HORIZON): mr[t]=(pf[t+1]-pf[t])/pf[t]+gm+ey[t]*pp[t]/12
        rows.append({'o':o,'fc':np.prod(1+mr)**0.1-1,'rz':target_ret.get(o,np.nan)})
        gvals.append({'o':o,'g':g})
    r=pd.DataFrame(rows).set_index('o'); gs=pd.DataFrame(gvals).set_index('o')['g']
    r['hist_avg']=np.nan
    for o in r.index:
        cut=o-pd.DateOffset(years=10)
        r.loc[o,'hist_avg']=target_ret[(target_ret.index>=TRAIN_START)&(target_ret.index<=cut)].dropna().mean()
    out={}
    for wl,ws in [('1960',OOS),('1985',OOS85)]:
        s=r[r.index>=ws].dropna(subset=['rz']); e=s['fc']-s['rz']; eb=s['hist_avg']-s['rz']
        out[wl]=dict(n=len(s), rmse=np.sqrt((e**2).mean())*100, bias=e.mean()*100,
                     bench=np.sqrt((eb**2).mean())*100,
                     gmean=gs[gs.index>=ws].mean()*100)
    return out

print("="*92)
print("EARNINGS-GROWTH: expanding-since-1871  vs  trailing-10yr (Bogle convention, cited in Davis et al. (2018))")
print("mean-targeted 6-var VAR(3), all else fixed | Davis et al. (2018): 3.2% / 4.1% | benchmark shown")
print("="*92)
print(f"{'growth assumption':<26}{'window':<8}{'n':>5}{'avg g':>8}{'RMSE':>9}{'bias':>9}{'bench':>9}{'beats?':>8}")
for label,mode in [('expanding (current)','expanding'),('trailing 10yr (Bogle)','trailing10')]:
    res=run(mode)
    for wl in ('1960','1985'):
        d=res[wl]; beats='yes' if d['rmse']<d['bench'] else 'NO'
        print(f"{label:<26}{wl:<8}{d['n']:>5}{d['gmean']:>7.2f}%{d['rmse']:>8.2f}%"
              f"{d['bias']:>+8.2f}%{d['bench']:>8.2f}%{beats:>8}")
