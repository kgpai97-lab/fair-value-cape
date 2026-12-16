"""
LAG SWEEP 1..12 for the mean-targeted 6-var VAR — the FULL picture, not just RMSE.

For each lag order report:
  - RMSE / bias since 1960 and 1985 (accuracy)
  - fair-value channel: cumulative sum of realyld->cape_ey coefs across lags,
    AND the max abs single-lag coef and an "alternation" flag (do the per-lag
    real-yield coefs flip sign, i.e. big offsetting terms = overparameterized?)
  - max companion eigenvalue (stability; must be <1 to revert)
  - reversion gate: max abs 40yr endpoint gap at origin 1985 (must be ~0)

Goal (the project's combined criterion): find a lag order that is parsimonious,
stable, reverts, AND has a CLEAN (non-alternating) economically-interpretable
fair-value channel — not merely the lowest RMSE.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

SHRINK=1.0; CAP=0.5; HORIZON=120; SANITY=480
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
EY=SIX.index('log_cape_yield'); RY=SIX.index('bond_yield')

def fit_t(vals,mu,lags,sh):
    n,k=vals.shape; dev=vals-mu; X=np.empty((n-lags,lags*k))
    for lag in range(lags): X[:,lag*k:(lag+1)*k]=dev[lags-1-lag:n-1-lag]
    return np.linalg.lstsq(X,dev[lags:],rcond=None)[0]*sh
def fc_t(vals,co,mu,steps,lags):
    hist=list(vals[-lags:]); out=[]
    for _ in range(steps):
        lg=np.asarray(hist[-lags:][::-1]); p=mu+(lg-mu).ravel()@co; out.append(p); hist.append(p)
    return np.asarray(out)
def eg(s):
    s=s.dropna()
    return 0.045 if len(s)<24 else (s.iloc[-1]/s.iloc[0])**(12/(len(s)-1))-1
def maxeig(B,k,lags):
    comp=np.zeros((k*lags,k*lags))
    for lag in range(lags): comp[:k,lag*k:(lag+1)*k]=B[lag*k:(lag+1)*k,:].T
    if lags>1: comp[k:,:-k]=np.eye(k*(lags-1))
    return np.max(np.abs(np.linalg.eigvals(comp)))

def run(lags):
    k=len(SIX)
    # OOS accuracy
    rows=[]
    for o in v.index[(v.index>=OOS)&(v.index<=EVAL_END)]:
        tr=v.loc[TRAIN_START:o,SIX].dropna()
        if len(tr)<lags+20: continue
        vals=tr.values; mu=vals.mean(axis=0); co=fit_t(vals,mu,lags,SHRINK)
        fc=fc_t(vals,co,mu,HORIZON,lags); ey=np.exp(fc[:,0]); pe=1/ey
        pp=np.exp(fc[:,SIX.index('log_payout')]); cn=v.loc[o,'cape_raw']
        if pd.isna(cn) or cn<=0: continue
        g=eg(v.loc[:o,'nom_earn']); gm=(1+g)**(1/12)-1
        pf=np.concatenate([[float(cn)],pe]); mr=np.empty(HORIZON)
        for t in range(HORIZON): mr[t]=(pf[t+1]-pf[t])/pf[t]+gm+ey[t]*pp[t]/12
        rows.append({'o':o,'fc':np.prod(1+mr)**0.1-1,'rz':target_ret.get(o,np.nan)})
    r=pd.DataFrame(rows).set_index('o')
    out={}
    for wl,ws in [('1960',OOS),('1985',OOS85)]:
        s=r[r.index>=ws].dropna(subset=['rz']); e=s['fc']-s['rz']
        out[wl]=(np.sqrt((e**2).mean())*100, e.mean()*100)

    # full-sample coefficients for channel + stability + reversion
    tr=v.loc[TRAIN_START:EVAL_END,SIX].dropna()
    vals=tr.values; mu=vals.mean(axis=0); B=fit_t(vals,mu,lags,SHRINK)
    per_lag=[B[lag*k+RY, EY] for lag in range(lags)]     # realyld->cape_ey by lag
    chan_sum=sum(per_lag); chan_maxabs=max(abs(x) for x in per_lag)
    alternates=any(per_lag[i]*per_lag[i+1]<0 for i in range(len(per_lag)-1))
    eig=maxeig(B,k,lags)
    # reversion gate at 1985
    tr85=v.loc[TRAIN_START:OOS85,SIX].dropna()
    vv=tr85.values; m85=vv.mean(axis=0); B85=fit_t(vv,m85,lags,SHRINK)
    fc85=fc_t(vv,B85,m85,SANITY,lags)
    revgap=np.max(np.abs(fc85[-1]-m85))
    return out, chan_sum, chan_maxabs, alternates, eig, revgap

print("="*104)
print("LAG SWEEP 1..12 — mean-targeted 6-var VAR | channel, stability, reversion, accuracy")
print("="*104)
print(f"{'lag':<4}{'RMSE60':>8}{'bias60':>8}{'RMSE85':>8}{'bias85':>8}"
      f"{'chan(sum)':>11}{'chan|max|':>11}{'altern?':>9}{'maxeig':>9}{'revgap':>10}")
for lags in range(1,13):
    out,cs,cm,alt,eig,rev=run(lags)
    print(f"{lags:<4}{out['1960'][0]:>7.2f}%{out['1960'][1]:>+7.2f}%"
          f"{out['1985'][0]:>7.2f}%{out['1985'][1]:>+7.2f}%"
          f"{cs:>+11.4f}{cm:>11.4f}{('YES' if alt else 'no'):>9}"
          f"{eig:>9.4f}{rev:>10.5f}")

print("\nLegend: chan(sum)=cumulative realyld->cape_ey; chan|max|=largest single-lag")
print("coef (large => big offsetting terms); altern?=do per-lag signs flip (overfit);")
print("maxeig<1 required; revgap=40yr reversion gap at 1985 (must be ~0).")
