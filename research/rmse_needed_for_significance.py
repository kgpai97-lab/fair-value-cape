"""
What model RMSE would be needed to SIGNIFICANTLY beat the historical-average
benchmark (DM p<0.05, overlapping-return HAC inference)?

Approach: rebuild the real forecast + benchmark error series (same as the DM
test). The benchmark loss is fixed. We then scale the MODEL's errors by a
factor k (shrinking them uniformly toward zero = a uniformly more accurate
model) and find the k at which the HAC-corrected DM crosses p=0.05. Report the
implied model RMSE at that threshold, vs the current model RMSE and benchmark.

Caveat stated in output: this is an *illustrative* lower bound on required
accuracy assuming the improvement is spread proportionally across origins. With
~2 independent decade-outcomes since 1985, the required RMSE is extremely low.
"""

import pandas as pd
import numpy as np
from scipy import stats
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
def eg(s):
    s=s.dropna()
    return 0.045 if len(s)<24 else (s.iloc[-1]/s.iloc[0])**(12/(len(s)-1))-1

rows=[]
for o in v.index[(v.index>=OOS)&(v.index<=EVAL_END)]:
    tr=v.loc[TRAIN_START:o,SIX].dropna()
    if len(tr)<LAGS+20: continue
    vals=tr.values; mu=vals.mean(axis=0); co=fit_t(vals,mu,LAGS,SHRINK)
    fc=fc_t(vals,co,mu,HORIZON,LAGS); ey=np.exp(fc[:,0]); pe=1/ey
    pp=np.exp(fc[:,SIX.index('log_payout')]); cn=v.loc[o,'cape_raw']
    if pd.isna(cn) or cn<=0: continue
    g=eg(v.loc[:o,'nom_earn']); gm=(1+g)**(1/12)-1
    pf=np.concatenate([[float(cn)],pe]); mr=np.empty(HORIZON)
    for t in range(HORIZON): mr[t]=(pf[t+1]-pf[t])/pf[t]+gm+ey[t]*pp[t]/12
    rows.append({'o':o,'fc':np.prod(1+mr)**0.1-1,'rz':target_ret.get(o,np.nan)})
r=pd.DataFrame(rows).set_index('o'); r['hist_avg']=np.nan
for o in r.index:
    cut=o-pd.DateOffset(years=10)
    r.loc[o,'hist_avg']=target_ret[(target_ret.index>=TRAIN_START)&(target_ret.index<=cut)].dropna().mean()

def nw_lrv(d,bw):
    n=len(d); e=d-d.mean(); lrv=(e@e)/n
    for k in range(1,bw+1): lrv+=2*(1-k/(bw+1))*(e[k:]@e[:-k])/n
    return lrv
def dm_p(loss1,loss2,h=HORIZON):
    d=np.asarray(loss1)-np.asarray(loss2); n=len(d); bw=h-1
    lrv=nw_lrv(d,bw)
    if lrv<=0: lrv=((d-d.mean())@(d-d.mean()))/n
    dm=d.mean()/np.sqrt(lrv/n)
    hln=np.sqrt((n+1-2*h+h*(h-1)/n)/n); dm*=hln
    return dm, 2*(1-stats.t.cdf(abs(dm),df=n-1))

print("="*88)
print("RMSE required to SIGNIFICANTLY beat the historical-average benchmark (DM p<0.05)")
print("Model errors scaled uniformly by k; find k where p crosses 0.05.")
print("="*88)
for wl,ws in [('since 1960',OOS),('since 1985',OOS85)]:
    s=r[r.index>=ws].dropna(subset=['rz'])
    em=(s['fc']-s['rz']).values; eb=(s['hist_avg']-s['rz']).values
    lb=eb**2
    cur_rmse=np.sqrt((em**2).mean())*100; bench_rmse=np.sqrt(lb.mean())*100
    # scan k downward until significant
    k_sig=None
    for k in np.arange(1.00,0.0,-0.01):
        dm,p=dm_p((em*k)**2, lb)
        if dm<0 and p<0.05:
            k_sig=k; break
    if k_sig is None:
        print(f"{wl}: even k->0 (perfect model) does not reach p<0.05  "
              f"(current {cur_rmse:.2f}%, bench {bench_rmse:.2f}%)")
        # show the p at perfect model
        dm0,p0=dm_p(np.zeros_like(em), lb)
        print(f"         DM at a PERFECT model (RMSE 0): DM={dm0:+.2f}, p={p0:.3f}")
    else:
        need=np.sqrt(((em*k_sig)**2).mean())*100
        print(f"{wl}: current model RMSE={cur_rmse:.2f}%  benchmark={bench_rmse:.2f}%")
        print(f"         need RMSE <= {need:.2f}%  (k={k_sig:.2f}) to reach DM p<0.05")
