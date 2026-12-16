"""
STEP-2 BIAS DECOMPOSITION — where does the -5.6% under-forecast come from?

For the mean-targeted 6-var VAR(3), at each origin we split the annualized
return forecast into its three sum-of-parts components and compare to the
realized decomposition, so we can SEE which term starves the forecast:

  return = valuation (%dP/E)  +  earnings growth  +  dividend yield

Also audits the P/E JUMP-OFF CONSISTENCY: the path is seeded with the actual
CAPE at origin (cape_raw) but %dP/E is measured against the VAR's forecast
earnings-yield path. If the VAR's month-1 forecast doesn't connect smoothly to
the actual jump-off, a discontinuity injects a systematic valuation error.

Realized components (for the same origins) are built from Shiller data:
  realized valuation  = annualized %change in actual CAPE over the 120 months
  realized earnings g = annualized actual nominal earnings growth over 120m
  realized div yield  = annualized realized dividend contribution
so realized return ~ val + g + divyield (identity check).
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

# realized 120m component paths (aligned at origin t)
cape_series = df.set_index('date')['CAPE_lag_adjusted']
def realized_components(o):
    """annualized realized valuation, earnings-growth, and residual (~div) over
    the 120 months following origin o."""
    e0 = nom_earn.get(o, np.nan)
    # find date 120 months ahead
    tgt = o + pd.DateOffset(months=HORIZON)
    cape0 = cape_series.get(o, np.nan); capeT = cape_series.get(tgt, np.nan)
    eT = nom_earn.get(tgt, np.nan)
    if any(pd.isna(x) for x in [e0, cape0, capeT, eT]) or cape0<=0 or e0<=0:
        return (np.nan, np.nan)
    val_ann = (capeT/cape0)**(1/10)-1          # annualized valuation change
    g_ann   = (eT/e0)**(1/10)-1                # annualized nominal earnings growth
    return (val_ann, g_ann)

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
    pf=np.concatenate([[float(cn)],pe])

    # component paths
    val_m = pf[1:]/pf[:-1]-1                       # monthly %dP/E
    div_m2 = ey*pp/12                              # monthly dividend yield
    # annualized components (compound then annualize)
    val_ann = np.prod(1+val_m)**(1/10)-1
    g_ann   = (1+gm)**12-1
    div_ann = np.prod(1+div_m2)**(1/10)-1
    fc_ann  = np.prod(1+val_m+gm+div_m2)**(1/10)-1

    rval, rg = realized_components(o)
    rows.append({'o':o, 'fc':fc_ann, 'rz':target_ret.get(o,np.nan),
                 'fc_val':val_ann, 'fc_g':g_ann, 'fc_div':div_ann,
                 'rz_val':rval, 'rz_g':rg,
                 'jumpoff_pe':cn, 'fc_pe_m1':pf[1],
                 'g_annual':g})
r=pd.DataFrame(rows).set_index('o')

def summ(ws, wl):
    s=r[r.index>=ws].dropna(subset=['rz'])
    print(f"\n--- {wl} (n={len(s)}) ---")
    print(f"  RETURN         forecast={s['fc'].mean()*100:6.2f}%   realized={s['rz'].mean()*100:6.2f}%   "
          f"bias={ (s['fc'].mean()-s['rz'].mean())*100:+6.2f}%")
    print(f"  valuation dP/E forecast={s['fc_val'].mean()*100:6.2f}%   realized={s['rz_val'].mean()*100:6.2f}%   "
          f"gap={ (s['fc_val'].mean()-s['rz_val'].mean())*100:+6.2f}%")
    print(f"  earnings growth forecast={s['fc_g'].mean()*100:6.2f}%   realized={s['rz_g'].mean()*100:6.2f}%   "
          f"gap={ (s['fc_g'].mean()-s['rz_g'].mean())*100:+6.2f}%")
    print(f"  dividend yield forecast={s['fc_div'].mean()*100:6.2f}%   (realized div ~ residual)")
    # jump-off consistency
    disc = (s['fc_pe_m1']/s['jumpoff_pe']-1)*100
    print(f"  P/E jump-off: actual={s['jumpoff_pe'].mean():5.1f}  VAR month-1={s['fc_pe_m1'].mean():5.1f}  "
          f"mean month-1 step={disc.mean():+.2f}% (large => discontinuity)")

print("="*88)
print("STEP-2 BIAS DECOMPOSITION — mean-targeted 6-var VAR(3)")
print("Which of the three sum-of-parts terms drives the return under-forecast?")
print("="*88)
summ(OOS, 'since 1960')
summ(OOS85, 'since 1985')
