"""
STEP 1 VAR TESTING SCOPE — run the specified experiment.

Only Step 1 choices change; Step 2 is held fixed for comparability.

FIXED Step 1 : CAPE signal = log(1/CAPE); real 10Y bond yield = GS10 - expected
               inflation; YoY CPI inflation unchanged.
TESTED Step 1: equity vol   = real RETURN vol  vs  real PRICE vol
               bond-yld vol  = LEVEL vol        vs  CHANGE vol
               VAR lag       = 3, 6, 12
               (plain unrestricted VAR, trend='c')  -> 2 x 2 x 3 = 12 cells

FIXED Step 2 : direct nominal sum-of-parts; monthly compounding; P/E path from
               Step 1 CAPE earnings-yield forecast; trailing-30yr geometric
               nominal earnings growth; EXPANDING-AVERAGE payout ratio;
               OOS origins 1960-01 .. 2006-12.
TIMING       : earnings lag 6m (earnings_lag6); CPI lag 2m (yoy_cpi_lag2);
               equity real vol through t-2; bond-yield vol through t-1;
               future returns are scoring only.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

# Estimator switch: 'plain' = unrestricted VAR (original sweep);
# 'targeted' = mean-targeted (deviations from origin-available mean, forces
# reversion to the historical mean — the gate-respecting estimator).
ESTIMATOR = 'targeted'
SHRINK = 1.0

HORIZON=120
OOS=pd.Timestamp('1960-01-01'); OOS85=pd.Timestamp('1985-01-01')
EVAL_END=pd.Timestamp('2006-12-01'); TRAIN_START=pd.Timestamp('1926-01-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
c  = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')

# ── fixed nominal target + growth/payout series ──
px=c['sp500_price']; div_m=c['dividend']/12.0; mtr=(px+div_m)/px.shift(1)-1.0
def fwd(m,h=HORIZON):
    o=pd.Series(index=m.index,dtype=float); val=m.values
    for i in range(len(val)-h):
        w=val[i+1:i+1+h]
        if not np.isnan(w).any(): o.iloc[i]=np.prod(1+w)**0.1-1
    return o
target_ret=fwd(mtr); nom_earn=c['earnings_lag6']

# tested-variable column maps
EQVOL = {'return_real':'returns vol real', 'price_real':'price vol real'}   # both real, lag-2 applied upstream
BYVOL = {'level':'bond yield vol', 'change':'bond_yield_delta_vol'}         # t-1 upstream

# ── fixed Step 2 helpers ──
def egrow_trailing30(s):
    s=s.dropna().iloc[-360:]                       # trailing 30yr = 360 months
    if len(s)<24: return 0.045
    return (s.iloc[-1]/s.iloc[0])**(12/(len(s)-1))-1
def payout_expanding_mean(s):
    s=s.dropna()
    return float(s.mean()) if len(s) else 0.5

def build(eqvol_key, byvol_key):
    """Assemble the 5 Step-1 columns for one vol configuration.
    Bond yield is already GS10 - expected inflation in 'bond yield'."""
    v=pd.DataFrame({'date':df['date']})
    v['log_cape_yield']    = np.log(1.0/df['cape'])              # log(1/CAPE) signal
    v['bond_yield']        = df['bond yield']                    # real 10Y = GS10 - exp infl
    v['yoy_cpi']           = df['yoy_cpi_lag2']                  # unchanged
    v['log_equity_vol']    = np.log(df[EQVOL[eqvol_key]])        # tested
    v['log_bond_yield_vol']= np.log(df[BYVOL[byvol_key]])        # tested
    v['cape_raw']          = df['CAPE_lag_adjusted']
    v=v.set_index('date')
    v['nom_earn']=nom_earn.reindex(v.index)
    v['div_payout']=df.set_index('date')['div_payout'].reindex(v.index)
    return v

VC=['log_cape_yield','bond_yield','yoy_cpi','log_equity_vol','log_bond_yield_vol']

def fit_targeted(vals, mu, lags, shrink):
    n,k=vals.shape; dev=vals-mu; X=np.empty((n-lags,lags*k))
    for lag in range(lags): X[:,lag*k:(lag+1)*k]=dev[lags-1-lag:n-1-lag]
    return np.linalg.lstsq(X,dev[lags:],rcond=None)[0]*shrink
def forecast_targeted(vals, co, mu, steps, lags):
    hist=list(vals[-lags:]); out=[]
    for _ in range(steps):
        lg=np.asarray(hist[-lags:][::-1]); p=mu+(lg-mu).ravel()@co; out.append(p); hist.append(p)
    return np.asarray(out)

def run(eqvol_key, byvol_key, lags):
    v=build(eqvol_key,byvol_key).dropna(subset=VC+['cape_raw'])
    rows=[]
    for o in v.index[(v.index>=OOS)&(v.index<=EVAL_END)]:
        tr=v.loc[TRAIN_START:o,VC].dropna()
        if len(tr)<lags+20: continue
        if ESTIMATOR=='targeted':
            vals=tr.values; mu=vals.mean(axis=0)
            co=fit_targeted(vals,mu,lags,SHRINK)
            fc=forecast_targeted(vals,co,mu,HORIZON,lags)
        else:
            try:
                f=VAR(tr).fit(maxlags=lags, ic=None, trend='c')
            except Exception:
                continue
            fc=f.forecast(tr.values[-lags:], steps=HORIZON)
        ey=np.exp(fc[:,0]); pe=1/ey; cn=v.loc[o,'cape_raw']
        if pd.isna(cn) or cn<=0: continue
        g=egrow_trailing30(v.loc[:o,'nom_earn']); gm=(1+g)**(1/12)-1
        pay=payout_expanding_mean(v.loc[:o,'div_payout'])
        pf=np.concatenate([[float(cn)],pe]); mr=np.empty(HORIZON)
        for t in range(HORIZON): mr[t]=(pf[t+1]-pf[t])/pf[t]+gm+ey[t]*pay/12
        rows.append({'o':o,'fc':np.prod(1+mr)**0.1-1,'rz':target_ret.get(o,np.nan)})
    r=pd.DataFrame(rows).set_index('o')
    out={}
    for wl,ws in [('1960',OOS),('1985',OOS85)]:
        s=r[r.index>=ws].dropna(subset=['rz']); e=s['fc']-s['rz']
        out[wl]=(np.sqrt((e**2).mean())*100, e.mean()*100, len(s))
    return out

print("="*96)
print(f"STEP 1 SCOPE SWEEP — {ESTIMATOR.upper()} VAR | Step 2 fixed (trailing-30yr growth, expanding payout)")
print("equity vol x bond-yield vol x lag  = 2 x 2 x 3 = 12 cells | Davis et al. (2018): 3.2%/4.1%")
print("="*96)
print(f"{'equity_vol':<14}{'bondyld_vol':<13}{'lag':>4}{'RMSE60':>9}{'bias60':>9}{'RMSE85':>9}{'bias85':>9}")
best=None
for eq in ['return_real','price_real']:
    for by in ['level','change']:
        for lags in [3,6,12]:
            o=run(eq,by,lags)
            print(f"{eq:<14}{by:<13}{lags:>4}{o['1960'][0]:>8.2f}%{o['1960'][1]:>+8.2f}%"
                  f"{o['1985'][0]:>8.2f}%{o['1985'][1]:>+8.2f}%")
            if best is None or o['1985'][0]<best[1]: best=((eq,by,lags), o['1985'][0])
print(f"\nLowest 1985 RMSE cell: {best[0]}  ({best[1]:.2f}%)  "
      "(report only — final choice must rest on economics/parsimony/convergence, not this).")
