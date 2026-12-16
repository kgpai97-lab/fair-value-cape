"""
GATE CHECK (non-negotiable): every VAR variable must revert to its historical
mean; failure => suspect code/transformation/stability. Plus the fair-value
diagnostic: correlation between real bond yields and earnings yields (Davis et al., 2018,
Exhibit 5 / footnote — expect POSITIVE: high real yield -> high earnings yield).

1. Mean-targeted 6-var VAR(3): confirm 40-yr reversion at MULTIPLE origins
   (1985 and a second origin), so the gate holds at representative origins, not
   just one. Report per-variable endpoint gap vs origin-available historical mean.
2. Real yield <-> earnings yield correlation:
     - contemporaneous level correlation (raw data)
     - and the sign of the VAR's own real-yield -> earnings-yield channel
   A wrong sign or near-zero correlation would indicate a transformation/data
   problem, which is what the reversion gate is designed to surface.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

LAGS=3; SHRINK=1.0; CAP=0.5; SANITY=480
TRAIN_START=pd.Timestamp('1926-01-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout']=np.log(df['div_payout']).clip(upper=CAP)

v=pd.DataFrame({'date':df['date']})
v['log_cape_yield']=np.log(df['CAPE_Yield_lag_adjusted']); v['bond_yield']=df['bond yield']
v['yoy_cpi']=df['yoy_cpi_lag2']; v['log_equity_vol']=np.log(df['price vol real'])
v['log_bond_yield_vol']=np.log(df['bond_yield_delta_vol']); v['log_payout']=df['log_payout']
v=v.set_index('date')
SIX=['log_cape_yield','bond_yield','yoy_cpi','log_equity_vol','log_bond_yield_vol','log_payout']
LOG={'log_cape_yield','log_equity_vol','log_bond_yield_vol','log_payout'}
v=v.dropna(subset=SIX)

def fit_t(vals,mu,lags,sh):
    n,k=vals.shape; dev=vals-mu; X=np.empty((n-lags,lags*k))
    for lag in range(lags): X[:,lag*k:(lag+1)*k]=dev[lags-1-lag:n-1-lag]
    return np.linalg.lstsq(X,dev[lags:],rcond=None)[0]*sh
def fc_t(vals,co,mu,steps,lags):
    hist=list(vals[-lags:]); out=[]
    for _ in range(steps):
        lg=np.asarray(hist[-lags:][::-1]); p=mu+(lg-mu).ravel()@co; out.append(p); hist.append(p)
    return np.asarray(out)

print("="*84)
print("REVERSION GATE — mean-targeted 6-var VAR(3), multiple origins (must revert)")
print("="*84)
for origin in [pd.Timestamp('1985-01-01'), pd.Timestamp('1995-01-01'), pd.Timestamp('1970-01-01')]:
    tr=v.loc[TRAIN_START:origin,SIX].dropna()
    vals=tr.values; mu=vals.mean(axis=0); co=fit_t(vals,mu,LAGS,SHRINK)
    fc=fc_t(vals,co,mu,SANITY,LAGS)
    maxgap=0.0
    print(f"\n-- origin {origin.date()} (n_train={len(tr)}) --")
    for i,col in enumerate(SIX):
        gap=fc[-1,i]-mu[i]; maxgap=max(maxgap,abs(gap))
        print(f"   {col:<20} mean={mu[i]:9.4f}  40yr={fc[-1,i]:9.4f}  gap={gap:+.5f}")
    print(f"   => max abs gap = {maxgap:.5f}  ({'PASS' if maxgap<0.01 else 'FAIL — investigate'})")

# ── real yield <-> earnings yield correlation (fair-value diagnostic) ──
print("\n" + "="*84)
print("FAIR-VALUE DIAGNOSTIC — real bond yield vs earnings yield (Davis et al. (2018): POSITIVE)")
print("="*84)
ry = df['bond yield']
ey = df['CAPE_Yield_lag_adjusted']      # 1/CAPE earnings yield (natural units)
log_ey = np.log(ey)
both = pd.DataFrame({'ry':ry,'ey':ey,'log_ey':log_ey}).dropna()
r_lvl, p_lvl = stats.pearsonr(both['ry'], both['ey'])
r_log, p_log = stats.pearsonr(both['ry'], both['log_ey'])
print(f"  corr(real yield, earnings yield)      = {r_lvl:+.3f}  (p={p_lvl:.3g}, n={len(both)})")
print(f"  corr(real yield, log earnings yield)  = {r_log:+.3f}  (p={p_log:.3g})")
print(f"  Davis et al. (2018), Exhibit 5: expect POSITIVE (low real yield -> low earnings yield -> high CAPE)")
print(f"  => sign is {'CORRECT (positive)' if r_lvl>0 else 'WRONG (negative) — check transform/data'}")

# VAR's own channel: sign of cumulative bond_yield -> log_cape_yield response
tr=v.loc[TRAIN_START:pd.Timestamp('2006-12-01'),SIX].dropna()
vals=tr.values; mu=vals.mean(axis=0); co=fit_t(vals,mu,LAGS,1.0)
# co shape (lags*k, k): rows are [lag0 vars.., lag1 vars.., ...], cols are target vars
k=len(SIX); bond_idx=SIX.index('bond_yield'); ey_idx=SIX.index('log_cape_yield')
chan=sum(co[lag*k+bond_idx, ey_idx] for lag in range(LAGS))
print(f"\n  VAR channel: sum of bond_yield lag-coefs -> log_cape_yield = {chan:+.4f}")
print(f"  (positive => higher real yield raises earnings yield / lowers fair-value CAPE, as in Davis et al. (2018))")
