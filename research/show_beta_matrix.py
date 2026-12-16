"""
Print the current mean-targeted 6-var VAR(3) coefficient (beta) matrix.

Layout: for each TARGET equation (column of B), show the coefficient on each
(variable, lag) regressor. We also collapse to a 6x6 "cumulative" matrix =
sum over the 3 lags, which is the easiest way to read the sign/strength of each
variable's total influence on each target (this is what the restriction will act
on: zeroing downstream -> macro entries).

Rows  = SOURCE variable (the regressor being summed over lags 1..3)
Cols  = TARGET variable (the equation being predicted)
Entry = sum of that source's 3 lag-coefficients in that target's equation.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

LAGS=3; SHRINK=1.0; CAP=0.5
TRAIN_START=pd.Timestamp('1926-01-01'); FIT_END=pd.Timestamp('2006-12-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout']=np.log(df['div_payout']).clip(upper=CAP)
v=pd.DataFrame({'date':df['date']})
v['log_cape_yield']=np.log(df['CAPE_Yield_lag_adjusted']); v['bond_yield']=df['bond yield']
v['yoy_cpi']=df['yoy_cpi_lag2']; v['log_equity_vol']=np.log(df['price vol real'])
v['log_bond_yield_vol']=np.log(df['bond_yield_delta_vol']); v['log_payout']=df['log_payout']
v=v.set_index('date')
SIX=['log_cape_yield','bond_yield','yoy_cpi','log_equity_vol','log_bond_yield_vol','log_payout']
v=v.dropna(subset=SIX)

tr=v.loc[TRAIN_START:FIT_END,SIX].dropna()
vals=tr.values; mu=vals.mean(axis=0); n,k=vals.shape
dev=vals-mu
X=np.empty((n-LAGS,LAGS*k))
for lag in range(LAGS):
    X[:,lag*k:(lag+1)*k]=dev[LAGS-1-lag:n-1-lag]
B=np.linalg.lstsq(X,dev[LAGS:],rcond=None)[0]*SHRINK   # (LAGS*k, k)

short={'log_cape_yield':'cape_ey','bond_yield':'realyld','yoy_cpi':'cpi',
       'log_equity_vol':'eq_vol','log_bond_yield_vol':'by_vol','log_payout':'payout'}
names=[short[c] for c in SIX]

pd.set_option('display.width', 160)
pd.set_option('display.float_format', lambda x: f'{x:+.4f}')

# ── FULL per-lag matrices: this is what the VAR ACTUALLY applies ──
print("="*90)
print(f"PER-LAG BETA MATRICES — mean-targeted VAR({LAGS}), fit {TRAIN_START.date()}..{FIT_END.date()}")
print("rows = SOURCE (regressor at that lag), cols = TARGET (equation).")
print("These A_1, A_2, A_3 are literally what the forecast recursion multiplies.")
print("="*90)
for lag in range(LAGS):
    A = B[lag*k:(lag+1)*k, :]
    A_df = pd.DataFrame(A, index=names, columns=names)
    print(f"\n--- A_{lag+1}  (coefficient on lag {lag+1}) ---")
    print(A_df)

# focus: the real-yield -> earnings-yield channel, lag by lag
print("\n" + "-"*90)
print("Fair-value channel by lag:  realyld(t-L) -> cape_ey")
for lag in range(LAGS):
    A = B[lag*k:(lag+1)*k, :]
    print(f"   lag {lag+1}: {A[SIX.index('bond_yield'), SIX.index('log_cape_yield')]:+.4f}")
print("Own-persistence by lag:  cape_ey(t-L) -> cape_ey")
for lag in range(LAGS):
    A = B[lag*k:(lag+1)*k, :]
    print(f"   lag {lag+1}: {A[SIX.index('log_cape_yield'), SIX.index('log_cape_yield')]:+.4f}")

print("\n" + "="*90)
print(f"CUMULATIVE 6x6 BETA (sum over {LAGS} lags)")
print("rows = SOURCE (regressor), cols = TARGET (equation).  entry = sum of 3 lag coefs")
print("="*90)
cum=np.zeros((k,k))
for lag in range(LAGS):
    cum += B[lag*k:(lag+1)*k, :]
cum_df=pd.DataFrame(cum, index=names, columns=names)
print(cum_df)

print("\nReading guide:")
print("  diagonal = own-persistence (expect near +1 for cape_ey => the swamping root).")
print("  column 'cape_ey' = what drives earnings yield: 'realyld' entry is the")
print("  fair-value channel (want POSITIVE, currently ~+0.21).")
print("  The restriction will ZERO the downstream->macro entries: in the 'realyld'")
print("  and 'cpi' COLUMNS, set the cape_ey / eq_vol / by_vol / payout ROWS to 0")
print("  (P/E, vols, payout not allowed to drive rates or inflation).")

# max eigenvalue of current companion (stability reference)
comp=np.zeros((k*LAGS,k*LAGS))
for lag in range(LAGS):
    comp[:k, lag*k:(lag+1)*k]=B[lag*k:(lag+1)*k,:].T
comp[k:,:-k]=np.eye(k*(LAGS-1))
print(f"\nmax companion eigenvalue (current, unrestricted) = {np.max(np.abs(np.linalg.eigvals(comp))):.4f}")

# highlight the entries the restriction targets
print("\nEntries the economic restriction would set to ZERO (downstream -> macro):")
macro=['realyld','cpi']; downstream=['cape_ey','eq_vol','by_vol','payout']
for tgt in macro:
    for src in downstream:
        print(f"  {src:>8} -> {tgt:<8} : {cum_df.loc[src,tgt]:+.4f}")
