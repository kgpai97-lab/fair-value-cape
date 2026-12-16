import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
CAP=0.5; LAGS=3; SANITY=480
OOS85=pd.Timestamp('1985-01-01'); TRAIN_START=pd.Timestamp('1926-01-01')
df=pd.read_csv('constructed variables - data (3) copy.csv',parse_dates=['date']).sort_values('date')
df['log_payout']=np.log(df['div_payout']).clip(upper=CAP)
v=pd.DataFrame({'date':df['date']})
v['log_cape_yield']=np.log(df['CAPE_Yield_lag_adjusted']); v['bond_yield']=df['bond yield']
v['yoy_cpi']=df['yoy_cpi_lag2']; v['log_equity_vol']=np.log(df['price vol real'])
v['log_bond_yield_vol']=np.log(df['bond_yield_delta_vol']); v['log_payout']=df['log_payout']
v=v.set_index('date')
SIX=['log_cape_yield','bond_yield','yoy_cpi','log_equity_vol','log_bond_yield_vol','log_payout']
v=v.dropna(subset=SIX)
tr=v.loc[TRAIN_START:OOS85,SIX].dropna(); vals=tr.values; n,k=vals.shape; mu=vals.mean(axis=0)

# --- mean-targeted (no intercept) ---
dev=vals-mu; X=np.empty((n-LAGS,LAGS*k))
for lag in range(LAGS): X[:,lag*k:(lag+1)*k]=dev[LAGS-1-lag:n-1-lag]
B=np.linalg.lstsq(X,dev[LAGS:],rcond=None)[0]
hist=list(vals[-LAGS:])
for _ in range(SANITY):
    lg=np.asarray(hist[-LAGS:][::-1]); p=mu+(lg-mu).ravel()@B; hist.append(p)
gap_t=np.max(np.abs(np.asarray(hist[-1])-mu))

# --- plain free-intercept VAR ---
Xc=np.column_stack([np.ones(n-LAGS), *[vals[LAGS-1-lag:n-1-lag] for lag in range(LAGS)]])
Bc=np.linalg.lstsq(Xc,vals[LAGS:],rcond=None)[0]
c=Bc[0]; A=Bc[1:]
hist=list(vals[-LAGS:])
for _ in range(SANITY):
    lg=np.asarray(hist[-LAGS:][::-1]).ravel(); p=c+lg@A; hist.append(p)
fp=np.asarray(hist[-1])
gap_c=np.max(np.abs(fp-mu))
print(f"VAR(3) 40yr gap  |  mean-targeted (no intercept): {gap_t:.5f}")
print(f"VAR(3) 40yr gap  |  plain free-intercept        : {gap_c:.5f}")
print(f"per-variable free-intercept gap (fixed point vs sample mean):")
for i,name in enumerate(SIX): print(f"   {name:22s} {abs(fp[i]-mu[i]):.4f}")
