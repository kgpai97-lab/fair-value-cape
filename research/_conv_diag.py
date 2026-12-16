import pandas as pd, numpy as np
from statsmodels.tsa.api import VAR
import warnings; warnings.filterwarnings('ignore')

CAP=0.5; LAGS=3; TRAIN_START='1926-01-01'; ORIGIN=pd.Timestamp('1985-01-01')
df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout'] = np.log(df['div_payout']).clip(upper=CAP)
v = pd.DataFrame({'date': df['date']})
v['log_cape_yield']=np.log(df['CAPE_Yield_lag_adjusted'])
v['bond_yield']=df['bond yield']; v['yoy_cpi']=df['yoy_cpi_lag2']
v['log_equity_vol']=np.log(df['price vol real'])
v['log_bond_yield_vol']=np.log(df['bond_yield_delta_vol'])
v['log_payout']=df['log_payout']
v=v.set_index('date')
vc=['log_cape_yield','bond_yield','yoy_cpi','log_equity_vol','log_bond_yield_vol','log_payout']
v=v.dropna(subset=vc)
train=v.loc[TRAIN_START:ORIGIN, vc].dropna()
f=VAR(train).fit(maxlags=LAGS, ic=None, trend='c')

k=len(vc)
A=f.coefs
Asum=A.sum(axis=0)
c=f.params.values[0]   # intercept row (trend='c')
fixed_point=np.linalg.solve(np.eye(k)-Asum, c)

fc=f.forecast(train.values[-LAGS:], steps=1200)
sample_mean=train.mean().values
fc480=fc[479]; fc1200=fc[1199]

print(f"{'variable':<22}{'sample_mean':>13}{'VAR_fixedpt':>13}{'fc_480m':>11}{'fc_1200m':>11}")
for i,col in enumerate(vc):
    print(f"{col:<22}{sample_mean[i]:>13.4f}{fixed_point[i]:>13.4f}{fc480[i]:>11.4f}{fc1200[i]:>11.4f}")
print()
print("still moving m480 -> m1200 (max abs change):", float(np.max(np.abs(fc1200-fc480))))
print("gap sample_mean vs VAR_fixedpt (max abs):    ", float(np.max(np.abs(sample_mean-fixed_point))))
print("max companion eigenvalue:                    ", float(np.max(np.abs(1/f.roots))))
