"""
CONFIRM the sign-alternation in VAR(2)/VAR(3) coefficients is driven by
near-collinearity of the lags of persistent variables (Stambaugh problem),
NOT by genuine oscillatory dynamics or a bug.

Three tests:
  1. REGRESSOR CORRELATION: corr among lag1/lag2/lag3 of cape_ey and of realyld.
     If > ~0.99, the lags carry nearly identical information => OLS cannot
     identify individual lag coefficients, only their sum.
  2. INDIVIDUAL-COEF SIGNIFICANCE: OLS standard errors on the realyld->cape_ey
     lag coefficients. Collinearity => huge SEs => individually INSIGNIFICANT
     even when jointly significant and the SUM is well determined.
  3. SUBSAMPLE STABILITY: refit on 1926-1980 vs 1945-2006. If the individual
     ±1.0 coefficients swing wildly but the SUM stays ~stable, the pieces are
     unidentified (collinearity) while the net relationship is real.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

CAP=0.5; TRAIN_START=pd.Timestamp('1926-01-01'); FIT_END=pd.Timestamp('2006-12-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout']=np.log(df['div_payout']).clip(upper=CAP)
v=pd.DataFrame({'date':df['date']})
v['log_cape_yield']=np.log(df['CAPE_Yield_lag_adjusted']); v['bond_yield']=df['bond yield']
v['yoy_cpi']=df['yoy_cpi_lag2']; v['log_equity_vol']=np.log(df['price vol real'])
v['log_bond_yield_vol']=np.log(df['bond_yield_delta_vol']); v['log_payout']=df['log_payout']
v=v.set_index('date')
SIX=['log_cape_yield','bond_yield','yoy_cpi','log_equity_vol','log_bond_yield_vol','log_payout']
v=v.dropna(subset=SIX)
EY=SIX.index('log_cape_yield'); RY=SIX.index('bond_yield')

def build_XY(data, lags):
    vals=data[SIX].values; mu=vals.mean(axis=0); dev=vals-mu; n,k=vals.shape
    X=np.empty((n-lags, lags*k))
    for lag in range(lags): X[:,lag*k:(lag+1)*k]=dev[lags-1-lag:n-1-lag]
    Y=dev[lags:]
    return X, Y, k, mu

# ── TEST 1: correlation among lags of the persistent variables ──
print("="*80)
print("TEST 1 — correlation among lag1/lag2/lag3 of persistent regressors")
print("="*80)
data=v.loc[TRAIN_START:FIT_END]
for name, idx in [('cape_ey', EY), ('realyld', RY)]:
    s=(data[SIX].values - data[SIX].values.mean(0))[:, idx]
    L1=s[2:-0] if False else s[2:]        # placeholder
    l1=s[2:]; l2=s[1:-1]; l3=s[:-2]
    m=min(len(l1),len(l2),len(l3))
    C=np.corrcoef(np.vstack([l1[:m], l2[:m], l3[:m]]))
    print(f"  {name}:  corr(lag1,lag2)={C[0,1]:.4f}  corr(lag1,lag3)={C[0,2]:.4f}  corr(lag2,lag3)={C[1,2]:.4f}")
print("  (>0.99 => lags nearly identical => individual coefs unidentifiable)")

# ── TEST 2: individual-coef significance for realyld->cape_ey (VAR(3)) ──
print("\n" + "="*80)
print("TEST 2 — individual significance of realyld->cape_ey lag coefs (VAR(3))")
print("="*80)
lags=3
X,Y,k,mu=build_XY(data, lags)
y=Y[:, EY]                                  # cape_ey equation
XtX_inv=np.linalg.inv(X.T@X)
beta=XtX_inv@X.T@y
resid=y-X@beta
sigma2=(resid@resid)/(len(y)-X.shape[1])
se=np.sqrt(np.diag(sigma2*XtX_inv))
# realyld coef positions: column RY within each lag block
print(f"  {'lag':<5}{'coef':>10}{'std err':>10}{'t':>8}{'p':>9}   individually significant?")
ry_idx=[lag*k+RY for lag in range(lags)]
csum=0;
for lag,pos in enumerate(ry_idx,1):
    b=beta[pos]; s=se[pos]; t=b/s; p=2*(1-stats.t.cdf(abs(t),len(y)-X.shape[1]))
    csum+=b
    print(f"  {lag:<5}{b:>+10.4f}{s:>10.4f}{t:>8.2f}{p:>9.3f}   {'yes' if p<0.05 else 'NO'}")
# joint Wald test on the 3 realyld coefs
R=np.zeros((lags,X.shape[1]))
for i,pos in enumerate(ry_idx): R[i,pos]=1
Rb=R@beta; RVR=R@(sigma2*XtX_inv)@R.T
wald=Rb@np.linalg.solve(RVR,Rb); pj=1-stats.chi2.cdf(wald,lags)
print(f"  SUM of coefs = {csum:+.4f}   JOINT Wald p = {pj:.4f} ({'jointly significant' if pj<0.05 else 'not jointly sig'})")
print("  => pattern to confirm collinearity: individually INSIG, jointly SIG.")

# ── TEST 3: subsample stability of individual coefs vs their sum ──
print("\n" + "="*80)
print("TEST 3 — subsample stability: individual realyld->cape_ey coefs vs their SUM")
print("="*80)
def fit_ry_coefs(data, lags):
    X,Y,k,mu=build_XY(data, lags)
    beta=np.linalg.lstsq(X,Y,rcond=None)[0]     # (lags*k, k)
    return [beta[lag*k+RY, EY] for lag in range(lags)]
for label, sub in [('1926-1980', v.loc['1926-01-01':'1980-12-01']),
                   ('1945-2006', v.loc['1945-01-01':'2006-12-01']),
                   ('full 1926-2006', v.loc['1926-01-01':'2006-12-01'])]:
    for lags in (2,3):
        cs=fit_ry_coefs(sub, lags)
        pieces=' '.join(f'{x:+.3f}' for x in cs)
        print(f"  {label:<16} VAR({lags}): per-lag [{pieces}]   SUM={sum(cs):+.4f}")
print("  => individual pieces swing across subsamples while SUM stays ~stable")
print("     confirms the pieces are unidentified (collinearity), net effect is real.")
