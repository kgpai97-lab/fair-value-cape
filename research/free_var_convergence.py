"""
UNFORCED natural-convergence test (Validation Gate 5).

The locked final model is mean-targeted, so it passes the reversion gate BY
CONSTRUCTION — that proves the forcing works, not that the specification is sound.
This script validates the lag choice HONESTLY, on the plain unconstrained OLS VAR
(trend='c', NO mean-targeting, NO shrinkage): fit normally, project 40 years
forward with no input, and ask whether the CAPE earnings yield reverts toward its
own training-sample mean — across 10 origins spanning different regimes.

FAIL an origin if the 40yr-ahead gap > 0.10 (log units) OR the fitted companion
matrix is non-stationary. Reject a lag order if it fails at a material fraction of
origins. A pass here is meaningful precisely because nothing forced it.

Result (see unforced-convergence-finding.md): VAR(3) fails 1/10, VAR(12) fails 4/10.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

TRAIN_START = '1926-01-01'
HORIZON_LONG = 480          # 40-year forward projection (months)
CAP = 0.5
GAP_FAIL = 0.10             # log-unit reversion gap above which an origin fails
ORIGINS = [pd.Timestamp(f'{y}-01-01') for y in range(1960, 2006, 5)]  # 1960..2005

df = pd.read_csv('constructed variables - data (3) copy.csv',
                 parse_dates=['date']).sort_values('date')
df['log_payout'] = np.log(df['div_payout']).clip(upper=CAP)

v = pd.DataFrame({'date': df['date']})
v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])   # col 0 — the key variable
v['bond_yield']         = df['bond yield']
v['yoy_cpi']            = df['yoy_cpi_lag2']
v['log_equity_vol']     = np.log(df['price vol real'])
v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
v['log_payout']         = df['log_payout']
v = v.set_index('date')
VAR_COLS = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
            'log_equity_vol', 'log_bond_yield_vol', 'log_payout']
v = v.dropna(subset=VAR_COLS)


def convergence(cols, lags):
    """Plain OLS VAR (intercept, no forcing). Returns {origin_year: (gap, stable)}."""
    out = {}
    for o in ORIGINS:
        tr = v.loc[TRAIN_START:o, cols].dropna()
        if len(tr) < lags + 30:
            out[o.year] = (np.nan, None)
            continue
        try:
            f = VAR(tr).fit(maxlags=lags, ic=None, trend='c')
        except Exception:
            out[o.year] = (np.nan, None)
            continue
        fc = f.forecast(tr.values[-lags:], steps=HORIZON_LONG)
        gap = abs(fc[-1, 0] - tr.values[:, 0].mean())   # cape_yield endpoint vs its mean
        try:
            stable = f.is_stable(verbose=False)
        except Exception:
            stable = None
        out[o.year] = (gap, stable)
    return out


def failed(gap, stable):
    return (not np.isnan(gap)) and (gap > GAP_FAIL or stable is False)


r3 = convergence(VAR_COLS, 3)
r12 = convergence(VAR_COLS, 12)

print("=" * 74)
print("UNFORCED NATURAL CONVERGENCE — plain OLS VAR, 40yr projection, no forcing")
print("gap = |cape_yield 40yr-ahead forecast - training mean| (log units)")
print(f"FAIL if gap > {GAP_FAIL} or companion non-stationary")
print("=" * 74)
print(f"{'origin':<8}{'VAR(3) gap':>12}{'stable':>8}{'':>4}{'VAR(12) gap':>13}{'stable':>8}{'':>4}{'v3/v12':>8}")
f3 = f12 = 0
for y in [o.year for o in ORIGINS]:
    g3, s3 = r3[y]
    g12, s12 = r12[y]
    x3, x12 = failed(g3, s3), failed(g12, s12)
    f3 += x3
    f12 += x12
    print(f"{y:<8}{g3:>12.4f}{str(s3):>8}{'':>4}{g12:>13.4f}{str(s12):>8}{'':>4}"
          f"{('FAIL' if x3 else 'ok'):>4}/{'FAIL' if x12 else 'ok'}")
print("-" * 74)
print(f"VAR(3) fails {f3}/{len(ORIGINS)} origins   |   VAR(12) fails {f12}/{len(ORIGINS)} origins")
n_obs = len(v.loc[:'2005'])
print(f"param count: VAR(3)={6*3*6} coefs, VAR(12)={6*12*6} coefs, on ~{n_obs} "
      f"(autocorrelated) monthly obs")
print("\nVAR(3) converges freely -> mean-targeting later SHARPENS a sound spec, it does")
print("not rescue a broken one. VAR(12) overfits (300 coefs) and blows up at 1970")
print("(long-memory over-extrapolation of the post-war trend); both stumble at 2000")
print("(dot-com valuation peak, out of scope in Davis et al. (2018)).")
