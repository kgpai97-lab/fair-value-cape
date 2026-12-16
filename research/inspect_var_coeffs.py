"""
Inspect the trained VAR: focus on how REAL BOND YIELD enters the CAPE-yield
(log 1/CAPE) equation — the channel that makes this a 'fair-value' model.

We fit the VAR on the full sample (as in the 40-yr sanity check) and report:
  - the 12 lag coefficients of bond_yield in the log_cape_yield equation,
    with t-stats and p-values
  - a joint Granger/Wald test: does bond_yield as a block help predict
    log_cape_yield at all?
  - for comparison, the same for log_cape_yield's own lags (persistence)
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

LAGS = 12
df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
v = pd.DataFrame({'date': df['date']})
v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
v['bond_yield']         = df['bond yield']
v['yoy_cpi']            = df['yoy_cpi_lag2']
v['log_equity_vol']     = np.log(df['price vol real'])
v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
vc = ['log_cape_yield', 'bond_yield', 'yoy_cpi', 'log_equity_vol', 'log_bond_yield_vol']
v = v.set_index('date')[vc].dropna()
print(f"Fit sample: {v.index.min().date()} -> {v.index.max().date()}  (n={len(v)})\n")

res = VAR(v).fit(maxlags=LAGS, ic=None, trend='c')

EQ = 'log_cape_yield'
params = res.params[EQ]      # coefficient series, index like 'L1.bond_yield'
tvals  = res.tvalues[EQ]
pvals  = res.pvalues[EQ]

def block(varname):
    rows = []
    for L in range(1, LAGS + 1):
        key = f"L{L}.{varname}"
        if key in params.index:
            rows.append((L, params[key], tvals[key], pvals[key]))
    return rows

print("=" * 64)
print(f"REAL BOND YIELD coefficients in the {EQ} equation")
print("=" * 64)
print(f"{'lag':>4}{'beta':>12}{'t-stat':>10}{'p-value':>10}{'sig':>6}")
sum_beta = 0.0
for L, b, t, p in block('bond_yield'):
    star = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.10 else ''
    sum_beta += b
    print(f"{L:>4}{b:>12.4f}{t:>10.2f}{p:>10.4f}{star:>6}")
print(f"\n  sum of 12 bond_yield betas = {sum_beta:+.4f}")
print("  (sign/size of this sum ~ direction & strength of the fair-value channel:")
print("   higher real yield should RAISE the earnings yield => POSITIVE sum expected)")

# Joint significance: does bond_yield Granger-cause log_cape_yield?
gc = res.test_causality(EQ, ['bond_yield'], kind='wald')
print("\n" + "=" * 64)
print("JOINT TEST: does bond_yield (all 12 lags) help predict log_cape_yield?")
print("=" * 64)
print(f"  Wald stat = {gc.test_statistic:.2f}   p-value = {gc.pvalue:.4g}")
print(f"  -> {'SIGNIFICANT: fair-value channel is alive' if gc.pvalue < 0.05 else 'NOT significant: real yield barely drives CAPE yield'}")

# Own persistence for context
print("\n" + "=" * 64)
print("OWN LAGS: log_cape_yield persistence (for context)")
print("=" * 64)
own = block('log_cape_yield')
own_sum = sum(b for _, b, _, _ in own)
print(f"  sum of 12 own-lag betas = {own_sum:.4f}  (near 1.0 => highly persistent)")
sig_own = sum(1 for _, _, _, p in own if p < 0.05)
print(f"  significant own lags (p<0.05): {sig_own}/12")

# Compare each predictor block's joint significance for log_cape_yield
print("\n" + "=" * 64)
print("Which variables jointly drive log_cape_yield? (Wald p-values)")
print("=" * 64)
for var in vc:
    if var == EQ:
        continue
    g = res.test_causality(EQ, [var], kind='wald')
    star = '***' if g.pvalue < 0.01 else '**' if g.pvalue < 0.05 else '*' if g.pvalue < 0.10 else ''
    print(f"  {var:<22} Wald={g.test_statistic:7.2f}  p={g.pvalue:.4g} {star}")
