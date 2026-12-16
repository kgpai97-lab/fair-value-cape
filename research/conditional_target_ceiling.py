"""
CEILING CHECK: how much of the -5% modern valuation gap could a CONDITIONAL
(fair-value) CAPE target recover, before we commit to rebuilding the model?

Logic: our unconditional mean-targeting reverts CAPE to a flat ~15-16. The
claim in Davis et al. (2018) is that fair-value CAPE is HIGHER when real yields are low. If
that's true and strong, then the level CAPE reverts to over the next 10 years
should be well explained by the CURRENT real yield (and inflation). We test:

  1. Regress the realized 120m-ahead CAPE level on origin real yield + inflation
     (in-sample, full period) — how much of CAPE's variation is conditional?
  2. Compare, since 1985: the flat unconditional target CAPE vs. the conditional
     fitted target vs. the actual realized CAPE. The gap the conditional target
     closes is the CEILING on how much valuation-bias a fair-value target buys.

This is diagnostic only (uses full-sample fit for a ceiling); a real model would
use origin-available coefficients. We want the upper bound before committing.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

HORIZON=120
OOS85=pd.Timestamp('1985-01-01'); OOS=pd.Timestamp('1960-01-01')
EVAL_END=pd.Timestamp('2006-12-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date').set_index('date')

cape = df['CAPE_lag_adjusted']
real_yield = df['bond yield']
infl = df['yoy_cpi_lag2']

# realized CAPE 120 months ahead, aligned at origin
cape_fwd = cape.shift(-HORIZON)

d = pd.DataFrame({
    'cape_now': cape,
    'cape_fwd': cape_fwd,
    'real_yield': real_yield,
    'infl': infl,
}).dropna()
d = d[(d.index >= OOS) & (d.index <= EVAL_END)]

# ── 1. Regress realized forward CAPE on origin state (the fair-value hypothesis) ──
# fair-value: low real yield -> high CAPE  => expect NEGATIVE coef on real_yield
X = np.column_stack([np.ones(len(d)), d['real_yield'].values, d['infl'].values])
y = d['cape_fwd'].values
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
fitted = X @ beta
ss_res = ((y - fitted)**2).sum(); ss_tot = ((y - y.mean())**2).sum()
r2 = 1 - ss_res/ss_tot

print("="*82)
print("FAIR-VALUE CEILING CHECK: realized 10yr-ahead CAPE ~ real yield + inflation")
print("="*82)
print(f"  intercept        = {beta[0]:8.2f}")
print(f"  beta(real_yield) = {beta[1]:8.2f}   (Davis et al. (2018) predict NEGATIVE: low yield -> high CAPE)")
print(f"  beta(inflation)  = {beta[2]:8.2f}")
print(f"  R^2              = {r2:8.3f}   (how much of forward-CAPE the state explains)")

# ── 2. Since 1985: unconditional vs conditional target vs actual ──
d['cape_uncond'] = cape.expanding().mean().reindex(d.index)   # ~ flat historical mean
d['cape_cond']   = fitted                                     # fair-value fitted target

for wl, ws in [('since 1960', OOS), ('since 1985', OOS85)]:
    s = d[d.index >= ws]
    print(f"\n--- {wl} (n={len(s)}) mean CAPE levels ---")
    print(f"  unconditional target (flat hist mean) : {s['cape_uncond'].mean():6.1f}")
    print(f"  conditional fair-value target (fitted): {s['cape_cond'].mean():6.1f}")
    print(f"  ACTUAL realized 10yr-ahead CAPE       : {s['cape_fwd'].mean():6.1f}")
    # translate CAPE-level gap into an annualized valuation-return gap
    # valuation return ~ (cape_target/cape_now)^(1/10)-1
    cn = s['cape_now'].mean()
    val_uncond = (s['cape_uncond'].mean()/cn)**(1/10)-1
    val_cond   = (s['cape_cond'].mean()/cn)**(1/10)-1
    val_actual = (s['cape_fwd'].mean()/cn)**(1/10)-1
    print(f"  implied annualized valuation return:")
    print(f"     unconditional target : {val_uncond*100:+6.2f}%")
    print(f"     conditional target   : {val_cond*100:+6.2f}%")
    print(f"     actual realized      : {val_actual*100:+6.2f}%")
    print(f"  => conditional target recovers "
          f"{(val_cond-val_uncond)*100:+.2f}pp of the "
          f"{(val_actual-val_uncond)*100:+.2f}pp valuation gap")
