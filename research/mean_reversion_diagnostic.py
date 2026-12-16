"""
MEAN-REVERSION DIAGNOSTIC (the project's convergence gate, §3.1 / Action Items).

Forecasts every VAR state variable 40 years (480 months) out from a chosen
origin and plots each against its ORIGIN-AVAILABLE historical mean, so we can
confirm each variable reverts to its intended long-run target before trusting
any downstream return RMSE. Also plots the implied CAPE ratio (1 / earnings
yield), the quantity the whole model is built to forecast.

Model = our 6-variable capped-payout VAR (consistent with Davis et al. (2018) 6-mo-lag CAPE,
2-mo-lag CPI), at the lag order chosen by AIC/BIC/parsimony (default 3).
Origin defaults to 1985-01, matching the project's specified check origin and
Branch B's notebook diagnostic, for a like-for-like comparison.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── config ──
LAGS = 3                      # AIC/BIC/HQIC-supported; see payout_cap_test.py
CAP = 0.5                     # log-payout winsorization ceiling (1920s peak)
HORIZON = 480                 # 40-year diagnostic horizon
ORIGIN = pd.Timestamp('1985-01-01')
TRAIN_START = '1926-01-01'

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout'] = np.log(df['div_payout']).clip(upper=CAP)

# ── build the 6-variable dataset ──
v = pd.DataFrame({'date': df['date']})
v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
v['bond_yield']         = df['bond yield']
v['yoy_cpi']            = df['yoy_cpi_lag2']
v['log_equity_vol']     = np.log(df['price vol real'])
v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
v['log_payout']         = df['log_payout']
v = v.set_index('date')

var_cols = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
            'log_equity_vol', 'log_bond_yield_vol', 'log_payout']
log_space = {'log_cape_yield', 'log_equity_vol', 'log_bond_yield_vol', 'log_payout'}
v = v.dropna(subset=var_cols)

# ── fit on data available AT THE ORIGIN, forecast 40 years ──
train = v.loc[TRAIN_START:ORIGIN, var_cols].dropna()
fitted = VAR(train).fit(maxlags=LAGS, ic=None, trend='c')
fc = fitted.forecast(train.values[-LAGS:], steps=HORIZON)
fc_dates = pd.date_range(ORIGIN, periods=HORIZON + 1, freq='MS')[1:]
hist_means = train.mean()   # origin-available historical mean = the target

# companion max-eigenvalue: <1 required for a stationary, reverting system
comp = fitted.roots
max_root = float(np.max(np.abs(1 / comp)))   # statsmodels .roots are inverse roots

# ── human-readable labels ──
labels = {
    'log_cape_yield':     'CAPE earnings yield (1/CAPE)  [log space]',
    'bond_yield':         'Real 10Y bond yield  [level]',
    'yoy_cpi':            'YoY CPI inflation  [level]',
    'log_equity_vol':     'Real-price volatility  [log space]',
    'log_bond_yield_vol': 'Bond-yield-change volatility  [log space]',
    'log_payout':         'Payout ratio (capped log D/E)  [log space]',
}

# ── plot: 6 state variables + implied CAPE ratio = 7 panels ──
fig, axes = plt.subplots(7, 1, figsize=(12, 15), sharex=True)

for i, col in enumerate(var_cols):
    ax = axes[i]
    ax.plot(train.index, train[col], color='#9ca3af', lw=0.8, label='history')
    ax.plot(fc_dates, fc[:, i], color='#2563eb', lw=1.3, label='40yr forecast')
    ax.axhline(hist_means[col], color='#111827', ls='--', lw=1.0,
               label='origin-mean target')
    ax.axvline(ORIGIN, color='#dc2626', ls=':', lw=1.0)

    # convergence verdict at the endpoint
    fc_end = fc[-1, i]
    tol = 0.30 if col in log_space else max(0.15 * abs(hist_means[col]), 1e-6)
    ok = abs(fc_end - hist_means[col]) < tol
    gap = fc_end - hist_means[col]
    ax.set_title(f"{labels[col]}   —   endpoint gap = {gap:+.4f}  "
                 f"[{'REVERTS' if ok else 'CHECK'}]",
                 loc='left', fontsize=10)
    ax.legend(fontsize=7, ncol=3, loc='best')
    ax.grid(alpha=0.25)

# ── panel 7: implied CAPE ratio (the model's actual object of interest) ──
ax = axes[6]
cape_yield_fc = np.exp(fc[:, 0])            # undo log → earnings yield
cape_ratio_fc = 1.0 / cape_yield_fc         # invert → CAPE
cape_yield_hist = np.exp(train['log_cape_yield'])
cape_ratio_hist = 1.0 / cape_yield_hist
cape_target = 1.0 / np.exp(hist_means['log_cape_yield'])
ax.plot(train.index, cape_ratio_hist, color='#9ca3af', lw=0.8, label='history')
ax.plot(fc_dates, cape_ratio_fc, color='#7c3aed', lw=1.3, label='40yr forecast')
ax.axhline(cape_target, color='#111827', ls='--', lw=1.0, label='implied target CAPE')
ax.axvline(ORIGIN, color='#dc2626', ls=':', lw=1.0)
ax.set_title(f"IMPLIED CAPE RATIO (1 / earnings yield)   —   "
             f"target ≈ {cape_target:.1f}, 40yr endpoint ≈ {cape_ratio_fc[-1]:.1f}",
             loc='left', fontsize=10)
ax.legend(fontsize=7, ncol=3, loc='best')
ax.grid(alpha=0.25)
ax.set_xlabel('Calendar month')

fig.suptitle(
    f"6-Variable VAR({LAGS}) 40-Year Mean-Reversion Diagnostic — origin {ORIGIN.date()}\n"
    f"max companion eigenvalue = {max_root:.4f}  "
    f"(<1 ⇒ stationary/reverting).  All paths should approach the dashed target.",
    fontsize=11, y=0.997)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig('mean_reversion_diagnostic.png', dpi=130)
plt.close(fig)

# ── text summary ──
print("=" * 78)
print(f"MEAN-REVERSION DIAGNOSTIC — 6-variable VAR({LAGS}), origin {ORIGIN.date()}")
print(f"max companion eigenvalue = {max_root:.4f}  (<1 required for reversion)")
print("=" * 78)
print(f"{'variable':<26}{'target':>12}{'40yr end':>12}{'gap':>12}  verdict")
for i, col in enumerate(var_cols):
    fc_end = fc[-1, i]; tgt = hist_means[col]
    tol = 0.30 if col in log_space else max(0.15 * abs(tgt), 1e-6)
    ok = abs(fc_end - tgt) < tol
    print(f"{col:<26}{tgt:>12.4f}{fc_end:>12.4f}{fc_end - tgt:>+12.4f}  "
          f"{'REVERTS' if ok else 'CHECK'}")
print(f"{'implied CAPE ratio':<26}{cape_target:>12.4f}{cape_ratio_fc[-1]:>12.4f}"
      f"{cape_ratio_fc[-1] - cape_target:>+12.4f}")
print("\nSaved mean_reversion_diagnostic.png")
