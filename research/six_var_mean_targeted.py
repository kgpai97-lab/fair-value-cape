"""
6-VARIABLE MEAN-TARGETED VAR — forces every state variable to revert to its
ORIGIN-AVAILABLE historical mean (team decision on §7-Q1: revert to the
arithmetic historical average, not the free-intercept VAR fixed point).

Method (deviations-from-target reparameterization, no free intercept):
    (y_t - mu_o) = A_1 (y_{t-1} - mu_o) + ... + A_p (y_{t-p} - mu_o) + e_t
where mu_o = mean of the training sample available AT origin o. Dropping the
intercept forces the unconditional fixed point to equal mu_o exactly, so the
40-year path reverts to the historical mean to numerical tolerance.

Differences vs. Branch B's notebook:
  - inputs consistent with Davis et al. (2018): 6-mo-lag CAPE, 2-mo-lag CPI,
    vs. his raw Shiller CAPE.
  - 6 variables incl. endogenous CAPPED log-payout, vs. his 5 + exogenous latest.
  - lag order from AIC/BIC/HQIC (default 3), vs. his fixed 12.
  - NO 0.90 shrinkage — targeting alone fixes WHERE it reverts; our lag-3 system
    already reverts on its own (eigenvalue ~0.98). SHRINK is exposed for A/B only.

Reports OOS RMSE (1960/1985) vs. the corrected nominal target AND vs. the
historical-average benchmark, plus the 40-yr convergence gaps from a chosen
origin. All information is origin-available (no look-ahead).
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── config ──
LAGS = 3
SHRINK = 1.0                  # 1.0 = targeting only; set <1 to also shrink persistence
CAP = 0.5
HORIZON = 120
SANITY = 480
OOS = pd.Timestamp('1960-01-01')
OOS85 = pd.Timestamp('1985-01-01')
EVAL_END = pd.Timestamp('2006-12-01')
TRAIN_START = pd.Timestamp('1926-01-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout'] = np.log(df['div_payout']).clip(upper=CAP)
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')

# corrected nominal forward-10yr total-return target (same as baseline_perturbations.py)
px = c['sp500_price']; div_m = c['dividend'] / 12.0
mtr = (px + div_m) / px.shift(1) - 1.0
def fwd(m, h=HORIZON):
    o = pd.Series(index=m.index, dtype=float); val = m.values
    for i in range(len(val) - h):
        w = val[i + 1:i + 1 + h]
        if not np.isnan(w).any():
            o.iloc[i] = np.prod(1 + w) ** 0.1 - 1
    return o
target_ret = fwd(mtr)
nom_earn = c['earnings']

# ── build 6-variable dataset ──
v = pd.DataFrame({'date': df['date']})
v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
v['bond_yield']         = df['bond yield']
v['yoy_cpi']            = df['yoy_cpi_lag2']
v['log_equity_vol']     = np.log(df['price vol real'])
v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
v['log_payout']         = df['log_payout']
v['cape_raw']           = df['CAPE_lag_adjusted']
v = v.set_index('date')
v['nom_earn'] = nom_earn.reindex(v.index)
VC = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
      'log_equity_vol', 'log_bond_yield_vol', 'log_payout']
LOG_SPACE = {'log_cape_yield', 'log_equity_vol', 'log_bond_yield_vol', 'log_payout'}
v = v.dropna(subset=VC + ['cape_raw'])


def fit_targeted(values, mu, lags, shrink):
    """OLS on deviations from target mu; no intercept. Returns stacked coefs
    of shape (lags*k, k) so that (y - mu) rows @ coefs predicts next (y - mu)."""
    n, k = values.shape
    dev = values - mu
    X = np.empty((n - lags, lags * k))
    for lag in range(lags):
        X[:, lag * k:(lag + 1) * k] = dev[lags - 1 - lag: n - 1 - lag]
    Y = dev[lags:]
    return np.linalg.lstsq(X, Y, rcond=None)[0] * shrink


def forecast_targeted(values, coefs, mu, steps, lags):
    hist = list(values[-lags:])
    out = []
    for _ in range(steps):
        lagged = np.asarray(hist[-lags:][::-1])       # most-recent first
        pred = mu + (lagged - mu).ravel() @ coefs
        out.append(pred); hist.append(pred)
    return np.asarray(out)


def egrow_expanding(s):
    """Expanding-window geometric nominal earnings growth (team decision: no
    trailing-window selection). Uses all origin-available earnings history."""
    s = s.dropna()
    if len(s) < 24:
        return 0.045
    return (s.iloc[-1] / s.iloc[0]) ** (12 / (len(s) - 1)) - 1


def run_oos(lags=LAGS, shrink=SHRINK, targeted=True):
    rows = []
    origins = v.index[(v.index >= OOS) & (v.index <= EVAL_END)]
    for o in origins:
        tr = v.loc[TRAIN_START:o, VC].dropna()
        if len(tr) < lags + 20:
            continue
        vals = tr.values
        mu = vals.mean(axis=0)                      # origin-available mean
        if targeted:
            coefs = fit_targeted(vals, mu, lags, shrink)
            fc = forecast_targeted(vals, coefs, mu, HORIZON, lags)
        else:
            from statsmodels.tsa.api import VAR
            f = VAR(tr).fit(maxlags=lags, ic=None, trend='c')
            fc = f.forecast(vals[-lags:], steps=HORIZON)
        ey = np.exp(fc[:, 0]); pe = 1 / ey
        payout_path = np.exp(fc[:, VC.index('log_payout')])
        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g = egrow_expanding(v.loc[:o, 'nom_earn'])
        pf = np.concatenate([[float(cn)], pe]); mr = np.empty(HORIZON)
        for t in range(HORIZON):
            mr[t] = (pf[t + 1] - pf[t]) / pf[t] + g / 12 + ey[t] * payout_path[t] / 12
        rows.append({'o': o, 'fc': np.prod(1 + mr) ** 0.1 - 1,
                     'rz': target_ret.get(o, np.nan)})
    r = pd.DataFrame(rows).set_index('o')

    # historical-average benchmark: mean of realized returns observable at origin
    r['hist_avg'] = np.nan
    for o in r.index:
        cutoff = o - pd.DateOffset(years=10)
        avail = target_ret[(target_ret.index >= TRAIN_START) &
                           (target_ret.index <= cutoff)].dropna()
        r.loc[o, 'hist_avg'] = avail.mean()

    out = {}
    for wl, ws in [('1960', OOS), ('1985', OOS85)]:
        s = r[r.index >= ws].dropna(subset=['rz'])
        e = s['fc'] - s['rz']; eb = s['hist_avg'] - s['rz']
        out[wl] = {
            'n': len(s),
            'rmse': np.sqrt((e ** 2).mean()) * 100,
            'bias': e.mean() * 100,
            'corr': np.corrcoef(s['rz'], s['fc'])[0, 1] if len(s) > 2 else np.nan,
            'bench_rmse': np.sqrt((eb ** 2).mean()) * 100,
        }
    return out, r


def convergence(origin, lags=LAGS, shrink=SHRINK):
    tr = v.loc[TRAIN_START:origin, VC].dropna()
    vals = tr.values; mu = vals.mean(axis=0)
    coefs = fit_targeted(vals, mu, lags, shrink)
    fc = forecast_targeted(vals, coefs, mu, SANITY, lags)
    return tr, mu, fc


# ─────────────────────────────────────────────────────────────
print("=" * 82)
print(f"6-VAR MEAN-TARGETED (lags={LAGS}) — SHRINKAGE SWEEP + untargeted baseline")
print("target = origin-available expanding historical mean | Davis et al. (2018): 3.2%/4.1%")
print("=" * 82)
print(f"{'variant':<22}{'window':<8}{'n':>5}{'RMSE':>9}{'bias':>9}{'corr':>8}{'bench RMSE':>12}")

# untargeted (free-intercept) baseline
res_u, _ = run_oos(targeted=False)
for wl in ('1960', '1985'):
    d = res_u[wl]
    print(f"{'untargeted':<22}{wl:<8}{d['n']:>5}{d['rmse']:>8.2f}%{d['bias']:>+8.2f}%"
          f"{d['corr']:>8.3f}{d['bench_rmse']:>11.2f}%")

# mean-targeted at several shrinkage levels
SHRINK_GRID = [1.00, 0.97, 0.95, 0.90]
for sh in SHRINK_GRID:
    res_t, _ = run_oos(targeted=True, shrink=sh)
    for wl in ('1960', '1985'):
        d = res_t[wl]
        print(f"{f'targeted shrink={sh:.2f}':<22}{wl:<8}{d['n']:>5}{d['rmse']:>8.2f}%"
              f"{d['bias']:>+8.2f}%{d['corr']:>8.3f}{d['bench_rmse']:>11.2f}%")

# ── convergence check at 1985, plotted against the HISTORICAL MEAN target ──
ORIGIN = pd.Timestamp('1985-01-01')
tr, mu, fc = convergence(ORIGIN)
fc_dates = pd.date_range(ORIGIN, periods=SANITY + 1, freq='MS')[1:]

print()
print("=" * 82)
print(f"40-YEAR CONVERGENCE TO HISTORICAL MEAN — mean-targeted, origin {ORIGIN.date()}")
print("=" * 82)
print(f"{'variable':<22}{'hist mean':>12}{'40yr end':>12}{'gap':>12}")
for i, col in enumerate(VC):
    print(f"{col:<22}{mu[i]:>12.4f}{fc[-1, i]:>12.4f}{fc[-1, i] - mu[i]:>+12.4f}")

labels = ['CAPE earnings yield (log)', 'Real 10Y bond yield', 'YoY CPI inflation',
          'Real-price vol (log)', 'Bond-yield-change vol (log)', 'Payout ratio (capped log)']
fig, axes = plt.subplots(7, 1, figsize=(12, 15), sharex=True)
for i, (col, lab) in enumerate(zip(VC, labels)):
    ax = axes[i]
    ax.plot(tr.index, tr[col], color='#9ca3af', lw=0.8, label='history')
    ax.plot(fc_dates, fc[:, i], color='#2563eb', lw=1.3, label='40yr forecast')
    ax.axhline(mu[i], color='#111827', ls='--', lw=1.0, label='historical mean (target)')
    ax.axvline(ORIGIN, color='#dc2626', ls=':', lw=1.0)
    ax.set_title(f"{lab}   —   endpoint gap = {fc[-1, i] - mu[i]:+.5f}", loc='left', fontsize=10)
    ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.25)
# implied CAPE
ax = axes[6]
cape_fc = 1.0 / np.exp(fc[:, 0]); cape_hist = 1.0 / np.exp(tr['log_cape_yield'])
cape_tgt = 1.0 / np.exp(mu[0])
ax.plot(tr.index, cape_hist, color='#9ca3af', lw=0.8, label='history')
ax.plot(fc_dates, cape_fc, color='#7c3aed', lw=1.3, label='40yr forecast')
ax.axhline(cape_tgt, color='#111827', ls='--', lw=1.0, label='implied target CAPE')
ax.axvline(ORIGIN, color='#dc2626', ls=':', lw=1.0)
ax.set_title(f"IMPLIED CAPE RATIO — target {cape_tgt:.1f}, 40yr end {cape_fc[-1]:.1f}", loc='left', fontsize=10)
ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.25); ax.set_xlabel('Calendar month')
fig.suptitle(f"6-Variable MEAN-TARGETED VAR({LAGS}) — reversion to historical mean, origin {ORIGIN.date()}",
             fontsize=11, y=0.997)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig('mean_reversion_targeted.png', dpi=130)
plt.close(fig)
print("\nSaved mean_reversion_targeted.png")
