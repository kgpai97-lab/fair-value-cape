"""
Test winsorizing log(D/E) at +0.5 (approx. the 1920s peak) to see whether
capping the extreme tail — rather than smoothing the whole series — resolves
the 2008-09 VAR blowup while preserving normal-period month-to-month variation.

CAP = 0.5 in log-payout space (~exp(0.5) = 1.65x payout ratio). Values above
this are clipped to CAP; values below are left untouched (no lower cap needed,
low payout isn't the instability driver).
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CAP = 0.5
HORIZON = 120
OOS = pd.Timestamp('1960-01-01')
TRAIN_START = '1926-01-01'

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout_raw'] = np.log(df['div_payout'])
df['log_payout_cap'] = df['log_payout_raw'].clip(upper=CAP)

n_clipped = (df['log_payout_raw'] > CAP).sum()
print(f"Months clipped: {n_clipped} / {len(df)}  ({n_clipped/len(df)*100:.1f}%)")
print(df.loc[df['log_payout_raw'] > CAP, ['date', 'div_payout', 'log_payout_raw']].to_string(index=False))

# ── quick before/after plot ──
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(df['date'], df['log_payout_raw'], color='steelblue', lw=0.8, label='log(D/E), raw')
ax.plot(df['date'], df['log_payout_cap'], color='crimson', lw=0.8, label=f'log(D/E), capped at {CAP}')
ax.axhline(CAP, color='black', ls='--', lw=0.8, label=f'cap = {CAP}')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax.set_title(f'log(D/E): raw vs capped at {CAP}')
fig.tight_layout()
fig.savefig('payout_cap_comparison.png', dpi=130)
print("Saved payout_cap_comparison.png")

# ── rerun the 6-variable VAR with the capped payout series ──
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')
px = c['sp500_price']; div_m = c['dividend'] / 12.0
mtr = (px + div_m) / px.shift(1) - 1.0
def fwd(m, h=HORIZON):
    o = pd.Series(index=m.index, dtype=float); val = m.values
    for i in range(len(val) - h):
        w = val[i + 1:i + 1 + h]
        if not np.isnan(w).any():
            o.iloc[i] = np.prod(1 + w) ** 0.1 - 1
    return o
target = fwd(mtr)
nom_earn = c['earnings']

def egrow(s, mode='trailing30'):
    s = s.dropna()
    if mode == 'trailing30':
        s = s.iloc[-360:]
    if len(s) < 24:
        return 0.045
    return (s.iloc[-1] / s.iloc[0]) ** (12 / (len(s) - 1)) - 1


def build_base_df(payout_col):
    v = pd.DataFrame({'date': df['date']})
    v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
    v['bond_yield']         = df['bond yield']
    v['yoy_cpi']            = df['yoy_cpi_lag2']
    v['log_equity_vol']     = np.log(df['price vol real'])
    v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
    v['log_payout']         = df[payout_col]
    v['cape_raw']           = df['CAPE_lag_adjusted']
    v = v.set_index('date')
    v['nom_earn'] = nom_earn.reindex(v.index)
    return v


def run(lags, payout_col):
    v = build_base_df(payout_col)
    var_cols = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
                'log_equity_vol', 'log_bond_yield_vol', 'log_payout']
    v = v.dropna(subset=var_cols + ['cape_raw'])

    rows = []
    for o in v.index[v.index >= OOS]:
        tr = v.loc[TRAIN_START:o, var_cols].dropna()
        if len(tr) < lags + 20:
            continue
        try:
            f = VAR(tr).fit(maxlags=lags, ic=None, trend='c')
        except Exception:
            continue
        fc = f.forecast(tr.values[-lags:], steps=HORIZON)
        ey = np.exp(fc[:, 0]); pe = 1 / ey
        payout_path = np.exp(fc[:, var_cols.index('log_payout')])

        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g = egrow(v.loc[:o, 'nom_earn'])
        pf = np.concatenate([[float(cn)], pe]); mr = np.empty(HORIZON)
        for t in range(HORIZON):
            mr[t] = (pf[t + 1] - pf[t]) / pf[t] + g / 12 + ey[t] * payout_path[t] / 12
        rows.append({'o': o, 'fc': np.prod(1 + mr) ** 0.1 - 1, 'rz': target.get(o, np.nan),
                     'payout_max': payout_path.max()})

    r = pd.DataFrame(rows).set_index('o')
    out = {}
    for wl, ws in [('1960', OOS), ('1985', pd.Timestamp('1985-01-01'))]:
        s = r[r.index >= ws].dropna(subset=['rz']); e = s['fc'] - s['rz']
        out[wl] = (np.sqrt((e ** 2).mean()) * 100, e.mean() * 100, len(s))
    out['worst_payout_path_max'] = r['payout_max'].max()
    return out


print()
print("=" * 90)
print(f"6-VARIABLE VAR: raw log(D/E)  vs  capped at {CAP}")
print("=" * 90)
print(f"{'lags':<6}{'variant':<12}{'n60':>6}{'RMSE60':>10}{'bias60':>9}"
      f"{'n85':>6}{'RMSE85':>10}{'bias85':>9}{'worst payout fc':>18}")

for lags in [1, 2, 3, 6, 12, 18]:
    for label, col in [('raw', 'log_payout_raw'), ('capped', 'log_payout_cap')]:
        o = run(lags, col)
        print(f"{lags:<6}{label:<12}{o['1960'][2]:>6}{o['1960'][0]:>9.2f}%"
              f"{o['1960'][1]:>+8.2f}%{o['1985'][2]:>6}{o['1985'][0]:>9.2f}%"
              f"{o['1985'][1]:>+8.2f}%{o['worst_payout_path_max']:>17.2f}")


# ─────────────────────────────────────────────────────────────
# AIC / BIC on the capped six-variable system, fit ONCE on the full sample
# per lag order (information criteria are an in-sample fit-vs-parsimony
# tradeoff, evaluated at a single fit, not the expanding OOS loop above).
# ─────────────────────────────────────────────────────────────
print()
print("=" * 90)
print("AIC / BIC — capped 6-variable VAR, full-sample fit, by lag order")
print("(Lower is better; BIC penalizes extra parameters more heavily than AIC)")
print("=" * 90)

v_full = build_base_df('log_payout_cap')
var_cols = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
            'log_equity_vol', 'log_bond_yield_vol', 'log_payout']
v_full = v_full.dropna(subset=var_cols + ['cape_raw'])
train_full = v_full.loc[TRAIN_START:, var_cols].dropna()

print(f"{'lags':<6}{'n_obs':>8}{'k_params/eqn':>14}{'AIC':>12}{'BIC':>12}{'HQIC':>12}")
ic_rows = []
for lags in [1, 2, 3, 6, 12, 18]:
    fitted = VAR(train_full).fit(maxlags=lags, ic=None, trend='c')
    k = 1 + lags * len(var_cols)   # intercept + lags*6 vars, per equation
    ic_rows.append((lags, fitted.aic, fitted.bic, fitted.hqic))
    print(f"{lags:<6}{fitted.nobs:>8}{k:>14}{fitted.aic:>12.3f}{fitted.bic:>12.3f}{fitted.hqic:>12.3f}")

best_aic = min(ic_rows, key=lambda r: r[1])
best_bic = min(ic_rows, key=lambda r: r[2])
print(f"\nBest by AIC:  lags={best_aic[0]} (AIC={best_aic[1]:.3f})")
print(f"Best by BIC:  lags={best_bic[0]} (BIC={best_bic[2]:.3f})")

# also let statsmodels' own built-in selector confirm, up to lag 18
sel = VAR(train_full).select_order(maxlags=18)
print("\nstatsmodels select_order() summary (trend='c'):")
print(sel.summary())
