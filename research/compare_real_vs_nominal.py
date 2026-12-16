"""
REAL route vs NOMINAL route, scored on consistent targets.

The Step-1 VAR forecast of the CAPE earnings-yield path is BASIS-FREE (CAPE is
a ratio; CPI deflators cancel). Real vs nominal is decided entirely by the
earnings-growth term in Step 2's sum-of-parts:

    r = %dPE  +  g  +  payout * earnings_yield     (monthly, summed over 120m)

  REAL route   : g = real earnings growth     -> score vs real stock total return
  NOMINAL route: g = nominal earnings growth  -> score vs nominal stock total return

Targets (both forward 10-yr annualized, stamped at origin t):
  REAL   : stock_real_return column  (real TOTAL stock return, NOT realized_return,
           which the audit showed = stock_real_return - bond_real_return)
  NOMINAL: reconstructed forward nominal total return from price + dividends.

Everything else fixed: mixed / price_real / VAR(12) / expanding window from 1926
/ OOS from 1960 / latest payout ratio.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

LAGS, HORIZON = 12, 120
OOS = pd.Timestamp('1960-01-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')

# ── Targets ──
# Nominal: forward 10-yr annualized nominal total return (reinvest monthly div).
px = c['sp500_price']; div_m = c['dividend'] / 12.0
mtr_nom = (px + div_m) / px.shift(1) - 1.0
def fwd(m, h=HORIZON):
    o = pd.Series(index=m.index, dtype=float); v = m.values
    for i in range(len(v) - h):
        w = v[i + 1:i + 1 + h]
        if not np.isnan(w).any():
            o.iloc[i] = np.prod(1 + w) ** 0.1 - 1
    return o
target_nom = fwd(mtr_nom)
# Real: use the data file's real TOTAL stock return column (already forward 10yr).
target_real = df.set_index('date')['stock_real_return']

# ── Earnings-growth inputs ──
nom_earn = c['earnings']          # nominal EPS
real_earn = c['real_earnings']    # real EPS

# ── VAR dataset (basis-free Step 1) ──
v = pd.DataFrame({'date': df['date']})
v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
v['bond_yield']         = df['bond yield']
v['yoy_cpi']            = df['yoy_cpi_lag2']
v['log_equity_vol']     = np.log(df['price vol real'])
v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
v['cape_raw']           = df['CAPE_lag_adjusted']
v['payout']             = df['div_payout']
vc = ['log_cape_yield', 'bond_yield', 'yoy_cpi', 'log_equity_vol', 'log_bond_yield_vol']
v = v.set_index('date')
v['nom_earn'] = nom_earn.reindex(v.index)
v['real_earn'] = real_earn.reindex(v.index)
v = v.dropna(subset=vc + ['cape_raw'])

def egrow(s):
    s = s.dropna()
    return 0.04 if len(s) < 24 else (s.iloc[-1] / s.iloc[0]) ** (12 / (len(s) - 1)) - 1
def lpay(s):
    s = s.dropna(); return float(s.iloc[-1]) if len(s) else 0.5

def run():
    rows = []
    for o in v.index[v.index >= OOS]:
        tr = v.loc['1926-01-01':o, vc].dropna()
        if len(tr) < LAGS + 20:
            continue
        try:
            f = VAR(tr).fit(maxlags=LAGS, ic=None, trend='c')
        except Exception:
            continue
        fc = f.forecast(tr.values[-LAGS:], steps=HORIZON)
        ey = np.exp(fc[:, 0]); pe = 1 / ey
        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g_nom = egrow(v.loc[:o, 'nom_earn'])
        g_real = egrow(v.loc[:o, 'real_earn'])
        pay = lpay(v.loc[:o, 'payout'])
        pf = np.concatenate([[float(cn)], pe])
        mr_nom = np.empty(HORIZON); mr_real = np.empty(HORIZON)
        for t in range(HORIZON):
            base = (pf[t + 1] - pf[t]) / pf[t] + ey[t] * pay / 12
            mr_nom[t]  = base + g_nom / 12
            mr_real[t] = base + g_real / 12
        rows.append({'o': o,
                     'fc_nom':  np.prod(1 + mr_nom) ** 0.1 - 1,
                     'fc_real': np.prod(1 + mr_real) ** 0.1 - 1,
                     'rz_nom':  target_nom.get(o, np.nan),
                     'rz_real': target_real.get(o, np.nan)})
    return pd.DataFrame(rows).set_index('o')

r = run()

def score(fc, rz, start):
    s = r[r.index >= start].dropna(subset=[fc, rz])
    e = s[fc] - s[rz]
    return np.sqrt((e ** 2).mean()) * 100, e.mean() * 100, len(s)

print("=" * 72)
print("REAL vs NOMINAL routes (consistent forecast/target pairing)")
print("=" * 72)
print(f"{'route':<10}{'window':<13}{'n':>5}{'RMSE':>9}{'bias':>9}")
for label, fc, rz in [('NOMINAL', 'fc_nom', 'rz_nom'), ('REAL', 'fc_real', 'rz_real')]:
    for wl, ws in [('since 1960', OOS), ('since 1985', pd.Timestamp('1985-01-01'))]:
        rmse, bias, n = score(fc, rz, ws)
        print(f"{label:<10}{wl:<13}{n:>5}{rmse:>8.2f}%{bias:>+8.2f}%")
print("-" * 72)
print("Davis et al. (2018) two-step VAR (nominal): ~3.2% since 1960, ~4.1% since 1985")
print(f"\nTarget means (since 1985):  nominal={r[r.index>='1985']['rz_nom'].mean()*100:.2f}%  "
      f"real={r[r.index>='1985']['rz_real'].mean()*100:.2f}%")
print(f"Forecast means (since 1985): nominal={r[r.index>='1985']['fc_nom'].mean()*100:.2f}%  "
      f"real={r[r.index>='1985']['fc_real'].mean()*100:.2f}%")
