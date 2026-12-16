"""
STEP 1 ACCURACY CHECK: is the VAR's forecasted CAPE path right?

For each origin we forecast the CAPE earnings-yield path 120m ahead, invert to a
CAPE path, and compare to the CAPE that ACTUALLY occurred over the next 10 years.
This isolates Step 1 (does the VAR forecast CAPE well?) from Step 2 (return math).

We report, per origin and in aggregate:
  - CAPE_now (start), CAPE forecast at +120m, CAPE actual at +120m
  - the implied %dPE return component (forecast vs actual) — this is what drives
    the return bias if Step 1 over-reverts.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

LAGS, HORIZON = 12, 120
OOS = pd.Timestamp('1960-01-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
v = pd.DataFrame({'date': df['date']})
v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
v['bond_yield']         = df['bond yield']
v['yoy_cpi']            = df['yoy_cpi_lag2']
v['log_equity_vol']     = np.log(df['price vol real'])
v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
v['cape_raw']           = df['CAPE_lag_adjusted']
vc = ['log_cape_yield', 'bond_yield', 'yoy_cpi', 'log_equity_vol', 'log_bond_yield_vol']
v = v.set_index('date').dropna(subset=vc + ['cape_raw'])

cape_actual = df.set_index('date')['CAPE_lag_adjusted']   # actual CAPE series


def forecast_cape_path(origin):
    tr = v.loc['1926-01-01':origin, vc].dropna()
    if len(tr) < LAGS + 20:
        return None
    f = VAR(tr).fit(maxlags=LAGS, ic=None, trend='c')
    fc = f.forecast(tr.values[-LAGS:], steps=HORIZON)
    ey = np.exp(fc[:, 0])
    return 1.0 / ey            # forecasted CAPE path (120 values)


# ── aggregate accuracy over all OOS origins that have a realized +120m CAPE ──
rows = []
for o in v.index[v.index >= OOS]:
    path = forecast_cape_path(o)
    if path is None:
        continue
    cape_now = float(v.loc[o, 'cape_raw'])
    target_date = o + pd.DateOffset(months=HORIZON)
    cape_act_end = cape_actual.get(target_date, np.nan)
    if pd.isna(cape_act_end):
        continue
    cape_fc_end = path[-1]
    # return contribution from valuation = (CAPE_end/CAPE_now)^(1/10)-1
    pe_ret_fc  = (cape_fc_end  / cape_now) ** 0.1 - 1
    pe_ret_act = (cape_act_end / cape_now) ** 0.1 - 1
    rows.append({'origin': o, 'cape_now': cape_now,
                 'cape_fc_end': cape_fc_end, 'cape_act_end': cape_act_end,
                 'pe_ret_fc': pe_ret_fc, 'pe_ret_act': pe_ret_act})

r = pd.DataFrame(rows).set_index('origin')

print("=" * 78)
print("STEP 1: forecasted CAPE @ +120m  vs  ACTUAL CAPE @ +120m")
print("=" * 78)
for ws, wl in [(OOS, 'since 1960'), (pd.Timestamp('1985-01-01'), 'since 1985')]:
    s = r[r.index >= ws]
    cape_err = s['cape_fc_end'] - s['cape_act_end']
    pe_err = (s['pe_ret_fc'] - s['pe_ret_act']) * 100
    print(f"\n[{wl}]  n={len(s)}")
    print(f"  CAPE forecast end : mean {s['cape_fc_end'].mean():5.1f}")
    print(f"  CAPE actual  end : mean {s['cape_act_end'].mean():5.1f}")
    print(f"  CAPE error (fc-act): mean {cape_err.mean():+5.1f}  RMSE {np.sqrt((cape_err**2).mean()):4.1f}")
    print(f"  valuation-return component %dPE (annualized):")
    print(f"     forecast mean {s['pe_ret_fc'].mean()*100:+5.2f}%   actual mean {s['pe_ret_act'].mean()*100:+5.2f}%")
    print(f"     %dPE error (fc-act): mean {pe_err.mean():+5.2f}pp  <- drives return bias")

print("\n" + "=" * 78)
print("SPOT CHECK — individual origins (CAPE now -> forecast end / actual end):")
print("=" * 78)
for d in ['1965-01-01', '1980-01-01', '1990-01-01', '1995-01-01',
          '2000-01-01', '2005-01-01', '2010-01-01']:
    ts = pd.Timestamp(d)
    if ts in r.index:
        x = r.loc[ts]
        print(f"  {d}: now {x['cape_now']:5.1f}  ->  fc {x['cape_fc_end']:5.1f}  "
              f"actual {x['cape_act_end']:5.1f}   "
              f"%dPE fc {x['pe_ret_fc']*100:+5.1f}% vs act {x['pe_ret_act']*100:+5.1f}%")

# How fast does the forecast revert? compare 12m, 60m, 120m points for one origin.
print("\n" + "=" * 78)
print("REVERSION SPEED — forecast CAPE path at a high-valuation origin (2000-01):")
print("=" * 78)
p = forecast_cape_path(pd.Timestamp('2000-01-01'))
if p is not None:
    now = float(v.loc[pd.Timestamp('2000-01-01'), 'cape_raw'])
    print(f"  start={now:.1f}  +12m={p[11]:.1f}  +60m={p[59]:.1f}  +120m={p[119]:.1f}")
    print(f"  actual CAPE in 2010-01: {cape_actual.get(pd.Timestamp('2010-01-01'), np.nan):.1f}")
