"""
Plug a trailing 35yr nominal-earnings-growth MA into the FINAL model's Step 2,
replacing the current expanding+inflation-gross-up growth. Everything else
(Step-1 mean-targeted VAR(3), sum-of-parts Step 2) is identical to
fair_value_cape_final.ipynb. Report RMSE and bias vs the current assumption.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ── Locked model settings (from fair_value_cape_final) ──
LAGS, SHRINK, PAYOUT_CAP, HORIZON = 3, 1.0, 0.5, 120
TRAIN_START = pd.Timestamp('1926-01-01')
OOS_START   = pd.Timestamp('1960-01-01')
OOS_1985    = pd.Timestamp('1985-01-01')
EVAL_END   = pd.Timestamp('2006-12-01')
VAR_COLS = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
            'log_equity_vol', 'log_bond_yield_vol', 'log_payout']

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
shiller = pd.read_csv('constructed variables - Shiller_clean (1).csv',
                      parse_dates=['date']).set_index('date')

# ── forward 10y nominal total return target ──
px = shiller['sp500_price']; div_m = shiller['dividend'] / 12.0
monthly_tr = (px + div_m) / px.shift(1) - 1.0
def forward_annualized(m, h=HORIZON):
    out = pd.Series(index=m.index, dtype=float); val = m.values
    for i in range(len(val) - h):
        w = val[i + 1:i + 1 + h]
        if not np.isnan(w).any():
            out.iloc[i] = np.prod(1 + w) ** (12 / h) - 1
    return out
target_return = forward_annualized(monthly_tr)

# ── Step-1 variables ──
v = pd.DataFrame({'date': df['date']})
v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
v['bond_yield']         = df['bond yield']
v['yoy_cpi']            = df['yoy_cpi_lag2']
v['log_equity_vol']     = np.log(df['price vol real'])
v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
v['log_payout']         = np.log(df['div_payout']).clip(upper=PAYOUT_CAP)
v['cape_raw']           = df['CAPE_lag_adjusted']
v = v.set_index('date')
v['real_earn'] = shiller['real_earnings_lag6'].reindex(v.index)
v['exp_infl']  = df.set_index('date')['inflation_expectations'].reindex(v.index)
# nominal earnings (6-mo lag, origin-available) for the trailing MA
v['nom_earn']  = shiller['earnings_lag6'].reindex(v.index)
v = v.dropna(subset=VAR_COLS + ['cape_raw'])

# ── Step-1 mean-targeted VAR ──
def fit_targeted(values, mu, lags=LAGS, shrink=SHRINK):
    n, k = values.shape; dev = values - mu
    X = np.empty((n - lags, lags * k))
    for lag in range(lags):
        X[:, lag * k:(lag + 1) * k] = dev[lags - 1 - lag: n - 1 - lag]
    Y = dev[lags:]
    return np.linalg.lstsq(X, Y, rcond=None)[0] * shrink

def forecast_targeted(values, coefs, mu, steps, lags=LAGS):
    hist = list(values[-lags:]); out = []
    for _ in range(steps):
        lagged = np.asarray(hist[-lags:][::-1])
        pred = mu + (lagged - mu).ravel() @ coefs
        out.append(pred); hist.append(pred)
    return np.asarray(out)

# ── Step-2 growth assumptions ──
def growth_expanding(o):
    """Current model: expanding real earnings growth * (1 + expected inflation)."""
    s = v.loc[:o, 'real_earn'].dropna()
    g_real = 0.02 if len(s) < 24 else (s.iloc[-1] / s.iloc[0]) ** (12 / (len(s) - 1)) - 1
    pi = v.loc[:o, 'exp_infl'].dropna()
    pi_e = float(pi.iloc[-1]) if pi.size else 0.02
    return (1 + g_real) * (1 + pi_e) - 1

def make_growth_ma(window_years):
    """Trailing W-year nominal earnings growth via OLS log-slope (endpoint-robust)."""
    n = int(round(window_years * 12))
    def g(o):
        s = v.loc[:o, 'nom_earn'].dropna()
        s = s[s > 0].iloc[-n:]
        if len(s) < 24:
            return 0.04
        t = np.arange(len(s)) / 12.0
        slope = np.polyfit(t, np.log(s.values), 1)[0]
        return np.exp(slope) - 1.0
    return g

def impute_return(cape_now, ey_path, payout_path, g_annual):
    g_m = (1 + g_annual) ** (1 / 12) - 1
    pe_path = np.concatenate([[cape_now], 1.0 / ey_path])
    monthly = np.empty(HORIZON)
    for t in range(HORIZON):
        pct_pe = (pe_path[t + 1] - pe_path[t]) / pe_path[t]
        monthly[t] = pct_pe + g_m + ey_path[t] * payout_path[t] / 12
    return np.prod(1 + monthly) ** (12 / HORIZON) - 1

def run(growth_fn):
    rows = []
    for o in v.index[(v.index >= OOS_START) & (v.index <= EVAL_END)]:
        train = v.loc[TRAIN_START:o, VAR_COLS].dropna()
        if len(train) < LAGS + 20:
            continue
        vals = train.values; mu = vals.mean(axis=0)
        coefs = fit_targeted(vals, mu)
        fc = forecast_targeted(vals, coefs, mu, HORIZON)
        ey_path = np.exp(fc[:, 0])
        payout_path = np.exp(fc[:, VAR_COLS.index('log_payout')])
        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g = growth_fn(o)
        fr = impute_return(float(cn), ey_path, payout_path, g)
        rows.append({'origin': o, 'forecast': fr,
                     'actual': target_return.get(o, np.nan), 'growth': g})
    return pd.DataFrame(rows).set_index('origin')

def score(r, label):
    print(f"\n{label}")
    print(f"  mean growth assumption: {r['growth'].mean()*100:.2f}% "
          f"(range {r['growth'].min()*100:.2f}–{r['growth'].max()*100:.2f}%)")
    for wl, ws in [('since 1960', OOS_START), ('since 1985', OOS_1985)]:
        s = r[r.index >= ws].dropna(subset=['actual'])
        err = s['forecast'] - s['actual']
        rmse = np.sqrt((err ** 2).mean()) * 100
        bias = err.mean() * 100
        print(f"  {wl}: RMSE {rmse:5.2f}%   bias {bias:+5.2f}%   (n={len(s)})")

def metrics(r):
    o = {}
    for wl, ws in [('60', OOS_START), ('85', OOS_1985)]:
        s = r[r.index >= ws].dropna(subset=['actual'])
        err = s['forecast'] - s['actual']
        o[wl] = (np.sqrt((err ** 2).mean()) * 100, err.mean() * 100)
    return o

print("=" * 78)
print("Trailing MA window sweep (20-50yr) through the full model")
print("Step-1 VAR(3) mean-targeted + sum-of-parts held identical; only Step-2 growth")
print("=" * 78)

rc = metrics(run(growth_expanding))
print(f"{'window':>10}{'mean g':>9}{'RMSE60':>9}{'bias60':>9}{'RMSE85':>9}{'bias85':>9}")
print(f"{'expanding':>10}{'':>9}{rc['60'][0]:>8.2f}%{rc['60'][1]:>+8.2f}%"
      f"{rc['85'][0]:>8.2f}%{rc['85'][1]:>+8.2f}%")
print("-" * 78)
for W in [20, 25, 30, 35, 40, 45, 50]:
    r = run(make_growth_ma(W))
    m = metrics(r)
    print(f"{str(W)+'yr':>10}{r['growth'].mean()*100:>8.2f}%"
          f"{m['60'][0]:>8.2f}%{m['60'][1]:>+8.2f}%{m['85'][0]:>8.2f}%{m['85'][1]:>+8.2f}%")
