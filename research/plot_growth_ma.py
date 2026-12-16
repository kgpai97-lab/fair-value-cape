"""
Plot trailing moving-average NOMINAL earnings-growth estimates over time,
against 'actual' earnings growth, to see smoothing vs regime-tracking.

'Actual' growth is shown two ways:
  - trailing 1yr YoY growth  (noisy, true business-cycle signal)
  - trailing 5yr CAGR        (a milder reference)
MA estimates use the endpoint-robust OLS log-slope, same as the sweep.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)
shiller = df.set_index('date')

e = df.set_index('date')['earnings'].dropna()
e = e[e > 0]
loge = np.log(e)

# ── current model's expanding-window growth (reproduced from fair_value_cape_final) ──
# nominal g(origin) = (expanding REAL earnings growth 1871->origin) grossed up by
#                     origin's expected 10y inflation.
real_earn = shiller['real_earnings_lag6'].dropna()
vdf = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date'])
exp_infl = vdf.set_index('date')['inflation_expectations'].dropna()

def expanding_nominal_growth():
    out = {}
    for o in real_earn.index:
        s = real_earn.loc[:o].dropna()
        if len(s) < 24:
            continue
        g_real = (s.iloc[-1] / s.iloc[0]) ** (12 / (len(s) - 1)) - 1
        pi = exp_infl.loc[:o].dropna()
        if pi.empty:
            continue
        out[o] = (1 + g_real) * (1 + float(pi.iloc[-1])) - 1
    return pd.Series(out)

g_expanding = expanding_nominal_growth()

WINDOWS = [35]                         # trailing windows to draw (years)
PLOT_START = pd.Timestamp('1960-01-01')


def ols_growth(window_years):
    n = int(round(window_years * 12))
    out = {}
    for i in range(len(loge)):
        if i + 1 < n:
            continue
        sub = loge.iloc[i + 1 - n: i + 1]
        t = np.arange(len(sub)) / 12.0
        slope = np.polyfit(t, sub.values, 1)[0]
        out[loge.index[i]] = np.exp(slope) - 1.0
    return pd.Series(out)


# Actual growth references
yoy = (e / e.shift(12) - 1.0).dropna()                       # 1yr YoY
cagr5 = (np.exp((loge - loge.shift(60)) / 5.0) - 1.0).dropna()  # trailing 5yr

fig, ax = plt.subplots(figsize=(13, 6.5))

# actual, noisy
ax.plot(yoy.index, yoy * 100, color='0.75', lw=0.8,
        label='Actual (trailing 1yr YoY)')
ax.plot(cagr5.index, cagr5 * 100, color='0.45', lw=1.1,
        label='Actual (trailing 5yr CAGR)')

colors = {35: '#d1495b'}
for W in WINDOWS:
    g = ols_growth(W)
    ax.plot(g.index, g * 100, color=colors[W], lw=2.2, label=f'{W}yr MA (OLS slope)')

# current model's expanding-window growth
ax.plot(g_expanding.index, g_expanding * 100, color='#e8a33d', lw=2.4,
        label='Current model: expanding + inflation gross-up')

ax.axhline(0, color='k', lw=0.6)
ax.set_xlim(PLOT_START, e.index.max())
ax.set_ylim(-15, 20)
ax.set_ylabel('Nominal earnings growth (%/yr)')
ax.set_title('Trailing moving-average earnings-growth estimates vs actual growth')
ax.legend(loc='upper right', fontsize=9, ncol=2)
ax.grid(True, alpha=0.25)
fig.tight_layout()

out = 'growth_ma_vs_actual.png'
fig.savefig(out, dpi=140)
print(f'saved {out}')

# quick numeric anchor: latest values
print('\nLatest estimates:')
for W in WINDOWS:
    g = ols_growth(W)
    print(f'  {W}yr MA: {g.iloc[-1]*100:.2f}%')
print(f'  1yr YoY: {yoy.iloc[-1]*100:.2f}%   5yr CAGR: {cagr5.iloc[-1]*100:.2f}%')
