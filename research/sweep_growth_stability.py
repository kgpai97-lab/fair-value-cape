"""
Growth-assumption stability sweep (one criterion, no model RMSE).

Goal: find the trailing moving-average window for NOMINAL earnings growth whose
per-origin growth ESTIMATE is most stable over time (lowest std across origins).
We want a growth assumption that averages across more than one business cycle,
so we only look at windows long enough to span multiple cycles and pick the one
with the flattest / lowest-dispersion growth series.

Definition of the growth estimate at each origin, for window W years:
    g_nom(origin, W) = CAGR of nominal 'earnings' over the trailing W years,
                       using an OLS log-slope (endpoint-robust) so a single
                       Depression/GFC month at the window edge can't swing it.

Everything is origin-available (only earnings up to 'origin' is used).
"""

import pandas as pd
import numpy as np

df = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)

# Nominal earnings (Shiller reports as-reported nominal S&P earnings).
e = df.set_index('date')['earnings'].dropna()
e = e[e > 0]
loge = np.log(e)

OOS_START = pd.Timestamp('1960-01-01')

import sys
SCOPE = sys.argv[1] if len(sys.argv) > 1 else 'oos'   # 'oos' or 'full'
if SCOPE == 'full':
    origins = e.index                                  # every origin with a full window
    print("[SCOPE = FULL time series]\n")
else:
    origins = e.index[e.index >= OOS_START]
    print("[SCOPE = OOS origins 1960+]\n")

WINDOWS = [10, 15, 20, 25, 30, 35, 40, 50]  # years; all span >1 business cycle


def cagr_ols(logseries):
    """Annualized growth from OLS slope of log(earnings) on time-in-years."""
    y = logseries.values
    if len(y) < 24:
        return np.nan
    t = np.arange(len(y)) / 12.0            # months -> years
    slope = np.polyfit(t, y, 1)[0]
    return np.exp(slope) - 1.0              # annualized growth (decimal)


def cagr_endpoint(logseries):
    """Classic first/last-point CAGR, for comparison."""
    y = logseries
    if len(y) < 24:
        return np.nan
    n_years = (len(y) - 1) / 12.0
    return np.exp((y.iloc[-1] - y.iloc[0]) / n_years) - 1.0


def growth_series(window_years, estimator):
    n = int(round(window_years * 12))
    out = {}
    for origin in origins:
        sub = loge.loc[:origin].iloc[-n:]
        if len(sub) < n * 0.9:             # need a mostly-full window
            continue
        out[origin] = estimator(sub)
    return pd.Series(out).dropna()


print("=" * 74)
print("NOMINAL earnings-growth stability across trailing windows (OLS log-slope)")
print("criterion: lowest std of the growth estimate across OOS origins (1960+)")
print("=" * 74)
print(f"{'window':>7}{'n_orig':>8}{'mean g':>10}{'std g':>10}{'min':>9}{'max':>9}{'range':>9}")

results = {}
for W in WINDOWS:
    gs = growth_series(W, cagr_ols)
    results[W] = gs
    print(f"{W:>5}yr{len(gs):>8}{gs.mean()*100:>9.2f}%{gs.std()*100:>9.2f}%"
          f"{gs.min()*100:>8.2f}%{gs.max()*100:>8.2f}%{(gs.max()-gs.min())*100:>8.2f}%")

best = min(results, key=lambda W: results[W].std())
print("-" * 74)
print(f"MOST STABLE window (lowest std): {best}yr  "
      f"(std {results[best].std()*100:.2f}%, mean g {results[best].mean()*100:.2f}%)")

# ── The criterion we actually want ─────────────────────────────────────────
# Flat over business cycles (suppress high-freq, <~8yr) but still responsive to
# long-term regimes (preserve low-freq, >~15yr). Decompose each window's growth
# series with centered moving-average smoothers and score the ratio.
CYCLE_YRS, REGIME_YRS = 8, 15

def decompose(g):
    g = g.sort_index()
    regime = g.rolling(REGIME_YRS * 12, center=True, min_periods=REGIME_YRS * 6).mean()
    # cyclical = what a cycle-length smoother leaves behind after removing regime
    smooth_cyc = g.rolling(CYCLE_YRS * 12, center=True, min_periods=CYCLE_YRS * 6).mean()
    cyclical = (smooth_cyc - regime).dropna()   # sub-regime, cycle-band movement
    residual = (g - smooth_cyc).dropna()        # high-freq noise below cycle band
    reg_var = regime.dropna().std()             # regime signal we WANT preserved
    cyc_noise = np.sqrt(cyclical.var() + residual.var())  # noise we WANT gone
    return reg_var, cyc_noise

print("\n" + "=" * 74)
print("CRITERION: flat over business cycles, responsive to long-term regimes")
print(f"(cycle band <{CYCLE_YRS}yr suppressed; regime band >{REGIME_YRS}yr preserved)")
print("=" * 74)
print(f"{'window':>7}{'regime std':>13}{'cycle noise':>14}{'signal/noise':>15}")
snr = {}
for W in WINDOWS:
    reg_var, cyc_noise = decompose(results[W])
    ratio = reg_var / cyc_noise if cyc_noise > 0 else np.nan
    snr[W] = ratio
    print(f"{W:>5}yr{reg_var*100:>11.2f}%{cyc_noise*100:>12.2f}%{ratio:>14.2f}")

best_snr = max((w for w in WINDOWS if np.isfinite(snr[w])), key=lambda w: snr[w])
print("-" * 74)
print(f"BEST signal-to-noise (flat over cycles, keeps regime shifts): {best_snr}yr "
      f"(ratio {snr[best_snr]:.2f})")

# Show the regime shifts the winner actually registers (decade-mean growth).
gw = results[best_snr].sort_index()
print(f"\nRegime shifts the {best_snr}yr window registers (decade-mean nominal growth):")
for dec in range(1960, 2030, 10):
    seg = gw[(gw.index >= pd.Timestamp(f'{dec}-01-01')) &
             (gw.index < pd.Timestamp(f'{dec+10}-01-01'))]
    if len(seg):
        print(f"  {dec}s: {seg.mean()*100:5.2f}%   (within-decade std {seg.std()*100:.2f}%)")

# Cross-check with endpoint CAGR: does the winner survive a different estimator?
print("\nRobustness: endpoint (first/last) CAGR std for the same windows")
print(f"{'window':>7}{'std g (endpoint)':>20}")
for W in WINDOWS:
    gs = growth_series(W, cagr_endpoint)
    print(f"{W:>5}yr{gs.std()*100:>18.2f}%")
