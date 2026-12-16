"""
STEP 2 CORRECTNESS AUDIT — trace the earnings-growth and dividend-yield terms
against hand-computed benchmarks to find any construction bug before concluding
the bias is structural.

Checks:
  1. earnings_lag6 series sanity: gaps, interpolation flags, per-share level,
     realized nominal growth over the full sample vs what expanding egrow yields.
  2. at 3 sample origins, print the actual g, dividend term, valuation term, and
     compare the SUM-OF-PARTS annualized return to a DIRECT recomputation.
  3. dividend-yield term: compare forecast avg dividend yield vs realized avg
     dividend yield (D/P) from Shiller data — is the dividend contribution
     systematically too low?
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

CAP=0.5; HORIZON=120
df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')

# ── 1. earnings series sanity ──
print("="*80); print("1. EARNINGS SERIES SANITY (earnings_lag6, nominal)"); print("="*80)
e = c['earnings_lag6'].dropna()
print(f"  span: {e.index.min().date()} .. {e.index.max().date()}  n={len(e)}")
print(f"  first={e.iloc[0]:.3f}  last={e.iloc[-1]:.3f}")
full_g = (e.iloc[-1]/e.iloc[0])**(1/((len(e)-1)/12))-1
print(f"  full-sample annualized nominal growth = {full_g*100:.2f}%/yr")
if 'earnings_interpolated' in c.columns:
    interp = c['earnings_interpolated'].reindex(e.index).fillna(0)
    print(f"  interpolated months flagged: {int((interp!=0).sum())} / {len(e)}")
# realized 10yr-ahead nominal earnings growth, averaged over 1985+ origins
e_fwd = e.shift(-HORIZON)
gg = ((e_fwd/e)**(1/10)-1).dropna()
gg85 = gg[gg.index>=pd.Timestamp('1985-01-01')]
print(f"  realized 10yr-fwd nominal earnings growth: mean since 1960={gg[gg.index>=pd.Timestamp('1960-01-01')].mean()*100:.2f}%  "
      f"since 1985={gg85.mean()*100:.2f}%")

# ── expanding growth as our model computes it, at 1985+ origins ──
def egrow_exp(s):
    s=s.dropna()
    return 0.045 if len(s)<24 else (s.iloc[-1]/s.iloc[0])**(12/(len(s)-1))-1
g_model = pd.Series({o: egrow_exp(e.loc[:o]) for o in e.index[(e.index>=pd.Timestamp('1960-01-01'))]})
print(f"  MODEL expanding-window growth estimate: mean since 1960={g_model.mean()*100:.2f}%  "
      f"since 1985={g_model[g_model.index>=pd.Timestamp('1985-01-01')].mean()*100:.2f}%")
print(f"  => growth GAP (realized - model), since 1985 = "
      f"{(gg85.mean()-g_model[g_model.index>=pd.Timestamp('1985-01-01')].mean())*100:+.2f}pp")

# ── 3. dividend-yield term audit ──
print("\n"+"="*80); print("3. DIVIDEND-YIELD TERM: forecast vs realized D/P"); print("="*80)
dp_realized = (c['dividend']/c['sp500_price']).dropna()   # actual dividend yield D/P
dp85 = dp_realized[dp_realized.index>=pd.Timestamp('1985-01-01')]
print(f"  realized dividend yield D/P: mean since 1960={dp_realized[dp_realized.index>=pd.Timestamp('1960-01-01')].mean()*100:.2f}%  "
      f"since 1985={dp85.mean()*100:.2f}%")
# our model's dividend term = earnings_yield * payout / 12 (annualized ~ ey*payout)
# ey ~ 1/CAPE, payout ~ capped D/E. ey*payout = (1/CAPE)*(D/E) = D/(CAPE*E). Hmm:
# note our payout uses div_payout = D/E (trailing). ey*payout = (E/P_cape)*(D/E)=D/P_cape.
ey_now = 1.0/df.set_index('date')['CAPE_lag_adjusted']
payout = np.exp(np.log(df.set_index('date')['div_payout']).clip(upper=CAP))
model_dp = (ey_now*payout).dropna()
mdp85 = model_dp[model_dp.index>=pd.Timestamp('1985-01-01')]
print(f"  MODEL dividend term (ey*payout): mean since 1960={model_dp[model_dp.index>=pd.Timestamp('1960-01-01')].mean()*100:.2f}%  "
      f"since 1985={mdp85.mean()*100:.2f}%")
print(f"  => dividend GAP (realized D/P - model), since 1985 = {(dp85.mean()-mdp85.mean())*100:+.2f}pp")
print("\n  NOTE: ey*payout = (1/CAPE)*(D/E) = D/(CAPE_earnings). CAPE uses 10yr-avg")
print("  earnings but D/P uses CURRENT price+dividend, so a level mismatch here is")
print("  a candidate bug: the dividend term may be scaled by smoothed not current E.")
