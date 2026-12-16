"""
AUDIT: the realized 10-year return target used to score the VAR forecasts.

The forecast is a 10-year ANNUALIZED NOMINAL total return, made at origin t.
For the RMSE to be meaningful, `realized_return` must be the SAME thing:
the subsequent 10-yr annualized nominal total return, aligned to the correct
date. We test three things independently of the model:

  A. Dating / horizon  — is realized_return forward-looking (next 10 yrs) and,
     if so, stamped at the start month? Where does it end vs the price data?
  B. Nominal vs real   — does its level match a NOMINAL return, or a REAL one?
  C. Reconstruction    — rebuild the 10-yr annualized nominal total return from
     raw Shiller price + dividend + cpi and compare to the stored column.

All inputs already on disk; nothing external needed.
"""

import pandas as pd
import numpy as np

d = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).set_index('date')
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')

rr = d['realized_return']
HOR = 120

print("=" * 72)
print("A. DATING / HORIZON")
print("=" * 72)
print(f"realized_return : {rr.dropna().index.min().date()} -> {rr.dropna().index.max().date()}  (n={rr.notna().sum()})")
print(f"price data ends : {c['sp500_price'].dropna().index.max().date()}")
gap_years = (c['sp500_price'].dropna().index.max() - rr.dropna().index.max()).days / 365.25
print(f"gap from last realized to last price: {gap_years:.1f} years")
print("  -> ~10yr gap implies realized_return[t] = return over [t, t+120], stamped at START t.")

# ── C first (we need a reconstruction to test A & B) ──
# Build nominal total-return index from Shiller price + monthly dividend.
# Shiller D is the trailing-12m dividend; monthly cash = D/12. Reinvest monthly.
print("\n" + "=" * 72)
print("C. RECONSTRUCT 10-YR ANNUALIZED TOTAL RETURN FROM RAW SHILLER")
print("=" * 72)
px = c['sp500_price']
div_m = c['dividend'] / 12.0           # monthly dividend cash (D is annual trailing)
cpi = c['cpi']

# monthly nominal total return = (P_t + div_m_t) / P_{t-1} - 1
mtr_nom = (px + div_m) / px.shift(1) - 1.0
# real monthly total return: deflate by monthly CPI change
mtr_real = (1 + mtr_nom) / (cpi / cpi.shift(1)) - 1.0

def fwd_ann(mret, h=HOR):
    """10-yr annualized return starting at each month (forward window)."""
    out = pd.Series(index=mret.index, dtype=float)
    vals = mret.values
    for i in range(len(vals) - h):
        w = vals[i + 1:i + 1 + h]          # next h monthly returns
        if np.isnan(w).any():
            continue
        out.iloc[i] = np.prod(1 + w) ** (1.0 / 10.0) - 1.0
    return out

recon_nom = fwd_ann(mtr_nom)
recon_real = fwd_ann(mtr_real)

# Compare stored realized_return to each reconstruction (forward, stamped at start).
def compare(name, recon):
    idx = rr.dropna().index.intersection(recon.dropna().index)
    a, b = rr.reindex(idx), recon.reindex(idx)
    err = (a - b)
    corr = a.corr(b)
    print(f"  vs {name:18}: corr={corr:5.3f}  mean(stored-recon)={err.mean()*100:+5.2f}%  "
          f"MAE={err.abs().mean()*100:4.2f}%  n={len(idx)}")
    return corr, err.abs().mean()

print("Stored realized_return compared to forward 10-yr annualized reconstructions:")
cn, mn = compare("NOMINAL total ret", recon_nom)
cr, mr = compare("REAL total ret", recon_real)

print("\n" + "=" * 72)
print("B. NOMINAL vs REAL  (which does the stored column behave like?)")
print("=" * 72)
print(f"  stored realized_return mean = {rr.mean()*100:.2f}%")
print(f"  recon NOMINAL fwd 10yr mean = {recon_nom.reindex(rr.dropna().index).mean()*100:.2f}%")
print(f"  recon REAL    fwd 10yr mean = {recon_real.reindex(rr.dropna().index).mean()*100:.2f}%")
best = 'NOMINAL' if cn >= cr else 'REAL'
print(f"  -> stored column matches {best} reconstruction better "
      f"(corr nom={cn:.3f} vs real={cr:.3f}).")

# ── A: test alignment used in scoring. Our pipeline merges forecast at origin t
#    to realized at target=t+120. Equivalent to scoring forecast[t] vs
#    realized_return[t] IF realized is stamped at start t. Verify that the
#    stored value at t equals the forward window from t. ──
print("\n" + "=" * 72)
print("A2. IS realized_return STAMPED AT START t (forward) OR AT END t?")
print("=" * 72)
# If stamped at start: realized_return[t] ~ recon_nom[t]. Already tested in C.
# If stamped at end:    realized_return[t] ~ recon_nom[t-120].
idx = rr.dropna().index
shift_back = recon_nom.shift(HOR)   # value that WOULD sit at end-date if stamped at end
i2 = idx.intersection(shift_back.dropna().index)
corr_end = rr.reindex(i2).corr(shift_back.reindex(i2))
print(f"  corr(stored, forward-from-t)  = {cn:.3f}   <- start-stamped hypothesis")
print(f"  corr(stored, window ending-t) = {corr_end:.3f}   <- end-stamped hypothesis")
print(f"  -> realized_return is {'START-stamped (forward)' if cn>=corr_end else 'END-stamped'}.")
print("\n  Pipeline scores forecast[origin t] against realized at target=t+120.")
print("  That is correct ONLY if realized_return is END-stamped (value at t+120")
print("  represents the [t, t+120] return). If it is START-stamped, the merge")
print("  compares forecast[t] to the return over [t+120, t+240] -- a 10yr MISALIGN.")
