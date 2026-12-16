"""
Current model under DM test with overlap HAC (Newey-West bw=119), comparing
WITHOUT vs WITH the Harvey-Leybourne-Newbold (HLN 1997) small-sample adjustment.

- No-HLN : raw HAC DM statistic, p from standard normal.
- HLN    : DM * sqrt((n+1-2h+h(h-1)/n)/n), p from Student-t(n-1).
Same HAC long-run variance in both; only the small-sample correction differs.
"""
import numpy as np, pandas as pd
from scipy import stats
import importlib.util, sys

spec = importlib.util.spec_from_file_location("dm", "diebold_mariano_test.py")
dm = importlib.util.module_from_spec(spec); sys.modules["dm"] = dm
spec.loader.exec_module(dm)

H = dm.HORIZON; BW = H - 1

def dm_variants(loss1, loss2):
    d = (np.asarray(loss1) - np.asarray(loss2)).astype(float)
    lrv, dbar, n = dm.newey_west_lrv(d, BW)
    if lrv <= 0:
        lrv = ((d - dbar) @ (d - dbar)) / n
    stat = dbar / np.sqrt(lrv / n)
    # without HLN: standard normal
    p_no = 2 * (1 - stats.norm.cdf(abs(stat)))
    # with HLN: scale + t(n-1)
    hln = np.sqrt((n + 1 - 2 * H + H * (H - 1) / n) / n)
    stat_h = stat * hln
    p_h = 2 * (1 - stats.t.cdf(abs(stat_h), df=n - 1))
    return n, stat, p_no, hln, stat_h, p_h

r6 = dm.build_forecasts(dm.SIX)

print("=" * 88)
print("CURRENT MODEL (6-var VAR(3)) vs historical-average benchmark")
print("DM with overlap HAC (Newey-West bw=119).  Squared-error loss.")
print("Negative DM => model better.  HLN scale factor shrinks the statistic toward 0.")
print("=" * 88)
print(f"{'window':<12}{'n':>5}{'DM(HAC)':>10}{'p no-HLN':>11}"
      f"{'HLN':>8}{'DM*HLN':>10}{'p w/HLN':>10}")
print("-" * 88)

for wlabel, ws in [('since 1960', dm.OOS), ('since 1985', dm.OOS85)]:
    s = r6[r6.index >= ws].dropna(subset=['rz'])
    loss_m = ((s['fc'] - s['rz']) ** 2).values
    loss_b = ((s['hist_avg'] - s['rz']) ** 2).values
    n, stat, p_no, hln, stat_h, p_h = dm_variants(loss_m, loss_b)
    print(f"{wlabel:<12}{n:>5}{stat:>+10.2f}{p_no:>11.3f}"
          f"{hln:>8.3f}{stat_h:>+10.2f}{p_h:>10.3f}")

print("-" * 88)
print("Note: HLN corrects DM's tendency to over-reject in small / heavily")
print("overlapping samples. It ALWAYS moves p toward less significant (|stat|")
print("shrinks by the HLN factor and the t-tail is fatter than the normal).")
