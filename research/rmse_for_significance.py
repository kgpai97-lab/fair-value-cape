"""
What model RMSE would be needed to reach 99% significance (p<0.01) vs the
historical-average benchmark, under the CORRECT overlap HAC (bw=119) + HLN?

Method: take the model's actual forecast errors and shrink them toward zero by a
factor s in [0,1]:  fc_s = actual + s*(fc - actual).  s=1 is today's model, s=0 is
a perfect forecast. This traces a realistic path (keeps the error autocorrelation
structure) of RMSE -> p. We report the RMSE at which p first crosses 0.01, and for
context the naive-iid (bw=0) threshold too.
"""
import numpy as np, pandas as pd
from scipy import stats
import importlib.util, sys

spec = importlib.util.spec_from_file_location("dm", "diebold_mariano_test.py")
dm = importlib.util.module_from_spec(spec); sys.modules["dm"] = dm
spec.loader.exec_module(dm)

def p_at_scale(s_frac, sample, bw):
    fc_s = sample['rz'] + s_frac * (sample['fc'] - sample['rz'])
    loss_m = ((fc_s - sample['rz']) ** 2).values
    loss_b = ((sample['hist_avg'] - sample['rz']) ** 2).values
    d = loss_m - loss_b; n = len(d)
    if bw > 0:
        lrv, dbar, _ = dm.newey_west_lrv(d, bw)
    else:
        dbar = d.mean(); lrv = ((d - dbar) @ (d - dbar)) / n
    if lrv <= 0:
        lrv = ((d - d.mean()) @ (d - d.mean())) / n
    h = dm.HORIZON
    stat = dbar / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= hln
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    rmse = np.sqrt(loss_m.mean()) * 100
    return rmse, p, stat

r6 = dm.build_forecasts(dm.SIX)

print("=" * 78)
print("RMSE required for 99% significance (p<0.01) vs historical-average benchmark")
print("Shrinking model errors toward perfect; RMSE at the p=0.01 crossing.")
print("=" * 78)

for wlabel, ws in [('since 1960', dm.OOS), ('since 1985', dm.OOS85)]:
    s = r6[r6.index >= ws].dropna(subset=['rz'])
    bench_rmse = np.sqrt((((s['hist_avg'] - s['rz']) ** 2)).mean()) * 100
    cur_rmse, cur_p, _ = p_at_scale(1.0, s, 119)
    print(f"\n{wlabel}:  current model RMSE={cur_rmse:.2f}%  (p={cur_p:.3f}),  "
          f"benchmark RMSE={bench_rmse:.2f}%")
    for bw, tag in [(119, 'correct overlap HAC'), (0, 'naive iid')]:
        # scan s downward to find p=0.01 crossing
        grid = np.linspace(1.0, 0.0, 501)
        thresh = None
        for sf in grid:
            rmse, p, _ = p_at_scale(sf, s, bw)
            if p < 0.01:
                thresh = (rmse, p, sf)
                break
        if thresh:
            print(f"   {tag:<22}: need RMSE <= {thresh[0]:.2f}%  "
                  f"(reached at {thresh[2]*100:.0f}% of current error, p={thresh[1]:.3f})")
        else:
            print(f"   {tag:<22}: p<0.01 not reached even at perfect forecast")
