"""
Clark-West (2007) test — the appropriate test for a NESTED benchmark.

Benchmark (historical mean) is nested in the VAR (all predictive coefs = 0), so
DM is biased against the larger model. CW adjusts the loss differential to remove
the penalty for the larger model's estimation noise:

    f_t = (bench_err)^2 - (model_err)^2 + (bench_fc - model_fc)^2

then regress f_t on a constant and t-test mean(f) > 0 (ONE-SIDED).
H0: benchmark adequate.  H1: VAR adds predictive value.

Same overlap HAC (Newey-West bw=119) on f_t, since the 10-yr overlap remains.
CW is asymptotically standard-normal (not t); we report the normal p-value, and
also an HLN-scaled version for a conservative small-sample cross-check.
"""
import numpy as np, pandas as pd
from scipy import stats
import importlib.util, sys

spec = importlib.util.spec_from_file_location("dm", "diebold_mariano_test.py")
dm = importlib.util.module_from_spec(spec); sys.modules["dm"] = dm
spec.loader.exec_module(dm)

H = dm.HORIZON; BW = H - 1

def clark_west(sample):
    rz = sample['rz'].values
    fc = sample['fc'].values          # model forecast
    hb = sample['hist_avg'].values    # benchmark forecast
    bench_err2 = (hb - rz) ** 2
    model_err2 = (fc - rz) ** 2
    adj        = (hb - fc) ** 2
    f = bench_err2 - model_err2 + adj
    lrv, fbar, n = dm.newey_west_lrv(f, BW)
    if lrv <= 0:
        lrv = ((f - fbar) @ (f - fbar)) / n
    stat = fbar / np.sqrt(lrv / n)
    p_one = 1 - stats.norm.cdf(stat)              # one-sided (large positive = model helps)
    # conservative HLN small-sample cross-check (scale + t(n-1), one-sided)
    hln = np.sqrt((n + 1 - 2 * H + H * (H - 1) / n) / n)
    stat_h = stat * hln
    p_one_hln = 1 - stats.t.cdf(stat_h, df=n - 1)
    return n, stat, p_one, stat_h, p_one_hln

r6 = dm.build_forecasts(dm.SIX)
r5 = dm.build_forecasts(dm.FIVE)

def line(tag, s):
    n, stat, p, stat_h, p_h = clark_west(s)
    sig = 'SIGNIFICANT' if p < 0.05 else 'not sig'
    sig99 = ' (99%)' if p < 0.01 else ''
    print(f"  {tag:<26} n={n:<4} CW={stat:+6.2f}  p(1-sided)={p:6.3f}  [{sig}{sig99}]"
          f"   | HLN: CW={stat_h:+6.2f} p={p_h:6.3f}")

print("=" * 90)
print("CLARK-WEST TEST (one-sided, overlap HAC bw=119) — current 6-var model vs")
print("historical-average benchmark.  H1: the VAR adds predictive value.")
print("=" * 90)
for wlabel, ws in [('since 1960', dm.OOS), ('since 1985', dm.OOS85)]:
    print(f"\n{wlabel}:")
    line('6-var VAR(3) vs bench', r6[r6.index >= ws].dropna(subset=['rz']))
    line('5-var VAR(3) vs bench (ctx)', r5[r5.index >= ws].dropna(subset=['rz']))

print("\n" + "=" * 90)
print("For contrast, the DM two-sided p on the same model was:")
print("  since 1960: p=0.034 (95%)   since 1985: p=0.599 (not sig)")
print("CW credits the model for signal DM penalizes under nesting; it is the")
print("correct test here and is one-sided by construction.")
