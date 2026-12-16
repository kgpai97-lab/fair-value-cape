"""
Lag-sweep diagnostic figure for the deck.

Shows WHY VAR(3) is chosen on diagnostics alone (NO RMSE on this figure):
  (left)  40yr reversion gap vs lag  -> explodes for lag>=7 (stability wall);
          gate passes only for lags 2..6, VAR(1) is near-unit-root
  (right) largest single-lag realyld->cape_ey coef vs lag -> grows past 1.0
          (big offsetting, sign-alternating terms = overparameterized channel)

Numbers hard-coded from lag_sweep_full.py output (reproduce with that script).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

lag   = np.arange(1, 13)
revgap= [0.01071,0.00028,0.00015,0.00284,0.00785,0.02232,0.05261,
         0.14910,0.34140,0.55354,0.99005,0.44956]
chanmax=[0.2435,0.9682,1.0410,0.9591,1.0873,1.1655,1.1336,
         1.0976,1.1042,1.1401,1.2028,1.2525]

plt.rcParams.update({'font.size': 11, 'axes.grid': True,
                     'grid.alpha': 0.3, 'figure.dpi': 130})
fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(12, 4.6))

# --- Left: reversion gap (bars) only — no RMSE ---
colors = ['#2ca02c' if g < 0.001 else '#d0d84a' if g < 0.01 else '#d62728'
          for g in revgap]
ax1.bar(lag, revgap, color=colors, alpha=0.85, label='40yr reversion gap')
ax1.axhline(0.001, color='#2ca02c', ls='--', lw=1)
ax1.set_yscale('log')
ax1.set_xlabel('VAR lag order')
ax1.set_ylabel('40yr reversion gap (log scale)')
ax1.set_title('Reversion gate vs. lag\n(gate passes only for lags 2–6)')
ax1.set_xticks(lag)
ax1.annotate('VAR(3)\nchosen', xy=(3, revgap[2]), xytext=(4.4, 0.004),
             arrowprops=dict(arrowstyle='->', color='black'), fontsize=10)
ax1.annotate('stability\nwall', xy=(9, revgap[8]), xytext=(8.4, 0.9),
             fontsize=9, color='#d62728')

# --- Right: channel cleanliness ---
bar2c = ['#2ca02c' if lag[i] == 1 else '#d62728' for i in range(12)]
ax3.bar(lag, chanmax, color=bar2c, alpha=0.85)
ax3.axhline(1.0, color='gray', ls=':', lw=1)
ax3.set_xlabel('VAR lag order')
ax3.set_ylabel('Largest single-lag |realyield → CAPE-yield| coef')
ax3.set_title('Fair-value channel cleanliness vs. lag\n(coefs >1 = big offsetting terms)')
ax3.set_xticks(lag)
ax3.text(6.5, 0.45, 'sign-alternating,\noverparameterized\nfor lag ≥ 5',
         fontsize=9, color='#d62728', ha='center')

fig.suptitle('Experiment: lag order is chosen on stability + channel cleanliness alone '
             '(no accuracy input)', fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig('lag_sweep_diagnostic.png', bbox_inches='tight')
print('wrote lag_sweep_diagnostic.png')
