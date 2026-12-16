"""
Plot the payout ratio (D/E, trailing 12m) over its full history, in both raw
level and log form. Shows the recurring earnings-trough spikes (1920s, 1930s,
2008-09) that make trailing-12m D/E a poorly-behaved VAR input near earnings
collapses, independent of what caused each collapse.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout'] = np.log(df['div_payout'])

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

axes[0].plot(df['date'], df['div_payout'], color='steelblue', lw=0.8)
axes[0].axhline(df['div_payout'].mean(), color='black', ls='--', lw=0.8, label='historical mean')
axes[0].set_title('Payout ratio (D/E, trailing 12m) — raw level')
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(df['date'], df['log_payout'], color='crimson', lw=0.8)
axes[1].axhline(df['log_payout'].mean(), color='black', ls='--', lw=0.8, label='historical mean')
axes[1].set_title('log(D/E) — current VAR input')
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

fig.suptitle('Payout ratio: level vs log, full sample (1871-present)')
fig.tight_layout()
fig.savefig('payout_history.png', dpi=130)

print("Saved payout_history.png")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(df['div_payout'].describe())
print()
print(df['log_payout'].describe())
