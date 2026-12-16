import numpy as np

# Suppose annual earnings growth is 4.5%/yr (typical nominal, expanding window)
g_annual = 0.045

ours_monthly   = g_annual / 12                    # what six_variable_var.py uses
correct_monthly = (1 + g_annual) ** (1/12) - 1    # true monthly compound rate

print(f"annual growth g            = {g_annual:.5f}")
print(f"ours (g/12)                = {ours_monthly:.6f}")
print(f"correct (1+g)^(1/12)-1     = {correct_monthly:.6f}")
print(f"per-month difference       = {(ours_monthly-correct_monthly)*1e4:.2f} bp")

# compounded over 120 months, annualized -> contribution to the 10yr return
ours_10yr    = (1 + ours_monthly)   ** 120 ** 1  # placeholder
ours_ann     = (1 + ours_monthly)   ** 12 - 1
correct_ann  = (1 + correct_monthly)** 12 - 1
print(f"\nannualized earnings-growth CONTRIBUTION to return:")
print(f"  ours   -> {ours_ann*100:.4f}%/yr")
print(f"  correct-> {correct_ann*100:.4f}%/yr")
print(f"  gap    -> {(ours_ann-correct_ann)*100:+.4f} pp/yr")
print("\n(g/12 OVERstates monthly growth, so ours should be biased UP on growth,")
print(" i.e. this bug alone makes forecasts too HIGH — opposite of our -5.6% bias.)")

# The bigger question: is the growth being computed on the right series & horizon?
# Branch B: monthly rate over EXACTLY `years*12`+1 obs, exponent 1/months.
# Ours (trailing30): last 360 obs, exponent 12/(len-1) -> annual, then /12.
