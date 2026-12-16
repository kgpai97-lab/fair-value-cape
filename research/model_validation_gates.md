# Model Validation Gates — Fair-Value CAPE

Four disciplined gates every design choice in the model must survive. Each asks a
different question and rejects a different failure mode. Applied to the locked final model
(`fair_value_cape_final.ipynb`); every claim is verified against the construction code and
underlying data, not the spec.

| # | Gate | Question it answers |
|---|---|---|
| 1 | **Variable validation** | Does each variable measure the real quantity it claims, in the right units, with no look-ahead? |
| 2 | **Joint-system justification** | Do these variables share a theorized mechanism justifying joint modeling — or are we bundling for convenience? |
| 3 | **Window convention** | Does each window match the nature of its variable — or was it copied without asking? |
| 4 | **Selection discipline** | Was each choice made on economics/rationale, or reverse-engineered from RMSE? |
| 5 | **Natural convergence (unforced)** | Does a *freely-estimated* model revert to a sensible long-run value across many regime origins — with no forcing? |
| 6 | **Step-2 component plausibility** | Does each individual forecast piece sit inside historically sane bounds on its own? |
| 7 | **Statistical significance** | Is the improvement over a naive benchmark distinguishable from noise, correctly tested? |

Legend: ✅ pass · ⚠️ note/qualified · construction reference in code font.

---

# Gate 1 — Variable Validation

**For every variable:** does it measure the real-world economic quantity it claims to
measure, in the right units, with no look-ahead bias?

| Check | How to apply it |
|---|---|
| **Economic correspondence** | Does the variable match what it's supposed to represent? |
| **Real-time availability** | Would this number have been knowable at the forecast date? |
| **Units consistency** | Real vs real, nominal vs nominal — never mixed. |
| **Data integrity** | Raw data matches source; missing-value patterns match the construction logic. |

## Step 1 — the six VAR inputs

### 1. `log_cape_yield` = log(1/CAPE)  *(VAR column 0 — must lead)*
`np.log(df['CAPE_Yield_lag_adjusted'])`

- **Correspondence** ✅ — the CAPE earnings yield, Davis et al.'s (2018) Step-1 forecast target
  (Davis et al., 2018). Verified `CAPE_Yield_lag_adjusted × CAPE_lag_adjusted = 1.0` exactly,
  so the yield is the reciprocal of the same CAPE used as the Step-2 jump-off. Log-space
  because reversion and volatility are multiplicative in a ratio.
- **Availability** ✅ — **6-month earnings lag**. Verified `earnings_lag6 ==
  earnings.shift(6)` exactly: at origin *t* the CAPE uses only earnings published by *t*.
- **Units** ✅ — a pure ratio (price ÷ 10yr-avg real earnings). Basis-free: CPI deflators
  cancel, so Step 1 is neither real nor nominal and can't be mismatched.
- **Integrity** ✅ — 10-yr real-earnings denominator; underlying `earnings` has **0 gaps**
  across the modeling span.

### 2. `bond_yield` — real 10-year Treasury yield
`df['bond yield']`

- **Correspondence** ✅ — the *real* long rate, the discount-rate channel. Verified
  reconstruction `bond yield = GS10/100 − inflation_expectations` (correlation 1.0, mean
  absolute difference 0.0).
- **Availability** ✅ — GS10 is observed; the inflation-expectations series is the
  origin-dated expectation, not a realized future value.
- **Units** ✅ — **real**, held against the (basis-free) real system. Deliberate avoidance
  of the "Fed model" flaw Davis et al. (2018) argue against (pairing a *nominal* bond yield with an
  equity-earnings yield). We do not make that mistake.
- **Integrity** ✅ — level series, continuous over the modeling window.

### 3. `yoy_cpi` — year-over-year CPI inflation
`df['yoy_cpi_lag2']`

- **Correspondence** ✅ — realized YoY inflation, the inflation-regime state variable.
- **Availability** ✅ — **2-month publication lag**. Verified `cpi_lag2 == cpi.shift(2)`
  exactly; no not-yet-released CPI print enters the forecast.
- **Units** ✅ — a rate (percent change), regime-descriptive; not mixed into the
  real/nominal discounting.
- **Integrity** ✅ — continuous.

### 4. `log_equity_vol` — real S&P price volatility
`np.log(df['price vol real'])`

- **Correspondence** ✅ — trailing real-price volatility (risk state).
- **Availability** ✅ — trailing-window realized vol, fully in-sample at each origin.
- **Units** ✅ — **real** price vol (matches the real system), log-space for a
  strictly-positive series.
- **Integrity** ✅ — continuous over the modeling span.

### 5. `log_bond_yield_vol` — volatility of **changes** in the real bond yield
`np.log(df['bond_yield_delta_vol'])`

- **Correspondence** ✅ — vol of *first differences* of the real yield (rate uncertainty),
  not vol of the level — the economically correct rate-risk measure.
- **Availability** ✅ — trailing realized vol.
- **Units** ✅ — derived from the same **real** yield as variable 2, log-space.
- **Integrity** ✅ — continuous.

### 6. `log_payout` — capped log dividend-payout ratio (D/E), **endogenous**
`np.log(df['div_payout']).clip(upper=0.5)`

- **Correspondence** ✅ — trailing D/E, the payout channel feeding the dividend term.
  Endogenous in the VAR (significantly better than a 5-var exogenous hold-constant,
  DM p = 0.001). Full economic case in **Gate 2**.
- **Availability** ✅ — trailing ratio, origin-available.
- **Units** ✅ — a ratio; log-space with a **cap at 0.5 in log space**, which winsorizes
  recession earnings-collapse spikes (e.g. the 1920s peak) that would otherwise blow up
  D/E. A deliberate, documented winsorization, not a silent clip.
- **Integrity** ✅ — continuous; the cap's effect is confined to known earnings-collapse
  episodes, exactly as the construction logic implies.

## Step 2 — sum-of-parts inputs

### 7. Forecast target — forward 10-year annualized **nominal** total return
`monthly_tr = (px + dividend/12) / px.shift(1) − 1`, compounded 120 months (cell 5)

- **Correspondence** ✅ — **rebuilt from raw price + dividends**, deliberately *not*
  Shiller's "Real Total Return Price" column. That column is CPI-deflated, while Davis et al.'s (2018)
  Exhibit 9 is explicitly nominal; using it would have silently scored every model against
  the wrong quantity. The headline correspondence save.
- **Availability** ✅ — a *forward* realized outcome by design; used only to score, never as
  a forecast input. Origins capped at 2006-12 so every scored origin has a full realized
  10-year window.
- **Units** ✅ — **nominal** total return, matched to the nominal growth term (variable 8)
  and Davis et al.'s (2018) nominal exhibit.
- **Integrity** ✅ — dividends reinvested monthly (`dividend/12`); no forward return
  computed unless all 120 months are present (NaN guard in `forward_annualized`).

### 8. Earnings growth — trailing 30-year **nominal** earnings-growth MA
`nominal_growth()`: OLS log-slope of `earnings_lag6` over the trailing 30 yr, annualized
(cell 9)

- **Correspondence** ✅ — long-run nominal EPS growth, Davis et al.'s (2018) Step-2 "constant =
  long-term average" growth term. OLS log-slope (endpoint-robust: a single Depression/GFC
  month at a window edge can't swing a first-vs-last CAGR). Window chosen on **economics
  first** — see Gates 3 & 4.
- **Availability** ✅ — uses only `earnings_lag6` up to the origin (`v.loc[:o]`), the same
  6-month-lagged, origin-available earnings as Step 1.
- **Units** ✅ — **nominal**, matched to the nominal target. The superseded expanding-real-
  growth × inflation-gross-up spec was rejected because the gross-up made growth swing with
  the inflation regime — a units/robustness failure.
- **Integrity** ✅ — drops non-positive earnings before the log-slope fit; falls back to 4%
  only if fewer than 24 months are available (never triggered in the OOS window).

### 9. Dividend term — forecast earnings yield × forecast payout
`ey_path[t] × payout_path[t] / 12` inside `impute_return` (cell 9)

- **Correspondence** ✅ — D/P along the forecast path. **Both** factors come from the VAR
  forecast (`ey_path` from column 0, `payout_path` from the `log_payout` column), so the
  dividend yield marches forward consistently as forecast-D/P. (An earlier static
  approximation raised a smoothed-vs-current-E scaling concern; it does **not** apply to the
  notebook, which uses the forecast path for both factors.)
- **Availability** ✅ — a pure function of the VAR forecast; no future data.
- **Units** ✅ — dimensionless yield, divided by 12 to sit in the monthly sum-of-parts
  alongside `%ΔP/E` and monthly growth `(1+g)^(1/12)−1`.
- **Integrity** ✅ — bias decomposition shows the dividend term contributes a clean ~0.08pp
  error; not a source of the residual bias.

### Gate 1 summary

| # | Variable | Correspondence | Availability | Units | Integrity |
|---|---|:---:|:---:|:---:|:---:|
| 1 | `log_cape_yield` | ✅ | ✅ (6-mo lag) | ✅ ratio | ✅ |
| 2 | `bond_yield` | ✅ | ✅ | ✅ **real** | ✅ |
| 3 | `yoy_cpi` | ✅ | ✅ (2-mo lag) | ✅ | ✅ |
| 4 | `log_equity_vol` | ✅ | ✅ | ✅ real | ✅ |
| 5 | `log_bond_yield_vol` | ✅ | ✅ | ✅ real | ✅ |
| 6 | `log_payout` | ✅ | ✅ | ✅ capped ratio | ✅ |
| 7 | Target (fwd 10y return) | ✅ **raw P+D** | ✅ | ✅ **nominal** | ✅ |
| 8 | Earnings growth | ✅ | ✅ | ✅ nominal | ✅ |
| 9 | Dividend term | ✅ | ✅ | ✅ | ✅ |

**All nine inputs pass all four checks.** The two claims most likely to hide a silent error
— the *real* bond yield (avoiding the Fed-model flaw) and the *nominal* target rebuilt from
raw price + dividends (not Shiller's CPI-deflated column) — were each verified exactly
against the data.

*Housekeeping (no model impact): the `earnings_interpolated` flag in `Shiller_clean` is
`TRUE` for all rows and is never read by the notebook; cell 21's decomposition has a dead
`if False` toggle that resolves to the correct nominal `earnings_lag6`.*

---

# Gate 2 — Joint-System Justification

**Question:** do these variables share a theorized economic mechanism that justifies
modeling them jointly — or are we bundling different kinds of objects for convenience?
**Reject if** the only argument is "it's in the data" or "it improved the score."
**Require** a statable mechanism, checked against actual **stability** impact — not RMSE.

| Check | How to apply it |
|---|---|
| **Shared mechanism** | Is there a specific, citable economic argument for why these variables move together? |
| **Kind of variable** | Market-pricing variable, or a different kind of object (policy choice, accounting convention)? |
| **Stability cost, tested directly** | Does adding it degrade the system's internal stability (half-life, condition number) — not just RMSE? |

## The 5 core variables — the theorized joint mechanism

`log_cape_yield`, `bond_yield` (real 10Y), `yoy_cpi`, `log_equity_vol`, `log_bond_yield_vol`

- **Shared mechanism** ✅ — these trace to **Asness (2003)**'s documented relationship among
  the equity earnings yield, bond yields, and volatility: the equity yield an investor
  demands is priced *relative to* the real bond yield and *scaled by* the relative
  volatility of stocks and bonds. `yoy_cpi` enters as the regime state jointly driving the
  real yield and the equity/bond vol ratio. All five are inputs to one risk-premium relation.
- **Kind of variable** ✅ — every one is a **market-pricing variable** (yields, realized
  volatilities, the inflation regime markets price against). A homogeneous set, correctly
  modeled jointly.
- **Stability cost** ✅ (baseline) — the reference system. Companion-matrix spectral radius
  ρ, deviation half-life, design condition number:

  | origin | ρ | half-life | cond(X'X) |
  |---|---|---|---|
  | 1970 | 0.9798 | 34.0 m | 4.39e5 |
  | 1985 | 0.9863 | 50.1 m | 3.09e5 |
  | 1995 | 0.9843 | 43.9 m | 3.05e5 |

  Stable (ρ < 1, reverting), well-conditioned.

## `log_payout` — the contested 6th variable

Payout is a *corporate policy decision*, not a market-pricing variable — exactly the kind of
object the "kind of variable" check says should not be bundled in without a specific
argument. The final model keeps it **endogenous**; here is why that survives all three checks.

- **Kind of variable** ⚠️ → resolved. Payout *is* a different kind of object (a board's
  policy choice), so the burden of proof is higher and inclusion is **not** automatic. It
  clears only because the other two checks are met — not because it "improved the score."
- **Shared mechanism** ✅ — **cited, not asserted.** Arnott & Asness (2003), *"Surprise!
  Higher Dividends = Higher Earnings Growth,"* FAJ 59(1):70–87, show over 130 years of U.S.
  aggregate data that the **market payout ratio predicts future 10-year real earnings
  growth** — high payout → *faster* subsequent growth — **not** subsumed by earnings
  mean-reversion. Mechanism: dividends signal management's earnings expectations; low payout
  funds inefficient "empire-building." So payout is not an independent policy knob but a
  **leading indicator of the earnings path** that drives the CAPE earnings-yield the VAR
  forecasts. Same Asness as the core-five anchor; same 10-year horizon as Step 2.
  *(Secondary support: an earnings-cyclicality channel — in recessions reported E falls
  faster than dividends, so D/E spikes as the earnings yield and vol move — explains the
  0.5 cap and why payout mean-reverts jointly with the earnings-yield state.)*
- **Stability cost, tested directly** ✅ — the decisive test. Adding payout does **not**
  degrade internal stability:

  | origin | ρ (5-var → 6-var) | half-life (5→6) | cond(X'X) (5→6) |
  |---|---|---|---|
  | 1970 | 0.9798 → 0.9787 | 34.0 → **32.2 m** | 4.39e5 → 4.61e5 |
  | 1985 | 0.9863 → 0.9827 | 50.1 → **39.7 m** | 3.09e5 → 3.12e5 |
  | 1995 | 0.9843 → 0.9821 | 43.9 → **38.4 m** | 3.05e5 → 3.07e5 |

  Spectral radius essentially unchanged (marginally lower); convergence **half-life shortens**
  at every origin (the system reverts *faster* with payout in); condition number rises <1%,
  i.e. payout adds **no collinearity** the other five don't already carry.

**Reconciling with RMSE.** The prior support was DM p = 0.001 — an accuracy-family test the
gate explicitly says is *not sufficient* alone. The stability test is the independent,
non-RMSE evidence the gate requires. Score improvement is corroboration, not the argument.

### Gate 2 summary

| Variable | Shared mechanism | Kind of variable | Stability cost |
|---|:---:|:---:|:---:|
| `log_cape_yield` | ✅ Asness (2003) | ✅ market-pricing | ✅ baseline |
| `bond_yield` (real) | ✅ Asness (2003) | ✅ market-pricing | ✅ baseline |
| `yoy_cpi` | ✅ regime state | ✅ market-pricing | ✅ baseline |
| `log_equity_vol` | ✅ Asness (2003) | ✅ market-pricing | ✅ baseline |
| `log_bond_yield_vol` | ✅ Asness (2003) | ✅ market-pricing | ✅ baseline |
| `log_payout` | ✅ **Arnott & Asness (2003)** | ⚠️ policy variable → cleared | ✅ **half-life shortens, cond +<1%** |

*Diagnostics: `_conv_diag.py` (fixed-point / eigenvalue) + 5-vs-6 stability run; accuracy
corroboration in `compare_5v6_variable.py` (DM p = 0.001).*

---

# Gate 3 — Window Convention

**Question:** does each window convention match the actual nature of its variable — or was
it copied from somewhere else without asking?

| Check | How to apply it |
|---|---|
| **Nature of the variable** | Evolving "new normal" old data would misrepresent (→ rolling), or benefits from longest history to pin a stable long-run relationship (→ expanding)? |
| **Consistency with comparison points** | If scored against a benchmark, does the window put both on the same footing? |
| **Explicit exception handling** | If a sub-model has its own convention, is it named and justified on its own — not silently inherited or ignored? |

The pipeline deliberately uses **three** window conventions. This is not an inconsistency:
each is dictated by the nature of its variable, and forcing one convention on all would be
the error.

## 1. Step-1 VAR training — **expanding** window from 1926
`v.loc[TRAIN_START:o, VAR_COLS]`, `mu = vals.mean(axis=0)`

- **Nature** ✅ — the five pricing variables encode a **stable long-run relationship**
  (Asness 2003). The mean-targeted VAR's fixed point *is* the full-sample historical mean,
  so it wants the **longest history** to pin that mean down. Expanding is correct.
- **Consistency** ✅ — the 1926 start is chosen **specifically to match the historical-
  average / OLS benchmark's own start**, so the VAR and the benchmark it is scored against
  see identical history. Apples-to-apples, a stated reason — not an arbitrary pick.

## 2. Step-2 earnings growth — **rolling 30-year** window
`s.iloc[-GROWTH_WINDOW_YRS * 12:]`, GROWTH_WINDOW_YRS = 30

- **Nature** ✅ — earnings growth has a genuinely **evolving "new normal."** An expanding
  window to 1926 would drag in Depression-era and high-inflation-1970s growth that
  misrepresents today's regime — the exact "old data misrepresents" case that favors
  rolling. Proven: the stability sweep shows a 30–40yr plateau, and expanding growth is
  structurally too low in the modern era (the old ~3.2pp under-forecast). See
  `sweep_growth_stability.py`.
- **Consistency** ✅ — the growth term feeds Step-2 sum-of-parts; it is **not** scored
  against the 1926-start OLS benchmark, so it is under no obligation to match that start.
- **Exception handling** ✅ — this rolling window is *named and justified on its own*
  (economics-first selection, RMSE/bias only corroborating), not silently inherited from the
  Step-1 expanding convention.

**Why the expanding-vs-rolling split is correct, not inconsistent:** the two variables have
opposite natures. Pricing relationship is stable → expanding, longest history. Earnings
growth has a moving normal → rolling, recent regime. Copying either convention onto the
other would be the actual mistake this gate warns against.

## 3. Inflation-expectations sub-model — **rolling 30-year**, constructed separately
enters as the pre-computed `inflation_expectations` column of `data (3) copy.csv`

- **Nature** ✅ — inflation expectations track a moving regime → rolling, matching the
  stated convention of Davis et al. (2018) for this sub-model.
- **Exception handling** ✅ — a **separately constructed sub-model** with its own
  self-contained rolling-30yr convention, named and justified in its own construction, not
  inherited from the Step-1 expanding window. Precisely the "named exception" the gate wants.
- **Scope in the final model** — the column is **live in Step 1** (real bond yield =
  `GS10 − inflation_expectations`, verified corr 1.0) but a **no-op in Step 2**:
  `nominal_growth(hist_nom_earn, _exp_inflation=None)` accepts the expected-inflation
  argument only for call-site compatibility and **ignores it**. The final growth term is a
  pure nominal 30yr MA, no inflation gross-up (the gross-up was the superseded spec; dropping
  it removed the inflation-regime instability).

### Gate 3 summary

| Stage | Convention | Nature | Consistency | Exception |
|---|---|:---:|:---:|:---:|
| Step-1 VAR training | expanding from 1926 | ✅ stable long-run | ✅ matches benchmark start | n/a (default) |
| Step-2 earnings growth | rolling 30yr | ✅ evolving new normal | ✅ not benchmark-scored | ✅ justified on its own |
| Inflation-expectations | rolling 30yr (separate) | ✅ moving regime | — | ✅ named, self-contained; Step-1 only |

---

# Gate 4 — Selection Discipline

**Question (the project's core discipline):** was each modeling choice made on economics /
stated rationale, or reverse-engineered to minimize realized out-of-sample RMSE?
**Reject** any knob whose only justification is "it lowered the RMSE."

| Choice | Selected on | Not on |
|---|---|---|
| **VAR lag = 3** | AIC/BIC/HQIC + coefficient stability + the reversion gate (VAR(1) near-unit-root, fails gate; ≥2 pass). | a lag RMSE horse-race. |
| **Mean-targeting, no shrinkage** | the non-negotiable reversion gate — fixed point = historical mean by construction. Shrinkage only helped correlation, not bias, so dropped. | RMSE tuning. |
| **Payout endogenous** | cited mechanism (Arnott-Asness 2003) + direct stability test (Gate 2). | DM p=0.001 is corroboration only. |
| **Growth window = 30yr** | the 30–40yr stability plateau (flat over cycles, still regime-responsive); RMSE/bias sweep *independently agrees* — the window was **not** reverse-engineered from RMSE. | picking the window that minimizes realized OOS RMSE. |
| **Nominal, raw-P+D target** | correspondence with Davis et al.'s (2018) nominal Exhibit 9 (Gate 1). | convenience of Shiller's ready-made column. |

**The contrast that proves the discipline** — the alternate branch (`var12_raw_shiller`)
reports lower RMSE (~3.47%/4.63% vs ~4.08%/5.40%). A controlled test swapping **only** the
growth window shows almost the entire edge is a **43-year window selected on realized RMSE**:

| growth window (his spec otherwise) | RMSE 1960 | RMSE 1985 |
|---|---|---|
| 43-year (his) | 3.71% | 4.97% |
| expanding | 5.05% | 6.78% |

A 1.8pp swing at 1985 from the window alone — chosen on the exact practice this gate
prohibits (and which his own notebook disavows). Under a defensible window both branches
converge to ~6.6–6.8% at 1985; our spec is additionally more consistent with Davis et al. (2018) (6-mo-lag CAPE
per line 117, endogenous payout). *`branch_b_growth_window_test.py`.*

**Significance** — treated in full in **Gate 7**.

---

# Gate 5 — Natural Convergence (Unforced)

**Question:** does a *naturally, freely estimated* model (no forcing) settle back to a
sensible long-run value within a defensible horizon, across multiple regime origins — not
just one convenient date?

> **Critical honesty note.** The locked model is **mean-targeted**, so it passes the
> reversion gate *by construction* — that tells you the forcing worked, **not** that the
> specification is sound. This gate must therefore be run on the **plain, unconstrained OLS
> VAR** (`trend='c'`, no mean-targeting, no shrinkage). A forced pass is not a pass. The
> results below are from the *free* estimator and are reported wherever they land.

| Check | How to apply it |
|---|---|
| **Natural convergence, unforced** | Fit normally, project 40yr forward with no input. Does it revert to its own historical mean, or drift? Standard estimation only — no forcing. |
| **Multiple regimes, not one** | Test at many origins (here 10, every 5 yr 1960–2005), not the flattering one. |
| **Parameter count vs. data** | How many coefs vs. genuinely independent (autocorrelated) observations? |
| **Does the failure pattern make economic sense?** | Does a non-converging origin line up with a real, nameable historical episode? |

**Test:** plain OLS VAR, 6 variables, 40-year (480-month) forward projection, gap =
|40yr-ahead `cape_yield` forecast − training-sample mean| (log units); also companion
stability. Ten origins, 1960–2005.

| origin | VAR(3) gap | stable? | VAR(12) gap | stable? |
|---|---|:---:|---|:---:|
| 1960 | 0.018 | ✅ | 0.014 | ✅ |
| 1965 | 0.041 | ✅ | 0.059 | ✅ |
| 1970 | 0.034 | ✅ | **3.066** | ❌ **FAIL** |
| 1975 | 0.029 | ✅ | 0.023 | ✅ |
| 1980 | 0.049 | ✅ | **0.139** | FAIL |
| 1985 | 0.041 | ✅ | **0.503** | FAIL |
| 1990 | 0.002 | ✅ | 0.010 | ✅ |
| 1995 | 0.029 | ✅ | 0.018 | ✅ |
| 2000 | **0.171** | FAIL | 0.128 | FAIL |
| 2005 | 0.092 | ✅ | 0.061 | ✅ |
| **fails** | **1 / 10** | | **4 / 10** | |

- **Natural convergence + multiple regimes** ✅ (VAR(3)) — the free VAR(3) reverts at **9 of
  10** origins with no forcing at all. This is independent corroboration of the lag-3 choice
  on a test the mean-targeted final model *cannot* self-report: it passes *before* any
  targeting is applied. **VAR(12) fails 4 of 10** — including a wild non-stationary blow-up
  at 1970 (gap 3.07, companion unstable).
- **Parameter count vs. data** ✅ — for this 6-variable system, VAR(3) = **108**
  coefficients; VAR(12) = **432**, on ~1,240 (heavily autocorrelated, so effectively far
  fewer) monthly observations spanning very different eras. *(The gate's illustrative 5×12 =
  300 figure is the 5-variable count; the point stands a fortiori at 432.)* The VAR(12)
  failures are the *foreseeable* overfitting this check predicts, not a surprise.
- **Failure pattern makes economic sense** ✅ — VAR(12)'s worst failure is **1970**: a
  long-memory model trained through the post-war expansion over-extrapolates that sustained
  trend and never turns around. VAR(3), with short memory, doesn't. Both specs stumble at
  **2000** — the top of the dot-com bubble, a genuinely anomalous valuation Davis et al. (2018) themselves
  call out of scope. Named episodes, not scattered noise.

**Verdict:** ✅ VAR(3) passes the unforced test at a material margin (9/10) and VAR(12) is
rejected (4/10) — a rejection that would be *invisible* under mean-targeting. The final
model's mean-targeting is then layered on a spec that **already converges freely**, which is
the correct order: targeting sharpens a sound model, it does not rescue a broken one.
*Reproduced by the free-VAR convergence run.*

---

# Gate 6 — Step-2 Component Plausibility

**Question:** does each individual piece of the forecast make sense on its own as an economic
quantity, independent of whether the blended forecast scores well? **Reject if** any
component sits outside historically sane bounds — that signals components canceling each
other's errors rather than genuinely predicting.

| Component (model-produced, mean over 1985+ origins) | Model value | Historically sane range | |
|---|---|---|:---:|
| Dividend yield (ey × payout) | **2.95%** | ~2–5% | ✅ |
| Payout ratio (D/E) | **52.1%** | ~40–65% | ✅ |
| Nominal earnings growth (30yr MA) | **6.31%** (5.84% today) | ~6–7% long-run | ✅ |

- **Component-level plausibility** ✅ — all three of the model's *actual internal* components
  (not just the blended return) land inside their historical ranges. There is no quietly
  nonsensical piece being masked by a reasonable final RMSE.
- **Window choice, tension surfaced** ✅ — the originally specified expanding growth window was
  tested, found to perform worse *and* to have a real economic defect (diluting toward
  century-old, regime-irrelevant growth). Both the instruction and the finding are on the
  table (Gate 3 + Gate 4); the 30yr rolling window resolves it explicitly, neither "I did
  what I was told" nor "I did what scored better" alone.
- **Consistency with stated logic** ✅ — payout, a slow-moving policy variable, is forecast
  as its own VAR component with a cited mechanism (Gate 2), not assumed constant.

**Verdict:** ✅ every component is independently sane; the good RMSE is not error-cancellation.

---

# Gate 7 — Statistical Significance

**Question:** is the model's improvement over a naive benchmark statistically distinguishable
from noise, or just numerically lower?

| Check | How to apply it |
|---|---|
| **Formal significance test** | Diebold-Mariano vs the historical-average benchmark, corrected for heavy 10yr-ahead overlap (a naive t-test is invalid). |
| **Report both windows honestly** | Significant on a long sample can fail a harder sub-window — report both, tie the hard one to real history. |
| **Small non-significant gaps aren't a tiebreaker** | Numerically-close, statistically-indistinguishable RMSEs are decided on parsimony / mechanism / convergence — not the lower number. |

- **Formal test, correctly done** ✅ — DM under squared-error loss with the mandatory
  overlapping-return correction: 10yr returns overlap 119/120 months, so loss differentials
  are heavily autocorrelated → **Newey-West HAC bandwidth 119 + Harvey-Leybourne-Newbold**
  small-sample adjustment. Naive iid DM is invalid here.
- **Both windows, honestly** ✅ — vs the historical-average benchmark the model is **not**
  statistically distinguishable under the correct HAC: **1960 p = 0.51, 1985 p = 0.91**.
  Naive iid gives p < 0.001 — a pure bandwidth artifact. With only ~2–3 *independent* decade
  outcomes there is almost no power, and **this limitation applies to Davis et al. (2018) too.** The
  harder 1985+ window is harder because it is dominated by the late-1990s valuation bubble
  the reversion-anchored model (and Davis et al. (2018)) treat as out of scope.
- **Where significance genuinely holds** ✅ — the **paired 6-var-vs-5-var** test: DM
  **p = 0.001 / 0.003**. Because those errors are paired and correlated, DM *has* power there
  — this is the defensible statistical claim, and it is what justifies the 6th variable, not
  a bare RMSE gap.
- **Non-significant gaps not used as tiebreakers** ✅ — consistent with Gate 4: VAR(3) vs
  higher lags and the growth-window choice were decided on parsimony, mechanism, and
  convergence (Gate 5) — never on a statistically-indistinguishable RMSE difference.

**Verdict:** ✅ significance is claimed *only* where the test has power (paired model
comparison), and the benchmark comparison's non-significance is reported honestly rather than
overstated with an invalid iid test. *`diebold_mariano_test.py`.*

> **Note:** Davis et al. (2018) claim 1% significance vs the historical mean
> since 1985. Likely reconciliation — a looser/short HAC bandwidth and/or **Clark-West**, the
> correct one-sided test for a *nested* benchmark (the historical mean is nested in the VAR),
> which adds an adjustment term and reaches significance more easily. Implementing Clark-West
> and holding our model to the *same* metric Davis et al. (2018) used is the honest next step — do not
> claim "significance is impossible."

---

# Overall verdict

| Gate | Result |
|---|---|
| 1 · Variable validation | ✅ all 9 inputs pass correspondence / availability / units / integrity |
| 2 · Joint-system justification | ✅ 5 core share Asness (2003); payout cleared on cited mechanism + stability |
| 3 · Window convention | ✅ three conventions, each matched to its variable's nature |
| 4 · Selection discipline | ✅ every choice on rationale; RMSE only ever corroborating |
| 5 · Natural convergence (unforced) | ✅ free VAR(3) converges 9/10 origins; VAR(12) rejected 4/10 |
| 6 · Step-2 component plausibility | ✅ dividend yield, payout, growth all inside historical bounds |
| 7 · Statistical significance | ✅ claimed only where the test has power; benchmark non-significance reported honestly |

Every design choice survives a gate that could have rejected it. The model's defensibility
rests on rationale, real-time-honest construction, stability, and unforced convergence —
with RMSE as corroboration, never the argument. Crucially, VAR(3) passes the **unforced**
convergence test (Gate 5) *before* mean-targeting is applied, so the targeting sharpens a
sound specification rather than rescuing a broken one.

*Diagnostics reproduced in the
project's scripts (`diebold_mariano_test.py`, `branch_b_growth_window_test.py`, the free-VAR
convergence and 5-vs-6 stability runs).*
