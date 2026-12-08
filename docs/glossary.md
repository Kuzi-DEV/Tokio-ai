# Statistics Glossary

Plain-English definitions for the statistics TokIO prints in backtest and
condition reports, how to read each number, and where each method comes from.

## Probabilistic Sharpe Ratio (PSR)

**What it answers:** Given how many bars you have and how skewed or fat-tailed
the returns are, how likely is it that the strategy's *true* Sharpe ratio beats
a chosen benchmark (zero by default)?

**How to read TokIO's output:** TokIO prints a probability between `0.00` and
`1.00`, with `0.95` as the pass threshold (`check_backtest` prints two values:
one that scales variance for serial dependence in the P&L using a Bartlett HAC
window, and the published formula that treats bars as independent). A PSR of
`0.97` means there is a 97% chance the true Sharpe exceeds the benchmark under
that variance model; if only the independent-bar number clears `0.95`, the
result is likely inflated by autocorrelated or overlapping-trade P&L.

**Paper:** Bailey & López de Prado (2012), ["The Sharpe Ratio Efficient Frontier"](https://doi.org/10.21314/JOR.2012.255), *Journal of Risk* 15(2), 3–44.

## Deflated Sharpe Ratio (DSR)

**What it answers:** Once you account for non-normal returns *and* the fact that
you picked the best strategy out of `N` trials, how likely is it that the true
Sharpe beats the highest Sharpe you would expect from `N` zero-edge strategies
by chance alone?

**How to read TokIO's output:** DSR is the Probabilistic Sharpe Ratio evaluated
against an elevated benchmark — the expected maximum Sharpe of `trials`
zero-edge strategies (estimated from the spread of Sharpes across your variants,
or `1 / (n - 1)` when only one series is passed). As with PSR, TokIO prints
both the dependence-adjusted value and the published independent-bar value, and
`0.95` passes. Note that DSR always tests the variant with the highest raw
Sharpe, which can occasionally differ from the variant with the lowest
dependence-adjusted p-value.

**Paper:** Bailey & López de Prado (2014), ["The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality"](https://doi.org/10.3905/jpm.2014.40.5.094), *Journal of Portfolio Management* 40(5), 94–107.

## Minimum Track Record Length (MinTRL)

**What it answers:** Assuming the observed Sharpe ratio, skewness, and kurtosis
keep holding, how many bars of history are required before the strategy beats
the benchmark at 95% confidence?

**How to read TokIO's output:** TokIO prints a count of bars (or trades, for
trade-list inputs) alongside how many you currently have — for example,
`Minimum track record length at 95%: 910 bars (have 500)`. If you have fewer
bars than MinTRL, the sample is not yet long enough to separate the observed
Sharpe from noise. When the observed Sharpe does not exceed the benchmark at
all, TokIO reports `never` (`None` in Python).

**Paper:** Bailey & López de Prado (2012), ["The Sharpe Ratio Efficient Frontier"](https://doi.org/10.21314/JOR.2012.255), *Journal of Risk* 15(2), 3–44.

## Haircut Sharpe

**What it answers:** What annualized Sharpe ratio would a single, untested
strategy need in order to carry the same plain statistical evidence as your
tested strategy does *after* adjusting for serial dependence and multiple
trials?

**How to read TokIO's output:** TokIO converts the strategy's corrected
p-value (`p adj`) back into an equivalent Sharpe (`haircut` in the variant
table, or `Haircut Sharpe after N trials`). It is always at most the raw Sharpe
and floors at `0.00` whenever the corrected p-value is `>= 0.50` or the
statistic is non-positive. A sharp drop from raw Sharpe to haircut Sharpe means
most of the headline number is absorbed by serial correlation or the size of
the search.

**Paper:** Harvey & Liu (2015), ["Backtesting"](https://doi.org/10.3905/jpm.2015.42.1.013), *Journal of Portfolio Management* 42(1), 13–28.

## CSCV / PBO (Probability of Backtest Overfitting)

**What it answers:** If you pick whichever variant looks best on half of your
history, how often does that winner fall into the bottom half of all variants
on the remaining half?

**How to read TokIO's output:** Combinatorially Symmetric Cross-Validation
(CSCV) splits the timeline into `S` contiguous blocks (`16` by default, giving
`12,870` balanced in-sample / out-of-sample splits) and computes `pbo`, the
fraction of splits where the in-sample winner ranks at or below the median out
of sample. Values near `0.50` (`0.40–0.60`) mean picking by backtest is close
to a coin flip; `>= 0.60` means worse than random; `< 0.20` means the in-sample
winner usually holds up out of sample. TokIO also prints the winner's median in-
and out-of-sample Sharpe. PBO is a diagnostic on the search rather than a
formal significance test — use it alongside `check_backtest`'s p-value, not
instead of it.

**Paper:** Bailey, Borwein, López de Prado & Zhu (2017), ["The Probability of Backtest Overfitting"](https://doi.org/10.21314/JCF.2016.322), *Journal of Computational Finance* 20(4), 39–69.

## Romano-Wolf Step-Down Correction

**What it answers:** When you test a whole grid of strategy variants or
conditions at once, which ones remain significant while keeping the chance of
*even one* false discovery across the entire grid at or below `alpha` (default
`0.05`)?

**How to read TokIO's output:** In multi-variant reports, compare `p alone`
(one variant tested in isolation) with `p adj` or `p grid` (the Romano-Wolf
adjusted p-value). A variant is `SIGNIFICANT` only when its adjusted p-value is
`<= alpha`. Unlike Bonferroni or Holm, which assume every trial is unrelated,
TokIO estimates the correlation between variants' statistics and runs a
20,000-draw step-down max-statistic test (one-sided for backtests, two-sided
for conditions), giving correlated parameter grids credit for being variations
of one idea while never exceeding Holm's bound. When you pass `trials` larger
than the number of variants supplied, TokIO falls back to Šidák's independent-
trials correction instead.

**Paper:** Romano & Wolf (2005), ["Stepwise Multiple Testing as Formalized Data Snooping"](https://doi.org/10.1111/j.1468-0262.2005.00615.x), *Econometrica* 73(4), 1237–1282.

## HAC Standard Errors

**What it answers:** How uncertain is the average return once you stop
pretending that consecutive bars are independent?

**How to read TokIO's output:** Heteroskedasticity and Autocorrelation
Consistent (HAC) standard errors replace the plain sample variance with a
Bartlett-kernel long-run covariance across lags up to bandwidth `L` (printed in
the footer as `HAC Bartlett fixed-b L=...`). In `check_backtest`, `p naive` is
a plain t-test that assumes independent bars, while `p alone` uses the HAC
standard error with an Andrews AR(1) plug-in bandwidth and Kiefer-Vogelsang
fixed-*b* scaling for finite samples; when `p naive <= alpha` but `p alone` is
much larger, positive serial dependence in the P&L was making the plain test
overconfident. For overlapping multi-bar condition tests (`check` and
`check_many`), TokIO combines Hodrick's exact overlap regrouping ("1B") with a
Bartlett HAC over the regrouped one-bar terms.

**Papers:** Newey & West (1987), ["A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix"](https://doi.org/10.2307/1913610), *Econometrica* 55(3), 703–708; Andrews (1991), ["Heteroskedasticity and Autocorrelation Consistent Covariance Matrix Estimation"](https://doi.org/10.2307/2938229), *Econometrica* 59(3), 817–858; Hodrick (1992), ["Dividend Yields and Expected Stock Returns: Alternative Procedures for Inference and Measurement"](https://doi.org/10.1093/rfs/5.3.357), *Review of Financial Studies* 5(3), 357–386; Kiefer & Vogelsang (2005), ["A New Asymptotic Theory for Heteroskedasticity-Autocorrelation Robust Tests"](https://doi.org/10.1017/S0266466605050565), *Econometric Theory* 21(6), 1130–1164.
