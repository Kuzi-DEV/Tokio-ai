# Freqtrade: was your hyperopt winner skill or luck?

Hyperopt tries hundreds of parameter sets and hands you the best one. The
best of hundreds always looks good, even when none of them has an edge.
TokIO reads freqtrade's own result files and judges the winner against every
epoch it was picked from.

```bash
pip install tokio-ai
tokio-ai-backtest user_data/hyperopt_results     # the latest hyperopt
tokio-ai-backtest user_data/backtest_results     # the latest backtest (one or several strategies)
tokio-ai-backtest strategy_MyStrategy_2026-12-13_04-46-52.fthypt   # a specific run
```

In Python:

```python
import tokio_ai
run = tokio_ai.read_freqtrade("user_data/hyperopt_results")
print(tokio_ai.check_backtest(run.returns, periods_per_year=run.periods_per_year))
print(run.best, run.params[run.best])   # the epoch freqtrade picked, and its parameters
```

## What it reads

- **Hyperopt** (`.fthypt`): freqtrade stores the trades of every epoch, so
  every epoch becomes a variant. The winner's p-value is corrected for all of
  them, with their correlation taken into account (Romano-Wolf), and CSCV
  measures how often the in-sample winner falls to the bottom half out of
  sample. An epoch that made no trades isn't counted: its return is zero
  every day, so it can never look good by luck and adds nothing to the
  correction. (With the default `hyperopt_min_trades` of 1, freqtrade gives
  it a loss of 100000 and never picks it; with 0 it can be picked when every
  other epoch lost, and TokIO says so.) Epochs that traded but fell under
  `hyperopt_min_trades` are counted, which only makes the correction
  stricter. Freqtrade's pick is read from the `is_best` flag it writes.
- **Backtest** (`backtest-result-*.zip`, or the `.json` older versions wrote):
  every strategy in the run (`--strategy-list`) is a variant.
- **A folder**: `.last_result.json` names the latest run.

Each variant is the account's **daily return**: the profit of the trades
closed that day over the balance at the start of the day, on every calendar
day of the backtest, 365 a year. Compounded, it reproduces freqtrade's final
balance to the cent. The day, not the trade, is the unit, because several
trades are often open at once on pairs that move together.

## A real run

`SampleStrategy` (freqtrade's template), 1h candles, five Binance.US pairs,
2023-01 to 2025-12, `SharpeHyperOptLoss`, 60 epochs:

```
freqtrade hyperopt: strategy_SampleStrategy_2026-12-13_04-46-52.fthypt, 54 hyperopt epochs that traded, 1058 days, daily account returns

NOT SIGNIFICANT after correcting for 54 trials (Romano-Wolf, using their correlation) (p=0.3547, alpha=0.05). Strongest variant: epoch 15.
Sharpe 0.94 annualized over 1058 bars (~2.9 years at 365/year). A plain t-test would say p=0.0557; allowing for serial dependence in the P&L, p=0.0559 before any correction for trials.
Haircut Sharpe after 54 trials: 0.22.
Deflated Sharpe Ratio of epoch 15: 0.44 allowing for serial dependence; 0.44 as published, which treats bars as independent (0.95 passes).
...
Without its best and worst 11 bars, the Sharpe is 0.00 (from 0.94): gone, so the profit lives in a few outliers.
Made money in 2 of 8 equal time blocks. Most of the history lost money; one stretch carries the mean.
Minimum backtest length for 54 trials at this Sharpe: 6.1 years.
Probability of backtest overfitting (CSCV, 12870 splits): 0.24.
6 epochs made no trades and are not counted.
Freqtrade's pick (lowest loss) is epoch 15: buy_rsi=13, sell_rsi=82, short_rsi=70.
Its Sharpe is 0.94, p=0.0559 alone and p=0.3547 after the 54 trials.
```

The winner is the only parameter set that made money (epochs 15 and 31 both
found it), and it made it in two stretches of the 2.9 years.

## Freqtrade's Sharpe is not a daily Sharpe

While checking TokIO's numbers against freqtrade's we found they disagree,
and why. Freqtrade's summary Sharpe (`calculate_sharpe` in
`freqtrade/data/metrics.py`, freqtrade 2026.11) is

    mean daily profit  /  standard deviation of per-trade profit  x  sqrt(365)

The numerator is per day, the denominator per trade. That reproduces the
reported Sharpe exactly. Written out, with N trades over D days
(`(last - first).days`, at least 1) and per-trade mean and population
standard deviation m and s, it is exactly (whenever s isn't zero and the
run spans more than a day; freqtrade returns fixed values otherwise)

    (N / D)  x  (m / s)  x  sqrt(365)

trades per day times the per-trade Sharpe. Hold the quality of each trade
fixed and double how often the strategy trades: freqtrade's number doubles,
while a daily Sharpe rises by about sqrt(2) if the trades are roughly
independent (less if they're correlated). Across the 54 epochs above, the
ratio of freqtrade's Sharpe to the daily Sharpe:

| trades per day | daily Sharpe | freqtrade's Sharpe | ratio |
|---:|---:|---:|---:|
| 0.03 | -0.59 | -0.10 | 0.17 |
| 0.07 | -1.01 | -0.30 | 0.30 |
| 0.15 | -1.27 | -0.57 | 0.45 |
| 0.53 | -0.59 | -0.50 | 0.85 |
| 1.05 | -1.23 | -1.48 | 1.20 |
| 1.29 | -1.66 | -2.12 | 1.27 |

Here it roughly tracks the square root of trades per day: a strategy
trading a few times a week is shrunk toward zero, one trading several times
a day is inflated. That square root is an approximation (it assumes trades
that are roughly independent and alike); the frequency factor in the formula
is exact. `SharpeHyperOptLoss` minimises minus this number, so among
parameter sets whose trades are about as good, it favours the ones that
trade more. `SharpeHyperOptLossDaily` sums `profit_ratio` per day before
taking the mean and standard deviation, so both are per day; it also
charges 0.05% per trade, which deliberately penalises trading more. Prefer
it, and judge the result here either way.

## Notes

- A variant that loses the whole account books -100% that day and is flat
  after; it stays in the test. With leverage, freqtrade's own balance can go
  below zero and keep trading; TokIO treats the account as gone, so its
  final balance won't match freqtrade's in that case. A hyperopt file still being written is read
  up to its last complete epoch.
- Trades are booked on the day they close, as freqtrade's own daily profit
  is. Open positions aren't marked to market, so a strategy that holds
  through drawdowns looks smoother than its account did.
- Pass `--trials N` if you also ran other hyperopts or strategies on the same
  data and threw them away: they count too.
- A pass here is evidence, not a guarantee. Fees, slippage and fills in the
  backtest are freqtrade's.
