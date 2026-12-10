# Predicting Breakdown of Cointegrated Pairs (NSE)

[![tests](https://github.com/yatingoyal2007-dotcom/pairs-trading-project/actions/workflows/tests.yml/badge.svg)](https://github.com/yatingoyal2007-dotcom/pairs-trading-project/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A walk-forward study of cointegration pairs trading on Indian equities (NSE, 2016 – Nov 2026),
asking a research question rather than chasing a backtest:

> **Why do cointegrated pairs stop working, and can we see it coming using only information
> available at the time?**

**Short answer:** not with these features. A standard cointegration strategy lost money in
2018–2024 even before costs, mainly because pairs broke down (37% of trades hit the
stop-loss). A walk-forward logistic regression could not predict which pairs would break
(AUC 0.50 on 179 examples), and a parameter sweep showed the strategy is not robust.
A plain price-distance rule (Gatev et al. 2006) did slightly better than cointegration in
both periods, so the cointegration screen itself added no value here.

![Cumulative return](results/figures/equity.png)

**Interactive results:** [open the dashboard](https://yatingoyal2007-dotcom.github.io/pairs-trading-project/)
(equity curve, a z-score explorer for every selected pair and window, robustness heatmaps).
It is a single page (source in `docs/index.html`) built from `results/` by `make dashboard`.

## Key results

| | Development (2018–2024) | Held-back (2025 – Nov 2026, run once) |
|---|---|---|
| Annual return, 0.1% cost per side | −1.44% | +0.17% |
| Annual return, no cost | −0.95% | +0.77% |
| Sharpe | −0.45 | 0.04 |
| Max drawdown | −14.8% | −6.2% |
| Breakdown model AUC (0.5 = chance) | 0.46 (54 labels, 2020–24) | 0.32 (18 labels) |

| Experiment | Outcome |
|---|---|
| Rolling hedge ratio (120 days) | Smaller losses and drawdown (−0.74% vs −1.44% a year); still unprofitable |
| 75 more pairs in 5 new sectors (138 total) | Model AUC 0.50 (95% interval 0.43–0.58) on 179 labels |
| Robustness heatmaps (77 settings per panel) | No grid robust; best development setting (+2.3%) returned −0.4% held-back |
| Expanding training window (yearly) | 63 pairs: +0.25% a year in 2018–24 vs −1.44% rolling, but −0.93% vs +0.17% held-back; no consistent winner |
| Kalman-filter hedge ratio | −0.86% vs −1.44% a year in 2018–24 with 50 trades instead of 118, half of them stop-losses; still unprofitable |
| Distance method (Gatev et al.) baseline | **Beat cointegration in both periods**: +0.80% vs −1.44% (2018–24) and +0.43% vs +0.17% held-back; small, Sharpe below 0.2 |
| Johansen cross-check | Only 69% of Engle-Granger selections survive swapping A and B; filtering by Johansen helped in one period and hurt in the other |

The findings are negative and reported as such. They do not show that breakdown is
unpredictable in general, only that these features on this sample did not predict it.

## Why the curve is negative, and what I did about it

**Where the −9.9% comes from.** Summed over 2018–2024 (fixed capital, no compounding),
the main strategy lost 9.9%. Almost all of it came in one year:

| 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|
| +2.0% | +1.6% | **−9.2%** | −2.9% | +0.3% | +1.4% | −3.0% |

In 2020 (COVID), 11 of the 18 trades that closed hit the stop-loss: pairs that had moved
together for two years stopped doing so. Across all years, the 44 stop-losses lost 5.1% each
on average, while the 34 trades that reverted made 3.8% each. Costs are not the main problem:
without them the strategy still lost 0.95% a year.

**"109 pairs" is not 109 at once.** It is the total over 17 six-month windows. At any time the
portfolio held 2 to 12 pairs, about 6 on average.

**Trading fewer pairs was tested, and it did not help reliably:**

| Fewer-pairs rule | Development | Held-back 2025–26 |
|---|---|---|
| All selected pairs, 2018–24 (main study) | −1.44% | +0.17% |
| Stricter test, p < 0.01, 24-month formation (2019–24) | +0.23% (39 trades) | +0.73% (8 trades) |
| Same p < 0.01, 12-month formation (2019–24) | −3.66% | −0.83% |
| All selected pairs, 2020–24 | −2.74% | +0.17% |
| Only the lowest p-values, same number as the model keeps (2020–24) | −0.10% | **+2.95%** |
| Breakdown-model filter (2020–24) | +0.07% | **−4.46%** |

Annual returns after costs. Fewer pairs sometimes helped and sometimes hurt, depending on the
period and setting. That looks like noise rather than an edge.

**Why I did not tune it until it looked good.** The held-back period has now been seen. Picking
a rule because it works on 2025–26 would make the held-back result meaningless, and with this
many variations, one of them was bound to look good by chance. So the published numbers stay as
they are.

**What I am doing instead: a forward test.** [`FORWARD_TEST.md`](FORWARD_TEST.md) fixes one
fewer-pairs rule (*top 3 by p-value per window*), two comparisons, and the pass/fail test, all
before the data exists. It trades from January 2027 onward. Picks are saved and pushed at the
start of each window, before its trading data exists, and every window will be reported here,
good or bad. The verdict comes after four windows (end of 2028).

## Methodology

**Universe.** 30 liquid NSE stocks with futures in 6 sectors (private banks, PSU banks, IT,
cement, metals, oil marketing) give 63 same-sector pairs. Daily adjusted closes from Yahoo
Finance; raw data is saved and never overwritten.

**Walk-forward windows.** Each window uses 24 months of formation data, then 6 months of
observation, rolling every 6 months (14 windows before 2025). 2025 onwards was locked until
the design was frozen, then run once.

**Pair selection.** Engle-Granger test on the formation window; a pair is selected if
p < 0.05 and β > 0. Stock A is always the alphabetically first, so the regression direction
cannot be cherry-picked. 90 of 882 tests passed, against about 44 expected by chance.

**Spread and signals.** With α and β from an OLS fit on formation data:

$$s_t = A_t - \alpha - \beta B_t, \qquad z_t = \frac{s_t - \bar{s}}{\sigma_s}$$

| Rule | Condition |
|---|---|
| Enter short spread / long spread | $z > 2$ / $z < -2$ |
| Exit (reverted) | $\lvert z \rvert < 0.5$ |
| Stop-loss, no re-entry until $\lvert z \rvert < 0.5$ | $\lvert z \rvert > 4$ |
| Time stop | held for 3 × half-life |

Signals use day $t$'s close and fill at day $t+1$'s close. β is frozen while a trade is
open. Costs are 0.1% of traded value per leg per side (an assumption).

**Breakdown model.** A pair-window is labelled *failed* if it hit a stop-loss. Features
from the formation window: p-value, half-life, β change between window halves, spread
volatility. Logistic regression trained only on windows whose outcome was already known,
compared against trading all pairs, a lowest-p-value filter and 1,000 random filters.

## Experiments

All run after the main study, with rules written down before each run and every variant
saved. Both periods had already been seen, so these are exploratory.

1. **Rolling β** (`experiments/rolling_beta.py`): six variants; primary 120-day window.
   Results in `results/experiments/rolling_beta.csv`.
2. **Expanded universe** (`experiments/expanded_universe.py`): pharma, autos, FMCG, power
   and NBFCs (29 stocks, 75 pairs), same frozen rules. New sectors made +1.06% a year in
   2018–2024 but −3.68% in 2025–2026.
3. **Robustness heatmaps** (`experiments/robustness.py`): entry × exit, entry × stop and
   formation length × p-value cut-off. Robust was defined as ≥ 75% of cells profitable with
   the base cell's neighbours agreeing.
4. **Expanding training window** (`experiments/expanding_window.py`): learn on 2016–2017 and
   trade 2018, learn on 2016–2018 and trade 2019, and so on to 2026, compared with the rolling
   design on the same years. Neither design was consistently better (see below).

![Entry x stop heatmap](results/figures/heatmap_entry_stop.png)

**Expanding vs rolling window.** With the original 63 pairs, the expanding design did better
in 2018–2024 (+0.25% vs −1.44% a year) but worse in 2025–2026 (−0.93% vs +0.17%), and it
had a deeper drawdown (−19.9% vs −14.8%) because it selected fewer pairs (36 vs 90). Year by
year, each design won about half the time, and both lost heavily in 2020. Learning from more
history did not reduce breakdowns: 54% of expanding-window trades in 2025–2026 hit the stop.
The model again showed no skill (AUC 0.37 on 78 labels, all 138 pairs). Conclusion: the
negative result does not depend on the choice of training window.

![Expanding vs rolling](results/figures/expanding_vs_rolling.png)

5. **Kalman-filter hedge ratio** (`experiments/kalman.py`): α and β follow random walks and
   are updated every day; the signal is the one-day-ahead forecast error divided by its
   standard deviation, so it uses only past prices. Primary δ = 10⁻⁴, also 10⁻⁵ and 10⁻³.
   The faster β adapts, the fewer trades it makes (118 → 87 → 50 → 16), because the filter
   absorbs the divergence it is supposed to trade. Losses shrink but the stop-loss share
   rises to 50%: a moving β does not stop pairs from breaking.
6. **Distance-method baseline** (`experiments/distance.py`): the classic rule from Gatev,
   Goetzmann & Rouwenhorst (2006). Scale both prices to 1, pick the 6 pairs per window with the
   smallest sum of squared differences, open at 2σ, close when the prices cross, no stop.
   It returned +0.80% a year in 2018–2024 and +0.43% held-back, against −1.44% and +0.17% for
   cointegration. The gap is small and Sharpe stays below 0.2, but on this sample the
   cointegration test did not pick better pairs than simple price distance.
7. **Johansen cross-check** (`experiments/johansen.py`): Engle-Granger depends on which stock
   is regressed on which. Of 110 pair-windows that passed with A on B, only 76 also passed
   with B on A, and 80 passed the Johansen trace test (which treats both stocks the same).
   Trading only the pairs both tests accept lost more in 2018–2024 (−2.42% a year) but made
   +4.52% in 2025–2026 (12 selections). With results flipping between periods, there is no
   evidence the stricter screen helps.

| Method, annual return | 2018–2024 | 2025 – Nov 2026 |
|---|---|---|
| Cointegration, fixed β (main study) | −1.44% | +0.17% |
| Rolling β, 120 days | −0.74% | +0.44% |
| Kalman β, δ = 10⁻⁴ | −0.86% | +0.11% |
| Distance method, top 6 | +0.80% | +0.43% |
| Engle-Granger and Johansen agree | −2.42% | +4.52% |

## Project structure

```text
pairs-trading-project/
├── config.yaml                 # every setting: stocks, dates, thresholds, costs
├── FORWARD_TEST.md             # rules for the forward test, fixed in advance
├── pairs_breakdown/            # the package
│   ├── data.py                 # download, save raw, clean, quality report
│   ├── windows.py              # rolling formation / observation windows
│   ├── features.py             # beta, half-life, beta change, spread volatility
│   ├── screening.py            # Engle-Granger test on every pair in every window
│   ├── backtest.py             # trade simulator and performance metrics
│   ├── model.py                # breakdown labels and walk-forward logistic regression
│   ├── holdout.py              # one-time held-back test (refuses to rerun)
│   ├── forward.py              # forward test on data after Nov 2026 (FORWARD_TEST.md)
│   ├── report.py, charts.py    # screening PDF and figures
│   ├── dashboard.py            # builds the interactive page in docs/
│   ├── dashboard_template.html # layout and charts of that page
│   └── experiments/            # rolling β, expanded universe, robustness, expanding window,
│                               #   Kalman β, distance baseline, Johansen cross-check
├── docs/index.html             # interactive dashboard (GitHub Pages)
├── scripts/run_pipeline.py     # runs everything in order
├── tests/                      # 33 tests: leaks, hand-calculated trades, cleaning, filters
├── results/                    # CSV tables, figures/, final/ (held-back), experiments/,
│                               #   data_fingerprint.json (hash of the price data used)
├── .github/workflows/tests.yml # lint + tests on every push
├── requirements.txt            # exact package versions used for the results
└── data/                       # raw and cleaned prices (not committed)
```

## Quick start

```bash
pip install -r requirements.txt
python3 scripts/run_pipeline.py                  # main study
python3 scripts/run_pipeline.py --experiments    # plus experiments
python3 -m pytest                                # tests
```

The first run downloads prices from Yahoo Finance into `data/raw/`; later runs reuse the
saved file, and a fresh download may differ slightly. The held-back test has already been
run and will not run again. `make test`, `make pipeline`, `make experiments` and `make dashboard` are shortcuts.

## Limitations

- Yahoo Finance data, not cross-checked against NSE. Two copied days were removed.
- Today's stock list, so survivorship bias (stronger in the expanded large-cap list).
- Cash prices stand in for futures: no lot sizes, margin, contract roll or short-selling limits.
- Flat cost assumption; Sharpe without a risk-free rate; equal weights, no compounding.
- Small samples; overlapping windows; pairs share stocks.
- The failure definition was finalised after seeing the development backtest.
- The last window (Jul – Nov 2026) is cut short by the data.

## Next steps

- Survivorship check: rerun on the stocks that were in the Nifty 50 at the start of 2016,
  using point-in-time index membership from NSE.
- Run the forward test in [`FORWARD_TEST.md`](FORWARD_TEST.md) each window from January 2027.
- Test the observation that short half-life pairs failed more often, on data after Nov 2026.
- Real futures data with lot sizes, margin and roll.
- Event-based features such as earnings dates.

## References

- Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction:
  representation, estimation, and testing. *Econometrica*, 55(2).
- Gatev, E., Goetzmann, W. N. and Rouwenhorst, K. G. (2006). Pairs trading: performance of a
  relative-value arbitrage rule. *Review of Financial Studies*, 19(3).
- Vidyamurthy, G. (2004). *Pairs Trading: Quantitative Methods and Analysis*. Wiley.
- Johansen, S. (1991). Estimation and hypothesis testing of cointegration vectors in Gaussian
  vector autoregressive models. *Econometrica*, 59(6).
- Chan, E. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
- Avellaneda, M. and Lee, J.-H. (2010). Statistical arbitrage in the US equities market.
  *Quantitative Finance*, 10(7).
