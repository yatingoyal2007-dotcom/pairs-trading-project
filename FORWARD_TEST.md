# Forward test: rules fixed before the data exists

Written on 10 December 2026. The price data used so far ends on 30 November 2026,
and every result in this repository has been seen. Any new rule picked now would be
picked *after* looking at those results, so it can only be tested fairly on later data.
This file fixes the rules in advance. The git history and the public GitHub repository
date it. The code is [`pairs_breakdown/forward.py`](pairs_breakdown/forward.py).

## The question

Does trading **fewer, stronger pairs** do better than trading every pair that passes
the screen? The development data gave mixed answers (see "Why the curve is negative"
in the README), so this is an open question, not a claim.

## Rules (not to be changed)

| | |
|---|---|
| Universe | The original 30 stocks and 63 same-sector pairs in `config.yaml` |
| Windows | 24-month formation, then 6-month trading. The first trading window is **1 Jan – 30 Jun 2027**, then every 6 months |
| **Primary rule: top 3 by p-value** | Of the pairs the main study would select (Engle-Granger p < 0.05, β > 0), trade only the 3 with the lowest p-value. If fewer than 3 pass, trade those |
| Comparison 1: all selected | The main study's rule, unchanged |
| Comparison 2: distance top 6 | The 6 closest pairs by price distance, paper rules (open at 2σ, close at the crossing, no stop) |
| Trading | Same as the main study: entry 2, exit 0.5, stop 4, time stop 3 half-lives, next-close fills, 0.1% per leg per side, equal weight per pair, no compounding |
| Data | A fresh Yahoo Finance download, cleaned by the same code |

## Procedure

1. **Picks.** In the first week of each trading window, run
   `python3 -m pairs_breakdown.forward picks`. It uses formation data only, saves
   `results/forward/picks_<date>.csv`, and refuses to redo a window. Commit and push
   the file straight away, so its date is public before the trading results are known.
   Picks recorded more than a month after the window starts will be reported as late.
2. **Results.** After the window ends, run `python3 -m pairs_breakdown.forward results`.
   It trades the saved picks (not ones recomputed later), saves
   `results/forward/results_<date>.csv`, and updates `results/forward/summary.csv`.
3. **Report every window**, good or bad, in the README.

## How it will be judged

Decided now, before any result:

- One 6-month window is too short to judge anything; it will be reported as it is, without a conclusion.
- The verdict comes after **four windows (January 2027 – December 2028)**.
- The primary rule **succeeds** only if its total return over the four windows, after
  costs, is both above zero and above "all selected". Anything else counts as a failure
  and is written up as one.
- Even a success is weak evidence: four windows hold about 12 pair-windows. It would justify
  more testing, not real money.

## What would break this test

Changing any rule above, skipping a window, or re-running picks after seeing trading data.
A new idea gets its own file with its own start date. These rules stay as they are.
