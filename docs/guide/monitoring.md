# Monitoring

## How the numbers flow

1. The API counts what it does and exposes the current totals at `/metrics`.
2. **Prometheus** reads that page every 15 seconds and stores each value with its time
   (7 days kept).
3. **Grafana** (at `/grafana`) queries Prometheus and draws the dashboard, which is
   provisioned from `deploy/grafana`, so it is versioned with the code.

Metric types: **counters** only increase (moves, games; they restart at 0 with the API, and
queries use `rate()` or `increase()`), **gauges** go up and down (loaded models, calibration),
**histograms** sort values into buckets (move time) so percentiles can be computed: p50 is the
time half the moves beat, p95 the time 95% beat.

## The dashboard

| Panel | Answers |
|---|---|
| Models loaded | which champion and shadow versions are serving |
| Shadow agreement rate | how often the shadow model picks the champion's move (last hour) |
| Games recorded | finished games since the API last started |
| Requests per second | current traffic |
| Move latency p50 / p95 | how long a move takes, per model |
| Moves per minute | traffic per model and mode (search or network only) |
| HTTP requests by route | which endpoints are called, and their status codes |
| Game results | human wins, model wins and draws per hour |
| Calibration: Brier score | each version's Brier score on real games against the baseline |
| Calibration error (ECE) | how well each version's confidence matches results |
| Positions rated | how much data the calibration rests on |

## Drift detection

Once a week the Drift check workflow downloads the latest database backup and describes
every live game and every training game by the same features: game length, captures per
turn, beads left at the end, the bead gap in each position, the opening move and how the game
ended. Each feature is compared with the **population stability index** (PSI): the training
values are split into 10 equal-size bins, and `Σ (live − train) · ln(live / train)` is taken
over the bins. Below 0.1 means no change, 0.1–0.25 watch, above 0.25 drift. With fewer than
30 live games the result is "insufficient data".

On drift, the workflow opens (or comments on) a GitHub issue. Retraining stays a human
decision: add the games to the data, run `dvc repro`, and the new model must still pass the
SPRT, CI and the deploy approval.
