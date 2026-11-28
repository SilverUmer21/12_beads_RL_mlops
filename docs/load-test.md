# Load test (k6)

How the inference API behaves under load. Script: [`scripts/loadtest.js`](../scripts/loadtest.js).

## Method

Each k6 virtual user (VU) plays complete games the way the web page does:

1. `POST /api/state` with no actions (new game).
2. `POST /api/move` (mode `search`, 150 simulations, like the page) for the model's move;
   the model plays both sides.
3. `POST /api/state` with the new action list, and repeat from 2 until a result.

Because the API is stateless, every request replays the whole game, so later moves cost a
little more than early ones. That is part of what this test measures.

Thresholds (k6 exits non-zero if either fails):

| Metric | Threshold |
|---|---|
| Error rate (`http_req_failed`) | below 1% |
| p95 latency of `/api/move` | below 500 ms |

## Run it

Install k6 (https://grafana.com/docs/k6/latest/set-up/install-k6/), then run once per load
level, 2 minutes each:

```bash
k6 run -e BASE_URL=https://<site> -e VUS=1 scripts/loadtest.js
```
```bash
k6 run -e BASE_URL=https://<site> -e VUS=5 scripts/loadtest.js
```
```bash
k6 run -e BASE_URL=https://<site> -e VUS=10 scripts/loadtest.js
```

Keep the Grafana dashboard (`/grafana`) open during the 10-VU run and take a screenshot.

## Results: live site

To fill in after running against the deployed site. Requests per second is `http_reqs`;
latencies are for `/api/move` (`http_req_duration{name:move}`).

| VUs | Requests/s | p50 | p95 | p99 | Error rate | Thresholds |
|--:|--:|--:|--:|--:|--:|---|
| 1 | | | | | | |
| 5 | | | | | | |
| 10 | | | | | | |

Grafana screenshot: `docs/load-test-grafana.png`

## Local check of the script

To confirm the script works before the live run, it was run against a local server
(`uvicorn`, 2 workers, the small untrained test models from `scripts/make_test_bundle.py`,
a Windows laptop) with 2 VUs for 20 seconds. These are **not** production numbers: the test
models are much smaller than the real champion.

| VUs | Requests/s | `/api/move` p50 | p95 | p99 | Error rate | Games |
|--:|--:|--:|--:|--:|--:|--:|
| 2 | 34.7 | 161 ms | 233 ms | 280 ms | 0.00% | 8 |
