# Load test (k6)

How the inference API behaves under load. Script: [`scripts/loadtest.js`](https://github.com/SilverUmer21/12_beads_RL_mlops/blob/main/scripts/loadtest.js).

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

Run on 28 November 2026, 21:59–22:07 (UTC+5), against `https://13-237-219-175.sslip.io`
(one EC2 instance in `ap-southeast-2`, Sydney, serving champion v3 with v2 in shadow mode).
The k6 client ran on a laptop in Pakistan. Each level ran for 2 minutes, one after another.

Requests per second is `http_reqs`. Latencies are for `/api/move`
(`http_req_duration{name:move}`), measured by the client, so they include the network.

| VUs | Requests/s | p50 | p95 | p99 | Max | Error rate | Thresholds |
|--:|--:|--:|--:|--:|--:|--:|---|
| 1 | 1.85 | 443 ms | 1,219 ms | 1,787 ms | 1,923 ms | 1.79% (5 of 279) | both failed |
| 5 | 8.83 | 566 ms | 1,428 ms | 2,022 ms | 3,163 ms | 0.00% (0 of 1,333) | latency failed |
| 10 | 11.85 | 909 ms | 2,129 ms | 3,094 ms | 5,590 ms | 0.00% (0 of 1,790) | latency failed |

### Server-side view (Grafana)

![Grafana dashboard during the three runs](load-test-grafana.png)

The dashboard covers 21:58:30–22:08:30. Time to choose a move on the server
(`barahai_inference_seconds`, excluding the network):

| Phase | Champion p50 | Champion p95 | Shadow p95 |
|---|--:|--:|--:|
| 1 VU (22:00–22:02) | about 50 ms | about 100 ms | about 100 ms |
| 5 VUs (22:02–22:05) | about 80 ms | about 250 ms | about 430 ms |
| 10 VUs (22:05–22:07) | about 170 ms | about 750 ms | about 850 ms |

Requests per second rose from about 2 to 13 (Prometheus, `sum(rate(http_requests_total[1m]))`),
moves per minute peaked at about 300 per model, and the shadow model agreed with the champion
on 57% of moves.

### What the numbers mean

* **The network takes most of the 500 ms budget.** A TCP connection from the test laptop to
  the Sydney server took 316 ms (median of 10 `curl` measurements), so every request pays
  about 320 ms before the server does anything. `/api/state` does almost no work, yet its
  median was about 430 ms. With 1 VU the server needed only about 100 ms (p95) per move, so
  the p95 threshold of 500 ms cannot be met from this location even when the server is idle.
* **The server slows down under load.** Server-side p95 grows from about 100 ms to about
  750 ms between 1 and 10 VUs. The API runs as a single `uvicorn` process and the guided
  search is CPU-bound, so concurrent requests queue behind each other.
* **Shadow mode doubles the work.** Every `/api/move` runs the search twice, once for the
  champion and once for the shadow model, one after the other, before it responds. The
  player waits for both.
* **Errors.** No errors at 5 and 10 VUs. At 1 VU, five requests failed with
  `502 Bad Gateway` within 3 seconds (22:01:11–22:01:14), then everything recovered. A 502
  comes from the Caddy proxy when the API container does not answer, so this looks like a
  short API restart rather than overload, since it happened at the lightest load.

### Recommendations

1. Score the shadow model after the response is sent (FastAPI background task), so players
   wait only for the champion. That roughly halves the server time per move.
2. Run more than one API worker (one per CPU core of the instance), since the search is
   CPU-bound.
3. Repeat the test from inside `ap-southeast-2` (for example from the EC2 instance itself or
   AWS CloudShell) to measure the server without the intercontinental network, and apply
   the 500 ms threshold there.
4. Find the cause of the 502s at 22:01 in the API container logs (`docker compose logs api`).

## Local check of the script

To confirm the script works before the live run, it was run against a local server
(`uvicorn`, 2 workers, the small untrained test models from `scripts/make_test_bundle.py`,
a Windows laptop) with 2 VUs for 20 seconds. These are **not** production numbers: the test
models are much smaller than the real champion.

| VUs | Requests/s | `/api/move` p50 | p95 | p99 | Error rate | Games |
|--:|--:|--:|--:|--:|--:|--:|
| 2 | 34.7 | 161 ms | 233 ms | 280 ms | 0.00% | 8 |
