# Serving

## The API

FastAPI with ONNX Runtime (`src/barahai/serve/app.py`). The API is **stateless**: each
request carries the moves played so far and the server replays and validates them with the
rules engine, so a restart never breaks a game.

| Endpoint | What it does |
|---|---|
| `POST /api/move` | the model's move: network only (`policy`) or with search (`search`) |
| `POST /api/analyse` | evaluation bar and the model's top moves |
| `POST /api/state` | board, side to move, legal moves, result |
| `POST /api/games`, `GET /api/games/{id}` | record a finished game; replay a recorded one |
| `GET /api/leaderboard`, `GET /api/stats` | results per player and per model version |
| `GET /api/shadow` | shadow model agreement |
| `GET /api/quality` | calibration of each model on real games |
| `GET /api/model`, `GET /api/health` | loaded versions; liveness |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | interactive API documentation |

## Why ONNX

Training needs PyTorch (about 2 GB); serving only runs the network forwards. The models are
exported to ONNX and run with ONNX Runtime (about 30 MB), so the image is small, starts fast
and needs no GPU. Every export is checked against PyTorch before it is used.

## Containers

The `Dockerfile` has two stages: the first installs the package with its serving
dependencies into a virtual environment; the second copies only that environment and the
model files into a clean `python:3.12-slim` image. It runs as a non-root user, has a health
check, and records the git commit and model version as labels.

`compose.yaml` runs four containers:

| Container | Job |
|---|---|
| `api` | FastAPI, both ONNX models, the SQLite games database on a volume |
| `caddy` | the only public entry (ports 80/443): automatic HTTPS, `/grafana` to Grafana, the rest to the API |
| `prometheus` | scrapes `/metrics` every 15 s and keeps 7 days (`monitoring` profile) |
| `grafana` | dashboards, provisioned from files in `deploy/grafana` (`monitoring` profile) |

Each container has a memory limit and restarts on failure; Caddy starts only once the API
is healthy.

## Shadow deployment

The image carries two models. The **champion** answers every move. The **shadow** (the
previous champion) scores the same position **after the response is sent**, so the player
never waits for it and never sees its move. Whether they agree, and how long each takes, are
recorded as metrics and as totals in the database (`/api/shadow`), kept per champion/shadow
pair across restarts.

## Calibration on real games

When a finished game is recorded, every loaded model rates each of its positions: the
value is read as an expected score `p = (value + 1) / 2` for the side to move. Once the game
is over the real score is known (1 win, 0.5 draw, 0 loss), a **delayed label**.

* **Brier score:** mean of `(p − score)²`; 0 is perfect. It is compared with a baseline that
  always predicts the average result.
* **ECE (expected calibration error):** positions are grouped by `p` into 10 bins; the gaps
  between mean prediction and mean result are averaged by bin size.

`/api/quality` reports both per model version with a reliability table; below 200 positions
the result is flagged as too little data.
