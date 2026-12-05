"""FastAPI inference server for the BarahAI model.

The API is **stateless**: every request carries the game so far as a list of
action ids, and the server replays it with the rules engine. That keeps the
server simple, lets it run several workers, and means a restart loses nothing.

* ``POST /api/state``    board, side to move, legal moves, result
* ``POST /api/move``     the model's move (policy only, or network-guided search)
* ``POST /api/analyse``  evaluation bar value and the model's top moves
* ``POST /api/games``    record a finished game (validated by replaying it)
* ``GET  /api/games/{id}`` a recorded game, move by move (for the replay viewer)
* ``GET  /api/leaderboard`` named players' results against each model version
* ``GET  /api/model``    which model versions are loaded
* ``GET  /api/shadow``   how often the shadow model agrees with the champion
* ``GET  /api/quality``  how well each model's value head predicts real game results
* ``GET  /api/health``   liveness and readiness
* ``GET  /metrics``      Prometheus metrics
* ``GET  /``             the web page to play against the model
* ``GET  /docs``         interactive API documentation (OpenAPI)

Shadow deployment: the champion's move is always the one returned. If a
shadow model is present (the registry's challenger, or the previous champion
right after a promotion) it scores the same position **after** the response is
sent, so it never adds latency for the player. Whether it agreed with the
champion and how long it took are recorded as metrics (and summarised at
``GET /api/shadow``), so two models can be compared on real traffic.

Model quality in production: when a finished game is recorded, every loaded
model rates each of its positions, and those ratings are checked against the
real result (see ``quality.py``). That gives a calibration score per version
from real players' games, not just from the offline evaluation.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from ..engine import GameState, IllegalMoveError, group_turns, square_name
from ..inference import OnnxAgent, move_probabilities
from ..search import SearchAgent
from . import quality

MODEL_DIR = Path(os.environ.get("BARAHAI_MODEL_DIR", "models/serve"))
DB_PATH = Path(os.environ.get("BARAHAI_DB", "data/games.db"))
STATIC = Path(__file__).parent / "static"
MAX_ACTIONS = 1500
COLOURS = ("carnelian", "turquoise")

INFERENCE = Histogram(
    "barahai_inference_seconds",
    "Time to choose a move",
    ["role", "mode"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
MOVES = Counter("barahai_moves_total", "Moves chosen by the model", ["role", "version", "mode"])
SHADOW = Counter("barahai_shadow_agreement_total", "Shadow model agreed with the champion's move", ["agree"])
MODEL_INFO = Gauge("barahai_model_info", "Loaded model versions (value is always 1)", ["role", "version"])
GAMES = Counter("barahai_games_total", "Finished games recorded", ["result", "mode"])
BRIER = Gauge("barahai_calibration_brier", "Brier score of the value head on recorded games (lower is better)",
              ["version"])
BRIER_BASE = Gauge("barahai_calibration_brier_baseline", "Brier score of always predicting the average result",
                   ["version"])
ECE = Gauge("barahai_calibration_ece", "Expected calibration error of the value head on recorded games", ["version"])
RATED = Gauge("barahai_calibration_positions", "Positions from recorded games rated by each model", ["version"])


class Model:
    def __init__(self, role: str, version: str, path: Path) -> None:
        self.role, self.version, self.path = role, version, path
        self.net = OnnxAgent(str(path), threads=1, name=role)


def load_models(model_dir: Path) -> dict[str, Model]:
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    models = {}
    for role in ("champion", "shadow"):
        entry = manifest.get(role)
        if entry:
            models[role] = Model(role, str(entry["version"]), model_dir / entry["file"])
            MODEL_INFO.labels(role, str(entry["version"])).set(1)
    if "champion" not in models:
        raise RuntimeError(f"no champion in {model_dir / 'manifest.json'}")
    return models


def init_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS games (id INTEGER PRIMARY KEY, played_at REAL, model_version TEXT,"
            " human_colour TEXT, mode TEXT, winner TEXT, reason TEXT, turns INTEGER, actions TEXT, player TEXT)"
        )
        # Databases created before the leaderboard have no player column.
        if "player" not in {row[1] for row in db.execute("PRAGMA table_info(games)")}:
            db.execute("ALTER TABLE games ADD COLUMN player TEXT")
        quality.init(db)
        # Shadow agreement per champion/shadow pair, kept across restarts and deploys.
        db.execute("CREATE TABLE IF NOT EXISTS shadow_totals (champion TEXT, shadow TEXT, moves INTEGER,"
                   " agreed INTEGER, PRIMARY KEY (champion, shadow))")


STATE: dict = {}
DB_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["models"] = load_models(MODEL_DIR)
    init_db(DB_PATH)
    publish_quality()
    yield
    STATE.clear()


app = FastAPI(
    title="BarahAI inference API",
    description="Play Barah Goti (12 Beads) against a reinforcement-learning model.",
    version="0.3.0",
    lifespan=lifespan,
)
Instrumentator(excluded_handlers=["/metrics", "/api/health"]).instrument(app).expose(app, include_in_schema=False)


# --- schemas -----------------------------------------------------------------


class GameIn(BaseModel):
    actions: list[int] = Field(default_factory=list, max_length=MAX_ACTIONS, description="Action ids played so far")


class MoveIn(GameIn):
    mode: Literal["policy", "search"] = Field("search", description="policy: network only; search: guided search")
    simulations: int = Field(100, ge=1, le=800, description="Search simulations (search mode only)")


class GameRecordIn(GameIn):
    human_colour: Literal["carnelian", "turquoise"]
    mode: Literal["policy", "search"] = "search"
    player: str | None = Field(None, pattern=r"^[A-Za-z0-9]{1,20}$",
                               description="Name for the leaderboard: 1-20 letters or digits")


class MoveOut(BaseModel):
    action: int
    src: str
    dst: str
    captured: str | None
    notation: str
    value: float = Field(description="Position value for the side that moved, from -1 (losing) to 1 (winning)")
    model_version: str
    mode: str
    latency_ms: float
    shadow: dict | None = None


# --- helpers -----------------------------------------------------------------


def replay(actions: list[int]) -> GameState:
    s = GameState.new()
    try:
        for a in actions:
            s = s.apply(a)
    except IllegalMoveError as e:
        raise HTTPException(status_code=422, detail=f"illegal move sequence: {e}") from e
    return s


def describe_state(s: GameState, actions: list[int]) -> dict:
    states = [GameState.new()]
    for a in actions:
        states.append(states[-1].apply(a))
    turns = group_turns(states[:-1], actions) if actions else []
    legal = []
    for a in s.legal_actions():
        m = s.describe(a)
        legal.append({
            "action": a,
            "src": m.src,
            "dst": m.dst,
            "captured": m.captured,
        })
    return {
        "board": [s.piece_at(i) for i in range(25)],
        "turn": COLOURS[s.turn],
        "chain": s.chain,
        "counts": {COLOURS[0]: s.count(0), COLOURS[1]: s.count(1)},
        "quiet_turns": s.quiet,
        "turn_number": s.turn_no,
        "result": None if s.result is None else {
            "winner": None if s.result.winner is None else COLOURS[s.result.winner],
            "reason": s.result.reason,
        },
        "legal": legal,
        "history": [{"player": COLOURS[t.player], "notation": t.notation()} for t in turns],
    }


def choose_move(model: Model, s: GameState, mode: str, simulations: int) -> tuple[int, float, float]:
    """(action, value for the mover, seconds)."""
    t0 = time.perf_counter()
    if mode == "search" and len(s.legal_actions()) > 1:
        agent = SearchAgent(model.net, simulations=simulations)
        a = agent.act(s)
        value = agent.last_value
    else:
        logits, value = model.net.evaluate(s)
        probs = move_probabilities(logits, s)
        a = max(probs, key=probs.get)
    dt = time.perf_counter() - t0
    INFERENCE.labels(model.role, mode).observe(dt)
    MOVES.labels(model.role, model.version, mode).inc()
    return a, value, dt


# --- routes ------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict:
    models = STATE.get("models", {})
    return {"status": "ok" if models else "starting", "models": {r: m.version for r, m in models.items()}}


@app.get("/api/model")
def model_info() -> dict:
    return {
        r: {"version": m.version, "file": m.path.name, "has_value_head": m.net.has_value}
        for r, m in STATE["models"].items()
    }


@app.get("/api/shadow")
def shadow_summary() -> dict:
    """How often the shadow model agreed with the champion, for the loaded pair of versions.

    Stored in the database, so the totals survive restarts and redeploys of the same pair.
    """
    models = STATE["models"]
    champion = models["champion"].version
    shadow = models["shadow"].version if "shadow" in models else None
    with sqlite3.connect(DB_PATH) as db:
        row = db.execute("SELECT moves, agreed FROM shadow_totals WHERE champion = ? AND shadow = ?",
                         (champion, shadow)).fetchone()
    moves, agreed = row or (0, 0)
    return {
        "champion": champion,
        "shadow": shadow,
        "moves": moves,
        "agreed": agreed,
        "agreement": round(agreed / moves, 4) if moves else None,
    }


@app.post("/api/state")
def state(game: GameIn) -> dict:
    return describe_state(replay(game.actions), game.actions)


def score_shadow(model: Model, s: GameState, champion_action: int, mode: str, simulations: int) -> None:
    """Let the shadow model choose a move for the same position and record whether it agreed."""
    b, _, _ = choose_move(model, s, mode, simulations)
    agree = b == champion_action
    SHADOW.labels(str(agree).lower()).inc()
    champion = STATE["models"]["champion"].version
    with DB_LOCK, sqlite3.connect(DB_PATH) as db:
        db.execute(
            "INSERT INTO shadow_totals (champion, shadow, moves, agreed) VALUES (?, ?, 1, ?)"
            " ON CONFLICT (champion, shadow) DO UPDATE SET moves = moves + 1, agreed = agreed + excluded.agreed",
            (champion, model.version, int(agree)),
        )


@app.post("/api/move", response_model=MoveOut)
def move(req: MoveIn, background: BackgroundTasks) -> MoveOut:
    s = replay(req.actions)
    if s.is_terminal:
        raise HTTPException(status_code=409, detail="the game is over")
    models = STATE["models"]
    champ = models["champion"]
    a, value, dt = choose_move(champ, s, req.mode, req.simulations)
    shadow = None
    if "shadow" in models:
        # Scored after the response is sent, so the shadow model never slows the player down.
        background.add_task(score_shadow, models["shadow"], s, a, req.mode, req.simulations)
        shadow = {"version": models["shadow"].version, "scored": "in the background"}
    m = s.describe(a)
    sep = "x" if m.captured is not None else "-"
    return MoveOut(
        action=a,
        src=square_name(m.src),
        dst=square_name(m.dst),
        captured=None if m.captured is None else square_name(m.captured),
        notation=f"{square_name(m.src)}{sep}{square_name(m.dst)}",
        value=round(value, 4),
        model_version=champ.version,
        mode=req.mode,
        latency_ms=round(dt * 1000, 2),
        shadow=shadow,
    )


@app.post("/api/analyse")
def analyse(game: GameIn, top: int = 3) -> dict:
    s = replay(game.actions)
    if s.is_terminal:
        w = s.result.winner
        bar = 0.0 if w is None else (1.0 if w == 0 else -1.0)
        return {"carnelian_value": bar, "top_moves": []}
    champ = STATE["models"]["champion"]
    logits, value = champ.net.evaluate(s)
    probs = move_probabilities(logits, s)
    best = sorted(probs.items(), key=lambda kv: -kv[1])[: max(1, min(top, 10))]
    moves = []
    for a, p in best:
        m = s.describe(a)
        moves.append({"action": a, "from": square_name(m.src), "to": square_name(m.dst), "probability": round(p, 4)})
    return {"carnelian_value": round(value if s.turn == 0 else -value, 4), "top_moves": moves,
            "model_version": champ.version}


def publish_quality() -> dict:
    with sqlite3.connect(DB_PATH) as db:
        rep = quality.report(db)
    for version, q in rep.items():
        if q["positions"]:
            BRIER.labels(version).set(q["brier"])
            BRIER_BASE.labels(version).set(q["brier_baseline"])
            ECE.labels(version).set(q["ece"])
            RATED.labels(version).set(q["positions"])
    return rep


def rate_recorded_game(game_id: int, actions: list[int]) -> None:
    """Every loaded model rates each position of the finished game (runs after the response is sent)."""
    rated = [(m, quality.rate_game(m.net, actions)) for m in STATE["models"].values() if m.net.has_value]
    with DB_LOCK, sqlite3.connect(DB_PATH) as db:
        for m, rows in rated:
            quality.save(db, game_id, m.version, m.role, rows)
    publish_quality()


@app.get("/api/quality")
def quality_summary() -> dict:
    """Calibration of each model version's value head on the recorded games (delayed labels)."""
    models = STATE["models"]
    return {
        "loaded": {r: m.version for r, m in models.items()},
        "min_positions": quality.MIN_POSITIONS,
        "versions": publish_quality(),
    }


@app.post("/api/games", status_code=201)
def record_game(game: GameRecordIn, background: BackgroundTasks) -> dict:
    s = replay(game.actions)
    if not s.is_terminal:
        raise HTTPException(status_code=422, detail="the game is not finished")
    human = COLOURS.index(game.human_colour)
    w = s.result.winner
    result = "draw" if w is None else ("human_win" if w == human else "model_win")
    GAMES.labels(result, game.mode).inc()
    version = STATE["models"]["champion"].version
    with DB_LOCK, sqlite3.connect(DB_PATH) as db:
        cur = db.execute(
            "INSERT INTO games (played_at, model_version, human_colour, mode, winner, reason, turns, actions, player)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), version, game.human_colour, game.mode,
             None if w is None else COLOURS[w], s.result.reason, s.turn_no, json.dumps(game.actions), game.player),
        )
    background.add_task(rate_recorded_game, cur.lastrowid, game.actions)
    return {"id": cur.lastrowid, "result": result, "model_version": version}


@app.get("/api/games/{game_id}")
def get_game(game_id: int) -> dict:
    """A recorded game, with every move described so a client can replay it step by step."""
    with sqlite3.connect(DB_PATH) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM games WHERE id = ?", (game_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"no game with id {game_id}")
    game = dict(row)
    game["actions"] = json.loads(game["actions"])
    s, moves = GameState.new(), []
    for a in game["actions"]:
        m = s.describe(a)
        moves.append({"action": a, "player": COLOURS[s.turn], "src": m.src, "dst": m.dst, "captured": m.captured})
        s = s.apply(a)
    game["moves"] = moves
    return game


@app.get("/api/stats")
def stats() -> dict:
    with sqlite3.connect(DB_PATH) as db:
        rows = db.execute(
            "SELECT model_version, winner = human_colour, winner IS NULL, COUNT(*) FROM games GROUP BY 1, 2, 3"
        ).fetchall()
    out: dict = {}
    for version, human_won, draw, n in rows:
        d = out.setdefault(version, {"games": 0, "human_wins": 0, "model_wins": 0, "draws": 0})
        d["games"] += n
        key = "draws" if draw else ("human_wins" if human_won else "model_wins")
        d[key] += n
    return out


@app.get("/api/leaderboard")
def leaderboard(limit: int = 20) -> list[dict]:
    """Named players' results against each model version, best score first.

    score = (wins + draws / 2) / games, from the human's side.
    """
    with sqlite3.connect(DB_PATH) as db:
        rows = db.execute(
            # winner = human_colour is NULL for a draw, so a player with only draws would sum to NULL.
            "SELECT player, model_version, COUNT(*), SUM(COALESCE(winner = human_colour, 0)), SUM(winner IS NULL)"
            " FROM games WHERE player IS NOT NULL GROUP BY player, model_version"
        ).fetchall()
    board = []
    for player, version, games, wins, draws in rows:
        board.append({
            "player": player, "model_version": version, "games": games, "wins": wins, "draws": draws,
            "losses": games - wins - draws, "score": round((wins + draws / 2) / games, 4),
        })
    board.sort(key=lambda r: (-r["score"], -r["games"], r["player"].lower()))
    return board[: max(1, min(limit, 100))]


if STATIC.exists():
    app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
