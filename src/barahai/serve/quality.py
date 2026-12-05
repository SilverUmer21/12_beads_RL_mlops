"""Model quality on real games: is the value head calibrated?

When a game is recorded, every model loaded on the server rates each position
of that game: its value head says how good the position is for the side to
move, from -1 (lost) to 1 (won). Once the game is over the true result is
known, so each rating can be checked against it. This is the delayed label:
the "correct answer" for a position arrives only when the game ends.

The value is read as an expected score, ``p = (value + 1) / 2``, and compared
with the score the side to move actually got: 1 for a win, 0 for a loss and
0.5 for a draw (the same scoring as the Elo and SPRT numbers).

* **Brier score**: mean of ``(p - score)^2``. 0 is perfect. A model that always
  predicts the average score gets ``brier_baseline``; a useful model must beat it.
* **ECE** (expected calibration error): positions are put in 10 bins by ``p``;
  in each bin the mean prediction is compared with the mean real score, and the
  gaps are averaged, weighted by bin size. 0 means "when it says 70%, the side
  to move really scores 70%".
"""

from __future__ import annotations

import sqlite3

from ..engine import GameState

BINS = 10
MIN_POSITIONS = 200  # below this the numbers are reported but flagged as too few


def init(db: sqlite3.Connection) -> None:
    db.execute(
        "CREATE TABLE IF NOT EXISTS predictions (game_id INTEGER, model_version TEXT, role TEXT, ply INTEGER,"
        " p REAL, score REAL, PRIMARY KEY (game_id, model_version, ply))"
    )


def rate_game(net, actions: list[int]) -> list[tuple[int, float, float]]:
    """(ply, predicted score, real score) for every position of a finished game, side to move's view."""
    states = [GameState.new()]
    for a in actions:
        states.append(states[-1].apply(a))
    winner = states[-1].result.winner
    rows = []
    for ply, s in enumerate(states[:-1]):
        _, value = net.evaluate(s)
        p = min(1.0, max(0.0, (float(value) + 1) / 2))
        score = 0.5 if winner is None else float(winner == s.turn)
        rows.append((ply, p, score))
    return rows


def save(db: sqlite3.Connection, game_id: int, version: str, role: str, rows) -> None:
    db.executemany(
        "INSERT OR REPLACE INTO predictions (game_id, model_version, role, ply, p, score) VALUES (?, ?, ?, ?, ?, ?)",
        [(game_id, version, role, ply, p, score) for ply, p, score in rows],
    )


def calibration(pairs: list[tuple[float, float]]) -> dict:
    """Brier score, the constant-prediction baseline, ECE and the reliability table for (p, score) pairs."""
    n = len(pairs)
    if n == 0:
        return {"positions": 0, "brier": None, "brier_baseline": None, "ece": None, "bins": [], "enough_data": False}
    mean_score = sum(s for _, s in pairs) / n
    brier = sum((p - s) ** 2 for p, s in pairs) / n
    baseline = sum((mean_score - s) ** 2 for _, s in pairs) / n
    bins = [[0, 0.0, 0.0] for _ in range(BINS)]
    for p, s in pairs:
        b = bins[min(int(p * BINS), BINS - 1)]
        b[0] += 1
        b[1] += p
        b[2] += s
    table, ece = [], 0.0
    for i, (k, sp, ss) in enumerate(bins):
        if k:
            ece += k / n * abs(sp / k - ss / k)
            table.append({"from": i / BINS, "to": (i + 1) / BINS, "positions": k,
                          "predicted": round(sp / k, 4), "actual": round(ss / k, 4)})
    return {
        "positions": n,
        "brier": round(brier, 4),
        "brier_baseline": round(baseline, 4),
        "ece": round(ece, 4),
        "bins": table,
        "enough_data": n >= MIN_POSITIONS,
    }


def report(db: sqlite3.Connection) -> dict:
    """Calibration per model version, over every rated position of every recorded game."""
    out = {}
    versions = db.execute(
        "SELECT model_version, COUNT(DISTINCT game_id) FROM predictions GROUP BY model_version"
    ).fetchall()
    for version, games in versions:
        pairs = db.execute("SELECT p, score FROM predictions WHERE model_version = ?", (version,)).fetchall()
        out[version] = {"games": games, **calibration(pairs)}
    return out
