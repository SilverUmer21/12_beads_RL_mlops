"""Data drift: do the games played on the live site look like the training games?

The model learned from expert games between search bots (``data/raw/games.jsonl``).
Real players open differently, make different mistakes and reach different
positions. If the live games move far from what the model was trained on, its
offline results (Elo, puzzles) stop describing how it behaves in production.

Every game, training or live, is described by the same features:

* ``turns``              game length in turns
* ``captures_per_turn``  how sharp the game is
* ``beads_left``         beads left on the board at the end
* ``material_gap``       bead difference in every position of the game (position level)
* ``opening``            the first move (categorical)
* ``end``                how the game ended: captured_all, blocked, quiet, ... (categorical)

Each live feature is compared with the training feature using the **population
stability index** (PSI): split the training values into 10 bins of equal size,
count which share of the live values falls in each bin, and add up
``(live - train) * ln(live / train)``. The usual reading: below 0.1 no change,
0.1 to 0.25 a moderate change to watch, above 0.25 a large change.

With few live games PSI is noise, so below ``min_games`` the result is
"insufficient data" and nothing is flagged.

    python -m barahai.data.drift reference data/raw/games.jsonl reports/drift_reference.json
    python -m barahai.data.drift check reports/drift_reference.json games.db [--report out.md]
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

from ..engine import GameState

NUMERIC = ("turns", "captures_per_turn", "beads_left", "material_gap")
CATEGORICAL = ("opening", "end")
BINS = 10
EPS = 1e-4
WATCH, DRIFT = 0.1, 0.25
MIN_GAMES = 30


def game_features(actions: list[int]) -> dict:
    """Features of one finished game (replayed with the rules engine)."""
    s, captures, gaps = GameState.new(), 0, []
    for a in actions:
        gaps.append(abs(s.count(0) - s.count(1)))
        if s.describe(a).captured is not None:
            captures += 1
        s = s.apply(a)
    turns = max(1, s.turn_no)
    return {
        "turns": float(turns),
        "captures_per_turn": captures / turns,
        "beads_left": float(s.count(0) + s.count(1)),
        "material_gap": [float(g) for g in gaps],
        "opening": str(actions[0]) if actions else "none",
        "end": s.result.reason if s.result else "unfinished",
    }


def collect(games: list[list[int]]) -> dict[str, list]:
    values: dict[str, list] = {k: [] for k in NUMERIC + CATEGORICAL}
    for actions in games:
        f = game_features(actions)
        for k in NUMERIC + CATEGORICAL:
            v = f[k]
            values[k].extend(v if isinstance(v, list) else [v])
    return values


def _edges(xs: list[float]) -> list[float]:
    """Inner bin edges at the training deciles (duplicates removed for discrete features)."""
    xs = sorted(xs)
    cuts = {xs[min(len(xs) - 1, int(len(xs) * i / BINS))] for i in range(1, BINS)}
    return sorted(cuts)


def _bin(x: float, edges: list[float]) -> int:
    return sum(x >= e for e in edges)


def _shares(counts: list[int]) -> list[float]:
    n = sum(counts) or 1
    return [max(c / n, EPS) for c in counts]


def build_reference(games: list[list[int]]) -> dict:
    values = collect(games)
    ref: dict = {"games": len(games), "features": {}}
    for k in NUMERIC:
        edges = _edges(values[k])
        counts = [0] * (len(edges) + 1)
        for x in values[k]:
            counts[_bin(x, edges)] += 1
        ref["features"][k] = {"kind": "numeric", "edges": edges, "shares": _shares(counts)}
    for k in CATEGORICAL:
        counts: dict[str, int] = {}
        for x in values[k]:
            counts[x] = counts.get(x, 0) + 1
        n = len(values[k])
        ref["features"][k] = {"kind": "categorical", "shares": {c: v / n for c, v in sorted(counts.items())}}
    return ref


def psi(expected: list[float], actual: list[float]) -> float:
    return sum((a - e) * math.log(a / e) for e, a in zip(expected, actual, strict=True))


def check(ref: dict, games: list[list[int]], min_games: int = MIN_GAMES) -> dict:
    """PSI of every feature, live games against the training reference."""
    if len(games) < min_games:
        return {"status": "insufficient data", "games": len(games), "min_games": min_games, "features": {}}
    values = collect(games)
    out = {}
    for k, spec in ref["features"].items():
        if spec["kind"] == "numeric":
            counts = [0] * (len(spec["edges"]) + 1)
            for x in values[k]:
                counts[_bin(x, spec["edges"])] += 1
            expected, actual = spec["shares"], _shares(counts)
        else:
            cats = list(spec["shares"])
            counts = dict.fromkeys(cats + ["other"], 0)
            for x in values[k]:
                counts[x if x in spec["shares"] else "other"] += 1
            expected = [max(spec["shares"][c], EPS) for c in cats] + [EPS]
            actual = _shares([counts[c] for c in cats + ["other"]])
        value = psi(expected, actual)
        out[k] = {"psi": round(value, 4), "level": "drift" if value > DRIFT else "watch" if value > WATCH else "ok"}
    levels = {f["level"] for f in out.values()}
    status = "drift" if "drift" in levels else "watch" if "watch" in levels else "ok"
    return {"status": status, "games": len(games), "min_games": min_games, "features": out}


def to_markdown(result: dict, ref: dict) -> str:
    lines = [
        f"**Drift status: {result['status']}** ({result['games']} live games against "
        f"{ref['games']} training games; at least {result['min_games']} needed)",
        "",
    ]
    if result["features"]:
        lines += ["| feature | PSI | level |", "|---|---:|---|"]
        lines += [f"| {k} | {f['psi']:.3f} | {f['level']} |" for k, f in result["features"].items()]
        lines += ["", f"PSI below {WATCH}: no change; {WATCH} to {DRIFT}: watch; above {DRIFT}: drift."]
    return "\n".join(lines) + "\n"


def load_jsonl(path: Path) -> list[list[int]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["actions"] for line in f if line.strip()]


def load_db(path: Path, since: float = 0.0) -> list[list[int]]:
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT actions FROM games WHERE played_at >= ? ORDER BY id", (since,)).fetchall()
    return [json.loads(r[0]) for r in rows]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference", help="describe the training games")
    r.add_argument("games", type=Path)
    r.add_argument("out", type=Path)
    c = sub.add_parser("check", help="compare live games with the reference")
    c.add_argument("reference", type=Path)
    c.add_argument("db", type=Path)
    c.add_argument("--since", type=float, default=0.0, help="only games played after this Unix time")
    c.add_argument("--min-games", type=int, default=MIN_GAMES)
    c.add_argument("--report", type=Path, help="also write the result as Markdown")
    c.add_argument("--json", type=Path, help="also write the result as JSON")
    a = p.parse_args(argv)

    if a.cmd == "reference":
        ref = build_reference(load_jsonl(a.games))
        a.out.write_text(json.dumps(ref, indent=1) + "\n", encoding="utf-8")
        print(f"reference from {ref['games']} games written to {a.out}")
        return 0
    ref = json.loads(a.reference.read_text(encoding="utf-8"))
    result = check(ref, load_db(a.db, a.since), a.min_games)
    text = to_markdown(result, ref)
    print(text)
    if a.report:
        a.report.write_text(text, encoding="utf-8")
    if a.json:
        a.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
