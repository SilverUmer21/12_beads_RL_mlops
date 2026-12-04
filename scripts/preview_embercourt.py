"""Run the real API and engine with a small DEMO opponent for local art review.

PYTHONPATH=src python scripts/preview_embercourt.py
This entry point never replaces the production model loader or model bundle.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import uvicorn
from fastapi.staticfiles import StaticFiles

from barahai.engine import N_ACTIONS, GameState
from barahai.rl.features import to_canonical
from barahai.serve import app as serving


class PreviewPolicy:
    """Material-and-centre heuristic. Deliberately not the trained champion."""

    has_value = True

    def evaluate(self, state: GameState) -> tuple[np.ndarray, float]:
        logits = np.zeros(N_ACTIONS, dtype=np.float32)
        for action in state.legal_actions():
            move = state.describe(action)
            nxt = state.apply(action)
            row, col = divmod(move.dst, 5)
            score = 3 * (state.count(1 - state.turn) - nxt.count(1 - state.turn))
            score += .12 * (4 - abs(row - 2) - abs(col - 2))
            logits[to_canonical(action, state.turn)] = score
        value = float(np.tanh((state.count(state.turn) - state.count(1 - state.turn)) / 6))
        return logits, value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "3000")))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--strictPort", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="embercourt-preview-") as tmp:
        serving.DB_PATH = Path(tmp) / "games.db"
        serving.load_models = lambda _: {"champion": SimpleNamespace(
            role="champion", version="local-art-preview", path=Path("demo-heuristic"), net=PreviewPolicy(),
        )}
        reviews = Path(__file__).resolve().parents[1] / "artifacts/embercourt"
        if reviews.exists():
            serving.app.mount("/review", StaticFiles(directory=reviews), name="local-art-review")
        print(f"LOCAL ART PREVIEW (demo AI): http://127.0.0.1:{args.port}")
        uvicorn.run(serving.app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
