"""Calibration maths used by the server's /api/quality endpoint."""

import random

from barahai.serve import quality


def test_perfect_and_useless_predictions():
    perfect = [(1.0, 1.0)] * 50 + [(0.0, 0.0)] * 50
    q = quality.calibration(perfect)
    assert q["brier"] == 0 and q["ece"] == 0 and q["brier_baseline"] == 0.25
    # Always saying 50% on a 50/50 set is calibrated (ECE 0) but has no skill (Brier = baseline).
    coin = [(0.5, 1.0)] * 50 + [(0.5, 0.0)] * 50
    q = quality.calibration(coin)
    assert q["ece"] == 0 and q["brier"] == q["brier_baseline"] == 0.25


def test_overconfident_model_has_high_ece():
    rng = random.Random(0)
    # Says 90% but the side to move only scores 60% of the time.
    pairs = [(0.9, float(rng.random() < 0.6)) for _ in range(2000)]
    q = quality.calibration(pairs)
    assert 0.25 < q["ece"] < 0.35 and q["enough_data"]
    assert q["bins"][0]["from"] == 0.9 and q["bins"][0]["positions"] == 2000


def test_empty_and_small_samples_are_flagged():
    assert quality.calibration([])["brier"] is None
    q = quality.calibration([(0.7, 1.0)] * 10)
    assert q["positions"] == 10 and not q["enough_data"]


def test_draws_count_as_half():
    class Flat:
        def evaluate(self, s):
            return None, 0.0

    from barahai.engine import GameState

    # Play random moves until the game ends; every position is rated 0.5 by the flat model.
    rng, s, actions = random.Random(3), GameState.new(), []
    while not s.is_terminal:
        a = rng.choice(s.legal_actions())
        actions.append(a)
        s = s.apply(a)
    rows = quality.rate_game(Flat(), actions)
    assert len(rows) == len(actions) and all(p == 0.5 for _, p, _ in rows)
    scores = {sc for _, _, sc in rows}
    assert scores == {0.5} if s.result.winner is None else scores <= {0.0, 1.0}
