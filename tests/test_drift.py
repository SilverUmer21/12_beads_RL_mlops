"""Drift detection on synthetic sets: same distribution, a shifted one, and too little data."""

import random

from barahai.data import drift
from barahai.engine import GameState


def random_games(n, seed, opening=None):
    rng, games = random.Random(seed), []
    for _ in range(n):
        s, actions = GameState.new(), []
        while not s.is_terminal:
            legal = s.legal_actions()
            a = opening if (not actions and opening is not None) else rng.choice(legal)
            actions.append(a)
            s = s.apply(a)
        games.append(actions)
    return games


REF = drift.build_reference(random_games(300, seed=1))


def test_same_distribution_is_not_flagged():
    result = drift.check(REF, random_games(150, seed=2))
    assert result["status"] in ("ok", "watch")
    assert all(f["psi"] < drift.DRIFT for f in result["features"].values())


def test_shifted_openings_are_flagged():
    first = GameState.new().legal_actions()[0]
    result = drift.check(REF, random_games(150, seed=3, opening=first))
    assert result["status"] == "drift"
    assert result["features"]["opening"]["level"] == "drift"
    assert "drift" in drift.to_markdown(result, REF)


def test_too_few_games_is_insufficient_data():
    result = drift.check(REF, random_games(5, seed=4))
    assert result["status"] == "insufficient data" and result["features"] == {}


def test_psi_of_identical_shares_is_zero():
    assert drift.psi([0.25] * 4, [0.25] * 4) == 0
    assert drift.psi([0.5, 0.5], [0.9, 0.1]) > drift.DRIFT
