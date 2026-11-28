"""Tests for the SPRT promotion test."""

import math
import random

import pytest

from barahai.rl.sprt import bounds, llr, logistic_elo, pair_stats, sequential_test, summary


def test_bounds_match_the_textbook_values():
    lower, upper = bounds(0.05, 0.10)
    assert lower == pytest.approx(math.log(0.10 / 0.95)) == pytest.approx(-2.251, abs=1e-3)
    assert upper == pytest.approx(math.log(0.90 / 0.05)) == pytest.approx(2.890, abs=1e-3)
    assert bounds(0.05, 0.05) == pytest.approx((-2.944, 2.944), abs=1e-3)


def test_pair_stats_of_a_known_sample():
    # 10 pairs: 2 lost pairs (0), 6 drawn pairs (1/2), 2 won pairs (1)
    n, mu, var = pair_stats([2, 0, 6, 0, 2])
    assert n == pytest.approx(10, abs=0.01)
    assert mu == pytest.approx(0.5, abs=1e-3)
    assert var == pytest.approx(0.1, abs=1e-3)  # (2*0.25 + 2*0.25) / 10


def test_llr_points_the_right_way():
    strong = [1, 2, 20, 20, 15]  # candidate wins far more pairs than it loses
    even = [8, 10, 40, 10, 8]
    assert llr(strong, 0, 40) > 2.9  # enough to accept
    assert llr(even, 0, 40) < 0  # evidence for H0
    assert llr(even, 0, 40) < llr(even, 0, 20)  # a bigger claimed gain is harder to support


def test_elo_and_summary():
    assert logistic_elo(0.5) == 0
    assert logistic_elo(0.75) == pytest.approx(190.85, abs=0.1)
    s = summary([2, 0, 6, 0, 2])
    assert s["pairs"] == 10 and s["games"] == 20 and s["elo"] == 0
    assert s["elo_low"] < 0 < s["elo_high"] and s["los"] == pytest.approx(0.5, abs=0.01)


def test_pairs_are_counted_in_index_order():
    # Pair 0 is a loss but arrives last; wins for pairs 1..7 arrive first.
    # Nothing may be counted until pair 0 is in, so the test needs all 8 pairs.
    results = [(i, 4) for i in range(1, 8)] + [(0, 0)]
    out = sequential_test(results, 0, 40, 0.05, 0.10, max_pairs=300, check_every=4)
    assert out["pentanomial"] == [1, 0, 0, 0, 7]


def test_stops_early_on_clear_evidence_and_caps_otherwise():
    wins = ((i, 4 if i % 5 else 2) for i in range(300))
    out = sequential_test(wins, 0, 40, 0.05, 0.10, max_pairs=300, check_every=4)
    assert out["result"] == "accept" and out["pairs"] < 60 and out["pairs"] % 4 == 0

    draws = ((i, 2) for i in range(300))  # identical players: every pair is drawn
    out = sequential_test(draws, 0, 40, 0.05, 0.10, max_pairs=300, check_every=4)
    assert out["result"] == "reject" and out["score"] == pytest.approx(0.5)


def simulated_pairs(rng: random.Random, elo: float, draw_rate: float = 0.6):
    """Endless pair results between players `elo` apart (independent games)."""
    s = 1 / (1 + 10 ** (-elo / 400))
    win = s - draw_rate / 2  # per game: P(win) + P(draw)/2 = s
    i = 0
    while True:
        points = 0
        for _ in range(2):
            u = rng.random()
            points += 2 if u < win else (1 if u < win + draw_rate else 0)
        yield i, points
        i += 1


@pytest.mark.parametrize(("elo", "check"), [(0, "false_accepts"), (45, "power")])
def test_error_rates_by_simulation(elo, check):
    rng = random.Random(7)
    runs = 300
    accepted = 0
    for _ in range(runs):
        out = sequential_test(simulated_pairs(rng, elo), 0, 40, 0.05, 0.10, max_pairs=300, check_every=4)
        accepted += out["result"] == "accept"
    rate = accepted / runs
    if check == "false_accepts":
        assert rate <= 0.08  # alpha = 0.05, plus Monte Carlo slack
    else:
        assert rate >= 0.85  # a clearly stronger model is almost always promoted


def test_a_model_against_itself_is_not_promoted(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from barahai.rl.policy import build_policy, export_onnx
    from barahai.rl.sprt import run_sprt

    path = tmp_path / "m.onnx"
    export_onnx(build_policy({"net_arch": [16]}), str(path))
    p = {"elo0": 0, "elo1": 40, "alpha": 0.05, "beta": 0.10, "max_pairs": 8, "check_every": 4,
         "opening_plies": [4, 8], "workers": 2}
    out = run_sprt(str(path), str(path), p, seed=0, simulations=4)
    assert out["result"] != "accept"
    assert out["score"] == pytest.approx(0.5)  # same deterministic player on both colours
