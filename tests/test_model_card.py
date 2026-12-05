"""The model card is built from the pipeline's reports."""

from barahai.rl.model_card import build


def test_model_card_lists_evaluation_promotion_and_limits():
    params = {"model": {"net_arch": [512, 512, 256]}}
    registry = {"model_name": "barahai-policy", "version": "3", "alias": "champion", "previous_champion": "2",
                "run_id": "abc",
                "sprt": {"result": "accept", "games": 120, "llr": 2.95, "bounds": [-2.25, 2.89], "score": 0.56,
                         "elo": 42.0, "elo_low": 12.0, "elo_high": 70.0, "los": 0.99, "elo0": 0, "elo1": 40,
                         "alpha": 0.05, "beta": 0.1}}
    ev = {"puzzles": 197, "puzzle_accuracy": 0.88, "search_puzzle_accuracy": 0.9,
          "matches": {"search_alphabeta_d3": {"score": 0.6, "elo": 70.4, "elo_low": 50.0, "elo_high": 90.0}}}
    card = build(params, registry, ev, {"timesteps": 0}, {"val_accuracy": 0.86}, extra="Fair rematch: +10 Elo.")
    assert card.startswith("# Model card: barahai-policy v3")
    assert "PPO skipped" in card and "SPRT against champion v2: **accept**" in card
    assert "| search | alphabeta-d3 | 0.6 |" in card
    assert "Fair rematch" in card and "## Limitations" in card
