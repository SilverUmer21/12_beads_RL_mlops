"""Tests for the FastAPI inference server, using small untrained models."""

import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

from barahai.engine import GameState  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    bundle = tmp_path_factory.mktemp("serve")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_test_bundle.py"), str(bundle)], check=True)
    app_mod = importlib.import_module("barahai.serve.app")
    app_mod.MODEL_DIR = bundle
    app_mod.DB_PATH = bundle / "games.db"
    with TestClient(app_mod.app) as c:
        yield c


def test_health_and_model(client):
    assert client.get("/api/health").json()["status"] == "ok"
    m = client.get("/api/model").json()
    assert m["champion"]["version"] == "test-1" and m["champion"]["has_value_head"]
    assert m["shadow"]["version"] == "test-2"


def test_state_lists_legal_moves(client):
    r = client.post("/api/state", json={"actions": []}).json()
    assert r["turn"] == "carnelian" and len(r["legal"]) == 4 and r["result"] is None
    assert sum(p >= 0 for p in r["board"]) == 24


@pytest.mark.parametrize("mode", ["policy", "search"])
def test_move_is_legal_and_shadowed(client, mode):
    r = client.post("/api/move", json={"actions": [], "mode": mode, "simulations": 20})
    assert r.status_code == 200
    body = r.json()
    assert GameState.new().is_legal(body["action"])
    assert body["shadow"]["version"] == "test-2"
    # The shadow model is scored after the response; the test client runs background tasks before returning.
    summary = client.get("/api/shadow").json()
    assert summary["shadow"] == "test-2" and summary["moves"] >= 1 and 0 <= summary["agreement"] <= 1


def test_illegal_history_is_rejected(client):
    assert client.post("/api/move", json={"actions": [999]}).status_code == 422
    assert client.post("/api/move", json={"actions": [], "simulations": 5000}).status_code == 422


def test_full_game_is_recorded_and_counted(client):
    actions, s = [], GameState.new()
    while not s.is_terminal:
        a = client.post("/api/move", json={"actions": actions, "mode": "policy"}).json()["action"]
        actions.append(a)
        s = s.apply(a)
    assert client.post("/api/move", json={"actions": actions}).status_code == 409
    r = client.post("/api/games", json={"actions": actions, "human_colour": "turquoise", "mode": "policy"})
    assert r.status_code == 201
    assert client.get("/api/stats").json()["test-1"]["games"] == 1
    metrics = client.get("/metrics").text
    assert "barahai_games_total" in metrics and "barahai_shadow_agreement_total" in metrics


def test_recorded_games_are_rated_for_calibration(client):
    actions = _play_policy_game(client)
    assert client.post("/api/games", json={"actions": actions, "human_colour": "carnelian"}).status_code == 201
    q = client.get("/api/quality").json()
    assert q["loaded"] == {"champion": "test-1", "shadow": "test-2"}
    for version in ("test-1", "test-2"):  # both the champion and the shadow model rate the game
        v = q["versions"][version]
        assert v["games"] >= 1 and v["positions"] >= len(actions)
        assert 0 <= v["brier"] <= 1 and 0 <= v["ece"] <= 1
    assert "barahai_calibration_brier" in client.get("/metrics").text


def test_analyse_and_web_page(client):
    r = client.post("/api/analyse", json={"actions": []}).json()
    assert -1 <= r["carnelian_value"] <= 1 and len(r["top_moves"]) == 3
    assert "Barah Goti" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shadow_report_reads_live_metrics(client):
    report = _script("shadow_report")
    assert report.quantile([(0.1, 50), (0.2, 100), (float("inf"), 100)], 0.5) == 0.1
    assert report.quantile([(0.1, 0), (float("inf"), 0)], 0.5) is None
    client.post("/api/move", json={"actions": [], "mode": "policy"})
    text = report.build_report(client.get("/metrics").text, client.get("/api/stats").json())
    assert "| champion | vtest-1 | policy |" in text and "%** agreement" in text
    assert "| shadow | policy |" in text


def _play_policy_game(client):
    actions, s = [], GameState.new()
    while not s.is_terminal:
        a = client.post("/api/move", json={"actions": actions, "mode": "policy"}).json()["action"]
        actions.append(a)
        s = s.apply(a)
    return actions


def test_recorded_game_can_be_replayed(client):
    actions = _play_policy_game(client)
    game_id = client.post("/api/games", json={"actions": actions, "human_colour": "carnelian"}).json()["id"]
    game = client.get(f"/api/games/{game_id}").json()
    assert game["id"] == game_id and game["actions"] == actions and game["human_colour"] == "carnelian"
    assert [m["action"] for m in game["moves"]] == actions
    # Each described move starts from the square the replayed state says it does.
    s = GameState.new()
    for m in game["moves"]:
        d = s.describe(m["action"])
        assert (m["src"], m["dst"], m["captured"]) == (d.src, d.dst, d.captured)
        assert m["player"] == ("carnelian", "turquoise")[s.turn]
        s = s.apply(m["action"])
    assert game["winner"] == (None if s.result.winner is None else ("carnelian", "turquoise")[s.result.winner])
    assert client.get("/api/games/999999").status_code == 404


def test_leaderboard_counts_named_players(client):
    actions = _play_policy_game(client)
    bad = client.post("/api/games", json={"actions": actions, "human_colour": "carnelian", "player": "<b>x</b>"})
    assert bad.status_code == 422
    assert client.post("/api/games", json={"actions": actions, "human_colour": "carnelian",
                                           "player": "x" * 21}).status_code == 422
    for colour in ("carnelian", "turquoise"):
        r = client.post("/api/games", json={"actions": actions, "human_colour": colour, "player": "Ayesha7"})
        assert r.status_code == 201
    board = client.get("/api/leaderboard").json()
    row = next(r for r in board if r["player"] == "Ayesha7")
    # The same game recorded once from each side: one win and one loss, or two draws.
    assert row["model_version"] == "test-1" and row["games"] == 2
    assert row["wins"] == row["losses"] and row["wins"] + row["draws"] + row["losses"] == 2
    assert row["score"] == 0.5
    assert all(r["player"] for r in board)  # games without a name are not listed


def test_shadow_totals_survive_a_restart(client):
    import barahai.serve.app as app_mod

    client.post("/api/move", json={"actions": [], "mode": "policy"})
    before = client.get("/api/shadow").json()
    with TestClient(app_mod.app) as again:  # a new server process on the same database
        after = again.get("/api/shadow").json()
    assert after["moves"] == before["moves"] >= 1 and after["agreed"] == before["agreed"]


def test_old_database_gets_the_player_column(tmp_path):
    import sqlite3

    from barahai.serve.app import init_db

    db = tmp_path / "old.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE games (id INTEGER PRIMARY KEY, played_at REAL, model_version TEXT, human_colour TEXT,"
                  " mode TEXT, winner TEXT, reason TEXT, turns INTEGER, actions TEXT)")
        c.execute("INSERT INTO games (model_version, actions) VALUES ('1', '[]')")
    init_db(db)
    init_db(db)  # running it again is harmless
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT player, actions FROM games").fetchall() == [(None, "[]")]
