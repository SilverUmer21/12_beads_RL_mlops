"""Exercise the UI's API contract without requiring a trained model or Torch."""

import importlib.util
import re
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")
pytest.importorskip("prometheus_fastapi_instrumentator")

from fastapi.testclient import TestClient  # noqa: E402

from barahai.engine import GameState  # noqa: E402
from barahai.serve import app as serving  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("preview_policy", ROOT / "scripts/preview_embercourt.py")
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)
    monkeypatch.setattr(serving, "DB_PATH", tmp_path / "games.db")
    monkeypatch.setattr(serving, "load_models", lambda _: {"champion": SimpleNamespace(
        version="ui-test", role="champion", net=preview.PreviewPolicy(),
    )})
    with TestClient(serving.app) as value:
        yield value


def test_every_theme_asset_is_served(client):
    html = client.get("/").text
    css = client.get("/static/embercourt.css").text
    urls = set(re.findall(r"/static/embercourt/[\w.-]+", html + css))
    assert len(urls) >= 9
    for url in urls:
        response = client.get(url)
        assert response.status_code == 200, url
        assert response.content, url
    for control in ["game-dialog", "settings-dialog", "confirm-dialog", "last-ai", "gameover"]:
        assert f'id="{control}"' in html


def test_entry_point_versions_code_assets_for_returning_browsers(client):
    html = client.get("/").text
    assets = re.findall(r'(?:src|href)="(/static/(?:app\.js|embercourt\.(?:js|css)))\?v=([a-f0-9]+)"', html)
    assert {url for url, _ in assets} == {
        "/static/app.js", "/static/embercourt.js", "/static/embercourt.css",
    }
    for url, version in assets:
        response = client.get(f"{url}?v={version}")
        assert response.status_code == 200
        assert version == sha256(response.content).hexdigest()[:12], url


def test_complete_game_records_replays_and_restores_the_same_position(client):
    state, actions = GameState.new(), []
    captures, chains = 0, 0
    while not state.is_terminal:
        response = client.post("/api/move", json={"actions": actions, "mode": "policy"})
        assert response.status_code == 200
        action = response.json()["action"]
        captures += state.describe(action).captured is not None
        state = state.apply(action)
        chains += state.chain >= 0
        actions.append(action)
    assert captures > 0 and chains > 0
    saved = client.post("/api/games", json={"actions": actions, "human_colour": "carnelian", "player": "UIReview"})
    assert saved.status_code == 201
    replay = client.get(f"/api/games/{saved.json()['id']}").json()
    assert replay["actions"] == actions
    assert [m["action"] for m in replay["moves"]] == actions
    middle = actions[:len(actions) // 2]
    expected = GameState.new()
    for action in middle:
        expected = expected.apply(action)
    restored = client.post("/api/state", json={"actions": middle}).json()
    assert restored["board"] == [expected.piece_at(sq) for sq in range(25)]
    assert restored["chain"] == expected.chain
    assert restored["counts"] == {"carnelian": expected.count(0), "turquoise": expected.count(1)}
    assert client.get("/api/leaderboard").json()[0]["player"] == "UIReview"
    assert client.get("/api/games/999999").status_code == 404
    assert client.post("/api/state", json={"actions": [999]}).status_code == 422
