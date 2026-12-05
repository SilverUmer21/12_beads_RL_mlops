"""Export an offline art/motion preview using states from the actual Python engine."""

from __future__ import annotations

import base64
import json
import re
from collections import deque
from html import escape
from pathlib import Path

from barahai.engine import GameState, square_name
from barahai.serve.app import describe_state

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/barahai/serve/static"


def reference_scene() -> GameState:
    sun = [6, 12, 14, 15, 21, 24]
    moon = [7, 9, 10, 16, 18, 22]
    return GameState.from_position(sum(1 << p for p in sun), sum(1 << p for p in moon), turn=0)


def main() -> None:
    out = ROOT / "artifacts/embercourt"
    out.mkdir(parents=True, exist_ok=True)
    scene = reference_scene()
    chain = GameState.from_position(1 << 20, (1 << 16) | (1 << 8) | (1 << 24))
    win = GameState.from_position(1 << 20, 1 << 16)
    loss = GameState.from_position(1 << 16, 1 << 20, turn=1)
    draw = GameState.from_position(1 << 0, 1 << 24)
    for src, dst in [(0, 1), (24, 23), (1, 0), (23, 24)] * 2:
        action = next(a for a in draw.legal_actions() if (draw.describe(a).src, draw.describe(a).dst) == (src, dst))
        draw = draw.apply(action)
    assert draw.is_terminal and draw.result.winner is None
    cases = {"opening": GameState.new(), "scene": scene, "chain": chain, "win": win, "loss": loss, "draw": draw}
    fixtures: dict = {}
    queue = deque([(state, [], 5, name) for name, state in cases.items()])
    # Every state is produced and validated by the existing engine. This is a
    # bounded visual-test fixture, not a second implementation of the rules.
    while queue and len(fixtures) < 4500:
        s, history, depth, mode = queue.popleft()
        key = mode + ":" + ".".join(map(str, history))
        if key in fixtures:
            continue
        data = {"state": describe_state(s, []), "move": None}
        legal = s.legal_actions()
        if legal:
            a = legal[0]
            m = s.describe(a)
            data["move"] = {"action": a, "src": square_name(m.src), "dst": square_name(m.dst),
                            "captured": None if m.captured is None else square_name(m.captured),
                            "notation": square_name(m.src) + ("x" if m.captured is not None else "-") + square_name(m.dst),
                            "model_version": "local-art-preview", "mode": "policy", "latency_ms": 0, "value": 0}
        fixtures[key] = data
        if depth:
            for a in legal:
                queue.append((s.apply(a), history + [a], depth - 1, mode))
    replay_states, replay_moves, replay_actions = {}, [], []
    rs = GameState.new()
    while True:
        replay_states[".".join(map(str, replay_actions))] = describe_state(rs, replay_actions)
        if rs.is_terminal:
            break
        a = rs.legal_actions()[0]
        m = rs.describe(a)
        replay_moves.append({"action": a, "src": m.src, "dst": m.dst, "captured": m.captured})
        replay_actions.append(a)
        rs = rs.apply(a)
    replay_game = {"id": 1, "model_version": "local-art-preview", "human_colour": "carnelian",
                   "actions": replay_actions, "moves": replay_moves,
                   "winner": None if rs.result.winner is None else ["carnelian", "turquoise"][rs.result.winner]}
    mock = """
const PREVIEW_PARAMS = new URLSearchParams(location.search);
const PREVIEW_CASE = PREVIEW_PARAMS.get('case') || (PREVIEW_PARAMS.has('opening') ? 'opening' : 'scene');
const PREVIEW_OPENING = PREVIEW_CASE === 'opening';
const PREVIEW_FIXTURES = __FIXTURES__;
const PREVIEW_REPLAY_STATES = REPLAYSTATES;
let previewReplay = false, previewFailure = true;
window.fetch = async function(path, options={}) {
  const body=options.body ? JSON.parse(options.body) : {};
  const history=(body.actions || []).join('.');
  const scene=['retry','ai-error','leaderboard-error','loading'].includes(PREVIEW_CASE)?'opening':PREVIEW_CASE;
  const fixture=PREVIEW_FIXTURES[scene+':'+history];
  let value, status=200;
  if (path==='/api/model') { previewReplay=false; value={champion:{version:'local-art-preview'}}; }
  else if (path.startsWith('/api/leaderboard')) {
    if (PREVIEW_CASE==='leaderboard-error' && previewFailure) { previewFailure=false; status=503; value={detail:'Temporary test outage'}; }
    else value=[{player:'PreviewPlayer',model_version:'demo',wins:1,draws:1,losses:0,score:.75}];
  } else if (path==='/api/games/1') { previewReplay=true; value=REPLAYGAME; }
  else if (path.startsWith('/api/games/')) { status=404; value={detail:'Use game number 1 in this offline preview'}; }
  else if (path==='/api/games') value={id:1};
  else if (path==='/api/state' && previewReplay && PREVIEW_REPLAY_STATES[history]) value=PREVIEW_REPLAY_STATES[history];
  else if (path==='/api/state' && fixture) {
    if (PREVIEW_CASE==='retry' && previewFailure) { previewFailure=false; status=503; value={detail:'Temporary test outage'}; }
    else { if(PREVIEW_CASE==='loading') await new Promise(resolve=>setTimeout(resolve,1500)); value=fixture.state; }
  } else if (path==='/api/analyse') value={carnelian_value:0,top_moves:[]};
  else if (path==='/api/move' && fixture && fixture.move) {
    if (PREVIEW_CASE==='ai-error' && previewFailure) { previewFailure=false; status=503; value={detail:'Temporary test outage'}; }
    else { await new Promise(resolve=>setTimeout(resolve,350));value=fixture.move; }
  } else { status=409;value={detail:'This offline art preview has reached its prepared moves. Start a new game to review again.'}; }
  return {ok:status===200,status,statusText:'Preview',json:async()=>value};
};
""".replace("__FIXTURES__", json.dumps(fixtures, separators=(",", ":")), 1).replace(
        "REPLAYSTATES", json.dumps(replay_states, separators=(",", ":")), 1).replace(
        "REPLAYGAME", json.dumps(replay_game, separators=(",", ":")), 1)
    html = (STATIC / "index.html").read_text()
    # The production entry point versions code assets for returning browsers.
    # Strip those query strings before replacing them with inline preview data.
    html = re.sub(r'(/static/(?:app\.js|embercourt\.(?:js|css)))\?v=[a-f0-9]+', r'\1', html)
    css = (STATIC / "embercourt.css").read_text()
    for asset in (STATIC / "embercourt").iterdir():
        if asset.suffix not in {".png", ".otf", ".svg", ".woff"}:
            continue
        mime = {".png": "image/png", ".otf": "font/otf", ".svg": "image/svg+xml", ".woff": "font/woff"}[asset.suffix]
        uri = "data:" + mime + ";base64," + base64.b64encode(asset.read_bytes()).decode()
        html = html.replace("/static/embercourt/" + asset.name, uri)
        css = css.replace("/static/embercourt/" + asset.name, uri)
    html = html.replace('<link rel="stylesheet" href="/static/embercourt.css">', '<style>' + css + '</style>')
    app = (STATIC / "app.js").read_text().replace('"embercourt-session-v1"', '"embercourt-preview-session-v1-" + PREVIEW_CASE')
    skin = (STATIC / "embercourt.js").read_text()
    for asset in (STATIC / "embercourt").glob("*.png"):
        uri = "data:image/png;base64," + base64.b64encode(asset.read_bytes()).decode()
        skin = skin.replace("/static/embercourt/" + asset.name, uri)
    html = html.replace('<script src="/static/app.js"></script>', '<script>' + mock + '</script><script>' + app + '</script>')
    html = html.replace('<script src="/static/embercourt.js"></script>', '<script>' + skin + '</script>')
    html = html.replace('href="/"', 'href="#"')
    html = html.replace('</head>', '<style>.settings-links{display:none}</style></head>')
    licenses = "\n\n".join(p.name + "\n" + p.read_text() for p in sorted((STATIC / "embercourt").glob("*License.txt")))
    html = html.replace('</body>', '<template id="theme-font-licenses"><pre>' + escape(licenses) + '</pre></template></body>')
    (out / "Embercourt-Preview.html").write_text(html)
    (out / "demo-position.json").write_text(json.dumps({"sun": [6, 12, 14, 15, 21, 24], "moon": [7, 9, 10, 16, 18, 22], "fixture_states": len(fixtures), "origin": "approved reference position, validated by Python rules engine"}, indent=2) + "\n")
    print(f"Preview exported: {out / 'Embercourt-Preview.html'} ({len(fixtures)} engine-generated states)")


if __name__ == "__main__":
    main()
