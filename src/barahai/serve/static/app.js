// Barah Goti web client. The server is stateless: we keep the action list and send it with every request.
const SVG = "http://www.w3.org/2000/svg";
const STEP = 100;
const board = document.getElementById("board");
const statusEl = document.getElementById("status");
const infoEl = document.getElementById("info");
const historyEl = document.getElementById("history");
const evalFill = document.getElementById("eval-fill");
const COLOURS = ["carnelian", "turquoise"];

let actions = [], state = null, selected = null, busy = false, recorded = false, lastMove = null;
let replay = null; // {game, step} while replaying a recorded game
let gen = 0;       // bumped by every new game or replay, so stale async results are dropped

const rc = sq => [Math.floor(sq / 5), sq % 5];
const xy = sq => { const [r, c] = rc(sq); return [c * STEP, r * STEP]; };
const strong = sq => { const [r, c] = rc(sq); return (r + c) % 2 === 0; };

async function api(path, body) {
  const res = await fetch(path, { method: body ? "POST" : "GET", headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined });
  if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
  return res.json();
}

function el(name, attrs, parent = board) {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent.appendChild(e);
  return e;
}

function drawLines() {
  for (let sq = 0; sq < 25; sq++) {
    const [r, c] = rc(sq);
    const nbrs = [[0, 1], [1, 0]];
    if (strong(sq)) nbrs.push([1, 1], [1, -1]);
    for (const [dr, dc] of nbrs) {
      const r2 = r + dr, c2 = c + dc;
      if (r2 > 4 || c2 < 0 || c2 > 4) continue;
      const [x1, y1] = xy(sq), [x2, y2] = xy(r2 * 5 + c2);
      el("line", { x1, y1, x2, y2, class: "line" });
    }
  }
  for (let c = 0; c < 5; c++) el("text", { x: c * STEP, y: 450, class: "label" }).textContent = "abcde"[c];
  for (let r = 0; r < 5; r++) el("text", { x: -38, y: r * STEP + 6, class: "label" }).textContent = 5 - r;
}

function render() {
  board.innerHTML = "";
  drawLines();
  for (let sq = 0; sq < 25; sq++) { const [x, y] = xy(sq); el("circle", { cx: x, cy: y, r: 6, class: "point" }); }
  if (lastMove) {
    const [x1, y1] = xy(lastMove.src), [x2, y2] = xy(lastMove.dst);
    el("line", { x1, y1, x2, y2, class: "last" });
  }
  const human = COLOURS.indexOf(document.getElementById("colour").value);
  const myTurn = !replay && state && !state.result && COLOURS.indexOf(state.turn) === human && !busy;
  const movable = new Set(myTurn ? state.legal.map(m => m.src) : []);
  state.board.forEach((p, sq) => {
    if (p < 0) return;
    const [x, y] = xy(sq);
    const b = el("circle", { cx: x, cy: y, r: 30, class: `bead c${p}` + (sq === selected ? " selected" : "") });
    if (movable.has(sq)) b.addEventListener("click", () => { selected = sq; render(); });
  });
  // When a capture is mandatory, ring every bead that can capture so the player can find it.
  if (myTurn && selected === null) {
    for (const sq of new Set(state.legal.filter(m => m.captured !== null).map(m => m.src))) {
      const [x, y] = xy(sq);
      el("circle", { cx: x, cy: y, r: 38, class: "must" });
    }
  }
  if (myTurn && selected !== null) {
    for (const m of state.legal.filter(m => m.src === selected)) {
      const [x, y] = xy(m.dst);
      const t = el("circle", { cx: x, cy: y, r: 20, class: "target" + (m.captured !== null ? " capture" : "") });
      t.addEventListener("click", () => play(m));
    }
  }
  historyEl.innerHTML = "";
  for (let i = 0; i < state.history.length; i++) {
    const li = document.createElement("li");
    li.textContent = `${state.history[i].player}: ${state.history[i].notation}`;
    historyEl.appendChild(li);
  }
  historyEl.scrollTop = historyEl.scrollHeight;
}

async function refresh() {
  const g = gen;
  const s = await api("/api/state", { actions });
  const analysis = await api("/api/analyse", { actions });
  if (g !== gen) return;
  state = s;
  if (state.chain < 0) selected = null; else selected = state.chain;
  evalFill.style.height = `${50 + 50 * analysis.carnelian_value}%`;
  const human = COLOURS.indexOf(document.getElementById("colour").value);
  if (state.result) {
    const w = state.result.winner;
    statusEl.textContent = w === null ? `Draw (${state.result.reason}).` :
      (COLOURS.indexOf(w) === human ? `You win (${state.result.reason})!` : `The model wins (${state.result.reason}).`);
    if (!recorded) {
      recorded = true;
      const record = { actions, human_colour: COLOURS[human], mode: document.getElementById("mode").value };
      const player = playerName();
      if (player) record.player = player;
      api("/api/games", record)
        .then(r => {
          if (g === gen) statusEl.textContent += ` Saved as game #${r.id}: replay it above.`;
          loadLeaderboard();
        })
        .catch(() => {});
    }
  } else if (COLOURS.indexOf(state.turn) === human) {
    statusEl.textContent = state.chain >= 0 ? "Keep jumping with the same bead." :
      (state.legal.some(m => m.captured !== null) ? "Your move. A capture is available, so it is mandatory." : "Your move.");
  } else {
    statusEl.textContent = "The model is thinking…";
  }
  render();
  if (!state.result && COLOURS.indexOf(state.turn) !== human) await modelMove();
}

async function play(m) {
  lastMove = m;
  actions.push(m.action);
  selected = null;
  await refresh();
}

async function modelMove() {
  const g = gen;
  busy = true;
  try {
    const r = await api("/api/move", { actions, mode: document.getElementById("mode").value, simulations: 150 });
    if (g !== gen) return;
    const legal = state.legal.find(m => m.action === r.action);
    lastMove = legal;
    actions.push(r.action);
    let info = `Model v${r.model_version} · ${r.mode} · ${r.latency_ms} ms`;
    if (r.shadow) {
      try {
        const sh = await api("/api/shadow");
        if (sh.moves) info += ` · shadow v${sh.shadow} agrees on ${Math.round(100 * sh.agreement)}% of ${sh.moves} moves`;
      } catch (e) { /* the summary is optional */ }
    }
    infoEl.textContent = info;
  } catch (e) {
    statusEl.textContent = `Error: ${e.message}`;
    busy = false;
    return;
  }
  busy = false;
  await refresh();
}

async function newGame() {
  gen++;
  endReplayControls();
  actions = []; selected = null; recorded = false; lastMove = null; busy = false;
  try {
    const m = await api("/api/model");
    infoEl.textContent = `Champion v${m.champion.version}` + (m.shadow ? ` · v${m.shadow.version} running in shadow mode` : "");
  } catch (e) { infoEl.textContent = ""; }
  await refresh();
}

// --- leaderboard -------------------------------------------------------------

const playerInput = document.getElementById("player");
const NAME = /^[A-Za-z0-9]{1,20}$/;

function playerName() {
  const name = playerInput.value.trim();
  return NAME.test(name) ? name : null;
}

try { playerInput.value = localStorage.getItem("barahai-player") || ""; } catch (e) { /* storage unavailable */ }
playerInput.addEventListener("change", () => {
  try { localStorage.setItem("barahai-player", playerName() || ""); } catch (e) { /* storage unavailable */ }
});

async function loadLeaderboard() {
  const body = document.querySelector("#leaderboard tbody");
  let rows;
  try { rows = await api("/api/leaderboard?limit=10"); } catch (e) { return; }
  body.innerHTML = "";
  if (!rows.length) {
    const td = document.createElement("td");
    td.colSpan = 6; td.className = "empty";
    td.textContent = "No named games yet. Enter a name and finish a game.";
    body.appendChild(document.createElement("tr")).appendChild(td);
    return;
  }
  for (const r of rows) {
    const tr = document.createElement("tr");
    for (const v of [r.player, `v${r.model_version}`, r.wins, r.draws, r.losses, r.score.toFixed(2)]) {
      tr.appendChild(document.createElement("td")).textContent = v; // textContent: names are never parsed as HTML
    }
    body.appendChild(tr);
  }
}

// --- replay ------------------------------------------------------------------

const replayControls = document.getElementById("replay-controls");
const prevBtn = document.getElementById("replay-prev"), nextBtn = document.getElementById("replay-next");

function endReplayControls() {
  replay = null;
  replayControls.hidden = true;
}

async function showReplayStep() {
  const g = gen;
  const { game, step } = replay;
  const shown = game.actions.slice(0, step);
  const [s, analysis] = await Promise.all([api("/api/state", { actions: shown }), api("/api/analyse", { actions: shown })]);
  if (g !== gen) return;
  state = s; actions = shown; selected = null;
  lastMove = step > 0 ? game.moves[step - 1] : null;
  evalFill.style.height = `${50 + 50 * analysis.carnelian_value}%`;
  const total = game.actions.length;
  let text = `Replay of game #${game.id} (model v${game.model_version}, human played ${game.human_colour}): ` +
    `action ${step} of ${total}.`;
  if (step === total) text += game.winner ? ` ${game.winner} wins (${game.reason}).` : ` Draw (${game.reason}).`;
  statusEl.textContent = text;
  prevBtn.disabled = step === 0;
  nextBtn.disabled = step === total;
  render();
}

async function startReplay(id) {
  gen++;
  busy = false;
  let game;
  try {
    game = await api(`/api/games/${id}`);
  } catch (e) {
    statusEl.textContent = `Could not load game #${id}: ${e.message}`;
    return;
  }
  replay = { game, step: 0 };
  replayControls.hidden = false;
  infoEl.textContent = `Replaying game #${game.id}. Use ◀ ▶ or the arrow keys.`;
  await showReplayStep();
}

function stepReplay(delta) {
  if (!replay) return;
  const step = Math.min(Math.max(replay.step + delta, 0), replay.game.actions.length);
  if (step === replay.step) return;
  replay.step = step;
  showReplayStep().catch(e => { statusEl.textContent = `Error: ${e.message}`; });
}

document.getElementById("replay-load").addEventListener("submit", e => {
  e.preventDefault();
  const id = parseInt(document.getElementById("replay-id").value, 10);
  if (id > 0) startReplay(id);
});
prevBtn.addEventListener("click", () => stepReplay(-1));
nextBtn.addEventListener("click", () => stepReplay(1));
document.getElementById("replay-exit").addEventListener("click", () => newGame().catch(e => { statusEl.textContent = `Error: ${e.message}`; }));
document.addEventListener("keydown", e => {
  if (!replay || e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") stepReplay(-1);
  if (e.key === "ArrowRight") stepReplay(1);
});

document.getElementById("new").addEventListener("click", newGame);
newGame().catch(e => { statusEl.textContent = `Error: ${e.message}`; });
loadLeaderboard();
