// Barah Goti web client. The server is stateless: we keep the action list and send it with every request.
const SVG = "http://www.w3.org/2000/svg";
const STEP = 100;
const board = document.getElementById("board");
const infoEl = document.getElementById("info");
const historyEl = document.getElementById("history");
const evalFill = document.getElementById("eval-fill");
const turnEl = document.getElementById("turn");
const toastEl = document.getElementById("toast");
const overEl = document.getElementById("gameover");
const colourSel = document.getElementById("colour");
const modeSel = document.getElementById("mode");
const COLOURS = ["carnelian", "turquoise"];
const NAMES = { carnelian: "Carnelian", turquoise: "Turquoise" };
const QUIET_LIMIT = 40;

let actions = [], state = null, selected = null, busy = false, recorded = false, lastMove = null;
let replay = null;     // {game, step} while replaying a recorded game
let gen = 0;           // bumped by every new game or replay, so stale async results are dropped
let human = 0;         // the human's colour for the current game (fixed when the game starts)
let lastModelMove = ""; // notation of the model's last move, shown in the banner
let savedId = null;    // id of the finished game once it is recorded

const rc = sq => [Math.floor(sq / 5), sq % 5];
const xy = sq => { const [r, c] = rc(sq); return [c * STEP, r * STEP]; };
const strong = sq => { const [r, c] = rc(sq); return (r + c) % 2 === 0; };
const sqName = sq => "abcde"[sq % 5] + (5 - Math.floor(sq / 5));

async function api(path, body) {
  let res;
  try {
    res = await fetch(path, { method: body ? "POST" : "GET", headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : undefined });
  } catch (e) {
    throw new Error("can't reach the server");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (e) { /* not JSON */ }
    throw new Error(detail);
  }
  return res.json();
}

function el(name, attrs, parent = board) {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent.appendChild(e);
  return e;
}

// --- feedback ------------------------------------------------------------------

let toastTimer = null;
function toast(text) {
  toastEl.textContent = text;
  board.classList.remove("nope");
  void board.getBoundingClientRect(); // restart the shake animation
  board.classList.add("nope");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toastEl.textContent = ""; }, 3500);
}

function banner(kind, title, sub = "", dotColour = null, action = null) {
  turnEl.className = kind;
  const dot = turnEl.querySelector(".dot");
  dot.className = "dot" + (dotColour === null ? "" : ` c${dotColour}`);
  dot.style.visibility = dotColour === null ? "hidden" : "visible";
  turnEl.querySelector(".title").textContent = title;
  turnEl.querySelector(".sub").innerHTML = "";
  turnEl.querySelector(".sub").append(...(Array.isArray(sub) ? sub : [sub]));
  turnEl.querySelector("button")?.remove();
  if (action) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = action.label;
    b.addEventListener("click", action.run);
    turnEl.appendChild(b);
  }
}

function span(text, cls) {
  const s = document.createElement("span");
  s.textContent = text;
  if (cls) s.className = cls;
  return s;
}

const REASONS = {
  captured_all: (w, l) => `${w} captured every one of ${l}'s beads.`,
  blocked: (w, l) => `${l} had no legal move left.`,
  quiet: () => `${QUIET_LIMIT} turns in a row passed without a capture.`,
  repetition: () => "The same position came up for the third time.",
  max_turns: () => "The game reached the 300-turn limit.",
};

function explain(result) {
  if (result.winner === null) return REASONS[result.reason]?.() ?? `Draw (${result.reason}).`;
  const w = NAMES[result.winner], l = NAMES[COLOURS[1 - COLOURS.indexOf(result.winner)]];
  return REASONS[result.reason]?.(w, l) ?? result.reason;
}

// Draw rules the player should see coming.
function drawWarning() {
  if (!state || state.result) return null;
  const left = QUIET_LIMIT - state.quiet_turns;
  if (left <= 10) return span(` ${left} turn${left === 1 ? "" : "s"} without a capture left before a draw.`, "warn");
  return null;
}

function updateBanner() {
  if (replay) return;
  if (!state) { banner("", "Loading…"); return; }
  const turn = COLOURS.indexOf(state.turn);
  if (state.result) {
    const w = state.result.winner;
    const title = w === null ? "Draw" : (COLOURS.indexOf(w) === human ? "You win!" : "The model wins");
    banner("over", title, explain(state.result), w === null ? null : COLOURS.indexOf(w),
      { label: "New game", run: () => newGame() });
    return;
  }
  if (turn === human) {
    const parts = [];
    if (lastModelMove) parts.push(span(`The model played ${lastModelMove}. `));
    if (state.chain >= 0) parts.push(span(`Keep jumping with the bead on ${sqName(state.chain)}.`));
    else if (state.legal.some(m => m.captured !== null)) parts.push(span("A capture is available, so you must capture (ringed beads)."));
    else parts.push(span("Click one of your beads, then a highlighted point."));
    const warn = drawWarning();
    if (warn) parts.push(warn);
    banner("you", `Your turn (${NAMES[COLOURS[human]]})`, parts, human);
  } else {
    banner("model", "The model is thinking", `It plays ${NAMES[COLOURS[turn]]}.`, turn);
  }
}

function showGameOver() {
  const r = state.result;
  const w = r.winner;
  document.getElementById("go-title").textContent =
    w === null ? "Draw" : (COLOURS.indexOf(w) === human ? "You win!" : "The model wins");
  document.getElementById("go-reason").textContent = explain(r);
  document.getElementById("go-stats").textContent =
    `${state.turn_number} turns · beads left: Carnelian ${state.counts.carnelian}, Turquoise ${state.counts.turquoise}` +
    (savedId ? ` · saved as game #${savedId}` : "");
  overEl.hidden = false;
}

// --- board -----------------------------------------------------------------------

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

const isMyTurn = () => !replay && state && !state.result && COLOURS.indexOf(state.turn) === human && !busy;

function render() {
  board.innerHTML = "";
  drawLines();
  for (let sq = 0; sq < 25; sq++) {
    const [x, y] = xy(sq);
    el("circle", { cx: x, cy: y, r: 6, class: "point" });
    el("circle", { cx: x, cy: y, r: 34, class: "hit" }).addEventListener("click", () => clickSquare(sq));
  }
  if (lastMove) {
    const [x1, y1] = xy(lastMove.src), [x2, y2] = xy(lastMove.dst);
    el("line", { x1, y1, x2, y2, class: "last" });
  }
  const myTurn = isMyTurn();
  const movable = new Set(myTurn ? state.legal.map(m => m.src) : []);
  state.board.forEach((p, sq) => {
    if (p < 0) return;
    const [x, y] = xy(sq);
    const cls = `bead c${p}` + (sq === selected ? " selected" : "") + (movable.has(sq) ? " movable" : " idle");
    el("circle", { cx: x, cy: y, r: 30, class: cls }).addEventListener("click", () => clickSquare(sq));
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

// Every click on the board ends in either a move, a selection, or a short explanation.
function clickSquare(sq) {
  if (replay) { toast("This is a replay. Use ◀ ▶ to step through it, or Exit to play."); return; }
  if (!state) return;
  if (state.result) { toast("The game is over. Press New game to play again."); return; }
  if (busy || COLOURS.indexOf(state.turn) !== human) { toast("Wait for the model's move."); return; }
  const piece = state.board[sq];
  const mustCapture = state.legal.some(m => m.captured !== null);
  if (piece === human) {
    if (state.chain >= 0 && sq !== state.chain) {
      toast(`Keep jumping with the bead on ${sqName(state.chain)}.`);
    } else if (state.legal.some(m => m.src === sq)) {
      selected = state.chain >= 0 ? sq : (selected === sq ? null : sq);
      render();
    } else if (mustCapture) {
      toast("A capture is mandatory: choose one of the ringed beads.");
    } else {
      toast(`The bead on ${sqName(sq)} has no legal move.`);
    }
  } else if (piece >= 0) {
    toast(`That is the model's bead. You play ${NAMES[COLOURS[human]]}.`);
  } else if (selected !== null) {
    toast(`The bead on ${sqName(selected)} can't move to ${sqName(sq)}. Pick a highlighted point.`);
  } else {
    toast("Click one of your beads first.");
  }
}

// --- game flow --------------------------------------------------------------------

async function refresh() {
  const g = gen;
  let s, analysis;
  try {
    [s, analysis] = await Promise.all([api("/api/state", { actions }), api("/api/analyse", { actions })]);
  } catch (e) {
    if (g !== gen) return;
    banner("error", "Connection problem", `Could not load the game: ${e.message}.`, null,
      { label: "Retry", run: () => refresh() });
    return;
  }
  if (g !== gen) return;
  state = s;
  busy = false;
  if (state.chain < 0) selected = null; else selected = state.chain;
  evalFill.style.height = `${50 + 50 * analysis.carnelian_value}%`;
  render();
  updateBanner();
  if (state.result) {
    if (!recorded) {
      recorded = true;
      showGameOver();
      const record = { actions, human_colour: COLOURS[human], mode: modeSel.value };
      const player = playerName();
      if (player) record.player = player;
      api("/api/games", record)
        .then(r => {
          if (g !== gen) return;
          savedId = r.id;
          showGameOver();
          infoEl.textContent = `Saved as game #${r.id}. Replay it with "Replay a game".`;
          loadLeaderboard();
        })
        .catch(() => { if (g === gen) infoEl.textContent = "The game could not be saved."; });
    }
    return;
  }
  if (COLOURS.indexOf(state.turn) !== human) await modelMove();
}

async function play(m) {
  // The old targets stay on screen until the server answers, so a quick second click
  // would send the same move twice. Block input and redraw at once.
  if (busy) return;
  busy = true;
  lastMove = m;
  lastModelMove = "";
  actions.push(m.action);
  selected = null;
  render();
  await refresh();
}

async function modelMove() {
  const g = gen;
  busy = true;
  updateBanner();
  render();
  let r;
  try {
    r = await api("/api/move", { actions, mode: modeSel.value, simulations: 150 });
  } catch (e) {
    if (g !== gen) return;
    busy = false;
    banner("error", "The model could not move", `${e.message}.`, null, { label: "Retry", run: () => modelMove() });
    return;
  }
  if (g !== gen) return;
  lastMove = state.legal.find(m => m.action === r.action);
  lastModelMove = r.captured ? `${r.notation} (captured ${r.captured})` : r.notation;
  actions.push(r.action);
  let info = `Model v${r.model_version} · ${r.mode} · ${r.latency_ms} ms`;
  if (r.shadow) {
    try {
      const sh = await api("/api/shadow");
      if (sh.moves) info += ` · shadow v${sh.shadow} agrees on ${Math.round(100 * sh.agreement)}% of ${sh.moves} moves`;
    } catch (e) { /* the summary is optional */ }
  }
  infoEl.textContent = info;
  busy = false;
  await refresh();
}

async function newGame() {
  gen++;
  endReplayControls();
  overEl.hidden = true;
  human = COLOURS.indexOf(colourSel.value);
  actions = []; selected = null; recorded = false; lastMove = null; busy = false; lastModelMove = ""; savedId = null;
  state = null;
  updateBanner();
  try {
    const m = await api("/api/model");
    infoEl.textContent = `Champion v${m.champion.version}` + (m.shadow ? ` · v${m.shadow.version} running in shadow mode` : "");
  } catch (e) { infoEl.textContent = ""; }
  await refresh();
}

// Changing sides mid-game would hand the player the model's position, so it starts a new game instead.
colourSel.addEventListener("change", () => {
  const inProgress = state && !state.result && actions.length > 0 && !replay;
  newGame().then(() => { if (inProgress) toast(`New game started: you play ${NAMES[colourSel.value]}.`); });
});
modeSel.addEventListener("change", () => {
  if (state && !state.result && !replay) toast(`The model will use "${modeSel.selectedOptions[0].text}" from its next move.`);
});
document.getElementById("go-new").addEventListener("click", () => newGame());
document.getElementById("go-close").addEventListener("click", () => { overEl.hidden = true; });
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "Escape") {
    if (!overEl.hidden) overEl.hidden = true;
    else if (selected !== null && state && state.chain < 0) { selected = null; render(); }
  }
});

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
  if (playerInput.value.trim() && !playerName()) toast("Names can only use letters and digits (up to 20).");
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
  let sub = `Model v${game.model_version}; the human played ${NAMES[game.human_colour]}. Use ◀ ▶ or the arrow keys.`;
  if (step === total) sub = (game.winner ? `${NAMES[game.winner]} won. ` : "Draw. ") + sub;
  banner("over", `Replay of game #${game.id}: move ${step} of ${total}`, sub, null,
    { label: "Exit replay", run: () => newGame() });
  prevBtn.disabled = step === 0;
  nextBtn.disabled = step === total;
  render();
}

async function startReplay(id) {
  gen++;
  busy = false;
  overEl.hidden = true;
  let game;
  try {
    game = await api(`/api/games/${id}`);
  } catch (e) {
    toast(`Could not load game #${id}: ${e.message}.`);
    return;
  }
  replay = { game, step: 0 };
  replayControls.hidden = false;
  infoEl.textContent = `Replaying game #${game.id}.`;
  await showReplayStep();
}

function stepReplay(delta) {
  if (!replay) return;
  const step = Math.min(Math.max(replay.step + delta, 0), replay.game.actions.length);
  if (step === replay.step) return;
  replay.step = step;
  showReplayStep().catch(e => toast(`Error: ${e.message}`));
}

document.getElementById("replay-load").addEventListener("submit", e => {
  e.preventDefault();
  const id = parseInt(document.getElementById("replay-id").value, 10);
  if (id > 0) startReplay(id);
  else toast("Enter a game number, for example 1.");
});
prevBtn.addEventListener("click", () => stepReplay(-1));
nextBtn.addEventListener("click", () => stepReplay(1));
document.getElementById("replay-exit").addEventListener("click", () => newGame().catch(e => toast(`Error: ${e.message}`)));
document.addEventListener("keydown", e => {
  if (!replay || e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") stepReplay(-1);
  if (e.key === "ArrowRight") stepReplay(1);
});

document.getElementById("new").addEventListener("click", () => newGame());
newGame().catch(e => banner("error", "Could not start a game", `${e.message}.`, null, { label: "Retry", run: () => newGame() }));
loadLeaderboard();
