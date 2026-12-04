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
const NAMES = { carnelian: "Sun", turquoise: "Moon" };
const QUIET_LIMIT = 40;

let actions = [], state = null, selected = null, busy = false, recorded = false, lastMove = null;
let replay = null;     // {game, step} while replaying a recorded game
let gen = 0;           // bumped by every new game or replay, so stale async results are dropped
let human = 0;         // the human's colour for the current game (fixed when the game starts)
let lastModelMove = ""; // notation of the model's last move, shown in the banner
let drawnBoard = null;
let savedId = null;    // id of the finished game once it is recorded
const SESSION_KEY = "embercourt-session-v1";
let resumeSession = null;
let storageAvailable = true;

const rc = sq => [Math.floor(sq / 5), sq % 5];
const xy = sq => { const [r, c] = rc(sq); return [c * STEP, r * 85]; };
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
    const error = new Error(detail);
    error.status = res.status;
    throw error;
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
  if (typeof courtScene === "function") courtScene(kind);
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
    b.addEventListener("click", () => runFeedbackAction(b, action.run));
    turnEl.appendChild(b);
  }
}

async function runFeedbackAction(button, action) {
  if (button.disabled) return;
  button.disabled = true;
  try { await action(); }
  catch (e) { toast(`Could not complete that action: ${e.message}.`); }
  finally { button.disabled = false; }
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
    banner("over", w === null ? "Draw" : (COLOURS.indexOf(w) === human ? "You win!" : "AI wins"),
      explain(state.result), w === null ? null : COLOURS.indexOf(w));
  } else if (turn !== human) {
    banner("model", "BarahAI is thinking", "Finding its next move…", turn);
  } else if (busy) {
    banner("moving", "Your move", "Finishing the move…", human);
  } else if (state.chain >= 0) {
    banner("you chain", "Keep jumping", "Continue with the highlighted bead", human);
  } else if (state.legal.some(m => m.captured !== null)) {
    banner("you capture", "Make the jump", "Select a ringed bead, then its landing point.", human);
  } else {
    const warning = drawWarning();
    banner("you", "Your move", warning || "Choose a bead, then a highlighted point.", human);
  }
}

function showGameOver() {
  const r = state.result;
  const w = r.winner;
  document.getElementById("go-title").textContent =
    w === null ? "Draw" : (COLOURS.indexOf(w) === human ? "You win!" : "The model wins");
  document.getElementById("go-reason").textContent = explain(r);
  document.getElementById("go-stats").textContent =
    `${state.turn_number} turn${state.turn_number === 1 ? "" : "s"} · beads left: Sun ${state.counts.carnelian}, Moon ${state.counts.turquoise}` +
    (savedId ? ` · saved as game #${savedId}` : "");
  if (!overEl.open) overEl.showModal();
}

function closeGameOver() { if (overEl.open) overEl.close(); }

function readSession() {
  try {
    const value = JSON.parse(localStorage.getItem(SESSION_KEY));
    if (!value || value.version !== 1 || !COLOURS.includes(value.human_colour) ||
        !["search", "policy"].includes(value.mode) || !Array.isArray(value.actions) ||
        !value.actions.length || value.actions.length > 1500 ||
        value.actions.some(a => !Number.isInteger(a) || a < 0 || a > 200)) return null;
    return value;
  } catch (_) { return null; }
}

function persistSession() {
  if (replay || !state) return;
  try {
    if (state.result || !actions.length) localStorage.removeItem(SESSION_KEY);
    else localStorage.setItem(SESSION_KEY, JSON.stringify({ version: 1, actions: actions.slice(),
      human_colour: COLOURS[human], mode: modeSel.value, lastModelMove }));
  } catch (_) { storageAvailable = false; }
}

function clearSession() { try { localStorage.removeItem(SESSION_KEY); } catch (_) { storageAvailable = false; } }

function persistPreferences() {
  try {
    localStorage.setItem("embercourt-side", colourSel.value);
    localStorage.setItem("embercourt-opponent", modeSel.value);
  } catch (_) { /* The current choices still work without device storage. */ }
}

async function requestNewGame() {
  if (state && !state.result && actions.length && !replay &&
      !await courtConfirm("Start a new game?", "This will replace the game saved on this device.", "Start new game")) return false;
  courtCloseMenus();
  await newGame();
  return true;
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
  if (!state) return;
  const before = drawnBoard;
  const focus = document.activeElement?.getAttribute("data-square");
  board.innerHTML = "";
  courtDrawFrame();
  drawLines();
  for (let sq = 0; sq < 25; sq++) {
    const [x, y] = xy(sq);
    el("circle", { cx: x, cy: y, r: 8.3, class: "point" });
    el("circle", { cx: x, cy: y, r: 44, class: "hit" }).addEventListener("click", () => clickSquare(sq));
  }
  if (lastMove && lastMove.src >= 0 && lastMove.dst >= 0) {
    const [x1, y1] = xy(lastMove.src), [x2, y2] = xy(lastMove.dst);
    el("line", { x1, y1, x2, y2, class: "last" });
  }
  const myTurn = isMyTurn();
  const movable = new Set(myTurn ? state.legal.map(m => m.src) : []);
  state.board.forEach((p, sq) => {
    if (p < 0) return;
    const cls = `bead c${p}` + (sq === selected ? " selected" : "") + (movable.has(sq) ? " movable" : " idle");
    const g = courtToken(sq, p, cls);
    g.setAttribute("data-square", sq);
    g.setAttribute("role", "button");
    g.setAttribute("aria-label", `${NAMES[COLOURS[p]]} bead on ${sqName(sq)}${movable.has(sq) ? ", can move" : ""}`);
    g.setAttribute("tabindex", movable.has(sq) ? "0" : "-1");
    g.setAttribute("aria-pressed", sq === selected ? "true" : "false");
    g.addEventListener("click", () => clickSquare(sq));
    g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); clickSquare(sq); } });
    if (sq === selected) el("circle", { cx: 0, cy: -1, r: 31, class: "selection-ring" }, g);
  });
  if (myTurn && selected === null) {
    for (const sq of new Set(state.legal.filter(m => m.captured !== null).map(m => m.src))) {
      const [x, y] = xy(sq);
      el("circle", { cx: x, cy: y - 1, r: 31, class: "must" });
    }
  }
  if (myTurn && selected !== null) {
    for (const m of state.legal.filter(m => m.src === selected)) {
      const [x, y] = xy(m.dst);
      const t = el("circle", { cx: x, cy: y, r: 23, class: "target" + (m.captured !== null ? " capture" : ""),
        role: "button", tabindex: "0", "data-square": m.dst, "aria-label": `Move to ${sqName(m.dst)}${m.captured !== null ? ", capture" : ""}` });
      t.addEventListener("click", () => play(m));
      t.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); play(m); } });
    }
  }
  historyEl.innerHTML = "";
  for (const move of state.history) {
    const li = document.createElement("li");
    li.textContent = `${NAMES[move.player]}: ${move.notation}`;
    historyEl.appendChild(li);
  }
  historyEl.scrollTop = historyEl.scrollHeight;
  courtAnimateMove(before, state.board, lastMove);
  drawnBoard = state.board.slice();
  courtUpdateHud();
  if (focus !== null && focus !== undefined) board.querySelector(`[data-square="${focus}"][tabindex="0"]`)?.focus({ preventScroll: true });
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
      toast("Keep jumping with the highlighted bead.");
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
    const legalMove = state.legal.find(m => m.src === selected && m.dst === sq);
    if (legalMove) play(legalMove);
    else toast(`The bead on ${sqName(selected)} can't move to ${sqName(sq)}. Pick a highlighted point.`);
  } else {
    toast("Click one of your beads first.");
  }
}

// --- game flow --------------------------------------------------------------------

async function refresh() {
  const g = gen;
  const requested = actions.slice();
  busy = true;
  let s, analysis;
  try {
    const results = await Promise.allSettled([api("/api/state", { actions: requested }), api("/api/analyse", { actions: requested })]);
    if (results[0].status === "rejected") throw results[0].reason;
    s = results[0].value;
    analysis = results[1].status === "fulfilled" ? results[1].value : null;
  } catch (e) {
    if (g !== gen) return;
    busy = true; // the action list may be ahead of the board; only Retry/New game may proceed
    if (e.status === 422) banner("error", "Saved game unavailable", "These moves could not be restored. Start a new game to continue.", null,
      { label: "New game", run: requestNewGame });
    else banner("error", "Connection problem", `Could not load the game: ${e.message}.`, null,
      { label: "Retry", run: () => refresh() });
    return;
  }
  if (g !== gen) return;
  state = s;
  selected = state.chain < 0 ? null : state.chain;
  evalFill.style.width = `${50 + 50 * (analysis?.carnelian_value ?? 0)}%`;
  evalFill.parentElement.setAttribute("aria-label", analysis ? "Sun versus Moon evaluation" : "Evaluation unavailable");
  persistSession();
  render();
  updateBanner();
  await courtWait();
  if (g !== gen) return;
  busy = false;
  render();
  updateBanner();
  if (state.result) {
    if (!recorded) {
      recorded = true;
      showGameOver();
      const status = document.getElementById("record-status");
      status.textContent = "Saving the result…";
      const record = { actions: actions.slice(), human_colour: COLOURS[human], mode: modeSel.value };
      const player = playerName();
      if (player) record.player = player;
      api("/api/games", record).then(r => {
        if (g !== gen) return;
        savedId = r.id;
        status.textContent = `Saved as game #${r.id}. Find it in Game → Replay.`;
        // Do not reopen the result if the player has chosen to inspect the board.
        document.getElementById("go-stats").textContent =
          `${state.turn_number} turn${state.turn_number === 1 ? "" : "s"} · Sun ${state.counts.carnelian} · Moon ${state.counts.turquoise}`;
        loadLeaderboard();
      }).catch(() => {
        if (g === gen) status.textContent = "The result could not be saved. You can still inspect this game.";
      });
    }
    return;
  }
  if (COLOURS.indexOf(state.turn) !== human) await modelMove();
}

async function play(m) {
  if (busy || !isMyTurn() || !state.legal.some(x => x.action === m.action)) return;
  busy = true;
  lastMove = m;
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
    r = await api("/api/move", { actions: actions.slice(), mode: modeSel.value, simulations: 150 });
    if (g !== gen) return;
    if (!state.legal.some(m => m.action === r.action)) throw new Error("the model returned an invalid move");
  } catch (e) {
    if (g !== gen) return;
    busy = true;
    banner("error", "AI could not move", `${e.message}. Your game is saved.`, null,
      { label: "Retry", run: () => modelMove() });
    return;
  }
  if (g !== gen) return;
  lastMove = state.legal.find(m => m.action === r.action);
  lastModelMove = r.notation + (r.captured ? " · captured a bead" : "");
  actions.push(r.action);
  infoEl.textContent = `Model v${r.model_version} · ${r.mode} · ${r.latency_ms} ms`;
  await refresh();
}

async function newGame(session = null) {
  const g = ++gen;
  courtCancelAnimations();
  endReplayControls();
  closeGameOver();
  if (session) {
    colourSel.value = session.human_colour;
    modeSel.value = session.mode;
  } else clearSession();
  human = COLOURS.indexOf(colourSel.value);
  persistPreferences();
  drawnBoard = null;
  actions = session ? session.actions.slice() : [];
  selected = null; recorded = false; lastMove = null; busy = true;
  lastModelMove = session?.lastModelMove || ""; savedId = null;
  state = null;
  board.innerHTML = "";
  updateBanner();
  try {
    const m = await api("/api/model");
    if (g !== gen) return;
    infoEl.textContent = `Champion v${m.champion.version}` + (m.shadow ? ` · v${m.shadow.version} in shadow mode` : "");
  } catch (_) { if (g === gen) infoEl.textContent = "Model information unavailable"; }
  if (g !== gen) return;
  await refresh();
  if (session && g === gen && state) toast("Your saved game has been restored.");
}

colourSel.addEventListener("change", async () => {
  const accepted = await requestNewGame();
  if (!accepted) colourSel.value = COLOURS[human];
});
modeSel.addEventListener("change", () => {
  persistPreferences();
  persistSession();
  if (state && !state.result && !replay) toast("The AI will use this setting from its next move.");
});
document.getElementById("go-new").addEventListener("click", () => { courtCloseMenus(); newGame(); });
document.getElementById("go-close").addEventListener("click", closeGameOver);
document.getElementById("view-result").addEventListener("click", () => { courtCloseMenus(); showGameOver(); });
document.getElementById("resume-saved").addEventListener("click", () => { courtCloseMenus(); exitReplay(); });
document.addEventListener("keydown", e => {
  if (e.target.closest("dialog") || ["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(e.target.tagName)) return;
  if (e.key === "Escape" && selected !== null && state && state.chain < 0) { selected = null; render(); }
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
  const retry = document.getElementById("leaderboard-retry");
  retry.hidden = true;
  body.innerHTML = "";
  const message = document.createElement("td");
  message.colSpan = 6; message.textContent = "Loading results…";
  body.appendChild(document.createElement("tr")).appendChild(message);
  let rows;
  try { rows = await api("/api/leaderboard?limit=10"); }
  catch (_) { message.textContent = "Results could not be loaded."; retry.hidden = false; return; }
  body.innerHTML = "";
  if (!rows.length) {
    message.textContent = "No named games yet. Add a name above and finish a game.";
    body.appendChild(document.createElement("tr")).appendChild(message);
    return;
  }
  for (const r of rows) {
    const tr = document.createElement("tr");
    for (const v of [r.player, `v${r.model_version}`, r.wins, r.draws, r.losses, r.score.toFixed(2)]) {
      tr.appendChild(document.createElement("td")).textContent = v;
    }
    body.appendChild(tr);
  }
}
document.getElementById("leaderboard-retry").addEventListener("click", loadLeaderboard);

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
  busy = true;
  prevBtn.disabled = nextBtn.disabled = true;
  const shown = game.actions.slice(0, step);
  let s, analysis;
  try {
    [s, analysis] = await Promise.all([api("/api/state", { actions: shown }), api("/api/analyse", { actions: shown })]);
  } catch (e) {
    if (g === gen) { busy = false; banner("error", "Replay unavailable", e.message, null,
      { label: "Retry", run: () => showReplayStep() }); }
    return;
  }
  if (g !== gen) return;
  state = s; actions = shown; selected = null;
  lastMove = step > 0 ? game.moves[step - 1] : null;
  evalFill.style.width = `${50 + 50 * analysis.carnelian_value}%`;
  const total = game.actions.length;
  const result = game.winner ? `${NAMES[game.winner]} won` : "Draw";
  banner("replay", `Replay · ${step} / ${total}`, step === total ? result : "Use Previous and Next to review each move.");
  render();
  await courtWait();
  if (g !== gen) return;
  busy = false;
  prevBtn.disabled = step === 0;
  nextBtn.disabled = step === total;
}

async function startReplay(id) {
  if (state && !state.result && actions.length && !replay &&
      !await courtConfirm("Review a saved game?", "Your current game will stay saved on this device.", "Open replay")) return;
  const stored = replay ? resumeSession : readSession();
  const g = ++gen;
  courtCancelAnimations();
  closeGameOver();
  busy = true;
  let game;
  try { game = await api(`/api/games/${id}`); }
  catch (e) {
    if (g === gen) {
      busy = false;
      toast(`Could not load game #${id}: ${e.message}.`);
      if (!replay && state && COLOURS.indexOf(state.turn) !== human) await refresh();
    }
    return;
  }
  if (g !== gen) return;
  courtCloseMenus();
  resumeSession = stored;
  human = COLOURS.indexOf(game.human_colour);
  replay = { game, step: 0 };
  drawnBoard = null;
  lastModelMove = "";
  replayControls.hidden = false;
  infoEl.textContent = `Replaying game #${game.id}.`;
  await showReplayStep();
}

async function exitReplay() {
  const session = resumeSession || readSession();
  resumeSession = null;
  await newGame(session);
}

function stepReplay(delta) {
  if (!replay || busy) return;
  const step = Math.min(Math.max(replay.step + delta, 0), replay.game.actions.length);
  if (step === replay.step) return;
  replay.step = step;
  showReplayStep();
}

document.getElementById("replay-load").addEventListener("submit", e => {
  e.preventDefault();
  const id = Number(document.getElementById("replay-id").value);
  if (Number.isSafeInteger(id) && id > 0) startReplay(id);
  else toast("Enter a positive game number.");
});
prevBtn.addEventListener("click", () => stepReplay(-1));
nextBtn.addEventListener("click", () => stepReplay(1));
document.getElementById("replay-exit").addEventListener("click", exitReplay);
document.addEventListener("keydown", e => {
  if (!replay || e.target.closest("dialog") || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (e.key === "ArrowLeft") { e.preventDefault(); stepReplay(-1); }
  if (e.key === "ArrowRight") { e.preventDefault(); stepReplay(1); }
});

document.getElementById("new").addEventListener("click", requestNewGame);
window.addEventListener("DOMContentLoaded", () => {
  try {
    const side = localStorage.getItem("embercourt-side"), mode = localStorage.getItem("embercourt-opponent");
    if (COLOURS.includes(side)) colourSel.value = side;
    if (["search", "policy"].includes(mode)) modeSel.value = mode;
  } catch (_) { /* Use the initial preferences when storage is unavailable. */ }
  newGame(readSession()).catch(e => banner("error", "Could not start a game", e.message, null,
    { label: "Retry", run: () => newGame(readSession()) }));
  loadLeaderboard();
});
