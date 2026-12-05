// Embercourt presentation. Rules, histories and AI requests remain in app.js.
let courtAnimations = [];
let courtAudio = null;
const COURT_TIMING = Object.freeze({ slide: 280, impact: 140, eliminate: 300, reaction: 460, blink: 1500 });
const courtActiveAnimations = new Set();
const courtFoxBlinks = new Map();
const courtFoxPoses = new Map();

function courtTrack(animation, blocking = false, finish = () => {}) {
  courtActiveAnimations.add(animation);
  const done = animation.finished.catch(() => {}).then(() => {
    courtActiveAnimations.delete(animation);
    finish();
  });
  if (blocking) courtAnimations.push(done);
  return animation;
}

function courtCancelAnimations() {
  for (const animation of courtActiveAnimations) animation.cancel();
  courtActiveAnimations.clear();
  courtFoxBlinks.clear();
  courtFoxPoses.clear();
  courtAnimations = [];
  board.querySelectorAll(".capture-ghost,.capture-chip").forEach(node => node.remove());
}

function courtPose(fox, frames, options, blocking = false) {
  courtFoxPoses.get(fox)?.cancel();
  const pose = courtTrack(fox.querySelector(".fox-head").animate(frames, options), blocking,
    () => { if (courtFoxPoses.get(fox) === pose) courtFoxPoses.delete(fox); });
  courtFoxPoses.set(fox, pose);
  return pose;
}

function courtCaptureReaction(player) {
  const fox = document.querySelector(player === human ? ".fox-left" : ".fox-right");
  const eye = fox.querySelector(".fox-eye");
  courtFoxBlinks.get(fox)?.cancel();
  // The longer capture blink starts at impact; CSS owns the quieter idle looks.
  const blink = courtTrack(eye.animate([
    { opacity: 0, transform: "scaleY(0)" },
    { opacity: 1, transform: "scaleY(1)", offset: .16 },
    { opacity: 1, transform: "scaleY(1)", offset: .30 },
    { opacity: 0, transform: "scaleY(0)", offset: .50 },
    { opacity: .85, transform: "scaleY(.8)", offset: .65 },
    { opacity: .85, transform: "scaleY(.8)", offset: .78 },
    { opacity: 0, transform: "scaleY(0)" },
  ], { id: "fox-capture-blink", duration: COURT_TIMING.blink, delay: COURT_TIMING.impact, easing: "ease-in-out" }), false,
    () => { if (courtFoxBlinks.get(fox) === blink) courtFoxBlinks.delete(fox); });
  courtFoxBlinks.set(fox, blink);
  // Head and ear layers move independently of the sleeping tail and breathing.
  const lean = player === human ? -1.5 : 1.5;
  courtPose(fox, [
    { translate: "0 0", rotate: "0deg" },
    { translate: "0 -2px", rotate: `${lean}deg`, offset: .35 },
    { translate: "0 0", rotate: "0deg" },
  ], { id: "fox-capture-reaction", duration: COURT_TIMING.reaction, delay: COURT_TIMING.impact, easing: "ease-out" }, true);
  const other = document.querySelector(player === human ? ".fox-right" : ".fox-left");
  courtPose(other, [
    { translate: "0 0", rotate: "0deg" },
    { translate: "0 2px", rotate: `${-lean}deg`, offset: .25 },
    { translate: "0 0", rotate: "0deg" },
  ], { id: "fox-lost-bead", duration: 1100, delay: COURT_TIMING.impact, easing: "ease-in-out" });
}
const courtReducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const courtMotion = () => !courtReducedMotion.matches && document.documentElement.dataset.motion !== "off";

function courtDrawFrame() {
  const outer = "M-18-43C35-47 68-36 116-40S186-42 220-41 294-36 331-42 393-48 420-39C450-30 457-7 451 28S446 81 449 122 445 181 450 218 458 285 451 323 453 365 426 378C393 394 358 381 319 384S248 380 215 384 146 381 108 383 39 391-5 382C-41 375-53 350-48 315S-49 256-47 219-54 151-49 113-49 56-50 25C-54-11-49-37-18-43Z";
  const inner = "M-15-32C34-36 69-25 116-29S187-31 220-30 295-25 333-31 390-37 416-28C439-21 445-4 440 27S435 82 438 123 434 181 439 219 446 284 440 321 441 354 420 366C392 381 358 370 319 373S248 369 215 373 146 370 108 372 41 379-3 371C-31 365-42 346-37 315S-38 256-36 220-43 151-38 114-38 57-39 26C-43-5-40-27-15-32Z";
  const defs = el("defs", {});
  const pattern = el("pattern", { id: "court-paper", width: 64, height: 64, patternUnits: "userSpaceOnUse" }, defs);
  el("image", { href: "/static/embercourt/paper-grain.png", width: 64, height: 64 }, pattern);
  const clip = el("clipPath", { id: "court-clip" }, defs);
  el("path", { d: outer }, clip);
  el("path", { d: outer, class: "board-outer" });
  el("path", { d: inner, class: "board-inner" });
  el("rect", { x: -58, y: -49, width: 516, height: 438, fill: "url(#court-paper)", "clip-path": "url(#court-clip)", class: "paper-grain" });
}

function courtToken(sq, player, cls = `bead c${player}`) {
  const [x, y] = xy(sq);
  const g = el("g", { class: cls, transform: `translate(${x} ${y})` });
  el("circle", { cx: 0, cy: 2.2, r: 23.5, class: "bead-shade" }, g);
  el("circle", { cx: 0, cy: -1.2, r: 23.5, class: "bead-surface" }, g);
  el("path", { d: "M-17-12A20 20 0 0 1 12-18", class: "bead-highlight" }, g);
  el("use", { href: player === 0 ? "#sun-mark" : "#moon-mark", x: -15, y: -17, width: 30, height: 30, class: "stamp" }, g);
  return g;
}

function courtPlaySound(captured) {
  if (!document.getElementById("sound-toggle").checked) return;
  try {
    courtAudio ??= new (window.AudioContext || window.webkitAudioContext)();
    courtAudio.resume();
    const oscillator = courtAudio.createOscillator(), gain = courtAudio.createGain();
    oscillator.type = "sine";
    oscillator.frequency.setValueAtTime(captured ? 460 : 310, courtAudio.currentTime);
    oscillator.frequency.exponentialRampToValueAtTime(captured ? 180 : 220, courtAudio.currentTime + .11);
    gain.gain.setValueAtTime(.045, courtAudio.currentTime);
    gain.gain.exponentialRampToValueAtTime(.0001, courtAudio.currentTime + .14);
    oscillator.connect(gain).connect(courtAudio.destination);
    oscillator.start(); oscillator.stop(courtAudio.currentTime + .15);
  } catch (_) { /* Audio is optional when the browser disallows it. */ }
}

function courtAnimateMove(before, after, move) {
  courtAnimations = [];
  if (!before || !move || move.src < 0 || move.dst < 0) return;
  if (before[move.src] < 0 || after[move.src] >= 0 || after[move.dst] !== before[move.src]) return;
  const captured = Number.isInteger(move.captured) && before[move.captured] >= 0 && after[move.captured] < 0;
  courtPlaySound(captured);
  if (!courtMotion()) return;
  const [sx, sy] = xy(move.src), [dx, dy] = xy(move.dst);
  const piece = board.querySelector(`.bead[data-square="${move.dst}"]`);
  if (piece) {
    piece.dataset.animating = "move";
    const a = piece.animate([
      { transform: `translate(${sx}px,${sy}px)` },
      { transform: `translate(${(sx + dx) / 2}px,${(sy + dy) / 2 - 5}px)` },
      { transform: `translate(${dx}px,${dy}px)` },
    ], { id: "bead-slide", duration: COURT_TIMING.slide, easing: "cubic-bezier(.22,.7,.2,1)" });
    courtTrack(a, true, () => delete piece.dataset.animating);
  }
  if (captured) {
    const [cx, cy] = xy(move.captured);
    const ghost = courtToken(move.captured, before[move.captured], `bead c${before[move.captured]} capture-ghost`);
    const a = ghost.animate([
      { opacity: 1, transform: `translate(${cx}px,${cy}px) scale(1) rotate(0deg)` },
      { opacity: .9, transform: `translate(${cx}px,${cy - 5}px) scale(1.06) rotate(-4deg)`, offset: .22 },
      { opacity: 0, transform: `translate(${cx}px,${cy - 22}px) scale(.3) rotate(15deg)` },
    ], { id: "bead-elimination", duration: COURT_TIMING.eliminate, delay: COURT_TIMING.impact, easing: "ease-out", fill: "both" });
    courtTrack(a, true, () => ghost.remove());
    for (let i = 0; i < 5; i++) {
      const angle = (i / 5) * Math.PI * 2;
      const tx = Math.cos(angle) * 25, ty = Math.sin(angle) * 18 - 12;
      const chip = el("path", { d: "M-2-4 3 0-2 4Z", class: "capture-chip", transform: `translate(${cx} ${cy})` });
      const c = chip.animate([
        { opacity: 0, transform: `translate(${cx}px,${cy}px) scale(.2)` },
        { opacity: .85, offset: .25 },
        { opacity: 0, transform: `translate(${cx + tx}px,${cy + ty}px) rotate(${i * 42}deg) scale(.5)` },
      ], { id: "bead-elimination", duration: COURT_TIMING.eliminate, delay: COURT_TIMING.impact, easing: "ease-out", fill: "both" });
      courtTrack(c, false, () => chip.remove());
    }
    courtCaptureReaction(before[move.src]);
  } else {
    const player = before[move.src];
    const fox = document.querySelector(player === human ? ".fox-left" : ".fox-right");
    courtPose(fox, [{ rotate: "0deg" },
      { rotate: player === human ? "-.8deg" : ".8deg", offset: .4 }, { rotate: "0deg" }],
    { id: "fox-follow-move", duration: 520, easing: "ease-in-out" });
  }
}

function courtWait() { return Promise.all(courtAnimations); }

function courtFoxMood(player, turn, result, difference, reviewing = false) {
  if (reviewing) return "resting";
  if (result) return result.winner === null ? "resting" :
    COLOURS.indexOf(result.winner) === player ? "celebrating" : "defeated";
  if (player === turn) return player === human ? "watching" : "thinking";
  return difference <= -3 ? "worried" : "resting";
}

function courtScene(kind = "") {
  const court = document.getElementById("court");
  court.dataset.phase = kind.includes("error") ? "error" : kind.includes("model") ? "thinking" :
    kind.includes("chain") ? "chain" : kind.includes("capture") ? "capture" : replay ? "replay" : "playing";
  const owner = state?.result?.winner ?? state?.turn;
  court.dataset.turnOwner = !replay && owner && COLOURS.indexOf(owner) !== human ? "ai" : "human";
  if (!state) { court.dataset.stage = "opening"; return; }
  const total = state.counts.carnelian + state.counts.turquoise;
  court.dataset.stage = total >= 20 ? "opening" : total > 10 ? "midgame" : "endgame";
  const turn = COLOURS.indexOf(state.turn);
  for (const [selector, player] of [[".fox-left", human], [".fox-right", 1 - human]]) {
    const difference = state.counts[COLOURS[player]] - state.counts[COLOURS[1 - player]];
    const fox = document.querySelector(selector);
    fox.dataset.mood = courtFoxMood(player, turn, state.result, difference, !!replay);
    fox.dataset.standing = difference > 0 ? "leading" : difference < 0 ? "trailing" : "even";
  }
  const eyebrow = document.getElementById("turn-eyebrow");
  eyebrow.textContent = replay ? "REPLAY" : state.result ? "MATCH COMPLETE" :
    kind.includes("error") ? "LET’S RECONNECT" : kind.includes("chain") ? "CHAIN CAPTURE" :
    kind.includes("capture") ? "CAPTURE REQUIRED" : turn === human ? "YOUR TURN" : "OPPONENT’S TURN";
  document.querySelector(".turn-emblem use").setAttribute("href", turn === 0 ? "#sun-mark" : "#moon-mark");
  document.querySelector("#move-number b").textContent = String(Math.max(1, state.turn_number + (state.result ? 0 : 1))).padStart(2, "0");
}

function courtUpdateHud() {
  if (!state) return;
  for (const [id, player] of [["human", human], ["ai", 1 - human]]) {
    const hud = document.getElementById(`${id}-hud`);
    const colour = COLOURS[player];
    const count = document.getElementById(`${id}-count`);
    const remaining = state.counts[colour];
    if (Number(count.textContent) !== remaining && courtMotion()) {
      courtTrack(count.animate([{ opacity: .3, translate: "0 -5px" }, { opacity: 1, translate: "0 0" }],
        { id: "bead-count-change", duration: 380, easing: "ease-out" }));
    }
    count.textContent = remaining;
    const taken = 12 - state.counts[COLOURS[1 - player]];
    hud.setAttribute("aria-label", `${id === "human" ? "Your" : "AI"} ${NAMES[colour]} beads remaining: ${remaining}; ${taken} captured`);
    hud.classList.toggle("active", !state.result && COLOURS.indexOf(state.turn) === player);
    const medallion = hud.querySelector(".team-medallion");
    medallion.className = `team-medallion ${player === 0 ? "sun" : "moon"}`;
    hud.querySelectorAll("use").forEach(u => u.setAttribute("href", player === 0 ? "#sun-mark" : "#moon-mark"));
  }
  const last = document.getElementById("last-ai");
  last.hidden = !lastModelMove || !!replay;
  last.textContent = lastModelMove ? "Last AI: " + lastModelMove : "";
  document.getElementById("material-summary").textContent =
    `You: ${state.counts[COLOURS[human]]} remaining · ${12 - state.counts[COLOURS[1 - human]]} captured\n` +
    `BarahAI: ${state.counts[COLOURS[1 - human]]} remaining · ${12 - state.counts[COLOURS[human]]} captured`;
  document.getElementById("view-result").hidden = !state.result || !!replay;
  document.getElementById("resume-saved").hidden = !replay || !(resumeSession || readSession());
  document.getElementById("session-status").textContent = replay ? "Reviewing a saved game. Return to continue playing." :
    state.result ? "Game finished. Your next game will start with twelve beads each." :
    storageAvailable ? "Your progress saves on this device after each move." : "Device storage is unavailable. Keep this tab open to continue.";
  document.getElementById("local-preview-label").hidden = !infoEl.textContent.includes("local-art-preview");
  courtScene(turnEl.className);
}

const courtSettings = document.getElementById("settings-dialog");
const courtHelp = document.getElementById("help-dialog");
const courtGame = document.getElementById("game-dialog");
function courtCloseMenus() {
  for (const dialog of [courtSettings, courtHelp, courtGame]) if (dialog.open) dialog.close();
}

document.getElementById("settings-open").addEventListener("click", () => courtSettings.showModal());
document.getElementById("help-open").addEventListener("click", () => courtHelp.showModal());
document.getElementById("game-open").addEventListener("click", () => { courtGame.showModal(); loadLeaderboard(); });
document.querySelectorAll("[data-close]").forEach(b => b.addEventListener("click", () => b.closest("dialog").close()));
document.getElementById("court-new").addEventListener("click", requestNewGame);
for (const dialog of [courtSettings, courtHelp, courtGame]) {
  dialog.addEventListener("click", e => {
    const r = dialog.getBoundingClientRect();
    if (e.target === dialog && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) dialog.close();
  });
}

let courtConfirmResolve = null;
const courtConfirmation = document.getElementById("confirm-dialog");
function courtConfirm(title, message, accept) {
  if (courtConfirmResolve) return Promise.resolve(false);
  document.getElementById("confirm-title").textContent = title;
  document.getElementById("confirm-copy").textContent = message;
  document.getElementById("confirm-accept").textContent = accept;
  courtConfirmation.returnValue = "";
  courtConfirmation.showModal();
  return new Promise(resolve => { courtConfirmResolve = resolve; });
}
document.getElementById("confirm-cancel").addEventListener("click", () => courtConfirmation.close("cancel"));
document.getElementById("confirm-accept").addEventListener("click", () => courtConfirmation.close("accept"));
courtConfirmation.addEventListener("close", () => {
  const resolve = courtConfirmResolve;
  courtConfirmResolve = null;
  resolve?.(courtConfirmation.returnValue === "accept");
});

const courtMotionToggle = document.getElementById("motion-toggle");
const courtSoundToggle = document.getElementById("sound-toggle");
try {
  courtMotionToggle.checked = localStorage.getItem("embercourt-motion") !== "off";
  courtSoundToggle.checked = localStorage.getItem("embercourt-sound") === "on";
} catch (_) { /* Preferences still work when storage is blocked. */ }
function courtSyncMotion() {
  document.documentElement.dataset.motion = courtMotionToggle.checked ? "on" : "off";
  if (!courtMotion()) courtCancelAnimations();
}
courtReducedMotion.addEventListener("change", courtSyncMotion);
courtMotionToggle.addEventListener("change", () => {
  courtSyncMotion();
  try { localStorage.setItem("embercourt-motion", courtMotionToggle.checked ? "on" : "off"); } catch (_) { /* optional */ }
});
courtSoundToggle.addEventListener("change", () => {
  try { localStorage.setItem("embercourt-sound", courtSoundToggle.checked ? "on" : "off"); } catch (_) { /* optional */ }
});
courtSyncMotion();
