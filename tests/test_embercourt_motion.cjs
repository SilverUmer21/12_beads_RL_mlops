// The DOM's animation API is a boundary here: assert game-event behavior and
// timeline relationships without adding a browser or a JavaScript dependency.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function rig({ human = 0, reduced = false } = {}) {
  const calls = [], active = [];
  class Node {
    constructor(id) { this.id = id; this.dataset = {}; this.checked = true; this.hidden = false; this.style = {}; }
    addEventListener() {}
    querySelector(selector) { return new Node(this.id + (selector === '.fox-eye' ? '-eye' : '-head')); }
    querySelectorAll() { return []; }
    remove() { this.removed = true; }
    animate(frames, options) {
      let finish;
      const animation = { finished: new Promise(resolve => { finish = resolve; }), complete() { finish(); },
        cancel() { this.cancelled = true; finish(); } };
      calls.push({ target: this.id, frames, options }); active.push(animation);
      return animation;
    }
  }
  const nodes = new Map();
  const node = id => { if (!nodes.has(id)) nodes.set(id, new Node(id)); return nodes.get(id); };
  const board = node('board');
  board.querySelector = () => node('moving-bead');
  const context = vm.createContext({
    document: { getElementById: node, querySelector: node, querySelectorAll: () => [], documentElement: { dataset: {} } },
    board, human, COLOURS: ['carnelian', 'turquoise'], requestNewGame() {}, localStorage: { getItem: () => null },
    matchMedia: () => ({ matches: reduced, addEventListener() {} }),
    xy: sq => [sq % 5 * 100, Math.floor(sq / 5) * 85],
    el: (name, attrs = {}) => new Node(attrs.class || name),
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../src/barahai/serve/static/embercourt.js'), 'utf8'), context);
  const before = Array(25).fill(-1), after = before.slice();
  before[12] = 0; before[7] = 1; after[2] = 0;
  return { calls, active, context, before, after, move: { src: 12, dst: 2, captured: 7 },
    run(code) { return vm.runInContext(code, context); } };
}

test('the capturing side blinks on the same impact timeline as bead elimination', () => {
  const r = rig();
  r.context.input = r;
  r.run('courtAnimateMove(input.before, input.after, input.move)');
  const eye = r.calls.find(c => c.options.id === 'fox-capture-blink');
  const eliminated = r.calls.find(c => c.target.includes('capture-ghost'));
  const slide = r.calls.find(c => c.options.id === 'bead-slide');
  assert.equal(eye.target, '.fox-left-eye');
  assert.equal(eye.options.delay, eliminated.options.delay);
  assert.equal(eye.options.delay, slide.options.duration / 2);
  assert.equal(eye.options.duration, 1500);
  assert.equal(eye.frames.at(-1).opacity, 0);
  assert.equal(eye.frames.at(-1).transform, 'scaleY(0)');
});

test('the longer blink preserves the existing capture pacing', { timeout: 1000 }, async () => {
  const r = rig(); r.context.input = r;
  r.run('courtAnimateMove(input.before, input.after, input.move)');
  const reaction = r.calls.find(c => c.options.id === 'fox-capture-reaction');
  assert.equal(reaction.options.delay + reaction.options.duration, 600);
  const wait = r.run('courtWait()');
  r.calls.forEach((call, i) => { if (call.options.id !== 'fox-capture-blink') r.active[i].complete(); });
  await wait;
  assert.equal(r.run('courtActiveAnimations.size'), 1);
  r.run('courtCancelAnimations()');
});

test('a new capture restarts its fox blink without stacking eye animations', async () => {
  const r = rig();
  r.run('courtCaptureReaction(0); courtCaptureReaction(0)');
  assert.equal(r.active[0].cancelled, true);
  assert.equal(r.active[1].cancelled, true);
  assert.equal(r.active[2].cancelled, true);
  assert.equal(r.active[3].cancelled, undefined);
  await Promise.resolve();
  assert.equal(r.run('courtFoxBlinks.size'), 1);
  assert.equal(r.run('courtFoxPoses.size'), 2);
  r.run('courtCancelAnimations()');
});

test('fox moods follow the actual turn, material, result and replay state', () => {
  const r = rig();
  assert.equal(r.run('courtFoxMood(0, 0, null, 0)'), 'watching');
  assert.equal(r.run('courtFoxMood(1, 1, null, 0)'), 'thinking');
  assert.equal(r.run('courtFoxMood(0, 1, null, -3)'), 'worried');
  assert.equal(r.run('courtFoxMood(0, 1, null, 0)'), 'resting');
  assert.equal(r.run('courtFoxMood(0, 0, {winner:"carnelian"}, 4)'), 'celebrating');
  assert.equal(r.run('courtFoxMood(1, 0, {winner:"carnelian"}, -4)'), 'defeated');
  assert.equal(r.run('courtFoxMood(0, 0, {winner:null}, 0)'), 'resting');
  assert.equal(r.run('courtFoxMood(0, 0, null, 0, true)'), 'resting');
});

test('the fox losing a bead recoils once on the same capture impact', () => {
  const r = rig();
  r.run('courtCaptureReaction(0)');
  const recoil = r.calls.find(c => c.options.id === 'fox-lost-bead');
  const blink = r.calls.find(c => c.options.id === 'fox-capture-blink');
  assert.equal(recoil.target, '.fox-right-head');
  assert.equal(recoil.options.delay, blink.options.delay);
  assert.ok(recoil.options.duration > 600);
});

test('switching human colour still reacts with the fox that made the capture', () => {
  const r = rig({ human: 1 }); r.context.input = r;
  r.run('courtAnimateMove(input.before, input.after, input.move)');
  assert.equal(r.calls.find(c => c.options.id === 'fox-capture-blink').target, '.fox-right-eye');
});

test('quiet moves and redraws do not cause a capture blink', () => {
  const r = rig(); r.move.captured = null; r.context.input = r;
  r.run('courtAnimateMove(input.before, input.after, input.move)');
  assert.equal(r.calls.length, 2);
  assert.equal(r.calls.filter(c => c.options.id === 'fox-capture-blink').length, 0);
  assert.equal(r.calls.find(c => c.options.id === 'fox-follow-move').target, '.fox-left-head');
  r.calls.length = 0;
  r.run('courtAnimateMove(input.after, input.after, input.move)');
  assert.equal(r.calls.length, 0);
});

test('reduced motion and the in-game motion switch suppress event animations', () => {
  for (const reduced of [false, true]) {
    const r = rig({ reduced }); r.context.input = r;
    if (!reduced) r.run('document.documentElement.dataset.motion = "off"');
    r.run('courtAnimateMove(input.before, input.after, input.move)');
    assert.equal(r.calls.length, 0);
  }
});

test('restarting cancels every pending effect and releases the move barrier', async () => {
  const r = rig(); r.context.input = r;
  r.run('courtAnimateMove(input.before, input.after, input.move)');
  const wait = r.run('courtWait()');
  r.run('courtCancelAnimations()');
  await wait;
  assert.equal(r.run('courtActiveAnimations.size'), 0);
});
