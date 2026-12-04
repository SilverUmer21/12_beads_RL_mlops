const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };
const flush = () => new Promise(resolve => setImmediate(resolve));

function client(fetch) {
  const store = new Map(), nodes = new Map(), banners = [];
  const get = id => {
    if (!nodes.has(id)) nodes.set(id, { value: '', style: {}, hidden: true, open: false, addEventListener() {},
      showModal() { this.open = true; }, close() { this.open = false; }, setAttribute() {},
      parentElement: { setAttribute() {} } });
    return nodes.get(id);
  };
  const context = vm.createContext({ fetch, console, setTimeout, clearTimeout,
    document: { getElementById: get, addEventListener() {} }, window: { addEventListener() {} },
    localStorage: { getItem: key => store.get(key) ?? null, setItem: (key, value) => store.set(key, value),
      removeItem: key => store.delete(key) },
    courtCancelAnimations() {}, courtWait: async () => {}, courtCloseMenus() {}, courtConfirm: async () => true,
    captureBanner: (...args) => banners.push(args),
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../src/barahai/serve/static/app.js'), 'utf8'), context);
  vm.runInContext('render = () => {}; updateBanner = () => {}; toast = () => {}; banner = captureBanner;', context);
  get('colour').value = 'carnelian'; get('mode').value = 'policy';
  return { context, store, banners, get, run: code => vm.runInContext(code, context) };
}
const response = value => ({ ok: true, json: async () => value });
const position = { board: Array(25).fill(-1), turn: 'carnelian', chain: 12, result: null, legal: [],
  counts: { carnelian: 1, turquoise: 2 }, history: [] };

test('a rapid Retry click cannot launch the same recovery twice', async () => {
  const c = client(async () => response({})), pending = deferred();
  let calls = 0;
  c.context.button = { disabled: false };
  c.context.retry = () => { calls++; return pending.promise; };
  const first = c.run('runFeedbackAction(button, retry)');
  await c.run('runFeedbackAction(button, retry)');
  assert.equal(calls, 1);
  assert.equal(c.context.button.disabled, true);
  pending.resolve(); await first;
  assert.equal(c.context.button.disabled, false);
});

test('a rapid second move stays blocked until both the state and animation finish', async () => {
  const stateResponse = deferred(), animation = deferred();
  let stateRequests = 0;
  const c = client(async url => {
    if (url === '/api/state') { stateRequests++; return stateResponse.promise; }
    return response({ carnelian_value: 0 });
  });
  c.context.next = position; c.context.wait = () => animation.promise;
  c.run('courtWait = wait; state = {...next, legal:[{action:1,src:20,dst:12,captured:16}]};');
  const pending = c.run('play(state.legal[0])');
  await c.run('play({action:1})');
  assert.equal(c.run('actions.length'), 1);
  assert.equal(stateRequests, 1);
  stateResponse.resolve(response(position));
  await flush();
  assert.equal(c.run('busy'), true);
  await c.run('play({action:2})');
  assert.equal(c.run('actions.length'), 1);
  animation.resolve(); await pending;
  assert.equal(c.run('busy'), false);
  assert.equal(JSON.parse(c.store.get('embercourt-session-v1')).actions.length, 1);
});

test('a new game drops an earlier model response before it can overwrite the board', async () => {
  const oldModel = deferred(); let models = 0, states = 0;
  const c = client(async url => {
    if (url === '/api/model') return ++models === 1 ? oldModel.promise : response({ champion: { version: 'new' } });
    if (url === '/api/state') { states++; return response({ ...position, chain: -1 }); }
    return response({ carnelian_value: 0 });
  });
  const old = c.run('newGame()');
  await c.run('newGame()');
  oldModel.resolve(response({ champion: { version: 'old' } })); await old;
  assert.equal(states, 1);
  assert.equal(c.get('info').textContent, 'Champion vnew');
  assert.equal(c.run('actions.length'), 0);
});

test('replay does not replace the locally saved match and invalid saves get a clear recovery', async () => {
  const c = client(async () => ({ ok: false, status: 422, statusText: 'Invalid', json: async () => ({ detail: 'bad history' }) }));
  const saved = JSON.stringify({ version: 1, actions: [200], human_colour: 'carnelian', mode: 'policy' });
  c.store.set('embercourt-session-v1', saved);
  assert.equal(c.run('readSession().actions[0]'), 200); // optional chain-stop action is valid
  c.context.next = position;
  c.run('state = next; replay = {}; actions = [1,2,3]; persistSession();');
  assert.equal(c.store.get('embercourt-session-v1'), saved);
  c.run('replay = null;');
  await c.run('refresh()');
  assert.equal(c.banners.at(-1)[1], 'Saved game unavailable');
  assert.equal(c.banners.at(-1)[4].label, 'New game');
});
