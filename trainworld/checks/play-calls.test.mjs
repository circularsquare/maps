import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, readFileSync, rmSync, watch, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import test from 'node:test';
import { runInNewContext } from 'node:vm';
import { loadPage, playControl, refreshDevServer, releaseGame, runDo, stopReason } from './play.mjs';
import { corePlan, othersWaiting, pythonExe } from './cores.mjs';
import { TREE, freshMiddleware, restartHosted } from './dev-nowatch.mjs';
import { ARTIFACTS } from './lib.mjs';
import { actions } from './lib/actions.mjs';
import { shotPath } from './lib/play.mjs';
import { SEE, STATE } from './lib/reads.mjs';

function probe(overrides = {}) {
  const driver = {
    state: (name, arg) => [name, arg],
    see: (name, arg) => [name, arg],
    ...overrides,
  };
  const g = { driver, ...actions(driver) };
  const calls = { editedAfter: null };
  return { g, calls, run: (code) => runDo(g, code, Date.now() + 10000, calls) };
}

test('start refuses an unknown city id before looking for a Vite, naming close ones', () => {
  // no Vite on :1: getting as far as that check would answer "no Vite"
  const r = spawnSync(process.execPath, [fileURLToPath(new URL('./play.mjs', import.meta.url)), 'start', 'delhi', '--port', '1'], { encoding: 'utf8', windowsHide: true });
  assert.equal(r.status, 1);
  assert.match(JSON.parse(r.stdout).error, /^unknown city id "delhi"; close: .*ned \(New Delhi\)/);
});

test('do exposes all reads and preserves the method argument adapters', async () => {
  const { run } = probe();
  for (const [group, reads] of Object.entries({ state: STATE, see: SEE })) {
    for (const name of Object.keys(reads)) {
      assert.deepEqual(await run(`${group}("${name}", { n: 1 })`), [name, { n: 1 }]);
      assert.equal((await run(`${group}.${name}()`))[0], name);
    }
  }
  assert.deepEqual(await run('state.edgesFrom(5)'), await run('state("edgesFrom", { from: 5 })'));
  assert.deepEqual(await run('state.toScreen([[1,2]])'), ['toScreen', [[1, 2]]]);
  assert.deepEqual(await run('see("toolbar")'), ['toolbar', {}]);
  assert.deepEqual(await run('const g = 1, page = 2, state = 3; return [g, page, state]'), [1, 2, 3]);
});

test('a covered track press reports its move, while exact placements refuse the same spot', async (t) => {
  const canvas = {};
  const tw = {
    world: { value: { edges: [{ id: 7, tracks: 2, lengthM: 14250 }] } },
    renderer: {
      net: { edgePts: new Map([[7, [0, 0, 0, 100, 0, 0]]]), stationIds: [42] },
      stationAt: (x) => x === 35 ? 0 : -1,
    },
    tool: { peek: () => 'select' }, trackAt: () => 7,
    pointAlong: (_, f) => [Math.round(100 * f), 0],
    overlay: { toScreen: (x, y) => [x, y] }, toLngLat: (x, y) => [x, y],
    map: {
      getContainer: () => ({ getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }) }),
      getCanvasContainer: () => ({}), getCanvas: () => canvas,
    },
  };
  const trackPoint = runInNewContext(`(${STATE.trackPoint})`, { window: { tw }, document: { elementFromPoint: () => canvas } });
  const presses = [], lines = [];
  t.mock.method(console, 'error', (line) => lines.push(line));
  const { run } = probe({
    state: (name, arg) => name === 'trackPoint' ? trackPoint(arg) : name === 'mapIdle' ? true : {},
    see: () => ({ tool: 'Station' }), camera() {}, move() {}, sleep() {},
    press: (x, y) => presses.push([x, y]),
  });
  await run('act.press({ edge: 7, frac: 0.35 })');
  for (const code of [
    'act.press({ edge: 7, frac: 0.35, exact: true })',
    'act.placeStation({ edge: 7, frac: 0.35 })',
    'act.addWaypoint({ edge: 7, frac: 0.35 })',
  ]) await assert.rejects(run(code), /station 42/);
  assert.deepEqual(presses, [[33, 0]]);
  assert.deepEqual(lines, ['press moved 285 m on piece 7 from 0.35 to 0.33 (station 42)']);
});

test('unknown calls list the group, and await and JSON can handle each group', async () => {
  const { run } = probe();
  for (const [group, example] of Object.entries({ state: 'counts', see: 'toolbar', act: 'tool', wait: 'final' })) {
    await assert.rejects(run(`${group}.missing()`), new RegExp(`${group}.missing; ${group} has: .*${example}`));
    assert.equal(await run(`(await ${group}) === ${group} && ${group}[Symbol.iterator] === undefined`), true);
    const result = await run(group);
    assert.doesNotThrow(() => JSON.stringify({ result }));
  }
  await assert.rejects(run('state("constructor")'), /no read state.constructor/);
  await assert.rejects(run('see("missing")'), /no read see.missing/);
});

test('only disabling a known missing snap succeeds', async () => {
  const { run } = probe({ see: () => ({ tool: 'Track', bar: 'Track', pressed: {}, advanced: true }) });
  await run('act.tool("track", { snap: { streets: false } })');
  await run('act.tool("track", { snap: { "Snap to streets": false } })');
  await assert.rejects(run('act.tool("track", { snap: { street: false } })'), /no switch "street" on the Track bar/);
  await assert.rejects(run('act.tool("track", { snap: { streets: true } })'), /no switch "Snap to streets"/);
  await assert.rejects(run('act.tool("track", { keepPlacing: false })'), /no switch "Keep placing track"/);
});

test('final explains a missing newer solve only when one was requested and none came', async () => {
  const demand = { version: 4, newest: 4 };
  const { run, g, calls } = probe({ state: (name) => name === 'demand' ? demand : { version: demand.version, round: 3 } });
  calls.editedAfter = 4;
  g.waitDemand = async () => { throw Object.assign(new Error('timeout'), { name: 'TimeoutError' }); };
  await assert.rejects(run('wait.final()'), /view v4, round 3, newest solve v4.*No solve newer than v4.*after: null/);
  await assert.rejects(run('wait.final({ after: null })'), /newest solve v4\)$/);
  demand.newest = 5;
  await assert.rejects(run('wait.final()'), /newest solve v5\)$/);
  g.waitDemand = async ({ after }) => { assert.equal(after, 4); };
  demand.version = 5;
  assert.equal((await run('wait.final()')).version, 5);
  assert.equal(calls.editedAfter, null);
});

test('shot adds PNG only when the name lacks a supported suffix', () => {
  for (const ext of ['.png', '.JPG', '.jpeg']) assert.equal(shotPath('map' + ext), resolve(ARTIFACTS, 'map' + ext));
  assert.equal(shotPath('map'), resolve(ARTIFACTS, 'map.png'));
  assert.equal(shotPath(resolve('map.2')), resolve('map.2.png'));
});

test('do waits before a shot unless now is requested', async () => {
  const events = [];
  const { g, run } = probe({ state: async (name, opts) => events.push([name, opts.timeout]) });
  g.shot = (name, opts) => events.push([name, opts.element]);
  await run('await shot("after", { timeout: 1000, element: "#panel" }); await shot("during", { now: true })');
  assert.deepEqual(events, [['settle', 1000], ['after', '#panel'], ['during', undefined]]);
});

test('edit returns the item result and only accepted edits advance the final wait', async () => {
  const { g, run, calls } = probe({ state: () => ({ version: 8 }) });
  g.page = { evaluate: async (_, item) => ({ ok: item.op === 'constructAll' }) };
  assert.deepEqual(await run('edit({ op: "constructAll" })'), { ok: true });
  assert.equal(calls.editedAfter, 8);
  g.driver.state = () => ({ version: 9 });
  assert.deepEqual(await run('edit({ op: "refused" })'), { ok: false });
  g.waitDemand = async ({ after }) => assert.equal(after, 8);
  await run('wait.final()');
  assert.equal(calls.editedAfter, null);
});

test('settled requires a fresh draw and two panel frames after a follow-up edit', async () => {
  let tick, paints = 0, busy = false;
  const tw = {
    unsettled: () => busy ? ['a queued edit'] : [],
    map: { isMoving: () => false, triggerRepaint: () => paints++ },
    renderer: { net: {} }, overlay: { frames: 0 },
  };
  const settle = runInNewContext(`(${STATE.settle})`, {
    window: { tw }, performance, setTimeout, clearTimeout,
    requestAnimationFrame: (fn) => { tick = fn; }, cancelAnimationFrame: () => {},
  });
  const step = () => { const f = tick; tick = null; f(); };
  const done = settle();
  step();
  tw.overlay.frames++;
  step();
  busy = true;
  step();
  busy = false;
  step();
  assert.equal(paints, 2);
  tw.overlay.frames++;
  step();
  step();
  step();
  assert.equal(tick, null);
  assert.ok((await done).ms >= 0);
  tw.renderer.net = null;
  const empty = settle();
  step();
  step();
  await empty;
  busy = true;
  await assert.rejects(settle({ timeout: 1 }), /waiting for a queued edit/);
  delete tw.unsettled;
  assert.throws(() => settle(), /Restart Vite/);
});

test('state.line and state.station pick by number, digits, name, selection or sole row and throw on missing or doubled names', async () => {
  const lines = [
    { num: 1, id: '1', name: '28', stops: [10, 20], kind: 'train', cars: 4, issue: null, km: 5 },
    { num: 28, id: '28', name: 'Red', stops: [20, 30], kind: 'tram', cars: 2, issue: null, km: 3 },
    { num: 3, id: '3', name: 'Dup', stops: [10, 30], kind: 'bus', cars: 1, issue: null, km: 2 },
    { num: 4, id: '4', name: 'Dup', stops: [20, 30], kind: 'ferry', cars: 1, issue: 'NoWayBack', km: 1 },
  ];
  const stations = [
    { id: 10, name: '28', lng: -74, lat: 40.7, built: true, length: 200, upgrades: 0 },
    { id: 28, name: 'Central', lng: -73.9, lat: 40.8, built: true, length: 200, upgrades: 0 },
    { id: 12, name: 'Twin', lng: -73.8, lat: 40.6, built: true, length: 200, upgrades: 0 },
    { id: 13, name: 'Twin', lng: -73.7, lat: 40.5, built: true, length: 200, upgrades: 0 },
  ];
  let selection = null, lineRows = lines, stationRows = stations;
  const asked = [];
  const { run } = probe({
    state: (name, arg) => {
      asked.push([name, arg]);
      if (name === 'lines') return arg?.detail ? lineRows : lineRows.map(({ kind, cars, issue, km, ...r }) => r);
      if (name === 'stations') return stationRows;
      if (name === 'selection') return selection;
      throw new Error(`unexpected ${name}`);
    },
  });
  assert.equal((await run('state.line(1)')).num, 1);
  assert.deepEqual(asked, [['lines', { detail: true }]]);
  assert.equal((await run('state.line("28")')).name, 'Red');
  assert.equal((await run('state.line("Red")')).num, 28);
  assert.equal((await run('state.line("1")')).name, '28');
  selection = { kind: 'line', line: '28' };
  assert.equal((await run('state.line()')).name, 'Red');
  assert.equal((await run('state.line(null)')).name, 'Red');
  selection = { kind: 'station', station: '10' };
  await assert.rejects(run('state.line()'), /no line given and none selected; lines: 1 "28", 28 "Red", 3 "Dup", 4 "Dup"/);
  await assert.rejects(run('state.line("Missing")'), /no line "Missing"; lines: 1 "28", 28 "Red", 3 "Dup", 4 "Dup"/);
  await assert.rejects(run('state.line("Dup")'), /2 lines named "Dup": 3 "Dup", 4 "Dup"/);
  await assert.rejects(run('state("line")'), /no read state\.line/);

  const st10 = await run('state.station(10)');
  assert.equal(st10.id, 10);
  assert.deepEqual(st10.at, [-74, 40.7]);
  assert.equal(stations[0].at, undefined);
  assert.equal((await run('state.station("28")')).name, 'Central');
  assert.equal((await run('state.station("Central")')).id, 28);
  assert.deepEqual(await run('state.station()').then((s) => [s.id, s.at]), [10, [-74, 40.7]]);
  assert.deepEqual(asked.slice(-1)[0], ['selection', undefined]);
  assert.equal(asked.some(([n, a]) => n === 'stations' && a === undefined), false);
  await assert.rejects(run('state.station("Twin")'), /2 stations named "Twin": 12 "Twin", 13 "Twin"/);
  await assert.rejects(run('state.station("Nope")'), /no station "Nope"; stations: 10 "28", 28 "Central", 12 "Twin", 13 "Twin"/);
  await assert.rejects(run('state("station")'), /no read state\.station/);

  lineRows = [lines[1]];
  stationRows = [stations[1]];
  selection = { kind: 'station', station: '99' };
  assert.equal((await run('state.line()')).num, 28);
  await assert.rejects(run('state.station()'), /no station "99"; stations: 28 "Central"/);
  selection = null;
  assert.deepEqual((await run('state.station()')).at, [-73.9, 40.8]);

  lineRows = Array.from({ length: 12 }, (_, i) => ({ num: i + 1, id: String(i + 1), name: `L${i + 1}` }));
  await assert.rejects(run('state.line("Missing")'), (err) => {
    assert.match(err.message, /10 "L10" \(\+2 more\)/);
    assert.doesNotMatch(err.message, /11 "L11"/);
    return true;
  });
});

test('STATE.lines keeps its default fields and adds kind, cars, issue and km only with detail', () => {
  const tw = {
    world: {
      value: {
        save: {
          lines: [
            { num: 1, id: '1', name: 'Express', stops: ['10', '20'] },
            { num: 2, id: '2', name: 'Tram', stops: ['10'] },
            { num: 3, id: '3', name: 'Bus', stops: ['20'] },
            { num: 4, id: '4', name: 'Ferry', stops: ['20'] },
            { num: 5, id: '5', name: 'Uncomputed', stops: [] },
          ],
        },
        lineStats: {
          1: { status: 'broken', trainsNeeded: [2, 1, 1], exact: true, vias: [{ n: 0, edge: 9, slot: 1, at: 0.5, gap: 0 }], type: 'highSpeed', tram: false, cars: 8, issue: 'NoWayBack', km: 12.5 },
          2: { status: 'running', trainsNeeded: [1, 1, 1], exact: false, vias: [], type: 'tram', tram: true, cars: 2, km: 3 },
          3: { status: 'running', trainsNeeded: [1, 1, 1], bus: { ferry: false }, cars: 1, km: 4 },
          4: { status: 'running', trainsNeeded: [1, 1, 1], bus: { ferry: true }, cars: 1, km: 2 },
        },
      },
    },
  };
  const readLines = runInNewContext(`(${STATE.lines})`, { window: { tw } });
  const baseKeys = ['num', 'id', 'name', 'stops', 'status', 'trains', 'exact', 'vias'];
  for (const arg of [undefined, null, {}, { detail: false }]) {
    const rows = arg === undefined ? readLines() : readLines(arg);
    assert.equal(rows.length, 5);
    for (const r of rows) assert.deepEqual(Object.keys(r), baseKeys);
    assert.deepEqual(rows[0].stops, [10, 20]);
  }
  const detailed = readLines({ detail: true });
  assert.deepEqual(Object.keys(detailed[0]), [...baseKeys, 'kind', 'cars', 'issue', 'km']);
  assert.deepEqual(detailed.map((r) => ({ kind: r.kind, cars: r.cars, issue: r.issue, km: r.km })), [
    { kind: 'highSpeed', cars: 8, issue: 'NoWayBack', km: 12.5 },
    { kind: 'tram', cars: 2, issue: null, km: 3 },
    { kind: 'bus', cars: 1, issue: null, km: 4 },
    { kind: 'ferry', cars: 1, issue: null, km: 2 },
    { kind: null, cars: null, issue: null, km: null },
  ]);
});

test('shot moves the camera before settling when given at, skips camera without at, and refuses zoom alone', async () => {
  const events = [];
  const { g, run } = probe({
    camera: async (v) => events.push(['camera', v.center, v.zoom]),
    state: async (name) => {
      if (name === 'mapIdle') return true;
      events.push([name]);
    },
  });
  g.shot = (name, opts) => events.push(['shot', name, opts.at, opts.zoom, opts.element]);
  await run('await shot("x", { at: [1, 2], zoom: 15, element: "#panel" })');
  await run('await shot("y", { at: [3, 4] })');
  await run('await shot("z")');
  await run('await shot("v", { at: [5, 6], now: true })');
  assert.deepEqual(events, [
    ['camera', [1, 2], 15], ['settle'], ['shot', 'x', undefined, undefined, '#panel'],
    ['camera', [3, 4], undefined], ['settle'], ['shot', 'y', undefined, undefined, undefined],
    ['settle'], ['shot', 'z', undefined, undefined, undefined],
    ['camera', [5, 6], undefined], ['shot', 'v', undefined, undefined, undefined],
  ]);
  events.length = 0;
  await assert.rejects(run('shot("w", { zoom: 15 })'), /zoom needs at/);
  await assert.rejects(run('shot("w", { at: null, zoom: 15 })'), /zoom needs at/);
  assert.deepEqual(events, []);
});

test('a queued game can outwait its idle limit only while its hosted Vite lives', () => {
  const conf = { idle: 30, host: { pid: 42, port: 43210 } };
  const lastUsed = Date.now() - 31 * 60000;
  assert.equal(stopReason(conf, 'waiting-core', lastUsed, { isAlive: pid => pid === 42 }), null);
  assert.equal(stopReason(conf, 'waiting-core', lastUsed, { isAlive: () => false }).exit, 'hosted Vite exited');
  assert.equal(stopReason(conf, 'ready', Date.now(), { isAlive: () => false }).exit, 'hosted Vite exited');
  assert.equal(stopReason(conf, 'sleeping', lastUsed, { isAlive: () => false }).exit, 'hosted Vite exited');
  assert.equal(stopReason(conf, 'sleeping', lastUsed, { isAlive: () => true }), null);
  assert.deepEqual(stopReason(conf, 'ready', lastUsed, { isAlive: () => true }), { sleep: 'closed after 30 unused minutes' });
});

test('only a ready, idle game holding cores checks for waiters after four minutes', t => {
  const now = Date.now();
  t.mock.method(Date, 'now', () => now);
  const check = (minutes, options = {}, phase = 'ready', idle = 30) =>
    stopReason({ idle }, phase, now - minutes * 60000, { held: true, waiting: assert.fail, ...options });
  assert.equal(check(3.99), null);
  assert.equal(check(4, { held: false }), null);
  assert.equal(check(4, {}, 'loading'), null);
  assert.equal(check(31, { busy: true }), null);
  assert.deepEqual(check(4, { waiting: () => true }), { sleep: 'closed after 4 unused minutes while others waited' });
  assert.equal(check(29.99, { waiting: () => false }), null);
  assert.deepEqual(check(30, {}, 'sleeping'), { exit: 'unused for 30 min' });
  assert.deepEqual(check(30, { waiting: () => false }), { exit: 'unused for 30 min' });
  assert.deepEqual(check(2, {}, 'ready', 2), { exit: 'unused for 2 min' });
});

function tempDir(t) {
  const dir = mkdtempSync(resolve(tmpdir(), 't8445-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test('the queue counts only another live claimant', t => {
  const dir = tempDir(t);
  const env = process.env;
  process.env = { ...env, TW_PYTHON: pythonExe(), TW_TEST_ROOT: dir };
  t.after(() => { process.env = env; });
  const write = rows => writeFileSync(resolve(dir, 'cores-waiting.json'), JSON.stringify(rows));
  assert.equal(othersWaiting('mine'), false);
  write([]);
  assert.equal(othersWaiting('mine'), false);
  const mine = { name: 'mine', pid: process.pid, t: Date.now() / 1000 };
  write([mine, { name: 'gave up' }, { ...mine, name: 'stale', born: 1 }]);
  assert.equal(othersWaiting('mine'), false);
  write([mine]);
  assert.equal(othersWaiting('another'), true);
});

test('a sleeping host keeps its control port and takes a new claim before reopening', async () => {
  const events = [];
  const state = { phase: 'ready', profile: 'chrome', ctl: 43211, token: 'mine' };
  const conf = { port: 6150, host: { pid: 42 }, idle: 30 };
  const page = {
    conf, state, save: patch => Object.assign(state, patch),
    lease: {
      held: true,
      drop() { events.push('drop'); this.held = false; },
      take() { events.push('take'); this.held = true; },
    },
    closeBrowser() { events.push('close browser'); },
    close() {},
    async fetchFn(url, init) {
      assert.equal(init.headers['x-play-token'], 'mine');
      events.push('refresh');
      return { ok: true, json: async () => ({ ok: true }) };
    },
    open() { events.push('open'); },
  };
  const action = stopReason(conf, state.phase, Date.now() - 4 * 60000, {
    held: true, waiting: () => true, isAlive: () => true,
  });
  await releaseGame(page, action);
  assert.equal(state.phase, 'sleeping');
  assert.equal(state.ctl, 43211);
  assert.equal(state.profile, null);
  assert.equal(state.error, 'closed after 4 unused minutes while others waited; play.mjs reload opens it again');
  assert.equal(page.lease.held, false);
  await loadPage(page, {});
  assert.deepEqual(events, ['close browser', 'drop', 'take', 'refresh', 'open']);
  assert.equal(page.lease.held, true);
  await assert.rejects(loadPage({ ...page, open() { throw new Error('failed open'); } }, {}), /failed open/);
  assert.equal(state.phase, 'failed');
  assert.equal(page.lease.held, false);
  assert.deepEqual(events.slice(-2), ['close browser', 'drop']);
});

test('sleep releases the browser and claim while stop still shuts down a busy host', async t => {
  const state = { phase: 'ready', ctl: 43211 };
  const events = [];
  const page = {
    save: patch => Object.assign(state, patch),
    closeBrowser: () => events.push('close'),
    lease: { drop: () => events.push('drop') },
  };
  const command = playControl({
    state, saveFaults: new Set(['fault']), isBusy: () => state.phase === 'waiting-core',
    sleep: sleep => releaseGame(page, { sleep }), shutdown: code => events.push(['exit', code]),
  });
  assert.equal((await command('sleep')).sleeping, 'closed on request; play.mjs reload opens it again');
  assert.equal(state.phase, 'sleeping');
  assert.equal(state.ctl, 43211);
  assert.deepEqual(events, ['close', 'drop']);
  state.phase = 'waiting-core';
  assert.equal((await command('sleep')).ok, false);
  t.mock.method(globalThis, 'setTimeout', fn => fn());
  assert.deepEqual(await command('stop'), { ok: true, saveFaults: ['fault'] });
  assert.deepEqual(events, ['close', 'drop', ['exit', 0]]);
});

test('a timed-out reload keeps its core queue position and a retry joins the same load', async () => {
  const state = { phase: 'sleeping', token: 'mine' };
  const events = [];
  let grant;
  const claim = new Promise(resolve => { grant = resolve; });
  const page = {
    state, conf: { port: 6150, host: { pid: 42 } },
    save: patch => Object.assign(state, patch),
    lease: { take() { events.push('claim'); return claim; } },
    close() {}, fetchFn: async () => ({ ok: true, json: async () => ({}) }),
    open() { events.push('open'); return 'nyc'; },
  };
  const coreWait = '3 free cores from the ledger';
  const command = playControl({
    state, coreWait: () => coreWait,
    async execute(what, body) {
      assert.equal(what, 'reload');
      return { ok: true, result: await loadPage(page, body) };
    },
  });
  assert.deepEqual(await command('reload', { timeout: 0 }), { ok: true, waiting: coreWait });
  assert.equal(command.reloading(), true);
  const retry = command('reload', { timeout: 60 });
  assert.equal((await command('reload', { what: 'another' })).ok, false);
  grant();
  assert.deepEqual(await retry, { ok: true, result: 'nyc' });
  assert.equal(command.reloading(), false);
  assert.deepEqual(events, ['claim', 'open']);
});

test('reload can shrink a queued game into the last free core and raise it again', async t => {
  const dir = tempDir(t);
  const env = process.env;
  process.env = { ...env, TW_TEST_ROOT: dir, TW_CORES: '', TW_NOPIN: '', TW_CORES_WANT: '3', TW_CORES_TIMEOUT: '15' };
  t.after(() => { process.env = env; });
  const ledger = resolve(dir, 'cores.json');
  const occupied = { name: 'other', cores: 2, t: Date.now() / 1000 };
  writeFileSync(ledger, JSON.stringify({ cap: 3, claims: [occupied] }));
  const plan = corePlan({ lazy: true });
  const { lease } = plan;
  t.after(() => lease.drop());
  const state = { phase: 'waiting-core', cores: plan.n };
  const command = playControl({
    state, coreWait: () => 'waiting',
    resize(n) { lease.resize(n); state.cores = plan.n; },
    async execute() { await lease.take(); return { ok: true }; },
  });
  const waiting = new Promise(resolve => {
    const watcher = watch(dir, (_, file) => {
      if (file === 'cores-waiting.json') resolve();
    });
    t.after(() => watcher.close());
  });
  const first = command('reload', { what: 'nyc' });
  await Promise.race([waiting, first]);
  assert.equal(JSON.parse(readFileSync(resolve(dir, 'cores-waiting.json')))[0].cores, 3);
  const retry = await command('reload', { cores: 1 });
  assert.match(retry.note, /back of the queue/);
  assert.deepEqual(await first, { ok: true });
  const mine = () => JSON.parse(readFileSync(ledger)).claims.find(c => c.name === lease.name);
  assert.equal(mine().cores, 1);
  assert.equal(plan.workers, 1);
  writeFileSync(ledger, JSON.stringify({ cap: 3, claims: [mine()] }));
  lease.resize(3);
  await lease.take();
  assert.equal(mine().cores, 3);
  assert.equal(plan.workers, 2);
  await lease.drop();
  assert.equal(mine(), undefined);
});

test('fresh reload restarts only the hosted Vite between pages with the same claim', async () => {
  const events = [];
  const lease = {
    held: false,
    take() { events.push('take'); this.held = true; },
    drop() { events.push('drop'); this.held = false; },
  };
  const conf = { port: 6150, host: { pid: 42, port: 43210 } };
  const state = { tree: TREE, token: 'mine' };
  const server = { restart() { events.push('restart'); this.httpServer = { listening: true }; } };
  const game = (port) => port === conf.port ? state : null;
  const page = {
    conf, state, lease, save: (patch) => Object.assign(state, patch),
    close: () => events.push('close'), open: () => events.push('open'),
    closeBrowser: () => events.push('close browser'),
    async fetchFn(url, init) {
      assert.equal(url, 'http://127.0.0.1:43210/');
      await restartHosted(server, conf.port, init.headers['x-play-token'], { game });
      return { ok: true, json: async () => ({ ok: true }) };
    },
  };
  await loadPage(page);
  await loadPage(page, { fresh: true });
  await assert.rejects(restartHosted(server, 6150, 'other', { game }));
  await assert.rejects(restartHosted(server, 6150, 'mine', { game: () => ({ ...state, tree: 'other' }) }));
  await assert.rejects(loadPage({ ...page, conf: { ...conf, port: 8800 } }, { fresh: true }));
  assert.deepEqual(events, ['take', 'open', 'close', 'restart', 'open']);
  assert.equal(lease.held, true);
});

test('refreshDevServer skips 8800, passes optional game token, ignores older servers, and reports conflicts or failures', async () => {
  let called = 0;
  assert.deepEqual(await refreshDevServer(8800, { fetchFn: async () => { called++; throw new Error('must not fetch 8800'); } }), { ok: true, skipped: true });
  assert.equal(called, 0);
  const reply = (status, body, expectedToken = undefined) => async (url, init) => {
    assert.equal(url, 'http://localhost:6136/__fresh');
    assert.equal(init.method, 'POST');
    assert.equal(init.headers['x-play-token'], expectedToken);
    return { status, ok: status >= 200 && status < 300, json: async () => body };
  };
  assert.deepEqual(await refreshDevServer(6136, { fetchFn: reply(200, { ok: true }) }), { ok: true });
  assert.deepEqual(await refreshDevServer(6136, { token: 'tok-1', fetchFn: reply(200, { ok: true }, 'tok-1') }), { ok: true });
  assert.deepEqual(await refreshDevServer(6136, { fetchFn: reply(404, {}) }), { ok: true, skipped: true });
  assert.deepEqual(await refreshDevServer(6136, { fetchFn: reply(409, { error: 'game open' }) }), { ok: false, error: 'game open' });
  assert.deepEqual(await refreshDevServer(6136, { fetchFn: reply(500, {}) }), { ok: false, error: 'dev server refresh on :6136 failed: HTTP 500' });
  assert.deepEqual(await refreshDevServer(6136, { fetchFn: async () => { throw new Error('reset'); } }), { ok: false, error: 'dev server refresh on :6136 failed: reset' });
});

test('freshMiddleware invalidates each environment on POST /__fresh with no game or matching game token', () => {
  const calls = [];
  const server = {
    environments: {
      client: { moduleGraph: { invalidateAll: () => calls.push('client:invalidateAll') } },
      ssr: { moduleGraph: { invalidateAll: () => calls.push('ssr:invalidateAll') } },
    },
  };
  let running = { what: 'nyc', owner: 'game', token: 'tok-1' };
  const mw = freshMiddleware(server, 6136, { game: (p) => (p === 6136 ? running : null) });
  const hit = (method, url = '/', headers = {}) => {
    let status, body, nexted = false;
    mw({ method, url, headers }, {
      writeHead: (s) => { status = s; },
      end: (raw) => { body = JSON.parse(raw); },
    }, () => { nexted = true; });
    return { status, body, nexted };
  };
  assert.equal(hit('POST', '/other').nexted, true);
  assert.equal(hit('POST', '/').status, 409);
  assert.equal(hit('POST', '/', { 'x-play-token': 'wrong' }).status, 409);
  assert.deepEqual(calls, []);
  assert.deepEqual(hit('POST', '/', { 'x-play-token': 'tok-1' }), { status: 200, body: { ok: true }, nexted: false });
  assert.deepEqual(calls, ['client:invalidateAll', 'ssr:invalidateAll']);
  calls.length = 0;
  running = { what: 'nyc', owner: 'game' };
  assert.equal(hit('POST', '/').status, 409);
  assert.deepEqual(calls, []);
  running = null;
  assert.deepEqual(hit('POST', '?a=1'), { status: 200, body: { ok: true }, nexted: false });
  assert.deepEqual(calls, ['client:invalidateAll', 'ssr:invalidateAll']);
});
