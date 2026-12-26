import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import test from 'node:test';
import { runInNewContext } from 'node:vm';
import { runDo } from './play.mjs';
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
