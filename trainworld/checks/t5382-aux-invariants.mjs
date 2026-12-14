// T-5382 Stage 1 invariants: unit tests (Node) and optional quick game run (--game --port 6112).
//   node trainworld/checks/t5382-aux-invariants.mjs
//   node trainworld/checks/t5382-aux-invariants.mjs --game --port 6112
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Holding } from '../app/src/workers/demandPlan.ts';
import { layoutAt, layoutKeep, layoutMatches } from '../app/src/workers/demandLayoutSpan.ts';

// --- 1. Holding.placed never places a unit (unlike Holding.holders) ---
{
  const h = new Holding(2);
  assert.equal(h.placed('bare-city'), undefined, 'unplaced bare city returns undefined');
  assert.equal(h.placedHolders('bare-city'), undefined, 'placedHolders returns undefined');
  assert.deepEqual(h.loads(), [0, 0], 'placed() leaves worker loads untouched');

  const ws = h.holders('solved-city', () => 10, 1e6);
  assert.equal(ws.length, 1);
  assert.equal(h.placed('solved-city'), ws[0], 'placed() returns the primary holder once placed');
  assert.equal(h.placed('bare-city-2'), undefined, 'still does not place another bare city');
  assert.deepEqual(h.placedHolders('bare-city-2'), undefined);
}

// --- 2. The real layout span (demandLayoutSpan.ts) ---
{
  // a commute population; `kept` stands for `layout_kept()` after the last `set_network`
  const pop = () => { const p = { kept: false, layout_kept: () => p.kept }; return p; };
  const set = (p, version, kept, exact = false) => { p.kept = kept; layoutAt(p, version, exact); };
  const matching = (p, from, to) => Array.from({ length: to - from + 1 }, (_, k) => from + k).filter((v) => layoutMatches(p, v));

  // monotone solves stretch the span; a solve that keeps the network (no set_network) stretches it too
  const a = pop();
  set(a, 8, false); set(a, 9, true); set(a, 10, true);
  assert.deepEqual(matching(a, 6, 12), [8, 9, 10]);
  layoutKeep(a, 11);
  assert.deepEqual(matching(a, 6, 12), [8, 9, 10, 11]);
  set(a, 12, false);
  assert.deepEqual(matching(a, 6, 13), [12], 'a changed layout starts a fresh span');

  // an out-of-order setup with the same layout adds its version alone, not the unchecked ones in between
  const b = pop();
  set(b, 10, false); set(b, 12, true);
  set(b, 8, true, true);
  assert.deepEqual(matching(b, 6, 13), [8, 10, 11, 12]);

  // Undo: L1 at v9, L2 at v10; a v9 request swaps L1 back; v11 (the edit undone) is L1 again: v10 must not match
  const c = pop();
  set(c, 9, false); set(c, 10, false);
  set(c, 9, false, true);
  assert.deepEqual(matching(c, 8, 12), [9]);
  set(c, 11, true);
  assert.equal(layoutMatches(c, 10), false, 'undo: v10 (layout L2) must not match after v11 brings L1 back');
  assert.equal(layoutMatches(c, 11), true);
  set(c, 12, true);
  assert.deepEqual(matching(c, 8, 13), [11, 12], 'a monotone solve from the newest network stretches again');

  // Overwrite: a solve that kept the network after an out-of-order swap must not stretch over the swapped layout
  const d = pop();
  set(d, 10, false); set(d, 11, false);
  set(d, 10, false, true);
  layoutKeep(d, 12);
  assert.deepEqual(matching(d, 9, 13), [10], 'layoutKeep after a swap leaves v12 to be set up');

  assert.equal(layoutMatches(undefined, 1), false);
  assert.equal(layoutMatches(pop(), 1), false, 'no span before the first set_network');
}

// --- 3. Source invariants: the rules in the code that runs only in a game ---
{
  const read = (rel) => readFileSync(new URL(`../app/src/workers/${rel}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
  // the text of the method starting `head` (two-space indent), to its closing brace
  const body = (src, head, close) => {
    const at = src.indexOf(head), end = src.indexOf(close, at);
    assert.ok(at >= 0 && end > at, `missing ${head}`);
    return src.slice(at, end);
  };
  const method = (src, head) => body(src, head, '\n  }\n');
  const fn = (src, head) => body(src, head, '\n}\n');

  const wq = read('demandWorkerQuery.ts');
  const modesQ = wq.slice(wq.indexOf('msg.kind === "cellModes"'), wq.indexOf('msg.kind === "station"'));
  assert.match(modesQ, /let subs = \(!state\.aux && !!a && sameNet\) \|\| layoutMatches\(api, msg\.version\);/,
    'cellModes: the aux worker judges subzones by layoutMatches alone');
  assert.match(modesQ, /if \(state\.aux && api && !subs && setupAuxCity\(msg\.city, msg\.version\)\)/, 'cellModes sets up a zone missing the version in aux only');

  const setup = fn(read('demandWorkerPlan.ts'), 'export function setupAuxCity(');
  assert.match(setup, /^[^]*?\{\s*(\/\/[^\n]*\n\s*)*if \(inHand\(id\)\) return false;/, 'setupAuxCity refuses first a zone a solve has in hand');
  assert.match(setup, /exactLayout: true/, 'setupAuxCity sets up exact');
  assert.match(setup, /setUpPops\(jc, \[a\]\);\s*held\.delete\(a\);\s*return true;/, 'setupAuxCity clears held after the set-up');

  const finish = fn(read('demandWorkerSolve.ts'), 'function finishJob(');
  assert.match(finish, /if \(state\.aux\) \{\s*for \(const c of state\.jobClusters\) if \(!dirty\.includes\(c\)\) for \(const p of c\.pops\) if \(p instanceof DemandApi\) layoutKeep\(p, job\.version\);/,
    'finishJob stretches the span of kept aux clusters');
  assert.match(read('demandWorkerTools.ts'), /set_network\([^)]*\);\s*if \(p instanceof DemandApi\) layoutAt\(p, ctx\.version, ctx\.exactLayout\);/,
    'every set_network of a commute population records the span');

  const dq = read('demandQueries.ts');
  const zsq = method(dq, 'private zoneSq(');
  assert.doesNotMatch(zsq, /solvingHolders\(/, 'zoneSq must not call solvingHolders (would place bare zones)');
  assert.match(zsq, /isBare\(city\)/, 'zoneSq skips the holder lookup for bare zones');
  assert.match(zsq, /placedHolders\(city\)/, 'zoneSq reads placedHolders(city)');
  assert.doesNotMatch(read('demandProgress.ts'), /solvingHolders\(/, 'demandProgress must not call solvingHolders');
  assert.match(method(dq, 'cityCells(zone?'), /whenAuxOpen\(id, true\)/, 'cityCells takes a bare copy (bareOk)');
  const modes = method(dq, 'cellModes(everydayToo');
  assert.match(modes, /whenAuxOpen\(city\)/, 'cellModes needs the zone open in aux');
  assert.doesNotMatch(modes, /whenAuxOpen\(city, /, 'cellModes takes no bare copy');

  const dp = read('demandClientPacks.ts');
  const when = method(dp, '  whenAuxOpen(');
  assert.match(when, /if \(bareOk && this\.bareOpen\.has\(id\)\) return Promise\.resolve\(true\);/, 'whenAuxOpen shortcuts on bareOpen only when bareOk');
  assert.match(when, /\(this\.auxMiss\.get\(id\)\?\.until \?\? 0\) <= performance\.now\(\)\) this\.fetchAux\(id\);/, 'whenAuxOpen respects the auxMiss backoff');
  assert.match(when, /if \(!this\.auxComing\(id, bareOk\)\) return Promise\.resolve\(false\);\s*return new Promise/, 'whenAuxOpen waits only for a download under way');
  assert.match(method(dp, '  settleWaiters('), /!this\.auxComing\(w\.item, w\.bareOk\)\) w\.f\(open\)/, 'settleWaiters ends waits nothing will settle');
  for (const head of ['private auxMissed(', 'private bareMissed(']) assert.match(method(dp, head), /this\.settleWaiters\(\);/, `${head} settles waits`);
  const opened = method(dp, 'private auxOpened(');
  assert.match(opened, /this\.lastAux\.set\(id, performance\.now\(\)\)/, 'auxOpened records lastAux');
  assert.match(opened, /if \(this\.drawnZones\(\)\.includes\(id\)\) demandAskTurn\.value\+\+;/, 'auxOpened asks again for drawn zones');
  assert.match(opened, /if \(!this\.auxKeepSet\(\)\.has\(id\)\) this\.sweep\(\);/, 'auxOpened sweeps a zone already off screen');
}

console.log('t5382-aux-invariants (unit): ok');

// --- 4. Optional quick game run (--game [--port 6112]) ---
if (process.argv.includes('--game')) {
  const { GAME_NAVIGATION, acrossLine, collectErrors, demandFinal, launchChrome, startVite } = await import('./lib.mjs');
  const { STATE } = await import('./lib/reads.mjs');
  const portIdx = process.argv.indexOf('--port');
  const port = portIdx >= 0 ? Number(process.argv[portIdx + 1]) : 6112;

  process.env.TW_CORES_WANT ??= '2';
  process.env.TW_CORES_MIN ??= '1';

  let vite = null;
  let chrome = null;
  const errors = [];
  try {
    vite = await startVite(port);
    chrome = await launchChrome({ prefix: 'tw-t5382-aux-', size: [1280, 800] });
    const page = await chrome.ctx.newPage();
    collectErrors(page, errors);

    await page.goto(`${vite.url}?debug=1&split=1&demandWorkers=2&lang=en&paused=1&new=1&city=bos&v=${Date.now()}`, GAME_NAVIGATION);
    await page.waitForFunction(STATE.ready, undefined, { timeout: 60_000 });
    await demandFinal(page, { timeout: 60_000, strict: false });

    // Build a quick 2-station line in Boston so bos becomes a solved city under ?split=1
    await acrossLine(page, [-71.0589, 42.3601], 2);
    await demandFinal(page, { timeout: 120_000, lines: 0, held: true, polling: 300 });

    const res = await page.evaluate(async () => {
      const c = window.twDemand?.client;
      if (!c) throw new Error('missing twDemand.client');
      const solvedCities = [...c.packs.opened].filter((x) => !x.startsWith('market:'));
      const activeCells = await c.queries.cityCells('bos');
      const activeModes = await c.queries.cellModes(true, 'bos');
      const bosPlaced = c.holding?.placed('bos');

      // every unit placed in Holding from here on (worker 0 is a placement too)
      const placedBy = [];
      if (c.holding) {
        const orig = c.holding.holders.bind(c.holding);
        c.holding.holders = (unit, cost, mem) => {
          if (c.holding.placed(unit) === undefined) placedBy.push({ unit, stack: new Error().stack.split('\n').slice(1, 5).join(' | ') });
          return orig(unit, cost, mem);
        };
      }

      // Pan to an off-screen bare city (Philadelphia): bare bubbles, never placed in Holding
      window.tw.map.jumpTo({ center: [-75.1652, 39.9526], zoom: 11 });
      await new Promise((r) => setTimeout(r, 1500));
      const bareCity = window.twDemand.activeCity.peek();
      const bareCells = await c.queries.cityCells(bareCity);
      const bareModes = await c.queries.cellModes(true, bareCity);
      const barePlaced = c.holding ? c.holding.placed(bareCity) : 'no-holding';

      // a zone nothing will open in aux: cellModes's wait ends at once instead of hanging
      const nowhere = await Promise.race([c.packs.whenAuxOpen('zz-none'), new Promise((r) => setTimeout(() => r('hung'), 2000))]);

      // Evict bos from aux and query its cells & bubbles on demand while panned away in Philadelphia
      c.workers[c.auxAt].postMessage({ kind: 'close', ids: ['bos'] });
      c.packs.auxOpen.delete('bos');
      c.packs.auxFetching.delete('bos');
      const offCells = await c.queries.cityCells('bos');
      const offModes = await c.queries.cellModes(true, 'bos');

      return {
        auxShared: c.auxShared,
        hasHolding: !!c.holding,
        solvedCities,
        bosPlaced,
        activeCellsN: activeCells?.n ?? 0,
        activeModesLen: activeModes?.homeRail?.length ?? 0,
        bareCity,
        bareIsBare: c.packs.isBare(bareCity),
        bareInFetching: c.packs.fetching.has(bareCity),
        bareCellsN: bareCells?.n ?? 0,
        bareModesLen: bareModes?.homeDrive?.length ?? 0,
        barePlaced,
        placedBy,
        nowhere,
        offCellsN: offCells?.n ?? 0,
        offModesLen: offModes?.homeRail?.length ?? 0,
        auxReopenedBos: c.packs.auxOpen.has('bos'),
      };
    });

    console.log('t5382-aux-invariants (game):', JSON.stringify(res));
    assert.equal(res.auxShared, false, 'desktop uses dedicated aux worker');
    assert.equal(res.hasHolding, true, 'split=1 uses Holding');
    assert.ok(res.solvedCities.includes('bos'), 'bos is solved');
    assert.ok(res.bosPlaced !== undefined, 'solved city bos is placed in Holding');
    assert.ok(res.activeCellsN > 0 && res.activeModesLen > 0, 'active solved city cells & bubbles loaded');
    assert.ok(res.bareCellsN > 0 && res.bareModesLen > 0, 'panned bare city cells & bubbles loaded');
    assert.equal(res.barePlaced, undefined, 'bare city must NOT be placed in Holding');
    assert.deepEqual(res.placedBy, [], 'nothing is placed in Holding by panning to a bare zone or reading its figures');
    assert.equal(res.nowhere, false, 'whenAuxOpen of a zone nothing opens resolves false at once');
    assert.ok(res.offCellsN > 0 && res.offModesLen > 0, 'evicted off-screen solved city cells & bubbles reopened on demand');
    assert.equal(res.auxReopenedBos, true, 'off-screen solved city reopened in aux on demand');
    assert.equal(errors.length, 0, `expected 0 errors, got: ${errors.join('; ')}`);
    console.log('t5382-aux-invariants (game): ok');
  } catch (err) {
    console.error('t5382-aux-invariants (game) FAILED:', err);
    process.exitCode = 1;
  } finally {
    if (chrome) await chrome.close().catch(() => {});
    if (vite) try { vite.kill ? vite.kill() : vite.child?.kill(); } catch {}
  }
  process.exit(process.exitCode ?? 0);
}
