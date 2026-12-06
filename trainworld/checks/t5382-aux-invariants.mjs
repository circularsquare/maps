// T-5382 Stage 1 review-fix invariants: unit tests (Node) and optional quick game run (--game --port 6112).
//   node trainworld/checks/t5382-aux-invariants.mjs
//   node trainworld/checks/t5382-aux-invariants.mjs --game --port 6112
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Holding } from '../app/src/workers/demandPlan.ts';

// --- 1. Bug 2 unit test: Holding.placed must never place phantom units (unlike Holding.holders) ---
{
  const h = new Holding(2);
  assert.equal(h.placed('bare-city'), undefined, 'unplaced bare city returns undefined');
  assert.equal(h.placedHolders('bare-city'), undefined, 'placedHolders returns undefined');
  assert.deepEqual(h.loads(), [0, 0], 'placed() leaves worker loads untouched');

  const ws = h.holders('solved-city', 10, 1e6);
  assert.equal(ws.length, 1);
  assert.equal(h.placed('solved-city'), ws[0], 'placed() returns the primary holder once placed');
  assert.equal(h.placed('bare-city-2'), undefined, 'still does not place another bare city');
  assert.deepEqual(h.placedHolders('bare-city-2'), undefined);
}

// --- 2. Bug 1 & Issue 5 unit test: layoutSpan / layoutAt / layoutKeep / layoutMatches ---
// Mirrors demandWorkerState.ts's layoutSpan helpers (demandWorkerState imports wasm-bindgen).
{
  const layoutSpan = new WeakMap();
  const layoutAt = (a, version, exact = false) => {
    const s = layoutSpan.get(a);
    if (s && a.layout_kept()) {
      if (s.from <= version && version <= s.to) return;
      if (!exact && version > s.to) s.to = version;
      else (s.extra ??= new Set()).add(version);
    } else layoutSpan.set(a, { from: version, to: version });
  };
  const layoutKeep = (a, version) => {
    const s = layoutSpan.get(a);
    if (s && version > s.to) s.to = version;
  };
  const layoutMatches = (a, version) => {
    const s = a ? layoutSpan.get(a) : undefined;
    return !!s && ((s.from <= version && version <= s.to) || !!s.extra?.has(version));
  };

  let kept = false;
  const api = { layout_kept: () => kept };

  // Monotone solves v8 -> v9 -> v10 with unchanged layout
  layoutAt(api, 8);
  kept = true;
  layoutAt(api, 9);
  layoutAt(api, 10);
  assert.equal(layoutMatches(api, 8), true);
  assert.equal(layoutMatches(api, 9), true);
  assert.equal(layoutMatches(api, 10), true);
  assert.equal(layoutMatches(api, 11), false);

  // Kept cluster advances to v11
  layoutKeep(api, 11);
  assert.equal(layoutMatches(api, 11), true);

  // Bug 1: v12 changes layout -> setupAuxCity swaps back to v11 (layout changed) -> v12 must NOT match!
  kept = false;
  layoutAt(api, 12);
  assert.equal(layoutMatches(api, 12), true);
  assert.equal(layoutMatches(api, 11), false);

  kept = false;
  layoutAt(api, 11, true); // setupAuxCity(city, 11)
  assert.equal(layoutMatches(api, 11), true);
  assert.equal(layoutMatches(api, 12), false, 'after setupAuxCity swaps back to v11, v12 must not match');

  // Re-setting up v12 restores v12
  kept = false;
  layoutAt(api, 12, true);
  assert.equal(layoutMatches(api, 12), true);
  assert.equal(layoutMatches(api, 11), false);

  // Issue 5: out-of-order setupAuxCity(v8) with layout_kept() === true must NOT falsely include v9..v11
  kept = true;
  layoutAt(api, 8, true);
  assert.equal(layoutMatches(api, 8), true, 'exact v8 matches');
  assert.equal(layoutMatches(api, 12), true, 'v12 still matches');
  assert.equal(layoutMatches(api, 9), false, 'unchecked v9 between 8 and 12 must NOT match');
  assert.equal(layoutMatches(api, 10), false, 'unchecked v10 between 8 and 12 must NOT match');
  assert.equal(layoutMatches(api, 11), false, 'unchecked v11 between 8 and 12 must NOT match');
}

// --- 3. Source invariants covering Bug 1, Bug 2, Issues 3, 5, 6 ---
{
  const read = (rel) => readFileSync(new URL(`../app/src/workers/${rel}`, import.meta.url), 'utf8');

  const wq = read('demandWorkerQuery.ts');
  assert.ok(/!state\.aux && !!a && sameNet\)\s*\|\|\s*layoutMatches\(api,\s*msg\.version\)/.test(wq),
    'demandWorkerQuery.ts: aux worker must judge cellModes subs by layoutMatches alone, never sameNet');

  const wp = read('demandWorkerPlan.ts');
  const setupFn = wp.slice(wp.indexOf('export function setupAuxCity'), wp.indexOf('export async function prepareJob'));
  assert.ok(/exactLayout:\s*true/.test(setupFn), 'setupAuxCity must pass exactLayout: true');
  assert.ok(/held\.delete\(a\)/.test(setupFn), 'setupAuxCity must clear held for the mutated city');

  const ws = read('demandWorkerSolve.ts');
  assert.ok(/layoutKeep\(p,\s*job\.version\)/.test(ws), 'finishJob must advance layoutSpan for kept aux clusters');

  const dq = read('demandQueries.ts');
  const zsqFn = dq.slice(dq.indexOf('private zoneSq('), dq.indexOf('lastReg ='));
  assert.ok(!/solvingHolders\(/.test(zsqFn), 'zoneSq must not call solvingHolders (would place bare zones)');
  assert.ok(/placedHolders\(city\)/.test(zsqFn), 'zoneSq must read placedHolders(city)');
  const pr = read('demandProgress.ts');
  assert.ok(!/solvingHolders\(/.test(pr), 'demandProgress must not call solvingHolders (would place bare zones)');
  assert.ok(/whenAuxOpen\(id,\s*true\)/.test(dq), 'cityCells must pass bareOk=true to whenAuxOpen');
  assert.ok(/whenAuxOpen\(city\)/.test(dq), 'cellModes must require full auxOpen (bareOk=false)');

  const dp = read('demandClientPacks.ts');
  const whenFn = dp.slice(dp.indexOf('whenAuxOpen('), dp.indexOf('markUnreadable('));
  assert.ok(/bareOk && this\.h\.bareOpen\.has\(id\)/.test(whenFn), 'whenAuxOpen shortcuts on bareOpen only when bareOk');
  assert.ok(/this\.auxMiss\.get\(id\)\?\.until/.test(whenFn), 'whenAuxOpen respects auxMiss backoff');
  const openedFn = dp.slice(dp.indexOf('private auxOpened('), dp.indexOf('private auxMissed('));
  assert.ok(/this\.lastAux\.set\(id,\s*performance\.now\(\)\)/.test(openedFn), 'auxOpened records lastAux timestamp');
  assert.ok(/demandAskTurn\.value\+\+/.test(openedFn), 'auxOpened bumps demandAskTurn for drawn zones');
}

console.log('t5382-aux-invariants (unit): ok');

// --- 4. Optional quick game run (--game [--port 6112]) ---
if (process.argv.includes('--game')) {
  const { acrossLine, collectErrors, demandFinal, launchChrome, startVite } = await import('./lib.mjs');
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

    await page.goto(`${vite.url}?debug=1&split=1&demandWorkers=2&lang=en&paused=1&new=1&city=bos&v=${Date.now()}`, { timeout: 60_000 });
    await page.waitForFunction(STATE.ready, undefined, { timeout: 60_000 });
    await demandFinal(page, { timeout: 60_000, strict: false });

    // Build a quick 2-station line in Boston so bos becomes a solved city under ?split=1
    await acrossLine(page, [-71.0589, 42.3601], 2);
    await demandFinal(page, { timeout: 120_000, lines: 0, held: true, polling: 300 });

    const res = await page.evaluate(async () => {
      const c = window.twDemand?.client;
      if (!c) throw new Error('missing twDemand.client');
      const solvedCities = [...c.opened].filter((x) => !x.startsWith('market:'));
      const activeCells = await c.queries.cityCells('bos');
      const activeModes = await c.queries.cellModes(true, 'bos');
      const bosPlaced = c.holding?.placed('bos');

      // Spy on holding.holders before panning to Philadelphia to catch any unexpected placement
      const placedBy = [];
      if (c.holding) {
        const orig = c.holding.holders.bind(c.holding);
        c.holding.holders = (unit, cost, mem) => {
          if (unit !== 'bos' && !c.holding.placed(unit)) placedBy.push({ unit, stack: new Error().stack.split('\n').slice(1, 5).join(' | ') });
          return orig(unit, cost, mem);
        };
      }

      // Pan to an off-screen bare city (Philadelphia) to verify bare bubbles & Bug 2 (never placed in Holding)
      window.tw.map.jumpTo({ center: [-75.1652, 39.9526], zoom: 11 });
      await new Promise((r) => setTimeout(r, 1500));
      const bareCity = window.twDemand.activeCity.peek();
      const bareCells = await c.queries.cityCells(bareCity);
      const bareModes = await c.queries.cellModes(true, bareCity);
      const barePlaced = c.holding ? c.holding.placed(bareCity) : 'no-holding';

      // Evict bos from aux and query its cells & bubbles on demand while panned away in Philadelphia
      c.workers[c.auxAt].postMessage({ kind: 'close', ids: ['bos'] });
      c.auxOpen.delete('bos');
      c.auxFetching.delete('bos');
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
        bareInFetching: c.fetching.has(bareCity),
        bareCellsN: bareCells?.n ?? 0,
        bareModesLen: bareModes?.homeDrive?.length ?? 0,
        barePlaced,
        placedBy,
        offCellsN: offCells?.n ?? 0,
        offModesLen: offModes?.homeRail?.length ?? 0,
        auxReopenedBos: c.auxOpen.has('bos'),
      };
    });

    console.log('t5382-aux-invariants (game):', JSON.stringify(res));
    assert.equal(res.auxShared, false, 'desktop uses dedicated aux worker');
    assert.equal(res.hasHolding, true, 'split=1 uses Holding');
    assert.ok(res.solvedCities.includes('bos'), 'bos is solved');
    assert.ok(res.bosPlaced !== undefined, 'solved city bos is placed in Holding');
    assert.ok(res.activeCellsN > 0 && res.activeModesLen > 0, 'active solved city cells & bubbles loaded');
    assert.ok(res.bareCellsN > 0 && res.bareModesLen > 0, 'panned bare city cells & bubbles loaded');
    assert.equal(res.barePlaced, undefined, 'Bug 2: bare city must NOT be placed in Holding');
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
