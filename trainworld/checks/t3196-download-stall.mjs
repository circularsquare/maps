// T-3196, T-7122: a download that never answers must not stop the game, while slow tiles that keep landing
// must let Construct finish. The clock worker answers messages one at a time, and Construct waits there for
// the ground under the blueprint (road tiles, terrain, water masks) until everything lands or what is still
// missing under the blueprint has not changed for GROUND_WAIT_MS.
//   1. Held tiles: the basemap's zoom 14 tiles are held unanswered after a line is built; a blueprint is drawn
//      and Construct pressed while the view pans over other cities (so unrelated masks and terrain blocks land
//      meanwhile). It must still be refused as RoadsMissing within GROUND_WAIT_MS plus a margin, a quote and a
//      new line must be answered after it, and the trains' hour must follow the clock at speed while Construct waits.
//   2. Slow tiles (T-7122): a longer ground-level blueprint spanning >= 18 uncached zoom 14 tiles (3+ rounds of
//      PARALLEL = 6), each tile delayed 10 s (< GROUND_WAIT_MS) so total wait exceeds GROUND_WAIT_MS + MARGIN_MS.
//      Construct must succeed, its charge must equal the final blueprintTotalNow when the built edges are removed
//      and the same route is redrawn (with identical length) while all tiles stay in the model, and
//      figuresPeaks.clock must stay under CLOCK_QUIET_MS.
//   node trainworld/checks/t3196-download-stall.mjs [port|url] [estimate.png]
import { GAME_NAVIGATION, collectErrors, launchChrome, acrossLine } from './lib.mjs';

const ARG = process.argv[2] ?? '6119';
const URL = /^\d+$/.test(ARG) ? `http://localhost:${ARG}/?new=1&debug=1&acct=off&notrack` : ARG;
/** clockGround.ts GROUND_WAIT_MS, and the time allowed past it */
const GROUND_WAIT_MS = 20_000, MARGIN_MS = 8_000, SLOW_TILE_MS = 10_000;
const TILE = /\/14\/\d+\/\d+(\.pbf|\.mvt)?(\?|$)/;

const { ctx, close } = await launchChrome({ prefix: 'tw-t3196-' });
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
try {
  let hold = false, retry = false, slowMs = 0, slowTiles = 0;
  const held = [];
  await ctx.route((u) => TILE.test(u.href), async (route) => {
    if (slowMs > 0) {
      slowTiles++;
      await new Promise((r) => setTimeout(r, slowMs));
      return route.continue().catch(() => {});
    }
    if (!hold) return route.continue();
    if (retry) return route.fulfill({ status: 204, headers: { 'access-control-allow-origin': '*' } });
    held.push(route);
  });
  const page = ctx.pages()[0] ?? await ctx.newPage();
  const errors = [];
  collectErrors(page, errors);
  await page.goto(URL, GAME_NAVIGATION);
  await page.waitForFunction(() => window.tw?.client && window.tw.world?.value, null, { timeout: 120000 });
  await page.waitForTimeout(3000);
  const line = await acrossLine(page, [-73.98, 40.75]);
  check(line !== null, `a line built while tiles load (line ${line})`);
  await page.waitForTimeout(2000);
  hold = true;
  // a blueprint where no tile is in yet
  const route = await page.evaluate(async () => {
    const tw = window.tw, a = tw.lngLatToPack(-73.90, 40.70), b = tw.lngLatToPack(-73.86, 40.72);
    return tw.client.edit({ op: 'route', from: { kind: 'free', x: a.x, y: a.y, level: -1 }, to: { kind: 'free', x: b.x, y: b.y, level: -1 }, pis: [], tracks: 2 });
  });
  check(route.ok, 'blueprint drawn');
  const estimate = await page.evaluate(async () => {
    const q = await Promise.race([
      window.tw.client.query({ what: 'blueprintQuote' }),
      new Promise((resolve) => setTimeout(() => resolve(null), 2000)),
    ]);
    return q && q.length > 1 && q[0] === 0;
  });
  check(estimate, 'blueprint quote returned estimated rows within 2 s with road tiles held');
  await page.click('[data-guide-tab="build"]');
  const total = page.locator('.bp-total b');
  await total.filter({ hasText: '~' }).waitFor();
  if (process.argv[3]) await page.screenshot({ path: process.argv[3] });
  await page.evaluate(() => window.tw.clock.setMultiple(100));
  // Construct, with the trains' hour sampled and the view panned over other cities while it waits
  // (unrelated masks/terrain landing elsewhere must not reset the blueprint's 20 s stall clock)
  const r = await page.evaluate(async (limit) => {
    const tw = window.tw, t0 = performance.now(), lags = [];
    const pans = [[-75.1652, 39.9526], [-71.0589, 42.3601], [-77.0369, 38.9072]];
    let panAt = 0;
    const panTimer = setInterval(() => {
      if (panAt < pans.length) tw.map.jumpTo({ center: pans[panAt++], zoom: 11 });
    }, 4500);
    const timer = setInterval(() => lags.push(Math.floor(tw.clock.now() / 3600) - tw.renderer.tripsEpoch / 3600), 1000);
    const a = await Promise.race([tw.client.edit({ op: 'constructAll' }), new Promise((d) => setTimeout(() => d(null), limit))]);
    clearInterval(panTimer);
    clearInterval(timer);
    tw.map.jumpTo({ center: [-73.98, 40.75], zoom: 12 });
    return { a: a && { ok: a.ok, issues: a.issues }, ms: Math.round(performance.now() - t0), lags, panned: panAt };
  }, GROUND_WAIT_MS + MARGIN_MS);
  console.log(`      construct after ${r.ms} ms (panned ${r.panned}x): ${JSON.stringify(r.a)}; ${held.length} tiles held; hours behind each second: ${r.lags.join(' ')}`);
  check(r.panned >= 3, `panned view over other cities while Construct waited (${r.panned}x)`);
  check(!!r.a, `Construct answered within ${(GROUND_WAIT_MS + MARGIN_MS) / 1000} s`);
  check(r.a && !r.a.ok && r.a.issues.includes('RoadsMissing'), 'refused as the roads not loading');
  check(r.lags.length > 5 && Math.max(...r.lags.slice(2)) <= 1, 'the trains\' hour kept up with the clock meanwhile');
  // Empty tiles leave the price alone, so only the ground notification can retire the estimate.
  const price = await total.innerText();
  await Promise.all(held.map((route) => route.abort()));
  retry = true;
  await page.evaluate(async () => (await import('/src/workers/clockClient.ts')).retryGround());
  const final = await total.filter({ hasNotText: '~' }).waitFor({ timeout: 10000 }).then(() => true, () => false);
  check(final && await total.innerText() === price.slice(1), 'retry cleared the estimate without changing the price');
  const after = await page.evaluate(async () => {
    const c = window.tw.client, wait = (p) => Promise.race([p, new Promise((d) => setTimeout(() => d(null), 10000))]);
    const q = await wait(c.query({ what: 'blueprintQuote' }));
    const l = await wait(c.edit({ op: 'addLine', stops: [], name: 'After', colour: '#336699' }));
    return { quote: q ? q.length : null, line: l ? l.ok : null };
  });
  check(after.quote > 1, 'the blueprint quote answered after it');
  check(after.line === true, 'a new line added after it');

  // T-7122 slow-tile case: clear the held-tile blueprint, then draw a ground-level blueprint spanning >= 18
  // uncached tiles (3+ rounds of PARALLEL = 6) with each tile delayed under GROUND_WAIT_MS so the total wait
  // exceeds GROUND_WAIT_MS + MARGIN_MS.
  hold = false;
  retry = false;
  const cleared = await page.evaluate(() => window.tw.client.edit({ op: 'constructAll' }));
  check(cleared?.ok === true, 'held-tile blueprint constructed before slow-tile case');
  slowMs = SLOW_TILE_MS;
  slowTiles = 0;
  const slow = await page.evaluate(async () => {
    const tw = window.tw;
    const wm = await import('/src/game/world.ts');
    const qm = await import('/src/game/quotes.ts');
    const fm = await import('/src/game/figuresStopped.ts');
    const beforeEdges = new Set(wm.world.peek().edges.map((e) => e.id));
    const a0 = tw.lngLatToPack(-73.80, 40.74), b0 = tw.lngLatToPack(-73.36, 40.76);
    const routeOp = { op: 'route', from: { kind: 'free', x: a0.x, y: a0.y, level: 0 }, to: { kind: 'free', x: b0.x, y: b0.y, level: 0 }, pis: [], tracks: 1 };
    const drawn = await wm.edit(routeOp);
    const firstLenM = wm.world.peek().edges.filter((e) => !beforeEdges.has(e.id)).reduce((s, e) => s + e.lengthM, 0);
    const t0 = performance.now();
    const a = await tw.client.edit({ op: 'constructAll' });
    const ms = Math.round(performance.now() - t0);
    const peakClock = tw.figures.peaks.clock;
    const stopped = tw.figures.stopped.value;
    let quoted, removedOk = false, redrawnOk = false, redrawnLenM = 0;
    if (a?.ok) {
      // Construct is final (not undoable), so remove the built track and redraw the identical route while
      // all tiles stay in the model: its quote is immediately final and must match Construct's charge.
      const added = wm.world.peek().edges.filter((e) => !beforeEdges.has(e.id)).map((e) => e.id);
      removedOk = added.length > 0;
      for (const edge of added) {
        const rm = await wm.edit({ op: 'removeEdge', edge });
        if (!rm?.ok) removedOk = false;
      }
      const afterRemove = new Set(wm.world.peek().edges.map((e) => e.id));
      const rd = await wm.edit(routeOp);
      redrawnOk = rd?.ok ?? false;
      redrawnLenM = wm.world.peek().edges.filter((e) => !afterRemove.has(e.id)).reduce((s, e) => s + e.lengthM, 0);
      const v = wm.world.peek().version;
      await qm.blueprintQuote(v, true);
      quoted = qm.blueprintTotalNow(v);
    }
    return {
      drawnOk: drawn?.ok ?? false,
      firstLenM,
      removedOk,
      redrawnOk,
      redrawnLenM,
      ok: a?.ok ?? false,
      issues: a?.issues ?? [],
      charge: (a?.charge ?? 0) * 1e6,
      ms,
      quoted,
      peakClock,
      stopped,
      clockQuietMs: fm.CLOCK_QUIET_MS,
    };
  });
  slowMs = 0;
  check(slow.drawnOk, 'long ground-level blueprint drawn for slow-tile case');
  console.log(`      slow construct after ${slow.ms} ms: ok=${slow.ok} issues=${JSON.stringify(slow.issues)} charge=${slow.charge} quoted=${slow.quoted} lenM=${slow.firstLenM.toFixed(1)}->${slow.redrawnLenM.toFixed(1)} tiles=${slowTiles} peakClock=${slow.peakClock}ms`);
  check(slow.ms > GROUND_WAIT_MS + MARGIN_MS, `slow-tile Construct waited past ${(GROUND_WAIT_MS + MARGIN_MS) / 1000} s (${slow.ms} ms)`);
  check(slow.ok, `slow-tile Construct succeeded (issues: ${JSON.stringify(slow.issues)})`);
  check(slow.removedOk && slow.redrawnOk && slow.firstLenM > 0 && Math.abs(slow.redrawnLenM - slow.firstLenM) < 1e-3, `removed built track and redrew identical route (${slow.firstLenM.toFixed(1)} m vs ${slow.redrawnLenM.toFixed(1)} m)`);
  check(typeof slow.quoted === 'number' && Math.abs(slow.charge - slow.quoted) < 1, `slow-tile Construct charge (${slow.charge}) equals final blueprintTotalNow (${slow.quoted})`);
  check(slow.peakClock < slow.clockQuietMs && !slow.stopped, `figuresPeaks.clock (${slow.peakClock} ms) stayed under CLOCK_QUIET_MS (${slow.clockQuietMs} ms)`);

  const real = errors.filter((e) => !/net::ERR|Failed to fetch|AbortError|TimeoutError|signal timed out|not loaded/.test(e));
  check(!real.length, `no page errors${real.length ? ': ' + real.slice(0, 3).join(' | ') : ''}`);
} finally {
  await close();
}
console.log(fails ? `${fails} failed` : 'all passed');
process.exit(fails ? 1 : 0);
