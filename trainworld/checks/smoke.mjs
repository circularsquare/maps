// The standing smoke check (T-329): run on master after a batch lands and before a publish, not in agent trees. Prints one PASS or FAIL line per check
// and exits 1 if any failed. A few minutes.
//   node trainworld/checks/smoke.mjs [url | build folder]       (from the maps root)
// With neither it starts its own Vite (checks/dev-nowatch.mjs, SMOKE_PORT or a free port) and stops it
// at the end; or pass a running one, e.g. http://localhost:8800/trainworld/ for the served build. A release build goes by
// its folder, from the release tree (the Node checks read the tree they are in): it is served here (static-serve.mjs
// `serveRelease`), and a file the game would miss stops the run before the first check.
// Headless Chrome with a throwaway profile (deleted afterwards). Playwright from PLAYWRIGHT_MODULE,
// else `playwright`, else the npx cache.
//
// Browser: a plain load with no saved game shows the new game sheet, which starts a game with Homes on in a fresh profile, whose tutorial asks for Destinations next (T-677, T-1441, T-2685); a ?new=1 game
// (no menu) loads, and in it a line over dead space and one in Tokyo reach a final (T-845); the real save (T-007-real-nyc.save) opened from the menu's Load file, the first game in its page, has 109 lines,
// 1,756 stations and about 4,510.3 km of track; demand reaches a final result; Homes draws local
// bubbles in the bare new game (T-994); the real save's bubbles (and on both openings their colors) come in time, and before the final trips, when it is first opened, opened
// again and panned to a city not seen yet, and stay on screen through an edit (T-7915, BUBBLE_LIMIT_S; SMOKE_ONLY=bubbles runs these alone, SMOKE_ONLY=phone the phone settings); a click on a station
// and on a train picks them; with phone settings (intercity trips off, one worker) two long lines in a sandbox game leave demand running (T-4372); New York's real network opens from the menu (T-7378); no console or page error, no GL error. Node: picking-stacking, station-geometry, preview-strokes, station-complexes, removed-zone-ids (no zone ever shipped is lost), t5495-clock-msg-table, and the others in the list
// below; loan-schedule runs with --experimental-strip-types (it imports app .ts).
import { spawnSync } from 'node:child_process';
import { runChild } from './lib/progress.mjs';
import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { GAME_NAVIGATION, HERE, MAPS, REAL_SAVE, SAVES, NOISE, SMOKE_FIGURES, launchChrome, collectErrors, keepLegacyButton, demandFinal, finalInPage, acrossLine, buildLine, pickFreePort, registry, startVite } from './lib.mjs';
import { PROFILES_PER_LINE } from './lib/profiles.mjs';
import { serveRelease } from './static-serve.mjs';

const EXPECT = { lines: 109, stations: 1756, trackKm: 4510.3, kmTolerance: 1 };
// a glyph range glyphs.py leaves out on purpose: its 404 makes MapLibre draw the codepoints locally
const GLYPH_404 = /\/fonts\/[^/]+\/\d+-\d+\.pbf$/;

/** one group of browser checks alone, with no Node checks: 'phone' or 'bubbles' */
const ONLY = process.env.SMOKE_ONLY;

const results = [];
const report = (name, ok, detail = '') => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  ' + detail : ''}`);
};
const t0 = Date.now();
const secs = () => ((Date.now() - t0) / 1000).toFixed(0) + ' s';

/** the last meaningful line of a failed check's output (bundled code comes out as huge data: urls) */
const tail = (out) => out.split('\n').filter((l) => l.trim() && !l.startsWith('data:') && l.length < 400).slice(-3).join(' | ');

/** T-1135: figures of this run by url, for checks that compare against the data as it is now
 * (t883's default-fare rail trips) */
async function saveFigure(base, figures) {
  let all = {};
  try { all = JSON.parse(await readFile(SMOKE_FIGURES, 'utf8')); } catch { /* none yet */ }
  all[base.replace(/\/?$/, '/')] = { ...figures, at: new Date().toISOString() };
  await writeFile(SMOKE_FIGURES, JSON.stringify(all, null, 1) + '\n');
}

const NYC = [-73.985, 40.758];
/** T-7915: the most seconds each case may take to its first bubbles, gray ones included (`any`), and to its first colored ones, the
 * train share known (`colored`). Measured 2026-12-26 with T-7914's fix, 4 cores: 8.8 s, 0.2 s and 7.8 s (56, 78 and 1.5 s without it), with room
 * for a loaded machine. The order (both before the final trips) is the main rule and needs no number. `colored: null`: no
 * limit in seconds, but the first colors must come from estimates, under a demand view that isn't final (T-7919). */
const BUBBLE_LIMIT_S = { firstOpening: { any: 25, colored: null }, reopening: { any: 10, colored: 10 }, pan: { any: 20 } };
/** how long a late case is watched, so a failure can say when its bubbles did come */
const BUBBLE_WATCH_S = 150;
/** how long bubbles are watched once an edit's network is in; short, since the pan after it needs trips still being calculated */
const EDIT_WATCH_S = 3;
/** the other city T-007-real-nyc.save has stations in: New Haven, out of view from New York at zoom 12 */
const PAN_CITY = 'nhv';

/** Run in the page: whether the city in view's own bubbles are on screen in a frame drawn after the `since`th. */
function bubblesInPage(since) {
  const o = window.twViews.overlay, p = window.twViews.stats.commuters.probe?.();
  if (!p?.levels.some((l) => l.discs.length > 0)) return false;
  if (o.draws > since && o.discsDrawn > 0) return true;
  o.invalidate(); // bubbles that stay as they are ask for no frame of their own
  return false;
}

/** T-994: Homes turned on at city zoom draws the local bubbles; Homes off again after. The discs
 * drawn, or 0 when none came within 60 s. */
async function homesDrawn(page, at) {
  const before = await page.evaluate((c) => {
    window.tw.selection.value = null;
    window.tw.map.jumpTo({ center: c, zoom: 12 });
    window.tw.display.value = { ...window.tw.display.peek(), commuters: true, commuterEnd: 'home' };
    return window.twViews.overlay.draws;
  }, at);
  try {
    await page.waitForFunction(bubblesInPage, before, { timeout: 60000, polling: 250 });
    return await page.evaluate(() => window.twViews.overlay.discsDrawn);
  } catch {
    return 0;
  } finally {
    await page.evaluate(() => { window.tw.display.value = { ...window.tw.display.peek(), commuters: false }; });
  }
}

/** T-7915: start timing the bubbles of `city`, in the page so a busy one is not timed by when it answers. `how`:
 * "open" (called before the game arrives, its bubbles switched on already: switching them on later adds a wait of its own) counts from the
 * city's data being in, or the game's lines when they come later; not from the map being shown, since the load must not hold
 * bubbles back. Bubbles count once the map shows the game. "pan" counts from the camera's arrival. `bubblesTimed` reports it. */
const timeBubbles = (page, how, city, center) => page.evaluate(({ how, city, center }) => {
  clearInterval(window.__bubbles?.timer);
  const r = window.__bubbles = { how, start: null, calculating: null, bubbles: null, colored: null, estimated: false, final: null, seen: false, timer: 0 };
  // (some lines: a game with none has a final of its own)
  const final = () => window.__finalInPage({ lines: 0 });
  const look = () => {
    window.tw.selection.value = null;
    window.tw.display.value = { ...window.tw.display.peek(), commuters: true, commuterEnd: 'home' };
    window.tw.map.jumpTo({ center, zoom: 12 });
  };
  // the city outlines are hidden for as long as the map is blank for a load (map/cityBoundaries.ts, `mapBlank`)
  const mapShown = () => !!window.tw.map.getLayer('tw-city-boundaries') && window.tw.map.getLayoutProperty('tw-city-boundaries', 'visibility') !== 'none';
  let since = null, lines = null, looked = false;
  const begin = (at = performance.now()) => { r.start = at; r.calculating = !final(); };
  if (how === 'pan') {
    r.seen = window.twViews.stats.commuters.nearbyShown[city] !== undefined;
    begin();
    look();
  }
  r.timer = setInterval(() => {
    const tw = window.tw, d = window.twDemand;
    if (how === 'open' && !looked && tw?.map && !document.querySelector('.start-menu')) { looked = true; look(); }
    if (!tw?.world?.value || !d?.client || !window.twViews) return;
    if (since === null) {
      if (how === 'open') {
        if (!tw.world.value.save.lines.length || !['file', 'autosave'].includes(tw.client.lastLoad?.from)) return;
        lines = performance.now();
        look();
      }
      since = window.twViews.overlay.draws;
    }
    if (r.start === null) {
      const data = d.client.start.loads.find((l) => l.item === city && l.downloadedAt !== undefined);
      if (!data) return;
      begin(Math.max(data.downloadedAt, lines));
    }
    // (an opened game's camera goes to its whole network, which can come after `look`)
    if (how === 'open' && r.bubbles === null && Math.abs(tw.map.getZoom() - 12) > 0.01) tw.map.jumpTo({ center, zoom: 12 });
    if (r.bubbles === null && d.activeCity.value === city && mapShown() && window.__bubblesInPage(since)) r.bubbles = performance.now();
    // (gray bubbles have no trips by train: their share isn't known)
    if (r.colored === null && r.bubbles !== null && d.activeCity.value === city && window.twViews.stats.commuters.probe?.()?.totals[0] > 0) {
      r.colored = performance.now();
      r.estimated = !d.view()?.final;
    }
    if (r.final === null && final()) r.final = performance.now();
    if (r.colored !== null && r.final !== null) clearInterval(r.timer);
  }, 50);
}, { how, city, center });

/** T-7915: wait for `timeBubbles`' bubbles, and their colors where `limit` names them, and report them. Fails when either is late,
 * when trips were still being calculated and their final came first, or when the case did not test that order; `why` adds a case's own reason (null: none). */
async function bubblesTimed(page, name, limit, why = async () => null) {
  try {
    await page.waitForFunction(({ most, colored }) => {
      const r = window.__bubbles;
      if (r.start === null) return false;
      const colors = colored === undefined || r.colored !== null;
      return (r.bubbles !== null && colors) || performance.now() - r.start > most * 1000;
    }, { most: BUBBLE_WATCH_S, colored: limit.colored }, { timeout: 300000, polling: 100 });
    const r = await page.evaluate(() => { const { timer, ...r } = window.__bubbles; return r; });
    const after = (t) => (t - r.start) / 1000;
    const wrong = [], times = [];
    for (const [what, at, most] of [['bubbles', r.bubbles, limit.any], ['colors', r.colored, limit.colored]]) {
      if (most === undefined) continue;
      times.push(`${what} ${at === null ? 'not seen' : `after ${after(at).toFixed(1)} s`} (${most === null ? 'no limit' : `limit ${most} s`})`);
      if (at === null) wrong.push(`no ${what} in ${BUBBLE_WATCH_S} s`);
      else if (most !== null && after(at) > most) wrong.push(`${what} late`);
      if (r.calculating && r.final !== null && (at === null || r.final <= at)) wrong.push(`the final trips came before the ${what}`);
    }
    if (limit.colored === null && r.colored !== null && !r.estimated) wrong.push('the first colors came with the final trips, not from estimates');
    if (!r.calculating) wrong.push('trips were already final at the start, so the order was not tested');
    if (r.seen) wrong.push('the city had been drawn before, so it was not a first look');
    const own = await why();
    if (own) wrong.push(own);
    const final = !r.calculating ? 'trips final before the start' : r.final === null ? 'trips not final yet' : `trips final after ${after(r.final).toFixed(1)} s`;
    report(`bubbles, ${name}`, wrong.length === 0, `(${wrong.length ? wrong.join('; ') + ': ' : ''}${times.join(', ')}, ${final})`);
  } catch (e) {
    report(`bubbles, ${name}`, false, e.message.split('\n')[0]);
  }
}

/** T-7915: the final trips kept for the game in `page`, as its slot holds it. The file's own save goes while the load's bar is up,
 * when demand takes no key, and its bytes are the converted ones, so the kept trips are still under the old file's key. A
 * renamed station changes the slot's bytes and no trips, so the next save sends a key that demand takes. */
async function keepTrips(page) {
  const waited = (what, f, arg) => page.waitForFunction(f, arg, { timeout: 60000, polling: 250 }).catch(() => { throw new Error(what); });
  await waited('the final trips were neither kept nor skipped in 60 s', () => { const c = window.twDemand.client; return !c.bars.job && (c.cacheLog?.wrote || c.cacheLog?.skip); });
  const skip = await page.evaluate(() => { const l = window.twDemand.client.cacheLog; return l.wrote?.ok ? null : l.skip ?? 'not written'; });
  if (skip) throw new Error(`the trips were not kept (${skip})`);
  const was = await page.evaluate(async () => {
    const st = window.tw.world.value.save.stations[0];
    const was = { key: window.twDemand.client.cache.loadKey?.key ?? null, saved: window.tw.lastSaved.peek() ?? 0 };
    const a = await window.tw.client.edit({ op: 'renameStation', node: Number(st.num), name: 'Smoke check' });
    return a?.ok ? was : { refused: (a?.issues ?? []).join(', ') || 'no answer' };
  });
  if (was.refused) throw new Error(`the station was not renamed (${was.refused})`);
  await page.keyboard.press('Control+s');
  await waited('the game was not saved with its kept trips in 60 s', (was) => {
    const c = window.twDemand.client.cache;
    return (window.tw.lastSaved.peek() ?? 0) > was.saved && c.loadKey && c.loadKey.key !== was.key && c.cachedAhead === c.loadKey.key;
  }, was);
}

/** T-7915: why the page's opening did not show its kept trips ahead of its own network, or null. */
async function notReopened(page) {
  try {
    await page.waitForFunction(() => window.twDemand.client.lastKey !== '', undefined, { timeout: 120000, polling: 100 });
  } catch {
    return "the save's network never reached demand";
  }
  return page.evaluate(() => {
    const { aheadLog, cacheLogs } = window.twDemand.client.cache;
    if (!aheadLog?.shown) return `the kept trips were not shown ahead of the network (${cacheLogs.map((l) => l.miss ?? 'shown').join(', ') || 'never looked for'}), so this was no reopening`;
    return aheadLog.same ? null : 'the kept trips were of another network, so this was no reopening';
  });
}

/** T-7915: the city's bubbles stay on screen through an edit (a line's trains halved) made while trips are calculated. They may
 * be the ones from before the edit, which is what the game means to show until the new trips are in, so there is no time to
 * limit; the edited trips' own bubbles are not tested. */
async function bubblesThroughEdit(page) {
  const name = 'bubbles, kept through an edit';
  try {
    const r = await page.evaluate(({ watch, most }) => new Promise((done) => {
      const tw = window.tw, c = window.twDemand.client, key = c.lastKey, start = performance.now();
      const secs = () => (performance.now() - start) / 1000;
      const on = () => !!window.twViews.stats.commuters.probe?.()?.levels.some((l) => l.discs.length > 0);
      const w = tw.world.value, l = w.save.lines.find((l) => w.lineStats[l.id]?.trainsNeeded[0] > 1);
      let timer = 0, network = null, since = 0, drawn = false;
      const end = (wrong) => { clearInterval(timer); done({ wrong, network }); };
      if (!key) return end("not tested: the save's own network never reached demand");
      if (!on()) return end('not tested: no bubbles when the edit was made');
      if (!l) return end('not tested: no line with trains to halve');
      tw.client.edit({ op: 'setTrainCount', line: Number(l.num), trains: w.lineStats[l.id].trainsNeeded.map((n) => Math.ceil(n / 2)) })
        .then((a) => { if (!a?.ok) end(`the edit was refused (${(a?.issues ?? []).join(', ') || 'no answer'})`); }, (e) => end(`the edit failed (${e})`));
      timer = setInterval(() => {
        if (!on()) return end(`the bubbles went ${secs().toFixed(1)} s after the edit`);
        if (network === null) {
          if (c.lastKey === key) return secs() > most ? end(`the edit's network never reached demand in ${most} s`) : undefined;
          network = secs();
          since = window.twViews.overlay.draws;
          if (window.__finalInPage({ lines: 0 })) return end("not tested: trips were already final when the edit's network came");
        }
        drawn ||= window.__bubblesInPage(since);
        if (secs() - network >= watch) end(drawn ? null : `no frame with bubbles in the ${watch} s after the edit's network came`);
      }, 50);
    }), { watch: EDIT_WATCH_S, most: BUBBLE_WATCH_S });
    report(name, !r.wrong, r.wrong ? `(${r.wrong})` : `(the edit's network after ${r.network.toFixed(1)} s, watched ${EDIT_WATCH_S} s more)`);
  } catch (e) {
    report(name, false, e.message.split('\n')[0]);
  }
}

/** T-7915: the saved game in `page`, its final trips kept, opened again unchanged; then, while its trips are calculated
 * again, an edit in the city in view and a pan to a connected city not seen yet. Leaves `page` calculating. */
async function reopenedBubbles(page, BASE, sep) {
  try {
    await keepTrips(page);
    await page.goto('about:blank');
    await page.goto(`${BASE}${sep}debug=1&continue=1&v=${Date.now()}`, GAME_NAVIGATION);
    await timeBubbles(page, 'open', 'nyc', NYC);
  } catch (e) {
    report('bubbles, reopening', false, e.message.split('\n')[0]);
    return;
  }
  await bubblesTimed(page, 'reopening', BUBBLE_LIMIT_S.reopening, () => notReopened(page));
  await bubblesThroughEdit(page);
  try {
    await timeBubbles(page, 'pan', PAN_CITY, registry().cities.find((c) => c.id === PAN_CITY).center);
  } catch (e) {
    report('bubbles, panning while calculating', false, e.message.split('\n')[0]);
    return;
  }
  await bubblesTimed(page, 'panning while calculating', BUBBLE_LIMIT_S.pan);
}

/** T-4372: phone settings (intercity trips off, one solving worker), long lines in a sandbox New York game. With no market
 * part every edit that reaches a window (a run of 20+ minutes beside a kept city) once threw in the demand worker (T-4367,
 * 'o.beside'), which the computer defaults never reach. Two lines far apart, the second 33 minutes long, fail it the way the
 * game does: the worker's error, then 'Demand stopped' and no figures. About 25 s. */
async function phoneLongLines(ctx, BASE, sep, errors) {
    const phone = await ctx.newPage();
    collectErrors(phone, errors, NOISE, GLYPH_404);
    try {
      const t = Date.now();
      await phone.addInitScript(() => { try { localStorage.setItem('trainworld-ui', JSON.stringify({ shade: 'light', display: { dayShown: 'weekday', intercityTrips: false, cores: 1 }, v: 2 })); } catch {} });
      await phone.goto(`${BASE}${sep}debug=1&new=1&city=nyc&mode=sandbox&paused=1&v=${Date.now()}`, GAME_NAVIGATION);
      await phone.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
      const set = await phone.evaluate(() => ({ off: !window.tw.display.value.intercityTrips, cores: window.tw.display.value.cores }));
      if (!set.off || set.cores !== 1) throw new Error(`phone settings not applied (${JSON.stringify(set)})`);
      const failedOrFinal = (want) => phone.waitForFunction((want) => {
        const d = window.twDemand, v = d.view();
        return String(d.client.status).startsWith('failed') || !!document.querySelector('.demand-stopped-note') || (v && v.final && v.lines.size === want && !d.client.waiting);
      }, want, { timeout: 120000, polling: 250 });
      const wait = { route: 300, station: 150, settle: 300 };
      for (const [k, pts] of [[[-73.90, 40.93], [-73.95, 41.30], [-73.93, 41.70], [-73.80, 42.10], [-73.76, 42.65]], [[-73.69, 42.64], [-73.72, 42.85], [-73.77, 43.08], [-73.78, 43.35]]].entries()) {
        const r = await buildLine(phone, pts, { name: 'Phone ' + (k + 1), trains: [6, 4, 3], wait });
        if (!r?.ok) throw new Error(`line ${k + 1} not built (${(r?.issues ?? []).join(', ')})`);
        await failedOrFinal(k + 1);
        const s = await phone.evaluate(() => ({ status: String(window.twDemand.client.status), stopped: !!document.querySelector('.demand-stopped-note'), lines: window.twDemand.view()?.lines.size ?? 0 }));
        if (s.status.startsWith('failed') || s.stopped) throw new Error(`Demand stopped after line ${k + 1}: ${s.status}`);
      }
      report('phone settings, long lines', true, `(intercity trips off, 1 worker, 2 lines, ${((Date.now() - t) / 1000).toFixed(0)} s)`);
    } catch (e) {
      report('phone settings, long lines', false, e.message.split('\n')[0]);
    } finally {
      await phone.close();
    }
}

/** New games on a page of their own, so the real save's solve opens only its own cities. */
async function newGames(ctx, BASE, sep, errors) {
  const far = await ctx.newPage();
  collectErrors(far, errors, NOISE, GLYPH_404);
  try {
    // 1. a new game
    await far.goto(`${BASE}${sep}debug=1&new=1&paused=1&v=${Date.now()}`, GAME_NAVIGATION);
    await far.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
    await far.waitForTimeout(2000);
    const n = await far.evaluate(() => ({ lines: window.tw.world.value.save.lines.length, stations: window.tw.world.value.save.stations.length }));
    report('new game loads', n.lines === 0 && n.stations === 0, `(${n.lines} lines, ${n.stations} stations, ${secs()})`);
  } catch (e) {
    report('new game loads', false, e.message.split('\n')[0]);
    await far.close();
    return;
  }
  // 1a. T-994: Homes draws the local bubbles in a city no station reaches
  try {
    const bare = await homesDrawn(far, NYC);
    report('homes bubbles, bare city', bare > 0, `(${bare.toLocaleString('en-US')} discs)`);
  } catch (e) {
    report('homes bubbles, bare city', false, e.message.split('\n')[0]);
  }
  try {
    // 1b. T-845: new games away from New York reach a final: a line over dead space (no zone reaches
    // it, the view there too), then one in Tokyo
    const got = [];
    // Great Victoria Desert: ~975 km from the nearest registry box (per), so no pack or market reaches it
    for (const [name, at] of [['dead space', [128.0, -28.0]], ['Tokyo', [139.70, 35.69]]]) {
      const t = Date.now();
      await far.evaluate((c) => void window.tw.map.jumpTo({ center: c, zoom: 12 }), at);
      if ((await acrossLine(far, at)) === null) throw new Error(`no line built in ${name}`);
      const want = got.length + 1;
      await far.waitForFunction((want) => {
        const d = window.twDemand, s = d.log.findLast((x) => !d.client.fversions?.has(x.version)), v = d.view();
        return String(d.client.status).startsWith('failed') || (s && v && v.version === s.version && v.final && v.lines.size === want);
      }, want, { timeout: 90000, polling: 250 });
      const v = await far.evaluate(() => { const d = window.twDemand, v = d.view(); return { status: String(d.client.status), riders: [...v.lines.values()].map((l) => Math.round(l.ridersPerDay)) }; });
      if (v.status.startsWith('failed')) throw new Error(`${name}: ${v.status}`);
      got.push(`${name} ${((Date.now() - t) / 1000).toFixed(1)} s, riders ${v.riders.at(-1).toLocaleString('en-US')}`);
    }
    const riders = await far.evaluate(() => [...window.twDemand.view().lines.values()].map((l) => l.ridersPerDay));
    report('far new game final', riders.length === 2 && riders.some((r) => r === 0) && riders.some((r) => r > 0), `(${got.join('; ')})`);
  } catch (e) {
    report('far new game final', false, e.message.split('\n')[0]);
  } finally {
    await far.close();
  }
}

/** Clicks on the real save's stations and trains. */
async function clicks(page) {
  // The save update can cover both click targets. The served build exposes no /src modules.
  await page.waitForFunction(() => document.querySelector('dialog.confirmation[open]') ||
    (!window.tw.clock.held.peek() && !document.querySelector('.loading-card')));
  const keep = keepLegacyButton(page);
  if (await keep.isVisible()) await keep.click();

  // 4. a click on a station picks it: stations with no other station within 400 m, at zoom 16
  try {
    const cands = await page.evaluate(() => {
      const st = window.tw.world.value.save.stations, out = [];
      const m = (a, b) => Math.hypot((a.lng - b.lng) * 84000, (a.lat - b.lat) * 111000);
      for (let i = 0; i < st.length && out.length < 6; i += 37) {
        if (!st.some((o) => o !== st[i] && m(o, st[i]) < 400)) out.push({ id: st[i].id, lng: st[i].lng, lat: st[i].lat });
      }
      return out;
    });
    let got = null;
    for (const c of cands) {
      await page.evaluate((c) => { window.tw.selection.value = null; window.tw.map.jumpTo({ center: [c.lng, c.lat], zoom: 16 }); }, c);
      await page.waitForTimeout(800);
      const box = await page.evaluate((c) => { const r = window.tw.map.getContainer().getBoundingClientRect(), p = window.tw.map.project([c.lng, c.lat]); return [r.left + p.x, r.top + p.y]; }, c);
      await page.mouse.click(box[0], box[1]);
      await page.waitForTimeout(300);
      const sel = await page.evaluate(() => window.tw.selection.value);
      if (sel?.kind === 'station' && sel.station === c.id) { got = c.id; break; }
    }
    report('station click', !!got, got ? `(station ${got})` : `(none of ${cands.length} picked)`);
  } catch (e) {
    report('station click', false, e.message.split('\n')[0]);
  }

  // 5. a click on a train picks it: the clock paused at 08:30, trains from the GPU's own positions
  try {
    await page.evaluate(() => {
      const tw = window.tw;
      tw.clock.setRunning(false);
      tw.clock.set(Math.floor(tw.clock.now() / 86400) * 86400 + 8.5 * 3600);
      tw.selection.value = null;
      tw.overlay.invalidate();
    });
    await page.waitForFunction(() => window.tw.renderer.tripCount > 0, undefined, { timeout: 60000 });
    let got = null, tried = 0;
    for (let k = 0; k < 8 && !got; k++) {
      const target = await page.evaluate(({ k, perLine }) => {
        const tw = window.tw, r = tw.renderer, gpu = r.probe(tw.clock.now()), a = r.net?.anchor ?? tw.anchor();
        const live = [];
        for (let i = 0; i < r.tripCount; i++) if (gpu[i * 2] < 1e8) live.push(i);
        const i = live[Math.floor((live.length * (k + 0.5)) / 8)];
        if (i === undefined) return null;
        const [lng, lat] = tw.toLngLat(gpu[i * 2], gpu[i * 2 + 1], a);
        return { lng, lat, line: Math.floor(r.trips[i * 2] / perLine) };
      }, { k, perLine: PROFILES_PER_LINE });
      if (!target) break;
      tried++;
      await page.evaluate((t) => { window.tw.selection.value = null; window.tw.map.jumpTo({ center: [t.lng, t.lat], zoom: 16 }); window.tw.overlay.invalidate(); }, target);
      await page.waitForTimeout(800);
      // the train where it is now (the clock is paused, so it has not moved)
      const xy = await page.evaluate((t) => { const r = window.tw.map.getContainer().getBoundingClientRect(), p = window.tw.map.project([t.lng, t.lat]); return [r.left + p.x, r.top + p.y]; }, target);
      await page.mouse.click(xy[0], xy[1]);
      await page.waitForTimeout(300);
      const sel = await page.evaluate(() => window.tw.selection.value);
      // A station beneath the train can win the pick. Keep trying until a train wins.
      if (sel?.kind === 'train') got = sel.line;
    }
    report('train click', !!got, got ? `(a train of line ${got})` : `(none of ${tried} picked)`);
  } catch (e) {
    report('train click', false, e.message.split('\n')[0]);
  }
}

/** 0. The start menu (T-677): a plain load waits on it with no worker started; New game starts one. On a page of its own, before any
 * other game is saved in the profile. */
async function startMenu(ctx, BASE, sep, errors) {
  const page = await ctx.newPage();
  await page.addInitScript(() => { try { localStorage.setItem('trainworld-ui', JSON.stringify({ shade: 'light', v: 2 })); } catch {} });
  collectErrors(page, errors, NOISE, GLYPH_404);
  try {
    await page.goto(`${BASE}${sep}debug=1&v=${Date.now()}`, GAME_NAVIGATION);
    await page.waitForSelector('.start-menu .new-game', { timeout: 60000 });
    // The menu preloads both worker scripts into the browser cache.
    const before = page.workers().filter((w) => /(?:clock|demand)\.worker/.test(w.url())).length;
    // T-1441: with no saved game the menu opens on the new game sheet; a normal game in New York
    await page.click('.start-menu .new-game-cities [data-city="nyc"]');
    await page.click('.start-menu .new-game .start-new');
    await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client && !document.querySelector('.start-menu'), undefined, { timeout: 180000 });
    const n = await page.evaluate(() => window.tw.world.value.save.stations.length);
    const bubbles = await page.evaluate(() => window.tw.display.value.commuters && window.tw.display.value.commuterEnd === 'home');
    report('start menu', before === 0 && n === 0 && bubbles, `(${before} workers before the pick, ${n} stations after New game, Homes ${bubbles ? 'on' : 'off'})`);
  } catch (e) {
    report('start menu', false, e.message.split('\n')[0]);
  } finally {
    await page.close();
  }
}

/** The start menu's Load file with the real save, as the first game opened in `page`: that game's map shows sooner than a later one's
 * (T-7914), and it gets a slot of its own, which keeps its trips for the next opening. Its bubbles are timed from here. */
async function openRealSave(page, BASE, sep) {
  await page.goto(`${BASE}${sep}debug=1&v=${Date.now()}`, GAME_NAVIGATION);
  await page.waitForSelector('.start-menu .start-file, .start-menu .new-game-foot', { timeout: 60000 });
  // a profile with no game played opens on the new game sheet, a step past the menu
  const sheet = page.locator('.start-menu .new-game-foot button:not(.start-new)');
  if (await sheet.isVisible()) await sheet.click();
  await page.waitForFunction(() => window.tw?.clock, undefined, { timeout: 60000 });
  // the figures and clicks of the later checks are read with the clock stopped
  await page.evaluate(() => window.tw.clock.setRunning(false));
  await timeBubbles(page, 'open', 'nyc', NYC);
  const [chooser] = await Promise.all([page.waitForEvent('filechooser', { timeout: 30000 }), page.click('.start-menu .start-file')]);
  await chooser.setFiles({ name: 'T-007-real-nyc.save', mimeType: 'application/octet-stream', buffer: await readFile(REAL_SAVE) });
}

async function browserChecks(BASE) {
  const { ctx, close } = await launchChrome({ prefix: 'tw-smoke-' });
  const errors = [];
  const sep = BASE.includes('?') ? '&' : '?';
  const noErrors = () => report('no console errors', errors.length === 0, errors.length ? `(${errors.length}: ${errors.slice(0, 3).join(' | ').slice(0, 400)})` : '');
  try {
    if (ONLY === 'phone') { await phoneLongLines(ctx, BASE, sep, errors); noErrors(); return; }
    const page = await ctx.newPage();
    // dayShown weekday: the demand final is a weekday's, so figures compare across runs (the default view is the average day); the
    // bubbles on from the page's first moment, as a player who had them on finds them (T-7915)
    await page.addInitScript(() => { try { localStorage.setItem('trainworld-ui', JSON.stringify({ shade: 'light', display: { dayShown: 'weekday', commuters: true, commuterEnd: 'home' }, v: 2 })); } catch {} });
    await page.addInitScript({ content: `window.__finalInPage = ${finalInPage}; window.__bubblesInPage = ${bubblesInPage};` });
    collectErrors(page, errors, NOISE, GLYPH_404);
    // T-2631: a market pack the workers refuse is only a console warning, so a page whose registry.json and
    // market-rows.json are out of step with data/packs would run with no regional market and pass
    const refused = [];
    page.on('console', (m) => { if (m.type() === 'warning' && /^demand: .*pack \S+ would not open/.test(m.text())) refused.push(m.text().replace(/^demand: /, '')); });
    // SMOKE_BREAK_MARKET=<zone> serves a copy of market-rows.json whose zone has one zone, to prove the check
    // fails (nothing on disk changes)
    if (process.env.SMOKE_BREAK_MARKET) {
      const zone = process.env.SMOKE_BREAK_MARKET;
      const rows = JSON.parse(await readFile(join(MAPS, 'trainworld/app/src/game/market-rows.json'), 'utf8'));
      rows[zone].zones = 1;
      const body = JSON.stringify(rows);
      await page.route('**/market-rows.json*', (route) => route.fulfill({ contentType: 'application/json', body }));
    }

    if (ONLY !== 'bubbles') await startMenu(ctx, BASE, sep, errors);
    if (ONLY !== 'bubbles') await newGames(ctx, BASE, sep, errors);

    // 2. the real save; the test saves are untracked, so a checkout without them stops here
    if (!existsSync(SAVES)) {
      console.log('      skipped: no artifacts/trainworld/saves');
      if (ONLY !== 'bubbles') await phoneLongLines(ctx, BASE, sep, errors);
      noErrors();
      return;
    }
    try {
      await openRealSave(page, BASE, sep);
      await page.waitForFunction(() => window.tw.client.lastLoad?.from === 'file' && window.tw.world.value?.save.lines.length > 0, undefined, { timeout: 120000 });
      await page.waitForTimeout(1000);
      const m = await page.evaluate(() => {
        const w = window.tw.world.value;
        return { lines: w.save.lines.length, stations: w.save.stations.length, trackKm: w.edges.reduce((s, e) => s + e.lengthM, 0) / 1000 };
      });
      const ok = m.lines === EXPECT.lines && m.stations === EXPECT.stations && Math.abs(m.trackKm - EXPECT.trackKm) < EXPECT.kmTolerance;
      report('real save counts', ok, `(${m.lines} lines, ${m.stations.toLocaleString('en')} stations, ${m.trackKm.toFixed(1)} km; want ${EXPECT.lines}, ${EXPECT.stations}, ${EXPECT.trackKm})`);
    } catch (e) {
      report('real save counts', false, e.message.split('\n')[0]);
      return;
    }

    // 3. demand reaches a final result for that network
    try {
      await demandFinal(page, { polling: 250, lines: 100 });
      const v = await page.evaluate(() => {
        const v = window.twDemand.view();
        // boardings by purpose (T-389): the commute's share of all boardings
        const by = {};
        for (const [k, p] of v.purposes ?? []) by[k] = [...p.lines.values()].reduce((s, l) => s + l.ridersPerDay, 0);
        const all = Object.values(by).reduce((s, x) => s + x, 0);
        return { lines: v.lines.size, rail: v.railTripsPerDay, round: v.round, work: all > 0 ? (by.work ?? 0) / all : NaN, longer: all > 0 ? (by.longer ?? 0) / all : NaN };
      });
      report('demand final', v.rail > 0, `(round ${v.round}, ${v.lines} lines, ${Math.round(v.rail).toLocaleString('en-US')} rail trips a day, ${(100 * v.work).toFixed(0)}% of boardings commutes, ${(100 * v.longer).toFixed(2)}% regional, the rest everyday, ${secs()})`);
      await saveFigure(BASE, { realRail: Math.round(v.rail) }).catch((e) => console.log(`  smoke-figures.json not written: ${e.message}`));
    } catch (e) {
      report('demand final', false, e.message.split('\n')[0]);
    }
    // 3b. T-7915: its bubbles, timed since it was opened
    await bubblesTimed(page, 'first opening', BUBBLE_LIMIT_S.firstOpening);

    if (ONLY !== 'bubbles') {
      await phoneLongLines(ctx, BASE, sep, errors);
      await clicks(page);
    }

    // 6. GL, before the page goes
    const gl = await page.evaluate(() => window.tw.renderer.gl?.getError?.() ?? -1).catch(() => -2);
    report('no GL error', gl === 0, gl === 0 ? '' : `(getError ${gl})`);
    // 7. T-7915: the same game opened again, edited and panned
    await reopenedBubbles(page, BASE, sep);
    report('market and city packs open', refused.length === 0, refused.length ? `(${[...new Set(refused)].slice(0, 3).join(' | ').slice(0, 400)}; registry.json and market-rows.json may be out of step with data/packs)` : '');
    noErrors();
  } finally {
    await close();
  }
}

let given = process.argv[2];
let vite = null;
try {
  if (given && !/^https?:/.test(given)) given = (await serveRelease(given)).url;
  // T-2831: the Node checks read the working tree, not the build under test, so on 8800 they only repeat the dev pass
  const served = !!ONLY || /:8800\b/.test(given ?? '');
  if (served && !ONLY) console.log('      Node checks skipped: they read the working tree, not the build on 8800');
  for (const f of served ? [] : ['picking-stacking.mjs', 'station-geometry.mjs', 'preview-strokes.mjs', 'station-complexes.mjs', 'removed-zone-ids.mjs', 'incremental-labels.mjs', 'incremental-strokes.mjs', 'incremental-state-rows.mjs', 'recent-builds-lod.mjs', 'fare-multiplier.mjs', ['loan-schedule.mjs', '--experimental-strip-types'], ['load-bar-model.mjs', '--experimental-strip-types'], 'demand-local-steps.mjs', ['i18n.mjs', '--experimental-strip-types'], 'shader-varyings.mjs', 't5495-clock-msg-table.mjs']) {
    const [file, ...flags] = [f].flat();
    const r = await runChild(file, process.execPath, [...flags, join(HERE, file)], { cwd: MAPS });
    report(file.replace('.mjs', ''), r.code === 0, r.code === 0 ? '' : tail(r.out));
  }
  if (!served) {
    // T-2854: a wiki figure whose constant changed or went
    const w = spawnSync('python', [join(HERE, '..', 'tools', 'wiki_build.py'), '--check'], { cwd: MAPS, encoding: 'utf8', windowsHide: true });
    report('wiki figures', w.status === 0, w.status === 0 ? '' : (w.stderr || w.error?.message || '').slice(0, 400));
  }
  if (!given) vite = await startVite(Number(process.env.SMOKE_PORT ?? await pickFreePort()));
  const base = given ?? vite.url;
  console.log(`      browser checks on ${base}`);
  // T-2399: the world run's browser check (city-browser.mjs, through pack_gate) on one small shipped zone, so an app
  // change that breaks it shows here and not as a gate that waits 300 s a zone and parks them
  if (!served && !process.env.SMOKE_NO_ZONE) {
    const zone = process.env.SMOKE_ZONE ?? 'mcu';
    const z = await runChild('gate browser check', join(MAPS, 'venv', 'Scripts', 'python.exe'), ['-I', join(HERE, 'pack_gate.py'), zone, '--browser-only', '--out', join(tmpdir(), 'tw-smoke-zone')],
      { cwd: MAPS, env: { ...process.env, BASE: base.replace(/\/$/, ''), WORKERS: '1' } });
    report('gate browser check on ' + zone, z.code === 0, z.code === 0 ? '' : tail(z.out));
  }
  await browserChecks(base);
  if (!ONLY) {
    const r = await runChild('real nyc start', process.execPath, [join(HERE, 't3225-real-load.mjs'), base.replace(/\/?$/, '/'), 'nyc'],
      { cwd: MAPS, env: { ...process.env, T3225_UNTIL: 'drawn', SHOTS: '0', T3225_OUT: 'smoke' } });
    report('real nyc start', r.code === 0, r.code === 0 ? '' : tail(r.out));
  }
} catch (e) {
  report('smoke check ran', false, e.message.replace(/\r?\n\s*/g, ' | '));
} finally {
  if (vite) vite.child.kill();
}
const failed = results.filter((ok) => !ok).length;
console.log(failed ? `SMOKE FAILED: ${failed} of ${results.length} checks, ${secs()}` : `SMOKE PASSED: ${results.length} checks, ${secs()}`);
process.exit(failed ? 1 : 0);
