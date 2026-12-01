// T-4142: frames stay >= 30 fps while drawing track during a trip calculation on Asia.
// Before: unpaced 100%-duty clock-worker previews + per-mousemove synchronous drawGhost()/place()
// collapsed Asia calculating-trips frame rate from ~55 fps to 3-18 fps.
// From the maps root, on a Vite of your own (node trainworld/checks/dev-nowatch.mjs 6130):
//   node trainworld/checks/t4142-calc-frames.mjs [dev url]
import { join } from 'node:path';
import { ARTIFACTS } from './lib.mjs';
import { openGame } from './lib/play.mjs';

const BASE = process.argv.slice(2).find((a) => /^https?:/.test(a)) ?? 'http://localhost:6130/';
const SAVE = process.env.SAVE ?? join(ARTIFACTS, 'perfbench', 'saves', 'asianita-day568.save');

let fail = 0;
const check = (ok, what, detail = '') => { console.log(`${ok ? 'PASS' : 'FAIL'} ${what}${detail ? `  (${detail})` : ''}`); if (!ok) fail++; };

async function sweep(page, fromPt, toPt, durationMs = 2500) {
  await page.evaluate(() => {
    const tw = window.tw;
    const st = { frames: [], previews: 0, ghostDraws: 0, places: 0, lags: [], updating: 0, samples: 0, done: false };
    window.__t4142 = st;
    const origShow = tw.tools.showPreview.bind(tw.tools);
    const origDraw = tw.tools.drawGhost.bind(tw.tools);
    const origPlace = tw.tools.place.bind(tw.tools);
    st.restore = () => {
      tw.tools.showPreview = origShow;
      tw.tools.drawGhost = origDraw;
      tw.tools.place = origPlace;
    };
    tw.tools.showPreview = (...a) => { st.previews++; return origShow(...a); };
    tw.tools.drawGhost = (...a) => { st.ghostDraws++; return origDraw(...a); };
    tw.tools.place = (...a) => { st.places++; return origPlace(...a); };
    const tick = (t) => {
      if (st.done) return;
      st.frames.push(t);
      st.samples++;
      if (window.__demandUpdating?.peek?.()) st.updating++;
      const p = tw.tools.pointer, pv = tw.tools.bent?.a ?? tw.tools.lastPreview;
      if (tw.tools.start && p && pv?.pts?.length >= 6) {
        const pts = pv.pts;
        let best = Infinity;
        for (let k = 0; k + 2 < pts.length; k += 3) {
          const [sx, sy] = tw.tools.screen(pts[k], pts[k + 1]);
          const d = Math.hypot(sx - p.px, sy - p.py);
          if (d < best) best = d;
        }
        if (Number.isFinite(best)) st.lags.push(best);
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });

  const cdp = await page.context().newCDPSession(page);
  const t0 = performance.now();
  let step = 0;
  while (true) {
    const elapsed = performance.now() - t0;
    const f = Math.min(1, elapsed / durationMs);
    const x = fromPt[0] + (toPt[0] - fromPt[0]) * f;
    const y = fromPt[1] + (toPt[1] - fromPt[1]) * f;
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
    if (f >= 1) break;
    step++;
    const wait = t0 + step * 16 - performance.now();
    if (wait > 1) await new Promise((r) => setTimeout(r, wait));
  }
  await cdp.detach();

  return await page.evaluate(() => {
    const st = window.__t4142;
    st.done = true;
    st.restore();
    const n = st.frames.length;
    const spanMs = n >= 2 ? st.frames[n - 1] - st.frames[0] : 0;
    const fps = spanMs > 0 ? ((n - 1) * 1000) / spanMs : 0;
    const lags = st.lags.slice().sort((a, b) => a - b);
    const pct = (arr, q) => arr.length ? arr[Math.min(arr.length - 1, Math.floor(arr.length * q))] : null;
    return {
      frames: n,
      fps: Number(fps.toFixed(1)),
      previews: st.previews,
      ghostDraws: st.ghostDraws,
      places: st.places,
      updatingPct: st.samples ? Math.round((100 * st.updating) / st.samples) : 0,
      lagP50: pct(lags, 0.5) !== null ? Number(pct(lags, 0.5).toFixed(1)) : null,
      lagP90: pct(lags, 0.9) !== null ? Number(pct(lags, 0.9).toFixed(1)) : null,
    };
  });
}

const g = await openGame({ url: BASE, save: SAVE, saveVia: 'post', paused: true, prefix: 'tw-t4142-' });
try {
  await g.page.evaluate(async () => {
    window.__demandUpdating = (await import('/src/game/demand.ts')).demandUpdating;
  });
  // Wait for trip calculation to be active, then dismiss the load card so the map is clear
  await g.page.waitForFunction(() => window.__demandUpdating?.peek?.() === true, undefined, { timeout: 60000 });
  await g.page.evaluate(async () => { (await import('/src/game/loading.ts')).dismissLoadingCard(); });

  // Find station node 71 (Ryogoku area, as in T-4136) or fall back to any station node
  const spot = await g.page.evaluate(() => {
    const w = window.tw.world.peek();
    const n = w.nodes.get(71) ?? [...w.nodes.values()].find((x) => x.platform > 0);
    return n ? { id: n.id, lng: n.lng, lat: n.lat } : null;
  });
  check(!!spot, 'found station node for sweep', spot ? `node ${spot.id}` : 'none');

  await g.act.camera([spot.lng, spot.lat], 14);
  await g.act.tool('track', { snap: { real: false, roads: false, beside: false } });

  const [stPt] = await g.toScreen([[spot.lng, spot.lat]]);
  const stPx = [Math.round(stPt.x), Math.round(stPt.y)];
  const freeStart = [Math.max(420, stPx[0] - 180), Math.max(160, stPx[1] - 120)];
  const sweepTo = [freeStart[0] + 400, freeStart[1] + 80];

  // 1. Control: pointer moving with no track started
  const ctrl = await sweep(g.page, freeStart, sweepTo);
  console.log('control (no track):', JSON.stringify(ctrl));

  // 2. Track started on open ground
  await g.page.mouse.move(freeStart[0], freeStart[1]);
  await g.page.mouse.click(freeStart[0], freeStart[1]);
  await g.page.waitForFunction(() => !!window.tw.tools.start, undefined, { timeout: 10000 });
  const free = await sweep(g.page, [freeStart[0] + 40, freeStart[1] + 10], sweepTo);
  console.log('track started (free):', JSON.stringify(free));
  const freeSettled = await g.page.waitForFunction(() => {
    const t = window.tw.tools;
    return !!t.wantKey && t.wantKey === t.previewKey;
  }, undefined, { timeout: 5000 }).then(() => true, () => false);
  await g.act.key('Escape');

  // 3. Track started from station node
  await g.act.tool('track');
  await g.act.press([spot.lng, spot.lat]);
  await g.page.waitForFunction(() => !!window.tw.tools.start, undefined, { timeout: 10000 });
  const station = await sweep(g.page, [stPx[0] + 40, stPx[1] + 10], [stPx[0] + 400, stPx[1] + 90]);
  console.log('track started (station):', JSON.stringify(station));
  const stationSettled = await g.page.waitForFunction(() => {
    const t = window.tw.tools;
    return !!t.wantKey && t.wantKey === t.previewKey;
  }, undefined, { timeout: 5000 }).then(() => true, () => false);
  await g.act.key('Escape');

  check(free.updatingPct > 50 && station.updatingPct > 50, 'trips were calculating during sweeps', `free ${free.updatingPct}%, station ${station.updatingPct}%`);
  check(free.fps >= 30, 'free start >= 30 fps while calculating trips', `${free.fps} fps (control ${ctrl.fps} fps, ${free.previews} previews, ${free.ghostDraws} ghostDraws)`);
  check(station.fps >= 30, 'station start >= 30 fps while calculating trips', `${station.fps} fps (control ${ctrl.fps} fps, ${station.previews} previews, ${station.ghostDraws} ghostDraws)`);
  check(freeSettled && stationSettled, 'final checked preview settles after pointer stops', `free=${freeSettled}, station=${stationSettled}`);
  check(!g.errors.length, 'no console errors', g.errors.slice(0, 3).join(' | '));
} finally {
  await g.close();
}
console.log(fail ? `FAIL: ${fail}` : 'PASS: all');
process.exit(fail ? 1 : 0);
