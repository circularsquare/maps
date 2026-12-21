// T-3137 C3: single track drawn off or onto double track takes the track the pointer is over. On a new game, a
// double main running east-west; zoomed in where it draws as two tracks, single track is drawn by the mouse:
//   A off the upper (north) track heading north, B off the lower track heading north (across the upper),
//   C onto the lower track from the south, D onto the upper track from the south (across the lower).
// The mouse pick must reach the preview, whose dot, ghost and built rail agree.
// From the maps root, on a Vite of your own (node trainworld/checks/dev-nowatch.mjs 6197):
//   node trainworld/checks/t3137-single-join.mjs [dev url]
// About 2 minutes.
import { join } from 'node:path';
import { GAME_NAVIGATION, SHOTS, collectErrors, launchChrome } from './lib.mjs';

const BASE = process.argv.slice(2).find((a) => /^https?:/.test(a)) ?? 'http://localhost:6197/';
let fail = 0;
const check = (ok, what, detail = '') => { console.log(`${ok ? 'PASS' : 'FAIL'} ${what}${detail ? `  (${detail})` : ''}`); if (!ok) fail++; };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const RC = [-73.93, 40.675];
const NEAR = 18, FAR = 16;

const chrome = await launchChrome({ prefix: 'tw-t3137j-', size: [1400, 900], deviceScaleFactor: 1 });
const page = await chrome.ctx.newPage();
await page.addInitScript(() => { try { localStorage.setItem('trainworld-ui', JSON.stringify({ shade: 'light', v: 7, build: { level: 0, keep: false } })); } catch {} });
const errors = [];
collectErrors(page, errors);
const shot = (name) => page.screenshot({ path: join(SHOTS, `t3137-join-${name}.png`) });
const settle = async (ms = 600) => {
  await page.waitForFunction(() => window.tw.map.loaded() && !window.tw.map.isMoving(), undefined, { timeout: 60000 }).catch(() => {});
  await wait(ms);
};

try {
  await page.goto(`${BASE}?debug=1&new=1&mode=sandbox&paused=1&demandWorkers=1&v=${Date.now()}`, GAME_NAVIGATION);
  await page.waitForFunction(() => window.tw?.world?.value && window.tw.tools, undefined, { timeout: 180000 });

  // helpers in the page: pack points near RC, the main's signed offset of a local point in metres (+ is up on screen)
  await page.evaluate(([c]) => {
    const tw = window.tw, o = tw.lngLatToPack(c[0], c[1]);
    const P = (dx, dy) => ({ x: o.x + dx, y: o.y + 3000 + dy });
    const ll = (p) => { const q = tw.packToLngLat(p.x, p.y); return Array.isArray(q) ? q : [q.lng, q.lat]; };
    const mainIds = () => tw.world.value.edges.filter((e) => e.tracks === 2).map((e) => e.id);
    // local units per metre where (lx, ly) is
    const perM = (lx, ly) => { const [lng, lat] = tw.toLngLat(lx, ly); const [x2, y2] = tw.toLocal(lng, lat + 10 / 111320); return Math.hypot(x2 - lx, y2 - ly) / 10; };
    const offM = (lx, ly) => {
      let best = null;
      for (const id of mainIds()) {
        const pts = tw.renderer.net.edgePts.get(id);
        if (!pts) continue;
        for (let k = 0; k + 5 < pts.length; k += 3) {
          const ux = pts[k + 3] - pts[k], uy = pts[k + 4] - pts[k + 1], l2 = ux * ux + uy * uy;
          if (!(l2 > 0)) continue;
          const f = Math.max(0, Math.min(1, ((lx - pts[k]) * ux + (ly - pts[k + 1]) * uy) / l2));
          const fx = pts[k] + ux * f, fy = pts[k + 1] + uy * f, d = Math.hypot(lx - fx, ly - fy);
          if (!best || d < best.d) best = { d, fx, fy };
        }
      }
      if (!best) return NaN;
      const a = tw.map.project(tw.toLngLat(best.fx, best.fy)), b = tw.map.project(tw.toLngLat(lx, ly));
      return (b.y < a.y ? 1 : -1) * best.d / perM(lx, ly);
    };
    // the requests the drawing tool asks previews for
    const asked = [];
    const preview = tw.client.preview.bind(tw.client);
    tw.client.preview = (req, cb) => { asked.push(req); return preview(req, cb); };
    window.__j = { P, ll, offM, asked, perM };
  }, [RC]);

  // the double main, west to east
  await page.evaluate(async () => {
    const { P } = window.__j, cl = window.tw.client;
    await cl.edit({ op: 'route', from: { kind: 'free', ...P(-3000, 0), level: 0 }, to: { kind: 'free', ...P(3000, 0), level: 0 }, pis: [], tracks: 2 });
  });
  await wait(800);
  await page.evaluate(async () => {
    const ui = await import('/src/game/ui.ts');
    ui.tool.value = 'track'; ui.buildLevel.value = 0; ui.keepPlacing.value = false; ui.quadTrack.value = false;
    ui.setTrackType(2); ui.setSingleTrack(true); ui.designSpeed.value = 60;
  });
  const box = await (await page.$('#map')).boundingBox();
  const jump = async (p, zoom) => { await page.evaluate(([p, z]) => window.tw.map.jumpTo({ center: window.__j.ll(window.__j.P(p[0], p[1])), zoom: z }), [p, zoom]); await settle(); };
  // the screen point of pack offset p, page px
  const at = (p) => page.evaluate((p) => { const q = window.tw.map.project(window.__j.ll(window.__j.P(p[0], p[1]))); return [q.x, q.y]; }, p).then(([x, y]) => [box.x + x, box.y + y]);
  const hover = () => page.evaluate(() => window.tw.tools.hover?.pick);
  const checkGhost = async (name, pick, side, end) => {
    const slot = side > 0 ? 0 : 1;
    check(pick?.slot === slot, `${name}: the pointer picked slot ${slot}`, JSON.stringify(pick));
    await page.waitForFunction(end => window.tw.tools.lastPreview?.dots?.some((v, i) => i % 3 === 2 && v === end), end, { timeout: 15000 });
    const g = await page.evaluate(end => {
      const { offM, asked } = window.__j;
      const a = window.tw.tools.lastPreview, s = window.tw.renderer.previewSrc;
      const i = end ? (s.count - 1) * 4 + 2 : 0;
      const dots = [];
      for (let k = 0; k < a.dots.length; k += 3) {
        if (a.dots[k + 2] === end) dots.push(offM(a.dots[k], a.dots[k + 1]));
      }
      return { ok: a.ok, pick: asked.at(-1)?.pick, dots, drawn: offM(s.seg[i], s.seg[i + 1]) };
    }, end);
    const req = g.pick?.[end];
    check(g.ok && req?.slot === slot && req.piece === pick?.piece && req.s === pick?.s && g.pick[1 - end] === null,
      `${name}: preview uses the mouse pick at end ${end}`, JSON.stringify(g.pick));
    check(g.dots.length === 1 && near2(g.dots[0], side) && near2(g.drawn, side),
      `${name}: dot and ghost meet the picked rail`, JSON.stringify(g));
  };
  const built = (before) => page.evaluate(async (before) => {
    const tw = window.tw, { offM } = window.__j;
    const t0 = Date.now();
    for (;;) {
      const w = tw.world.value, n = tw.renderer.net;
      const mains = new Set(w.edges.filter((e) => e.tracks === 2).flatMap((e) => [e.a, e.b]));
      const e = w.edges.find((x) => x.tracks === 1 && !before.includes(x.id) && (mains.has(x.a) || mains.has(x.b)));
      const tr = n?.track;
      if (e && tr) {
        const node = w.nodes.get(mains.has(e.a) ? e.a : e.b);
        const [nx, ny] = tw.toLocal(node.lng, node.lat);
        let best = null;
        for (let i = 0; i < tr.count; i++) {
          if (tr.edge[i] !== e.id) continue;
          for (const k of [0, 2]) {
            const x = tr.seg[i * 4 + k], y = tr.seg[i * 4 + k + 1], d = Math.hypot(x - nx, y - ny);
            if (!best || d < best.d) best = { d, x, y };
          }
        }
        if (best) {
          const end = mains.has(e.a) ? 0 : 1;
          return { id: e.id, join: end === 0 ? (e.join ?? 0) & 3 : (e.join ?? 0) >> 2, drawn: offM(best.x, best.y) };
        }
      }
      if (Date.now() - t0 > 15000) return null;
      await new Promise((r) => setTimeout(r, 150));
    }
  }, before);
  const singles = () => page.evaluate(() => window.tw.world.value.edges.filter((e) => e.tracks === 1).map((e) => e.id));
  const near2 = (v, sign) => Math.abs(v - 2 * sign) < 0.35;

  // ---- branching: A off the upper track, B off the lower track, both heading north
  const branch = async (name, p, side, to) => {
    const before = await singles();
    await jump(p, NEAR);
    const [x, y] = await at(p);
    await page.mouse.move(x - 30, y - 4 * side, { steps: 2 });
    await page.mouse.move(x, y - 4 * side, { steps: 2 });
    await wait(300);
    const h = await hover();
    await page.mouse.click(x, y - 4 * side);
    await wait(400);
    await jump(p, FAR);
    const [ex, ey] = await at(to);
    await page.mouse.move(ex - 20, ey, { steps: 2 });
    await page.mouse.move(ex, ey, { steps: 2 });
    await checkGhost(name, h, side, 0);
    await shot(`${name}-ghost`);
    await page.mouse.click(ex, ey);
    const b = await built(before);
    check(b?.join && near2(b.drawn, side), `${name}: built, joined to that track and drawn from it`, JSON.stringify(b));
    await jump(p, NEAR);
    await shot(`${name}-built`);
  };
  // ---- merging: C onto the lower track, D onto the upper track, both from the south
  const merge = async (name, from, p, side) => {
    const before = await singles();
    await jump(from, FAR);
    const [sx, sy] = await at(from);
    await page.mouse.move(sx, sy, { steps: 2 });
    await page.mouse.click(sx, sy);
    await wait(400);
    await jump(p, NEAR);
    const [x, y] = await at(p);
    await page.mouse.move(x - 30, y - 4 * side, { steps: 2 });
    await page.mouse.move(x, y - 4 * side, { steps: 2 });
    await wait(300);
    const h = await hover();
    await checkGhost(name, h, side, 1);
    await shot(`${name}-ghost`);
    await page.mouse.click(x, y - 4 * side);
    const b = await built(before);
    check(b?.join && near2(b.drawn, side), `${name}: built, joined to that track and drawn onto it`, JSON.stringify(b));
    await shot(`${name}-built`);
  };

  await branch('A-upper', [-900, 0], 1, [-600, 250]);
  await branch('B-lower', [-1000, 0], -1, [-1300, 250]);
  await merge('C-lower', [700, -250], [900, 0], -1);
  await merge('D-upper', [1300, -250], [1000, 0], 1);

  const bad = errors.filter((e) => !/favicon|404/.test(String(e)));
  check(bad.length === 0, 'no console errors', bad.slice(0, 3).join(' | '));
} catch (e) {
  await shot('died').catch(() => {});
  check(false, 'the check ran to the end', e.stack ?? e.message);
} finally {
  await chrome.close();
}
console.log(fail ? `T-3137 C3 FAILED: ${fail}` : 'T-3137 C3 PASSED');
process.exit(fail ? 1 : 0);
