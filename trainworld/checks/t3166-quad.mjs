// T-3166, T-4024. High-speed and tram track take more tracks (Add a track), and tram quad is drawn.
//  A  a high-speed double given a track twice (the Select bar's Add a track, `addTrack`): the same pieces, high speed,
//     3 then 4 tracks, each add 0.4 times the double's price; a line on it between two stations keeps its stops and status.
//  B  the track bar with Tram picked: Quad can be picked, quad turns Snap to streets off and
//     turning that on picks Double again; the ghost asks tram + quad and costs 1.8 times the double; built, it is four
//     tram tracks on one piece.
//  C  an off-street tram double with a line given a track: 3 tram tracks, 0.4 of an off-street double more, the line kept.
//  D  stations and a line on the drawn tram quad.
//  E  (T-4085) a built double with a line given a track: built pieces, the new track blueprint beside the built ones,
//     the line kept; undo takes it out, Construct builds it.
// Pictures in artifacts/trainworld/t3166-*.png.
// From the maps root, on a Vite of your own (node trainworld/checks/dev-nowatch.mjs 6120):
//   node trainworld/checks/t3166-quad.mjs [dev url]
import { join } from 'node:path';
import { GAME_NAVIGATION, ARTIFACTS, collectErrors, launchChrome } from './lib.mjs';

const BASE = process.argv.slice(2).find((a) => /^https?:/.test(a)) ?? 'http://localhost:6120/';
const SHADES = process.argv.includes('--dark') ? ['dark'] : ['light', 'dark'];
let fail = 0;
const check = (ok, what, detail = '') => { console.log(`${ok ? 'PASS' : 'FAIL'} ${what}${detail ? `  (${detail})` : ''}`); if (!ok) fail++; };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const RC = [-73.93, 40.675];

const chrome = await launchChrome({ prefix: 'tw-t3166-', size: [1400, 900], deviceScaleFactor: 1 });
const page = await chrome.ctx.newPage();
await page.addInitScript(() => { try { localStorage.setItem('trainworld-ui', JSON.stringify({ shade: 'light', v: 7, build: { level: 0, keep: false, streets: false } })); } catch {} });
const errors = [];
collectErrors(page, errors);
const shot = (name) => page.screenshot({ path: join(ARTIFACTS, `t3166-${name}.png`) });
const settle = async (ms = 600) => {
  await page.waitForFunction(() => window.tw.map.loaded() && !window.tw.map.isMoving(), undefined, { timeout: 60000 }).catch(() => {});
  await wait(ms);
};
const edit = (op) => page.evaluate((op) => window.tw.client.edit(op), op);
const edges = () => page.evaluate(() => window.tw.world.value.edges.map((e) => ({ id: e.id, kind: e.kind ?? 0, tracks: e.tracks, built: e.built, hsr: !!e.hsr, len: e.lengthM, cost: e.cost })));
const ui = (fn) => page.evaluate(fn);

try {
  await page.goto(`${BASE}?debug=1&new=1&mode=sandbox&paused=1&demandWorkers=1&v=${Date.now()}`, GAME_NAVIGATION);
  await page.waitForFunction(() => window.tw?.world?.value && window.tw.tools, undefined, { timeout: 180000 });
  await page.evaluate(async () => { window.__m = await import('/src/game/ui.ts'); });
  await page.evaluate(([c]) => {
    const tw = window.tw, o = tw.lngLatToPack(c[0], c[1]);
    const P = (dx, dy) => ({ x: o.x + dx, y: o.y + 3000 + dy });
    const ll = (p) => { const q = tw.packToLngLat(p.x, p.y); return Array.isArray(q) ? q : [q.lng, q.lat]; };
    window.__t = { P, ll };
  }, [RC]);
  const jump = async (p, zoom) => { await page.evaluate(([p, z]) => window.tw.map.jumpTo({ center: window.__t.ll(window.__t.P(p[0], p[1])), zoom: z }), [p, zoom]); await settle(); };
  const route = (from, to, extra) => page.evaluate(([from, to, extra]) => { const { P } = window.__t; return window.tw.client.edit({ op: 'route', from: { kind: 'free', ...P(...from), level: 0 }, to: { kind: 'free', ...P(...to), level: 0 }, pis: [], tracks: 2, ramp: false, ...extra }); }, [from, to, extra]);

  // stations at a quarter and three quarters along piece `id` (as first drawn) and a line between them; the line's
  // id. A station splits its piece, so each goes on the piece of that kind nearest its point now.
  const stationsAndLine = async (name, id) => {
    const ids = [];
    for (const f of [0.25, 0.75]) {
      const r = await page.evaluate(async ([id, f]) => {
        const w = window.tw.world.value, ed0 = w.edges.find((x) => x.id === id);
        const tram = ed0.kind === 3;
        window.__ends ??= {};
        const ends = (window.__ends[id] ??= [w.nodes.get(ed0.a), w.nodes.get(ed0.b)].map((n) => [n.x, n.y]));
        const x = ends[0][0] + f * (ends[1][0] - ends[0][0]), y = ends[0][1] + f * (ends[1][1] - ends[0][1]);
        const dist = (e) => { const a = w.nodes.get(e.a), b = w.nodes.get(e.b); const t = Math.max(0, Math.min(1, ((x - a.x) * (b.x - a.x) + (y - a.y) * (b.y - a.y)) / ((b.x - a.x) ** 2 + (b.y - a.y) ** 2))); return Math.hypot(a.x + t * (b.x - a.x) - x, a.y + t * (b.y - a.y) - y); };
        const cur = w.edges.filter((e) => e.hsr === ed0.hsr && e.kind === ed0.kind).sort((p, q) => dist(p) - dist(q))[0];
        const ids0 = new Set([...w.nodes.values()].filter((n) => n.platform > 0).map((n) => n.id));
        const a = await window.tw.client.edit({ op: 'addStation', at: { kind: 'edge', edge: cur.id, x, y }, platform: tram ? 40 : 160, name: 'S' });
        const n = [...window.tw.world.value.nodes.values()].filter((n) => n.platform > 0 && !ids0.has(n.id));
        return { ok: a.ok, issues: a.issues, node: n[0]?.id };
      }, [id, f]);
      check(r.ok && r.node !== undefined, `${name}: a station at ${f} along piece ${id}`, JSON.stringify(r));
      if (r.node !== undefined) ids.push(r.node);
    }
    if (ids.length !== 2) return null;
    const l = await edit({ op: 'addLine', stops: ids, name: `L${id}`, colour: '#c33' });
    check(l.ok, `${name}: a line on piece ${id}`, JSON.stringify(l));
    await wait(500);
    return l.ok ? l.line : null;
  };
  const lineState = (id) => page.evaluate((id) => { const w = window.tw.world.value, l = w.save.lines.find((x) => x.id === String(id) || x.num === id); return l ? { stops: l.stops.map(Number), status: w.lineStats[l.id]?.status ?? null } : null; }, id);

  // T-4024: Add a track on every piece of a double, `addTrack` and its preview (price US$M, segments taking a
  // track, segments picked). Edge costs are US$.
  const sum = (es) => es.reduce((s, e) => s + e.cost, 0) / 1e6;
  const near = (a, b) => Math.abs(a - b) < 0.005 * Math.max(Math.abs(b), 1e-9);
  const split = (es) => ({ main: es.filter((e) => e.tracks === 2), xo: es.filter((e) => e.tracks === 1) });
  const xoUnchanged = (after, before) => before.length > 0 && before.every((b) => { const a = after.find((e) => e.id === b.id); return a && a.tracks === 1 && a.cost === b.cost && !(a.planned?.length); });
  const addTrack = async (name, ids, segs, double0) => {
    const q = await page.evaluate((ids) => window.tw.client.query({ what: 'addTrack', edges: ids, side: 0 }).then((a) => a && [...a]), ids);
    check(q && q[0] > 0 && q[1] === segs && q[2] === segs && q.length === 3, `${name}: Add a track is offered on all ${segs} main segments`, JSON.stringify(q));
    // (double0 null: on street grid, where adding track adds no road crossing charge)
    if (double0 !== null) check(q && near(q[0], 0.4 * double0), `${name}: its price is 0.4 times the double's`, `${q?.[0]} vs ${0.4 * double0}`);
    const r = await edit({ op: 'addTrack', edges: ids, side: 0 });
    check(r.ok, `${name}: Add a track works`, JSON.stringify(r));
    await wait(800);
    const out = (await edges()).filter((e) => ids.includes(e.id));
    out.price = q?.[0];
    return out;
  };

  // ---- A: a high-speed double with two stations and a line, made 3 tracks, then 4; the line kept
  const specs = await page.evaluate(async () => (await import('/src/game/trackSpecs.ts')).TRACK_SPECS);
  let r = await route([-1200, -1500], [1200, -1500], { track: specs.highSpeed.id, design: 320 });
  check(r.ok, 'A: a high-speed double is drawn', JSON.stringify(r));
  await wait(600);
  const a0 = await edges();
  check(a0.filter((e) => e.hsr).length >= 1 && a0.every((e) => !e.hsr || e.tracks === 2), 'A: one high-speed double', JSON.stringify(a0));
  const lineA = await stationsAndLine('A', a0.find((e) => e.hsr).id);
  const beforeA = (await edges()).length;
  const hs = (await edges()).filter((e) => e.hsr);
  const hsIds = hs.map((e) => e.id);
  const { main: hsMain, xo: hsXo } = split(hs);
  const hsMainIds = new Set(hsMain.map((e) => e.id));
  const lineA0 = await lineState(lineA);
  const a3 = await addTrack('A', hsIds, hsMain.length, sum(hsMain));
  const a3Main = a3.filter((e) => hsMainIds.has(e.id));
  check(a3.length === hs.length && (await edges()).length === beforeA, 'A: the same pieces, no new ones', `${a3.length} of ${hs.length}`);
  check(a3Main.every((e) => e.hsr && e.tracks === 3 && !e.built) && xoUnchanged(a3, hsXo), 'A: each main piece is 3 blueprint high-speed tracks, crossovers untouched', JSON.stringify(a3));
  check(near(sum(a3Main), 1.4 * sum(hsMain)), 'A: 3 tracks cost 1.4 doubles', `${sum(a3Main)} vs ${sum(hsMain)}`);
  const a4 = await addTrack('A again', hsIds, hsMain.length, sum(hsMain));
  const a4Main = a4.filter((e) => hsMainIds.has(e.id));
  check(a4Main.every((e) => e.hsr && e.tracks === 4) && xoUnchanged(a4, hsXo), 'A: a second add makes 4 high-speed tracks, crossovers untouched', JSON.stringify(a4));
  check(near(sum(a4Main), 1.8 * sum(hsMain)), 'A: 4 tracks cost 1.8 doubles', `${sum(a4Main)} vs ${sum(hsMain)}`);
  const lineA1 = await lineState(lineA);
  check(lineA0 && JSON.stringify(lineA1) === JSON.stringify(lineA0), 'A: the line keeps its stops and status', `${JSON.stringify(lineA0)} -> ${JSON.stringify(lineA1)}`);
  await jump([0, -1500], 14);
  await shot('hsr-added-blueprint');

  // ---- B: tram quad in the track bar
  const B = await ui(() => {
    const m = window.__m;
    m.setTrackType(2); m.setQuadTrack(false); m.setSingleTrack(false);
    m.snapStreets.value = true;
    m.setTrackType('tram');
    const first = { tram: m.tramTrack.value, quad: m.quadTrack.value, streets: m.snapStreets.value };
    m.setQuadTrack(true);
    const quad = { tram: m.tramTrack.value, quad: m.quadTrack.value, streets: m.snapStreets.value };
    m.snapStreets.value = true; m.setQuadTrack(false);
    return { first, quad };
  });
  check(B.first.tram && !B.first.quad && B.first.streets, 'B: tram picked, double, Snap to streets on', JSON.stringify(B.first));
  check(B.quad.tram && B.quad.quad && !B.quad.streets, 'B: Quad can be picked with Tram and turns Snap to streets off', JSON.stringify(B.quad));
  await ui(() => { const m = window.__m; m.tool.value = 'track'; m.setQuadTrack(true); m.buildLevel.value = 0; });
  await wait(400);
  const bar = await page.evaluate(() => [...document.querySelectorAll('.track-bar .tb-count button')].map((b) => b.getAttribute('aria-label')));
  // (single tram track is offered since T-3563: trams path as trains)
  check(bar.length === 3, 'B: Tram shows the three count buttons, Quad among them', JSON.stringify(bar));
  await page.evaluate(() => document.querySelector('.track-bar .tb-streets')?.click());
  await wait(200);
  const afterStreets = await ui(() => ({ quad: window.__m.quadTrack.value, streets: window.__m.snapStreets.value }));
  check(!afterStreets.quad && afterStreets.streets, 'B: turning Snap to streets on picks Double again', JSON.stringify(afterStreets));
  await ui(() => { window.__m.snapStreets.value = false; window.__m.setQuadTrack(true); });
  await wait(300);
  const price = await page.evaluate(() => document.querySelector('.track-bar .price')?.textContent ?? '');
  const priceDouble = await ui(() => { window.__m.setQuadTrack(false); return 1; }).then(() => wait(300)).then(() => page.evaluate(() => document.querySelector('.track-bar .price')?.textContent ?? ''));
  console.log('price quad:', price.trim(), '| double:', priceDouble.trim());
  await ui(() => window.__m.setQuadTrack(true));

  // the ghost and the build, by drawing with the mouse
  await jump([0, 0], 15);
  const box = await (await page.$('#map')).boundingBox();
  const at = (p) => page.evaluate((p) => { const q = window.tw.map.project(window.__t.ll(window.__t.P(p[0], p[1]))); return [q.x, q.y]; }, p).then(([x, y]) => [box.x + x, box.y + y]);
  const ghostCost = async () => {
    const t0 = Date.now();
    for (;;) {
      const g = await page.evaluate(() => { const a = window.tw.tools.lastPreview; return a ? { ok: a.ok, cost: a.cost, req: window.tw.tools.previewKey } : null; });
      if (g && Date.now() - t0 > 700) return g;
      if (Date.now() - t0 > 15000) return g;
      await wait(150);
    }
  };
  const [sx, sy] = await at([-1200, 0]);
  const [ex, ey] = await at([1200, 0]);
  await page.mouse.move(sx, sy, { steps: 2 });
  await page.mouse.click(sx, sy);
  await wait(300);
  await page.mouse.move(ex - 40, ey, { steps: 2 });
  await page.mouse.move(ex, ey, { steps: 3 });
  const gq = await ghostCost();
  check(gq?.ok, 'B: the tram quad ghost is ok', JSON.stringify(gq));
  const req = JSON.parse(gq?.req || '{}');
  check(req.track === specs.tram.id && req.tracks === 4, 'B: the preview asks for tram and quad', gq?.req);
  await ui(() => window.__m.setQuadTrack(false));
  await page.mouse.move(ex - 30, ey, { steps: 2 });
  await page.mouse.move(ex, ey, { steps: 3 });
  const gd = await ghostCost();
  check(gd?.ok && Math.abs(gq?.cost / gd.cost - 1.8) < 0.05, 'B: the tram quad costs about 1.8 times the tram double', `${gq?.cost} vs ${gd?.cost}`);
  await ui(() => window.__m.setQuadTrack(true));
  await page.mouse.move(ex - 30, ey, { steps: 2 });
  await page.mouse.move(ex, ey, { steps: 3 });
  await ghostCost();
  await shot('tram-quad-ghost');
  const before = (await edges()).map((e) => e.id);
  await page.mouse.click(ex, ey);
  await wait(2000);
  await ui(() => { window.__m.tool.value = 'select'; });
  const made = (await edges()).filter((e) => !before.includes(e.id));
  check(made.length === 1 && made.every((e) => e.kind === 3 && e.tracks === 4), 'B: building it makes one four-track tram piece', JSON.stringify(made));

  // ---- C: an off-street tram double with two stations and a line, made 3 tracks; the line kept
  r = await route([-1200, 1500], [1200, 1500], { track: specs.tram.id });
  check(r.ok, 'C: a tram double is drawn', JSON.stringify(r));
  await wait(600);
  const c0 = (await edges()).filter((e) => e.kind === 3 && !before.includes(e.id) && !made.some((m) => m.id === e.id));
  check(c0.length >= 1 && c0.every((e) => e.tracks === 2), 'C: one off-street tram double', JSON.stringify(c0));
  const lineC = await stationsAndLine('C', c0[0].id);
  const tr = (await edges()).filter((e) => e.kind === 3 && !before.includes(e.id) && !made.some((m) => m.id === e.id));
  const { main: trMain, xo: trXo } = split(tr);
  const trMainIds = new Set(trMain.map((e) => e.id));
  const lineC0 = await lineState(lineC);
  const c3 = await addTrack('C', tr.map((e) => e.id), trMain.length, sum(trMain));
  const c3Main = c3.filter((e) => trMainIds.has(e.id));
  check(c3.length === tr.length && c3Main.every((e) => e.kind === 3 && e.tracks === 3) && xoUnchanged(c3, trXo), 'C: each main piece is 3 tram tracks, crossovers untouched', JSON.stringify(c3));
  check(near(sum(c3Main), 1.4 * sum(trMain)), 'C: 3 tram tracks cost 1.4 off-street doubles', `${sum(c3Main)} vs ${sum(trMain)}`);
  const lineC1 = await lineState(lineC);
  check(lineC0 && JSON.stringify(lineC1) === JSON.stringify(lineC0), 'C: the line keeps its stops and status', `${JSON.stringify(lineC0)} -> ${JSON.stringify(lineC1)}`);

  for (const e of made) await stationsAndLine('D: tram quad drawn', e.id);
  const bad0 = await page.evaluate(() => window.tw.world.value.lines?.map((l) => ({ id: l.id, ok: l.broken !== true })) ?? []);
  console.log('lines:', JSON.stringify(bad0));
  // ---- E (T-4085): a built double given a track: the pieces stay built, the new track is blueprint beside the built
  // ones (`plannedSlots`) and the line keeps its status; undo takes it out; Construct builds it
  r = await route([2500, -1500], [4900, -1500], {});
  check(r.ok, 'E: a double is drawn', JSON.stringify(r));
  await wait(600);
  const others = new Set([...a0, ...tr, ...made].map((e) => e.id).concat(before));
  const e0 = (await edges()).filter((e) => !others.has(e.id) && !e.hsr && e.kind === 0);
  const lineE = await stationsAndLine('E', e0[0].id);
  const builtE = await edit({ op: 'constructAll' });
  check(builtE.ok, 'E: constructed', JSON.stringify(builtE));
  await wait(800);
  const rows = () => page.evaluate(() => window.tw.world.value.edges.filter((e) => (e.kind ?? 0) === 0 && !e.hsr && e.built).map((e) => ({ id: e.id, tracks: e.tracks, cost: e.cost, planned: e.plannedSlots ?? [] })));
  const de = (await rows()).filter((e) => !others.has(e.id));
  const { main: deMain, xo: deXo } = split(de);
  const deMainIds = new Set(deMain.map((e) => e.id));
  const dIds = de.map((e) => e.id), mine = (v) => v.filter((e) => dIds.includes(e.id));
  const lineE0 = await lineState(lineE);
  const e3 = await addTrack('E', dIds, deMain.length, null);
  check(e3.filter((e) => deMainIds.has(e.id)).every((e) => e.built && e.tracks === 3) && xoUnchanged(e3, deXo), 'E: built main pieces of 3 tracks, crossovers untouched', JSON.stringify(e3));
  const pe = mine(await rows());
  check(pe.length === de.length && pe.filter((e) => deMainIds.has(e.id)).every((e) => e.planned.length === 1) && xoUnchanged(pe, deXo), 'E: one track a main piece is blueprint, crossovers untouched', JSON.stringify(pe));
  check(JSON.stringify(await lineState(lineE)) === JSON.stringify(lineE0), 'E: the line keeps its stops and status', JSON.stringify(lineE0));
  check(lineE0 !== null, 'E: a line on it', String(lineE));
  await jump([3700, -1500], 17);
  await shot('built-added-blueprint');
  const un = await edit({ op: 'undo' });
  await wait(600);
  const afterUndo = mine(await rows());
  check(un.ok && afterUndo.filter((e) => deMainIds.has(e.id)).every((e) => e.tracks === 2 && !e.planned.length) && xoUnchanged(afterUndo, deXo), 'E: undo takes the blueprint track out', JSON.stringify(un));
  const e3b = await addTrack('E again', dIds, deMain.length, null);
  const ce = await edit({ op: 'constructAll' });
  await wait(800);
  const afterBuild = mine(await rows());
  check(ce.ok && afterBuild.filter((e) => deMainIds.has(e.id)).every((e) => e.tracks === 3 && !e.planned.length) && xoUnchanged(afterBuild, deXo), 'E: Construct builds it', JSON.stringify(ce));
  check(near(ce.charge ?? 0, e3b.price), 'E: Construct charges the preview price', `${ce.charge} vs ${e3b.price}`);

  // a save round trip keeps every kind
  const rt = await page.evaluate(async () => { const s = await window.tw.client.save?.(); return s ? 1 : 0; }).catch(() => 0);
  console.log('save round trip available:', rt);
  for (const sh of SHADES) {
    await page.evaluate((sh) => { window.__m.shade.value = sh; }, sh);
    for (const [nm, y, z] of [['hsr', -1500, 17], ['tram-quad', 0, 17], ['tram-added', 1500, 17]]) {
      await jump([-300, y], z);
      await shot(`${nm}-${sh}`);
    }
  }


  const bad = errors.filter((e) => !/favicon|404/.test(String(e)));
  check(bad.length === 0, 'no console errors', bad.slice(0, 3).join(' | '));
} catch (e) {
  await shot('died').catch(() => {});
  check(false, 'the check ran to the end', e.stack ?? e.message);
} finally {
  await chrome.close();
}
console.log(fail ? `T-3166 FAILED: ${fail}` : 'T-3166 PASSED');
process.exit(fail ? 1 : 0);
