// T-4153: the drawn network built from the clock worker's cache (map/network.ts `networkSteps`, the bands' kept orders and
// lines, the station buildings' kept layouts) against one built from scratch, after every edit of a random series on a
// real save: the worker's own code (`stateSteps` in workers/clockMain.ts) run in Node on the track model (WASM), with
// `?patch=check` on, which builds every network a second time from a new cache and compares the two byte for byte
// (T-1029, `checkNet`), and works the bands out whole beside the kept ones (T-2238, `setBandCheck`). Each seed first puts
// a station between the stops of a line on blueprint track (T-4281: its services owed until the follow-up's first step,
// which every state here takes first, as the worker's do). Between full
// states: builds dropped part way (an edit came between their pieces, as in the worker), rows states, undo and redo
// chains, and now and then a move of the draw anchor. Any check's error fails the run.
//   node trainworld/checks/t4153-net.mjs [seeds] [steps] [asia|nyc|<file.save>]   (from the maps root; 2 seeds of 12 steps
//     on asia, about 10 min; nyc about 2 min; a world save is laid as nyc's)
//   --traffic: the Traffic view's bands too (`trafficBands`), patched against whole
//   --self-test (asia: New York's real save has no track two lines share): the kept band orders are trusted however
//     their lines move, and a copy of the line sharing the most track must fail the check
//   --self-test=strokes (asia): a line's strokes are copied entry by entry whatever their band's knots, and a station
//     on shared track in the middle of the longest line (which moves the knots after it) must fail the check
//   --self-test=splice (asia): a line worked out again sweeps only its entries that changed, not those beside them its
//     change reaches, and the same station must fail the check
//   --self-test=speeds (asia): a line's train speeds are taken from the last build whatever lies in the way (a piece moved
//     or phases changed), and the same station must fail the check (stage 11)
//   --self-test=window (asia): a line worked out in a window keeps no hold boxes after it, which nothing drawn shows, and
//     the same station must fail the check of the lines' kept work (stage 9)
//   --self-test=stations: a station's numbers are kept unless its own node's row changed, and a copy of the line sharing
//     the most track (its stops then served by one more line) must fail the check
//   --self-test=<pass> (a patched pass with one input left out, each with its own edits: splits, legs, lined, facilities,
//     corridors, buildings, and st-lined, one input of the stations' dirty set; stage 10's inner (the stations a line
//     stopped at before its stops changed), pass-moved (the lines through a station that became a passing station),
//     pass-reads (what a passing station's way out read off the line's path) and tables (a slot's stroke base kept with
//     its samples when a line before it in drawing order changed its stroke count); stage 12's tables-drop (a slot written
//     in place by a build dropped part way, then undone, not marked to be compared again) and posted (the post takes a
//     samples' table written in place for the one it posted, as the same array); the check must fail. Not planted: the
//     dirty set's other inputs (the edges' ends, the removed edges, the nodes whose ways were sorted again, the splits,
//     the outside records), which cover one another or a station's own row, which carries its heading)
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { loadApp, REAL_SAVE, ARTIFACTS } from './lib.mjs';

const TRAFFIC = process.argv.includes('--traffic');
let lastNetMsg = null;
// (what a post transfers is detached, as in the worker: an array the worker keeps and posts by mistake shows up, T-4187)
globalThis.postMessage = (m, o) => {
  if (TRAFFIC && m?.kind === 'state' && m.state?.net) lastNetMsg = structuredClone(m.state.net);
  for (const b of o?.transfer ?? []) if (b instanceof ArrayBuffer && !b.detached && b.byteLength) b.transfer();
};
globalThis.self ??= globalThis;
globalThis.location ??= { search: '', hash: '', href: 'http://localhost/' };
globalThis.__TW_SAVE_LEVEL__ ??= 0;
const app = await loadApp("export * from '@app/src/workers/clockMain.ts'; export { cs, syncFrame } from '@app/src/workers/clockState.ts'; export { postCfg, posted, sender } from '@app/src/workers/clockPost.ts'; export { mapPatch } from '@app/src/workers/clockPatch.ts'; export { buildSnapshot } from '@app/src/workers/clockDemand.ts'; export { backPathOf } from '@app/src/map/runRows.ts'; export { setAnchor, makeAnchor, anchor } from '@app/src/map/geo.ts'; export { setBandCheck, bandSelfTest, spliceSelfTest, windowSelfTest, bandWork } from '@app/src/map/lineBands.ts'; export { trafficBands } from '@app/src/map/trafficBands.ts'; export { netWork, netSelfTest, stationSelfTest } from '@app/src/map/network.ts'; export { mergeNet, netIn, strokeSpans, backBaseOf } from '@app/src/map/networkEval.ts'; export { setFault } from '@app/src/map/selfTest.ts'; export { default as initSim, TrackApi } from '@app/src/wasm/track/sim.js';");
await app.initSim({ module_or_path: readFileSync(new URL('../app/src/wasm/track/sim_bg.wasm', import.meta.url)) });

const FAULTS = ['splits', 'legs', 'lined', 'facilities', 'corridors', 'buildings', 'st-lined', 'inner', 'pass-moved', 'pass-reads', 'tables', 'tables-drop', 'posted'];
const faultArg = process.argv.find((a) => a.startsWith('--self-test=') && FAULTS.includes(a.slice(12)))?.slice(12) ?? '';
const SELF = faultArg ? 'fault' : process.argv.includes('--self-test') ? 'orders' : process.argv.includes('--self-test=strokes') ? 'strokes' : process.argv.includes('--self-test=splice') ? 'splice' : process.argv.includes('--self-test=window') ? 'window' : process.argv.includes('--self-test=speeds') ? 'speeds' : process.argv.includes('--self-test=stations') ? 'stations' : '';
const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const SEEDS = Number(args[0] ?? 2), STEPS = Number(args[1] ?? 12), SAVE = args[2] ?? 'asia';
const raw = gunzipSync(readFileSync(SAVE === 'asia' ? ARTIFACTS + 't3600-asianita-1852.save' : SAVE.endsWith('.save') ? SAVE : REAL_SAVE));
const saveBytes = raw.subarray(8 + raw.readUInt32LE(4));
const errors = [];
console.error = (...a) => errors.push(a.join(' '));
app.postCfg.patchMode = 'check';
app.setBandCheck(true);
if (SELF === 'orders') app.bandSelfTest(true);
if (SELF === 'strokes') app.netSelfTest(true);
if (SELF === 'splice') app.spliceSelfTest(true);
if (SELF === 'window') app.windowSelfTest(true);
if (SELF === 'stations') app.stationSelfTest(true);
if (SELF === 'fault' && !process.env.NOFAULT) app.setFault(faultArg);
if (SELF === 'speeds' && !process.env.NOFAULT) app.setFault('speeds');

function rng(seed) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32);
}

/** the seed's track model */
let cur = null;
function load() {
  const api = (cur = new app.TrackApi(SAVE === 'asia' ? 139.7 : -73.985, SAVE === 'asia' ? 35.7 : 40.758, true));
  if (!api.load(saveBytes)) throw new Error('save did not load');
  api.set_unlimited(true);
  app.cs.api = api;
  app.cs.epoch = 8 * 3600;
  app.syncFrame();
  app.forget(true);
  const ni = api.nodes_info(), xs = [], ys = [];
  for (let i = 0; i < ni.length; i += 10) { xs.push(ni[i + 1]); ys.push(ni[i + 2]); }
  xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
  const [lng, lat] = app.cs.frame.toLonLat(xs[xs.length >> 1], ys[ys.length >> 1]);
  app.setAnchor(app.makeAnchor(Math.round(lng), Math.round(lat), app.anchor().version + 1));
  return api;
}
/** the worker's anchor message in check mode (clock.worker.ts "anchor"): laid exactly again at the new anchor */
function moveAnchor(dLng, dLat) {
  const a = app.anchor();
  app.setAnchor(app.makeAnchor(a.lng + dLng, a.lat + dLat, a.version + 1));
  app.mainState.shiftFrom = null;
  app.mainState.shiftWas = new Map();
  app.edgeDrawn.clear();
  app.lineDrawn.clear();
  app.posted.net = null;
  app.sender.forget();
}
/** the follow-up's first step (clockFollowUp.ts `settleOwed`): what edits answered from what they touch owe (a station
 * or delete that moves no running line's trains, T-4272) worked out and taken in, before any state reads the model */
function settle() {
  if (!cur.settle_owed()) return;
  app.forget();
  cur.take_service_moved();
  cur.take_settled_demand();
}
/** a full state's pieces; `stopAt`: dropped after that many, as when an edit comes between them */
function state(stopAt = Infinity) {
  settle();
  const g = app.stateSteps(false, undefined, stopAt === Infinity);
  for (let k = 0; ; k++) {
    if (k >= stopAt) return false;
    if (g.next().done) return true;
  }
}
/** T-4463: check a click patch built before `state()` against the full state that followed it */
function checkPatch(patch) {
  if (!patch) return;
  for (const e of patch.edges) {
    const got = app.posted.edges.get(e.id);
    if (!got || JSON.stringify(e) !== JSON.stringify(got)) errors.push(`T-4463 check: patched edge ${e.id} differs from state`);
  }
  for (const n of patch.nodes) {
    const got = app.posted.nodes.get(n.id);
    if (!got || JSON.stringify(n) !== JSON.stringify(got)) errors.push(`T-4463 check: patched node ${n.id} differs from state`);
  }
  for (const id of patch.goneEdges) if (app.posted.edges.has(id)) errors.push(`T-4463 check: patched goneEdge ${id} still in state`);
  for (const id of patch.goneNodes) if (app.posted.nodes.has(id)) errors.push(`T-4463 check: patched goneNode ${id} still in state`);
  for (const l of patch.lines ?? []) {
    const got = app.posted.lines.get(l.id);
    const sameArr = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    if (!got || !sameArr(l.path, got.path) || (l.planPath ? !got.planPath || !sameArr(l.planPath, got.planPath) : !!got.planPath) || !sameArr(l.back ?? [], app.backPathOf(got.runRows))) {
      errors.push(`T-4463 check: patched line ${l.id} path differs from state`);
    }
  }
}

function ops(api, rnd) {
  const pick = (a) => a[Math.floor(rnd() * a.length)];
  const model = () => {
    const ni = api.nodes_info(), ei = api.edges_info(), li = api.lines_info(), nodes = [], edges = [], lines = [];
    for (let i = 0; i < ni.length; i += 10) nodes.push({ id: ni[i], x: ni[i + 1], y: ni[i + 2], ports: ni[i + 4], platform: ni[i + 7] });
    for (let i = 0; i < ei.length; i += 10) edges.push({ id: ei[i], a: ei[i + 1], b: ei[i + 2], tracks: ei[i + 3], built: ei[i + 4] === 1 });
    for (let i = 0; i < li.length; i += 22) lines.push({ id: li[i], ok: li[i + 2] === 1, bus: api.is_bus(li[i]) });
    return { nodes, edges, lines, stations: nodes.filter((n) => n.platform > 0), rail: lines.filter((l) => l.ok && !l.bus) };
  };
  const free = (x, y) => [0, 0, x, y, 0];
  const near = (m) => { const n = pick(m.nodes), t = rnd() * 2 * Math.PI, d = 150 + rnd() * 2500; return [n.x + Math.cos(t) * d, n.y + Math.sin(t) * d]; };
  // a piece of track from within 20-120 units of (bx, by), 1.5 km out, and in two cases of five a station on it
  const trackAt = (m, bx, by) => {
    const t = rnd() * 2 * Math.PI, d = 20 + rnd() * 100, x = bx + Math.cos(t) * d, y = by + Math.sin(t) * d, u = rnd() * 2 * Math.PI;
    if (api.add_route(new Float64Array([...free(x, y), ...free(x + Math.cos(u) * 1500, y + Math.sin(u) * 1500)]), new Float64Array(), rnd() < 0.3 ? 1 : 2, false) !== 0) return -1;
    if (rnd() < 0.6) return 0;
    const m2 = model(), at2 = new Map(m2.nodes.map((q) => [q.id, q]));
    let best = null, bd = Infinity;
    for (const e of m2.edges) {
      const a = at2.get(e.a), b = at2.get(e.b);
      if (!a || !b) continue;
      const dd = Math.hypot((a.x + b.x) / 2 - x, (a.y + b.y) / 2 - y);
      if (dd < bd) { bd = dd; best = { e, a, b }; }
    }
    return best ? api.add_station(2, best.e.id, (best.a.x + best.b.x) / 2, (best.a.y + best.b.y) / 2, 160, 'Elm') : -1;
  };
  const self = {};
  const around = (m) => self.__around(m);
  return Object.assign(self, {
    routeFree: (m) => { const [x, y] = near(m), [x2, y2] = near(m); return api.add_route(new Float64Array([...free(x, y), ...free(x2, y2)]), new Float64Array(), rnd() < 0.3 ? 1 : 2, false); },
    routeFromNode: (m) => { const n = pick(m.nodes); return api.add_route(new Float64Array([1, n.id, 0, 0, 0, ...free(n.x + (rnd() - 0.5) * 3000, n.y + (rnd() - 0.5) * 3000)]), new Float64Array(), 2, false); },
    stationAtNode: (m) => { const c = m.nodes.filter((n) => n.ports === 2 && !n.platform); return c.length ? api.add_station(1, pick(c).id, 0, 0, pick([120, 200, 300]), 'Alder') : -1; },
    stationOnLine: (m) => { const l = pick(m.rail); if (!l) return -1; const p = api.line_path(l.id); if (!p.length) return -1; const e = m.edges.find((x) => x.id === p[Math.floor(rnd() * p.length)] >> 1); if (!e) return -1; const a = m.nodes.find((n) => n.id === e.a), b = m.nodes.find((n) => n.id === e.b); return api.add_station(2, e.id, (a.x + b.x) / 2, (a.y + b.y) / 2, 160, 'Birch'); },
    removeStation: (m) => api.remove_station(pick(m.stations).id),
    setStops: (m) => { const l = pick(m.rail); if (!l) return -1; const s = [...api.line_stops(l.id)]; if (s.length < 3) return -1; s.splice(1 + Math.floor(rnd() * (s.length - 2)), 1); return api.set_stops(l.id, Uint32Array.from(s)); },
    reorder: (m) => { const l = pick(m.rail); if (!l) return -1; const s = [...api.line_stops(l.id)]; if (s.length < 4) return -1; const k = 1 + Math.floor(rnd() * (s.length - 3)); [s[k], s[k + 1]] = [s[k + 1], s[k]]; return api.set_stops(l.id, Uint32Array.from(s)); },
    copyLine: (m) => { const l = pick(m.rail); return l ? api.copy_line(l.id, api.new_line_id(), 'Copy') : -1; },
    removeLine: (m) => { const l = pick(m.rail); return l ? api.remove_line(l.id) : -1; },
    trains: (m) => { const l = pick(m.lines); return api.set_train_counts(l.id, 1 + Math.floor(rnd() * 12), 1 + Math.floor(rnd() * 8), 1 + Math.floor(rnd() * 4)); },
    construct: (m) => { const es = m.edges.filter((e) => !e.built).slice(0, 4); return es.length ? api.construct(Uint32Array.from(es.map((x) => x.id)), new Uint32Array()) : -1; },
    constructLine: (m) => { const l = pick(m.rail); return l ? api.construct_line(l.id) : -1; },
    doubleUp: (m) => { const es = m.edges.filter((e) => !e.built && e.tracks === 1); return es.length ? api.set_edges_tracks(Uint32Array.from([pick(es).id]), 2) : -1; },
    deleteEdge: (m) => { const es = m.edges.filter((e) => !e.built); return api.delete_edge(pick(es.length ? es : m.edges).id); },
    breakLine: (m) => { const l = pick(m.rail); if (!l) return -1; const p = api.line_path(l.id); return p.length ? api.delete_edge(p[Math.floor(rnd() * p.length)] >> 1) : -1; },
    moveNode: (m) => { const n = pick(m.nodes); return api.move_node(n.id, n.x + (rnd() - 0.5) * 120, n.y + (rnd() - 0.5) * 120); },
    link: (m) => { const a = pick(m.stations), b = m.stations.filter((s) => s !== a).sort((p, q) => Math.hypot(p.x - a.x, p.y - a.y) - Math.hypot(q.x - a.x, q.y - a.y))[0] ?? a; return rnd() < 0.7 ? api.link_stations(a.id, b.id) : api.unlink_stations(a.id, b.id); },
    upgrade: (m) => api.set_station_upgrade(Uint32Array.from([pick(m.stations).id]), pick([1, 2, 4, 8]), rnd() < 0.7),
    // (T-4153 stage 8 review: a station building round a station, and track and stations within its reach)
    building: (m) => {
      for (let t = 0; t < 12; t++) {
        const n = pick(m.stations), h = 40 + rnd() * 40;
        if (api.add_building(new Float64Array([n.x - h, n.y - h, n.x + h, n.y - h, n.x + h, n.y + h, n.x - h, n.y + h]), '') === 0) return 0;
      }
      return -1;
    },
    byBuilding: (m) => {
      const bi = api.buildings_info(), at = [];
      for (let i = 0; i + 1 < bi.length; i += 2 + bi[i + 1] * 2) {
        let x = 0, y = 0;
        for (let k = 0; k < bi[i + 1]; k++) { x += bi[i + 2 + k * 2] / bi[i + 1]; y += bi[i + 3 + k * 2] / bi[i + 1]; }
        at.push([x, y]);
      }
      return at.length ? trackAt(m, ...pick(at)) : -1;
    },
    // a node's id by its place (a route's end), after the route is drawn
    nodeAt: (x, y) => model().nodes.filter((n) => Math.hypot(n.x - x, n.y - y) < 30).sort((p, q) => Math.hypot(p.x - x, p.y - y) - Math.hypot(q.x - x, q.y - y))[0],
    // a line that runs through a station without stopping there, removed or copied (a station's ways and its line through it change, its stops do not)
    passLine: (m) => {
      const at = new Map(m.edges.map((e) => [e.id, e]));
      for (let t = 0; t < 40; t++) {
        const l = pick(m.rail);
        if (!l) return -1;
        const stops = new Set(api.line_stops(l.id)), nodes = new Set();
        for (const p of api.line_path(l.id)) { const e = at.get(p >> 1); if (e) nodes.add(e.a).add(e.b); }
        if (m.stations.some((n) => nodes.has(n.id) && !stops.has(n.id))) return rnd() < 0.7 ? api.remove_line(l.id) : api.copy_line(l.id, api.new_line_id(), 'Copy');
      }
      return -1;
    },
    // a piece of track starting within a hundred units of a station, and often a station on it
    byStation: (m) => { const n = pick(m.stations); return n ? trackAt(m, n.x, n.y) : -1; },
    // an edit on the track at a station or at the far end of its edge: a station on it, it cut, doubled, one-way or a node a station
    aroundStation: (m) => around(m),
    __around: (m) => {
      const s = pick(m.stations);
      if (!s) return -1;
      const at = new Map(m.nodes.map((q) => [q.id, q]));
      let node = s;
      for (let hop = rnd() < 0.5 ? 0 : 1; hop >= 0; hop--) {
        const es = m.edges.filter((e) => e.a === node.id || e.b === node.id);
        if (!es.length) return -1;
        const e = pick(es);
        if (hop) { node = at.get(e.a === node.id ? e.b : e.a) ?? node; continue; }
        const a = at.get(e.a), b = at.get(e.b), far = e.a === node.id ? b : a, what = pick(['station', 'station', 'delete', 'double', 'oneway', 'node']);
        if (what === 'delete') return api.delete_edge(e.id);
        if (what === 'double') return api.set_edges_tracks(Uint32Array.from([e.id]), 2);
        if (what === 'oneway') return e.tracks === 1 ? api.set_edge_oneway(e.id, pick([0, 1, 2, 3])) : -1;
        if (what === 'node') return far && far.ports === 2 && !far.platform ? api.add_station(1, far.id, 0, 0, pick([120, 200, 300]), 'Ash') : -1;
        return a && b ? api.add_station(2, e.id, (a.x + b.x) / 2, (a.y + b.y) / 2, 160, 'Oak') : -1;
      }
      return -1;
    },
    oneWay: (m) => { const es = m.edges.filter((e) => e.tracks === 1); return es.length ? api.set_edge_oneway(pick(es).id, pick([0, 1, 2, 3])) : -1; },
    // (the edit bench's: a piece of track off a node, then a station on it, which cuts it in two)
    trackStation: (m) => {
      const [x, y] = near(m), t = rnd() * 2 * Math.PI, x2 = x + Math.cos(t) * 1500, y2 = y + Math.sin(t) * 1500;
      if (api.add_route(new Float64Array([...free(x, y), ...free(x2, y2)]), new Float64Array(), rnd() < 0.3 ? 1 : 2, false) !== 0) return -1;
      const m2 = model(), at = new Map(m2.nodes.map((q) => [q.id, q]));
      let best = null, bd = Infinity;
      for (const e of m2.edges) {
        const a = at.get(e.a), b = at.get(e.b);
        if (!a || !b) continue;
        const d = Math.hypot((a.x + b.x) / 2 - (x + x2) / 2, (a.y + b.y) / 2 - (y + y2) / 2);
        if (d < bd) { bd = d; best = { e, a, b }; }
      }
      return best ? api.add_station(2, best.e.id, (best.a.x + best.b.x) / 2, (best.a.y + best.b.y) / 2, 160, 'Cedar') : -1;
    },
    // (T-4153 stage 4: a station on track a long line shares, partway along it, so the strokes before it are copied)
    trunkStation: (m) => {
      const count = new Map();
      for (const l of m.rail) for (const p of new Set(Array.from(api.line_path(l.id), (q) => q >> 1))) count.set(p, (count.get(p) ?? 0) + 1);
      const long = [...m.rail].sort((a, b) => api.line_path(b.id).length - api.line_path(a.id).length).slice(0, 5), l = pick(long);
      if (!l) return -1;
      const path = Array.from(api.line_path(l.id)), shared = path.filter((q) => count.get(q >> 1) > 1);
      const e = m.edges.find((x) => x.id === pick(shared.length ? shared : path) >> 1);
      if (!e) return -1;
      const a = m.nodes.find((n) => n.id === e.a), b = m.nodes.find((n) => n.id === e.b);
      return api.add_station(2, e.id, (a.x + b.x) / 2, (a.y + b.y) / 2, 160, 'Fir');
    },
    // (T-4153 stage 6: a station a few entries from where a long line's track changes how many lines it carries, inside
    // the curves its bands ease over there; and one on a lone shared edge between track the line has alone, a short run)
    nearChange: (m) => {
      const count = new Map();
      for (const l of m.rail) for (const p of new Set(Array.from(api.line_path(l.id), (q) => q >> 1))) count.set(p, (count.get(p) ?? 0) + 1);
      const l = pick([...m.rail].sort((a, b) => api.line_path(b.id).length - api.line_path(a.id).length).slice(0, 8));
      if (!l) return -1;
      const path = Array.from(api.line_path(l.id), (q) => q >> 1), at = [];
      for (let k = 1; k < path.length; k++) if (count.get(path[k]) !== count.get(path[k - 1])) at.push(k);
      if (!at.length) return -1;
      for (let t = 0; t < 20; t++) {
        const k = Math.max(0, Math.min(path.length - 1, pick(at) + Math.floor(rnd() * 5) - 2)), e = m.edges.find((x) => x.id === path[k]);
        if (!e) continue;
        const a = m.nodes.find((n) => n.id === e.a), b = m.nodes.find((n) => n.id === e.b);
        if (api.add_station(2, e.id, (a.x + b.x) / 2, (a.y + b.y) / 2, 160, 'Gum') === 0) return 0;
      }
      return -1;
    },
    shortShared: (m) => {
      const count = new Map();
      for (const l of m.rail) for (const p of new Set(Array.from(api.line_path(l.id), (q) => q >> 1))) count.set(p, (count.get(p) ?? 0) + 1);
      const c = [];
      for (const l of m.rail) { const path = Array.from(api.line_path(l.id), (q) => q >> 1); for (let k = 1; k + 1 < path.length; k++) if (count.get(path[k]) > 1 && count.get(path[k - 1]) === 1 && count.get(path[k + 1]) === 1) c.push(path[k]); }
      for (let t = 0; t < 20 && c.length; t++) {
        const e = m.edges.find((x) => x.id === pick(c));
        if (!e) continue;
        const a = m.nodes.find((n) => n.id === e.a), b = m.nodes.find((n) => n.id === e.b);
        if (api.add_station(2, e.id, (a.x + b.x) / 2, (a.y + b.y) / 2, 160, 'Hazel') === 0) return 0;
      }
      return -1;
    },
    undo: () => (api.can_undo() ? api.undo() : -1),
    redo: () => api.redo(),
    model,
    near,
  });
}
/** a planted fault's own edits: each makes its setup on the save and returns the steps (each then built and compared), or null */
const F = (p) => [0, 0, p[0], p[1], 0], Nn = (id) => [1, id, 0, 0, 0];
/** a straight run of `n` pieces of track `len` units long from (x, y) heading `h`, nodes joined in turn: {ids, at, h} */
function lay(api, o, rnd, n, len, tracks, from, heading) {
  const [x, y] = from ?? o.near(o.model()), h = heading ?? rnd() * 2 * Math.PI, at = (k) => [x + Math.cos(h) * len * k, y + Math.sin(h) * len * k];
  if (api.add_route(new Float64Array([...F(at(0)), ...F(at(1))]), new Float64Array(), tracks, false) !== 0) return null;
  for (let k = 2; k <= n; k++) {
    const last = o.nodeAt(...at(k - 1));
    if (!last || api.add_route(new Float64Array([...Nn(last.id), ...F(at(k))]), new Float64Array(), tracks, false) !== 0) return null;
  }
  const ids = Array.from({ length: n + 1 }, (_, k) => o.nodeAt(...at(k))?.id);
  return ids.every((i) => i !== undefined) ? { ids, at, h } : null;
}
const SCENES = {
  // a short station on a plain node of single track, then a branch from the plain node two nodes along its track (its walk
  // reads it, its own row and edges do not change), and that undone
  splits: (api, o, rnd) => {
    const [x, y] = o.near(o.model()), h = rnd() * 2 * Math.PI, at = (k) => [x + Math.cos(h) * 45 * k, y + Math.sin(h) * 45 * k];
    if (api.add_route(new Float64Array([...F(at(0)), ...F(at(1))]), new Float64Array(), 1, false) !== 0) return null;
    for (let k = 1; k < 5; k++) {
      const n = o.nodeAt(...at(k));
      if (!n || api.add_route(new Float64Array([...Nn(n.id), ...F(at(k + 1))]), new Float64Array(), 1, false) !== 0) return null;
    }
    const mid = o.nodeAt(...at(3)), next = o.nodeAt(...at(1));
    if (!mid || !next || api.add_station(1, mid.id, 0, 0, 80, 'Pine') !== 0) return null;
    return [() => api.add_route(new Float64Array([...Nn(next.id), ...F([next.x + Math.cos(h + 1.2) * 300, next.y + Math.sin(h + 1.2) * 300])]), new Float64Array(), 1, false), () => api.undo(), () => api.undo()];
  },
  // a station on single track that a line runs through without stopping, the line removed (the station's line through it
  // goes, its stops do not change), and that undone
  'st-lined': (api, o, rnd) => {
    const c = lay(api, o, rnd, 4, 500, 1);
    if (!c) return null;
    const [a, s, b] = [c.ids[1], c.ids[2], c.ids[3]], id = api.new_line_id();
    for (const n of [a, s, b]) if (api.add_station(1, n, 0, 0, 120, 'Birch') !== 0) return null;
    if (api.set_line_with_trains(id, Uint32Array.from([a, b]), 2, 2, 2, 30, 60, 8, 0xff0000, 'Pass') !== 0) return null;
    return [() => api.remove_line(id), () => api.undo()];
  },
  // a station with a waiting room and a car park, then a track laid across the ground beside it, and that undone
  facilities: (api, o, rnd) => {
    const c = lay(api, o, rnd, 4, 500, 1);
    if (!c) return null;
    if (api.add_station(1, c.ids[2], 0, 0, 200, 'Birch') !== 0) return null;
    for (const k of [4, 2]) if (api.set_station_upgrade(Uint32Array.from([c.ids[2]]), k, true) !== 0) return null;
    const [sx, sy] = c.at(2), cross = (d) => () => api.add_route(new Float64Array([...F([sx + Math.cos(c.h) * d + Math.cos(c.h + 1.5708) * 200, sy + Math.sin(c.h) * d + Math.sin(c.h + 1.5708) * 200]), ...F([sx + Math.cos(c.h) * d - Math.cos(c.h + 1.5708) * 200, sy + Math.sin(c.h) * d - Math.sin(c.h + 1.5708) * 200])]), new Float64Array(), 1, false);
    return [cross(0), cross(60), () => api.undo(), () => api.undo()];
  },
  // a line on a track, a second line laid on a track beside it (new pieces with lines), then the first's track moved a little,
  // which the corridors' index must find the new pieces for, and that undone
  corridors: (api, o, rnd) => {
    const [x, y] = o.near(o.model()), h = rnd() * 2 * Math.PI;
    const a = lay(api, o, rnd, 4, 500, 1, [x, y], h);
    if (!a) return null;
    for (const k of [1, 3]) if (api.add_station(1, a.ids[k], 0, 0, 120, 'Birch') !== 0) return null;
    if (api.set_line_with_trains(api.new_line_id(), Uint32Array.from([a.ids[1], a.ids[3]]), 2, 2, 2, 30, 60, 8, 0xff0000, 'L') !== 0) return null;
    const p = o.model().nodes.find((n) => n.id === a.ids[2]);
    const beside = () => {
      const b = lay(api, o, rnd, 4, 500, 1, [x + Math.cos(h + 1.57) * 14, y + Math.sin(h + 1.57) * 14], h);
      if (!b) return -1;
      for (const k of [1, 3]) if (api.add_station(1, b.ids[k], 0, 0, 120, 'Cedar') !== 0) return -1;
      return api.set_line_with_trains(api.new_line_id(), Uint32Array.from([b.ids[1], b.ids[3]]), 2, 2, 2, 30, 60, 8, 0x0000ff, 'M');
    };
    return [beside, () => api.move_node(p.id, p.x + Math.cos(h + 1.57) * 6, p.y + Math.sin(h + 1.57) * 6), () => api.undo()];
  },
  // two single tracks leaving the end of a double track (each takes a leg's shift from the join the model gives it), then
  // the double deleted, which ends both legs, and that undone
  legs: (api, o, rnd) => {
    const [x, y] = o.near(o.model()), h = rnd() * 2 * Math.PI, at = (d, a) => [x + Math.cos(h + a) * d, y + Math.sin(h + a) * d];
    if (api.add_route(new Float64Array([...F([x, y]), ...F(at(500, 0))]), new Float64Array(), 2, false) !== 0) return null;
    const n = o.nodeAt(...at(500, 0));
    if (!n) return null;
    for (const a of [0.5, -0.5]) if (api.add_route(new Float64Array([...Nn(n.id), ...F(at(1000, a))]), new Float64Array(), 1, false) !== 0) return null;
    const double = o.model().edges.find((e) => e.tracks === 2 && (e.a === n.id || e.b === n.id));
    if (!double) return null;
    return [() => api.delete_edge(double.id), () => api.undo()];
  },
};
/** netfix8's scene (T-4281): four pieces of blueprint track in a line, stations on the 2nd and 4th nodes and a line between
 * them, which runs no trains (nothing on it is built), then a station on the track between its stops: an edit answered
 * from what it touches, its services owed until the follow-up's first step. 0 when applied. */
function plannedStation(api, o, rnd) {
  const c = lay(api, o, rnd, 4, 500, 1);
  if (!c) return -1;
  for (const k of [1, 3]) if (api.add_station(1, c.ids[k], 0, 0, 120, 'Birch') !== 0) return -1;
  if (api.set_line_with_trains(api.new_line_id(), Uint32Array.from([c.ids[1], c.ids[3]]), 2, 2, 2, 30, 60, 8, 0xff0000, 'Plan') !== 0) return -1;
  app.forget();
  state();
  const m = o.model(), [a, b] = [1, 2].map((k) => m.nodes.find((n) => n.id === c.ids[k]));
  const e = m.edges.find((x) => (x.a === a.id && x.b === b.id) || (x.a === b.id && x.b === a.id));
  return e ? api.add_station(2, e.id, (a.x + b.x) / 2, (a.y + b.y) / 2, 160, 'Oak') : -1;
}
// (the lined pass's own fault, the changed edges' ends left unlooked at, shows in the same edit)
SCENES.lined = SCENES['st-lined'];
// T-4153 stage 10: two lines on double track through three passing stations, one stopping at each and one at the middle one
// only (it stops on the running track there, the other on the outer track), then the first's stop there dropped, and undone
// (T-4153 stage 12: a station on a long line's track whose build is dropped after the lines piece, which writes the samples'
// tables in place, then undone; four times)
SCENES['tables-drop'] = (api, o) => Array.from({ length: 4 }, () => () => {
  const r = o.trunkStation(o.model());
  if (r !== 0) return r;
  app.forget();
  state(4);
  dropped++;
  return api.undo();
});
SCENES.inner = (api, o, rnd) => {
  const c = lay(api, o, rnd, 4, 500, 2);
  if (!c) return null;
  for (const n of c.ids) if (api.add_station(1, n, 0, 0, 120, 'Birch') !== 0) return null;
  if (api.set_station_upgrade(Uint32Array.from(c.ids.slice(1, 4)), 8, true) !== 0) return null;
  const slow = api.new_line_id();
  if (api.set_line_with_trains(slow, Uint32Array.from(c.ids), 2, 2, 2, 30, 60, 8, 0xff0000, 'Slow') !== 0) return null;
  if (api.set_line_with_trains(api.new_line_id(), Uint32Array.from([c.ids[0], c.ids[2], c.ids[4]]), 2, 2, 2, 30, 60, 8, 0x0000ff, 'Fast') !== 0) return null;
  // (built, as a passing station's places are only for built stations: the first line's track and stops are all of it)
  if (api.construct_line(slow) !== 0) return null;
  return [() => api.set_stops(slow, Uint32Array.from([c.ids[0], c.ids[1], c.ids[3], c.ids[4]])), () => api.undo()];
};
// (stage 10) a line alone on double track through three stations, stopping at the end ones, then passing tracks at the
// middle one (a passing station on its path, the line's row and edges as they were), and that undone
SCENES['pass-moved'] = (api, o, rnd) => {
  const c = lay(api, o, rnd, 4, 500, 2);
  if (!c) return null;
  for (const k of [1, 2, 3]) if (api.add_station(1, c.ids[k], 0, 0, 120, 'Birch') !== 0) return null;
  // (passing tracks at its first stop too, so the line has passing places kept before the edit)
  if (api.set_station_upgrade(Uint32Array.from([c.ids[1]]), 8, true) !== 0) return null;
  const id = api.new_line_id();
  if (api.set_line_with_trains(id, Uint32Array.from([c.ids[1], c.ids[3]]), 2, 2, 2, 30, 60, 8, 0xff0000, 'L') !== 0 || api.construct_line(id) !== 0) return null;
  // (the station it runs through built too: a passing station's places are only for built ones)
  if (api.construct(new Uint32Array(), Uint32Array.from([c.ids[2]])) !== 0) return null;
  return [() => api.set_station_upgrade(Uint32Array.from([c.ids[2]]), 8, true), () => api.undo()];
};
// (stage 10) a line on double track through a passing station with plain nodes 60 and 120 units past it, inside the reach
// of its way out, then a branch off the second (the way out stops there: a shorter lead, read off the line's own edges),
// and that undone
SCENES['pass-reads'] = (api, o, rnd) => {
  const [x, y] = o.near(o.model()), h = rnd() * 2 * Math.PI, at = (d) => [x + Math.cos(h) * d, y + Math.sin(h) * d];
  const pts = [0, 500, 1000, 1060, 1120, 1600];
  if (api.add_route(new Float64Array([...F(at(pts[0])), ...F(at(pts[1]))]), new Float64Array(), 2, false) !== 0) return null;
  for (let k = 2; k < pts.length; k++) {
    const last = o.nodeAt(...at(pts[k - 1]));
    if (!last || api.add_route(new Float64Array([...Nn(last.id), ...F(at(pts[k]))]), new Float64Array(), 2, false) !== 0) return null;
  }
  const ids = pts.map((d) => o.nodeAt(...at(d))?.id);
  if (ids.some((i) => i === undefined)) return null;
  for (const k of [0, 2, 5]) if (api.add_station(1, ids[k], 0, 0, 80, 'Birch') !== 0) return null;
  if (api.set_station_upgrade(Uint32Array.from([ids[2]]), 8, true) !== 0) return null;
  const id = api.new_line_id();
  if (api.set_line_with_trains(id, Uint32Array.from([ids[0], ids[2], ids[5]]), 2, 2, 2, 30, 60, 8, 0xff0000, 'L') !== 0 || api.construct_line(id) !== 0) return null;
  const [bx, by] = at(pts[4]);
  return [() => api.add_route(new Float64Array([...Nn(ids[4]), ...F([bx + Math.cos(h + 1.2) * 400, by + Math.sin(h + 1.2) * 400])]), new Float64Array(), 1, false), () => api.undo()];
};
const weights = { building: 2, byBuilding: 4, byStation: 3, aroundStation: 4, nearChange: 3, shortShared: 2, trunkStation: 3, stationAtNode: 3, stationOnLine: 3, removeStation: 3, copyLine: 3, removeLine: 2, setStops: 2, undo: 4, redo: 2, trackStation: 3, routeFromNode: 2, deleteEdge: 2, doubleUp: 2, moveNode: 2, construct: 2, oneWay: 2 };

/** T-4153: check incremental trafficBands against a fresh whole build on every merged client network */
let trafficPrev = null, trafficCache = null, trafficStep = 0, trafficBumped = new Map();
let trafficPatched = 0, trafficWhole = 0, trafficPatchedMs = 0, trafficWholeMs = 0;
const pushSpan = (m, col, a, b) => { const s = m.get(col); if (!s) m.set(col, [a, b]); else if (s[s.length - 1] === a) s[s.length - 1] = b; else s.push(a, b); };
function checkTraffic(reset) {
  if (!TRAFFIC) return;
  if (reset) { trafficPrev = null; trafficCache = null; trafficBumped.clear(); lastNetMsg = null; return; }
  const net = lastNetMsg;
  lastNetMsg = null;
  if (!net) return;
  const ok = app.mergeNet(trafficPrev, net);
  if (!ok) { trafficPrev = null; trafficCache = null; trafficBumped.clear(); return; }
  app.netIn(net);
  const L = net.lines, n = L.count, st = L.stretch;
  const T = net.lineTable, base = app.backBaseOf(T, net.meta);
  if (++trafficStep % 3 === 0 && n > 0) {
    const col = L.colour[(trafficStep * 997) % n];
    trafficBumped.set(col, (trafficBumped.get(col) ?? 0) + 1);
  }
  // (a line's width is its riders' on each stretch, T-6060: one width per run of a line's segments on one stretch)
  const width = new Float32Array(n);
  const lineSpans = new Map();
  for (let i = 0; i < n; ) {
    const col = L.colour[i], s = st ? st[i] : 0;
    let j = i + 1;
    while (j < n && L.colour[j] === col && (st ? st[j] : 0) === s) j++;
    const w = 0.5 + (((col * 37 + s * 13 + (trafficBumped.get(col) ?? 0)) % 100) / 100) * 5.5;
    width.fill(w, i, j);
    pushSpan(lineSpans, col, i, j);
    i = j;
  }
  const canPatch = !!trafficCache && !!trafficPrev && !!net.patch && trafficPrev.serial === net.patch.base;
  const out = { cache: null };
  const t0 = performance.now();
  const got = app.trafficBands(L, width, net.samples, net.sampleStroke, app.strokeSpans(net), net.corridor, net.anchor, {
    was: canPatch ? trafficCache : null,
    runs: canPatch ? net.patch.lines : null,
    lanesMoved: canPatch ? new Set(net.patch.lanes) : null,
    stretchesMoved: canPatch ? new Set(net.patch.stretches) : null,
    lineTable: T,
    backBase: base,
    strokeBase: net.sampleStrokeBase,
    lineSpans,
    out,
  });
  const dtP = performance.now() - t0;
  if (canPatch) { trafficPatched++; trafficPatchedMs += dtP; }
  else trafficWhole++;
  const t1 = performance.now();
  const whole = app.trafficBands(L, width, net.samples, net.sampleStroke, app.strokeSpans(net), net.corridor, net.anchor);
  const dtW = performance.now() - t1;
  if (canPatch) trafficWholeMs += dtW;
  const eqF = (a, b) => { if (a.length !== b.length) return false; const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length); for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false; return true; };
  const eqI = (a, b) => { if (a.length !== b.length) return false; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; };
  if (!got !== !whole) {
    errors.push(`T-4153 trafficBands check: nullness differs (canPatch=${canPatch})`);
  } else if (got && whole) {
    const diff = [!eqF(got.seg, whole.seg) && 'seg', !eqF(got.sample, whole.sample) && 'sample', !eqI(got.pick, whole.pick) && 'pick'].filter(Boolean);
    if (diff.length) errors.push(`T-4153 trafficBands check: patched differs in ${diff.join(',')} (canPatch=${canPatch})`);
  }
  trafficPrev = net;
  trafficCache = out.cache;
}

let builds = 0, dropped = 0, rowsStates = 0, moves = 0, failures = 0;
const applied = {};
for (let seed = 1; seed <= SEEDS && !failures; seed++) {
  const api = load(), rnd = rng(seed * 7919), o = ops(api, rnd);
  checkTraffic(true);
  // (a planted fault is looked for with the edits that reach it)
  const POOLS = { buildings: ['byBuilding', 'byBuilding', 'building'], tables: ['trunkStation', 'stationOnLine', 'trackStation'], posted: ['trunkStation', 'stationOnLine', 'trackStation'] };
  const pool = SELF === 'fault' ? POOLS[faultArg] : Object.keys(o).filter((k) => k !== 'model' && k !== '__around' && k !== 'near' && k !== 'nodeAt').flatMap((k) => Array(weights[k] ?? 1).fill(k));
  state();
  checkTraffic(false);
  // (two station buildings to begin with, so the patched buildings pass runs on every save)
  const made = [0, 1].map(() => o.building(o.model()));
  if (process.env.VERBOSE) console.log('seed', seed, 'buildings', made.join(), 'listed', api.buildings_info().length);
  const plan = SELF === 'fault' && SCENES[faultArg] ? SCENES[faultArg](api, o, rnd) : null;
  if (SELF === 'fault' && SCENES[faultArg] && !plan) { console.log(`FAIL  seed ${seed}: the ${faultArg} scene could not be set up`); process.exit(2); }
  app.forget();
  state();
  checkTraffic(false);
  if (!SELF) {
    // (its own numbers, so the series after it is each seed's as before)
    const r = plannedStation(api, o, rng(seed * 104729));
    const k = api.owes() ? 'plannedStation (owed)' : 'plannedStation';
    if (r === 0) applied[k] = (applied[k] ?? 0) + 1;
    app.forget();
    state();
    checkTraffic(false);
    if (errors.length) { console.log(`FAIL  seed ${seed}, a station between a planned line's stops: ${errors.slice(0, 3).join(' | ').slice(0, 600)}`); failures++; }
  }
  if (SELF === 'strokes' || SELF === 'splice' || SELF === 'window' || SELF === 'speeds') {
    // (a station on track the longest line shares, in its middle: the knots of its band after it move a little)
    const m = o.model(), count = new Map(), at = new Map(m.nodes.map((q) => [q.id, q]));
    for (const l of m.rail) for (const p of new Set(Array.from(api.line_path(l.id), (q) => q >> 1))) count.set(p, (count.get(p) ?? 0) + 1);
    const best = m.rail.reduce((a, b) => (api.line_path(b.id).length > api.line_path(a.id).length ? b : a)), path = Array.from(api.line_path(best.id));
    const k = path.findIndex((q, i) => i >= path.length / 3 && count.get(q >> 1) > 1), e = m.edges.find((x) => x.id === path[k] >> 1);
    const a = at.get(e.a), b = at.get(e.b);
    api.add_station(2, e.id, (a.x + b.x) / 2, (a.y + b.y) / 2, 160, 'Birch');
    app.forget();
    state();
    if (errors.length) { console.log(`detected  seed ${seed}, a station on edge ${e.id} of line ${best.id}: ${errors[0].slice(0, 300)}`); failures++; break; }
  }
  if (SELF === 'orders' || SELF === 'stations') {
    // (a copy of the line sharing the most track with others: every edge it shares gains a line its kept order lacks)
    const m = o.model(), count = new Map();
    for (const l of m.rail) for (const p of new Set(Array.from(api.line_path(l.id), (q) => q >> 1))) count.set(p, (count.get(p) ?? 0) + 1);
    const shared = (l) => Array.from(api.line_path(l.id)).filter((q) => count.get(q >> 1) > 1).length;
    const best = m.rail.reduce((a, b) => (shared(b) > shared(a) ? b : a));
    api.copy_line(best.id, api.new_line_id(), 'Copy');
    app.forget();
    state();
    if (errors.length) { console.log(`detected  seed ${seed}, line ${best.id} copied: ${errors[0].slice(0, 300)}`); failures++; break; }
  }
  for (let step = 0; step < (plan?.length ?? STEPS) && !failures; step++) {
    const kind = plan ? 'scene' + step : pool[Math.floor(rnd() * pool.length)];
    let r;
    try { r = plan ? plan[step]() : o[kind](o.model()); } catch (e) { console.log(`FAIL  seed ${seed} step ${step} ${kind}: the model threw ${e.message}`); failures++; break; }
    app.forget();
    settle();
    if (r === 0) applied[kind] = (applied[kind] ?? 0) + 1;
    const x = plan ? 0.5 : rnd();
    // (a build dropped part way, its edit's follow-up begun when the next edit came: the cache is as the last finished one left it)
    if (x < 0.25) { state(1 + Math.floor(rnd() * 6)); dropped++; continue; }
    if (x < 0.35 && app.sendRows()) rowsStates++;
    if (x > 0.93) { moveAnchor((rnd() - 0.5) * 0.4, (rnd() - 0.5) * 0.4); moves++; }
    const patch = !SELF && app.posted.net ? app.mapPatch(cur) : undefined;
    state();
    checkPatch(patch);
    checkTraffic(false);
    if (!SELF) app.buildSnapshot();
    builds++;
    if (errors.length) { console.log(`${SELF ? 'detected' : 'FAIL'}  seed ${seed} step ${step} ${kind} (${r === 0 ? 'applied' : 'refused'}): ${errors.slice(0, 3).join(' | ').slice(0, 600)}`); failures++; }
    else if (process.env.VERBOSE) console.log('seed', seed, 'step', step, kind, r === 0 ? 'applied' : 'refused ' + r);
  }
}
console.log(`${builds} checked builds, ${dropped} dropped part way, ${rowsStates} rows states, ${moves} anchor moves; edits applied: ${Object.entries(applied).map(([k, v]) => k + ' ' + v).join(', ')}; pairs of lines kept on edges where their paths changed: ${app.bandWork.passedAll}; line entries' strokes copied: ${app.netWork.entriesAll}, line samples copied: ${app.netWork.keptAll}; band builds that followed the network's changed edges: ${app.bandWork.followed}; lines worked out again in part: ${app.bandWork.splicedAll} (their entries worked out ${app.bandWork.sweptAll}, copied ${app.bandWork.copiedAll}); lines' bands worked out in a window: ${app.bandWork.windowedAll} (${app.bandWork.winSamplesAll} samples), whole after all: ${app.bandWork.winMiss} (pieces beside the window not as kept), ${app.bandWork.winLinked} (a change kept linked to one that moved); runs' passing places kept ${app.netWork.passKeptAll}, worked out ${app.netWork.passMadeAll}; builds with the samples' tables kept ${app.netWork.laidAll} (tables written in place ${app.netWork.tablesAll}); train speeds' entries taken from the last build ${app.netWork.speedsKept}, worked out ${app.netWork.speedsMade}${TRAFFIC ? `; trafficBands patched ${trafficPatched} (${trafficPatchedMs.toFixed(1)} ms vs whole ${trafficWholeMs.toFixed(1)} ms), whole ${trafficWhole}` : ''}`);
if (SELF) {
  const what = SELF === 'fault' ? `the ${faultArg} pass leaves out one input` : SELF === 'strokes' ? "lines' entries are copied whatever their knots" : SELF === 'splice' ? 'only the entries that changed are worked out again' : SELF === 'window' ? 'a window keeps no hold boxes after it' : SELF === 'speeds' ? "train speeds are taken from the last build whatever lies in the way" : SELF === 'stations' ? "stations' numbers are kept unless their own node changed" : 'the kept orders are trusted';
  console.log(`${failures ? 'PASS' : 'FAIL'}  t4153 net self-test (${SELF === 'fault' ? faultArg : SELF}): ${failures ? `the check fails when ${what}` : `the check did not notice when ${what}`}`);
  process.exit(failures ? 0 : 1);
}
console.log(`${failures ? 'FAIL' : 'PASS'}  t4153 net (${SAVE}): every build from the cache equals one from scratch`);
process.exit(failures ? 1 : 0);
