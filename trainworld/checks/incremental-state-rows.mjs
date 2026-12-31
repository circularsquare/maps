// T-1382: the clock worker's state rows (workers/stateRows.ts) read incrementally against a full read,
// after random series of edits on a real network in the track model (WASM, as the worker holds it):
// routes drawn from free ground and from nodes, stations added, renamed and removed, lines made, copied,
// restyled, re-stopped, removed, train counts and headways, track and stations constructed, blueprint
// switched off, doubled up, links, upgrades, nodes moved, edges deleted, undo and redo, and route
// previews (which apply an edit and take it back), bus lines drawn and redrawn. Two models take the same
// edits in step (reading a line's build cost runs a trial that settles headway lines a little differently
// each time, so one model read twice is not the same twice); one is read with rows kept from the steps
// before, the other whole with a new `StateRows()`, and after each edit, applied or refused, the two must
// be equal field for field.
//   node trainworld/checks/incremental-state-rows.mjs [seeds] [steps] [nyc|japan|tokyo|asia] (from the maps root; 4 seeds of 30 steps, about 30 s; 60 of 60 for a long run;
//     tokyo: lines timed train by train, T-3896, 12 seeds of 10 steps; asia: the 2,647-station Asia save, T-4113)
// T-4113: the incremental read is the bounded one (workers/regions.ts): only records in the regions an edit dirtied,
// the records it touched and those whose bulk numbers moved are read again, with the worker's platform lines and
// the model's groups, so their neighbour effects are covered. Every few steps a read with a focus (a rows state's)
// comes first and leaves regions dirty, which the read after must take. After each read the regions must be the
// ones a fresh build from the same nodes and edges makes. CAP=n sets the regions' station cap, BUDGET=n the focus
// budget (low here, so focus reads defer); the work line reports the records read again against the whole.
//   --self-test-tracks holds back changed track pieces.
//   --self-test-touched holds back the model's touched records: the check must fail.
//   node trainworld/checks/incremental-state-rows.mjs --self-test                      the check must fail with the
//     model's list of changed lines held back, and --self-test-names with its list of changed names
//     (they prove the check can tell); --self-test-phases holds the same list back and compares only the
//     phase tables (T-1540), --self-test-trials the list of lines changed since the last take, which the
//     phase tables are read from after the trials that price a planned line
// T-1540: after every step the phase tables the rows lay out line by line (`StateRows.phases`) must equal
// the model's whole `phases()` byte for byte, and be the same array object as last time when no line's
// tables changed.
// T-4130: each seed first clears a built junction's crossing from far away (a line through it broken where no station
// is, with its path kept, so only the line's no longer counting moves the junction's row; `crossDone`), and the random
// edits break lines too (breakLine). New York's save has no built junction with a crossing, so the case runs on Asia's.
// T-4137: a hand-made regions case first (an edit that removes as many records as it adds, so the counts hold); FROM=n
// starts at seed n (FROM=9 node trainworld/checks/incremental-state-rows.mjs 9 40 asia: the batch check's seed 9, which found it).
// T-4149: on odd steps every line's phase tables as the worker's terminal bays read them (`StateRows.phaseTablesNow`, the kept
// tables brought up to date) must equal the model's `line_phases`: after the edit before its read, after a focus read, and
// after the read and the construct-all quote's trials. --self-test-tables skips bringing them up to date: the check must fail.
// T-4125: after every step the page's nearest track node and junction to the capacity tags and to points near nodes
// (map/snapIndex.ts `nearestNode`, from its grids) must be the ones a scan of every node finds.
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import init, { TrackApi } from '../app/src/wasm/track/sim.js';
import { loadApp, REAL_SAVE, SAVES, ARTIFACTS } from './lib.mjs';
import { terrainBlock } from './lib/edit-steps.mjs';

const { StateRows, upgradesOf, Regions, PlatformLines, EDGE_INFO_STRIDE, LINE_COL, LINE_INFO_STRIDE, MARKER_STRIDE } = await loadApp("export { EDGE_INFO_STRIDE, LINE_COL, LINE_INFO_STRIDE, MARKER_STRIDE } from '@app/src/workers/infoRows.ts';export { StateRows, upgradesOf } from '@app/src/workers/stateRows.ts'; export { Regions } from '@app/src/workers/regions.ts'; export { PlatformLines } from '@app/src/workers/platformLines.ts';");
await init({ module_or_path: readFileSync(new URL('../app/src/wasm/track/sim_bg.wasm', import.meta.url)) });
const { makeFrame } = await loadApp("export { makeFrame } from '@app/src/game/frame.ts';");
const FRAME_LL = makeFrame({ kind: 'merc', lon: 0, lat: 0 });
const { nearestNode, toLocal } = await loadApp("export { nearestNode } from '@app/src/map/snapIndex.ts'; export { toLocal } from '@app/src/map/geo.ts';");

const SELF = process.argv.includes('--self-test-tracks') ? 'tracks' : process.argv.includes('--self-test-tables') ? 'tables' : process.argv.includes('--self-test-touched') ? 'touched' : process.argv.includes('--self-test') ? 'lines' : process.argv.includes('--self-test-names') ? 'names' : process.argv.includes('--self-test-phases') ? 'phases' : process.argv.includes('--self-test-trials') ? 'trials' : null;
const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const SEEDS = Number(args[0] ?? 4), STEPS = Number(args[1] ?? 30), SETUP = args[2] ?? 'nyc';
// T-3896: Tokyo's has lines timed train by train (T-3346), which New York's has none of
const SAVE = SETUP === 'asia' ? ARTIFACTS + 't3600-asianita-1852.save' : SETUP === 'japan' ? ARTIFACTS + 't737-japan-trains.save' : SETUP === 'tokyo' ? join(SAVES, 't3302-tokyo-day77.save') : REAL_SAVE;
if (SETUP !== 'asia' && SETUP !== 'japan' && !existsSync(SAVES)) {
  console.log('skipped: no artifacts/trainworld/saves');
  process.exit(0);
}
const raw = gunzipSync(readFileSync(SAVE));
const saveBytes = raw.subarray(8 + raw.readUInt32LE(4));

if (process.env.CAP) StateRows.regionCap = Number(process.env.CAP);
StateRows.focusBudget = Number(process.env.BUDGET ?? 200);
/** T-4113: the worker's platform lines (one per model, as the worker keeps one), beside the env */
function envFor(api) {
  const pl = new PlatformLines();
  return {
    ...env,
    pl,
    platformLine: (a, id, x, y, platform) => pl.of(a, id, x, y, platform, 1),
  };
}
const env = {
  lngLat: (x, y) => [x / 1000, y / 1000],
  periodHours: new Float64Array([4, 6, 4, 4, 6]),
  // the worker's bus row, shortened: a bus line's stops that are no station join the nodes
  busRow: (a, id, nodes) => {
    const r = a.bus_route(id), st = a.bus_stops(id), stops = [];
    for (let k = 0; k + 7 < st.length; k += 8) {
      const x = { id: st[k], x: st[k + 1], y: st[k + 2], kind: st[k + 4], station: st[k + 5] };
      stops.push(x);
      if (x.station < 0 && !nodes.some((n) => n.id === x.id)) nodes.push({ id: x.id, x: x.x, y: x.y, platform: 0, bus: true });
    }
    return { built: r[0] === 1, route: Array.from(r), stops, street: Array.from(a.bus_street(id)), roadM: a.bus_road_m(id) };
  },
};
const FRAME = 'frame';
// WHOLE=1: always read the phase tables in one call (the way used when an edit changes many lines)
if (process.env.WHOLE === '1') StateRows.wholePhases = 0;

function rng(seed) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32);
}

/** a read as the worker's `buildState` makes it: the platform lines told the edges and then the lines */
const read = (rows, api, e = env, focus) => {
  rows.bind(api, FRAME);
  rows.begin(api, focus);
  const edges = rows.edges(api);
  e.pl?.sync(edges);
  const nodes = rows.nodes(api, e, upgradesOf(api));
  const lines = rows.lines(api, e, nodes);
  e.pl?.setLines(lines);
  return { edges, nodes, lines, wide: rows.wide };
};
/** the first row where two reads differ, for the message */
function firstDifference(a, b) {
  if (a.wide !== b.wide) return `wide: kept ${a.wide} against ${b.wide}`;
  for (const k of ['edges', 'nodes', 'lines']) {
    if (a[k].length !== b[k].length) return `${k}: ${a[k].length} rows against ${b[k].length}`;
    for (let i = 0; i < a[k].length; i++) {
      const x = JSON.stringify(a[k][i]), y = JSON.stringify(b[k][i]);
      if (x === y) continue;
      const ra = a[k][i], rb = b[k][i];
      const fields = Object.keys({ ...ra, ...rb }).filter((f) => JSON.stringify(ra[f]) !== JSON.stringify(rb[f]));
      return `${k} row ${i} (id ${ra.id}) differs in ${fields.join(', ')}: kept ${JSON.stringify(ra[fields[0]])?.slice(0, 80)} against ${JSON.stringify(rb[fields[0]])?.slice(0, 80)}`;
    }
  }
  return null;
}

/** the first leaf where two regions' shapes differ: key, stations, and the nodes and edges one has and the other not */
function shapeDifference(a, b) {
  const parse = (s) => new Map(s.split('|').map((l) => { const [k, st, n, e] = l.split(':'); return [k, { st, n: new Set(n ? n.split(',') : []), e: new Set(e ? e.split(',') : []) }]; }));
  const A = parse(a), B = parse(b), out = [];
  for (const k of new Set([...A.keys(), ...B.keys()])) {
    const x = A.get(k), y = B.get(k);
    if (!x || !y) { out.push(`leaf ${k} only in the ${x ? 'kept' : 'fresh'} one`); continue; }
    const less = (p, q) => [...p].filter((v) => !q.has(v));
    const d = [x.st !== y.st ? `stations ${x.st} against ${y.st}` : '', less(x.n, y.n).length ? `nodes only kept ${less(x.n, y.n).slice(0, 8)}` : '', less(y.n, x.n).length ? `nodes only fresh ${less(y.n, x.n).slice(0, 8)}` : '', less(x.e, y.e).length ? `edges only kept ${less(x.e, y.e).slice(0, 8)}` : '', less(y.e, x.e).length ? `edges only fresh ${less(y.e, x.e).slice(0, 8)}` : ''].filter(Boolean);
    if (d.length) out.push(`leaf ${k}: ${d.join(', ')}`);
  }
  return out.slice(0, 4).join('; ');
}

/** the first place two phase tables differ, or null */
function phaseDifference(a, b) {
  if (a.length !== b.length) return `${a.length} floats against ${b.length}`;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return `float ${i} (phase ${Math.floor(i / 4)}) is ${a[i]} against ${b[i]}`;
  return null;
}

/** T-4149: the phase tables the worker's terminal bays read (`StateRows.phaseTablesNow`) against the model's own
 * `line_phases`, for every line; asked between an edit and its read, after a focus read and after a trial too */
function tablesDifference(rows, api, where) {
  const t = rows.phaseTablesNow(api), li = api.lines_info();
  for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) {
    const d = phaseDifference(t(li[i]), api.line_phases(li[i]));
    tableChecks++;
    if (d) return `${where}: line ${li[i]}'s kept phase tables differ from the model's: ${d}`;
  }
  return null;
}
let tableChecks = 0;

/** T-4125: the page's nearest track node and junction to a capacity tag (map/snapIndex.ts `nearestNode`, from its
 * grids; the tram labels and the junction links) against a scan of every node, on the nodes as the read left them */
async function nearDifference(rows, api, rnd) {
  const ll = (x, y) => [x / 111320, Math.max(-80, Math.min(80, y / 111320))];
  const all = rows.nodes.map((n) => { const [lng, lat] = ll(n.x, n.y); return { id: n.id, lng, lat, ports: n.ports ?? 0, ...(n.bus ? { bus: true } : {}), ...(n.port ? { port: true } : {}), ...(n.brtStation ? { brtStation: true } : {}), ...(n.kind ? { kind: n.kind } : {}) }; });
  // (`save`: the page's world diff reads its lists, none here)
  const w = { nodes: new Map(all.map((n) => [n.id, n])), save: {} }, at = all.map((n) => toLocal(n.lng, n.lat));
  const pts = [], m = api.markers_in(0);
  for (let k = 0; k < m.length && pts.length < 150; k += MARKER_STRIDE) pts.push(toLocal(...ll(m[k], m[k + 1])));
  for (let k = 0; k < 40; k++) { const [x, y] = at[Math.floor(rnd() * at.length)]; pts.push([x + (rnd() - 0.5) * 4000, y + (rnd() - 0.5) * 4000]); }
  const sets = { track: (n) => !n.bus && !n.port && !n.brtStation, junction: (n) => n.ports >= 3 };
  // a small set's grid is built when the thread is next idle
  for (const set in sets) nearestNode(w, 0, 0, set);
  await new Promise((r) => setTimeout(r, 60));
  for (const [set, keep] of Object.entries(sets))
    for (const [x, y] of pts) {
      let best = Infinity, hit = null;
      all.forEach((n, i) => { if (!keep(n)) return; const d = (at[i][0] - x) ** 2 + (at[i][1] - y) ** 2; if (d < best) { best = d; hit = n; } });
      const got = nearestNode(w, x, y, set);
      if ((got?.id ?? null) !== (hit?.id ?? null)) return `the nearest ${set} node to (${x.toFixed(0)}, ${y.toFixed(0)}) is ${got?.id} from the grid against ${hit?.id} from a scan`;
    }
  nearChecks += pts.length * 2;
  return null;
}
let nearChecks = 0;

let blocksPriced = 0, crossCleared = 0, crossJunctions = 0, failures = 0, reads = 0, rowsKept = 0, rowsTotal = 0, phasesSame = 0;
let focusReads = 0, focusDeferred = 0, workDone = 0, workWhole = 0, leavesTaken = 0, msBounded = 0, msFull = 0, leavesEnd = 0;
const leftReads = { click: 0, back: 0 };
const pick2 = (r, a) => a[Math.floor(r() * a.length)];
const applied = {}, refused = {};

/** a model with the save loaded, and the random edits to make to it (the same seed gives the same edits to the same model) */
function makeModel(seed) {
  const rnd = rng(seed * 104729);
  const pick = (a) => a[Math.floor(rnd() * a.length)];
  const api = new TrackApi(SETUP === 'japan' ? 139.7 : -73.985, SETUP === 'japan' ? 35.7 : 40.758, true);
  if (!api.load(saveBytes)) throw new Error('save did not load');
  api.set_unlimited(true);
  // T-1540: water under the network, so that the cost sums ask a mask. Stripes of water a few cells
  // wide over the nodes' extent; `water(k)` adds one shifted by k (a second mask, as zones load one by one)
  const ext = (() => { const ni = api.nodes_info(); const b = [Infinity, Infinity, -Infinity, -Infinity]; for (let i = 0; i < ni.length; i += 10) { b[0] = Math.min(b[0], ni[i + 1]); b[1] = Math.min(b[1], ni[i + 2]); b[2] = Math.max(b[2], ni[i + 1]); b[3] = Math.max(b[3], ni[i + 2]); } return b; })();
  const water = (k) => {
    // (a cell that keeps the mask a few thousand cells across on a save as wide as the Asia one)
    const cell = Math.max(150, Math.ceil(Math.max(ext[2] - ext[0], ext[3] - ext[1]) / 3000)), w = Math.min(60000, Math.ceil((ext[2] - ext[0]) / cell) + 4), h = Math.min(60000, Math.ceil((ext[3] - ext[1]) / cell) + 4);
    const row = new Uint32Array(h + 1), xs = [];
    for (let r = 0; r < h; r++) {
      row[r] = xs.length;
      for (let c0 = ((r * 3 + k) % 9) - 9; c0 < w; c0 += 9) { const a = Math.max(0, c0), b = Math.min(w, c0 + 3 + (k % 2)); if (b > a) xs.push(a, b); }
    }
    row[h] = xs.length;
    api.append_water(cell, ext[0] - 2 * cell, ext[1] - 2 * cell, w, h, row, Uint16Array.from(xs), 0, 0, 1, 1);
  };
  water(0);

  const model = () => {
    const ni = api.nodes_info(), ei = api.edges_info(), li = api.lines_info();
    const nodes = [], stations = [], edges = [], lines = [];
    for (let i = 0; i < ni.length; i += 10) { nodes.push({ id: ni[i], x: ni[i + 1], y: ni[i + 2], platform: ni[i + 7], built: ni[i + 8] === 1, ports: ni[i + 4], builtPorts: ni[i + 5] }); if (ni[i + 7] > 0) stations.push(nodes[nodes.length - 1]); }
    for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) edges.push({ id: ei[i], a: ei[i + 1], b: ei[i + 2], tracks: ei[i + 3], built: ei[i + 4] === 1 });
    for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) lines.push({ id: li[i], running: li[i + LINE_COL.running] === 1, ok: li[i + LINE_COL.ok] === 1, bus: api.is_bus(li[i]) });
    return { nodes, stations, edges, lines };
  };
  const free = (x, y) => [0, 0, x, y, 0];
  const nearby = (m) => { const n = pick(m.nodes); const ang = rnd() * 2 * Math.PI, d = 150 + rnd() * 2500; return [n.x + Math.cos(ang) * d, n.y + Math.sin(ang) * d]; };
  const names = ['Alder', 'Birch', 'Cedar', 'Alder', 'Elm', ''];

  const ops = {
    routeFree: (m) => { const [x, y] = nearby(m), [x2, y2] = nearby(m); return api.add_route(new Float64Array([...free(x, y), ...free(x2, y2)]), new Float64Array(), rnd() < 0.3 ? 1 : 2, false); },
    routeFromNode: (m) => { const n = pick(m.nodes); const [x, y] = [n.x + (rnd() - 0.5) * 3000, n.y + (rnd() - 0.5) * 3000]; return api.add_route(new Float64Array([1, n.id, 0, 0, 0, ...free(x, y)]), new Float64Array(), 2, false); },
    stationAtNode: (m) => { const n = pick(m.nodes.filter((n) => n.ports === 2 && !n.platform).concat(m.nodes.slice(0, 1))); const e = m.edges.find((x) => x.a === n.id || x.b === n.id); const tr = e ? e.tracks : 2; return api.add_station_as(1, n.id, n.x, n.y, pick([120, 200, 300]), pick(names), tr >= 3 ? 3 : 0, tr >= 3 ? tr : 2, n.x, n.y); },
    stationOnEdge: (m) => { const e = pick(m.edges); const a = m.nodes.find((n) => n.id === e.a), b = m.nodes.find((n) => n.id === e.b); return api.add_station(2, e.id, (a.x + b.x) / 2, (a.y + b.y) / 2, 160, pick(names)); },
    removeStation: (m) => api.remove_station(pick(m.stations).id),
    rename: (m) => { const s = pick(m.stations); return api.set_station_props(s.id, s.platform, pick(names) + (rnd() < 0.5 ? ' Rd' : '')); },
    stationsFree: () => 0,
    setStops: (m) => {
      const l = pick(m.lines); const stops = [...api.line_stops(l.id)];
      if (stops.length < 3) return -1;
      if (rnd() < 0.5) stops.pop(); else stops.splice(1 + Math.floor(rnd() * (stops.length - 2)), 1);
      return api.set_stops(l.id, Uint32Array.from(stops));
    },
    addLine: (m) => {
      const l = pick(m.lines); const stops = [...api.line_stops(l.id)];
      if (stops.length < 3) return -1;
      const from = Math.floor(rnd() * (stops.length - 2)), to = from + 2 + Math.floor(rnd() * (stops.length - from - 1));
      return api.set_line_with_trains(api.new_line_id(), Uint32Array.from(stops.slice(from, to)), 6, 6, 3, 8, 0x3366cc, 'Test ' + Math.floor(rnd() * 99));
    },
    copyLine: (m) => api.copy_line(pick(m.lines).id, api.new_line_id(), 'Copy ' + Math.floor(rnd() * 99)),
    removeLine: (m) => api.remove_line(pick(m.lines).id),
    trains: (m) => { const l = pick(m.lines); return api.set_train_counts(l.id, 1 + Math.floor(rnd() * 12), 1 + Math.floor(rnd() * 8), 1 + Math.floor(rnd() * 4)); },
    headway: (m) => { const l = pick(m.lines); return rnd() < 0.6 ? api.set_auto_headway(l.id, 300 + Math.floor(rnd() * 600), 600, 900) : api.clear_auto_headway(l.id); },
    lineType: (m) => api.set_line_type(pick(m.lines).id, rnd() < 0.5 ? 1 : 0),
    lineCars: (m) => api.set_line_cars(pick(m.lines).id, Math.floor(rnd() * 12)),
    lineLook: (m) => { const l = pick(m.lines); return rnd() < 0.5 ? api.set_line_look(l.id, 'Look ' + Math.floor(rnd() * 99), Math.floor(rnd() * 0xffffff)) : api.set_line_badge(l.id, 'Badge ' + Math.floor(rnd() * 9), Math.floor(rnd() * 0xffffff), 'K'); },
    construct: (m) => { const es = m.edges.filter((e) => !e.built); const st = m.stations.filter((s) => !s.built); const e = es.slice(0, 1 + Math.floor(rnd() * 4)), s = st.slice(0, Math.floor(rnd() * 3)); return api.construct(Uint32Array.from(e.map((x) => x.id)), Uint32Array.from(s.map((x) => x.id))); },
    constructLine: (m) => api.construct_line(pick(m.lines).id),
    constructAll: () => (rnd() < 0.15 ? api.construct_all() : -1),
    blueprintOff: (m) => { const es = m.edges.filter((e) => !e.built); return es.length ? api.set_blueprint_off(Uint32Array.from([pick(es).id]), new Uint32Array(), rnd() < 0.5) : -1; },
    addTrack: (m) => api.add_track(new Uint32Array([pick(m.edges).id]), 0),
    deleteEdge: (m) => api.delete_edge(pick(m.edges.filter((e) => !e.built).concat(m.edges.slice(0, 1))).id),
    flying: (m) => api.set_flying(pick(m.nodes).id, rnd() < 0.5),
    moveNode: (m) => { const n = pick(m.nodes.filter((x) => x.builtPorts === 0).concat(m.nodes.slice(0, 1))); return api.move_node(n.id, n.x + (rnd() - 0.5) * 120, n.y + (rnd() - 0.5) * 120); },
    link: (m) => { const a = pick(m.stations), b = m.stations.filter((s) => s !== a).sort((p, q) => Math.hypot(p.x - a.x, p.y - a.y) - Math.hypot(q.x - a.x, q.y - a.y))[0] ?? a; return rnd() < 0.7 ? api.link_stations(a.id, b.id) : api.unlink_stations(a.id, b.id); },
    upgrade: (m) => api.set_station_upgrade(Uint32Array.from([pick(m.stations).id]), pick([1, 2, 4]), rnd() < 0.7),
    undo: () => (api.can_undo() ? api.undo() : -1),
    redo: () => api.redo(),
    preview: (m) => { const [x, y] = nearby(m), [x2, y2] = nearby(m); api.preview_route(new Float64Array([...free(x, y), ...free(x2, y2)]), new Float64Array(), 2, false); return 0; },
    busLine: (m) => { const [x, y] = nearby(m); const ang = rnd() * 2 * Math.PI; return api.set_bus_line(api.new_line_id(), Float64Array.from([x, y, 1, x + Math.cos(ang) * 2500, y + Math.sin(ang) * 2500, 1]), 480, 600, 1200, 0x2d7dd2, 'Bus ' + Math.floor(rnd() * 99)); },
    busRoute: (m) => { const l = m.lines.filter((x) => x.bus); if (!l.length) return -1; const [x, y] = nearby(m); return api.set_bus_route(pick(l).id, Float64Array.from([x, y, 1, x + 2200, y - 900, 1])); },
    fleet: () => { const fleets = api.fleets(); fleets[0] = Math.floor(rnd() * 400); api.set_fleets(fleets); return 0; },
    // T-4113: what only an edge's own calls answer (its one-way setting, its kind)
    oneWay: (m) => { const es = m.edges.filter((e) => e.tracks === 1); return es.length ? api.set_edges_oneway(Uint32Array.of(pick(es).id), Uint8Array.of(pick([0, 1, 2, 3]))) : -1; },
    edgeKind: (m) => { const es = m.edges.filter((e) => !e.built); return es.length ? api.set_edges_kind(Uint32Array.from([pick(es).id, pick(es).id]), pick([1, 2, 4, 6, 7, 9]), new Uint32Array(0)) : -1; },
    // T-4130: a piece of some train line's track, built or not, deleted (the line stops counting, with its path kept)
    breakLine: (m) => { const ls = m.lines.filter((l) => l.ok && !l.bus && api.line_path(l.id).length); if (!ls.length) return -1; const p = api.line_path(pick(ls).id); return api.delete_edge(p[Math.floor(rnd() * p.length)] >> 1); },
  };
  /** a terrain block of class `cls` lands under an edge, picked by `at` (0 to 1) */
  const terrain = (at, cls) => {
    const m = model(), e = m.edges[Math.floor(at * m.edges.length)], n = m.nodes.find((x) => x.id === e.a);
    const was = api.total_cost();
    if (!api.add_terrain(terrainBlock(...FRAME_LL.toLonLat(n.x, n.y), cls))) throw new Error('the terrain block was refused');
    return api.total_cost() !== was;
  };
  return { api, model, water, terrain, edit: (kind) => ops[kind](model()) };
}

const kinds = ['routeFree', 'routeFromNode', 'stationAtNode', 'stationOnEdge', 'removeStation', 'rename', 'setStops', 'addLine', 'copyLine', 'removeLine', 'trains', 'headway', 'lineType', 'lineCars', 'lineLook', 'construct', 'constructLine', 'constructAll', 'blueprintOff', 'addTrack', 'deleteEdge', 'flying', 'moveNode', 'link', 'upgrade', 'undo', 'redo', 'preview', 'busLine', 'busRoute', 'fleet', 'oneWay', 'edgeKind', 'breakLine'];
const weights = { breakLine: 2, oneWay: 2, edgeKind: 2, busLine: 2, busRoute: 2, undo: 3, redo: 2, trains: 3, headway: 2, rename: 3, setStops: 3, routeFree: 2, routeFromNode: 2, stationAtNode: 3, removeStation: 2, construct: 3 };
const kindPool = kinds.flatMap((k) => Array(weights[k] ?? 1).fill(k));

/** T-4137 (Asia, seed 9 step 15): one edit removes a node and an edge and adds as many, so the counts hold and the
 * regions take the bounded sync, which must drop the touched records that are gone. Here on hand-made records. */
function regionsCase() {
  const N = (list) => Float64Array.from(list.flatMap(([id, x, y, st]) => [id, x, y, 0, 0, 0, 0, st, 0, 0]));
  const E = (list) => Float64Array.from(list.flatMap(([id, a, b]) => [id, a, b, 1, 0, 0, 0, 0, 0, 0]));
  const R = new Regions(1);
  R.sync(N([[0, 0, 0, 1], [1, 5000, 0, 1], [2, 5000, 5000, 1], [3, -9000, 4000, 0]]), E([[0, 0, 1], [1, 1, 2], [2, 2, 3]]));
  // node 2 and edge 1 gone, node 4 and edge 3 new
  const ni = N([[0, 0, 0, 1], [1, 5000, 0, 1], [4, -5000, -5000, 1], [3, -9000, 4000, 0]]), ei = E([[0, 0, 1], [3, 1, 4], [2, 4, 3]]);
  R.sync(ni, ei, { nodes: new Set([1, 2, 3, 4]), edges: new Set([1, 2, 3]) });
  const fresh = new Regions(1);
  fresh.sync(ni, ei);
  if (fresh.shape() === R.shape()) return true;
  console.log(`FAIL  regions case (T-4137): a node and an edge gone with as many new, counts the same: ${shapeDifference(R.shape(), fresh.shape())}`);
  failures++;
  return false;
}
if (!SELF) regionsCase();

for (let seed = Number(process.env.FROM ?? 1); seed <= SEEDS; seed++) {
  const A = makeModel(seed), B = makeModel(seed);
  B.api.set_wet_cache(false);
  const eA = envFor(A.api), eB = envFor(B.api);
  if (SELF === 'tracks') A.api.take_track_changes = () => new Uint32Array();
  if (SELF === 'touched') A.api.take_touched = () => Uint32Array.of(0);
  if (SELF === 'lines' || SELF === 'phases') A.api.take_changed_lines = A.api.take_edited_lines = () => [];
  if (SELF === 'names') A.api.take_name_changes = () => [];
  if (SELF === 'trials' || SELF === 'phases') A.api.peek_changed_lines = () => [];
  const choose = rng(seed * 7919);
  const rows = new StateRows();
  // (the kept tables as they are, not brought up to date first)
  if (SELF === 'tables') rows.phaseTablesNow = function () { const seen = this.phaseSeen, t = this.phaseTables; return (id) => (seen.has(id) ? t.get(id) ?? new Float32Array(0) : A.api.line_phases(id)); };
  let before = read(rows, A.api, eA);
  let lastPhases = rows.phases(A.api);
  const d0 = firstDifference(before, read(new StateRows(), B.api, eB));
  if (d0) { console.log(`FAIL  seed ${seed}: the first read differs from a fresh one: ${d0}`); failures++; continue; }

  // T-4130: a junction's crossing cleared from far away (crossDone)
  if (!SELF) { const b = crossDone(seed, rows, A, B, eA, eB, before); if (!b) continue; before = b; }
  for (let step = 0; step < STEPS; step++) {
    const kind = kindPool[Math.floor(choose() * kindPool.length)];
    const m = A.model();
    if (!m.nodes.length || !m.stations.length || !m.edges.length || !m.lines.length) break;
    let r, rB;
    if (step === 14) { A.water(1); B.water(1); }
    // T-7737: terrain names only the edges it re-prices (its own random numbers: the edits stay the ones each seed always made)
    if (step % 10 === 6) { const g = rng(seed * 7901 + step), at = g(), cls = 1 + Math.floor(g() * 3); if (A.terrain(at, cls)) blocksPriced++; B.terrain(at, cls); }
    try { r = A.edit(kind); rB = B.edit(kind); } catch (e) { console.log(`FAIL  seed ${seed} step ${step} ${kind}: the model threw ${e.message}`); failures++; break; }
    if (r !== rB) { console.log(`FAIL  seed ${seed} step ${step} ${kind}: the two models answered ${r} and ${rB}`); failures++; break; }
    if (process.env.VERBOSE) console.log('seed', seed, 'step', step, kind, r === 0 ? 'applied' : 'refused ' + r);
    (r === 0 ? applied : refused)[kind] = ((r === 0 ? applied : refused)[kind] ?? 0) + 1;
    // T-4149: on odd steps the kept phase tables are asked at each point, so even steps keep the reads' own path
    const tables = (!SELF || SELF === 'tables') && step % 2 === 1;
    const dt0 = tables ? tablesDifference(rows, A.api, 'after the edit, before its read') : null;
    if (dt0) { failures++; console.log(`FAIL  seed ${seed} step ${step} ${kind}: ${dt0}`); break; }
    // T-4113: a rows state's read first now and then (the view about a station), its regions left dirty taken by the next
    if (choose() < 0.3) {
      const st = pick2(choose, m.stations), rect = [st.x - 3000, st.y - 3000, st.x + 3000, st.y + 3000];
      // half of them after an "everything" (as a load's), which a focus does first and leaves the rest for after
      if (choose() < 0.5) rows.regions.markAll();
      read(rows, A.api, eA, { rect });
      if (rows.work.left > 0) focusDeferred++;
      focusReads++;
      const dt1 = tables ? tablesDifference(rows, A.api, 'after a focus read') : null;
      if (dt1) { failures++; console.log(`FAIL  seed ${seed} step ${step} ${kind}: ${dt1}`); break; }
      read(new StateRows(), B.api, eB);
    }
    const tA0 = performance.now();
    const now = read(rows, A.api, eA);
    const tA1 = performance.now();
    const w = rows.work;
    workDone += w.edges + w.nodes + w.lines + w.buses;
    leavesTaken += w.leaves;
    const freshRows = new StateRows(), full = read(freshRows, B.api, eB);
    msBounded += tA1 - tA0; msFull += performance.now() - tA1;
    reads++;
    workWhole += full.edges.length + full.nodes.length + full.lines.length;
    // the regions are what a fresh build from the same nodes and edges makes (so an undo gives the same ones back)
    const fresh = new Regions(rows.regions.cap);
    fresh.sync(A.api.nodes_info(), A.api.edges_info());
    if (fresh.shape() !== rows.regions.shape()) { failures++; console.log(`FAIL  seed ${seed} step ${step} ${kind}: the regions differ from a fresh build (${rows.regions.size} leaves against ${fresh.size}): ${shapeDifference(rows.regions.shape(), fresh.shape())}`); break; }
    rowsTotal += now.edges.length + now.nodes.length + now.lines.length;
    const old = new Set([...before.edges, ...before.nodes, ...before.lines]);
    for (const k of ['edges', 'nodes', 'lines']) for (const r of now[k]) if (old.has(r)) rowsKept++;
    // the one-pass cost sums are the two passes' (T-4299: kept per record, summed exactly, so to a part in 1e9; the kept
    // money against the same from nothing to the bit is `kept_check`), and the two models agree on them
    const cA = A.api.costs(), cB = B.api.costs();
    const near = (x, y) => Math.abs(x - y) <= 1e-9 * Math.max(Math.abs(x), Math.abs(y), 1e-6);
    // (model A keeps the water under its nodes, B asks the mask every time; total_cost and built_cost
    // ask every time as well, in two passes; the quote is read from both, in step, after the rows)
    const qA = A.api.blueprint_quote(), qB = B.api.blueprint_quote();
    const kept = A.api.kept_check(env.periodHours);
    const dc = kept ? `T-4299: the kept money differs: ${kept}` : !near(cA[0], A.api.total_cost()) || !near(cA[1], A.api.built_cost()) ? `costs() ${cA} against total_cost ${A.api.total_cost()} and built_cost ${A.api.built_cost()}` : !Object.is(cA[0], cB[0]) || !Object.is(cA[1], cB[1]) ? `the models' costs differ: ${cA} against ${cB}` : qA.length !== qB.length || qA.some((v, i) => !Object.is(v, qB[i])) ? `the models' construct-all quotes differ: ${Array.from(qA).slice(0, 14)} against ${Array.from(qB).slice(0, 14)}` : null;
    if (dc) { failures++; console.log(`FAIL  seed ${seed} step ${step} ${kind}: ${dc}`); break; }
    // (the quotes above ran trials, which note the lines they recompute)
    const dt2 = tables ? tablesDifference(rows, A.api, 'after the read and the quotes\' trials') : null;
    if (dt2) { failures++; console.log(`FAIL  seed ${seed} step ${step} ${kind}: ${dt2}`); break; }
    const phasesNow = rows.phases(A.api);
    const dp = phaseDifference(phasesNow, B.api.phases());
    if (phasesNow === lastPhases) phasesSame++;
    lastPhases = phasesNow;
    const d = (SELF === 'phases' ? null : rows.tracksDiffer(freshRows) ?? firstDifference(now, full) ?? (JSON.stringify(now) === JSON.stringify(full) ? null : 'serialised rows differ')) ?? (dp ? `the phase tables differ: ${dp}` : null);
    if (d) {
      failures++;
      console.log(`${SELF ? 'detected' : 'FAIL'}  seed ${seed} step ${step} ${kind} (${r === 0 ? 'applied' : 'refused'}): ${d}`);
      break;
    }
    // (its own random points: the edits stay the ones each seed always made)
    const dn = SELF ? null : await nearDifference(now, A.api, rng(seed * 7907 + step));
    if (dn) { failures++; console.log(`FAIL  seed ${seed} step ${step} ${kind}: ${dn}`); break; }
    before = now;
  }
  leavesEnd = rows.regions.size;
  if (!SELF) leftDone(seed, rows, A, B, eA, eB);
}

/** T-7575's case, for the seed's models: a stop click whose train work is done but not read, then the same stop again (which
 * gives a left line's stamp back) or two more clicks with the last taken back, and a rows state. It must leave the lines only
 * the train work moved as they were, and the full read after must be a fresh one's. */
function leftDone(seed, rows, A, B, eA, eB) {
  const both = (what, f) => {
    const r = f(A.api), rB = f(B.api);
    if (r === rB) return r;
    console.log(`FAIL  seed ${seed} left lines, ${what}: the two models answered ${r} and ${rB}`);
    failures++;
    return null;
  };
  const settle = () => { for (const a of [A.api, B.api]) a.settle_owed(); };
  const compare = (what) => {
    const now = read(rows, A.api, eA), full = read(new StateRows(), B.api, eB);
    reads++;
    const d = firstDifference(now, full) ?? phaseDifference(rows.phases(A.api), B.api.phases());
    if (d) { console.log(`FAIL  seed ${seed} left lines, ${what}: ${d}`); failures++; }
    return d ? null : now;
  };
  // (built, so that lines run; and each line clicked shares its track with one more, whose trains its stops move)
  both('construct all', (a) => a.construct_all());
  settle();
  let was = compare('before');
  if (!was) return;
  const ids = was.lines.filter((l) => l.ok && l.running && !l.bus && l.stops.length >= 4).slice(0, 4).map((l) => l.id);
  for (const id of ids) {
    both(`line ${id}'s mate`, (a) => a.set_line_with_trains(a.new_line_id(), a.line_stops(id), 6, 6, 3, 8, 0x3366cc, `Mate ${id}`));
  }
  settle();
  was = compare('mates added');
  if (!was) return;
  for (const [k, id] of ids.flatMap((x) => [x, x]).entries()) {
    const l = was.lines.find((x) => x.id === id);
    if (l.stops.length < 4) continue;
    const click = (stop) => both(`line ${l.id}`, (a) => a.toggle_stop(l.id, stop));
    const r = click(l.stops[1]);
    if (r === null) return;
    if (r !== 0) continue;
    settle();
    // (T-7859: the same stop clicked straight back only takes the click back; an edit in between makes it a click of its own)
    if (k % 2 === 0) both('its colour', (a) => a.set_line_look(l.id, a.line_name(l.id), a.line_colour(l.id) ^ 1));
    const next = k % 2 ? click(l.stops[2]) || click(l.stops[1]) || both('take back', (a) => (a.take_back(), 0)) : click(l.stops[1]);
    if (next === null || failures) return;
    if (next === 0 && A.api.owes()) {
      const st = was.nodes.find((n) => n.id === l.stops[1]);
      const some = read(rows, A.api, eA, { rect: [st.x - 3000, st.y - 3000, st.x + 3000, st.y + 3000] });
      const kept = new Map(was.lines.map((x) => [x.id, x]));
      const moved = some.lines.find((x) => rows.left.has(x.id) && kept.get(x.id) !== x);
      if (moved || rows.left.has(l.id)) { console.log(`FAIL  seed ${seed} left lines: line ${moved?.id ?? l.id} ${moved ? 'was left with another row' : 'was clicked and left'}`); failures++; return; }
      read(new StateRows(), B.api, eB);
      if (rows.left.size) leftReads[k % 2 ? 'back' : 'click']++;
    }
    settle();
    was = compare(`line ${l.id} after ${k % 2 ? 'a click taken back' : 'a second click'}`);
    if (!was) return;
  }
}

/** T-4130's case, for the seed's models: the last read, or null on a failure. A built junction's crossing taken away
 * far from it: a line through it is broken by deleting its track farthest from the junction, so no edit touches the
 * junction or its region and only the line's no longer counting (its path kept) clears the crossing. An attempt that
 * reroutes the line, or leaves the crossing, is undone and the next junction tried. */
function crossDone(seed, rows, A, B, eA, eB, before) {
  // (a read with no edit first: the one after a load carries every line's track into the next)
  let last = read(rows, A.api, eA);
  const at = new Map(before.nodes.map((n) => [n.id, n]));
  const ends = new Map(before.edges.map((e) => [e.id, e]));
  const lines = before.lines.filter((l) => l.ok && !A.api.is_bus(l.id) && !A.api.is_ferry(l.id)).map((l) => ({ id: l.id, edges: [...A.api.line_path(l.id)].map((v) => v >> 1) }));
  const through = (n) => lines.filter((l) => l.edges.some((e) => ends.get(e)?.a === n || ends.get(e)?.b === n));
  // (a blueprint junction shows its crossing with no line); the fewest lines first
  const cands = before.nodes.filter((n) => n.crosses && n.builtPorts >= 3).map((n) => ({ n, ls: through(n.id) })).filter((c) => c.ls.length).sort((p, q) => p.ls.length - q.ls.length || p.n.id - q.n.id);
  crossJunctions += cands.length ? 1 : 0;
  const compare = (what) => {
    const now = read(rows, A.api, eA), full = read(new StateRows(), B.api, eB);
    reads++;
    const d = firstDifference(now, full);
    if (d) { console.log(`FAIL  seed ${seed} crossing case, ${what}: ${d}`); failures++; return null; }
    last = now;
    return full;
  };
  for (const { n, ls } of cands.slice(0, 8)) {
    const l = ls[(seed - 1) % ls.length];
    const far = (e) => { const r = ends.get(e), a = at.get(r.a), b = at.get(r.b); return Math.hypot((a.x + b.x) / 2 - n.x, (a.y + b.y) / 2 - n.y); };
    // (track with no station at either end: a station's would be trimmed and the path move with it)
    const plain = l.edges.filter((x) => { const r = ends.get(x); return at.get(r.a).platform === 0 && at.get(r.b).platform === 0; });
    if (!plain.length) continue;
    const e = plain.reduce((p, q) => (far(q) > far(p) ? q : p));
    const r = A.api.delete_edge(e), rB = B.api.delete_edge(e);
    if (r !== rB) { console.log(`FAIL  seed ${seed} crossing case: the two models answered ${r} and ${rB}`); failures++; return null; }
    if (r !== 0) continue;
    const full = compare(`junction ${n.id}, line ${l.id} broken at edge ${e} ${far(e).toFixed(0)} m away`);
    if (!full) return null;
    const broken = !full.lines.find((x) => x.id === l.id)?.ok, cleared = !full.nodes.find((x) => x.id === n.id)?.crosses;
    if (process.env.VERBOSE) console.log('crossing case: junction', n.id, 'of', cands.length, 'line', l.id, 'edge', e, Math.round(far(e)), 'm away; line broken', broken, 'crossing cleared', cleared);
    if (broken && cleared) { crossCleared++; return last; }
    A.api.undo(); B.api.undo();
    if (!compare('undone')) return null;
  }
  return last;
}

const total = (o) => Object.values(o).reduce((a, b) => a + b, 0);
console.log(`${reads} reads over ${SEEDS} seeds; edits applied ${total(applied)} (${Object.entries(applied).map(([k, v]) => `${k} ${v}`).join(', ')}); refused ${total(refused)}`);
if (SELF) {
  console.log(`${failures ? 'PASS' : 'FAIL'}  incremental-state-rows self-test (${SELF}): ${failures ? 'the check fails when the list of changes is held back' : 'the check did not notice the held-back list'}`);
  process.exit(failures ? 0 : 1);
}
const keptShare = rowsKept / Math.max(1, rowsTotal);
// (the crossing case must have happened where the save has a built junction with a crossing: Asia's has, New York's none)
const bad = failures || (STEPS > 6 && !blocksPriced) || keptShare < 0.9 || phasesSame === 0 || (crossJunctions > 0 && crossCleared === 0) || !leftReads.click || !leftReads.back;
console.log(`T-4113 work: ${workDone} records read again of ${workWhole} (${(100 * workDone / Math.max(1, workWhole)).toFixed(1)}%), regions of at most ${StateRows.regionCap} stations (${leavesEnd} at the end, ${(leavesTaken / Math.max(1, reads)).toFixed(1)} read again per read); a bounded read ${(msBounded / Math.max(1, reads)).toFixed(1)} ms against a fresh full one's ${(msFull / Math.max(1, reads)).toFixed(1)} ms (the check's env); ${focusReads} focus reads, ${focusDeferred} of them left regions for the next read; ${leftReads.click} rows states after a second stop click and ${leftReads.back} after a click taken back left lines`);
console.log(`${bad ? 'FAIL' : 'PASS'}  incremental-state-rows (${SETUP}): ${reads} incremental reads equal a full read; ${blocksPriced} terrain blocks re-priced track; ${crossCleared} of ${SEEDS} seeds cleared a junction's crossing from far away${crossJunctions ? '' : ' (the save has no built junction with a crossing)'}; ${(100 * keptShare).toFixed(1)}% of the rows were the kept ones (the cache is used); the phase tables equal the whole ones and were the kept array in ${phasesSame} of ${reads}; ${tableChecks} kept line tables equal the model's; ${nearChecks} nearest nodes from the page's grids equal a scan's`);
process.exit(bad ? 1 : 0);
