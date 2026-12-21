// Count the same edit on one, two and four copies of NYC, in sim and worker. Run node trainworld/checks/edit-size.mjs.
// --write creates reach-known.json once (or seeds a newly added side). Thereafter it only removes resolved edit/function pairs.
import fs from 'node:fs';
import inspector from 'node:inspector';
import os from 'node:os';
import path from 'node:path';
import v8 from 'node:v8';
import { spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { maps } from './twpaths.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const limits = { TW_SIZE_RATIO: '1.5', TW_SIZE_FLOOR: '16' };
const known = path.join(here, 'reach-known.json');
const sides = ['sim', 'worker'];

function sim() {
  const venv = path.join(maps(), 'venv', 'Scripts', 'python.exe');
  const python = process.env.TW_PYTHON || (fs.existsSync(venv) ? venv : 'python');
  const r = spawnSync(python, ['tools/agent_cargo.py', 'save-size'], {
    cwd: path.dirname(here), stdio: 'inherit', windowsHide: true, env: { ...process.env, ...limits },
  });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error('Simulation coverage failed');
  const dir = path.resolve(here, '../sim/target/save-size/counts');
  const rows = [], unstable = {};
  for (const line of fs.readFileSync(path.join(dir, 'windows.txt'), 'utf8').trimEnd().split(/\r?\n/)) {
    const [edit, bytes, indices] = line.split(' ');
    if (indices) unstable[`sim:${edit}`] = indices.split(',');
    if (+bytes) rows.push({ side: 'sim', file: 'allocator', function: 'bytes', edit, growth: +bytes });
    const file = path.join(dir, edit + '.json');
    if (!fs.existsSync(file)) continue;
    for (const [src, name, at, growth] of JSON.parse(fs.readFileSync(file, 'utf8'))) {
      rows.push({ side: 'sim', file: src, function: name, line: at, edit, growth });
    }
  }
  return { rows, unstable };
}

function copiedCityHash() {
  const nyc = fs.readFileSync(path.resolve(here, '../T-007-real-nyc.save'));
  const util = fs.readFileSync(path.resolve(here, '../sim/src/track/wasm/tests/util.rs'));
  let h = 0xcbf29ce484222325n;
  const mask = 0xffffffffffffffffn, prime = 0x100000001b3n;
  const update = (buf) => { for (const b of buf) h = ((h ^ BigInt(b)) * prime) & mask; };
  update(nyc);
  h = ((h ^ 0xffn) * prime) & mask;
  update(util);
  return h.toString(16).padStart(16, '0');
}

const B64 = new Int8Array(128).fill(-1);
for (let i = 0; i < 64; i++) B64['ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.charCodeAt(i)] = i;

function makeLocator(code, map) {
  const starts = [0];
  for (let i = 0; i < code.length; i++) if (code.charCodeAt(i) === 10) starts.push(i + 1);
  const sources = (map?.sources ?? []).map(s => {
    const norm = s.replace(/\\/g, '/');
    const i1 = norm.indexOf('app/src/');
    if (i1 >= 0) return norm.slice(i1);
    const i2 = norm.indexOf('src/');
    return i2 >= 0 ? 'app/' + norm.slice(i2) : norm;
  });
  const lines = [];
  let src = 0, srcLine = 0, srcCol = 0;
  for (const segs of (map?.mappings || '').split(';')) {
    const row = [];
    let genCol = 0;
    if (segs) {
      for (const seg of segs.split(',')) {
        let i = 0;
        const vals = [];
        while (i < seg.length) {
          let v = 0, shift = 0, b;
          do { b = B64[seg.charCodeAt(i++)]; v |= (b & 31) << shift; shift += 5; } while (b & 32);
          vals.push(v & 1 ? -(v >> 1) : v >> 1);
        }
        if (vals.length >= 4) {
          genCol += vals[0]; src += vals[1]; srcLine += vals[2]; srcCol += vals[3];
          row.push([genCol, src, srcLine + 1]);
        } else if (vals.length >= 1) {
          genCol += vals[0];
        }
      }
    }
    lines.push(row);
  }
  return (offset) => {
    let lo = 0, hi = starts.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (starts[mid] <= offset) lo = mid; else hi = mid - 1; }
    const col = offset - starts[lo];
    const row = lines[lo];
    if (!row?.length) return null;
    let a = 0, b = row.length - 1;
    while (a < b) { const m = (a + b + 1) >> 1; if (row[m][0] <= col) a = m; else b = m - 1; }
    const file = sources[row[a][1]];
    return file && file.startsWith('app/src/') ? { file, line: row[a][2] } : null;
  };
}

async function bundleWorker() {
  const { build } = await import(pathToFileURL(path.resolve(here, '../app/node_modules/vite/dist/node/index.js')).href);
  const app = path.resolve(here, '../app').replace(/\\/g, '/');
  const spec = [
    `export { StateRows } from '${app}/src/workers/stateRows.ts';`,
    `export { PlatformLines } from '${app}/src/workers/platformLines.ts';`,
    `export { movedPaths, NEED_SETTLE } from '${app}/src/workers/clockPatchLines.ts';`,
    `export { railsByPiece } from '${app}/src/workers/railPolylines.ts';`,
    `export { drawnEdge, isApart } from '${app}/src/map/networkEdges.ts';`,
    `export { EDGE_COL, EDGE_INFO_STRIDE, LINE_COL, LINE_INFO_STRIDE, NODE_COL, NODE_INFO_STRIDE } from '${app}/src/workers/infoRows.ts';`,
  ].join('\n');
  const bundle = await build({
    configFile: false, logLevel: 'silent',
    plugins: [{ name: 'worker-entry', resolveId(id) { if (id.endsWith('worker-entry')) return '\0worker-entry'; }, load(id) { if (id === '\0worker-entry') return spec; } }],
    build: { write: false, minify: false, sourcemap: true, lib: { entry: 'worker-entry', formats: ['es'] } },
  });
  const out = (Array.isArray(bundle) ? bundle[0] : bundle).output;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tw-editsize-'));
  process.on('exit', () => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch {} });
  fs.writeFileSync(path.join(dir, 'package.json'), '{"type":"module"}');
  for (const o of out) {
    fs.mkdirSync(path.dirname(path.join(dir, o.fileName)), { recursive: true });
    fs.writeFileSync(path.join(dir, o.fileName), o.type === 'chunk' ? o.code : o.source);
  }
  const entry = out.find(o => o.type === 'chunk' && o.isEntry);
  const mapAsset = out.find(o => o.fileName === entry.fileName + '.map');
  const map = entry.map ?? (mapAsset ? JSON.parse(String(mapAsset.source)) : null);
  const url = pathToFileURL(path.join(dir, entry.fileName)).href;
  const mod = await import(url);
  return { mod, url, locate: makeLocator(entry.code, map) };
}

function post(session, method, params) {
  let out, err;
  session.post(method, params, (e, r) => { err = e; out = r; });
  if (err) throw err;
  return out;
}

function valueBytes(v) {
  if (ArrayBuffer.isView(v) || v instanceof ArrayBuffer) return v.byteLength;
  if (typeof v === 'string') return Buffer.byteLength(v);
  if (Array.isArray(v)) return v.length * 8;
  return 0;
}

export async function worker() {
  const { mod, url, locate } = await bundleWorker();
  const { StateRows, PlatformLines, movedPaths, NEED_SETTLE, railsByPiece, drawnEdge, isApart,
    EDGE_COL, EDGE_INFO_STRIDE, LINE_COL, LINE_INFO_STRIDE, NODE_COL, NODE_INFO_STRIDE } = mod;
  const wasmMod = await import(pathToFileURL(path.resolve(here, '../app/src/wasm/track/sim.js')).href);
  await wasmMod.default({ module_or_path: fs.readFileSync(path.resolve(here, '../app/src/wasm/track/sim_bg.wasm')) });
  const { TrackApi } = wasmMod;

  const hash = copiedCityHash();
  const saveDir = path.join(maps(), 'artifacts', 'trainworld', 'save-size');
  const ratio = +limits.TW_SIZE_RATIO, floor = +limits.TW_SIZE_FLOOR;
  const delta = (a, b, c) => { const d = c - b; return d > floor && d > ratio * (b - a) ? d : 0; };

  const session = new inspector.Session();
  session.connect();
  post(session, 'Profiler.enable');
  post(session, 'Profiler.startPreciseCoverage', { callCount: true, detailed: true });

  const takeCounts = () => {
    const { result } = post(session, 'Profiler.takePreciseCoverage');
    const counts = new Map();
    for (const s of result) {
      if (s.url !== url) continue;
      for (const fn of s.functions) {
        const name = fn.functionName || '<anon>';
        for (const r of fn.ranges) {
          if (r.count > 0) counts.set(`${name}\0${r.startOffset}\0${r.endOffset}`, r.count);
        }
      }
    }
    return counts;
  };

  function runCity(copies) {
    const savePath = path.join(saveDir, `nyc-x${copies}-${hash}.save`);
    if (!fs.existsSync(savePath)) throw new Error(`Missing cached save ${savePath}`);
    const rawApi = new TrackApi(-73.985, 40.758, true);
    if (!rawApi.load(fs.readFileSync(savePath))) throw new Error(`Failed to load ${savePath}`);
    rawApi.set_cash(1e12);
    rawApi.set_now(43200);

    let active = false, returnedBytes = 0, postedBytes = 0;
    const api = new Proxy(rawApi, {
      get(target, prop, receiver) {
        const val = Reflect.get(target, prop, target);
        if (typeof val !== 'function') return val;
        return function (...args) {
          const res = val.apply(target, args);
          if (active) returnedBytes += valueBytes(res);
          return res;
        };
      },
    });

    const rows = new StateRows();
    const pl = new PlatformLines();
    const env = {
      lngLat: (x, y) => [x / 1000, y / 1000],
      periodHours: new Float64Array([4, 6, 4, 4, 6]),
      platformLine: (a, id, x, y, platform) => pl.of(a, id, x, y, platform, 1),
      platformLineNow: (a, id, x, y, platform, changed) => pl.peekOf(a, id, x, y, platform, 1, changed),
      busRow: (a, id, nodes) => {
        const r = a.bus_route(id), st = a.bus_stops(id), stops = [];
        for (let k = 0; k + 7 < st.length; k += 8) {
          const x = { id: st[k], x: st[k + 1], y: st[k + 2], kind: st[k + 4], station: st[k + 5] };
          stops.push(x);
          if (x.station < 0 && !nodes.some(n => n.id === x.id)) nodes.push({ id: x.id, x: x.x, y: x.y, platform: 0, bus: true });
        }
        return { built: r[0] === 1, route: Array.from(r), stops, street: Array.from(a.bus_street(id)), roadM: a.bus_road_m(id) };
      },
    };
    const postedEdges = new Map(), postedNodes = new Map(), postedLines = new Map();
    let postedRead = undefined, lastPhases = null;
    const FRAME = 'frame';

    const syncState = (withPatch) => {
      if (withPatch && postedRead !== undefined) {
        const t = api.peek_touched();
        if (t[0] !== 0xffffffff && t.length - 1 <= 2000) {
          const ne = t[0], edgeIds = t.subarray(1, 1 + ne), nodeIds = t.subarray(1 + ne);
          const newRow = (li, i) => rows.newLineRow(api, env, li, i);
          let moved = movedPaths(api, postedLines, undefined, newRow);
          if (moved === NEED_SETTLE) {
            while (api.settle_owed_step()) {}
            api.settle_owed();
            moved = movedPaths(api, postedLines, undefined, newRow);
          }
          if (typeof moved !== 'string') {
            const { edges, nodes } = rows.touchedRows(api, env, edgeIds, nodeIds);
            const liveE = new Set(edges.map(e => e.id)), liveN = new Set(nodes.map(n => n.id));
            const pts = edges.map(e => new Float32Array(api.edge_render(e.id)));
            const rawRails = edges.length ? railsByPiece(api.rail_polylines_of(Uint32Array.from(liveE))) : undefined;
            const draw = edges.map((e, i) => {
              if (e.kind === 4) return null;
              const r = rawRails?.get(e.id);
              return r && r.tracks.length === e.tracks
                ? drawnEdge(isApart(e), pts[i], r.tracks.map(p => new Float32Array(p)), r.order)
                : null;
            });
            const patch = {
              edges, nodes,
              goneEdges: Array.from(edgeIds).filter(id => !liveE.has(id)),
              goneNodes: Array.from(nodeIds).filter(id => !liveN.has(id)),
              pts, draw,
              ...(moved.lines.length ? { lines: moved.lines } : {}),
              ...(moved.goneLines.length ? { goneLines: moved.goneLines } : {}),
              ...(moved.newLines.length ? { newLines: moved.newLines } : {}),
            };
            if (active) postedBytes += v8.serialize(patch).byteLength;
          }
        }
      }
      while (api.settle_owed_step()) {}
      api.settle_owed();
      rows.bind(api, FRAME);
      rows.begin(api);
      const edges = rows.edges(api);
      pl.sync(edges, rows.changes(0), (id) => rows.edgeNow(id));
      const nodes = rows.nodes(api, env);
      const lines = rows.lines(api, env, nodes);
      pl.setLines(lines, rows.changes(2), (id) => rows.lineNow(id));
      const phases = rows.phases(api, api.profile_meta());

      const since = postedRead !== undefined && rows.lastRead !== undefined ? rows.log.since(postedRead) : null;
      const diff = (list, map, ids, nowFn) => {
        const changed = [], gone = [];
        if (ids) {
          for (const id of ids) {
            const r = nowFn(id), was = map.get(id);
            if (r) { if (r !== was) { changed.push(r); map.set(id, r); } }
            else if (was) { map.delete(id); gone.push(id); }
          }
        } else {
          const seen = new Set();
          for (const r of list) {
            seen.add(r.id);
            if (map.get(r.id) !== r) { changed.push(r); map.set(r.id, r); }
          }
          for (const id of map.keys()) if (!seen.has(id)) { map.delete(id); gone.push(id); }
        }
        return { changed, gone };
      };
      const de = diff(edges, postedEdges, since?.ids[0], id => rows.edgeNow(id));
      const dn = diff(nodes, postedNodes, since?.ids[1], id => rows.nodeNow(id));
      const dl = diff(lines, postedLines, since?.ids[2], id => rows.lineNow(id));
      postedRead = rows.lastRead !== undefined ? rows.lastRead + 1 : undefined;
      const phasesChanged = phases !== lastPhases;
      lastPhases = phases;
      rows.phasesPosted();
      if (active) {
        postedBytes += v8.serialize({
          edges: de, nodes: dn, lines: dl,
          ...(phasesChanged ? { phases } : {}),
        }).byteLength;
      }
    };

    const windows = [];
    const measure = (name, fn) => {
      returnedBytes = 0; postedBytes = 0;
      takeCounts();
      active = true;
      fn();
      active = false;
      const counts = takeCounts();
      windows.push({ name, counts, returnedBytes, postedBytes });
    };
    const edit = (name, op) => measure(name, () => {
      const r = op(api);
      if (r !== 0) throw new Error(`${name}: ${rawApi.issues()}`);
      syncState(true);
    });
    const trial = (name, hover, op) => {
      if (hover) measure(`${name}-hover`, () => {
        const res = hover(api);
        if (res !== undefined) postedBytes += v8.serialize(res).byteLength;
      });
      edit(name, op);
      edit(`${name}-undo`, a => a.undo());
      edit(`${name}-redo`, a => a.redo());
      if (rawApi.undo() !== 0) throw new Error(`${name} restore undo: ${rawApi.issues()}`);
      syncState(false);
    };

    const live = () => {
      const ei = rawApi.edges_info(), out = new Set();
      for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) out.add(ei[i]);
      return out;
    };
    const lay = (pts, n) => {
      const before = live();
      if (rawApi.add_route(Float64Array.from(pts), new Float64Array(), n, false) !== 0) {
        throw new Error(`setup route: ${rawApi.issues()}`);
      }
      for (const e of live()) if (!before.has(e)) return e;
      throw new Error('setup route added no edge');
    };
    const edgeB = (e) => rawApi.edges_info_of(Uint32Array.of(e))[EDGE_COL.b];
    const free = (x, y) => [0, 0, x, y, 0];
    const atNode = (n) => [1, n, 0, 0, 0];
    const on = (e, x, y) => [2, e, x, y, 0];
    const ends = (a, b) => [...a, ...b];

    // Find busiest built regular edge, breaking ties towards the first copy.
    const runningOn = new Map();
    const li0 = rawApi.lines_info();
    for (let i = 0; i < li0.length; i += LINE_INFO_STRIDE) {
      if (li0[i + LINE_COL.running] !== 1) continue;
      const seen = new Set();
      for (const p of rawApi.line_path(li0[i])) {
        const e = p >> 1;
        if (!seen.has(e)) { seen.add(e); runningOn.set(e, (runningOn.get(e) ?? 0) + 1); }
      }
    }
    const ei0 = rawApi.edges_info();
    let busy = -1, bestRun = -1, bestLen = -1;
    for (let i = 0; i < ei0.length; i += EDGE_INFO_STRIDE) {
      const e = ei0[i];
      if (ei0[i + EDGE_COL.built] !== 1 || rawApi.edge_kind(e) !== 0) continue;
      const rc = runningOn.get(e) ?? 0, len = Math.floor(ei0[i + EDGE_COL.length]);
      if (rc > bestRun || (rc === bestRun && (len > bestLen || (len === bestLen && e < busy)))) {
        busy = e; bestRun = rc; bestLen = len;
      }
    }
    if (bestRun <= 0) throw new Error('No busy running regular edge');
    const er = rawApi.edge_render(busy);
    let totalLen = 0;
    for (let k = 3; k < er.length; k += 3) totalLen += Math.hypot(er[k] - er[k - 3], er[k + 1] - er[k - 2]);
    let acc = 0, bx = er[0], by = er[1], bh = 0;
    for (let k = 3; k < er.length; k += 3) {
      const dx = er[k] - er[k - 3], dy = er[k + 1] - er[k - 2], seg = Math.hypot(dx, dy);
      if (acc + seg >= totalLen / 2) {
        const t = seg > 0 ? (totalLen / 2 - acc) / seg : 0;
        bx = er[k - 3] + dx * t; by = er[k - 2] + dy * t; bh = Math.atan2(dy, dx);
        break;
      }
      acc += seg;
    }

    const ni0 = rawApi.nodes_info();
    let minY = 0;
    for (let i = 0; i < ni0.length; i += NODE_INFO_STRIDE) if (ni0[i + NODE_COL.y] < minY) minY = ni0[i + NODE_COL.y];
    const y = minY - 15000;
    const straight = (dy) => ends(free(-3000, y + dy), free(5000, y + dy));
    const main = lay(straight(0), 2);
    const end = edgeB(main);
    const beside = lay(straight(30), 2);
    const stationEdge = lay(straight(60), 2);
    if (rawApi.add_station_as(2, stationEdge, 0, y + 60, 200, 'Near', 0, 2, 0, y + 60) !== 0) throw new Error(rawApi.issues());
    const near = rawApi.last_stations()[0];
    const host = lay(straight(3000), 2);
    const joint = edgeB(host);
    const tail = lay(ends(atNode(joint), free(7000, y + 3000)), 1);
    const nodeY = new Map();
    const ni1 = rawApi.nodes_info();
    for (let i = 0; i < ni1.length; i += NODE_INFO_STRIDE) nodeY.set(ni1[i], ni1[i + NODE_COL.y]);
    const built = [];
    const ei1 = rawApi.edges_info();
    for (let i = 0; i < ei1.length; i += EDGE_INFO_STRIDE) {
      if (nodeY.get(ei1[i + EDGE_COL.a]) < y + 4000) built.push(ei1[i]);
    }
    if (rawApi.construct(Uint32Array.from(built), Uint32Array.of(near)) !== 0) throw new Error(`build: ${rawApi.issues()}`);
    syncState(false);

    const route = (name, pts, n, flying) => {
      rawApi.set_route_ramp(flying);
      const p = Float64Array.from(pts), empty = new Float64Array();
      trial(name, a => a.preview_route(p, empty, n, flying), a => a.add_route(p, empty, n, flying));
      rawApi.set_route_ramp(false);
    };
    const station = (name, e, sx, sy) => trial(
      name,
      a => a.preview_station_as(2, e, sx, sy, 200, 0, 2, sx, sy),
      a => a.add_station_as(2, e, sx, sy, 200, name, 0, 2, sx, sy),
    );

    route('open', straight(5000), 2, false);
    route('extend', ends(atNode(end), free(6000, y)), 2, false);
    route('branch', ends(on(busy, bx, by), free(bx + 600 * Math.cos(bh + 0.4), by + 600 * Math.sin(bh + 0.4))), 2, false);
    station('station', main, 0, y);
    station('beside', beside, 0, y + 30);
    route('crossing', ends(free(2000, y - 500), free(2000, y + 500)), 2, false);
    const xo = Float64Array.from(ends(on(main, 1500, y + 2), on(main, 1700, y - 2)));
    const pick = a => a.set_route_pick(Float64Array.of(main, 0, 4500, main, 1, 4700));
    trial('crossover', a => { pick(a); return a.preview_route(xo, new Float64Array(), 1, false); },
      a => { pick(a); return a.add_route(xo, new Float64Array(), 1, false); });
    route('flyover', ends(on(main, 1000, y), free(3500, y - 1500)), 2, true);
    route('merge', ends(atNode(joint), on(tail, 5500, y + 3000)), 1, false);
    rawApi.set_route_kind(4);
    route('busway', straight(5000), 2, false);
    rawApi.set_route_kind(0);
    trial('drag', a => a.preview_move_node(end, 5100, y), a => a.move_node(end, 5100, y));
    trial('delete', a => a.removal_spans(Uint32Array.of(main), new Uint32Array(), new Uint32Array(), false), a => a.delete_edge(main));

    const ly = y + 7000;
    lay(straight(7000), 2);
    const stops = [];
    for (const sx of [-2000, 0, 2000]) {
      const ni = rawApi.nodes_info(), nxy = new Map();
      for (let i = 0; i < ni.length; i += NODE_INFO_STRIDE) nxy.set(ni[i], [ni[i + NODE_COL.x], ni[i + NODE_COL.y]]);
      const ei = rawApi.edges_info();
      let hit = -1;
      for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) {
        const pa = nxy.get(ei[i + EDGE_COL.a]), pb = nxy.get(ei[i + EDGE_COL.b]);
        if (Math.abs(pa[1] - ly) < 1 && Math.abs(pb[1] - ly) < 1 && Math.min(pa[0], pb[0]) - 1 <= sx && sx <= Math.max(pa[0], pb[0]) + 1) {
          hit = ei[i]; break;
        }
      }
      if (hit < 0) throw new Error(`no edge at (${sx}, ${ly})`);
      if (rawApi.add_station_as(2, hit, sx, ly, 200, `Stop ${sx}`, 0, 2, sx, ly) !== 0) throw new Error(rawApi.issues());
      stops.push(rawApi.last_stations()[0]);
    }
    syncState(false);
    const line = rawApi.new_line_id();
    const make = a => a.set_line_with_trains(line, Uint32Array.of(stops[0], stops[2]), 2, 2, 1, 20, 120, 4, 0xcc3333, 'Local');
    trial('planned', null, make);
    if (make(rawApi) !== 0) throw new Error(rawApi.issues());
    syncState(false);
    const hoverStop = a => a.click_path(line, stops[1]);
    const toggleStop = a => a.toggle_stop(line, stops[1]);
    trial('planned-stop', hoverStop, toggleStop);
    const ni2 = rawApi.nodes_info(), ny2 = new Map();
    for (let i = 0; i < ni2.length; i += NODE_INFO_STRIDE) ny2.set(ni2[i], ni2[i + NODE_COL.y]);
    const pieces = [];
    const ei2 = rawApi.edges_info();
    for (let i = 0; i < ei2.length; i += EDGE_INFO_STRIDE) {
      if (Math.abs(ny2.get(ei2[i + EDGE_COL.a]) - ly) < 1) pieces.push(ei2[i]);
    }
    edit('construct', a => a.construct(Uint32Array.from(pieces), Uint32Array.from(stops)));
    trial('running-stop', hoverStop, toggleStop);
    let next = 0xffffffff;
    edit('new-line', a => {
      next = a.new_line_id();
      return a.set_line_with_trains(next, Uint32Array.from(stops), 2, 2, 1, 20, 120, 4, 0xcc3333, 'Express');
    });
    edit('delete-line', a => a.remove_line(next));
    edit('copy-line', a => a.copy_line(line, a.new_line_id(), 'Copy', undefined, undefined, undefined));

    rawApi.free();
    return windows;
  }

  function repeat(copies) {
    console.log(`Worker NYC x${copies}, two runs`);
    const a = runCity(copies), b = runCity(copies);
    if (a.length !== b.length) throw new Error('window count mismatch');
    return a.map((w, i) => {
      const o = b[i];
      if (w.name !== o.name) throw new Error(`window name mismatch: ${w.name} vs ${o.name}`);
      const stable = new Map(), unstableKeys = new Set();
      for (const k of new Set([...w.counts.keys(), ...o.counts.keys()])) {
        const va = w.counts.get(k) ?? 0, vb = o.counts.get(k) ?? 0;
        if (va === vb) stable.set(k, va); else unstableKeys.add(k);
      }
      return {
        name: w.name,
        counts: stable,
        unstableKeys,
        returnedBytes: w.returnedBytes === o.returnedBytes ? w.returnedBytes : -1,
        postedBytes: w.postedBytes === o.postedBytes ? w.postedBytes : -1,
      };
    });
  }

  // Warm up V8 compilation before taking repeated coverage counts.
  runCity(1);
  const [one, two, four] = [1, 2, 4].map(repeat);
  post(session, 'Profiler.stopPreciseCoverage');
  post(session, 'Profiler.disable');
  session.disconnect();

  const rows = [], unstable = {};
  for (let i = 0; i < one.length; i++) {
    const x = one[i], y = two[i], z = four[i];
    const editName = x.name;
    const bad = new Set([...x.unstableKeys, ...y.unstableKeys, ...z.unstableKeys]);
    const allKeys = new Set([...x.counts.keys(), ...y.counts.keys(), ...z.counts.keys()]);
    for (const k of allKeys) {
      if (bad.has(k)) continue;
      const g = delta(x.counts.get(k) ?? 0, y.counts.get(k) ?? 0, z.counts.get(k) ?? 0);
      if (!g) continue;
      const [fnName, startStr] = k.split('\0');
      const loc = locate(+startStr);
      if (!loc) continue;
      rows.push({ side: 'worker', file: loc.file, function: fnName, line: loc.line, edit: editName, growth: g });
    }
    const checkBytes = (file, fnName, a, b, c) => {
      if (a < 0 || b < 0 || c < 0) { bad.add(`${file}:${fnName}`); return; }
      const g = delta(a, b, c);
      if (g) rows.push({ side: 'worker', file, function: fnName, edit: editName, growth: g });
    };
    checkBytes('wasm', 'returned-bytes', x.returnedBytes, y.returnedBytes, z.returnedBytes);
    checkBytes('post', 'posted-bytes', x.postedBytes, y.postedBytes, z.postedBytes);
    if (bad.size) unstable[`worker:${editName}`] = [...bad];
  }
  return { rows, unstable };
}

function owner({ edit, file }) {
  if (edit === 'compact') return 'occasional pool compaction after discarded spans';
  if (/^(crossover|flyover|merge)/.test(edit)) return 'T-6565';
  if (/^(station|beside)/.test(edit)) return 'T-6566, T-7231';
  if (/^(construct|new-line|delete-line|copy-line)/.test(edit) || file.includes('/world/')) return 'T-6567';
  return 'unassigned';
}

const key = r => JSON.stringify([r.side, r.file, r.function, r.edit]);
const describe = r => `${r.side} ${r.file}${r.line ? ':' + r.line : ''} ${r.function} ${r.edit}`;

// Stable keys omit line numbers and magnitudes so a source move leaves the list alone.
function compare(rows, write) {
  const previous = fs.existsSync(known) ? JSON.parse(fs.readFileSync(known, 'utf8')) : null;
  if (!previous && !write) throw new Error('Missing reach-known.json. Use --write to create it.');
  const prevSides = new Set(previous?.sides ?? []);
  const addedSides = sides.filter(s => !prevSides.has(s));
  const removedSides = (previous?.sides ?? []).filter(s => !sides.includes(s));
  if (previous && (removedSides.length || (!write && addedSides.length))) throw new Error('Coverage sides changed');
  const old = new Map();
  for (const { edits, ...entry } of previous?.entries ?? []) {
    for (const edit of edits) old.set(key({ ...entry, edit }), { ...entry, edit });
  }
  const groups = new Map(), added = [];
  for (const row of rows) {
    const prior = old.get(key(row));
    if (previous && !prior && prevSides.has(row.side)) {
      added.push(row);
      continue;
    }
    old.delete(key(row));
    const { side, file, function: name, edit } = row;
    const task = prior?.owner ?? owner(row);
    const id = JSON.stringify([side, file, name, task]);
    if (!groups.has(id)) groups.set(id, { side, file, function: name, owner: task, edits: [] });
    groups.get(id).edits.push(edit);
  }
  if (write && (!previous || old.size || addedSides.length)) {
    const entries = [...groups.values()].map(g => JSON.stringify({ ...g, edits: g.edits.sort() }));
    fs.writeFileSync(known, `{\n  "sides": ${JSON.stringify(sides)},\n  "entries": [\n    ${entries.join(',\n    ')}\n  ]\n}\n`);
    console.log(`Wrote ${entries.length} groups to ${known}`);
  }
  for (const r of added) console.error('New growth:', describe(r));
  for (const r of old.values()) console.error(write ? 'Removed:' : 'Resolved (run --write):', describe(r));
  if (added.length || (!write && old.size)) process.exitCode = 1;
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length === 1 && args[0] === '--limits') return console.log(JSON.stringify(limits));
  if (args.length && (args.length !== 1 || args[0] !== '--write')) throw new Error('Expected only optional --write');
  const s = sim();
  const w = await worker();
  const rows = [...s.rows, ...w.rows];
  const unstable = { ...s.unstable, ...w.unstable };
  const worst = new Map();
  for (const r of rows) if (!worst.has(key(r)) || worst.get(key(r)).growth < r.growth) worst.set(key(r), r);
  const ranked = [...worst.values()].sort((a, b) => b.growth - a.growth || key(a).localeCompare(key(b)));
  const dir = path.join(maps(), 'artifacts', 'trainworld', 'save-size');
  fs.mkdirSync(dir, { recursive: true });
  const result = path.join(dir, `growth-${Date.now()}-${process.pid}.json`);
  fs.writeFileSync(result, JSON.stringify({ sides, ranked, unstable }));
  console.log(`Growth from x2 to x4, worst first. Unstable counters by edit in ${result}`);
  for (const r of ranked) console.log(r.growth, describe(r));
  // HashMap seeds vary between processes, even when both repeats agree on allocated bytes.
  const blocks = ranked.filter(r => r.file !== 'allocator');
  console.log(`${blocks.length} growing edit/function pairs, ${ranked.length - blocks.length} allocation increases (report only), ${Object.keys(unstable).length} windows with unstable counters`);
  compare(blocks, args.includes('--write'));
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
