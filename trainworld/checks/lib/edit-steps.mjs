// Worker bundler and edit sequence for edit-work.mjs.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { gunzipSync } from 'node:zlib';
import { pathToFileURL } from 'node:url';

export function readSaveFile(savePath) {
  const buf = fs.readFileSync(savePath);
  if (buf.length >= 2 && buf[0] === 0x1f && buf[1] === 0x8b) {
    const raw = gunzipSync(buf);
    const n = raw.readUInt32LE(4);
    const header = JSON.parse(raw.subarray(8, 8 + n).toString('utf8'));
    return { saveBytes: raw.subarray(8 + n), loadLevel: header.level ?? 0 };
  }
  return { saveBytes: buf, loadLevel: undefined };
}

export async function bundleWorker(appDir) {
  const { build } = await import(pathToFileURL(path.join(appDir, 'node_modules/vite/dist/node/index.js')).href);
  const app = path.resolve(appDir).replace(/\\/g, '/');
  const spec = [
    `export { StateRows } from '${app}/src/workers/stateRows.ts';`,
    `export { PlatformLines } from '${app}/src/workers/platformLines.ts';`,
    `export { movedPaths, NEED_SETTLE } from '${app}/src/workers/clockPatchLines.ts';`,
    `export { makeFrame } from '${app}/src/game/frame.ts';`,
    `export { EDGE_COL, EDGE_INFO_STRIDE, LINE_COL, LINE_INFO_STRIDE, NODE_COL, NODE_INFO_STRIDE } from '${app}/src/workers/infoRows.ts';`,
    `export { ROW, runRowsOf } from '${app}/src/map/runRows.ts';`,
  ].join('\n');
  const bundle = await build({
    configFile: false, logLevel: 'silent',
    plugins: [{ name: 'worker-entry', resolveId(id) { if (id.endsWith('worker-entry')) return '\0worker-entry'; }, load(id) { if (id === '\0worker-entry') return spec; } }],
    build: { write: false, minify: false, lib: { entry: 'worker-entry', formats: ['es'] } },
  });
  const out = (Array.isArray(bundle) ? bundle[0] : bundle).output;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tw-editsteps-'));
  process.on('exit', () => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch {} });
  fs.writeFileSync(path.join(dir, 'package.json'), '{"type":"module"}');
  for (const o of out) {
    fs.mkdirSync(path.dirname(path.join(dir, o.fileName)), { recursive: true });
    fs.writeFileSync(path.join(dir, o.fileName), o.type === 'chunk' ? o.code : o.source);
  }
  const entry = out.find(o => o.type === 'chunk' && o.isEntry);
  const url = pathToFileURL(path.join(dir, entry.fileName)).href;
  const mod = await import(url);
  return { mod, output: out };
}

/** A terrain file (sim `cost::ClassGrid`) of one class, 0 to 3, over the whole degree block round a point. */
export function terrainBlock(lon, lat, cls) {
  const N = 240, b = Buffer.alloc(24);
  b.write('TWT1', 'latin1');
  b.writeUInt32LE(N, 4);
  b.writeUInt32LE(N, 8);
  b.writeInt32LE(Math.floor(lon + 180) * N, 12);
  b.writeInt32LE(Math.floor(lat + 90) * N, 16);
  b.writeUInt32LE(N, 20);
  const run = [cls];
  let n = N * N;
  for (; n > 0x7f; n >>= 7) run.push((n & 0x7f) | 0x80);
  return new Uint8Array(Buffer.concat([b, Buffer.from([...run, n])]));
}

/** `playerSave`: the save is a player's. The first edit after loading is made 200 km from every line and told to its
 * `onFirst({ retimed, lines })` (how many of the lines had their times changed), the made network goes on the clear ground nearest
 * the busiest track, a waypoint is added halfway along the busiest line, the one with most stops and the loop with most stops, and
 * a stop of the busiest line is clicked, then twice in a row, its `onRows({ noted, read, left })` told
 * the lines the first of the two noted and those the second's rows state read and left. A terrain block lands on a
 * blueprint piece 200 km from every line before the line, platform and level edits. */
export function runCity({ TrackApi, saveBytes, loadLevel, mod, measure, playerSave }) {
  const { StateRows, PlatformLines, movedPaths, NEED_SETTLE, makeFrame,
    EDGE_COL, EDGE_INFO_STRIDE, LINE_COL, LINE_INFO_STRIDE, NODE_COL, NODE_INFO_STRIDE, ROW, runRowsOf } = mod;

  const api = new TrackApi(-73.985, 40.758, true);
  if (loadLevel !== undefined) api.set_load_level(loadLevel);
  if (!api.load(saveBytes)) throw new Error('Failed to load save');
  api.set_cash(1e12);
  api.set_now(43200);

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
  const postedLines = new Map();
  let postedRead;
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
          const { edges } = rows.touchedRows(api, env, edgeIds, nodeIds);
          // Count the patch's WASM reads even though the harness never draws it.
          for (const edge of edges) api.edge_render(edge.id);
          if (edges.length) api.rail_polylines_of(Uint32Array.from(new Set(edges.map(e => e.id))));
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
    rows.phases(api, api.profile_meta());

    const since = postedRead !== undefined && rows.lastRead !== undefined ? rows.log.since(postedRead) : null;
    const ids = since?.ids[2];
    if (ids) {
      for (const id of ids) {
        const line = rows.lineNow(id);
        if (line) postedLines.set(id, line);
        else postedLines.delete(id);
      }
    } else {
      postedLines.clear();
      for (const line of lines) postedLines.set(line.id, line);
    }
    postedRead = rows.lastRead !== undefined ? rows.lastRead + 1 : undefined;
    rows.phasesPosted();
  };

  const edit = (name, op) => measure(name, () => {
    const r = op(api);
    if (r !== 0) throw new Error(`${name}: ${api.issue_kinds()}`);
    syncState(true);
  });
  const editAndUndo = (name, op, afterEdit) => {
    edit(name, op);
    afterEdit?.();
    edit(`${name}-undo`, a => a.undo());
  };
  const trial = (name, hover, op) => {
    // (a tree from before hovers paused has no `pointer_paused`)
    if (hover) measure(`${name}-hover`, () => { do hover(api); while (api.pointer_paused?.()); });
    editAndUndo(name, op);
    edit(`${name}-redo`, a => a.redo());
    if (api.undo() !== 0) throw new Error(`${name} restore undo: ${api.issue_kinds()}`);
    syncState(false);
  };

  const live = () => {
    const ei = api.edges_info(), out = new Set();
    for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) out.add(ei[i]);
    return out;
  };
  const addedSince = (before) => [...live()].filter(e => !before.has(e));
  const lay = (pts, n) => {
    const before = live();
    if (api.add_route(Float64Array.from(pts), new Float64Array(), n, false) !== 0) {
      throw new Error(`setup route: ${api.issue_kinds()}`);
    }
    const [e] = addedSince(before);
    if (e === undefined) throw new Error('setup route added no edge');
    return e;
  };
  const edgeB = (e) => api.edges_info_of(Uint32Array.of(e))[EDGE_COL.b];
  const free = (x, y) => [0, 0, x, y, 0];
  const atNode = (n) => [1, n, 0, 0, 0];
  const on = (e, x, y) => [2, e, x, y, 0];
  const ends = (a, b) => [...a, ...b];

  /** each line's phase tables, which hold every train's times */
  const lineTimes = () => {
    const li = api.lines_info(), out = new Map();
    for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) out.set(li[i], api.line_phases(li[i]).slice());
    return out;
  };
  let farX = Infinity, farY = Infinity;
  {
    syncState(false);
    const before = lineTimes(), ni = api.nodes_info();
    for (let i = 0; i < ni.length; i += NODE_INFO_STRIDE) { farX = Math.min(farX, ni[i + NODE_COL.x]); farY = Math.min(farY, ni[i + NODE_COL.y]); }
    farY -= 200000;
    const far = Float64Array.of(0, 0, farX, farY, 0, 0, 0, farX + 3000, farY, 0);
    edit('first-far', a => a.add_route(far, new Float64Array(), 2, false));
    const after = lineTimes();
    let retimed = 0;
    for (const [id, t] of before) {
      const now = after.get(id);
      if (now?.length !== t.length || t.some((v, k) => !Object.is(v, now[k]))) retimed++;
    }
    playerSave.onFirst?.({ retimed, lines: before.size });
    if (api.undo() !== 0) throw new Error(`first-far undo: ${api.issue_kinds()}`);
    syncState(false);
  }

  const runningOn = new Map();
  const li0 = api.lines_info();
  let busyLine = -1, busyLineTrains = -1, busyLineTph = -1, busyLineStops = null;
  const longest = { line: -1, n: 0 }, longestLoop = { line: -1, n: 0 };
  for (let i = 0; i < li0.length; i += LINE_INFO_STRIDE) {
    if (li0[i + LINE_COL.running] !== 1) continue;
    const id = li0[i];
    const pathIds = api.line_path(id);
    const seen = new Set();
    for (const p of pathIds) {
      const e = p >> 1;
      if (!seen.has(e)) { seen.add(e); runningOn.set(e, (runningOn.get(e) ?? 0) + 1); }
    }
    if (li0[i + LINE_COL.ok] === 1 && pathIds.length > 0) {
      const st = api.line_stops(id);
      for (const x of st[0] === st[st.length - 1] ? [longest, longestLoop] : [longest]) if (st.length > x.n) { x.line = id; x.n = st.length; }
      if (st.length >= 3) {
        const tr = li0[i + LINE_COL.trains];
        const tph = li0[i + LINE_COL.tph];
        if (
          tr > busyLineTrains ||
          (tr === busyLineTrains && (tph > busyLineTph || (tph === busyLineTph && (st.length > (busyLineStops?.length ?? 0) || (st.length === (busyLineStops?.length ?? 0) && id < busyLine)))))
        ) {
          busyLine = id; busyLineTrains = tr; busyLineTph = tph; busyLineStops = Array.from(st);
        }
      }
    }
  }
  const ei0 = api.edges_info();
  let busy = -1, bestRun = -1, bestLen = -1;
  for (let i = 0; i < ei0.length; i += EDGE_INFO_STRIDE) {
    const e = ei0[i];
    if (ei0[i + EDGE_COL.built] !== 1 || api.edge_kind(e) !== 0) continue;
    const rc = runningOn.get(e) ?? 0, len = Math.floor(ei0[i + EDGE_COL.length]);
    if (rc > bestRun || (rc === bestRun && (len > bestLen || (len === bestLen && e < busy)))) {
      busy = e; bestRun = rc; bestLen = len;
    }
  }
  if (bestRun <= 0) throw new Error('No busy running regular edge');
  const er = api.edge_render(busy);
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

  /** The nearest ground to the busiest track with nothing built on it, for the made network: its x = 0, and its y. */
  const clearSite = () => {
    const CELL = 2000, taken = new Set();
    for (let i = 0; i < ei0.length; i += EDGE_INFO_STRIDE) {
      const p = api.edge_render(ei0[i]);
      for (let k = 3; k < p.length; k += 3) {
        const n = Math.ceil(Math.hypot(p[k] - p[k - 3], p[k + 1] - p[k - 2]) / 1000) || 1;
        for (let j = 0; j <= n; j++) taken.add(`${Math.floor((p[k - 3] + (p[k] - p[k - 3]) * j / n) / CELL)},${Math.floor((p[k - 2] + (p[k + 1] - p[k - 2]) * j / n) / CELL)}`);
      }
    }
    const cx = Math.floor(bx / CELL), cy = Math.floor(by / CELL);
    const clear = (i, j) => { for (let u = -2; u <= 4; u++) for (let v = -2; v <= 4; v++) if (taken.has(`${i + u},${j + v}`)) return false; return true; };
    for (let r = 0; r <= 200; r++) for (let i = -r; i <= r; i++) for (let j = -r; j <= r; j += Math.abs(i) === r ? 1 : 2 * r || 1) {
      if (clear(cx + i, cy + j)) return [(cx + i) * CELL, (cy + j) * CELL];
    }
    throw new Error('no clear ground within 400 km of the busiest track');
  };
  const [x, y] = clearSite();
  const straight = (dy) => ends(free(x - 3000, y + dy), free(x + 5000, y + dy));
  // (only the made network is constructed, never the player's own blueprints)
  const beforeSite = live();
  const main = lay(straight(0), 2);
  const end = edgeB(main);
  const beside = lay(straight(30), 2);
  const stationEdge = lay(straight(60), 2);
  const placeStation = (edge, sx, sy, name) => {
    if (api.add_station_as(2, edge, sx, sy, 200, name, 0, 2, sx, sy) !== 0) throw new Error(api.issue_kinds());
    return api.last_stations()[0];
  };
  const near = placeStation(stationEdge, x, y + 60, 'Near');
  const host = lay(straight(3000), 2);
  const joint = edgeB(host);
  const tail = lay(ends(atNode(joint), free(x + 7000, y + 3000)), 1);
  if (api.construct(Uint32Array.from(addedSince(beforeSite)), Uint32Array.of(near)) !== 0) throw new Error(`build: ${api.issue_kinds()}`);
  syncState(false);

  const route = (name, pts, n, flying) => {
    api.set_route_ramp(flying);
    const p = Float64Array.from(pts), empty = new Float64Array();
    trial(name, a => a.preview_route(p, empty, n, flying), a => a.add_route(p, empty, n, flying));
    api.set_route_ramp(false);
  };
  const station = (name, e, sx, sy) => trial(
    name,
    a => a.preview_station_as(2, e, sx, sy, 200, 0, 2, sx, sy),
    a => a.add_station_as(2, e, sx, sy, 200, name, 0, 2, sx, sy),
  );

  route('open', straight(5000), 2, false);
  route('extend', ends(atNode(end), free(x + 6000, y)), 2, false);
  route('branch', ends(on(busy, bx, by), free(bx + 600 * Math.cos(bh + 0.4), by + 600 * Math.sin(bh + 0.4))), 2, false);
  station('station', main, x, y);
  station('beside', beside, x, y + 30);
  route('crossing', ends(free(x + 2000, y - 500), free(x + 2000, y + 500)), 2, false);
  const xo = Float64Array.from(ends(on(main, x + 1500, y + 2), on(main, x + 1700, y - 2)));
  const pick = a => a.set_route_pick(Float64Array.of(main, 0, 4500, main, 1, 4700));
  trial('crossover', a => { pick(a); return a.preview_route(xo, new Float64Array(), 1, false); },
    a => { pick(a); return a.add_route(xo, new Float64Array(), 1, false); });
  route('flyover', ends(on(main, x + 1000, y), free(x + 3500, y - 1500)), 2, true);
  route('merge', ends(atNode(joint), on(tail, x + 5500, y + 3000)), 1, false);
  api.set_route_kind(4);
  route('busway', straight(5000), 2, false);
  api.set_route_kind(0);
  trial('drag', a => a.preview_move_node(end, x + 5100, y), a => a.move_node(end, x + 5100, y));
  trial('delete', a => a.removal_report(Uint32Array.of(main), new Uint8Array(), new Uint32Array(), new Uint32Array(), 0xffffffff), a => a.delete_edge(main));

  const ly = y + 7000;
  const beforeLine = live();
  lay(straight(7000), 2);
  const stops = [];
  for (const dx of [-2000, 0, 2000]) {
    const sx = x + dx;
    const ni = api.nodes_info(), nxy = new Map();
    for (let i = 0; i < ni.length; i += NODE_INFO_STRIDE) nxy.set(ni[i], [ni[i + NODE_COL.x], ni[i + NODE_COL.y]]);
    const ei = api.edges_info();
    let hit = -1;
    for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) {
      const pa = nxy.get(ei[i + EDGE_COL.a]), pb = nxy.get(ei[i + EDGE_COL.b]);
      if (Math.abs(pa[1] - ly) < 1 && Math.abs(pb[1] - ly) < 1 && Math.min(pa[0], pb[0]) - 1 <= sx && sx <= Math.max(pa[0], pb[0]) + 1) {
        hit = ei[i]; break;
      }
    }
    if (hit < 0) throw new Error(`no edge at (${sx}, ${ly})`);
    stops.push(placeStation(hit, sx, ly, `Stop ${dx}`));
  }
  syncState(false);
  const line = api.new_line_id();
  const make = a => a.set_line_with_trains(line, Uint32Array.of(stops[0], stops[2]), 2, 2, 1, 20, 120, 4, 0xcc3333, 'Local');
  trial('planned', null, make);
  if (make(api) !== 0) throw new Error(api.issue_kinds());
  syncState(false);
  const hoverStop = a => a.click_path(line, stops[1]);
  const toggleStop = a => a.toggle_stop(line, stops[1]);
  trial('planned-stop', hoverStop, toggleStop);
  const pieces = addedSince(beforeLine);
  edit('construct', a => a.construct(Uint32Array.from(pieces), Uint32Array.from(stops)));
  trial('running-stop', hoverStop, toggleStop);
  let next = 0xffffffff;
  edit('new-line', a => {
    next = a.new_line_id();
    return a.set_line_with_trains(next, Uint32Array.from(stops), 2, 2, 1, 20, 120, 4, 0xcc3333, 'Express');
  });
  edit('delete-line', a => a.remove_line(next));
  edit('copy-line', a => a.copy_line(line, a.new_line_id(), 'Copy', undefined, undefined, undefined));

  {
    if (busyLine < 0 || !busyLineStops || busyLineStops.length < 3) {
      throw new Error('No running rail line with at least 3 stops for busy-stop');
    }
    const midStop = busyLineStops[Math.floor(busyLineStops.length / 2)];
    trial('busy-stop', a => a.click_path(busyLine, midStop), a => a.toggle_stop(busyLine, midStop));
    // The click before has its train work done but not read when the next one comes: the next one's rows state.
    const clickBefore = () => {
      if (api.toggle_stop(busyLine, midStop) !== 0) throw new Error(`stop click: ${api.issue_kinds()}`);
      while (api.settle_owed_step()) {}
      api.settle_owed();
    };
    clickBefore();
    // (T-7859: the same stop clicked straight back only takes the click back; an edit in between makes it a click of its own)
    if (api.set_line_look(busyLine, api.line_name(busyLine), api.line_colour(busyLine) ^ 1) !== 0) throw new Error(`look: ${api.issue_kinds()}`);
    const noted = api.peek_noted_lines().length;
    measure('next-stop-rows', () => {
      if (api.toggle_stop(busyLine, midStop) !== 0) throw new Error(`stop click: ${api.issue_kinds()}`);
      rows.bind(api, FRAME);
      rows.begin(api, { rect: [bx - 3000, by - 3000, bx + 3000, by + 3000] });
      pl.sync(rows.edges(api), rows.changes(0), (id) => rows.edgeNow(id));
      const nodes = rows.nodes(api, env);
      pl.setLines(rows.lines(api, env, nodes), rows.changes(2), (id) => rows.lineNow(id));
    });
    playerSave.onRows?.({ noted, read: rows.work.lines, left: rows.left?.size ?? 0 });
    syncState(false);
    for (const [name, id] of [['busy-waypoint', busyLine], ['long-waypoint', longest.line], ['loop-waypoint', longestLoop.line]]) {
      if (id < 0) continue;
      const own = runRowsOf(api.line_run_rows(id))?.own ?? [];
      if (!own.length) throw new Error(`${name}: no run rows for line ${id}`);
      const i = ((own.length / ROW) >> 1) * ROW;
      const via = [id, own[i], own[i + 1], (own[i + 2] + own[i + 3]) / 2];
      trial(name, a => a.via_path(...via), a => a.add_line_via(...via));
    }
    const blueprint = lay([...free(farX, farY), ...free(farX + 3000, farY)], 2);
    syncState(false);
    const block = terrainBlock(...makeFrame({ kind: 'merc', lon: 0, lat: 0 }).toLonLat(farX + 1500, farY), 3);
    // A build from before T-7737 has `blueprint_cost`, which the clock worker asked here.
    const unbuilt = (a) => { if (a.blueprint_cost) return a.blueprint_cost(); const [total, built] = a.costs(); return total - built; };
    measure('ground', () => {
      const was = unbuilt(api);
      if (!api.add_terrain(block)) throw new Error('ground: the block was refused');
      if (!(unbuilt(api) > was)) throw new Error('ground: the block moved no price');
      syncState(false);
    });

    const name = api.line_name(busyLine), colour = api.line_colour(busyLine);
    editAndUndo('line-color', a => a.set_line_look(busyLine, name, colour ^ 0xffffff));
    editAndUndo('line-rename', a => a.set_line_look(busyLine, name + ' 2', colour));

    const changeSides = (step, node, afterEdit) => {
      // Both test stations have one group and a single-sided platform on the first track.
      const picture = api.station_picture(node);
      const right = picture[0], platform = picture[10], edges = picture[15];
      if (picture[2] !== node || !(platform >= 0) || (edges !== 1 && edges !== 4)) {
        throw new Error(`${step}: expected a single-sided platform`);
      }
      editAndUndo(step, a => a.set_platform_edges(node, platform, right, 1, 1), afterEdit);
    };
    changeSides('built-platform-sides', stops[1], () => measure('blueprint-quote', () => api.blueprint_quote()));
    editAndUndo('blueprint-level', a => a.set_edges_level(Uint32Array.of(blueprint), 1));
    const plannedStation = placeStation(blueprint, farX + 1500, farY, 'Far');
    syncState(false);
    changeSides('blueprint-platform-sides', plannedStation);
  }

  api.free();
}
