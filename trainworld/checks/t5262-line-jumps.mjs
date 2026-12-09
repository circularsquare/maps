// T-5262: Systematic rendered line polyline discontinuity detector across junctions, merges,
// crossovers, and offset tracks. Evaluates the exact shader-rendered line positions at zoomed-in
// (t=1, bandOn=0), mid-zoom (z=14, bandOn=1, t=0), and zoomed-out (z=12, bandOn=1, t=0) for:
//   (1) cross-junction continuity between consecutive path entries (forward and return runs),
//   (2) intra-edge segment continuity (base and band-shifted),
//   (3) zoomed-in line-on-track alignment (every line stroke vertex/midpoint lies on a track rail).
//
// Run from maps: node trainworld/checks/t5262-line-jumps.mjs [--verbose] [--real]
import { readFileSync } from 'node:fs';
import init, { TrackApi } from '../app/src/wasm/track/sim.js';
import { loadApp } from './lib.mjs';

const VERBOSE = process.argv.includes('--verbose');

// Minimal DOM shims for app modules imported via loadApp
globalThis.location = { search: '' };
globalThis.document = {
  visibilityState: 'visible',
  documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } },
  addEventListener() {},
  fonts: { ready: Promise.resolve() },
};

await init({ module_or_path: readFileSync(new URL('../app/src/wasm/track/sim_bg.wasm', import.meta.url)) });

const app = await loadApp(`
  export { networkFromState, newNetCache } from '@app/src/map/network.ts';
  export { StateRows } from '@app/src/workers/stateRows.ts';
  export { BAND_RANGE, BAND_M_RANGE, BAND_STRIDE } from '@app/src/map/bandConstants.ts';
  export { HALF_GAP_M, setDrawParams } from '@app/src/map/trackStrokes.ts';
  export { kAtY, makeAnchor, setAnchor, toLocal } from '@app/src/map/geo.ts';
  export { F_HOLE } from '@app/src/map/strokeSlots.ts';
  export { F_TURNBACK } from '@app/src/map/networkTypes.ts';
  export { backPathOf } from '@app/src/map/runRows.ts';
  export { railsByPiece } from '@app/src/workers/railPolylines.ts';
`);

const {
  networkFromState,
  newNetCache,
  StateRows,
  BAND_RANGE,
  BAND_M_RANGE,
  BAND_STRIDE,
  setDrawParams,
  kAtY,
  makeAnchor,
  setAnchor,
  toLocal,
  F_HOLE,
  F_TURNBACK,
  backPathOf,
  railsByPiece,
} = app;

// Keep app drawing constants synced with WASM
const ORIGIN_LNG = -74.0;
const ORIGIN_LAT = 40.72;
setAnchor(makeAnchor(ORIGIN_LNG, ORIGIN_LAT, 0));

// Simple local frame matching TrackApi(ORIGIN_LNG, ORIGIN_LAT, true)
const R_EARTH = 6371008.8;
const RAD = Math.PI / 180;
const COS_LAT = Math.cos(ORIGIN_LAT * RAD);
const frame = {
  toLonLat(x, y) {
    return [ORIGIN_LNG + x / (R_EARTH * COS_LAT * RAD), ORIGIN_LAT + y / (R_EARTH * RAD)];
  },
  toLocal(lng, lat) {
    return [(lng - ORIGIN_LNG) * RAD * R_EARTH * COS_LAT, (lat - ORIGIN_LAT) * RAD * R_EARTH];
  },
};

const rowEnv = {
  lngLat: (x, y) => frame.toLonLat(x, y),
  periodHours: new Float64Array([4, 6, 4, 4, 6]),
  busRow: () => ({ built: false, route: [], stops: [], street: [], roadM: 0 }),
};

/** Build ClockState + NetworkBuffers from a TrackApi instance. */
function localPts(raw) {
  const out = new Float32Array(raw.length);
  for (let i = 0; i + 2 < raw.length; i += 3) {
    const [lng, lat] = frame.toLonLat(raw[i], raw[i + 1]);
    const [lx, ly] = toLocal(lng, lat);
    out[i] = lx;
    out[i + 1] = ly;
    out[i + 2] = raw[i + 2];
  }
  return out;
}

function buildNet(api) {
  if (TrackApi.draw_params) setDrawParams(TrackApi.draw_params());
  const rows = new StateRows();
  const read = rows.read(api, rowEnv, frame, new Map());
  const maxLine = read.lines.reduce((m, l) => Math.max(m, l.id), 0);
  const edgeParts = read.edges.map((e) => localPts(api.edge_render(e.id)));
  const rawRails = railsByPiece(api.rail_polylines());
  const edgeRails = read.edges.map((e) => {
    const r = e.kind === 4 ? undefined : rawRails.get(e.id);
    return r ? { tracks: r.tracks.map(localPts), keys: r.keys, order: r.order, leads: r.leads.map(localPts), leadBuilt: r.leadBuilt } : undefined;
  });
  const state = {
    edges: read.edges,
    nodes: read.nodes,
    lines: read.lines,
    buildings: [],
    facilities: [],
    zones: [],
    render: {
      phases: new Float32Array(0),
      meta: new Float32Array((maxLine + 1) * 32),
      samples: new Float32Array(0),
      lineTable: new Float32Array((maxLine + 1) * 8),
      edgeParts,
      edgeRails,
    },
    complexOf: new Map(),
    buildingLL: [],
  };
  const net = networkFromState(state, newNetCache(), false);
  return { state, net };
}

// --- Exact shader-matching rendered polyline evaluator ---

const S_BAND = BAND_RANGE / 32767;
const M_BAND = BAND_M_RANGE / 32767;

/** Unit left normal of segment (x0,y0)->(x1,y1) in local coords (y south). */
function leftNormal(x0, y0, x1, y1) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  if (len < 1e-12) return [0, -1];
  // Local y runs south, so left of (dx, dy) on ground is (+dy/len, -dx/len).
  return [dy / len, -dx / len];
}

/** Ground-metre distance between two local points. */
function distM(ax, ay, bx, by) {
  const k = kAtY((ay + by) * 0.5);
  return Math.hypot(bx - ax, by - ay) / k;
}

/** Distance in ground metres from point (px, py) to segment (ax,ay)-(bx,by) in local coords. */
function pointToSegM(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const l2 = dx * dx + dy * dy;
  const t = l2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l2)) : 0;
  return distM(px, py, ax + dx * t, ay + dy * t);
}

/**
 * Evaluate the rendered endpoint(s) of stroke segment `i` at `end` (0 = start, 1 = end).
 * - Zoomed in (`bandOn === 0, splitLanes === true`): returns 1 point if lane==0, else 2 rail points.
 * - Zoomed out (`bandOn > 0, splitLanes === false`): returns 1 ribbon point shifted by bandShift*lwM + bandM.
 */
function evalStrokeEnd(strokes, i, end, { bandOn, splitLanes, lwM, halfGapM }) {
  const o4 = i * 4;
  const x0 = strokes.seg[o4];
  const y0 = strokes.seg[o4 + 1];
  const x1 = strokes.seg[o4 + 2];
  const y1 = strokes.seg[o4 + 3];
  const px = end === 0 ? x0 : x1;
  const py = end === 0 ? y0 : y1;
  const [nx, ny] = leftNormal(x0, y0, x1, y1);
  const k = kAtY(py);
  const lv = strokes.lane ? strokes.lane[i * 2 + end] / 255 : 1;

  if (splitLanes) {
    if (lv <= 1e-4) return [[px, py]];
    const d = lv * halfGapM * k;
    return [
      [px + nx * d, py + ny * d],
      [px - nx * d, py - ny * d],
    ];
  }

  let shiftM = 0;
  if (bandOn > 0 && strokes.band) {
    const ob = i * BAND_STRIDE;
    const bs = strokes.band[ob + end] * S_BAND;
    const bm = strokes.band[ob + 4 + end] * M_BAND;
    shiftM = bandOn * (bs * lwM + bm);
  }
  const d = shiftM * k;
  return [[px + nx * d, py + ny * d]];
}

/**
 * True rendered discontinuity (ground metres) between the end of stroke `a` and the start of stroke `b`,
 * factoring out normal curve-bevel miter spread (`|shiftM| * |nrmB - nrmA|`) while catching every real
 * geometric gap, rail mismatch, band-shift step, or track-offset mismatch.
 */
function joinJumpM(strokes, a, b, z) {
  const oa = a * 4, ob = b * 4;
  const ax = strokes.seg[oa + 2], ay = strokes.seg[oa + 3];
  const bx = strokes.seg[ob], by = strokes.seg[ob + 1];
  const [nax, nay] = leftNormal(strokes.seg[oa], strokes.seg[oa + 1], ax, ay);
  const [nbx, nby] = leftNormal(bx, by, strokes.seg[ob + 2], strokes.seg[ob + 3]);
  let mx = nax + nbx, my = nay + nby;
  const ml = Math.hypot(mx, my);
  if (ml > 1e-6) { mx /= ml; my /= ml; } else { mx = nax; my = nay; }

  const ka = kAtY(ay), kb = kAtY(by);
  if (z.splitLanes) {
    const la = strokes.lane ? strokes.lane[a * 2 + 1] / 255 : 1;
    const lb = strokes.lane ? strokes.lane[b * 2] / 255 : 1;
    const da = la * z.halfGapM * ka, db = lb * z.halfGapM * kb;
    const ptsA = la <= 1e-4 ? [[ax, ay]] : [[ax + mx * da, ay + my * da], [ax - mx * da, ay - my * da]];
    const ptsB = lb <= 1e-4 ? [[bx, by]] : [[bx + mx * db, by + my * db], [bx - mx * db, by - my * db]];
    return railGapM(ptsA, ptsB);
  }

  const shiftOf = (i, end) => {
    if (!(z.bandOn > 0) || !strokes.band) return 0;
    const o = i * BAND_STRIDE;
    return z.bandOn * (strokes.band[o + end] * S_BAND * z.lwM + strokes.band[o + 4 + end] * M_BAND);
  };
  const sa = shiftOf(a, 1) * ka, sb = shiftOf(b, 0) * kb;
  return distM(ax + mx * sa, ay + my * sa, bx + mx * sb, by + my * sb);
}

/** Minimum distance between two sets of rendered endpoints (each 1 or 2 rails). */
function railGapM(ptsA, ptsB) {
  let best = Infinity;
  for (const [ax, ay] of ptsA) {
    for (const [bx, by] of ptsB) {
      const d = distM(ax, ay, bx, by);
      if (d < best) best = d;
    }
  }
  return best;
}

/** Evaluate track rails on edge `e` for zoomed-in alignment check. */
function trackRailsOfEdge(track, e, halfGapM) {
  const segs = [];
  for (let i = 0; i < track.count; i++) {
    if (track.edge[i] !== e) continue;
    const flags = track.flags[i];
    if ((flags & F_HOLE) !== 0) continue;
    const o4 = i * 4;
    const x0 = track.seg[o4], y0 = track.seg[o4 + 1];
    const x1 = track.seg[o4 + 2], y1 = track.seg[o4 + 3];
    const [nx, ny] = leftNormal(x0, y0, x1, y1);
    const k0 = kAtY(y0), k1 = kAtY(y1);
    const l0 = track.lane ? track.lane[i * 2] / 255 : 1;
    const l1 = track.lane ? track.lane[i * 2 + 1] / 255 : 1;
    const turnback = (flags & F_TURNBACK) !== 0;
    if (turnback) {
      const v0 = (2 * l0 - 1) * halfGapM * k0;
      const v1 = (2 * l1 - 1) * halfGapM * k1;
      // Shader: off -= nrm * lv * lane_off
      segs.push([x0 - nx * v0, y0 - ny * v0, x1 - nx * v1, y1 - ny * v1]);
    } else if (l0 <= 1e-4 && l1 <= 1e-4) {
      segs.push([x0, y0, x1, y1]);
    } else {
      const d0 = l0 * halfGapM * k0, d1 = l1 * halfGapM * k1;
      segs.push([x0 + nx * d0, y0 + ny * d0, x1 + nx * d1, y1 + ny * d1]);
      segs.push([x0 - nx * d0, y0 - ny * d0, x1 - nx * d1, y1 - ny * d1]);
    }
  }
  return segs;
}

/**
 * Inspect all rail lines in `net` for polyline discontinuities across:
 *   - zoom regimes (zoomed in, mid-zoom banded, zoomed out banded)
 *   - intra-edge segment joins
 *   - cross-junction consecutive path entries
 *   - zoomed-in line-on-track alignment
 */
function detectJumps(state, net, opts = {}) {
  const halfGapM = app.HALF_GAP_M;
  const juncTolM = opts.juncTolM ?? 0.35;
  const intraTolM = opts.intraTolM ?? 0.2;
  const trackTolM = opts.trackTolM ?? 0.45;
  const L = net.lines;
  const T = net.track;

  // Approximate line width in ground metres at mid-zoom (z=14) and zoomed-out (z=12)
  const zooms = [
    { name: 'in', bandOn: 0, splitLanes: true, lwM: 0, halfGapM },
    { name: 'mid', bandOn: 1, splitLanes: false, lwM: 18, halfGapM },
    { name: 'out', bandOn: 1, splitLanes: false, lwM: 60, halfGapM },
  ];

  // Group line strokes by line id, preserving stroke order
  const byLine = new Map();
  for (let i = 0; i < L.count; i++) {
    if ((L.flags[i] & F_HOLE) !== 0) continue;
    const id = L.colour[i];
    let arr = byLine.get(id);
    if (!arr) byLine.set(id, (arr = []));
    arr.push(i);
  }

  const edgeById = new Map(state.edges.map((e) => [e.id, e]));
  const trackCache = new Map();
  const railsFor = (e) => {
    let r = trackCache.get(e);
    if (!r) trackCache.set(e, (r = trackRailsOfEdge(T, e, halfGapM)));
    return r;
  };

  const issues = [];

  for (const line of state.lines) {
    if (!line.ok || line.bus) continue;
    const segs = byLine.get(line.id);
    if (!segs?.length) continue;

    // Group strokes into contiguous runs per edge (preserving exact stroke emission order)
    const runs = [];
    for (const idx of segs) {
      const e = L.edge[idx];
      const last = runs[runs.length - 1];
      if (last && last.edge === e) {
        // Check if geometrically joined to previous segment in this run
        const prev = last.segs[last.segs.length - 1];
        const gap = distM(L.seg[prev * 4 + 2], L.seg[prev * 4 + 3], L.seg[idx * 4], L.seg[idx * 4 + 1]);
        if (gap < 0.5) {
          last.segs.push(idx);
          continue;
        }
      }
      runs.push({ edge: e, segs: [idx] });
    }

    // 1. Intra-edge continuity within each run
    for (const run of runs) {
      for (let k = 0; k + 1 < run.segs.length; k++) {
        const a = run.segs[k];
        const b = run.segs[k + 1];
        for (const z of zooms) {
          const d = joinJumpM(L, a, b, z);
          if (d > intraTolM) {
            issues.push({
              kind: 'intra-edge',
              zoom: z.name,
              line: line.name ?? line.id,
              edge: run.edge,
              gapM: +d.toFixed(3),
            });
          }
        }
      }
    }

    // 2. Cross-junction continuity along planPath
    const planPath = line.planPath ?? line.path;
    // Map each planPath entry to its run(s) in order (forward entries come first in `segs`)
    let runCursor = 0;
    const entryRuns = [];
    for (let k = 0; k < planPath.length; k++) {
      const e = planPath[k] >> 1;
      const matched = [];
      // A cut entry can produce multiple contiguous runs on the same edge
      while (runCursor < runs.length && runs[runCursor].edge === e) {
        matched.push(runs[runCursor]);
        runCursor++;
        // Stop if the next planPath entry is the same edge
        if (k + 1 < planPath.length && (planPath[k + 1] >> 1) === e) break;
      }
      entryRuns.push(matched);
    }

    for (let k = 0; k + 1 < planPath.length; k++) {
      const ra = entryRuns[k];
      const rb = entryRuns[k + 1];
      if (!ra.length || !rb.length) continue;
      const lastSeg = ra[ra.length - 1].segs.at(-1);
      const firstSeg = rb[0].segs[0];
      const ea = planPath[k] >> 1;
      const eb = planPath[k + 1] >> 1;
      const edgeA = edgeById.get(ea);
      const node = edgeA ? ((planPath[k] & 1) === 1 ? edgeA.a : edgeA.b) : -1;
      for (const z of zooms) {
        const d = joinJumpM(L, lastSeg, firstSeg, z);
        if (d > juncTolM) {
          issues.push({
            kind: 'junction',
            zoom: z.name,
            line: line.name ?? line.id,
            edges: [ea, eb],
            node,
            gapM: +d.toFixed(3),
          });
        }
      }
    }

    // 3. Zoomed-in line-on-track alignment (start, mid, end of every line stroke on its edge)
    const zIn = zooms[0];
    for (const idx of segs) {
      const e = L.edge[idx];
      const rails = railsFor(e);
      if (!rails.length) continue;
      const p0s = evalStrokeEnd(L, idx, 0, zIn);
      const p1s = evalStrokeEnd(L, idx, 1, zIn);
      // Check start, end, and midpoint of each rail of this line stroke
      const samples = [];
      for (let r = 0; r < p0s.length; r++) {
        const a = p0s[r];
        const b = p1s[Math.min(r, p1s.length - 1)];
        samples.push(a, b, [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
      }
      let worst = 0;
      for (const [px, py] of samples) {
        let best = Infinity;
        for (const [ax, ay, bx, by] of rails) {
          const d = pointToSegM(px, py, ax, ay, bx, by);
          if (d < best) best = d;
        }
        if (best > worst) worst = best;
      }
      if (worst > trackTolM) {
        issues.push({
          kind: 'off-track',
          zoom: 'in',
          line: line.name ?? line.id,
          edge: e,
          gapM: +worst.toFixed(3),
        });
        break; // one report per line/edge is enough
      }
    }
  }

  return issues;
}

// --- TrackApi builder helpers ---

function newApi() {
  const api = new TrackApi(ORIGIN_LNG, ORIGIN_LAT, true);
  api.set_cash(1e9);
  return api;
}

import { gunzipSync } from 'node:zlib';
import { REAL_SAVE } from './lib.mjs';

function addRoute(api, a, b, tracks = 2, pis = [], flying = false) {
  const ends = new Float64Array([...a, ...b]);
  const res = api.add_route(ends, new Float64Array(pis), tracks, flying);
  if (res !== 0) throw new Error(`add_route(${tracks}t) failed (${res}): ${api.issue_kinds()}`);
}

const freeEnd = (x, y, level = 0) => [0, 0, x, y, level];
const nodeEnd = (id, x = 0, y = 0, level = 0) => [1, id, x, y, level];
const edgeEnd = (id, x, y, level = 0) => [2, id, x, y, level];

function nodesList(api) {
  const info = api.nodes_info();
  const out = [];
  // stride 10 (NODE_INFO_STRIDE): id, x, y, level, platform, ...
  for (let i = 0; i + 9 < info.length; i += 10) {
    out.push({ id: info[i], x: info[i + 1], y: info[i + 2], level: info[i + 3], platform: info[i + 4] });
  }
  return out;
}

function nearestNode(api, x, y) {
  let best = null, bestD = Infinity;
  for (const n of nodesList(api)) {
    const d = Math.hypot(n.x - x, n.y - y);
    if (d < bestD) { bestD = d; best = n; }
  }
  if (!best || bestD > 50) throw new Error(`No node near (${x}, ${y}), closest=${bestD.toFixed(1)}m`);
  return best.id;
}

function edgesList(api) {
  const info = api.edges_info();
  const out = [];
  // Read edge ids via StateRows for guaranteed schema match
  const read = new StateRows().read(api, rowEnv, frame, new Map());
  return read.edges;
}

function nearestEdge(api, x, y) {
  const edges = edgesList(api);
  const byNode = new Map(nodesList(api).map((n) => [n.id, n]));
  let best = null, bestD = Infinity;
  for (const e of edges) {
    const a = byNode.get(e.a), b = byNode.get(e.b);
    if (!a || !b) continue;
    const dx = b.x - a.x, dy = b.y - a.y, l2 = dx * dx + dy * dy;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - a.x) * dx + (y - a.y) * dy) / l2)) : 0;
    const d = Math.hypot(a.x + dx * t - x, a.y + dy * t - y);
    if (d < bestD) { bestD = d; best = e; }
  }
  if (!best) throw new Error(`No edge near (${x}, ${y})`);
  return best.id;
}

function addStationOnNode(api, nodeId, name, plat = 120) {
  const res = api.add_station(1, nodeId, 0, 0, plat, name);
  if (res !== 0) throw new Error(`add_station(node ${nodeId}, ${name}) failed (${res}): ${api.issue_kinds()}`);
}

function addStationOnEdge(api, edgeId, x, y, name, plat = 120) {
  const res = api.add_station(2, edgeId, x, y, plat, name);
  if (res !== 0) throw new Error(`add_station(edge ${edgeId}, ${name}) failed (${res}): ${api.issue_kinds()}`);
  return nearestNode(api, x, y);
}

function addLine(api, name, stops, colour = 0x6b8e23) {
  const id = api.new_line_id();
  const res = api.set_line_with_trains(id, new Uint32Array(stops), 2, 2, 2, 20, 60, 4, colour, name);
  if (res !== 0) {
    if (VERBOSE) console.log('  edges on fail:', edgesList(api).map((e) => ({ id: e.id, a: e.a, b: e.b, t: e.tracks, join: e.join, ow: e.oneWay, built: e.built, offs: e.offsets })));
    throw new Error(`set_line_with_trains(${name}) failed (${res}): ${api.issue_kinds()}`);
  }
  return id;
}

function buildAll(api) {
  const res = api.construct_all();
  if (res !== 0) throw new Error(`construct_all failed (${res}): ${api.issue_kinds()}`);
}

/** Add a single-track crossover between two slots on an east-west piece at x0..x1. */
function addXover(api, x0, x1, y = 0, slot0 = 0, slot1 = 1) {
  const e0 = nearestEdge(api, x0, y);
  const e1 = nearestEdge(api, x1, y);
  api.set_route_pick(new Float64Array([e0, slot0, x0, -1, e1, slot1, x1, -1]));
  addRoute(api, edgeEnd(e0, x0, y), edgeEnd(e1, x1, y), 1);
}

/** Set every track of an edge to two-way (way = 3) so branches can route both ways through a single junction. */
function makeTwoWay(api, edgeId) {
  const e = edgesList(api).find((x) => x.id === edgeId);
  if (!e) return;
  const es = new Uint32Array(e.tracks).fill(edgeId);
  const sl = Uint8Array.from({ length: e.tracks }, (_, s) => s);
  const ws = new Uint8Array(e.tracks).fill(3);
  api.set_tracks_way(es, sl, ws);
}

const scenarios = [
  {
    name: 'T1-merged-diagonal-single-into-double-shared',
    build() {
      const api = newApi();
      // Main double-track east-west trunk: x = 0..1600, y = 0
      addRoute(api, freeEnd(0, 0), freeEnd(1600, 0), 2);
      const eMain = nearestEdge(api, 800, 0);
      // Diagonal single rail merging into the double trunk at (800, 0) from (1500, 400)
      addRoute(api, edgeEnd(eMain, 800, 0), freeEnd(1500, 400), 1);
      const nW = nearestNode(api, 0, 0);
      const nE = nearestNode(api, 1600, 0);
      const nB = nearestNode(api, 1500, 400);
      addStationOnNode(api, nW, 'West');
      addStationOnNode(api, nE, 'East');
      addStationOnNode(api, nB, 'Branch');
      // Allow two-way running on the west trunk so Olive runs West <-> Branch
      makeTwoWay(api, nearestEdge(api, 400, 0));
      addLine(api, 'Trunk', [nW, nE], 0x2266cc);
      addLine(api, 'Olive', [nW, nB], 0x6b8e23);
      buildAll(api);
      return api;
    },
  },
  {
    name: 'T2-merged-diagonal-single-into-double-alone',
    build() {
      const api = newApi();
      addRoute(api, freeEnd(0, 0), freeEnd(1600, 0), 2);
      const eMain = nearestEdge(api, 800, 0);
      addRoute(api, edgeEnd(eMain, 800, 0), freeEnd(1500, 400), 1);
      const nW = nearestNode(api, 0, 0);
      const nB = nearestNode(api, 1500, 400);
      addStationOnNode(api, nW, 'West');
      addStationOnNode(api, nB, 'Branch');
      makeTwoWay(api, nearestEdge(api, 400, 0));
      addLine(api, 'Olive', [nW, nB], 0x6b8e23);
      buildAll(api);
      return api;
    },
  },
  {
    name: 'T3-auto-merge-single-into-double-oneway-loop',
    build() {
      const api = newApi();
      // Double track 0..800 -> single track 800..1600, plus a return loop south (with West on the loop)
      addRoute(api, freeEnd(0, 0), freeEnd(800, 0), 2);
      const nMid = nearestNode(api, 800, 0);
      addRoute(api, nodeEnd(nMid, 800, 0), freeEnd(1600, 0), 1);
      const nW = nearestNode(api, 0, 0);
      const nE = nearestNode(api, 1600, 0);
      addRoute(api, nodeEnd(nE, 1600, 0), freeEnd(800, -600), 1, [2000, 0, 200, 0, 2000, -600, 200, 0]);
      const nS = nearestNode(api, 800, -600);
      addRoute(api, nodeEnd(nS, 800, -600), nodeEnd(nW, 0, 0), 1, [-400, -600, 200, 0, -400, 0, 200, 0]);
      const nWst = addStationOnEdge(api, nearestEdge(api, 350, 0), 350, 0, 'West');
      const nEst = addStationOnEdge(api, nearestEdge(api, 1250, 0), 1250, 0, 'East');
      addStationOnNode(api, nS, 'South');
      addLine(api, 'Loop', [nWst, nEst, nS, nWst], 0xcc5522);
      addLine(api, 'Shuttle', [nWst, nEst], 0x6b8e23);
      buildAll(api);
      return api;
    },
  },
  {
    name: 'T4-diagonal-single-into-4track-bundle-shared',
    build() {
      const api = newApi();
      addRoute(api, freeEnd(0, 0), freeEnd(1600, 0), 4);
      const eMain = nearestEdge(api, 800, 0);
      // Branch south off the outer eastbound track (slot 3, -6m)
      addRoute(api, edgeEnd(eMain, 800, -6), freeEnd(1500, -400), 1);
      const nB = nearestNode(api, 1500, -400);
      const eW = nearestEdge(api, 250, 0);
      const eE = nearestEdge(api, 1350, 0);
      if (api.add_station_as(2, eW, 250, 0, 120, 'West', 0, 4, 250, 0) !== 0) throw new Error(`st W: ${api.issue_kinds()}`);
      if (api.add_station_as(2, eE, 1350, 0, 120, 'East', 0, 4, 1350, 0) !== 0) throw new Error(`st E: ${api.issue_kinds()}`);
      addStationOnNode(api, nB, 'Branch');
      // Allow two-way running on the outer south track (slot 3 = -6m) that the diagonal single rail joins
      api.set_tracks_way(new Uint32Array([eW]), new Uint8Array([3]), new Uint8Array([3]));
      const nW = nearestNode(api, 250, 0);
      const nE = nearestNode(api, 1350, 0);
      addLine(api, 'Express', [nW, nE], 0x2266cc);
      addLine(api, 'Olive', [nW, nB], 0x6b8e23);
      buildAll(api);
      return api;
    },
  },
  {
    name: 'T5-crossover-single-between-parallel-doubles',
    build() {
      const api = newApi();
      addRoute(api, freeEnd(0, 0), freeEnd(1600, 0), 2);
      addRoute(api, freeEnd(0, 300), freeEnd(1600, 300), 2);
      const e1 = nearestEdge(api, 500, 0);
      const e2 = nearestEdge(api, 1100, 300);
      addRoute(api, edgeEnd(e1, 500, 2), edgeEnd(e2, 1100, 298), 1);
      const nW1 = nearestNode(api, 0, 0);
      const nE1 = nearestNode(api, 1600, 0);
      const nW2 = nearestNode(api, 0, 300);
      const nE2 = nearestNode(api, 1600, 300);
      addStationOnNode(api, nW1, 'W1');
      addStationOnNode(api, nE1, 'E1');
      addStationOnNode(api, nW2, 'W2');
      addStationOnNode(api, nE2, 'E2');
      makeTwoWay(api, nearestEdge(api, 250, 0));
      makeTwoWay(api, nearestEdge(api, 1350, 300));
      addLine(api, 'North', [nW2, nE2], 0x2266cc);
      addLine(api, 'South', [nW1, nE1], 0xcc2222);
      addLine(api, 'OliveCross', [nW1, nE2], 0x6b8e23);
      buildAll(api);
      return api;
    },
  },
  {
    name: 'T6-shallow-Y-held-single-shared',
    build() {
      const api = newApi();
      addRoute(api, freeEnd(0, 0), freeEnd(1600, 0), 2);
      const eMain = nearestEdge(api, 600, 0);
      addRoute(api, edgeEnd(eMain, 600, 2), freeEnd(1600, 220), 1);
      const nW = nearestNode(api, 0, 0);
      const nE = nearestNode(api, 1600, 0);
      const nB = nearestNode(api, 1600, 220);
      addStationOnNode(api, nW, 'West');
      addStationOnNode(api, nE, 'East');
      addStationOnNode(api, nB, 'Shallow');
      makeTwoWay(api, nearestEdge(api, 300, 0));
      addLine(api, 'Main', [nW, nE], 0x2266cc);
      addLine(api, 'OliveShallow', [nW, nB], 0x6b8e23);
      buildAll(api);
      return api;
    },
  },
  {
    name: 'T7-spread-station-with-single-merge',
    build() {
      const api = newApi();
      addRoute(api, freeEnd(0, 0), freeEnd(1600, 0), 2);
      const e0 = nearestEdge(api, 400, 0);
      const rSt = api.add_station_as(2, e0, 400, 0, 120, 'Island', 1, 2, 400, 0);
      if (rSt !== 0) throw new Error(`add_station_as failed (${rSt}): ${api.issue_kinds()}`);
      const e1 = nearestEdge(api, 950, 0);
      addRoute(api, edgeEnd(e1, 950, 2), freeEnd(1500, 350), 1);
      const nW = nearestNode(api, 0, 0);
      const nIsl = nearestNode(api, 400, 0);
      const nE = nearestNode(api, 1600, 0);
      const nB = nearestNode(api, 1500, 350);
      addStationOnNode(api, nW, 'West');
      addStationOnNode(api, nE, 'East');
      addStationOnNode(api, nB, 'Branch');
      makeTwoWay(api, nearestEdge(api, 400, 0));
      addLine(api, 'Main', [nW, nIsl, nE], 0x2266cc);
      addLine(api, 'Olive', [nW, nIsl, nB], 0x6b8e23);
      buildAll(api);
      return api;
    },
  },
  {
    name: 'T8-double-taper-onto-single-shared',
    build() {
      const api = newApi();
      addRoute(api, freeEnd(0, 0), freeEnd(600, 0), 2);
      const n1 = nearestNode(api, 600, 0);
      addRoute(api, nodeEnd(n1, 600, 0), freeEnd(1200, 0), 1);
      const n2 = nearestNode(api, 1200, 0);
      addRoute(api, nodeEnd(n2, 1200, 0), freeEnd(1800, 0), 2);
      const nW = nearestNode(api, 0, 0);
      const nE = nearestNode(api, 1800, 0);
      addStationOnNode(api, nW, 'West');
      addStationOnNode(api, nE, 'East');
      addLine(api, 'A', [nW, nE], 0x2266cc);
      addLine(api, 'Olive', [nW, nE], 0x6b8e23);
      buildAll(api);
      return api;
    },
  },
  {
    name: 'T9-sidelane-oneway-loop-on-tapered-double-alone',
    build() {
      const api = newApi();
      // Tapered double 0..800 with NO mid-edge station (so apart=false -> one rail is drawn with `railLane`)
      addRoute(api, freeEnd(0, 0), freeEnd(800, 0), 2);
      const nMid = nearestNode(api, 800, 0);
      addRoute(api, nodeEnd(nMid, 800, 0), freeEnd(1600, 0), 1);
      const nW = nearestNode(api, 0, 0);
      const nE = nearestNode(api, 1600, 0);
      addRoute(api, nodeEnd(nE, 1600, 0), freeEnd(800, -600), 1, [2000, 0, 200, 0, 2000, -600, 200, 0]);
      const nS = nearestNode(api, 800, -600);
      addRoute(api, nodeEnd(nS, 800, -600), nodeEnd(nW, 0, 0), 1, [-400, -600, 200, 0, -400, 0, 200, 0]);
      const nEst = addStationOnEdge(api, nearestEdge(api, 1250, 0), 1250, 0, 'East');
      const nWst = addStationOnEdge(api, nearestEdge(api, 200, -600), 200, -600, 'WestLoop');
      addStationOnNode(api, nS, 'South');
      const lid = addLine(api, 'LoopAlone', [nWst, nEst, nS, nWst], 0x6b8e23);
      api.set_line_one_way(lid, true);
      buildAll(api);
      return api;
    },
  },
];

let totalFails = 0;
for (const sc of scenarios) {
  try {
    const api = sc.build();
    const { state, net } = buildNet(api);
    const issues = detectJumps(state, net);
    if (issues.length === 0) {
      console.log(`PASS  ${sc.name}`);
    } else {
      totalFails++;
      console.log(`FAIL  ${sc.name}: ${issues.length} discontinuities`);
      for (const iss of issues.slice(0, VERBOSE ? 20 : 6)) {
        console.log(`      ${JSON.stringify(iss)}`);
      }
    }
  } catch (err) {
    totalFails++;
    console.log(`ERROR ${sc.name}: ${err.message}`);
    if (VERBOSE && err.stack) console.log(err.stack.split('\n').slice(0, 6).join('\n'));
  }
}

if (process.argv.includes('--real')) {
  const buf = gunzipSync(readFileSync(REAL_SAVE));
  let header, netBytes;
  if (buf.subarray(0, 4).toString('latin1') === 'TWG1') {
    const hLen = buf.readUInt32LE(4);
    header = JSON.parse(buf.subarray(8, 8 + hLen).toString('utf8'));
    netBytes = new Uint8Array(buf.buffer, buf.byteOffset + 8 + hLen, buf.byteLength - 8 - hLen);
  } else {
    header = JSON.parse(buf.toString('utf8'));
    netBytes = Uint8Array.from(Buffer.from(header.network, 'base64'));
  }
  const orig = header.origin ?? [-73.98, 40.73];
  const api = new TrackApi(orig[0], orig[1], true);
  if (!api.load(netBytes)) throw new Error('real save did not load');
  setAnchor(makeAnchor(orig[0], orig[1], 0));
  const { state, net } = buildNet(api);
  const issues = detectJumps(state, net);
  console.log(`${issues.length === 0 ? 'PASS' : 'FAIL'}  real-nyc: ${issues.length} discontinuities`);
  for (const iss of issues.slice(0, 15)) console.log(`      ${JSON.stringify(iss)}`);
  if (issues.length) totalFails++;
}

process.exit(totalFails > 0 ? 1 : 0);

