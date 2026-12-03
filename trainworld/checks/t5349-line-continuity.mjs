// T-5349: General rendered line-route continuity invariant check.
// Verifies for every rail line across synthetic crossover/junction topologies and real saves:
//   (1) `lineRows()` matches `runRows` without falling back to null,
//   (2) every traversed row (piece, track, w0..w1) in run 0 and run 1 is covered by emitted
//       line strokes on that track (no missing tracks, dropped return windows, or bare crossovers),
//   (3) consecutive rows in run 0 and run 1 meet geometrically with no gaps zoomed in.
//
// Run from maps: node trainworld/checks/t5349-line-continuity.mjs [--real] [--verbose]
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import init, { TrackApi } from '../app/src/wasm/track/sim.js';
import { loadApp } from './lib.mjs';

const VERBOSE = process.argv.includes('--verbose');
const CHECK_REAL = process.argv.includes('--real');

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
  export { HALF_GAP_M, setDrawParams, trackPoints, offsetsOf, trackLane } from '@app/src/map/trackStrokes.ts';
  export { sideLane } from '@app/src/map/networkEdges.ts';
  export { kAtY, makeAnchor, setAnchor, toLocal } from '@app/src/map/geo.ts';
  export { F_HOLE } from '@app/src/map/strokeSlots.ts';
  export { F_TURNBACK } from '@app/src/map/networkTypes.ts';
  export { ROW, backPathOf } from '@app/src/map/runRows.ts';
  export { lineRows as rowsOfLine } from '@app/src/map/lineRows.ts';
`);

const {
  networkFromState,
  newNetCache,
  StateRows,
  HALF_GAP_M,
  setDrawParams,
  trackPoints,
  offsetsOf,
  kAtY,
  makeAnchor,
  setAnchor,
  toLocal,
  F_HOLE,
  ROW,
  backPathOf,
  rowsOfLine,
} = app;

const ORIGIN_LNG = -74.0;
const ORIGIN_LAT = 40.72;
const R_EARTH = 6371008.8;
const RAD = Math.PI / 180;

function makeFrame(lng0, lat0) {
  const cosLat = Math.cos(lat0 * RAD);
  return {
    toLonLat(x, y) {
      return [lng0 + x / (R_EARTH * cosLat * RAD), lat0 + y / (R_EARTH * RAD)];
    },
    toLocal(lng, lat) {
      return [(lng - lng0) * RAD * R_EARTH * cosLat, (lat - lat0) * RAD * R_EARTH];
    },
  };
}

function buildNet(api, lng0 = ORIGIN_LNG, lat0 = ORIGIN_LAT) {
  setAnchor(makeAnchor(lng0, lat0, 0));
  if (TrackApi.draw_params) setDrawParams(TrackApi.draw_params());
  const frame = makeFrame(lng0, lat0);
  const rowEnv = {
    lngLat: (x, y) => frame.toLonLat(x, y),
    periodHours: new Float64Array([4, 6, 4, 4, 6]),
    busRow: () => ({ built: false, route: [], stops: [], street: [], roadM: 0 }),
  };
  const rows = new StateRows();
  const read = rows.read(api, rowEnv, frame, new Map());
  const maxLine = read.lines.reduce((m, l) => Math.max(m, l.id), 0);
  const edgeParts = read.edges.map((e) => {
    const raw = api.edge_render(e.id);
    const out = new Float32Array(raw.length);
    for (let i = 0; i + 2 < raw.length; i += 3) {
      const [lng, lat] = frame.toLonLat(raw[i], raw[i + 1]);
      const [lx, ly] = toLocal(lng, lat);
      out[i] = lx;
      out[i + 1] = ly;
      out[i + 2] = raw[i + 2];
    }
    return out;
  });
  const state = {
    edges: read.edges,
    nodes: read.nodes,
    lines: read.lines,
    leads: rows.leads,
    buildings: [],
    facilities: [],
    zones: [],
    render: {
      phases: new Float32Array(0),
      meta: new Float32Array((maxLine + 1) * 32),
      samples: new Float32Array(0),
      lineTable: new Float32Array((maxLine + 1) * 8),
      edgeParts,
    },
    complexOf: new Map(),
    buildingLL: [],
  };
  const net = networkFromState(state, newNetCache(), false);
  return { state, net };
}

function distM(ax, ay, bx, by) {
  return Math.hypot(bx - ax, by - ay) / kAtY((ay + by) * 0.5);
}

function leftNormal(x0, y0, x1, y1) {
  const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy);
  return len > 1e-12 ? [-dy / len, dx / len] : [0, 1];
}

function pointToSegDistM(px, py, x0, y0, x1, y1) {
  const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
  const t = l2 > 1e-18 ? Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / l2)) : 0;
  return distM(px, py, x0 + t * dx, y0 + t * dy);
}

/** Expand a line's emitted strokes on `edge` into zoomed-in rail segments `[x0, y0, x1, y1, laneTag, strokeSegIdx]`
 * (`laneTag`: -1=single/own, 0=left of pair, 1=right of pair). */
function lineRailsOnEdge(L, drawId, edgeId, segIdxByLineEdge) {
  const idxs = segIdxByLineEdge.get(`${drawId}:${edgeId}`);
  if (!idxs) return [];
  const out = [];
  for (const i of idxs) {
    const o4 = i * 4;
    const x0 = L.seg[o4], y0 = L.seg[o4 + 1], x1 = L.seg[o4 + 2], y1 = L.seg[o4 + 3];
    const l0 = L.lane ? L.lane[i * 2] / 255 : 1;
    const l1 = L.lane ? L.lane[i * 2 + 1] / 255 : 1;
    if (l0 <= 1e-4 && l1 <= 1e-4) {
      out.push([x0, y0, x1, y1, -1, i]);
    } else {
      const [nx, ny] = leftNormal(x0, y0, x1, y1);
      const d0 = l0 * HALF_GAP_M * kAtY(y0), d1 = l1 * HALF_GAP_M * kAtY(y1);
      out.push([x0 + nx * d0, y0 + ny * d0, x1 + nx * d1, y1 + ny * d1, 0, i]);
      out.push([x0 - nx * d0, y0 - ny * d0, x1 - nx * d1, y1 - ny * d1, 1, i]);
    }
  }
  return out;
}

/** Polyline of track `t` on edge `e` (local coords), accounting for offsets & spread. */
function trackPolyline(edge, pts, t) {
  const offs = offsetsOf(edge);
  const spread = edge.spread ?? [];
  const lp = trackPoints(pts, offs, undefined, true, spread);
  if (t === 0 || !lp.more?.length) return lp.lpts;
  return lp.more[t - 1]?.pts ?? lp.lpts;
}

/** Sample point + tangent at fraction `f` in [0, 1] along an x,y,z polyline. */
function samplePolyline(pts, f) {
  const n = pts.length / 3;
  if (n < 2) return [pts[0] ?? 0, pts[1] ?? 0];
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const want = Math.max(0, Math.min(1, f)) * at[n - 1];
  let k = 0;
  while (k < n - 2 && at[k + 1] < want) k++;
  const seg = at[k + 1] - at[k];
  const u = seg > 1e-12 ? (want - at[k]) / seg : 0;
  return [pts[k * 3] + (pts[(k + 1) * 3] - pts[k * 3]) * u, pts[k * 3 + 1] + (pts[(k + 1) * 3 + 1] - pts[k * 3 + 1]) * u];
}

function minDistToRails(px, py, rails) {
  let best = Infinity;
  for (const [x0, y0, x1, y1] of rails) {
    const d = pointToSegDistM(px, py, x0, y0, x1, y1);
    if (d < best) best = d;
  }
  return best;
}

/** Connected component of `rails` (each `[x0,y0,x1,y1,tag,segIdx]`) reachable from any segment within `seedTolM` of `(px, py)`
 * via segment-to-segment adjacency `<= linkTolM` or shared centreline vertex of consecutive segments on the same lane. */
function railComponentAt(L, rails, px, py, seedTolM = 0.85, linkTolM = 0.75) {
  const n = rails.length;
  if (!n) return [];
  const k = kAtY(py);
  const seedPad = seedTolM * k * 1.1;
  const linkPad = linkTolM * k * 1.1;
  const vis = new Uint8Array(n);
  const queue = [];
  for (let i = 0; i < n; i++) {
    const r = rails[i];
    if (px < Math.min(r[0], r[2]) - seedPad || px > Math.max(r[0], r[2]) + seedPad || py < Math.min(r[1], r[3]) - seedPad || py > Math.max(r[1], r[3]) + seedPad) continue;
    if (pointToSegDistM(px, py, r[0], r[1], r[2], r[3]) <= seedTolM) {
      vis[i] = 1;
      queue.push(i);
    }
  }
  const sameStrokeJoin = (a, b) => {
    if (a[4] !== b[4] || Math.abs(a[5] - b[5]) !== 1) return false;
    const i0 = Math.min(a[5], b[5]) * 4, i1 = Math.max(a[5], b[5]) * 4;
    return Math.hypot(L.seg[i0 + 2] - L.seg[i1], L.seg[i0 + 3] - L.seg[i1 + 1]) <= 1e-3 * k;
  };
  for (let q = 0; q < queue.length; q++) {
    const a = rails[queue[q]];
    const ax0 = Math.min(a[0], a[2]) - linkPad, ax1 = Math.max(a[0], a[2]) + linkPad;
    const ay0 = Math.min(a[1], a[3]) - linkPad, ay1 = Math.max(a[1], a[3]) + linkPad;
    for (let j = 0; j < n; j++) {
      if (vis[j]) continue;
      const b = rails[j];
      if (sameStrokeJoin(a, b)) {
        vis[j] = 1;
        queue.push(j);
        continue;
      }
      if (Math.max(b[0], b[2]) < ax0 || Math.min(b[0], b[2]) > ax1 || Math.max(b[1], b[3]) < ay0 || Math.min(b[1], b[3]) > ay1) continue;
      if (segToSegDistM(a, b) <= linkTolM) {
        vis[j] = 1;
        queue.push(j);
      }
    }
  }
  return queue.map((i) => rails[i]);
}

function segToSegDistM(a, b) {
  // Minimum distance between two segments [x0, y0, x1, y1] (approx via endpoints + midpoint; exact enough when endpoints meet)
  let best = Math.min(
    pointToSegDistM(a[0], a[1], b[0], b[1], b[2], b[3]),
    pointToSegDistM(a[2], a[3], b[0], b[1], b[2], b[3]),
    pointToSegDistM(b[0], b[1], a[0], a[1], a[2], a[3]),
    pointToSegDistM(b[2], b[3], a[0], a[1], a[2], a[3]),
  );
  return best;
}

function minRailSetDistM(railsA, railsB) {
  // Fast bbox pre-filter: find pairs near the shared junction
  let best = Infinity;
  const k = railsA.length ? kAtY(railsA[0][1]) : 1;
  for (const a of railsA) {
    const pad = best < Infinity ? best * k * 1.1 : Infinity;
    const ax0 = Math.min(a[0], a[2]) - pad, ax1 = Math.max(a[0], a[2]) + pad;
    const ay0 = Math.min(a[1], a[3]) - pad, ay1 = Math.max(a[1], a[3]) + pad;
    for (const b of railsB) {
      if (pad < Infinity && (Math.max(b[0], b[2]) < ax0 || Math.min(b[0], b[2]) > ax1 || Math.max(b[1], b[3]) < ay0 || Math.min(b[1], b[3]) > ay1)) continue;
      const d = segToSegDistM(a, b);
      if (d < best) {
        best = d;
        if (best < 1e-3) return best;
      }
    }
  }
  return best;
}

/** Check all rail lines in `(state, net)` for coverage & continuity invariants. */
function checkContinuity(state, net, opts = {}) {
  const covTolM = opts.covTolM ?? 0.65;
  const joinTolM = opts.joinTolM ?? 0.75;
  const L = net.lines;
  const edgeById = new Map();
  const edgePtsById = new Map();
  state.edges.forEach((e, i) => {
    edgeById.set(e.id, e);
    edgePtsById.set(e.id, state.render.edgeParts[i]);
  });

  const segIdxByLineEdge = new Map();
  const segIdxByLine = new Map();
  for (let i = 0; i < L.count; i++) {
    if ((L.flags[i] & F_HOLE) !== 0) continue;
    const cid = L.colour[i], eid = L.edge[i];
    const k = `${cid}:${eid}`;
    let a = segIdxByLineEdge.get(k);
    if (!a) segIdxByLineEdge.set(k, (a = []));
    a.push(i);
    let b = segIdxByLine.get(cid);
    if (!b) segIdxByLine.set(cid, (b = []));
    b.push(i);
  }

  const issues = [];
  const allLines = state.lines.flatMap((l) => (l.shares?.length ? [l, ...l.shares.map((sh) => ({ ...l, ...sh, parentId: l.id, shares: undefined }))] : [l]));

  for (const l of allLines) {
    if (!l.ok || l.bus) continue;
    const drawId = l.parentId ?? l.id;
    const rr = l.runRows;
    if (!rr) continue;

    const planPath = l.planPath?.length ? l.planPath : l.path;
    const runStart = l.pathStart ?? 0;
    const runEnd = runStart + l.path.length;
    const backPath = backPathOf(rr);

    // Invariant 1: lineRows must match runRows (no silent null fallback)
    const lr = rowsOfLine(rr, planPath, runStart, runEnd, backPath);
    if (!lr && !opts.allowNullRows) {
      issues.push({ kind: 'lineRows-null', line: l.name ?? l.id, id: l.id });
    }

    // Invariant 2: every row in own & back (and mirrored partner tracks when `rr.mirror` is true)
    // must be covered by emitted strokes on that piece & track
    const mirrorRows = [];
    if (rr.mirror) {
      for (let i = rr.own.length - ROW; i >= 0; i -= ROW) {
        const piece = rr.own[i], tr = rr.own[i + 1], pair = rr.own[i + 6];
        const partner = pair >= 0 ? (pair === tr ? tr + 1 : pair) : tr;
        mirrorRows.push(piece, partner, rr.own[i + 2], rr.own[i + 3], rr.own[i + 4] ^ 1, rr.own[i + 5], pair);
      }
    }
    const blocks = [
      ['own', rr.own],
      ['back', rr.mirror ? mirrorRows : rr.back],
    ];
    for (const [blockName, rows] of blocks) {
      for (let i = 0; i < rows.length; i += ROW) {
        const piece = rows[i];
        const track = rows[i + 1];
        const w0 = rows[i + 2];
        const w1 = rows[i + 3];
        if (w1 - w0 < 1e-4) continue;
        const edge = edgeById.get(piece);
        const pts = edgePtsById.get(piece);
        if (!edge || !pts || pts.length < 6) continue;

        const rails = lineRailsOnEdge(L, drawId, piece, segIdxByLineEdge);
        if (!rails.length) {
          issues.push({ kind: 'missing-edge', line: l.name ?? l.id, id: l.id, block: blockName, piece, track, w0, w1 });
          continue;
        }
        const tpts = trackPolyline(edge, pts, track);
        // Sample along the interior of [w0, w1] (avoiding the TAPER_M single-lead region at ends if a lead exists,
        // by also checking midpoint; if midpoint is > covTolM away, track is definitely uncovered)
        const spanM = edge.lengthM * (w1 - w0);
        const samples = Math.max(3, Math.min(20, Math.ceil(spanM / 25)));
        let maxD = 0;
        let worstF = 0;
        for (let s = 0; s < samples; s++) {
          const frac = (s + 0.5) / samples;
          const f = w0 + (w1 - w0) * frac;
          // Skip extreme ends where a single-lead crossover intentionally bends the line off the unbent track
          const dFromEndM = Math.min(f, 1 - f) * edge.lengthM;
          if (dFromEndM < 45 && spanM > 100) continue;
          const [px, py] = samplePolyline(tpts, f);
          const d = minDistToRails(px, py, rails);
          if (d > maxD) {
            maxD = d;
            worstF = f;
          }
        }
        if (maxD > covTolM) {
          issues.push({
            kind: 'uncovered-track',
            line: l.name ?? l.id,
            id: l.id,
            block: blockName,
            piece,
            track,
            w0: +w0.toFixed(3),
            w1: +w1.toFixed(3),
            atF: +worstF.toFixed(3),
            gapM: +maxD.toFixed(2),
          });
        }
      }
      // Invariant 3: every consecutive pair of rows (same piece or different pieces, including mid-station cuts
      // and crossover singles) must have their track-specific emitted stroke components meet geometrically.
      const checkPair = (pA, tA, w0A, w1A, dA, pB, tB, w0B, w1B, dB) => {
        if (w1A - w0A < 1e-4 || w1B - w0B < 1e-4) return;
        const edgeA = edgeById.get(pA), ptsA = edgePtsById.get(pA);
        const edgeB = edgeById.get(pB), ptsB = edgePtsById.get(pB);
        if (!edgeA || !ptsA || !edgeB || !ptsB) return;
        const railsA = lineRailsOnEdge(L, drawId, pA, segIdxByLineEdge);
        const railsB = lineRailsOnEdge(L, drawId, pB, segIdxByLineEdge);
        if (!railsA.length || !railsB.length) return; // already reported by Invariant 2
        const [mxA, myA] = samplePolyline(trackPolyline(edgeA, ptsA, tA), (w0A + w1A) * 0.5);
        const [mxB, myB] = samplePolyline(trackPolyline(edgeB, ptsB, tB), (w0B + w1B) * 0.5);
        const compA = railComponentAt(L, railsA, mxA, myA, covTolM + 0.25, joinTolM);
        const compB = railComponentAt(L, railsB, mxB, myB, covTolM + 0.25, joinTolM);
        if (!compA.length || !compB.length) return; // uncovered-track already reported
        if (pA === pB) {
          // Same-piece consecutive rows (e.g. mid-station cut): boundary point between [w0A,w1A] and [w0B,w1B] must be covered by both components
          // when on the same track (mid-piece track switch without a crossover piece is only possible in synthetic direct tests).
          if (tA !== tB) return;
          const joinF = dA === 0 ? w1A : w0A;
          const [jx, jy] = samplePolyline(trackPolyline(edgeA, ptsA, tA), joinF);
          const dEndA = minDistToRails(jx, jy, compA);
          const dEndB = minDistToRails(jx, jy, compB);
          const d = Math.max(dEndA, dEndB);
          if (d > joinTolM) {
            issues.push({
              kind: 'mid-piece-gap',
              line: l.name ?? l.id,
              id: l.id,
              block: blockName,
              piece: pA,
              fromTrack: tA,
              toTrack: tB,
              atF: +joinF.toFixed(3),
              gapM: +d.toFixed(2),
            });
          }
          return;
        }
        const d = minRailSetDistM(compA, compB);
        if (d > joinTolM) {
          issues.push({
            kind: 'junction-gap',
            line: l.name ?? l.id,
            id: l.id,
            block: blockName,
            fromPiece: pA,
            fromTrack: tA,
            toPiece: pB,
            toTrack: tB,
            gapM: +d.toFixed(2),
          });
        }
      };
      for (let i = 0; i + ROW < rows.length; i += ROW) {
        checkPair(
          rows[i], rows[i + 1], rows[i + 2], rows[i + 3], rows[i + 4],
          rows[i + ROW], rows[i + ROW + 1], rows[i + ROW + 2], rows[i + ROW + 3], rows[i + ROW + 4],
        );
      }
    }
  }
  return issues;
}

// --- Synthetic scenarios ---

function mkApi() {
  const a = new TrackApi(ORIGIN_LNG, ORIGIN_LAT, true);
  a.set_cash(1e9);
  a.set_auto_crossovers(true);
  return a;
}

const pt = (x, y) => [0, 0, x, y, 0];
const snapNode = (id, x, y) => [1, id, x, y, 0];
const snapEdge = (id, x, y) => [2, id, x, y, 0];

function liveNodes(a) {
  const info = a.nodes_info();
  const out = [];
  for (let i = 0; i + 9 < info.length; i += 10) out.push({ id: info[i], x: info[i + 1], y: info[i + 2], platform: info[i + 7] });
  return out;
}

function nearNode(a, x, y) {
  return liveNodes(a).sort((p, q) => Math.hypot(p.x - x, p.y - y) - Math.hypot(q.x - x, q.y - y))[0];
}

function liveEdges(a) {
  const frame = makeFrame(ORIGIN_LNG, ORIGIN_LAT);
  const rowEnv = {
    lngLat: (x, y) => frame.toLonLat(x, y),
    periodHours: new Float64Array([4, 6, 4, 4, 6]),
    busRow: () => ({ built: false, route: [], stops: [], street: [], roadM: 0 }),
  };
  return new StateRows().read(a, rowEnv, frame, new Map()).edges;
}

function addStation(a, n, name) {
  const r = a.add_station(1, n.id, n.x, n.y, 120, name);
  if (r !== 0) throw new Error(`add_station ${name} failed: ${r} ${a.issue_kinds()}`);
}

const scenarios = [
  {
    // S1 (Kopli): double track A -- B -- C, with a crossover on AB so run 0 uses track 0 [0..0.48] -> xo -> track 1 [0.52..1]
    // and run 1 uses track 0 [0..1] (station A picked on track 0).
    name: 'S1-kopli-crossover-partial-window-same-piece',
    build() {
      const a = mkApi();
      let r = a.add_route([...pt(0, 0), ...pt(2000, 0)], [], 2, false);
      if (r !== 0) throw new Error(`route1: ${r} ${a.issue_kinds()}`);
      const nB = nearNode(a, 2000, 0);
      r = a.add_route([...snapNode(nB.id, nB.x, nB.y), ...pt(4000, 0)], [], 2, false);
      if (r !== 0) throw new Error(`route2: ${r} ${a.issue_kinds()}`);
      const nA = nearNode(a, 0, 0);
      const nC = nearNode(a, 4000, 0);
      const eAB = liveEdges(a).find((e) => (e.a === nA.id && e.b === nB.id) || (e.a === nB.id && e.b === nA.id));
      const eBC = liveEdges(a).find((e) => (e.a === nB.id && e.b === nC.id) || (e.a === nC.id && e.b === nB.id));
      r = a.add_station(2, eAB.id, 300, 0, 120, 'Kopli');
      if (r !== 0) throw new Error(`stA: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, eBC.id, 3700, 0, 120, 'Estonia');
      if (r !== 0) throw new Error(`stC: ${r} ${a.issue_kinds()}`);
      const stA = nearNode(a, 300, 0);
      const stC = nearNode(a, 3700, 0);
      // Crossover on eAB from x=950 slot 0 to x=1050 slot 1
      a.set_route_pick(new Float64Array([eAB.id, 0, 950, -1, eAB.id, 1, 1050, -1]));
      r = a.add_route([...snapEdge(eAB.id, 950, 0), ...snapEdge(eAB.id, 1050, 0)], [], 1, false);
      if (r !== 0) throw new Error(`crossover: ${r} ${a.issue_kinds()}`);
      // Make slot 0 two-way on eAB so trains can depart east from platform 0 and cross over to slot 1
      a.set_tracks_way(new Uint32Array([eAB.id]), new Uint8Array([0]), new Uint8Array([3]));
      a.construct_all();
      const l = a.new_line_id();
      r = a.set_line_with_trains(l, [stA.id, stC.id], 4, 2, 0, 30, 180, 0, 0, 'L4');
      if (r !== 0) throw new Error(`line: ${r} ${a.issue_kinds()}`);
      // Force stop at Kopli (stop 0) to use track 0 (platform 0) in exact mode
      r = a.set_line_exact(l, true);
      if (r !== 0 && VERBOSE) console.log('  note set_line_exact:', r, a.issue_kinds());
      r = a.set_stop_pick(l, 0, 0, 0);
      if (r !== 0 && VERBOSE) console.log('  note set_stop_pick(0):', r, a.issue_kinds());
      return a;
    },
  },
  {
    // S2 (Estonia): double track A -- B -- C -- D; Purple runs A-D both ways; Red runs A-B-C-Loop-B-A
    // so Red uses ONLY one track of B-C on one run and bypasses B-C on the return run.
    name: 'S2-estonia-one-way-on-shared-double',
    build() {
      const a = mkApi();
      const mk = (pts, tr) => {
        const r = a.add_route(pts, [], tr, false);
        if (r !== 0) throw new Error(`route: ${r} ${a.issue_kinds()}`);
      };
      mk([...pt(0, 0), ...pt(1000, 0)], 2);
      const nB = nearNode(a, 1000, 0);
      mk([...snapNode(nB.id, nB.x, nB.y), ...pt(2000, 0)], 2);
      const nC = nearNode(a, 2000, 0);
      mk([...snapNode(nC.id, nC.x, nC.y), ...pt(3500, 0)], 2);
      const eAB = liveEdges(a).find((e) => e.a === nearNode(a, 0, 0).id || e.b === nearNode(a, 0, 0).id);
      const eCD = liveEdges(a).find((e) => e.a === nearNode(a, 3500, 0).id || e.b === nearNode(a, 3500, 0).id);
      // 3-segment smooth balloon loop C -> (2700, 600) -> (1500, 900) -> B
      mk([...snapNode(nC.id, nC.x, nC.y), ...pt(2600, 500)], 1);
      const nL1 = nearNode(a, 2600, 500);
      mk([...snapNode(nL1.id, nL1.x, nL1.y), ...pt(1500, 900)], 1);
      const nL2 = nearNode(a, 1500, 900);
      mk([...snapNode(nL2.id, nL2.x, nL2.y), ...snapNode(nB.id, nB.x, nB.y)], 1);
      for (const e of liveEdges(a).filter((e) => e.tracks === 1)) {
        a.set_edge_oneway(e.id, 1);
      }
      let r = a.add_station(1, nL2.id, nL2.x, nL2.y, 120, 'Loop');
      if (r !== 0) throw new Error(`loopSt: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, eAB.id, 400, 0, 120, 'A');
      if (r !== 0) throw new Error(`stA: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, eCD.id, 2800, 0, 120, 'D');
      if (r !== 0) throw new Error(`stD: ${r} ${a.issue_kinds()}`);
      const stA = nearNode(a, 400, 0);
      const stD = nearNode(a, 2800, 0);
      a.construct_all();
      const lP = a.new_line_id();
      r = a.set_line_with_trains(lP, [stA.id, stD.id], 4, 2, 0, 30, 180, 0, 5, 'Purple');
      if (r !== 0) throw new Error(`Purple: ${r} ${a.issue_kinds()}`);
      const lR = a.new_line_id();
      r = a.set_line_with_trains(lR, [stA.id, nL2.id], 4, 2, 0, 30, 180, 0, 0, 'Red');
      if (r !== 0) throw new Error(`Red: ${r} ${a.issue_kinds()}`);
      return a;
    },
  },
  {
    // S3: Single-lead junction where a 2-way single track joins one side of a double track,
    // and a 2-way line traverses it in both directions.
    name: 'S3-single-lead-junction',
    build() {
      const a = mkApi();
      a.set_auto_crossovers(false);
      let r = a.add_route([...pt(0, 0), ...pt(1500, 0)], [], 1, false);
      if (r !== 0) throw new Error(`r1: ${r} ${a.issue_kinds()}`);
      const nB = nearNode(a, 1500, 0);
      r = a.add_route([...snapNode(nB.id, nB.x, nB.y), ...pt(3500, 0)], [], 2, false);
      if (r !== 0) throw new Error(`r2: ${r} ${a.issue_kinds()}`);
      const nA = nearNode(a, 0, 0);
      const e2 = liveEdges(a).find((e) => e.tracks === 2);
      a.set_tracks_way(new Uint32Array([e2.id, e2.id]), new Uint8Array([0, 1]), new Uint8Array([3, 3]));
      addStation(a, nA, 'A');
      r = a.add_station(2, e2.id, 3000, 0, 120, 'C');
      if (r !== 0) throw new Error(`stC: ${r} ${a.issue_kinds()}`);
      const stC = nearNode(a, 3000, 0);
      a.construct_all();
      const l = a.new_line_id();
      r = a.set_line_with_trains(l, [nA.id, stC.id], 4, 2, 0, 30, 180, 0, 2, 'L1');
      if (r !== 0) throw new Error(`line: ${r} ${a.issue_kinds()}`);
      return a;
    },
  },
  {
    // S4 (Tammsaare-like): 3-track piece meeting a 2-track piece
    name: 'S4-tammsaare-3track-to-2track',
    build() {
      const a = mkApi();
      let r = a.add_route([...pt(0, 0), ...pt(1500, 0)], [], 3, false);
      if (r !== 0) throw new Error(`r3: ${r} ${a.issue_kinds()}`);
      const nB = nearNode(a, 1500, 0);
      r = a.add_route([...snapNode(nB.id, nB.x, nB.y), ...pt(3000, 0)], [], 2, false);
      if (r !== 0) throw new Error(`r2: ${r} ${a.issue_kinds()}`);
      const e3 = liveEdges(a).find((e) => e.tracks === 3);
      const e2 = liveEdges(a).find((e) => e.tracks === 2);
      r = a.add_station(2, e3.id, 300, 0, 120, 'A');
      if (r !== 0) throw new Error(`stA: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, e2.id, 2700, 0, 120, 'C');
      if (r !== 0) throw new Error(`stC: ${r} ${a.issue_kinds()}`);
      const stA = nearNode(a, 300, 0);
      const stC = nearNode(a, 2700, 0);
      a.construct_all();
      const l = a.new_line_id();
      r = a.set_line_with_trains(l, [stA.id, stC.id], 4, 2, 0, 30, 180, 0, 3, 'L1');
      if (r !== 0) throw new Error(`line: ${r} ${a.issue_kinds()}`);
      return a;
    },
  },
  {
    // S5 (Tammsaare tee): 3-track piece [0..1500] meeting 2-track [1500..3000], plus a crossover single
    // linking track 2 (south) to track 0 (north), with a line using track 2 on the left and tracks 0 & 1 on the right.
    name: 'S5-tammsaare-3track-crossover-single',
    build() {
      const a = mkApi();
      let r = a.add_route([...pt(0, 0), ...pt(1500, 0)], [], 3, false);
      if (r !== 0) throw new Error(`r3: ${r} ${a.issue_kinds()}`);
      const nB = nearNode(a, 1500, 0);
      r = a.add_route([...snapNode(nB.id, nB.x, nB.y), ...pt(3000, 0)], [], 2, false);
      if (r !== 0) throw new Error(`r2: ${r} ${a.issue_kinds()}`);
      const e3 = liveEdges(a).find((e) => e.tracks === 3);
      const e2 = liveEdges(a).find((e) => e.tracks === 2);
      // Make track 2 (south) two-way on e3, and add a crossover from e3 track 2 at x=1350 to e3 track 0 at x=1450
      a.set_tracks_way(new Uint32Array([e3.id]), new Uint8Array([2]), new Uint8Array([3]));
      a.set_route_pick(new Float64Array([e3.id, 2, 1350, -1, e3.id, 0, 1450, -1]));
      r = a.add_route([...snapEdge(e3.id, 1350, 0), ...snapEdge(e3.id, 1450, 0)], [], 1, false);
      if (r !== 0) throw new Error(`xo: ${r} ${a.issue_kinds()}`);
      // Station A on e3 west of crossover, Station C on e2 east
      const e3w = liveEdges(a).find((e) => e.tracks === 3 && e.lengthM > 500);
      r = a.add_station(2, e3w.id, 300, 0, 120, 'A');
      if (r !== 0) throw new Error(`stA: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, e2.id, 2700, 0, 120, 'C');
      if (r !== 0) throw new Error(`stC: ${r} ${a.issue_kinds()}`);
      const stA = nearNode(a, 300, 0);
      const stC = nearNode(a, 2700, 0);
      a.construct_all();
      const l = a.new_line_id();
      r = a.set_line_with_trains(l, [stA.id, stC.id], 4, 2, 0, 30, 180, 0, 3, 'L1');
      if (r !== 0) throw new Error(`line: ${r} ${a.issue_kinds()}`);
      a.set_line_exact(l, true);
      a.set_stop_pick(l, 0, 2, 0); // force stop A onto track 2 (south)
      return a;
    },
  },
  {
    // S6 (Lillekula): 3-track piece with mid-piece anchor station (island platform spread),
    // through line + asymmetric return track, checking mid-station continuity.
    name: 'S6-lillekula-mid-station-3track',
    build() {
      const a = mkApi();
      let r = a.add_route([...pt(0, 0), ...pt(3000, 0)], [], 3, false);
      if (r !== 0) throw new Error(`r3: ${r} ${a.issue_kinds()}`);
      const e3 = liveEdges(a).find((e) => e.tracks === 3);
      // Place 3 stations along e3: West (400), Lillekula (1500, mid-piece), East (2600)
      r = a.add_station(2, e3.id, 400, 0, 120, 'West');
      if (r !== 0) throw new Error(`stW: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, e3.id, 1500, 0, 120, 'Lillekula');
      if (r !== 0) throw new Error(`stM: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, e3.id, 2600, 0, 120, 'East');
      if (r !== 0) throw new Error(`stE: ${r} ${a.issue_kinds()}`);
      const stW = nearNode(a, 400, 0);
      const stM = nearNode(a, 1500, 0);
      const stE = nearNode(a, 2600, 0);
      a.set_tracks_way(new Uint32Array([e3.id, e3.id, e3.id]), new Uint8Array([0, 1, 2]), new Uint8Array([1, 2, 3]));
      a.construct_all();
      const l = a.new_line_id();
      r = a.set_line_with_trains(l, [stW.id, stM.id, stE.id], 4, 2, 0, 30, 180, 0, 0, 'L4');
      if (r !== 0) throw new Error(`line: ${r} ${a.issue_kinds()}`);
      return a;
    },
  },
  {
    // S7: 2-track piece with a mid-piece crossover single traversed in BOTH directions (one way on xo, other on host),
    // verifying the crossover single is colored and both its endpoints meet the host tracks within joinTolM.
    name: 'S7-crossover-single-traversed-endpoints',
    build() {
      const a = mkApi();
      let r = a.add_route([...pt(0, 0), ...pt(2400, 0)], [], 2, false);
      if (r !== 0) throw new Error(`r2: ${r} ${a.issue_kinds()}`);
      const e0 = liveEdges(a)[0];
      r = a.add_station(2, e0.id, 300, 0, 120, 'West');
      if (r !== 0) throw new Error(`stW: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, e0.id, 2100, 0, 120, 'East');
      if (r !== 0) throw new Error(`stE: ${r} ${a.issue_kinds()}`);
      const stW = nearNode(a, 300, 0);
      const stE = nearNode(a, 2100, 0);
      // Add crossover single on e0 from slot 0 at x=1100 to slot 1 at x=1250
      a.set_route_pick(new Float64Array([e0.id, 0, 1100, -1, e0.id, 1, 1250, -1]));
      r = a.add_route([...snapEdge(e0.id, 1100, 0), ...snapEdge(e0.id, 1250, 0)], [], 1, false);
      if (r !== 0) throw new Error(`xo: ${r} ${a.issue_kinds()}`);
      const edges = liveEdges(a);
      const nodesById = new Map(liveNodes(a).map((n) => [n.id, n]));
      const midX = (e) => (nodesById.get(e.a).x + nodesById.get(e.b).x) * 0.5;
      const eW = edges.find((e) => e.tracks === 2 && midX(e) < 1000);
      // Make west piece slot 0 two-way and slot 1 west-only -> forces eastbound onto slot 0 -> crossover -> east slot 1!
      a.set_tracks_way(new Uint32Array([eW.id]), new Uint8Array([0]), new Uint8Array([3]));
      a.set_tracks_way(new Uint32Array([eW.id]), new Uint8Array([1]), new Uint8Array([2]));
      a.construct_all();
      const l = a.new_line_id();
      r = a.set_line_with_trains(l, [stW.id, stE.id], 4, 2, 0, 30, 180, 0, 2, 'XO-Line');
      if (r !== 0) throw new Error(`line: ${r} ${a.issue_kinds()}`);
      return a;
    },
    verify(state) {
      const xoIds = new Set(state.edges.filter((e) => e.tracks === 1).map((e) => e.id));
      const l = state.lines[0];
      const used = new Set();
      for (const rows of [l.runRows?.own ?? [], l.runRows?.back ?? []]) {
        for (let i = 0; i < rows.length; i += ROW) if (xoIds.has(rows[i])) used.add(rows[i]);
      }
      if (!used.size) throw new Error('S7 expected line to traverse crossover single');
    },
  },
  {
    // S8: 2-track piece tapering to meet an island-platform spread station piece (T-5343 wide-double `apart` piece),
    // verifying both tracks are covered and meet across the station node.
    name: 'S8-tapered-wide-double-into-spread-station',
    build() {
      const a = mkApi();
      let r = a.add_route([...pt(0, 0), ...pt(1000, 0)], [], 2, false);
      if (r !== 0) throw new Error(`r1: ${r} ${a.issue_kinds()}`);
      const nM = nearNode(a, 1000, 0);
      r = a.add_route([...snapNode(nM.id, nM.x, nM.y), ...pt(2000, 0)], [], 2, false);
      if (r !== 0) throw new Error(`r2: ${r} ${a.issue_kinds()}`);
      const edges = liveEdges(a);
      const eW = edges[0], eE = edges[1];
      // Place island-platform anchor station near the boundary of eW (x=900) so eE tapers wide at nM
      r = a.add_station(2, eW.id, 880, 0, 120, 'Lillekula');
      if (r !== 0) throw new Error(`stM: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, eW.id, 200, 0, 120, 'West');
      if (r !== 0) throw new Error(`stW: ${r} ${a.issue_kinds()}`);
      r = a.add_station(2, eE.id, 1800, 0, 120, 'East');
      if (r !== 0) throw new Error(`stE: ${r} ${a.issue_kinds()}`);
      const stW = nearNode(a, 200, 0);
      const stM = nearNode(a, 880, 0);
      const stE = nearNode(a, 1800, 0);
      a.construct_all();
      const l = a.new_line_id();
      r = a.set_line_with_trains(l, [stW.id, stM.id, stE.id], 4, 2, 0, 30, 180, 0, 0, 'L4');
      if (r !== 0) throw new Error(`line: ${r} ${a.issue_kinds()}`);
      return a;
    },
  },
];

/** Direct `networkFromState` unit tests for line-stroke emission invariants (bypassing sim setup). */
function runDirectTests() {
  setAnchor(makeAnchor(ORIGIN_LNG, ORIGIN_LAT, 0));
  if (TrackApi.draw_params) setDrawParams(TrackApi.draw_params());
  const k = kAtY(0);
  const mkPts = (x0, y0, x1, y1, n = 10) => {
    const out = new Float32Array((n + 1) * 3);
    for (let i = 0; i <= n; i++) {
      const f = i / n;
      out[i * 3] = (x0 + (x1 - x0) * f) * k;
      out[i * 3 + 1] = (y0 + (y1 - y0) * f) * k;
      out[i * 3 + 2] = 0;
    }
    return out;
  };
  const mkEdge = (id, a, b, lenM, tracks, offsets, extra = {}) => ({
    id, a, b, lengthM: lenM, tracks, built: true, off: false, hsr: false, kind: 0, join: 0,
    oneWay: 0, offsets, spread: [], ...extra,
  });
  const mkState = (edges, edgeParts, lines, leads = new Float32Array(0)) => {
    const maxLine = lines.reduce((m, l) => Math.max(m, l.id), 0);
    return {
      edges,
      nodes: [],
      lines,
      leads,
      buildings: [],
      facilities: [],
      zones: [],
      render: {
        phases: new Float32Array(0),
        meta: new Float32Array((maxLine + 1) * 32),
        samples: new Float32Array(0),
        lineTable: new Float32Array((maxLine + 1) * 8),
        edgeParts,
      },
      complexOf: new Map(),
      buildingLL: [],
    };
  };

  const cases = [
    {
      // K1 (Kopli): non-drawn_by_track 2-track piece where run 0 uses track 0 [0..0.45] -> crossover -> track 1 [0.55..1]
      // and run 1 uses track 0 [0..1].
      name: 'K1-kopli-side-keyOf-dropped-return-window',
      build() {
        const edges = [
          mkEdge(0, 0, 1, 1000, 2, [2, 2, 2, -2, -2, -2]),
          mkEdge(1, 2, 3, 100, 1, [0, 2, -2]), // crossover
        ];
        const pts = [mkPts(0, 0, 1000, 0), mkPts(450, 0, 550, 0, 4)];
        const lines = [{
          id: 0, ok: true, running: true, fast: false, tram: false, colour: '#cc2233', cars: 4,
          stops: [0, 1], path: [0, 2, 0], trains: [2, 2, 2],
          runRows: {
            mirror: false,
            runsOn: [false, false],
            own: [
              0, 0, 0, 0.45, 0, 0, 0,
              1, 0, 0, 1, 0, 0, -1,
              0, 1, 0.55, 1, 0, 0, 0,
            ],
            back: [
              0, 0, 0, 1, 1, 0, 0,
            ],
            faded: [],
          },
        }];
        return mkState(edges, pts, lines);
      },
    },
    {
      // K2: non-drawn_by_track 2-track piece where run 0 uses track 0 (dir 0) and run 1 uses track 1 (dir 0, same direction!)
      name: 'K2-same-dir-both-tracks-on-double',
      build() {
        const edges = [mkEdge(0, 0, 1, 1000, 2, [2, 2, 2, -2, -2, -2])];
        const pts = [mkPts(0, 0, 1000, 0)];
        const lines = [{
          id: 0, ok: true, running: true, fast: false, tram: false, colour: '#cc2233', cars: 4,
          stops: [0, 1], path: [0], trains: [2, 2, 2],
          runRows: {
            mirror: false,
            runsOn: [false, false],
            own: [0, 0, 0, 1, 0, 0, 0],
            back: [0, 1, 0, 1, 0, 0, 0],
            faded: [],
          },
        }];
        return mkState(edges, pts, lines);
      },
    },
    {
      // K3: consecutive rows on same (piece, dir) with DIFFERENT tracks (entryOf drops 2nd track!)
      name: 'K3-consecutive-same-piece-dir-different-tracks',
      build() {
        const edges = [mkEdge(0, 0, 1, 1000, 3, [4, 4, 4, 0, 0, 0, -4, -4, -4])];
        const pts = [mkPts(0, 0, 1000, 0)];
        const lines = [{
          id: 0, ok: true, running: true, fast: false, tram: false, colour: '#cc2233', cars: 4,
          stops: [0, 1], path: [0], trains: [2, 2, 2],
          runRows: {
            mirror: false,
            runsOn: [false, false],
            own: [
              0, 0, 0, 0.5, 0, 0, -1,
              0, 1, 0.5, 1, 0, 0, -1,
            ],
            back: [],
            faded: [],
          },
        }];
        return mkState(edges, pts, lines);
      },
    },
    {
      // K4: single-lead crossover on a tapered double track (end offset differs from mid offset)
      name: 'K4-single-lead-on-tapered-double',
      build() {
        const edges = [
          mkEdge(0, 0, 1, 500, 1, [0, 0, -2]),
          mkEdge(1, 1, 2, 1000, 2, [2, 3, 2, -2, -2, -2]),
        ];
        const pts = [mkPts(0, 0, 500, 0), mkPts(500, 0, 1500, 0)];
        // Lead at node 1 on piece 1 end 0: from=-2 to=+3 (effective offset at node!) from single=0
        const leads = new Float32Array([1, 1, 0, -2, 3, 0]);
        const lines = [{
          id: 0, ok: true, running: true, fast: false, tram: false, colour: '#cc2233', cars: 4,
          stops: [0, 2], path: [0, 2], trains: [2, 2, 2],
          runRows: {
            mirror: true,
            runsOn: [false, false],
            own: [
              0, 0, 0, 1, 0, 0, -1,
              1, 0, 0, 1, 0, 0, 0,
            ],
            back: [],
            faded: [],
          },
        }];
        return mkState(edges, pts, lines, leads);
      },
    },
    {
      // K5: Kopli same-dir crossover on non-drawn_by_track double (run 0 crosses 0->1, run 1 runs track 0 in same dir)
      name: 'K5-kopli-samedir-crossover-return-gap',
      build() {
        const edges = [
          mkEdge(0, 0, 1, 1000, 2, [2, 2, 2, -2, -2, -2]),
          mkEdge(1, 2, 3, 100, 1, [0, 2, -2]),
        ];
        const pts = [mkPts(0, 0, 1000, 0), mkPts(450, 0, 550, 0, 4)];
        const lines = [{
          id: 0, ok: true, running: true, fast: false, tram: false, colour: '#cc2233', cars: 4,
          stops: [0, 1], path: [0, 2, 0], trains: [2, 2, 2],
          runRows: {
            mirror: false,
            runsOn: [false, false],
            own: [
              0, 0, 0, 0.45, 0, 0, 0,
              1, 0, 0, 1, 0, 0, -1,
              0, 1, 0.55, 1, 0, 0, 0,
            ],
            back: [
              0, 0, 0, 1, 0, 0, 0,
            ],
            faded: [],
          },
        }];
        return mkState(edges, pts, lines);
      },
    },
    {
      // K6: loop wrap-around single-lead crossover (runsOn[1] connects end of back to start of planPath)
      name: 'K6-loop-wrap-single-lead',
      build() {
        const edges = [
          mkEdge(0, 0, 1, 500, 1, [0, 0, -2]),
          mkEdge(1, 1, 2, 1000, 2, [2, 2, 2, -2, -2, -2]),
        ];
        const pts = [mkPts(0, 0, 500, 0), mkPts(500, 0, 1500, 0)];
        const leads = new Float32Array([1, 1, 0, -2, 2, 0]);
        const lines = [{
          id: 0, ok: true, running: true, fast: false, tram: false, colour: '#cc2233', cars: 4,
          stops: [1, 2], path: [2], trains: [2, 2, 2],
          runRows: {
            mirror: false,
            runsOn: [false, true],
            own: [1, 0, 0, 1, 0, 0, 0],
            back: [0, 0, 0, 1, 0, 0, -1],
            faded: [],
          },
        }];
        return mkState(edges, pts, lines, leads);
      },
    },
    {
      // K7: mirrored 2-track piece drawn track-by-track (`isWideDouble` taper, e.g. T-5343 meeting a spread station)
      // where `runRows.mirror = true` and `back = []`: partner track (track 1) must still be emitted!
      name: 'K7-mirrored-wide-double-apart-partner-track',
      build() {
        const edges = [
          mkEdge(0, 0, 1, 1000, 2, [2, 5, 2, -2, -5, -2]),
        ];
        const pts = [mkPts(0, 0, 1000, 0)];
        const lines = [{
          id: 0, ok: true, running: true, fast: false, tram: false, colour: '#cc2233', cars: 4,
          stops: [0, 1], path: [0], trains: [2, 2, 2],
          runRows: {
            mirror: true,
            runsOn: [false, false],
            own: [0, 0, 0, 1, 0, 0, 0],
            back: [],
            faded: [],
          },
        }];
        return mkState(edges, pts, lines);
      },
    },
    {
      // K8: 2-track `apart` (spread) piece when `lineRows` falls back to null (e.g. path mismatch),
      // ensuring `recordEmitted` does not falsely mark track 1 as covered when only track 0 was emitted.
      name: 'K8-apart-double-fallback-recordEmitted',
      opts: { allowNullRows: true },
      build() {
        const edges = [
          mkEdge(0, 0, 1, 1000, 2, [2, 5, 2, -2, -5, -2]),
          mkEdge(1, 1, 2, 1000, 2, [2, 2, 2, -2, -2, -2]),
        ];
        const pts = [mkPts(0, 0, 1000, 0), mkPts(1000, 0, 2000, 0)];
        const lines = [{
          id: 0, ok: true, running: true, fast: false, tram: false, colour: '#cc2233', cars: 4,
          stops: [0, 2], path: [0, 2], trains: [2, 2, 2],
          runRows: {
            mirror: false,
            runsOn: [false, false],
            // Deliberately out of sync with `path` so `rowsOfLine` returns null and fallback + guarantee pass runs
            own: [0, 0, 0, 1, 0, 0, -1],
            back: [0, 1, 0, 1, 1, 0, -1],
            faded: [],
          },
        }];
        return mkState(edges, pts, lines);
      },
    },
  ];

  for (const tc of cases) {
    const state = tc.build();
    const net = networkFromState(state, newNetCache(), false);
    const issues = checkContinuity(state, net, tc.opts);
    totalIssues += issues.length;
    console.log(`${issues.length ? 'FAIL' : 'PASS'}  ${tc.name} (${issues.length} issues)`);
    if (issues.length || VERBOSE) {
      for (const iss of issues.slice(0, 20)) console.log('  ', JSON.stringify(iss));
    }
  }
}

let totalIssues = 0;
if (!process.argv.includes('--real-only')) runDirectTests();
for (const sc of process.argv.includes('--real-only') ? [] : scenarios) {
  try {
    const api = sc.build();
    const { state, net } = buildNet(api);
    if (sc.verify) sc.verify(state, net);
    const issues = checkContinuity(state, net);
    totalIssues += issues.length;
    console.log(`${issues.length ? 'FAIL' : 'PASS'}  ${sc.name} (${issues.length} issues)`);
    if (issues.length || VERBOSE) {
      for (const iss of issues.slice(0, 20)) console.log('  ', JSON.stringify(iss));
    }
  } catch (err) {
    totalIssues++;
    console.log(`ERR   ${sc.name}: ${err.message}`);
  }
}

if (CHECK_REAL) {
  const raw = readFileSync(new URL('../T-007-real-nyc.save', import.meta.url));
  const buf = raw[0] === 0x1f && raw[1] === 0x8b ? gunzipSync(raw) : raw;
  const hlen = buf.readUInt32LE(4);
  const header = JSON.parse(buf.subarray(8, 8 + hlen).toString('utf8'));
  const netBytes = new Uint8Array(buf.subarray(8 + hlen));
  const [lng0, lat0] = header.origin ?? [ORIGIN_LNG, ORIGIN_LAT];
  const a = new TrackApi(lng0, lat0, true);
  const r = a.load(netBytes);
  if (!r) throw new Error(`load real save failed: ${r}`);
  const { state, net } = buildNet(a, lng0, lat0);
  const issues = checkContinuity(state, net);
  totalIssues += issues.length;
  console.log(`${issues.length ? 'FAIL' : 'PASS'}  REAL-NYC (${issues.length} issues across ${state.lines.length} lines)`);
  for (const iss of issues.slice(0, 30)) console.log('  ', JSON.stringify(iss));
}

process.exit(totalIssues > 0 ? 1 : 0);
