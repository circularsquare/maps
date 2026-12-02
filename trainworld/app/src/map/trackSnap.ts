// Track snapping, join picking, beside-track snapping, and edge/node caches (T-5108, moved out of tools.ts).

import { buildMode } from "../game/buildMode";
import { besideOn, singleTrack, stationOnTram, tool, tramTrack } from "../game/ui";
import { pointerLocal } from "./pick";
import { edgesNear, nodesNear } from "./snapIndex";
import { clickWorld } from "./clickMap";
import { edgeOf } from "../game/worldDiff";
import { edgeOff, hidden, nodeOff } from "./visibility";
import { world } from "../game/world";
import { type RouteTrackPick } from "../workers/protocol";
import { kAtY, toLocal } from "./geo";
import { laneState } from "./renderer";
import { type TrackEdge } from "../game/types";
import { isFullS, offsetsOf, slotLines, slotOrder, spreadMost } from "./trackStrokes";
import { nearestPoint } from "./trackPick";
import { fractionAlong, orderOverlapping } from "./stationSnap";
import { BESIDE_PX, DEAD_PX, DOT_MIN_PX, OVERLAP_PX, SNAP_EDGE_PX, TRACK_EDGE_PX, TRACK_NODE_PX, besideSpacingM, type Snap, type Spot } from "./toolParts";
import { layout } from "./stationTool";
import { endNode } from "./trackDraw";
import type { Tools } from "./tools";

/** What is under the pointer for building: a node, a point on track, or open ground. */
export function snap(tk: Tools, px: number, py: number, lngLat: { lng: number; lat: number }, nodes = true): Snap {
  const w = clickWorld();
  const n = tk.pickNet;
  const [fx, fy] = toLocal(lngLat.lng, lngLat.lat);
  const station = tool.peek() === "station";
  if (station) tk.alts = [];
  if (!w || !n || (tk.freeClick && tool.peek() === "track")) return { kind: "free", lx: fx, ly: fy };
  const edgePx = station ? SNAP_EDGE_PX : TRACK_EDGE_PX;
  // T-4682 / T-5121: stations and single-track drawing snap across the full width of wide/spread pieces
  // (6 m from the centre line on 4 tracks, more than TRACK_EDGE_PX once zoomed in)
  const wide = station || (tool.peek() === "track" && singleTrack.peek()) ? tk.outerTracks(w) : null;
  // T-5091: with the track tool, any track end of a wide or shifted piece at a node is within snap reach
  const nodeWide = !station && nodes && tool.peek() === "track" ? (wide ?? tk.outerTracks(w)) : null;
  const mPx = wide?.max || nodeWide?.max ? tk.pxPerMetre(fx, fy) : 0;
  // T-3162: single track picked beside double track drawn as two tracks: each of the two is a branch point across
  // its whole drawn width, so the pair's outer edge is the reach there
  const laneL = !station && tool.peek() === "track" && singleTrack.peek() ? laneState(tk.map.getZoom()) : null;
  const laneReach = laneL && laneL.t > 0 ? Math.max(edgePx, (laneL.gap * (laneL.t + laneL.share)) / 2) : edgePx;
  const doubleIds = laneReach > edgePx ? tk.doubleEnds(w).ids : null;
  let best = TRACK_NODE_PX * TRACK_NODE_PX, hit: Snap | null = null;
  // only what is near the pointer (T-724); everything with the map pitched
  const at = pointerLocal(tk.overlay, px, py);
  // T-1870: a station goes on the track at the pointer, never pulled to a node within the radius
  // (zoomed out that was a long stretch of track); `roomSnap` moves it where the platform needs room
  nodes &&= !station;
  // T-3889: tram track joins train track, so every track is a snap target whichever is picked
  const nearNodes = at && nodes ? nodesNear(w, at[0], at[1], (TRACK_NODE_PX + (nodeWide?.max ?? 0) * mPx) * at[2]) : null;
  const nearEdges = at ? edgesNear(n, at[0], at[1], Math.max(laneReach, edgePx + (wide?.max ?? 0) * mPx) * at[2]) : null;
  const wideByNode = nodeWide ? tk.nodeWideEdges(w) : null;
  for (const node of nodes ? nearNodes ?? w.nodes.values() : []) {
    if (node.bus || node.port || node.brtStation) continue; // a bus stop, a port (T-2194) or a BRT station (T-3378) is no track to build on (T-1464)
    if (nodeOff(node.id, node.builtPorts)) continue; // T-3560, T-4400, T-4407
    const [lx, ly] = toLocal(node.lng, node.lat);
    const [x, y] = tk.screen(lx, ly);
    let d = (x - px) ** 2 + (y - py) ** 2;
    if (wideByNode) {
      const atNode = wideByNode.get(node.id);
      if (atNode) {
        for (const e of atNode) {
          const ends = tk.trackEndPts(n, e, node.id);
          if (!ends.length) continue;
          // All track ends lie on the node normal; take the two endpoints farthest apart
          let a = ends[0], b = ends[0], maxD2 = 0;
          for (const p of ends) {
            for (const q of ends) {
              const d2 = (q.x - p.x) ** 2 + (q.y - p.y) ** 2;
              if (d2 > maxD2) { maxD2 = d2; a = p; b = q; }
            }
          }
          const [x0, y0] = tk.screen(a.x, a.y);
          const [x1, y1] = maxD2 > 0 ? tk.screen(b.x, b.y) : [x0, y0];
          const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
          const t = l2 > 0 ? Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / l2)) : 0;
          const ds = (x0 + t * dx - px) ** 2 + (y0 + t * dy - py) ** 2;
          if (ds < d) d = ds;
        }
      }
    }
    if (d < best) {
      best = d;
      hit = { kind: "node", node: node.id, lx, ly };
    }
  }
  // T-3190: zoomed in with single track picked, a double's loose end is picked by either of its two tracks: the
  // pointer over a track within a node radius of the end (along it) carries on that track, not a branch off it
  if (!hit && doubleIds && nodes) {
    for (const [node, { edge, fromA }] of tk.doubleEnds(w).loose) {
      const pts = n.edgePts.get(edge), nd = w.nodes.get(node);
      if (!pts || !nd || pts.length < 6 || nodeOff(node, nd.builtPorts)) continue;
      const [lx, ly] = toLocal(nd.lng, nd.lat), [x, y] = tk.screen(lx, ly);
      const k = fromA ? 3 : pts.length - 6;
      const [x1, y1] = tk.screen(pts[k], pts[k + 1]);
      const l = Math.hypot(x1 - x, y1 - y);
      if (!(l > 0)) continue;
      const along = ((px - x) * (x1 - x) + (py - y) * (y1 - y)) / l, across = Math.abs((px - x) * (y1 - y) - (py - y) * (x1 - x)) / l;
      if (Math.abs(along) > TRACK_NODE_PX || across > laneReach) continue;
      const d = along * along + across * across;
      if (d < best || !hit) {
        best = d;
        hit = { kind: "node", node, lx, ly };
      }
    }
  }
  // T-4593: single track picked, a track end connected to nothing is picked where it is drawn, as far as 3 or more
  // tracks put it from the node (6 m on 4 tracks), which the node's own radius misses
  if (!hit && nodes && singleTrack.peek() && tool.peek() === "track" && at) {
    for (const node of tk.looseIndex(w).keys()) {
      const nd = w.nodes.get(node);
      if (!nd || nd.bus || nd.port || nd.brtStation || nodeOff(node, nd.builtPorts)) continue;
      const [lx, ly] = toLocal(nd.lng, nd.lat);
      const end = tk.nearestEnd(w, n, node, fx, fy);
      if (!end?.loose) continue;
      const [ex, ey] = tk.screen(end.x, end.y), d = (ex - px) ** 2 + (ey - py) ** 2;
      if (d < best) {
        best = d;
        hit = { kind: "node", node, lx, ly };
      }
    }
  }
  if (hit) return tk.withJoin(hit, fx, fy);
  // T-3560, T-4400, T-4407: hidden track (blueprint hidden, wholly on hidden levels, or of a hidden kind) is no snap target
  const offEdges = hidden.levels || hidden.modes || hidden.blueprints ? new Set(w.edges.filter(edgeOff).map((e) => e.id)) : null;
  // each edge's nearest point within reach, px squared
  const near: { d: number; hit: Snap }[] = [];
  const tramOnly = station && !tk.autoProbe ? stationOnTram.peek() : null, tramOf = station ? tk.tramEdgeSet(w) : null, buswayOf = station ? tk.buswayEdgeSet(w) : null;
  for (const { edge, pts, ks } of nearEdges ?? [...n.edgePts].map(([edge, pts]) => ({ edge, pts, ks: null }))) {
    if (offEdges?.has(edge)) continue;
    // T-4010: a train station goes on train track only and a tram stop on tram track only
    if (tramOnly !== null && tramOf!.has(edge) !== tramOnly) continue;
    // a busway holds no station: the pointer on one is a BRT station beside it (Auto picks the bus kind)
    if (buswayOf?.has(edge)) continue;
    const outerPx = (wide?.byEdge.get(edge) ?? 0) * mPx;
    const er = doubleIds?.has(edge) ? Math.max(laneReach, edgePx + outerPx) : edgePx + outerPx;
    let eb = er * er, eh: Snap | null = null;
    for (let j = 0, k = ks ? ks[0] : 0; ks ? j < ks.length : k + 5 < pts.length; j++, k = ks ? ks[j] : k + 3) {
      const [x0, y0] = tk.screen(pts[k], pts[k + 1]);
      const [x1, y1] = tk.screen(pts[k + 3], pts[k + 4]);
      const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
      const t = l2 ? Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / l2)) : 0;
      const d = (x0 + t * dx - px) ** 2 + (y0 + t * dy - py) ** 2;
      if (d < eb) {
        eb = d;
        eh = { kind: "edge", edge, lx: pts[k] + (pts[k + 3] - pts[k]) * t, ly: pts[k + 1] + (pts[k + 4] - pts[k + 1]) * t };
      }
    }
    // (a pointer within a piece's drawn tracks is as near as one on its centre line)
    if (eh) near.push({ d: Math.max(0, Math.sqrt(eb) - outerPx), hit: eh });
  }
  if (!near.length) return { kind: "free", lx: fx, ly: fy };
  // T-5121: when drawing track over an existing crossover, prefer its 2+ track host piece over the collinear full-S single.
  const byId = !station ? tk.edgeById(w) : null;
  const isXo = (hit: Snap) => {
    if (!byId || hit.kind !== "edge") return false;
    const e = byId.get(hit.edge);
    return !!e && e.tracks === 1 && !!e.offsets && isFullS(e.offsets);
  };
  near.sort((a, b) => {
    const dd = a.d - b.d;
    if (byId && Math.abs(dd) < 0.5) {
      const xa = isXo(a.hit) ? 1 : 0, xb = isXo(b.hit) ? 1 : 0;
      if (xa !== xb) return xa - xb;
    }
    return dd;
  });
  if (!station) return tk.withJoin(near[0].hit, fx, fy);
  // T-469, T-671: what a click can place, in the order it is tried: the tracks within 4 px of the
  // nearest in orderOverlapping's order, then the rest by distance
  const close = near.filter((c) => c.d <= near[0].d + OVERLAP_PX);
  const spots = close.map((c) => { const h = c.hit as Extract<Snap, { kind: "edge" }>; return { edge: h.edge, frac: fractionAlong(n.edgePts.get(h.edge)!, h.lx, h.ly) }; });
  const order = close.length > 1 ? orderOverlapping(spots, tk.platFor(close[0].hit as Spot), w.edges, w.nodes, tk.lastStationTrack(), layout(tk, w)) : close.map((_, i) => i);
  tk.alts = [...order.map((i) => close[i].hit as Spot), ...near.slice(close.length, 5).map((c) => c.hit as Spot)];
  return tk.alts[0];
}

/** `hit` with its `pick` for the pointer at (px, py), local units */
export function withJoin(tk: Tools, hit: Snap, px: number, py: number): Snap {
  if (hit.kind === "free") return hit;
  const j = tk.joinPoint(hit, px, py);
  if (!j) return hit;
  return { ...hit, ...(j.pick ? { pick: j.pick } : {}), ...(j.dot ? { dot: j.dot } : {}), ...(j.connect && hit.kind === "node" ? { connect: true as const } : {}) };
}

/**
 * T-3137 / T-5172 (Slice 4): exact track identity (`pick`: piece, slot, chainage) under the pointer (px, py, local
 * units) at `hit`, reusing `slotLines` so map picks match drawn rails (station spreads included), plus `dot`, where
 * the hover dot sits in screen px off the hit. Zoomed out within DEAD_PX of the centre line it takes neither (the
 * sim joins the track beside the route); at a double's loose end the pointer's side always picks one (T-3956).
 */
export function joinPoint(tk: Tools, hit: Spot, px: number, py: number): { pick?: RouteTrackPick; dot?: [number, number]; connect?: true } | undefined {
  if (tool.peek() !== "track") return undefined;
  // T-4674: 2 or more tracks drawn to a node: pick the track under the pointer on a wider piece there (`bundle_pick`)
  if (!singleTrack.peek()) return hit.kind === "node" ? tk.pointerJoin(hit, px, py) : undefined;
  const lanes = laneState(tk.map.getZoom()), t = lanes.t, w = clickWorld(), n = tk.pickNet;
  if (!w || !n) return undefined;
  if (hit.kind === "node") {
    const c = tk.looseAt(w, n, hit, px, py);
    if (c) return c;
  }
  if (hit.kind === "edge") return tk.edgeTrackJoin(w, n, hit, px, py, lanes);
  const doubles = tk.doubleEnds(w);
  // T-5171 / T-5172: pick the nearest drawn track end (`slotLines` via `trackEndPts`) across all 2+ track pieces at `hit.node`
  const atNode = tk.nodeWideEdges(w).get(hit.node) ?? [];
  let best: { d: number; tx: number; ty: number; ux: number; uy: number; tracks: number; pick: RouteTrackPick } | null = null;
  for (const edge of atNode) {
    if (edge.tracks < 2) continue;
    const pts = n.edgePts.get(edge.id);
    if (!pts || pts.length < 6) continue;
    const fromA = edge.a === hit.node, i = fromA ? 0 : pts.length - 6;
    const ux = pts[i + 3] - pts[i], uy = pts[i + 4] - pts[i + 1];
    if (!(Math.hypot(ux, uy) > 0)) continue;
    for (const end of tk.trackEndPts(n, edge, hit.node)) {
      const d = Math.hypot(end.x - px, end.y - py);
      if (!best || d < best.d) best = { d, tx: end.x, ty: end.y, ux, uy, tracks: edge.tracks, pick: { piece: edge.id, slot: end.slot, s: end.s } };
    }
  }
  if (!best) return undefined;
  const loose = doubles.loose.has(hit.node);
  const ul = Math.hypot(best.ux, best.uy);
  const [fx, fy] = tk.screen(hit.lx, hit.ly), [ex, ey] = tk.screen(hit.lx + 1, hit.ly);
  const across = (Math.abs(best.ux * (py - hit.ly) - best.uy * (px - hit.lx)) / ul) * Math.hypot(ex - fx, ey - fy);
  const laneOff = (lanes.gap * t) / 2, half = (lanes.share * lanes.gap) / 2;
  const pick = t > 0 || loose ? true : across > Math.max(DEAD_PX, laneOff - half);
  if (!pick) return undefined;
  const [dx, dy] = tk.screen(best.tx, best.ty), dl = Math.hypot(dx - fx, dy - fy);
  const px0 = Math.max(dl, best.tracks === 2 ? Math.max(laneOff, DOT_MIN_PX) : DOT_MIN_PX);
  let dot: [number, number];
  if (dl > 0.5) {
    dot = [((dx - fx) / dl) * px0, ((dy - fy) / dl) * px0];
  } else if (Math.hypot(best.tx - hit.lx, best.ty - hit.ly) <= 1e-3 * kAtY(hit.ly)) {
    dot = [0, 0];
  } else {
    const sgn = Math.sign(best.ux * (best.ty - hit.ly) - best.uy * (best.tx - hit.lx)) || 1;
    const near = tk.screen(hit.lx - best.uy * (0.01 * sgn) / ul, hit.ly + best.ux * (0.01 * sgn) / ul), nl = Math.hypot(near[0] - fx, near[1] - fy) || 1;
    dot = [((near[0] - fx) / nl) * px0, ((near[1] - fy) / nl) * px0];
  }
  return { pick: best.pick, dot };
}

export function edgeById(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): Map<number, TrackEdge> {
  if (tk.edgeById_?.edges !== w.edges) {
    const map = new Map<number, TrackEdge>();
    for (const e of w.edges) map.set(e.id, e);
    tk.edgeById_ = { edges: w.edges, map };
  }
  return tk.edgeById_.map;
}

/** T-5121 / T-5172 (Slice 4): with single track picked mid-piece on any 2+ track piece, hit-test `slotLines`
 * (base + end easing + station spread) to send exact `(piece, slot, chainage)` and place `dot` on that track. */
export function edgeTrackJoin(
  tk: Tools,
  w: NonNullable<ReturnType<typeof world.peek>>,
  n: NonNullable<Tools["pickNet"]>,
  hit: Extract<Spot, { kind: "edge" }>,
  px: number,
  py: number,
  lanes: ReturnType<typeof laneState>,
): { pick: RouteTrackPick; dot: [number, number] } | undefined {
  const edge = tk.edgeById(w).get(hit.edge);
  if (!edge || edge.tracks < 2) return undefined;
  const pts = n.edgePts.get(hit.edge);
  if (!pts || pts.length < 6) return undefined;
  const lines = slotLines(pts, edge);
  if (lines.length !== edge.tracks) return undefined;
  const [fx, fy] = tk.screen(hit.lx, hit.ly), [qx, qy] = tk.screen(px, py);
  const t = lanes.t, laneOff = (lanes.gap * t) / 2, half = (lanes.share * lanes.gap) / 2;
  if (!(t > 0 || Math.hypot(qx - fx, qy - fy) > Math.max(DEAD_PX, laneOff - half))) return undefined;
  let best: { d: number; tx: number; ty: number; slot: number } | null = null;
  for (let slot = 0; slot < lines.length; slot++) {
    const [tx, ty, d] = nearestPoint(lines[slot], px, py);
    if (!best || d < best.d) best = { d, tx, ty, slot };
  }
  if (!best) return undefined;
  const s = fractionAlong(pts, hit.lx, hit.ly) * edge.lengthM;
  const [dx, dy] = tk.screen(best.tx, best.ty), dl = Math.hypot(dx - fx, dy - fy);
  let dot: [number, number];
  if (Math.hypot(best.tx - hit.lx, best.ty - hit.ly) <= 1e-3 * kAtY(hit.ly)) {
    dot = [0, 0];
  } else if (dl > 0.5) {
    const px0 = Math.max(dl, edge.tracks === 2 ? Math.max(laneOff, DOT_MIN_PX) : DOT_MIN_PX);
    dot = [((dx - fx) / dl) * px0, ((dy - fy) / dl) * px0];
  } else {
    const ox = best.tx - hit.lx, oy = best.ty - hit.ly, ol = Math.hypot(ox, oy) || 1;
    const near = tk.screen(hit.lx + (ox / ol) * 0.01, hit.ly + (oy / ol) * 0.01);
    const nl = Math.hypot(near[0] - fx, near[1] - fy) || 1;
    const px0 = Math.max(laneOff, DOT_MIN_PX);
    dot = [((near[0] - fx) / nl) * px0, ((near[1] - fy) / nl) * px0];
  }
  return { pick: { piece: edge.id, slot: best.slot, s }, dot };
}

/** T-4674, T-5091, T-5172: for 2+ tracks drawn to node `hit`, pick the track identity on a wider piece there
 * (omitting `pick` when the `k` nearest tracks are centered so `bundle_pick` takes the middle `k`), and place `dot`
 * on the midpoint of the `k` nearest tracks. */
export function pointerJoin(tk: Tools, hit: Extract<Spot, { kind: "node" }>, px: number, py: number): { pick?: RouteTrackPick; dot?: [number, number] } | undefined {
  const [nx, ny] = tk.screen(hit.lx, hit.ly), [qx, qy] = tk.screen(px, py);
  if (!(laneState(tk.map.getZoom()).t > 0 || Math.hypot(qx - nx, qy - ny) > DEAD_PX)) return undefined;
  const w = clickWorld(), n = tk.pickNet;
  let dot: [number, number] | undefined;
  let trackPick: RouteTrackPick | undefined;
  if (w && n) {
    const k = buildMode(true).count;
    const atNode = tk.nodeWideEdges(w).get(hit.node);
    const wide = atNode?.reduce<TrackEdge | null>((best, e) => (e.tracks >= k && (!best || e.tracks > best.tracks) ? e : best), null);
    if (wide) {
      const ends = tk.trackEndPts(n, wide, hit.node);
      if (ends.length >= k) {
        const sorted = [...ends].sort((a, b) => Math.hypot(a.x - px, a.y - py) - Math.hypot(b.x - px, b.y - py));
        const chosen = sorted.slice(0, k);
        let mx = 0, my = 0, slotSum = 0;
        for (const p of chosen) (mx += p.x), (my += p.y), (slotSum += p.slot);
        const [dx, dy] = tk.screen(mx / chosen.length, my / chosen.length);
        if (Math.hypot(dx - nx, dy - ny) > 0.5) dot = [dx - nx, dy - ny];
        const centered = wide.tracks > k && slotSum * 2 === (wide.tracks - 1) * k;
        if (!centered) {
          const d0 = Math.hypot(sorted[0].x - px, sorted[0].y - py);
          const d1 = sorted.length > 1 ? Math.hypot(sorted[1].x - px, sorted[1].y - py) : Infinity;
          const gap = sorted.length > 1 ? Math.hypot(sorted[0].x - sorted[1].x, sorted[0].y - sorted[1].y) : 0;
          const slot2 = gap > 1e-3 && Math.abs(d1 - d0) < 0.5 * gap ? sorted[1].slot : undefined;
          trackPick = slot2 !== undefined ? { piece: wide.id, slot: sorted[0].slot, s: sorted[0].s, slot2 } : { piece: wide.id, slot: sorted[0].slot, s: sorted[0].s };
        }
      }
    }
  }
  return trackPick || dot ? { ...(trackPick ? { pick: trackPick } : {}), ...(dot ? { dot } : {}) } : undefined;
}

/** T-5091: per node, the pieces ending there with tracks off the centre line (`outerTracks`), kept while `w.edges` is the same */
export function nodeWideEdges(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): Map<number, TrackEdge[]> {
  if (tk.nodeWideEdges_?.edges !== w.edges) {
    const wide = tk.outerTracks(w).byEdge, at = new Map<number, TrackEdge[]>();
    for (const e of w.edges) {
      if (!wide.has(e.id)) continue;
      for (const node of e.a === e.b ? [e.a] : [e.a, e.b]) {
        const list = at.get(node);
        list ? list.push(e) : at.set(node, [e]);
      }
    }
    tk.nodeWideEdges_ = { edges: w.edges, at };
  }
  return tk.nodeWideEdges_.at;
}

/** T-5091 / T-5171 / T-5172: each track end of piece `e` at `node` read from `slotLines` (in slot order 0..tracks-1,
 * left looking a to b; base + end easing + station spread included), with `idx` in `offsets` order for `e.loose`. */
export function trackEndPts(n: NonNullable<Tools["pickNet"]>, e: TrackEdge, node: number): { x: number; y: number; slot: number; idx: number; s: number }[] {
  const pts = n.edgePts.get(e.id);
  if (!pts || pts.length < 6) return [];
  const fromA = e.a === node, s = fromA ? 0 : e.lengthM;
  const lines = slotLines(pts, e);
  const order = slotOrder(offsetsOf(e));
  const out: { x: number; y: number; slot: number; idx: number; s: number }[] = [];
  for (let slot = 0; slot < lines.length; slot++) {
    const l = lines[slot];
    if (l.length < 6) continue;
    const k = fromA ? 0 : l.length - 3;
    out.push({ x: l[k], y: l[k + 1], slot, idx: order[slot] ?? slot, s });
  }
  return out;
}

/**
 * T-4067 / T-5172: with single track picked at node `hit`, where a track ends connected to nothing (an added track's
 * loose end, `ClockEdge.loose`): of every track end there as drawn (`slotLines`), the one nearest the pointer. Where
 * that one is loose, its identity (`pick`: `link_pick`), the dot on it and `connect`; else none.
 */
export function looseAt(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>, n: NonNullable<Tools["pickNet"]>, hit: Extract<Spot, { kind: "node" }>, px: number, py: number): { pick: RouteTrackPick; dot: [number, number]; connect: true } | undefined {
  const best = tk.nearestEnd(w, n, hit.node, px, py);
  if (!best?.loose) return undefined;
  const [fx, fy] = tk.screen(hit.lx, hit.ly), [tx, ty] = tk.screen(best.x, best.y), dl = Math.hypot(tx - fx, ty - fy);
  const px0 = Math.max(dl, DOT_MIN_PX);
  return { pick: best.pick, dot: dl > 0.5 ? [((tx - fx) / dl) * px0, ((ty - fy) / dl) * px0] : [0, 0], connect: true };
}

/** every track end at `node` as drawn (`slotLines`), of those the one nearest (px, py), local units;
 * only at a node where a track ends connected to nothing (`looseIndex`) */
export function nearestEnd(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>, n: NonNullable<Tools["pickNet"]>, node: number, px: number, py: number): { d: number; x: number; y: number; loose: boolean; pick: RouteTrackPick } | null {
  const at = tk.looseIndex(w).get(node);
  if (!at) return null;
  let best: { d: number; x: number; y: number; loose: boolean; pick: RouteTrackPick } | null = null;
  for (const e of at) {
    const fromA = e.a === node;
    for (const end of tk.trackEndPts(n, e, node)) {
      const d = Math.hypot(end.x - px, end.y - py);
      if (!best || d < best.d) {
        best = { d, x: end.x, y: end.y, loose: (((e.loose?.[end.idx] ?? 0) >> (fromA ? 0 : 1)) & 1) === 1, pick: { piece: e.id, slot: end.slot, s: end.s } };
      }
    }
  }
  return best;
}

/** T-4682: per piece drawn with tracks off its centre line, how far its outermost track lies from it, m (`ClockEdge.offsets`, double
 * track's 2 m), and the greatest of them; kept while the world's edges are the same */
export function outerTracks(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): { byEdge: Map<number, number>; max: number } {
  if (tk.outerTracks_?.edges !== w.edges) {
    const byEdge = new Map<number, number>();
    let max = 0;
    for (const e of w.edges) {
      const offs = offsetsOf(e);
      let m = 0;
      for (const o of offs) m = Math.max(m, Math.abs(o));
      // (T-4828: and at a station whose platforms push them apart, as far again as the furthest push)
      m += spreadMost(e);
      if (m > 0) byEdge.set(e.id, m), max = Math.max(max, m);
    }
    tk.outerTracks_ = { edges: w.edges, byEdge, max };
  }
  return tk.outerTracks_;
}

/** CSS px per metre on the ground at local point (lx, ly) */
export function pxPerMetre(tk: Tools, lx: number, ly: number): number {
  const k = kAtY(ly), [x0, y0] = tk.screen(lx, ly), [x1, y1] = tk.screen(lx + k, ly);
  return Math.hypot(x1 - x0, y1 - y0);
}

/** T-4067: per node where a track ends connected to nothing (`ClockEdge.loose`), every piece there, kept while the
 * world's edges are the same */
export function looseIndex(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): Map<number, TrackEdge[]> {
  if (tk.looseIndex_?.edges !== w.edges) {
    const want = new Set<number>(), at = new Map<number, TrackEdge[]>();
    for (const e of w.edges) for (const b of e.loose ?? []) {
      if (b & 1) want.add(e.a);
      if (b & 2) want.add(e.b);
    }
    if (want.size) for (const e of w.edges) for (const node of e.a === e.b ? [e.a] : [e.a, e.b]) {
      if (!want.has(node)) continue;
      const v = at.get(node);
      if (v) v.push(e);
      else at.set(node, [e]);
    }
    tk.looseIndex_ = { edges: w.edges, at };
  }
  return tk.looseIndex_.at;
}

/** the world's double track (crossovers aside), and its pieces by the nodes at their ends, kept while its edges are the same */
export function doubleEnds(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>) {
  if (tk.doubleIndex?.edges !== w.edges) {
    const ids = new Set<number>(), singles = new Set<number>(), byNode = new Map<number, number[]>(), ends = new Map<number, number>();
    for (const e of w.edges) {
      for (const k of [e.a, e.b]) ends.set(k, (ends.get(k) ?? 0) + 1);
      if (e.tracks === 1) singles.add(e.id);
      if (e.tracks !== 2) continue;
      ids.add(e.id);
      for (const k of [e.a, e.b]) byNode.set(k, [...(byNode.get(k) ?? []), e.id]);
    }
    // T-3190: nodes where a double piece just ends
    const loose = new Map<number, { edge: number; fromA: boolean }>();
    for (const [node, es] of byNode) if (es.length === 1 && ends.get(node) === 1) loose.set(node, { edge: es[0], fromA: w.edges.find((e) => e.id === es[0])!.a === node });
    tk.doubleIndex = { edges: w.edges, ids, byNode, loose, singles };
  }
  return tk.doubleIndex;
}

/** the ids of the world's tram edges (T-2926), kept while its edges are the same */
export function tramEdgeSet(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): Set<number> {
  if (tk.tramEdges?.edges !== w.edges) tk.tramEdges = { edges: w.edges, set: new Set(w.edges.filter((e) => e.kind === 2 || e.kind === 3).map((e) => e.id)) };
  return tk.tramEdges.set;
}

export function buswayEdgeSet(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): Set<number> {
  if (tk.buswayEdges?.edges !== w.edges) tk.buswayEdges = { edges: w.edges, set: new Set(w.edges.filter((e) => e.kind === 4).map((e) => e.id)) };
  return tk.buswayEdges.set;
}

/** whether a station spot is on tram track (T-2926) */
export function tramSpot(tk: Tools, s: Snap | null | undefined): boolean {
  const w = clickWorld();
  if (!s || !w) return false;
  if (s.kind === "free") return false;
  return s.kind === "node" ? [2, 3].includes(w.nodes.get(s.node)?.kind ?? 0) : tk.tramEdgeSet(w).has(s.edge);
}

/** T-1685: with Snap beside on, open ground within BESIDE_PX of track: the nearest piece, and the
 * spot `besideSpacingM` from it on the pointer's side (local units) */
export function besideAt(tk: Tools, px: number, py: number): { edge: number; lx: number; ly: number } | null {
  const n = tk.pickNet;
  const at = pointerLocal(tk.overlay, px, py);
  if (!besideOn.peek() || !n || !at || tk.freeClick) return null;
  let best = BESIDE_PX * BESIDE_PX, hit: { edge: number; lx: number; ly: number } | null = null;
  const w = clickWorld(), tramOf = w ? tk.tramEdgeSet(w) : null, fam = tramTrack.peek();
  for (const { edge, pts, ks } of edgesNear(n, at[0], at[1], BESIDE_PX * at[2]) ?? []) {
    const ed = w ? edgeOf(w, edge) : undefined;
    if (ed && edgeOff(ed)) continue;
    if (tramOf && tramOf.has(edge) !== fam) continue;
    for (let j = 0, k = ks ? ks[0] : 0; ks ? j < ks.length : k + 5 < pts.length; j++, k = ks ? ks[j] : k + 3) {
      const [x0, y0] = tk.screen(pts[k], pts[k + 1]);
      const [x1, y1] = tk.screen(pts[k + 3], pts[k + 4]);
      const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
      const t = l2 ? Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / l2)) : 0;
      const d = (x0 + t * dx - px) ** 2 + (y0 + t * dy - py) ** 2;
      if (d >= best) continue;
      best = d;
      const ux = pts[k + 3] - pts[k], uy = pts[k + 4] - pts[k + 1], ul = Math.hypot(ux, uy) || 1;
      const fx = pts[k] + ux * t, fy = pts[k + 1] + uy * t;
      const side = Math.sign(ux * (at[1] - fy) - uy * (at[0] - fx)) || 1;
      const gap = besideSpacingM(ed?.tracks ?? 2, buildMode(true).count);
      hit = { edge, lx: fx - (uy / ul) * gap * side, ly: fy + (ux / ul) * gap * side };
    }
  }
  return hit;
}

/** T-4870: the track a segment's end at `s` (the pointer at px, py) is drawn beside, for the ghost and the click alike:
 * open ground beside track with the snap on; at a run's start not where a real line's `ring` or a street takes the
 * start (T-727d, T-2927), after it not on a snapped route nor straight on with Ctrl (T-3260) */
export function besideFor(tk: Tools, s: Snap, px: number, py: number, ring: [number, number] | null): { edge: number; lx: number; ly: number } | null {
  if (s.kind !== "free" || (tk.start ? tk.snapped || tk.straightOn() : !!ring || tk.street.isOn)) return null;
  return tk.besideAt(px, py);
}

/** T-707, T-4870: the pointer at (px, py), snapped to `s`, is on the run's start: a click there ends the run (a segment
 * never ends where it starts), so no ghost is drawn to it */
export function onStart(tk: Tools, px: number, py: number, s: Snap): boolean {
  const from = tk.start;
  if (!from) return false;
  const [sx, sy] = tk.screen(...toLocal(from.lng, from.lat)), se = tk.endOf(s);
  return Math.hypot(sx - px, sy - py) < 6 || (se.kind === "node" && se.node === endNode(from.end));
}
