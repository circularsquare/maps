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
import { isFullS, isWideNarrowEdge, offsetsOf, slotLines, slotOrder, spreadMost } from "./trackStrokes";
import { trackDir } from "../game/oneTrack";
import { nearestPoint } from "./trackPick";
import { fractionAlong, orderOverlapping } from "./stationSnap";
import { BESIDE_PX, DEAD_PX, DOT_MIN_PX, OVERLAP_PX, SNAP_EDGE_PX, STATION_END_SIDE_M, STATION_END_SNAP_M, TRACK_EDGE_PX, TRACK_NODE_PX, besideSpacingM, type Snap, type Spot } from "./toolParts";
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
  const singleEndFan = !station && nodes && tool.peek() === "track" && singleTrack.peek();
  // (slot targets lie on the drawn track ends, pushed apart by up to a few SLOT_MIN_GAP_PX where tracks lie close)
  const nearNodes = at && nodes ? nodesNear(w, at[0], at[1], (TRACK_NODE_PX + (nodeWide?.max ?? 0) * mPx + (singleEndFan ? 3 * SLOT_MIN_GAP_PX : 0)) * at[2]) : null;
  const nearEdges = at ? edgesNear(n, at[0], at[1], Math.max(laneReach, edgePx + (wide?.max ?? 0) * mPx) * at[2]) : null;
  const wideByNode = nodeWide ? tk.nodeWideEdges(w) : null;
  const startNodeId = tk.start ? endNode(tk.start.end) : undefined;
  for (const node of nodes ? nearNodes ?? w.nodes.values() : []) {
    if (node.bus || node.port || node.brtStation) continue; // a bus stop, a port (T-2194) or a BRT station (T-3378) is no track to build on (T-1464)
    if (nodeOff(node.id, node.builtPorts)) continue; // T-3560, T-4400, T-4407
    const [lx, ly] = toLocal(node.lng, node.lat);
    const [x, y] = tk.screen(lx, ly);
    let d = (x - px) ** 2 + (y - py) ** 2;
    if (singleEndFan && startNodeId !== node.id) {
      const st = slotTargetsAt(tk, w, n, node.id, false);
      if (st) d = Math.min(d, stripDist2(st.slots, px, py));
    }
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
  const singleTrackDraw = !station && tool.peek() === "track" && singleTrack.peek();
  const startSlots = singleTrackDraw && tk.start ? bundleStartSlots(tk, w) : null;
  if (hit) {
    const res = tk.withJoin(hit, fx, fy);
    if (!singleTrackDraw) return res;
    const multiNode = hit.kind === "node" && (wideByNode?.get(hit.node) ?? []).some((e) => e.tracks >= 2);
    const blocked =
      res.kind !== "free" && res.pick
        ? notBesideStart(startSlots, res.pick)
        : multiNode && (startSlots !== null || (laneL?.t ?? 0) > 0);
    if (!blocked) return res;
  }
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
  if (!near.length) {
    if (station && !tk.noSnap) {
      const end = danglingEndSnap(tk, w, n, fx, fy, wide, offEdges, tramOnly, tramOf, buswayOf);
      if (end) return end;
    }
    return { kind: "free", lx: fx, ly: fy };
  }
  // T-5121 / T-5201: when drawing track over a parallel bundle with an existing crossover, ignore the collinear
  // full-S crossover single (the sim refuses splitting it anyway, and it must never win or catch rejected bundle hits).
  const byId = !station ? tk.edgeById(w) : null;
  const isXo = (hit: Snap) => {
    if (!byId || hit.kind !== "edge") return false;
    const e = byId.get(hit.edge);
    return !!e && e.tracks === 1 && !!e.offsets && isFullS(e.offsets);
  };
  const hasMulti = byId ? near.some((c) => c.hit.kind === "edge" && (byId.get(c.hit.edge)?.tracks ?? 0) >= 2) : false;
  const candidates = hasMulti ? near.filter((c) => !isXo(c.hit)) : near;
  if (!candidates.length) return { kind: "free", lx: fx, ly: fy };
  candidates.sort((a, b) => {
    const dd = a.d - b.d;
    if (byId && Math.abs(dd) < 0.5) {
      const xa = isXo(a.hit) ? 1 : 0, xb = isXo(b.hit) ? 1 : 0;
      if (xa !== xb) return xa - xb;
    }
    return dd;
  });
  if (!station) {
    if (!singleTrackDraw) return tk.withJoin(candidates[0].hit, fx, fy);
    for (const c of candidates) {
      const e = c.hit.kind === "edge" ? byId!.get(c.hit.edge) : undefined;
      const res = tk.withJoin(c.hit, fx, fy);
      if (e && e.tracks >= 2) {
        if (res.kind !== "free" && res.pick) {
          if (notBesideStart(startSlots, res.pick)) continue;
          return res;
        }
        if (startSlots !== null || (laneL?.t ?? 0) > 0) continue;
      }
      return res;
    }
    return { kind: "free", lx: fx, ly: fy };
  }
  // T-469, T-671: what a click can place, in the order it is tried: the tracks within 4 px of the
  // nearest in orderOverlapping's order, then the rest by distance
  const close = near.filter((c) => c.d <= near[0].d + OVERLAP_PX);
  const spots = close.map((c) => { const h = c.hit as Extract<Snap, { kind: "edge" }>; return { edge: h.edge, frac: fractionAlong(n.edgePts.get(h.edge)!, h.lx, h.ly) }; });
  const order = close.length > 1 ? orderOverlapping(spots, tk.platFor(close[0].hit as Spot), w.edges, w.nodes, tk.lastStationTrack(), layout(tk, w)) : close.map((_, i) => i);
  tk.alts = [...order.map((i) => close[i].hit as Spot), ...near.slice(close.length, 5).map((c) => c.hit as Spot)];
  return tk.alts[0];
}

/** T-5296: when the station tool misses every edge within `SNAP_EDGE_PX`, snap onto a nearby dangling track end
 * (`ports === 1`, no station) if the pointer lies within `STATION_END_SNAP_M` ahead of the end and within
 * `STATION_END_SIDE_M` past its outer track width, so off-end clicks join the track instead of starting a free station. */
function danglingEndSnap(
  tk: Tools,
  w: NonNullable<ReturnType<typeof clickWorld>>,
  n: NonNullable<Tools["pickNet"]>,
  fx: number,
  fy: number,
  wide: { byEdge: Map<number, number>; max: number } | null,
  offEdges: Set<number> | null,
  tramOnly: boolean | null,
  tramOf: Set<number> | null,
  buswayOf: Set<number> | null,
): Spot | null {
  const k = kAtY(fy) || 1;
  const maxReach = Math.hypot(STATION_END_SNAP_M, (wide?.max ?? 0) + STATION_END_SIDE_M) * k;
  const candNodes = nodesNear(w, fx, fy, maxReach, "track") ?? w.nodes.values();
  let lay: ReturnType<typeof layout> | null = null;
  const hits: { d: number; hit: Spot }[] = [];
  for (const node of candNodes) {
    if (node.ports !== 1 || node.platform > 0 || node.bus || node.port || node.brtStation) continue;
    if (nodeOff(node.id, node.builtPorts)) continue;
    lay ??= layout(tk, w);
    const edges = lay.byNode.get(node.id);
    if (!edges || edges.length !== 1) continue;
    const edgeId = edges[0];
    if (offEdges?.has(edgeId)) continue;
    if (tramOnly !== null && tramOf!.has(edgeId) !== tramOnly) continue;
    if (buswayOf?.has(edgeId)) continue;
    const e = lay.byId.get(edgeId);
    const pts = n.edgePts.get(edgeId);
    if (!e || !pts || pts.length < 6) continue;
    const fromA = e.a === node.id;
    const i0 = fromA ? 0 : pts.length - 3;
    const ex = pts[i0], ey = pts[i0 + 1];
    let tx = 0, ty = 0, tl = 0;
    for (let step = 3; step < pts.length; step += 3) {
      const i1 = fromA ? step : pts.length - 3 - step;
      tx = ex - pts[i1];
      ty = ey - pts[i1 + 1];
      tl = Math.hypot(tx, ty);
      if (tl > 1e-9) break;
    }
    if (!(tl > 1e-9)) continue;
    const ux = tx / tl, uy = ty / tl;
    const dx = fx - ex, dy = fy - ey;
    const ek = kAtY(ey) || 1;
    const alongM = (dx * ux + dy * uy) / ek;
    const acrossM = Math.abs(-dx * uy + dy * ux) / ek;
    const outerM = wide?.byEdge.get(edgeId) ?? 0;
    if (alongM < 0 || alongM > STATION_END_SNAP_M || acrossM > outerM + STATION_END_SIDE_M) continue;
    hits.push({ d: Math.hypot(alongM, Math.max(0, acrossM - outerM)), hit: { kind: "node", node: node.id, lx: ex, ly: ey } });
  }
  if (!hits.length) return null;
  hits.sort((a, b) => a.d - b.d);
  tk.alts = hits.slice(0, 5).map((c) => c.hit);
  return tk.alts[0];
}

/** `hit` with its `pick` for the pointer at (px, py), local units */
export function withJoin(tk: Tools, hit: Snap, px: number, py: number): Snap {
  if (hit.kind === "free") return hit;
  const j = tk.joinPoint(hit, px, py);
  if (!j) return hit;
  return { ...hit, ...(j.pick ? { pick: j.pick } : {}), ...(j.dot ? { dot: j.dot } : {}), ...(j.dots && hit.kind === "node" ? { dots: j.dots } : {}), ...(j.connect && hit.kind === "node" ? { connect: true as const } : {}) };
}

/**
 * T-3137 / T-5172 (Slice 4): exact track identity (`pick`: piece, slot, chainage) under the pointer (px, py, local
 * units) at `hit`, reusing `slotLines` so map picks match drawn rails (station spreads included), plus `dot`, where
 * the hover dot sits in screen px off the hit. Zoomed out within DEAD_PX of the centre line it takes neither (the
 * sim joins the track beside the route); at a double's loose end the pointer's side always picks one (T-3956).
 */
export function joinPoint(tk: Tools, hit: Spot, px: number, py: number): { pick?: RouteTrackPick; dot?: [number, number]; dots?: [number, number][]; connect?: true } | undefined {
  if (tool.peek() !== "track") return undefined;
  // T-4674: 2 or more tracks drawn to a node: pick the track under the pointer on a wider piece there (`bundle_pick`)
  if (!singleTrack.peek()) return hit.kind === "node" ? tk.pointerJoin(hit, px, py) : undefined;
  const lanes = laneState(tk.map.getZoom()), t = lanes.t, w = clickWorld(), n = tk.pickNet;
  if (!w || !n) return undefined;
  if (hit.kind === "node") {
    const st = !(tk.start && endNode(tk.start.end) === hit.node) ? slotTargetsAt(tk, w, n, hit.node, false) : null;
    if (st) {
      const [qx, qy] = tk.screen(px, py);
      let best = st.slots[0], bestD = Infinity;
      for (const s of st.slots) {
        const d = Math.hypot(s.sx - qx, s.sy - qy);
        if (d < bestD) (bestD = d), (best = s);
      }
      return { pick: best.pick, dot: [best.dx, best.dy], ...(best.loose ? { connect: true as const } : {}) };
    }
    const c = tk.looseAt(w, n, hit, px, py);
    if (c) return c;
  }
  if (hit.kind === "edge") return tk.edgeTrackJoin(w, n, hit, px, py, lanes);
  const doubles = tk.doubleEnds(w);
  // T-5171 / T-5172 / T-5201: pick the nearest drawn track end (`slotLines` via `trackEndPts`) across all 2+ track pieces at `hit.node`
  const atNode = tk.nodeWideEdges(w).get(hit.node) ?? [];
  const [qx, qy] = tk.screen(px, py);
  let best: { d: number; tx: number; ty: number; sx: number; sy: number; ux: number; uy: number; tracks: number; edge: TrackEdge; pick: RouteTrackPick } | null = null;
  for (const edge of atNode) {
    if (edge.tracks < 2) continue;
    const pts = n.edgePts.get(edge.id);
    if (!pts || pts.length < 6) continue;
    const fromA = edge.a === hit.node, i = fromA ? 0 : pts.length - 6;
    const ux = pts[i + 3] - pts[i], uy = pts[i + 4] - pts[i + 1];
    if (!(Math.hypot(ux, uy) > 0)) continue;
    for (const end of tk.trackEndPts(n, edge, hit.node)) {
      const [sx, sy] = tk.screen(end.x, end.y);
      const d = Math.hypot(sx - qx, sy - qy);
      if (!best || d < best.d) best = { d, tx: end.x, ty: end.y, sx, sy, ux, uy, tracks: edge.tracks, edge, pick: { piece: edge.id, slot: end.slot, s: end.s } };
    }
  }
  if (!best) {
    // Shifted single-track end: place the snap ring directly on the drawn rail endpoint.
    let sBest: { d: number; sx: number; sy: number } | null = null;
    for (const edge of atNode) {
      if (edge.tracks !== 1) continue;
      for (const end of tk.trackEndPts(n, edge, hit.node)) {
        const [sx, sy] = tk.screen(end.x, end.y);
        const d = Math.hypot(sx - qx, sy - qy);
        if (!sBest || d < sBest.d) sBest = { d, sx, sy };
      }
    }
    if (!sBest) return undefined;
    const [fx, fy] = tk.screen(hit.lx, hit.ly);
    const dx = sBest.sx - fx, dy = sBest.sy - fy;
    return Math.hypot(dx, dy) > 0.5 ? { dot: [dx, dy] } : undefined;
  }
  const loose = doubles.loose.has(hit.node);
  const ul = Math.hypot(best.ux, best.uy);
  const [fx, fy] = tk.screen(hit.lx, hit.ly);
  const laneOff = (lanes.gap * t) / 2, half = (lanes.share * lanes.gap) / 2;
  if (!loose) {
    let second: { d: number; sx: number; sy: number } | null = null;
    for (const end of tk.trackEndPts(n, best.edge, hit.node)) {
      if (end.slot === best.pick.slot) continue;
      const [sx, sy] = tk.screen(end.x, end.y);
      const d = Math.hypot(sx - qx, sy - qy);
      if (!second || d < second.d) second = { d, sx, sy };
    }
    if (second && inTrackGap(qx, qy, best.sx, best.sy, second.sx, second.sy, half)) return undefined;
  }
  const dx = best.sx, dy = best.sy, dl = Math.hypot(dx - fx, dy - fy);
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

/** T-5201: true when pointer (qx, qy) lies in the empty space between its nearest rail (bx, by) and the
 * adjacent rail (sx, sy), or within DEAD_PX of their midpoint when zoomed out before the rails part. */
function inTrackGap(qx: number, qy: number, bx: number, by: number, sx: number, sy: number, half: number): boolean {
  const vx = sx - bx, vy = sy - by, pairGap = Math.hypot(vx, vy);
  if (!(pairGap > 1e-3)) return false;
  const dot = (qx - bx) * vx + (qy - by) * vy;
  if (dot > 0) {
    const midDist = pairGap / 2 - dot / pairGap;
    return midDist <= Math.max(DEAD_PX, pairGap / 2 - half);
  }
  if (pairGap < 2 * DEAD_PX) {
    return Math.hypot(qx - (bx + sx) / 2, qy - (by + sy) / 2) <= DEAD_PX;
  }
  return false;
}

/** T-5201: on the bundle a single track is drawn from (`bundleStartSlots`), only the track beside the start's is a
 * join (a crossover); the start's own track and the ones past its neighbours are not */
function notBesideStart(startSlots: Map<number, number> | null, pick: RouteTrackPick): boolean {
  return !!startSlots?.has(pick.piece) && Math.abs(pick.slot - startSlots.get(pick.piece)!) !== 1;
}

/** T-5201: when drawing a single track from a 2+ track piece, map every piece on that continuous parallel bundle
 * chain (across plain joints and crossover nodes, up to 8 hops) to the start slot on that piece (or NaN if the
 * start had no track pick). Null when `tk.start` is not on a 2+ track bundle. */
function bundleStartSlots(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): Map<number, number> | null {
  const st = tk.start;
  if (!st) return null;
  const byId = tk.edgeById(w);
  let startEdge: TrackEdge | undefined;
  let startSlot = NaN;
  if (st.pick) {
    startEdge = byId.get(st.pick.piece);
    startSlot = st.pick.slot;
  } else if (st.end.kind === "edge") {
    startEdge = byId.get(st.end.edge);
  } else if (st.end.kind === "node") {
    startEdge = (tk.nodeWideEdges(w).get(st.end.node) ?? []).find((e) => e.tracks >= 2);
  }
  if (!startEdge || startEdge.tracks < 2) return null;
  const nTracks = startEdge.tracks;
  const map = new Map<number, number>([[startEdge.id, startSlot]]);
  const wideByNode = tk.nodeWideEdges(w);
  const walk = (edge: TrackEdge, node: number, slot: number) => {
    let cur = edge, curNode = node, curSlot = slot;
    for (let hop = 0; hop < 8; hop++) {
      if ((w.nodes.get(curNode)?.platform ?? 0) > 0) break;
      const peers = (wideByNode.get(curNode) ?? []).filter((e) => e.id !== cur.id && e.tracks === nTracks);
      if (peers.length !== 1) break;
      const next = peers[0];
      if (map.has(next.id)) break;
      const flipped = (cur.a === curNode) === (next.a === curNode);
      curSlot = Number.isNaN(curSlot) ? NaN : flipped ? nTracks - 1 - curSlot : curSlot;
      map.set(next.id, curSlot);
      curNode = next.a === curNode ? next.b : next.a;
      cur = next;
    }
  };
  walk(startEdge, startEdge.a, startSlot);
  if (startEdge.b !== startEdge.a) walk(startEdge, startEdge.b, startSlot);
  return map;
}

/** T-5121 / T-5172 / T-5201: with single track picked mid-piece on any 2+ track piece, hit-test `slotLines`
 * (base + end easing + station spread) to send exact `(piece, slot, chainage)` and place `dot` on that track,
 * rejecting the empty space between parallel tracks. */
export function edgeTrackJoin(
  tk: Tools,
  w: NonNullable<ReturnType<typeof world.peek>>,
  n: NonNullable<Tools["pickNet"]>,
  hit: Extract<Spot, { kind: "edge" }>,
  px: number,
  py: number,
  lanes: ReturnType<typeof laneState>,
): { pick?: RouteTrackPick; dot: [number, number] } | undefined {
  const edge = tk.edgeById(w).get(hit.edge);
  if (!edge) return undefined;
  const pts = n.edgePts.get(hit.edge);
  if (!pts || pts.length < 6) return undefined;
  if (edge.tracks === 1) {
    if (!isWideNarrowEdge(edge) && !edge.spread?.length) return undefined;
    const line = slotLines(pts, edge)[0];
    if (!line || line.length < 6) return undefined;
    const [tx, ty] = nearestPoint(line, px, py);
    const [fx, fy] = tk.screen(hit.lx, hit.ly), [sx, sy] = tk.screen(tx, ty);
    const dx = sx - fx, dy = sy - fy;
    return Math.hypot(dx, dy) > 0.5 ? { dot: [dx, dy] } : undefined;
  }
  if (edge.tracks < 2) return undefined;
  const lines = slotLines(pts, edge);
  if (lines.length !== edge.tracks) return undefined;
  const [fx, fy] = tk.screen(hit.lx, hit.ly), [qx, qy] = tk.screen(px, py);
  const t = lanes.t, laneOff = (lanes.gap * t) / 2, half = (lanes.share * lanes.gap) / 2;
  let best: { d: number; tx: number; ty: number; sx: number; sy: number; slot: number } | null = null;
  let second: { d: number; sx: number; sy: number } | null = null;
  for (let slot = 0; slot < lines.length; slot++) {
    const [tx, ty] = nearestPoint(lines[slot], px, py);
    const [sx, sy] = tk.screen(tx, ty);
    const d = Math.hypot(qx - sx, qy - sy);
    if (!best || d < best.d) {
      if (best) second = best;
      best = { d, tx, ty, sx, sy, slot };
    } else if (!second || d < second.d) {
      second = { d, sx, sy };
    }
  }
  if (!best) return undefined;
  if (second && inTrackGap(qx, qy, best.sx, best.sy, second.sx, second.sy, half)) return undefined;
  const s = fractionAlong(pts, hit.lx, hit.ly) * edge.lengthM;
  const dx = best.sx, dy = best.sy, dl = Math.hypot(dx - fx, dy - fy);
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

/** T-4674, T-5091, T-5172, T-5255: for 2+ tracks drawn to node `hit`, pick the `k` nearest adjacent tracks on a
 * wider piece there, locking their exact track identities (`pick` with `slot2` for even `k`) and returning `dots`
 * (one yellow dot per chosen track) so hovering a 4-track end shows 2 dots and clicking locks those exact tracks. */
export function pointerJoin(tk: Tools, hit: Extract<Spot, { kind: "node" }>, px: number, py: number): { pick?: RouteTrackPick; dot?: [number, number]; dots?: [number, number][] } | undefined {
  const [nx, ny] = tk.screen(hit.lx, hit.ly), [qx, qy] = tk.screen(px, py);
  const w = clickWorld(), n = tk.pickNet;
  let dot: [number, number] | undefined;
  let dots: [number, number][] | undefined;
  let trackPick: RouteTrackPick | undefined;
  if (w && n) {
    const k = buildMode(true).count;
    const atNode = tk.nodeWideEdges(w).get(hit.node);
    const wide = atNode?.reduce<TrackEdge | null>((best, e) => (e.tracks >= k && (!best || e.tracks > best.tracks) ? e : best), null);
    if (wide) {
      const ends = tk.trackEndPts(n, wide, hit.node);
      if (ends.length >= k) {
        const wideMulti = wide.tracks > k;
        const [s0x, s0y] = tk.screen(ends[0].x, ends[0].y);
        const [s1x, s1y] = ends.length > 1 ? tk.screen(ends[1].x, ends[1].y) : [s0x, s0y];
        const apart = wideMulti && Math.hypot(s1x - s0x, s1y - s0y) > 2;
        if (!(laneState(tk.map.getZoom()).t > 0 || apart || Math.hypot(qx - nx, qy - ny) > DEAD_PX)) return undefined;
        let bestI = 0, bestD = Infinity;
        for (let i = 0; i + k <= ends.length; i++) {
          let mx = 0, my = 0;
          for (let j = 0; j < k; j++) (mx += ends[i + j].x), (my += ends[i + j].y);
          const d = Math.hypot(mx / k - px, my / k - py);
          if (d < bestD) (bestD = d), (bestI = i);
        }
        const chosen = ends.slice(bestI, bestI + k);
        if (wideMulti) {
          dots = chosen.map((p) => [p.x, p.y] as [number, number]);
          if (k % 2 === 0) {
            const a = chosen[k / 2 - 1], b = chosen[k / 2];
            trackPick = { piece: wide.id, slot: a.slot, s: a.s, slot2: b.slot };
          } else {
            const mid = chosen[(k - 1) >> 1];
            trackPick = { piece: wide.id, slot: mid.slot, s: mid.s };
          }
        } else {
          let mx = 0, my = 0;
          for (const p of chosen) (mx += p.x), (my += p.y);
          const [dx, dy] = tk.screen(mx / chosen.length, my / chosen.length);
          if (Math.hypot(dx - nx, dy - ny) > 0.5) dot = [dx - nx, dy - ny];
        }
      }
    }
  }
  return trackPick || dot || dots ? { ...(trackPick ? { pick: trackPick } : {}), ...(dot ? { dot } : {}), ...(dots ? { dots } : {}) } : undefined;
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
      if (e.tracks < 2) continue;
      ids.add(e.id);
      for (const k of [e.a, e.b]) byNode.set(k, [...(byNode.get(k) ?? []), e.id]);
    }
    // T-3190 / T-5219: nodes where a 2+ track piece just ends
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

/** T-5185: minimum screen spacing (px) between adjacent per-slot snap targets at a multi-track end node. */
export const SLOT_MIN_GAP_PX = 20;

/** T-5185 / T-5231: one selectable track slot at a multi-track end node, in screen px: on its drawn track end, moved
 * along the node normal only as far as keeps `SLOT_MIN_GAP_PX` between neighbours (`spreadApart`). */
export interface SlotTarget {
  slot: number;
  pick: RouteTrackPick;
  /** screen offset from the node centre (CSS px) */
  dx: number;
  dy: number;
  /** screen position (CSS px) */
  sx: number;
  sy: number;
  /** travel direction at this end: "into" enters the piece, "out" leaves it, "both" runs both ways */
  flow: "into" | "out" | "both";
  /** arrow angle on screen (degrees clockwise from screen right) */
  deg: number;
  /** whether this slot ends connected to nothing (`ClockEdge.loose`) */
  loose: boolean;
  /** direction match against the incoming single-track leg, or null when incoming direction is unconstrained */
  match: "match" | "conflict" | null;
}

export interface NodeSlotTargets {
  node: number;
  edge: TrackEdge;
  nx: number;
  ny: number;
  slots: SlotTarget[];
}

/** T-5185: per-slot screen-space snap targets at a multi-track end node (single multi-track piece ending at `node`,
 * or a multi-track piece with loose slots there). Null at single-track ends and mid-corridor equal-width joints.
 * T-5231: on the bundle the single track starts from, only the slots `notBesideStart` lets it join (null if none),
 * so the targets shown are the ones the pointer can pick and the node keeps its hover across all of them. */
export function slotTargetsAt(
  tk: Tools,
  w: NonNullable<ReturnType<typeof world.peek>>,
  n: NonNullable<Tools["pickNet"]>,
  node: number,
  withMatch = true,
): NodeSlotTargets | null {
  const multi = (tk.nodeWideEdges(w).get(node) ?? []).filter((e) => e.tracks >= 2);
  if (!multi.length) return null;
  let edge: TrackEdge | null = null;
  if (multi.length === 1) {
    edge = multi[0];
  } else {
    for (const e of multi) {
      const bit = e.a === node ? 0 : 1;
      if (e.loose?.some((b) => ((b >> bit) & 1) === 1) && (!edge || e.tracks > edge.tracks)) edge = e;
    }
  }
  if (!edge) return null;
  const nd = w.nodes.get(node);
  const pts = n.edgePts.get(edge.id);
  if (!nd || !pts || pts.length < 6) return null;
  const [nlx, nly] = toLocal(nd.lng, nd.lat);
  const [nx, ny] = tk.screen(nlx, nly);
  const fromA = edge.a === node;
  const segI = fromA ? 0 : pts.length - 6;
  const [ax, ay] = tk.screen(pts[segI], pts[segI + 1]);
  const [bx, by] = tk.screen(pts[segI + 3], pts[segI + 4]);
  const tx = bx - ax, ty = by - ay, tl = Math.hypot(tx, ty);
  if (!(tl > 1e-6)) return null;
  const ux = tx / tl, uy = ty / tl;
  // Screen y points down, so left looking a -> b is (uy, -ux).
  const lxN = uy, lyN = -ux;
  const degAB = (Math.atan2(uy, ux) * 180) / Math.PI;
  const ends = tk.trackEndPts(n, edge, node);
  if (ends.length < 2) return null;
  const raw = ends.map((end) => {
    const [sx, sy] = tk.screen(end.x, end.y);
    return { end, sx, sy, proj: (sx - nx) * lxN + (sy - ny) * lyN };
  });
  // left first, as spreadApart takes them (slot order where the ends all but coincide, as on a double tapered to one track)
  if (raw[raw.length - 1].proj > raw[0].proj + 0.5) raw.reverse();
  const at = spreadApart(raw.map((r) => r.proj), SLOT_MIN_GAP_PX);
  const incoming = withMatch ? incomingSingleFlow(tk, w, n, nlx, nly) : null;
  const looseBit = fromA ? 0 : 1;
  const startSlots = tk.start ? bundleStartSlots(tk, w) : null;
  const slots: SlotTarget[] = raw.map((r, i) => {
    const sx = r.sx + lxN * (at[i] - r.proj), sy = r.sy + lyN * (at[i] - r.proj);
    const dir = trackDir(edge!, r.end.slot);
    const flow: "into" | "out" | "both" = dir === null ? "both" : (dir === 0) === fromA ? "into" : "out";
    const deg = dir === 1 ? degAB + 180 : degAB;
    const loose = (((edge!.loose?.[r.end.idx] ?? 0) >> looseBit) & 1) === 1;
    const match: "match" | "conflict" | null =
      incoming === null ? null : flow === "both" || flow === incoming ? "match" : "conflict";
    return {
      slot: r.end.slot,
      pick: { piece: edge!.id, slot: r.end.slot, s: r.end.s },
      dx: sx - nx,
      dy: sy - ny,
      sx,
      sy,
      flow,
      deg,
      loose,
      match,
    };
  }).filter((s) => !notBesideStart(startSlots, s.pick));
  return slots.length ? { node, edge, nx, ny, slots } : null;
}

/** T-5231: positions along a node normal for track ends ordered left first (`proj` where each is drawn): as near
 * those as can be (least squares) with each at least `gap` left of the next. Pool-adjacent-violators on
 * `proj[i] + i * gap`, which the gap rule makes non-increasing. */
function spreadApart(proj: number[], gap: number): number[] {
  const sums: number[] = [], counts: number[] = [];
  for (let i = 0; i < proj.length; i++) {
    let s = proj[i] + i * gap, c = 1;
    while (sums.length && sums[sums.length - 1] / counts[counts.length - 1] < s / c) (s += sums.pop()!), (c += counts.pop()!);
    sums.push(s), counts.push(c);
  }
  const out: number[] = [];
  for (let b = 0; b < sums.length; b++) for (let j = 0; j < counts[b]; j++) out.push(sums[b] / counts[b] - out.length * gap);
  return out;
}

/** squared screen distance from (px, py) to the slot targets and the line joining them in order */
function stripDist2(slots: SlotTarget[], px: number, py: number): number {
  let best = Infinity;
  for (let i = 0; i < slots.length; i++) {
    const a = slots[i], b = slots[Math.min(i + 1, slots.length - 1)];
    const dx = b.sx - a.sx, dy = b.sy - a.sy, l2 = dx * dx + dy * dy;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((px - a.sx) * dx + (py - a.sy) * dy) / l2)) : 0;
    best = Math.min(best, (a.sx + t * dx - px) ** 2 + (a.sy + t * dy - py) ** 2);
  }
  return best;
}

/** T-5185: travel direction of the single-track segment being drawn (`tk.start`) relative to its target node:
 * "into" means trains arrive from `tk.start` and want to enter the target piece; "out" means trains leave the
 * target piece toward `tk.start`; null when the start has no fixed one-way direction. */
function incomingSingleFlow(
  tk: Tools,
  w: NonNullable<ReturnType<typeof world.peek>>,
  n: NonNullable<Tools["pickNet"]>,
  targetLx: number,
  targetLy: number,
): "into" | "out" | null {
  const st = tk.start;
  if (!st || st.end.kind === "free") return null;
  if (st.end.kind === "edge") {
    const pe = tk.edgeById(w).get(st.end.edge);
    if (!pe) return null;
    const dir = pe.tracks === 1 ? (pe.oneWay ? (pe.oneWay === 1 ? 0 : 1) : null) : st.pick && st.pick.piece === pe.id ? trackDir(pe, st.pick.slot) : null;
    if (dir === null) return null;
    const pts = n.edgePts.get(pe.id);
    if (!pts || pts.length < 6) return null;
    const [sx, sy] = toLocal(st.lng, st.lat);
    let k = nearestPoint(pts, sx, sy)[3];
    while (k + 5 < pts.length && pts[k] === pts[k + 3] && pts[k + 1] === pts[k + 4]) k += 3;
    if (k + 5 >= pts.length) return null;
    const tx = pts[k + 3] - pts[k], ty = pts[k + 4] - pts[k + 1];
    const dot = tx * (targetLx - sx) + ty * (targetLy - sy);
    if (Math.abs(dot) <= 1e-6) return null;
    const alongAB = dot > 0;
    return (dir === 0) === alongAB ? "into" : "out";
  }
  const startNode = endNode(st.end);
  if (startNode === undefined) return null;
  if (st.pick) {
    const pe = tk.edgeById(w).get(st.pick.piece);
    if (pe && pe.tracks >= 2 && (pe.a === startNode || pe.b === startNode)) {
      const dir = trackDir(pe, st.pick.slot);
      if (dir !== null) {
        const peFromA = pe.a === startNode;
        return (dir === 0) !== peFromA ? "into" : "out";
      }
    }
  }
  let flow: "into" | "out" | null = null;
  for (const e of w.edges) {
    if (e.tracks !== 1 || !e.oneWay || (e.a !== startNode && e.b !== startNode)) continue;
    const eFromA = e.a === startNode;
    const eDir = e.oneWay === 1 ? 0 : 1;
    const f: "into" | "out" = (eDir === 0) !== eFromA ? "into" : "out";
    if (flow && flow !== f) return null;
    flow = f;
  }
  return flow;
}
