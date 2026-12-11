// Track snapping, join picking, beside-track snapping, and edge/node caches (T-5108, moved out of tools.ts).

import { buildMode } from "../game/buildMode";
import { besideOn, singleTrack, stationOnTram, tool, tramTrack } from "../game/ui";
import { pointerLocal } from "./pick";
import { edgePad, edgesNear, nodesNear } from "./snapIndex";
import { clickWorld } from "./clickMap";
import { edgeOf } from "../game/worldDiff";
import { edgeOff, hidden, nodeOff } from "./visibility";
import { world } from "../game/world";
import { type RouteTrackPick } from "../workers/protocol";
import { kAtY, toLocal } from "./geo";
import { LANE_PART_PX } from "./rendererParts";
import { type TrackEdge } from "../game/types";
import { isFullS, nearestPoint, railHit, slotLines } from "./trackStrokes";
import { trackDir } from "../game/oneTrack";
import { fractionAlong, orderOverlapping } from "./stationSnap";
import { BESIDE_PX, DEAD_PX, OVERLAP_PX, SNAP_EDGE_PX, STATION_END_SIDE_M, STATION_END_SNAP_M, TRACK_EDGE_PX, TRACK_NODE_PX, BESIDE_SPACING_M, type Snap, type Spot } from "./toolParts";
import { layout } from "./stationTool";
import { endNode, straightOn } from "./trackDraw";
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
  const trackTool = tool.peek() === "track";
  const laneOff = trackTool || station ? tk.overlay.renderer.laneOffPx : 0;
  const laneReach = edgePx + laneOff;
  const pad = trackTool || station ? edgePad(n) : 0;
  const doubleIds = laneOff > 0 && singleTrack.peek() && trackTool ? doubleEnds(tk, w).ids : null;
  let best = TRACK_NODE_PX * TRACK_NODE_PX, hit: Snap | null = null;
  // only what is near the pointer (T-724); everything with the map pitched
  const at = pointerLocal(tk.overlay, px, py);
  // T-1870: a station goes on the track at the pointer, never pulled to a node within the radius
  // (zoomed out that was a long stretch of track), nor moved along it where it does not fit (R43)
  nodes &&= !station;
  // T-3889: tram track joins train track, so every track is a snap target whichever is picked
  const singleEndFan = !station && nodes && trackTool && singleTrack.peek();
  // (slot targets lie on the drawn track ends, pushed apart by up to a few SLOT_MIN_GAP_PX where tracks lie close)
  const nearNodes = at && nodes ? nodesNear(w, at[0], at[1], (TRACK_NODE_PX + (singleEndFan ? 3 * SLOT_MIN_GAP_PX : 0)) * at[2] + pad) : null;
  const nearEdges = at ? edgesNear(n, at[0], at[1], laneReach * at[2] + pad) : null;
  const atByNode = nodes && trackTool ? edgesAt(tk, w) : null;
  const startNodeId = tk.start ? endNode(tk.start.end) : undefined;
  for (const node of nodes ? nearNodes ?? w.nodes.values() : []) {
    if (node.bus || node.port || node.brtStation) continue; // a bus stop, a port (T-2194) or a BRT station (T-3378) is no track to build on (T-1464)
    if (nodeOff(node.id, node.builtPorts)) continue; // T-3560, T-4400, T-4407
    const [lx, ly] = toLocal(node.lng, node.lat);
    const [x, y] = tk.screen(lx, ly);
    let d = !trackTool || node.platform > 0 ? (x - px) ** 2 + (y - py) ** 2 : Infinity;
    if (singleEndFan && startNodeId !== node.id) {
      const st = slotTargetsAt(tk, w, n, node.id, false);
      if (st) for (const s of st.slots) d = Math.min(d, (s.sx - px) ** 2 + (s.sy - py) ** 2);
    }
    if (atByNode) {
      const atNode = atByNode.get(node.id);
      if (atNode) {
        for (const e of atNode) {
          for (const end of tk.trackEndPts(n, e, node.id)) {
            const [ex, ey] = tk.screen(end.x, end.y);
            const ds = (ex - px) ** 2 + (ey - py) ** 2;
            if (ds < d) d = ds;
          }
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
    for (const [node, { edge, fromA }] of doubleEnds(tk, w).loose) {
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
  const singleTrackDraw = trackTool && singleTrack.peek();
  const startSlots = singleTrackDraw && tk.start ? bundleStartSlots(tk, w) : null;
  if (hit?.kind === "node") {
    const res = withJoin(tk, hit, fx, fy);
    if (!singleTrackDraw) return res;
    const multiNode = (atByNode?.get(hit.node) ?? []).some((e) => e.tracks >= 2);
    const blocked = res.kind !== "free" && res.pick ? onStartTrack(startSlots, res.pick) : multiNode && startSlots !== null;
    if (!blocked) return res;
  }
  // T-3560, T-4400, T-4407: hidden track (blueprint hidden, wholly on hidden levels, or of a hidden kind) is no snap target
  const offEdges = hidden.levels || hidden.modes || hidden.blueprints ? new Set(w.edges.filter(edgeOff).map((e) => e.id)) : null;
  // each edge's nearest point within reach, px (width counts across the track, not past its ends)
  const near: { d: number; raw: number; pastEnd: number; hit: Snap }[] = [];
  const tramOnly = station && !tk.autoProbe ? stationOnTram.peek() : null, tramOf = station ? tramEdgeSet(tk, w) : null, buswayOf = station ? buswayEdgeSet(tk, w) : null;
  const byId = !station ? edgeById(tk, w) : null;
  // T-5836: the track tool hits the nearest track as drawn, its point on it (no ring stretched beside it), and with
  // single track picked the one track there (none where two are drawn as one: the sim takes the track beside the route)
  const perPx = trackTool || station ? kAtY(fy) / tk.pxPerMetre(fx, fy) : 0;
  const drawTracks = trackTool ? buildMode(true).count : 0;
  for (const { edge, pts, ks } of nearEdges ?? [...n.edgePts].map(([edge, pts]) => ({ edge, pts, ks: null }))) {
    if (offEdges?.has(edge)) continue;
    if (trackTool) {
      const e = byId!.get(edge), r = e ? railHit(pts, e, fx, fy, perPx, laneOff) : null;
      if (!e || !r || r.px > edgePx) continue;
      let pick: RouteTrackPick | undefined;
      let dots: [number, number][] | undefined;
      if (!r.same) {
        if (singleTrackDraw && e.tracks >= 2) {
          pick = { piece: edge, slot: r.slot, s: fractionAlong(pts, r.x, r.y) * e.lengthM };
        } else if (!singleTrackDraw && drawTracks >= 2 && e.tracks > drawTracks) {
          const lines = slotLines(pts, e);
          if (lines.length === e.tracks) {
            const s = fractionAlong(pts, r.x, r.y) * e.lengthM;
            const atRails = lines.map((l, slot) => {
              const [x, y] = nearestPoint(l, fx, fy);
              return { x, y, slot, s };
            });
            const bestI = nearestWindow(atRails, drawTracks, fx, fy);
            const chosen = atRails.slice(bestI, bestI + drawTracks);
            pick = windowPick(edge, chosen);
            dots = chosen.map((p) => [p.x, p.y] as [number, number]);
          }
        }
      }
      near.push({ d: r.px, raw: r.px, pastEnd: 0, hit: { kind: "edge", edge, lx: r.x, ly: r.y, ...(pick ? { pick } : {}), ...(dots ? { dots } : {}) } });
      continue;
    }
    // T-4010: a train station goes on train track only and a tram stop on tram track only
    if (tramOnly !== null && tramOf!.has(edge) !== tramOnly) continue;
    // a busway holds no station: the pointer on one is a BRT station beside it (Auto picks the bus kind)
    if (buswayOf?.has(edge)) continue;
    let eb = Infinity, pastEnd = 0, across = 0, hasSeg = false, eh: Extract<Snap, { kind: "edge" }> | null = null;
    for (let j = 0, k = ks ? ks[0] : 0; ks ? j < ks.length : k + 5 < pts.length; j++, k = ks ? ks[j] : k + 3) {
      const [x0, y0] = tk.screen(pts[k], pts[k + 1]);
      const [x1, y1] = tk.screen(pts[k + 3], pts[k + 4]);
      const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
      const t = l2 ? Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / l2)) : 0;
      const d = (x0 + t * dx - px) ** 2 + (y0 + t * dy - py) ** 2;
      if (d < eb) {
        eb = d;
        eh = { kind: "edge", edge, lx: pts[k] + (pts[k + 3] - pts[k]) * t, ly: pts[k + 1] + (pts[k + 4] - pts[k + 1]) * t };
        const l = l2 > 0 ? Math.sqrt(l2) : 0;
        const u = l > 0 ? ((px - x0) * dx + (py - y0) * dy) / l : 0;
        pastEnd = u < 0 && k === 0 ? -u : u > l && k + 6 >= pts.length ? u - l : 0;
        hasSeg = l > 0;
        across = l > 0 ? Math.abs((px - x0) * dy - (py - y0) * dx) / l : 0;
      }
    }
    if (!eh) continue;
    let outerPx = 0;
    if (station && perPx > 0) {
      let maxD = 0;
      for (const l of slotLines(pts, { id: edge })) maxD = Math.max(maxD, nearestPoint(l, eh.lx, eh.ly)[2]);
      outerPx = maxD / perPx;
    }
    const raw = Math.sqrt(eb);
    const bd = outerPx > 0 && hasSeg ? Math.hypot(pastEnd, Math.max(0, across - outerPx)) : raw;
    // (a pointer within a piece's drawn tracks is as near as one on its centre line, never past its ends)
    if (bd <= edgePx) near.push({ d: bd, raw, pastEnd, hit: eh });
  }
  if (!near.length) {
    if (station && !tk.noSnap) {
      const end = danglingEndSnap(tk, w, n, fx, fy, offEdges, tramOnly, tramOf, buswayOf);
      if (end) return end;
    }
    return { kind: "free", lx: fx, ly: fy };
  }
  // T-5121 / T-5201: when drawing track over a parallel bundle with an existing crossover, ignore the collinear
  // full-S crossover single (the sim refuses splitting it anyway, and it must never win or catch rejected bundle hits).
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
    return dd || a.raw - b.raw;
  });
  if (!station) {
    if (!singleTrackDraw) return candidates[0].hit;
    for (const { hit } of candidates) {
      if (hit.kind === "edge" && (byId!.get(hit.edge)?.tracks ?? 0) >= 2 && (hit.pick ? onStartTrack(startSlots, hit.pick) : startSlots !== null)) continue;
      return hit;
    }
    return { kind: "free", lx: fx, ly: fy };
  }
  // T-469, T-671, T-5787: what a click can place, in the order it is tried: the tracks within 4 px of the
  // nearest in orderOverlapping's order, then the rest by distance. Leave out any piece whose hit is clamped
  // past its end unless it is the nearest: that hit is the piece's end, not the clicked point (R43).
  const under = near.filter((c, i) => i === 0 || c.pastEnd === 0);
  const close = under.filter((c) => c.d <= near[0].d + OVERLAP_PX);
  const closeSet = new Set(close);
  const spots = close.map((c) => { const h = c.hit as Extract<Snap, { kind: "edge" }>; return { edge: h.edge, frac: fractionAlong(n.edgePts.get(h.edge)!, h.lx, h.ly) }; });
  const order = close.length > 1 ? orderOverlapping(spots, tk.platFor(close[0].hit as Spot), w.edges, w.nodes, tk.lastStationTrack(), layout(tk, w)) : close.map((_, i) => i);
  tk.alts = [...order.map((i) => close[i].hit as Spot), ...under.filter((c) => !closeSet.has(c)).slice(0, Math.max(0, 5 - close.length)).map((c) => c.hit as Spot)];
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
  offEdges: Set<number> | null,
  tramOnly: boolean | null,
  tramOf: Set<number> | null,
  buswayOf: Set<number> | null,
): Spot | null {
  const k = kAtY(fy) || 1;
  const maxReach = Math.hypot(STATION_END_SNAP_M, edgePad(n) / k + STATION_END_SIDE_M) * k;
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
    let outerLocal = 0;
    for (const end of tk.trackEndPts(n, e, node.id)) outerLocal = Math.max(outerLocal, Math.hypot(end.x - ex, end.y - ey));
    const outerM = outerLocal / ek;
    if (alongM < 0 || alongM > STATION_END_SNAP_M || acrossM > outerM + STATION_END_SIDE_M) continue;
    hits.push({ d: Math.hypot(alongM, Math.max(0, acrossM - outerM)), hit: { kind: "node", node: node.id, lx: ex, ly: ey } });
  }
  if (!hits.length) return null;
  hits.sort((a, b) => a.d - b.d);
  tk.alts = hits.slice(0, 5).map((c) => c.hit);
  return tk.alts[0];
}

/** node `hit` with its `pick` for the pointer at (px, py), local units (an edge hit has its own, `railHit`) */
export function withJoin(tk: Tools, hit: Snap, px: number, py: number): Snap {
  if (hit.kind !== "node") return hit;
  const j = tk.joinPoint(hit, px, py);
  if (!j) return hit;
  return { ...hit, ...(j.pick ? { pick: j.pick } : {}), ...(j.dot ? { dot: j.dot } : {}), ...(j.dots ? { dots: j.dots } : {}), ...(j.connect ? { connect: true as const } : {}) };
}

/**
 * T-3137 / T-5172 (Slice 4): exact track identity (`pick`: piece, slot, chainage) under the pointer (px, py, local
 * units) at node `hit`, from the drawn track ends (`trackEndPts`, station spreads included), plus `dot`, where the ring
 * sits in screen px off the node: on that track's end. Where two ends are drawn as one it takes neither (the sim joins
 * the track beside the route); at a double's loose end the pointer's side always picks one (T-3956).
 */
export function joinPoint(tk: Tools, hit: Extract<Spot, { kind: "node" }>, px: number, py: number): { pick?: RouteTrackPick; dot?: [number, number]; dots?: [number, number][]; connect?: true } | undefined {
  if (tool.peek() !== "track") return undefined;
  // T-4674: 2 or more tracks drawn to a node: pick the track under the pointer on a wider piece there (`bundle_pick`)
  if (!singleTrack.peek()) return pointerJoin(tk, hit, px, py);
  const w = clickWorld(), n = tk.pickNet;
  if (!w || !n) return undefined;
  return pickNodeTrack(tk, w, n, hit, px, py);
}

/**
 * T-5408: single shared picker for single-track snapping at a node, used identically by hover ring/targets and click
 * start/end anchoring so the ringed rail and the built start rail can never disagree at any zoom.
 */
function pickNodeTrack(
  tk: Tools,
  w: NonNullable<ReturnType<typeof world.peek>>,
  n: NonNullable<Tools["pickNet"]>,
  hit: Extract<Spot, { kind: "node" }>,
  px: number,
  py: number,
): { pick?: RouteTrackPick; dot?: [number, number]; connect?: true } | undefined {
  const [qx, qy] = tk.screen(px, py);
  const st = !(tk.start && endNode(tk.start.end) === hit.node) ? slotTargetsAt(tk, w, n, hit.node, false) : null;
  if (st) {
    let best = st.slots[0], bestD = Infinity;
    for (const s of st.slots) {
      const d = Math.hypot(s.sx - qx, s.sy - qy);
      if (d < bestD) (bestD = d), (best = s);
    }
    return { pick: best.pick, dot: [best.dx, best.dy], ...(best.loose ? { connect: true as const } : {}) };
  }
  const atNode = edgesAt(tk, w).get(hit.node) ?? [];
  // Prefer wider pieces on shared rail coordinates (e.g. 4-to-2 taper) so every slot belongs to the wider bundle.
  const multi = atNode.filter((e) => e.tracks >= 2).sort((a, b) => b.tracks - a.tracks);
  let best: { d: number; sx: number; sy: number; x: number; y: number; edge: TrackEdge; loose: boolean; pick: RouteTrackPick } | null = null;
  let anyLoose = false;
  for (const edge of multi) {
    const looseBit = edge.a === hit.node ? 0 : 1;
    for (const end of tk.trackEndPts(n, edge, hit.node)) {
      const isLoose = (((edge.loose?.[end.idx] ?? 0) >> looseBit) & 1) === 1;
      if (isLoose) anyLoose = true;
      const [sx, sy] = tk.screen(end.x, end.y);
      const d = Math.hypot(sx - qx, sy - qy);
      if (!best || d < best.d - 0.1) best = { d, sx, sy, x: end.x, y: end.y, edge, loose: isLoose, pick: { piece: edge.id, slot: end.slot, s: end.s } };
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
  const hasUnconnected =
    anyLoose ||
    doubleEnds(tk, w).loose.has(hit.node) ||
    multi.some((e) => e.tracks !== best!.edge.tracks);
  const [fx, fy] = tk.screen(hit.lx, hit.ly);
  const pts = n.edgePts.get(best.edge.id);
  const perPx = kAtY(hit.ly) / tk.pxPerMetre(hit.lx, hit.ly);
  const r = pts ? railHit(pts, best.edge, best.x, best.y, perPx, tk.overlay.renderer.laneOffPx) : null;
  if (!r) {
    const dot: [number, number] = [best.sx - fx, best.sy - fy];
    return { pick: best.pick, dot, ...(best.loose ? { connect: true as const } : {}) };
  }
  const [rx, ry] = tk.screen(r.x, r.y);
  const dot: [number, number] = [rx - fx, ry - fy];
  if (!hasUnconnected && r.same) return { dot };
  return { pick: best.pick, dot, ...(best.loose ? { connect: true as const } : {}) };
}

export function edgeById(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): Map<number, TrackEdge> {
  if (tk.edgeById_?.edges !== w.edges) {
    const map = new Map<number, TrackEdge>();
    for (const e of w.edges) map.set(e.id, e);
    tk.edgeById_ = { edges: w.edges, map };
  }
  return tk.edgeById_.map;
}

/** T-5201 / T-5447: on the bundle a single track is drawn from (`bundleStartSlots`), any other track is a join (a
 * manual crossover, which `route.rs::drawn_crossover` lays between any two slots); the start's own track is not, and
 * nothing is when the start has no track picked (NaN) */
export function onStartTrack(startSlots: Map<number, number> | null, pick: RouteTrackPick): boolean {
  if (!startSlots?.has(pick.piece)) return false;
  const s = startSlots.get(pick.piece)!;
  return Number.isNaN(s) || pick.slot === s;
}

/** T-5201 / T-6068: when drawing a single track from a 2+ track piece, map every piece on that continuous parallel
 * bundle chain (up to 8 hops) to the start slot on that piece (or NaN if the start had no track pick). Follows only
 * joints where R13 pairs track for track: the node holds exactly one other piece of 2+ tracks, with the start piece's
 * count (crossover singles there are allowed). Null when `tk.start` is not on a 2+ track bundle. */
function bundleStartSlots(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): Map<number, number> | null {
  const st = tk.start;
  if (!st) return null;
  const byId = edgeById(tk, w);
  let startEdge: TrackEdge | undefined;
  let startSlot = NaN;
  if (st.pick) {
    startEdge = byId.get(st.pick.piece);
    startSlot = st.pick.slot;
  } else if (st.end.kind === "edge") {
    startEdge = byId.get(st.end.edge);
  } else if (st.end.kind === "node") {
    startEdge = (edgesAt(tk, w).get(st.end.node) ?? []).find((e) => e.tracks >= 2);
  }
  if (!startEdge || startEdge.tracks < 2) return null;
  const nTracks = startEdge.tracks;
  const map = new Map<number, number>([[startEdge.id, startSlot]]);
  const byNode = edgesAt(tk, w);
  const walk = (edge: TrackEdge, node: number, slot: number) => {
    let cur = edge, curNode = node, curSlot = slot;
    for (let hop = 0; hop < 8; hop++) {
      if ((w.nodes.get(curNode)?.platform ?? 0) > 0) break;
      const otherMulti = (byNode.get(curNode) ?? []).filter((e) => e.id !== cur.id && e.tracks >= 2);
      if (otherMulti.length !== 1 || otherMulti[0].tracks !== nTracks) break;
      const next = otherMulti[0];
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
    const atNode = edgesAt(tk, w).get(hit.node);
    const wide = atNode?.reduce<TrackEdge | null>((best, e) => (e.tracks >= k && (!best || e.tracks > best.tracks) ? e : best), null);
    if (k >= 2 && atNode && atNode.length >= 2 && (!wide || wide.tracks <= k)) {
      // T-6081: at a multi-piece node with no piece wider than `k`, name the track end nearest the pointer (plus
      // `slot2` when the next nearest is on the same piece) so `bundle_pick` places the `k`-wide window around it.
      const all: { piece: number; slot: number; s: number; x: number; y: number; sx: number; sy: number; d: number }[] = [];
      for (const e of atNode) {
        for (const p of tk.trackEndPts(n, e, hit.node)) {
          const [sx, sy] = tk.screen(p.x, p.y);
          all.push({ piece: e.id, slot: p.slot, s: p.s, x: p.x, y: p.y, sx, sy, d: Math.hypot(p.x - px, p.y - py) });
        }
      }
      if (all.length >= 2) {
        let minSx = Infinity, maxSx = -Infinity, minSy = Infinity, maxSy = -Infinity;
        for (const p of all) {
          if (p.sx < minSx) minSx = p.sx;
          if (p.sx > maxSx) maxSx = p.sx;
          if (p.sy < minSy) minSy = p.sy;
          if (p.sy > maxSy) maxSy = p.sy;
        }
        const apart = Math.hypot(maxSx - minSx, maxSy - minSy) > 2;
        if (!(tk.overlay.renderer.laneOffPx > 0 || apart || Math.hypot(qx - nx, qy - ny) > DEAD_PX)) return undefined;
        all.sort((a, b) => a.d - b.d);
        const first = all[0], second = all[1];
        const slot2 = second.piece === first.piece && Math.abs(second.slot - first.slot) === 1 ? second.slot : undefined;
        trackPick = { piece: first.piece, slot: first.slot, s: first.s, ...(slot2 !== undefined ? { slot2 } : {}) };
        if (Math.hypot(first.sx - nx, first.sy - ny) > 0.5) dot = [first.sx - nx, first.sy - ny];
      }
    } else if (wide) {
      const ends = tk.trackEndPts(n, wide, hit.node);
      if (ends.length >= k) {
        const wideMulti = wide.tracks > k;
        const [s0x, s0y] = tk.screen(ends[0].x, ends[0].y);
        const [s1x, s1y] = ends.length > 1 ? tk.screen(ends[1].x, ends[1].y) : [s0x, s0y];
        const apart = wideMulti && Math.hypot(s1x - s0x, s1y - s0y) > 2;
        if (!(tk.overlay.renderer.laneOffPx > 0 || apart || Math.hypot(qx - nx, qy - ny) > DEAD_PX)) return undefined;
        const bestI = nearestWindow(ends, k, px, py);
        const chosen = ends.slice(bestI, bestI + k);
        if (wideMulti) {
          dots = chosen.map((p) => [p.x, p.y] as [number, number]);
          trackPick = windowPick(wide.id, chosen);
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

/** Start index of the `k`-wide adjacent run in `pts` whose midpoint is nearest `(px, py)`. */
function nearestWindow(pts: readonly { x: number; y: number }[], k: number, px: number, py: number): number {
  let bestI = 0, bestD = Infinity;
  for (let i = 0; i + k <= pts.length; i++) {
    let mx = 0, my = 0;
    for (let j = 0; j < k; j++) (mx += pts[i + j].x), (my += pts[i + j].y);
    const d = Math.hypot(mx / k - px, my / k - py);
    if (d < bestD) (bestD = d), (bestI = i);
  }
  return bestI;
}

/** T-5255 / T-6189: track pick naming the `k`-wide adjacent window `chosen` on `piece` (`slot` + `slot2` for even `k`, middle `slot` for odd). */
function windowPick(piece: number, chosen: readonly { slot: number; s: number }[]): RouteTrackPick {
  const k = chosen.length;
  if (k % 2 === 0) {
    const a = chosen[k / 2 - 1], b = chosen[k / 2];
    return { piece, slot: a.slot, s: a.s, slot2: b.slot };
  }
  const mid = chosen[(k - 1) >> 1];
  return { piece, slot: mid.slot, s: mid.s };
}

/** Per node, every piece ending there, kept while `w.edges` is the same */
export function edgesAt(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>): Map<number, TrackEdge[]> {
  if (tk.edgesAt_?.edges !== w.edges) {
    const at = new Map<number, TrackEdge[]>();
    for (const e of w.edges) {
      for (const node of e.a === e.b ? [e.a] : [e.a, e.b]) {
        const list = at.get(node);
        list ? list.push(e) : at.set(node, [e]);
      }
    }
    tk.edgesAt_ = { edges: w.edges, at };
  }
  return tk.edgesAt_.at;
}

/** T-5091 / T-5171 / T-5172: each track end of piece `e` at `node` where it lies (in slot order 0..tracks-1, left looking a to b; base + end easing + station spread included), with `idx` in `offsets` order
 * for `e.loose`. */
export function trackEndPts(n: NonNullable<Tools["pickNet"]>, e: Pick<TrackEdge, "id" | "a" | "lengthM">, node: number): { x: number; y: number; slot: number; idx: number; s: number }[] {
  const pts = n.edgePts.get(e.id);
  if (!pts || pts.length < 6) return [];
  const fromA = e.a === node, s = fromA ? 0 : e.lengthM;
  const d = n.edgeDraw?.get(e.id);
  const lines = d ? d.rails : [pts];
  const order = d?.order;
  const out: { x: number; y: number; slot: number; idx: number; s: number }[] = [];
  for (let slot = 0; slot < lines.length; slot++) {
    const l = lines[slot];
    if (l.length < 6) continue;
    const idx = order ? order[slot] : slot;
    if (idx === undefined) {
      if (import.meta.env.DEV) console.error(`T-5837: trackEndPts missing slot ${slot} in order for piece ${e.id}`); // i18n-ignore: dev only
      continue;
    }
    const k = fromA ? 0 : l.length - 3;
    out.push({ x: l[k], y: l[k + 1], slot, idx, s });
  }
  return out;
}

/** CSS px per metre on the ground at local point (lx, ly) */
export function pxPerMetre(tk: Tools, lx: number, ly: number): number {
  const k = kAtY(ly), [x0, y0] = tk.screen(lx, ly), [x1, y1] = tk.screen(lx + k, ly);
  return Math.hypot(x1 - x0, y1 - y0);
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
  return s.kind === "node" ? [2, 3].includes(w.nodes.get(s.node)?.kind ?? 0) : tramEdgeSet(tk, w).has(s.edge);
}

/** T-1685: with Snap beside on, open ground within BESIDE_PX of track: the nearest piece, and the pointer's spot
 * brought to at most `BESIDE_SPACING_M` from it (local units). T-5437: the sim alone puts a start that near onto the
 * line beside the track, level with it and on its side, so how far that line is is never worked out here */
export function besideAt(tk: Tools, px: number, py: number): { edge: number; lx: number; ly: number } | null {
  const n = tk.pickNet;
  const at = pointerLocal(tk.overlay, px, py);
  if (!besideOn.peek() || !n || !at || tk.freeClick) return null;
  let best = BESIDE_PX * BESIDE_PX, hit: { edge: number; lx: number; ly: number } | null = null;
  const w = clickWorld(), tramOf = w ? tramEdgeSet(tk, w) : null, fam = tramTrack.peek();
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
      const fx = pts[k] + (pts[k + 3] - pts[k]) * t, fy = pts[k + 1] + (pts[k + 4] - pts[k + 1]) * t;
      const out = Math.min(1, BESIDE_SPACING_M / (Math.hypot(at[0] - fx, at[1] - fy) || 1));
      hit = { edge, lx: fx + (at[0] - fx) * out, ly: fy + (at[1] - fy) * out };
    }
  }
  return hit;
}

/** T-4870: the track a segment's end at `s` (the pointer at px, py) is drawn beside, for the ghost and the click alike:
 * open ground beside track with the snap on; at a run's start not where a real line's `ring` or a street takes the
 * start (T-727d, T-2927), after it not on a snapped route nor straight on with Ctrl (T-3260) */
export function besideFor(tk: Tools, s: Snap, px: number, py: number, ring: [number, number] | null): { edge: number; lx: number; ly: number } | null {
  if (s.kind !== "free" || (tk.start ? tk.snapped || straightOn(tk) : !!ring || tk.street.isOn)) return null;
  return besideAt(tk, px, py);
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
 * T-5231: on the bundle the single track starts from, only the slots `onStartTrack` leaves it to join (null if none),
 * so the targets shown are the ones the pointer can pick and the node keeps its hover across all of them. */
export function slotTargetsAt(
  tk: Tools,
  w: NonNullable<ReturnType<typeof world.peek>>,
  n: NonNullable<Tools["pickNet"]>,
  node: number,
  withMatch = true,
): NodeSlotTargets | null {
  const multi = (edgesAt(tk, w).get(node) ?? []).filter((e) => e.tracks >= 2);
  if (multi.length !== 1) return null;
  const edge = multi[0];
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
  // left first, as spreadApart takes them (slot order where the ends all but coincide, as on a double tapered to one track).
  // Once adjacent rails are visibly parted (>= LANE_PART_PX), keep targets on their drawn rails so fanning never pushes an
  // inner slot's target onto an outer rail (T-5408).
  if (raw[raw.length - 1].proj > raw[0].proj + 0.5) raw.reverse();
  let minGap = Infinity;
  for (let i = 1; i < raw.length; i++) minGap = Math.min(minGap, Math.abs(raw[i - 1].proj - raw[i].proj));
  const at = minGap >= LANE_PART_PX ? raw.map((r) => r.proj) : spreadApart(raw.map((r) => r.proj), SLOT_MIN_GAP_PX);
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
  }).filter((s) => !onStartTrack(startSlots, s.pick));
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
    const pe = edgeById(tk, w).get(st.end.edge);
    if (!pe) return null;
    const dir = pe.tracks === 1 ? trackDir(pe, 0) : st.pick && st.pick.piece === pe.id ? trackDir(pe, st.pick.slot) : null;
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
    const pe = edgeById(tk, w).get(st.pick.piece);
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
    const eDir = trackDir(e, 0);
    const f: "into" | "out" = (eDir === 0) !== eFromA ? "into" : "out";
    if (flow && flow !== f) return null;
    flow = f;
  }
  return flow;
}
