// Track snapping, join picking, beside-track snapping, and edge/node caches (T-5108, moved out of tools.ts).

import { trackBuilt } from "../game/remove";
import { railHitPx } from "./strokeWidth";
import type { NetworkRenderer } from "./renderer";
import { buildMode } from "../game/buildMode";
import { besideOn, levelReach, singleTrack, stationTrack, trackSettings, tool, drawingSpacing } from "../game/ui";
import { CABLE_NEAR_M, cableLevel, openEnd, ownEnds, preferCableNode } from "./cableStart";
import { joins, specOf } from "../game/trackKinds";
import { pointerLocal } from "./pick";
import { edgePad, edgesNear, nodesNear } from "./snapIndex";
import { edgeOf } from "../game/worldDiff";
import { clickWorld, type ToolMap } from "./clickMap";
import { edgeOff, nodeOff, slotHidden } from "./visibility";
import { world } from "../game/world";
import { type RouteTrackPick } from "../workers/protocol";
import { kAtY, toLocal, samePosition } from "./geo";
import { spreadApart } from "./trackButtonRow";
import { pickTrackEnd } from "./trackEndPick";
import { LANE_PART_PX } from "./rendererParts";
import { LEVEL_M, type TrackEdge, type TrackNode } from "../game/types";
import { isFullS, nearestPoint, oneStroke, railHit, slotLines } from "./trackStrokes";
import { trackDir } from "../game/oneTrack";
import { fractionAlong, nearestOn, orderOverlapping } from "./stationSnap";
import { BESIDE_PX, OVERLAP_PX, SNAP_EDGE_PX, STATION_END_SIDE_M, STATION_END_SNAP_M, TRACK_EDGE_PX, TRACK_NODE_PX, type Snap, type Spot } from "./toolParts";
import { layout } from "./stationTool";
import { endNode, straightOn } from "./trackDraw";
import type { Tools } from "./tools";

// Without a distinct slot the whole edge is a target. A built piece can still have planned tracks.
function railHalf(rnd: NetworkRenderer, e?: TrackEdge, slot?: number) {
  if (!e || (slot === undefined && e.plannedSlots?.length && e.built)) return Math.max(rnd.builtRailHalfPx, rnd.bpRailHalfPx);
  return trackBuilt(e, slot) ? rnd.builtRailHalfPx : rnd.bpRailHalfPx;
}

export function railReach(rnd: NetworkRenderer, minPx = TRACK_EDGE_PX, e?: TrackEdge) {
  return rnd.laneOffPx + railHitPx(minPx, railHalf(rnd, e));
}

export function railAt(rnd: NetworkRenderer, pts: Float32Array, e: TrackEdge, x: number, y: number, perPx: number, reachPx = TRACK_EDGE_PX) {
  if (edgeOff(e)) return null;
  const r = railHit(pts, e, x, y, perPx, rnd.laneOffPx);
  if (r && !r.same && slotHidden(e, r.slot)) return null;
  return r && r.px <= railHitPx(reachPx, railHalf(rnd, e, r.same ? undefined : r.slot)) ? r : null;
}

function levelAt(pts: Float32Array, lx: number, ly: number): number {
  const [x, y, , i] = nearestPoint(pts, lx, ly);
  const length = Math.hypot(pts[i + 3] - pts[i], pts[i + 4] - pts[i + 1]);
  const t = length ? Math.hypot(x - pts[i], y - pts[i + 1]) / length : 0;
  return (pts[i + 2] + t * (pts[i + 5] - pts[i + 2])) / LEVEL_M;
}

export function trackPoint(
  tk: Tools,
  px: number,
  py: number,
  can?: (e: TrackEdge, level: number) => boolean,
  reachPx = TRACK_EDGE_PX,
  nearOnly = false,
  map?: ToolMap,
) {
  const w = map ? map.w : clickWorld(), n = map ? map.n : tk.pickNet, at = pointerLocal(tk.overlay, px, py);
  if (!w || !n || !at) return null;
  // each track as drawn, within the pointer's usual reach of it (`snap` measures from a piece's centre line, which an
  // outer track of 3 or 4 is further than that from)
  const unit = at[2] / 1.25, rnd = tk.overlay.renderer;
  const reach = railReach(rnd, reachPx) * at[2] + edgePad(n);
  const near = edgesNear(n, at[0], at[1], reach);
  if (nearOnly && !near) return null;
  let best = Infinity, hit: { edge: number; slot: number; at: number } | null = null;
  for (const { edge } of near ?? [...n.edgePts.keys()].map((edge) => ({ edge }))) {
    const e = edgeOf(w, edge), pts = n.edgePts.get(edge);
    if (!e || !pts || pts.length < 6) continue;
    const r = railAt(rnd, pts, e, at[0], at[1], unit, reachPx);
    if (!r || r.px >= best) continue;
    if (can && !can(e, levelAt(pts, at[0], at[1]))) continue;
    best = r.px;
    const lines = e.tracks >= 2 ? slotLines(pts, e) : [pts];
    let slot = Math.min(r.slot, lines.length - 1);
    let frac = nearestOn(lines[slot], at[0], at[1])[0];
    if (r.same && lines.length > 1) {
      let bestRail = Infinity;
      lines.forEach((l, s) => {
        if (slotHidden(e, s)) return;
        const [f, d] = nearestOn(l, at[0], at[1]);
        if (d < bestRail) [bestRail, slot, frac] = [d, s, f];
      });
      if (bestRail === Infinity) continue;
    }
    hit = { edge, slot, at: frac };
  }
  return hit;
}

/** What is under the pointer for building: a node, a point on track, or open ground. */
export function snap(tk: Tools, px: number, py: number, lngLat: { lng: number; lat: number }, nodes = true): Snap {
  const { w, n } = tk.snapMap;
  const [fx, fy] = toLocal(lngLat.lng, lngLat.lat);
  const station = tool.peek() === "station";
  if (station) tk.alts = [];
  if (!w || !n || (tk.freeClick && tool.peek() === "track")) return { kind: "free", lx: fx, ly: fy };
  const edgePx = station ? SNAP_EDGE_PX : TRACK_EDGE_PX;
  const trackTool = tool.peek() === "track";
  const rnd = tk.overlay.renderer;
  const laneReach = trackTool || station ? railReach(rnd, edgePx) : edgePx;
  const nodeReach = trackTool ? railHitPx(TRACK_NODE_PX, railHalf(rnd)) : TRACK_NODE_PX;
  const pad = trackTool || station ? edgePad(n) : 0;
  let best = Infinity, hit: Snap | null = null;
  // only what is near the pointer (T-724); everything with the map pitched
  const at = pointerLocal(tk.overlay, px, py);
  // T-1870: a station goes on the track at the pointer, never pulled to a node within the radius
  // (zoomed out that was a long stretch of track), nor moved along it where it does not fit (R43)
  nodes &&= !station;
  const drawing = trackSettings.peek().kind;
  const cable = trackTool && drawing.name === "cable";
  let cableStation: Extract<Snap, { kind: "node" }> | null = null, stationDistance = Infinity;
  const half = cable ? drawing.platform[1] * kAtY(fy) / 2 : 0;
  const singleEndFan = !station && nodes && trackTool && singleTrack.peek();
  // (slot targets lie on the drawn track ends, pushed apart by up to a few SLOT_MIN_GAP_PX where tracks lie close)
  const nearNodes = at && nodes ? nodesNear(w, at[0], at[1], Math.max(half, (nodeReach + (singleEndFan ? 3 * SLOT_MIN_GAP_PX : 0)) * at[2] + pad)) : null;
  const nearEdges = at ? edgesNear(n, at[0], at[1], laneReach * at[2] + pad) : null;
  const atByNode = nodes && trackTool ? edgesAt(tk, w) : null;
  const startNodeId = tk.start ? endNode(tk.start.end) : undefined;
  for (const node of nodes ? nearNodes ?? w.nodes.values() : []) {
    if (node.bus || node.port || node.brtStation) continue; // a bus stop, a port (T-2194) or a BRT station (T-3378) is no track to build on (T-1464)
    if (trackTool && !joins(drawing, specOf(node))) continue;
    if (nodeOff(node.id, node.builtPorts)) continue; // T-3560, T-4400, T-4407
    const [lx, ly] = toLocal(node.lng, node.lat);
    const [x, y] = tk.screen(lx, ly);
    let d = !trackTool || node.platform > 0 ? (x - px) ** 2 + (y - py) ** 2 : Infinity;
    if (singleEndFan && startNodeId !== node.id) {
      const st = slotTargetsAt(tk, w, n, node.id, false);
      if (st) for (const s of st.slots) d = Math.min(d, (s.sx - px) ** 2 + (s.sy - py) ** 2);
    }
    if (d >= TRACK_NODE_PX ** 2 && !(cable && node.platform && Math.hypot(lx - fx, ly - fy) <= half)) d = Infinity;
    if (atByNode) {
      const atNode = atByNode.get(node.id);
      if (atNode) {
        for (const e of atNode) {
          for (const end of tk.trackEndPts(n, e, node.id)) {
            const [ex, ey] = tk.screen(end.x, end.y);
            const ds = (ex - px) ** 2 + (ey - py) ** 2;
            const nodePx = railHitPx(TRACK_NODE_PX, railHalf(rnd, e, end.slot));
            if (ds < nodePx ** 2 && ds < d) d = ds;
          }
        }
      }
    }
    if (cable && node.platform > 0) {
      if (d < stationDistance) {
        stationDistance = d;
        cableStation = { kind: "node", node: node.id, lx, ly };
      }
    } else if (d < best) {
      best = d;
      hit = { kind: "node", node: node.id, lx, ly };
    }
  }
  // Compare with the nearest end only, so a farther end cannot change which station wins.
  if (cableStation) {
    let gap = Infinity;
    if (hit?.kind === "node") {
      const { anchor, anchorM } = w.nodes.get(cableStation.node)!, piece = anchor === undefined ? undefined : edgeOf(w, anchor);
      const own = piece && anchorM !== undefined ? ownEnds(anchorM, piece.lengthM) : null;
      // (the station stands for its own piece's ends, a joint there too; another cable's loose end is measured)
      if (own && ((own.a && hit.node === piece!.a) || (own.b && hit.node === piece!.b))) gap = 0;
      else if (w.nodes.get(hit.node)!.ports === 1) gap = Math.hypot(hit.lx - cableStation.lx, hit.ly - cableStation.ly) / kAtY(cableStation.ly);
    }
    if (preferCableNode(stationDistance, best, gap)) hit = cableStation;
  }
  // T-3190: zoomed in with single track picked, a double's loose end is picked by either of its two tracks: the
  // pointer over a track within a node radius of the end (along it) carries on that track, not a branch off it
  if (!hit && singleEndFan && atByNode && rnd.laneOffPx > 0) {
    const ends = at ? nodesNear(w, at[0], at[1], (TRACK_NODE_PX + laneReach) * at[2]) : null;
    for (const { nd, edge, fromA } of looseDoubles(ends ?? w.nodes.values(), atByNode)) {
      const pts = n.edgePts.get(edge.id);
      if (!pts || pts.length < 6 || nodeOff(nd.id, nd.builtPorts)) continue;
      if (!joins(drawing, specOf(nd))) continue;
      const [lx, ly] = toLocal(nd.lng, nd.lat), [x, y] = tk.screen(lx, ly);
      const k = fromA ? 3 : pts.length - 6;
      const [x1, y1] = tk.screen(pts[k], pts[k + 1]);
      const l = Math.hypot(x1 - x, y1 - y);
      if (!(l > 0)) continue;
      const along = ((px - x) * (x1 - x) + (py - y) * (y1 - y)) / l, across = Math.abs((px - x) * (y1 - y) - (py - y) * (x1 - x)) / l;
      if (Math.abs(along) > TRACK_NODE_PX || across > laneReach) continue;
      if (across > railReach(rnd, TRACK_EDGE_PX, edge)) continue;
      const d = along * along + across * across;
      if (d < best) {
        best = d;
        hit = { kind: "node", node: nd.id, lx, ly };
      }
    }
  }
  const singleTrackDraw = trackTool && singleTrack.peek();
  const startSlots = singleTrackDraw && tk.start ? bundleStartSlots(tk, w) : null;
  const separate = (lx: number, ly: number, target: { level: number } | { edge: number; pts: Float32Array }): Snap => {
    const reach = CABLE_NEAR_M * kAtY(ly), levels: number[] = [];
    const sample = (pts: Float32Array) => {
      const [x, y, distance, i] = nearestPoint(pts, lx, ly);
      const length = Math.hypot(pts[i + 3] - pts[i], pts[i + 4] - pts[i + 1]);
      const t = length ? Math.hypot(x - pts[i], y - pts[i + 1]) / length : 0;
      return { distance, level: (pts[i + 2] + t * (pts[i + 5] - pts[i + 2])) / LEVEL_M };
    };
    const taken = "level" in target ? target.level : sample(target.pts).level;
    for (const { edge, pts } of edgesNear(n, lx, ly, reach) ?? [...n.edgePts].map(([edge, pts]) => ({ edge, pts }))) {
      if (("edge" in target && target.edge === edge) || edgeOf(w, edge)?.kind !== drawing.id) continue;
      const { distance, level } = sample(pts);
      if (distance <= reach) levels.push(level);
    }
    return { kind: "free", lx, ly, level: cableLevel(tk.freeLevel(), drawing.lowestLevel, levelReach.peek(), taken, levels) };
  };
  if (hit?.kind === "node") {
    if (cable) {
      const node = w.nodes.get(hit.node)!;
      if (node.ports === 1) return hit;
      if (!node.platform) return separate(fx, fy, node);
      if (node.anchor !== undefined && node.anchorM !== undefined) {
        const edge = edgeOf(w, node.anchor)!;
        const others: number[] = [];
        for (const s of nodesNear(w, hit.lx, hit.ly, CABLE_NEAR_M * kAtY(hit.ly)) ?? w.nodes.values()) {
          if (s.anchor === node.anchor && s.anchorM !== undefined && s.platform) others.push(s.anchorM);
        }
        const end = openEnd(node.anchorM, edge.lengthM, w.nodes.get(edge.a)!.ports === 1, w.nodes.get(edge.b)!.ports === 1, others);
        if (end === "both") return hit;
        if (end) {
          const tip = w.nodes.get(edge[end])!, [lx, ly] = toLocal(tip.lng, tip.lat);
          return { kind: "node", node: tip.id, lx, ly };
        }
      }
      return separate(hit.lx, hit.ly, node);
    }
    const res = withJoin(tk, hit, fx, fy);
    if (!singleTrackDraw) return res;
    const multiNode = (atByNode?.get(hit.node) ?? []).some((e) => e.tracks >= 2);
    const blocked = res.kind !== "free" && res.pick ? onStartTrack(startSlots, res.pick) : multiNode && startSlots !== null;
    if (!blocked) return res;
  }
  // T-3560, T-4400, T-4407: hidden track (blueprint hidden, wholly on hidden levels, or of a hidden kind) is no snap target
  // each edge's nearest point within reach, px (width counts across the track, not past its ends)
  const near: { d: number; raw: number; pastEnd: number; hit: Snap }[] = [];
  const families = tk.autoProbe ?? new Set<number>([stationTrack.peek().family]);
  const acceptsStation = (edge: number) => {
    const e = edgeOf(w, edge);
    if (!e) return false;
    return families.has(specOf(e).family);
  };
  const perPx = trackTool || station ? kAtY(fy) / tk.pxPerMetre(fx, fy) : 0;
  const drawTracks = trackTool ? buildMode(true).count : 0;
  for (const { edge, pts, ks } of nearEdges ?? [...n.edgePts].map(([edge, pts]) => ({ edge, pts, ks: null }))) {
    const e = edgeOf(w, edge);
    if (e && edgeOff(e)) continue; // T-3560, T-4400, T-4407: hidden track (blueprint hidden, wholly on hidden levels, or of a hidden kind) is no snap target
    if (trackTool) {
      if (!e || !joins(drawing, specOf(e))) continue;
      const r = railAt(rnd, pts, e, fx, fy, perPx);
      if (!r) continue;
      if (cable) return separate(fx, fy, { edge, pts });
      const hit: Extract<Snap, { kind: "edge" }> = { kind: "edge", edge, lx: r.x, ly: r.y };
      if (!r.same) {
        hit.pick = { piece: edge, slot: r.slot, s: fractionAlong(pts, r.x, r.y) * e.lengthM };
      }
      near.push({ d: r.px, raw: r.px, pastEnd: 0, hit });
      continue;
    }
    if (station && !acceptsStation(edge)) continue;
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
    if (bd <= (station ? railHitPx(edgePx, railHalf(rnd, e)) : edgePx)) near.push({ d: bd, raw, pastEnd, hit: eh });
  }
  if (!near.length) {
    if (station && !tk.noSnap) {
      tk.alts = danglingEndSnap(tk, w, n, fx, fy, acceptsStation);
      if (tk.alts.length) return tk.alts[0];
    }
    return { kind: "free", lx: fx, ly: fy };
  }
  // T-5121 / T-5201: when drawing track over a parallel bundle with an existing crossover, ignore the collinear
  // full-S crossover single (the sim refuses splitting it anyway, and it must never win or catch rejected bundle hits).
  const isXo = (hit: Snap) => {
    if (station || hit.kind !== "edge") return false;
    const e = edgeOf(w, hit.edge);
    return !!e && e.tracks === 1 && !!e.offsets && isFullS(e.offsets);
  };
  const hasMulti = !station ? near.some((c) => c.hit.kind === "edge" && (edgeOf(w, c.hit.edge)?.tracks ?? 0) >= 2) : false;
  const candidates = hasMulti ? near.filter((c) => !isXo(c.hit)) : near;
  if (!candidates.length) return { kind: "free", lx: fx, ly: fy };
  candidates.sort((a, b) => {
    const dd = a.d - b.d;
    if (!station && Math.abs(dd) < 0.5) {
      const xa = isXo(a.hit) ? 1 : 0, xb = isXo(b.hit) ? 1 : 0;
      if (xa !== xb) return xa - xb;
    }
    return dd || a.raw - b.raw;
  });
  if (!station) {
    for (const { hit } of candidates) {
      if (hit.kind !== "edge" || !trackTool) return hit;
      const edge = edgeOf(w, hit.edge)!;
      if (edge.tracks < 2) return hit;
      if (singleTrackDraw && (hit.pick ? onStartTrack(startSlots, hit.pick) : startSlots !== null)) continue;
      if (drawTracks <= 1 || !hit.pick) return hit;
      const rails = slotLines(n.edgePts.get(edge.id)!, edge).map((line) => {
        const [x, y] = nearestPoint(line, fx, fy);
        return { x, y };
      });
      return { ...hit, ...pointerJoin(hit.pick, rails, drawTracks, fx, fy, perPx) };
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
  const first = tk.alts[0];
  if (!tk.noSnap && first.kind === "edge" && specOf(edgeOf(w, first.edge)!).name === "cable") {
    tk.alts.push(...danglingEndSnap(tk, w, n, fx, fy, id => specOf(edgeOf(w, id)!).name === "cable"));
  }
  return tk.alts[0];
}

/** T-5296: off-end clicks can reach a dangling track end
 * (`ports === 1`, no station) if the pointer lies within `STATION_END_SNAP_M` ahead of the end and within
 * `STATION_END_SIDE_M` past its outer track width, so off-end clicks join the track instead of starting a free station. */
function danglingEndSnap(
  tk: Tools,
  w: NonNullable<ReturnType<typeof world.peek>>,
  n: NonNullable<Tools["pickNet"]>,
  fx: number,
  fy: number,
  acceptsStation: (edge: number) => boolean,
): Spot[] {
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
    const whole = edgeOf(w, edgeId);
    if (!acceptsStation(edgeId) || (whole && edgeOff(whole))) continue;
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
  hits.sort((a, b) => a.d - b.d);
  return hits.slice(0, 5).map((c) => c.hit);
}

/** node `hit` with its `pick` for the pointer at (px, py), local units (an edge hit has its own, `railHit`) */
export function withJoin(tk: Tools, hit: Snap, px: number, py: number): Snap {
  if (hit.kind !== "node") return hit;
  const j = tk.joinPoint(hit, px, py);
  if (!j) return hit;
  return { ...hit, ...(j.pick ? { pick: j.pick } : {}), ...(j.dot ? { dot: j.dot } : {}), ...(j.dots ? { dots: j.dots } : {}), ...(j.connect ? { connect: true as const } : {}) };
}

export function joinPoint(tk: Tools, hit: Extract<Spot, { kind: "node" }>, px: number, py: number) {
  if (tool.peek() !== "track") return undefined;
  const { w, n } = tk.snapMap;
  if (!w || !n) return undefined;
  const [qx, qy] = tk.screen(px, py), [nx, ny] = tk.screen(hit.lx, hit.ly);
  const count = buildMode(true).count;
  const targets = count === 1 && !(tk.start && endNode(tk.start.end) === hit.node)
    ? slotTargetsAt(tk, w, n, hit.node, false) : null;
  const atNode = edgesAt(tk, w).get(hit.node) ?? [];
  const candidates = [];
  for (const edge of atNode) {
    if (targets?.edge === edge) {
      for (const t of targets.slots) candidates.push({ ...t, edge, d: Math.hypot(t.sx - qx, t.sy - qy) });
      continue;
    }
    const ends = tk.trackEndPts(n, edge, hit.node);
    const merged = !tk.overlay.renderer.laneOffPx && oneStroke(n.edgeDraw?.get(edge.id));
    for (const end of ends) {
      const [sx, sy] = tk.screen(end.x, end.y);
      const loose = ((edge.loose?.[end.idx] ?? 0) & (edge.a === hit.node ? 1 : 2)) !== 0;
      const pick = { piece: edge.id, slot: end.slot, s: end.s };
      candidates.push({ sx, sy, loose, pick, edge, ends, merged, d: Math.hypot(sx - qx, sy - qy) });
    }
  }
  const perPx = kAtY(py) / tk.pxPerMetre(px, py);
  const best = pickTrackEnd(candidates, targets, (p) => {
    const line = slotLines(n.edgePts.get(p.edge.id)!, p.edge)[0];
    return nearestPoint(line, px, py)[2] / perPx;
  });
  if (!best) return undefined;
  const { pick, sx, sy, edge } = best;
  const dot: [number, number] = [sx - nx, sy - ny];
  if (best.ends) {
    if (best.ends.length !== edge.tracks) return undefined;
    if (count > 1) return { dot, ...pointerJoin(pick, best.ends, count, px, py, perPx) };
  }
  return { pick, dot, ...(best.loose && edge.tracks > 1 ? { connect: true as const } : {}) };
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
  let startEdge: TrackEdge | undefined;
  let startSlot = NaN;
  if (st.pick) {
    startEdge = edgeOf(w, st.pick.piece);
    startSlot = st.pick.slot;
  } else if (st.end.kind === "edge") {
    startEdge = edgeOf(w, st.end.edge);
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

/** The simulation centres its own window on the clicked rail. Only a pointer inside a gap
 * can choose the neighbour to break a tie. Hover dots must include the clicked rail. */
function pointerJoin(pick: RouteTrackPick, rails: readonly { x: number; y: number }[], k: number, px: number, py: number, perPx: number) {
  const a = rails[pick.slot];
  if (!a) return { pick };
  let nearest = Infinity;
  for (const slot of [pick.slot - 1, pick.slot + 1]) {
    const b = rails[slot];
    if (!b) continue;
    const dx = b.x - a.x, dy = b.y - a.y;
    const gap = Math.hypot(dx, dy);
    if (!gap) continue;
    const along = ((px - a.x) * dx + (py - a.y) * dy) / gap;
    const d = Math.hypot(px - b.x, py - b.y);
    // A click rounded to the rail's pixel is still on that rail.
    if (along > perPx / 2 && along < gap - perPx / 2 && d < nearest) {
      pick = { ...pick, slot2: slot };
      nearest = d;
    }
  }
  if (rails.length <= k) return { pick };
  const start = nearestWindow(rails, k, px, py, pick.slot);
  const dots = rails.slice(start, start + k).map((p): [number, number] => [p.x, p.y]);
  return { pick, dots };
}


/** Start index of the `k`-wide adjacent run in `pts` whose midpoint is nearest `(px, py)`. */
export function nearestWindow(pts: readonly { x: number; y: number }[], k: number, px: number, py: number, slot: number): number {
  let bestI = 0, bestD = Infinity;
  for (let i = Math.max(0, slot - k + 1); i <= slot && i + k <= pts.length; i++) {
    let mx = 0, my = 0;
    for (let j = 0; j < k; j++) (mx += pts[i + j].x), (my += pts[i + j].y);
    const d = Math.hypot(mx / k - px, my / k - py);
    if (d < bestD) (bestD = d), (bestI = i);
  }
  return bestI;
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

/** T-3190 / T-5219: the ends at `nodes` where one piece of two tracks or more just ends, in the order of the pieces, a end first */
function looseDoubles(nodes: Iterable<TrackNode>, at: Map<number, TrackEdge[]>): { nd: TrackNode; edge: TrackEdge; fromA: boolean }[] {
  const out: { nd: TrackNode; edge: TrackEdge; fromA: boolean }[] = [];
  for (const nd of nodes) {
    const es = at.get(nd.id);
    if (es?.length === 1 && es[0].tracks >= 2 && es[0].a !== es[0].b) out.push({ nd, edge: es[0], fromA: es[0].a === nd.id });
  }
  return out.sort((x, y) => x.edge.id - y.edge.id || Number(y.fromA) - Number(x.fromA));
}

/** the family of the track a station spot is on (none on open ground) */
export function spotFamily(tk: Tools, s: Snap): number | undefined {
  const { w } = tk.snapMap;
  if (!w || s.kind === "free") return;
  const piece = s.kind === "node" ? w.nodes.get(s.node) : edgeOf(w, s.edge);
  return piece && specOf(piece).family;
}

/** T-1685: with Snap beside on, open ground within BESIDE_PX of a piece's outermost track on the pointer's side: the
 * nearest such piece, and the pointer's spot brought to at most the beside gap (`drawingSpacing` plus that side's and
 * the new track's outer offsets, as `beside_gap`) from it (local units). T-5437: the sim alone puts a start that near
 * onto the line beside the track, level with it and on its side */
export function besideAt(tk: Tools, px: number, py: number): { edge: number; lx: number; ly: number } | null {
  const { w, n } = tk.snapMap;
  const at = pointerLocal(tk.overlay, px, py);
  if (!besideOn.peek() || !n || !at || tk.freeClick) return null;
  const spacing = drawingSpacing.peek();
  const newOuter = (Math.max(1, buildMode(true).count) - 1) / 2 * spacing;
  // (not from `at[2]`, which has a quarter to spare)
  const pxPerM = tk.pxPerMetre(at[0], at[1]);
  let best = BESIDE_PX, hit: { edge: number; lx: number; ly: number } | null = null;
  for (const { edge, pts, ks } of edgesNear(n, at[0], at[1], BESIDE_PX * at[2] + edgePad(n)) ?? []) {
    const ed = w ? edgeOf(w, edge) : undefined;
    if (ed && edgeOff(ed)) continue;
    // the outermost track left and right looking a to b, m
    const even = ((ed?.tracks ?? 1) - 1) / 2 * 4;
    const leftOuter = ed?.offsets?.length ? Math.max(0, ...ed.offsets) : even;
    const rightOuter = ed?.offsets?.length ? Math.max(0, ...ed.offsets.map((o) => -o)) : even;
    for (let j = 0, k = ks ? ks[0] : 0; ks ? j < ks.length : k + 5 < pts.length; j++, k = ks ? ks[j] : k + 3) {
      const [x0, y0] = tk.screen(pts[k], pts[k + 1]);
      const [x1, y1] = tk.screen(pts[k + 3], pts[k + 4]);
      const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
      const t = l2 ? Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / l2)) : 0;
      const fx = pts[k] + (pts[k + 3] - pts[k]) * t, fy = pts[k + 1] + (pts[k + 4] - pts[k + 1]) * t;
      // screen y runs down, so left of a to b is this way round
      const nearOuter = (px - x0) * dy - (py - y0) * dx >= 0 ? leftOuter : rightOuter;
      // signed: inside a wide piece the nearest segment still wins
      const d = Math.hypot(x0 + t * dx - px, y0 + t * dy - py) - nearOuter * pxPerM;
      if (d >= best) continue;
      best = d;
      const gap = (spacing + nearOuter + newOuter) * kAtY(fy);
      const out = Math.min(1, gap / (Math.hypot(at[0] - fx, at[1] - fy) || 1));
      hit = { edge, lx: fx + (at[0] - fx) * out, ly: fy + (at[1] - fy) * out };
    }
  }
  return hit;
}

/** T-4870: the track a segment's end at `s` (the pointer at px, py) is drawn beside, for the ghost and the click alike:
 * open ground beside track with the snap on; at a run's start not where a real line's `ring` or a street takes the
 * start (T-727d, T-2927), after it not on a snapped route nor straight on with Ctrl (T-3260) */
export function besideFor(tk: Tools, s: Snap, px: number, py: number, ring: [number, number] | null): { edge: number; lx: number; ly: number } | null {
  if (s.kind !== "free" || s.level !== undefined || (tk.start ? tk.snapped || straightOn(tk) : !!ring || tk.street.isOn)) return null;
  return besideAt(tk, px, py);
}

/** T-707, T-4870: the pointer at (px, py), snapped to `s`, is on the run's start: a click there ends the run (a segment
 * never ends where it starts), so no ghost is drawn to it */
export function onStart(tk: Tools, px: number, py: number, s: Snap, reach = 6): boolean {
  const from = tk.start;
  if (!from) return false;
  const [sx, sy] = tk.screen(...toLocal(from.lng, from.lat));
  if (Math.hypot(sx - px, sy - py) < reach || (s.kind === "node" && s.node === endNode(from.end))) return true;
  return samePosition(from, s);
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
  raw: { sx: number; sy: number }[];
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
  return slots.length ? { node, edge, nx, ny, slots, raw } : null;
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
    const pe = edgeOf(w, st.end.edge);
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
    const pe = edgeOf(w, st.pick.piece);
    if (pe && (pe.a === startNode || pe.b === startNode)) {
      const dir = trackDir(pe, st.pick.slot);
      if (dir !== null) {
        const peFromA = pe.a === startNode;
        return (dir === 0) !== peFromA ? "into" : "out";
      }
    }
  }
  let flow: "into" | "out" | null = null;
  for (const e of edgesAt(tk, w).get(startNode) ?? []) {
    if (e.tracks !== 1 || !e.oneWay) continue;
    const eFromA = e.a === startNode;
    const eDir = trackDir(e, 0);
    const f: "into" | "out" = (eDir === 0) !== eFromA ? "into" : "out";
    if (flow && flow !== f) return null;
    flow = f;
  }
  return flow;
}
