// The delete tool (T-096): what a click removes, hovered and clicked (T-2374, moved out of tools.ts).

import { type MapMouseEvent } from "maplibre-gl";
import { lngLatToPack } from "../game/coords";
import { asksOneTrack, deleteMode, tool } from "../game/ui";
import { WHOLE_PIECE } from "../workers/protocolEdits";
import { t as tr } from "../i18n";
import { describeIssues } from "../game/issues";
import { gameStamp, queryClock } from "../workers/clockClient";
import type { WorldView } from "../game/types";
import { describeRemovable, removeThing, trackBuilt, type Removable } from "../game/remove";
import { createSimStore } from "./askSim";
import { pointerLocal, trackAt } from "./pick";
import { edgesNear, nodesNear } from "./snapIndex";
import { edgeOf } from "../game/worldDiff";
import { timed } from "../game/stepTimes";
import { clickWorld } from "./clickMap";
import { toLngLat, toLocal } from "./geo";
import { drawnLines, strokesFromDrawn } from "./trackStrokes";
import { fractionAlong } from "./stationSnap";
import { touchInput } from "./touch";
import { buildingAtPack } from "../game/buildingView";
import { BuildingFloors } from "./buildingFloors";
import { trimPolylineLane } from "./toolParts";
import { touchStop } from "./toolTouch";
import type { Tools } from "./tools";
import { pickAt, trackUnder } from "./trackPick";
import { removePieces, removeTracks } from "../game/blueprintPick";
import { edgeOff, nodeOff, stationOff } from "./visibility";

/** A drawn station's rendered middle, local units: its node plus its platform shape's offset (matching STATION_VS). */
function stationMiddle(n: NonNullable<Tools["pickNet"]>, i: number): [number, number] {
  return [n.stations[i * 3] + (n.stationShape?.[i * 4] ?? 0), n.stations[i * 3 + 1] + (n.stationShape?.[i * 4 + 1] ?? 0)];
}

function stationVisible(tk: Tools, id: number): boolean {
  const renderer = tk.overlay.renderer;
  return !renderer.stationsOff && !renderer.stationStyle.hidden && !stationOff(String(id));
}

/** Station dots take priority at low zoom. With boxes, a track hit needs the sim's stretch
 * to distinguish the platform from a siding or a bare track sharing the same piece. */
export function deletePick(tk: Tools, px: number, py: number, oneTrack = false, click = false): (Removable & { lx: number; ly: number }) | null {
  const w = clickWorld();
  const n = tk.pickNet;
  if (!w || !n) return null;
  const near = (lx: number, ly: number, slop: number) => {
    const [x, y] = tk.screen(lx, ly);
    const d = Math.hypot(x - px, y - py);
    return d < slop ? d : Infinity;
  };
  const at = pointerLocal(tk.overlay, px, py);
  const ll = tk.map.unproject([px, py]);
  const [plx, ply] = at ? [at[0], at[1]] : toLocal(ll.lng, ll.lat);
  // T-5206: hit-test the drawn track strokes (`n.track.seg`, blueprint-first) like `trackHover`,
  // so outer/shifted tracks off the unshifted centerline are pickable too.
  const drawnTrack = (): number => {
    const edge = trackAt(tk.overlay, px, py, () => true, click);
    const ed = edge >= 0 ? edgeOf(w, edge) : undefined;
    return ed && !edgeOff(ed) ? edge : -1;
  };
  let best = Infinity, hit: (Removable & { lx: number; ly: number }) | null = null;
  const drawn = drawnTrack();
  const station = timed("hover.stationAt", () => tk.overlay.renderer.stationAt(px, py, (x, y) => tk.screen(x, y), 5));
  // (T-4214: a drawn station an edit since took out is not there to pick)
  const stationHit = station >= 0 && (w.nodes.get(Number(n.stationIds[station]))?.platform ?? 0) > 0;
  // T-6168: a dot has no box to tell its own track from a siding, so zoomed out the station dot is the pick in both modes
  if (stationHit && !tk.overlay.renderer.stationStyle.boxes) {
    const [lx, ly] = stationMiddle(n, station);
    return { kind: "station", node: Number(n.stationIds[station]), lx, ly };
  }
  if (stationHit) {
    const snap = drawn < 0 ? tk.snap(px, py, ll) : null;
    const edge = snap?.kind === "edge" ? snap.edge : drawn;
    if (edge >= 0) return { kind: "track", edge, lx: plx, ly: ply };
    const [lx, ly] = stationMiddle(n, station);
    return { kind: "station", node: Number(n.stationIds[station]), lx, ly };
  }
  if (oneTrack && drawn >= 0) return { kind: "track", edge: drawn, lx: plx, ly: ply };
  // T-4284: only the nodes near the pointer (12 px and more), in the world's order; every node with the map pitched
  const picks = (at && nodesNear(w, at[0], at[1], 12 * at[2], "pick")) ?? [...w.nodes.values()];
  // T-4214: a station placed since the drawn network was built has no box yet; the patched world has its node
  for (const node of picks) {
    if (!(node.platform > 0) || node.bus || node.port || !stationVisible(tk, node.id)) continue; // (hidden stations are never picked, T-205, T-4260, T-4407)
    const [lx, ly] = toLocal(node.lng, node.lat);
    const d = near(lx, ly, 12);
    if (d < best && !n.stationIds.some((id) => Number(id) === node.id)) [best, hit] = [d, { kind: "station", node: node.id, lx, ly }];
  }
  if (hit) return hit;
  if (!oneTrack) {
    for (const node of picks) {
      if (!node.flying || node.ports < 3 || nodeOff(node.id, node.builtPorts)) continue;
      const [lx, ly] = toLocal(node.lng, node.lat);
      const d = near(lx, ly, 10);
      if (d < best) [best, hit] = [d, { kind: "flyover", node: node.id, lx, ly }];
    }
    if (hit) return hit;
  }
  const s = tk.snap(px, py, ll);
  if (drawn >= 0) return { kind: "track", edge: drawn, lx: plx, ly: ply };
  if (s.kind === "edge") return { kind: "track", edge: s.edge, lx: plx, ly: ply };
  if (s.kind === "node") {
    // a plain node (track end, junction): the stretch nearest to the pointer there
    let e = -1, bd = Infinity;
    const tryPoint = (edge: number, pts: Float32Array, k: number) => {
      const ed = edgeOf(w, edge);
      if (ed && edgeOff(ed)) return;
      const d = near(pts[k], pts[k + 1], 14);
      if (d < bd) [bd, e] = [d, edge];
    };
    const close = at ? edgesNear(n, at[0], at[1], 14 * at[2]) : null;
    if (close) {
      for (const { edge, pts, ks } of close) for (const k of ks) tryPoint(edge, pts, k), tryPoint(edge, pts, k + 3);
    } else {
      for (const [edge, pts] of n.edgePts) for (let k = 0; k < pts.length; k += 3) tryPoint(edge, pts, k);
    }
    if (e >= 0) return { kind: "track", edge: e, lx: plx, ly: ply };
  }
  if (oneTrack) return null;
  // a bus line has no track: under the rail, so only where no rail is (T-1513)
  const buses = tk.overlay.renderer.buses;
  if (buses.any) {
    const line = buses.stopAt(tk.overlay, px, py)?.line ?? buses.lineAt(tk.overlay, px, py);
    const at = tk.overlay.screenToLocal(px, py);
    if (line >= 0 && at) return { kind: "bus", line, lx: at[0], ly: at[1] };
  }
  // T-2218: a station building's floor, under everything else
  if (!BuildingFloors.shownAt(tk.map.getZoom())) return null;
  const q = lngLatToPack(ll.lng, ll.lat), b = buildingAtPack(q.x, q.y);
  const here = b && tk.overlay.screenToLocal(px, py);
  if (b && here) return { kind: "building", id: b.id, lx: here[0], ly: here[1] };
  return null;
}

/** T-1872: the red stretch is the shared preview, so it goes with the hover whichever way the pointer or tool leaves. */
export function clearDelHover(tk: Tools) {
  if (!tk.delHover) return;
  tk.delHover = null;
  tk.clearPreview();
}

export function deleteHover(tk: Tools, px: number, py: number, ctrl = false) {
  timed("hover.delete", () => deleteHoverNow(tk, px, py, ctrl));
}

/** Only the provisional red needs to know this before the sim answers. */
let interior: { nodes: WorldView["nodes"]; pieces: Set<number> } | undefined;
function hasInteriorStation(w: WorldView, edges: number[]): boolean {
  if (interior?.nodes !== w.nodes) {
    const pieces = new Set<number>();
    for (const n of w.nodes.values()) if (n.anchor !== undefined && n.platform > 0 && !n.bus && !n.port) pieces.add(n.anchor);
    interior = { nodes: w.nodes, pieces };
  }
  const { pieces } = interior;
  return edges.some((id) => pieces.has(id));
}

/** T-4870, T-5123, T-5164, T-7763: what a click with the delete tool does at pick `h`, which its hover shows: one track
 * of a piece (`removeTracks`), a segment or bundle (`removePieces`), or the pick alone (`removeThing`, `now` skipping its
 * question). The sim cuts each piece into stretches (`delete_stretches`); `deleteMode` (flipped by Ctrl) chooses all
 * tracks vs one track, while Shift skips confirmation. */
type Removal =
  | { kind: "track"; edge: number; slot: number; parts?: number[]; at?: number; now: boolean }
  | { kind: "pieces"; edges: number[]; parts?: number[]; now: boolean }
  | { kind: "thing"; h: Removable & { lx: number; ly: number }; now: boolean };

/** One stretch row decoded from `TrackApi::delete_stretches` (positions in 2D plane fractions `[0, 1]`). */
interface StretchRow {
  slot: number;
  from: number;
  to: number;
  station?: number;
  takesPlatform: boolean;
  partLo: number;
  partHi: number;
  m: number;
  spans: [number, number][];
  why: string;
}

function decodeStretches(d: Float64Array): Map<number, StretchRow[]> {
  const map = new Map<number, StretchRow[]>();
  let i = 0;
  while (i + 1 < d.length) {
    const edge = d[i++], count = d[i++];
    const rows: StretchRow[] = [];
    for (let r = 0; r < count && i + 8 < d.length; r++) {
      const slot = d[i++];
      const from = d[i++];
      const to = d[i++];
      const st = d[i++];
      const takesPlatform = d[i++] !== 0;
      const partLo = d[i++];
      const partHi = d[i++];
      const m = d[i++];
      const nSpans = d[i++];
      const spans: [number, number][] = [];
      for (let s = 0; s < nSpans && i + 1 < d.length; s++) spans.push([d[i++], d[i++]]);
      const whyLen = d[i++];
      let why = "";
      if (whyLen > 0) {
        why = String.fromCharCode(...d.subarray(i, i + whyLen));
        i += whyLen;
      }
      rows.push({ slot, from, to, ...(st >= 0 ? { station: st } : {}), takesPlatform, partLo, partHi, m, spans, why });
    }
    map.set(edge, rows);
  }
  return map;
}

const stretches = createSimStore<number, StretchRow[]>(async (edges) => {
  const d = await queryClock({ what: "deleteStretches", edges: [...edges] });
  if (!d || !d.length) return null;
  const map = decodeStretches(d);
  return map.size ? map : null;
}, () => clickWorld()?.version);

function findRow(rows: StretchRow[] | undefined, slot: number, frac: number): StretchRow | undefined {
  if (!rows) return undefined;
  let best: StretchRow | undefined, bestDist = Infinity;
  for (const r of rows) {
    if (r.slot !== slot) continue;
    if (frac >= r.from - 1e-9 && frac <= r.to + 1e-9) return r;
    const dist = frac < r.from ? r.from - frac : frac - r.to;
    if (dist < bestDist) [bestDist, best] = [dist, r];
  }
  return best;
}

/** (the pointer moves along a piece with the same removal) */
const removalKey = (rm: Removal) => JSON.stringify(rm.kind === "thing" ? { kind: rm.kind, h: { ...rm.h, lx: 0, ly: 0 } } : { ...rm, now: false });

interface Gone { spans: [number, number, number][]; m: number; why: string }
/** what the hover shows for `tk.delKey`, as of a world version */
let shown: { key: string; gone: Gone | null; version?: number } | null = null;

function goneOf(spans: [number, number, number][], m: number, why = ""): Gone {
  return { spans, m, why };
}

let picked: (Removable & { lx: number; ly: number }) | null = null;
/** The removal the hover last made: the tag names its one track's state (a `+` track on constructed track is blueprint) */
let hovered: Removal | null = null;

/** Resolve a track pick from the cached `delete_stretches` rows; null when any piece's list is not cached yet. */
function removalAt(
  tk: Tools,
  h: Extract<Removable, { kind: "track" }> & { lx: number; ly: number },
  edges: number[],
  oneTrack: boolean,
  shift: boolean,
): { rm: Removal; gone: Gone; touches: boolean } | null {
  const cw = clickWorld();
  if (!cw) return null;
  const fracOf = (id: number) => {
    const pts = tk.pickNet?.edgePts.get(id);
    return pts ? fractionAlong(pts, h.lx, h.ly) : 0.5;
  };
  const frac = fracOf(h.edge);
  const all = stretches.get(h.edge);
  const whole = findRow(all, -1, frac);
  if (!whole || !all) return null;
  const nearest = oneTrack || whole.station !== undefined ? trackUnder(h.edge, [h.lx, h.ly])?.slot ?? null : null;
  const single = nearest === null ? undefined : findRow(all, nearest, frac);
  // A free track beside a kept one goes alone, even in All tracks.
  const slot = oneTrack || single?.station === undefined ? nearest : null;
  const row = slot === null ? whole : single;
  if (!row) return null;
  const station = row.station;
  const visible = station !== undefined && stationVisible(tk, station);
  if (visible && !row.takesPlatform) {
    const sp = stationPickOf(tk, cw, station);
    if (sp) return { rm: { kind: "thing", h: sp, now: shift }, gone: goneOf([], 0), touches: false };
  }
  const pieces = slot === null ? edges : [h.edge];
  const rows = [row];
  for (const id of pieces.slice(1)) {
    const other = findRow(stretches.get(id), -1, fracOf(id));
    if (!other) return null;
    rows.push(other);
  }
  if (!visible && row.takesPlatform) {
    // Keep hidden platforms. The neighbouring row names the same parts without going through the station.
    const beside = all.find((r) => r.slot === slot && !r.takesPlatform && r.partLo === row.partLo && r.partHi === row.partHi);
    rows[0] = beside ?? { ...row, takesPlatform: false, why: "StationTrack", spans: [], m: 0 };
  }
  const refused = rows.every((r) => r.why === "StationTrack");
  const why = refused ? "StationTrack" : rows.find((r) => r.why && r.why !== "StationTrack")?.why;
  const gone = why
    ? goneOf([], 0, describeIssues(why.split("\n")) || tr("remove.failed"))
    : goneOf(rows.flatMap((r, i) => r.spans.map(([a, b]): [number, number, number] => [pieces[i], a, b])), rows.reduce((m, r) => m + r.m, 0));
  const parts = rows.some((r) => r.partLo >= 0)
    ? rows.flatMap((r) => r.partLo < 0 ? [WHOLE_PIECE] : Array.from({ length: r.partHi - r.partLo + 1 }, (_, k) => r.partLo + k))
    : undefined;
  if (slot !== null) {
    const rm: Removal = { kind: "track", edge: h.edge, slot, parts, at: rows[0].takesPlatform ? station : undefined, now: shift };
    return { rm, gone, touches: false };
  }
  if (edges.length === 1 && !parts) {
    const touches = all.some((r) => r.slot === -1 && r.station !== undefined);
    return { rm: { kind: "thing", h, now: shift }, gone, touches };
  }
  const targets = rows.flatMap((r, i) => Array<number>(r.partHi - r.partLo + 1).fill(edges[i]));
  return { rm: { kind: "pieces", edges: targets, parts, now: shift }, gone, touches: false };
}

function stationPickOf(tk: Tools, w: WorldView, id: number): (Removable & { lx: number; ly: number }) | null {
  const n = tk.pickNet;
  if (n) {
    const i = n.stationIds.indexOf(String(id));
    if (i >= 0) {
      const [lx, ly] = stationMiddle(n, i);
      return { kind: "station", node: id, lx, ly };
    }
  }
  const node = w.nodes.get(id);
  if (!node) return null;
  const [lx, ly] = toLocal(node.lng, node.lat);
  return { kind: "station", node: id, lx, ly };
}

function deleteHoverNow(tk: Tools, px: number, py: number, ctrl: boolean) {
  const oneTrack = asksOneTrack(deleteMode.peek(), ctrl);
  const h = timed("hover.pick", () => deletePick(tk, px, py, oneTrack));
  tk.delAt = [px, py];
  tk.map.getCanvas().style.cursor = h ? "pointer" : "crosshair";
  if (!h) {
    hoverRemoval(tk, null, null, null);
  } else if (h.kind !== "track") {
    hoverRemoval(tk, h, { kind: "thing", h, now: false }, null);
  } else {
    const cw = clickWorld();
    const edges = oneTrack ? [h.edge] : wholeAt(h);
    const res = removalAt(tk, h, edges, oneTrack, false);
    if (res) {
      hoverRemoval(tk, h, res.rm, res.gone);
    } else {
      const slot = oneTrack ? trackUnder(h.edge, [h.lx, h.ly])?.slot ?? null : null;
      const provRm: Removal = slot !== null ? { kind: "track", edge: h.edge, slot, now: false } : edges.length > 1 ? { kind: "pieces", edges, now: false } : { kind: "thing", h, now: false };
      const provKey = removalKey(provRm);
      const anchored = !!cw && hasInteriorStation(cw, edges);
      const samePiece = picked?.kind === "track" && picked.edge === h.edge;
      const ll = toLngLat(h.lx, h.ly);
      picked = h;
      if (!anchored && cw) {
        tk.delHover = h;
        hovered = provRm;
        tk.delKey = provKey;
        const wholeM = edges.reduce((sum, id) => sum + (edgeOf(cw, id)?.lengthM ?? 0), 0);
        drawGone(tk, provRm, provKey, goneOf(edges.map((id): [number, number, number] => [id, 0, 1]), wholeM), true);
      } else if (!samePiece) {
        tk.delHover = h;
        hovered = provRm;
        tk.delKey = provKey;
        drawGone(tk, provRm, provKey, null, true);
      }
      stretches.ask(edges, () => {
        const cwNow = clickWorld();
        if (tool.peek() !== "delete" || picked !== h || !cwNow || !edges.every((id) => edgeOf(cwNow, id))) return;
        const [lx, ly] = toLocal(ll[0], ll[1]);
        const hAt = { ...h, lx, ly };
        const r = removalAt(tk, hAt, edges, oneTrack, false);
        if (!r) return;
        hoverRemoval(tk, hAt, r.rm, r.gone);
        tk.place();
      });
    }
  }
  timed("hover.place", () => tk.place());
}

function hoverRemoval(tk: Tools, h: (Removable & { lx: number; ly: number }) | null, rm: Removal | null, g: Gone | null) {
  // (the track under the pointer changes while the pick stays the same piece; a bundle's other pieces with the place)
  const key = rm ? removalKey(rm) : "";
  const changed = key !== (tk.delHover ? tk.delKey : "");
  tk.delKey = key;
  picked = h;
  tk.delHover = rm?.kind === "thing" ? rm.h : h;
  hovered = rm;
  const version = clickWorld()?.version;
  const stale = shown?.key === key && shown.version !== version;
  if (changed || stale) drawGone(tk, rm, key, g);
}

/** (`waiting`: for the track model's answer, so the next hover still updates once it lands) */
function drawGone(tk: Tools, rm: Removal | null, key: string, gone: Gone | null, waiting = false) {
  shown = { key, gone, version: waiting ? undefined : clickWorld()?.version };
  const net = tk.pickNet, edgePts = net?.edgePts, edgeDraw = net?.edgeDraw, cw = clickWorld();
  // T-3956, T-4869, T-5146: draw the removal ghost from the rendered track polylines (`NetworkBuffers.edgeDraw`) and
  // per-piece/per-vertex lane widths, so shifted/split/tapered/track-by-track pieces never diverge from drawn track.
  const strokes: { pts: Float32Array; lane: number | Uint8Array }[] = [];
  for (const [id, f0, f1] of gone?.spans ?? []) {
    const pts = edgePts?.get(id), row = cw ? edgeOf(cw, id) : undefined;
    if (!pts || pts.length < 6 || !row) continue;
    // T-1161, T-4037, T-7763: past a station, only what goes (in 2D plane fractions)
    const trimmed = f0 > 0 || f1 < 1;
    const fromA = trimmed ? Math.max(0, f0) : 0, fromB = trimmed ? Math.max(0, 1 - f1) : 0;
    const cut = (l: Float32Array, lane: number | Uint8Array) => (trimmed ? trimPolylineLane(l, lane, fromA, fromB) : { pts: l, lane });
    const d = edgeDraw?.get(id);
    if (rm?.kind === "track") {
      const trackPts = d ? d.rails[rm.slot] : pts;
      if (trackPts && trackPts.length >= 6) strokes.push(cut(trackPts, 0));
    } else if (d) {
      const lines = drawnLines(d);
      const lane = lines.length === 1 ? d.lane : 0;
      for (const l of lines) if (l.length >= 6) strokes.push(cut(l, lane));
    } else {
      strokes.push(cut(pts, 0));
    }
  }
  timed("hover.preview", () => tk.overlay.renderer.setPreview(strokes.length ? strokesFromDrawn(strokes, true, false) : null));
  tk.overlay.invalidate();
}

/** The delete tool's tag by the cursor: what a click removes, track by its length as the hover shows it going (T-4870),
 * or why the click is refused; null for nothing. */
export function deleteTag(tk: Tools): { text: string; bad: boolean } | null {
  const d = tk.delHover, g = shown?.key === tk.delKey ? shown.gone : null;
  if (!d) return null;
  if (g?.why) return { text: g.why, bad: true };
  const slot = d.kind === "track" && hovered?.kind === "track" && hovered.edge === d.edge ? hovered.slot : undefined;
  const what = describeRemovable(d, d.kind === "track" && g ? g.m : undefined, slot);
  return what ? { text: tr("tools.removeWhat", { what: what.what }), bad: false } : null;
}

/** T-3956: the pieces a click on track removes: what a first click picks there, every track of it (`pickAt`). */
function wholeAt(h: Removable & { lx: number; ly: number }): number[] {
  return h.kind === "track" ? pickAt(h.edge, [h.lx, h.ly]) : [];
}

export async function deleteClick(tk: Tools, e: MapMouseEvent): Promise<unknown> {
  const ctrl = !!(e.originalEvent.ctrlKey || e.originalEvent.metaKey);
  const shift = !!e.originalEvent.shiftKey;
  const oneTrack = asksOneTrack(deleteMode.peek(), ctrl);
  const h = deletePick(tk, e.point.x, e.point.y, oneTrack, true);
  if (!h) return;
  const after = () => touchInput.peek() ? touchStop(tk) : tool.peek() === "delete" && deleteHover(tk, e.point.x, e.point.y, ctrl);
  if (h.kind !== "track") return removeThing(h, shift).then(after);
  let ver = clickWorld()?.version;
  let edges = oneTrack ? [h.edge] : wholeAt(h);
  const ll = toLngLat(h.lx, h.ly), game = gameStamp.peek();
  let hAt = h, cw = clickWorld();
  for (;;) {
    if (!(await stretches.wait(edges))) return;
    const cur = clickWorld();
    if (!cur || gameStamp.peek() !== game || !edges.every((id) => edgeOf(cur, id))) return;
    cw = cur;
    const [lx, ly] = toLocal(ll[0], ll[1]);
    hAt = { ...h, lx, ly };
    if (cur.version !== ver) {
      ver = cur.version;
      const nextEdges = oneTrack ? [h.edge] : wholeAt(hAt);
      if (nextEdges.length !== edges.length || nextEdges.some((id, i) => id !== edges[i])) {
        edges = nextEdges;
        continue;
      }
    }
    break;
  }
  const res = removalAt(tk, hAt, edges, oneTrack, shift);
  if (!res) return;
  const { rm, gone, touches } = res;
  const first = rm.kind === "track" ? rm.edge : rm.kind === "pieces" ? rm.edges[0] : undefined;
  const fe = cw && first !== undefined ? edgeOf(cw, first) : undefined;
  const built = !!fe && trackBuilt(fe, rm.kind === "track" ? rm.slot : undefined);
  const goneM = !gone.why ? gone.m : undefined;
  if (rm.kind === "track") {
    const list = rm.parts ? rm.parts.map(() => ({ edge: rm.edge, slot: rm.slot })) : [{ edge: rm.edge, slot: rm.slot }];
    return removeTracks(list, built, rm.now, rm.parts, goneM, rm.at).then(after);
  }
  // on touch nothing is shown until the next tap (T-1260)
  if (rm.kind === "pieces") return removePieces(rm.edges, [], built, rm.now, rm.parts, goneM).then(after);
  return removeThing(rm.h, rm.now, goneM, touches).then(after);
}
