// The delete tool (T-096): what a click removes, hovered and clicked (T-2374, moved out of tools.ts).

import { type MapMouseEvent } from "maplibre-gl";
import { lngLatToPack } from "../game/coords";
import { asksOneTrack, deleteMode, tool } from "../game/ui";
import { WHOLE_PIECE } from "../workers/protocolEdits";
import { t as tr } from "../i18n";
import { describeIssues } from "../game/issues";
import { gameStamp, queryClock } from "../workers/clockClient";
import type { WorldView } from "../game/types";
import { STATION_TRIM_MARGIN_M, anchorsOn, describeRemovable, removeThing, stationStub, trackBuilt, type Removable } from "../game/remove";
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
import { type Snap, trimPolylineLane } from "./toolParts";
import { touchStop } from "./toolTouch";
import type { Tools } from "./tools";
import { pickAt, trackUnder } from "./trackPick";
import { removePieces, removeTracks } from "../game/blueprintPick";
import { edgeOff, nodeOff, stationOff } from "./visibility";

/** A drawn station's rendered middle, local units: its node plus its platform shape's offset (matching STATION_VS). */
function stationMiddle(n: NonNullable<Tools["pickNet"]>, i: number): [number, number] {
  return [n.stations[i * 3] + (n.stationShape?.[i * 4] ?? 0), n.stations[i * 3 + 1] + (n.stationShape?.[i * 4 + 1] ?? 0)];
}

/** What a click with the delete tool would remove: a station, a flyover, else a stretch of
 * track, else a bus line (train lines are removed from the Lines tab). In one-track mode (`oneTrack`,
 * toggled by Ctrl or the toolbar button), the drawn track under the pointer comes first (zoomed out past the station boxes a station dot comes before any track, T-6168), and a flyover, bus or
 * building is never picked; a station only off its tracks (its node, its platform). A click again where the last took
 * track and left it takes the next track under the pointer (`trackAt`, T-5823); `click`: this is the click. */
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
  // T-5430: one track is the track under the pointer, at a station too: it goes through the station (`removalAt`), and
  // where the track model keeps it there (the station's last platform) the click is the station's (`heldAt`)
  const station = timed("hover.stationAt", () => tk.overlay.renderer.stationAt(px, py, (x, y) => tk.screen(x, y), 5));
  // (T-4214: a drawn station an edit since took out is not there to pick)
  const stationHit = station >= 0 && (w.nodes.get(Number(n.stationIds[station]))?.platform ?? 0) > 0;
  // T-6168: a dot has no box to tell its own track from a siding, so zoomed out the station dot is the pick in both modes
  if (stationHit && !tk.overlay.renderer.stationStyle.boxes) {
    const [lx, ly] = stationMiddle(n, station);
    return { kind: "station", node: Number(n.stationIds[station]), lx, ly };
  }
  if (oneTrack && drawn >= 0) return { kind: "track", edge: drawn, lx: plx, ly: ply };
  if (stationHit) {
    // T-3629: track under the box that is not the station's own platform stretch (a siding) is the pick
    const node = Number(n.stationIds[station]);
    // (T-4988: a station inside a piece owns the piece's tracks its platforms are on)
    const s = drawn >= 0 ? null : tk.snap(px, py, ll);
    const hitEdge = drawn >= 0 ? drawn : s?.kind === "edge" ? s.edge : -1;
    const e = hitEdge >= 0 ? edgeOf(w, hitEdge) : undefined;
    if (hitEdge >= 0 && !(e && (e.a === node || e.b === node)) && !onPlatform(w.nodes.get(node), hitEdge, plx, ply)) return { kind: "track", edge: hitEdge, lx: plx, ly: ply };
    const [lx, ly] = stationMiddle(n, station);
    return { kind: "station", node, lx, ly };
  }
  // T-4284: only the nodes near the pointer (12 px and more), in the world's order; every node with the map pitched
  const picks = (at && nodesNear(w, at[0], at[1], 12 * at[2], "pick")) ?? [...w.nodes.values()];
  // T-4214: a station placed since the drawn network was built has no box yet; the patched world has its node
  for (const node of picks) {
    if (!(node.platform > 0) || node.bus || node.port || tk.overlay.renderer.stationStyle.hidden || stationOff(String(node.id))) continue; // (hidden stations are never picked, T-205, T-4260, T-4407)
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
  const under =
    (s.kind === "node" && stationUnder(tk, s)) ||
    (drawn >= 0 ? stationUnder(tk, { kind: "edge", edge: drawn, lx: plx, ly: ply }) : s.kind === "edge" ? stationUnder(tk, { ...s, lx: plx, ly: ply }) : null);
  if (under) return under;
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

/** T-4988: whether the pointer, on track `edge` at (lx, ly), is on the platform of `node`, a station inside that piece
 * (an anchor): on a piece of 3 tracks or more, over one of the tracks its platforms are on. */
function onPlatform(node: { anchor?: number; slots?: number[] } | undefined, edge: number, lx: number, ly: number): boolean {
  if (!node || node.anchor !== edge) return false;
  const slot = node.slots ? trackUnder(edge, [lx, ly])?.slot : undefined;
  return slot === undefined || node.slots!.includes(slot);
}

/** T-2412: the delete tool on a station's node or its platform's stretch of track (half the platform
 * and 4 m either side, what a removal keeps; all of a terminus's platform) takes the station,
 * whose own mark is small zoomed out; the track stays, as when the station is clicked. So does a
 * station's short end piece, bare end included, which a removal could only lay back (T-2797). So does the stretch a
 * removal keeps for a station inside a piece (T-4988, an anchor: `anchor_keep` of the track model, links.rs). Not
 * where stations are hidden (T-205). */
export function stationUnder(tk: Tools, s: Snap): (Removable & { lx: number; ly: number }) | null {
  const w = clickWorld(), n = tk.pickNet;
  if (!w || !n || tk.overlay.renderer.stationStyle.hidden || (s.kind !== "node" && s.kind !== "edge")) return null;
  const station = (id: number) => {
    const node = w.nodes.get(id);
    return node && node.platform > 0 && !node.bus && !node.port && !stationOff(String(id)) ? node : null;
  };
  const hit = (id: number) => {
    const i = n.stationIds.indexOf(String(id));
    if (i >= 0) {
      const [lx, ly] = stationMiddle(n, i);
      return { kind: "station" as const, node: id, lx, ly };
    }
    const node = w.nodes.get(id)!, [lx, ly] = toLocal(node.lng, node.lat);
    return { kind: "station" as const, node: id, lx, ly };
  };
  const stub = (edge: number | undefined) => {
    const id = edge === undefined ? null : stationStub(edge);
    return id !== null && station(id) ? hit(id) : null;
  };
  if (s.kind === "node") {
    if (station(s.node)) return hit(s.node);
    return w.nodes.get(s.node)?.ports === 1 ? stub(w.edges.find((x) => x.a === s.node || x.b === s.node)?.id) : null;
  }
  const held = stub(s.edge);
  if (held) return held;
  const e = edgeOf(w, s.edge), pts = n.edgePts.get(s.edge);
  if (!e || !pts) return null;
  const along = fractionAlong(pts, s.lx, s.ly) * e.lengthM;
  const reach = (id: number, d: number) => {
    const node = station(id);
    return node ? (node.ports <= 1 ? node.platform : node.platform / 2) + STATION_TRIM_MARGIN_M - d : -Infinity;
  };
  const ra = reach(e.a, along), rb = reach(e.b, e.lengthM - along);
  const inside = anchorAt(w, s.edge, along, e.lengthM, pts, s.lx, s.ly);
  if (ra < 0 && rb < 0) return inside !== null ? hit(inside) : null;
  return hit(ra >= rb ? e.a : e.b);
}

export const STATION_TRIM_JOIN_M = 7;

/** T-4988: the station inside piece `edge` (length `len`) whose platform stretch the pointer, `along` it, is on, else null: the
 * stretches a removal keeps (half each platform and `STATION_TRIM_MARGIN_M` either side, run together where they are
 * `STATION_TRIM_JOIN_M` apart or less, out to the piece's end where less is left), of which the station nearest the pointer. */
function anchorAt(w: WorldView, edge: number, along: number, len: number, pts: ArrayLike<number>, lx: number, ly: number): number | null {
  const stretches = (anchorsOn(w).get(edge) ?? []).flatMap((id) => {
    const node = w.nodes.get(id);
    if (!node || stationOff(String(id)) || !onPlatform(node, edge, lx, ly)) return [];
    const [x, y] = toLocal(node.lng, node.lat), mid = fractionAlong(pts, x, y) * len, r = node.platform / 2 + STATION_TRIM_MARGIN_M;
    return [{ id, mid, a: mid - r < STATION_TRIM_JOIN_M ? 0 : mid - r, b: mid + r > len - STATION_TRIM_JOIN_M ? len : mid + r }];
  }).sort((p, q) => p.mid - q.mid);
  const nearest = (list: typeof stretches) => list.reduce((p, q) => (Math.abs(q.mid - along) < Math.abs(p.mid - along) ? q : p)).id;
  const on = stretches.filter((s) => along >= s.a && along <= s.b);
  if (on.length) return nearest(on);
  // (a gap of `STATION_TRIM_JOIN_M` or less between two stretches is kept with them)
  const gap = stretches.filter((s, k) => k > 0 && s.a - stretches[k - 1].b <= STATION_TRIM_JOIN_M && along >= stretches[k - 1].b && along <= s.a);
  return gap.length ? nearest([gap[0], stretches[stretches.indexOf(gap[0]) - 1]]) : null;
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

/** T-5232: when the pointer in All-tracks mode sits on a bare track beside a staggered anchor station's platform span,
 * return that bare track's slot so Delete removes it straight through the staggered station. */
function bareTrackBesideAnchor(w: WorldView | null, n: Tools["pickNet"], edge: number, lx: number, ly: number): number | null {
  if (!w || !n) return null;
  const anchorIds = anchorsOn(w).get(edge);
  if (!anchorIds?.length) return null;
  const e = edgeOf(w, edge), pts = n.edgePts.get(edge);
  if (!e || !pts || pts.length < 6) return null;
  const slot = trackUnder(edge, [lx, ly])?.slot;
  if (slot === undefined) return null;
  const along = fractionAlong(pts, lx, ly) * e.lengthM;
  for (const id of anchorIds) {
    const node = w.nodes.get(id);
    if (!node || !node.slots || node.slots.includes(slot)) continue;
    const [x, y] = toLocal(node.lng, node.lat);
    const mid = fractionAlong(pts, x, y) * e.lengthM;
    const r = node.platform / 2 + STATION_TRIM_MARGIN_M;
    const a = mid - r < STATION_TRIM_JOIN_M ? 0 : mid - r;
    const b = mid + r > e.lengthM - STATION_TRIM_JOIN_M ? e.lengthM : mid + r;
    if (along >= a && along <= b) return slot;
  }
  return null;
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

/** T-4870, T-5232, T-7763: the track a removal takes, as the track model plans it (`delete_stretches`): [piece, f0, f1]
 * in 2D plane fractions along each piece; its length, m; or why it is refused (`station` when only a platform stub was
 * left so clicking it removes that station instead of showing an alert). */
interface Gone { spans: [number, number, number][]; m: number; why: string; station?: number }
/** what the hover shows for `tk.delKey`, as of a world version */
let shown: { key: string; gone: Gone | null; version?: number } | null = null;

function goneOf(spans: [number, number, number][], m: number, why = "", station?: number): Gone {
  return { spans, m, why, ...(station !== undefined ? { station } : {}) };
}

/** T-5232: station holding a platform stub on `edge` (matching `slot` when given), for promoting a `StationTrack` reply. */
function stationHolding(w: WorldView, edge: number, slot?: number): number | undefined {
  for (const id of anchorsOn(w).get(edge) ?? []) {
    const node = w.nodes.get(id);
    if (!node || stationOff(String(id))) continue;
    if (slot === undefined || !node.slots || node.slots.includes(slot)) return id;
  }
  const e = edgeOf(w, edge);
  if (!e) return undefined;
  for (const id of [e.a, e.b]) {
    const node = w.nodes.get(id);
    if (node && node.platform > 0 && !node.bus && !node.port && !stationOff(String(id))) return id;
  }
  return undefined;
}

/** T-5232, T-5430: the station a click on track pick `h` is, given what its removal takes (`g`): where the red is not
 * under the pointer, the station whose stretch the pointer is on (the track there is kept for that station's last
 * platform), else the station holding the stub a refused removal would leave (`g.station`); undefined for the track. */
function heldAt(tk: Tools, h: (Removable & { lx: number; ly: number }) | null, g: Gone | null | undefined): number | undefined {
  if (!g || g.why || h?.kind !== "track") return undefined;
  if (g.spans.length) {
    const cw = clickWorld(), e = cw ? edgeOf(cw, h.edge) : undefined, pts = tk.pickNet?.edgePts.get(h.edge);
    if (!e || !pts) return undefined;
    const along = fractionAlong(pts, h.lx, h.ly);
    const slack = e.lengthM > 0 ? 1 / e.lengthM : 0;
    if (g.spans.some(([id, a, b]) => id === h.edge && along >= a - slack && along <= b + slack)) return undefined;
  }
  const under = stationUnder(tk, { kind: "edge", edge: h.edge, lx: h.lx, ly: h.ly });
  return under?.kind === "station" ? under.node : g.station;
}

/** The track pick the hover last made (`tk.delHover` may be the station it is, `heldAt`) */
let picked: (Removable & { lx: number; ly: number }) | null = null;
/** The removal the hover last made: the tag names its one track's state (a `+` track on constructed track is blueprint) */
let hovered: Removal | null = null;

/** Resolve a track pick from the cached `delete_stretches` rows; null when any piece's list is not cached yet. */
function removalAt(
  tk: Tools,
  h: Extract<Removable, { kind: "track" }> & { lx: number; ly: number },
  slot: number | null,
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
  if (slot !== null) {
    const allRows = stretches.get(h.edge), frac = fracOf(h.edge);
    let row = findRow(allRows, slot, frac);
    if (!row || !allRows) return null;
    let at: number | undefined;
    let forceStationTrack = false;
    if (row.takesPlatform && row.station !== undefined) {
      // Landing 1 keeps master's station-visibility and page-stretch rule for taking a platform along.
      const under = oneTrack ? stationUnder(tk, { kind: "edge", edge: h.edge, lx: h.lx, ly: h.ly }) : null;
      if (under?.kind === "station" && under.node === row.station) {
        at = row.station;
      } else {
        let best: StretchRow | undefined, bestDist = Infinity;
        for (const r of allRows) {
          if (r.slot !== slot || r.takesPlatform || r.partLo !== row.partLo || r.partHi !== row.partHi) continue;
          const d = frac < r.from ? r.from - frac : frac > r.to ? frac - r.to : 0;
          if (d < bestDist) [bestDist, best] = [d, r];
        }
        if (best) row = best;
        else forceStationTrack = true;
      }
    }
    const parts = row.partLo < 0 ? undefined : Array.from({ length: row.partHi - row.partLo + 1 }, (_, k) => row.partLo + k);
    const rm: Removal = { kind: "track", edge: h.edge, slot, ...(parts ? { parts } : {}), ...(at !== undefined ? { at } : {}), now: shift };
    let gone: Gone;
    if (forceStationTrack || row.why === "StationTrack") {
      const held = stationHolding(cw, h.edge, slot);
      gone = held !== undefined ? goneOf([], 0, "", held) : goneOf([], 0, describeIssues(["StationTrack"]) || tr("remove.failed"));
    } else if (row.why) {
      gone = goneOf([], 0, describeIssues(row.why.split("\n")) || tr("remove.failed"));
    } else {
      gone = goneOf(row.spans.map(([f0, f1]): [number, number, number] => [h.edge, f0, f1]), row.m);
    }
    return { rm, gone, touches: false };
  }
  const rows: StretchRow[] = [];
  for (const id of edges) {
    const row = findRow(stretches.get(id), -1, fracOf(id));
    if (!row) return null;
    rows.push(row);
  }
  const spans: [number, number, number][] = [];
  let m = 0, badWhy = "", anyStationTrack = false;
  for (let k = 0; k < edges.length; k++) {
    const id = edges[k], row = rows[k];
    m += row.m;
    for (const [f0, f1] of row.spans) spans.push([id, f0, f1]);
    if (row.why === "StationTrack") anyStationTrack = true;
    else if (row.why && !badWhy) badWhy = row.why;
  }
  let gone: Gone;
  if (badWhy) {
    gone = goneOf([], 0, describeIssues(badWhy.split("\n")) || tr("remove.failed"));
  } else if (!spans.length && anyStationTrack) {
    const held = stationHolding(cw, edges[0]);
    gone = held !== undefined ? goneOf([], 0, "", held) : goneOf([], 0, describeIssues(["StationTrack"]) || tr("remove.failed"));
  } else {
    gone = goneOf(spans, m);
  }
  const anyPart = rows.some((r) => r.partLo >= 0);
  const parts = anyPart ? rows.map((r) => (r.partLo < 0 ? WHOLE_PIECE : r.partLo)) : undefined;
  if (edges.length === 1 && !anyPart) {
    const touches = stretches.get(edges[0])!.some((r) => r.slot === -1 && r.station !== undefined);
    return { rm: { kind: "thing", h, now: shift }, gone, touches };
  }
  return { rm: { kind: "pieces", edges, ...(parts ? { parts } : {}), now: shift }, gone, touches: false };
}

/** Draws what removal `rm` takes (`g`), or, where the click is a station's (`heldAt`), picks that station and draws no
 * red; `redraw` false draws only when that changes (the pointer moving along one removal). */
function settle(tk: Tools, rm: Removal | null, key: string, g: Gone | null, redraw = true) {
  const cw = clickWorld(), held = heldAt(tk, picked, g), sp = held !== undefined && cw ? stationPickOf(tk, cw, held) : null;
  if (sp) tk.delHover = sp;
  const drawn = sp ? goneOf([], 0, "", held) : g;
  if (redraw || drawn?.station !== shown?.gone?.station) drawGone(tk, rm, key, drawn);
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
    const slot = oneTrack ? trackUnder(h.edge, [h.lx, h.ly])?.slot ?? null : bareTrackBesideAnchor(cw, tk.pickNet, h.edge, h.lx, h.ly);
    const edges = slot !== null || oneTrack ? [h.edge] : wholeAt(h);
    const res = removalAt(tk, h, slot, edges, oneTrack, false);
    if (res) {
      hoverRemoval(tk, h, res.rm, res.gone);
    } else {
      const provRm: Removal = slot !== null ? { kind: "track", edge: h.edge, slot, now: false } : edges.length > 1 ? { kind: "pieces", edges, now: false } : { kind: "thing", h, now: false };
      const provKey = removalKey(provRm);
      const anchored = !!cw && edges.some((id) => anchorsOn(cw).has(id));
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
        const r = removalAt(tk, hAt, slot, edges, oneTrack, false);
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
  tk.delHover = picked = h;
  hovered = rm;
  const version = clickWorld()?.version;
  const stale = shown?.key === key && shown.version !== version;
  settle(tk, rm, key, g, changed || stale);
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
  let slot = oneTrack ? trackUnder(h.edge, [h.lx, h.ly])?.slot ?? null : bareTrackBesideAnchor(clickWorld(), tk.pickNet, h.edge, h.lx, h.ly);
  let edges = slot !== null || oneTrack ? [h.edge] : wholeAt(h);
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
      const nextSlot = oneTrack ? trackUnder(h.edge, [lx, ly])?.slot ?? null : bareTrackBesideAnchor(cur, tk.pickNet, h.edge, lx, ly);
      const nextEdges = nextSlot !== null || oneTrack ? [h.edge] : wholeAt(hAt);
      if (nextSlot !== slot || nextEdges.length !== edges.length || nextEdges.some((id, i) => id !== edges[i])) {
        slot = nextSlot;
        edges = nextEdges;
        continue;
      }
    }
    break;
  }
  const res = removalAt(tk, hAt, slot, edges, oneTrack, shift);
  if (!res) return;
  const { rm, gone, touches } = res;
  const held = heldAt(tk, hAt, gone);
  const sp = held !== undefined && cw ? stationPickOf(tk, cw, held) : null;
  if (sp) return removeThing(sp, shift).then(after);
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
