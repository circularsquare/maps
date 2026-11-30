// The delete tool (T-096): what a click removes, hovered and clicked (T-2374, moved out of tools.ts).

import { type MapMouseEvent } from "maplibre-gl";
import { lngLatToPack } from "../game/coords";
import { tool } from "../game/ui";
import { removeThing, stationStub, stationTrim, type Removable } from "../game/remove";
import { pointerLocal } from "./pick";
import { edgesNear, nodesNear } from "./snapIndex";
import { edgeOf } from "../game/worldDiff";
import { timed } from "../game/stepTimes";
import { clickWorld } from "./clickMap";
import { toLocal } from "./geo";
import { slotLines, strokesFromParts } from "./network";
import { fractionAlong } from "./stationSnap";
import { touchInput } from "./touch";
import { buildingAtPack } from "../game/buildingView";
import { BuildingFloors } from "./buildingFloors";
import { type Snap, trimPolyline } from "./toolParts";
import { touchStop } from "./toolTouch";
import type { Tools } from "./tools";
import { pickAt, trackUnder } from "./trackPick";
import { removePieces, removeTracks } from "../game/blueprintPick";
import { edgeOff, nodeOff, stationOff } from "./visibility";

/** What a click with the delete tool would remove: a station, a flyover, else a stretch of
 * track, else a bus line (train lines are removed from the Lines tab). */
export function deletePick(tk: Tools, px: number, py: number): (Removable & { lx: number; ly: number }) | null {
  const w = clickWorld();
  const n = tk.pickNet;
  if (!w || !n) return null;
  const near = (lx: number, ly: number, slop: number) => {
    const [x, y] = tk.screen(lx, ly);
    const d = Math.hypot(x - px, y - py);
    return d < slop ? d : Infinity;
  };
  let best = Infinity, hit: (Removable & { lx: number; ly: number }) | null = null;
  const station = timed("hover.stationAt", () => tk.overlay.renderer.stationAt(px, py, (x, y) => tk.screen(x, y), 5));
  // (T-4214: a drawn station an edit since took out is not there to pick)
  if (station>=0 && (w.nodes.get(Number(n.stationIds[station]))?.platform ?? 0) > 0) {
    // T-3629: track under the box that is not the station's own platform stretch (a siding) is the pick
    const node = Number(n.stationIds[station]);
    const s = tk.snap(px, py, tk.map.unproject([px, py]));
    const e = s.kind === "edge" ? edgeOf(w, s.edge) : undefined;
    if (s.kind === "edge" && !(e && (e.a === node || e.b === node))) return { kind: "track", edge: s.edge, lx: s.lx, ly: s.ly };
    return {kind:"station",node,lx:n.stations[station*3],ly:n.stations[station*3+1]};
  }
  // T-4284: only the nodes near the pointer (12 px and more), in the world's order; every node with the map pitched
  const at = pointerLocal(tk.overlay, px, py);
  const picks = (at && nodesNear(w, at[0], at[1], 12 * at[2], "pick")) ?? [...w.nodes.values()];
  // T-4214: a station placed since the drawn network was built has no box yet; the patched world has its node
  for (const node of picks) {
    if (!(node.platform > 0) || node.bus || node.port || tk.overlay.renderer.stationStyle.hidden || stationOff(String(node.id))) continue; // (hidden stations are never picked, T-205, T-4260, T-4407)
    const [lx, ly] = toLocal(node.lng, node.lat);
    const d = near(lx, ly, 12);
    if (d < best && !n.stationIds.some((id) => Number(id) === node.id)) [best, hit] = [d, { kind: "station", node: node.id, lx, ly }];
  }
  if (hit) return hit;
  for (const node of picks) {
    if (!node.flying || node.ports < 3 || nodeOff(node.id, node.builtPorts)) continue;
    const [lx, ly] = toLocal(node.lng, node.lat);
    const d = near(lx, ly, 10);
    if (d < best) [best, hit] = [d, { kind: "flyover", node: node.id, lx, ly }];
  }
  if (hit) return hit;
  const s = tk.snap(px, py, tk.map.unproject([px, py]));
  const under = stationUnder(tk, s);
  if (under) return under;
  if (s.kind === "edge") return { kind: "track", edge: s.edge, lx: s.lx, ly: s.ly };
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
    if (e >= 0) return { kind: "track", edge: e, lx: s.lx, ly: s.ly };
  }
  // a bus line has no track: under the rail, so only where no rail is (T-1513)
  const buses = tk.overlay.renderer.buses;
  if (buses.any) {
    const line = buses.stopAt(tk.overlay, px, py)?.line ?? buses.lineAt(tk.overlay, px, py);
    const at = tk.overlay.screenToLocal(px, py);
    if (line >= 0 && at) return { kind: "bus", line, lx: at[0], ly: at[1] };
  }
  // T-2218: a station building's floor, under everything else
  if (!BuildingFloors.shownAt(tk.map.getZoom())) return null;
  const ll = tk.map.unproject([px, py]), q = lngLatToPack(ll.lng, ll.lat), b = buildingAtPack(q.x, q.y);
  const here = b && tk.overlay.screenToLocal(px, py);
  if (b && here) return { kind: "building", id: b.id, lx: here[0], ly: here[1] };
  return null;
}

/** T-2412: the delete tool on a station's node or its platform's stretch of track (half the platform
 * and 4 m either side, what `stationTrim` keeps; all of a terminus's platform) takes the station,
 * whose own mark is small zoomed out; the track stays, as when the station is clicked. So does a
 * station's short end piece, bare end included, which a removal could only lay back (T-2797). Not
 * where stations are hidden (T-205). */
export function stationUnder(tk: Tools, s: Snap): (Removable & { lx: number; ly: number }) | null {
  const w = clickWorld(), n = tk.pickNet;
  if (!w || !n || tk.overlay.renderer.stationStyle.hidden || (s.kind !== "node" && s.kind !== "edge")) return null;
  const station = (id: number) => {
    const node = w.nodes.get(id);
    return node && node.platform > 0 && !node.bus && !node.port && !stationOff(String(id)) ? node : null;
  };
  const hit = (id: number) => {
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
  if (!e || !pts || e.crossover) return null;
  const along = fractionAlong(pts, s.lx, s.ly) * e.lengthM;
  const reach = (id: number, d: number) => {
    const node = station(id);
    return node ? (node.ports <= 1 ? node.platform : node.platform / 2) + 4 - d : -Infinity;
  };
  const ra = reach(e.a, along), rb = reach(e.b, e.lengthM - along);
  if (ra < 0 && rb < 0) return null;
  return hit(ra >= rb ? e.a : e.b);
}

/** T-1872: the red stretch is the shared preview, so it goes with the hover whichever way the pointer or tool leaves. */
export function clearDelHover(tk: Tools) {
  if (!tk.delHover) return;
  tk.delHover = null;
  tk.clearPreview();
}

export function deleteHover(tk: Tools, px: number, py: number, shift = false) {
  timed("hover.delete", () => deleteHoverNow(tk, px, py, shift));
}

/** T-4871: what Shift held on track picks instead of the whole place: the one track under the pointer of a piece of
 * 2 or more tracks (`slot`), else the piece alone (`slot` null; a crossover still goes whole, null). */
function oneAt(h: Removable & { lx: number; ly: number }): { edge: number; slot: number | null } | null {
  const cw = clickWorld(), row = h.kind === "track" && cw ? edgeOf(cw, h.edge) : undefined;
  if (h.kind !== "track" || !row || row.crossover) return null;
  return { edge: h.edge, slot: trackUnder(h.edge, [h.lx, h.ly])?.slot ?? null };
}
function deleteHoverNow(tk: Tools, px: number, py: number, shift: boolean) {
  const h = timed("hover.pick", () => deletePick(tk, px, py));
  const one = h && shift ? oneAt(h) : null;
  // (the track under the pointer changes while the pick stays the same piece)
  const key = h ? JSON.stringify({ ...h, lx: 0, ly: 0 }) + (one ? `/${one.slot ?? "p"}` : "") : "";
  const changed = key !== (tk.delHover ? tk.delKey : "");
  tk.delKey = key;
  tk.delHover = h;
  tk.delAt = [px, py];
  if (changed) {
    // the stretch that would go, drawn red over itself
    // a crossover goes whole: both diagonals (T-391); T-3956: every track there (4 tracks: both doubles)
    const edgePts = tk.pickNet?.edgePts, cw = clickWorld(), he = h?.kind === "track" && cw ? edgeOf(cw, h.edge) : undefined;
    const partner = he?.partner ?? -1;
    // T-4869: a piece of more than two tracks, each of its tracks drawn on its own (first, single width); the rest as one
    // stroke at the plain gap
    const ones: Float32Array[] = [], parts: Float32Array[] = [];
    // T-1161: past a station, only what goes
    const [ka, kb] = h?.kind === "track" ? stationTrim(h.edge) : [0, 0], len = he?.lengthM ?? 0;
    // T-4871: Shift held, the one track under the pointer alone
    if (h?.kind === "track" && edgePts && cw) (one ? [h.edge] : [...wholeAt(h), partner]).forEach((id, i) => {
      const pts = edgePts.get(id), row = edgeOf(cw, id);
      if (!pts || pts.length < 6) return;
      const cut = (l: Float32Array) => (i === 0 && (ka || kb) && len > 0 ? trimPolyline(l, ka / len, kb / len) : l);
      if (one?.slot != null && row) ones.push(slotLines(pts, row)[one.slot]);
      else if (row && !row.crossover && row.tracks > 2 && !one) for (const l of slotLines(pts, row)) ones.push(cut(l));
      else parts.push(cut(pts));
    });
    timed("hover.preview", () => tk.overlay.renderer.setPreview(ones.length || parts.length ? strokesFromParts([...ones, ...parts], true, false, he?.tracks === 1 ? 0 : 255, ones.length) : null));
    tk.overlay.invalidate();
  }
  tk.map.getCanvas().style.cursor = h ? "pointer" : "crosshair";
  timed("hover.place", () => tk.place());
}

/** T-3956: the pieces a click on track removes: what a first click picks there, every track of it (`pickAt`). */
function wholeAt(h: Removable & { lx: number; ly: number }): number[] {
  return h.kind === "track" ? pickAt(h.edge, [h.lx, h.ly]) : [];
}

export function deleteClick(tk: Tools, e: MapMouseEvent): Promise<unknown> | undefined {
  const h = deletePick(tk, e.point.x, e.point.y);
  if (!h) return;
  const shift = e.originalEvent.shiftKey, whole = wholeAt(h), one = shift ? oneAt(h) : null;
  const cw = clickWorld(), built = !!(cw && edgeOf(cw, one?.edge ?? whole[0])?.built);
  const after = () => touchInput.peek() ? touchStop(tk) : tool.peek() === "delete" && deleteHover(tk, e.point.x, e.point.y, shift);
  // T-4871: Shift takes one track and asks as any removal of built track does; the question is not skipped
  if (one?.slot != null) return removeTracks([{ edge: one.edge, slot: one.slot }], built, false, false).then(after);
  if (one) return removeThing(h).then(after);
  // on touch nothing is shown until the next tap (T-1260)
  return (whole.length > 1 ? removePieces(whole, [], built, shift) : removeThing(h, shift)).then(after);
}
