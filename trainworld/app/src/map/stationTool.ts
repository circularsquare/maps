// The station tool (T-023): the name, the trips near, the ghost and its verdict, and the click that places a station (T-2374, moved out of tools.ts).

import { t as tr, tNumber } from "../i18n";
import { type MapMouseEvent } from "maplibre-gl";
import { EARTH_R } from "../game/frame";
import { packToLngLat } from "../game/coords";
import { describeIssues } from "../game/issues";
import { count, length, unitMetres, unitShort } from "../game/format";
import { getWorldFrame } from "../game/cities";
import { askLegs, heldLegs, type CellLegs } from "./cellLegs";
import { metresBetween } from "../game/walks";
import { stationChoice, stationKind, stationOnTram, stationTemplate, tool } from "../game/ui";
import { modeShown } from "../game/modes";
import { buswaysOf } from "./buswayLines";
import { compass, trackDir } from "../game/oneTrack";
import { CORRIDOR_M } from "./busLayer";
import { newStationName, trackDirection } from "./stationNames";
import { clicksMoved, edit, rightHand, say, stationNames, world } from "../game/world";
import { edgeOf } from "../game/worldDiff";
import { gameStamp } from "../workers/clockClient";
import { clickWorld } from "./clickMap";
import { type ClockEdge, type ClockNode, type RoadStationAt, type StationBox } from "../workers/protocol";
import { PICK_COL, PICK_HDR, STATION_PICK_HEADER, STATION_PICK_STRIDE } from "../workers/infoRows";
import { kAtY, toLngLat, toLocal } from "./geo";
import { nodesNear } from "./snapIndex";
import { anchorAt, isWideNarrowEdge, oneSideAlong, slotOffsets, stationSpans } from "./trackStrokes";
import { type TrackEdge, type TrackNode } from "../game/types";
import { circleOnScreen } from "./curveCircle";
import { stationOutside } from "./stationSide";
import { splitsAt } from "./terminalBays";
import { PLATFORM_POINTS, platformPoints, platformShape, platformStripPath, reversed, shapeFromPoints, shiftedPlatform, spanBox, spanForRun, stationPath, stationShape, waysFrom, worldLineToLocal, type PlatformShape, type PlatformSpan, type StationShape } from "./stationGeometry";
import { placeAt } from "./screenPlace";
import { firstAccepted, fractionAlong, layoutIssues, layoutOf, likelyFirst, nearestOn, pointAlong, rampSpans, roomNear, type Candidate } from "./stationSnap";
import { M_CROSSING, MARK_STRIDE } from "./markData";
import { playBuild } from "./buildSound";
import { SNAP_EDGE_PX, type Snap, type Spot, type Verdict, HOLD_AT, KNOWN_PX, PICK_KEEP_PX, LAYOUT_ISSUES, lengthOf } from "./toolParts";
import { whenIdle } from "./cellIndex";
import { portClick } from "./stationPort";
import { ahead } from "../game/pending";
import { freeClick, freeStart, freeStarted } from "./stationFree";
import type { Tools } from "./tools";

export function nameKey(tk: Tools, px: number, py: number) {
  const c = tk.map.getCenter();
  return `${px},${py},${c.lng},${c.lat},${tk.map.getZoom()},${tk.map.getBearing()},${tk.map.getPitch()},${clickWorld()?.version}`;
}

export function nameAhead(tk: Tools, px: number, py: number) {
  clearTimeout(tk.namedTimer);
  // T-5163: run speculative name lookup only after the pointer settles and the main thread is idle
  // (`nameLater` already names clicks asynchronously without blocking placement)
  tk.namedTimer = setTimeout(() => {
    whenIdle(() => {
      if (tool.peek() !== "station" || !tk.map.areTilesLoaded()) return;
      const key = nameKey(tk, px, py);
      if (tk.named?.key !== key) tk.named = { key, name: nameFor(tk, px, py, tk.hover) };
    });
  }, 350) as unknown as number;
}

/** T-3381: the name the station placed at `at` shows (a station joining a complex takes its name), not the one made for it */
export function shownNameAt(_tk: Tools, lng: number, lat: number): string | undefined {
  const w = clickWorld();
  if (!w) return undefined;
  const k = Math.cos((lat * Math.PI) / 180);
  let best: string | undefined, bd = 4e-8;
  for (const s of w.save.stations) {
    const d = ((s.lng - lng) * k) ** 2 + (s.lat - lat) ** 2;
    if (d < bd) (bd = d), (best = s.id);
  }
  return best === undefined ? undefined : stationNames(w).get(best);
}

/** T-3378: a BRT station's platform, m (sim `params::BRT_STATION_PLATFORM`) */
export const BRT_STATION_PLATFORM = 40;
/** T-3378: a BRT station's centre is this many ground metres off its road's centre line, and a click this near a
 * road a bus may use places one */
const BRT_SIDE_M = 10;
export const BRT_REACH_M = 50;

/** T-3999: a BRT station snaps to a bus route within this many screen pixels of ground (146 m at zoom 15 at 40°
 * latitude), at least `BUS_ROUTE_MIN_M` and at most `BUS_ROUTE_MAX_M`; a pointer within `ON_ROAD_M` of another road
 * nearer than the route takes that road */
const BUS_ROUTE_PX = 80, BUS_ROUTE_MIN_M = 50, BUS_ROUTE_MAX_M = 400, ON_ROAD_M = 8;
const M_PER_DEG = 111_320;

/** Ground metres a screen pixel spans at `lat` (512 px tiles). */
export function metresPerPx(tk: Tools, lat: number): number {
  return (78271.517 * Math.cos((lat * Math.PI) / 180)) / 2 ** tk.map.getZoom();
}

/** The nearest point within `m` ground metres on the buses' own network (their lines' routes and the busways), a point
 * 10 m along it and how far off it is; null where none is. */
function busNetNear(tk: Tools, lng: number, lat: number, m: number): { at: { lng: number; lat: number }; along: { lng: number; lat: number }; d: number } | null {
  const w = clickWorld();
  if (!w) return null;
  const lines: ArrayLike<number>[] = [];
  for (const st of Object.values(w.lineStats)) if (st.bus && !st.bus.ferry) lines.push(st.bus.routeLL);
  lines.push(...buswaysOf(tk.overlay, true).lines);
  const kx = M_PER_DEG * Math.cos((lat * Math.PI) / 180), ky = M_PER_DEG;
  let best = m, out: ReturnType<typeof busNetNear> = null;
  for (const r of lines) {
    for (let i = 0; i + 3 < r.length; i += 2) {
      const ax = (r[i] - lng) * kx, ay = (r[i + 1] - lat) * ky, dx = (r[i + 2] - r[i]) * kx, dy = (r[i + 3] - r[i + 1]) * ky, l2 = dx * dx + dy * dy;
      if (!l2) continue;
      const k = Math.max(0, Math.min(1, -(ax * dx + ay * dy) / l2)), px = ax + k * dx, py = ay + k * dy, d = Math.hypot(px, py);
      if (d >= best) continue;
      const l = Math.sqrt(l2);
      best = d;
      out = { at: { lng: lng + px / kx, lat: lat + py / ky }, along: { lng: lng + (px + (dx / l) * 10) / kx, lat: lat + (py + (dy / l) * 10) / ky }, d };
    }
  }
  return out;
}

/** Whether the buses' network is under the pointer: within the reach the station tool snaps to track, never past where
 * a BRT station still snaps to a route, so the spot `brtSpot` takes is on it. */
export function busNetUnder(tk: Tools, lng: number, lat: number): boolean {
  return !!busNetNear(tk, lng, lat, Math.min(BUS_ROUTE_MAX_M, SNAP_EDGE_PX * metresPerPx(tk, lat)));
}

/** T-4989: whether the sim would take a BRT station or a port at `at`, for its ghost: the worker tries the click's own edit and
 * rolls it back (`TrackApi::preview_brt_station`, `preview_port`). `ok` is null until the answer for this spot is in. */
let roadAsked = "", roadAns: { key: string; kind: RoadStationAt["kind"]; ver: number | undefined; x: number; y: number; ok: boolean; why: string } | null = null;
export function roadCheck(tk: Tools, at: RoadStationAt): { ok: boolean | null; why: string } {
  const ver = world.peek()?.version;
  const key = `${JSON.stringify(at)}:${ver}`;
  if (roadAsked !== key) {
    roadAsked = key;
    tk.client.checkStation(at, 0, (ok, issues) => {
      roadAns = { key, kind: at.kind, ver, x: at.x, y: at.y, ok, why: ok ? "" : describeIssues(issues, undefined, undefined, true) || tr("tools.cannotPlace") };
      if (tool.peek() === "station") tk.place();
    });
  }
  if (roadAns?.key === key) return roadAns;
  if (roadAns && !roadAns.ok && roadAns.kind === at.kind && roadAns.ver === ver) {
    const [ax, ay] = tk.screen(...toLocal(...packToLngLat(roadAns.x, roadAns.y)));
    const [bx, by] = tk.screen(...toLocal(...packToLngLat(at.x, at.y)));
    if (Math.hypot(ax - bx, ay - by) <= PICK_KEEP_PX) return { ok: false, why: roadAns.why };
  }
  return { ok: null, why: "" };
}

/** A BRT station goes beside any road a bus may use only when picked by hand; Auto keeps to the buses' own network. */
export const brtRoads = () => stationChoice.peek() === "bus";

/** T-3378: where a click at `lng, lat` places a BRT station: T-3999: beside the nearest bus route or busway within
 * `BUS_ROUTE_PX`, else (with `roads`) beside the nearest road a bus may use within `BRT_REACH_M`; on the click's side
 * of it, its platform along the road (`heading` in the world frame); null where there is none, undefined while the
 * roads load (and no route is near). */
export function brtSpot(tk: Tools, lng: number, lat: number, roads: boolean): { lx: number; ly: number; x: number; y: number; heading: number; ways: Float32Array[]; perM: number } | null | undefined {
  const route = busNetNear(tk, lng, lat, Math.max(BUS_ROUTE_MIN_M, Math.min(BUS_ROUTE_MAX_M, BUS_ROUTE_PX * metresPerPx(tk, lat))));
  const road = roads ? tk.street.busRoads.kerb({ lng, lat }, BRT_REACH_M) : null;
  // a pointer on another road takes that road, so the street beside a route can still have its own station
  const onRoad = road ? metresBetween(lng, lat, road.at.lng, road.at.lat) : Infinity;
  const k = route && !(onRoad <= ON_ROAD_M && route.d > onRoad + ON_ROAD_M) ? route : road;
  if (!k) return k;
  const [ax, ay] = toLocal(k.at.lng, k.at.lat), [bx, by] = toLocal(k.along.lng, k.along.lat), [cx, cy] = toLocal(lng, lat);
  const l = Math.hypot(bx - ax, by - ay) || 1, ux = (bx - ax) / l, uy = (by - ay) / l;
  const side = ux * (cy - ay) - uy * (cx - ax) < 0 ? -1 : 1, perM = 1 / Math.cos((lat * Math.PI) / 180);
  const lx = ax - uy * side * BRT_SIDE_M * perM, ly = ay + ux * side * BRT_SIDE_M * perM;
  const p = tk.pack(lx, ly), q = tk.pack(lx + ux * perM, ly + uy * perM), reach = 100 * perM;
  // the platform's two ways out along the road, as a station's along its track
  const ways = [Float32Array.of(lx, ly, 0, lx + ux * reach, ly + uy * reach, 0), Float32Array.of(lx, ly, 0, lx - ux * reach, ly - uy * reach, 0)];
  return { lx, ly, x: p.x, y: p.y, heading: Math.atan2(q.y - p.y, q.x - p.x), ways, perM };
}

export async function stationClick(tk: Tools, e: MapMouseEvent) {
  // Auto's kind is found at the click's own spot, as the ghost finds it at the pointer's: a mouse click, a tap, or a
  // touch confirm after the camera moved all place what is under them
  tk.autoPick({ px: e.point.x, py: e.point.y, lng: e.lngLat.lng, lat: e.lngLat.lat });
  const kind = stationKind.peek();
  // with no kind found Auto still asks for a port: the shore check may not have answered for the click's spot yet
  if (!kind && !modeShown("ferry")) return;
  if (!kind || kind === "port") return portClick(tk, e);
  if (kind === "bus") {
    // T-3378: a BRT station beside a road; T-3999: only with the bus kind picked, never snapped to track
    const roads = brtRoads();
    let b = brtSpot(tk, e.lngLat.lng, e.lngLat.lat, roads);
    // a click before the roads there have loaded waits for them a few seconds
    for (let i = 0; b === undefined && i < 50; i++) {
      await new Promise((r) => setTimeout(r, 100));
      b = brtSpot(tk, e.lngLat.lng, e.lngLat.lat, roads);
    }
    if (!b) {
      say(tr("tools.notBesideRoad"), true);
      return;
    }
    playBuild("station");
    // T-4146: drawn at the click, gone again if refused
    const shown = ahead({ stations: [{ lx: b.lx, ly: b.ly, ways: b.ways, perM: b.perM, plat: BRT_STATION_PLATFORM, side: 0, tram: false }] });
    const hover = hoverName(tk, e), px = e.point.x, py = e.point.y;
    const naming = nameLater(tk, () => hover ?? nameFor(tk, px, py));
    const r = await shown.send(() => edit({ op: "addBrtStation", x: b.x, y: b.y, heading: b.heading, name: "", ticket: naming.ticket }, true, true, "click"));
    naming.placed(r.ok);
    if (r.ok) placedSay(tk, toLngLat(b.lx, b.ly), naming.name);
    else if (r.issues.length) say(describeIssues(r.issues, undefined, undefined, true), true);
    return;
  }
  // T-3999: on open ground the first click is the platform's first end and the second its direction
  if (freeStarted()) return freeClick(tk, e, (px, py) => nameLater(tk, () => nameFor(tk, px, py)));
  const first = tk.snap(e.point.x, e.point.y, e.lngLat);
  if (first.kind === "free") return freeStart(tk, first);
  // T-671, T-695: the spot the ghost shows, else the first the track model takes of what is under the pointer
  const v = tk.verdict();
  // T-1474: heard at the click, not when the edit is answered; not when the ghost shows a refusal
  if (!(v && !v.ok && !v.held)) playBuild("station");
  // T-4146: the station drawn at the click from its ghost, through every spot tried, gone if none is taken. T-4214 stage E:
  // the ghost's box as drawn, checked or not yet (none for a ghost shown refused), then at the edit's word the box from
  // the tools' map holding it, at the spot taken
  const box = !(v && !v.ok) && tk.hover && tk.hover.kind !== "free" && tk.lastBoxAt && tk.lastBoxAt === (v ? v.spot : tk.hover) ? tk.lastBox : null;
  let trying: Exclude<Snap, { kind: "free" }> | null = null;
  const shown = ahead(box ? { stations: [box] } : {}, { tries: true, atWord: (laid) => { const b = laid >= 0 && trying ? placedBox(tk, trying) : null; return b ? { stations: [b] } : null; } });
  let tried = 0;
  // T-5787: only try a worker-confirmed spot ahead of `tk.alts`, never an unconfirmed layout guess (`tk.guess`),
  // so the sim alone decides whether a click near a joint fits before `roomSnap` slides a refusal.
  const confirmed = tk.answer && tk.answer === v && v.ok && v.spot && !v.held ? v.spot : null;
  const tries = [...(confirmed ? [confirmed] : []), ...tk.alts];
  // T-4214: sent at once, its name after it (`nameLater`)
  const hover = hoverName(tk, e), px = e.point.x, py = e.point.y;
  const naming = nameLater(tk, () => hover ?? nameFor(tk, px, py, first));
  const one = tk.pickAt(), platform = tk.platFor(first);
  const stationAt = (p: Exclude<Snap, { kind: "free" }>) => ({ op: "addStation" as const, at: p.kind === "node" ? { kind: "node" as const, node: p.node } : { kind: "edge" as const, edge: p.edge, ...tk.pack(p.lx, p.ly) }, platform, name: "", ticket: naming.ticket });
  const stationAt1 = (p: Exclude<Snap, { kind: "free" }>) => { const o = stationAt(p); return { ...o, at: { ...o.at, ...one } }; };
  const r = await firstAccepted(tries, async (p) => {
    if (tried++ === 1) shown.set({});
    trying = p;
    const a = await shown.send(() => edit(stationAt1(p), true, true, "click"));
    return a.ok ? null : a.issues;
  }, (p) => roomSnap(tk, p), () => false);
  if (!r.spot) shown.drop();
  naming.placed(!!r.spot);
  if (r.spot) placedSay(tk, toLngLat(r.spot.lx, r.spot.ly), naming.name);
  else if (r.issues.length) say(describeIssues(r.issues, undefined, undefined, true), true);
}

/** the name the hover worked out for the click's spot, if it is the one clicked */
function hoverName(tk: Tools, e: MapMouseEvent): Promise<string> | null {
  const key = nameKey(tk, e.point.x, e.point.y), named = tk.named?.key === key && tk.map.areTilesLoaded() ? tk.named.name : null;
  tk.named = null;
  return named;
}

/** T-312: a station placed at `at` is the hover tag's "km from" (found again by position); said by name once it has one */
export function placedSay(tk: Tools, at: [number, number], name: Promise<string>) {
  tk.lastPlaced = at;
  void name.then((n) => say(tr("tools.blueprintStation", { name: shownNameAt(tk, at[0], at[1]) || n })));
}

// T-4214 stage A: a station goes to the worker at its click with no name and a ticket, its name after it once looked up
// (place lists and real stations: 10-250 ms), so the click never waits for the lookup (workers/clockNames.ts).
let tickets = 0;
/** lookups not yet sent: undo and redo wait for them (map/toolWait.ts), so a name never comes after its station's undo */
let lookups = 0;
export const namesPending = () => lookups;
/** names sent, when and for which ticket, until the world has them: a station looked up meanwhile takes another */
const namesOut = new Map<string, { at: number; ticket: number }>();
const NAME_OUT_MS = 60_000;

/** The names in use for a new station to avoid: the tools' world's, and those sent and not yet in it. */
export function takenNames(): Set<string> {
  const taken = new Set(clickWorld()?.save.stations.map((st) => st.name) ?? []), now = performance.now();
  for (const [n, o] of namesOut) if (taken.has(n) || now - o.at > NAME_OUT_MS) namesOut.delete(n); else taken.add(n);
  return taken;
}

/** The name `look` finds, sent for the station edits that carry the returned ticket. The lookup starts after the next
 * paint: its first part runs at once and reads the basemap's tiles (tens of ms with none read yet), which would hold
 * back the edit's send and the station drawn at the click. A failed lookup takes the fallback "Station N", as
 * `newStationName` would. `placed`, once the edits are answered: whether one placed a station; a name none took is not
 * held from the next station. */
export type Naming = { ticket: number; name: Promise<string>; placed: (ok: boolean) => void };
export function nameLater(tk: Tools, look: () => Promise<string>): Naming {
  const ticket = ++tickets, game = gameStamp.peek();
  lookups++;
  const named = new Promise<string>((res) => {
    let started = false;
    const go = () => { if (!started) { started = true; res(look()); } };
    requestAnimationFrame(() => setTimeout(go, 0));
    // (no frame comes in a hidden tab)
    setTimeout(go, 100);
  }).catch(() => "").then((n) => {
    if (n) return n;
    const t = takenNames();
    // i18n-ignore: the default name is saved with the station
    for (let k = 1; ; k++) if (!t.has(`Station ${k}`)) return `Station ${k}`;
  });
  void named.then((n) => {
    namesOut.set(n, { at: performance.now(), ticket });
    tk.client.post({ kind: "stationName", ticket, name: n, game });
  }).finally(() => {
    lookups--;
    clicksMoved();
  });
  // (after the hold above, which was asked first)
  const placed = (ok: boolean) => { if (!ok) void named.then((n) => { if (namesOut.get(n)?.ticket === ticket) namesOut.delete(n); }); };
  return { ticket, name: named, placed };
}

/** "12k trips within 1km" of the spot (T-412, T-1058; 1 mile in US units; a BRT station counts within the bus corridor, T-4135), from the cells behind
 * the Homes and Destinations bubbles; null until they are in. A trip with both ends inside counts
 * twice, and a spot near a zone's edge counts the viewed zone's cells only. */
export function tripsNear(tk: Tools, lng: number, lat: number): { text: string; legs: number } | null {
  askLegs();
  const L = heldLegs();
  if (!L) return null;
  // the same answer until the pointer, the unit or the legs change: tk runs on every place()
  const bus = stationKind.peek() === "bus", r = bus ? CORRIDOR_M : unitMetres(), kept = tk.nearKept;
  if (kept && kept.legs === L && kept.lng === lng && kept.lat === lat && kept.r === r) return kept.out;
  const out = sumTripsNear(tk, L, lng, lat, r, bus);
  tk.nearKept = { legs: L, lng, lat, r, out };
  return out;
}

export function sumTripsNear(_tk: Tools, L: CellLegs, lng: number, lat: number, r: number, bus = false): { text: string; legs: number } | null {
  // the radius in world metres each way, so any frame's scale is right here
  const f = getWorldFrame();
  const [x, y] = f.fromLonLat(lng, lat);
  const dLat = (r / EARTH_R) * (180 / Math.PI), dLng = dLat / Math.cos((lat * Math.PI) / 180);
  const [ex] = f.fromLonLat(lng + dLng, lat), [, ny] = f.fromLonLat(lng, lat + dLat);
  const rx = Math.abs(ex - x), ry = Math.abs(ny - y);
  let sum = 0, cells = 0;
  for (let i = 0; i < L.legs.length; i++) {
    const dx = (L.xy[i * 2] - x) / rx, dy = (L.xy[i * 2 + 1] - y) / ry;
    if (dx * dx + dy * dy <= 1) (sum += L.legs[i]), cells++;
  }
  if (!cells) return null;
  // from 50 up, two significant figures: the figure is rough by nature
  const p = 10 ** Math.max(0, Math.floor(Math.log10(Math.max(sum, 1))) - 1), r2 = Math.round(sum / p) * p;
  // under 50 the exact count; a lone trip has its own singular rows
  const exact = Math.round(sum), n = sum < 50 ? tNumber(exact) : r2 >= 10000 ? count(r2) : tNumber(r2);
  const one = sum < 50 && exact === 1;
  const text = bus ? (one ? tr("tools.nearBusOne", { distance: length(r) }) : tr("tools.nearBus", { n, distance: length(r) })) : one ? tr("tools.nearOne", { unit: unitShort() }) : tr("tools.near", { n, unit: unitShort() });
  return { text, legs: sum };
}

/** The station placed last in tk session (T-312), found by its position so a rename shows. */
export function lastPlacedName(tk: Tools): { name: string; lng: number; lat: number } | null {
  const p = tk.lastPlaced;
  if (!p) return null;
  let best: { name: string; lng: number; lat: number } | null = null, bestD = 30;
  for (const s of clickWorld()?.save.stations ?? []) {
    const d = metresBetween(p[0], p[1], s.lng, s.lat);
    if (d < bestD) (bestD = d), (best = s);
  }
  if (!best) tk.lastPlaced = null; // taken out again
  return best;
}

/** A name for a new station where the pointer is (map/stationNames.ts): the cross street, a
 * small neighbourhood, or the fallbacks, skipping names in use. */
export function nameFor(tk: Tools, px: number, py: number, at?: { lx: number; ly: number } | null): Promise<string> {
  const s = at ?? tk.snap(px, py, tk.map.unproject([px, py]));
  const [lng, lat] = toLngLat(s.lx, s.ly);
  const net = tk.pickNet;
  const track = net ? trackDirection(net, ...toLocal(lng, lat, net.anchor)) : null;
  return newStationName(tk.map, lng, lat, track, takenNames);
}

export function el(tk: Tools, i: number, cls: string): HTMLDivElement {
  let m = tk.marks[i];
  if (!m) {
    m = tk.marks[i] = document.createElement("div");
    tk.box.appendChild(m);
  }
  m.className = cls;
  m.textContent = "";
  m.style.display = "";
  return m;
}

/** A 1 px SVG in the marks layer (`placeAt` moves it) with an empty child per tag in `kids`, at
 * the back of the layer or the front. */
export function svgMark(tk: Tools, kids: string[], back: boolean): SVGSVGElement {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("width", "1");
  svg.setAttribute("height", "1");
  for (const k of kids) svg.appendChild(document.createElementNS(NS, k));
  if (back) tk.box.insertBefore(svg, tk.box.firstChild);
  else tk.box.appendChild(svg);
  return svg;
}

export function placePending(tk: Tools) {
  for (const { b, el } of tk.pendingSt) {
    const shape = ghostShape(tk, b.lx, b.ly, b.ways, b.perM, b.plat, b.side, b.tram, b.mid, b.span, b.way);
    placeAt(el, shape.x, shape.y, 0, 0, false);
    ghostPath(tk, el.firstElementChild as SVGPathElement, shape);
  }
}

/** The box of a station to place, from the same `stationShape` call as a built one (renderer.ts's
 * stationShapeAt), so the ghost, the pending mark and the station keep one width: always the full
 * box at its true length, whatever the zoom (T-311), the map's own style drawing dots below STATION_BOX_ZOOM; `span`: over
 * which tracks of a piece of 3 or more (T-4857) */
export function ghostShape(tk: Tools, lx: number, ly: number, ways: ArrayLike<number>[], perM: number, plat: number, side: number, tram: boolean, mid = false, span: PlatformSpan | null = null, way?: ArrayLike<number>) {
  const style = { ...tk.overlay.renderer.stationStyle, boxes: true };
  const halfM = plat / 2 * perM;
  const sh0 = way && way.length >= 2 * PLATFORM_POINTS ? shapeFromPoints(way, halfM) : platformShape(ways, 0, halfM);
  const { sh, half } = spanBox(sh0, perM, span);
  return stationShape(lx, ly, sh, half, (x, y) => tk.screen(x, y), style, false, side, { tram, mid, hemmed: !!span?.hemmed });
}

/** A ghost's outline, as wide as a built station's rim and inside the box's edge as that is (a stroke is
 * centred on its path, so the path is drawn half a rim in) */
export function ghostPath(tk: Tools, el: SVGPathElement, shape: StationShape) {
  const ring = tk.overlay.renderer.stationStyle.ringPx;
  el.setAttribute("d", stationPath(shape, -ring / 2));
  el.style.strokeWidth = `${ring}px`;
}

/** T-5067: when `pick` snaps or merges onto an existing station, return the point on `h.edge` aligned with that
 * station's actual middle rather than the cursor; otherwise `h` unchanged. `pickAt`: where `pick` was computed (T-5163),
 * so a reused guess pick from an earlier spot along the track does not pin the ghost back to that spot. */
export function mergeSpot(tk: Tools, h: Exclude<Snap, { kind: "free" }>, pick: number[] | undefined, pickAt?: [number, number]): Exclude<Snap, { kind: "free" }> {
  if (!pick || pick.length < STATION_PICK_HEADER + STATION_PICK_STRIDE || h.kind !== "edge") return h;
  const pts = tk.pickNet?.edgePts.get(h.edge);
  if (!pts || pts.length < 6) return h;
  if (pick[PICK_HDR.joined] >= 0 && !pick[PICK_HDR.island]) {
    const node = clickWorld()?.nodes.get(pick[PICK_HDR.joined]);
    if (node) {
      const [nlx, nly] = toLocal(node.lng, node.lat);
      const [frac] = nearestOn(pts, nlx, nly);
      const [lx, ly] = pointAlong(pts, frac);
      return { kind: "edge", edge: h.edge, lx, ly };
    }
  }
  // beside_level snapping to a built station (pick[0] === -1): read the snapped middle from the first picked track
  const ox = pickAt ? pickAt[0] : h.lx, oy = pickAt ? pickAt[1] : h.ly;
  for (let k = STATION_PICK_HEADER; k + STATION_PICK_STRIDE - 1 < pick.length; k += STATION_PICK_STRIDE) {
    if (pick[k + PICK_COL.state] === 1) {
      const [frac] = nearestOn(pts, (pick[k + PICK_COL.x0] + pick[k + PICK_COL.x1]) / 2, (pick[k + PICK_COL.y0] + pick[k + PICK_COL.y1]) / 2);
      const [lx, ly] = pointAlong(pts, frac);
      if (Math.hypot(lx - ox, ly - oy) > 0.5 * kAtY(oy)) return { kind: "edge", edge: h.edge, lx, ly };
      break;
    }
  }
  return h;
}

/** T-5067: when merging onto an existing anchor on the same edge (`join_op` keeps its platform length), use that
 * station's length for the ghost box. */
function mergePlat(h: Exclude<Snap, { kind: "free" }>, pick: number[] | undefined, fallback: number): number {
  if (!pick || pick[PICK_HDR.joined] < 0 || h.kind !== "edge") return fallback;
  const node = clickWorld()?.nodes.get(pick[PICK_HDR.joined]);
  return node && node.anchor === h.edge && node.platform > 0 ? node.platform : fallback;
}

export function stationGhost(tk: Tools, h: Exclude<Snap,{kind:"free"}>) {
  const v=tk.verdict(), here=v?.spot===h, pick=here ? v.pick : undefined, way=here ? v.way : undefined;
  const at=v?.ok && here ? mergeSpot(tk, h, pick, v.pickAt) : h;
  const b=boxParts(tk, at);
  tk.lastBoxAt=b?h:null;
  if (!b) return;
  const plat=v?.ok && here ? mergePlat(h, pick, tk.platFor(h)) : tk.platFor(h);
  const { runs, offs, faces, each } = pickSpans(tk, at, pick);
  const span=runs.length ? runs[0].span : null;
  const shape=boxGhost(tk, at.lx,at.ly,b.ways,b.perM,v?.ok===false,plat,b.double,b.outside,false,span,way);
  const multi = runs.length > 1 || (runs.length === 1 && runs[0].have);
  if (multi) {
    if (tk.lastBox) tk.lastBox.spans = runs.map((r) => r.span);
    mergeBoxes(tk, at, b, runs, shape, plat, way);
  }
  ghostPlatforms(tk, at, b, runs, offs, faces, each, multi, shape, plat, way);
  const halfM = plat / 2 * b.perM;
  const baseSh = way && way.length >= 2 * PLATFORM_POINTS ? shapeFromPoints(way, halfM) : platformShape(b.ways, 0, halfM);
  pickPreview(tk, pick, shape, at, baseSh);
}

type PickRun = { span: PlatformSpan; have: boolean; lo: number; hi: number };

/** T-4857, T-5063, T-5069, T-5253: ghost box span(s) and per-track faces across a piece of 3+ tracks, spread/wide
 * tracks, across pieces, subset picks (e.g. 1 of 2 tracks), or merges: one plain-rectangle box per contiguous run of
 * picked tracks, leaving uncovered tracks bare; empty runs on full plain 1/2-track non-merge pieces. */
function pickSpans(tk: Tools, h: Exclude<Snap, { kind: "free" }>, pick: number[] | undefined): { runs: PickRun[]; offs: number[]; faces: number[]; each: boolean } {
  if (!pick || h.kind !== "edge") return { runs: [], offs: [], faces: [], each: false };
  const cw = clickWorld(), e = cw ? edgeOf(cw, h.edge) : undefined;
  if (!e) return { runs: [], offs: [], faces: [], each: false };
  const offs: number[] = [], states: number[] = [], faces: number[] = [], slots: number[] = [];
  let hasNew = false, hasHave = false;
  for (let i = 0, k = STATION_PICK_HEADER; k + STATION_PICK_STRIDE - 1 < pick.length; i++, k += STATION_PICK_STRIDE) {
    const st = pick[k + PICK_COL.state];
    offs.push(pick[k + PICK_COL.off]);
    states.push(st);
    faces.push(Math.round(pick[k + PICK_COL.face]));
    if (st > 0) slots.push(i);
    if (st === 1) hasNew = true;
    else if (st === 2) hasHave = true;
  }
  if (!slots.length) return { runs: [], offs: [], faces: [], each: false };
  const frac = anchorAt(e, tk.pickNet?.edgePts.get(h.edge), h.lx, h.ly);
  const curOffs = slotOffsets(e, frac);
  // T-4827: more rows than the piece has tracks (across pieces beside it); T-4991: platforms would push tracks apart
  const across = pick[PICK_HDR.count] > e.tracks;
  const apart = pick[PICK_HDR.count] === e.tracks && curOffs.some((o, i) => Math.abs(o - offs[i]) > 0.01);
  const spread = apart || (!!e.spread?.length && slotOffsets(e).some((o, i) => Math.abs(o - curOffs[i]) > 0.01));
  const wide = isWideNarrowEdge(e);
  const subset = slots.length < offs.length;
  // T-5126, T-5253: plain 1-track and unspread, unshifted full 2-track non-merge pieces use the standard full box
  if (e.tracks < 3 && !across && !spread && !wide && !subset && !(hasNew && hasHave)) {
    return { runs: [], offs: curOffs, faces, each: false };
  }
  const useOffs = across || apart ? offs : curOffs;
  const runs: PickRun[] = [];
  if (!hasNew || !hasHave) {
    let start = slots[0], prev = slots[0];
    for (let i = 1; i < slots.length; i++) {
      const s = slots[i];
      if (s === prev) continue;
      if (s !== prev + 1) {
        runs.push({ span: spanForRun(useOffs, start, prev), have: !hasNew, lo: start, hi: prev });
        start = s;
      }
      prev = s;
    }
    runs.push({ span: spanForRun(useOffs, start, prev), have: !hasNew, lo: start, hi: prev });
    return { runs, offs: useOffs, faces, each: true };
  }
  for (let a = 0; a < states.length; ) {
    const st = states[a];
    if (st !== 1 && st !== 2) { a++; continue; }
    let b = a;
    while (b + 1 < states.length && states[b + 1] === st) b++;
    runs.push({ span: spanForRun(useOffs, a, b), have: st === 2, lo: a, hi: b });
    a = b + 1;
  }
  return { runs, offs: useOffs, faces, each: true };
}

/** T-5069, T-5063: replace the single ghost box with per-run boxes (blue for new platforms, lighter blue for existing
 * merged ones) when `pickSpans` yields multiple runs or a merge box. */
function mergeBoxes(tk: Tools, h: Exclude<Snap, { kind: "free" }>, b: NonNullable<ReturnType<typeof boxParts>>, runs: PickRun[], shape: StationShape, plat = tk.platFor(tk.stationSpot()), way?: ArrayLike<number>) {
  if (!runs.length || !tk.ghost) return;
  const NS = "http://www.w3.org/2000/svg";
  const main = Array.from(tk.ghost.children).find((c) => c.tagName === "path") as SVGPathElement | undefined;
  if (main) main.style.display = "none";
  let g = tk.ghost.querySelector("g.merge-boxes") as SVGGElement | null;
  if (!g) {
    g = document.createElementNS(NS, "g");
    g.setAttribute("class", "merge-boxes");
    const gp = tk.ghost.querySelector("g.ghost-platforms") ?? tk.ghost.querySelector("g.pick-preview");
    if (gp) tk.ghost.insertBefore(g, gp);
    else tk.ghost.appendChild(g);
  }
  g.style.display = "";
  const tram = stationOnTram.peek();
  const kids: SVGElement[] = [];
  for (const { span, have } of runs) {
    const rs = ghostShape(tk, h.lx, h.ly, b.ways, b.perM, plat, 0, tram, false, span, way);
    const p = document.createElementNS(NS, "path");
    ghostPath(tk, p, rs);
    p.setAttribute("transform", `translate(${rs.x - shape.x},${rs.y - shape.y})`);
    if (have) p.setAttribute("class", "box-have");
    kids.push(p);
  }
  g.replaceChildren(...kids);
}

/** T-5253: faint gray platform strips inside the station ghost box(es), driven by the sim's laid faces (`pick`) and
 * matching `networkStations.ts` + `PLATFORM_VS` (T-5092) so ghosts show exact side/island placement. */
function ghostPlatforms(tk: Tools, h: Exclude<Snap, { kind: "free" }>, b: NonNullable<ReturnType<typeof boxParts>>, runs: PickRun[], offs: number[], faces: number[], each: boolean, multi: boolean, shape: StationShape, plat: number, way?: ArrayLike<number>) {
  const NS = "http://www.w3.org/2000/svg";
  let g = tk.ghost?.querySelector("g.ghost-platforms") as SVGGElement | null;
  if (!faces.length || !tk.ghost) {
    if (g) g.style.display = "none";
    return;
  }
  if (!g) {
    g = document.createElementNS(NS, "g");
    g.setAttribute("class", "ghost-platforms");
    const pv = tk.ghost.querySelector("g.pick-preview");
    if (pv) tk.ghost.insertBefore(g, pv);
    else tk.ghost.appendChild(g);
  }
  g.style.display = "";
  const halfM = plat / 2 * b.perM;
  const baseSh = way && way.length >= 2 * PLATFORM_POINTS ? shapeFromPoints(way, halfM) : platformShape(b.ways, 0, halfM);
  const [cx, cy] = tk.screen(h.lx + baseSh.mx, h.ly + baseSh.my);
  const [ex, ey] = tk.screen(h.lx + baseSh.mx + baseSh.ax, h.ly + baseSh.my + baseSh.ay);
  const pxPerM = plat > 0 ? Math.hypot(ex - cx, ey - cy) / (plat / 2) : 0;
  const st = tk.overlay.renderer.stationStyle;
  const ring = st.ringPx, rimGap = ring * 0.75, gap = 0.5, endInset = ring + 2.5;
  const singleH = Math.min(st.trackHalfPx ?? (0.5 * Math.min(st.linePx, 3)), 1.0);
  const dblOut = st.doubleOuterPx ?? singleH;
  const tram = stationOnTram.peek();
  const faceOf = (sl: number) => {
    const f = faces[sl] ?? 0;
    if (faces.length === 1 && f === 0) {
      const out = b.outside?.(baseSh) ?? 0;
      return out < 0 ? 1 : out > 0 ? 2 : 0;
    }
    return f;
  };
  const boxes: { span: PlatformSpan | null; lo: number; hi: number }[] = runs.length ? runs : [{ span: null, lo: 0, hi: faces.length - 1 }];
  const kids: SVGElement[] = [];
  for (const box of boxes) {
    const rs = multi && box.span ? ghostShape(tk, h.lx, h.ly, b.ways, b.perM, plat, 0, tram, false, box.span, way) : shape;
    const hw = rs.halfWidth;
    const boxOff = box.span ? box.span.off : 0;
    const yAt = (sl: number) => -(offs[sl] - boxOff) * pxPerM;
    const strips: [number, number][] = [];
    if (faceOf(box.lo) & 1) {
      if (each) strips.push([-hw + rimGap, yAt(box.lo) - singleH - gap]);
      else strips.push([-hw + rimGap, -(faces.length === 1 ? singleH : dblOut) - gap]);
    }
    for (let i = box.lo + 1; i <= box.hi; i++) {
      const hasA = (faceOf(i - 1) & 2) !== 0, hasB = (faceOf(i) & 1) !== 0;
      if (!hasA && !hasB) continue;
      const yA = yAt(i - 1) + singleH + gap, yB = yAt(i) - singleH - gap;
      if (hasA && hasB) strips.push([Math.max(yA, -hw + rimGap), Math.min(yB, hw - rimGap)]);
      else if (hasA) strips.push([Math.max(yA, -hw + rimGap), Math.min(yA + 0.55 * Math.max(0, yB - yA), hw - rimGap)]);
      else strips.push([Math.max(yB - 0.55 * Math.max(0, yB - yA), -hw + rimGap), Math.min(yB, hw - rimGap)]);
    }
    if (faceOf(box.hi) & 2) {
      if (each) strips.push([yAt(box.hi) + singleH + gap, hw - rimGap]);
      else strips.push([(faces.length === 1 ? singleH : dblOut) + gap, hw - rimGap]);
    }
    const dx = rs.x - shape.x, dy = rs.y - shape.y;
    for (const [y0, y1] of strips) {
      if (y1 - y0 < 0.75) continue;
      const d = platformStripPath(rs, y0, y1, endInset);
      if (!d) continue;
      const p = document.createElementNS(NS, "path");
      p.setAttribute("d", d);
      if (dx || dy) p.setAttribute("transform", `translate(${dx},${dy})`);
      kids.push(p);
    }
  }
  g.replaceChildren(...kids);
}

/** T-3963, T-5126: the station's preview under its ghost: each track of the piece along the platform at its actual drawn
 * position (following curves, with no screen-space expansion), highlighted if it gets a platform, each with a chevron its way */
function pickPreview(tk: Tools, pick: number[] | undefined, at: { x: number; y: number }, spot: { lx: number; ly: number }, sh: PlatformShape) {
  // (the group stays hidden where the ghost is redrawn without a pick: `boxGhost` hides it)
  const NS="http://www.w3.org/2000/svg";
  let g=tk.ghost?.querySelector("g.pick-preview") as SVGGElement|null;
  if (!pick || pick.length<STATION_PICK_HEADER+STATION_PICK_STRIDE || !tk.ghost) { if (g) g.style.display="none"; return; }
  if (!g) g=tk.ghost.appendChild(document.createElementNS(NS,"g")), g.setAttribute("class","pick-preview");
  g.style.display="";
  const kids:SVGElement[]=[];
  const q=platformPoints(sh), P=PLATFORM_POINTS, m1=(P-1)*2, m0=m1-2;
  const ax0=spot.lx+q[0], ay0=spot.ly+q[1], dx0=q[2]-q[0], dy0=q[3]-q[1], l0=Math.hypot(dx0,dy0)||1, t0x=dx0/l0, t0y=dy0/l0;
  const ax1=spot.lx+q[m1], ay1=spot.ly+q[m1+1], dx1=q[m1]-q[m0], dy1=q[m1+1]-q[m0+1], l1=Math.hypot(dx1,dy1)||1, t1x=dx1/l1, t1y=dy1/l1;
  const midIdx=P>>1, c=3.5;
  for (let k=STATION_PICK_HEADER;k+STATION_PICK_STRIDE-1<pick.length;k+=STATION_PICK_STRIDE) {
    const way=pick[k+PICK_COL.way], st=pick[k+PICK_COL.state];
    // signed offset left of a->b in local units from the sim's current drawn endpoints (matches shiftedPlatform)
    const o0=(pick[k+PICK_COL.x0]-ax0)*t0y-(pick[k+PICK_COL.y0]-ay0)*t0x, o1=(pick[k+PICK_COL.x1]-ax1)*t1y-(pick[k+PICK_COL.y1]-ay1)*t1x;
    const curLoc=(o0+o1)/2;
    const line=Math.abs(curLoc)>1e-9 ? platformPoints(shiftedPlatform(sh, curLoc)) : q;
    const sp: [number, number][]=[];
    for (let j=0;j<P;j++) {
      const [px,py]=tk.screen(spot.lx+line[j*2], spot.ly+line[j*2+1]);
      sp.push([px-at.x, py-at.y]);
    }
    let d=`M${sp[0][0].toFixed(1)},${sp[0][1].toFixed(1)}`;
    for (let j=1;j<P;j++) d+=`L${sp[j][0].toFixed(1)},${sp[j][1].toFixed(1)}`;
    const [mx,my]=sp[midIdx], ux0=sp[midIdx+1][0]-sp[midIdx-1][0], uy0=sp[midIdx+1][1]-sp[midIdx-1][1], l=Math.hypot(ux0,uy0)||1;
    const ux=ux0/l, uy=uy0/l;
    // a chevron pointing the way trains run (1: from the first end to the second)
    for (const s of way===3?[1,-1]:way===2?[-1]:[1]) {
      const tx=mx+ux*s*c, ty=my+uy*s*c;
      d+=`M${(tx-ux*s*c*2-uy*c).toFixed(1)},${(ty-uy*s*c*2+ux*c).toFixed(1)}L${tx.toFixed(1)},${ty.toFixed(1)}L${(tx-ux*s*c*2+uy*c).toFixed(1)},${(ty-uy*s*c*2-ux*c).toFixed(1)}`;
    }
    const p=document.createElementNS(NS,"path");
    p.setAttribute("d",d);
    p.setAttribute("class",st===1?"pv-on":st===2?"pv-have":"pv-off");
    kids.push(p);
  }
  g.replaceChildren(...kids);
}

/** T-3963: the tag's words for what the preview can't show: the station a platform placed here joins, and the way
 * a single platform's trains run on double track or more */
export function pickWords(tk: Tools): string[] {
  const v=tk.verdict(), pick=v?.ok?v.pick:undefined, w=clickWorld();
  if (!pick || !w) return [];
  const out:string[]=[];
  if (pick[PICK_HDR.joined]>=0) {
    const st=w.save.stations.find((s)=>s.num===pick[PICK_HDR.joined]);
    const name=st?stationNames(w).get(st.id):undefined;
    if (name) out.push(pick[PICK_HDR.island] ? tr("tools.joinsIsland",{name}) : tr("tools.addsPlatform",{station:name}));
  }
  const on:number[]=[];
  for (let k=STATION_PICK_HEADER;k+STATION_PICK_STRIDE-1<pick.length;k+=STATION_PICK_STRIDE) if (pick[k+PICK_COL.state]===1) on.push(k);
  if (stationTemplate.peek()==="single" && pick[PICK_HDR.count]>=2 && on.length===1 && (pick[on[0]+PICK_COL.way]===1 || pick[on[0]+PICK_COL.way]===2)) {
    const k=on[0], [lng0,lat0]=toLngLat(pick[k+PICK_COL.x0],pick[k+PICK_COL.y0]), [lng1,lat1]=toLngLat(pick[k+PICK_COL.x1],pick[k+PICK_COL.y1]);
    const s=pick[k+PICK_COL.way]===1?1:-1, h=Math.atan2(s*(lat1-lat0),s*(lng1-lng0)*Math.cos(lat0*Math.PI/180));
    out.push(tr("tools.trainsOnly",{bound:compass(h)}));
  }
  return out;
}

/** T-4214 stage E: the station the tools' map holds at spot `p` (a station edit there patched in), boxed as its ghost was but
 * on its own node, platform and one-track side; null where the map does not hold one yet */
export function placedBox(tk: Tools, p: Exclude<Snap,{kind:"free"}>): StationBox | null {
  const w=clickWorld();
  if (!w) return null;
  let node=p.kind==="node"?w.nodes.get(p.node):undefined;
  if (p.kind==="edge") {
    // (placed where the spot lies along the track, a station node new to the edge)
    let best=PLACED_NEAR_M*kAtY(p.ly);
    for (const n of nodesNear(w,p.lx,p.ly,best,"pick") ?? []) {
      if (!(n.platform>0)) continue;
      const [x,y]=toLocal(n.lng,n.lat), d=Math.hypot(x-p.lx,y-p.ly);
      if (d<best) [best,node]=[d,n];
    }
  }
  if (!node || !(node.platform>0) || node.bus || node.port) return null;
  const [lx,ly]=toLocal(node.lng,node.lat);
  const b=boxParts(tk,{kind:"node",node:node.id,lx,ly});
  if (!b) return null;
  // the node as its track's end lays it, as network.ts places a station (exact)
  const at=b.ways[0], x=at&&at.length>=2?at[0]:lx, y=at&&at.length>=2?at[1]:ly;
  const st=w.save.stations.find((s)=>s.num===node!.id);
  const way=node.anchor!==undefined&&st?.line&&st.line.length===2*PLATFORM_POINTS?worldLineToLocal(st.line,st.x,st.y,x,y,(wx,wy)=>toLocal(...packToLngLat(wx,wy))):undefined;
  const halfM=node.platform/2*b.perM;
  const sh=way?shapeFromPoints(way,halfM):node.anchor!==undefined?{mx:0,my:0,ax:Math.cos(st?.heading??0)*halfM,ay:-Math.sin(st?.heading??0)*halfM,phi:0}:platformShape(b.ways,0,halfM);
  // (T-4857, T-5063, T-5429: one box per contiguous run of tracks on pieces of 3 or more / spread / wide, as the map spans it)
  const slotPiece=node.anchor??node.slotsOn;
  const ae=slotPiece!==undefined?w.edges.find((e)=>e.id===slotPiece):undefined;
  const spans=stationSpans(ae,slotPiece!==undefined?tk.pickNet?.edgePts.get(slotPiece):undefined,node.slots,lx,ly,false,node.anchor===undefined?{node:node.id,first:b.ways[0]}:undefined);
  const one=!spans.length && st?.one===1 && st.oneHeading!==undefined ? oneSideAlong(st.oneHeading,rightHand.peek()===false,sh.ax,sh.ay) : 0;
  const side=one||b.outside?.(sh)||0;
  return {lx:x,ly:y,ways:b.ways,perM:b.perM,plat:node.platform,side,tram:!!node.kind||!!node.brtStation,mid:!one&&side!==0,...(spans.length?{spans}:{}),...(way?{way}:{})};
}

/** How far from its spot a station placed on an edge may be found on the tools' map, m */
const PLACED_NEAR_M = 5;

/** What a station's box at spot `h` is laid along on the tools' map: the track either way from it, whether it is double,
 * and its outside side on single track; null where the map has no track there */
function boxParts(tk: Tools, h: Exclude<Snap,{kind:"free"}>): { ways: ArrayLike<number>[]; perM: number; double: boolean; outside: ((sh: PlatformShape) => number) | null } | null {
  const n=tk.pickNet,w=clickWorld();
  if (!n || !w) return null;
  // T-4671: a station inside a piece has no track end at it; the piece it stands in is its one track
  const anchor=h.kind==="node"?w.nodes.get(h.node)?.anchor:undefined;
  const candidates=h.kind==="edge"?[h.edge]:anchor!==undefined&&n.edgePts.has(anchor)?[anchor]:w.edges.filter(e=>e.a===h.node||e.b===h.node).map(e=>e.id);
  if (candidates.length>1) {
    const usage=new Map<number,Set<number>>();
    for (let i=0;i<n.lines.count;i++) {
      const edge=n.lines.edge[i];
      if (!candidates.includes(edge)) continue;
      if (!usage.has(edge)) usage.set(edge,new Set());
      usage.get(edge)!.add(n.lines.colour[i]);
    }
    candidates.sort((a,b)=>(usage.get(b)?.size??0)-(usage.get(a)?.size??0)||a-b);
  }
  const edge=candidates[0];
  const [,lat]=toLngLat(h.lx,h.ly);
  const perM=1/Math.cos(lat*Math.PI/180);
  // the track either way from the point, as network.ts lays out a built station's platform
  const pts=n.edgePts.get(edge);
  const ways:ArrayLike<number>[]=h.kind==="edge"
    ? pts ? waysFrom(pts,h.lx,h.ly) : []
    : anchor!==undefined&&candidates[0]===anchor ? []
    : candidates.map((id)=>{ const e=edgeOf(w,id), p=n.edgePts.get(id); return !e||!p?new Float32Array(0):e.a===h.node?p:reversed(p); });
  // on quad track the pair clicked only (T-1687); T-3332: a one-track station's half on double track
  const double=candidates.some((id)=>edgeOf(w,id)?.tracks===2);
  // network.ts's `single`: every track under the platform is single
  const ends=candidates.map((id)=>edgeOf(w,id));
  // a snap made before an undo can name track the undo took away: no ghost until the next snap
  if (!ends.length||!ends.every((e):e is TrackEdge=>!!e)) return null;
  const single=!double&&ends.every((e)=>e.tracks===1);
  const outside=single?(sh:PlatformShape)=>outsideSide(tk, h,ends,ways,sh):null;
  return {ways,perM,double,outside};
}

/** The side of its platform a station on one-way single track (or single track joining double) draws its one bar, from the same `stationOutside` a
 * built one uses. Part way along an edge the new station's node is -1, with the edge's two halves either side. */
export function outsideSide(tk: Tools, h: Exclude<Snap,{kind:"free"}>, ends: TrackEdge[], ways: ArrayLike<number>[], sh: PlatformShape): number {
  const clock=(e: TrackEdge, over: Partial<ClockEdge> = {}) => ({ ...e, off: !!e.off, hsr: !!e.hsr, kind: e.kind ?? 0, oneWay: e.oneWay ?? 0, join: e.join ?? 0, ...over }) as unknown as ClockEdge;
  let node: number, at: ClockEdge[], way: (n: number, id: number) => ArrayLike<number>, platformEdge: ClockEdge;
  // (an anchor's one way out goes towards the piece's a end, along -sh.axis, as networkStations.ts has it)
  const anchored=h.kind==="node"&&clickWorld()?.nodes.get(h.node)?.anchor!==undefined;
  if (h.kind==="node") {
    node=h.node;
    at=ends.map((e)=>clock(e));
    way=anchored?(_n,_id)=>[0,0,0,-sh.ax,-sh.ay,0]:(_n,id)=>ways[ends.findIndex((e)=>e.id===id)] ?? new Float32Array(0);
    platformEdge=at[0];
  } else {
    const e=ends[0], half=e.lengthM/2;
    const toB=clock(e,{ id: -1, a: -1, join: (e.join ?? 0) >> 2 << 2, lengthM: half });
    const toA=clock(e,{ id: -2, b: -1, join: (e.join ?? 0) & 3, lengthM: half });
    node=-1; at=[toB,toA];
    way=(_n,id)=>id===-1?ways[0]:ways[1];
    platformEdge=toB;
  }
  // two-way single track splits through the station, a full box (network.ts `split`): no bar
  if (!anchored&&at.some((e)=>splitsAt(e, e.a===node?0:1, { platform: 1, one: 0 } as unknown as ClockNode))) return 0;
  const others=(n: number): readonly ClockEdge[] => {
    if (n===node) return at;
    const w=clickWorld();
    return (w?.edges ?? []).filter((e)=>(e.a===n||e.b===n)&&!(h.kind==="edge"&&e.id===h.edge)).map((e)=>clock(e));
  };
  return stationOutside(node, platformEdge, others, (n,id)=>{
    if (n===node) return way(n,id);
    const e=clickWorld()?.edges.find((x)=>x.id===id), p=tk.pickNet?.edgePts.get(id);
    return !e||!p?new Float32Array(0):e.a===n?p:reversed(p);
  }, sh.ax, sh.ay, rightHand.peek()===false);
}

/** The plain-rectangle platform ghost at (lx, ly) along `ways` (the track from the spot each way);
 * `span`: over which tracks of a piece of 3 or more / subset / spread (T-4857, T-5253). */
export function boxGhost(tk: Tools, lx: number, ly: number, ways: ArrayLike<number>[], perM: number, bad: boolean, plat = tk.platFor(tk.stationSpot()), _double = false, _outside: ((sh: PlatformShape) => number) | null = null, tramLook = false, span: PlatformSpan | null = null, way?: ArrayLike<number>) {
  const tram=tramLook||stationOnTram.peek();
  tk.lastBox={lx,ly,ways,perM,plat,side:0,tram,mid:false,span,...(way?{way}:{})};
  const shape=ghostShape(tk, lx,ly,ways,perM,plat,0,tram,false,span,way);
  tk.ghost ??= svgMark(tk, ["path"], false);
  tk.ring.style.display="none";
  tk.ghost.style.display="";
  tk.ghost.setAttribute("class",`station-ghost ${bad?"bad":"ok"}`);
  placeAt(tk.ghost,shape.x,shape.y,0,0,false);
  // (T-3963, T-5253: faint platforms and track preview groups sit above the box)
  const kids=Array.from(tk.ghost.children).filter((c)=>c.tagName==="path");
  (kids[0] as SVGPathElement).style.display="";
  ghostPath(tk, kids[0] as SVGPathElement,shape);
  tk.ghost.querySelector("g.merge-boxes")?.setAttribute("style","display:none");
  tk.ghost.querySelector("g.ghost-platforms")?.setAttribute("style","display:none");
  tk.ghost.querySelector("g.pick-preview")?.setAttribute("style","display:none");
  return shape;
}

export function stationRings(tk: Tools, h: Snap) {
  // T-4135: a BRT station has one ring, at the bus corridor's width
  const bus = stationKind.peek() === "bus", step = stationOnTram.peek() ? 0.5 : 1;
  if (!tk.rings) {
    tk.rings=svgMark(tk, ["circle","text","circle","text"],true);
    tk.rings.setAttribute("class","station-rings");
  }
  const unit=circleOnScreen([h.lx,h.ly,bus?CORRIDOR_M:unitMetres()],(x,y)=>tk.screen(x,y),toLngLat,toLocal);
  if (!unit) return;
  const {x:cx,y:cy,r:km1}=unit;
  tk.rings.style.display="";
  placeAt(tk.rings,cx,cy,0,0,false);
  const kids=tk.rings.children;
  for (let i=0;i<2;i++) {
    const r=km1*(bus?1:step*(i+1)), c=kids[i*2], t=kids[i*2+1];
    (c as SVGElement).style.display=(t as SVGElement).style.display=bus&&i?"none":"";
    c.setAttribute("r",String(r));
    t.setAttribute("y",String(-r-3));
    t.textContent=bus?length(CORRIDOR_M):`${tNumber(step*(i+1))} ${unitShort()}`;
  }
}

/** Signed lateral offset (ground m, quantized to 1 m) of the pointer from `s`: invariant while sliding along a track,
 * changes immediately when moving laterally across tracks in a bundle (T-5163). */
function lateralKey(tk: Tools, s: Spot): string {
  const p = tk.pointer;
  if (!p) return "";
  const [px, py] = toLocal(p.lng, p.lat);
  const k = kAtY(s.ly) || 1;
  if (s.kind === "node") return `${Math.round((px - s.lx) / (2 * k))},${Math.round((py - s.ly) / (2 * k))}`;
  const pts = tk.pickNet?.edgePts.get(s.edge);
  if (!pts || pts.length < 6) return tk.pickKey();
  let best = Infinity, btx = 1, bty = 0;
  for (let i = 0; i + 5 < pts.length; i += 3) {
    const x0 = pts[i], y0 = pts[i + 1], dx = pts[i + 3] - x0, dy = pts[i + 4] - y0, l2 = dx * dx + dy * dy;
    if (!l2) continue;
    const t = Math.max(0, Math.min(1, ((s.lx - x0) * dx + (s.ly - y0) * dy) / l2));
    const d = (x0 + t * dx - s.lx) ** 2 + (y0 + t * dy - s.ly) ** 2;
    if (d < best) { best = d; const l = Math.sqrt(l2); btx = dx / l; bty = dy / l; }
  }
  const leftM = (-bty * (px - s.lx) + btx * (py - s.ly)) / k;
  return String(Math.round(leftM));
}

/** What the ghost reads for the pointer's spots: the worker's answers kept by track (`tried`, per scope) and the
 * layout. */
function ghostReads(tk: Tools, h: Spot, w: NonNullable<ReturnType<typeof clickWorld>>, n: NonNullable<Tools["pickNet"]>) {
  const spots=tk.alts.length?tk.alts:[h];
  const platform=tk.platFor(h), lay=layout(tk, w);
  const id=(s:Spot)=>s.kind==="node"?`n${s.node}`:`e${s.edge}`;
  const scope=`${platform}:${w.version}:${tk.noSnap}:${tk.pickScope()}`;
  if (tk.tried.scope!==scope) tk.tried={scope,at:new Map()};
  const tried=tk.tried.at;
  const distPx=(r:{lx:number;ly:number},s:Spot)=>{
    const [ax,ay]=tk.screen(r.lx,r.ly), [bx,by]=tk.screen(s.lx,s.ly);
    return Math.hypot(ax-bx,ay-by);
  };
  // the worker's answer for this track from a spot within KNOWN_PX of this one: a refusal the
  // layout cannot explain stands for this spot; a spot taken there still has the layout checked
  const answerAt=(s:Spot)=>{
    const r=tried.get(id(s));
    return r && distPx(r,s)<=KNOWN_PX ? r : undefined;
  };
  // T-5163, T-5253: keep a non-joined `pick` (accepted or refused) further along the same track & lateral lane (`PICK_KEEP_PX`)
  // so sliding fast along a bundle or into a refused zone never drops its hovered shape or track highlights between worker replies
  const pickEntryAt=(s:Spot)=>{
    const r=tried.get(id(s));
    if (!r || !r.pick) return undefined;
    const d=distPx(r,s);
    if (d<=KNOWN_PX) return r;
    const joined=r.pick.length>=STATION_PICK_HEADER && r.pick[PICK_HDR.joined]>=0;
    return !joined && d<=PICK_KEEP_PX && r.pk===lateralKey(tk,s) ? r : undefined;
  };
  // (T-3963, T-4849, T-5163: an answer stands for the lateral lane it was asked on; sliding along a refused track
  // keeps hitting `known`, while moving laterally across tracks immediately re-checks)
  const known=(s:Spot)=>{ const r=answerAt(s); return r && r.pk===lateralKey(tk,s) ? r.issues : undefined; };
  const likely=(s:Spot)=>answerAt(s)?.issues;
  const cand=(s:Spot):Candidate=>s.kind==="node"?{kind:"node",node:s.node}:{kind:"edge",edge:s.edge,frac:fractionAlong(n.edgePts.get(s.edge)??[],s.lx,s.ly)};
  const roomOf=(s:Spot)=>roomSnap(tk, s);
  return {spots,platform,lay,id,tried,answerAt,pickEntryAt,known,likely,cand,roomOf};
}

/** The ghost's guess for the pointer's spots under `key`, from the answers kept and the layout. */
function guessFor(tk: Tools, key: string, r: ReturnType<typeof ghostReads>): Verdict {
  const {spots,platform,lay,id,pickEntryAt,likely,cand,roomOf}=r;
  const g=likelyFirst(spots,(s)=>likely(s)||layoutIssues(cand(s),platform,lay),roomOf);
  const was=tk.shown, h=tk.hover;
  const nearShown = (maxPx: number) => {
    const at = was?.spot;
    if (!at || !h) return false;
    const [ax, ay] = tk.screen(at.lx, at.ly), [bx, by] = tk.screen(h.lx, h.ly);
    return Math.hypot(ax - bx, ay - by) <= maxPx;
  };
  const target=g.spot??spots[0];
  const pe=target?pickEntryAt(target):undefined;
  const keepWas=!pe && was?.pick && was.spot && target && id(was.spot)===id(target) && nearShown(PICK_KEEP_PX);
  const way=pe?.way??(keepWas?was!.way:undefined);
  const guess:Verdict={key,spot:target,ok:!!g.spot,why:g.spot?"":describeIssues(g.issues,undefined,undefined,true)||tr("tools.cannotPlace"),pick:pe?.pick??(keepWas?was!.pick:undefined),pickAt:pe?[pe.lx,pe.ly]:(keepWas?was!.pickAt:undefined),...(way?{way}:{})};
  if (spots.length<HOLD_AT || (g.spot?likely(g.spot)===null:spots.every((s)=>likely(s)))) {
    // Keep a prior refusal red while sliding along an unconfirmed spot so the ghost does not flicker blue-red between worker replies.
    if (guess.ok && g.spot && likely(g.spot)===undefined && was && !was.ok && nearShown(PICK_KEEP_PX)) {
      return {...guess,ok:false,why:was.why,held:true};
    }
    return guess;
  }
  // a bundle of tracks where the worker has not yet confirmed the guess: there it is often
  // refused for what the page cannot see, so the ghost stays as it was until the answer (if it
  // was by the pointer; else none)
  return nearShown(SNAP_EDGE_PX)&&was ? {...was,key,held:true} : {key,spot:null,ok:true,why:"",held:true};
}

export function checkGhost(tk: Tools) {
  const h=tk.hover, w=clickWorld(), n=tk.pickNet;
  if (!h || h.kind==="free" || !w || !n) return;
  const key=tk.altsKey(h);
  if (key===tk.guess?.key) return;
  const r=ghostReads(tk, h, w, n), {spots,platform,id,tried,known,cand,roomOf,lay}=r;
  const guess=guessFor(tk, key, r);
  tk.guess=guess;
  const one=tk.pickAt();
  const atOf=(s:Spot)=>s.kind==="node"?{kind:"node" as const,node:s.node,...one}:{kind:"edge" as const,edge:s.edge,...tk.pack(s.lx,s.ly),...one};
  const picks=new Map<string,{pick?:number[];way?:Float32Array;lx:number;ly:number}>();
  // a track the worker refused a few px away, on the same lateral lane, is not asked again, so while the
  // pointer moves each new spot's answer gets further down the list
  const trial=(s:Spot)=>{
    const k=known(s);
    if (k) return Promise.resolve(k);
    const pk=lateralKey(tk, s);
    return new Promise<string[]|null>((res)=>tk.client.checkStation(atOf(s),platform,(ok,issues,_cost,pick,way)=>{
      if (pick || way) picks.set(id(s),{pick,way,lx:s.lx,ly:s.ly});
      // refusals the layout explains depend on the spot; the layout finds those itself, and a split
      // refused where the layout finds no room is by a node, not on a ramp (T-1870)
      const byNode=issues.includes("SplitPoint") && layoutIssues(cand(s),platform,lay).length>0;
      if (ok || !issues.every((i)=>LAYOUT_ISSUES.has(i) || (i==="SplitPoint" && byNode))) tried.set(id(s),{issues:ok?null:issues,lx:s.lx,ly:s.ly,pick,way,pk});
      else tried.delete(id(s));
      res(ok?null:issues);
    }));
  };
  void firstAccepted(spots,trial,roomOf,()=>key!==tk.guess?.key).then(({spot,issues})=>{
    // T-4870, T-5163: even when a newer pointer move arrived while the worker was running, the callback has updated
    // `tried` — refresh the active guess immediately so the ghost snaps and highlights tracks while sliding
    if (key!==tk.guess?.key) return void refreshGuess(tk);
    const why=spot?"":describeIssues(issues,undefined,undefined,true)||tr("tools.cannotPlace");
    const ansSpot=spot??(guess.held?spots[0]:guess.spot);
    const entry=ansSpot?(picks.get(id(ansSpot))??tried.get(id(ansSpot))):undefined;
    tk.answer={key,spot:ansSpot,ok:!!spot,why,pick:entry?.pick,pickAt:entry?[entry.lx,entry.ly]:undefined,...(entry?.way?{way:entry.way}:{})};
    if (tool.peek()==="station" && (tk.answer.ok!==guess.ok || tk.answer.why!==guess.why || tk.answer.spot!==guess.spot || tk.answer.held!==guess.held || tk.answer.pick!==guess.pick || tk.answer.way!==guess.way)) tk.place();
  });
}

/** T-4870, T-5163: refresh the current unanswered guess once a worker reply for an earlier spot updates `tried`,
 * so track highlights, span and held ghosts snap immediately while sliding instead of waiting for the pointer to stop. */
function refreshGuess(tk: Tools) {
  const g=tk.guess, h=tk.hover, w=clickWorld(), n=tk.pickNet;
  if (!g || tk.answer?.key===g.key || !h || h.kind==="free" || !w || !n || tk.altsKey(h)!==g.key) return;
  const next=guessFor(tk, g.key, ghostReads(tk, h, w, n));
  if (next.held===g.held && next.ok===g.ok && next.why===g.why && next.spot===g.spot && next.pick===g.pick && next.way===g.way) return;
  tk.guess=next;
  if (tool.peek()==="station") tk.place();
}

export function layout(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>) {
  if (tk.lay?.version===w.version) return tk.lay;
  const net=tk.pickNet, marks=net?.marks, crossings=new Map<number, number[]>(), ramps=new Map<number, [number, number][]>();
  const inside=new Map<number, TrackNode[]>(), anchors=new Map<number, [number, number][]>();
  for (const n of w.nodes.values()) if (n.anchor!==undefined && n.platform>0) inside.set(n.anchor,[...(inside.get(n.anchor)??[]),n]);
  const lay=layoutOf(w.edges,w.nodes,{
    dirOf:trackDir,
    anchorsOn:(e)=>{
      let out=anchors.get(e);
      if (!out) {
        const pts=net?.edgePts.get(e), edge=lay.byId.get(e);
        anchors.set(e,out=pts&&edge?(inside.get(e)??[]).map((n):[number, number]=>[fractionAlong(pts,...toLocal(n.lng,n.lat))*edge.lengthM,n.platform/2]):[]);
      }
      return out;
    },
    rampsOn:(e)=>{
      let out=ramps.get(e);
      if (!out) {
        const pts=net?.edgePts.get(e), edge=lay.byId.get(e);
        ramps.set(e,out=pts&&edge?rampSpans(pts,edge.lengthM):[]);
      }
      return out;
    },
    crossingsOn:(e)=>{
      let out=crossings.get(e);
      if (out) return out;
      out=[];
      const pts=net?.edgePts.get(e), edge=lay.byId.get(e);
      if (pts && edge && marks) {
        // local units per metre along tk edge; a crossing within 2 m of it is on it
        const total=lengthOf(pts), perM=total/Math.max(1,edge.lengthM);
        let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;
        for (let k=0;k<pts.length;k+=3) x0=Math.min(x0,pts[k]),x1=Math.max(x1,pts[k]),y0=Math.min(y0,pts[k+1]),y1=Math.max(y1,pts[k+1]);
        const pad=2*perM;
        for (let k=0;k+MARK_STRIDE<=marks.length;k+=MARK_STRIDE) {
          const x=marks[k],y=marks[k+1];
          if (marks[k+2]!==M_CROSSING || x<x0-pad || x>x1+pad || y<y0-pad || y>y1+pad) continue;
          const [f,off]=nearestOn(pts,x,y);
          if (off<=pad) out.push(f*edge.lengthM);
        }
      }
      crossings.set(e,out);
      return out;
    },
  });
  return tk.lay={...lay,version:w.version};
}

/** T-4070: the ghost is where the platform has room, not where the pointer is (so Ctrl would put it at the pointer) */
export function slid(tk: Tools): boolean {
  const v=tk.verdict();
  return !tk.noSnap && !!v?.ok && !!v.spot && tk.alts.length>0 && !tk.alts.includes(v.spot);
}

/** The spots near an edge spot where the platform may have room (`roomNear`, T-671, T-1870); none with Ctrl held (T-4070):
 * the station goes where the pointer is or is refused. */
export function roomSnap(tk: Tools, h: Spot): Spot[] {
  const w=clickWorld(), net=tk.pickNet, pts=h.kind==="edge"?net?.edgePts.get(h.edge):null;
  if (tk.noSnap || !w || !net || !pts || pts.length<6 || h.kind!=="edge") return [];
  return roomNear({edge:h.edge,frac:fractionAlong(pts,h.lx,h.ly)},tk.platFor(h),layout(tk, w)).flatMap((c):Spot[]=>{
    if (c.kind==="node") {
      const node=w.nodes.get(c.node);
      if (!node) return [];
      const [lx,ly]=toLocal(node.lng,node.lat);
      return [{kind:"node",node:c.node,lx,ly}];
    }
    const to=net.edgePts.get(c.edge);
    if (!to) return [];
    const [lx,ly]=pointAlong(to,c.frac);
    return [{kind:"edge",edge:c.edge,lx,ly}];
  });
}
