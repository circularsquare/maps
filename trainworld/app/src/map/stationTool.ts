// The station tool (T-023): the name, the trips near, the ghost and its verdict, and the click that places a station (T-2374, moved out of tools.ts).

import { TRACK_SPECS } from "../game/trackKinds";
import { language, t as tr, tNumber } from "../i18n";
import { type MapMouseEvent } from "maplibre-gl";
import { lonGap, M_PER_DEG, metresBetween } from "../game/frame";
import { packToLngLat } from "../game/coords";
import { describeIssues, roomMarks } from "../game/issues";
import { count, length, unitMetres, unitShort } from "../game/format";
import { legsRevision, near } from "./cellLegs";
import { display, stationChoice, stationKind, stationOnTram, type StationKind, stationTemplate, tool } from "../game/ui";
import { modeShown } from "../game/modes";
import { buswaysOf } from "./buswayLines";
import { compass } from "../game/oneTrack";
import { CORRIDOR_M } from "./busLayer";
import { type ChooseName, type NamedPoint, nameSource, newStationName, numberedStation, trackDirection } from "./stationNames";
import { clicksMoved, edit, rightHand, say, stationNames, world } from "../game/world";
import { edgeOf } from "../game/worldDiff";
import { gameStamp } from "../workers/clockClient";
import { clickWorld } from "./clickMap";
import { type ClockEdge, type PreviewBox, type RoadStationAt, type StationBox } from "../workers/protocol";
import { PICK_COL, PICK_HDR, STATION_PICK_HEADER, STATION_PICK_STRIDE } from "../workers/infoRows";
import { kAtY, mercToLocal, toLngLat, toLocal } from "./geo";
import { nodesNear } from "./snapIndex";
import { drawnEach, oneBox, standardLayout, stationSpans } from "./trackStrokes";
import { type TrackEdge, type TrackNode, type WorldView } from "../game/types";
import { circleOnScreen } from "./curveCircle";
import { stationOutside } from "./stationSide";
import { boxKind, spanFlags, ST_CABLE, ST_TRAM, stationLook, boxLineShape, PLATFORM_POINTS, platformPoints, platformShape, platformStripPath, reversed, runFaces, shapeFromPoints, shiftedPlatform, islandOutline, spanBox, spanForRun, spanLine, stationPath, stationShape, waysThrough, worldLineToLocal, type PlatformShape, type PlatformSpan, type StationShape } from "./stationGeometry";
import { keepKids, placeAt } from "./screenPlace";
import { firstAccepted, fractionAlong, layoutIssues, layoutOf, likelyFirst, nearestOn, rampSpans, type Candidate } from "./stationSnap";
import { M_CROSSING, MARK_STRIDE } from "./markData";
import { playBuild } from "./buildSound";
import { SNAP_EDGE_PX, type Snap, type Spot, type Verdict, HOLD_AT, KNOWN_PX, PICK_KEEP_PX, layoutIssue, lengthOf } from "./toolParts";
import { whenIdle } from "./cellIndex";
import { portClick } from "./stationPort";
import { ahead } from "../game/pending";
import { freeClick, freeStart, freeStarted, newLook } from "./stationFree";
import type { Tools } from "./tools";

export function nameKey(tk: Tools, px: number, py: number, kind: StationKind) {
  const c = tk.map.getCenter(), d = display.peek();
  return `${kind},${nameSource(kind)},${d.stationNameLang},${language.peek()},${d.realNetwork},${px},${py},${c.lng},${c.lat},${tk.map.getZoom()},${tk.map.getBearing()},${tk.map.getPitch()},${clickWorld()?.version}`;
}

export function nameAhead(tk: Tools, px: number, py: number) {
  clearTimeout(tk.namedTimer);
  // T-5163: run speculative name lookup only after the pointer settles and the main thread is idle
  // (`nameLater` already names clicks asynchronously without blocking placement)
  tk.namedTimer = setTimeout(() => {
    whenIdle(() => {
      if (tool.peek() !== "station" || !tk.map.areTilesLoaded()) return;
      const kind = stationKind.peek();
      if (!kind || kind === "port" || freeStarted()) return;
      const point = tk.map.unproject([px, py]);
      const spot = kind === "bus" ? brtSpot(tk, point.lng, point.lat, brtRoads()) : tk.hover?.kind === "free" ? null : tk.hover;
      if (!spot) return;
      const key = nameKey(tk, px, py, kind);
      if (tk.named?.key !== key) tk.named = { key, name: nameFor(tk, kind, toLngLat(spot.lx, spot.ly)) };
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
    const d = (lonGap(lng, s.lng) * k) ** 2 + (s.lat - lat) ** 2;
    if (d < bd) (bd = d), (best = s.id);
  }
  return best === undefined ? undefined : stationNames(w).get(best);
}

export const BRT_STATION_PLATFORM = TRACK_SPECS.busway.platform[0];
/** T-3378: a BRT station's centre is this many ground metres off its road's centre line, and a click this near a
 * road a bus may use places one */
const BRT_SIDE_M = 10;
export const BRT_REACH_M = 50;

/** T-3999: a BRT station snaps to a bus route within this many screen pixels of ground (146 m at zoom 15 at 40°
 * latitude), at least `BUS_ROUTE_MIN_M` and at most `BUS_ROUTE_MAX_M`; a pointer within `ON_ROAD_M` of another road
 * nearer than the route takes that road */
const BUS_ROUTE_PX = 80, BUS_ROUTE_MIN_M = 50, BUS_ROUTE_MAX_M = 400, ON_ROAD_M = 8;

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
      roadAns = { key, kind: at.kind, ver, x: at.x, y: at.y, ok, why: ok ? "" : describeIssues(issues, undefined, true) || tr("tools.cannotPlace") };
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
    const shown = ahead({ stations: [{ lx: b.lx, ly: b.ly, ways: b.ways, perM: b.perM, plat: BRT_STATION_PLATFORM, side: 0, look: 0 }] });
    const at = toLngLat(b.lx, b.ly), hover = hoverName(tk, e, kind);
    const naming = nameLater(tk, at, () => hover ?? nameFor(tk, kind, at));
    const r = await shown.send(() => edit({ op: "addBrtStation", x: b.x, y: b.y, heading: b.heading, name: "", ticket: naming.ticket }, true, true, "click"));
    naming.placed(r.ok);
    if (r.ok) placedSay(tk, toLngLat(b.lx, b.ly), naming.name);
    else if (r.issues.length) say(describeIssues(r.issues, undefined, true), true);
    return;
  }
  // T-3999: on open ground the first click is the platform's first end and the second its direction
  if (freeStarted()) return freeClick(tk, e, (mid, phi) => {
    const at = toLngLat(mid.lx, mid.ly);
    return nameLater(tk, at, () => newStationName(tk.map, ...at, [Math.cos(phi), Math.sin(phi)], kind));
  });
  const first = tk.snap(e.point.x, e.point.y, e.lngLat);
  if (first.kind === "free") return freeStart(tk, first);
  // T-671, T-695: the spot the ghost shows, else the first the track model takes of what is under the pointer
  const v = tk.verdict();
  // T-1474: heard at the click, not when the edit is answered; not when the ghost shows a refusal
  if (!(v && !v.ok && !v.held)) playBuild("station");
  // T-4146: the station drawn at the click from its ghost, through every spot tried, gone if none is taken. T-4214 stage E:
  // the ghost's box as drawn, checked or not yet (none for a ghost shown refused), then at the edit's word the box from
  // the tools' map holding it, at the spot taken
  const shownAt = tk.lastBoxAt;
  const boxes = !(v && !v.ok) && tk.hover && tk.hover.kind !== "free" && shownAt && shownAt === (v ? v.spot : tk.hover) ? tk.lastBox : [];
  let trying: Exclude<Snap, { kind: "free" }> | null = null;
  const atWord = (laid: unknown) => {
    const p = laid ? trying : null;
    if (!p) return null;
    // at the spot the ghost showed, each box's station is by that box's own middle
    const from = p === shownAt && p.kind === "edge" && boxes.length ? boxes.map((b) => ({ ...p, lx: b.lx, ly: b.ly })) : [p];
    const stations = from.flatMap((s) => placedBox(tk, s) ?? []);
    return stations.length ? { stations } : null;
  };
  const shown = ahead(boxes.length ? { stations: boxes } : {}, { tries: true, atWord });
  let tried = 0;
  // T-5787: only try a worker-confirmed spot ahead of `tk.alts`, never an unconfirmed layout guess (`tk.guess`),
  // so the sim alone decides whether a click near a joint fits.
  const confirmed = tk.answer && tk.answer === v && v.ok && v.spot && !v.held ? v.spot : null;
  const tries = [...(confirmed ? [confirmed] : []), ...tk.alts];
  // T-4214: sent at once, its name after it (`nameLater`)
  const hover = hoverName(tk, e, kind), spot = confirmed ?? first;
  const at = toLngLat(spot.lx, spot.ly);
  const naming = nameLater(tk, at, () => hover ?? nameFor(tk, kind, at));
  const one = tk.pickAt(), platform = tk.platFor(first);
  const stationAt = (p: Exclude<Snap, { kind: "free" }>) => ({ op: "addStation" as const, at: p.kind === "node" ? { kind: "node" as const, node: p.node } : { kind: "edge" as const, edge: p.edge, ...tk.pack(p.lx, p.ly) }, platform, name: "", ticket: naming.ticket });
  const stationAt1 = (p: Exclude<Snap, { kind: "free" }>) => { const o = stationAt(p); return { ...o, at: { ...o.at, ...one } }; };
  const r = await firstAccepted(tries, async (p) => {
    if (tried++ === 1) shown.set({});
    trying = p;
    const a = await shown.send(() => edit(stationAt1(p), true, true, "click"));
    return a.ok ? null : a.issues;
  }, () => false);
  if (!r.spot) shown.drop();
  naming.placed(!!r.spot);
  if (r.spot) placedSay(tk, toLngLat(r.spot.lx, r.spot.ly), naming.name);
  else if (r.issues.length) say(describeIssues(r.issues, undefined, true), true);
}

/** the name the hover worked out for the click's spot, if it is the one clicked */
function hoverName(tk: Tools, e: MapMouseEvent, kind: StationKind): Promise<ChooseName> | null {
  const key = nameKey(tk, e.point.x, e.point.y, kind), named = tk.named?.key === key && tk.map.areTilesLoaded() ? tk.named.name : null;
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
const namesOut = new Map<number, NamedPoint & { at: number }>();
const NAME_OUT_MS = 60_000;

export function* takenNames(): Iterable<NamedPoint> {
  const now = performance.now();
  const byName = new Map<string, number[]>();
  for (const [ticket, pending] of namesOut) {
    if (now - pending.at > NAME_OUT_MS) namesOut.delete(ticket);
    else (byName.get(pending.name) ?? byName.set(pending.name, []).get(pending.name)!).push(ticket);
  }
  for (const st of clickWorld()?.save.stations ?? []) {
    const tickets = byName.get(st.name);
    if (tickets) for (const ticket of tickets) {
      const pending = namesOut.get(ticket);
      if (pending && metresBetween(st.lng, st.lat, pending.lng, pending.lat) < 5) namesOut.delete(ticket);
    }
    yield st;
  }
  yield* namesOut.values();
}

export type Naming = { ticket: number; name: Promise<string>; placed: (ok: boolean) => void };
export function nameLater(tk: Tools, [lng, lat]: [number, number], look: () => Promise<ChooseName>): Naming {
  const ticket = ++tickets, game = gameStamp.peek();
  lookups++;
  // Cold tiles can take tens of ms to read. Let the click paint first, even without a hover.
  const named = new Promise<ChooseName>((res) => {
    let started = false;
    const go = () => { if (!started) { started = true; res(look()); } };
    requestAnimationFrame(() => setTimeout(go, 0));
    setTimeout(go, 100); // no frame in a hidden tab
  }).catch(() => () => "").then((choose) => {
    let name = "";
    try {
      name = choose(takenNames());
    } catch { /* use the same fallback as an empty lookup */ }
    if (!name) name = numberedStation(new Set(Array.from(takenNames(), (s) => s.name)));
    namesOut.set(ticket, { name, lng, lat, at: performance.now() });
    return name;
  });
  void named.then((name) => tk.client.post({ kind: "stationName", ticket, name, game })).finally(() => {
    lookups--;
    clicksMoved();
  });
  const placed = (ok: boolean) => { if (!ok) void named.then(() => namesOut.delete(ticket)); };
  return { ticket, name: named, placed };
}

export function tripsNear(tk: Tools, lng: number, lat: number) {
  const bus = stationKind.peek() === "bus", r = bus ? CORRIDOR_M : unitMetres(), kept = tk.nearKept;
  const revision = legsRevision();
  if (kept && kept.revision === revision && kept.lng === lng && kept.lat === lat && kept.r === r) return kept.out;
  const trips = near(lng, lat, r);
  const out = trips && { ...trips, text: tripText(trips.legs, r, bus) };
  tk.nearKept = { revision, lng, lat, r, out };
  return out;
}

function tripText(sum: number, r: number, bus: boolean) {
  // from 50 up, two significant figures: the figure is rough by nature
  const p = 10 ** Math.max(0, Math.floor(Math.log10(Math.max(sum, 1))) - 1), r2 = Math.round(sum / p) * p;
  // under 50 the exact count; a lone trip has its own singular rows
  const exact = Math.round(sum), n = sum < 50 ? tNumber(exact) : r2 >= 10000 ? count(r2) : tNumber(r2);
  const one = sum < 50 && exact === 1;
  return bus ? (one ? tr("tools.nearBusOne", { distance: length(r) }) : tr("tools.nearBus", { n, distance: length(r) })) : one ? tr("tools.nearOne", { unit: unitShort() }) : tr("tools.near", { n, unit: unitShort() });
}

/** The station placed last in tk session (T-312), found by its position so a rename shows. */
export function lastPlacedName(tk: Tools): { name: string; lng: number; lat: number } | null {
  const p = tk.lastPlaced;
  if (!p) return null;
  const world = clickWorld(), kept = tk.lastKept;
  if (kept?.at === p && kept.world === world) return kept.out;
  let best: { name: string; lng: number; lat: number } | null = null, bestD = 30;
  for (const s of world?.save.stations ?? []) {
    const d = metresBetween(p[0], p[1], s.lng, s.lat);
    if (d < bestD) (bestD = d), (best = s);
  }
  tk.lastKept = { at: p, world, out: best };
  if (!best) tk.lastPlaced = null; // taken out again
  return best;
}

export function nameFor(tk: Tools, kind: StationKind, [lng, lat]: [number, number]): Promise<ChooseName> {
  const net = tk.pickNet;
  const track = net ? trackDirection(net, ...toLocal(lng, lat, net.anchor)) : null;
  return newStationName(tk.map, lng, lat, track, kind);
}

export function el(tk: Tools, i: number, cls: string): HTMLDivElement {
  let m = tk.marks[i];
  if (!m) {
    m = tk.marks[i] = document.createElement("div");
    tk.box.appendChild(m);
  }
  if (m.className !== cls) {
    m.className = cls;
    m.textContent = "";
  }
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

/** The box of a station to place, from the same `stationShape` call as a built one (renderer.ts's
 * stationShapeAt), so the ghost, the pending mark and the station keep one width: always the full
 * box at its true length, whatever the zoom (T-311), the map's own style drawing dots below STATION_BOX_ZOOM; `span`: over
 * which tracks of a piece of 3 or more (T-4857); `side`: a one-platform box's platform side (`oneBox`), 0 none */
export function ghostShape(tk: Tools, lx: number, ly: number, ways: ArrayLike<number>[], perM: number, plat: number, side: number, look: number, span: PlatformSpan | null = null, way?: ArrayLike<number>) {
  const style = { ...tk.overlay.renderer.stationStyle, boxes: true };
  const halfM = plat / 2 * perM;
  const { sh, half } = spanBox(boxLineShape(way, ways, halfM), perM, span, look);
  return stationShape(lx, ly, sh, half, (x, y) => tk.screen(x, y), style, false, side, boxKind(spanFlags(span) | look, perM));
}

/** A ghost's outline, as wide as a built station's rim and inside the box's edge as that is (a stroke is
 * centred on its path, so the path is drawn half a rim in) */
export function ghostPath(tk: Tools, el: SVGPathElement, shape: StationShape) {
  const ring = tk.overlay.renderer.stationStyle.ringPx;
  el.setAttribute("d", stationPath(shape, -ring / 2));
  el.style.strokeWidth = `${ring}px`;
}

/** The pointed leg's box: the one on the pointed piece, else the nearest (its platform slid onto another piece). */
function pointedBox(h: Exclude<Snap, { kind: "free" }>, boxes: PreviewBox[] | undefined): PreviewBox | undefined {
  if (h.kind !== "edge" || !boxes) return undefined;
  const away = (b: PreviewBox) => Math.hypot(b.at[0] - h.lx, b.at[1] - h.ly);
  return boxes.find((b) => b.edge === h.edge) ?? [...boxes].sort((a, b) => away(a) - away(b))[0];
}

/** T-5827: where the pointed leg's box for spot `h` sits. On a piece it is the sim's resolved platform middle, null
 * before the track has an answer. A node spot's box is laid along the track from the node. */
export function boxSpot(h: Exclude<Snap, { kind: "free" }>, v: Verdict | null): Exclude<Snap, { kind: "free" }> | null {
  if (h.kind === "node") return h;
  const box = v && v.spot === h ? pointedBox(h, v.boxes) : undefined;
  return box ? { kind: "edge", edge: h.edge, lx: box.at[0], ly: box.at[1] } : null;
}

/** One box of the ghost: where it is laid (`at`, along `b`), its rows of the pick (`box`) and what `pickSpans` made of them. */
type Drawn = ReturnType<typeof pickSpans> & { at: Exclude<Snap, { kind: "free" }>; box: PreviewBox | undefined; b: NonNullable<ReturnType<typeof boxParts>>; plat: number; way: Float32Array | undefined; span: PlatformSpan | null; multi: boolean };

export function stationGhost(tk: Tools, h: Exclude<Snap,{kind:"free"}>) {
  const v=tk.verdict(), here=v?.spot===h, pick=here ? v.pick : undefined;
  // a node's one box is laid along the track from it; a piece's boxes are the sim's (T-5827)
  const spots: { at: Exclude<Snap, { kind: "free" }>; box?: PreviewBox }[] = h.kind === "node" ? [{ at: h }]
    : (here ? v.boxes ?? [] : []).map((box) => ({ at: { kind: "edge", edge: box.edge, lx: box.at[0], ly: box.at[1] }, box }));
  const drawn: Drawn[] = [];
  for (const { at, box } of spots) {
    const b = boxParts(tk, at);
    if (!b) break;
    const plat = box?.plat ?? tk.platFor(h), way = box?.way;
    const outside = () => b.outside?.(boxLineShape(way, b.ways, plat / 2 * b.perM)) ?? 0;
    const picked = pickSpans(tk, at, pick, box, outside), { runs } = picked;
    drawn.push({ ...picked, at, box, b, plat, way, span: runs.length ? runs[0].span : null, multi: runs.length > 1 || (runs.length === 1 && runs[0].have) });
  }
  const whole = drawn.length > 0 && drawn.length === spots.length;
  tk.lastBoxAt = whole ? h : null;
  if (!whole) return;
  const [first] = drawn, look = newLook();
  const shape = boxGhost(tk, first.at.lx, first.at.ly, first.b.ways, first.b.perM, v?.ok === false, first.plat, first.side, look, first.span, first.way);
  tk.lastBox = drawn.map((d) => ({ lx: d.at.lx, ly: d.at.ly, ways: d.b.ways, perM: d.b.perM, plat: d.plat, side: d.side, look, span: d.span, ...(d.multi ? { spans: d.runs.map((r) => r.span) } : {}), ...(d.way ? { way: d.way } : {}) }));
  const split = drawn.length > 1 || first.multi;
  const paths: SVGElement[] = [], strips: SVGElement[] = [], lines: SVGElement[] = [];
  for (const d of drawn) {
    const own = d === first ? shape : ghostShape(tk, d.at.lx, d.at.ly, d.b.ways, d.b.perM, d.plat, d.side, look, d.span, d.way);
    if (split) paths.push(...boxPaths(tk, d, own, shape));
    strips.push(...ghostPlatforms(tk, d, own, shape));
    lines.push(...pickPreview(tk, pick, d, shape));
  }
  const island = here && v.island && drawn.length > 1 ? islandMarks(tk, v.island, drawn, shape) : null;
  if (split) (tk.ghost!.querySelector(":scope > path") as SVGPathElement).style.display = "none";
  const cut = island ? `url(#${ISLAND_CLIP})` : null;
  const clipped = document.createElementNS(SVG_NS, "g");
  if (cut) clipped.setAttribute("clip-path", cut);
  clipped.append(...strips);
  const boxes = ghostLayer(tk, "merge-boxes", paths);
  if (cut) boxes.setAttribute("clip-path", cut);
  ghostLayer(tk, "ghost-island", island?.fill ?? []);
  ghostLayer(tk, "ghost-platforms", island ? [clipped, island.inner] : [clipped]);
  ghostLayer(tk, "pick-preview", lines);
}

const SVG_NS = "http://www.w3.org/2000/svg";
/** the ghost's groups over its main box, bottom first */
const GHOST_LAYERS = ["merge-boxes", "ghost-island", "ghost-platforms", "pick-preview"] as const;
const ISLAND_CLIP = "station-ghost-island"; // i18n-ignore: an element id

function ghostLayer(tk: Tools, name: (typeof GHOST_LAYERS)[number], kids: SVGElement[]): SVGGElement {
  const g = tk.ghost!.querySelector(`:scope > g.${name}`) as SVGGElement;
  g.style.display = "";
  keepKids(g, kids);
  return g;
}

/** The island between two legs' boxes (`island`: `TrackApi::preview_island`), in their blue with a rim across its two
 * ends, and its grey platform. `fill` also cuts the island out of the boxes and strips. Points from the ghost's `from`. */
function islandMarks(tk: Tools, island: number[], drawn: Drawn[], from: StationShape): { fill: SVGElement[]; inner: SVGElement } {
  const [ia, ib, , slotA, slotB, a0, a1, b0, b1] = island;
  const side = (i: number, slot: number, f0: number, f1: number) => {
    const d = drawn[i], { line } = spanLine(boxLineShape(d.way, d.b.ways, d.plat / 2 * d.b.perM), d.b.perM, d.span, newLook());
    return { x: d.at.lx, y: d.at.ly, line, from: f0, to: f1, shiftM: (d.offs[slot] ?? d.span?.off ?? 0) - (d.span?.off ?? 0) };
  };
  const { outer, inner } = islandOutline(side(ia, slotA, a0, a1), side(ib, slotB, b0, b1), drawn[ia].b.perM);
  const xy = (pts: Float64Array, i: number) => {
    const [x, y] = tk.screen(pts[i * 2], pts[i * 2 + 1]);
    return `${(x - from.x).toFixed(2)},${(y - from.y).toFixed(2)}`;
  };
  const ring = (pts: Float64Array) => `M${Array.from({ length: pts.length / 2 }, (_, i) => xy(pts, i)).join("L")}Z`;
  const path = (cls: string, d: string) => {
    const p = document.createElementNS(SVG_NS, "path");
    if (cls) p.setAttribute("class", cls);
    p.setAttribute("d", d);
    return p;
  };
  const clip = document.createElementNS(SVG_NS, "clipPath");
  clip.setAttribute("id", ISLAND_CLIP);
  const outside = path("", `M-100000,-100000H100000V100000H-100000Z${ring(outer)}`);
  outside.setAttribute("clip-rule", "evenodd");
  clip.append(outside);
  const P = PLATFORM_POINTS;
  const rim = path("island-rim", `M${xy(outer, 0)}L${xy(outer, 2 * P - 1)}M${xy(outer, P - 1)}L${xy(outer, P)}`);
  rim.style.strokeWidth = `${tk.overlay.renderer.stationStyle.ringPx}px`;
  return { fill: [clip, path("island-fill", ring(outer)), rim], inner: path("", ring(inner)) };
}

type PickRun = { span: PlatformSpan; have: boolean; lo: number; hi: number };

/** T-4857, T-5063, T-5069, T-5253: ghost box span(s) and per-track faces across a piece of 3+ tracks, spread/wide
 * tracks, across pieces, subset picks (e.g. 1 of 2 tracks), or merges: one plain-rectangle box per contiguous run of
 * picked tracks, leaving uncovered tracks bare; empty runs on full plain 1/2-track non-merge pieces no next track holds back. T-5891: one new
 * platform alone is its one box (`oneBox`, `outside` as there), `side` its platform's side. `box`: whose rows of `pick`. */
function pickSpans(tk: Tools, h: Exclude<Snap, { kind: "free" }>, pick: number[] | undefined, box: PreviewBox | undefined, outside: () => number): { runs: PickRun[]; offs: number[]; faces: number[]; each: boolean; side: number } {
  if (!pick || !box || h.kind !== "edge") return { runs: [], offs: [], faces: [], each: false, side: 0 };
  const cw = clickWorld(), e = cw ? edgeOf(cw, h.edge) : undefined;
  if (!e) return { runs: [], offs: [], faces: [], each: false, side: 0 };
  const offs: number[] = [], states: number[] = [], faces: number[] = [], slots: number[] = [];
  let hasNew = false, hasHave = false;
  for (let i = 0; i < box.rows; i++) {
    const k = STATION_PICK_HEADER + (box.first + i) * STATION_PICK_STRIDE;
    if (k + STATION_PICK_STRIDE > pick.length) break;
    const st = pick[k + PICK_COL.state];
    offs.push(pick[k + PICK_COL.off]);
    states.push(st);
    faces.push(Math.round(pick[k + PICK_COL.face]));
    if (st > 0) slots.push(i);
    if (st === 1) hasNew = true;
    else if (st === 2) hasHave = true;
  }
  if (!slots.length) return { runs: [], offs: [], faces: [], each: false, side: 0 };
  const nextAt = (v: number) => Number.isNaN(v) ? null : v;
  const room = { lat: toLngLat(h.lx, h.ly)[1], tram: stationOnTram.peek(), beside: [nextAt(box.left), nextAt(box.right)] };
  const one = hasNew && !hasHave ? oneBox({ ...room, slotOffs: offs, slots, faces: [slots[0], faces[slots[0]]] }, outside, room.tram) : null;
  if (one) return { runs: [{ span: one.span, have: false, lo: slots[0], hi: slots[0] }], offs, faces, each: true, side: one.side };
  // T-4827: more rows than the piece has tracks (across pieces beside it)
  const across = box.rows > e.tracks;
  const subset = slots.length < offs.length;
  const baseEach = drawnEach(e, tk.pickNet?.edgeDraw?.get(h.edge));
  const plain = !across && standardLayout(offs) && !subset && !(hasNew && hasHave);
  const runs: PickRun[] = [];
  for (let a = 0; a < states.length; ) {
    const st = states[a];
    if (st !== 1 && st !== 2) { a++; continue; }
    let b = a;
    while (b + 1 < states.length && states[b + 1] === st) b++;
    runs.push({ span: spanForRun(offs, a, b, runFaces(faces, a, b), undefined, undefined, room), have: st === 2, lo: a, hi: b });
    a = b + 1;
  }
  // T-5126, T-5253: plain 1-track and standard 4 m full 2-track non-merge pieces use the standard full box
  if (plain && runs[0].span.open === 3) return { runs: [], offs, faces, each: baseEach, side: 0 };
  return { runs, offs, faces, each: plain || across || subset || (hasNew && hasHave) || baseEach, side: 0 };
}

/** T-5069, T-5063: one box's outlines where they are not the ghost's main path (two legs' boxes, or a box per contiguous
 * run of picked tracks: blue for new platforms, lighter blue for existing merged ones), placed from the ghost's `from`. */
function boxPaths(tk: Tools, d: Drawn, own: StationShape, from: StationShape): SVGElement[] {
  const look = newLook();
  const boxes = d.multi ? d.runs.map(({ span, have }) => ({ rs: ghostShape(tk, d.at.lx, d.at.ly, d.b.ways, d.b.perM, d.plat, 0, look, span, d.way), have })) : [{ rs: own, have: false }];
  return boxes.map(({ rs, have }) => {
    const p = document.createElementNS(SVG_NS, "path");
    ghostPath(tk, p, rs);
    p.setAttribute("transform", `translate(${rs.x - from.x},${rs.y - from.y})`);
    if (have) p.setAttribute("class", "box-have");
    return p;
  });
}

/** T-5253: faint gray platform strips inside a station ghost box, driven by the sim's laid faces (`pick`) and
 * matching `networkStations.ts` + `PLATFORM_VS` (T-5092) so ghosts show exact side/island placement. */
function ghostPlatforms(tk: Tools, d: Drawn, own: StationShape, from: StationShape): SVGElement[] {
  const { at: h, b, runs, offs, faces, each, multi, plat, way } = d;
  const look = newLook();
  if (!faces.length || look === ST_CABLE) return [];
  const baseSh = boxLineShape(way, b.ways, plat / 2 * b.perM);
  const [cx, cy] = tk.screen(h.lx + baseSh.mx, h.ly + baseSh.my);
  const [ex, ey] = tk.screen(h.lx + baseSh.mx + baseSh.ax, h.ly + baseSh.my + baseSh.ay);
  const pxPerM = plat > 0 ? Math.hypot(ex - cx, ey - cy) / (plat / 2) : 0;
  const st = tk.overlay.renderer.stationStyle;
  const ring = st.ringPx, rimGap = ring * 0.75, gap = 0.5, endInset = ring + 2.5;
  const singleH = Math.min(st.trackHalfPx ?? (0.5 * Math.min(st.linePx, 3)), 1.0);
  const dblOut = st.doubleOuterPx ?? singleH;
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
    const rs = multi && box.span ? ghostShape(tk, h.lx, h.ly, b.ways, b.perM, plat, 0, look, box.span, way) : own;
    const hw = rs.halfWidth;
    const boxOff = box.span ? box.span.off : 0;
    const yAt = (sl: number) => -(offs[sl] - boxOff) * pxPerM - rs.shift;
    const strips: [number, number][] = [];
    if (faceOf(box.lo) & 1) {
      if (each) strips.push([-hw + rimGap, yAt(box.lo) - singleH - gap]);
      else strips.push([-hw + rimGap, -(faces.length === 1 ? singleH : dblOut) - rs.shift - gap]);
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
      else strips.push([(faces.length === 1 ? singleH : dblOut) - rs.shift + gap, hw - rimGap]);
    }
    const dx = rs.x - from.x, dy = rs.y - from.y;
    for (const [y0, y1] of strips) {
      if (y1 - y0 < 0.75) continue;
      const path = platformStripPath(rs, y0, y1, endInset);
      if (!path) continue;
      const p = document.createElementNS(SVG_NS, "path");
      p.setAttribute("d", path);
      if (dx || dy) p.setAttribute("transform", `translate(${dx},${dy})`);
      kids.push(p);
    }
  }
  return kids;
}

/** T-3963, T-5126: the station's preview under its ghost: each track of one box along the platform at its actual drawn
 * position (following curves, with no screen-space expansion), highlighted if it gets a platform, each with a chevron its way */
function pickPreview(tk: Tools, pick: number[] | undefined, d: Drawn, from: StationShape): SVGElement[] {
  const { at: spot, box, b, plat, way: line0 } = d;
  if (!pick || !box) return [];
  const sh = boxLineShape(line0, b.ways, plat / 2 * b.perM);
  const kids:SVGElement[]=[];
  const q=platformPoints(sh), P=PLATFORM_POINTS, m1=(P-1)*2, m0=m1-2;
  const ax0=spot.lx+q[0], ay0=spot.ly+q[1], dx0=q[2]-q[0], dy0=q[3]-q[1], l0=Math.hypot(dx0,dy0)||1, t0x=dx0/l0, t0y=dy0/l0;
  const ax1=spot.lx+q[m1], ay1=spot.ly+q[m1+1], dx1=q[m1]-q[m0], dy1=q[m1+1]-q[m0+1], l1=Math.hypot(dx1,dy1)||1, t1x=dx1/l1, t1y=dy1/l1;
  const midIdx=P>>1, c=3.5;
  for (let i=0;i<box.rows;i++) {
    const k=STATION_PICK_HEADER+(box.first+i)*STATION_PICK_STRIDE;
    if (k+STATION_PICK_STRIDE>pick.length) break;
    const way=pick[k+PICK_COL.way], st=pick[k+PICK_COL.state];
    // signed offset left of a->b in local units from the sim's current drawn endpoints (matches shiftedPlatform)
    const o0=(pick[k+PICK_COL.x0]-ax0)*t0y-(pick[k+PICK_COL.y0]-ay0)*t0x, o1=(pick[k+PICK_COL.x1]-ax1)*t1y-(pick[k+PICK_COL.y1]-ay1)*t1x;
    const curLoc=(o0+o1)/2;
    const line=Math.abs(curLoc)>1e-9 ? platformPoints(shiftedPlatform(sh, curLoc)) : q;
    const sp: [number, number][]=[];
    for (let j=0;j<P;j++) {
      const [px,py]=tk.screen(spot.lx+line[j*2], spot.ly+line[j*2+1]);
      sp.push([px-from.x, py-from.y]);
    }
    let path=`M${sp[0][0].toFixed(1)},${sp[0][1].toFixed(1)}`;
    for (let j=1;j<P;j++) path+=`L${sp[j][0].toFixed(1)},${sp[j][1].toFixed(1)}`;
    const [mx,my]=sp[midIdx], ux0=sp[midIdx+1][0]-sp[midIdx-1][0], uy0=sp[midIdx+1][1]-sp[midIdx-1][1], l=Math.hypot(ux0,uy0)||1;
    const ux=ux0/l, uy=uy0/l;
    // a chevron pointing the way trains run (1: from the first end to the second)
    for (const s of way===3?[1,-1]:way===2?[-1]:[1]) {
      const tx=mx+ux*s*c, ty=my+uy*s*c;
      path+=`M${(tx-ux*s*c*2-uy*c).toFixed(1)},${(ty-uy*s*c*2+ux*c).toFixed(1)}L${tx.toFixed(1)},${ty.toFixed(1)}L${(tx-ux*s*c*2+uy*c).toFixed(1)},${(ty-uy*s*c*2-ux*c).toFixed(1)}`;
    }
    const p=document.createElementNS(SVG_NS,"path");
    p.setAttribute("d",path);
    p.setAttribute("class",st===1?"pv-on":st===2?"pv-have":"pv-off");
    kids.push(p);
  }
  return kids;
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
    const s=pick[k+PICK_COL.way]===1?1:-1, h=Math.atan2(s*(lat1-lat0),s*lonGap(lng0,lng1)*Math.cos(lat0*Math.PI/180));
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
  const slotPts=slotPiece!==undefined?tk.pickNet?.edgePts.get(slotPiece):undefined;
  const end=node.anchor===undefined&&ae&&slotPts?{first:b.ways[0],pts:slotPts,atA:ae.a===node.id}:undefined;
  const look = stationLook(node, node.brtStation), tram = look === ST_TRAM;
  const one=oneBox(node,()=>b.outside?.(sh)??0,tram,end);
  const spans=one?[one.span]:stationSpans(node.slotOffs,node.slots,false,end,node.lineOffs,node.faces,{lat:node.lat,beside:node.beside,tram});
  return {lx:x,ly:y,ways:b.ways,perM:b.perM,plat:node.platform,side:one?.side??0,look,...(spans.length?{spans}:{}),...(way?{way}:{})};
}

/** How far from its spot a station placed on an edge may be found on the tools' map, m */
const PLACED_NEAR_M = 5;

/** The ids of the pieces that touch `node`, a loop's once, from the kept layout: the ghost asks on every pointer move (T-8383). */
const piecesAt=(tk: Tools, w: WorldView, node: number): number[] => [...new Set(layout(tk, w).byNode.get(node))];

/** What a station's box at spot `h` is laid along on the tools' map: the track either way from it, and its outside side
 * on single track; null where the map has no track there */
export function boxParts(tk: Tools, h: Exclude<Snap,{kind:"free"}>): { ways: ArrayLike<number>[]; perM: number; outside: ((sh: PlatformShape) => number) | null } | null {
  const n=tk.pickNet,w=clickWorld();
  if (!n || !w) return null;
  // T-4671: a station inside a piece has no track end at it; the piece it stands in is its one track
  const anchor=h.kind==="node"?w.nodes.get(h.node)?.anchor:undefined;
  const candidates=h.kind==="edge"?[h.edge]:anchor!==undefined&&n.edgePts.has(anchor)?[anchor]:piecesAt(tk,w,h.node);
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
    ? pts ? waysThrough(pts,h.lx,h.ly) : []
    : anchor!==undefined&&candidates[0]===anchor ? []
    : candidates.map((id)=>{ const e=edgeOf(w,id), p=n.edgePts.get(id); return !e||!p?new Float32Array(0):e.a===h.node?p:reversed(p); });
  const ends=candidates.map((id)=>edgeOf(w,id));
  // a snap made before an undo can name track the undo took away: no ghost until the next snap
  if (!ends.length||!ends.every((e):e is TrackEdge=>!!e)) return null;
  // (every track under the platform single)
  const single=ends.every((e)=>e.tracks===1);
  const outside=single?(sh:PlatformShape)=>outsideSide(tk, h,ends,ways,sh):null;
  return {ways,perM,outside};
}

/** The side of its track a station on one-way single track (or single track joining double) draws its one platform, from the same `stationOutside` a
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
  // A new side-platform station on two-way single track gets a loop, with no outside bar.
  if (!anchored && at.some((e) => e.tracks === 1 && !e.oneWay && ((e.a === node ? e.join : e.join >> 2) & 3) === 0)) return 0;
  const others=(n: number): readonly ClockEdge[] => {
    if (n===node) return at;
    const w=clickWorld();
    return w ? piecesAt(tk,w,n).flatMap((id)=>{ const e=h.kind==="edge"&&id===h.edge ? undefined : edgeOf(w,id); return e ? [clock(e)] : []; }) : [];
  };
  return stationOutside(node, platformEdge, others, (n,id)=>{
    if (n===node) return way(n,id);
    const w=clickWorld(), e=w ? edgeOf(w,id) : undefined, p=tk.pickNet?.edgePts.get(id);
    return !e||!p?new Float32Array(0):e.a===n?p:reversed(p);
  }, sh.ax, sh.ay, rightHand.peek()===false);
}

/** The plain-rectangle platform ghost at (lx, ly) along `ways` (the track from the spot each way);
 * `span`: over which tracks of a piece of 3 or more / subset / spread (T-4857, T-5253); `side`: a one-platform box's
 * platform side (T-5891), 0 none. */
export function boxGhost(tk: Tools, lx: number, ly: number, ways: ArrayLike<number>[], perM: number, bad: boolean, plat = tk.platFor(tk.stationSpot()), side = 0, look = newLook(), span: PlatformSpan | null = null, way?: ArrayLike<number>) {
  tk.lastBox=[{lx,ly,ways,perM,plat,side,look,span,...(way?{way}:{})}];
  const shape=ghostShape(tk, lx,ly,ways,perM,plat,side,look,span,way);
  if (!tk.ghost) {
    tk.ghost = svgMark(tk, ["path"], false);
    for (const name of GHOST_LAYERS) tk.ghost.appendChild(document.createElementNS(SVG_NS, "g")).setAttribute("class", name);
  }
  tk.ring.style.display="none";
  tk.ghost.style.display="";
  tk.ghost.setAttribute("class",`station-ghost ${bad?"bad":"ok"}`);
  placeAt(tk.ghost,shape.x,shape.y,0,0,false);
  // (T-3963, T-5253: faint platforms and track preview groups sit above the box)
  const main=tk.ghost.querySelector(":scope > path") as SVGPathElement;
  main.style.display="";
  ghostPath(tk, main,shape);
  for (const name of GHOST_LAYERS) {
    const g=tk.ghost.querySelector(`:scope > g.${name}`)!;
    g.setAttribute("style","display:none");
    g.removeAttribute("clip-path");
  }
  return shape;
}

function stationRingStep(kind: StationKind | "busStop" | null) {
  return kind === "busStop" || kind === "tram" || kind === "cable" ? 0.5 : 1;
}

export function stationRings(tk: Tools, h: Snap | { kind: "busStop"; merc: [number, number] } | null) {
  const at = h && (h.kind === "busStop" ? mercToLocal(...h.merc) : [h.lx, h.ly]);
  const kind = h?.kind === "busStop" ? h.kind : h && stationKind.peek();
  // T-4135: a BRT station has one ring, at the bus corridor's width
  const bus = kind === "bus";
  const unit = at && circleOnScreen([at[0], at[1], bus ? CORRIDOR_M : unitMetres()], (x, y) => tk.screen(x, y), toLngLat, toLocal);
  if (!unit) {
    if (tk.rings) tk.rings.style.display = "none";
    return;
  }
  const step = stationRingStep(kind);
  if (!tk.rings) {
    tk.rings=svgMark(tk, ["circle","text","circle","text"],true);
    tk.rings.setAttribute("class","station-rings");
  }
  const {x:cx,y:cy,r:km1}=unit;
  tk.rings.style.display="";
  placeAt(tk.rings,cx,cy,0,0,false);
  const kids=tk.rings.children;
  for (let i=0;i<2;i++) {
    const r=km1*(bus?1:step*(i+1)), c=kids[i*2], t=kids[i*2+1];
    (c as SVGElement).style.display=(t as SVGElement).style.display=bus&&i?"none":"";
    c.setAttribute("r",String(r));
    t.setAttribute("y",String(-r-3));
    const label=bus?length(CORRIDOR_M):`${tNumber(step*(i+1))} ${unitShort()}`;
    if (t.textContent !== label) t.textContent = label;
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
  // T-5163, T-5253, T-5827: keep a non-joined answer's box and picked tracks (accepted or refused, drawn where they were asked)
  // further along the same track & lateral lane (`PICK_KEEP_PX`), so sliding fast along a bundle or into a refused zone never
  // drops them between worker replies
  const pickEntryAt=(s:Spot)=>{
    const r=tried.get(id(s));
    if (!r || !(r.pick || r.boxes)) return undefined;
    const d=distPx(r,s);
    if (d<=KNOWN_PX) return r;
    const joined=!!r.pick && r.pick.length>=STATION_PICK_HEADER && r.pick[PICK_HDR.joined]>=0;
    return !joined && d<=PICK_KEEP_PX && r.pk===lateralKey(tk,s) ? r : undefined;
  };
  // (T-3963, T-4849, T-5163: an answer stands for the lateral lane it was asked on; moving laterally across tracks
  // immediately re-checks)
  const known=(s:Spot)=>{ const r=answerAt(s); return r && r.pk===lateralKey(tk,s) ? r.issues : undefined; };
  const likely=(s:Spot)=>answerAt(s)?.issues;
  const cand=(s:Spot):Candidate=>s.kind==="node"?{kind:"node",node:s.node}:{kind:"edge",edge:s.edge,frac:fractionAlong(n.edgePts.get(s.edge)??[],s.lx,s.ly)};
  return {spots,platform,lay,id,tried,answerAt,pickEntryAt,known,likely,cand};
}

/** The ghost's guess for the pointer's spots under `key`, from the answers kept and the layout. */
function guessFor(tk: Tools, key: string, r: ReturnType<typeof ghostReads>): Verdict {
  const {spots,platform,lay,pickEntryAt,likely,cand}=r;
  const g=likelyFirst(spots,(s)=>likely(s)||layoutIssues(cand(s),platform,lay));
  const was=tk.shown, h=tk.hover;
  const nearShown = (maxPx: number) => {
    const at = was?.spot;
    if (!at || !h) return false;
    const [ax, ay] = tk.screen(at.lx, at.ly), [bx, by] = tk.screen(h.lx, h.ly);
    return Math.hypot(ax - bx, ay - by) <= maxPx;
  };
  const target=g.spot??spots[0];
  const pe=target?pickEntryAt(target):undefined;
  const guess:Verdict={key,spot:target,ok:!!g.spot,why:g.spot?"":describeIssues(g.issues,undefined,true)||tr("tools.cannotPlace"),pick:pe?.pick,boxes:pe?.boxes,island:pe?.island,...(g.spot?{}:markOf(g.issues))};
  if (spots.length<HOLD_AT || (g.spot?likely(g.spot)===null:spots.every((s)=>likely(s)))) {
    // Keep a prior refusal red while sliding along an unconfirmed spot so the ghost does not flicker blue-red between worker replies.
    if (guess.ok && g.spot && likely(g.spot)===undefined && was && !was.ok && nearShown(PICK_KEEP_PX)) {
      return {...guess,ok:false,why:was.why,mark:was.mark,held:true};
    }
    // T-6067: the page's own guess of a refusal for room can't name what changes at a joint, so near a shown one it
    // keeps the worker's words and mark until the worker answers for this spot
    if (!guess.ok && target && likely(target)===undefined && g.issues.some((k)=>k.startsWith("PlatformRoom:")) && was && !was.ok && was.mark && nearShown(PICK_KEEP_PX)) {
      return {...guess,why:was.why,mark:was.mark,held:true};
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
  const r=ghostReads(tk, h, w, n), {spots,platform,id,tried,known}=r;
  const guess=guessFor(tk, key, r);
  tk.guess=guess;
  if (tk.clickOnWay()) return;
  const one=tk.pickAt();
  const atOf=(s:Spot)=>s.kind==="node"?{kind:"node" as const,node:s.node,...one}:{kind:"edge" as const,edge:s.edge,...tk.pack(s.lx,s.ly),...one};
  // the first spot's answer is the box drawn when every spot is refused, so it is asked at each spot as an accepted
  // one is (T-5882); a later track refused a few px away on the same lateral lane is not asked again, so each move
  // costs one check whether the track is refused or accepted
  const trial=(s:Spot)=>{
    const k=s===spots[0]?undefined:known(s);
    if (k) return Promise.resolve(k);
    const pk=lateralKey(tk, s);
    return new Promise<string[]|null>((res)=>tk.client.checkStation(atOf(s),platform,(ok,issues,_cost,pick,boxes,_drawn,island)=>{
      // refusals the layout explains depend on the spot; the layout finds those itself, so they are kept without a
      // verdict (the box and picked tracks still stand) (T-1870)
      const stands=ok || !issues.every((i)=>layoutIssue(i));
      tried.set(id(s),{issues:ok?null:stands?issues:undefined,lx:s.lx,ly:s.ly,pick,boxes,island,pk});
      res(ok?null:issues);
    }));
  };
  const stale=()=>key!==tk.guess?.key || tk.clickOnWay();
  void firstAccepted(spots,trial,stale).then(({spot,issues})=>{
    // T-4870, T-5163: even when a newer pointer move arrived while the worker was running, the callback has updated
    // `tried` — refresh the active guess immediately so the ghost snaps and highlights tracks while sliding
    if (stale()) return void refreshGuess(tk);
    const why=spot?"":describeIssues(issues,undefined,true)||tr("tools.cannotPlace");
    const ansSpot=spot??(guess.held?spots[0]:guess.spot);
    const entry=ansSpot?tried.get(id(ansSpot)):undefined;
    tk.answer={key,spot:ansSpot,ok:!!spot,why,pick:entry?.pick,boxes:entry?.boxes,island:entry?.island,...(spot?{}:markOf(issues))};
    if (tool.peek()==="station" && !sameVerdict(tk.answer, guess)) tk.place();
  });
}

/** Whether two verdicts draw the same ghost, tag and mark. */
function sameVerdict(a: Verdict, b: Verdict): boolean {
  return a.held===b.held && a.ok===b.ok && a.why===b.why && a.spot===b.spot && a.pick===b.pick && a.boxes===b.boxes && a.island===b.island && a.mark?.[0]===b.mark?.[0] && a.mark?.[1]===b.mark?.[1];
}

/** T-6067: where the room refusal of `kinds` runs into (`roomMarks`, the first on the map), local units, as a
 * `Verdict`'s `mark`. */
function markOf(kinds: string[]): Pick<Verdict, "mark"> {
  const nodes=world.peek()?.nodes, n=roomMarks(kinds).map((at)=>nodes?.get(at)).find((x)=>x!==undefined);
  return n ? {mark:toLocal(n.lng,n.lat)} : {};
}

/** T-4870, T-5163: refresh the current unanswered guess once a worker reply for an earlier spot updates `tried`,
 * so track highlights, span and held ghosts snap immediately while sliding instead of waiting for the pointer to stop. */
function refreshGuess(tk: Tools) {
  const g=tk.guess, h=tk.hover, w=clickWorld(), n=tk.pickNet;
  if (!g || tk.answer?.key===g.key || !h || h.kind==="free" || !w || !n || tk.altsKey(h)!==g.key) return;
  const next=guessFor(tk, g.key, ghostReads(tk, h, w, n));
  if (sameVerdict(next, g)) return;
  tk.guess=next;
  if (tool.peek()==="station") tk.place();
}

export function layout(tk: Tools, w: NonNullable<ReturnType<typeof world.peek>>) {
  if (tk.lay?.version===w.version) return tk.lay;
  const net=tk.pickNet, marks=net?.marks, crossings=new Map<number, number[]>(), ramps=new Map<number, [number, number][]>();
  const inside=new Map<number, TrackNode[]>(), anchors=new Map<number, [number, number][]>();
  for (const n of w.nodes.values()) if (n.anchor!==undefined && n.platform>0) inside.set(n.anchor,[...(inside.get(n.anchor)??[]),n]);
  const lay=layoutOf(w.edges,w.nodes,{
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
