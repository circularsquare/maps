// T-2891: the stops of a bus line placed by hand, edited on the map with a train's stop markers
// (map/stopMarkers.ts, the same marks and tag) while the line tool has the line. A stop is a disc;
// along the route a hollow marker follows the pointer. Stops go only on the route (T-2982): a station
// has no mark and takes no click, and the route within reach of one offers the station's stop, the
// marker snapping to where the route passes nearest it; away from stations, so does another bus line's
// stop within `BUS_XFER_M` of the route (T-2992), its line named in the tag. Like the train markers they take no pointer
// events: map/tools.ts calls `hover` and `click`.

import { effect, untracked } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { lineDraft, stopEditing } from "../game/ui";
import { edit, stationNames, world } from "../game/world";
import { editsOut, editsSentCount } from "../game/pending";
import { gameStamp, queryClock } from "../workers/clockClient";
import type { ClockBus } from "../workers/protocol";
import { createSimStore } from "./askSim";
import { clickWorld } from "./clickMap";
import { toMerc01 } from "./geo";
import { BUS_XFER_M } from "../game/busLinks";
import { metresBetween } from "../game/frame";
import { tagLines } from "./labelLayout";
import type { Overlay } from "./overlay";
import { sizeAt } from "./stopMarkers";
import { LONG_PRESS_MS, suppressTap, TOUCH_SLOP_PX, touchInput } from "./touch";
import { halfFill, headingAtPlane } from "./halfDot";
import { against, applyTry, landingOf, needsSimTry, pickOnRoute, StopTurn, tagRows, type BlockedHit, type Landing, type Meeting, type RouteHit, type RoutePosition, type StationPass, type StopHit, type StopSpan, type TryResult } from "./busStopPick";

/** The route takes a click this near, CSS px. */
const ROUTE_SLOP_PX = 8;

/** What is under the pointer: a point of the route (`name` the station whose stop it would be; `unbuilt` true when skipped) */
type Hit =
  | { kind: "end" }
  | StopHit
  | RouteHit
  | BlockedHit;

/** A mark on the map: where it is and what a click on it does. */
interface Item {
  mx: number;
  my: number;
  on: boolean;
  el: HTMLDivElement;
  /** on screen at the last `place` */
  sx: number;
  sy: number;
  shown: boolean;
  hit: Hit;
  /** T-3142: the plane heading of the buses here when the line serves this stop one way (`LineStats.oneWayAt`) */
  way?: { x: number; y: number; heading: number };
}

const metres = (a: { lng: number; lat: number }, b: { lng: number; lat: number }) => metresBetween(a.lng, a.lat, b.lng, b.lat);

/** An answer of `bus_stop_try`: verdict, x, y, longitude, latitude. */
function landing([verdict, x, y, lng, lat]: ArrayLike<number> & Iterable<number>): Landing {
  if (verdict === 1 || verdict === 2) return { goes: false, why: verdict === 1 ? "station" : "close" };
  const [mx, my] = toMerc01(lng, lat);
  return { goes: true, x, y, mx, my, both: verdict === 3 };
}

const tryVersion = () => {
  const v = clickWorld()?.version;
  // Combine world version with editsSentCount so empty-patch edits immediately invalidate cached answers.
  return v === undefined ? undefined : v * 0x1000000 + (editsSentCount() & 0xffffff);
};

/** What a shift click does on a placed stop, by `turnKey`. */
const turnTry = createSimStore<string, StopTurn>(async (keys) => {
  const [line, x, y] = keys[0].split("|").map(Number);
  const d = await queryClock({ what: "busStopTry", line, x, y, turn: true });
  return d?.length ? new Map([[keys[0], d[0] as StopTurn]]) : null;
}, tryVersion);
const turnKey = (line: number, hit: StopHit) => `${line}|${hit.x}|${hit.y}`;

const stopTry = createSimStore<string, TryResult>(async (keys) => {
  const k = keys[0];
  const [line, x, y, exact, st, toward] = k.split("|").map(Number);
  const d = await queryClock({
    what: "busStopTry",
    line,
    x,
    y,
    toward,
    ...(exact ? { exact: true } : {}),
    ...(st >= 0 ? { station: st } : {}),
  });
  if (!d || d.length < 5) return null;
  return new Map([[k, { click: landing(d.subarray(0, 5)), shift: d.length < 10 ? undefined : landing(d.subarray(5)) }]]);
}, tryVersion);

const tryKey = (line: number, hit: RouteHit) => `${line}|${hit.x}|${hit.y}|${hit.exact ? 1 : 0}|${hit.station ?? -1}|${hit.toward.toFixed(2)}`;

/** The point `k` of the way along route stretch `i`. */
function routePoint(bus: ClockBus, i: number, k: number): RoutePosition {
  const r = bus.route, ll = bus.routeLL;
  return {
    along: i + k,
    heading: Math.atan2(r[2 * i + 3] - r[2 * i + 1], r[2 * i + 2] - r[2 * i]),
    x: r[2 * i] + k * (r[2 * i + 2] - r[2 * i]), y: r[2 * i + 1] + k * (r[2 * i + 3] - r[2 * i + 1]),
    lng: ll[2 * i] + k * (ll[2 * i + 2] - ll[2 * i]), lat: ll[2 * i + 1] + k * (ll[2 * i + 3] - ll[2 * i + 1]),
  };
}

type Projection = { i: number; k: number; distance: number };
const projection = (): Projection => ({ i: 0, k: 0, distance: Infinity });

function projectSegment(r: number[], i: number, p: { x: number; y: number }, best: Projection) {
  const x = p.x - r[i], y = p.y - r[i + 1], dx = r[i + 2] - r[i], dy = r[i + 3] - r[i + 1];
  const l2 = dx * dx + dy * dy;
  const k = l2 ? Math.max(0, Math.min(1, (x * dx + y * dy) / l2)) : 0;
  const d = Math.hypot(k * dx - x, k * dy - y);
  if (d < best.distance) {
    best.i = i / 2;
    best.k = k;
    best.distance = d;
  }
}

export class BusStopMarkers {
  private box: HTMLDivElement;
  private tag: HTMLDivElement;
  private ghost: HTMLDivElement;
  private ghostAt: [number, number] | null = null;
  private line: number | null = null;
  private bus: ClockBus | null = null;
  private items: Item[] = [];
  private pool: HTMLDivElement[] = [];
  private span: StopSpan = { first: 0, last: Infinity };
  private merc = new Float64Array(0);
  private size = 0;
  private scratch: [number, number] = [0, 0];
  private names = new Map<string, string>();
  /** each pass of the route within reach of a station, at its route point, including unbuilt stations */
  private reachOn: StationPass[] = [];
  /** T-2992: other bus lines' stops near enough the route to change at, each at the route's point
   * nearest it, with the line's name */
  private meetOn: Meeting[] = [];
  private hoverSeq = 0;
  private loadedSent = 0;
  /** the route ends where it starts, so some of it may be driven one way only */
  private closed = false;
  private shift = false;
  /** the pointer is over the map */
  private over = false;
  private press: { x: number; y: number; timer: number } | null = null;
  private fingers = new Set<number>();

  /** `hoverAgain`: the page's hover of the map at the pointer's last place. */
  constructor(private map: MlMap, private overlay: Overlay, private hoverAgain: () => void) {
    this.box = document.createElement("div");
    this.box.className = "stop-marks";
    this.box.style.display = "none";
    this.ghost = document.createElement("div");
    this.ghost.className = "stop-mark route"; // i18n-ignore: diagnostics, not shown to players
    this.ghost.style.display = "none";
    this.box.appendChild(this.ghost);
    this.tag = document.createElement("div");
    this.tag.className = "tool-tag stop-tag";
    this.tag.style.display = "none";
    map.getContainer().append(this.box, this.tag);
    map.getContainer().addEventListener("mouseleave", () => this.leave());
    map.getContainer().addEventListener("pointerdown", (e: PointerEvent) => this.pressDown(e), true);
    addEventListener("pointermove", (e) => {
      if (this.press && Math.hypot(e.clientX - this.press.x, e.clientY - this.press.y) > TOUCH_SLOP_PX) this.pressEnd();
    });
    for (const up of ["pointerup", "pointercancel"] as const) addEventListener(up, (e) => { this.fingers.delete(e.pointerId); this.pressEnd(); });
    // No pointer follows a finger's pan, so a tapped tag would stay behind.
    map.on("movestart", () => { if (touchInput.peek()) { this.hoverSeq++; this.hideTag(); } });
    overlay.afterMapFrame.push(() => this.place());
    effect(() => {
      const id = stopEditing.value ? lineDraft.value.line : null;
      const w = world.value;
      const l = id !== null && w ? w.save.lines.find((x) => x.num === id) : undefined;
      const bus = l && w ? w.lineStats[l.id]?.bus : undefined;
      this.load(l && bus?.hand ? l.num : null, bus ?? null, l?.colour, l && w ? w.lineStats[l.id]?.oneWayAt : undefined);
    });
  }

  /** Whether a by-hand bus line is being edited, so these markers have the clicks. */
  get active() {
    return this.line !== null;
  }

  private load(line: number | null, bus: ClockBus | null, colour?: string, oneWay: Record<string, number> = {}) {
    if (line !== this.line) this.hoverSeq++;
    const changed = line !== null && bus !== this.bus;
    this.line = line;
    this.loadedSent = editsSentCount() - editsOut();
    this.bus = line === null ? null : bus;
    this.box.style.display = line === null ? "none" : "";
    if (colour) this.box.style.setProperty("--c", colour);
    this.items.forEach((m) => { m.el.style.display = "none"; });
    this.items = [];
    if (line === null || !bus) {
      this.leave();
      return;
    }
    const names = stationNames(world.peek()!);
    const r = bus.route;
    const closed = r.length >= 8 && r[0] === r[r.length - 2] && r[1] === r[r.length - 1];
    this.closed = closed;
    const first = !closed && !bus.firstOff ? bus.stops[0] : undefined;
    const last = !closed ? bus.stops[bus.stops.length - 1] : undefined;
    const start = projection(), end = projection();
    const merc = new Float64Array(bus.routeLL.length);
    for (let i = 0; i + 1 < bus.routeLL.length; i += 2) {
      const [mx, my] = toMerc01(bus.routeLL[i], bus.routeLL[i + 1]);
      merc[i] = mx;
      merc[i + 1] = my;
      // A station can move an end inward. Take the first and last occurrence on folded routes.
      if (i === 0) continue;
      if (first && first.station >= 0 && start.distance > 0) projectSegment(r, i - 2, first, start);
      if (last && last.station >= 0 && end.distance > 0) projectSegment(r, r.length - 2 - i, last, end);
    }
    this.span = { first: start.i + start.k, last: end.distance === Infinity ? Infinity : end.i + end.k };
    this.merc = merc;
    this.names = names;
    this.reachOn = bus.reach.map((s) => ({ p: { x: s.x, y: s.y, lng: s.lng, lat: s.lat }, node: s.node, unbuilt: s.unbuilt }));
    this.meetOn = [];
    const w = world.peek()!;
    for (const o of w.save.lines) {
      const ob = w.lineStats[o.id]?.bus;
      if (o.num === line || !ob || ob.ferry) continue;
      for (const s of ob.stops) {
        if (s.station >= 0) continue;
        // the nearest point of the route, and the nearest on a road driven the other way, which may face it
        const at = projection();
        for (let i = 0; i + 3 < r.length; i += 2) projectSegment(r, i, s, at);
        const near = routePoint(bus, at.i, at.k), facing = projection();
        for (let i = 0; i + 3 < r.length; i += 2) if (against(near.heading, routePoint(bus, i / 2, 0).heading)) projectSegment(r, i, s, facing);
        for (const p of facing.distance < Infinity ? [near, routePoint(bus, facing.i, facing.k)] : [near]) {
          if (metres(p, s) <= BUS_XFER_M) this.meetOn.push({ p, stop: s, name: o.name });
        }
      }
    }
    const add = (lng: number, lat: number, on: boolean, hit: Hit, way?: Item["way"]) => {
      const [mx, my] = toMerc01(lng, lat);
      const el = this.pool[this.items.length] ?? (this.pool[this.items.length] = this.box.appendChild(document.createElement("div")));
      el.className = "stop-mark " + (on ? "on" : "route");
      el.style.background = "";
      this.items.push({ mx, my, on, el, sx: 0, sy: 0, shown: false, hit, way });
    };
    // T-3123: a loop keeps one stop between its ends (on a route that loops back, maybe a stop on both passes)
    const between = bus.stops.slice(1, -1);
    // key by point on the route so two passes of one station (>= 1 km apart) count as two stops, while a loop-back's two passes share one point
    const place = (s: ClockBus["stops"][number]) => `${Math.round(s.x)},${Math.round(s.y)}`;
    const lastOne = closed && new Set(between.map(place)).size === 1;
    // T-4380: the route's start is a stop to take out like another, on a line that is no loop and keeps two stops after
    const startGoes = !closed && bus.stops.length >= 3;
    bus.stops.forEach((s, i) => {
      const end = (i === 0 && !startGoes) || i === bus.stops.length - 1;
      const heading = oneWay[String(s.id)];
      add(s.lng, s.lat, true, end ? { kind: "end" } : { kind: "stop", x: s.x, y: s.y, name: names.get(String(s.station)), oneWay: heading !== undefined, stays: lastOne }, heading === undefined ? undefined : { x: s.x, y: s.y, heading });
    });
    this.place();
    this.overlay.invalidate();
    // what the tag says of the stop under the pointer has changed with it, by a click there or an undo
    if (changed && this.over) untracked(this.hoverAgain);
  }

  /** Move the marks to the camera: after each MapLibre frame and each change. */
  place() {
    if (this.line === null || !this.overlay.camMatrix) return;
    const size = Math.round(sizeAt(this.map.getZoom()));
    if (size !== this.size) {
      this.size = size;
      this.box.style.setProperty("--ms", size + "px");
    }
    const p = this.scratch;
    for (const m of this.items) {
      this.overlay.mercToScreen(m.mx, m.my, p);
      const on = p[0] > -size && p[1] > -size && p[0] < this.overlay.cssW + size && p[1] < this.overlay.cssH + size;
      if (on !== m.shown) {
        m.el.style.display = on ? "" : "none";
        m.shown = on;
      }
      if (!on) continue;
      m.sx = p[0];
      m.sy = p[1];
      m.el.style.transform = `translate(${Math.round(p[0])}px, ${Math.round(p[1])}px)`;
      if (m.way) m.el.style.background = halfFill(headingAtPlane(this.overlay, m.way.x, m.way.y, m.way.heading));
    }
    if (this.ghostAt) {
      this.overlay.mercToScreen(this.ghostAt[0], this.ghostAt[1], p);
      this.ghost.style.transform = `translate(${Math.round(p[0])}px, ${Math.round(p[1])}px)`;
    }
  }

  /** The point of the route nearest a map point (CSS px) within the slop: which stretch, how far along it. */
  private routeAt(px: number, py: number): [number, number] | null {
    const m = this.merc, p = this.scratch;
    let best = ROUTE_SLOP_PX * ROUTE_SLOP_PX, at: [number, number] | null = null;
    this.overlay.mercToScreen(m[0], m[1], p);
    let [ax, ay] = p;
    for (let i = 1; i < m.length >> 1; i++) {
      this.overlay.mercToScreen(m[2 * i], m[2 * i + 1], p);
      const [bx, by] = p;
      const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
      const k = l2 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l2)) : 0;
      const ex = ax + k * dx - px, ey = ay + k * dy - py, d2 = ex * ex + ey * ey;
      if (d2 < best) (best = d2), (at = [i - 1, k]);
      (ax = bx), (ay = by);
    }
    return at;
  }

  /** `exact` (T-4069, Ctrl or Cmd held): the stop goes where the route is nearest the pointer, taking no station's
   * place and no other line's. */
  private pick(px: number, py: number, exact = false): Exclude<Hit, BlockedHit> | null {
    const bus = this.bus;
    if (!bus) return null;
    let best: Item | null = null, bestD = Infinity;
    for (const m of this.items) {
      if (!m.shown) continue;
      const d = Math.hypot(m.sx - px, m.sy - py);
      if (d > this.size / 2 + 2) continue;
      if (d < bestD) (best = m), (bestD = d);
    }
    if (best && best.hit.kind !== "blocked") return best.hit;
    const at = this.routeAt(px, py);
    if (!at) return null;
    return pickOnRoute(this.reachOn, this.meetOn, this.names, routePoint(bus, ...at), this.span, exact);
  }

  private showHit(hit: Hit | null, px: number, py: number) {
    const rows = !hit || hit.kind === "end" ? [] : tagRows(hit, this.shift, touchInput.peek());
    this.ghostAt = hit?.kind === "route" ? [hit.mx, hit.my] : null;
    this.ghost.style.display = this.ghostAt ? "" : "none";
    const refused = hit?.kind === "stop" && this.shift && hit.turn === StopTurn.Blocked;
    this.map.getCanvas().style.cursor = (hit?.kind === "stop" && rows.length && !refused) || hit?.kind === "route" ? "pointer" : "crosshair";
    if (!hit || !rows.length) return this.hideTag();
    const name = "name" in hit && hit.name ? [hit.name] : [];
    tagLines(this.tag, [...name, ...rows]);
    this.tag.style.display = "";
    this.tag.style.transform = `translate(${Math.round(px + 14)}px, ${Math.round(py + 12)}px)`;
    this.place();
  }

  /** The pointer moved over the map: the follower along the route, the tag and the cursor. */
  hover(px: number, py: number, exact: boolean, shift: boolean) {
    const seq = ++this.hoverSeq;
    this.shift = shift;
    this.over = true;
    const hit = this.pick(px, py, exact), line = this.line, game = gameStamp.peek();
    const current = () => this.hoverSeq === seq && this.line === line && gameStamp.peek() === game;
    if (!hit || hit.kind === "end" || line === null || !this.bus) return this.showHit(hit, px, py);
    if (hit.kind === "stop") {
      const key = turnKey(line, hit), show = () => this.showHit({ ...hit, turn: turnTry.get(key) }, px, py);
      show();
      if (turnTry.get(key) === undefined && !touchInput.peek()) turnTry.ask([key], () => { if (current()) show(); });
      return;
    }
    const stale = editsSentCount() !== this.loadedSent;
    // away from other stops a route that is no loop is driven both ways
    if (!stale && !this.closed && !needsSimTry(this.bus, this.reachOn, hit)) return this.showHit({ ...hit, shift: "one" }, px, py);
    const key = tryKey(line, hit);
    const cached = stopTry.get(key);
    if (cached) return this.showHit(applyTry(hit, cached, shift), px, py);
    if (!stale && !needsSimTry(this.bus, this.reachOn, hit)) this.showHit(hit, px, py);
    stopTry.ask([key], () => {
      const res = current() ? stopTry.get(key) : undefined;
      if (res) this.showHit(applyTry(hit, res, shift), px, py);
    });
  }

  /** Holding a finger on a stop or the route does what a shift click does. */
  private pressDown(e: PointerEvent) {
    if (e.pointerType !== "touch") return;
    this.fingers.add(e.pointerId);
    this.pressEnd();
    if (this.fingers.size > 1 || !this.active || e.target !== this.map.getCanvas()) return;
    const box = this.map.getContainer().getBoundingClientRect();
    const px = e.clientX - box.left, py = e.clientY - box.top;
    const hit = this.pick(px, py);
    if (!hit || hit.kind === "end") return;
    const timer = window.setTimeout(() => {
      this.press = null;
      navigator.vibrate?.(15);
      suppressTap();
      void this.click(px, py, false, true);
    }, LONG_PRESS_MS);
    this.press = { x: e.clientX, y: e.clientY, timer };
  }

  private pressEnd() {
    if (this.press) window.clearTimeout(this.press.timer);
    this.press = null;
  }

  /** A click on the map. */
  async click(px: number, py: number, exact = false, shift = false) {
    const seq = this.hoverSeq;
    const hit = this.pick(px, py, exact);
    if (this.line === null || !this.bus || !hit || hit.kind === "end") {
      this.hideTag();
      return;
    }
    const line = this.line, game = gameStamp.peek();
    if (hit.kind === "stop") {
      this.hideTag();
      let turn: StopTurn = StopTurn.None;
      if (shift) {
        const key = turnKey(line, hit);
        if (turnTry.get(key) === undefined && !(await turnTry.wait([key]))) return;
        turn = turnTry.get(key) ?? StopTurn.Blocked;
        if (gameStamp.peek() !== game) return;
      }
      if (turn === StopTurn.Blocked) {
        if (this.line === line && this.hoverSeq === seq) this.showHit({ kind: "blocked", why: "close", name: hit.name }, px, py);
      } else if (turn !== StopTurn.None) void edit({ op: "busHandStop", line, x: hit.x, y: hit.y, on: false, shift: true });
      else if (!hit.stays) void edit({ op: "busHandStop", line, x: hit.x, y: hit.y, on: false });
      return;
    }
    const key = tryKey(line, hit);
    let res = stopTry.get(key);
    if (!res) {
      if (!(await stopTry.wait([key]))) return;
      if (gameStamp.peek() !== game) return;
      res = stopTry.get(key);
      if (!res) return;
    }
    const resolved = applyTry(hit, res, shift);
    const canShow = this.line === line && this.hoverSeq === seq;
    if (resolved.kind === "blocked") {
      if (canShow) this.showHit(resolved, px, py);
      return;
    }
    if (canShow) this.hideTag();
    const one = shift && res.shift === landingOf(res, shift);
    void edit({ op: "busHandStop", line, x: hit.x, y: hit.y, on: true, exact: hit.exact, station: hit.station, ...(one ? { shift: true, toward: hit.toward } : {}) });
  }

  private hideTag() {
    this.tag.style.display = "none";
  }

  private leave() {
    this.hoverSeq++;
    this.pressEnd();
    this.over = false;
    this.hideTag();
    this.ghostAt = null;
    this.ghost.style.display = "none";
  }
}
