// Stop editing on the map (T-233, docs/ui-building.md): while a line's stops are being edited every
// station carries a round toggle marker over everything else. A stop is a disc in the line's
// colour inside a white ring inside a dark one (no check, T-239); the others are hollow, with no
// line colour at all (a plain grey ring, T-476). Stations a stop can be added at without changing
// the line's path (on it, or past an end on track it can carry on over, T-237) are drawn on top, a
// little smaller than the stops. The tiers are the clock worker's, from the line tool's own search
// (`TrackApi::marker_tiers`, followed by `TrackApi::loop_tiers` for loop offers). The rest sit behind, smaller and greyer still: either joined to the
// route by track (a click adds the stop and the route changes) or not joined at all (a click says
// why it cannot be added).
//
// The markers are plain DOM over the map and take no pointer events: the map's own click and
// mousemove (main.ts -> map/tools.ts) call `pick`, `hover` and `activate` here, so the wheel and
// dragging still reach the map under a marker. A click adds or removes a stop and nothing else; a right
// click, or a finger held on a marker, closes or opens a loop or turns the line round one (T-3109). Everything else the mode changes (the demand views
// hidden, other lines dimmed) is a class on the page and one renderer option (main.ts, style.css).

import { t } from "../i18n";
import { effect } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { levelLabel } from "../game/format";
import { shapeOf } from "../game/lineShapeState";
import { sortLines } from "../game/placeLineOrder";
import { compass } from "../game/oneTrack";
import { inkOn, levelColour } from "../game/palette";
import { planStopsOf, type LineInput, type LineVia, type TrackEdge, type WorldView } from "../game/types";
import { exactRowAdd, lineDraft, loopTap, newLine, platformButtons, stopEditing } from "../game/ui";
import { noRoomForCrossovers } from "../game/issues";
import { say, world } from "../game/world";
import { bulletNode } from "../game/bullet";
import { exactRows } from "../game/exactRows";
import { lineDrawnReversed } from "../game/northUp";
import { halfFill } from "./halfDot";
import { headingOnScreen } from "./stopHeading";
import { CHEV_PX_PER_UNIT, headingChevron } from "./trackTagRows";
import { slotLines } from "./trackStrokes";
import { fractionAlong, pointAlong } from "./stationSnap";
import { editsSentCount } from "../game/pending";
import { gameStamp, queryClock } from "../workers/clockClient";
import { GapFlash } from "./gapFlash";
import { hoverStop, hoverTier } from "./lineToolAhead";
import { tagLines } from "./labelLayout";
import type { Overlay } from "./overlay";
import { hot, onHot, setToolHot } from "./hovered";
import { setGrabbing } from "./nodeDrag";
import { buildVisitLabels, platsFit, resolveOverlaps, stationCircles, trackNumber, type CircleItem, type CirclePlat } from "./stopCircleLayout";
import { touchInput } from "./touch";

type ViaHit = { edge: number; slot: number; at: number };

/** How a station stands to the line being edited. */
export type StopTier =
  /** the line stops here */
  | "on"
  /** adding it keeps the line's path: on track the route passes over, or past an end (T-237) */
  | "route"
  /** joined to the route by track, off it: adding it changes the route */
  | "reroute"
  /** no track joins it to the line */
  | "cut"
  /** a train line reaches it only over tram track (T-3889) */
  | "tram"
  /** a ferry port, which only ferry lines stop at (T-3911) */
  | "port"
  /** track joins it to the line, but one-way track direction blocks it (T-5193) */
  | "oneWay"
  /** adding it makes the line's trains reverse at a station where they did not (T-797) */
  | "reverse"
  /** the first stop, where a right click closes the line into a loop (T-798) */
  | "close"
  /** a loop's first stop, where a right click opens it */
  | "open"
  /** the stop before a loop of track at an end of the line, where a right click turns the line round it (T-3021) */
  | "turn"
  /** that stop on a line so turned, where a right click opens it again */
  | "unturn";

/** Marker diameter by zoom, CSS px. */
const SIZE: [number, number][] = [[9, 9], [12, 14], [14, 20], [16, 24]];
/** Reachable stations on the route are this much of a stop's marker (T-239), the ones behind them
 * this much (style.css repeats both). */
export const NEAR_SCALE = 0.8;
const FAR_SCALE = 0.65;
/** T-3139: a one-way stop's chevron, its 16 px drawing scaled, and from the dot's edge to its middle, CSS px */
const CHEV_SCALE = 1.125;
const CHEV_GAP = 7;
/** T-5293: the chevron inside a platform circle, its 16 px drawing scaled per px of the circle's diameter */
const PLAT_CHEV = 0.85 / 20;
const REASON_MS = 4000;
/** T-3109: a finger held this long on a marker is a right click; it may move this far, CSS px */
const LONG_PRESS_MS = 500;
const PRESS_SLOP_PX = 8;
/** the tiers a plain click refuses */
const NO_CLICK_TIERS: ReadonlySet<StopTier> = new Set(["cut", "tram", "port", "oneWay"]);
/** the tiers whose right click does something */
const LOOP_TIERS: ReadonlySet<StopTier> = new Set(["close", "open", "turn", "unturn"]);

export function sizeAt(zoom: number): number {
  if (zoom <= SIZE[0][0]) return SIZE[0][1];
  for (let i = 1; i < SIZE.length; i++) {
    if (zoom <= SIZE[i][0]) {
      const [z0, s0] = SIZE[i - 1], [z1, s1] = SIZE[i];
      return s0 + ((s1 - s0) * (zoom - z0)) / (z1 - z0);
    }
  }
  return SIZE[SIZE.length - 1][1];
}

const TIER_NAMES: StopTier[] = ["on", "route", "reroute", "cut", "reverse", "close", "open", "turn", "unturn", "tram", "port", "oneWay"];

/**
 * The tiers as the clock worker works them out (`TrackApi::marker_tiers` + `TrackApi::loop_tiers`, T-237, T-5794): per station node
 * its tier, 0 on, 1 route, 2 reroute, 3 cut, 4 reverse, 5 close, 6 open, 7 turn, 8 unturn, 9 tram, 10 port, 11 oneWay, and for 4
 * the station trains would reverse at (T-797), from the same search a click makes, so a station past
 * an end that the line can carry on to is on route. Passing `into` overlays `loop_tiers` onto an existing map.
 */
function tiersFrom(d: Float64Array, w: WorldView, revAt: Map<string, string>, into?: Map<string, StopTier>): Map<string, StopTier> {
  const byNum = new Map(w.save.stations.map((s) => [s.num, s.id]));
  const out = into ?? new Map<string, StopTier>();
  if (!into) revAt.clear();
  for (let i = 0; i + 2 < d.length; i += 3) {
    const id = byNum.get(d[i]);
    if (id === undefined) continue;
    out.set(id, TIER_NAMES[d[i + 1]] ?? "cut");
    // a node that is no station is a bare track end (T-797 B3): ""
    if (d[i + 1] === 4) revAt.set(id, byNum.get(d[i + 2]) ?? "");
  }
  return out;
}

/**
 * A first estimate of each station's tier for a line, shown until the clock worker's answer
 * (`tiersFrom`) lands: the line's own stops, then the stations on nodes its route passes (the
 * edges that list the line), then the stations on the same track network as its stops, and the
 * rest. A line with no route yet (fewer than two stops) has nothing to stay on, so what joins its
 * stops is as good as on route; a line with no stops takes any station.
 */
function stopTiers(w: WorldView, line: LineInput): Map<string, StopTier> {
  const out = new Map<string, StopTier>();
  const plan = planStopsOf(line);
  const stops = new Set(plan);
  const adj = new Map<number, number[]>();
  const routeNodes = new Set<number>();
  for (const e of w.edges) {
    (adj.get(e.a) ?? adj.set(e.a, []).get(e.a)!).push(e.b);
    (adj.get(e.b) ?? adj.set(e.b, []).get(e.b)!).push(e.a);
    if (e.lines.includes(line.id)) {
      routeNodes.add(e.a);
      routeNodes.add(e.b);
    }
  }
  // the track network the stops lie on
  const joined = new Set<number>();
  const queue = plan.map(Number);
  for (const n of queue) joined.add(n);
  for (let k = 0; k < queue.length; k++)
    for (const m of adj.get(queue[k]) ?? []) if (!joined.has(m)) (joined.add(m), queue.push(m));
  const hasRoute = plan.length >= 2 && routeNodes.size > 0;
  const n = plan.length;
  const loop = n >= 3 && plan[0] === plan[n - 1];
  for (const s of w.save.stations) {
    if (s.port) out.set(s.id, "port");
    else if (loop && s.id === plan[0]) out.set(s.id, "open");
    else if (stops.has(s.id)) out.set(s.id, "on");
    else if (!plan.length) out.set(s.id, "route");
    else if (hasRoute) out.set(s.id, routeNodes.has(s.num) ? "route" : joined.has(s.num) ? "reroute" : "cut");
    else out.set(s.id, joined.has(s.num) ? "route" : "cut");
  }
  return out;
}

/** T-4929: a waypoint's dot, with the drawn line it was last placed on (a track of a piece of several is found by its slot) */
interface ViaMark extends Mark { src?: unknown; edge?: unknown; at?: number; pos?: [number, number] }

interface Mark {
  el: HTMLDivElement;
  cls: string;
  /** on screen at the last `place`: centre and diameter, CSS px */
  x: number;
  y: number;
  d: number;
  shown: boolean;
  /** T-3111: the chevron beside a one-way stop, made when first needed */
  chev?: HTMLElement;
  /** T-3981: visit number(s) inside a chosen circle on an exact line */
  num?: HTMLSpanElement;
  /** T-5140: small gray line symbols + direction arrow on an occupied platform */
  hint?: HTMLSpanElement;
  hintKey?: string;
  /** T-3981: level-ordered draw priority for hit testing overlapping circles */
  z?: number;
}

/** T-4749: one platform of a station as the worker lists it for the line (`TrackApi::line_platforms`): `side` 0 or 1 a
 * through station's two, 2 a one-way or one-track station's one; the way its trains run (radians, world frame); whether
 * the line stops there */
type Plat = CirclePlat;

/** T-4773: `place` the platform's key (255: it names no track), `across` where it lies across the station in tracks,
 * growing to the right of the way side 0 runs; a side with several platforms has a button each, one on at most */
function platsFrom(d: Float64Array, w: WorldView): Map<string, Plat[]> {
  const byNum = new Map(w.save.stations.map((s) => [s.num, s.id]));
  const out = new Map<string, Plat[]>();
  for (let i = 0; i + 6 < d.length; i += 7) {
    const id = byNum.get(d[i]);
    if (id === undefined) continue;
    (out.get(id) ?? out.set(id, []).get(id)!).push({ side: d[i + 1], heading: d[i + 2], on: d[i + 3] === 1, place: d[i + 4], across: d[i + 5], pin: d[i + 6] });
  }
  return out;
}

/** T-5140: other rail lines occupying each platform (`TrackApi::line_platform_users`), keyed by `${station}/${side}/${place}`. */
function platUsersFrom(d: Float64Array, w: WorldView): Map<string, number[]> {
  const byNum = new Map(w.save.stations.map((s) => [s.num, s.id]));
  const out = new Map<string, number[]>();
  for (let i = 0; i + 3 < d.length; i += 4) {
    const id = byNum.get(d[i]);
    if (id === undefined) continue;
    const key = `${id}/${d[i + 1]}/${d[i + 2]}`;
    const list = out.get(key) ?? out.set(key, []).get(key)!;
    const lineNum = d[i + 3];
    if (!list.includes(lineNum)) list.push(lineNum);
  }
  return out;
}

/** In the order a click prefers when markers overlap: the stops, then the ones that can be added. */
const RANK: Record<StopTier, number> = { on: 3, close: 3, open: 3, turn: 3, unturn: 3, route: 2, reroute: 1, reverse: 1, cut: 0, tram: 0, port: 0, oneWay: 0 };

export class StopMarkers {
  private box: HTMLDivElement;
  private tag: HTMLDivElement;
  private marks = new Map<string, Mark>();
  private tiers = new Map<string, StopTier>();
  private names = new Map<string, string>();
  private line: LineInput | null = null;
  private colour = "#888";
  /** T-3041: the stops of a turned line served one way, with the stops either side of them on the walk */
  /** T-3122: the stops the line serves one way, to the heading of its trains there (`LineStats.oneWayAt`) */
  private oneWay = new Map<string, number>();
  /** T-3711: the stops the player made one way with a shift-click (`LineStats.oneStops`) */
  private oneStops = new Set<string>();
  private index = new Map<string, number>();
  private netSeen: unknown = null;
  private size = 0;
  private reasonTimer = 0;
  private reasonFor: string | null = null;
  /** the last tiers asked of the clock worker; an older answer is dropped */
  private asked = 0;
  /** the clock worker's last tiers for the line being edited */
  private fromWorker: Map<string, StopTier> | null = null;
  /** T-4223: the line's stops those tiers are for, joined */
  private workerStops: string | null = null;
  /** T-4223: a right click made before the worker's tiers for the line's stops were in, made once they are */
  private loopWait: { line: number; id: string; px: number; py: number } | null = null;
  /** for a "reverse" station, the station trains would reverse at, "" for a bare track end */
  private revAt = new Map<string, string>();
  private tram = false;
  private seenWorld: WorldView | null = null;
  private seenLine: number | null = null;
  private gap: GapFlash;
  /** the last gap asked for; an older answer is dropped */
  private gapAsked = 0;
  /** T-3159: a clicked marker drawn in its new tier at the click, until its edit is answered; `n` clicks are out */
  private guess = new Map<string, { tier: StopTier; prev: StopTier; n: number }>();
  /** a guess's key: the line's, since its clicks may still be out while another line is edited (T-3731) */
  private guessKey = (line: number, id: string) => `${line}:${id}`;
  /** T-4749: per station, its platforms for the line being edited, the worker's last word */
  private plats = new Map<string, Plat[]>();
  /** T-5140: other rail lines occupying each platform `${station}/${side}/${place}` in exact mode */
  private platUsers = new Map<string, number[]>();
  private linesByNum = new Map<number, LineInput>();
  /** T-4749: the platform buttons, by `${station}/${side}/${place}` */
  private platMarks = new Map<string, Mark & { id: string; side: number; place: number }>();
  /** T-5122: stations that currently show individual platform circles */
  private platStations = new Set<string>();
  /** T-4749: a clicked platform drawn as the click leaves it, by line, station, side and place: `n` clicks out, and once none
   * is, the platforms asked after (`asked`), whose answer ends it */
  private platGuess = new Map<string, { on: boolean; n: number; asked: number }>();
  private platAsked = 0;
  /** T-5195: per-platform reachability (`TrackApi::platform_reach`), keyed by `${station}/${side}/${place}`, for the
   * current `(game, after, line)` so hover never promises an unreachable add/move. T-5237: `[why, from, to]`, why 1
   * taken, 0 no route, 2 no room for crossovers between stations `from` and `to`, 3 tram track. */
  private platReach = new Map<string, [number, number, number]>();
  private platReachAsked = new Set<string>();
  private platReachStamp = "";
  private platReachBusy = false;
  private platReachNext: string | null = null;
  private hoverPlat: { id: string; side: number; place: number; px: number; py: number } | null = null;
  /** T-5237: where the pointer last was on the map (CSS px), for a refused waypoint's reason */
  private pointer: { px: number; py: number } | null = null;

  /** T-4929: the line's waypoints (`LineStats.vias`), each drawn as a dot on its track, and the piece rows they lie on */
  private vias: LineVia[] = [];
  private viaMarks: ViaMark[] = [];
  private edgesOf: { w: WorldView; by: Map<number, TrackEdge> } | null = null;
  /** T-3981: exact stops mode on the line being edited, its visits in running order, station levels, and hovered circle */
  private exact = false;
  private visits: number[] = [];
  private levels = new Map<string, number>();
  private byNum = new Map<number, string>();
  private hotPlat: string | null = null;
  private hotStation: string | null = null;

  /** T-3109, T-4984: a finger down on a marker (loop) or track (waypoint), until it is held long enough, moves or lifts */
  private press: { kind: "loop"; id: string; x: number; y: number; timer: number } | { kind: "via"; x: number; y: number; timer: number } | null = null;
  /** the tap a long press leaves behind is not a click on the marker or track */
  private swallow = false;
  /** T-4984: mouse or touch press/drag on a waypoint dot, and active touch pointers */
  private viaPress: { via: LineVia; k: number; x: number; y: number; touch: boolean; pointerId: number } | null = null;
  private viaDrag: { via: LineVia; k: number; px: number; py: number; target: ViaHit | null } | null = null;
  private swallowVia = false;
  private fingers = new Set<number>();

  constructor(private map: MlMap, private overlay: Overlay, private toggle: (station: number, oneWay: boolean) => void, private loop: (station: number, tier: StopTier) => void, private platform: (station: number, side: number, place: number) => void, private dropVia: (index: number) => void, private viaTrack: (px: number, py: number) => ViaHit | null, private addVia: (at: ViaHit) => void, private moveVia: (index: number, at: ViaHit) => void) {
    this.gap = new GapFlash(map, overlay);
    this.box = document.createElement("div");
    this.box.className = "stop-marks";
    this.box.style.display = "none";
    this.tag = document.createElement("div");
    this.tag.className = "tool-tag stop-tag";
    this.tag.style.display = "none";
    map.getContainer().append(this.box, this.tag);
    overlay.afterMapFrame.push(() => this.place());
    onHot(() => this.place());
    map.on("contextmenu", (e) => {
      if (!this.line) return;
      e.originalEvent.preventDefault();
      // a held finger makes one too: its own long press has dealt with it
      if (touchInput.peek()) return;
      const id = this.pick(e.point.x, e.point.y);
      if (id !== null) this.loopAt(id, e.point.x, e.point.y);
    });
    effect(() => {
      platformButtons.value;
      this.place();
    });
    const box = map.getContainer();
    box.addEventListener("pointerdown", (e) => this.pressDown(e), true);
    addEventListener("pointermove", (e) => this.pressMove(e));
    addEventListener("pointerup", (e) => this.pressUp(e));
    addEventListener("pointercancel", (e) => this.pressUp(e));
    effect(() => {
      const on = stopEditing.value;
      const id = lineDraft.value.line;
      const w = world.value;
      document.documentElement.classList.toggle("stop-editing", on);
      this.box.style.display = on ? "" : "none";
      if (!on || id === null || !w) {
        this.cancelViaDrag();
        this.line = null;
        this.exact = false;
        this.visits = [];
        this.vias = [];
        this.seenLine = null;
        this.fromWorker = null;
        this.workerStops = null;
        this.loopWait = null;
        this.tiers = new Map();
        this.plats = new Map();
        this.platUsers = new Map();
        this.clearPlats();
        this.clearHot();
        this.hideTag();
        this.gapAsked++;
        this.gap.clear();
        this.overlay.invalidate();
        return;
      }
      // lineDraft is set again after every stop edit with the same line: nothing to do then
      if (w === this.seenWorld && id === this.seenLine && this.line) return;
      const sameLine = id === this.seenLine && this.line !== null;
      this.seenWorld = w;
      this.seenLine = id;
      this.line = w.save.lines.find((l) => l.num === id) ?? null;
      if (this.line && w.lineStats[this.line.id]?.bus) this.line = null; // a bus line's are map/busStops.ts's (T-2891)
      // T-3123: with no line here, the last line's markers would stay up, unmoved by the camera
      this.box.style.display = this.line ? "" : "none";
      if (!this.line) {
        this.cancelViaDrag();
        this.exact = false;
        this.visits = [];
        this.vias = [];
        this.loopWait = null;
        this.plats = new Map();
        this.platUsers = new Map();
        this.clearPlats();
        this.clearHot();
        this.hideTag();
        return;
      }
      if (!sameLine) {
        this.cancelViaDrag();
        this.plats = new Map();
        this.platUsers = new Map();
        this.clearPlats();
      }
      const st = w.lineStats[this.line.id];
      this.colour = this.line.colour;
      this.tram = !!st?.tram;
      this.exact = !!st?.exact;
      this.visits = st?.visits ?? [];
      this.oneWay = new Map(Object.entries(st?.oneWayAt ?? {}));
      this.oneStops = new Set(st?.oneStops ?? []);
      this.vias = st?.vias ?? [];
      this.linesByNum = new Map(w.save.lines.map((l) => [l.num, l]));
      this.askPlats();
      this.box.style.setProperty("--c", this.colour);
      this.box.style.setProperty("--ct", inkOn(this.colour));
      this.box.classList.toggle("exact", this.exact);
      this.names = new Map(w.save.stations.map((s) => [s.id, s.name]));
      this.byNum = new Map(w.save.stations.map((s) => [s.num, s.id]));
      this.levels = new Map(w.save.stations.map((s) => [s.id, s.level]));
      // After an edit to the same line the worker's last tiers stand until its new answer, with only
      // the stops changed; the estimate disagrees with them past the line's ends, and showing it in
      // between made markers change and change back (T-648). With the stops as they were (another
      // state of the same edit, ground landing) they stand whole, loops included (T-4223).
      const estimate = stopTiers(w, this.line);
      const stopsKey = planStopsOf(this.line).join();
      const same = sameLine && this.fromWorker !== null && this.workerStops === stopsKey;
      const prev = same ? this.fromWorker : null;
      if (sameLine && this.fromWorker) {
        const stops = new Set(planStopsOf(this.line));
        for (const s of estimate.keys()) {
          const was = this.fromWorker.get(s);
          if (was !== undefined && (same || (!stops.has(s) && was !== "on"))) estimate.set(s, was);
        }
      } else {
        this.fromWorker = null;
        this.workerStops = null;
      }
      this.tiers = estimate;
      this.applyGuesses();
      // the clock worker's tiers, from the line tool's own search (T-237), replace this estimate;
      // send loop offers alongside (T-5794) so no click lands between them, while markers draw first
      const asked = ++this.asked;
      const markersP = queryClock({ what: "markerTiers", line: id });
      const loopsP = queryClock({ what: "loopTiers", line: id });
      void markersP.then((d) => {
        if (!d || asked !== this.asked || world.peek() !== w || !this.line) return;
        const base = tiersFrom(d, w, this.revAt);
        const shown = new Map(base);
        if (prev) {
          for (const [s, t] of prev) {
            if ((t === "close" || t === "turn" || t === "unturn") && shown.has(s)) shown.set(s, t);
          }
        }
        this.tiers = this.fromWorker = shown;
        // hold tiersFresh() false until loopTiers for this world lands too
        this.workerStops = null;
        this.applyGuesses();
        this.place();
        this.overlay.invalidate();
        void loopsP.then((ld) => {
          if (!ld || asked !== this.asked || world.peek() !== w || !this.line) return;
          this.tiers = this.fromWorker = tiersFrom(ld, w, this.revAt, base);
          this.workerStops = stopsKey;
          this.applyGuesses();
          this.place();
          this.overlay.invalidate();
          this.loopWaited();
        });
      });
      this.place();
      // the network the renderer holds follows the world a moment later
      requestAnimationFrame(() => this.place());
      this.overlay.invalidate();
    });
  }

  /** T-4749, T-5140: the line's platforms (and occupied-platform hints in exact mode) from the worker; its answer ends the guesses settled before it was asked */
  private askPlats() {
    const line = this.line?.num, w = world.peek();
    if (line === undefined || !w) return;
    const asked = ++this.platAsked;
    const wantUsers = this.exact;
    void Promise.all([
      queryClock({ what: "linePlatforms", line }),
      wantUsers ? queryClock({ what: "linePlatformUsers", line }) : Promise.resolve(null),
    ]).then(([d, u]) => {
      if (!d || asked !== this.platAsked || world.peek() !== w || this.line?.num !== line) return;
      this.plats = platsFrom(d, w);
      this.platUsers = u ? platUsersFrom(u, w) : new Map();
      for (const [k, g] of this.platGuess) if (k.startsWith(`${line}:`) && g.n === 0 && g.asked <= asked) this.platGuess.delete(k);
      this.place();
    });
  }

  /** T-4749, T-3981: the platform circles station `id` takes instead of its marker: on an exact line or with Pick
   * platforms on, where a click may stop there */
  private buttonsFor(id: string, tier: StopTier): Plat[] | null {
    if ((!this.exact && !platformButtons.peek()) || NO_CLICK_TIERS.has(tier)) return null;
    return this.plats.get(id) ?? null;
  }

  private platOn(id: string, p: Plat): boolean {
    return this.line ? this.platGuess.get(`${this.line.num}:${id}/${p.side}/${p.place}`)?.on ?? p.on : p.on;
  }

  /** Clear hovered circle/station highlight (e.g. after a rejected stop click). */
  clearHot() {
    if (this.hotPlat !== null || this.hotStation !== null) {
      this.hotPlat = null;
      this.hotStation = null;
      setToolHot(null);
      this.place();
    }
  }

  /** T-5141: remove all platform circle DOM nodes and clear their tracking sets */
  private clearPlats() {
    for (const pm of this.platMarks.values()) pm.el.remove();
    this.platMarks.clear();
    this.platStations.clear();
    this.platReach.clear();
    this.platReachAsked.clear();
    this.platReachStamp = "";
    this.platReachBusy = false;
    this.platReachNext = null;
    this.hoverPlat = null;
  }

  /** T-5195: keep `platReach` scoped to the current game, edit count and line. */
  private syncPlatReach(): string {
    const stamp = this.line ? `${gameStamp.peek()}:${editsSentCount()}:${this.line.num}` : "";
    if (stamp !== this.platReachStamp) {
      this.platReachStamp = stamp;
      this.platReach.clear();
      this.platReachAsked.clear();
      this.platReachBusy = false;
      this.platReachNext = null;
    }
    return stamp;
  }

  private platReachOf(id: string, side: number, place: number): boolean | undefined {
    this.syncPlatReach();
    const r = this.platReach.get(`${id}/${side}/${place}`);
    return r && r[0] === 1;
  }

  /** T-5237: why a click on a platform `platform_reach` refuses is refused, as the click itself would say it */
  private platWhy(id: string, side: number, place: number): string {
    const r = this.platReach.get(`${id}/${side}/${place}`);
    return r?.[0] === 2 ? noRoomForCrossovers(r[1], r[2]) : r?.[0] === 3 ? t("issues.tramTrack") : t("stopMarkers.platNoRoute");
  }

  /** T-5195, T-5280: ask `platformReach` for one hovered station at a time, coalescing intermediate stations while
   * sweeping the pointer so stale queries never queue behind each other in the clock worker. */
  private askPlatReach(id: string) {
    if (!this.line) return;
    const stamp = this.syncPlatReach();
    if (this.platReachAsked.has(id)) return;
    if (this.platReachBusy) {
      this.platReachNext = id;
      return;
    }
    this.platReachAsked.add(id);
    this.platReachBusy = true;
    const line = this.line.num;
    void queryClock({ what: "platformReach", line, station: Number(id) }).then((d) => {
      if (this.platReachStamp === stamp) this.platReachBusy = false;
      if (d && this.platReachStamp === stamp && this.line?.num === line) {
        for (let i = 0; i + 4 < d.length; i += 5) {
          this.platReach.set(`${id}/${d[i]}/${d[i + 1]}`, [d[i + 2], d[i + 3], d[i + 4]]);
        }
        this.place();
        const hp = this.hoverPlat;
        if (hp && hp.id === id && this.reasonFor === null) {
          this.showTag(this.words(hp.id, hp.side, hp.place), hp.px, hp.py);
        }
      }
      const next = this.platReachNext;
      this.platReachNext = null;
      if (next && this.platReachStamp === stamp && this.line?.num === line) this.askPlatReach(next);
    });
  }

  /** T-5140: small gray line symbols + direction arrow on an occupied platform bubble in exact mode */
  private setPlatHint(m: Mark, users: readonly number[], heading: number) {
    if (!this.exact || !users.length) {
      if (m.hint) m.hint.style.display = "none";
      return;
    }
    const lines = sortLines(users.flatMap((num) => this.linesByNum.get(num) ?? []));
    const key = `${lines.map((l) => l.num).join(",")}|${Math.round(heading / 5)}`;
    if (!m.hint) {
      m.hint = document.createElement("span");
      m.hint.className = "plat-hint";
      m.el.append(m.hint);
    }
    if (m.hintKey !== key) {
      m.hintKey = key;
      m.hint.replaceChildren();
      const shown = lines.slice(0, 3);
      for (const l of shown) {
        const wrap = document.createElement("span");
        wrap.className = "plat-hint-chip" + (shapeOf(l.id) === "outline" ? " ring" : "");
        wrap.append(bulletNode(l.letter, "sm", shapeOf(l.id)));
        m.hint.append(wrap);
      }
      if (users.length > shown.length) {
        const more = document.createElement("span");
        more.className = "plat-hint-more num";
        more.textContent = `+${users.length - shown.length}`;
        m.hint.append(more);
      }
      const arrow = headingChevron("", heading);
      arrow.className = "heading-chevron plat-hint-arrow";
      m.hint.append(arrow);
    }
    m.hint.style.display = "";
  }

  /** T-3981: set or hide the visit number inside a circle */
  private setNum(m: Mark, label: string | undefined) {
    if (!label) {
      if (m.num) m.num.style.display = "none";
      return;
    }
    if (!m.num) {
      m.num = document.createElement("span");
      m.el.append(m.num);
    }
    m.num.className = "visit-num num" + (label.length >= 3 ? " tight" : "");
    if (m.num.textContent !== label) m.num.textContent = label;
    m.num.style.display = "";
  }

  /** T-4749: a click on platform `place` of side `side` of station `id`, drawn turned at once; T-4773: where it comes on,
   * the platform of its side that was on goes off (the line's pick moves) */
  private guessPlat(id: string, side: number, place: number) {
    const rows = this.plats.get(id)?.filter((q) => q.side === side);
    const p = rows?.find((q) => q.place === place);
    if (!p || !rows || !this.line) return;
    const on = !this.platOn(id, p);
    for (const q of rows) {
      if (q !== p && !(on && this.platOn(id, q))) continue;
      const key = `${this.line.num}:${id}/${q.side}/${q.place}`, g = this.platGuess.get(key);
      this.platGuess.set(key, { on: q === p ? on : false, n: (g?.n ?? 0) + 1, asked: 0 });
    }
    this.place();
  }

  /** T-4749: the edit of a platform click is answered: the guess stands until the platforms asked now are in */
  settlePlatform(line: number, id: number, side: number) {
    // (T-4773: every platform of the side the click turned, the one that came on and the one that went off)
    const head = `${line}:${id}/${side}/`;
    for (const [k, g] of this.platGuess) {
      if (!k.startsWith(head) || --g.n > 0) continue;
      if (this.line?.num !== line) {
        this.platGuess.delete(k);
        continue;
      }
      this.askPlats();
      g.asked = this.platAsked;
    }
  }

  /** T-5189: total track count on the piece station `id` sits on (its slots' piece, or widest incident piece). */
  private stationTracks(id: string): number | undefined {
    const w = world.peek();
    if (!w) return undefined;
    const num = Number(id);
    const node = w.nodes.get(num);
    const piece = node?.anchor ?? node?.slotsOn;
    if (piece !== undefined) {
      const e = this.edgesOf?.by.get(piece);
      if (e) return e.tracks;
    }
    let max = 0;
    for (const e of w.edges) {
      if ((e.a === num || e.b === num) && e.tracks > max) max = e.tracks;
    }
    return max > 0 ? max : undefined;
  }

  /** T-5190, T-5429: screen coordinates on each platform's drawn track line (`slotLines` with spread) beside the box's
   * middle, for stations whose platforms name their tracks: each key's slot on the piece the station's slots count on
   * (`anchor` / `slotsOn`, `placeSlots`), as its box is spanned (`stationSpans`). */
  private platAnchors(
    n: NonNullable<Overlay["renderer"]["net"]>,
    id: string,
    i: number,
    plats: readonly Plat[],
  ): Map<Plat, [number, number]> | undefined {
    const node = world.peek()?.nodes.get(Number(id));
    const piece = node?.anchor ?? node?.slotsOn, ps = node?.placeSlots;
    if (piece === undefined || !ps) return undefined;
    const e = this.edgesOf?.by.get(piece);
    const pts = n.edgePts.get(piece);
    if (!e || !pts || pts.length < 6) return undefined;
    const lines = slotLines(pts, e);
    const at = fractionAlong(pts, n.stations[i * 3], n.stations[i * 3 + 1]);
    // (a node station's box runs from its track end along a way: the buttons sit along its axis at its middle)
    const mx = n.stationShape?.[i * 4] ?? 0, my = n.stationShape?.[i * 4 + 1] ?? 0;
    const ax = n.stationAxis?.[i * 2] ?? 0, ay = n.stationAxis?.[i * 2 + 1] ?? 0, a2 = ax * ax + ay * ay;
    const k = a2 > 0 ? (mx * ax + my * ay) / a2 : 0;
    const out = new Map<Plat, [number, number]>();
    for (const p of plats) {
      let slot = -1;
      for (let j = 0; j + 1 < ps.length; j += 2) if (ps[j] === p.place) slot = ps[j + 1];
      if (p.place === 255 || slot < 0 || slot >= lines.length) continue;
      const [lx, ly] = pointAlong(lines[slot], at);
      out.set(p, this.overlay.toScreen(lx + ax * k, ly + ay * k));
    }
    return out.size ? out : undefined;
  }

  private tierOf(id: string): StopTier {
    return this.tiers.get(id) ?? "cut";
  }

  private applyGuesses() {
    if (!this.line) return;
    const head = `${this.line.num}:`;
    for (const [k, g] of this.guess) if (k.startsWith(head)) this.tiers.set(k.slice(head.length), g.tier);
  }

  /** T-3159: the marker of a plain click drawn as the click will leave it, a frame after it rather than after the
   * worker's world: a stop taken out is a route station (the worker's tier replaces it), one added is a stop. */
  private guessClick(id: string) {
    const prev = this.tierOf(id);
    const tier: StopTier | null = prev === "on" ? "route" : prev === "route" || prev === "reroute" || prev === "reverse" ? "on" : null;
    if (!tier || !this.line) return;
    const key = this.guessKey(this.line.num, id), g = this.guess.get(key);
    this.guess.set(key, { tier, prev: g?.prev ?? prev, n: (g?.n ?? 0) + 1 });
    this.tiers.set(id, tier);
    this.place();
    this.overlay.invalidate();
  }

  /** T-3159: the edit of a plain click on station `id` is answered and the world holds it or does not: a marker
   * still showing the guess goes back to what it was when the click was refused. */
  settleClick(line: number, id: number | string) {
    const key = String(id), gk = this.guessKey(line, key), g = this.guess.get(gk);
    if (!g) return;
    if (--g.n > 0) return;
    this.guess.delete(gk);
    this.loopWaited();
    if (this.line?.num !== line) return;
    const isStop = planStopsOf(this.line).includes(key), shownStop = this.tierOf(key) === "on";
    if (isStop === shownStop) return;
    this.tiers.set(key, isStop ? "on" : g.prev === "on" ? "route" : g.prev);
    this.place();
    this.overlay.invalidate();
  }

  /** Move the markers to the camera: after each MapLibre frame and each change. */
  place() {
    if (!this.line) return;
    const n = this.overlay.renderer.net;
    if (!n || !this.overlay.camMatrix) return;
    if (n !== this.netSeen) {
      this.netSeen = n;
      this.index = new Map(n.stationIds.map((id, i) => [id, i]));
    }
    const w = world.peek();
    if (w && this.edgesOf?.w !== w) this.edgesOf = { w, by: new Map(w.edges.map((e) => [e.id, e])) };
    const size = Math.round(sizeAt(this.map.getZoom()));
    if (size !== this.size) {
      this.size = size;
      this.box.style.setProperty("--ms", size + "px");
    }
    const pad = size;
    // metres a pixel here, as stationGeometry.ts reckons (3.6 at zoom 14 in New York)
    const mPerPx = (78271.517 * Math.cos((this.map.getCenter().lat * Math.PI) / 180)) / 2 ** this.map.getZoom();
    const lit = new Set(hot().stations);
    const platD = this.exact ? Math.max(12, size) : Math.max(9, size * NEAR_SCALE);

    // T-3981, T-5244: visit numbers in running order for an exact line, keyed directly by stored (side, place)
    const exactFlip = this.exact && lineDrawnReversed(planStopsOf(this.line), w, !!w?.lineStats[this.line.id]?.loop);
    const labels = this.exact
      ? buildVisitLabels(
          exactRows(this.visits, exactFlip),
          planStopsOf(this.line),
          this.plats,
          (id, p) => this.platOn(id, p),
        )
      : null;

    // First pass: collect platform circles for stations where they fit, and draw plain/merged station markers for the rest
    const circleItems: CircleItem[] = [];
    const circleMeta = new Map<string, { id: string; p: Plat; heading: number; tier: StopTier }>();

    for (const [id, tier] of this.tiers) {
      const i = this.index.get(id);
      let m = this.marks.get(id);
      let on = false, x = 0, y = 0;
      if (i !== undefined) {
        // the platform's middle, as the station is drawn
        const mx = n.stationShape?.[i * 4] ?? 0, my = n.stationShape?.[i * 4 + 1] ?? 0;
        [x, y] = this.overlay.toScreen(n.stations[i * 3] + mx, n.stations[i * 3 + 1] + my);
        on = x > -pad && y > -pad && x < this.overlay.cssW + pad && y < this.overlay.cssH + pad;
      }
      const all = on ? this.buttonsFor(id, tier) : null;
      const lengthM = i !== undefined ? n.stationLength?.[i] ?? 200 : 200;
      const ref = all && all.length ? (all.find((p) => p.side === 0) ?? all[0]) : null;
      const refDeg = ref && i !== undefined ? headingOnScreen(this.overlay, n, id, ref.heading, this.index) : null;
      const axisRad = ref && refDeg !== null ? ((ref.side === 1 ? refDeg - 180 : refDeg) * Math.PI) / 180 : undefined;
      const anchors = all && i !== undefined && axisRad !== undefined ? this.platAnchors(n, id, i, all) : undefined;
      const plats = all && i !== undefined && axisRad !== undefined && platsFit(all.length, lengthM, mPerPx, platD, this.exact, all, axisRad, x, y, anchors) ? all : null;

      if (plats && plats.length && axisRad !== undefined) {
        const lv = this.levels.get(id) ?? 0;
        const items = stationCircles(id, lv, plats, x, y, axisRad, lengthM, mPerPx, platD, anchors, this.stationTracks(id));
        for (let k = 0; k < items.length; k++) {
          const item = items[k];
          const p = plats.find((q) => q.side === item.side && q.place === item.place)!;
          const heading = headingOnScreen(this.overlay, n, id, p.heading, this.index);
          if (heading === null) continue;
          circleItems.push(item);
          circleMeta.set(item.key, { id, p, heading, tier });
        }
        if (m?.shown) {
          m.el.style.display = "none";
          m.shown = false;
        }
        continue;
      }

      if (!on) {
        if (m?.shown) {
          m.el.style.display = "none";
          m.shown = false;
        }
        continue;
      }
      if (!m) {
        const el = document.createElement("div");
        el.setAttribute("aria-hidden", "true");
        m = { el, cls: "", x: 0, y: 0, d: 0, shown: false };
        this.marks.set(id, m);
        this.box.appendChild(el);
      }
      // a stop that closes, opens or turns a loop is drawn as the stop it is
      const stop = tier === "on" || tier === "close" || tier === "open" || tier === "turn" || tier === "unturn";
      const label = stop && this.exact ? labels?.station.get(id) : undefined;
      const cls = "stop-mark " + (stop ? "on" : NO_CLICK_TIERS.has(tier) ? "cut" : tier)
        + (this.exact ? " tinted" : "") + (label ? " numbered" : "") + (lit.has(id) ? " hot" : "");
      if (m.cls !== cls) {
        m.cls = cls;
        m.el.className = cls;
      }
      if (!m.shown) {
        m.el.style.display = "";
        m.shown = true;
      }
      if (this.exact) m.el.style.setProperty("--lv", levelColour(this.levels.get(id) ?? 0));
      m.x = x;
      m.y = y;
      m.d = stop ? size : tier === "route" ? size * NEAR_SCALE : size * FAR_SCALE;
      m.el.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
      this.setNum(m, label);
      const way = stop ? this.oneWay.get(id) : undefined;
      const heading = way === undefined ? null : headingOnScreen(this.overlay, n, id, way, this.index);
      m.el.style.background = label ? "" : halfFill(heading);
      if (heading === null) {
        if (m.chev) m.chev.style.display = "none";
      } else {
        if (!m.chev) m.el.append((m.chev = headingChevron(this.colour, 0)));
        m.chev.style.display = "";
        m.chev.style.transform = `rotate(${heading.toFixed(1)}deg) translateX(${(size / 2 + CHEV_GAP).toFixed(1)}px) scale(${CHEV_SCALE})`;
      }
    }

    // Second pass: push overlapping circles from different stations apart along their platforms, then place DOM
    resolveOverlaps(circleItems);
    this.platStations.clear();
    for (const item of circleItems) {
      const meta = circleMeta.get(item.key)!;
      const { id, p, heading, tier } = meta;
      this.platStations.add(id);
      let pm = this.platMarks.get(item.key);
      if (!pm) {
        const el = document.createElement("div");
        el.setAttribute("aria-hidden", "true");
        pm = { el, cls: "", x: 0, y: 0, d: 0, shown: false, id, side: p.side, place: p.place, chev: headingChevron("", 0) };
        el.append(pm.chev!);
        this.platMarks.set(item.key, pm);
        this.box.appendChild(el);
      }
      const isOn = this.platOn(id, p);
      const label = isOn && this.exact ? labels?.plat.get(item.key) : undefined;
      const sameUsers = this.exact ? (this.platUsers.get(item.key) ?? []) : [];
      const oppUsers = this.exact && p.side < 2 ? (this.platUsers.get(`${id}/${1 - p.side}/${p.place}`) ?? []) : [];
      const discouraged = this.exact && !isOn && oppUsers.length > 0 && sameUsers.length === 0;
      // Highlight only the hovered circle when hovering on the map, or all circles of a station hovered from the list
      const isHot = this.hotPlat !== null ? this.hotPlat === item.key : lit.has(id);
      const reach = isOn ? true : this.platReachOf(id, p.side, p.place);
      const unreachable = reach === false;
      const tierCls = isOn ? "" : unreachable ? " cut" : tier === "reroute" || tier === "reverse" ? " " + tier : "";
      const auto = isOn && p.pin === 0;
      const cls = "plat-btn" + (isOn ? " on" : "") + (auto ? " auto" : "") + (discouraged && !unreachable ? " discouraged" : "") + tierCls + (label ? " numbered" : "") + (isHot ? " hot" : "");
      if (pm.cls !== cls) pm.el.className = pm.cls = cls;
      if (!pm.shown) {
        pm.el.style.display = "";
        pm.shown = true;
      }
      // Hit-test priority (`pm.z`) uses level only so nearby circles of the same station always pick the nearest one
      const baseZ = 10 + Math.round((item.level + 30) * 2);
      pm.x = item.x;
      pm.y = item.y;
      pm.d = item.d;
      pm.z = baseZ;
      pm.el.style.zIndex = String(isHot ? 999 : baseZ + (isOn ? 1 : 0));
      pm.el.style.setProperty("--pd", item.d.toFixed(1) + "px");
      pm.el.style.setProperty("--lv", levelColour(item.level));
      pm.el.style.transform = `translate(${Math.round(item.x)}px, ${Math.round(item.y)}px)`;
      this.setNum(pm, label);
      this.setPlatHint(pm, sameUsers, heading);
      if (label) {
        pm.chev!.style.transform = `rotate(${heading.toFixed(1)}deg) translateX(${(item.d / 2 + 5).toFixed(1)}px) scale(${(item.d / 24).toFixed(2)})`;
      } else {
        const s = item.d * PLAT_CHEV;
        pm.chev!.style.transform = `rotate(${heading.toFixed(1)}deg) scale(${s.toFixed(3)})`;
        // style.css draws the chevron's stroke as wide as the circle's ring, in the drawing's own units
        pm.chev!.style.setProperty("--chev-unit", (CHEV_PX_PER_UNIT * s).toFixed(3));
      }
    }

    // stations that left the list (an undo): their markers go
    for (const [id, m] of this.marks)
      if (!this.tiers.has(id)) {
        m.el.remove();
        this.marks.delete(id);
      }
    for (const [k, m] of this.platMarks)
      if (!this.tiers.has(m.id)) {
        m.el.remove();
        this.platMarks.delete(k);
      } else if (!circleMeta.has(k) && m.shown) {
        m.el.style.display = "none";
        m.shown = false;
      }
    this.placeVias(n, size);
  }

  /** T-4929: a dot per waypoint, at its share along its track as that track is drawn (the one of its slot in a piece of
   * several), in the line's colour; one whose piece is not on the map is hidden. */
  private placeVias(n: NonNullable<Overlay["renderer"]["net"]>, size: number) {
    const w = world.peek();
    if (w && this.edgesOf?.w !== w) this.edgesOf = { w, by: new Map(w.edges.map((e) => [e.id, e])) };
    const d = Math.max(8, Math.round(size * 0.6)), pad = size;
    this.vias.forEach((v, k) => {
      let m = this.viaMarks[k];
      if (!m) {
        const el = document.createElement("div");
        el.className = "via-mark";
        el.setAttribute("aria-hidden", "true");
        this.box.appendChild((m = this.viaMarks[k] = { el, cls: "", x: 0, y: 0, d: 0, shown: false }).el);
      }
      const dragging = this.viaDrag?.k === k ? this.viaDrag : null;
      const show = dragging?.target ?? v;
      const e = this.edgesOf?.by.get(show.edge), pts = n.edgePts.get(show.edge);
      let on = false;
      if (dragging && !dragging.target) {
        [m.x, m.y] = [dragging.px, dragging.py];
        on = true;
      } else if (e && pts && pts.length >= 6) {
        if (m.src !== pts || m.edge !== e || m.at !== show.at || dragging) {
          const line = e.tracks >= 2 ? slotLines(pts, e)[show.slot] ?? pts : pts;
          [m.src, m.edge, m.at, m.pos] = [pts, e, show.at, pointAlong(line, show.at)];
        }
        [m.x, m.y] = this.overlay.toScreen(m.pos![0], m.pos![1]);
        on = m.x > -pad && m.y > -pad && m.x < this.overlay.cssW + pad && m.y < this.overlay.cssH + pad;
      }
      if (!on) {
        if (m.shown) m.el.style.display = "none";
        m.shown = false;
        return;
      }
      m.d = d;
      if (!m.shown) {
        m.el.style.display = "";
        m.shown = true;
      }
      m.el.classList.toggle("dragging", !!dragging);
      m.el.style.setProperty("--vd", d + "px");
      m.el.style.transform = `translate(${Math.round(m.x)}px, ${Math.round(m.y)}px)`;
    });
    for (const m of this.viaMarks.splice(this.vias.length)) m.el.remove();
  }

  /** T-4929: the waypoint whose dot is under a map point (CSS px), or null */
  private viaAt(px: number, py: number, slop = 3): { via: LineVia; k: number } | null {
    let best: { via: LineVia; k: number } | null = null, bestD = Infinity;
    this.vias.forEach((v, k) => {
      const m = this.viaMarks[k];
      if (!m?.shown) return;
      const d = Math.hypot(m.x - px, m.y - py);
      if (d <= m.d / 2 + slop && d < bestD) [best, bestD] = [{ via: v, k }, d];
    });
    return best;
  }

  /** T-4929: a rail line is being edited (a waypoint can go on track) */
  hasLine(): boolean {
    return this.line !== null;
  }

  /** T-3981: the rail line being edited is on exact stops */
  isExact(): boolean {
    return this.line !== null && this.exact;
  }

  /** T-5122: whether station `id` currently shows individual platform circles */
  hasPlats(id: string): boolean {
    return this.platStations.has(id);
  }

  /** T-5143: whether station `id` cannot be added as a stop (cut off, tram track, ferry port) */
  isRefused(id: string): boolean {
    return NO_CLICK_TIERS.has(this.tierOf(id));
  }

  /** T-5143: dismiss any hover tag (called when a map click fulfills an armed row add) */
  clearTag() {
    this.hideTag();
  }

  /** T-5237: a refused waypoint click's reason at the pointer, as a refused stop click's is, in place of the tag that
   * offered it ("Add waypoint"); it stays until the pointer reaches a marker or `REASON_MS` passes */
  refuseAt(text: string) {
    const p = this.pointer;
    if (!p) return;
    this.hideTag();
    this.reasonFor = "";
    this.showTag([text], p.px, p.py, true);
    this.reasonTimer = window.setTimeout(() => this.hideTag(), REASON_MS);
  }

  /** T-4929: the waypoints as the world holds them again, after a click that took one out was refused */
  resetVias() {
    this.vias = (this.line && world.peek()?.lineStats[this.line.id]?.vias) || [];
    this.place();
  }

  /** T-4929: a click on a waypoint's dot takes the waypoint out; the dot goes at once, and the indices of those after it
   * move up, so a second click before the edit is answered names the right one. True when a dot was there. */
  clickVia(px: number, py: number): boolean {
    if (this.swallow || this.swallowVia) {
      this.swallow = false;
      this.swallowVia = false;
      return true;
    }
    const v = this.viaAt(px, py)?.via ?? null;
    if (!v) return false;
    this.hideTag();
    this.vias = this.vias.filter((x) => x !== v).map((x) => (x.index > v.index ? { ...x, index: x.index - 1 } : x));
    this.place();
    this.dropVia(v.index);
    return true;
  }

  /** The station whose marker is under a map point (CSS px), preferring stops, then the ones that
   * can be added, then, for a new line, stations no trains stop at yet (T-1899), then the nearest. */
  pick(px: number, py: number): string | null {
    return this.hit(px, py)?.id ?? null;
  }

  /** T-5263 / T-5244 Stage 3: station id and clicked platform `(side, place)` for Add-a-stop-after. */
  pickPlatform(px: number, py: number): { id: string; side: number | null; place: number } | null {
    return this.hit(px, py);
  }

  /** `pick`, and the platform button under the point (T-4749): its side and place, null for a station's marker. */
  private hit(px: number, py: number): { id: string; side: number | null; place: number } | null {
    if (!this.line) return null;
    const served = newLine.peek()?.line === this.line.num ? this.served() : null;
    const slop = touchInput.peek() ? 5 : 2;
    // rank, then higher draw z (higher level / chosen on top), then nearness
    let best: string | null = null, bestRank = -1, bestZ = -Infinity, bestD = Infinity, side: number | null = null, place = 0;
    for (const [id, m] of this.marks) {
      if (!m.shown) continue;
      const d = Math.hypot(m.x - px, m.y - py);
      if (d > m.d / 2 + slop) continue;
      const rank = RANK[this.tierOf(id)] * 2 + (served && !served.has(id) ? 1 : 0);
      const z = m.z ?? 0;
      if (rank > bestRank || (rank === bestRank && (z > bestZ || (z === bestZ && d < bestD)))) [best, bestRank, bestZ, bestD, side, place] = [id, rank, z, d, null, 0];
    }
    for (const m of this.platMarks.values()) {
      if (!m.shown) continue;
      const d = Math.hypot(m.x - px, m.y - py);
      if (d > m.d / 2 + slop) continue;
      const rank = RANK[this.tierOf(m.id)] * 2 + (served && !served.has(m.id) ? 1 : 0);
      const z = m.z ?? 0;
      if (rank > bestRank || (rank === bestRank && (z > bestZ || (z === bestZ && d < bestD)))) [best, bestRank, bestZ, bestD, side, place] = [m.id, rank, z, d, m.side, m.place];
    }
    return best === null ? null : { id: best, side, place };
  }

  private servedFor: { w: WorldView; ids: Set<string> } | null = null;
  /** The stations some other line's running trains stop at. */
  private served(): Set<string> {
    const w = world.peek();
    if (!w) return new Set();
    if (this.servedFor?.w !== w) {
      const ids = new Set<string>();
      for (const l of w.save.lines) {
        const st = w.lineStats[l.id];
        if (l.num !== this.line?.num && st?.status === "running" && st.trainsNeeded.some((t) => t > 0)) for (const s of l.stops) ids.add(s);
      }
      this.servedFor = { w, ids };
    }
    return this.servedFor.ids;
  }

  /** The right-click loop hint for a stop's hover tag, shared by station markers and platform circles. */
  private loopHint(tier: StopTier): string[] {
    switch (tier) {
      case "turn": return [t("stopMarkers.rightLoopBack")];
      case "unturn": return [t("stopMarkers.rightStopLooping")];
      case "close": return [t("stopMarkers.rightClose")];
      case "open": return [t("stopMarkers.rightOpen")];
      case "on": return this.closedLine() ? [t("stopMarkers.rightOpen")] : [];
      default: return [];
    }
  }

  /** What hovering a marker says: a stop's click, then its right click where that does something (T-3109). */
  private words(id: string, side: number | null = null, place = 0): string[] {
    const name = this.names.get(id) || t("stopMarkers.station");
    // T-4749, T-3981, T-5122: a platform circle's track number + direction + level and click, in place of the station's
    const allPlats = side === null ? undefined : this.plats.get(id);
    const p = allPlats?.find((q) => q.side === side && q.place === place);
    if (p && allPlats) {
      const lv = this.levels.get(id) ?? 0;
      const num = trackNumber(p, allPlats, this.stationTracks(id));
      const track = t("blueprint.withLevel", {
        what: t("stopMarkers.platformTrack", { num, bound: compass(p.heading) }),
        level: t("widgets.level", { level: levelLabel(lv) }),
      });
      const loop = this.loopHint(this.tierOf(id));
      const key = `${id}/${p.side}/${p.place}`;
      const sameUsers = this.exact ? (this.platUsers.get(key) ?? []) : [];
      const oppUsers = this.exact && p.side < 2 ? (this.platUsers.get(`${id}/${1 - p.side}/${p.place}`) ?? []) : [];
      const isOn = this.platOn(id, p);
      const reach = isOn ? true : this.platReachOf(id, p.side, p.place);
      const oppNote = this.exact && !isOn && reach !== false && oppUsers.length > 0 && sameUsers.length === 0 ? [t("stopMarkers.oppositeUsed")] : [];
      const movesPick = !isOn && allPlats.some((q) => q.side === p.side && q !== p && this.platOn(id, q));
      const pin = isOn ? (p.pin ?? -1) : -1;
      const pinNote = pin === 1 ? [t("exactStops.pinnedTip")] : pin === 0 ? [t("exactStops.autoTip")] : [];
      const action = isOn
        ? [...pinNote, t("stopMarkers.platformOff")]
        : reach === false
          ? [this.platWhy(id, p.side, p.place)]
          : reach === true
            ? [t(movesPick ? "stopMarkers.platformMove" : "stopMarkers.platformOn")]
            : [];
      return [name, track, ...oppNote, ...action, ...loop];
    }
    // T-3711: the shift-click, a stop between the ends of an open line served one way or both ways again
    const ends = this.line ? planStopsOf(this.line) : [];
    const middle = ends.length >= 3 && ends[0] !== ends[ends.length - 1] && id !== ends[0] && id !== ends[ends.length - 1];
    const shift = touchInput.peek() ? [] : this.oneStops.has(id) ? [t("stopMarkers.shiftBothWays")] : middle && !this.oneWay.has(id) ? [t("stopMarkers.shiftOneWay")] : [];
    const shiftAdd = touchInput.peek() || this.closedLine() ? [] : [t("stopMarkers.shiftAddOneWay")];
    const hv = this.line ? hoverTier(this.line.num, Number(id)) : null;
    const tier = hv ? (TIER_NAMES[hv[0]] ?? "cut") : this.tierOf(id);
    const loop = this.loopHint(tier);
    switch (tier) {
      case "on": return [name, t("stopMarkers.remove"), ...shift, ...loop];
      case "close":
      case "open":
      case "unturn": return [name, t("stopMarkers.remove"), ...loop];
      case "turn": return [name, t("stopMarkers.remove"), ...shift, ...loop];
      case "route": return [name, t("stopMarkers.add"), ...shiftAdd];
      case "reroute": return [name, t("stopMarkers.addReroute"), ...shiftAdd];
      case "reverse": {
        const at = hv ? (this.byNum.get(hv[1]) ?? "") : this.revAt.get(id);
        return [name, at === "" ? t("stopMarkers.reverseEnd", { tram: this.tram }) : this.names.get(at ?? "") ? t("stopMarkers.reverseAt", { name: this.names.get(at ?? ""), tram: this.tram }) : t("stopMarkers.reverseSome", { tram: this.tram }), ...shiftAdd];
      }
      case "tram": return [name, t("issues.tramTrack")];
      case "port": return [name, t("issues.portStop")];
      case "oneWay": return [name, t("stopMarkers.wrongWay")];
      default: return [name, t("stopMarkers.noTrack")];
    }
  }

  private showTag(lines: string[], px: number, py: number, bad = false) {
    this.tag.className = "tool-tag stop-tag" + (bad ? " bad" : "");
    tagLines(this.tag, lines);
    this.tag.style.display = "";
    this.tag.style.transform = `translate(${Math.round(px + 14)}px, ${Math.round(py + 12)}px)`;
  }

  private hideTag() {
    this.tag.style.display = "none";
    this.reasonFor = null;
    this.hoverPlat = null;
    window.clearTimeout(this.reasonTimer);
  }

  /** Show a refusal tag and notice for a rejected stop/platform click, clearing its highlight ring. */
  private refuseMark(id: string, lines: string[], px: number, py: number, notice = lines.join(" ")) {
    this.clearHot();
    this.hideTag();
    this.reasonFor = id;
    this.showTag(lines, px, py, true);
    this.reasonTimer = window.setTimeout(() => this.hideTag(), REASON_MS);
    say(notice, true);
  }

  /** The pointer moved over the map: the hover tag, and the pointer cursor over a marker. */
  hover(px: number, py: number, shift = false, onTrack: () => boolean = () => false) {
    this.hoverPlat = null;
    this.pointer = { px, py };
    const h = this.hit(px, py), id = h?.id ?? null;
    if (!h || h.side === null) this.platReachNext = null;
    // T-3981: hovering a pushed platform circle lights its station on the map and highlights only that circle
    const refusedHere = id !== null && this.reasonFor === id;
    const nextPlat = !refusedHere && h && h.side !== null ? `${h.id}/${h.side}/${h.place}` : null;
    const nextSt = nextPlat ? id : null;
    if (nextPlat !== this.hotPlat || nextSt !== this.hotStation) {
      this.hotPlat = nextPlat;
      this.hotStation = nextSt;
      setToolHot(nextSt ? { stations: [nextSt], buses: [] } : null);
      this.place();
    }
    // T-4929, T-5143: over a waypoint's dot, its click; Shift held over track (or a circle in exact mode), or an armed
    // exact-row waypoint button over any track, the click that adds one
    const add = this.line && this.exact ? exactRowAdd.peek() : null;
    const rowAdd = add && add.line === this.line?.num ? add : null;
    if (rowAdd?.kind === "waypoint") {
      const overTrack = onTrack();
      this.map.getCanvas().style.cursor = overTrack ? "pointer" : "crosshair";
      if (this.reasonFor !== null) this.hideTag();
      if (overTrack) this.showTag(id !== null ? [this.names.get(id) ?? t("stopMarkers.station"), t("ferryDraw.addWay")] : [t("ferryDraw.addWay")], px, py);
      else this.hideTag();
      return;
    }
    if (this.viaDrag) {
      this.map.getCanvas().style.cursor = "grabbing";
      return;
    }
    const via = id === null && this.line ? this.viaAt(px, py)?.via ?? null : null;
    const shiftVia = shift && !touchInput.peek() && this.line !== null && ((id === null && !via && onTrack()) || (id !== null && this.exact));
    this.map.getCanvas().style.cursor = via ? "grab" : id ? "pointer" : "crosshair";
    if (id === null) {
      if (this.reasonFor !== null) return;
      if (via) this.showTag([t("stopMarkers.removeWaypoint"), t("ferryDraw.dragMove")], px, py);
      else if (shiftVia) this.showTag([t("ferryDraw.addWay")], px, py);
      else this.hideTag();
      return;
    }
    if (shiftVia) {
      if (this.reasonFor !== null) this.hideTag();
      this.showTag([this.names.get(id) ?? t("stopMarkers.station"), t("ferryDraw.addWay")], px, py);
      return;
    }
    if (rowAdd?.kind === "stop" && !NO_CLICK_TIERS.has(this.tierOf(id))) {
      if (this.reasonFor !== null && this.reasonFor !== id) this.hideTag();
      if (this.reasonFor === null) this.showTag([this.names.get(id) ?? t("stopMarkers.station"), t("exactStops.clickAddStop")], px, py);
      return;
    }
    // (a click there adds or takes out a stop: its path and insert tier are read from a dry run, T-4147, T-4097, T-5875)
    if (this.line && h?.side === null && !NO_CLICK_TIERS.has(this.tierOf(id))) {
      const lineNum = this.line.num;
      hoverStop(lineNum, Number(id), () => {
        if (this.line?.num !== lineNum || this.reasonFor !== null || this.tag.style.display === "none") return;
        const p = this.pointer;
        if (!p) return;
        const cur = this.hit(p.px, p.py);
        if (cur?.id === id && cur.side === null) this.showTag(this.words(id, null, 0), p.px, p.py);
      });
    }
    if (this.reasonFor !== null && this.reasonFor !== id) this.hideTag();
    this.hoverPlat = h && h.side !== null ? { id, side: h.side, place: h.place, px, py } : null;
    if (this.line && h && h.side !== null) this.askPlatReach(id);
    else this.platReachNext = null;
    if (this.reasonFor === null) this.showTag(this.words(id, h?.side ?? null, h?.place ?? 0), px, py);
  }

  /** A click on the marker of station `id`: the stop added or taken out; with Shift held (T-3711) added as a stop
   * served one way, or a stop made one way or both ways again. */
  activate(id: string, px: number, py: number, shift = false) {
    if (this.swallow) return void (this.swallow = false);
    // T-3118: the touch Loop button was on
    if (loopTap.peek()) {
      loopTap.value = false;
      return this.loopAt(id, px, py);
    }
    const refused = this.tierOf(id);
    if (refused === "tram" || refused === "port") {
      this.refuseMark(id, [t(refused === "port" ? "issues.portStop" : "issues.tramTrack")], px, py);
      return;
    }
    if (refused === "oneWay") {
      const name = this.names.get(id) ?? t("stopMarkers.thatStation");
      this.refuseMark(id, [t("stopMarkers.oneWayBlocked", { name }), t("stopMarkers.oneWayHint")], px, py);
      return;
    }
    if (refused === "cut") {
      const name = this.names.get(id) ?? t("stopMarkers.thatStation");
      this.refuseMark(id, [t("stopMarkers.cutOff", { name }), t("stopMarkers.drawFirst")], px, py);
      this.showGap(id);
      return;
    }
    this.hideTag();
    // T-4749: a platform button turns its platform alone
    const h = this.hit(px, py);
    if (h?.id === id && h.side !== null) {
      const p = this.plats.get(id)?.find((q) => q.side === h.side && q.place === h.place);
      if (p && !this.platOn(id, p) && this.platReachOf(id, h.side, h.place) === false) {
        const msg = this.platWhy(id, h.side, h.place);
        this.refuseMark(id, [this.names.get(id) ?? t("stopMarkers.station"), msg], px, py, msg);
        return;
      }
      this.guessPlat(id, h.side, h.place);
      this.platform(Number(id), h.side, h.place);
      return;
    }
    // a shift-click on a stop keeps it a stop
    if (!(shift && this.tierOf(id) === "on")) this.guessClick(id);
    this.toggle(Number(id), shift);
    // T-4097: what a second click here would draw, read behind this one
    if (this.line) hoverStop(this.line.num, Number(id));
  }

  /** T-3109: a right click (or a long press) on the marker of station `id`: the loop there closed, opened or
   * turned round, or a word that there is none. */
  private loopAt(id: string, px: number, py: number) {
    if (!this.line) return;
    // T-4223: the page's own estimate never offers a loop, so until the worker's tiers for the line's stops are in
    // (a moment after each stop click; many seconds on a big network) the right click waits for them
    if (!this.tiersFresh()) {
      this.loopWait = { line: this.line.num, id, px, py };
      return;
    }
    const tier = this.tierOf(id);
    this.hideTag();
    if (LOOP_TIERS.has(tier)) return this.loop(Number(id), tier);
    // T-3118: any stop of a loop opens it there
    if (tier === "on" && this.closedLine()) return this.loop(Number(id), "open");
    const why = this.noLoopWhy(id);
    this.refuseMark(id, [this.names.get(id) ?? t("stopMarkers.station"), why], px, py, why);
  }

  /** T-4223: why a right click on station `id` makes no loop: at an end of an open line the track would make its
   * trains reverse (`close_offer`), elsewhere only the ends close one */
  private noLoopWhy(id: string): string {
    const s = this.line ? planStopsOf(this.line) : [];
    if (s.length < 2 || this.closedLine()) return t("stopMarkers.noLoop");
    if (id === s[0] || id === s[s.length - 1]) return t("stopMarkers.noLoopEnd", { tram: this.tram });
    return t("stopMarkers.noLoopMiddle");
  }

  /** T-4223: the tiers on hand are the worker's for the line's stops as they are, with no stop click of it still out */
  private tiersFresh(): boolean {
    if (!this.line) return false;
    const head = `${this.line.num}:`;
    for (const k of this.guess.keys()) if (k.startsWith(head)) return false;
    return this.workerStops === planStopsOf(this.line).join();
  }

  /** T-4223: the right click that waited for the worker's tiers, made once they are in */
  private loopWaited() {
    const q = this.loopWait;
    if (!q || !this.tiersFresh()) return;
    this.loopWait = null;
    if (this.line?.num === q.line) this.loopAt(q.id, q.px, q.py);
  }

  /** the line being edited is a loop: its last stop is its first */
  private closedLine(): boolean {
    const s = this.line ? planStopsOf(this.line) : [];
    return s.length >= 3 && s[0] === s[s.length - 1];
  }

  private pressDown(e: PointerEvent) {
    const touch = e.pointerType === "touch";
    if (touch) {
      this.fingers.add(e.pointerId);
      if (this.fingers.size > 1) {
        this.pressEnd();
        this.cancelViaDrag();
        return;
      }
    }
    if (!this.line || !e.isPrimary) return this.pressEnd();
    if (!touch && e.button !== 0) return;
    if (e.target !== this.map.getCanvas()) return;
    const r = this.map.getContainer().getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const id = this.pick(x, y);
    this.pressEnd();
    if (id !== null) {
      if (!touch) return;
      const timer = window.setTimeout(() => {
        this.press = null;
        this.swallow = true;
        navigator.vibrate?.(15);
        this.loopAt(id, x, y);
      }, LONG_PRESS_MS);
      this.press = { kind: "loop", id, x, y, timer };
      return;
    }
    // T-4984: a press on a waypoint dot drags it (mouse or touch); a plain click/tap still reaches clickVia to remove it
    const hit = this.viaAt(x, y, touch ? 8 : 3);
    if (hit) {
      this.map.dragPan.disable();
      this.viaPress = { via: hit.via, k: hit.k, x, y, touch, pointerId: e.pointerId };
      return;
    }
    // T-4984: holding a finger on track places a waypoint (as holding on water in the ferry tool)
    if (touch && this.line.stops.length >= 2 && this.viaTrack(x, y)) {
      const timer = window.setTimeout(() => {
        this.press = null;
        const at = this.viaTrack(x, y);
        if (!at) return;
        this.swallow = true;
        navigator.vibrate?.(15);
        this.pointer = { px: x, py: y };
        this.addVia(at);
      }, LONG_PRESS_MS);
      this.press = { kind: "via", x, y, timer };
    }
  }

  private pressMove(e: PointerEvent) {
    const r = this.map.getContainer().getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const p = this.press;
    if (p && e.pointerType === "touch" && Math.hypot(px - p.x, py - p.y) > PRESS_SLOP_PX) this.pressEnd();
    const vp = this.viaPress;
    if (!vp || e.pointerId !== vp.pointerId) return;
    if (!this.viaDrag) {
      if (Math.hypot(px - vp.x, py - vp.y) < (vp.touch ? PRESS_SLOP_PX : 3)) return;
      this.viaDrag = { via: vp.via, k: vp.k, px, py, target: null };
      this.hideTag();
      setGrabbing(true);
    }
    this.viaDrag.px = px;
    this.viaDrag.py = py;
    this.viaDrag.target = this.viaTrack(px, py);
    this.place();
  }

  private pressUp(e: PointerEvent) {
    if (e.pointerType === "touch") this.fingers.delete(e.pointerId);
    this.pressEnd();
    if (this.swallow) window.setTimeout(() => (this.swallow = false), 400);
    const vp = this.viaPress;
    if (!vp || e.pointerId !== vp.pointerId) return;
    const drag = this.viaDrag;
    this.viaPress = null;
    this.viaDrag = null;
    this.map.dragPan.enable();
    if (!drag) return;
    setGrabbing(false);
    this.swallowVia = true;
    window.setTimeout(() => (this.swallowVia = false), 400);
    if (e.type === "pointerup" && drag.target) {
      const { edge, slot, at } = drag.target;
      this.vias = this.vias.map((x, k) => (k === drag.k ? { ...x, edge, slot, at } : x));
      this.place();
      this.moveVia(drag.via.index, drag.target);
    } else {
      this.place();
    }
  }

  private cancelViaDrag() {
    const had = this.viaDrag !== null;
    if (this.viaPress || this.viaDrag) this.map.dragPan.enable();
    if (had) setGrabbing(false);
    this.viaPress = null;
    this.viaDrag = null;
    if (had) this.place();
  }

  private pressEnd() {
    if (this.press) window.clearTimeout(this.press.timer);
    this.press = null;
  }

  /** T-1896: where the line's track and station `id`'s are nearest, drawn for a few seconds. */
  private showGap(id: string) {
    if (!this.line || !planStopsOf(this.line).length) return;
    const asked = ++this.gapAsked, line = this.line.num;
    void queryClock({ what: "stopGap", line, station: Number(id) }).then((d) => {
      if (asked !== this.gapAsked || this.line?.num !== line) return;
      if (d && d.length === 4) this.gap.show([d[0], d[1]], [d[2], d[3]]);
      if (DEBUG) (window as unknown as { twGap?: number[] | null }).twGap = d && d.length === 4 ? Array.from(d) : null;
    });
  }
}

const DEBUG = new URLSearchParams(location.search).get("debug") === "1";
