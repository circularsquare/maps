// Stop editing on the map (T-233, docs/ui-building.md): while a line's stops are being edited every
// station with usable track carries a round toggle marker over everything else. A stop is a disc in the line's
// colour inside a white or blueprint ring inside a dark one; the others are hollow, with no
// line colour at all (a plain grey ring, T-476). Stations a stop can be added at without changing
// the line's path (on it, or past an end on track it can carry on over, T-237) are drawn on top, a
// little smaller than the stops. The bulk tiers are the clock worker's, read from the line's stored
// route and track walks (`TrackApi::marker_tiers`); the loop offers (`TrackApi::loop_tiers`), which take
// seconds on a big network, are asked only for a right click or a resting pointer; the hovered station's
// tier and refusal come from its dry click (`editPath`). The rest sit behind,
// smaller and greyer still: either joined to the route by track (a click adds the stop and the route
// changes) or not joined at all (a click says why it cannot be added).
//
// The markers are plain DOM over the map and take no pointer events: the map's own click and
// mousemove (main.ts -> map/tools.ts) work out what the pointer is on (`aimAt`, map/lineTool.ts) and call `hover` and
// `activate` here with it, so the wheel and dragging still reach the map under a marker. A click adds or removes a stop and nothing else; a right
// click, or a finger held on a marker, closes or opens a loop or turns the line round one (T-3109). Everything else the mode changes (the demand views
// hidden, other lines dimmed) is a class on the page and one renderer option (main.ts, style.css).

import { t } from "../i18n";
import { effect } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { levelLabel } from "../game/format";
import { END_WHY, endWhyAt } from "../game/endWhy";
import { shapeOf } from "../game/lineShapeState";
import { noRoomForCrossovers } from "../game/issues";
import { stationNodes } from "../game/links";
import { sortLines } from "../game/placeLineOrder";
import { compass } from "../game/oneTrack";
import { inkOn, levelColour } from "../game/palette";
import { modeTrack, runsOn, specOf, TRACK_SPECS } from "../game/trackKinds";
import { modeOf } from "../game/vehicle";
import type { LineInput, LineVia, StationInput, TrackEdge, TrackNode, WorldView } from "../game/types";
import { stopRowAdd, lineDraft, loopTap, newLine, stopEditing, viaTap } from "../game/ui";
import { afterStopEdits, rightHand, say, stopsQueued, world } from "../game/world";
import { bulletNode } from "../game/bullet";
import { exactRows, lastRowAt, platNumbers, type PlaceRef } from "../game/exactRows";
import { lineDrawnReversed } from "../game/northUp";
import { stationSide } from "../game/trackShare";
import { halfFill } from "./halfDot";
import { headingOnScreen } from "./stopHeading";
import { CHEV_PX_PER_UNIT, headingChevron, setTurnSign } from "./trackTagRows";
import { nearestPoint, slotLines } from "./trackStrokes";
import { plannedRails } from "./movePlan";
import { edgeOff, hidden, slotHidden } from "./visibility";
import { fractionAlong, pointAlong } from "./stationSnap";
import { editsSentCount } from "../game/pending";
import { gameStamp, queryClock, SKIPPED_QUERY } from "../workers/clockClient";
import type { EditOp, PlaceOut, PlaceVia } from "../workers/protocol";
import { trackBuilt } from "../game/remove";
import { stopClick } from "../game/routeFaults";
import type { Aim } from "./lineTool";
import { askPath, hoverAnswer, hoverPath, isAsked, type PathTarget, pointerAt, targetOf } from "./lineToolAhead";
import { pointerRead } from "../workers/oneRead";
import { tagLines } from "./labelLayout";
import type { Overlay } from "./overlay";
import { hot, onHot, setToolHot } from "./hovered";
import { setGrabbing } from "./nodeDrag";
import { buildVisitLabels, platsFit, resolveOverlaps, stationCircles, trackNumber, type CircleItem, type CirclePlat } from "./stopCircleLayout";
import { toMerc01 } from "./geo";
import { touchInput } from "./touch";

type ViaHit = { edge: number; slot: number; at: number };

/** A station under the pointer, and the platform button there (T-4749): its side and place, a null side for the station. */
export type StopHit = { id: string; side: number | null; place: number };

type Op<K extends EditOp["op"]> = Extract<EditOp, { op: K }>;

/** What `op` clicks, for a held tag to stay while the pointer is on it; "" for what no hover asks again. */
export const spotOf = (op: EditOp): string =>
  "station" in op ? String(op.station) : op.op === "linePlace" && "edge" in op ? `track/${op.edge}/${op.slot}` : op.op === "dropCrossover" ? `crossover/${op.at}` : "";

const keyOf = (h: StopHit) => (h.side === null ? h.id : `${h.id}/${h.side}/${h.place}`);

const markOf = (aim: Aim | null): StopHit | null =>
  !aim ? null : "mark" in aim ? aim.mark : "refused" in aim ? aim.refused : "over" in aim ? aim.over : null;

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
  /** a ferry port or BRT station, which has no track */
  | "noTrack"
  | "otherKind"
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
/** T-7575: a pointer still this long on one of the line's stops has the loop offers asked for its tag */
const LOOP_REST_MS = 600;
/** what became of a question for the loop offers: answered, passed over (an edit waited behind it, or a newer question
 * took its place), or no worker to ask */
type LoopRead = "in" | "skipped" | "none";
/** the tiers a plain click refuses */
const HIDDEN_TIERS: ReadonlySet<StopTier> = new Set(["noTrack", "otherKind"]);
const NO_CLICK_TIERS: ReadonlySet<StopTier> = new Set([...HIDDEN_TIERS, "tram", "oneWay"]);
/** the marker tiers of a stop of the line (its loop offers are kept apart, `loopOffers`) */
const isStop = (tier: StopTier | undefined) => tier === "on" || tier === "open";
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

const TIER_NAMES: StopTier[] = ["on", "route", "reroute", "cut", "reverse", "close", "open", "turn", "unturn", "tram", "noTrack", "oneWay"];

/**
 * Tiers from the clock worker (T-237, T-5794): per station node `[node, tier, oneWay]`. `TrackApi::marker_tiers` gives every
 * station's: 0 on, 1 route, 2 reroute, 3 cut, 6 open, 10 noTrack; `TrackApi::loop_tiers` the stops with a loop offer: 5 close,
 * 7 turn, 8 unturn (4 reverse, 9 tram, 11 oneWay and 12 room come from the hover's dry click). `oneWay` is 1 for a one-way
 * station (`Network::one_way_station`), else -1.
 */
function tiersFrom(d: Float64Array, byNum: ReadonlyMap<number, string>): { tiers: Map<string, StopTier>; oneWayStations: Set<string> } {
  const tiers = new Map<string, StopTier>();
  const oneWayStations = new Set<string>();
  for (let i = 0; i + 2 < d.length; i += 3) {
    const id = byNum.get(d[i]);
    if (id === undefined) continue;
    tiers.set(id, TIER_NAMES[d[i + 1]] ?? "cut");
    if (d[i + 2] === 1) oneWayStations.add(id);
  }
  return { tiers, oneWayStations };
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

type PlatformSlots = Map<number, number>;
const slotsByNode = new WeakMap<TrackNode, PlatformSlots>();

function platformSlots(node?: TrackNode) {
  if (!node?.placeSlots) return;
  let places = slotsByNode.get(node);
  if (!places) {
    places = new Map();
    // A track can be constructed without changing the station node.
    const pairs = node.placeSlots;
    for (let j = 0; j + 1 < pairs.length; j += 2) places.set(pairs[j], pairs[j + 1]);
    slotsByNode.set(node, places);
  }
  return places;
}

/** T-4773: `place` the platform's key (255: it names no track), `across` where it lies across the station in tracks,
 * growing to the right of the way side 0 runs; a side with several platforms has a button each. `signs`:
 * `TrackApi::line_turn_signs` */
function platsFrom(rows: Float64Array, dim: Float64Array | null, signs: Float64Array | null, w: WorldView, nums?: ReadonlyMap<string, string>): Map<string, Plat[]> {
  const byNum = new Map(w.save.stations.map((s) => [s.num, s.id]));
  const out = new Map<string, Plat[]>();
  const turns = new Map<string, { turn: number; several: boolean }>();
  for (let i = 0; signs && i + 4 < signs.length; i += 5) {
    turns.set(`${signs[i]}/${signs[i + 1]}/${signs[i + 2]}`, { turn: signs[i + 3], several: signs[i + 4] === 1 });
  }
  for (const d of [rows, dim]) {
    if (!d) continue;
    for (let i = 0; i + 6 < d.length; i += 7) {
      const id = byNum.get(d[i]);
      if (id === undefined) continue;
      const on = d[i + 3] === 1;
      const side = d[i + 1], place = d[i + 4], standIn = d[i + 6] >= 3, pin = d[i + 6] - (standIn ? 3 : 0);
      const key = `${d[i]}/${side}/${place}`, num = on ? nums?.get(key) : undefined;
      (out.get(id) ?? out.set(id, []).get(id)!).push({ side, heading: d[i + 2], on, place, across: d[i + 5], pin, standIn, num, ...turns.get(key), against: d === dim });
    }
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
const RANK: Record<StopTier, number> = { on: 3, close: 3, open: 3, turn: 3, unturn: 3, route: 2, reroute: 1, reverse: 1, cut: 0, tram: 0, noTrack: 0, otherKind: 0, oneWay: 0 };

export class StopMarkers {
  private box: HTMLDivElement;
  private tag: HTMLDivElement;
  private marks = new Map<string, Mark>();
  private tiers = new Map<string, StopTier>();
  /** T-7764: stations whose own platforms serve one direction only (`marker_tiers` column 2 == 1) */
  private oneWayStations = new Set<string>();
  private names = new Map<string, string>();
  private line: LineInput | null = null;
  private colour = "#888";
  /** T-3041: the stops of a turned line served one way, with the stops either side of them on the walk */
  /** T-3122: the stops the line serves one way, to the heading of its trains there (`LineStats.oneWayAt`) */
  private oneWay = new Map<string, number>();
  /** T-3711: the stops the player made one way with a shift-click (`LineStats.oneStops`) */
  private oneStops = new Set<string>();
  /** T-7496: the stops only one direction's trains stop at (`LineStats.stopRuns`) */
  private oneRun = new Set<string>();
  /** the line can't be a loop run both ways: a loop run one way has one lap, and a broken one's stats don't say which it is */
  private oneLap = false;
  private index = new Map<string, number>();
  private netSeen: unknown = null;
  private size = 0;
  private reasonTimer = 0;
  private reasonFor: string | null = null;
  /** the map spot (Mercator 0..1) a timed tag stays on */
  private heldAt: [number, number] | null = null;
  /** the last tiers asked of the clock worker; an older answer is dropped */
  private asked = 0;
  /** T-7575: the last loop offers asked (`TrackApi::loop_tiers`), for the network and line of `stamp`; `offers` once in */
  private loops: { stamp: string; offers: Map<string, StopTier> | null; read: Promise<LoopRead> } | null = null;
  /** T-4223: the newest right click, while it waits for those offers */
  private loopWait: { line: number } | null = null;
  /** T-7575: the pointer still on stop `id`, and the timer that asks the loop offers for its tag */
  private rest: { id: string; timer: number } | null = null;
  private mode: ReturnType<typeof modeOf> = "train";
  private seenWorld: WorldView | null = null;
  private seenLine: number | null = null;
  /** T-3159: a clicked marker drawn in its new tier at the click, until its edit is answered; `n` clicks are out */
  private guess = new Map<string, { tier: StopTier; prev: StopTier; n: number }>();
  /** a guess's key: the line's, since its clicks may still be out while another line is edited (T-3731) */
  private guessKey = (line: number, id: string) => `${line}:${id}`;
  /** T-4749: per station, its platforms for the line being edited, the worker's last word */
  private plats = new Map<string, Plat[]>();
  /** T-5140: other rail lines occupying each platform `${station}/${side}/${place}` */
  private platUsers = new Map<string, number[]>();
  private linesByNum = new Map<number, LineInput>();
  /** T-4749: the platform buttons, by `${station}/${side}/${place}` */
  private platMarks = new Map<string, Mark & { id: string; side: number; place: number }>();
  /** T-5122: stations that currently show individual platform circles */
  private platStations = new Set<string>();
  /** T-4749: platforms drawn as clicks leave them (`on`, by `${side}/${place}`), by `${line}:${station}`: `n` clicks out
   * there, and once none is, the platforms asked after (`asked`), whose answer ends it */
  private platGuess = new Map<string, { on: Map<string, boolean>; n: number; asked: number }>();
  private platAsked = 0;
  /** T-5195: per-platform reachability (`TrackApi::platform_reach_at`), keyed by `${station}/${side}/${place}`, for the
   * current `(game, after, line)` so hover never promises an unreachable add/move. T-5237: `[why, from, to, moves]`, why 1
   * taken, 0 no route, 2 one-way track, 3 tram track, 4 no room for crossovers between stations `from` and `to`. */
  private platReach = new Map<string, [number, number, number, number]>();
  private platReachAsked = new Set<string>();
  private platReachStamp = "";
  private hoverPlat: { id: string; side: number; place: number; ghost: boolean } | null = null;
  /** T-5237: where the pointer last was on the map (CSS px), and what was there */
  private pointer: { px: number; py: number } | null = null;
  private aim: Aim | null = null;

  /** T-4929: the line's waypoints (`LineStats.vias`), each drawn as a dot on its track, and the piece rows they lie on */
  private vias: LineVia[] = [];
  private viaMarks: ViaMark[] = [];
  private edgesOf: { w: WorldView; by: Map<number, TrackEdge> } | null = null;
  /** T-3981: exact stops mode on the line being edited, its visits in running order, station levels, and hovered circle */
  private exact = false;
  private visits: number[] = [];
  private stations = new Map<string, StationInput>();
  private byNum = new Map<number, string>();
  private hotPlat: string | null = null;
  private hotStation: string | null = null;

  /** T-3109, T-4984: a finger down on a marker (loop) or track (waypoint), until it is held long enough, moves or lifts */
  private press: { kind: "loop"; id: string; x: number; y: number; timer: number } | { kind: "via"; x: number; y: number; timer: number } | null = null;
  /** the tap a long press leaves behind is not a click on the marker or track */
  private swallow = false;
  /** T-4984: mouse or touch press/drag on a waypoint dot, and active touch pointers */
  private viaPress: { ref: PlaceRef; k: number; x: number; y: number; touch: boolean; pointerId: number } | null = null;
  private clicked: string | null = null;
  private viaDrag: { ref: PlaceRef; k: number; px: number; py: number; target: ViaHit | null } | null = null;
  private swallowVia = false;
  private fingers = new Set<number>();

  constructor(private map: MlMap, private overlay: Overlay, private toggle: (station: number, oneWay: boolean) => void, private loop: (station: number, tier: StopTier) => void, private platform: (station: number, side: number, place: number) => void, private viaTrack: (px: number, py: number) => ViaHit | null, private addVia: (at: ViaHit) => void, private moveVia: (via: PlaceRef, to: ViaHit) => void) {
    this.box = document.createElement("div");
    this.box.className = "stop-marks";
    this.box.style.display = "none";
    this.tag = document.createElement("div");
    this.tag.className = "tool-tag stop-tag";
    this.tag.style.display = "none";
    map.getContainer().append(this.box, this.tag);
    overlay.afterMapFrame.push(() => {
      this.place();
      this.placeHeld();
    });
    onHot(() => this.place());
    map.on("contextmenu", (e) => {
      if (!this.line) return;
      e.originalEvent.preventDefault();
      // a held finger makes one too: its own long press has dealt with it
      if (touchInput.peek()) return;
      const { x, y } = e.point;
      const mark = this.pick(x, y, this.hit(x, y), "loop");
      if (mark) void this.loopAt(mark.id, x, y);
    });
    effect(() => {
      stopRowAdd.value;
      viaTap.value;
      hoverPath(null); // what the pointer is on is another edit now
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
        this.clicked = null;
        this.line = null;
        this.exact = false;
        this.visits = [];
        this.vias = [];
        this.seenLine = null;
        this.loopWait = null;
        this.endRest();
        this.tiers = new Map();
        this.oneWayStations = new Set();
        this.plats = new Map();
        this.platUsers = new Map();
        this.clearPlats();
        this.clearHot();
        this.hideTag();
        this.overlay.invalidate();
        return;
      }
      // lineDraft is set again after every stop edit with the same line: nothing to do then
      if (w === this.seenWorld && id === this.seenLine && this.line) return;
      const sameLine = id === this.seenLine && this.line !== null;
      if (!sameLine) this.clicked = null;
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
        this.endRest();
        this.plats = new Map();
        this.platUsers = new Map();
        this.clearPlats();
        this.clearHot();
        this.hideTag();
        return;
      }
      if (!sameLine) {
        this.cancelViaDrag();
        this.loopWait = null;
        this.endRest();
        this.plats = new Map();
        this.platUsers = new Map();
        this.clearPlats();
      }
      const st = w.lineStats[this.line.id];
      this.colour = this.line.colour;
      this.mode = modeOf(st);
      this.exact = !!st?.exact;
      this.visits = st?.visits ?? [];
      this.oneWay = new Map(Object.entries(st?.oneWayAt ?? {}));
      this.oneStops = new Set(st?.oneStops ?? []);
      this.oneRun = new Set(Object.keys(st?.stopRuns ?? {}));
      this.oneLap = this.closedLine() && (!st?.loop || st.oneWay);
      this.vias = st?.vias ?? [];
      this.linesByNum = new Map(w.save.lines.map((l) => [l.num, l]));
      this.box.style.setProperty("--c", this.colour);
      this.box.style.setProperty("--ct", inkOn(this.colour));
      this.box.classList.toggle("exact", this.exact);
      this.names = new Map(w.save.stations.map((s) => [s.id, s.name]));
      this.byNum = new Map(w.save.stations.map((s) => [s.num, s.id]));
      this.stations = new Map(w.save.stations.map((s) => [s.id, s]));
      // Until the worker answers, the line's stops show as stops, other stations keep their last answer on the same line
      // (a removed stop flips to "route", as `guessClick` does), and one with none shows as a plain circle.
      const stops = new Set(this.line.stops), last = sameLine ? this.tiers : null;
      this.tiers = new Map(w.save.stations.map((s): [string, StopTier] => {
        const was = last?.get(s.id);
        return [s.id, s.port || s.brt ? "noTrack" : stops.has(s.id) ? "on" : !was || was === "otherKind" ? "reroute" : isStop(was) ? "route" : was];
      }));
      this.applyGuesses();
      this.applyKinds(stops);
      // ask markers before platforms so non-stop markers don't queue behind `askPlats`
      const asked = ++this.asked;
      void queryClock({ what: "markerTiers", line: id }).then((d) => {
        if (!d || asked !== this.asked || world.peek() !== w || this.line?.num !== id) return;
        const parsed = tiersFrom(d, this.byNum);
        this.tiers = parsed.tiers;
        this.oneWayStations = parsed.oneWayStations;
        this.applyGuesses();
        this.applyKinds(stops);
        this.place();
        this.overlay.invalidate();
      });
      this.askPlats();
      this.place();
      // the network the renderer holds follows the world a moment later
      requestAnimationFrame(() => this.place());
      this.overlay.invalidate();
    });
  }

  /** T-4749, T-5140, T-6207: the line's platforms and the other lines on them (and platform visit numbers in exact mode)
   * from the worker; its answer ends the guesses settled before it was asked */
  private askPlats() {
    const line = this.line?.num, lineId = this.line?.id, stops = this.line?.stops, w = world.peek();
    if (line === undefined || lineId === undefined || !stops || !w) return;
    const asked = ++this.platAsked;
    const exact = this.exact;
    void Promise.all([
      queryClock({ what: "linePlatforms", line }),
      queryClock({ what: "lineTurnSigns", line }),
      queryClock({ what: "linePlatformUsers", line }),
      exact ? queryClock({ what: "linePlatformVisits", line }) : Promise.resolve(null),
      exact ? queryClock({ what: "linePlatformsAgainst", line }) : Promise.resolve(null),
    ]).then(([d, signs, u, pv, dim]) => {
      if (!d || asked !== this.platAsked || world.peek() !== w || this.line?.num !== line) return;
      const st = w.lineStats[lineId];
      const flip = exact && lineDrawnReversed(stops, w, !!st?.loop);
      const visits = exact && pv && st?.visits?.length ? exactRows(st.visits, flip) : null;
      this.plats = platsFrom(d, dim, signs, w, visits ? platNumbers(visits, pv!) : undefined);
      if (visits) for (const [id, ps] of this.plats) for (const p of ps) {
        const last = p.num && lastRowAt(visits, pv!, `${Number(id)}/${p.side}/${p.place}`);
        if (last) p.drop = last.n;
      }
      this.platUsers = u ? platUsersFrom(u, w) : new Map();
      for (const [k, g] of this.platGuess) if (k.startsWith(`${line}:`) && g.n === 0 && g.asked <= asked) this.platGuess.delete(k);
      this.place();
    });
  }

  /** Without turn back signs a normal line needs circles only where it has a choice on a side it stops on. */
  private buttonsFor(id: string, tier: StopTier, zoom: number): Plat[] | null {
    const rows = this.plats.get(id);
    if (!rows || NO_CLICK_TIERS.has(tier)) return null;
    const turns = rows.some((p) => !!p.turn);
    if (this.adding()) return this.exact ? rows.filter((p) => !p.against && p.turn !== 2) : null;
    if (turns) {
      const all = rows.filter((p) => !p.against);
      // Further out only the signs have room.
      return platsFit(all, this.exact, zoom) ? all : all.filter((p) => p.turn !== undefined || this.platOn(id, p));
    }
    if (this.exact) return rows;
    if (!isStop(tier)) return null;
    const sides = new Set(rows.filter((p) => this.platOn(id, p)).map((p) => p.side)), at = rows.filter((p) => sides.has(p.side));
    return at.length > sides.size ? at : null;
  }

  /** A lit circle stands for the whole stop on a normal line without turn back signs. */
  private wholeStop(id: string, side: number, place: number): boolean {
    const rows = this.exact ? undefined : this.plats.get(id);
    if (!rows || rows.some((p) => !!p.turn)) return false;
    const p = rows.find((q) => q.side === side && q.place === place);
    return !!p && this.platOn(id, p) && !this.platStandsIn(id, p);
  }

  /** The other lines on platform `p` of station `id`, those there the other way, and whether it is a turn back sign: trains use
   * the platform both ways there, so its lines are all one list. */
  private usersOf(id: string, p: Plat): { same: number[]; opposite: number[]; sign: boolean } {
    const sign = p.turn !== undefined && !this.adding();
    const on = (side: number) => this.platUsers.get(`${id}/${side}/${p.place}`) ?? [];
    const same = on(p.side), opposite = p.side < 2 ? on(1 - p.side) : [];
    return sign ? { same: [...new Set([...same, ...opposite])], opposite: [], sign } : { same, opposite, sign };
  }

  /** Whether a click puts a waypoint or the armed row's stop on the line. */
  private adding(): boolean {
    return viaTap.peek() || stopRowAdd.peek() !== null;
  }

  private platOn(id: string, p: Plat): boolean {
    if (p.against) return false;
    if (this.exact) return p.on;
    return this.guessed(id, p) ?? p.on;
  }

  private guessed(id: string, p: Plat): boolean | undefined {
    return this.line ? this.platGuess.get(`${this.line.num}:${id}`)?.on.get(`${p.side}/${p.place}`) : undefined;
  }

  /** T-7764: a train stops here in place of another station: the click adds a stop, and the circle stays on */
  private platStandsIn(id: string, p: Plat): boolean {
    return !!p.standIn && this.guessed(id, p) === undefined;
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
    pointerRead.drop("map");
    this.hoverPlat = null;
  }

  /** What an answer about the line holds for: the game, the edits sent before it was asked (the worker answers in order) and the line. */
  private stamp(): string {
    return this.line ? `${gameStamp.peek()}:${editsSentCount()}:${this.line.num}` : "";
  }

  /** T-5195: keep `platReach` scoped to the current game, edit count and line. */
  private syncPlatReach(): string {
    const stamp = this.stamp();
    if (stamp !== this.platReachStamp) {
      this.platReachStamp = stamp;
      this.platReach.clear();
      this.platReachAsked.clear();
    }
    return stamp;
  }

  private platReachOf(id: string, p: Plat): boolean | undefined {
    if (p.against) return false;
    const { side, place } = p;
    this.syncPlatReach();
    const r = this.platReach.get(`${id}/${side}/${place}`);
    return r && r[0] === 1;
  }

  /** Whether this platform is drawn grey: its own track runs against, or a hovered click was refused for one-way. */
  private platWrongWay(id: string, p: Plat): boolean {
    if (p.against) return true;
    this.syncPlatReach();
    return this.platReach.get(`${id}/${p.side}/${p.place}`)?.[0] === 2;
  }

  private platMoves(id: string, side: number, place: number): boolean {
    this.syncPlatReach();
    return this.platReach.get(`${id}/${side}/${place}`)?.[3] === 1;
  }

  /** T-5237: a refused platform's hover gives the same reason as the click. */
  private platWhy(id: string, p: Plat): string {
    if (p.against) return t("stopMarkers.wrongWay");
    const r = this.platReach.get(`${id}/${p.side}/${p.place}`);
    if (r?.[0] === 4) return noRoomForCrossovers(r[1], r[2]);
    return r?.[0] === 2 ? t("stopMarkers.wrongWay") : r?.[0] === 3 ? t("issues.tramTrack") : t("issues.linePath");
  }

  private recordPlatReach(id: string, side: number, place: number, key: string, line: number, stamp: string, d: Float64Array | null) {
    if (!d || this.line?.num !== line || this.syncPlatReach() !== stamp) return;
    this.platReachAsked.add(key);
    if (d.length >= 6) {
      this.platReach.set(key, [d[2], d[3], d[4], d[5]]);
      if (d[2] !== 1) this.place();
      const hp = this.hoverPlat;
      if (hp?.id === id && hp.side === side && hp.place === place) this.reword();
    }
    this.askPlatReach(id);
  }

  /** What a click on the platform circle `h` sends: with several numbers in it, it takes one of those stops off (T-7864),
   * unless the line turns back on more platforms there. */
  circleOp(line: number, h: StopHit): Op<"platformStop"> | PlaceOut {
    const p = this.plats.get(h.id)?.find((q) => q.side === h.side && q.place === h.place);
    const drop = p?.several ? undefined : p?.drop;
    return drop !== undefined ? { op: "linePlace", line, out: drop } : { op: "platformStop", line, station: Number(h.id), side: h.side!, place: h.place };
  }

  /** One owner for platform circle reads: hovered button first (with `path` when it can show a ghost), then the rest. */
  private askPlatReach(id: string) {
    if (!this.line || this.hoverPlat?.id !== id) return;
    this.syncPlatReach();
    const line = this.line.num;
    const h = this.hoverPlat;
    const rows = this.plats.get(id);
    const hovered = rows?.find((p) => p.side === h.side && p.place === h.place);
    if (!hovered || hovered.against) return;
    const target = targetOf(this.circleOp(line, h))!;
    if (h.ghost && !isAsked(target)) {
      const key = keyOf(h);
      // A stop taken off has no reach in its answer: a circle the line stops at needs none.
      askPath(target, (d) =>
        this.recordPlatReach(id, h.side, h.place, key, line, this.stamp(), target.what === "platformReach" ? d : d && new Float64Array(0)),
      );
      return;
    }
    const nextButton = () => {
      const hp = this.hoverPlat;
      if (!hp || hp.id !== id) return;
      const rs = this.plats.get(id);
      const cur = rs?.find((p) => p.side === hp.side && p.place === hp.place);
      if (!cur || cur.against) return;
      const unasked = (p: Plat) => !p.against && !this.platReachAsked.has(keyOf({ id, side: p.side, place: p.place }));
      return unasked(cur) ? cur : rs?.find(unasked);
    };
    if (!nextButton()) return;
    pointerRead.ask(() => {
      if (!this.line || this.hoverPlat?.id !== id) return;
      const curStamp = this.syncPlatReach();
      const curLine = this.line.num;
      const hp = this.hoverPlat;
      const cur = this.plats.get(id)?.find((p) => p.side === hp.side && p.place === hp.place);
      if (hp.ghost && cur && !isAsked(targetOf(this.circleOp(curLine, hp))!)) {
        this.askPlatReach(id);
        return;
      }
      // An edit can clear the answers while we wait for the pointer slot.
      const next = nextButton();
      if (!next) return;
      const { side, place } = next;
      const key = keyOf({ id, side, place });
      return queryClock({ what: "platformReach", line: curLine, station: Number(id), side, place }).then((d) => {
        if (d !== SKIPPED_QUERY) this.recordPlatReach(id, side, place, key, curLine, curStamp, d);
        return d;
      });
    }, "map", pointerAt(target));
  }

  /** T-5140: small gray line symbols on an occupied platform bubble, with a direction arrow where `arrow` */
  private setPlatHint(m: Mark, users: readonly number[], heading: number, arrow: boolean) {
    if (!users.length) {
      if (m.hint) m.hint.style.display = "none";
      return;
    }
    const lines = sortLines(users.flatMap((num) => this.linesByNum.get(num) ?? []));
    const key = `${lines.map((l) => l.num).join(",")}|${arrow ? Math.round(heading / 5) : ""}`;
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
      if (arrow) {
        const way = headingChevron("", heading);
        way.className = "heading-chevron plat-hint-arrow";
        m.hint.append(way);
      }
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

  private guessPlat(id: string, side: number, place: number) {
    const rows = this.plats.get(id);
    const p = rows?.find((q) => q.side === side && q.place === place);
    if (!p || !rows || !this.line) return;
    const on = !this.platOn(id, p) || this.platStandsIn(id, p);
    const moves = on && this.platMoves(id, side, place);
    const key = `${this.line.num}:${id}`, g = this.platGuess.get(key) ?? { on: new Map<string, boolean>(), n: 0, asked: 0 };
    const signs = rows.some((q) => !!q.turn);
    for (const q of rows) {
      // (trains turn back here or go on past, so a sign puts the arrows out and an arrow the signs; where there are signs the
      // arrows of both directions are of one stop)
      const goesOut = (moves && (q.side === side || signs)) || (on && !!q.turn !== !!p.turn);
      if (q !== p && !(goesOut && this.platOn(id, q))) continue;
      g.on.set(`${q.side}/${q.place}`, q === p && on);
    }
    g.n++;
    this.platGuess.set(key, g);
    this.place();
  }

  /** T-4749: the edit of a platform click is answered: once none at the station is out, its guesses stand until the
   * platforms asked now are in */
  settlePlatform(line: number, id: number) {
    const key = `${line}:${id}`, g = this.platGuess.get(key);
    if (!g) return;
    g.n = Math.max(0, g.n - 1);
    if (g.n > 0) return;
    if (this.line?.num !== line) {
      this.platGuess.delete(key);
      return;
    }
    this.askPlats();
    g.asked = this.platAsked;
  }

  private planned(id: string, node?: TrackNode, edge?: TrackEdge, slot?: number): boolean {
    return this.stations.get(id)?.built === false ||
      (slot !== undefined && (!node?.slots?.includes(slot) || !edge || !trackBuilt(edge, slot)));
  }

  /** Where station `id` (`n`'s box `i`) stands for the line being edited: a line that waits for Construct has its stops
   * where a waiting move puts them. `turn`: how far that turns it, radians counter-clockwise from its laid heading. */
  private placeOf(n: NonNullable<Overlay["renderer"]["net"]>, id: string, i: number) {
    const boxOf = ({ st, shape, axis }: { st: Float32Array; shape?: Float32Array; axis?: Float32Array }, k: number) => {
      const at = (a: Float32Array | undefined, j: number) => a?.[j] ?? 0;
      return { x: st[k * 3], y: st[k * 3 + 1], mx: at(shape, k * 4), my: at(shape, k * 4 + 1), ax: at(axis, k * 2), ay: at(axis, k * 2 + 1) };
    };
    const { movePlanStSrc, movePlanStIds } = this.overlay.renderer;
    const laid = boxOf({ st: n.stations, shape: n.stationShape, axis: n.stationAxis }, i);
    const j = this.line && world.peek()?.movePlan?.waiting.has(this.line.num) ? movePlanStIds.lastIndexOf(Number(id)) : -1;
    if (j < 0 || !movePlanStSrc) return { ...laid, moved: false, turn: 0 };
    const box = boxOf(movePlanStSrc, j);
    return { ...box, moved: true, turn: Math.atan2(laid.ay, laid.ax) - Math.atan2(box.ay, box.ax) };
  }

  private stationEdge(node?: TrackNode) {
    const piece = node?.anchor ?? node?.slotsOn;
    return piece === undefined ? undefined : this.edgesOf?.by.get(piece);
  }

  /** T-5189: total track count on the piece station `id` sits on (its slots' piece, or widest incident piece). */
  private stationTracks(id: string): number | undefined {
    const w = world.peek();
    if (!w) return undefined;
    const num = Number(id);
    const edge = this.stationEdge(w.nodes.get(num));
    if (edge) return edge.tracks;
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
    node: TrackNode | undefined,
    e: TrackEdge | undefined,
    box: ReturnType<StopMarkers["placeOf"]>,
    plats: readonly Plat[],
    places: PlatformSlots | undefined,
  ): Map<Plat, [number, number]> | undefined {
    if (!e || !places) return undefined;
    const pts = n.edgePts.get(e.id);
    if (!pts || pts.length < 6) return undefined;
    const lines = slotLines(pts, e);
    const w = world.peek(), plan = w && plannedRails(w).get(e.id);
    const { x, y, mx, my, ax, ay } = box, a2 = ax * ax + ay * ay;
    const at = fractionAlong(pts, x, y);
    // (a node station's box runs from its track end along a way: the buttons sit along its axis at its middle)
    const k = a2 > 0 ? (mx * ax + my * ay) / a2 : 0;
    const out = new Map<Plat, [number, number]>();
    for (const p of plats) {
      const slot = places.get(p.place);
      if (p.place === 255 || slot === undefined || slot >= lines.length) continue;
      const rail = plan && (box.moved || this.planned(id, node, e, slot)) && plan.tracks[plan.order[slot]];
      const [lx, ly] = rail ? nearestPoint(rail, x, y) : pointAlong(lines[slot], at);
      out.set(p, this.overlay.toScreen(lx + ax * k, ly + ay * k));
    }
    return out.size ? out : undefined;
  }

  private tierOf(id: string): StopTier {
    return this.tiers.get(id) ?? "cut";
  }

  private applyKinds(stops: ReadonlySet<string>) {
    if (!stops.size) return;
    const own = modeTrack(this.mode);
    if (!own) return;
    // Even on a broken mixed line every existing stop must stay removable.
    for (const [id, s] of this.stations) {
      if (!stops.has(id) && this.tierOf(id) !== "noTrack" && !runsOn(own, specOf(s))) this.tiers.set(id, "otherKind");
    }
  }

  canRun(edge: TrackEdge) {
    const own = this.line?.stops.length && modeTrack(this.mode);
    return !own || runsOn(own, specOf(edge));
  }

  otherTrackText() {
    return t("stopMarkers.otherTrack", { mode: this.mode });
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
    if (this.hotStation === id) this.clearHot();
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
    if (this.line?.num !== line) return;
    const isStop = this.line.stops.includes(key), shownStop = this.tierOf(key) === "on";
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
    const zoom = this.map.getZoom();
    const size = Math.round(sizeAt(zoom));
    if (size !== this.size) {
      this.size = size;
      this.box.style.setProperty("--ms", size + "px");
    }
    const pad = size;
    // metres a pixel here, as stationGeometry.ts reckons (3.6 at zoom 14 in New York)
    const mPerPx = (78271.517 * Math.cos((this.map.getCenter().lat * Math.PI) / 180)) / 2 ** zoom;
    const lit = new Set(hot().stations);
    const platD = this.exact ? Math.max(12, size) : Math.max(9, size * NEAR_SCALE);

    // T-3981, T-6207: station-level visit numbers for zoomed-out merged circles (per-platform numbers ride on `Plat.num`)
    const exactFlip = this.exact && lineDrawnReversed(this.line.stops, w, !!w?.lineStats[this.line.id]?.loop);
    const stationLabels = this.exact ? buildVisitLabels(exactRows(this.visits, exactFlip), this.line.stops) : null;

    // First pass: collect platform circles for stations where they fit, and draw plain/merged station markers for the rest
    const circleItems: CircleItem[] = [];
    const circleMeta = new Map<string, { id: string; p: Plat; heading: number; tier: StopTier; tint: string }>();

    for (const [id, tier] of this.tiers) {
      const i = this.index.get(id);
      let m = this.marks.get(id);
      let on = false, x = 0, y = 0;
      const box = i === undefined ? undefined : this.placeOf(n, id, i);
      const headingOf = (h: number) => headingOnScreen(this.overlay, n, id, h + (box?.turn ?? 0), this.index);
      // Keep the tier for a click on the station as drawn (`isRefused`).
      if (i !== undefined && box && !HIDDEN_TIERS.has(tier) && !this.overlay.renderer.stationHidden(i) && !(box.moved && hidden.blueprints)) {
        // the platform's middle, as the station is drawn
        [x, y] = this.overlay.toScreen(box.x + box.mx, box.y + box.my);
        on = x > -pad && y > -pad && x < this.overlay.cssW + pad && y < this.overlay.cssH + pad;
      }
      const all = on ? this.buttonsFor(id, tier, zoom) : null;
      const plats = all?.length && platsFit(all, this.exact, zoom) ? all : null;
      const ref = plats && (plats.find((p) => p.side === 0) ?? plats[0]);
      const refDeg = ref && headingOf(ref.heading);
      if (plats && ref && refDeg !== null && i !== undefined && box) {
        const axisRad = ((ref.side === 1 ? refDeg - 180 : refDeg) * Math.PI) / 180;
        const node = w?.nodes.get(Number(id)), places = platformSlots(node);
        const edge = this.stationEdge(node);
        const anchors = this.platAnchors(n, id, node, edge, box, plats, places);
        const lengthM = n.stationLength?.[i] ?? 200;
        const lv = this.stations.get(id)?.level ?? 0;
        const items = stationCircles(id, lv, plats, x, y, axisRad, lengthM, mPerPx, platD, anchors, this.stationTracks(id));
        for (let k = 0; k < items.length; k++) {
          const item = items[k];
          const p = plats.find((q) => q.side === item.side && q.place === item.place)!;
          const heading = headingOf(p.heading);
          if (heading === null) continue;
          const planned = box.moved || this.planned(id, node, edge, places?.get(p.place));
          if (planned && hidden.blueprints) continue;
          circleItems.push(item);
          circleMeta.set(item.key, { id, p, heading, tier, tint: planned ? " blueprint" : "" });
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
      const stop = isStop(tier);
      const label = stop && this.exact ? stationLabels?.get(id) : undefined;
      const cls = "stop-mark " + (stop ? "on" : NO_CLICK_TIERS.has(tier) ? "cut" : tier) + (box?.moved || this.planned(id) ? " blueprint" : "")
        + (this.exact ? " tinted" : "") + (label ? " numbered" : "") + (lit.has(id) ? " hot" : "");
      if (m.cls !== cls) {
        m.cls = cls;
        m.el.className = cls;
      }
      if (!m.shown) {
        m.el.style.display = "";
        m.shown = true;
      }
      if (this.exact) m.el.style.setProperty("--lv", levelColour(this.stations.get(id)?.level ?? 0));
      m.x = x;
      m.y = y;
      m.d = stop ? size : tier === "route" ? size * NEAR_SCALE : size * FAR_SCALE;
      m.el.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
      this.setNum(m, label);
      const way = stop ? this.oneWay.get(id) : undefined;
      const heading = way === undefined ? null : headingOf(way);
      m.el.style.background = label ? "" : halfFill(heading, stationSide(w?.nodes.get(Number(id)), this.edgesOf?.by, rightHand.peek()));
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
      const { id, p, heading, tier, tint } = meta;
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
      const picked = this.platOn(id, p);
      const label = picked && this.exact ? p.num : undefined;
      const { same, opposite, sign } = this.usersOf(id, p);
      const discouraged = !picked && opposite.length > 0 && same.length === 0;
      // Highlight only the hovered circle when hovering on the map, or all circles of a station hovered from the list
      const isHot = this.hotPlat !== null ? this.hotPlat === item.key : lit.has(id);
      const unreachable = !picked && this.platWrongWay(id, p);
      const tierCls = picked ? " on" : unreachable ? " cut" : tier === "reroute" ? " reroute" : "";
      const cls = "plat-btn" + tint + tierCls + (discouraged && !unreachable ? " discouraged" : "") + (label ? " numbered" : "") + (isHot ? " hot" : "");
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
      pm.el.style.zIndex = String(isHot ? 999 : baseZ + (picked ? 1 : 0));
      pm.el.style.setProperty("--pd", item.d.toFixed(1) + "px");
      pm.el.style.setProperty("--lv", levelColour(item.level));
      pm.el.style.transform = `translate(${item.x}px, ${item.y}px)`;
      this.setNum(pm, label);
      setTurnSign(pm.chev!, sign);
      this.setPlatHint(pm, same, heading, !sign);
      if (label) {
        pm.chev!.style.transform = `rotate(${heading.toFixed(1)}deg) translateX(${(item.d / 2 + (sign ? item.d / 3 : 5)).toFixed(1)}px) scale(${(item.d / 24).toFixed(2)})`;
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
      } else if (e && pts && pts.length >= 6 && !edgeOff(e) && !slotHidden(e, show.slot)) {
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
  viaAt(px: number, py: number, slop = 3): { via: LineVia; k: number } | null {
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

  /** T-5143: whether station `id` cannot be added as a stop (cut off, tram track, port or BRT station) */
  isRefused(id: string): boolean {
    return NO_CLICK_TIERS.has(this.tierOf(id));
  }

  /** T-5143: dismiss any hover tag (called when a map click fulfills an armed row add) */
  clearTag() {
    this.hideTag();
  }

  /** A tag about the map spot under `at` (CSS px; the pointer when left out): it stays on that spot until the pointer
   * reaches another marker or `REASON_MS` passes. */
  private holdTag(id: string, lines: string[], bad: boolean, at = this.pointer) {
    if (!at) return;
    this.hideTag();
    this.reasonFor = id;
    const { lng, lat } = this.map.unproject([at.px, at.py]);
    this.heldAt = toMerc01(lng, lat);
    this.showTag(lines, at.px, at.py, bad);
    this.reasonTimer = window.setTimeout(() => this.hideTag(), REASON_MS);
  }

  /** The held tag moved to the camera, hidden while its spot is off screen or behind the globe. */
  private placeHeld() {
    if (!this.heldAt) return;
    const p: [number, number] = [NaN, NaN];
    this.overlay.mercToScreen(this.heldAt[0], this.heldAt[1], p);
    const on = p[0] >= 0 && p[1] >= 0 && p[0] <= this.overlay.cssW && p[1] <= this.overlay.cssH;
    this.tag.style.display = on ? "" : "none";
    if (on) this.moveTag(p[0], p[1]);
  }

  /** T-5237: a refused click's reason at the pointer, in place of the tag that offered it. `spot`: what was clicked (`spotOf`). */
  refuseAt(text: string, spot: string) {
    this.holdTag(spot, [text], true);
  }

  /** T-7163: plain 4 s tag at the click naming where trains newly reverse. */
  noteReversal(spot: string, node: number) {
    this.holdTag(spot, [this.reverseWords(node)], false);
  }

  private reverseWords(node: number): string {
    const id = this.byNum.get(node), name = id && this.names.get(id);
    const tram = this.mode === "tram";
    if (!id) return t("stopMarkers.reverseEnd", { tram });
    return name ? t("stopMarkers.reversedAt", { name, tram }) : t("stopMarkers.reverseSome", { tram });
  }

  /** T-4929: the waypoints as the world holds them again, after a click that took one out was refused */
  resetVias() {
    this.vias = (this.line && world.peek()?.lineStats[this.line.id]?.vias) || [];
    this.askPlats();
    this.place();
  }

  viaRef = (v: LineVia): PlaceRef => ({ n: v.n, seen: { vias: this.vias } });

  /** T-4929: a click takes waypoint `v` out: the dot goes at once, and the places after it move up, a stop's too, so a second
   * click before the edit is answered names the right one. */
  viaGone(v: LineVia) {
    this.hideTag();
    this.vias = this.vias.filter((x) => x !== v).map((x) => (x.n > v.n ? { ...x, n: x.n - 1 } : x));
    for (const p of [...this.plats.values()].flat()) if (p.drop !== undefined && p.drop > v.n) p.drop -= 1;
    this.place();
  }

  /** The click a long press or a dragged waypoint leaves behind is none of its own. */
  swallowed(): boolean {
    const was = this.swallow || this.swallowVia;
    this.swallow = this.swallowVia = false;
    return was;
  }

  pick(px: number, py: number, button: StopHit | null, action: "edit" | "loop"): StopHit | null {
    if (button) return button;
    const { renderer } = this.overlay;
    const i = renderer.stationAt(px, py, (x, y) => this.overlay.toScreen(x, y), 7);
    if (i < 0) return null;
    const id = renderer.net!.stationIds[i];
    // A long press on track through a station the line skips still places a waypoint.
    if (action === "loop" && !isStop(this.tierOf(id))) return null;
    return { id, side: null, place: 0 };
  }

  /** The marker or platform button under a map point (CSS px), preferring stops, then the ones that
   * can be added, then, for a new line, stations no trains stop at yet (T-1899), then the nearest. */
  hit(px: number, py: number): StopHit | null {
    if (!this.line) return null;
    const served = newLine.peek()?.line === this.line.num ? this.served(this.line.num) : null;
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

  stopHit(hit: StopHit | null): StopHit | null {
    return hit && hit.side !== null && this.wholeStop(hit.id, hit.side, hit.place) ? { id: hit.id, side: null, place: 0 } : hit;
  }

  platformTrack(hit: StopHit | null): ViaHit | null {
    if (!hit || hit.side === null) return null;
    const node = world.peek()?.nodes.get(Number(hit.id));
    const edge = this.stationEdge(node), slot = platformSlots(node)?.get(hit.place);
    if (!node || !edge || slot === undefined || !this.canRun(edge)) return null;
    const at = node.anchorM === undefined ? (edge.a === node.id ? 0 : 1) : node.anchorM / edge.lengthM;
    return { edge: edge.id, slot, at };
  }

  private servedFor: { w: WorldView; line: number; ids: Set<string> } | null = null;
  /** A blueprint already takes the only line a cable can carry. */
  private served(line: number): Set<string> {
    const w = world.peek();
    if (!w) return new Set();
    if (this.servedFor?.w !== w || this.servedFor.line !== line) {
      const ids = new Set<string>();
      for (const l of w.save.lines) {
        const st = w.lineStats[l.id];
        if (l.num === line) continue;
        const running = st?.status === "running" && st.trainsNeeded.some((t) => t > 0);
        for (const s of l.stops) if (running || w.nodes.get(Number(s))?.kind === TRACK_SPECS.cable.id) ids.add(s);
      }
      this.servedFor = { w, line, ids };
    }
    return this.servedFor.ids;
  }

  /** The right-click loop hint for a stop's hover tag, shared by station markers and platform circles. */
  private loopHint(id: string): string[] {
    switch (this.loopTier(id)) {
      case "turn": return [t("stopMarkers.rightLoopBack")];
      case "unturn": return [t("stopMarkers.rightStopLooping")];
      case "close": return [t("stopMarkers.rightClose")];
      case "open": return [t("stopMarkers.rightOpen")];
      case "on": return this.closedLine() ? [t("stopMarkers.rightOpen")] : [];
      default: return [];
    }
  }

  private nameOf(id: string): string {
    return this.names.get(id) || t("stopMarkers.station");
  }

  /** What hovering `aim` says: its click, with what the click does to the line, then the right click where that does
   * something (T-3109). */
  private words(aim: Aim): (string | HTMLElement)[] {
    if ("refused" in aim) return [this.nameOf(aim.refused.id), this.noStopText(aim.refused.id)];
    if ("via" in aim) return [t("stopMarkers.removeWaypoint"), t("ferryDraw.dragMove")];
    if ("over" in aim) return this.addWords(aim.op, aim.over ? [this.nameOf(aim.over.id)] : [], t("ferryDraw.addWay"));
    if (!("mark" in aim)) return [];
    const { op, mark } = aim;
    if ("by" in op) return [this.nameOf(mark.id), t("exactStops.clickAddStop")];
    switch (op.op) {
      case "toggleStop":
      case "oneWayStop": return this.stationWords(mark.id, op);
      default: return this.circleWords(mark, op);
    }
  }

  /** A click that puts a stop or a waypoint on the line: `head`, what it does, where its trains newly reverse, `more`, and
   * in red what is wrong with it. A refused one gives its reason in place of the offer. */
  private addWords(op: Op<"toggleStop"> | PlaceVia, head: string[], offer: string, more: string[] = []) {
    const target = targetOf(op), dry = target && hoverAnswer(target), via = op.op === "linePlace";
    if (dry?.routed === null) {
      const why = dry.code === 9 ? t("issues.tramTrack") : dry.code === 11 ? t("stopMarkers.wrongWay") : via && dry.code === 3 ? t("issues.linePath") : null;
      if (why) return [...head, why];
      return this.withWarning([...head, offer, ...more], !via && (dry.code === 3 || dry.code === 12) ? t("stopMarkers.unreachable") : null);
    }
    const reversal = dry?.code === 4 ? [this.reverseWords(dry.at)] : [];
    const warning = !dry || dry.routed ? null
      : this.canBreak(via ? undefined : String(op.station)) ? t(via ? "stopMarkers.breaksLineVia" : "stopMarkers.breaksLine")
      : dry.unjoined ? t(via ? "stopMarkers.unreachableVia" : "stopMarkers.unreachable") : null;
    return this.withWarning([...head, offer, ...reversal, ...more], warning);
  }

  private withWarning(lines: string[], warning: string | null) {
    if (!warning) return lines;
    const bad = document.createElement("div");
    bad.className = "bad";
    bad.textContent = warning;
    // Last, since the route answer can arrive after the tag is up.
    return [...lines, bad];
  }

  /** Whether the line has a route to lose to a waypoint, or to station `id`. */
  private canBreak(id?: string): boolean {
    const line = this.line;
    if (!line || !(id === undefined ? line.stops.length >= 2 : line.stops.some((s) => s !== id))) return false;
    return world.peek()?.lineStats[line.id]?.status !== "broken";
  }

  /** T-4749, T-3981, T-5122: a platform circle's track number + direction + level and its click. */
  private circleWords({ id, side, place }: StopHit, op: Op<"platformStop"> | PlaceOut): (string | HTMLElement)[] {
    const name = this.nameOf(id), allPlats = this.plats.get(id);
    const p = allPlats?.find((q) => q.side === side && q.place === place);
    if (!p || !allPlats) return [name];
    const lv = this.stations.get(id)?.level ?? 0;
    const num = trackNumber(p, allPlats, this.stationTracks(id));
    const track = t("blueprint.withLevel", {
      what: t("stopMarkers.platformTrack", { num, bound: compass(p.heading + (p.turn === 2 ? Math.PI : 0)) }),
      level: t("widgets.level", { level: levelLabel(lv) }),
    });
    const loop = this.loopHint(id);
    const { same, opposite } = this.usersOf(id, p);
    const isOn = this.platOn(id, p);
    const several = isOn && !!p.several;
    const reach = isOn && !several ? true : this.platReachOf(id, p);
    const oppNote = !isOn && reach !== false && opposite.length > 0 && same.length === 0 ? [t("stopMarkers.oppositeUsed")] : [];
    const pin = isOn ? (p.pin ?? -1) : -1;
    const pinNote = pin === 1 ? [t("exactStops.pinnedTip")] : pin === 0 ? [t("exactStops.autoTip")] : [];
    const line = this.line?.name ?? "";
    const offer = () => {
      if (several) return [t("stopMarkers.turnOff", { line })];
      if (isOn) return [t(this.platStandsIn(id, p) ? "stopMarkers.platformOn" : "stopMarkers.platformOff")];
      if (!this.platMoves(id, p.side, p.place)) return [p.turn ? t("stopMarkers.turnOn", { line }) : t("stopMarkers.platformOn")];
      const why = p.turn && this.line ? endWhyAt(this.line, world.peek()?.lineStats[this.line.id], stationNodes(id)) : 0;
      return [t("stopMarkers.platformMove"), ...(why === END_WHY.noTerminal ? [t("stopMarkers.needsTerminal")] : [])];
    };
    const action = [...pinNote, ...(reach === false ? [this.platWhy(id, p)] : reach === true ? offer() : [])];
    // only a click that adds or moves a stop can break the line: taking one off always works
    const adds = !p.against && (!isOn || this.platStandsIn(id, p));
    const target = targetOf(op), breaks = adds && this.canBreak(id) && target && hoverAnswer(target)?.routed === false;
    return this.withWarning([name, track, ...oppNote, ...action, ...loop], breaks ? t("stopMarkers.breaksLine") : null);
  }

  private stationWords(id: string, op: Op<"toggleStop" | "oneWayStop">): (string | HTMLElement)[] {
    const name = this.nameOf(id);
    // T-3711, T-7496: the shift-click, a stop served one way or both ways again: not on a loop run one way, nor a loop's
    // first stop. Whether trains can pass an end takes a whole route search, so that waits for the click; an end they
    // pass already (a half dot) is one way. On an exact line a shift-click is a waypoint.
    const ends = this.line?.stops ?? [];
    const loop = this.closedLine();
    const passedEnd = this.oneWay.has(id) && (id === ends[0] || id === ends[ends.length - 1]);
    const canOne = !this.exact && !this.oneLap && ends.length >= (loop ? 4 : 3) && !(loop && id === ends[0]) && !passedEnd;
    const shift = touchInput.peek() ? [] : this.oneStops.has(id) ? [t("stopMarkers.shiftBothWays")] : canOne && !this.oneRun.has(id) ? [t("stopMarkers.shiftOneWay")] : [];
    const isOneWayStation = this.oneWayStations.has(id);
    const oneWayNote = isOneWayStation ? [t("stopMarkers.oneWay")] : [];
    const shiftAdd = touchInput.peek() || this.exact || this.oneLap || isOneWayStation ? [] : [t("stopMarkers.shiftAddOneWay")];
    const on = isStop(this.tierOf(id));
    if (op.op === "oneWayStop") return on ? [name, ...shift] : [name, ...oneWayNote, ...shiftAdd];
    if (on) return [name, t("stopMarkers.remove"), ...shift, ...this.loopHint(id)];
    return this.addWords(op, [name, ...oneWayNote], t("stopMarkers.add"), shiftAdd);
  }

  private noStopText(id: string): string {
    if (this.tierOf(id) === "otherKind") return this.otherTrackText();
    return t(world.peek()?.nodes.get(Number(id))?.brtStation ? "issues.brtStop" : "issues.portStop");
  }

  private showTag(lines: readonly (string | HTMLElement)[], px: number, py: number, bad = false) {
    this.tag.className = "tool-tag stop-tag" + (bad ? " bad" : "");
    tagLines(this.tag, lines);
    this.tag.style.display = "";
    this.moveTag(px, py);
  }

  private moveTag(px: number, py: number) {
    this.tag.style.transform = `translate(${Math.round(px + 14)}px, ${Math.round(py + 12)}px)`;
  }

  private hideTag() {
    this.tag.style.display = "none";
    this.reasonFor = null;
    this.heldAt = null;
    this.hoverPlat = null;
    window.clearTimeout(this.reasonTimer);
  }

  /** Show a refusal tag and notice for a rejected stop/platform click, clearing its highlight ring. */
  private refuseMark(id: string, lines: string[], px: number, py: number, notice = lines.join(" ")) {
    this.clearHot();
    this.holdTag(id, lines, true, { px, py });
    say(notice, true);
  }

  leaveMap() {
    if (this.reasonFor === null) this.hideTag();
    this.clearHot();
    this.endRest();
    this.clicked = null;
    this.pointer = this.aim = null;
    pointerRead.drop("map");
  }

  /** A claimed pointer suppresses crossover hover, even when there is no path to draw. */
  hover(aimed: Aim | null, px: number, py: number): boolean | PathTarget {
    const aim = this.line && aimed, h = markOf(aim), key = h && keyOf(h);
    const op = aim && "op" in aim ? aim.op : null;
    const target = op && !touchInput.peek() ? targetOf(op) : null;
    const name = target ? pointerAt(target) : undefined;
    pointerRead.drop("map", name);
    this.endRest();
    this.hoverPlat = null;
    this.pointer = { px, py };
    this.aim = aim;
    if (key !== this.clicked) this.clicked = null;
    // A held tag stays until the pointer reaches something else a click acts on.
    const spot = op && aim && "over" in aim ? spotOf(op) : h?.id ?? (op ? spotOf(op) : "");
    if (this.reasonFor !== null && spot && spot !== this.reasonFor) this.hideTag();
    const held = this.reasonFor !== null;
    // T-3981: hovering a pushed platform circle lights its station on the map and highlights only that circle, or all the
    // station's where its click is about the whole stop
    const nextPlat = !held && h && h.side !== null ? key : null;
    const nextSt = !held && h && this.platStations.has(h.id) ? h.id : null;
    if (nextPlat !== this.hotPlat || nextSt !== this.hotStation) {
      this.hotPlat = nextPlat;
      this.hotStation = nextSt;
      setToolHot(nextSt ? { stations: [nextSt], buses: [] } : null);
      this.place();
    }
    const { style } = this.map.getCanvas();
    if (this.viaDrag) {
      style.cursor = "grabbing";
      return true;
    }
    style.cursor = !aim || "hint" in aim ? "crosshair" : "via" in aim ? "grab" : "pointer";
    if (!aim || "hint" in aim || "xo" in aim) {
      if (!held) this.hideTag();
      return aim !== null && "hint" in aim;
    }
    // Over the mark just clicked the map shows what that click did, until the pointer has left it.
    const fresh = !held && (key === null || key !== this.clicked);
    if (h && h.side !== null && (op?.op === "platformStop" || op?.op === "linePlace" && "out" in op)) {
      this.hoverPlat = { id: h.id, side: h.side, place: h.place, ghost: fresh && target !== null };
      this.askPlatReach(h.id);
    } else if (target) askPath(target, () => this.reword());
    // A click just made here says nothing about loops, and the next click must not wait behind the question.
    if (h && fresh && "mark" in aim && op?.op !== "oneWayStop" && !(op && "by" in op) && isStop(this.tierOf(h.id))) this.startRest(h.id, name);
    if (!held) this.showTag(this.words(aim), px, py);
    return fresh && target ? target : true;
  }

  /** The hover's tag again, once an answer is in. */
  private reword() {
    const p = this.pointer;
    if (!p || !this.aim || this.reasonFor !== null || this.tag.style.display === "none") return;
    this.showTag(this.words(this.aim), p.px, p.py);
  }

  /** A click on `mark`: the stop added or taken out; with Shift held (T-3711) added as a stop served one way, or a stop
   * made one way or both ways again. */
  activate(mark: StopHit, px: number, py: number, shift = false) {
    const { id, side, place } = mark;
    this.endRest();
    this.pointer = { px, py };
    this.clicked = keyOf(mark);
    const refusedAt = stopClick();
    const bulk = this.tierOf(id);
    if (HIDDEN_TIERS.has(bulk)) {
      loopTap.value = false;
      this.refuseMark(id, [this.noStopText(id)], px, py);
      return;
    }
    // T-3118: the touch Loop button was on
    if (loopTap.peek()) {
      loopTap.value = false;
      return void this.loopAt(id, px, py);
    }
    const plain: PathTarget | null = this.line && side === null ? { what: "editPath", op: { op: "toggleStop", line: this.line.num, station: Number(id) } } : null;
    const dry = plain && hoverAnswer(plain), hoverWhy = dry?.routed === null ? dry.code : undefined;
    const refused: StopTier = hoverWhy === 9 ? "tram" : hoverWhy === 11 ? "oneWay" : bulk;
    if (refused === "tram") {
      this.refuseMark(id, [t("issues.tramTrack")], px, py);
      return;
    }
    if (refused === "oneWay") {
      const name = this.names.get(id) ?? t("stopMarkers.thatStation");
      this.refuseMark(id, [t("stopMarkers.oneWayBlocked", { name }), t("stopMarkers.oneWayHint")], px, py);
      if (this.line?.stops.length) refusedAt(this.line.num, Number(id));
      return;
    }
    this.hideTag();
    // T-4749: a platform button turns its platform alone
    if (side !== null) {
      const p = this.plats.get(id)?.find((q) => q.side === side && q.place === place);
      if (p && !this.platOn(id, p) && (this.platWrongWay(id, p) || this.platReach.get(`${id}/${p.side}/${p.place}`)?.[0] === 3)) {
        const msg = this.platWhy(id, p);
        this.refuseMark(id, [this.nameOf(id), msg], px, py, msg);
        return;
      }
      this.guessPlat(id, side, place);
      this.platform(Number(id), side, place);
      return;
    }
    // a shift-click on a stop keeps it a stop; a hovered refusal (3) waits for the worker's words without flashing
    if (hoverWhy !== 3 && !(shift && bulk === "on")) this.guessClick(id);
    this.toggle(Number(id), shift);
  }

  /** T-7575: the loop offers for the network and line as they are, when they are in. */
  private loopOffers(): Map<string, StopTier> | null {
    return this.loops?.stamp === this.stamp() ? this.loops.offers : null;
  }

  private loopTier(id: string): StopTier {
    return this.loopOffers()?.get(id) ?? this.tierOf(id);
  }

  /** Ask the loop offers, once per network and line, for a right click (`clicked`) or a tag. An edit calls the question off,
   * and a pointer gone to something else the tag's (`workers/stopSign.ts`). */
  private askLoops(clicked: boolean): Promise<LoopRead> {
    const stamp = this.stamp();
    if (this.loops?.stamp === stamp) return this.loops.read;
    if (!this.line) return Promise.resolve("none");
    const read = queryClock({ what: "loopTiers", line: this.line.num, clicked }).then((d): LoopRead => {
      if (this.loops !== mine) return "skipped";
      if (!d || d === SKIPPED_QUERY) {
        this.loops = null;
        return d ? "skipped" : "none";
      }
      mine.offers = tiersFrom(d, this.byNum).tiers;
      if (this.rest) this.reword();
      return "in";
    });
    const mine: NonNullable<typeof this.loops> = (this.loops = { stamp, offers: null, read });
    return read;
  }

  private startRest(id: string, over?: string) {
    const rest = (this.rest = { id, timer: 0 });
    if (this.loopOffers()) return;
    const due = () => {
      // The question goes only into an idle worker slot: it is the least urgent read, and the longest.
      if (pointerRead.busy || stopsQueued.peek()) rest.timer = window.setTimeout(due, LOOP_REST_MS);
      else pointerRead.ask(() => this.askLoops(false), "map", over);
    };
    rest.timer = window.setTimeout(due, LOOP_REST_MS);
  }

  private endRest() {
    window.clearTimeout(this.rest?.timer);
    this.rest = null;
  }

  /** T-3109: a right click (or a long press) on the marker of station `id`: the loop there closed, opened or
   * turned round, or a word that there is none. It waits for the stop clicks before it, then for the loop offers. */
  private async loopAt(id: string, px: number, py: number) {
    if (!this.line) return;
    const wait = (this.loopWait = { line: this.line.num });
    const live = () => this.loopWait === wait && this.line?.num === wait.line;
    for (;;) {
      if (stopsQueued.peek()) await afterStopEdits();
      if (!live()) return;
      if (this.loopOffers()) break;
      const got = await this.askLoops(true);
      if (!live()) return;
      if (got === "none") return void (this.loopWait = null);
      // A turn for the edit that waits behind the question, before it is asked again.
      if (got === "skipped") await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }
    this.loopWait = null;
    const tier = this.loopTier(id);
    this.hideTag();
    if (LOOP_TIERS.has(tier)) return this.loop(Number(id), tier);
    // T-3118: any stop of a loop opens it there
    if (tier === "on" && this.closedLine()) return this.loop(Number(id), "open");
    const why = this.noLoopWhy(id);
    this.refuseMark(id, [this.names.get(id) ?? t("stopMarkers.station"), why], px, py, why);
  }

  /** T-4223: why a right click on station `id` makes no loop: at an end of an open line no track leads around
   * without doubling back (`close_offer`), elsewhere only the ends close one */
  private noLoopWhy(id: string): string {
    const s = this.line ? this.line.stops : [];
    if (s.length < 2 || this.closedLine()) return t("stopMarkers.noLoop");
    if (id === s[0] || id === s[s.length - 1]) return t("stopMarkers.noLoopEnd");
    return t("stopMarkers.noLoopMiddle");
  }

  /** the line being edited is a loop: its last stop is its first */
  private closedLine(): boolean {
    const s = this.line ? this.line.stops : [];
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
    const button = this.hit(x, y);
    this.pressEnd();
    const hit = button ? null : this.viaAt(x, y, touch ? 8 : 3);
    if (hit) {
      this.map.dragPan.disable();
      this.viaPress = { ref: this.viaRef(hit.via), k: hit.k, x, y, touch, pointerId: e.pointerId };
      return;
    }
    if (!touch) return;
    const mark = this.pick(x, y, button, "loop");
    if (mark) {
      const { id } = mark;
      const timer = window.setTimeout(() => {
        this.press = null;
        this.swallow = true;
        navigator.vibrate?.(15);
        void this.loopAt(id, x, y);
      }, LONG_PRESS_MS);
      this.press = { kind: "loop", id, x, y, timer };
      return;
    }
    // T-4984: holding a finger on track places a waypoint (as holding on water in the ferry tool)
    if (this.line.stops.length >= 2 && this.viaTrack(x, y)) {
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
      this.viaDrag = { ref: vp.ref, k: vp.k, px, py, target: null };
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
      this.moveVia(drag.ref, drag.target);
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
}
