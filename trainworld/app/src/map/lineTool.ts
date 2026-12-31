// Line stop editing, waypoints, and exact-stop insertion (T-5108, moved out of tools.ts).

import { t as tr } from "../i18n";
import { mobileDevice } from "../workers/deviceMemory";
import { type MapMouseEvent } from "maplibre-gl";
import { settleNewLineColour } from "../game/lineColour";
import { exactRows, lastRowAt, placeNow, type PlaceRef } from "../game/exactRows";
import { lineDrawnReversed } from "../game/northUp";
import { stopClick } from "../game/routeFaults";
import { pickOf } from "../game/trainTypes";
import { type RailAddPosition, stopRowAdd, lineDraft, newLine, tool, viaTap } from "../game/ui";
import { pointerLocal } from "./pick";
import { edgePad, edgesNear } from "./snapIndex";
import { clickWorld } from "./clickMap";
import { edit, queueStopEdit, refusalText, say, sendStopEdit } from "../game/world";
import { edgeOf } from "../game/worldDiff";
import type { LineVia, TrackEdge } from "../game/types";
import { gameStamp, queryClock } from "../workers/clockClient";
import type { EditOp, PlaceOut, PlaceStop, PlaceVia } from "../workers/protocol";
import { slotLines } from "./trackStrokes";
import { spotOf, type StopHit, type StopTier } from "./stopMarkers";
import { nearestOn } from "./stationSnap";
import { touchInput } from "./touch";
import { guessRow, settleRow } from "../game/stopRowGuess";
import { railAt, railReach } from "./trackSnap";
import { slotHidden } from "./visibility";
import { hoverPath } from "./lineToolAhead";
import { clearXoHover, type DroppableXo, xoAt } from "./xoDrop";
import type { Tools } from "./tools";

type Edit<K extends EditOp["op"]> = Extract<EditOp, { op: K }>;
type TrackSpot = { edge: number; slot: number; at: number };

/** What the pointer is on in the line tool, with the edit a click there sends. */
export type Aim =
  /** a station's mark, one of its platform circles or the station as drawn */
  | { op: Edit<"toggleStop" | "oneWayStop" | "platformStop"> | PlaceOut | PlaceStop; mark: StopHit }
  /** `over`: the mark on top of the track */
  | { op: PlaceVia; over: StopHit | null }
  | { op: PlaceOut; via: LineVia }
  | { op: Edit<"dropCrossover">; xo: DroppableXo }
  /** a station that can't be a stop */
  | { refused: StopHit }
  /** nothing a click can act on: what it says instead, if anything */
  | { hint: string | null; bad: boolean; rowGone?: boolean };

const armedRow = () => {
  const add = stopRowAdd.peek();
  return add?.mode === "rail" && add.line === lineDraft.peek().line ? add : null;
};

/** The stop or waypoint the armed row is under has been moved or taken out. */
const rowGone = (): Aim => ({ hint: tr("tools.stopFailed"), bad: true, rowGone: true });

/** What is under the pointer, topmost first: the one answer the hover and the click both act on (docs/ui-building.md). */
export function aimAt(tk: Tools, px: number, py: number, shiftKey: boolean): Aim | null {
  const line = lineDraft.peek().line, stops = tk.stops, n = tk.pickNet;
  if (line === null || !stops || !n) return null;
  const shift = shiftKey && !touchInput.peek();
  const hit = stops.hit(px, py);
  const onMark = stops.stopHit(hit);
  const onStation = (): StopHit | null => {
    const i = tk.overlay.renderer.stationAt(px, py, (x, y) => tk.screen(x, y), 7);
    return i < 0 ? null : { id: n.stationIds[i], side: null, place: 0 };
  };
  const waypoint = (row?: RailAddPosition): Aim => {
    const spot = viaTrack(tk, px, py, hit);
    if (!spot) return { hint: waypointHint(tk, px, py), bad: true };
    const op = row ? placeOp(line, row.by, (by) => viaBy(line, row, by, spot)) : { op: "linePlace" as const, line, ...spot };
    return op ? { op, over: onMark } : rowGone();
  };
  const row = armedRow();
  if (row?.kind === "waypoint") return waypoint(row);
  if (!row && shift && stops.isExact()) return waypoint();
  if (!row && !onMark) {
    const dot = stops.viaAt(px, py);
    if (dot) return { op: { op: "linePlace", line, out: dot.via.n }, via: dot.via };
    const xo = shift ? null : xoAt(tk, px, py);
    if (xo) return { op: { op: "dropCrossover", line, at: xo.at }, xo };
  }
  const mark = onMark ?? onStation();
  if (!mark) return row ? { hint: tr("exactStops.addStopHint"), bad: true } : shift ? waypoint() : null;
  if (stops.isRefused(mark.id)) return { refused: mark };
  if (!onMark && stops.isExact() && stops.hasPlats(mark.id)) {
    return { hint: tr("tools.exactPlatHint", { touch: mobileDevice() }), bad: false };
  }
  if (row) {
    const op = placeOp(line, row.by, (by) => stopBy(line, row, by, mark));
    return op ? { op, mark } : rowGone();
  }
  if (!shift && mark.side !== null) return { op: stops.circleOp(line, mark), mark };
  return { op: { op: shift ? "oneWayStop" : "toggleStop", line, station: Number(mark.id) }, mark: { id: mark.id, side: null, place: 0 } };
}

export function lineClick(tk: Tools, e: MapMouseEvent): Promise<void> | void {
  hoverPath(null);
  const { x, y } = e.point;
  if (tk.busStops?.active) return tk.busStops.click(x, y, e.originalEvent.ctrlKey || e.originalEvent.metaKey, e.originalEvent.shiftKey);
  if (!tk.pickNet) return;
  // T-4984: the touch Waypoint button is waiting for a tap on a track
  if (viaTap.peek()) {
    viaTap.value = false;
    const via = tk.viaTrack(x, y);
    if (via) {
      tk.addVia(via);
      return;
    }
    say(waypointHint(tk, x, y, true), true);
    return;
  }
  if (tk.stops?.swallowed()) return;
  const aim = aimAt(tk, x, y, e.originalEvent.shiftKey);
  if (!aim) {
    if (!tk.routeMarks?.dismissAt(x, y)) say(mobileDevice() ? tr("toolNotes.lineHint", { touch: true }) : tr("tools.lineHelp"));
    return;
  }
  const row = armedRow();
  const disarm = () => {
    if (!row) return;
    stopRowAdd.value = null;
    tk.stops!.clearTag();
  };
  if ("hint" in aim) {
    if (aim.rowGone) disarm();
    if (aim.hint !== null) say(aim.hint, aim.bad);
  } else if ("refused" in aim) tk.stops!.activate(aim.refused, x, y);
  else if ("over" in aim) {
    disarm();
    const { edge, slot, at } = aim.op, spot = { edge, slot, at };
    if (row) sendPlace(tk, row.by, (line, by) => viaBy(line, row, by, spot));
    else addVia(tk, spot);
  } else if ("via" in aim) {
    const via = tk.stops!.viaRef(aim.via);
    tk.stops!.viaGone(aim.via);
    sendPlace(tk, via, (line, out) => ({ op: "linePlace", line, out }), { undo: () => tk.stops?.resetVias() });
  } else if ("xo" in aim) {
    clearXoHover(tk, true);
    dropCrossover(tk, aim.xo.at);
  } else if (row) {
    const { mark } = aim;
    disarm();
    stopClick();
    sendPlace(tk, row.by, (line, by) => stopBy(line, row, by, mark), { station: Number(mark.id), undo: () => tk.stops?.clearHot() });
  } else tk.stops!.activate(aim.mark, x, y, aim.op.op === "oneWayStop");
}

/** T-4929: the track under the pointer a waypoint could go on: its piece, the track of it in `slot` (0 on single track) and
 * the share of the way along the piece */
export function viaTrack(tk: Tools, px: number, py: number, hit?: StopHit | null): TrackSpot | null {
  const stops = tk.stops;
  if (!stops?.hasLine()) return null;
  return stops.platformTrack(hit === undefined ? stops.hit(px, py) : hit) ?? trackPoint(tk, px, py, e => stops.canRun(e));
}

function waypointHint(tk: Tools, px: number, py: number, tap = false) {
  if (tk.stops?.hasLine() && trackPoint(tk, px, py)) return tk.stops.otherTrackText();
  return tap ? tr("toolNotes.viaTap") : tr("toolNotes.exactWaypointHint", { touch: touchInput.peek() });
}

export function trackPoint(tk: Tools, px: number, py: number, can?: (e: TrackEdge) => boolean) {
  const w = clickWorld(), n = tk.pickNet, at = pointerLocal(tk.overlay, px, py);
  if (!w || !n || !at) return null;
  // each track as drawn, within the pointer's usual reach of it (`snap` measures from a piece's centre line, which an
  // outer track of 3 or 4 is further than that from)
  const unit = at[2] / 1.25, rnd = tk.overlay.renderer;
  const reach = railReach(rnd) * at[2] + edgePad(n);
  let best = Infinity, hit: { edge: number; slot: number; at: number } | null = null;
  for (const { edge } of edgesNear(n, at[0], at[1], reach) ?? [...n.edgePts.keys()].map((edge) => ({ edge }))) {
    const e = edgeOf(w, edge), pts = n.edgePts.get(edge);
    if (!e || (can && !can(e)) || !pts || pts.length < 6) continue;
    const r = railAt(rnd, pts, e, at[0], at[1], unit);
    if (!r || r.px >= best) continue;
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

const viaBy = (line: number, { before }: RailAddPosition, by: number, spot: TrackSpot): PlaceVia => ({ op: "linePlace", line, by, before, ...spot });

const stopBy = (line: number, { before }: RailAddPosition, by: number, { id, side, place }: StopHit): PlaceStop =>
  ({ op: "linePlace", line, by, before, station: Number(id), side: side ?? 2, place: side === null ? 255 : place });

/** `make`'s edit of line `id` for the place `ref` has now, or null where it is gone. */
function placeOp<T extends EditOp>(id: number, ref: PlaceRef, make: (n: number) => T): T | null {
  const w = clickWorld(), line = w?.save.lines.find((l) => l.num === id);
  const n = placeNow(line && w?.lineStats[line.id], ref);
  return n === null ? null : make(n);
}

/** Sends an edit of one place of the line in its turn (`sendLineEdit`), with a notice where an earlier queued edit has taken
 * that place out. */
function sendPlace(tk: Tools, ref: PlaceRef, make: (line: number, n: number) => EditOp, opts?: SendOpts) {
  void sendLineEdit(tk, (line) => {
    const op = placeOp(line, ref, (n) => make(line, n));
    if (!op) say(tr("tools.stopFailed"), true);
    return op;
  }, opts);
}

type SendOpts = { station?: number; undo?: () => void };

/** Sends `make`'s edit of the line being edited in its turn among the stop edits, as what it does depends on the stops before
 * it. `edit` puts a refusal's reason in the notice; for a click on track the tag says it too, or it would go on offering that
 * click (T-5237). An offer of crossovers asks instead. `station`: the one clicked. `undo` puts back what the click showed
 * ahead. */
function sendLineEdit(tk: Tools, make: (line: number) => EditOp | null | Promise<EditOp | null>, { station, undo }: SendOpts = {}): Promise<void> {
  const id = lineDraft.peek().line, game = gameStamp.peek();
  if (id === null) return Promise.resolve();
  const go = async () => {
    if (game !== gameStamp.peek() || !clickWorld()?.save.lines.some((l) => Number(l.id) === id)) return;
    const op = await make(id);
    if (game !== gameStamp.peek()) return;
    if (!op) return undo?.();
    const a = await edit(op, false, false, "rows", game);
    if (game !== gameStamp.peek()) return;
    const spot = station === undefined ? spotOf(op) : String(station);
    if (a.ok) return stopEdited(tk, id, a.clickTier, spot);
    undo?.();
    if (a.crossoverOffer) return;
    const why = a.issues.length ? refusalText(op, a.issues) : tr("tools.stopFailed");
    if (!a.issues.length) say(why, true);
    if (station === undefined) tk.stops?.refuseAt(why, spot);
  };
  return queueStopEdit(go).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  });
}

export function addVia(tk: Tools, at: TrackSpot) {
  void sendLineEdit(tk, (line) => ({ op: "linePlace", line, ...at }));
}

function dropCrossover(tk: Tools, at: [number, number]) {
  void sendLineEdit(tk, (line) => ({ op: "dropCrossover", line, at }));
}

export function moveVia(tk: Tools, via: PlaceRef, to: TrackSpot) {
  sendPlace(tk, via, (line, out) => ({ op: "linePlace", line, out, ...to }), { undo: () => tk.stops?.resetVias() });
}

/** Add the station as a stop, or take it out if the line stops there (T-233), every visit of it (T-3109: a click
 * does nothing else). With `oneWay` (a shift-click, T-3711) it goes in as a stop served one way, or a stop of the
 * line is made one way or both ways again. Clicks queue and each reads the latest stops. */
export function toggleStop(tk: Tools, station: number, oneWay = false) {
  tk.queueStop(station, undefined, oneWay);
}

/** T-3109, a right click or a long press on a stop: close the line into a loop or open it (`tier` "close", "open",
 * T-798), turn its end round a loop of track or open it again ("turn", "unturn", T-3021). */
export function loopStop(tk: Tools, station: number, tier: StopTier) {
  tk.queueStop(station, tier);
}

/** T-3731: the click's line and game stamp are taken now; it is sent however stop editing has ended meanwhile, and
 * dropped only when another game has loaded (its ids are another game's: here, or by the worker, T-3734) or the
 * line is gone. */
export function queueStop(tk: Tools, station: number, tier?: StopTier, oneWay = false) {
  const id = lineDraft.peek().line, game = gameStamp.peek();
  if (id === null) return;
  if (!tier) {
    const line = clickWorld()?.save.lines.find((l) => Number(l.id) === id);
    // a shift-click on a stop keeps the row
    const on = !!line?.stops.includes(String(station));
    if (line && !(oneWay && on)) guessRow(String(station), on, line.num);
  }
  // T-4114: a plain click goes at once (the worker reads the stops it holds then); a loop's or a shift-click waits its turn
  const refusedAt = stopClick();
  const go = () => toggle(tk, station, id, game, refusedAt, tier, oneWay);
  void (!tier && !oneWay ? sendStopEdit(go) : queueStopEdit(go)).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  }).finally(() => {
    if (tier) return;
    tk.stops?.settleClick(id, station);
    const line = clickWorld()?.save.lines.find((l) => Number(l.id) === id);
    settleRow(String(station), !!line && line.stops.includes(String(station)), id);
  });
}

/** T-7864: a click on a circle with several numbers takes off the highest one shown. Only the app knows the order the list
 * is shown in, and an earlier queued click may have left one number by now. */
async function lastStopAt(id: number, plat: string): Promise<EditOp | null> {
  const pairs = await queryClock({ what: "linePlatformVisits", line: id });
  const w = clickWorld(), line = w?.save.lines.find((l) => l.num === id), st = line && w?.lineStats[line.id];
  if (!pairs || !line || !st?.visits) throw new Error("no stops to read");
  const row = lastRowAt(exactRows(st.visits, lineDrawnReversed(line.stops, w, !!st.loop)), pairs, plat);
  return row ? { op: "linePlace", line: id, out: row.n } : null;
}

/** T-4749, a platform button: that platform of the station on or off for the line (`platformStop`), its other
 * platform as it was; it waits its turn, as a shift-click does, since what it does depends on the stops before it. */
export function platformStop(tk: Tools, station: number, side: number, place: number) {
  const id = lineDraft.peek().line;
  if (id === null) return;
  const twice = tk.stops?.circleOp(id, { id: String(station), side, place }).op === "linePlace";
  void sendLineEdit(tk, async (line) => {
    const last = twice ? await lastStopAt(line, `${station}/${side}/${place}`) : null;
    return last ?? { op: "platformStop", line, station, side, place, autoFast: tk.autoFast(line) };
  }, { station, undo: () => tk.stops?.clearHot() }).finally(() => tk.stops?.settlePlatform(id, station, side));
}

/** A stop edit of line `id` is in the world: the line tool's stops follow, and a new line's type and colour. `spot`: what was
 * clicked (`spotOf`). */
function stopEdited(tk: Tools, id: number, clickTier: [number, number] | undefined, spot: string) {
  if (tool.peek() === "line" && lineDraft.peek().line === id) {
    const latest = clickWorld()?.save.lines.find((l) => Number(l.id) === id);
    if (latest) lineDraft.value = { line: id, stops: latest.stops.map(Number) };
    if (clickTier?.[0] === 4) tk.stops?.noteReversal(spot, clickTier[1]);
  }
  tk.noteFast(id);
  void settleNewLineColour(id);
}

async function toggle(tk: Tools, station: number, id: number, game: number, refusedAt: ReturnType<typeof stopClick>, tier?: StopTier, oneWay = false) {
  if (game !== gameStamp.peek()) return;
  const line = clickWorld()?.save.lines.find((l) => Number(l.id) === id);
  if (!line) return;
  const before = line.stops.map(Number);
  let change: Parameters<typeof edit>[0];
  const n = before.length;
  const closedLoop = n >= 3 && before[0] === before[n - 1];
  if (tier === "turn") {
    // T-3021: the end past this stop turned round its loop
    change = { op: "turnEnd", line: id, station };
  } else if (tier === "open" && closedLoop && new Set(before).size === n - 1 && before.includes(station)) {
    // T-3118: a ring opened at any of its stops ends there: the stretch on from it goes
    const cyc = before.slice(0, n - 1), k = cyc.indexOf(station);
    change = { op: "setStops", line: id, stops: [...cyc.slice(k + 1), ...cyc.slice(0, k + 1)], autoFast: tk.autoFast(id) };
  } else if (tier === "unturn" || tier === "open") {
    // a loop opened: a turned line less its way back (from any of its stops, T-3118)
    change = { op: "openLoop", line: id };
  } else if (tier === "close") {
    if ((station !== before[0] && station !== before[n - 1]) || closedLoop) return;
    // T-3203: from either end the loop closes the same way, the last stop on to the first
    change = { op: "setStops", line: id, stops: [...before, before[0]], autoFast: tk.autoFast(id) };
  } else if (tier) {
    return;
  } else if (oneWay) {
    // T-3711: served one way, the way that makes sense (the worker's), or both ways again
    change = { op: "oneWayStop", line: id, station, autoFast: tk.autoFast(id) };
  } else {
    // T-4114: added where the worker fits it among the stops it holds then (T-648), or taken out, every visit of it
    // (the route between its neighbours the worker's; a loop that loses its first stop closes again on its new
    // first stop, T-3050): no click works from stops an earlier one changed, so none waits for the one before
    change = { op: "toggleStop", line: id, station, autoFast: tk.autoFast(id) };
  }
  // T-2766: answered once the world holds it, its network once the clicks stop
  const a = await edit(change, false, false, "rows", game);
  if (game !== gameStamp.peek()) return;
  if (a.ok) stopEdited(tk, id, a.clickTier, String(station));
  else {
    if (!a.crossoverOffer) {
      tk.stops?.clearHot();
      if (!tier && !before.includes(station)) refusedAt(id, station);
    }
    if (!a.issues.length) say(tr("issues.insertStop"), true);
  }
}

/** T-1899: whether a stop edit on `id` picks its train type by the track: while it is the new line
 * and the player has not set the type by hand since the last stop edit. */
export function autoFast(id: number): boolean {
  const n = newLine.peek();
  if (n?.line !== id) return false;
  const type = pickOf(clickWorld()?.lineStats[String(id)]?.type);
  if (type && type !== n.type) {
    newLine.value = null;
    return false;
  }
  return true;
}

/** T-1899: the type the new line's stops gave it, to tell a later change by hand. */
export function noteFast(id: number) {
  const type = pickOf(clickWorld()?.lineStats[String(id)]?.type);
  if (newLine.peek()?.line === id && type) newLine.value = { line: id, type };
}
