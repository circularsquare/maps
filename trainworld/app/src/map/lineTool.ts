// Line stop editing, waypoints, and exact-stop insertion (T-5108, moved out of tools.ts).

import { t as tr } from "../i18n";
import { mobileDevice } from "../workers/deviceMemory";
import { type MapMouseEvent } from "maplibre-gl";
import { settleNewLineColour } from "../game/lineColour";
import { describeIssues } from "../game/issues";
import { exactRowAdd, lineDraft, newLine, tool, viaTap } from "../game/ui";
import { pointerLocal } from "./pick";
import { edgesNear } from "./snapIndex";
import { clickWorld } from "./clickMap";
import { edit, queueStopEdit, refusalText, say, sendStopEdit } from "../game/world";
import { gameStamp, type EditAnswer } from "../workers/clockClient";
import type { EditOp } from "../workers/protocol";
import { planStopsOf } from "../game/types";
import { slotLines } from "./trackStrokes";
import { type StopTier } from "./stopMarkers";
import { nearestOn } from "./stationSnap";
import { touchInput } from "./touch";
import { guessRow, settleRow } from "../ui/inspector/stopRowGuess";
import { TRACK_EDGE_PX } from "./toolParts";
import type { Tools } from "./tools";

export function lineClick(tk: Tools, e: MapMouseEvent) {
  if (tk.busStops?.active) return tk.busStops.click(e.point.x, e.point.y, e.originalEvent.ctrlKey || e.originalEvent.metaKey);
  const n = tk.pickNet;
  if (!n) return;
  // T-4984: the touch Waypoint button is waiting for a tap on a track
  if (viaTap.peek()) {
    viaTap.value = false;
    const via = tk.viaTrack(e.point.x, e.point.y);
    if (via) return tk.addVia(via);
    say(tr("toolNotes.viaTap"), true);
    return;
  }
  // T-5143: an exact-stops row's Add a waypoint after / Add a stop after button is waiting for this click
  const draftLine = lineDraft.peek().line;
  const rowAdd = exactRowAdd.peek();
  if (rowAdd && rowAdd.line === draftLine && tk.stops?.isExact()) {
    if (rowAdd.kind === "waypoint") {
      const via = tk.viaTrack(e.point.x, e.point.y);
      if (via) {
        exactRowAdd.value = null;
        tk.stops.clearTag();
        tk.addVia(via, rowAdd.afterRun, rowAdd.afterHop, rowAdd.afterFrom, rowAdd.afterTo);
        return;
      }
      say(tr("toolNotes.exactWaypointHint", { touch: touchInput.peek() }), true);
      return;
    }
    const m = tk.stops.pick(e.point.x, e.point.y);
    if (m) {
      if (tk.stops.isRefused(m)) return tk.stops.activate(m, e.point.x, e.point.y, false);
      exactRowAdd.value = null;
      tk.stops.clearTag();
      addExactStopAfter(tk, draftLine, rowAdd, Number(m));
      return;
    }
    const stIdx = tk.overlay.renderer.stationAt(e.point.x, e.point.y, (x, y) => tk.screen(x, y), 7);
    if (stIdx >= 0) {
      exactRowAdd.value = null;
      tk.stops.clearTag();
      addExactStopAfter(tk, draftLine, rowAdd, Number(n.stationIds[stIdx]));
      return;
    }
    say(tr("exactStops.addStopHint"), true);
    return;
  }
  // T-3981, T-5203: in exact mode, Shift+click on a circle or track adds a waypoint there; a miss refuses instead of falling through
  if (e.originalEvent.shiftKey && tk.stops?.isExact() && !touchInput.peek()) {
    const via = tk.viaTrack(e.point.x, e.point.y);
    if (via) return tk.addVia(via);
    say(tr("toolNotes.exactWaypointHint", { touch: false }), true);
    return;
  }
  // a toggle marker (T-233, map/stopMarkers.ts) is on top of the station
  const marker = tk.stops?.pick(e.point.x, e.point.y);
  if (marker) {
    tk.stops!.activate(marker, e.point.x, e.point.y, e.originalEvent.shiftKey);
    return;
  }
  // T-4929: a waypoint's dot takes it out
  if (tk.stops?.clickVia(e.point.x, e.point.y)) return;
  const station = tk.overlay.renderer.stationAt(e.point.x, e.point.y, (x, y) => tk.screen(x, y), 7);
  const hit = station >= 0 ? Number(n.stationIds[station]) : -1;
  if (hit < 0) {
    // T-4929: Shift on track puts a waypoint there, as on water with a ferry line
    const shiftVia = e.originalEvent.shiftKey && !touchInput.peek();
    const via = shiftVia ? tk.viaTrack(e.point.x, e.point.y) : null;
    if (via) return tk.addVia(via);
    if (shiftVia) say(tr("toolNotes.exactWaypointHint", { touch: false }), true);
    else say(mobileDevice() ? tr("toolNotes.lineHint", { touch: true }) : tr("tools.lineHelp"));
    return;
  }
  // T-5122: in exact mode, when platform circles are shown for a station, only clicking a circle toggles that platform
  if (tk.stops?.isExact() && tk.stops.hasPlats(String(hit))) {
    say(tr("tools.exactPlatHint", { touch: mobileDevice() }));
    return;
  }
  tk.toggleStop(hit, e.originalEvent.shiftKey);
}

/** T-4929: the track under the pointer a waypoint could go on: its piece, the track of it in `slot` (0 on single track) and
 * the share of the way along the piece */
export function viaTrack(tk: Tools, px: number, py: number): { edge: number; slot: number; at: number } | null {
  const w = clickWorld(), n = tk.pickNet, at = pointerLocal(tk.overlay, px, py);
  if (!tk.stops?.hasLine() || !w || !n || !at) return null;
  // each track as drawn, within the pointer's usual reach of it (`snap` measures from a piece's centre line, which an
  // outer track of 3 or 4 is further than that from)
  const unit = at[2] / 1.25, reach = TRACK_EDGE_PX + tk.outerTracks(w).max * tk.pxPerMetre(at[0], at[1]);
  let best = TRACK_EDGE_PX * unit, hit: { edge: number; slot: number; at: number } | null = null;
  for (const { edge } of edgesNear(n, at[0], at[1], reach * at[2]) ?? [...n.edgePts.keys()].map((edge) => ({ edge }))) {
    const e = w.edges.find((x) => x.id === edge), pts = n.edgePts.get(edge);
    if (!e || !pts || pts.length < 6) continue;
    const lines = e.tracks >= 2 ? slotLines(pts, e) : [pts];
    lines.forEach((l, slot) => {
      const [frac, d] = nearestOn(l, at[0], at[1]);
      if (d < best) [best, hit] = [d, { edge, slot, at: frac }];
    });
  }
  return hit;
}

/** T-4929: the waypoint put on the line being edited; it waits its turn among the stop edits, as the route it makes
 * depends on the stops before it */
export function addVia(tk: Tools, at: { edge: number; slot: number; at: number }, afterRun?: number, afterHop?: number, afterFrom?: number, afterTo?: number) {
  const id = lineDraft.peek().line, game = gameStamp.peek();
  if (id === null) return;
  const go = async () => {
    if (game !== gameStamp.peek() || !clickWorld()?.save.lines.some((l) => Number(l.id) === id)) return;
    const pin = afterHop !== undefined
      ? { run: afterRun ?? 0, after: afterHop, ...(afterFrom !== undefined && afterTo !== undefined && afterFrom >= 0 && afterTo >= 0 ? { from: afterFrom, to: afterTo } : {}) }
      : {};
    const op: EditOp = { op: "lineVia", line: id, ...at, ...pin };
    const a = await edit(op, false, false, "rows", game);
    if (game !== gameStamp.peek()) return;
    if (a.ok) stopEdited(tk, id);
    else viaRefused(tk, op, a);
  };
  void queueStopEdit(go).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  });
}

/** T-4929: waypoint `index` of the line being edited taken out */
export function dropVia(tk: Tools, index: number) {
  const id = lineDraft.peek().line, game = gameStamp.peek();
  if (id === null) return;
  const go = async () => {
    if (game !== gameStamp.peek() || !clickWorld()?.save.lines.some((l) => Number(l.id) === id)) return;
    const op: EditOp = { op: "dropVia", line: id, index };
    const a = await edit(op, false, false, "rows", game);
    if (game !== gameStamp.peek()) return;
    if (a.ok) stopEdited(tk, id);
    else {
      viaRefused(tk, op, a);
      tk.stops?.resetVias();
    }
  };
  void queueStopEdit(go).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  });
}

/** T-4984: waypoint `index` of the line being edited moved to `at` as one edit */
export function moveVia(tk: Tools, index: number, at: { edge: number; slot: number; at: number }) {
  const id = lineDraft.peek().line, game = gameStamp.peek();
  if (id === null) return;
  const go = async () => {
    if (game !== gameStamp.peek() || !clickWorld()?.save.lines.some((l) => Number(l.id) === id)) return;
    const op: EditOp = { op: "moveVia", line: id, index, ...at };
    const a = await edit(op, false, false, "rows", game);
    if (game !== gameStamp.peek()) return;
    if (a.ok) stopEdited(tk, id);
    else {
      viaRefused(tk, op, a);
      tk.stops?.resetVias();
    }
  };
  void queueStopEdit(go).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  });
}

/** T-5237: a refused waypoint edit's reason at the pointer as well as in the notice (whose words `edit` gave unless the
 * worker had none), so the tag there no longer offers "Add waypoint"; an offer of crossovers asks instead */
function viaRefused(tk: Tools, op: EditOp, a: EditAnswer) {
  if (a.crossoverOffer) return;
  const why = a.issues.length ? refusalText(op, a.issues) : tr("issues.viaRoute");
  if (!a.issues.length) say(why, true);
  tk.stops?.refuseAt(why);
}

/** T-5143: insert `station` into exact-stops line `id` right after the chosen row (`orderStops`), waiting its turn among stop edits. */
function addExactStopAfter(tk: Tools, id: number, after: { place: number; run: number; node: number }, station: number) {
  const game = gameStamp.peek();
  const go = async () => {
    if (game !== gameStamp.peek()) return;
    const w = clickWorld();
    const line = w?.save.lines.find((l) => Number(l.id) === id);
    if (!line) return;
    const before = planStopsOf(line).map(Number);
    const base = after.place >= 0 && after.place < before.length ? after.place : before.indexOf(after.node);
    const at = base < 0 ? before.length : after.run === 1 ? base : base + 1;
    const stops = [...before.slice(0, at), station, ...before.slice(at)];
    const a = await edit({ op: "orderStops", line: id, stops }, true, false, "rows", game);
    if (game !== gameStamp.peek()) return;
    if (a.ok) stopEdited(tk, id);
    else say(orderWhy(a.issues, !!w?.lineStats[line.id]?.tram), true);
  };
  void queueStopEdit(go).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  });
}

/** Why an exact-stops insertion order has no route (`StopOrder:<kind>:<from>:<to>`, T-2895, T-5143). */
function orderWhy(issues: string[], tram: boolean): string {
  const f = issues.find((k) => k.startsWith("StopOrder:"))?.split(":").map(Number); // i18n-ignore
  if (!f) return describeIssues(issues);
  const name = (id: number) => clickWorld()?.save.stations.find((s) => s.num === id)?.name ?? "";
  return tr(f[1] === 0 ? "lineInspector.orderNoTrack" : "lineInspector.orderJunction", { a: name(f[2]), b: name(f[3]), vehicle: tram ? "tram" : "train" });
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
    // T-3474: the panel's rows are the stops its trains serve, which a guess matches only while they are the plan
    // (a shift-click on a stop keeps the row)
    const on = !!line?.stops.includes(String(station));
    if (line && !line.planStops && !(oneWay && on)) guessRow(String(station), on, line.num);
  }
  // T-4114: a plain click goes at once (the worker reads the stops it holds then); a loop's or a shift-click waits its turn
  const go = () => tk.toggle(station, id, game, tier, oneWay);
  void (!tier && !oneWay ? sendStopEdit(go) : queueStopEdit(go)).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  }).finally(() => {
    if (tier) return;
    tk.stops?.settleClick(id, station);
    const line = clickWorld()?.save.lines.find((l) => Number(l.id) === id);
    settleRow(String(station), !!line && !line.planStops && line.stops.includes(String(station)), id);
  });
}

/** T-4749, a platform button: that platform of the station on or off for the line (`platformStop`), its other
 * platform as it was; it waits its turn, as a shift-click does, since what it does depends on the stops before it. */
export function platformStop(tk: Tools, station: number, side: number, place: number) {
  const id = lineDraft.peek().line, game = gameStamp.peek();
  if (id === null) return;
  const go = async () => {
    if (game !== gameStamp.peek() || !clickWorld()?.save.lines.some((l) => Number(l.id) === id)) return;
    const op: EditOp = { op: "platformStop", line: id, station, side, place, autoFast: tk.autoFast(id) };
    const a = await edit(op, true, false, "rows", game);
    if (game !== gameStamp.peek()) return;
    if (a.ok) stopEdited(tk, id);
    // T-5237: in the platform's words, as its hover gives them (`StopMarkers.platWhy`): the station is on the line
    else if (!a.crossoverOffer) say(a.issues.every((k) => k === "LinePath" || k === "InsertStop") ? tr("stopMarkers.platNoRoute") : refusalText(op, a.issues), true); // i18n-ignore
  };
  void queueStopEdit(go).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  }).finally(() => tk.stops?.settlePlatform(id, station, side));
}

/** A stop edit of line `id` is in the world: the line tool's stops follow, and a new line's type and colour. */
function stopEdited(tk: Tools, id: number) {
  if (tool.peek() === "line" && lineDraft.peek().line === id) {
    const latest = clickWorld()?.save.lines.find((l) => Number(l.id) === id);
    if (latest) lineDraft.value = { line: id, stops: planStopsOf(latest).map(Number) };
  }
  tk.noteFast(id);
  void settleNewLineColour(id);
}

export async function toggle(tk: Tools, station: number, id: number, game: number, tier?: StopTier, oneWay = false) {
  if (game !== gameStamp.peek()) return;
  const line = clickWorld()?.save.lines.find((l) => Number(l.id) === id);
  if (!line) return;
  const before = planStopsOf(line).map(Number);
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
  if (a.ok) stopEdited(tk, id);
  else if (!a.issues.length) say(tr("issues.insertStop"), true);
}

/** T-1899: whether a stop edit on `id` picks its train type by the track: while it is the new line
 * and the player has not set the type by hand since the last stop edit. */
export function autoFast(id: number): boolean {
  const n = newLine.peek();
  if (n?.line !== id) return false;
  const fast = clickWorld()?.lineStats[String(id)]?.fast;
  if (fast !== undefined && fast !== n.fast) {
    newLine.value = null;
    return false;
  }
  return true;
}

/** T-1899: the type the new line's stops gave it, to tell a later change by hand. */
export function noteFast(id: number) {
  const fast = clickWorld()?.lineStats[String(id)]?.fast;
  if (newLine.peek()?.line === id && fast !== undefined) newLine.value = { line: id, fast };
}
