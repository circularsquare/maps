// Line stop editing, waypoints, and exact-stop insertion (T-5108, moved out of tools.ts).

import { t as tr } from "../i18n";
import { mobileDevice } from "../workers/deviceMemory";
import { type MapMouseEvent } from "maplibre-gl";
import { settleNewLineColour } from "../game/lineColour";
import { exactRows, lastRowAt } from "../game/exactRows";
import { lineDrawnReversed } from "../game/northUp";
import { stopClick } from "../game/routeFaults";
import { pickOf } from "../game/trainTypes";
import { type RailAddPosition, stopRowAdd, lineDraft, newLine, tool, viaTap } from "../game/ui";
import { pointerLocal } from "./pick";
import { edgePad, edgesNear } from "./snapIndex";
import { clickWorld } from "./clickMap";
import { edit, queueStopEdit, refusalText, say, sendStopEdit } from "../game/world";
import { gameStamp, queryClock, type EditAnswer } from "../workers/clockClient";
import type { EditOp } from "../workers/protocol";
import { slotLines } from "./trackStrokes";
import { ANY_PLACE } from "./stopCircleLayout";
import { type StopTier } from "./stopMarkers";
import { nearestOn } from "./stationSnap";
import { touchInput } from "./touch";
import { guessRow, settleRow } from "../game/stopRowGuess";
import { edgeById, railAt, railReach } from "./trackSnap";
import { hoverPath } from "./lineToolAhead";
import { clearXoHover, xoAt } from "./xoDrop";
import type { Tools } from "./tools";

export function lineClick(tk: Tools, e: MapMouseEvent) {
  hoverPath(null);
  if (tk.busStops?.active) return tk.busStops.click(e.point.x, e.point.y, e.originalEvent.ctrlKey || e.originalEvent.metaKey);
  const n = tk.pickNet;
  if (!n) return;
  if (e.originalEvent.shiftKey && tk.stops?.pickPlatform(e.point.x, e.point.y)?.place === ANY_PLACE) return;
  // T-4984: the touch Waypoint button is waiting for a tap on a track
  if (viaTap.peek()) {
    viaTap.value = false;
    const via = tk.viaTrack(e.point.x, e.point.y);
    if (via) return tk.addVia(via);
    say(tr("toolNotes.viaTap"), true);
    return;
  }
  const draftLine = lineDraft.peek().line;
  const rowAdd = stopRowAdd.peek();
  if (rowAdd?.mode === "rail" && rowAdd.line === draftLine && tk.stops) {
    if (rowAdd.kind === "waypoint") {
      const via = tk.viaTrack(e.point.x, e.point.y);
      if (via) {
        stopRowAdd.value = null;
        tk.stops.clearTag();
        tk.addVia(via, rowAdd);
        return;
      }
      say(tr("toolNotes.exactWaypointHint", { touch: touchInput.peek() }), true);
      return;
    }
    const hit = tk.stops.pickPlatform(e.point.x, e.point.y);
    if (hit) {
      if (tk.stops.isRefused(hit.id)) return tk.stops.activate(hit.id, e.point.x, e.point.y, false);
      stopRowAdd.value = null;
      tk.stops.clearTag();
      addExactStopAfter(tk, draftLine, rowAdd, Number(hit.id), hit.side ?? 2, hit.side !== null ? hit.place : 255);
      return;
    }
    const stIdx = tk.overlay.renderer.stationAt(e.point.x, e.point.y, (x, y) => tk.screen(x, y), 7);
    if (stIdx >= 0) {
      const id = n.stationIds[stIdx];
      if (tk.stops.isRefused(id)) return tk.stops.activate(id, e.point.x, e.point.y);
      stopRowAdd.value = null;
      tk.stops.clearTag();
      addExactStopAfter(tk, draftLine, rowAdd, Number(id), 2, 255);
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
  // T-6127: a click on a proposed blueprint auto crossover drops it for this line (Shift+click stays Add waypoint)
  if (!(e.originalEvent.shiftKey && !touchInput.peek())) {
    const xo = xoAt(tk, e.point.x, e.point.y);
    if (xo !== null) {
      clearXoHover(tk, true);
      dropCrossover(tk, xo.at);
      return;
    }
  }
  const station = tk.overlay.renderer.stationAt(e.point.x, e.point.y, (x, y) => tk.screen(x, y), 7);
  const hit = station >= 0 ? Number(n.stationIds[station]) : -1;
  if (hit < 0) {
    // T-4929: Shift on track puts a waypoint there, as on water with a ferry line
    const shiftVia = e.originalEvent.shiftKey && !touchInput.peek();
    const via = shiftVia ? tk.viaTrack(e.point.x, e.point.y) : null;
    if (via) return tk.addVia(via);
    if (shiftVia) say(tr("toolNotes.exactWaypointHint", { touch: false }), true);
    else if (!tk.routeMarks?.dismissAt(e.point.x, e.point.y)) say(mobileDevice() ? tr("toolNotes.lineHint", { touch: true }) : tr("tools.lineHelp"));
    return;
  }
  // a port or BRT station has no marker, so its refusal is here
  if (tk.stops?.isRefused(String(hit))) return tk.stops.activate(String(hit), e.point.x, e.point.y);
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
  return tk.stops?.hasLine() ? trackPoint(tk, px, py) : null;
}

export function trackPoint(tk: Tools, px: number, py: number, skipBusways = false) {
  const w = clickWorld(), n = tk.pickNet, at = pointerLocal(tk.overlay, px, py);
  if (!w || !n || !at) return null;
  // each track as drawn, within the pointer's usual reach of it (`snap` measures from a piece's centre line, which an
  // outer track of 3 or 4 is further than that from)
  const unit = at[2] / 1.25, rnd = tk.overlay.renderer;
  const reach = railReach(rnd) * at[2] + edgePad(n);
  const byId = edgeById(tk, w);
  let best = Infinity, hit: { edge: number; slot: number; at: number } | null = null;
  for (const { edge } of edgesNear(n, at[0], at[1], reach) ?? [...n.edgePts.keys()].map((edge) => ({ edge }))) {
    const e = byId.get(edge), pts = n.edgePts.get(edge);
    if (!e || (skipBusways && e.kind === 4) || !pts || pts.length < 6) continue;
    const r = railAt(rnd, pts, e, at[0], at[1], unit);
    if (!r || r.px >= best) continue;
    best = r.px;
    const lines = e.tracks >= 2 ? slotLines(pts, e) : [pts];
    let slot = Math.min(r.slot, lines.length - 1);
    let frac = nearestOn(lines[slot], at[0], at[1])[0];
    if (r.same && lines.length > 1) {
      let bestRail = Infinity;
      lines.forEach((l, s) => {
        const [f, d] = nearestOn(l, at[0], at[1]);
        if (d < bestRail) [bestRail, slot, frac] = [d, s, f];
      });
    }
    hit = { edge, slot, at: frac };
  }
  return hit;
}

// An earlier queued edit may have moved or removed the waypoint before this click reaches the worker.
function rowPosition(id: number, position: RailAddPosition) {
  const w = clickWorld();
  const line = w?.save.lines.find((l) => l.num === id);
  if (!line) return null;
  if (!("via" in position)) {
    const { afterRun: run, afterHop: after, afterFrom: from, afterTo: to } = position;
    return { run, after, from, to };
  }
  const { via, insert } = position;
  const current = w?.lineStats[line.id]?.vias?.find((v) => v.index === via.index);
  if (!current || current.edge !== via.edge || current.slot !== via.slot || current.at !== via.at || current.run !== via.run || current.gap !== via.gap) {
    say(tr("tools.stopFailed"), true);
    return null;
  }
  return { run: via.run, after: via.gap, insert };
}

/** T-4929: the waypoint put on the line being edited; it waits its turn among the stop edits, as the route it makes
 * depends on the stops before it */
export function addVia(tk: Tools, at: { edge: number; slot: number; at: number }, after?: RailAddPosition) {
  const id = lineDraft.peek().line, game = gameStamp.peek();
  if (id === null) return;
  const go = async () => {
    if (game !== gameStamp.peek() || (!after && !clickWorld()?.save.lines.some((l) => Number(l.id) === id))) return;
    const pin = after && rowPosition(id, after);
    if (pin === null) return;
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

/** T-6127 / T-5834: drop the proposed blueprint auto crossover at plane spot `at` for the line being edited, queued with stop edits. */
function dropCrossover(tk: Tools, at: [number, number]) {
  const id = lineDraft.peek().line, game = gameStamp.peek();
  if (id === null) return;
  const go = async () => {
    if (game !== gameStamp.peek() || !clickWorld()?.save.lines.some((l) => Number(l.id) === id)) return;
    const op: EditOp = { op: "dropCrossover", line: id, at };
    const a = await edit(op, false, false, "rows", game);
    if (game !== gameStamp.peek()) return;
    if (a.ok) stopEdited(tk, id);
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
  const why = a.issues.length ? refusalText(op, a.issues) : tr("tools.stopFailed");
  if (!a.issues.length) say(why, true);
  tk.stops?.refuseAt(why);
}

function addExactStopAfter(tk: Tools, id: number, after: RailAddPosition, station: number, side: number, place: number) {
  stopClick();
  const game = gameStamp.peek();
  const go = async () => {
    if (game !== gameStamp.peek()) return;
    const pin = rowPosition(id, after);
    if (!pin) return;
    const op: EditOp = { op: "addExactStopAfter", line: id, run: pin.run, after: pin.after, insert: pin.insert, station, side, place };
    const a = await edit(op, true, false, "rows", game);
    if (game !== gameStamp.peek()) return;
    if (a.ok) stopEdited(tk, id);
    else if (!a.crossoverOffer) {
      tk.stops?.clearHot();
      say(a.issues.length ? refusalText(op, a.issues) : tr("tools.stopFailed"), true);
    }
  };
  void queueStopEdit(go).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  });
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
  return row ? { op: "dropExactStop", line: id, run: row.run, index: row.runIdx } : null;
}

/** T-4749, a platform button: that platform of the station on or off for the line (`platformStop`), its other
 * platform as it was; it waits its turn, as a shift-click does, since what it does depends on the stops before it. */
export function platformStop(tk: Tools, station: number, side: number, place: number) {
  const id = lineDraft.peek().line, game = gameStamp.peek();
  if (id === null) return;
  const twice = tk.stops?.numberedTwice(station, side, place);
  const go = async () => {
    if (game !== gameStamp.peek() || !clickWorld()?.save.lines.some((l) => Number(l.id) === id)) return;
    const last = twice ? await lastStopAt(id, `${station}/${side}/${place}`) : null;
    if (game !== gameStamp.peek()) return;
    const op: EditOp = last ?? { op: "platformStop", line: id, station, side, place, autoFast: tk.autoFast(id) };
    const a = await edit(op, true, false, "rows", game);
    if (game !== gameStamp.peek()) return;
    if (a.ok) stopEdited(tk, id, a.clickTier, station);
    else if (!a.crossoverOffer) {
      tk.stops?.clearHot();
      say(a.issues.length ? refusalText(op, a.issues) : tr("tools.stopFailed"), true);
    }
  };
  void queueStopEdit(go).catch(() => {
    if (game === gameStamp.peek()) say(tr("tools.stopFailed"), true);
  }).finally(() => tk.stops?.settlePlatform(id, station, side));
}

/** A stop edit of line `id` is in the world: the line tool's stops follow, and a new line's type and colour. */
function stopEdited(tk: Tools, id: number, clickTier?: [number, number], station?: number) {
  if (tool.peek() === "line" && lineDraft.peek().line === id) {
    const latest = clickWorld()?.save.lines.find((l) => Number(l.id) === id);
    if (latest) lineDraft.value = { line: id, stops: latest.stops.map(Number) };
    if (clickTier?.[0] === 4 && station !== undefined) tk.stops?.noteReversal(station, clickTier[1]);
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
  if (a.ok) stopEdited(tk, id, a.clickTier, station);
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
