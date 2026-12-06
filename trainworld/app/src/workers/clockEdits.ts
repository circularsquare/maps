// Edits: `apply` and its helpers (T-2374).

import { TrackApi } from "../wasm/track/sim"; // the track model only (T-051)
import { isCity } from "../game/cities";
import { headwaysFor, NEW_LINE } from "../game/newLine";
import { zonesOf } from "../game/fareZones";
import { letterOf } from "../game/lineLetter";
import { cloneName, cloneSymbol } from "../game/cloneNames";
import { capTransfer, faresOf, FERRY_FARE_KEYS, kindFares, MEDIUM, tidyHsr, tidyTransfer } from "../game/fareCurve";
import { FARE_BASELINE, FARE_E, keepOwn } from "../game/income";
import { type Clip, type SaveHeader } from "./saveFile";
import { MAX_TRACKS, type CrossoverFinalize, type EditOp, type PaidFor, type PiInput, type RouteAsk, type RouteEnd, type RouteTrackPick, type StationAt } from "./protocol";

/** `add_station`'s kind for a station placed on an edge, the click and its ghost alike: 2 places it off the track as an
 * anchor, the edge left whole (T-4037); 4 would split the edge, as stations were placed before. */
export const STATION_KIND = 2;
import { saves } from "./slots";import { addPorts, connectBusStop, newLineRows, newLineWeekends, nextBusName, renameBusStop, renameComplex, renameStation, renameStations } from "./clockDemand";
import { cityFares, goneLineFares, setLineFare } from "./clockFares";
import { stateRows } from "./clockMain";
import { settleOwedNow } from "./clockFollowUp";
import { gameNow, renumberLineDays } from "./clockMoney";
import { cs, freezeCheckpoint, loanOp, send, TRAM_MAX_CARS, TRAM_NEW_CARS } from "./clockState";
import { EDGE_INFO_STRIDE, LINE_INFO_STRIDE } from "./infoRows";

// ---------------------------------------------------------------- edits

function endArr(e: RouteEnd): number[] {
  if (e.kind === "free") return [0, 0, e.x, e.y, e.level];
  if (e.kind === "node") return [1, e.node, 0, 0, 0];
  // (read as a node before any route reaches the model, clockRunEnds.ts)
  if (e.kind === "endOf") throw new Error("T-4214: a run end not read as a node");
  return [2, e.edge, e.x, e.y, 0];
}
export function freeEnds(at: Extract<StationAt, { kind: "free" }>): Float64Array {
  return new Float64Array([0, 0, at.x0, at.y0, at.level, 0, 0, at.x1, at.y1, at.level]);
}
export function pisArr(p: PiInput[]): Float64Array {
  return new Float64Array(p.flatMap((v) => [v.x, v.y, v.radius ?? 0, v.level]));
}
function colourInt(c: string) {
  return parseInt(c.slice(1), 16);
}

/** T-1899: the share of a line's route km on high-speed track, 0 with no route. */
function hsrShare(a: TrackApi, line: number): number {
  const path = a.line_path(line);
  if (!path.length) return 0;
  const hsr = new Set(a.hsr_edges()), len = new Map<number, number>(), info = a.edges_info();
  for (let i = 0; i < info.length; i += EDGE_INFO_STRIDE) len.set(info[i], info[i + 5]);
  let all = 0, fast = 0;
  for (const p of path) {
    const m = len.get(p >> 1) ?? 0;
    all += m;
    if (hsr.has(p >> 1)) fast += m;
  }
  return all > 0 ? fast / all : 0;
}

export type Applied = { r: number; noop?: boolean; dirty?: boolean; fault?: number[]; line?: number; node?: number; skipped?: number; charge?: number; trainCharge?: number; why?: string[]; picked?: number[]; /** T-1447 */ pasted?: number[]; /** T-5054 */ crossovers?: CrossoverFinalize; /** T-5223 */ autoSpaceWhy?: string };

/** T-4608: after an edit of picked parts, the pieces they came to (`TrackApi::last_cut_pick`), the pick after it */
const cutPick = (a: TrackApi, r: number, parts: number[] | undefined) => (r === 0 && parts?.length ? Array.from(a.last_cut_pick()) : undefined);

/** T-3321, T-5439: a picked blueprint change (level, type, track count) and why the pieces it left out stayed, for
 * the notice (`sayPicked` in game/blueprintPick.ts). */
function pickChanged(a: TrackApi, r: number, parts: number[] | undefined): Applied {
  const skipped = a.last_skipped();
  return { r, skipped, why: r === 0 && skipped ? issues() : undefined, picked: cutPick(a, r, parts) };
}

/** T-1899: a new line's stop edit (`edit`), its trains then high-speed when more than half its
 * route's km is high-speed track and ordinary otherwise. The type is set before the stops in the undo
 * history (an undo takes the stop back first), and nothing the first try bought is kept. T-4272: what answered edits
 * owe is worked out and paid before the cash and fleets are read, as the follow-up would, so putting them back keeps the
 * trains those services bought. */
function withAutoFast(a: TrackApi, line: number, edit: () => number): Applied {
  settleOwedNow();
  const was = [a.cash(), a.fleet(), a.fleet_fast()] as const;
  const back = () => (a.undo(), a.set_cash(was[0]), a.set_fleet(was[1]), a.set_fleet_fast(was[2]));
  const r = edit();
  if (r !== 0 || !a.line_path(line).length) return { r };
  const fast = hsrShare(a, line) > 0.5;
  if (fast === a.line_fast(line)) return { r };
  back();
  if (a.set_line_fast(line, fast) !== 0) return { r: edit() };
  const charge = a.last_charge(), trainCharge = a.last_train_charge();
  a.join_edit(true); // T-4185: the stops edit takes back with the type, one undo
  if (edit() !== 0) {
    a.join_edit(false);
    back();
    return { r: edit() };
  }
  return { r: 0, charge: charge + a.last_charge(), trainCharge: trainCharge + a.last_train_charge() };
}

/** T-4713: a header record kept by line id, written under the ids the load will give, of the lines there are
 * (a deleted line's record stays in hand in the game, for an undo, but not in the file) */
function byLoadedId<T>(rec: Readonly<Record<string, T>>, ids: Map<string, string> | null): Record<string, T> {
  if (!ids) return { ...rec };
  const out: Record<string, T> = {};
  for (const [id, v] of Object.entries(rec)) { const to = ids.get(id); if (to !== undefined) out[to] = v; }
  return out;
}

/** T-4713: the header's per-line records (fares, days, notes, shapes, hidden), numbered as the saved track will be.
 * `ids`: the load's numbering of the lines in the track bytes being saved (a stopped model's kept copy has its own). */
export function savedLineRecords(ids: Map<string, string> | null, fares: SaveHeader["fares"], lineDays: SaveHeader["lineDays"] | undefined, notes: ReadonlyMap<string, [number, string]>): Pick<SaveHeader, "fares" | "lineDays" | "notes" | "shapes" | "hidden"> {
  const { lines, ...rest } = fares;
  const ownFares = lines ? byLoadedId(lines, ids) : {};
  const days = lineDays ? byLoadedId(lineDays, ids) : {};
  const shapes = byLoadedId(Object.fromEntries(cs.lineShapes), ids);
  const hidden = ids ? [...cs.hiddenLines].flatMap((id) => ids.get(id) ?? []) : [...cs.hiddenLines];
  return {
    fares: Object.keys(ownFares).length ? { ...rest, lines: ownFares } : rest,
    ...(Object.keys(days).length ? { lineDays: days } : {}),
    notes: byLoadedId(Object.fromEntries(notes), ids),
    ...(Object.keys(shapes).length ? { shapes } : {}),
    ...(hidden.length ? { hidden } : {}),
  };
}

/** T-4764: a panic recovery reopens a copy that numbers lines densely, so a game with a deleted line has new ids after it.
 * The records kept by line id are taken to the lines the copy has, under its numbering (`ids`: old id to new), as a load of
 * a save would give them: a record of a line the copy lacks goes, so a new line that takes its id starts clean. Always run,
 * also when no id moves, for that. */
export function renumberLineRecords(ids: Map<string, string>) {
  const { lines, ...rest } = cs.fares;
  // a line deleted since the copy was taken has its multiple in `goneLineFares` (for an undo); the copy has the line again
  const had = { ...lines };
  for (const [id, v] of goneLineFares) if (ids.has(id) && had[id] === undefined) had[id] = v;
  const own = byLoadedId(had, ids);
  cs.fares = Object.keys(own).length ? { ...rest, lines: own } : rest;
  goneLineFares.clear(); // the rest are of lines the copy lacks; the undo they were kept for ends with the recovery
  renumberLineDays(ids);
  cs.lineNotes = new Map(Object.entries(byLoadedId(Object.fromEntries(cs.lineNotes), ids)));
  cs.lineShapes = new Map(Object.entries(byLoadedId(Object.fromEntries(cs.lineShapes), ids)));
  cs.hiddenLines = new Set([...cs.hiddenLines].flatMap((id) => ids.get(id) ?? []));
}

/** T-3319: a new line takes no shape left by a deleted line whose id it reuses; a copy takes its source's. */
export function newLineShape(op: EditOp, line: number) {
  if (op.op !== "addLine" && op.op !== "addBusLine" && op.op !== "addFerryLine" && op.op !== "copyLine") return;
  const id = String(line), from = op.op === "copyLine" ? cs.lineShapes.get(String(op.line)) : undefined;
  // T-3420: a new line or a copy is shown, whatever a deleted line of its id was
  if (cs.hiddenLines.delete(id)) send({ kind: "hiddenLines", lines: [...cs.hiddenLines] });
  if (from === cs.lineShapes.get(id)) return;
  if (from) cs.lineShapes.set(id, from);
  else cs.lineShapes.delete(id);
  send({ kind: "lineShapes", shapes: Object.fromEntries(cs.lineShapes) });
}

type RailKind = "rail" | "fast" | "tram";
function railKind(a: TrackApi, id: number): RailKind | null {
  if (a.line_period_count(id) === 0 || a.is_bus(id) || a.is_ferry(id)) return null;
  return a.line_tram(id) ? "tram" : a.line_fast(id) ? "fast" : "rail";
}

/** T-4104: an edit that changes a rail line's kind (high-speed, tram) moves its headways to the new kind's
 * default when they are still the old kind's default; ones the player set stay. It is part of the edit for
 * undo and redo (`set_line_row_headways_with_edit`). */
function withKindHeadways(op: EditOp, run: () => Applied): Applied {
  const a = cs.api!;
  const line = "line" in op && typeof op.line === "number" ? op.line : null;
  const was = line === null ? null : railKind(a, line);
  if (line === null || !was) return run();
  const rowsWas = a.line_period_count(line), had = [...a.line_row_headways(line)];
  const out = run();
  if (out.r !== 0) return out;
  const now = railKind(a, line), rows = a.line_period_count(line);  if (!now || now === was || rows !== rowsWas || !had.length) return out;
  const old = headwaysFor(was, cs.newLineHeadway, rows), wanted = headwaysFor(now, cs.newLineHeadway, rows);
  if (!old || !wanted || old.length !== had.length || old.some((s, i) => s !== had[i])) return out;
  const charge = out.charge ?? a.last_charge(), trainCharge = out.trainCharge ?? a.last_train_charge();
  if (a.set_line_row_headways_with_edit(line, Uint32Array.from(wanted)) !== 0) return out;
  return { ...out, charge: charge + a.last_charge(), trainCharge: trainCharge + a.last_train_charge() };
}

/** T-4185: the edits after a player action's first one (a new line's headways, a copy's badge) join it, so one undo takes
 * back the action. Called with the first edit's answer; on only when that edit was made. */
function joinAfter(a: TrackApi, r: number): number {
  if (r === 0) a.join_edit(true);
  return r;
}

export function apply(op: EditOp): Applied {
  freezeCheckpoint("apply-start", { op: op.op });
  const start = performance.now();
  const rounds0 = cs.api?.settle_rounds() ?? 0;
  try { return withKindHeadways(op, () => applyInner(op)); }
  finally {
    cs.api?.join_edit(false);
    const rounds = (cs.api?.settle_rounds() ?? 0) - rounds0;
    if (rounds > 0) freezeCheckpoint("settle", { op: op.op, rounds, ms: performance.now() - start }); // T-4194: ms is the whole edit's
    freezeCheckpoint("apply-end", { op: op.op, ms: performance.now() - start });
  }
}
function applyInner(op: EditOp): Applied {
  const a = cs.api!;
  a.set_game_day(Math.floor(gameNow() / 86400)); // T-2871: what this edit constructs is dated today
  switch (op.op) {
    case "route": {
      const r = a.add_route(...routeArgs(a, op));
      return { r, node: r === 0 ? a.route_end() : undefined };
    }
    case "edgePis":
      reshapeFor(a, op);
      return { r: a.set_edge_pis(op.edge, pisArr(op.pis)) };
    case "moveNode":
      reshapeFor(a, op);
      return { r: a.move_node(op.node, op.x, op.y) };
    case "addPoint":
      return { r: op.x === undefined || op.y === undefined ? a.add_point_middle(op.edge) : a.add_point(op.edge, op.x, op.y) };
    case "moveNodes":
      reshapeFor(a, op);
      return { r: a.move_nodes(new Uint32Array(op.nodes), op.dx, op.dy) };
    case "edgeLevel":
      return { r: a.set_edge_level(op.edge, op.level) };
    case "edgesLevel":
      return pickChanged(a, a.set_parts_level(new Uint32Array(op.edges), new Uint32Array(op.parts ?? []), op.level), op.parts);
    case "edgesKind":
      return pickChanged(a, a.set_parts_kind(new Uint32Array(op.edges), new Uint32Array(op.parts ?? []), op.kind), op.parts);
    case "edgesTracks":
      return pickChanged(a, a.set_parts_tracks(new Uint32Array(op.edges), new Uint32Array(op.parts ?? []), op.tracks), op.parts);
    case "rebuild": {
      const r = a.rebuild_parts(new Uint32Array(op.edges), new Uint32Array(op.parts ?? []), new Uint32Array(op.stations), op.level ?? 99, op.kind, op.tracks);
      return { r, skipped: a.last_skipped(), picked: cutPick(a, r, op.parts) };
    }
    case "removeEdge":
      return { r: a.delete_edge(op.edge) };
    case "removePieces":
      return { r: a.delete_parts(new Uint32Array(op.edges), new Uint32Array(op.parts ?? []), new Uint32Array(op.stations)) };
    case "flying":
      return { r: a.set_flying(op.node, op.flying) };
    case "stationUpgrade":
      return { r: a.set_station_upgrade(new Uint32Array(op.nodes), op.bit, op.on) };
    case "addStation":
      a.set_station_one(op.at.one ? new Float64Array([op.at.one.x, op.at.one.y]) : new Float64Array(0));
      // T-3963: the station tool's template and pointer
      if (op.at.pick && op.at.kind === "node") return { r: a.add_station_as(1, op.at.node, 0, 0, op.platform, op.name, op.at.pick.template, op.at.pick.count, op.at.pick.x, op.at.pick.y) };
      if (op.at.pick && op.at.kind === "edge") return { r: a.add_station_as(STATION_KIND, op.at.edge, op.at.x, op.at.y, op.platform, op.name, op.at.pick.template, op.at.pick.count, op.at.pick.x, op.at.pick.y) };
      return op.at.kind === "node"
        ? { r: a.add_station(1, op.at.node, 0, 0, op.platform, op.name) }
        : op.at.kind === "edge"
          ? { r: a.add_station(STATION_KIND, op.at.edge, op.at.x, op.at.y, op.platform, op.name) }
          : (a.set_route_kind(op.at.tram ? 3 : 0), a.set_route_hsr(!!op.at.hsr), { r: a.add_free_station(freeEnds(op.at), op.at.tracks, op.platform, op.name) });
    case "addPort":
      return { r: a.add_port(op.x, op.y, op.bx, op.by, op.name) };
    case "addBrtStation":
      return { r: a.add_brt_station(op.x, op.y, op.heading, op.name) };
    case "addTrack":
      return { r: a.add_track(new Uint32Array(op.edges), op.side) };
    case "oneWay":
      return { r: a.set_edges_oneway(new Uint32Array([op.edge]), new Uint8Array([op.dir])) };
    case "oneWays":
      return { r: a.set_edges_oneway(new Uint32Array(op.edges), new Uint8Array(op.dirs)) };
    case "deleteTracks":
      return { r: a.delete_station_track(new Uint32Array(op.edges), new Uint8Array(op.slots), new Uint32Array(op.parts ?? []), op.at ?? 0xffffffff) };
    case "trackWays":
      return { r: a.set_tracks_way(new Uint32Array(op.edges), new Uint8Array(op.slots), new Uint8Array(op.ways)) };
    case "trackPurpose":
      return { r: a.set_tracks_purpose(new Uint32Array(op.edges), new Uint8Array(op.slots), new Uint32Array(op.lines), op.any) };
    case "pieceLimit":
      return { r: a.set_edges_limit(new Uint32Array(op.edges), op.kmh) };
    case "stationTracks":
      return { r: a.set_station_tracks(op.node, op.one) };
    case "stationWay":
      return { r: a.set_station_way(op.node, op.heading) };
    case "platformEdges":
      return { r: op.platform < 0 && op.key !== undefined ? a.add_station_platform(op.node, op.key, op.right, op.up, op.down) : op.key !== undefined ? a.move_platform(op.node, op.platform, op.key, op.right, op.up, op.down) : a.set_platform_edges(op.node, op.platform, op.right, op.up, op.down) };
    case "reverseStation":
      return { r: a.reverse_station(op.node) };
    case "upgradeLegacyStation":
      return { r: a.upgrade_legacy_station(op.node) };
    case "upgradeAllLegacyStations": {
      const res = a.upgrade_all_legacy_stations();
      return { r: 0, noop: res[0] === 0, skipped: res[1] };
    }
    case "stationProps": {
      // the name a station shows is not always its stored one (T-3288, T-3759): sent back as shown, it is
      // no rename; another name with the platform as it is renames as the station panel does
      const stored = a.node_name(op.node), shown = stateRows.shownName(op.node) ?? stored;
      if (op.name === shown) return { r: a.set_station_props(op.node, op.platform, stored) };
      if (op.platform === stateRows.nodeRow(op.node)?.platform) return { r: renameStation(a, op.node, op.name) };
      return { r: a.set_station_props(op.node, op.platform, op.name) };
    }
    case "renameStation":
      return { r: renameStation(a, op.node, op.name) };
    case "renameComplex":
      return { r: renameComplex(a, op.node, op.name) };
    case "renameStations":
      return { r: renameStations(a, op.nodes, op.names) };
    case "renameBusStop":
      return { r: renameBusStop(a, op.stops, op.x, op.y, op.name) };
    case "connectBusStop":
      return { r: connectBusStop(a, op.stops, op.x, op.y, op.kind, op.target, op.tx, op.ty) };
    case "disconnectBusStop":
      return { r: a.disconnect_keep(op.keep, op.kind, op.target) };
    case "bindStation":
      return { r: a.set_station_bound(op.node, op.bound) };
    case "bindAll":
      return { r: a.bind_stations(a.unbound_stations()) };
    case "unbindAll":
      return { r: a.unbind_stations(new Uint32Array(op.nodes), op.names) };
    case "removeStation":
      return { r: a.remove_station(op.node) };
    case "construct":
      return { r: a.construct_with_buses(new Uint32Array(op.edges), new Uint32Array(op.stations), new Uint32Array(op.buses ?? [])) };
    case "constructAll":
      return { r: a.construct_all() };
    case "constructMoveGroup":
      return { r: a.construct_move_group(op.root) };
    case "discardMoveGroup":
      return { r: a.discard_move_group(op.root) };
    case "movePlanOff":
      return { r: a.set_move_plan_off(op.root, op.off) };
    case "blueprintOff":
      return { r: a.set_blueprint_off(new Uint32Array(op.edges), new Uint32Array(op.stations), op.off) };
    case "constructLine":
      return { r: a.construct_line(op.line) };
    case "addBusLine": {
      const id = a.new_line_id();
      const { dwellS, turnaroundS } = NEW_LINE.bus;
      const [h, m, l] = headwaysFor("bus", cs.newLineHeadway)!;
      return newLineWeekends(a, newLineRows(a, joinAfter(a, a.set_bus_line(id, Float64Array.from(op.route), h, m, l, dwellS, turnaroundS, colourInt(op.colour), op.name || nextBusName(a))), id, "bus"));
    }
    case "busRoute":
      return { r: a.set_bus_route(op.line, Float64Array.from(op.route)) };
    case "busSpacing":
      return { r: a.set_bus_spacing(op.line, op.spacing) };
    case "busBrt":
      return { r: a.set_bus_brt(op.line, op.on) };
    case "busHand":
      return { r: a.set_bus_hand(op.line) };
    case "busHandStop":
      return { r: op.exact && op.on ? a.set_bus_stop_exact(op.line, op.x, op.y) : a.set_bus_stop(op.line, op.x, op.y, op.on) };
    case "addFerryLine": {
      const ports = addPorts(a, op.ports);
      if (!ports) return { r: 1 };
      const id = a.new_line_id();
      const { dwellS, turnaroundS } = NEW_LINE.ferry;
      // T-3892: a long crossing starts at the long ferry's headways (its route's km, as the tool's quote has them)
      const route = Float64Array.from(op.route), km = a.ferry_quote(0xffffffff, ports, route, 0)[0] / 1000;
      const [h, m, l] = headwaysFor("ferry", cs.newLineHeadway, 3, km)!;
      return newLineWeekends(a, newLineRows(a, joinAfter(a, a.set_ferry_line(id, ports, route, h, m, l, dwellS, turnaroundS, colourInt(op.colour), op.name || nextBusName(a, "Ferry "))), id, "ferry", km)); // i18n-ignore: a line's saved name
    }
    case "ferryRoute": {
      const ports = addPorts(a, op.ports);
      return ports ? { r: a.set_ferry_route(op.line, ports, Float64Array.from(op.route)) } : { r: 1 };
    }
    case "ferryBoat":
      return { r: a.set_ferry_boat(op.line, op.boat) };
    case "addLine": {
      const id = a.new_line_id();
      const { trains: [h, m, l], dwellS, turnaroundS } = NEW_LINE.train;
      // T-2926: a line on tram track starts with the tram's dwell and turnaround and 2 cars
      const tram = a.stops_tram(new Uint32Array(op.stops)); // T-3889: any tram stop
      const [tramDwell, tramTurn] = tram ? TrackApi.kind_defaults(3) : [dwellS, turnaroundS];
      const r = joinAfter(a, a.set_line_with_trains(id, new Uint32Array(op.stops), h, m, l, tramDwell, tramTurn, tram ? TRAM_NEW_CARS : cs.newLineCars, colourInt(op.colour), op.name || a.next_line_name()));
      if (r !== 0) return { r, line: id };
      // T-1899: a line started on high-speed track (a track's New line) runs high-speed trains
      let charge = a.last_charge(), trainCharge = a.last_train_charge();
      let fast = false;
      if (op.autoFast && hsrShare(a, id) > 0.5 && a.set_line_fast(id, true) === 0) {
        fast = true;
        charge += a.last_charge();
        trainCharge += a.last_train_charge();
      }
      // T-3543, T-3588: the headways the player made the default for this kind of line; a refused edit (cash) leaves it on its counts
      // T-3767: one for each of the line's rows
      const rows = a.line_period_count(id), wanted = headwaysFor(tram ? "tram" : fast ? "fast" : "rail", cs.newLineHeadway, rows);
      if (wanted && (rows === 3 ? a.set_auto_headway(id, wanted[0], wanted[1], wanted[2]) : a.set_line_row_headways(id, Uint32Array.from(wanted))) === 0) {
        charge += a.last_charge();
        trainCharge += a.last_train_charge();
      }
      // T-3588: the weekend percent "Apply to all lines" set for new lines
      if (cs.newLineWeekendShare !== null && cs.newLineWeekendShare !== 100 && a.set_line_weekend_share(id, cs.newLineWeekendShare) === 0) {
        charge += a.last_charge();
        trainCharge += a.last_train_charge();
      }
      return { r, line: id, charge, trainCharge };
    }
    case "pasteClip": {
      const c = clipInHand;
      clipInHand = null;
      if (!c) return { r: CLIP_GONE };
      const check = TrackApi.clip_check(c.bytes, c.level);
      if (check !== 0) return { r: check === 1 ? CLIP_NEWER : CLIP_UNREADABLE };
      const r = a.paste(c.bytes, c.level);
      const pasted = Array.from(a.last_paste());
      if (r === 0) stepPastedNames(a, pasted);
      return { r, pasted };
    }
    case "copyLine": {
      const id = a.new_line_id();
      const existing = new Set<string>(), symbols = new Set<string>();
      const info = a.lines_info();
      let colour = 0;
      for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
        const nm = a.line_name(info[i]);
        existing.add(nm);
        symbols.add((a.line_symbol(info[i]) || letterOf(nm)).toLowerCase());
        if (info[i] === op.line) colour = info[i + 1];
      }
      const from = a.line_name(op.line);
      let name = cloneName(from, existing);
      if (op.name?.trim()) {
        const base = op.name.trim();
        name = base;
        for (let n = 2; existing.has(name); n++) name = `${base} ${n}`;
      }
      const r = joinAfter(a, a.copy_line(op.line, id, name));
      // T-1872: the copy always has a symbol of its own (the source's, or the one it shows, stepped on)
      // T-2791: a lettered name ("Line 1d") gives the symbol too ("1d") when that is free, so bullet and name agree
      const tail = /\d+[A-Za-z]$/.exec(name)?.[0];
      const symbol = tail && !op.name?.trim() && tail.length <= 5 && !symbols.has(tail.toLowerCase()) ? tail : cloneSymbol(a.line_symbol(op.line) || letterOf(from), symbols);
      if (r !== 0) return { r, line: id };
      a.set_line_badge(id, name, colour, symbol);
      // T-3834: a copy starts on the new-line default of its kind in every period the line uses, as a new line does
      let charge = 0, trainCharge = 0;
      const kind = a.is_ferry(op.line) ? "ferry" : a.is_bus(op.line) ? "bus" : a.line_tram(op.line) ? "tram" : a.line_fast(op.line) ? "fast" : "rail";
      const rows = a.line_period_count(id), wanted = headwaysFor(kind, cs.newLineHeadway, rows);
      if (wanted && (rows === 3 ? a.set_auto_headway(id, wanted[0], wanted[1], wanted[2]) : a.set_line_row_headways(id, Uint32Array.from(wanted))) === 0) {
        charge += a.last_charge();
        trainCharge += a.last_train_charge();
      }
      if (cs.newLineWeekendShare !== null && cs.newLineWeekendShare !== 100 && a.set_line_weekend_share(id, cs.newLineWeekendShare) === 0) {
        charge += a.last_charge();
        trainCharge += a.last_train_charge();
      }
      return { r, line: id, charge, trainCharge };
    }
    case "setStops": {
      const set = () => a.set_stops(op.line, new Uint32Array(op.stops));
      return op.autoFast ? withAutoFast(a, op.line, set) : { r: set() };
    }
    case "insertStop": {
      // one call: the stop put in, and an end it leaves on a loop of track turned round it (T-3122)
      const set = () => a.add_stop(op.line, op.station);
      const out = op.autoFast ? withAutoFast(a, op.line, set) : { r: set() };
      return out.r === 2 ? { ...out, r: INSERT_REFUSED } : out;
    }
    case "toggleStop": {
      const before = [...a.line_stops(op.line)];
      if (!before.includes(op.station)) {
        const set = () => a.add_stop(op.line, op.station);
        const out = op.autoFast ? withAutoFast(a, op.line, set) : { r: set() };
        return out.r === 2 ? { ...out, r: INSERT_REFUSED } : out;
      }
      // (every visit out, a loop closed again on its new first stop: `TrackApi.take_stop`, whose path `take_path` reads ahead)
      const set = () => a.take_stop(op.line, op.station);
      return op.autoFast ? withAutoFast(a, op.line, set) : { r: set() };
    }
    case "oneWayStop": {
      const set = () => a.one_way_stop(op.line, op.station);
      const out = op.autoFast ? withAutoFast(a, op.line, set) : { r: set() };
      return out.r === 2 ? { ...out, r: INSERT_REFUSED } : out;
    }
    case "platformStop": {
      const set = () => a.platform_stop(op.line, op.station, op.side, op.place);
      const out = op.autoFast ? withAutoFast(a, op.line, set) : { r: set() };
      return out.r === 2 ? { ...out, r: INSERT_REFUSED } : out;
    }
    case "dropStop":
      return { r: a.drop_stop(op.line, op.index) === 0 ? 0 : DROP_REFUSED };
    case "endLineAt":
      return { r: a.end_line_at(op.line, op.index) === 0 ? 0 : DROP_REFUSED };
    case "orderStops": {
      const fault = [...a.order_fault(new Uint32Array(op.stops))];
      return fault.length === 3 ? { r: ORDER_REFUSED, fault } : { r: a.order_stops(op.line, new Uint32Array(op.stops)) };
    }
    case "sortStops":
      return { r: a.sort_stops(op.line) };
    case "lineExact":
      return { r: a.set_line_exact(op.line, op.on) };
    case "dropExactStop":
      return { r: a.remove_exact_stop(op.line, op.run, op.index) === 0 ? 0 : DROP_REFUSED };
    case "addExactStopAfter":
      return { r: a.add_exact_stop_after(op.line, op.run, op.after, op.station, op.side, op.place) };
    case "finalizeLineCrossovers": {
      const res = a.finalize_line_crossovers(op.line);
      const crossovers = res.length >= 6 ? { built: res[0], cost: res[1], unpaid: res[2], unpaidCost: res[3] } : undefined;
      if (res.length >= 6 && res[2] > 0) return { r: 1, crossovers, ...(res[5] > 0 ? { dirty: true } : {}) };
      if (res.length >= 6 && (res[0] > 0 || res[5] > 0)) return { r: 0, crossovers };
      return { r: 0, noop: true };
    }
    case "acceptCrossoverOffer":
      return { r: a.accept_crossover_offer() };
    case "lineVia": {
      const r = op.after !== undefined
        ? a.add_line_via_at(op.line, op.edge, op.slot, op.at, op.run ?? 0, op.after, op.from ?? -1, op.to ?? -1)
        : a.add_line_via(op.line, op.edge, op.slot, op.at);
      if (r === 0) return { r: 0 };
      const k = a.issue_kinds();
      return { r: k.includes("NeedCrossovers:") || k.includes("NoRoomForCrossovers:") ? 1 : VIA_REFUSED };
    }
    case "dropVia": {
      const r = a.drop_line_via(op.line, op.index);
      return { r: r === 0 ? 0 : VIA_REFUSED };
    }
    case "moveVia": {
      const r = a.move_line_via(op.line, op.index, op.edge, op.slot, op.at);
      return { r: r === 0 ? 0 : VIA_REFUSED };
    }
    case "turnEnd":
      return { r: a.turn_end(op.line, op.station) };
    case "openLoop":
      return { r: a.open_loop(op.line) };
    case "stopPassed":
      return { r: a.stop_passed(op.line, op.station) === 0 ? 0 : INSERT_REFUSED };
    case "setTrainCount":
      return { r: op.unrecorded ? a.set_train_counts_unrecorded(op.line, ...op.trains) : a.set_train_counts(op.line, ...op.trains) };
    case "setHeadway":
      return { r: op.seconds ? a.set_auto_headway(op.line, ...op.seconds) : a.clear_auto_headway(op.line) };
    case "weekendShare":
      return { r: a.set_line_weekend_share(op.line, op.share) };
    case "weekendCounts":
      return { r: op.headways ? a.set_line_weekend_headways(op.line, ...op.counts, ...op.headways) : a.set_line_weekend_counts(op.line, ...op.counts) };
    case "weekendShareAll":
      cs.newLineWeekendShare = op.share;
      saves.dirty = true;
      return { r: a.set_weekend_share_all(op.share) };
    case "setPeriods":
      return { r: op.line === undefined ? a.set_game_periods(op.rows) : a.set_line_periods(op.line, op.rows) };
    case "setHours":
      return { r: op.line === undefined ? a.set_game_hours(new Uint32Array(op.cuts)) : a.set_line_hours(op.line, new Uint32Array(op.cuts)) };
    case "setRowTrains":
      return { r: a.set_line_row_trains(op.line, Uint32Array.from(op.trains)) };
    case "setRowHeadways":
      return { r: a.set_line_row_headways(op.line, Uint32Array.from(op.seconds)) };
    case "rowWeekend":
      return { r: a.set_line_row_weekend(op.line, Uint32Array.from(op.counts), Uint32Array.from(op.headways)) };
    case "nudgeRow":
      return { r: a.nudge_row(op.line, op.row, op.by, !!op.weekend) };
    case "resetMoves":
      return { r: a.reset_moves(op.line) };
    case "autoSpace": {
      const r = a.set_line_autospace(op.line, op.on);
      const autoSpaceWhy = r === 0 && op.on ? a.autospace_noop_reason(op.line) : "";
      return autoSpaceWhy ? { r, autoSpaceWhy } : { r };
    }
    case "setDailyMode":
      return { r: a.set_line_daily_mode(op.line, op.on) };
    case "setDailyCount":
      return { r: a.set_line_daily_count(op.line, op.count, !!op.weekend) };
    case "addDailyTrain":
      return { r: a.add_daily_train(op.line, op.run, op.sec, !!op.weekend) };
    case "removeDailyTrain":
      return { r: a.remove_daily_train(op.line, op.run, op.sec, !!op.weekend) };
    case "moveDailyTrain":
      return { r: a.move_daily_train(op.line, op.run, op.fromSec, op.toSec, !!op.weekend) };
    case "setDailyWeekendSame":
      return { r: a.set_daily_weekend_same(op.line, op.same) };
    case "moveTrain": {
      const share = op.share ?? 0;
      const r = share ? a.move_train_share(op.line, share, op.run, op.dep, op.by) : a.move_train(op.line, op.run, op.dep, op.by);
      const why = r === 0 ? "" : share ? a.move_refusal_share(op.line, share, op.run, op.dep, op.by) : a.move_refusal(op.line, op.run, op.dep, op.by);
      return why ? { r: MOVE_REFUSED, why: [why] } : { r };
    }
    case "lineLook": {
      let colour = 0;
      if (op.colour === undefined) {
        const info = a.lines_info();
        for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) if (info[i] === op.line) colour = info[i + 1];
      }
      const name = op.name ?? a.line_name(op.line), col = op.colour === undefined ? colour : colourInt(op.colour);
      return { r: op.letter === undefined ? a.set_line_look(op.line, name, col) : a.set_line_badge(op.line, name, col, op.letter.trim()) };
    }
    case "removeLine":
      return { r: a.remove_line(op.line) };
    case "lineCars": {
      const tram = a.line_tram(op.line);
      const cars = Math.max(0, Math.min(tram ? TRAM_MAX_CARS : 255, Math.round(op.cars)));
      const r = a.set_line_cars(op.line, cars);
      if (r === 0 && !tram) cs.newLineCars = cars;
      return { r };
    }
    case "lineFast":
      return { r: a.set_line_fast(op.line, op.fast) };
    case "lineOneWay":
      return { r: a.set_line_one_way(op.line, op.oneWay) };
    case "linePairs":
      return { r: a.set_line_pairs(op.line, op.on) };
    case "lineLimit":
      return { r: a.set_line_limit(op.line, op.kmh) };
    case "lineFareDist":
      return { r: a.set_line_fare_dist(op.line, op.dist) };
    case "stopOnly":
      return { r: a.set_stop_only(op.line, op.station, op.kind) };
    case "stationOnly":
      return { r: a.set_station_only(op.line, op.station, op.run, op.kind) };
    case "stopPick":
      return { r: a.set_stop_pick(op.line, op.station, op.heading, op.at) };
    case "lineGroup":
      return { r: a.set_line_group(new Uint32Array(op.lines), op.group === "new" ? a.new_line_group() : op.group) };
    case "groupMembers":
      return { r: a.set_group_members(new Uint32Array(op.lines), new Uint32Array(op.groups), op.group === "new" ? a.new_line_group() : op.group, op.parent) };
    case "groupName":
      return { r: a.set_line_group_name(op.group, op.name) };
    case "groupLook":
      return { r: a.set_line_group_look(op.group, op.symbol.trim(), op.colour === null ? -1 : colourInt(op.colour)) };
    case "fares":
      cs.fares = capTransfer({ ...(op.nodes ? faresOf({ nodes: op.nodes }, cs.fares) : faresOf({ base: op.base, perKm: op.perKm }, cs.fares)), scales: cs.fares.scales, baseline: FARE_BASELINE, basis: "usd", income: FARE_E, ...kindFares(cs.fares), ...(cs.fares.transfer !== undefined ? { transfer: cs.fares.transfer } : {}), ...(cs.fares.ref ? { ref: cs.fares.ref } : {}), ...(cs.fares.lines ? { lines: cs.fares.lines } : {}), ...zonesOf(cs.fares), ...cityFares(cs.fares) });
      return { r: 0 };
    case "fareZones": {
      // T-3740: the fare areas as a whole; an id is never used twice
      const { zones: _, zoneNext: __, ...rest } = cs.fares;
      cs.fares = { ...rest, ...zonesOf({ zones: op.zones, zoneNext: Math.max(cs.fares.zoneNext ?? 1, op.zoneNext ?? 1) }) };
      return { r: 0 };
    }
    case "stationFares":
      return { r: a.set_station_fares(new Uint32Array(op.nodes), new Uint32Array(op.codes)) };
    case "fareLine":
      return { r: Number.isFinite(op.mul) && setLineFare(a, op.line, op.mul) ? 0 : 1 };
    case "fareHsr":
      if (!Number.isFinite(op.mul)) return { r: 1 };
      cs.fares = { ...cs.fares, hsr: tidyHsr(op.mul) };
      return { r: 0 };
    case "fareFerry":
      if (!Number.isFinite(op.mul)) return { r: 1 };
      cs.fares = { ...cs.fares, [FERRY_FARE_KEYS[op.boat ?? MEDIUM] ?? "ferry"]: tidyHsr(op.mul) };
      return { r: 0 };
    case "fareBus":
      if (!Number.isFinite(op.mul)) return { r: 1 };
      cs.fares = { ...cs.fares, [op.brt ? "brt" : "bus"]: tidyHsr(op.mul) };
      return { r: 0 };
    case "fareTransfer": {
      if (!Number.isFinite(op.usd)) return { r: 1 };
      const { transfer: _, ...rest } = cs.fares, v = tidyTransfer(op.usd);
      cs.fares = capTransfer(v > 0 ? { ...rest, transfer: v } : rest);
      return { r: 0 };
    }
    case "fareScale": {
      const scales = { ...cs.fares.scales };
      if (op.scale === null || !Number.isFinite(op.scale)) delete scales[op.country];
      else scales[op.country] = keepOwn(op.scale);
      cs.fares = { ...cs.fares, scales };
      return { r: 0 };
    }
    case "fareCityScale": {
      if (typeof op.city !== "string" || !isCity(op.city)) return { r: 1 };
      const { cityScales: was, ...rest } = cs.fares, own = { ...was };
      if (op.scale === null || !Number.isFinite(op.scale)) delete own[op.city];
      else own[op.city] = keepOwn(op.scale);
      cs.fares = Object.keys(own).length ? { ...rest, cityScales: own } : rest;
      return { r: 0 };
    }
    case "fareByCity": {
      const { byCity: _, ...rest } = cs.fares;
      cs.fares = op.on ? { ...rest, byCity: true } : rest;
      return { r: 0 };
    }
    case "fareRef":
      if (typeof op.country !== "string" || !op.country) return { r: 1 };
      cs.fares = { ...cs.fares, ref: op.country };
      return { r: 0 };
    case "borrow":
    case "repay":
      return { r: loanOp(op) };
    case "border":
      // T-4617: the clock worker's message handler sets it, outside any apply
      return { r: 1 };
    case "link":
      return { r: op.on ? a.link_stations(op.a, op.b) : a.unlink_stations(op.a, op.b) };
    case "separate":
      return { r: a.separate(op.a, op.b, new Uint32Array(op.apart)) };
    case "joinStation":
      return { r: a.join_station(op.node, op.to) };
    case "separateStation":
      return { r: a.separate_station(op.node) };
    case "addBuilding":
      return { r: a.add_building(new Float64Array(op.corners), op.name) };
    case "reshapeBuilding":
      return { r: a.reshape_building(op.id, new Float64Array(op.corners)) };
    case "renameBuilding":
      return { r: a.rename_building(op.id, op.name) };
    case "removeBuilding":
      return { r: a.remove_building(op.id) };
    case "undo":
      return { r: a.undo() };
    case "redo":
      return { r: a.redo() };
  }
}

/** T-3844: what an edit paid for, named in its answer: the line a line edit set (its trains), the stations and
 * pieces a station or piece edit changed. `chargeShares` places the charge by it when the world shows no new
 * track or station. Not named: undo and redo (they pay only for trains, of whichever line the undone edit set),
 * and the edits that set every line at once (`setPeriods`, `setHours` and `weekendShareAll` without a line). */
export function paidFor(op: EditOp): PaidFor | undefined {
  const o = op as Record<string, unknown>, paid: PaidFor = {};
  if (typeof o.line === "number" && op.op !== "copyLine") paid.line = o.line;
  const nodes: number[] = [], edges: number[] = [];
  switch (op.op) {
    case "stationUpgrade": case "moveNodes": nodes.push(...op.nodes); break;
    case "joinStation": nodes.push(op.node, op.to); break;
    case "flying": case "stationTracks": case "stationWay": case "platformEdges": case "reverseStation": case "upgradeLegacyStation": case "stationProps": case "moveNode": nodes.push(op.node); break;
    case "edgeLevel": case "edgePis": edges.push(op.edge); break;
    case "edgesLevel": case "edgesKind": case "edgesTracks": case "addTrack": edges.push(...op.edges); break;
    case "rebuild": edges.push(...op.edges); nodes.push(...op.stations); break;
  }
  if (nodes.length) paid.nodes = nodes;
  if (edges.length) paid.edges = edges;
  return paid.line !== undefined || nodes.length || edges.length ? paid : undefined;
}

/** T-1447: a pasteClip's clip, read by the worker before the edit (`holdClip`) */
let clipInHand: Clip | null = null;
export function holdClip(c: Clip) { clipInHand = c; }
/** `apply`'s answers for a pasteClip whose clip a newer build wrote, that does not read, or that is gone */
export const CLIP_NEWER = -4, CLIP_UNREADABLE = -5, CLIP_GONE = -6;

/** T-1447: a pasted line whose name or symbol the game already uses is stepped as Copy line steps it, in the paste's
 * undo step. */
function stepPastedNames(a: TrackApi, pasted: number[]) {
  const ne = pasted[0], ns = pasted[1 + ne], nl = pasted[2 + ne + ns];
  const mine = new Set(pasted.slice(3 + ne + ns, 3 + ne + ns + nl));
  const names = new Set<string>(), symbols = new Set<string>();
  const info = a.lines_info();
  for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
    if (mine.has(info[i])) continue;
    const nm = a.line_name(info[i]);
    names.add(nm);
    symbols.add((a.line_symbol(info[i]) || letterOf(nm)).toLowerCase());
  }
  for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
    const id = info[i];
    if (!mine.has(id)) continue;
    const nm = a.line_name(id), sym = a.line_symbol(id) || letterOf(nm);
    const name = names.has(nm) ? cloneName(nm, names) : nm;
    const symbol = symbols.has(sym.toLowerCase()) ? cloneSymbol(sym, symbols) : a.line_symbol(id);
    names.add(name);
    symbols.add((symbol || letterOf(name)).toLowerCase());
    if (name === nm && symbol === a.line_symbol(id)) continue;
    a.join_edit(true);
    a.set_line_badge(id, name, info[i + 1], symbol);
  }
}

/** `apply`'s answer for an insertStop with nowhere to go (the track model's own codes are >= 0) */
export const INSERT_REFUSED = -1;
/** the same for a dropStop or endLineAt the line cannot take (T-1791) */
export const DROP_REFUSED = -2;
/** the same for an orderStops with no route between two stops in a row (T-2895) */
export const ORDER_REFUSED = -3;
/** the same for a moveTrain at a limit (T-4597), its `why` the refusal */
export const MOVE_REFUSED = -4;
/** the same for a lineVia no route passes, or a dropVia of a waypoint that is not there (T-4929) */
export const VIA_REFUSED = -5;

/** T-4929: why a lineVia or dropVia was refused: "ViaRoute" where the line has no route through the waypoint, else the track
 * model's own reason (a one-track stop the new route would pass, `OneTrackStop`) */
export function viaWhy(): string[] {
  const own = issues().filter((i) => !i.startsWith("LinePath"));
  return own.length ? own : ["ViaRoute"];
}

export function issues(): string[] {
  return cs.api!.issue_kinds().split("\n").filter(Boolean);
}

/** T-2218: the "buildingQuote" query's answer: [m², US$M, stations touching, built ones], then the
 * refusal's kinds as character codes, joined by newlines (none: it can be built). */
export function buildingQuoteAnswer(id: number | null, corners: number[]): Float64Array {
  const q = cs.api!.building_quote(id ?? 0xffffffff, new Float64Array(corners));
  const kinds = cs.api!.issue_kinds();
  return new Float64Array([...q, ...Array.from(kinds, (c) => c.charCodeAt(0))]);
}

/** T-3321: the "rebuildQuote" query's answer: the quote's length, `TrackApi::rebuild_parts_quote`'s quote (T-4518: with
 * `parts`, its ids those after the parts are cut out), the length of the stretches those ids are (`last_cuts`, T-4608)
 * and the stretches, then the kinds of why pieces are refused as character codes, joined by newlines, then (T-3060)
 * how the changed edges would look (`rebuild_quote_looks`) and its length as the last number. */
export function rebuildQuoteAnswer(edges: number[], stations: number[], level: number | null, kind: number, tracks: number, parts: number[] = []): Float64Array {
  const q = cs.api!.rebuild_parts_quote(new Uint32Array(edges), new Uint32Array(parts), new Uint32Array(stations), level ?? 99, kind, tracks);
  const cuts = parts.length ? cs.api!.last_cuts() : new Float64Array(0);
  const kinds = cs.api!.issue_kinds();
  const looks = cs.api!.rebuild_quote_looks();
  const out = new Float64Array(2 + q.length + cuts.length + kinds.length + looks.length + 1);
  out[0] = q.length;
  out.set(q, 1);
  out[1 + q.length] = cuts.length;
  out.set(cuts, 2 + q.length);
  for (let i = 0; i < kinds.length; i++) out[2 + q.length + cuts.length + i] = kinds.charCodeAt(i);
  out.set(looks, 2 + q.length + cuts.length + kinds.length);
  out[out.length - 1] = looks.length;
  return out;
}

/** T-4608: the "partsAt" query's answer: for each of `edges`, the part under pack point (`x`, `y`) (`TrackApi::part_at`)
 * and `part_marks`, as edge, part, the marks' count, then the marks (its length, then the anchors' middles, m). */
export function partsAtAnswer(edges: number[], x: number, y: number): Float64Array {
  const out: number[] = [];
  for (const e of edges) {
    const marks = cs.api!.part_marks(e);
    out.push(e, cs.api!.part_at(e, x, y), marks.length, ...marks);
  }
  return new Float64Array(out);
}

/** T-4024: Add a track's preview (`TrackApi::preview_add_track`): price (US$M, -1 refused), segments taking a track,
 * segments picked, then the first refused segment's reason as character codes. */
export function addTrackAnswer(edges: number[], side: number): Float64Array {
  const p = cs.api!.preview_add_track(new Uint32Array(edges), side);
  const head = [p[0], p[1] ?? 0, p[2] ?? 0];
  const kinds = p[0] < 0 || p[1] < p[2] ? cs.api!.issue_kinds() : "";
  return new Float64Array([...head, ...Array.from(kinds, (c) => c.charCodeAt(0))]);
}

/** T-4870: what the delete tool's click would remove, for its ghost (`removal_spans`): (piece, from m, to m) triples of
 * the track that goes, or `[-1, ...]` and the refusal's kinds as character codes, joined by newlines. With `slots`, the
 * station of `stations` is the one clicked at, whose stretch the tracks go through (T-5430). */
export function removalSpansAnswer(edges: number[], parts: number[], stations: number[], one: boolean, slots?: number[]): Float64Array {
  const s = slots?.length
    ? cs.api!.station_track_removal_spans(new Uint32Array(edges), new Uint8Array(slots), new Uint32Array(parts), stations[0] ?? 0xffffffff)
    : cs.api!.removal_spans(new Uint32Array(edges), new Uint32Array(parts), new Uint32Array(stations), one);
  return s.length ? Float64Array.from(s) : new Float64Array([-1, ...Array.from(cs.api!.issue_kinds(), (c) => c.charCodeAt(0))]);
}

/** T-1685: the pieces a route beside track runs along, for `set_route_beside` (none: u32::MAX) */
const besideOf = (r: { beside?: [number, number] }): [number, number] => r.beside ?? [0xffffffff, 0xffffffff];
/** The design speed new track is laid for, km/h, where the request names none */
export const designOf = (r: { design?: number }) => r.design ?? 160;
/** T-4701, T-4870: the target speed and the kind of track a reshape (a corner or node dragged) lays its corners for,
 * set alike for its preview while dragging and its edit at the drop */
export function reshapeFor(a: TrackApi, r: { design?: number; hsr?: boolean }) {
  a.set_design_speed(designOf(r));
  a.set_route_hsr(!!r.hsr);
}
/** `r`'s settings set on the track model, and its ends, points and tracks as `TrackApi.add_route`
 * and `preview_route` take them. */
export function routeArgs(a: TrackApi, r: RouteAsk): [Float64Array, Float64Array, number, boolean] {
  // an ask from outside the typed code (a check script, a stale caller) with no count would reach the model as 0 tracks and build nothing
  if (!r.busway && !(Number.isInteger(r.tracks) && r.tracks >= 1 && r.tracks <= MAX_TRACKS)) throw new Error(`route ask: tracks must be a whole number from 1 to ${MAX_TRACKS}, got ${r.tracks}`);
  a.set_route_tangent(!!r.through);
  a.set_design_speed(designOf(r));
  a.set_flyover_speed(r.flyover ?? 80);
  a.set_track_spacing(r.busway || (r.tram && r.street) ? 4 : r.spacing ?? 4);
  a.set_route_kind(r.busway ? 4 : r.tram ? (r.street ? 2 : 3) : 0);
  a.set_route_street(new Float64Array(r.tram && r.street ? r.streetLine ?? [] : []));
  a.set_route_hsr(!!r.hsr);
  a.set_route_ramp(!!r.ramp);
  a.set_route_beside(...besideOf(r));
  const pk = (p?: RouteTrackPick | null): [number, number, number, number] => (p ? [p.piece, p.slot, p.s, p.slot2 ?? -1] : [-1, -1, NaN, -1]);
  a.set_route_pick(new Float64Array([...pk(r.pick?.[0]), ...pk(r.pick?.[1])]));
  // T-3092: with ramps on, new junctions on double track are laid as flyovers
  return [new Float64Array([...endArr(r.from), ...endArr(r.to)]), pisArr(r.pis), r.busway ? 2 : r.tracks, !!r.ramp]; // (T-3378: a busway is always double)
}
