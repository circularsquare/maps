// Hovering track (T-157): a tag by the pointer says what the current track display draws there:
// the line's bullet and name and its riders per day on that stop-to-stop stretch (any view,
// T-1907), its average load there (Traffic, T-2007), and always the elevation and speed limit there;
// bare track also lists the lines on it (T-473, T-526). It shows at once. The tag follows the map's pick order (T-133): with the select tool,
// demand bubbles, capacity tags and editing handles above the network hide it; with a build tool
// the demand views are beneath the network, and the tag sits above the pointer, clear of the
// tool's own tag. Trains, stations, platform crowds and station demand circles have tags of their
// own (T-194, networkTips.ts).

import { specOf, trackLook, trackMode } from "../game/trackKinds";
import { vehicleOf, type Vehicle } from "../game/vehicle";
import { backLoadAt } from "../game/lineRuns";
import { effect } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { clock } from "../game/clock";
import { PERIOD_CODE } from "../game/periods";
import { demandView, lineLoadsFor, purposeOnLine, type DemandView } from "../game/demand";
import type { PurposeFilter } from "../game/purposes";
import { purposeBeforeTrips } from "../game/tripText";
import type { LineInput, TrackEdge, WorldView } from "../game/types";
import { ask, display, isBuildTool, mapShade, purposeFilter, selection, shownDay, shownDayPhrase, tool } from "../game/ui";
import { fleetOf, linesById, linesByNum, weekendCountsOf, world } from "../game/world";
import { inactiveText } from "../game/lineRunning";
import { edgeOf } from "../game/worldDiff";
import { timed } from "../game/stepTimes";
import { hoverAt } from "./demandHover";
import { restHolds } from "./hoverRest";
import { travelOpen } from "./travelState";
import { reachOn } from "./trackReach";
import { markAt, markTip } from "./gradeMarks";
import { hoverHeld } from "../game/blurHold";
import { live } from "./live";
import { levelAtStart, type NetworkBuffers } from "./networkTypes";
import { circleTip, stationTip, trainTip, upgradeTip, withPending, type TipLine } from "./networkTips";
import { linesCalculating } from "../game/lineFigures";
import { busLineTip, busStopTip } from "./busLayer";
import { busPlaceOf } from "../game/busLinks";
import type { Overlay } from "./overlay";
import { hoverOnly, hoverPick, lineSlop2, SLOP_PX, topSeg } from "./pick";
import { againstIndex, againstTracks, stretchOnEdge, type Against } from "./runRows";
import { tracksAt, trackUnder } from "./trackPick";
import { nearestPoint } from "./trackStrokes";
import { fractionAlong } from "./stationSnap";
import { boundOf, placeTracks, trackDir } from "../game/oneTrack";
import { trackIsSet } from "../game/trackShare";
import { canMakeAuto, directionActs, directionHint, type DirectionTarget } from "../game/blueprintPick";
import { shadeColours } from "../game/shades";
import { tphRow } from "./capacityMarkers";
import { hiddenRealmTip } from "./realmOverlay";
import { setPointerNet, type Hot } from "./hovered";
import { placeMapTag, tagLines } from "./labelLayout";
import { complexOf, stopKey } from "../game/complexView";
import { clockTime, distUnit, forecast, money, moneyNegative, perDistance } from "../game/format";
import { stretchMoney, type StretchFigures, type StretchMoney } from "../game/stretchMoney";
import { vehicleRoom, type CrowdedStretch } from "../game/boarding";
import { loadText } from "../game/today";
import { t, tNumber, tRich, type MessageKey } from "../i18n";
import type { ComponentChild } from "preact";
import { chip, kids, elevationFact, factRow, lineBullets, lineNameRow, speedFact, trackCountIcon, trainSpeedFact, wayArrow } from "./trackTagRows";
import { stretchLoad, tripsLanded } from "./stretchLoad";
import { crowdColour, profitColour } from "../game/palette";
import { directionRgb } from "./directionColour";
import { floorAt } from "./buildingFloors";
import { buildingMembersById, hallWaiting } from "../game/buildingView";
import type { BuildingInput } from "../game/types";

const againstByWorld = new WeakMap<WorldView, Against>();

interface PiecePoint { edge: number; fraction: number; stroke?: number }
type RiderPoint = number | PiecePoint;

function piecePoint(n: NetworkBuffers, edge: number, at: [number, number] | null, stroke?: number): PiecePoint {
  const pts = n.edgePts.get(edge);
  return { edge, fraction: at && pts ? fractionAlong(pts, at[0], at[1]) : 0.5, stroke };
}

/** A piece position, or the outward stretch for a route or diagram. Undefined
 * skips a line with no service here. Null means its figures are still needed. */
export function dailyRiders(w: WorldView, dv: DemandView | null, l: LineInput, at: RiderPoint, purpose: PurposeFilter = "all"): number | null | undefined {
  const st = w.lineStats[l.id];
  if (st?.status === "owed") return null;
  // With all trains removed the status can still be running and loads can survive until the next solve.
  if (st?.status !== "running" || (!fleetOf(st) && !weekendCountsOf(st).some(n => n > 0))) return undefined;
  if (!dv) return null;
  let k: number | Set<number>;
  if (typeof at === "number") k = at;
  else {
    k = stretchOnEdge(l.stops, st.runRows, st.backRun, at.edge, at.fraction);
    // A picked stroke can reach an alternate platform outside the main run's windows.
    if (k === -1 && at.stroke !== undefined && at.stroke >= 0) k = at.stroke;
    if (k === -1 && !st.runRows && !st.bus) return null;
  }
  if (typeof k === "number" && (k < 0 || k > l.stops.length - 2)) return undefined;
  const loads = lineLoadsFor(dv, l.id, purpose, l.stops, stopKey, st.backRun?.length);
  if (!loads?.length) return null;
  let sum = 0;
  if (typeof k === "number") {
    for (const p of loads) sum += p[k] + backLoadAt(p, l.stops, st.backRun, k);
  } else {
    for (const p of loads) for (const i of k) sum += p[i];
  }
  return sum;
}

export function riderRows(w: WorldView, on: LineInput[], at: RiderPoint, traffic = false) {
  const dv = demandView.peek(), purpose = purposeFilter.peek();
  let sum: number | undefined, named = purpose;
  const rows: string[] = [];
  for (const l of on) {
    const day = dailyRiders(w, dv, l, at, purpose);
    if (day === undefined) continue;
    if (day === null) return { day: null, rows: traffic ? [t("trackHover.calculating")] : [] };
    sum = (sum ?? 0) + day;
    // The first line whose long trips were not split names them all.
    if (named === purpose) named = purposeOnLine(dv, l.id, purpose);
  }
  if (sum !== undefined) {
    rows.push(t("trackHover.riders", { n: sum < 0.5 ? "0" : forecast(sum), when: shownDayPhrase.peek() }));
    if (named !== "all") rows.push(t("trackHover.tripsOnly", { purpose: purposeBeforeTrips(named) }));
  }
  return { day: sum, rows };
}

/** T-1907: how big line `num` is at its stroke segment `seg`, for a click on lines drawn over each
 * other: its riders per day on that stretch, else (no demand yet) its trains an hour times cars,
 * scaled so any riders outrank it. */
export function lineSizeAt(ov: Overlay, num: number, seg: number): number {
  const w = world.peek(), l = w && linesByNum(w).get(num);
  if (!w || !l) return 0;
  const k = ov.renderer.net?.lines.stretch?.[seg] ?? -1;
  const day = dailyRiders(w, demandView.peek(), l, k);
  if (day != null) return day + 1;
  return ((l.tphP[clock.period.peek()] ?? 0) * (w.lineStats[l.id]?.cars ?? 1)) / 1e6;
}

function lineTip(w: WorldView | null, num: number, at: PiecePoint, traffic: boolean, full: CrowdedStretch | null): TipLine[] {
  const l = w && linesByNum(w).get(num);
  if (!w || !l) return [t("trackHover.line", { num })];
  const name = lineNameRow(l), st = w.lineStats[l.id], status = st?.status;
  if (status === "planned") return [name, t("trackHover.notRunningYet")];
  if (status === "inactive") return [name, inactiveText(w, l)];
  if (status === "broken") return [name, t("trackHover.notRunning")];
  const { day, rows } = riderRows(w, [l], at, traffic);
  const out = [name, ...withPending(rows, [l])];
  if (!traffic || day == null) return out;
  // T-2007: the stretch's average load, every purpose's riders against the day's trips at the rated load
  const all = purposeFilter.peek() === "all" ? day : dailyRiders(w, demandView.peek(), l, at);
  const load = st && all != null ? stretchLoad(num, w.version, vehicleRoom(st), shownDay.peek(), all) : null;
  if (load !== null && load !== undefined) out.push(t("trackHover.avgLoad", { share: tNumber(Math.round(load * 100)) }));
  // T-819: the red outline drawn on track at capacity, at the level in force as the capacity tags
  // (T-3542: the period's)
  const p = clock.period.peek();
  const atCap = display.peek().fullMarks ? w.fullTrack[p]?.get(at.edge) : undefined;
  if (atCap) {
    out.push(Object.assign(document.createElement("div"), { textContent: t("trackHover.atCapacityIn", { period: PERIOD_CODE[p] }), style: "color: var(--bad)" }));
    // T-4794: its trains an hour against the most it takes, as its capacity dot says them
    const use = tphRow(atCap, st ? vehicleOf(st) : "train");
    if (use) out.push(use);
  }
  // T-2236: the crowding mark's load (the boarding account's busiest hour), on its crowding colour
  // as the line panel's dots
  if (full) {
    const d = document.createElement("div");
    d.append(...kids(tRich("trackHover.peakLoad", { load: chip(loadText(full.load), crowdColour(full.load)) as unknown as ComponentChild, time: clockTime(full.hour * 60) })));
    out.push(d);
  }
  return out;
}

/** A bus or ferry line's tag covers the stretch between its stops under the pointer. */
function busRows(ov: Overlay, w: WorldView, line: number, px: number, py: number, view: string): TipLine[] {
  const l = linesByNum(w).get(line);
  if (!l) return [];
  const ferry = !!w.lineStats[l.id]?.bus?.ferry, vehicle: Vehicle = ferry ? "boat" : "bus";
  if (view === "height") return []; // T-3167: Level says nothing of a route with no track
  const k = ov.renderer.buses.stretchAt(ov, px, py, line);
  const riders = riderRows(w, [l], k, view === "traffic");
  const detail = view === "speed" ? { speed: ov.renderer.buses.speedAt(ov, px, py, line) }
    : view === "profit" ? profitDetail(false, sm => sm.buses.get(line)?.stretches[k]) : undefined;
  return withPending(serviceRows(vehicle, riders, detail), [l]);
}

/** The tag's lines at a point (CSS px in the map), or null: what the current track display draws
 * on the line or track `pick` finds there; for a train, a station, a platform's crowd or a station
 * demand circle, what they stand for (T-194, networkTips.ts); for a crossing, junction, ramp or
 * portal mark, its name (T-629). Nothing for a junction without a mark, nor for the station
 * circles while a build tool has the demand views beneath the network. */
export function trackTip(ov: Overlay, px: number, py: number, zoom = 12, out?: { hot?: Partial<Hot> }): TipLine[] | null {
  const n = ov.renderer.net;
  if (!n || !ov.camMatrix) return null;
  const d = display.peek();
  const w = world.peek();
  // T-1124: riders changing trains on their walk
  const bub = ov.cssW > 0 && ov.cssH > 0 ? ov.renderer.bubbles.at(px / ov.cssW, py / ov.cssH) : null;
  if (bub) {
    const to = (w && linesByNum(w).get(bub.line)?.name) ?? t("trackHover.line", { num: bub.line });
    return [t("trackHover.changing", { n: forecast(bub.riders), line: to })];
  }
  // a build tool is about the track: no train under the pointer, a search through every train on
  // each pointer move (T-1394)
  const hit = hoverPick(ov, px, py, d.trains && !isBuildTool(tool.peek()));
  if (w && hit?.kind === "train") return trainTip(ov, w, hit.line, hit.profile, hit.dep);
  // T-2218: a station building's floor where no box or car park is (pick gives its complex)
  const floor = hit?.kind === "station" && floorAt(ov, px, py);
  if (floor && hit?.kind === "station" && ov.renderer.stationAt(px, py, (x, y) => ov.toScreen(x, y), 2) < 0 && ov.renderer.lotAt(px, py, (x, y) => ov.toScreen(x, y)) < 0) {
    if (out) out.hot = { stations: complexOf(hit.station) };
    return buildingTip(floor);
  }
  if (w && hit?.kind === "station") {
    const i = n.stationIds.indexOf(hit.station);
    if (i >= 0 && out) out.hot = { stations: complexOf(hit.station) };
    if (i < 0) return null;
    const bit = ov.renderer.upgradeAt(i, px, py, (x, y) => ov.toScreen(x, y));
    return bit ? upgradeTip(ov, w, i, bit) : stationTip(ov, w, i);
  }
  // the marks for crossings, junctions, ramps and portals sit on the track, under stations and trains (T-629), except a
  // badge `pick` takes before trains (a junction's mark, T-6167); a mark that opens nothing over a bus stop leaves the
  // click to the stop, and so its tag
  if (n.marks && hit?.kind !== "busStop") {
    const i = markAt(ov, n.marks, px, py, zoom);
    if (i >= 0) return markTip(n.marks, i, w, clock.period.peek());
  }
  // bus lines: a stop's tag, else the line's (map/busLayer.ts); the stops are drawn over the line
  const buses = ov.renderer.buses;
  if (w && buses.any && (!hit || hit.kind === "busStop" || (hit.kind === "line" && buses.has(Number(hit.line))))) {
    const stop = buses.stopAt(ov, px, py);
    if (stop) {
      // T-3890: a stop demand sees lights its place's stops; a street stop its line
      const place = stop.id !== undefined && stop.id >= 0 ? busPlaceOf(w, stop.id) : null;
      if (out) out.hot = place ? { stops: place.stops.map((s) => s.id) } : { line: stop.line };
      return busStopTip(w, stop.line, stop.end, stop.id, ov);
    }
    if (hit?.kind === "line") {
      const num = Number(hit.line);
      if (out) out.hot = { line: num };
      const part = d.trackColour === "direction" && buses.directionAt(ov, px, py, num);
      const arrow = part ? headingArrow(ov, part.x, part.y, part.u, part.v, part.way, true, "") : null;
      return busLineTip(w, num, busRows(ov, w, num, px, py, d.trackColour), arrow);
    }
  }
  // the ridership circles: over the bubbles, but the network beneath them keeps the hover (T-1448)
  if (!hit) {
    // an empty building's floor picks nothing
    const empty = floorAt(ov, px, py);
    if (empty) return buildingTip(empty);
    return w && !isBuildTool(tool.peek()) ? circleTip(px, py) : null;
  }
  const reach = Math.max(SLOP_PX, ov.renderer.laneReachPx);
  const slop = reach * reach + 1;
  if (hit.kind === "line") {
    const L = n.lines, lineBest = lineSlop2(ov);
    // a selected line's highlight is drawn above the others (pick.ts)
    const sel = selection.peek();
    // as wide as drawn (traffic thickness, T-227), as pick() takes it
    const wide = ov.renderer.lineWidths, widePx = ov.renderer.slotPx;
    // side by side (T-1799) the band pick() hit, the selected line's only when that is it
    const bandPx = ov.renderer.pickBandPx, B = ov.renderer.pickBand;
    let [i] = sel?.kind === "line" && (!(bandPx > 0) || sel.line === hit.line) ? topSeg(ov, L.seg, L.count, px, py, lineBest, B, bandPx, (j) => String(L.colour[j]) === sel.line, wide, widePx) : [-1];
    if (i < 0) [i] = topSeg(ov, L.seg, L.count, px, py, lineBest, B, bandPx, (j) => String(L.colour[j]) === hit.line, wide, widePx);
    if (i < 0) return null;
    if (out) out.hot = { line: L.colour[i] };
    // T-473: the track under the line says its elevation and speed too; T-2387: the other lines on it
    // are left out, as they read as part of the hovered line
    const at = ov.screenToLocal(px, py), point = piecePoint(n, L.edge[i], at, L.stretch?.[i]);
    const full = ov.renderer.fullStretch(L.colour[i], point.stroke ?? -1);
    return [...lineTip(w, L.colour[i], point, d.trackColour === "traffic", full),
      ...trackFacts(ov, point.edge, px, py, slop, countIcon(w, point.edge, at)).rows];
  }
  if (hit.kind !== "track") return null;
  const at = ov.screenToLocal(px, py);
  const { rows: facts, speed } = trackFacts(ov, hit.edge, px, py, slop, countIcon(w, hit.edge, at));
  if (!facts.length) return null;
  if (out) out.hot = { edge: hit.edge };
  // T-473: always the elevation, speed and lines on it, whatever the track display; no lines row
  // where none runs (T-526). Track under a bundle of lines loses to the lines, except at its edges.
  const e = w && edgeOf(w, hit.edge);
  const on: LineInput[] = [];
  if (w && e?.lines.length) {
    const byId = linesById(w);
    for (const id of e.lines) {
      const l = byId.get(id);
      if (l) on.push(l);
    }
  }
  const fraction = on.length || d.trackColour === "profit" ? piecePoint(n, hit.edge, at).fraction : 0.5;
  const riders = w ? riderRows(w, on, { edge: hit.edge, fraction }) : { day: null, rows: [] };
  const detail = d.trackColour === "speed" ? { speed }
    : d.trackColour === "profit" ? profitDetail(true, sm => sm.stretchAt(hit.edge, fraction * (e?.lengthM ?? 0))) : undefined;
  const service = detail ? serviceRows(edgeVehicles(w, e, on), riders, detail) : riders.rows;
  return on.length ? [...withPending(service, on), ...facts, lineBullets(on)] : [...service, ...facts];
}

/** T-3727: the track count's icon in the track type's colour, for the front of the elevation row: the piece's count
 * (T-3968), or the sum of the bundle's tracks of the hovered piece's family at the pointer `at` where the shared pick
 * takes other slots with it (T-3950); none on a crossover or without the save. */
function countIcon(w: WorldView | null, edge: number, at: [number, number] | null): SVGSVGElement | null {
  const e = w ? edgeOf(w, edge) : undefined;
  if (!e) return null;
  const fam = specOf(e).family;
  const count = e.bundle
    ? tracksAt(edge, at, "whole").reduce((sum, f) => {
        const fe = edgeOf(w!, f);
        return sum + (fe && specOf(fe).family === fam ? fe.tracks : 0);
      }, 0)
    : e.tracks;
  return trackCountIcon(trackLook(e), count);
}

function missingProfit(dv: DemandView | null): TipLine[] {
  return !dv || dv.round < 0 ? [t("trackHover.calculating")] : [];
}

function profitDetail(track: boolean, read: (sm: StretchMoney) => StretchFigures | undefined) {
  const sm = stretchMoney.peek();
  return { track, profit: sm && read(sm) };
}

/** Return-only track can lack a speed sample and weekend-only service can have bare upkeep. */
export function serviceRows(vehicle: Vehicle, { day, rows }: ReturnType<typeof riderRows>,
  detail?: { speed: number | null } | ReturnType<typeof profitDetail>): TipLine[] {
  if (!detail) return rows;
  const service = day === undefined ? [t("trackHover.noVehicles", { vehicle })] : rows;
  if ("speed" in detail) {
    const v = detail.speed;
    return v !== null && v >= 0 ? [...service, factRow(trainSpeedFact(v, vehicle))] : service;
  }
  const { profit: s, track } = detail;
  if (s === null) return [...missingProfit(demandView.peek()), ...service];
  if (s?.bare) return track ? [...service, moneyRow("trackHover.upkeepDay", -s.upkeep)] : service;
  if (!s || (track && !s.fares && !s.running && !s.upkeep)) return service;
  return [...stretchMoneyRows(s, vehicle), ...service];
}

/** A money row, negative money red. */
function moneyRow(key: MessageKey, v: number, more: Record<string, string> = {}): HTMLDivElement {
  const d = document.createElement("div");
  const m = Object.assign(document.createElement("span"), { textContent: money(v) });
  if (moneyNegative(v)) m.className = "money-neg";
  d.append(...kids(tRich(key, { amount: m as unknown as ComponentChild, ...more })));
  return d;
}


/** The Profit view's rows for a stretch something runs on, its running cost named for `vehicle`. */
function stretchMoneyRows(s: StretchFigures, vehicle: Vehicle): TipLine[] {
  const row = moneyRow;
  if (s.noFigures) return [t("trackHover.calculating")];
  const profit = s.fares - s.running - s.upkeep, perKm = s.km > 0 ? profit / s.km : 0, costs = s.running + s.upkeep;
  const rows = [row("trackHover.profit", profit, { when: shownDayPhrase.peek() }), row("trackHover.perKm", perDistance(perKm), { unit: distUnit() }), row("trackHover.fares", s.fares), row("trackHover.running", -s.running, { vehicle }), row("trackHover.upkeep", -s.upkeep)];
  if (!(costs > 0)) return rows;
  const ratio = s.fares / costs, top = document.createElement("div");
  top.append(...kids(tRich("trackHover.faresCover", { share: chip(`${tNumber(Math.round(100 * ratio))}%`, profitColour(ratio)) as unknown as ComponentChild })));
  return [top, ...rows];
}

/** What runs on an edge, from its stored track kind. */
function edgeVehicles(w: WorldView | null, e: TrackEdge | null | undefined, on: LineInput[]): Vehicle {
  if (e) {
    const mode = trackMode(e);
    if (mode === "tram") return "tram";
    if (mode === "cable") return "cabin";
    if (mode === "bus") return "bus";
  }
  return on.length > 0 && on.every((l) => vehicleOf(w!.lineStats[l.id] ?? {}) === "tram") ? "tram" : "train";
}

/** T-2218: a station building's floor: its name, and that it has no station inside when so. */
function buildingTip(b: BuildingInput): TipLine[] {
  if (!(buildingMembersById.peek().get(b.id)?.length)) return [b.name, t("trackHover.building"), t("trackHover.noStation")];
  // T-2219: the hall's crowd, while platform crowds are drawn
  const hall = hallWaiting.peek().get(b.id) ?? 0;
  return hall >= 1 ? [b.name, t("trackHover.building"), t("trackHover.hall", { n: tNumber(Math.round(hall)) })] : [b.name, t("trackHover.building")];
}

/** The elevation and speed limit at a point of an edge's track stroke, on one row (T-473, T-526,
 * T-2007); none off the stroke. */
function trackFacts(ov: Overlay, edge: number, px: number, py: number, slop: number, count: SVGSVGElement | null = null) {
  const T = ov.renderer.net!.track;
  const [i] = topSeg(ov, T.seg, T.count, px, py, slop, undefined, 0, (j) => T.edge[j] === edge);
  if (i < 0) return { rows: [], speed: null };
  const lv = levelAtStart(T.level[i]);
  const rows: TipLine[] = [], hints: TipLine[] = [];
  let against = false;
  if (display.peek().trackColour === "direction") {
    const w = world.peek(), e = w ? edgeOf(w, edge) : undefined, at = ov.screenToLocal(px, py);
    if (w && e && at && e.kind !== 4) {
      const one = e.tracks === 1 ? null : ov.renderer.laneOffPx > 0 ? trackUnder(edge, at) : null;
      if (e.tracks === 1 || one) {
        const slot = one?.slot ?? 0;
        rows.push(t(trackIsSet(e, slot) ? "trackHover.waySet" : "trackHover.wayAuto"));
        let tracks = againstByWorld.get(w);
        if (!tracks) againstByWorld.set(w, tracks = againstTracks(Object.values(w.lineStats)));
        const spans = tracks.get(edge)?.get(slot);
        against = !!spans && againstIndex(spans, piecePoint(ov.renderer.net!, edge, at).fraction) >= 0;
        if (against) rows.push(t("trackHover.against", { vehicle: edgeVehicles(w, e, []) }));
        const curTool = tool.peek();
        if (curTool === "select" || curTool === "blueprint") {
          const target: DirectionTarget = e.tracks === 1 ? { single: [e] } : { multi: [one!] };
          const oneWay = trackDir(e, slot) !== null;
          hints.push(...directionActs(oneWay, canMakeAuto(target)).map((act) => directionHint(act, oneWay)));
        }
      }
    }
  }
  const lead = trackLead(count, wayAt(ov, edge, px, py, against));
  rows.push(T.speed?.[i] !== undefined ? factRow(...lead, elevationFact(lv), speedFact(T.speed[i])) : factRow(...lead, elevationFact(lv)), ...hints);
  return { rows, speed: T.trainSpeed?.[i] ?? null };
}

/** The front of the elevation row: the track count's icon, then the arrow of the track's way, as one fact. */
function trackLead(count: SVGSVGElement | null, way: SVGSVGElement | null): (HTMLElement | SVGElement)[] {
  if (!count || !way) return count ? [count] : way ? [way] : [];
  const s = document.createElement("span");
  s.className = "tag-fact";
  s.append(count, way);
  return [s];
}

/** T-4792: the way the one track of piece `edge` under the pointer (CSS px in the map) runs, as an arrow along it as it
 * lies on screen, two-headed where its trains run both ways (her 11-29: "of the particular single track we're hovering
 * over"). */
function wayAt(ov: Overlay, edge: number, px: number, py: number, against: boolean): SVGSVGElement | null {
  const w = world.peek(), e = w ? edgeOf(w, edge) : undefined, pts = ov.renderer.net?.edgePts.get(edge), at = ov.screenToLocal(px, py);
  if (!w || !e || !pts || pts.length < 6 || !at) return null;
  const one = trackUnder(edge, at);
  const dir = one || e.tracks === 1 ? trackDir(e, one?.slot ?? 0) : null;
  // the piece's line runs a to b, its tracks beside it: its heading on screen where it passes the pointer
  let k = nearestPoint(pts, at[0], at[1])[3];
  while (k + 5 < pts.length && pts[k] === pts[k + 3] && pts[k + 1] === pts[k + 4]) k += 3;
  if (k + 5 >= pts.length) return null;
  const bound = dir === null ? "both" : boundOf(w, e, dir);
  const idx = e.tracks >= 2 && one ? placeTracks(w, [edge]).findIndex((tr) => tr.edge === edge && tr.slot === one.slot) : -1;
  const label = idx >= 0 ? t("stopMarkers.platformTrack", { num: idx + 1, bound }) : t("trackInspector.oneTrack", { bound });
  return headingArrow(ov, pts[k], pts[k + 1], pts[k + 3], pts[k + 4], dir === null ? 3 : dir === 0 ? 1 : 2, trackIsSet(e, one?.slot ?? 0), label, against);
}

function headingArrow(ov: Overlay, x: number, y: number, u: number, v: number, way: 1 | 2 | 3, set: boolean, label: string, against = false) {
  const [x0, y0] = ov.toScreen(x, y), [x1, y1] = ov.toScreen(u, v);
  if (!(Math.hypot(x1 - x0, y1 - y0) > 0)) return null;
  // in 5 degree steps, so moving along a curve rebuilds the tag only now and then
  const deg = Math.round(((Math.atan2(y1 - y0, x1 - x0) * 180) / Math.PI + (way === 2 ? 180 : 0)) / 5) * 5;
  const arrow = wayArrow(deg, way === 3 || against, label);
  if (display.peek().trackColour === "direction") {
    // T-6135, T-6152: the arrow takes the colour the map draws this track in, pale too while its way is automatic
    const c = directionRgb(shadeColours(), u - x, v - y, way, set);
    arrow.style.color = `rgb(${c.map((v) => Math.round(v * 255)).join(", ")})`;
  }
  return arrow;
}

export function edgeRiders(w: WorldView, edge: number, on: LineInput[], fraction = 0.5): string[] {
  return riderRows(w, on, { edge, fraction }).rows;
}

/** The tag in the map: shown while the pointer is on track, moved and refilled on moves. */
export function startTrackHover(map: MlMap, ov: Overlay) {
  const box = map.getContainer();
  const tag = document.createElement("div");
  tag.className = "tool-tag demand-tag track-tag";
  tag.style.display = "none";
  box.appendChild(tag);
  let shown = false;
  let last = "";
  /** the pointer, CSS px in the map; null when it is not over the map's canvas */
  let at: [number, number] | null = null;

  const hide = () => {
    shown = false;
    tag.style.display = "none";
    setPointerNet(null);
  };
  /** The tag's lines at the pointer, or null where something above the track is, or a tool
   * without it is on (the stop editor and the trip tool). Lights what it names with the select
   * tool only: a build tool's ghost is what matters there (T-730). */
  const tipAt = (px: number, py: number): TipLine[] | null => {
    const t = tool.peek();
    if (ask.peek() || reachOn.peek() || travelOpen.peek()) return null;
    const gap = live.tools?.routeMarks?.hoverAt(px, py);
    if (gap) {
      setPointerNet(null);
      return gap;
    }
    if (t === "select") {
      if (live.nodeDrag?.dragging) return null;
      if (hoverAt(map, px, py)) return null; // a demand bubble above the network
      if (live.nodeDrag?.hit(px, py)) return null; // a node's drag handle
    } else if (!isBuildTool(t)) return null;
    if (t === "bus" && live.tools?.bus.onHandle) return null; // its own tag says what the point does (T-1514)
    if (t === "ferry" || t === "building") return null; // its own tag says what a click there does (T-2194, T-2218)
    const out: { hot?: Partial<Hot> } = {};
    const lines = trackTip(ov, px, py, map.getZoom(), out);
    setPointerNet(lines && t === "select" ? out.hot ?? null : null);
    return lines ?? hiddenRealmTip(map, px, py); // T-1151
  };
  const show = (lines: TipLine[], px: number, py: number) => {
    const key = lines.map((s) => (typeof s === "string" ? s : s.outerHTML)).join("\n");
    if (key !== last) {
      tagLines(tag, lines);
      last = key;
    }
    tag.style.display = "";
    // a build tool's own tag is below right of the pointer, so this one goes above; keep clear of selection/tool bars
    placeMapTag(tag, box, px, py, isBuildTool(tool.peek()), rect ?? undefined);
    shown = true;
  };
  const update = (move?: Event) => hoverOnly(() => {
    if (!at) return hide();
    const t = timed("hover.track", () => tipAt(at![0], at![1]));
    if (t) show(t, at[0], at[1]);
    else hide();
  }, move);

  // On the container, not MapLibre's events: capacity tags and handles are DOM targets above the
  // canvas that MapLibre does not hear, and they must hide the tag too.
  // the container's place on the page, read again only when it may have moved: reading it on each
  // move lays the page out again after the build tool's writes (T-1394)
  let rect: DOMRect | null = null;
  const stale = () => (rect = null);
  new ResizeObserver(stale).observe(box);
  addEventListener("resize", stale);
  addEventListener("scroll", stale, { capture: true, passive: true });
  box.addEventListener("mousemove", (e) => {
    const r = (rect ??= box.getBoundingClientRect());
    const px = e.clientX - r.left, py = e.clientY - r.top;
    if (restHolds(px, py)) return; // on the way to the resting hover's list (T-732)
    // anything but the bare map canvas (a capacity tag, a handle, a control) is above the track
    if (e.buttons || e.target !== map.getCanvas()) {
      at = null;
      return hide();
    }
    at = [px, py];
    update(e);
  });
  box.addEventListener("mousedown", () => hide());
  box.addEventListener("mouseleave", () => {
    if (hoverHeld()) return;
    at = null;
    hide();
  });
  box.addEventListener("wheel", () => hide(), { passive: true });
  map.on("movestart", hide);
  // What is drawn changed under a resting pointer: say what is there now. After the current task,
  // as the clock client sets the world before handing the renderer its network; once however many of these changed in it
  // (T-4284: a state sets several)
  let queued = false;
  const soon = () => {
    if (queued) return;
    queued = true;
    queueMicrotask(() => {
      queued = false;
      if (shown) update();
    });
  };
  effect(() => {
    world.value;
    demandView.value;
    linesCalculating.value;
    if (display.value.trackColour === "profit") stretchMoney.value;
    mapShade.value;
    purposeFilter.value;
    selection.value;
    tool.value;
    reachOn.value;
    travelOpen.value;
    ask.value;
    clock.minute.value; // trains move and crowds change under a resting pointer (T-194)
    tripsLanded.value;
    if (shown) soon();
  });
}
