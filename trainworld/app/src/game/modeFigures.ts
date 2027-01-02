import { t, tCountry, tNumber, type MessageKey } from "../i18n";
import { vehicleRoom } from "./boarding";
import { BOATS, type Boat } from "./boats";
import type { BusSize } from "./buses";
import { breakEvenLoad, lineFareMul, railFareOf, type FareNode } from "./fareCurve";
import { busFleet, fleetStock, trainFleet } from "./fleets";
import { boatsText, busesText, distUnit, exact, forecast, millions, millionsRange, perDistance, price, shortLength, smallMoney, speedParts, trackRate, unitMetres, unitShort, wearRate } from "./format";
import { lineRunFactorOf } from "./income";
import { LINE_TYPES, MODE_BY_ID, type LineTypeSpec } from "./modes";
import type { MoneyState } from "./money";
import { riderRate } from "./moneyRules";
import { nodeUpkeepOf, upkeepRateAt } from "./regionRules";
import { unitPrice } from "../ui/trackPrice";
import { flatRate, TRACK_TYPES, type TrackSpec } from "./trackKinds";
import { BUS_FIGURES, BUS_TYPES, PLATFORM_M, STOP_SPACING, TRACK_SPECS, TRAIN_TYPES } from "./trackSpecs";
import { LINE_TYPE_OF, modeOfLineType, type TrainType } from "./trainTypes";

const CARS = 10;
/** The trip lengths the break-even load is given for, in the shown unit. */
const BREAK_EVEN_TRIPS = { km: [10, 100], mi: [6, 60] } as const;
/** A load above this is shaded as bad, however the other modes compare. */
const LOAD_TOO_HIGH = 1.5;
const BUSES_SHOWN = [
  { name: "transitModes.bus", size: 0, route: "bus", runs: "modesSheet.streets" },
  { name: "modesSheet.articulated", size: 1, route: "bus", runs: "modesSheet.streets" },
  { name: "modesSheet.doubleDecker", size: 2, route: "doubleDecker", runs: "modesSheet.streets" },
  { name: "busInspector.brt", size: 0, route: "brt", runs: "modesSheet.lanes" },
  { name: "modesSheet.busway", size: 0, route: "busway", runs: "toolBar.busway" },
] as const satisfies readonly { name: MessageKey; size: BusSize; route: Exclude<keyof typeof BUS_FIGURES, "turnaroundS">; runs: MessageKey }[];

type Cell = { text?: string; value?: number; rankText?: string; icon?: "train" | "person"; levels?: number[]; lowest?: number; shade?: string; tip?: string; bad?: boolean };
type Column = {
  title?: string; label?: string; sub?: string; level?: number; tip?: string; country?: boolean; left?: boolean;
  group?: string; groupTip?: string; better?: "high" | "low";
  read: (row: Row) => Cell;
};

const upkeepLevel = (track?: TrackSpec) => Math.max(0, track?.lowestLevel ?? 0);

function trainRow(m: MoneyState, line: LineTypeSpec, type: TrainType) {
  const s = TRAIN_TYPES[type], mode = MODE_BY_ID[modeOfLineType(line.id)];
  const ferry = mode.id === "ferry", tram = mode.id === "tram";
  const boat = BOATS.findIndex(b => b === s) as Boat;
  const track = Object.values(TRACK_TYPES).find(row => row.mode === mode.id)?.kind;
  const station = { level: upkeepLevel(track), kind: track?.id, tram: tram || undefined, port: ferry } as const;
  const n = Math.min(CARS, s.maxCars);
  const runs = ferry ? t("modesSheet.water") : tram ? t("modesSheet.tram") : mode.id === "train" ? t("modesSheet.regular")
    : mode.id === "hsr" ? t("modesSheet.fast") : t("trackInspector.name", { kind: track!.name });
  const name = ferry ? (["moneyTab.ferrySmall", "moneyTab.ferry", "moneyTab.ferryLarge"] as const)[boat] : line.name;
  return {
    mode, line, name, runs, type, track, tram, cars: n, room: vehicleRoom({ type, cars: 1 }),
    top: [s.topKmh], accel: s.accel, dwell: s.dwellS, adds: s.stopAddsS, turn: s.turnaroundS,
    averages: [s.averageKmh], hourly: s.perHour,
    longest: ferry ? boatsText(1) : mode.id === "cable" ? t("schedule.vehicles", { vehicle: "cabin", count: s.maxCars }) : t(tram ? "modesSheet.sections" : "inspector.cars", { count: s.maxCars }),
    routeM: 0, station: track, stationM: m.portPrice, vehicle: fleetStock(m, trainFleet(type)).price,
    running: s.runTrainKm + n * s.runCarKm, runFixed: s.runFixed,routeRate: 0, wear: wearRate(type, m),
    stationRate: nodeUpkeepOf(m, station), rider: riderRate(m, station, false),
    fare: lineFareMul({ id: "", railFare: railFareOf(type), ferry, boat }, m.fares),
  };
}

function busRow(m: MoneyState, line: LineTypeSpec, { name, size, route, runs }: typeof BUSES_SHOWN[number]) {
  const s = BUS_FIGURES[route], brt = route === "brt" || route === "busway";
  return {
    mode: MODE_BY_ID.bus, line, name, runs: t(runs), type: undefined, track: route === "busway" ? TRACK_SPECS.busway : undefined,
    tram: false, cars: 1, room: vehicleRoom({ type: undefined, bus: { size }, cars: 1 }),
    top: s.topKmh, accel: null, dwell: s.dwellS, adds: s.stopAddsS, turn: BUS_FIGURES.turnaroundS,
    averages: s.averageKmh, hourly: null, longest: busesText(1),
    routeM: m.busRouteKm + (brt ? m.brtRouteKm : 0), station: brt ? TRACK_SPECS.busway : undefined, stationM: 0,
    vehicle: fleetStock(m, busFleet(size)).price, running: BUS_TYPES[size].runKm,
    runFixed: 0, routeRate: brt ? m.upkeepBrtKm : m.upkeepBusKm, wear: "",
    stationRate: brt ? nodeUpkeepOf(m, { level: 0, brt }) : 0, rider: riderRate(m, { brt: brt || undefined }, true),
    fare: lineFareMul({ id: "", bus: true, brt }, m.fares),
  };
}

type Row = ReturnType<typeof trainRow | typeof busRow>;
const text = (text: string): Cell => ({ text });
const number = (value: number, text = exact(value), rankText = text): Cell => ({ value, text, rankText });
function speed(values: readonly number[]) {
  const parts = values.map(v => speedParts(v)[0]);
  return number(values[0], parts.join("-"), parts[0]);
}
const cost = (v: number) => number(v, v ? millions(v) : t("modesSheet.free"));

function construction(r: Row, station: boolean, level: number, index: number): Cell {
  if (r.track ? level < r.track.lowestLevel : level !== 0) return {};
  if (station && r.station) {
    const length = r.station.platform[1];
    const tip = length < PLATFORM_M ? t("modesSheet.platform", { length: shortLength(length) }) : undefined;
    return { ...cost(r.station.stationM[index]!), tip };
  }
  if (!r.track) return cost(station ? r.stationM : perDistance(r.routeM));
  const hi = unitPrice(level, r.track);
  if (!r.tram || level !== 0) return cost(hi);
  const lo = unitPrice(level, TRACK_SPECS.streetTram);
  return number(lo, millionsRange(lo, hi), millions(lo));
}

function trackUpkeep(r: Row, m: MoneyState): Cell {
  const level = upkeepLevel(r.track);
  const rate = (s: TrackSpec) => flatRate(s, upkeepRateAt({ levelMin: level, levelMax: level }, m).rate);
  const hi = r.track ? rate(r.track) : r.routeRate;
  const lo = r.tram ? rate(TRACK_SPECS.streetTram) : hi;
  const flat = lo ? trackRate(lo, m) : t("modesSheet.free");
  const range = r.tram ? flat + "-" + trackRate(hi, m) : flat;
  return { ...number(lo, r.wear ? range + " + " + r.wear : range, flat), icon: r.wear ? "train" : undefined };
}

function stationUpkeep(r: Row): Cell {
  const flat = r.stationRate ? smallMoney(r.stationRate) : t("modesSheet.free");
  return { ...number(r.stationRate, r.rider ? flat + " + " + smallMoney(r.rider) : flat, flat), icon: r.rider ? "person" : undefined };
}

function shades(cells: Cell[], better: Column["better"]) {
  // Sort numerically but tie on the formatted figure, including rounding in the selected units.
  const ranked = cells.filter(c => c.value !== undefined).sort((a, b) => a.value! - b.value!);
  const values = [...new Set(ranked.map(c => c.rankText))];
  const tint = (score: number) => `color-mix(in srgb, var(--mode-${score > 0 ? "best" : "worst"}) ${38 * Math.abs(score)}%, var(--bg))`;
  if (better && values.length > 1) for (const c of ranked) c.shade = tint((2 * values.indexOf(c.rankText) / (values.length - 1) - 1) * (better === "high" ? 1 : -1));
  for (const c of cells) if (c.bad) c.shade = tint(-1);
}

/** `at`: the country whose prices are shown and the fare curve as charged there. */
export function modeFigures(game: MoneyState, at: { country: string | undefined; nodes: FareNode[] }) {
  // upkeep is shown as fares and running costs are, before the economy's multiple
  const m = { ...game, economy: 1 };
  const types = Object.keys(TRAIN_TYPES) as TrainType[];
  const rows = LINE_TYPES.flatMap<Row>(line => line.id === "bus" ? BUSES_SHOWN.map(b => busRow(m, line, b))
    : types.filter(type => LINE_TYPE_OF[type] === line.id).map(type => trainRow(m, line, type)));
  const unit = distUnit(), system = unitShort(), velocity = speedParts(0)[1], each = t("modesSheet.eachWay");
  const build = (station: boolean): Column[] => [0, 1, -1].map((level, i) => ({
    group: station ? t("toolBar.station") : t("modesSheet.trackPrice", { unit }),
    groupTip: station ? t("modesSheet.stationTip", { length: shortLength(PLATFORM_M) }) : t("toolBar.doubleTrack"),
    level, better: "low", read: r => construction(r, station, level, i),
  }));
  const trip = (d: number) => tNumber(d) + " " + system;
  const breakEven: Column[] = BREAK_EVEN_TRIPS[system].map(d => ({
    group: t("modesSheet.breakEven"), groupTip: t("modesSheet.breakEvenTip", { cc: at.country || "none", country: at.country ? tCountry(at.country) : "", distance: trip(BREAK_EVEN_TRIPS[system][1]) }), better: "low",
    title: t("modesSheet.trips", { distance: trip(d) }),
    read: r => {
      const running = r.running * lineRunFactorOf(r.type, [[at.country ?? "", 1]], c => c);
      const load = breakEvenLoad(at.nodes, r.fare, d * unitMetres() / 1000, running, r.cars * r.room.rated);
      if (load === null) return text("–");
      return { ...number(load, tNumber(load, { style: "percent", maximumFractionDigits: 0 })), bad: load > LOAD_TOO_HIGH };
    },
  }));
  function table(title: string, columns: Column[]) {
    const data = columns.map(col => {
      const cells = rows.map(col.read);
      shades(cells, col.better);
      return cells;
    });
    return { title, columns, rows: rows.map((row, i) => ({ ...row, cells: data.map(column => column[i]) })) };
  }
  return [
    table(t("modesSheet.speed"), [
      { title: t("lineInspector.topSpeed"), tip: t("modesSheet.speedTip"), sub: velocity, better: "high", read: r => speed(r.top) },
      { title: t("modesSheet.accel"), sub: "m/s²", better: "high", read: r => r.accel === null ? {} : number(r.accel, tNumber(r.accel)) },
      { title: t("modesSheet.dwell"), sub: "s", better: "low", read: r => number(r.dwell) },
      { title: t("modesSheet.adds"), sub: "s", tip: t("modesSheet.addsTip"), better: "low", read: r => number(r.adds) },
      { title: t("capacityKinds.terminusName"), sub: t("schedule.minUnit"), read: r => text(tNumber(r.turn / 60)) },
      ...STOP_SPACING[system].map((d, i): Column => ({
        group: t("modesSheet.average"), title: tNumber(d) + " " + system, sub: velocity, better: "high",
        read: r => speed(r.averages.map(a => a[system][i])),
      })),
      { title: t("modesSheet.riders"), sub: "/ " + t("modesSheet.crush"), better: "high", read: r => number(r.room.rated, exact(r.room.rated) + " / " + exact(r.room.crush), exact(r.room.rated)) },
      { title: t("modesSheet.longest"), left: true, read: r => text(r.longest) },
      { title: t("modesSheet.tph"), label: t("modesSheet.trainsHour"), sub: each, tip: t("modesSheet.trainsHour") + "\n" + t("modesSheet.trainsTip"), read: r => r.hourly === null ? {} : number(r.hourly) },
      { group: t("modesSheet.cars", { count: CARS }), title: t("modesSheet.ridersHour"), sub: each, better: "high", read: r => {
        if (r.hourly === null) return {};
        const v = r.hourly * r.room.rated * r.cars;
        return number(v, forecast(v));
      } },
    ]),
    table(t("modesSheet.cost"), [
      ...build(false), ...build(true),
      { title: t("modesSheet.vehicle"), tip: t("modesSheet.vehicleTip"), better: "low", read: r => cost(r.vehicle) },
      { title: t("modesSheet.running"), sub: t("modesSheet.perRiders", { unit }), country: true, better: "low", read: r => {
        const rate = perDistance(r.running * 100 / (r.cars * r.room.rated));
        return { ...number(rate, price(rate)), tip: r.runFixed > 0 ? t("modesSheet.halfScales") : undefined };
      } },
      { title: t("modesSheet.trackUpkeep"), sub: t("modesSheet.perDistanceDay", { unit }), country: true, better: "low", read: r => trackUpkeep(r, m) },
      { title: t("modesSheet.stationUpkeep"), sub: t("days.perDay"), country: true, better: "low", read: stationUpkeep },
      { title: t("moneyTab.fare"), country: true, read: r => text(tNumber(r.fare) + "x") },
      ...breakEven,
    ]),
    table(t("toolBar.track"), [
      { title: t("modesSheet.grade"), better: "high", read: r => r.track ? number(r.track.grade, tNumber(r.track.grade, { style: "percent", maximumFractionDigits: 1 })) : {} },
      { title: t("modesSheet.curve"), better: "low", read: r => r.track ? number(r.track.minRadius, shortLength(r.track.minRadius)) : {} },
      { title: t("modesSheet.levels"), left: true, read: r => ({ levels: r.track ? [-1, 0, 1] : [0], lowest: r.track?.lowestLevel }) },
      { title: t("modesSheet.runs"), left: true, read: r => text(r.runs) },
    ]),
  ];
}
