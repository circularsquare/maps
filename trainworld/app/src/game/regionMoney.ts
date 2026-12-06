// T-531: money by region. A region is a zone (a city pack or a non-city zone), the place the
// Lines and Stations tabs list (`stationZone`, T-332). The clock worker keeps a ledger per region
// beside the network's; this module works out how each line's money (its rules: game/regionRules.ts) and each
// construction divides between regions, and reads the region ledgers back. "" holds whatever falls outside every
// zone, so the regions always add up to the network. Construction divides by the cost of the track newly built in
// each region (its stations go with it), new trains by the line the edit started.

import { computed } from "@preact/signals";
import { mainDemandByDay, type DemandView } from "./demand";
import { stationZone } from "./listScope";
import { busUpkeepDay, liveMoney, moneyState, moneyTerms, moneyWorld, type MoneyTerms } from "./money";
import { placeAt, zonesLoaded } from "./zones";
import { zoneCountry } from "./cities";
import { runFactorOf } from "./income";
import { packToLngLat } from "./coords";
import { blendLevels, TRACK_SPECS, TRAM_STOP_UPKEEP } from "./trackKinds";
import { world } from "./world";
import { builtShare } from "./oneTrack";
import type { WorldView } from "./types";
import { ascendingBy, checkPatches, sameBuilt, worldDiff } from "./worldDiff";
import { add, busKmByRegion, lineSharesFor, midZone, norm, type LineShares, type Shares } from "./regionRules";
import type { MoneyState, PaidFor } from "../workers/protocol";
import { newDay, newHour, type DayLedger, type HourLedger } from "../workers/saveFile";

export type { Shares };

let sharesMemo: { w: WorldView; m: MoneyTerms; zl: number; dv: DemandView | null; out: LineShares } | null = null;
/** Each running line's split of its fares, its train rides (by where they board, T-565) and its
 * running cost between regions, by line number; redone only when the weekday's view, the network,
 * the fares or the zone boundaries change (T-1209). */
export const lineShares = computed<LineShares>(() => {
  const w = moneyWorld.value, m = moneyTerms.value;
  if (!w || !m) return new Map();
  const zl = zonesLoaded.value; // boundaries arriving re-place the stations
  const dv = mainDemandByDay.value[0]?.view ?? null;
  const was = sharesMemo;
  if (was && was.w === w && was.m === m && was.zl === zl && was.dv === dv) return was.out;
  const got = lineSharesFor(w, m, dv);
  sharesMemo = { w, m, zl, dv, out: got };
  return got;
});

/** T-2669: a running line's running cost over the world price list, by where its km are (its `run`
 * shares, `runFactorOf`); the clock worker charges it the same. 1 before the line is placed. */
export const lineRunFactor = (num: number): number => runFactorOf(lineShares.value.get(num)?.run, zoneCountry);

/** T-867: a constructed edge's upkeep a game day, US$ (0 for blueprint; T-4085: its tracks still in the
 * blueprint, `plannedSlots`, left out). */
export function edgeUpkeep(e: { built: boolean; tracks: number; ways?: number[]; plannedSlots?: number[]; hsr?: boolean; kind?: number; lengthM: number; levelMin: number; levelMax: number }, m: Pick<MoneyState, "upkeepTrackKm" | "upkeepViaductKm" | "upkeepCutKm" | "upkeepBoredKm" | "upkeepSingle" | "upkeepHsr" | "economy">): number {
  if (!e.built) return 0;
  // T-1931: the dearest structure the edge touches, as the track model counts it (`cost::upkeep_km_along`); T-4754: a height
  // between two levels pays the two either side blended. The rate only falls toward the ground and rises away from it, so the
  // dearest height is one of the edge's two ends.
  const at = (l: number) => blendLevels(l, (w) => w <= -2 ? m.upkeepBoredKm : w === -1 ? m.upkeepCutKm : w > 0 ? m.upkeepViaductKm : m.upkeepTrackKm);
  const rate = Math.max(at(e.levelMin), at(e.levelMax), m.upkeepTrackKm);
  return (e.lengthM / 1000) * rate * builtShare(e.tracks, e.ways, e.plannedSlots, m.upkeepSingle) * (e.hsr ? m.upkeepHsr : e.kind ? TRACK_SPECS[e.kind === 4 ? "busway" : e.kind === 2 ? "streetTram" : "tram"].upkeep : 1) * m.economy;
}
/** T-867: a constructed station's upkeep a game day, US$; T-2619: dearer below ground, as the
 * track model counts it (`cost::station_upkeep`). */
/** a station's upkeep a day: a tram stop's is its own figure (T-2926), and a BRT station's the same (T-3378, sim
 * `UPKEEP_BRT_STATION`), without what is bought on it */
export const stationUpkeepOf = (m: Pick<MoneyState, "upkeepStation" | "upkeepStationUnder" | "upkeepOnePlatform" | "economy">, s: { level: number; tram?: boolean; brt?: boolean; onePlatform?: boolean }) =>
  s.tram || s.brt ? TRAM_STOP_UPKEEP * m.economy : stationUpkeep(m, s.level) * (s.onePlatform ? m.upkeepOnePlatform : 1);
/** T-3922: a station's or port's whole upkeep a day, US$, what is bought on it included (as the track model's
 * `upkeep_shares` counts it) */
export const nodeUpkeepOf = (m: Pick<MoneyState, "upkeepStation" | "upkeepStationUnder" | "upkeepOnePlatform" | "upkeepPort" | "economy">, s: { level: number; tram?: boolean; brt?: boolean; onePlatform?: boolean; port?: unknown; upgradeUpkeep?: number }) =>
  (s.port ? (m.upkeepPort ?? 0) * m.economy : stationUpkeepOf(m, s)) + (s.upgradeUpkeep ?? 0);
export const stationUpkeep = (m: Pick<MoneyState, "upkeepStation" | "upkeepStationUnder" | "economy">, level: number) =>
  blendLevels(level, (w) => (w < 0 ? m.upkeepStationUnder : m.upkeepStation)) * m.economy;

const sameShares = (a: Shares, b: Shares) => a.length === b.length && a.every(([k, v], i) => k === b[i][0] && v === b[i][1]);
let lastUpkeep: Shares = [];

/** T-867: how the network's upkeep divides between regions: each constructed edge by its midpoint,
 * each constructed station by its own region. The last shares while they come out the same. */
export const upkeepShares = computed<Shares>(() => {
  const w = world.value, m = moneyTerms.value;
  if (!w || !m || m.upkeepTrackKm === undefined) return (lastUpkeep = []);
  zonesLoaded.value; // boundaries arriving re-place the edges and stations
  const out = new Map<string, number>();
  for (const e of w.edges) {
    const u = edgeUpkeep(e, m);
    const a = u > 0 && w.nodes.get(e.a), b = u > 0 && w.nodes.get(e.b);
    if (a && b) add(out, midZone(e.id, (a.lng + b.lng) / 2, (a.lat + b.lat) / 2), u);
  }
  for (const s of w.save.stations) if (s.built) add(out, stationZone(s) ?? "", nodeUpkeepOf(m, s));
  for (const l of w.save.lines) {
    if (!w.lineStats[l.id]?.bus?.built || w.lineStats[l.id]?.bus?.ferry) continue; // T-2194: a ferry route has no upkeep
    // T-3907: a BRT route's upkeep spread over its road as an average a km
    const b = w.lineStats[l.id]!.bus!, perKm = b.roadM > 0 ? busUpkeepDay(m, b) / (b.roadM / 1000) : 0;
    for (const [z, km] of busKmByRegion(w, l.id)) add(out, z, km * perKm * m.economy);
  }
  const next = norm(out);
  if (!sameShares(next, lastUpkeep)) lastUpkeep = next;
  return lastUpkeep;
});

/** How the last paid edit's charge divides: construction by the cost of the track it built in each
 * region (a station alone by its own region), new trains by `line`'s route km, else as construction. */
export function chargeShares(before: WorldView | null, after: WorldView, line?: number, paid?: PaidFor): { build: Shares; trains: Shares } {
  const out = chargeSharesOf(before, after, line, paid, false);
  if (checkPatches() && before && !sameBuilt(out, chargeSharesOf(before, after, line, paid, true))) console.error("T-4284 check: an edit's charge shares from what it changed differ from a whole pass");
  return out;
}
/** `chargeShares`; T-4284: the edges and stations built anew read off the worlds' diff (in id order, as a pass meets
 * them), the pass over every one only when `whole` or their lists are not in id order */
function chargeSharesOf(before: WorldView | null, after: WorldView, line: number | undefined, paid: PaidFor | undefined, whole: boolean): { build: Shares; trains: Shares } {
  line ??= paid?.line;
  const d = !whole && before ? worldDiff(before, after) : null;
  const cost = new Map<string, number>();
  const builtEdge = (e: WorldView["edges"][number]) => {
    const a = after.nodes.get(e.a), b = after.nodes.get(e.b);
    if (a && b) add(cost, placeAt((a.lng + b.lng) / 2, (a.lat + b.lat) / 2) ?? "", e.cost);
  };
  if (d && ascendingBy(after.edges, (e) => e.id)) {
    for (const id of [...d.edges.keys()].sort((a, b) => a - b)) { const [x, e] = d.edges.get(id)!; if (e?.built && !x?.built) builtEdge(e); }
  } else {
    const was = new Map(before?.edges.map((e) => [e.id, e.built]) ?? []);
    for (const e of after.edges) if (e.built && !was.get(e.id)) builtEdge(e);
  }
  const ms = moneyState.peek(), perKm = (ms?.busRouteKm ?? 0) * 1e6, brtKm = (ms?.brtRouteKm ?? 0) * 1e6;
  for (const l of after.save.lines) {
    const now = after.lineStats[l.id]?.bus, was = before?.lineStats[l.id]?.bus;
    if (!now?.built || now.ferry) continue;
    // T-3907: a constructed line switched to BRT pays its lanes in town, spread over its road; T-3378: those no
    // other BRT line has
    const town = now.roadM > 0 ? Math.min(1, now.newM / now.roadM) : 0;
    const price = (was?.built ? 0 : perKm) + (now.brt && !(was?.built && was.brt) ? brtKm * town : 0);
    if (price > 0) for (const [z, km] of busKmByRegion(after, l.id)) add(cost, z, km * price);
  }
  if (!cost.size && d && ascendingBy(after.save.stations, (s) => s.num)) {
    for (const id of [...d.stations.keys()].sort((a, b) => Number(a) - Number(b))) { const [x, s] = d.stations.get(id)!; if (s?.built && !x?.built) add(cost, stationZone(s) ?? "", 1); }
  } else if (!cost.size) {
    const built = new Set(before?.save.stations.filter((s) => s.built).map((s) => s.id) ?? []);
    for (const s of after.save.stations) if (s.built && !built.has(s.id)) add(cost, stationZone(s) ?? "", 1);
  }
  // T-2218: a station building added or reshaped, by its outline's middle
  if (!cost.size) {
    const was = new Map(before?.save.buildings?.map((b) => [b.id, b.corners.join()]) ?? []);
    for (const b of after.save.buildings ?? []) {
      if (was.get(b.id) === b.corners.join()) continue;
      const n = b.corners.length / 2;
      let x = 0, y = 0;
      for (let i = 0; i < n; i++) x += b.corners[2 * i] / n, y += b.corners[2 * i + 1] / n;
      add(cost, placeAt(...packToLngLat(x, y)) ?? "", 1);
    }
  }
  // T-3844: an upgrade or a changed piece builds nothing new: the edit's answer names the stations and pieces
  if (!cost.size && paid) {
    const num = new Map(after.save.stations.map((s) => [s.num, s]));
    for (const n of paid.nodes ?? []) {
      const s = num.get(n), p = after.nodes.get(n);
      const z = s ? stationZone(s) : p ? placeAt(p.lng, p.lat) : undefined;
      if (z !== undefined) add(cost, z ?? "", 1);
    }
    for (const id of paid.edges ?? []) {
      const e = after.edges.find((x) => x.id === id), a = e && after.nodes.get(e.a), b = e && after.nodes.get(e.b);
      if (a && b) add(cost, placeAt((a.lng + b.lng) / 2, (a.lat + b.lat) / 2) ?? "", 1);
    }
  }
  const build = norm(cost);
  const runShares = line !== undefined ? lineShares.peek().get(line)?.run : undefined;
  return { build, trains: runShares?.length ? runShares : build };
}

/** A region's ledger as the Money tab reads it, with today and this hour as they move; null for the
 * network's. A region with nothing in it has empty lists. */
export function regionLedger(zone: string | null): { ledger: DayLedger[]; hours: HourLedger[]; today: DayLedger | null; hour: HourLedger | null } {
  const m = moneyState.value, live = liveMoney.value;
  if (zone === null || !m) return { ledger: m?.ledger ?? [], hours: m?.hours ?? [], today: live.today, hour: live.hour };
  const r = m.regions?.[zone], l = live.regions?.[zone];
  const day = live.today?.day ?? m.ledger.at(-1)?.day, hour = live.hour?.hour ?? m.hours.at(-1)?.hour;
  const lastDay = r?.ledger.at(-1), lastHour = r?.hours.at(-1);
  return {
    ledger: r?.ledger ?? [], hours: r?.hours ?? [],
    today: l?.today ?? (lastDay?.day === day ? lastDay! : day !== undefined ? newDay(day) : null),
    hour: l?.hour ?? (lastHour?.hour === hour ? lastHour! : hour !== undefined ? newHour(hour) : null),
  };
}
