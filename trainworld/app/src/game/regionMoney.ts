// T-531: money by region. A region is a zone (a city pack or a non-city zone), the place the
// Lines and Stations tabs list (`stationZone`, T-332). The clock worker keeps a ledger per region
// beside the network's; this module works out how each line's money (its rules: game/regionRules.ts) and each
// construction divides between regions, and reads the region ledgers back. "" holds whatever falls outside every
// zone, so the regions always add up to the network. Construction divides by the cost of the track newly built in
// each region (its stations go with it), new trains by the line the edit started.

import { computed } from "@preact/signals";
import { demandByDay, type DemandView } from "./demand";
import { stationZone } from "./listScope";
import { liveMoney, moneyState, moneyTerms, moneyWorld, type MoneyTerms } from "./money";
import { placeAt, zonesLoaded } from "./zones";
import { zoneCountry } from "./cities";
import { lineRunFactorOf } from "./income";
import { packToLngLat } from "./coords";
import { world } from "./world";
import type { TrackEdge, WorldView } from "./types";
import { ascendingBy, checkPatches, sameBuilt, worldDiff } from "./worldDiff";
import { add, busKmByRegion, edgeUpkeepAt, lineSharesFor, norm, upkeepFactorOver, upkeepSharesFor, type LineShares, type Shares } from "./regionRules";
import type { PaidFor } from "../workers/protocol";
import { newDay, newHour, type DayLedger, type HourLedger } from "../workers/saveFile";

export type { Shares };
export { busUpkeepHere, edgeUpkeepHere, nodeUpkeepHere, stationUpkeep, stationUpkeepOf } from "./regionRules";

let sharesMemo: { w: WorldView; m: MoneyTerms; zl: number; dv: WeakRef<DemandView> | null; out: LineShares } | null = null;
/** Each running line's split of its fares, its train rides (by where they board, T-565) and its
 * running cost between regions, by line number; redone only when the weekday's view, the network,
 * the fares or the zone boundaries change (T-1209). */
export const lineShares = computed<LineShares>(() => {
  const w = moneyWorld.value, m = moneyTerms.value;
  if (!w || !m) return new Map();
  const zl = zonesLoaded.value; // boundaries arriving re-place the stations
  const dv = demandByDay.value[0]?.view ?? null;
  const was = sharesMemo;
  if (was && was.w === w && was.m === m && was.zl === zl && dv === (was.dv && was.dv.deref())) return was.out;
  const got = lineSharesFor(w, m, dv);
  sharesMemo = { w, m, zl, dv: dv && new WeakRef(dv), out: got };
  return got;
});

/** T-2669: a running line's running cost over the world price list, by where its km are (its `run`
 * shares, `lineRunFactorOf`); the clock worker charges it the same. 1 before the line is placed. */
export const lineRunFactor = (num: number): number => lineRunFactorOf(world.value?.lineStats[String(num)]?.type, lineShares.value.get(num)?.run, zoneCountry);
/** T-7983: a line's share of the upkeep over the world price list, by where its km are: the track model splits each
 * piece's between its lines at world prices, so across a border this is near, not exact. */
export const lineUpkeepFactor = (num: number): number => upkeepFactorOver(lineShares.value.get(num)?.run ?? []);

export const edgeUpkeep = edgeUpkeepAt;

const sameShares = (a: Shares, b: Shares) => a.length === b.length && a.every(([k, v], i) => k === b[i][0] && v === b[i][1]);
let lastUpkeep: Shares = [];

/** `upkeepSharesFor` the world in hand; the last shares while they come out the same. */
export const upkeepShares = computed<Shares>(() => {
  const w = world.value, m = moneyTerms.value;
  if (!w || !m || m.upkeepTrackKm === undefined) return (lastUpkeep = []);
  zonesLoaded.value; // boundaries arriving re-place the edges and stations
  const next = upkeepSharesFor(w, m).shares;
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
type EdgeChange = readonly [TrackEdge | undefined, TrackEdge | undefined];
/** The track a change of pieces (each before and after) built, with how much of it is new. T-8415: a crossover laid on built
 * track cuts it, and a cut lays nothing: the metres built pieces lost come off those that appeared, by kind of track. */
function laidTrack(changes: EdgeChange[]): [TrackEdge, number][] {
  const lost = new Map<string, number>(), more = new Map<string, number>(), laid: TrackEdge[] = [];
  const kindOf = (e: TrackEdge) => (e.crossover ? "" : `${e.tracks} ${e.kind ?? 0} ${!!e.hsr} ${e.ordinary ?? 0}`);
  for (const [x, e] of changes) {
    if (x?.built) add(lost, kindOf(x), x.lengthM - (e?.built ? e.lengthM : 0));
    else if (e?.built) laid.push(e), add(more, kindOf(e), e.lengthM);
  }
  return laid.flatMap((e) => {
    const k = kindOf(e), m = more.get(k)!, left = k ? m - Math.max(0, lost.get(k) ?? 0) : m;
    return left > 1 ? [[e, left / m]] : []; // (under a metre: rounding)
  });
}

/** `chargeShares`; T-4284: the edges and stations built anew read off the worlds' diff (in id order, as a pass meets
 * them), the pass over every one only when `whole`, or for stations when their list is not in id order */
function chargeSharesOf(before: WorldView | null, after: WorldView, line: number | undefined, paid: PaidFor | undefined, whole: boolean): { build: Shares; trains: Shares } {
  line ??= paid?.line;
  const d = !whole && before ? worldDiff(before, after) : null;
  const cost = new Map<string, number>();
  const changes = new Map<number, EdgeChange>(d?.edges);
  if (!d) {
    for (const x of before?.edges ?? []) changes.set(x.id, [x, undefined]);
    for (const e of after.edges) changes.set(e.id, [changes.get(e.id)?.[0], e]);
  }
  for (const [e, part] of laidTrack([...changes].sort((p, q) => p[0] - q[0]).map((p) => p[1]))) {
    const a = after.nodes.get(e.a), b = after.nodes.get(e.b);
    if (a && b) add(cost, placeAt((a.lng + b.lng) / 2, (a.lat + b.lat) / 2) ?? "", e.cost * part);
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
