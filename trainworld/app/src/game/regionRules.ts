// T-531: how each line's money divides between regions, the rules (game/regionMoney.ts reads them for the page), with no
// signal (T-5494), so a worker can load them. Splits (docs/track-and-service.md 6.4): a line's fares by where its riders
// board (the base fare) and ride (the per-km part, each stretch between two stops half to each stop's region); its
// running cost by its route km the same way.

import type { DemandView, LineDemand } from "./demand";
import { baseTrips, lineGeo, scalesOf, SNAP_CHECK, type LineGeo, type MoneyTerms } from "./moneyRules";
import { placeAt, stationZone, zonesIn } from "./zonePlace";
import { groundDist } from "./coords";
import { lineFareMul } from "./fareCurve";
import { boatOf } from "./boats";
import { lineFares } from "./fareInEffect";
import { stopsById } from "./stops";
import type { LineInput, LineStats, StationInput, WorldView } from "./types";
import { checkPatches, freshly, perLineOf, sameBuilt, type PerLine } from "./worldDiff";

/** [region, share] pairs adding up to 1 ("" outside every zone). */
export type Shares = [string, number][];

export function norm(m: Map<string, number>): Shares {
  let t = 0;
  for (const v of m.values()) t += v;
  return t > 0 ? [...m].filter(([, v]) => v > 0).map(([k, v]) => [k, v / t]) : [];
}
export const add =(m: Map<string, number>, k: string, v: number) => m.set(k, (m.get(k) ?? 0) + v);

export type LineShares = Map<number, { fare: Shares; ride: Shares; run: Shares }>;
type Parts = { run: Shares; ride: Shares; byPaid: Shares | null; pkm: Shares; perKm: number; lfBase: number };
/** T-4284: a running line's parts and its split at the base share it was made with, per demand view; null: not running */
type SharesLine = { parts: Parts; based: number; split: { fare: Shares; ride: Shares; run: Shares } };
const sharesLinesBy = new Map<unknown, PerLine<SharesLine | null>>();

/** Each running line's split of its fares, its train rides (by where they board, T-565) and its running cost between
 * regions, by line number, on the weekday's figures `dv`. */
export function lineSharesFor(w: WorldView, m: MoneyTerms, dv: DemandView | null): LineShares {
  const out: LineShares = new Map();
  const baseOf = baseTrips(w, dv, m.fares, 0);
  // T-4284: each line's parts kept from the world last read and its own figures, its split while its part of the base
  // fares (moved by any line's edit) is the same
  const kept = perLineOf(sharesLinesBy, 0);
  kept.start(w, [m.fares, zonesIn()]);
  for (const l of w.save.lines) {
    const dm = dv?.lines.get(l.id);
    let e = kept.kept(l.id, dm);
    if (e === undefined) e = kept.put(l.id, sharesLine(w, l, dv, m), dm);
    if (!e) continue;
    const based = baseOf.get(l.id) ?? 0;
    if (e.based !== based) { const got = { parts: e.parts, based, split: shareWith(e.parts, based) }; kept.put(l.id, got, dm); e = got; }
    out.set(l.num, e.split);
  }
  kept.end();
  if (checkPatches()) freshly(() => {
    const whole: LineShares = new Map(), base = baseTrips(w, dv, m.fares, 0), byId = stopsById(w);
    for (const l of w.save.lines) { const st = w.lineStats[l.id]; if (st && st.status === "running" && l.stops.length >= 2) whole.set(l.num, shareWith(shareParts(l, st, lineGeo(w, l, byId), dv?.lines.get(l.id), m, byId), base.get(l.id) ?? 0)); }
    if (!sameBuilt(out, whole, SNAP_CHECK)) console.error("T-4150 check: the region shares kept per line differ from a whole build");
  });
  return out;
}
function sharesLine(w: WorldView, l: LineInput, dv: DemandView | null, m: MoneyTerms): SharesLine | null {
  const st = w.lineStats[l.id], n = l.stops.length;
  if (!st || st.status !== "running" || n < 2) return null;
  const byId = stopsById(w), parts = shareParts(l, st, lineGeo(w, l, byId), dv?.lines.get(l.id), m, byId);
  return { parts, based: NaN, split: shareWith(parts, NaN) };
}

/** A line's split from its parts and its part of the network's base fares. */
function shareWith(p: Parts, based: number): { fare: Shares; ride: Shares; run: Shares } {
  let fare = p.run;
  if (p.byPaid) {
    const base = p.lfBase * based;
    if (base + p.perKm > 0) {
      const mix = new Map<string, number>();
      for (const [k, v] of p.byPaid) add(mix, k, v * base);
      for (const [k, v] of p.pkm) add(mix, k, v * p.perKm);
      fare = norm(mix);
    }
  }
  return { fare, ride: p.ride, run: p.run };
}

/** One running line's split of its rides and its running cost, and what its split of its fares is made of. */
function shareParts(l: LineInput, st: LineStats, g: LineGeo, dm: LineDemand | undefined, m: MoneyTerms, byId: Map<string, StationInput>): Parts {
  const n = l.stops.length, z = g.zones;
  const s0 = st.stopS[0] ?? [];
  const km = new Map<string, number>();
  for (let k = 0; k + 1 < n; k++) {
    const d = Math.max(0, ((s0[k + 1] ?? 0) - (s0[k] ?? 0)) / 1000);
    add(km, z[k], d / 2);
    add(km, z[k + 1], d / 2);
  }
  const run = norm(km);
  // run 0's segments run stop k to k + 1, run 1's the stops in reverse (LineDemand.loads)
  let ride = run;
  if (dm && st.stopS[1]?.length === n) {
    const ends: [string, string, number][] = [];
    for (let r = 0; r < 2; r++) {
      const s = st.stopS[r], zz = r === 0 ? z : [...z].reverse();
      for (let k = 0; k + 1 < n; k++) ends.push([zz[k], zz[k + 1], Math.abs(s[k + 1] - s[k]) / 1000]);
    }
    // T-1277: a stretch pays its starting stop's fare scale, the base its boarding stop's
    const lf = lineFares(dm, m.fares); // T-2266: its riders pay the fares they were solved with
    const { sc, from } = scalesOf(g, l, byId, lf);
    const pkm = new Map<string, number>(), board = new Map<string, number>(), paid = new Map<string, number>();
    let pkmAll = 0;
    for (const per of dm.loads) {
      if (per.length !== ends.length) continue;
      ends.forEach(([a, b, d], k) => { const v = per[k] * d * from[k]; add(pkm, a, v / 2); add(pkm, b, v / 2); pkmAll += v; });
    }
    dm.boardings.forEach((v, k) => { add(board, z[k] ?? "", v); add(paid, z[k] ?? "", v * (sc[k] ?? 1)); });
    const byBoarding = norm(board), byPaid = norm(paid);
    if (byBoarding.length) ride = byBoarding;
    // a bent curve's extra goes with the per-km part, as it is counted on the km ridden (T-1516)
    const fx = dm.fareX?.reduce((a, b) => a + b, 0) ?? 0;
    // T-1626, T-2195: a high-speed or ferry line's rate times its multiplier, T-3567 its own (its extra came so from demand)
    const mul = lineFareMul({ id: l.id, fast: st.fast, ferry: !!st.bus?.ferry, boat: boatOf(st.bus), bus: !!st.bus && !st.bus.ferry, brt: !!st.bus?.brt }, lf);
    return { run, ride, byPaid, pkm: norm(pkm), perKm: Math.max(0, mul * lf.perKm * pkmAll + fx), lfBase: lf.base };
  }
  return { run, ride, byPaid: null, pkm: [], perKm: 0, lfBase: 0 };
}
/** T-1502: a bus route's road km by region, each piece of the route's own points (about 200 m of it) to the region
 * at its middle, the drawn ground distances scaled to the road length; a route with no points keeps T-1464's
 * chords, each stretch between two stops half to each stop's region. */
export function busKmByRegion(w: WorldView, line: string): Map<string, number> {
  const bus = w.lineStats[line]?.bus, out = new Map<string, number>();
  if (!bus) return out;
  const r = bus.route, ll = bus.routeLL;
  if (r?.length >= 4 && ll?.length === r.length) {
    let ground = 0;
    for (let k = 0; k + 3 < r.length; k += 2) ground += groundDist(r[k], r[k + 1], r[k + 2], r[k + 3]);
    if (ground > 0) {
      const scale = bus.roadM / 1000 / ground, piece = 200;
      let from = 0, acc = 0;
      for (let k = 0; k + 3 < r.length; k += 2) {
        acc += groundDist(r[k], r[k + 1], r[k + 2], r[k + 3]);
        if (acc < piece && k + 4 < r.length) continue;
        add(out, placeAt((ll[from] + ll[k + 2]) / 2, (ll[from + 1] + ll[k + 3]) / 2) ?? "", acc * scale);
        from = k + 2;
        acc = 0;
      }
      return out;
    }
  }
  const byId = stopsById(w), p = bus.stops;
  const zone = (id: number) => { const s = byId.get(String(id)); return (s && stationZone(s)) ?? ""; };
  const d: number[] = [];
  let ground = 0;
  for (let k = 0; k + 1 < p.length; k++) ground += d[k] = groundDist(p[k].x, p[k].y, p[k + 1].x, p[k + 1].y);
  const scale = ground > 0 ? bus.roadM / 1000 / ground : 0;
  for (let k = 0; k + 1 < p.length; k++) {
    add(out, zone(p[k].id), d[k] * scale / 2);
    add(out, zone(p[k + 1].id), d[k] * scale / 2);
  }
  return out;
}
/** Each edge midpoint's zone, kept while the edge's ends and the zone boundaries stay (T-1209). */
const midZones = new Map<number, { lng: number; lat: number; zone: string }>();
let midZonesAt = -1;
export function midZone(id: number, lng: number, lat: number): string {
  if (midZonesAt !== zonesIn()) { midZones.clear(); midZonesAt = zonesIn(); }
  const c = midZones.get(id);
  if (c && c.lng === lng && c.lat === lat) return c.zone;
  const zone = placeAt(lng, lat) ?? "";
  midZones.set(id, { lng, lat, zone });
  return zone;
}
