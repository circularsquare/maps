// T-1208, T-1210: demand's sums that need no WASM, done in the sums worker (demandSums.worker.ts)
// and on the main thread only where it fails: a solve's views of each kind of day, and a
// selection's commuters and longer trips and a station's from the workers' answers. Pure functions
// of their inputs, so the figures are the same wherever they run.

import { makeFrame, type FrameSpec } from "../game/frame";
import { EVERYDAY_KEYS, membersOf, PURPOSES, shownKey, type PurposeFilter, type PurposeKey } from "../game/purposes";
import { PERIODS } from "../game/periods";
import type { CityId } from "../game/cities";
import { splitOf } from "../game/types";
import { BACK_DAY, DEMAND_DAYS, OUT_DAY, type DemandDay } from "../game/days";
import type { Corridors, DemandView, FarEnd, Flows, IntercityDemand, IntercitySelection, IntercityStation, LineDemand, PlaceFlows, PlaceTrips, PurposeDemand, ShareBoard, StationDemand, ZoneTrips } from "../game/demand";
import type { DealtCells } from "../game/farChunks";
import { arriveOf, comeMax, type ExactParts, type FromDemand } from "./demandProtocol";
import { addInto, toF32 } from "./exactSum";
import { marketPartsOn } from "./marketParts";
import { mergeEveryday } from "./selectionMerge";

/** The everyday kinds (`EVERYDAY_KEYS` order) whose outings cross zone lines, in the order of
 * `IntercityApi.selection`'s blocks (sim `E_CROSS`). */
export const CROSS_KINDS = [0, 1, 2, 3, 4, 5];

/** A selection's numbers per far zone (sim `SEL_Z`): all and rail of the longer trips starting in the
 * selection and ending there, the same of the commutes (T-276), then per `CROSS_KINDS` kind
 * (T-1229) legs, rail and walking legs at the home end and at the activity end. */
export const SEL_Z = 8 + 6 * CROSS_KINDS.length;
/** T-2747: where a longer-trip answer's far zones start, with `m` market places. A selection
 * (`IntercityApi.selection_all_day`) has the matched share, 8 per place, the commutes 4 per place,
 * then (T-378) the trips with places that have no zone, starting and ending; a station 6 per place.
 * Then the count of far zones the answer reaches, and each (global zone ascending) as its gid, x,
 * y, market place and its numbers (`SEL_Z`; a station's: riders starting, ending). */
export function intercityHead(kind: "icSel" | "icStation", m: number): number {
  return kind === "icSel" ? 3 + 12 * m : 6 * m;
}
/** The numbers of one far zone of a longer-trip answer, its gid, x, y and place included. */
export function intercityRow(kind: "icSel" | "icStation"): number {
  return 4 + (kind === "icSel" ? SEL_Z : 2);
}
/** A worker's longer-trip answer `v` added to `sums`: everything but the matched share (a
 * selection's first number) and the zones' gid, x, y, market, the zones merged by gid. A new array. */
export function addIntercity(kind: "icSel" | "icStation", sums: Float64Array, v: Float64Array, m: number): Float64Array {
  const h = intercityHead(kind, m), w = intercityRow(kind), at = h + 1;
  const na = sums[h], nb = v[h];
  const out = new Float64Array(at + w * (na + nb));
  out.set(sums.subarray(0, h));
  for (let k = kind === "icSel" ? 1 : 0; k < h; k++) out[k] += v[k];
  let i = 0, j = 0, o = at;
  while (i < na || j < nb) {
    const ga = i < na ? sums[at + w * i] : Infinity, gb = j < nb ? v[at + w * j] : Infinity;
    if (ga <= gb) {
      out.set(sums.subarray(at + w * i, at + w * (i + 1)), o);
      if (ga === gb) {
        for (let k = 4; k < w; k++) out[o + k] += v[at + w * j + k];
        j++;
      }
      i++;
    } else {
      out.set(v.subarray(at + w * j, at + w * (j + 1)), o);
      j++;
    }
    o += w;
  }
  out[h] = (o - at) / w;
  return o === out.length ? out : out.slice(0, o);
}
/** Every worker's answer added up, in the order given (the workers' period order). */
export function sumParts(kind: "icSel" | "icStation", parts: Float64Array[], m: number): Float64Array {
  let sums = parts[0];
  for (let i = 1; i < parts.length; i++) sums = addIntercity(kind, sums, parts[i], m);
  return sums;
}

/** A fingerprint of an answer's exact numbers: stations the demand model merged answer with the
 * same numbers, so a station complex counts them once (T-146). */
export function signature(a: Float32Array | Float64Array): string {
  const bits = new Uint32Array(a.buffer, a.byteOffset, a.byteLength / 4);
  let h = 0x811c9dc5;
  for (let i = 0; i < bits.length; i++) h = Math.imul(h ^ bits[i], 0x01000193);
  return `${a.length}:${h >>> 0}`;
}

/** What turns the market's numbers into the shown ones: the market's frame and the game's (a point
 * in the market frame as a world point is cities.ts `marketToWorld`), the market's place count, and
 * for a selection the place it lies in (-1 none), each place's share of its longer trips not by rail
 * that fly and that drive on the corridor with that place (2 per place, NaN where the corridor has
 * none; null before any are known or with no place of its own: all by car), and each place's
 * registry centre as lon, lat (NaN for a place with no zone). */
export interface SumsCtx {
  market: FrameSpec;
  world: FrameSpec;
  places: number;
  own?: number;
  modes?: Float64Array | null;
  centres?: Float64Array;
}

function toWorld(ctx: SumsCtx): (x: number, y: number) => { x: number; y: number } {
  const from = makeFrame(ctx.market), to = makeFrame(ctx.world);
  return (x, y) => {
    if (from === to) return { x, y };
    const [lon, lat] = from.toLonLat(x, y);
    const [px, py] = to.fromLonLat(lon, lat);
    return { x: px, y: py };
  };
}

/** The longer trips of a bubble selection from its summed answer `v` (game/demand.ts
 * `IntercitySelection`, T-118), less its version. */
export function selectionFlows(v: Float64Array, ctx: SumsCtx): Omit<IntercitySelection, "version"> {
  const marketXY = toWorld(ctx), world = makeFrame(ctx.world);
  // per place, 8 numbers after the matched share: starts (all, rail, x, y) then ends; then
  // (T-276) the commutes between zones per place: the legs of commuters living in the selection (by
  // where they work) and of those working there (by where they live), all and rail. Starts take the
  // first, ends the second. Per far zone row (`intercityRow`) at `r0 + w * z`: gid, x, y, market,
  // then the same of the longer trips (+4) and of the commutes (+8), then (T-1229, +12) the everyday
  // outings across a zone line per kind of `CROSS_KINDS`: (legs, rail legs, walking legs) of the
  // residents' outings and of those arriving
  const P = ctx.places;
  const tail = 1 + 8 * P, h = intercityHead("icSel", P), nz = v[h], r0 = h + 1, w = intercityRow("icSel");
  const own = ctx.own ?? -1, modes = ctx.modes ?? null, centres = ctx.centres;
  // T-378: the longer trips not by rail by the corridor's shares (`[by plane, by car]`); commuters drive
  const split = (p: number, rest: number): [number, number] => {
    if (own < 0 || !modes || Number.isNaN(modes[2 * p])) return [0, rest];
    return [rest * modes[2 * p], rest * modes[2 * p + 1]];
  };
  const centre = (p: number): { x: number; y: number } | null => {
    if (!centres || Number.isNaN(centres[2 * p])) return null;
    const [x, y] = world.fromLonLat(centres[2 * p], centres[2 * p + 1]);
    return { x, y };
  };
  const flows = (dir: number, longer: boolean, kinds: number[]): PlaceFlows => {
    const places: PlaceTrips[] = [];
    const zones: ZoneTrips[] = [];
    // the everyday outings of `kinds` by far zone, then by place
    const cz = new Map<number, [number, number, number]>();
    for (const ki of kinds) {
      for (let z = 0; z < nz; z++) {
        const o = r0 + w * z + 12 + ki * 6 + 3 * dir;
        if (!(v[o] > 0)) continue;
        const e = cz.get(z) ?? cz.set(z, [0, 0, 0]).get(z)!;
        e[0] += v[o]; e[1] += v[o + 1]; e[2] += Math.max(0, v[o + 2]);
      }
    }
    const cp = new Map<number, [number, number, number, number, number]>();
    for (const [z, e] of cz) {
      const r = r0 + w * z, pl = v[r + 3];
      const x = cp.get(pl) ?? cp.set(pl, [0, 0, 0, 0, 0]).get(pl)!;
      x[0] += e[0]; x[1] += e[1]; x[2] += e[2]; x[3] += e[0] * v[r + 1]; x[4] += e[0] * v[r + 2];
    }
    let all = 0, rail = 0, air = 0, car = 0, walk = 0;
    for (let p = 0; p < P; p++) {
      const o = 1 + 8 * p + 4 * dir;
      const ca = longer ? v[tail + 4 * p + 2 * dir] ?? 0 : 0, cr = longer ? v[tail + 4 * p + 2 * dir + 1] ?? 0 : 0;
      const lo = longer ? v[o] : 0, lr = longer ? v[o + 1] : 0;
      const x = cp.get(p);
      const a = lo + ca + (x?.[0] ?? 0), r = lr + cr + (x?.[1] ?? 0), w = x?.[2] ?? 0;
      const [pa, pc] = split(p, lo - lr);
      const c = pc + ca - cr + Math.max(0, (x?.[0] ?? 0) - (x?.[1] ?? 0) - w);
      all += a; rail += r; air += pa; car += c; walk += w;
      if (a > 0) {
        const at = lo > 0 ? marketXY(v[o + 2] / lo, v[o + 3] / lo) : x ? marketXY(x[3] / x[0], x[4] / x[0]) : centre(p) ?? marketXY(0, 0);
        places.push({ place: p, all: a, rail: r, air: pa, car: c, ...(w > 0 ? { walk: w } : {}), ...at });
      }
    }
    for (let z = 0; z < nz; z++) {
      const r = r0 + w * z, l = r + 4 + 2 * dir, c = r + 8 + 2 * dir;
      const e = cz.get(z);
      const a = (longer ? v[l] + v[c] : 0) + (e?.[0] ?? 0);
      if (a > 0) zones.push({ ...marketXY(v[r + 1], v[r + 2]), place: v[r + 3], gid: v[r], all: a, rail: (longer ? v[l + 1] + v[c + 1] : 0) + (e?.[1] ?? 0), ...(e && e[2] > 0 ? { walk: e[2] } : {}) });
    }
    return { all, rail, air, car, ...(walk > 0 ? { walk } : {}), elsewhere: longer ? v[h - 2 + dir] ?? 0 : 0, places: places.sort((a, b) => b.all - a.all), zones: zones.sort((a, b) => b.all - a.all) };
  };
  const every = CROSS_KINDS.map((_, i) => i);
  // the filter's far end for each shown purpose: its kinds' outings alone (school counts university)
  const byPurpose = new Map<PurposeKey, { starts: PlaceFlows; ends: PlaceFlows }>();
  for (const key of new Set(CROSS_KINDS.map((k) => shownKey(EVERYDAY_KEYS[k])))) {
    const ks = every.filter((i) => shownKey(EVERYDAY_KEYS[CROSS_KINDS[i]]) === key);
    const starts = flows(0, false, ks), ends = flows(1, false, ks);
    if (starts.all > 0 || ends.all > 0) byPurpose.set(key, { starts, ends });
  }
  return { starts: flows(0, true, every), ends: flows(1, true, every), matched: v[0], byPurpose };
}

/** A station's longer-trip rail riders (game/demand.ts `IntercityStation`, T-118) from each member
 * station's summed answer (null: none), each demand station once (T-146); null with none. */
export function stationFlows(answers: (Float64Array | null)[], ctx: SumsCtx): Pick<IntercityStation, "starts" | "ends"> | null {
  let v: Float64Array | null = null;
  const seen = new Set<string>();
  for (const a of answers) {
    if (!a) continue;
    const sig = signature(a);
    if (seen.has(sig)) continue;
    seen.add(sig);
    if (!v) v = a.slice();
    else v = addIntercity("icStation", v, a, ctx.places);
  }
  if (!v) return null;
  const marketXY = toWorld(ctx);
  const n = ctx.places;
  // rows: counts by place for starts then ends, then those times x and y (starts x, y, ends x, y);
  // then the far zones (`intercityHead`), each gid, x, y, market, riders starting, ending
  const h = intercityHead("icStation", n), nz = v[h], r0 = h + 1, w = intercityRow("icStation");
  const flows = (dir: number): PlaceFlows => {
    const places: PlaceTrips[] = [];
    let rail = 0;
    for (let p = 0; p < n; p++) {
      const c = v![dir * n + p];
      rail += c;
      if (c > 0) places.push({ place: p, all: c, rail: c, air: 0, car: 0, ...marketXY(v![(2 + 2 * dir) * n + p] / c, v![(3 + 2 * dir) * n + p] / c) });
    }
    const zones: ZoneTrips[] = [];
    for (let z = 0; z < nz; z++) {
      const r = r0 + w * z, c = v![r + 4 + dir];
      if (c > 0) zones.push({ ...marketXY(v![r + 1], v![r + 2]), place: v![r + 3], gid: v![r], all: c, rail: c });
    }
    return { all: rail, rail, air: 0, car: 0, elsewhere: 0, places: places.sort((a, b) => b.all - a.all), zones: zones.sort((a, b) => b.all - a.all) };
  };
  return { starts: flows(0), ends: flows(1) };
}

/** Each worker's `purposes` answer to a selection (`flowsAt`): its periods, the commutes' timing and
 * the everyday far end packed (demandProtocol `everyday`). */
export interface PurposePart { mask: number; work: Float32Array | null; everyday: Float32Array | null; names: string[] }

/** Where the commuters of a set of cells go (game/demand.ts `Flows`, T-098), less its version and
 * end, from the far end packed as `flows` answers (`p`) and every worker's `purposes` answer; null
 * where an answer is malformed or a period is missing. */
export function flowsBody(p: Float32Array, purposeParts: PurposePart[]): Omit<Flows, "version" | "end"> | null {
  purposeParts.sort((a, b) => a.mask - b.mask);
  const n = p[6];
  const at = (k: number) => p.subarray(7 + k * n, 7 + (k + 1) * n);
  const hasFarNone = p.length >= 9 + 5 * n;
  const result: Omit<Flows, "version" | "end"> = {
    rail: 2*p[0],
    walk: 2*p[1],
    drive: 2*p[2],
    none: p.length > 7 + 4 * n ? 2 * p[7 + 4 * n] : 0,
    cutRail: 2*p[3],
    cutWalk: 2*p[4],
    cutDrive: 2*p[5],
    cutNone: hasFarNone ? 2 * p[8 + 4 * n] : 0,
    cells: Uint32Array.from(at(0)),
    farRail: Float32Array.from(at(1), v => 2*v),
    farWalk: Float32Array.from(at(2), v => 2*v),
    farDrive: Float32Array.from(at(3), v => 2*v),
    farNone: hasFarNone ? Float32Array.from(p.subarray(9 + 4 * n, 9 + 5 * n), v => 2*v) : new Float32Array(n),
    purposes: [],
  };
  // each purpose on its own for the map's filter (T-158): work is the commute answer as it is
  const { rail, walk, drive, none, cutRail, cutWalk, cutDrive, cutNone, cells: farCells, farRail, farWalk, farDrive, farNone } = result;
  const byPurpose = new Map<PurposeKey, FarEnd>([["work", { rail, walk, drive, none, cutRail, cutWalk, cutDrive, cutNone, cells: farCells, farRail, farWalk, farDrive, farNone }]]);
  result.byPurpose = byPurpose;
  let work: Float32Array | null = null;
  let purposeNames: string[] | null = null;
  // T-285, T-2256: each worker's everyday answer is packed (per purpose kind 30 timing values, m,
  // m far cells ascending, their rail, walk, drive and no-way legs), only the far cells reached
  const everyday: Float32Array[] = [];
  let mask = 0;
  for (const reply of purposeParts) {
    if (!reply.work) return null;
    if (purposeNames && JSON.stringify(purposeNames) !== JSON.stringify(reply.names)) return null;
    purposeNames = reply.names;
    mask |= reply.mask;
    if (!work) work = reply.work.slice();
    else for (let k=0;k<work.length;k++) work[k] += reply.work[k];
    if (reply.everyday) everyday.push(reply.everyday);
  }
  if (mask !== (1 << PERIODS.length) - 1 || !work) return null;
  const purpose = (name: string, values: Float32Array) => ({name,
    outward: [0,1,2].map(m => Array.from(values.subarray(m*5,m*5+5))),
    returning: [0,1,2].map(m => Array.from(values.subarray(15+m*5,20+m*5))),
  });
  result.purposes.push(purpose("Work", work)); // i18n-ignore
  if (everyday.length) {
    const kinds = purposeNames!.length;
    if (!kinds) return null;
    // per shown purpose (school counts university too, T-192): far-end legs by mode, and totals
    const merged = mergeEveryday(everyday, kinds, (kind) => (EVERYDAY_KEYS[kind] ? shownKey(EVERYDAY_KEYS[kind]) : null), result, [result.rail, result.walk, result.drive, result.none]);
    if (!merged) return null;
    merged.timing.forEach((t, kind) => result.purposes.push(purpose(purposeNames![kind], t)));
    for (const [key, { far, total }] of merged.shown)
      byPurpose.set(key as PurposeKey, { rail: total[0], walk: total[1], drive: total[2], none: total[3], cutRail: 0, cutWalk: 0, cutDrive: 0, cutNone: 0, ...far });
    Object.assign(result, merged.far);
    [result.rail, result.walk, result.drive, result.none] = merged.legs;
  }
  return result;
}

// ---------------------------------------------------------------- the views of each kind of day (T-1208)

/** The parts of a period's result (`FromDemand` "result") the day views read. */
export type DayResult = Pick<Extract<FromDemand, { kind: "result" }>, "summary" | "citySummary" | "cityParts" | "intercitySummary" | "intercityParts" | "corridorKey" | "corridorShares" | "corridorRail" | "elsewhere" | "everydayPlaces" | "seg" | "board" | "alight" | "arrive" | "loadOfCrush" | "fareX" | "baseX" | "xferIn" | "parts" | "fareSense"> & { corridorDay?: [number, number] };
type PeriodResult = Extract<FromDemand, { kind: "result" }>;
/**
 * T-1543: one period's result from its parts (`result.part`, one from each solving worker, a part
 * of its origins each): every figure added up, the market's taken from the part that holds it, and
 * the local fare sensitivity's reach worked out again from the added sums (`fareRaw`). The round,
 * the cluster and the version are the first part's; the times the longest part's.
 */
/**
 * T-3373 B: parts from workers holding different populations can carry different purpose blocks (each worker's
 * own everyday kinds; the longer trips only from the market's holder). Each part laid out on the keys of them all,
 * as one worker holding every population gives them: the purposes a prefix of the commutes and `EVERYDAY_KEYS`,
 * then the longer trips; each city's `cityParts` padded to as many purposes. Parts that agree are returned as they came.
 */
function alignParts(list: readonly PeriodResult[]): readonly PeriodResult[] {
  if (list.some((r) => !r.parts)) return list;
  const keys = list.map((r) => r.parts!.keys);
  if (keys.every((k) => k.join() === keys[0].join())) return list;
  let local: string[] = [];
  for (const k of keys) { const l = k.filter((x) => x !== "longer"); if (l.length > local.length) local = l; }
  const all = keys.some((k) => k.includes("longer")) ? [...local, "longer"] : local;
  const lay = <T extends Float32Array | Float64Array>(v: T, from: string[]): T => {
    const nr = v.length / from.length, out = new (v.constructor as new (n: number) => T)(all.length * nr);
    from.forEach((k, i) => out.set(v.subarray(i * nr, (i + 1) * nr), all.indexOf(k) * nr));
    return out;
  };
  return list.map((r) => {
    const from = r.parts!.keys;
    if (from.join() === all.join()) return r;
    const p = r.parts!, e = r.exact;
    const cityParts = r.cityParts && Object.fromEntries(Object.entries(r.cityParts).map(([id, v]) => [id, [...v, ...new Array(Math.max(0, 3 * local.length - v.length)).fill(0)]])) as Record<CityId, number[]>;
    return { ...r, cityParts, parts: { ...p, keys: all, seg: lay(p.seg, from), board: lay(p.board, from), alight: lay(p.alight, from) },
      ...(e ? { exact: { ...e, parts: { ...e.parts, seg: lay(e.parts.seg, from), board: lay(e.parts.board, from), alight: lay(e.parts.alight, from) } } } : {}) };
  });
}

/** (`order`, T-3373 B: the zones' order a solving worker adds them in, the registry's, so a kind of day's totals, which
 * add the zones in their keys' order, come out the same as from one worker's result) */
export function addParts(parts: readonly PeriodResult[], order?: ReadonlyMap<CityId, number>): PeriodResult {
  const list = alignParts(parts);
  const [first] = list;
  const market = list.find((r) => r.intercitySummary.length) ?? first;
  // T-3373 B stage 2: parts summed in whole steps (`exactSum`) carry their sums unrounded, which add exactly
  // here and are rounded to f32 once, so the parts' figures are those of one worker adding every population
  const exact = list.every((r) => r.exact) ? list.map((r) => r.exact!) : null;
  const sum64 = (get: (e: ExactParts) => Float64Array | undefined): Float32Array | undefined => {
    let out: Float64Array | undefined;
    for (const e of exact!) { const v = get(e); if (v) out = out ? addInto(out, v) : v.slice(); }
    return out && toF32(out);
  };
  const sum = <T extends Float32Array>(get: (r: PeriodResult) => T | undefined, ex?: (e: ExactParts) => Float64Array | undefined): T | undefined => {
    if (exact && ex) return sum64(ex) as T | undefined;
    let out: T | undefined;
    for (const r of list) {
      const v = get(r);
      if (!v) continue;
      if (!out) out = v.slice() as T;
      else for (let k = 0; k < out.length; k++) out[k] += v[k] ?? 0;
    }
    return out;
  };
  // per zone: everything added but the round (0) and the time (4)
  const byZone = (get: (r: PeriodResult) => Record<CityId, number[]> | undefined, times: boolean) => {
    const out: Record<CityId, number[]> = {};
    for (const r of list)
      for (const [id, v] of Object.entries(get(r) ?? {})) {
        const o = (out[id] ??= []);
        for (let k = 0; k < v.length; k++) o[k] = !times ? (o[k] ?? 0) + v[k] : k === 0 ? v[k] : k === 4 ? Math.max(o[k] ?? 0, v[k]) : (o[k] ?? 0) + v[k];
      }
    if (!order) return out;
    const at = (id: CityId) => order.get(id) ?? Infinity;
    return Object.fromEntries(Object.entries(out).sort((a, b) => at(a[0]) - at(b[0]))) as Record<CityId, number[]>;
  };
  const most = (get: (r: PeriodResult) => number) => Math.max(...list.map(get));
  const summary = first.summary.slice();
  for (const k of [1, 2, 3, 5]) summary[k] = list.reduce((s, r) => s + (r.summary[k] ?? 0), 0);
  summary[4] = most((r) => r.summary[4] ?? 0);
  let fareSense = first.fareSense;
  if (list.every((r) => r.fareRaw) && market.fareSense) {
    const [d, dKm, rail, km] = [0, 1, 2, 3].map((k) => list.reduce((s, r) => s + r.fareRaw![k], 0));
    // demand.worker.ts `figures`: the sensitivity-weighted mean km over the rider-weighted one
    const reach = d < 0 && km > 0 && rail > 0 ? dKm / d / (km / rail) : 1;
    fareSense = [d, market.fareSense[1], reach, market.fareSense[3]];
  }
  const { part: _p, fareRaw: _f, come: _c, exact: _e, ...base } = first;
  const board = sum((r) => r.board, (e) => e.board)!;
  // T-1607: `arrive` is not a sum: worked out again from the parts' boardings added up
  const arrive = list.every((r) => r.come) ? arriveOf(comeMax(sum((r) => r.come![0], (e) => e.come?.[0])!, sum((r) => r.come![1], (e) => e.come?.[1])!), sum((r) => r.come![1], (e) => e.come?.[1])!, board) : sum((r) => r.arrive);
  return {
    ...base,
    summary,
    fareSense,
    citySummary: byZone((r) => r.citySummary, true),
    cityParts: list.some((r) => r.cityParts) ? byZone((r) => r.cityParts, false) : undefined,
    intercitySummary: market.intercitySummary,
    intercityParts: market.intercityParts,
    corridorKey: market.corridorKey,
    corridorBook: market.corridorBook,
    corridorShares: market.corridorShares,
    corridorRail: market.corridorRail,
    elsewhere: market.elsewhere,
    everydayPlaces: market.everydayPlaces,
    seg: sum((r) => r.seg, (e) => e.seg)!,
    board,
    alight: sum((r) => r.alight, (e) => e.alight)!,
    arrive,
    loadOfCrush: sum((r) => r.loadOfCrush, (e) => e.loadOfCrush)!,
    fareX: sum((r) => r.fareX, (e) => e.fareX),
    baseX: sum((r) => r.baseX, (e) => e.baseX),
    xferIn: sum((r) => r.xferIn, (e) => e.xferIn),
    parts: first.parts && { keys: first.parts.keys, seg: sum((r) => r.parts?.seg, (e) => e.parts.seg)!, board: sum((r) => r.parts?.board, (e) => e.parts.board)!, alight: sum((r) => r.parts?.alight, (e) => e.parts.alight)!, ...(list.some((r) => r.parts?.lean) ? { lean: sum((r) => r.parts?.lean, (e) => e.parts.lean) } : {}) },
    ms: most((r) => r.ms),
    setupMs: most((r) => r.setupMs),
    memBytes: most((r) => r.memBytes),
  };
}

/** A result's fields `DayResult` names, without the rest (the corridor table and modes are large and
 * read elsewhere). */
export function dayResultOf(r: DayResult): DayResult {
  const { summary, citySummary, cityParts, intercitySummary, intercityParts, corridorKey, corridorShares, corridorRail, elsewhere, everydayPlaces, seg, board, alight, arrive, loadOfCrush, fareX, baseX, xferIn, parts, fareSense } = r;
  return { summary, citySummary, cityParts, intercitySummary, intercityParts, corridorKey, corridorShares, corridorRail, elsewhere, everydayPlaces, seg, board, alight, arrive, loadOfCrush, fareX, baseX, xferIn, parts, fareSense };
}

/** What a solve's views are worked out from: its version, the round published and whether it is
 * the last, per line the first route node and stop count (`Solve.layout`), the period results, the
 * load factors of each kind of day (`day_factors()`, sim/src/demand/days.rs) and each period's
 * busiest hour, the zones every period covered (registry order), the market's place count, and
 * which days. `noCorridors`: the market's corridors left out. */
export interface DayInput {
  version: number;
  round: number;
  final: boolean;
  layout: { id: string; o: number; n: number; stops: string[]; back?: string[]; shareOf?: string; backOf?: string }[];
  res: DayResult[];
  dayTable: number[];
  peakHourFactor: number[];
  solved: CityId[];
  places: number;
  days: DemandDay[];
  noCorridors: boolean;
}

/** T-3335: shares (twins) whose stop count matches their parent are folded into their parent's line entry;
 * their unfolded boarding arrays are kept in `DemandView.shareBoard` for the boarding account. */
function foldedLayout(layout: DayInput["layout"]): { shown: DayInput["layout"]; shares: DayInput["layout"] } {
  if (!layout.some((x) => x.shareOf || x.backOf)) return { shown: layout, shares: [] };
  const byId = new Map(layout.map((x) => [x.id, x]));
  const folded = new Set<string>(), parents = new Set<string>();
  for (const x of layout) {
    if (x.shareOf && byId.get(x.shareOf)?.n === x.n) {
      folded.add(x.id);
      parents.add(x.shareOf);
    } else if (x.backOf && byId.has(x.backOf)) {
      folded.add(x.id);
    }
  }
  if (!folded.size) return { shown: layout, shares: [] };
  return {
    shown: layout.filter((x) => !folded.has(x.id)),
    shares: layout.filter((x) => (x.shareOf && folded.has(x.id)) || parents.has(x.id)),
  };
}

/** A kind of day's corridors less their book (`Corridors.book`, kept on the main thread by its key);
 * null for none (`NO_CORRIDORS`). */
export type CorridorRail = Omit<Corridors, "book"> & { key: string };
/** A kind of day's views as `DayDemand`, before the zones open bare join the cities and the
 * corridors their book. */
export interface DayViews { view: DemandView; cities: Map<CityId, DemandView>; intercity: Omit<IntercityDemand, "corridors"> & { corridors: CorridorRail | null } }

/** The purposes in `day_factors()`'s order (sim/src/demand/days.rs): work, the everyday layer's
 * kinds (`EVERYDAY_KEYS`), the market's longer trips. */
const PURPOSE_INDEX = Object.fromEntries((["work", ...EVERYDAY_KEYS, "longer"] as PurposeKey[]).map((k, i) => [k, i])) as Record<PurposeKey, number>;
const PURPOSE_INDEX_COUNT = 2 + EVERYDAY_KEYS.length;

/** A kind of day's load factor for purpose `key` in period `q` in `dayTable`. */
export function dayFactor(dayTable: ArrayLike<number>, day: DemandDay, key: string, q: number): number {
  const p = PURPOSE_INDEX[key as PurposeKey] ?? 0;
  return dayTable[(day * PURPOSE_INDEX_COUNT + p) * PERIODS.length + q] ?? 1;
}

/**
 * The lines' and stations' riders by trip purpose (T-158), from every period's `parts`, laid out
 * as the totals are. A purpose no period reports is left out. Keyed by the shown purposes: school
 * counts university too (T-192, `membersOf`).
 */
function purposeDemand(layout: DayInput["layout"], res: DayResult[]): Map<PurposeKey, PurposeDemand> {
  const out = new Map<PurposeKey, PurposeDemand>();
  for (const { key } of PURPOSES) {
    const members = membersOf(key);
    if (!res.some((r) => members.some((m) => r.parts?.keys.includes(m)))) continue;
    const lines: PurposeDemand["lines"] = new Map(), stations: PurposeDemand["stations"] = new Map();
    for (const { id, o, n, stops, back } of layout) {
      const boardings = stops.map(() => 0);
      const loads: Float32Array[] = [];
      const stAt = (s: string) => { let sd = stations.get(s); if (!sd) stations.set(s, (sd = { boardings: 0, alightings: 0 })); return sd; };
      res.forEach((r) => {
        const seg = new Float32Array(2 * (n - 1));
        loads.push(seg);
        const p = r.parts;
        if (!p) return;
        for (const m of members) {
          const at = p.keys.indexOf(m);
          if (at < 0) continue;
          const nr = p.seg.length / p.keys.length, base = at * nr;
          for (let k = 0; k < n; k++) {
            const a = base + o + k, b = base + o + 2 * n - 1 - k;
            boardings[k] += p.board[a] + p.board[b];
            // T-3348: run 1 may stop at a platform beside the stop
            const sa = stAt(stops[k]), sb = stAt(back?.[k] ?? stops[k]);
            if (sa === sb) {
              sa.boardings += p.board[a] + p.board[b];
              sa.alightings += p.alight[a] + p.alight[b];
            } else {
              sa.boardings += p.board[a];
              sa.alightings += p.alight[a];
              sb.boardings += p.board[b];
              sb.alightings += p.alight[b];
            }
          }
          for (let k = 0; k < n - 1; k++) {
            seg[k] += p.seg[base + o + k];
            seg[n - 1 + k] += p.seg[base + o + n + k];
          }
        }
      });
      lines.set(id, { ridersPerDay: boardings.reduce((x, y) => x + y, 0), boardings, loads });
    }
    // T-3335: fold each quad share into its parent line (stop k to stop k); stations already counted each share at its own stops
    for (const { id, shareOf } of layout) {
      if (!shareOf) continue;
      const p = lines.get(shareOf), s = lines.get(id);
      if (!p || !s || p.boardings.length !== s.boardings.length) continue;
      p.ridersPerDay += s.ridersPerDay;
      for (let k = 0; k < p.boardings.length; k++) p.boardings[k] += s.boardings[k];
      for (let q = 0; q < p.loads.length; q++) for (let j = 0; j < p.loads[q].length; j++) p.loads[q][j] += s.loads[q][j];
      lines.delete(id);
    }
    // T-4897: fold each asymmetric exact line's return one-way line into its parent line
    const byIdP = new Map(layout.map((x) => [x.id, x]));
    for (const { id, stops, backOf } of layout) {
      if (!backOf) continue;
      const p = lines.get(backOf), s = lines.get(id), pl = byIdP.get(backOf);
      if (!p || !s || !pl) continue;
      p.ridersPerDay += s.ridersPerDay;
      for (let j = 0; j < stops.length; j++) {
        const k = pl.stops.indexOf(stops[j]);
        if (k >= 0) p.boardings[k] += s.boardings[j];
      }
      if (pl.n === stops.length) {
        const segN = pl.n - 1;
        for (let q = 0; q < p.loads.length; q++) for (let j = 0; j < segN; j++) p.loads[q][segN + j] = s.loads[q][j];
      }
      lines.delete(id);
    }
    out.set(key, { lines, stations });
  }
  return out;
}

/** A city's figures of one period (`citySummary`'s) on another kind of day: its trips, rail and
 * walked trips from its purposes' (`cityParts`, in `keys` order), each times its factor. */
export function summaryOnDay(s0: number[], cp: number[], keys: string[], factor: (key: string) => number): number[] {
  const s = s0.slice(), t0 = s[1];
  s[1] = s[2] = s[3] = 0;
  for (let i = 0; i * 3 < cp.length; i++) {
    const f = factor(keys[i]);
    s[1] += cp[3 * i] * f; s[2] += cp[3 * i + 1] * f; s[3] += cp[3 * i + 2] * f;
  }
  // T-2215: the trips no way serves are not split by purpose: they follow the trips
  if (s[13]) s[13] *= t0 > 0 ? s[1] / t0 : 0;
  return s;
}

/**
 * One period's result as it is on another kind of day (T-260): each purpose's riders times its
 * load factor, the totals their sum, the mode split from each city's purposes the same way, the
 * market's trips and corridors by its own factor. The busiest-hour load of crush follows the
 * segment's riders. Route and mode choices are the weekday's (docs/demand.md 4.2).
 */
function dayResult(dayTable: ArrayLike<number>, r: DayResult, q: number, day: DemandDay): DayResult {
  const p = r.parts;
  if (!p || !dayTable.length) return r;
  const factor = (key: string) => dayFactor(dayTable, day, key, q);
  const nr = r.seg.length;
  const seg = new Float32Array(nr), board = new Float32Array(nr), alight = new Float32Array(nr);
  const ps = new Float32Array(p.seg.length), pb = new Float32Array(p.board.length), pa = new Float32Array(p.alight.length);
  // T-1373: a rush day's longer trips lean out of big places going out and back coming back
  const sign = day === OUT_DAY ? 1 : day === BACK_DAY ? -1 : 0;
  const lean = sign && p.lean?.length === 3 * nr ? p.lean : null;
  p.keys.forEach((key, i) => {
    const f = factor(key);
    const l = key === "longer" ? lean : null;
    for (let j = 0, o = i * nr; j < nr; j++, o++) {
      if (l) {
        ps[o] = Math.max(0, p.seg[o] + sign * l[j]) * f; pb[o] = Math.max(0, p.board[o] + sign * l[nr + j]) * f; pa[o] = Math.max(0, p.alight[o] + sign * l[2 * nr + j]) * f;
      } else {
        ps[o] = p.seg[o] * f; pb[o] = p.board[o] * f; pa[o] = p.alight[o] * f;
      }
      seg[j] += ps[o]; board[j] += pb[o]; alight[j] += pa[o];
    }
  });
  const loadOfCrush = r.loadOfCrush.map((v, j) => (r.seg[j] > 0 ? (v * seg[j]) / r.seg[j] : 0));
  // the fare curve's extra follows the riders on the stretch where it is counted (T-1516)
  const fareX = r.fareX?.map((v, j) => (r.seg[j] > 0 ? (v * seg[j]) / r.seg[j] : 0));
  const baseX = r.baseX?.map((v, j) => (r.seg[j] > 0 ? (v * seg[j]) / r.seg[j] : 0));
  // T-1255: the riders coming to a platform follow its boardings
  const arrive = r.arrive?.map((v, j) => (r.board[j] > 0 ? (v * board[j]) / r.board[j] : v));
  const citySummary: Record<CityId, number[]> = {};
  for (const [id, s0] of Object.entries(r.citySummary)) {
    const cp = r.cityParts?.[id];
    citySummary[id] = cp ? summaryOnDay(s0, cp, p.keys, factor) : s0.slice();
  }
  const fl = factor("longer"), fw = factor("work");
  const intercitySummary = r.intercitySummary.slice();
  const ip = r.intercityParts;
  // T-276: longer trips by their factor, commutes between zones by work's
  if (ip && ip.length >= 4) { intercitySummary[1] = ip[0] * fl + ip[2] * fw; intercitySummary[2] = ip[1] * fl + ip[3] * fw; }
  // T-2802: no market open (a small device, or a pack that failed) leaves the summary empty: NaN here reached the day's totals
  else if (intercitySummary.length) { intercitySummary[1] *= fl; intercitySummary[2] *= fl; }
  // T-1175, T-1229: everyday outings across a zone line, each purpose's by its own factor
  const intercityParts = ip && marketPartsOn(ip, fl, fw, factor);
  if (intercityParts && intercityParts.length >= 7) { intercitySummary[1] += intercityParts[4]; intercitySummary[2] += intercityParts[5]; intercitySummary[3] = intercityParts[6]; }
  const elsewhere = r.elsewhere?.map((v) => v * fl);
  // T-3503: each place's outings across a zone line by the market's whole factor for them (each
  // place's mix of purposes taken as the market's)
  const ratio = (k: number) => (ip && intercityParts && ip[k] > 0 ? intercityParts[k] / ip[k] : 1);
  const [el, er, ew] = [ratio(4), ratio(5), ratio(6)];
  // (T-2216: the legs between two lands, the 5th, go by the outings' factor as the legs do)
  const everydayPlaces = r.everydayPlaces?.map((v, i) => (i % 5 === 1 || i % 5 === 4 ? v * el : i % 5 === 2 ? v * er : i % 5 === 3 ? v * ew : v));
  const summary = r.summary.slice();
  summary[1] = summary[2] = summary[3] = 0;
  for (const v of [...Object.values(citySummary), intercitySummary]) for (const k of [1, 2, 3]) summary[k] += v[k] ?? 0;
  // T-1300: the fare sensitivity follows the rail trips, local and the market's
  const railOf = (s: Record<CityId, number[]>) => Object.values(s).reduce((a, v) => a + (v[2] ?? 0), 0);
  const by = (day: number, raw: number) => (raw > 0 ? day / raw : 1);
  const fareSense = r.fareSense && [r.fareSense[0] * by(railOf(citySummary), railOf(r.citySummary)), r.fareSense[1] * by(intercitySummary[2] ?? 0, r.intercitySummary[2] ?? 0), r.fareSense[2], r.fareSense[3]] as [number, number, number, number];
  // the corridors keep the weekday's numbers and their factors, applied as `dayCorridors` adds them (T-789)
  return { ...r, fareSense, seg, board, alight, arrive, loadOfCrush, fareX, baseX, citySummary, intercitySummary, intercityParts, corridorDay: [fl, fw], elsewhere, everydayPlaces, summary, parts: { keys: p.keys, seg: ps, board: pb, alight: pa } };
}

/**
 * T-1008: a kind of day's corridors from its period results, less the market's book (sent once,
 * kept by its key): the day's scales, the periods' shares times their day factors, and the table
 * rows with rail added up over the periods, with their places and share flying (T-2136). Work in
 * the rows with rail only.
 */
function dayCorridors(res: DayResult[]): CorridorRail | null {
  const key = res.find((r) => r.corridorKey)?.corridorKey;
  if (!key) return null;
  let longerScale = 0, commuteScale = 0;
  const rail = new Map<number, [number, number, number, number, number]>();
  for (const r of res) {
    // every period of one solve has the same market; a period of another would be of other rows
    if (r.corridorKey !== key) {
      if (r.corridorKey) console.error("demand: periods with different corridor tables", key, r.corridorKey);
      continue;
    }
    const [fl, fw] = r.corridorDay ?? [1, 1];
    if (r.corridorShares) { longerScale += r.corridorShares[0] * fl; commuteScale += r.corridorShares[1] * fw; }
    const v = r.corridorRail;
    for (let i = 0; v && i < v.length; i += 6) {
      const j = v[i], a = rail.get(j);
      if (a) { a[0] += v[i + 1] * fl; a[1] += v[i + 2] * fw; } else rail.set(j, [v[i + 1] * fl, v[i + 2] * fw, v[i + 3], v[i + 4], v[i + 5]]);
    }
  }
  const railAt = Uint32Array.from(rail.keys()).sort(), n = railAt.length;
  const longerRail = new Float64Array(n), commuteRail = new Float64Array(n), railFrom = new Uint32Array(n), railTo = new Uint32Array(n), railAir = new Uint16Array(n);
  railAt.forEach((j, k) => { const [l, c, a, b, air] = rail.get(j)!; longerRail[k] = l; commuteRail[k] = c; railFrom[k] = a; railTo[k] = b; railAir[k] = air; });
  return { key, longerScale, commuteScale, railAt, longerRail, commuteRail, railFrom, railTo, railAir };
}

/** The views of one kind of day from its period results. */
function dayViewsOf(input: DayInput, day: DemandDay, res: DayResult[]): DayViews {
  let trips = 0, rail = 0, walk = 0, none = 0;
  const byPeriod: [string, number][] = [];
  res.forEach((r, q) => {
    const [, t, ra, wa] = r.summary;
    trips += t;
    rail += ra;
    walk += wa;
    for (const s of Object.values(r.citySummary)) none += s[13] ?? 0;
    byPeriod.push([PERIODS[q].name, t > 0 ? (100 * ra) / t : 0]);
  });
  const lines = new Map<string, LineDemand>();
  const stations = new Map<string, StationDemand>();
  const st = (id: string) => {
    let v = stations.get(id);
    if (!v) stations.set(id, (v = { boardings: 0, alightings: 0 }));
    return v;
  };
  // T-1530: the day's block of each period's transfers in (`xferIn`, every kind of day's)
  const withXfer = res.length > 0 && res.every((r) => r.xferIn?.length === DEMAND_DAYS.length * r.board.length);
  for (const { id, o, n, stops, back } of input.layout) {
    const boardings = stops.map(() => 0);
    let fullest = 0;
    const loads: Float32Array[] = [], board: Float32Array[] = [], alight: Float32Array[] = [], arrive: Float32Array[] = [];
    const fareX: number[] = [], baseX: number[] = [];
    res.forEach((r, q) => {
      let fx = 0, bx = 0;
      if (r.fareX) for (let k = o; k < o + 2 * n; k++) fx += r.fareX[k];
      if (r.baseX) for (let k = o; k < o + 2 * n; k++) bx += r.baseX[k];
      fareX.push(fx);
      baseX.push(bx);
      for (let k = 0; k < n; k++) {
        // stop k is route node o + k on run 0 and o + n + (n - 1 - k) on run 1
        const a = o + k, b = o + 2 * n - 1 - k;
        boardings[k] += r.board[a] + r.board[b];
        // T-3348: run 1 may stop at a platform beside the stop
        const sa = st(stops[k]), sb = st(back?.[k] ?? stops[k]), x = day * r.board.length;
        if (sa === sb) {
          sa.boardings += r.board[a] + r.board[b];
          sa.alightings += r.alight[a] + r.alight[b];
          if (withXfer) sa.transfers = (sa.transfers ?? 0) + r.xferIn![x + a] + r.xferIn![x + b];
        } else {
          sa.boardings += r.board[a];
          sa.alightings += r.alight[a];
          sb.boardings += r.board[b];
          sb.alightings += r.alight[b];
          if (withXfer) {
            sa.transfers = (sa.transfers ?? 0) + r.xferIn![x + a];
            sb.transfers = (sb.transfers ?? 0) + r.xferIn![x + b];
          }
        }
      }
      const seg = new Float32Array(2 * (n - 1));
      for (let k = 0; k < n - 1; k++) {
        seg[k] = r.seg[o + k];
        seg[n - 1 + k] = r.seg[o + n + k];
      }
      loads.push(seg);
      // the boarding account's input (T-164): boardings and alightings at each route node
      board.push(r.board.slice(o, o + 2 * n));
      alight.push(r.alight.slice(o, o + 2 * n));
      arrive.push((r.arrive ?? r.board).slice(o, o + 2 * n));
      if (PERIODS[q].demand === "high")
        for (let k = 0; k < 2 * n; k++) fullest = Math.max(fullest, r.loadOfCrush[o + k]);
    });
    lines.set(id, { ridersPerDay: boardings.reduce((x, y) => x + y, 0), fullestPct: Math.round(100 * fullest), boardings, loads, board, alight, arrive, fareX, baseX });
  }
  // T-3335: fold each quad share into its parent line (stop k to stop k), keeping unfolded per-share boarding arrays
  // in `shareBoard` for the boarding account; `stations` already counted each share at its own stations.
  let shareBoard: Map<string, ShareBoard> | undefined;
  for (const { id, shareOf } of input.layout) {
    if (!shareOf) continue;
    const p = lines.get(shareOf), s = lines.get(id);
    if (!p || !s || p.boardings.length !== s.boardings.length) continue;
    shareBoard ??= new Map();
    if (!shareBoard.has(shareOf)) {
      shareBoard.set(shareOf, { board: p.board!, alight: p.alight!, arrive: p.arrive });
      p.board = p.board!.map((v) => v.slice());
      p.alight = p.alight!.map((v) => v.slice());
      p.arrive = p.arrive?.map((v) => v.slice());
    }
    shareBoard.set(id, { board: s.board!, alight: s.alight!, arrive: s.arrive });
    p.ridersPerDay += s.ridersPerDay;
    p.fullestPct = Math.max(p.fullestPct, s.fullestPct);
    for (let k = 0; k < p.boardings.length; k++) p.boardings[k] += s.boardings[k];
    for (let q = 0; q < p.loads.length; q++) {
      for (let j = 0; j < p.loads[q].length; j++) p.loads[q][j] += s.loads[q][j];
      for (let j = 0; j < p.board![q].length; j++) {
        p.board![q][j] += s.board![q][j];
        p.alight![q][j] += s.alight![q][j];
        if (p.arrive && s.arrive) p.arrive[q][j] += s.arrive[q][j];
      }
      if (p.fareX && s.fareX) p.fareX[q] += s.fareX[q];
      if (p.baseX && s.baseX) p.baseX[q] += s.baseX[q];
    }
    lines.delete(id);
  }
  // T-4897: fold each asymmetric exact line's return one-way line into its parent line
  const byIdL = new Map(input.layout.map((x) => [x.id, x]));
  for (const { id, stops, backOf } of input.layout) {
    if (!backOf) continue;
    const p = lines.get(backOf), s = lines.get(id), pl = byIdL.get(backOf);
    if (!p || !s || !pl) continue;
    p.ridersPerDay += s.ridersPerDay;
    p.fullestPct = Math.max(p.fullestPct, s.fullestPct);
    for (let j = 0; j < stops.length; j++) {
      const k = pl.stops.indexOf(stops[j]);
      if (k >= 0) p.boardings[k] += s.boardings[j];
    }
    for (let q = 0; q < p.loads.length; q++) {
      if (pl.n === stops.length) {
        const n0 = pl.n, segN = n0 - 1;
        for (let j = 0; j < segN; j++) p.loads[q][segN + j] = s.loads[q][j];
        for (let j = 0; j < n0; j++) {
          p.board![q][n0 + j] = s.board![q][j];
          p.alight![q][n0 + j] = s.alight![q][j];
          if (p.arrive && s.arrive) p.arrive[q][n0 + j] = s.arrive[q][j];
        }
      }
      if (p.fareX && s.fareX) p.fareX[q] += s.fareX[q];
      if (p.baseX && s.baseX) p.baseX[q] += s.baseX[q];
    }
    lines.delete(id);
  }
  const network: DemandView = {
    version: input.version,
    day,
    round: input.round,
    final: input.final,
    split: splitOf(trips, rail, walk, none),
    trainShareByPeriod: byPeriod,
    peakHourFactor: input.peakHourFactor,
    tripsPerDay: trips,
    railTripsPerDay: rail,
    lines,
    ...(shareBoard?.size ? { shareBoard } : {}),
    stations,
    purposes: purposeDemand(input.layout, res),
  };
  // only the cities this solve covered (T-149: a city not loaded has no view, and its controls wait)
  const cities = new Map<CityId, DemandView>(input.solved.map((id) => {
    let trips = 0, rail = 0, walk = 0, none = 0;
    const trainShareByPeriod: [string, number][] = res.map((r, q) => {
      const s = r.citySummary[id], [, t, ra, wa] = s; trips += t; rail += ra; walk += wa; none += s[13] ?? 0;
      return [PERIODS[q].name, t > 0 ? 100 * ra / t : 0];
    });
    return [id, {...network, tripsPerDay: trips, railTripsPerDay: rail, trainShareByPeriod, split: splitOf(trips, rail, walk, none)}];
  }));
  // the regional layer between places: longer trips and (T-276) commutes between zones together
  let interTrips = 0, interRail = 0, commuteTrips = 0, commuteRail = 0;
  const elsewhere = Array.from({ length: input.places }, () => 0);
  // T-3503: each place's everyday outings across a zone line: legs, rail legs, walking legs, (T-2216) legs with no way
  const everydayAt = new Map<number, [number, number, number, number]>();
  for (const r of res) {
    interTrips += r.intercitySummary[1] ?? 0; interRail += r.intercitySummary[2] ?? 0;
    if (r.intercityParts && r.intercityParts.length >= 4) { commuteTrips += r.intercityParts[2]; commuteRail += r.intercityParts[3]; }
    r.elsewhere?.forEach((v, p) => { if (p < elsewhere.length) elsewhere[p] += v; });
    const e = r.everydayPlaces ?? [];
    for (let i = 0; i + 4 < e.length; i += 5) {
      const t = everydayAt.get(e[i]) ?? everydayAt.set(e[i], [0, 0, 0, 0]).get(e[i])!;
      t[0] += e[i + 1]; t[1] += e[i + 2]; t[2] += e[i + 3]; t[3] += e[i + 4];
    }
  }
  const everyday = [...everydayAt].sort((x, y) => x[0] - y[0]).flatMap(([p, t]) => [p, ...t]);
  // T-1300: the day's fare sensitivity, with the rail trips it is of; packed with the view's skeleton
  if (res.every((r) => r.fareSense)) {
    const sum = (i: number) => res.reduce((a, r) => a + r.fareSense![i], 0);
    const reach = (i: number, j: number) => { const d = sum(i); return d < 0 ? res.reduce((a, r) => a + r.fareSense![i] * (r.fareSense![j] ?? 1), 0) / d : 1; };
    network.fareSense = { local: sum(0), market: sum(1), localReach: reach(0, 2), marketReach: reach(1, 3), marketRail: interRail };
  }
  return { view: network, cities, intercity: { version: input.version, round: input.round, tripsPerDay: interTrips, railTripsPerDay: interRail, commuteTripsPerDay: commuteTrips, commuteRailPerDay: commuteRail, corridors: input.noCorridors ? null : dayCorridors(res), elsewhere, everyday } };
}

/** T-260: each asked kind of day's views: the weekday is the solve itself; a weekend is worked out
 * from it, purpose by purpose. */
export function dayViews(input: DayInput): DayViews[] {
  return input.days.map((day) => dayViewsOf(input, day, day === 0 ? input.res : input.res.map((r, q) => dayResult(input.dayTable, r, q, day))));
}

// ---------------------------------------------------------------- the day views packed (T-1208)

/** `DayViews` in a few flat arrays, which a message carries at the cost of a copy: a structured clone
 * of the views' tens of thousands of maps, objects and small arrays took longer to read on the main
 * thread than adding them up there. Every number keeps its exact value (doubles in `f64`, the views'
 * Float32Arrays in `f32`, unpacked as views into it: never transfer their buffers); `idx` numbers
 * the stations of each station map in its order, by `stationIds`. */
export interface PackedDays {
  f32: Float32Array;
  f64: Float64Array;
  idx: Int32Array;
  stationIds: string[];
  days: {
    view: Omit<DemandView, "lines" | "stations" | "purposes" | "shareBoard">;
    stations: number;
    /** each purpose's key and its station count, in the map's order */
    purposes: [PurposeKey, number][];
    cities: [CityId, Pick<DemandView, "tripsPerDay" | "railTripsPerDay" | "trainShareByPeriod" | "split">][];
    intercity: DayViews["intercity"];
  }[];
}

/** `views` packed; `layout` and the period count `periods` give every array's length. */
export function packDays(views: DayViews[], layout: DayInput["layout"], periods: number): PackedDays {
  // T-4370: every array's length counted first and the numbers written in place. Pushed into plain arrays they were
  // held as doubles (a Float32 twice over) with each array's growth on top: on a phone's edit, the sums worker's
  // biggest allocation, garbage that Safari keeps for a while.
  const { shown, shares } = foldedLayout(layout);
  let n32 = 0, n64 = 0, nIdx = 0;
  for (const d of views) {
    const { lines, stations, purposes, shareBoard } = d.view;
    for (const { id } of shown) {
      const l = lines.get(id)!;
      n64 += 2 + l.boardings.length + l.fareX!.length + l.baseX!.length;
      for (let q = 0; q < periods; q++) n32 += l.loads[q].length + l.board![q].length + l.alight![q].length + l.arrive![q].length;
    }
    for (const { id } of shares) {
      const s = shareBoard!.get(id)!;
      for (let q = 0; q < periods; q++) n32 += s.board[q].length + s.alight[q].length + s.arrive![q].length;
    }
    nIdx += stations.size;
    for (const [, p] of purposes ?? []) {
      for (const { id } of shown) {
        const l = p.lines.get(id)!;
        n64 += 1 + l.boardings.length;
        for (let q = 0; q < periods; q++) n32 += l.loads[q].length;
      }
      nIdx += p.stations.size;
    }
  }
  const f32 = new Float32Array(n32), f64 = new Float64Array(n64 + 3 * nIdx), idx = new Int32Array(nIdx), stationIds: string[] = [];
  let a = 0, b = 0, c = 0;
  const index = new Map<string, number>();
  const put32 = (x: Float32Array) => { f32.set(x, a); a += x.length; };
  const put64 = (x: ArrayLike<number>) => { for (let i = 0; i < x.length; i++) f64[b++] = x[i]; };
  const stationsOf = (m: Map<string, StationDemand>) => {
    for (const [id, v] of m) {
      let k = index.get(id);
      if (k === undefined) index.set(id, (k = stationIds.length)), stationIds.push(id);
      idx[c++] = k;
      f64[b++] = v.boardings; f64[b++] = v.alightings; f64[b++] = v.transfers ?? -1;
    }
    return m.size;
  };
  const days = views.map((d) => {
    const { lines, stations, purposes, shareBoard, ...view } = d.view;
    for (const { id } of shown) {
      const l = lines.get(id)!;
      f64[b++] = l.ridersPerDay; f64[b++] = l.fullestPct;
      put64(l.boardings);
      put64(l.fareX!);
      put64(l.baseX!);
      for (let q = 0; q < periods; q++) { put32(l.loads[q]); put32(l.board![q]); put32(l.alight![q]); put32(l.arrive![q]); }
    }
    for (const { id } of shares) {
      const s = shareBoard!.get(id)!;
      for (let q = 0; q < periods; q++) { put32(s.board[q]); put32(s.alight[q]); put32(s.arrive![q]); }
    }
    const nStations = stationsOf(stations);
    const ps: [PurposeKey, number][] = [];
    for (const [key, p] of purposes ?? []) {
      for (const { id } of shown) {
        const l = p.lines.get(id)!;
        f64[b++] = l.ridersPerDay;
        put64(l.boardings);
        for (let q = 0; q < periods; q++) put32(l.loads[q]);
      }
      ps.push([key, stationsOf(p.stations)]);
    }
    const cities = [...d.cities].map(([id, c]): PackedDays["days"][number]["cities"][number] => [id, { tripsPerDay: c.tripsPerDay, railTripsPerDay: c.railTripsPerDay, trainShareByPeriod: c.trainShareByPeriod, split: c.split }]);
    return { view, stations: nStations, purposes: ps, cities, intercity: d.intercity };
  });
  return { f32, f64, idx, stationIds, days };
}
/** `packDays`' views as they were. */
export function unpackDays(p: PackedDays, layout: DayInput["layout"], periods: number): DayViews[] {
  const { shown, shares } = foldedLayout(layout);
  let a = 0, b = 0, c = 0;
  const { f32, f64, idx, stationIds } = p;
  // views into the one buffer: a copy each cost more than the rest of the unpacking
  const take32 = (n: number) => f32.subarray(a, (a += n));
  const take64 = (n: number) => { const out: number[] = new Array(n); for (let i = 0; i < n; i++) out[i] = f64[b++]; return out; };
  const stationsOf = (n: number) => {
    const m = new Map<string, StationDemand>();
    for (let i = 0; i < n; i++) {
      const t = f64[b + 2];
      m.set(stationIds[idx[c++]], t >= 0 ? { boardings: f64[b], alightings: f64[b + 1], transfers: t } : { boardings: f64[b], alightings: f64[b + 1] });
      b += 3;
    }
    return m;
  };
  return p.days.map((d) => {
    const lines = new Map<string, LineDemand>();
    for (const { id, n } of shown) {
      const ridersPerDay = f64[b++], fullestPct = f64[b++];
      const boardings = take64(n), fareX = take64(periods), baseX = take64(periods);
      const loads: Float32Array[] = [], board: Float32Array[] = [], alight: Float32Array[] = [], arrive: Float32Array[] = [];
      for (let q = 0; q < periods; q++) { loads.push(take32(2 * (n - 1))); board.push(take32(2 * n)); alight.push(take32(2 * n)); arrive.push(take32(2 * n)); }
      lines.set(id, { ridersPerDay, fullestPct, boardings, loads, board, alight, arrive, fareX, baseX });
    }
    let shareBoard: Map<string, ShareBoard> | undefined;
    if (shares.length) {
      shareBoard = new Map();
      for (const { id, n } of shares) {
        const board: Float32Array[] = [], alight: Float32Array[] = [], arrive: Float32Array[] = [];
        for (let q = 0; q < periods; q++) { board.push(take32(2 * n)); alight.push(take32(2 * n)); arrive.push(take32(2 * n)); }
        shareBoard.set(id, { board, alight, arrive });
      }
    }
    const stations = stationsOf(d.stations);
    const purposes = new Map<PurposeKey, PurposeDemand>();
    for (const [key, nStations] of d.purposes) {
      const pl: PurposeDemand["lines"] = new Map();
      for (const { id, n } of shown) {
        const ridersPerDay = f64[b++];
        const boardings = take64(n);
        const loads: Float32Array[] = [];
        for (let q = 0; q < periods; q++) loads.push(take32(2 * (n - 1)));
        pl.set(id, { ridersPerDay, boardings, loads });
      }
      purposes.set(key, { lines: pl, stations: stationsOf(nStations) });
    }
    const view: DemandView = { ...d.view, lines, ...(shareBoard ? { shareBoard } : {}), stations, purposes };
    // the network's alone, as `dayViewsOf` gives it
    const { fareSense: _, ...base } = view;
    const cities = new Map<CityId, DemandView>(d.cities.map(([id, x]) => [id, { ...base, tripsPerDay: x.tripsPerDay, railTripsPerDay: x.railTripsPerDay, trainShareByPeriod: x.trainShareByPeriod, split: x.split }]));
    return { view, cities, intercity: d.intercity };
  });
}

// ---------------------------------------------------------------- the sums worker's messages

export type ToSums =
  /** a bubble selection's longer trips: every worker's answer, in period order */
  | { kind: "icSel"; id: number; parts: Float64Array[]; ctx: SumsCtx }
  /** a station's or complex's: per member station, every worker's answer */
  | { kind: "icStation"; id: number; members: Float64Array[][]; ctx: SumsCtx }
  /** a bubble selection's commuters and everyday far end (`flowsBody`), dealt for the display under
   * every filter with the city's cells (`cells.key`; their `xy` the first time) */
  | { kind: "flows"; id: number; packed: Float32Array; parts: PurposePart[]; cells: { key: string; xy?: Float32Array } | null }
  /** a solve's views of each kind of day */
  | { kind: "days"; id: number; input: DayInput };
export type SumsAsk = ToSums extends infer M ? (M extends unknown ? Omit<M, "id"> : never) : never;
export interface FromSums { id: number; result: unknown; error?: string }
/** A "flows" answer: the far end, and per filter its far end dealt (`dealtCells`; null for none) */
export interface FlowsAnswer { body: Omit<Flows, "version" | "end">; dealt: [PurposeFilter, DealtCells | null][] | null }
