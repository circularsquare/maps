// T-1208, T-1210: demand's sums that need no WASM, done in the sums worker (demandSums.worker.ts)
// and on the main thread only where it fails: a solve's views of each kind of day, and a
// selection's commuters and longer trips and a station's from the workers' answers. Pure functions
// of their inputs, so the figures are the same wherever they run.

import { EVERYDAY_KEYS, isLong, LONG_LEGS, membersOf, PURPOSES, shownKey, type ModelPurpose, type PurposeFilter, type PurposeKey } from "../game/purposes";
import { CROSS_KINDS, PURPOSE_KEYS } from "../game/purposeTable";
import { PERIODS } from "../game/periods";
import { getWorldFrame, marketToWorld, type CityId } from "../game/cities";
import { splitOf } from "../game/types";
import { DEMAND_DAYS, type DemandDay } from "../game/days";
import type { Corridors, DemandView, FarEnd, Flows, IntercityDemand, IntercitySelection, IntercityStation, LineDemand, PlaceFlows, PlaceTrips, PurposeDemand, PurposeLine, StationDemand, ZoneTrips } from "../game/demand";
import type { DealtCells } from "../game/farChunks";
import { type BareFigures, type ExactParts, type FromDemand } from "./demandProtocol";
import { addInto, toF32 } from "./exactSum";
import { mergeEveryday } from "./selectionMerge";

/** A selection's numbers per far zone (sim `SEL_Z`): all and rail of the longer trips starting in the
 * selection and ending there, the same of the commutes (T-276), then per `CROSS_KINDS` kind
 * (T-1229) legs, rail and walking legs at the home end and at the activity end, then (T-7842) the
 * holiday part of the first four. */
export const SEL_Z = 12 + 6 * CROSS_KINDS.length;
/** T-2747: where a longer-trip answer's far zones start, with `m` market places. A selection
 * (`IntercityApi.selection_all_day`) has the matched share, 8 per place, the commutes 4 per place, the longer trips' holiday part 4 per place. A station has 6 per place.
 * Then the count of far zones the answer reaches, and each (global zone ascending) as its gid, x,
 * y, market place and its numbers (`SEL_Z`; a station's: riders starting, ending). */
export function intercityHead(kind: "icSel" | "icStation", m: number): number {
  return kind === "icSel" ? 1 + 16 * m : 6 * m;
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

/** What turns the market's numbers into the shown ones: the market's place count, and
 * for a selection the place it lies in (-1 none), each place's share of its longer trips not by rail
 * that fly and that drive on the corridor with that place (2 per place, NaN where the corridor has
 * none; null before any are known or with no place of its own: all by car), and each place's
 * registry centre as lon, lat (NaN for a place with no zone). */
export interface SumsCtx {
  places: number;
  own?: number;
  modes?: Float64Array | null;
  centres?: Float64Array;
}

/** The longer trips of a bubble selection from its summed answer `v` (game/demand.ts
 * `IntercitySelection`, T-118), less its version. */
export function selectionFlows(v: Float64Array, ctx: SumsCtx): Omit<IntercitySelection, "version"> {
  const world = getWorldFrame();
  // per place, 8 numbers after the matched share: starts (all, rail, x, y) then ends; then
  // (T-276) the commutes between zones per place: the legs of commuters living in the selection (by
  // where they work) and of those working there (by where they live), all and rail. Starts take the
  // first, ends the second. Per far zone row (`intercityRow`) at `r0 + w * z`: gid, x, y, market,
  // then the same of the longer trips (+4) and of the commutes (+8), then (T-1229, +12) the everyday
  // outings across a zone line per kind of `CROSS_KINDS`: (legs, rail legs, walking legs) of the
  // residents' outings and of those arriving. The holidays among the longer trips (T-7842), all and rail of the starts
  // and of the ends: per place after the commutes (`hol`), per far zone row at its `SEL_Z` last four (`r + SEL_Z`)
  const P = ctx.places;
  const tail = 1 + 8 * P, hol = 1 + 12 * P, h = intercityHead("icSel", P), nz = v[h], r0 = h + 1, w = intercityRow("icSel");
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
  const flows = (dir: number, purpose: PurposeFilter, kinds: number[]): PlaceFlows => {
    const commute = purpose === "all";
    // the legs of the longer trips at `v[at]` this purpose counts, `v[holidays]` of them holidays
    const long = (at: number, holidays: number): number => {
      if (purpose !== "all" && !isLong(purpose)) return 0;
      return LONG_LEGS * (purpose === "holidays" ? v[holidays] : purpose === "longer" ? v[at] - v[holidays] : v[at]);
    };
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
      const ca = commute ? v[tail + 4 * p + 2 * dir] ?? 0 : 0, cr = commute ? v[tail + 4 * p + 2 * dir + 1] ?? 0 : 0;
      const lo = long(o, hol + 4 * p + 2 * dir), lr = long(o + 1, hol + 4 * p + 2 * dir + 1);
      const x = cp.get(p);
      const a = lo + ca + (x?.[0] ?? 0), r = lr + cr + (x?.[1] ?? 0), w = x?.[2] ?? 0;
      const [pa, pc] = split(p, lo - lr);
      const c = pc + ca - cr + Math.max(0, (x?.[0] ?? 0) - (x?.[1] ?? 0) - w);
      all += a; rail += r; air += pa; car += c; walk += w;
      if (a > 0) {
        const at = lo > 0 ? marketToWorld(v[o + 2] / v[o], v[o + 3] / v[o]) : x ? marketToWorld(x[3] / x[0], x[4] / x[0]) : centre(p) ?? marketToWorld(0, 0);
        places.push({ place: p, all: a, rail: r, air: pa, car: c, ...(w > 0 ? { walk: w } : {}), ...at });
      }
    }
    for (let z = 0; z < nz; z++) {
      const r = r0 + w * z, l = r + 4 + 2 * dir, c = r + 8 + 2 * dir, hz = r + SEL_Z + 2 * dir;
      const e = cz.get(z);
      const a = long(l, hz) + (commute ? v[c] : 0) + (e?.[0] ?? 0);
      if (a > 0) zones.push({ ...marketToWorld(v[r + 1], v[r + 2]), place: v[r + 3], gid: v[r], all: a, rail: long(l + 1, hz + 1) + (commute ? v[c + 1] : 0) + (e?.[1] ?? 0), ...(e && e[2] > 0 ? { walk: e[2] } : {}) });
    }
    return { all, rail, air, car, ...(walk > 0 ? { walk } : {}), places: places.sort((a, b) => b.all - a.all), zones: zones.sort((a, b) => b.all - a.all) };
  };
  const every = CROSS_KINDS.map((_, i) => i);
  const byPurpose = new Map<PurposeKey, { starts: PlaceFlows; ends: PlaceFlows }>();
  for (const key of new Set<PurposeKey>(["holidays", "longer", ...CROSS_KINDS.map((k) => shownKey(EVERYDAY_KEYS[k]))])) {
    const ks = every.filter((i) => shownKey(EVERYDAY_KEYS[CROSS_KINDS[i]]) === key);
    const starts = flows(0, key, ks), ends = flows(1, key, ks);
    if (starts.all > 0 || ends.all > 0) byPurpose.set(key, { starts, ends });
  }
  return { starts: flows(0, "all", every), ends: flows(1, "all", every), matched: v[0], byPurpose };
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
      if (c > 0) places.push({ place: p, all: c, rail: c, air: 0, car: 0, ...marketToWorld(v![(2 + 2 * dir) * n + p] / c, v![(3 + 2 * dir) * n + p] / c) });
    }
    const zones: ZoneTrips[] = [];
    for (let z = 0; z < nz; z++) {
      const r = r0 + w * z, c = v![r + 4 + dir];
      if (c > 0) zones.push({ ...marketToWorld(v![r + 1], v![r + 2]), place: v![r + 3], gid: v![r], all: c, rail: c });
    }
    return { all: rail, rail, air: 0, car: 0, places: places.sort((a, b) => b.all - a.all), zones: zones.sort((a, b) => b.all - a.all) };
  };
  return { starts: flows(0), ends: flows(1) };
}

/** Each worker's `purposes` answer to a selection (`flowsAt`): its periods, the commutes' timing and
 * the everyday far end packed (demandProtocol `everyday`). */
export interface PurposePart { mask: number; work: Float32Array | null; everyday: Float32Array | null; keys: PurposeKey[] }

/** Where the commuters of a set of cells go (game/demand.ts `Flows`, T-098), less its version and
 * end, from the far end packed as `flows` answers (`p`) and every worker's `purposes` answer; null
 * where an answer is malformed or a period is missing. */
export function flowsBody(p: Float32Array, purposeParts: PurposePart[]): Omit<Flows, "version" | "end"> | null {
  purposeParts.sort((a, b) => a.mask - b.mask);
  const n = p[6];
  const at = (k: number) => p.subarray(7 + k * n, 7 + (k + 1) * n);
  const hasFarNone = p.length >= 9 + 5 * n;
  // (flows.rs: four legs inside the selection after the no-way parts)
  const inside = [0, 1, 2, 3].map((m) => 2 * p[9 + 5 * n + m]) as Flows["inside"];
  const result: Omit<Flows, "version" | "end"> = {
    inside,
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
  const byPurpose = new Map<PurposeKey, FarEnd>([["work", { inside, rail, walk, drive, none, cutRail, cutWalk, cutDrive, cutNone, cells: farCells, farRail, farWalk, farDrive, farNone }]]);
  result.byPurpose = byPurpose;
  let work: Float32Array | null = null;
  let purposeKeys: PurposeKey[] | null = null;
  // T-285, T-2256: each worker's everyday answer is packed (per purpose kind 30 timing values, m,
  // m far cells ascending, their rail, walk, drive and no-way legs), only the far cells reached
  const everyday: Float32Array[] = [];
  let mask = 0;
  for (const reply of purposeParts) {
    if (!reply.work) return null;
    if (purposeKeys && JSON.stringify(purposeKeys) !== JSON.stringify(reply.keys)) return null;
    purposeKeys = reply.keys;
    mask |= reply.mask;
    if (!work) work = reply.work.slice();
    else for (let k=0;k<work.length;k++) work[k] += reply.work[k];
    if (reply.everyday) everyday.push(reply.everyday);
  }
  if (mask !== (1 << PERIODS.length) - 1 || !work) return null;
  const purpose = (key: PurposeKey, values: Float32Array) => ({ key,
    outward: [0,1,2].map(m => Array.from(values.subarray(m*5,m*5+5))),
    returning: [0,1,2].map(m => Array.from(values.subarray(15+m*5,20+m*5))),
  });
  result.purposes.push(purpose("work", work));
  if (everyday.length) {
    const kinds = purposeKeys!.length;
    if (!kinds) return null;
    // per shown purpose (school counts university too, T-192): far-end legs by mode, and totals
    const merged = mergeEveryday(everyday, kinds, (kind) => (EVERYDAY_KEYS[kind] ? shownKey(EVERYDAY_KEYS[kind]) : null), result, [result.rail, result.walk, result.drive, result.none]);
    if (!merged) return null;
    merged.timing.forEach((t, kind) => result.purposes.push(purpose(purposeKeys![kind], t)));
    for (const [key, { far, total, inside }] of merged.shown)
      byPurpose.set(key as PurposeKey, { inside, rail: total[0], walk: total[1], drive: total[2], none: total[3], cutRail: 0, cutWalk: 0, cutDrive: 0, cutNone: 0, ...far });
    Object.assign(result, merged.far);
    result.inside = merged.inside.map((v, m) => v + inside[m]) as Flows["inside"];
    [result.rail, result.walk, result.drive, result.none] = merged.legs;
  }
  return result;
}

// ---------------------------------------------------------------- the views of each kind of day (T-1208)

/** The parts of a period's result (`FromDemand` "result") the day views read. */
export type DayResult = Pick<Extract<FromDemand, { kind: "result" }>, "summary" | "citySummary" | "cityParts" | "intercitySummary" | "intercityParts" | "corridorKey" | "corridorShares" | "corridorRail" | "everydayPlaces" | "seg" | "board" | "alight" | "arrive" | "loadOfCrush" | "fareX" | "baseX" | "xferIn" | "parts" | "fareSense"> & { corridorDay?: [number, number] };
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
    const cityParts = r.cityParts && Object.fromEntries(Object.entries(r.cityParts).map(([id, v]) => [id, [...v, ...new Array(Math.max(0, 4 * local.length - v.length)).fill(0)]])) as Record<CityId, number[]>;
    return { ...r, cityParts, parts: { ...p, keys: all, seg: lay(p.seg, from), board: lay(p.board, from), alight: lay(p.alight, from) },
      ...(e ? { exact: { ...e, parts: { ...e.parts, seg: lay(e.parts.seg, from), board: lay(e.parts.board, from), alight: lay(e.parts.alight, from) } } } : {}) };
  });
}

/** T-7606: a result with a hole that is shown all the same (`Solve.holed`), in place: what it lacks and every number that
 * is not one is 0, so all that is added up from it shows and pays 0 there. (The corridor book is every result's.) */
export function holeAsZero({ corridorBook: _, ...r }: PeriodResult) {
  const fix = (x: unknown) => {
    if (!x || typeof x !== "object") return;
    const o = x as Record<string, unknown>;
    for (const k in o) if (typeof o[k] !== "number") fix(o[k]); else if (!Number.isFinite(o[k])) o[k] = 0;
  };
  // (a population with no solve of the period gives its zone an empty row, `summary`'s 14 numbers)
  for (const row of Object.values(r.citySummary)) while (row.length < 14) row.push(0);
  fix(r);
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
  const { part: _p, fareRaw: _f, exact: _e, ...base } = first;
  const board = sum((r) => r.board, (e) => e.board)!;
  const arrive = sum((r) => r.arrive, (e) => e.arrive);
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

export function lookResults(looks: Map<CityId, BareFigures>): DayResult[] {
  const empty = new Float32Array(0);
  const keys = [...looks.values()].reduce<string[]>((keys, f) => f.keys.length > keys.length ? f.keys : keys, []);
  return PERIODS.map((_, q) => {
    const citySummary: Record<CityId, number[]> = {}, cityParts: Record<CityId, number[]> = {};
    const summary = [-1, 0, 0, 0];
    for (const [id, f] of looks) {
      citySummary[id] = f.summary[q];
      cityParts[id] = f.parts[q];
      for (const k of [1, 2, 3]) summary[k] += f.summary[q][k];
    }
    return { summary, citySummary, cityParts, intercitySummary: [], seg: empty, board: empty, alight: empty, loadOfCrush: empty,
      parts: { keys, seg: empty, board: empty, alight: empty } };
  });
}

/** A result's fields `DayResult` names, without the rest (the corridor table and modes are large and
 * read elsewhere). */
export function dayResultOf(r: DayResult): DayResult {
  const { summary, citySummary, cityParts, intercitySummary, intercityParts, corridorKey, corridorShares, corridorRail, everydayPlaces, seg, board, alight, arrive, loadOfCrush, fareX, baseX, xferIn, parts, fareSense } = r;
  return { summary, citySummary, cityParts, intercitySummary, intercityParts, corridorKey, corridorShares, corridorRail, everydayPlaces, seg, board, alight, arrive, loadOfCrush, fareX, baseX, xferIn, parts, fareSense };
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
  layout: { id: string; o: number; n: number; stops: string[]; back?: string[]; backOf?: string }[];
  res: DayResult[];
  dayTable: number[];
  peakHourFactor: number[];
  solved: CityId[];
  days: DemandDay[];
  noCorridors: boolean;
}

/** Asymmetric exact lines' return one-way rows are folded into their parent's line entry. */
type LayoutRow = DayInput["layout"][number];
export function foldedLayout(layout: LayoutRow[]): (LayoutRow & { returnRow?: LayoutRow })[] {
  if (!layout.some(x => x.backOf)) return layout;
  const parents = new Set(layout.map(x => x.id));
  const returns = new Map(layout.filter(x => x.backOf && parents.has(x.backOf)).map(x => [x.backOf!, x]));
  return layout.filter(x => !x.backOf || !returns.has(x.backOf)).map(x => returns.has(x.id) ? { ...x, returnRow: returns.get(x.id) } : x);
}

function rowCounts(n: number, back?: LayoutRow) {
  const nodes = n + (back?.n ?? n);
  return { nodes, count: back ? nodes : n };
}

function joinRuns(a: Float32Array, b: Float32Array) {
  const n = a.length / 2;
  const out = new Float32Array(n + b.length / 2);
  out.set(a.subarray(0, n));
  out.set(b.subarray(0, b.length / 2), n);
  return out;
}

function foldReturns(layout: LayoutRow[], lines: Map<string, LineDemand | PurposeLine>) {
  for (const { id, backOf, n } of layout) {
    if (!backOf) continue;
    const p = lines.get(backOf), s = lines.get(id);
    if (!p || !s) continue;
    p.ridersPerDay += s.ridersPerDay;
    p.boardings.push(...s.boardings);
    p.loads = p.loads.map((row, q) => joinRuns(row, s.loads[q]));
    p.backCount = n;
    if ("fullestPct" in p && "fullestPct" in s) {
      p.fullestPct = Math.max(p.fullestPct, s.fullestPct);
      for (let q = 0; q < p.loads.length; q++) {
        for (const key of ["board", "alight", "arrive"] as const) p[key]![q] = joinRuns(p[key]![q], s[key]![q]);
        const starts = new Float32Array(p.boardings.length);
        starts.set(p.tripStarts![q]);
        starts.set(s.tripStarts![q], p.boardings.length - n);
        p.tripStarts![q] = starts;
        p.fareX![q] += s.fareX![q];
        p.baseX![q] += s.baseX![q];
      }
    }
    lines.delete(id);
  }
}

/** A kind of day's corridors less their book (`Corridors.book`, kept on the main thread by its key);
 * null for none (`NO_CORRIDORS`). */
export type CorridorRail = Omit<Corridors, "book"> & { key: string };
/** A kind of day's views as `DayDemand`, before the zones open bare join the cities and the
 * corridors their book. */
export interface DayViews { view: DemandView; cities: Map<CityId, DemandView>; intercity: Omit<IntercityDemand, "corridors"> & { corridors: CorridorRail | null } }

/** A purpose's place in `day_factors()`'s order (`PURPOSE_KEYS`). */
const PURPOSE_INDEX = Object.fromEntries(PURPOSE_KEYS.map((k, i) => [k, i])) as Record<ModelPurpose, number>;
const PURPOSE_INDEX_COUNT = PURPOSE_KEYS.length;

/** A kind of day's load factor for purpose `key` in period `q` in `dayTable`. */
export function dayFactor(dayTable: ArrayLike<number>, day: DemandDay, key: ModelPurpose, q: number): number {
  const p = PURPOSE_INDEX[key] ?? 0;
  return dayTable[(day * PURPOSE_INDEX_COUNT + p) * PERIODS.length + q] ?? 1;
}

/** A kind of day's longer trips' lean sign (T-1373) and touristy tilt (T-5958) from `dayTable`'s
 * tail (`day_factors()`): both 0 on a weekday. */
export function dayWeights(dayTable: ArrayLike<number>, day: DemandDay): [number, number] {
  const at = DEMAND_DAYS.length * PURPOSE_INDEX_COUNT * (PERIODS.length + 1) + 2 * day;
  return [dayTable[at] ?? 0, dayTable[at + 1] ?? 0];
}

/** T-7842: of a weekday period's longer trips, the share that are holidays at each route node: a block of the nodes
 * each for segments, boardings and alightings, from `lean`'s blocks 6 to 8; null where the period was not split. Every
 * kind of day's longer trips are split by these. */
function holidayShares(r: DayResult): Float32Array | null {
  const p = r.parts, nr = r.seg.length, at = p ? p.keys.indexOf("longer") : -1;
  if (!p || at < 0 || p.lean?.length !== 9 * nr) return null;
  const out = new Float32Array(3 * nr), lean = p.lean;
  [p.seg, p.board, p.alight].forEach((longer, b) => {
    for (let j = 0; j < nr; j++) {
      const whole = longer[at * nr + j];
      if (whole > 0) out[b * nr + j] = Math.min(1, Math.max(0, lean[(6 + b) * nr + j] / whole));
    }
  });
  return out;
}

/**
 * The lines' and stations' riders by trip purpose (T-158), from every period's `parts`, laid out
 * as the totals are. A purpose no period reports is left out. Keyed by the shown purposes: school
 * counts university too (T-192, `membersOf`).
 */
function purposeDemand(layout: DayInput["layout"], res: DayResult[], holidays: (Float32Array | null)[]): Map<PurposeKey, PurposeDemand> {
  const out = new Map<PurposeKey, PurposeDemand>();
  for (const { key } of PURPOSES) {
    const members = membersOf(key);
    if (!res.some((r) => members.some((m) => r.parts?.keys.includes(m)))) continue;
    // T-7842: the longer trips are written as two, the holidays by each route node's share and the rest (Holidays has
    // no parts of its own, so the loop passes it by)
    const written: [PurposeKey, boolean | null][] = key === "longer" ? [["holidays", true], ["longer", false]] : [[key, null]];
    for (const [as, holiday] of written) {
      const lines: PurposeDemand["lines"] = new Map(), stations: PurposeDemand["stations"] = new Map();
      for (const { id, o, n, stops, back } of layout) {
        const boardings = stops.map(() => 0);
        const loads: Float32Array[] = [];
        const stAt = (s: string) => { let sd = stations.get(s); if (!sd) stations.set(s, (sd = { boardings: 0, alightings: 0 })); return sd; };
        res.forEach((r, q) => {
          const seg = new Float32Array(2 * (n - 1));
          loads.push(seg);
          const p = r.parts;
          if (!p) return;
          for (const m of members) {
            const at = p.keys.indexOf(m);
            if (at < 0) continue;
            const nr = p.seg.length / p.keys.length, base = at * nr, share = holidays[q];
            // route node `j`'s riders in `v`; `b`: `holidayShares`' block of it
            const of = (v: Float32Array, b: number, j: number) => {
              const x = v[base + j];
              if (holiday === null) return x;
              const h = x * (share?.[b * nr + j] ?? 0);
              return holiday ? h : x - h;
            };
            for (let k = 0; k < n; k++) {
              const a = o + k, b = o + 2 * n - 1 - k;
              const ba = of(p.board, 1, a), bb = of(p.board, 1, b), aa = of(p.alight, 2, a), ab = of(p.alight, 2, b);
              boardings[k] += ba + bb;
              // T-3348: run 1 may stop at a platform beside the stop
              const sa = stAt(stops[k]), sb = stAt(back?.[k] ?? stops[k]);
              if (sa === sb) {
                sa.boardings += ba + bb;
                sa.alightings += aa + ab;
              } else {
                sa.boardings += ba;
                sa.alightings += aa;
                sb.boardings += bb;
                sb.alightings += ab;
              }
            }
            for (let k = 0; k < n - 1; k++) {
              seg[k] += of(p.seg, 0, o + k);
              seg[n - 1 + k] += of(p.seg, 0, o + n + k);
            }
          }
        });
        lines.set(id, { ridersPerDay: boardings.reduce((x, y) => x + y, 0), boardings, loads });
      }
      foldReturns(layout, lines);
      out.set(as, { lines, stations });
    }
  }
  return out;
}

/** One period's figures (a city's or the market's summary) on another kind of day: its trips, rail, walked and no-way
 * trips the sums of its purposes' rows of the four (`purposeRows`, in `keys` order), each times its purpose's factor. */
export function summaryOnDay(s0: number[], rows: number[], keys: readonly string[], factor: (key: string) => number): number[] {
  const s = s0.slice();
  if (!s.length) return s; // no market open
  s[1] = s[2] = s[3] = s[13] = 0;
  for (let i = 0; 4 * i < rows.length; i++) {
    const f = factor(keys[i]);
    s[1] += rows[4 * i] * f; s[2] += rows[4 * i + 1] * f; s[3] += rows[4 * i + 2] * f; s[13] += rows[4 * i + 3] * f;
  }
  return s;
}

/**
 * One period's result as it is on another kind of day (T-260): each purpose's riders times its
 * load factor, the totals their sum, the mode split from each city's purposes the same way, the
 * market's trips and corridors by its own factor. The busiest-hour load of crush follows the
 * segment's riders. Route and mode choices are the weekday's (docs/demand-runtime.md "Kinds of day").
 */
function dayResult(dayTable: ArrayLike<number>, r: DayResult, q: number, day: DemandDay): DayResult {
  const p = r.parts;
  if (!p || !dayTable.length) return r;
  const factor = (key: string) => dayFactor(dayTable, day, key as ModelPurpose, q);
  const nr = r.seg.length;
  const seg = new Float32Array(nr), board = new Float32Array(nr), alight = new Float32Array(nr);
  const ps = new Float32Array(p.seg.length), pb = new Float32Array(p.board.length), pa = new Float32Array(p.alight.length);
  // T-1373: a rush day's longer trips lean out of big places going out and back coming back;
  // T-5958: a weekend's and an away day's lean towards touristy places
  const [sign, tilt] = dayWeights(dayTable, day);
  const lean = (sign || tilt) && p.lean?.length === 9 * nr ? p.lean : null;
  // the weekday's riders added up from the same parts as the day's, never `r.seg`: a market window clamps the totals
  // and the parts apart (`applyWindow`), and a total near 0 under parts that are not would blow up the ratios below
  const seg0 = new Float64Array(nr), board0 = new Float64Array(nr);
  p.keys.forEach((key, i) => {
    const f = factor(key);
    const l = key === "longer" ? lean : null;
    for (let j = 0, o = i * nr; j < nr; j++, o++) {
      seg0[j] += p.seg[o]; board0[j] += p.board[o];
      if (l) {
        const t = 3 * nr;
        ps[o] = (Math.max(0, p.seg[o] + sign * l[j]) + tilt * l[t + j]) * f;
        pb[o] = (Math.max(0, p.board[o] + sign * l[nr + j]) + tilt * l[t + nr + j]) * f;
        pa[o] = (Math.max(0, p.alight[o] + sign * l[2 * nr + j]) + tilt * l[t + 2 * nr + j]) * f;
      } else {
        ps[o] = p.seg[o] * f; pb[o] = p.board[o] * f; pa[o] = p.alight[o] * f;
      }
      seg[j] += ps[o]; board[j] += pb[o]; alight[j] += pa[o];
    }
  });
  // the fare curve's extra follows the riders on the stretch where it is counted (T-1516)
  const withRiders = (v: number, j: number) => (seg0[j] > 0 ? (v * seg[j]) / seg0[j] : 0);
  const loadOfCrush = r.loadOfCrush.map(withRiders), fareX = r.fareX?.map(withRiders), baseX = r.baseX?.map(withRiders);
  // T-1255: the riders coming to a platform follow its boardings
  const arrive = r.arrive?.map((v, j) => (board0[j] > 0 ? (v * board[j]) / board0[j] : v));
  const citySummary: Record<CityId, number[]> = {};
  for (const [id, s0] of Object.entries(r.citySummary)) {
    const cp = r.cityParts?.[id];
    citySummary[id] = cp ? summaryOnDay(s0, cp, p.keys, factor) : s0.slice();
  }
  const fl = factor("longer"), fw = factor("work");
  const intercitySummary = summaryOnDay(r.intercitySummary, r.intercityParts ?? [], PURPOSE_KEYS, factor);
  const intercityParts = r.intercityParts?.map((v, i) => v * factor(PURPOSE_KEYS[i >> 2]));
  const everydayPlaces = r.everydayPlaces?.map((v, i, rows) => (i % 6 < 2 ? v : v * factor(PURPOSE_KEYS[rows[i - (i % 6) + 1]])));
  const summary = r.summary.slice();
  summary[1] = summary[2] = summary[3] = 0;
  for (const v of [...Object.values(citySummary), intercitySummary]) for (const k of [1, 2, 3]) summary[k] += v[k] ?? 0;
  // T-1300: the fare sensitivity follows the rail trips, local and the market's
  const railOf = (s: Record<CityId, number[]>) => Object.values(s).reduce((a, v) => a + (v[2] ?? 0), 0);
  const by = (day: number, raw: number) => (raw > 0 ? day / raw : 1);
  const fareSense = r.fareSense && [r.fareSense[0] * by(railOf(citySummary), railOf(r.citySummary)), r.fareSense[1] * by(intercitySummary[2] ?? 0, r.intercitySummary[2] ?? 0), r.fareSense[2], r.fareSense[3]] as [number, number, number, number];
  // the corridors keep the weekday's numbers and their factors, applied as `dayCorridors` adds them (T-789)
  return { ...r, fareSense, seg, board, alight, arrive, loadOfCrush, fareX, baseX, citySummary, intercitySummary, intercityParts, corridorDay: [fl, fw], everydayPlaces, summary, parts: { keys: p.keys, seg: ps, board: pb, alight: pa } };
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
function dayViewsOf(input: DayInput, day: DemandDay, res: DayResult[], holidays: (Float32Array | null)[]): DayViews {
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
    const fareX: number[] = [], baseX: number[] = [], tripStarts: Float32Array[] = [];
    res.forEach((r, q) => {
      let fx = 0, bx = 0;
      if (r.fareX) for (let k = o; k < o + 2 * n; k++) fx += r.fareX[k];
      if (r.baseX) for (let k = o; k < o + 2 * n; k++) bx += r.baseX[k];
      fareX.push(fx);
      baseX.push(bx);
      const starts = new Float32Array(n);
      tripStarts.push(starts);
      for (let k = 0; k < n; k++) {
        // stop k is route node o + k on run 0 and o + n + (n - 1 - k) on run 1
        const a = o + k, b = o + 2 * n - 1 - k;
        boardings[k] += r.board[a] + r.board[b];
        // T-3348: run 1 may stop at a platform beside the stop
        const sa = st(stops[k]), sb = st(back?.[k] ?? stops[k]), x = day * r.board.length;
        const ta = withXfer ? r.xferIn![x + a] : 0, tb = withXfer ? r.xferIn![x + b] : 0;
        starts[k] = Math.max(0, r.board[a] + r.board[b] - ta - tb);
        if (sa === sb) {
          sa.boardings += r.board[a] + r.board[b];
          sa.alightings += r.alight[a] + r.alight[b];
          if (withXfer) sa.transfers = (sa.transfers ?? 0) + ta + tb;
        } else {
          sa.boardings += r.board[a];
          sa.alightings += r.alight[a];
          sb.boardings += r.board[b];
          sb.alightings += r.alight[b];
          if (withXfer) {
            sa.transfers = (sa.transfers ?? 0) + ta;
            sb.transfers = (sb.transfers ?? 0) + tb;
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
    lines.set(id, { ridersPerDay: boardings.reduce((x, y) => x + y, 0), fullestPct: Math.round(100 * fullest), boardings, tripStarts, loads, board, alight, arrive, fareX, baseX });
  }
  foldReturns(input.layout, lines);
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
    stations,
    purposes: purposeDemand(input.layout, res, holidays),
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
  // T-3503: each place's everyday outings across a zone line: legs, rail legs, walking legs, (T-2216) legs with no way
  const everydayAt = new Map<number, [number, number, number, number]>();
  for (const r of res) {
    interTrips += r.intercitySummary[1] ?? 0; interRail += r.intercitySummary[2] ?? 0;
    commuteTrips += r.intercityParts?.[0] ?? 0; commuteRail += r.intercityParts?.[1] ?? 0;
    const e = r.everydayPlaces ?? [];
    for (let i = 0; i < e.length; i += 6) {
      const t = everydayAt.get(e[i]) ?? everydayAt.set(e[i], [0, 0, 0, 0]).get(e[i])!;
      t[0] += e[i + 2]; t[1] += e[i + 3]; t[2] += e[i + 4]; t[3] += e[i + 5];
    }
  }
  const everyday = [...everydayAt].sort((x, y) => x[0] - y[0]).flatMap(([p, t]) => [p, ...t]);
  // T-1300: the day's fare sensitivity, with the rail trips it is of; packed with the view's skeleton
  if (res.every((r) => r.fareSense)) {
    const sum = (i: number) => res.reduce((a, r) => a + r.fareSense![i], 0);
    const reach = (i: number, j: number) => { const d = sum(i); return d < 0 ? res.reduce((a, r) => a + r.fareSense![i] * (r.fareSense![j] ?? 1), 0) / d : 1; };
    network.fareSense = { local: sum(0), market: sum(1), localReach: reach(0, 2), marketReach: reach(1, 3), marketRail: interRail };
  }
  return { view: network, cities, intercity: { version: input.version, round: input.round, tripsPerDay: interTrips, railTripsPerDay: interRail, commuteTripsPerDay: commuteTrips, commuteRailPerDay: commuteRail, corridors: input.noCorridors ? null : dayCorridors(res), everyday } };
}

/** T-260: each asked kind of day's views: the weekday is the solve itself; a weekend is worked out
 * from it, purpose by purpose. */
export function dayViews(input: DayInput): DayViews[] {
  // (from the weekday: a day's result carries no `lean`)
  const holidays = input.res.map(holidayShares);
  return input.days.map((day) => dayViewsOf(input, day, day === 0 ? input.res : input.res.map((r, q) => dayResult(input.dayTable, r, q, day)), holidays));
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
    view: Omit<DemandView, "lines" | "stations" | "purposes">;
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
  const shown = foldedLayout(layout);
  let n32 = 0, n64 = 0, nIdx = 0;
  for (const d of views) {
    const { lines, stations, purposes } = d.view;
    for (const { id } of shown) {
      const l = lines.get(id)!;
      n64 += 2 + l.boardings.length + l.fareX!.length + l.baseX!.length;
      for (let q = 0; q < periods; q++) n32 += l.loads[q].length + l.board![q].length + l.alight![q].length + l.arrive![q].length + l.tripStarts![q].length;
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
    const { lines, stations, purposes, ...view } = d.view;
    for (const { id } of shown) {
      const l = lines.get(id)!;
      f64[b++] = l.ridersPerDay; f64[b++] = l.fullestPct;
      put64(l.boardings);
      put64(l.fareX!);
      put64(l.baseX!);
      for (let q = 0; q < periods; q++) { put32(l.loads[q]); put32(l.board![q]); put32(l.alight![q]); put32(l.arrive![q]); put32(l.tripStarts![q]); }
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
/** `packDays`' views as they were, yielded one kind of day at a time. */
export function* unpackDays(p: PackedDays, layout: DayInput["layout"], periods: number): Generator<DayViews> {
  const shown = foldedLayout(layout);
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
  for (const d of p.days) {
    const lines = new Map<string, LineDemand>();
    for (const { id, n, returnRow } of shown) {
      const { nodes, count } = rowCounts(n, returnRow);
      const ridersPerDay = f64[b++], fullestPct = f64[b++];
      const boardings = take64(count), fareX = take64(periods), baseX = take64(periods);
      const loads: Float32Array[] = [], board: Float32Array[] = [], alight: Float32Array[] = [], arrive: Float32Array[] = [];
      const tripStarts: Float32Array[] = [];
      for (let q = 0; q < periods; q++) { loads.push(take32(nodes - 2)); board.push(take32(nodes)); alight.push(take32(nodes)); arrive.push(take32(nodes)); tripStarts.push(take32(count)); }
      lines.set(id, { ...(returnRow && { backCount: returnRow.n }), ridersPerDay, fullestPct, boardings, tripStarts, loads, board, alight, arrive, fareX, baseX });
    }
    const stations = stationsOf(d.stations);
    const purposes = new Map<PurposeKey, PurposeDemand>();
    for (const [key, nStations] of d.purposes) {
      const pl: PurposeDemand["lines"] = new Map();
      for (const { id, n, returnRow } of shown) {
        const { nodes, count } = rowCounts(n, returnRow);
        const ridersPerDay = f64[b++];
        const boardings = take64(count);
        const loads: Float32Array[] = [];
        for (let q = 0; q < periods; q++) loads.push(take32(nodes - 2));
        pl.set(id, { ...(returnRow && { backCount: returnRow.n }), ridersPerDay, boardings, loads });
      }
      purposes.set(key, { lines: pl, stations: stationsOf(nStations) });
    }
    const view: DemandView = { ...d.view, lines, stations, purposes };
    // the network's alone, as `dayViewsOf` gives it
    const { fareSense: _, ...base } = view;
    const cities = new Map<CityId, DemandView>(d.cities.map(([id, x]) => [id, { ...base, tripsPerDay: x.tripsPerDay, railTripsPerDay: x.railTripsPerDay, trainShareByPeriod: x.trainShareByPeriod, split: x.split }]));
    yield { view, cities, intercity: d.intercity };
  }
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
