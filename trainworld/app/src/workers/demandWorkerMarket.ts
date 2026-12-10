// Regional market corridor books, market figures, purpose load splits and market part assignment for the demand worker (T-2374).

import { EverydayApi, IntercityApi } from "../wasm/demand/sim";
import { shareCode } from "../game/corridorShares";
import { REGISTRY, type CityId } from "../game/cities";
import { EVERYDAY_KEYS } from "../game/purposes";
import type { CorridorBook, CorridorRows } from "../game/demand";
import type { Cluster } from "./demandClusters";
import { ShownPop } from "./demandShown";
import { dropSpareParts, forget } from "./demandWorkerPacks";
import { cities, composedOf, everyday, inOrder, isEveryday, kindOf, marketOn, marketParts, newSum, spareParts, state, termOf, viewOf, type JobCluster, type PartSum, type Reader } from "./demandWorkerState";

/**
 * T-1008, T-2136: the market's corridor table (the pairs with longer trips or commutes, which depend on
 * neither the period nor the network; most of the market's place pairs have none) is held whole by
 * no one. The page gets its book once per key (game/demand.ts `CorridorBook`: the rows' count, a key
 * of all of it, each place's sums for the city view), asks a solving worker for a few places' rows
 * when a view needs them (`rowsFor`, from the WASM's own figures), and each period's rail comes by
 * corridor with its two places and share flying (`railMemo`). It was 118 MB on the page and as much
 * again to make in a worker on the New York save (8.5M rows in 2026-11, growing with the square of the
 * places). T-1204: the parts and compositions of one world share their corridors (`corridors_id`),
 * so its rows are worked out once for them all; T-1354: the book is made again for each composition
 * (`composedOf`), since its shares flying and on two lands are the open packs', so it never depends on
 * the order packs arrived in. T-2485: only the worker holding period 0's market sends it, any worker
 * once the page asks again (`corridorsAgain`).
 */
interface Book { id: number; comp: string | undefined; key: string; n: number; totals: Float64Array; own: Float64Array; apart: Float64Array }
let madeBook: Book | null = null;
const sentTables = new Set<string>();
/** the page asked for the books again (`corridorsAgain`): the next result with a market sends its own */
let tableAsked = false;
export function askCorridorsAgain() {
  sentTables.clear();
  tableAsked = true;
}
const sendsTable = (q: number) => tableAsked || (q === 0 && state.mkt.includes(0));
function corridorBook(p: IntercityApi): Book {
  const id = p.corridors_id(), comp = composedOf.get(p);
  if (madeBook?.id === id && madeBook.comp === comp) return madeBook;
  const np = REGISTRY.market.places.length;
  const s = p.table_summary(np);
  // (T-3509: the own rows' longer trips rounded to 32 bits, as the rows hold them)
  // (T-2216: each place's share of its own row between zones on two lands comes after, for the city view's No route)
  const own = s.slice(2 + 3 * np, 2 + 5 * np);
  for (let i = 0; i < own.length; i += 2) own[i] = Math.fround(own[i]);
  madeBook = { id, comp, key: `${s[0]}:${(s[1] >>> 0).toString(36)}`, n: s[0], totals: s.slice(2, 2 + 3 * np), own, apart: s.slice(2 + 5 * np, 2 + 6 * np) };
  railMemo.clear();
  return madeBook;
}
/** each corridor with rail under the book in hand: its two places and share flying (`shareCode`), or
 * null for one that is no table row (no trips, no commutes), which the page never counted */
const railMemo = new Map<number, [number, number, number] | null>();

/** T-2136: the table rows touching `place` (game/demand.ts `CorridorRows`), from the market whose
 * book has `key`; null when this worker holds no such market (not open yet, or another). */
export function rowsFor(key: string, place: number): CorridorRows | null {
  const b = madeBook;
  if (b?.key !== key) return null;
  const p = [state.intercity, ...marketParts.values()].find((x) => x && x.corridors_id() === b.id && composedOf.get(x) === b.comp);
  if (!p) return null;
  const v = p.place_rows(Uint32Array.of(place)), n = v.length / 7;
  const r: CorridorRows = { key, n, at: new Uint32Array(n), from: new Uint32Array(n), to: new Uint32Array(n), longer: new Float32Array(n), commute: new Float64Array(n), air: new Uint16Array(n), car: new Uint16Array(n) };
  for (let k = 0; k < n; k++) {
    r.at[k] = v[7 * k]; r.from[k] = v[7 * k + 1]; r.to[k] = v[7 * k + 2]; r.longer[k] = v[7 * k + 3]; r.commute[k] = v[7 * k + 4];
    r.air[k] = shareCode(v[7 * k + 5]); r.car[k] = shareCode(v[7 * k + 6]);
  }
  return r;
}

/** T-1008: period `q`'s corridor figures over the market's parts: the book, the period's shares
 * (the first part's that solved it; the trips are the same in every part) and the table rows with
 * rail, each part's own network's added up, by corridor ascending, six numbers each (corridor, rail
 * trips, commute rail legs, its two places, its share flying as a `shareCode`). */
function marketCorridors(parts: IntercityApi[], q: number) {
  if (!parts.length) return null;
  const made = corridorBook(parts[0]);
  let shares: number[] = [];
  const rail = new Map<number, [number, number]>();
  for (const p of parts) {
    const s = p.corridor_shares(q);
    if (!s.length) continue;
    if (!shares.length) shares = Array.from(s);
    const v = p.corridor_rail(q);
    for (let i = 0; i < v.length; i += 3) {
      const r = rail.get(v[i]);
      if (r) { r[0] += v[i + 1]; r[1] += v[i + 2]; } else rail.set(v[i], [v[i + 1], v[i + 2]]);
    }
  }
  const fresh = [...rail.keys()].filter((c) => !railMemo.has(c));
  if (fresh.length) {
    const at = parts[0].rows_at(Uint32Array.from(fresh));
    fresh.forEach((c, k) => railMemo.set(c, Number.isNaN(at[6 * k + 2]) ? null : [at[6 * k], at[6 * k + 1], shareCode(at[6 * k + 4])]));
  }
  const rows = [...rail.keys()].filter((c) => railMemo.get(c)).sort((a, b) => a - b);
  const out = new Float64Array(6 * rows.length);
  rows.forEach((c, k) => { const [r, cm] = rail.get(c)!, [a, b, air] = railMemo.get(c)!; out.set([c, r, cm, a, b, air], 6 * k); });
  let book: CorridorBook | undefined;
  if (!sentTables.has(made.key) && sendsTable(q)) {
    book = { key: made.key, n: made.n, totals: made.totals.slice(), own: made.own.slice(), apart: made.apart.slice() };
    sentTables.add(made.key);
    tableAsked = false;
  }
  return { corridorKey: made.key, corridorBook: book, corridorShares: shares.length >= 2 ? [shares[0], shares[1]] as [number, number] : undefined, corridorRail: out };
}

/**
 * T-4192: the market's parts with the one that answers what needs no network first. A part keeps the composition it
 * was made from while its key lasts, so parts can hold fewer packs than the market of every open pack (`intercity`),
 * which is what a reload composes every part from: a part of that composition goes first, else `intercity` itself,
 * answering as on no network (`bare`: no rail of its own, solved or not).
 */
function newestFirst(parts: IntercityApi[]): { parts: IntercityApi[]; bare: IntercityApi | null } {
  const comp = state.intercity && composedOf.get(state.intercity);
  if (!parts.length || !comp) return { parts, bare: null };
  const k = parts.findIndex((p) => composedOf.get(p) === comp);
  if (k === 0) return { parts, bare: null };
  if (k > 0) return { parts: [parts[k], ...parts.slice(0, k), ...parts.slice(k + 1)], bare: null };
  return { parts: [state.intercity!, ...parts], bare: state.intercity };
}
/**
 * T-409: the market's figures in period q over its parts (`jobClusters` order). Each part's rail
 * is its own network's; the trips, pairs and corridor trips need no network, so they are taken once,
 * from the newest composition (`newestFirst`). One part gives its own figures as they are.
 */
export function marketFigures(held: IntercityApi[], q: number) {
  const { parts, bare } = newestFirst(held);
  const of = (read: (p: IntercityApi) => Float64Array, rail: (i: number) => boolean) => {
    let out: number[] = [];
    for (const p of parts) {
      const v = read(p);
      if (!v.length) continue;
      if (!out.length) out = Array.from(v);
      else for (let i = 0; i < v.length; i++) if (rail(i)) out[i] += v[i];
    }
    return out;
  };
  // round, trips, rail, 0, ms, pairs, segments over seats, then the worst loads: the largest part's;
  // then the fare sensitivity (T-1300)
  const summary = of((p) => (p === bare ? p.bare_summary(q) : p.summary(q)), (i) => i === 2 || i === 4 || i === 6 || i >= 10);
  if (bare && summary.length) summary[0] = held.map((p) => p.summary(q)).find((v) => v.length)?.[0] ?? 0;
  if (parts.length > 1 && summary.length) for (const i of [7, 8, 9]) summary[i] = Math.max(...held.map((p) => p.summary(q)[i] ?? 0));
  // the longer trips, the commutes, the everyday pairs (T-1175), then (T-1229) the pairs by purpose,
  // four each: only the rail is a part's own
  const partSummary = (p: IntercityApi) => (p === bare ? p.bare_part_summary(q) : p.part_summary(q));
  const ps = of(partSummary, (i) => (i < 6 ? i % 2 === 1 : i >= 8 && (i - 8) % 4 === 1));
  // T-1175: the everyday pairs' walkers are every pair's with no rail (the first part's) less
  // those each part's rail takes (its own with no rail less its own), in all and for each purpose
  if (parts.length > 1 && ps.length >= 7) {
    const each = parts.map(partSummary).filter((v) => v.length >= 7);
    for (const [at, base] of [[6, 7], ...Array.from({ length: Math.max(0, (ps.length - 8) >> 2) }, (_, k) => [8 + 4 * k + 2, 8 + 4 * k + 3])]) {
      const b = each[0][base] ?? each[0][at];
      ps[at] = Math.max(0, b - each.reduce((s, v) => s + ((v[base] ?? b) - v[at]), 0));
    }
    if (summary.length) summary[3] = ps[6];
  }
  return {
    summary,
    parts: ps,
    ...marketCorridors(parts, q),
    // T-378: the same in every part
    elsewhere: parts.length ? Array.from(parts[0].elsewhere(q)) : [],
    everydayPlaces: everydayPlaces(parts, bare, q),
  };
}
/** T-3503: the everyday outings across a zone line by place in period q over the market's parts,
 * five numbers a place with any (place, legs, rail legs, walking legs, no-way legs): the legs and the walking
 * with no rail the same in every part, the rail each part's own and the walkers each part's rail takes. */
function everydayPlaces(parts: IntercityApi[], bare: IntercityApi | null, q: number): number[] {
  const out: number[] = [];
  for (const [p, [legs, rail, walk, , apart, apartRail]] of mergedEveryday(parts.map((p) => (p === bare ? p.bare_everyday_place_legs(q) : p.everyday_place_legs(q))))) out.push(p, legs, rail, Math.max(0, walk), Math.max(0, apart - apartRail));
  return out;
}
/** Each part's `everyday_place_legs` (or `everyday_partner_legs`) answer for one period as one by place: legs, rail, walking, walking with no
 * rail, then (T-2216) the legs between two lands and each part's rail on them. */
function mergedEveryday(answers: ArrayLike<number>[]): Map<number, [number, number, number, number, number, number]> {
  const by = new Map<number, [number, number, number, number, number, number]>();
  for (const v of answers) {
    for (let i = 0; i + 6 < v.length; i += 7) {
      const e = by.get(v[i]);
      if (!e) by.set(v[i], [v[i + 1], v[i + 2], v[i + 3], v[i + 4], v[i + 5], v[i + 6]]);
      else { e[1] += v[i + 2]; e[2] -= v[i + 4] - v[i + 3]; e[5] += v[i + 6]; }
    }
  }
  return by;
}
/** T-4610: one place's everyday outings across its lines over `periods`, by partner place: four numbers each
 * (place, legs, rail legs, walking legs), each part's rail added as `everydayPlaces` does. */
export function everydayPartners(held: IntercityApi[], periods: number[], place: number): Float64Array {
  const by = new Map<number, [number, number, number]>();
  const { parts, bare } = newestFirst(held);
  for (const q of periods) {
    for (const [p, [legs, rail, walk]] of mergedEveryday(parts.map((x) => (x === bare ? x.bare_everyday_partner_legs(q, place) : x.everyday_partner_legs(q, place))))) {
      const e = by.get(p) ?? by.set(p, [0, 0, 0]).get(p)!;
      e[0] += legs; e[1] += rail; e[2] += Math.max(0, walk);
    }
  }
  return Float64Array.from([...by].flatMap(([p, v]) => [p, ...v]));
}

/** T-4220: per zone of clusters `cs`, its commutes (`a`) and everyday layer (`e`) among their populations: its own, or
 * its stand-ins where it is frozen aside */
export function zonePops(cs: readonly JobCluster<Reader>[]): Map<CityId, { a?: Reader; e?: EverydayApi | ShownPop }> {
  const out = new Map<CityId, { a?: Reader; e?: EverydayApi | ShownPop }>();
  for (const c of cs) {
    const has = new Set<Reader>(c.pops);
    for (const id of c.cities) {
      const a = cities.get(id), e = everyday.get(id);
      out.set(id, { ...(a && has.has(a) ? { a } : {}), ...(e && has.has(e) ? { e } : {}) });
    }
    for (const p of c.pops) {
      if (!(p instanceof ShownPop) || p.kind === "market") continue;
      const id = p.key as CityId, z = out.get(id) ?? {};
      if (p.kind === "commute") z.a = p; else z.e = p;
      out.set(id, z);
    }
  }
  return out;
}

/**
 * A period's `seg`, `board` and `alight` split by trip purpose (T-158, demandProtocol `parts`):
 * work is every city's commutes, then the everyday layer's purposes, then the regional market's
 * longer trips. They add up to the result's totals; crowding is never split. Each cluster's route
 * nodes go to their place in the whole network's (T-326).
 */
export function purposeParts(q: number, nr: number, clusters: readonly JobCluster<Reader>[], regional: boolean, pick: (a: Reader) => boolean = () => true) {
  const days = clusters.flatMap((c) => c.pops.filter(isEveryday));
  // (T-3373 B: under the split, the purposes of the clusters' zones other workers hold too, so every part has the
  // blocks one worker holding them all would, and the market's outings go to them the same way)
  const elsewhere = clusters.flatMap((c) => c.cities.map((id) => state.planKinds.get(id) ?? 0));
  const kinds = Math.min(EVERYDAY_KEYS.length, Math.max(0, ...days.map((e) => e.purpose_count()), ...elsewhere));
  const keys: string[] = ["work", ...EVERYDAY_KEYS.slice(0, kinds)];
  if (regional) keys.push("longer");
  const seg = newSum(keys.length * nr), board = newSum(keys.length * nr), alight = newSum(keys.length * nr);
  // T-1373: the market's longer trips times their lean (`IntercityApi.lean_loads`), seg, board and
  // alight one after another; then (T-5958) the same three times their touristiness
  let lean: PartSum | undefined;
  for (const c of inOrder(clusters)) {
    // T-756: each population's route nodes go through its own view
    let map = c.nodeGlobal, m = map.length;
    const to = (p: Reader) => { map = viewOf(c, p).nodeGlobal; m = map.length; };
    const add = (out: PartSum, at: number, v: ArrayLike<number>, from = 0) => {
      if (v.length < from + m) return; // nothing solved for this population (no network)
      for (let r = 0; r < m; r++) out[at * nr + map[r]] += termOf(v[from + r]);
    };
    for (const a of inOrder(c.pops)) if (kindOf(a) === "commute" && pick(a)) { to(a); add(seg, 0, a.seg(q)); add(board, 0, a.board(q)); add(alight, 0, a.alight(q)); }
    for (const e of inOrder(c.pops)) {
      if (!isEveryday(e) || !pick(e)) continue;
      to(e);
      const v = e.part_loads(q), k1 = Math.min(kinds, e.purpose_count());
      if (v.length !== 3 * e.purpose_count() * m) continue;
      for (let k = 0; k < k1; k++) { add(seg, 1 + k, v, 3 * k * m); add(board, 1 + k, v, (3 * k + 1) * m); add(alight, 1 + k, v, (3 * k + 2) * m); }
    }
    if (regional && c.part && pick(c.part)) {
      const at = keys.length - 1, part = c.part;
      to(part);
      add(seg, at, part.seg(q)); add(board, at, part.board(q)); add(alight, at, part.alight(q));
      // T-276: the regional layer's commutes between zones are work: moved from longer trips to it
      const v = part.commute_loads(q);
      const move = (v: Float32Array, from: number, to: number) => {
        for (let r = 0; r < m; r++) {
          const g = map[r], s = termOf(v[from + r]), b = termOf(v[from + m + r]), a = termOf(v[from + 2 * m + r]);
          seg[to * nr + g] += s; seg[at * nr + g] -= s;
          board[to * nr + g] += b; board[at * nr + g] -= b;
          alight[to * nr + g] += a; alight[at * nr + g] -= a;
        }
      };
      if (v.length === 3 * m) move(v, 0, 0);
      // T-1175: its everyday outings across a zone line are their purposes', a block each
      const e = part.everyday_loads(q);
      if (e.length && e.length % (3 * m) === 0) for (let k = 0; k < Math.min(kinds, e.length / (3 * m)); k++) move(e, 3 * k * m, 1 + k);
      const l = part.lean_loads(q);
      if (l.length === 6 * m) {
        lean ??= newSum(6 * nr);
        for (let k = 0; k < 6; k++) for (let r = 0; r < m; r++) lean[k * nr + map[r]] += termOf(l[k * m + r]);
      }
    }
  }
  return { keys, seg, board, alight, ...(lean ? { lean } : {}) };
}

/**
 * T-409: a market part for every market cluster's key: the part that had the key, else one of the
 * newest composition whose key is gone (set up afresh), the composed market itself first, else a
 * new one beside it. Parts left over are freed (never the composed market itself), except (T-4640)
 * when `keepSpare` is set: solved parts of an older composition that match a newly assigned key
 * 1-to-1 by shared 6 km zone gids stay in `spareParts` through the edit's local stage and are
 * returned by new `marketKey`.
 */
export function assignParts(regional: IntercityApi, split: Cluster[], keepSpare = false): Map<string, IntercityApi> {
  const keys = [...new Set(split.filter((c) => c.market).map((c) => c.marketKey))];
  const removed: [string, IntercityApi][] = [...marketParts].filter(([k]) => !keys.includes(k)).map(([k, p]) => (marketParts.delete(k), [k, p]));
  const spare = removed.map(([, p]) => p);
  const used = new Set(marketParts.values());
  const usable = spare.filter((p) => p !== regional && regional.same_market(p));
  if (!used.has(regional)) usable.unshift(regional);
  const freshKeys: string[] = [];
  for (const k of keys) {
    if (marketParts.has(k)) continue;
    let p = usable.shift();
    if (!p) { p = regional.beside(); composedOf.set(p, composedOf.get(regional) ?? ""); }
    marketParts.set(k, p);
    used.add(p);
    if (!marketOn.has(p)) freshKeys.push(k);
  }
  const toFree: IntercityApi[] = [];
  for (const [k, p] of removed) {
    if (used.has(p) || p === regional) continue;
    if (keepSpare && !regional.same_market(p) && marketOn.has(p) && p.solved_mask() !== 0) {
      const prev = spareParts.get(k);
      if (prev && prev !== p && !used.has(prev) && prev !== regional) toFree.push(prev);
      spareParts.set(k, p);
    } else {
      toFree.push(p);
    }
  }
  if (toFree.length) forget([...new Set(toFree)]);
  const prevByKey = new Map<string, IntercityApi>();
  if (!keepSpare) {
    dropSpareParts();
    return prevByKey;
  }
  if (spareParts.size && freshKeys.length) {
    const byGid = new Map<string, string[]>();
    for (const k of keys) for (const g of k ? k.split(",") : []) {
      let list = byGid.get(g);
      if (!list) byGid.set(g, (list = []));
      list.push(k);
    }
    const freshSet = new Set(freshKeys);
    const hitsOfOld = new Map<string, Set<string>>();
    const hitsOfNew = new Map<string, Set<string>>();
    for (const [ok, op] of spareParts) {
      if (regional.same_market(op) || !marketOn.has(op) || op.solved_mask() === 0) continue;
      const hits = new Set<string>();
      for (const g of ok ? ok.split(",") : []) for (const nk of byGid.get(g) ?? []) hits.add(nk);
      hitsOfOld.set(ok, hits);
      for (const nk of hits) {
        let s = hitsOfNew.get(nk);
        if (!s) hitsOfNew.set(nk, (s = new Set()));
        s.add(ok);
      }
    }
    for (const [ok, hits] of hitsOfOld) {
      if (hits.size !== 1) continue;
      const [nk] = hits;
      if (!freshSet.has(nk) || hitsOfNew.get(nk)?.size !== 1) continue;
      prevByKey.set(nk, spareParts.get(ok)!);
    }
  }
  const matched = new Set(prevByKey.values());
  const unused: IntercityApi[] = [];
  for (const [ok, op] of [...spareParts]) {
    if (!matched.has(op)) { spareParts.delete(ok); unused.push(op); }
  }
  if (unused.length) {
    const live = new Set([...marketParts.values(), regional]);
    const drop = [...new Set(unused)].filter((p) => !live.has(p));
    if (drop.length) forget(drop);
  }
  return prevByKey;
}
