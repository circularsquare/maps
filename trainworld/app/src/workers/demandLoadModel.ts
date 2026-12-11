// The model behind the demand pool's loading bar and its time estimates: the crowding rounds, what opening a pack and a solve
// are expected to cost, the last solve remembered by this browser, and the names of a load's items (T-243, T-1195, T-4650).
// workers/demandProgress.ts reads it for the bar; demandClient.ts for the same estimates elsewhere.

import { activeCity, type CityId } from "../game/cities";
import { editLeftOf, editPrior } from "../game/editLeft";
import { LATER_GUESS, loadPace } from "../game/loadBar";
import { MARKET } from "./demandCache";
import { EARLY_ROUND } from "./demandProtocol";
import type { LoadLog, Service, Solve } from "./demandClient";

export { EARLY_ROUND };

/**
 * Crowding rounds after the free-flow estimate (T-022, notes/T-022.md). Each lands as its own
 * update. One round leaves the worst segment at its most overloaded (the first round moves half
 * the riders a penalty pushes, all at once); by the third a player-sized network moves under 1% a
 * round and New York's real network under 10%.
 */
export const ROUNDS = 3;
/**
 * A load's solve is done, for the loading bar, once this round is published: the free-flow
 * estimate (T-172; a city opened by a pan or a station reaching it). The crowding rounds then
 * refine it in the background, as after any edit.
 */
export const READY_ROUND = 0;
/**
 * A loaded game's clock runs, and its loading card goes, once the zone in view has reached
 * `EARLY_ROUND` (two crowding rounds, T-2879), then refines to `ROUNDS` (3) in the background;
 * or (T-421) that of the zone's cluster solved ahead of the rest (T-402), the other zones then
 * showing their own loading bars until the solve's final (`released`). The cached result of the
 * last time the game was open (T-328) releases it once the network is in (T-2560: `cacheDone`).
 * A viewed zone open bare is final from its opening (T-351: `holdDone`).
 */
export const HOLD_ROUND = EARLY_ROUND;
/**
 * The model behind the loading bar's stages (T-243, T-1195, game/loadBar.ts) when the slot's last
 * load is not remembered, measured on Anita's desktop (notes/T-243.md, T-793, T-889): opening a city
 * pack 450 ms plus 220 ms per MB of its .bin, the market packs 20 ms per MB and one composition for them all,
 * scaled by how this browser's last load compared (`loadPace`); a download's length is its own rate
 * so far; a game load's solve from SOLVE_FIT, scaled by this browser's last game solve against it
 * (T-1479); any other load's first estimate 1 s plus 3.5 ms per line stop, scaled by this browser's
 * last solve of the zone in view (LAST_SOLVE). The solve re-measures itself round by round (`solveStage`).
 */
export const OPEN_MS_PER_MB = { city: 220, market: 20 };
/** T-2552: a game solve shorter than this says nothing of this browser's pace on a big one, nor of its later rounds
 * against its first (a new game's empty network: 4.5 s against the model's 34 s, which then put an 81-zone save's
 * solve at a third of its time) */
export const PACE_SOLVE_MS = 10000;
/** a solve's setup in its workers (set_network, before its first period), the longest of those reported */
export const setupOf = (s: Solve) => s.setupMs.reduce((m, x) => Math.max(m, x ?? 0), 0);
/** T-3876: a solve's time left by its workers' units (`editLeft`, as the status tag's hover has it), or null while
 * a worker has not said, or can't tell yet; the load model's estimate stands in then */
export function unitsLeft(s: Solve, n: number, now: number, part: "all" | "view" = "all"): number | null {
  return unitsBound(s, n, now, part)?.ms ?? null;
}
/** T-4264: the same, and whether the units bound it (`editLeftOf`): only then may a bar pass half on it */
export function unitsBound(s: Solve, n: number, now: number, part: "all" | "view" = "all"): { ms: number; bounded: boolean; proven: boolean } | null {
  const w = s.work;
  if (!w || n < 1) return null;
  for (let k = 0; k < n; k++) if (!w[k]) return null;
  const r = editLeftOf(w.slice(0, n), now, { ...editPrior, ...(s.barrier ? { tailMs: LOAD_TAIL_MS } : {}), lateRate: loadPace().lateRate || (s.barrier ? LATE_RATE_GUESS : undefined) }, part);
  if (!r) return null;
  if (r.bounded) s.unitsBounded = true;
  return { ...r, proven: !!s.unitsBounded };
}
/** T-4211: with no load timed here, the later rounds' units' ms a population over the first round's (New York: 1.06-1.17 on 1 worker). The first late
 * round's units alone run at about twice the first round's, so with no total in mind the rounds after it were priced at that: 2.4x the real wait at the first late unit on 3 workers */
export const LATE_RATE_GUESS = 1.1;
/** T-4211: a load's solve ends in its final soon after its last unit (1.1 s on the Asia save; an edit's whole figures take 2-15 s), so the
 * edit-solve tail of 5 s as a guess put the last 15 s of a load at 1.5-2x the real wait */
export const LOAD_TAIL_MS = 1500;
/** T-4211: this solve's later rounds' units' ms a population over the first round's, as the workers timed them (the mean of
 * the workers that ran both), or null before a unit of a later round has ended */
export function lateRateOf(s: Solve, n: number): number | null {
  const r: number[] = [];
  for (let k = 0; k < n; k++) { const w = s.work?.[k]; const late = w?.sizeMsLate?.[1] ?? 0; if (w && w.sizeMs[1] > 0 && late > 0) r.push(late / w.sizeMs[1]); }
  return r.length ? r.reduce((a, b) => a + b, 0) / r.length : null;
}
/** T-1195: and each city pack 450 ms besides its size (China's 169 packs took three times what their
 * MB alone gave, New York's 5 and the world save's 21 matched it) */
export const OPEN_CITY_MS = 450;
/** composing the market from the packs opened together, nearly the same for one pack as for forty
 * (0.7 s for one of Japan's, 1.5 s for 45, 1.4-3.6 s for the world save's 22-39; T-889), shared out
 * among a load's market packs */
export const OPEN_MARKET_MS = 1500;
export const SOLVE_MS = { base: 1000, perStop: 3.5 };
/** T-1479 (T-890): a game load's solve stage, from its network reaching demand's packs open to the card
 * going: fitted on the real New York save (5 zones, 1,756 stops, 59 s), all-China (171, 2,363, 103 s)
 * and Japan (45, 10,320, 880 s), notes/T-1479.md: Japan's tenfold time for four times New York's stops
 * takes the square of the stops. */
const SOLVE_FIT = { base: 34_000, perZone: 148, perStop2: 0.00788 };
/** the solving workers those loads ran on (Auto on her desktop; the bench's New York and Tokyo, on 3, still land within 0.8-1.0 of it) */
export const SOLVE_FIT_WORKERS = 3;
export const solveModelMs = (stops: number, zones: number) => SOLVE_FIT.base + SOLVE_FIT.perZone * zones + SOLVE_FIT.perStop2 * stops * stops;
/** a pack whose size is not known yet (its download has not started): about a mid-sized city */
export const GUESS_BYTES = 6e6;
const LAST_SOLVE = "anitabuilder-load-solve";
/** T-377: a zone's market pack as a load item, "market:<zone>" */
export const marketItem = (id: CityId) => MARKET + id;
export const isMarket = (item: string) => item.startsWith(MARKET);
export const marketZone = (item: string) => item.slice(MARKET.length) as CityId;
const solveModel = (stops: number) => SOLVE_MS.base + SOLVE_MS.perStop * stops;
/** T-793: the periods each solving worker takes in turn (5 periods on 3 workers: 2); SOLVE_MS was
 * measured with one each, so a game with no remembered solve expects that many times as long */
export let solveWaves = 1;
/** (a live binding: only this module sets it) */
export const setSolveWaves = (n: number) => { solveWaves = n; };
/** T-347: until a load has timed its final round, the final is guessed at this many first estimates */
export const FINAL_FACTOR = 1 + ROUNDS * LATER_GUESS;
/** `finalMs`: to the card going (T-421: the zone in view's final); `allMs`: to the solve's final */
interface SolveRecord { ms: number; stops: number; finalMs?: number; allMs?: number }
/** T-793: the record of the zone in view, else the last one made: a Tokyo solve takes three times a New
 * York one of the same stops, so games in different zones do not share one. */
function lastSolve(): SolveRecord | null {
  try {
    const v = JSON.parse(localStorage.getItem(LAST_SOLVE) || "null");
    const r = v?.by?.[activeCity.peek()] ?? v;
    return r && r.ms > 0 && r.stops >= 0 ? r : null;
  } catch { return null; }
}
export function rememberSolve(ms: number, stops: number, finalMs?: number, allMs?: number) {
  // (T-884: an empty game's solve, the market alone, would stand in for every zone with no record)
  if (stops <= 0) return;
  try {
    const rec: SolveRecord = { ms, stops, ...(finalMs ? { finalMs } : {}), ...(allMs ? { allMs } : {}) };
    const city = activeCity.peek();
    const by: Record<string, SolveRecord> = {};
    for (const [k, v] of Object.entries(JSON.parse(localStorage.getItem(LAST_SOLVE) || "null")?.by ?? {}).slice(-7)) if (k !== city) by[k] = v as SolveRecord;
    by[city] = rec;
    localStorage.setItem(LAST_SOLVE, JSON.stringify({ ...rec, by }));
  } catch { /* storage unavailable */ }
}
/** T-793: the stops a game is guessed to have until its network arrives, with no solve remembered */
const GUESS_STOPS = 1000;
/** Expected ms from a solve's start to its first estimate, or (`toFinal`, T-347) to the card going,
 * or ("all") to the solve's final; `stops` null = the network is not known yet. */
export function solveEstimate(stops: number | null, toFinal: boolean | "all" = false): number {
  const last = lastSolve();
  const n = stops ?? last?.stops ?? GUESS_STOPS;
  const final = toFinal === "all" ? last?.allMs ?? last?.finalMs : last?.finalMs;
  const ms = last ? (toFinal ? final ?? last.ms * FINAL_FACTOR : last.ms) * solveModel(n) / solveModel(last.stops) : solveModel(n) * solveWaves * (toFinal ? FINAL_FACTOR : 1);
  return ms;
}
/** The stops of every line, the size a solve's time is estimated by */
export const stopCount = (svc: Service) => svc.lines.reduce((n, l) => n + l.stops.length, 0);
/** the newest load matching `f` (a pack can be opened, closed and opened again) */
export const lastLoad = (loads: LoadLog[], f: (l: LoadLog) => boolean) => { for (let i = loads.length - 1; i >= 0; i--) if (f(loads[i])) return loads[i]; return undefined; };
