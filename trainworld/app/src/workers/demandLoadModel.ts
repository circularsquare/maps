// The model behind the demand pool's loading bar and its time estimates: the crowding rounds, what opening a pack and a solve
// are expected to cost, and the names of a load's items (T-243, T-1195, T-4650).
// workers/demandProgress.ts reads it for the bar; demandClient.ts for the same estimates elsewhere.

import { getWorldFrame, type CityId } from "../game/cities";
import { editLeftOf, editPrior } from "../game/editLeft";
import { cityMs, dealt, groupMs, loadLeft, newTally, startSpeed, type Sizes } from "../game/loadLeft";
import { zoneAt } from "../game/zones";
import { MARKET } from "./demandCache";
import { marketZonesNear } from "./demandClusters";
import { MARKET_UNIT, PERIOD_COST } from "./demandPlan";
import { EARLY_ROUND } from "./demandProtocol";
import type { DemandClient, LoadLog, Service, Solve } from "./demandClient";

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
 * What a zone opened on its own waits for before its solve (T-243, T-1195), measured on Anita's desktop (notes/T-243.md,
 * T-793, T-889): opening a city pack 450 ms plus 220 ms per MB of its .bin, the market packs 20 ms per MB and one
 * composition for them all; a download's length is its own rate so far. A game load's opening is game/loadLeft.ts
 * `openingMs`, and every whole solve's time `wholeLeft`.
 */
export const OPEN_MS_PER_MB = { city: 220, market: 20 };
/** T-2552: a game solve shorter than this says nothing of this browser's speed on a big one (`rememberSpeed`) */
export const PACE_SOLVE_MS = 10000;
/** T-3876: an edit's solve's time left by its workers' units (`editLeft`, as the status tag's hover has it), or null
 * while a worker has not said, or can't tell yet */
export function unitsLeft(s: Solve, n: number, now: number) {
  const w = s.work;
  if (!w || n < 1) return null;
  for (let k = 0; k < n; k++) if (!w[k]) return null;
  return editLeftOf(w.slice(0, n), now, editPrior);
}

/** T-7916: where a network's stations are and which of them each line stops at, all `loadSizes` needs: a service's, or a
 * loading save's before its network is worked out */
export interface Layout { stations: readonly { x: number; y: number }[]; lines: readonly (readonly number[])[] }
const layouts = new WeakMap<Service, Layout>();
function layoutOf(svc: Service): Layout {
  let l = layouts.get(svc);
  if (!l) {
    const at = new Map(svc.stations.map((s, i) => [s.id, i]));
    // (a line whose way back stops elsewhere is solved as two one-way lines, `packService`)
    const lines = svc.lines.flatMap((x) => [x.stops, ...(x.backRun ? [x.backRun.stops] : [])]).filter((stops) => stops.every((s) => at.has(s)));
    layouts.set(svc, (l = { stations: svc.stations, lines: lines.map((stops) => stops.map((s) => at.get(s)!)) }));
  }
  return l;
}
// A running solve and a newly reached city can need different zone sets on the same layout every tick.
const sizesOf = new WeakMap<Layout, { zones: string; sizes: Sizes }[]>();
/**
 * T-7916: the guessed size of each piece of a whole solve of `net` covering `zones` (game/loadLeft.ts `Sizes`): a city's
 * by the stations in it, the line stops within its riders' reach (each line from the stop before its first there to the
 * one after its last) and the trips they can serve (`trips`), a group's by its stations and line stops. Two stations are
 * in one group where a line stops at both or both are in one zone's reach, as the workers' clusters are (`splitClusters`).
 */
export function loadSizes(net: Layout, zones: Iterable<CityId>, trips: (id: CityId) => number): Sizes {
  const ids = new Set(zones), key = [...ids].join(), recent = sizesOf.get(net) ?? [];
  const had = recent.find((entry) => entry.zones === key);
  if (had) return had.sizes;
  const lines = net.lines.filter((l) => l.length > 1);
  const f = getWorldFrame(), stations = new Map<CityId, number>(), stops = new Map<CityId, number>();
  const near = net.stations.map(({ x, y }) => {
    const [lon, lat] = f.toLonLat(x, y), z = zoneAt(lon, lat);
    if (ids.has(z)) stations.set(z, (stations.get(z) ?? 0) + 1);
    return marketZonesNear(lon, lat).filter((id) => ids.has(id));
  });
  const up = net.stations.map((_, i) => i), first = new Map<CityId, number>();
  const root = (i: number) => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
  near.forEach((zs, i) => { for (const z of zs) { const o = first.get(z); if (o === undefined) first.set(z, i); else up[root(i)] = root(o); } });
  for (const l of lines) {
    const reach = new Map<CityId, [number, number]>();
    l.forEach((s, k) => {
      if (k) up[root(s)] = root(l[k - 1]);
      for (const z of near[s]) { const r = reach.get(z); if (r) r[1] = k; else reach.set(z, [k, k]); }
    });
    for (const [z, [a, b]] of reach) stops.set(z, (stops.get(z) ?? 0) + Math.min(l.length - 1, b + 1) - Math.max(0, a - 1) + 1);
  }
  const groups = new Map<number, { stations: number; stops: number; cities: string[] }>();
  net.stations.forEach((_, i) => { const r = root(i), g = groups.get(r); if (g) g.stations++; else groups.set(r, { stations: 1, stops: 0, cities: [] }); });
  for (const l of lines) groups.get(root(l[0]))!.stops += l.length;
  for (const [z, i] of first) groups.get(root(i))!.cities.push(z);
  const all = PERIOD_COST.reduce((a, b) => a + b, 0);
  const sizes: Sizes = {
    cities: new Map([...stations].map(([z, n]) => [z, cityMs(n, stops.get(z) ?? 0, trips(z))])),
    groups: [...groups.values()].map((g) => ({ ms: groupMs(g.stations, g.stops), cities: g.cities })),
    share: PERIOD_COST.map((x) => x / all),
    zones: ids.size,
    stops: lines.reduce((n, l) => n + l.length, 0),
  };
  sizesOf.set(net, [{ zones: key, sizes }, ...recent.slice(0, 1)]);
  return sizes;
}
/** `loadSizes` of a service */
export const serviceSizes = (h: DemandClient, svc: Service, zones: Iterable<CityId>) => loadSizes(layoutOf(svc), zones, (id) => h.packs.guessTrips(id, svc));

/** T-7916: the time left of a whole solve in step until round `to` is in (`loadLeft`), the opening before it apart: of
 * solve `s`, or with null one not sent yet. `only`: just the cluster solved ahead is waited for. */
export function wholeLeft(h: DemandClient, s: Solve | null, sizes: Sizes, to: number, now: number, only = false): number {
  const { plans, tally, passes } = wholeInputs(h, s, sizes, only);
  return loadLeft(sizes, plans, tally, startSpeed(), to, now, passes);
}

export function wholeInputs(h: DemandClient, s: Solve | null, sizes: Sizes, only: boolean) {
  const n = Math.max(1, h.computeN), tally = s?.tally ?? newTally(), sent = Array.from({ length: n }, (_, w) => tally.plans[w]);
  const worker = (id: string | null, q: number) => h.holding?.solver(id ?? MARKET_UNIT)?.[q] ?? 0;
  const guess = sent.every(Boolean) ? [] : dealt(sizes, n, worker);
  const inAt = (r?: { published?: number; roundAt?: number[] } | null) => Array.from({ length: ROUNDS + 1 }, (_, k) => (r && k <= (r.published ?? -1) ? r.roundAt?.[k] ?? s!.sentAt : undefined));
  const passes = { at: inAt(s), ahead: inAt(s?.ahead && s.got.clusterRes?.get(s.ahead.key)), only };
  return { plans: sent.map((p, w) => p ?? guess[w]), tally, passes, complete: !guess.length };
}
/** T-1195: and each city pack 450 ms besides its size (China's 169 packs took three times what their
 * MB alone gave, New York's 5 and the world save's 21 matched it) */
export const OPEN_CITY_MS = 450;
/** composing the market from the packs opened together, nearly the same for one pack as for forty
 * (0.7 s for one of Japan's, 1.5 s for 45, 1.4-3.6 s for the world save's 22-39; T-889), shared out
 * among a load's market packs */
export const OPEN_MARKET_MS = 1500;
/** a pack whose size is not known yet (its download has not started): about a mid-sized city */
export const GUESS_BYTES = 6e6;
/** T-377: a zone's market pack as a load item, "market:<zone>" */
export const marketItem = (id: CityId) => MARKET + id;
export const isMarket = (item: string) => item.startsWith(MARKET);
export const marketZone = (item: string) => item.slice(MARKET.length) as CityId;
/** The stops of every line, the size a remembered wait is told by */
export const stopCount = (svc: Service) => svc.lines.reduce((n, l) => n + l.stops.length, 0);
/** the newest load matching `f` (a pack can be opened, closed and opened again) */
export const lastLoad = (loads: LoadLog[], f: (l: LoadLog) => boolean) => { for (let i = loads.length - 1; i >= 0; i--) if (f(loads[i])) return loads[i]; return undefined; };
