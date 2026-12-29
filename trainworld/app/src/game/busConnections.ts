// T-4083: the connections a player makes from a bus stop to a station or another bus stop. Each belongs to a kept stop
// (T-4080, the sim's `bus::keep`): every plain bus stop within `KEEP_M` of it is that stop, for every line stopping
// there. Riders change on foot along one as within a complex; the panels list them (ui/inspector/BusConnections.tsx) and
// the bus layer draws them dashed, as a walk.

import { busPlaces, type BusPlace, type PlaceStop } from "./busLinks";
import { groundDist, groundScale } from "./coords";
import { worldStep } from "./frame";
import type { KeepInput, StationInput, WorldView } from "./types";
import { busStopsById, KEEP_M, stationsById } from "./world";

/** A plain bus stop held by a kept stop, with where it is in world metres. */
export interface HeldStop { stop: PlaceStop; x: number; y: number }

/** One connection as a panel lists it, seen from `keep`: to a station, or to another kept stop (`stops`, the bus stops
 * it holds now, nearest first; none when no line stops there now). */
export interface Connection { keep: KeepInput; kind: 0 | 1; target: number; station?: StationInput; other?: KeepInput; stops: HeldStop[]; m: number }

const heldMemo = new WeakMap<WorldView, { byKeep: Map<number, HeldStop[]>; ofStop: Map<number, KeepInput> }>();

/** Each kept stop's plain bus stops, nearest first, and each stop's kept stop: the nearest within `KEEP_M` (as the sim's
 * plans match them, `BusStop::keep`). */
function held(w: WorldView) {
  let m = heldMemo.get(w);
  if (m) return m;
  m = { byKeep: new Map(), ofStop: new Map() };
  heldMemo.set(w, m);
  const keeps = w.save.keeps;
  if (!keeps?.length) return m;
  const byId = busStopsById(w), dist = new Map<number, number>();
  for (const pl of busPlaces(w).places) for (const s of pl.stops) {
    const p = s.station < 0 ? byId.get(String(s.id)) : undefined;
    if (!p) continue;
    const r = KEEP_M * groundScale(p.y) * 1.1;
    let best: KeepInput | null = null, d = KEEP_M;
    for (const k of keeps) {
      if (Math.abs(worldStep(k.x - p.x)) > r || Math.abs(k.y - p.y) > r) continue;
      const e = groundDist(k.x, k.y, p.x, p.y);
      if (e <= d) (d = e), (best = k);
    }
    if (!best) continue;
    m.ofStop.set(s.id, best);
    dist.set(s.id, d);
    (m.byKeep.get(best.id) ?? m.byKeep.set(best.id, []).get(best.id)!).push({ stop: s, x: p.x, y: p.y });
  }
  for (const v of m.byKeep.values()) v.sort((a, b) => dist.get(a.stop.id)! - dist.get(b.stop.id)!);
  return m;
}

/** The kept stops of a place's plain stops (a place has one as a rule; route edits can leave two). */
export function placeKeeps(w: WorldView, pl: BusPlace): KeepInput[] {
  const of = held(w).ofStop, out: KeepInput[] = [];
  for (const s of pl.stops) {
    const k = of.get(s.id);
    if (k && !out.includes(k)) out.push(k);
  }
  return out;
}

/** The bus stops kept stop `id` holds now, nearest first. */
export const keepStops = (w: WorldView, id: number): HeldStop[] => held(w).byKeep.get(id) ?? [];

/** Whether kept stop `k` connects to a station (kind 0, its node) or a kept stop (kind 1). */
export function keepLinked(k: KeepInput, kind: 0 | 1, target: number): boolean {
  for (let i = 0; i + 1 < k.links.length; i += 2) if (k.links[i] === kind && k.links[i + 1] === target) return true;
  return false;
}

/** The connections of kept stops `keeps`, each seen from its kept stop. */
export function connectionsOf(w: WorldView, keeps: readonly KeepInput[]): Connection[] {
  const byNum = new Map(w.save.stations.map((s) => [s.num, s])), byKeep = new Map((w.save.keeps ?? []).map((k) => [k.id, k]));
  const out: Connection[] = [];
  for (const k of keeps) for (let i = 0; i + 1 < k.links.length; i += 2) {
    const kind = k.links[i] as 0 | 1, target = k.links[i + 1];
    const station = kind === 0 ? byNum.get(target) : undefined, other = kind === 1 ? byKeep.get(target) : undefined;
    const at = station ?? other;
    if (!at) continue;
    out.push({ keep: k, kind, target, station, other, stops: other ? keepStops(w, other.id) : [], m: groundDist(k.x, k.y, at.x, at.y) });
  }
  return out;
}

/** The connections made to the stations `members` (save ids), each seen from its kept stop. */
export function stationConnections(w: WorldView, members: readonly string[]): Connection[] {
  const byId = stationsById(w), nums = new Set(members.flatMap((id) => byId.get(id)?.num ?? []));
  if (!nums.size || !w.save.keeps?.length) return [];
  return connectionsOf(w, w.save.keeps).filter((c) => c.kind === 0 && nums.has(c.target));
}

/** The dashed lines the bus layer draws for the connections: from the nearest stop a kept stop holds to the station, or
 * to the other kept stop's nearest stop (once a pair); none for a kept stop no line stops at now. */
export function drawnConnections(w: WorldView): { a: PlaceStop; b: { lng: number; lat: number; id: number; line: number; built: boolean } }[] {
  const keeps = w.save.keeps;
  if (!keeps?.some((k) => k.links.length)) return [];
  const out: ReturnType<typeof drawnConnections> = [];
  for (const c of connectionsOf(w, keeps)) {
    const from = keepStops(w, c.keep.id)[0]?.stop;
    if (!from) continue;
    if (c.station) out.push({ a: from, b: { lng: c.station.lng, lat: c.station.lat, id: c.station.num, line: -2, built: c.station.built } });
    else if (c.other && c.keep.id < c.other.id && c.stops[0]) out.push({ a: from, b: c.stops[0].stop });
  }
  return out;
}
