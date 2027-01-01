// How far out each station's dot stays on the map: until its neighbors crowd it, or for an interchange with several lines
// until a bigger one does (docs/ui-map.md "Stations").

import { EARTH_R, worldStep } from "../game/frame";
import type { LineId, WorldView } from "../game/types";
import { CellIndex } from "./cellIndex";
import { DOT_LEVEL_MAX, DOT_LEVELS_PER_ZOOM, STATIONS_ZOOM } from "./stationGeometry";

/** A station's dot hides by crowding where its `NEIGHBORS`th nearest station is this close on screen, px. */
export const CROWD_GAP_PX = 24;
/** An interchange of `HUB_LINES` lines or more stays until one that ranks above it is this close on screen, px. */
export const HUB_GAP_PX = 20;
const NEIGHBORS = 8;
const HUB_LINES = 3;
/** Stations this close together count as one neighbor, world units. */
const SAME_PLACE = 200;
const WORLD = 2 * Math.PI * EARTH_R;
export const UNITS_PER_PX = WORLD / 512;
const CELL = 1000;
const BATCH = 200;

/** Train stations and tram stops, a row each. Distances are as on screen, so none is corrected for latitude. */
export interface CrowdStations {
  id: Float64Array;
  /** world units */
  x: Float64Array;
  y: Float64Array;
  /** 1 a tram stop, 0 a train station */
  tram: Float64Array;
  /** the number of its interchange, its own id where it is in none */
  hub: Float64Array;
  /** the train lines and the tram lines that call at its interchange, the same for each member */
  trainLines: Float64Array;
  tramLines: Float64Array;
}

/** What the levels depend on. A line counts while it carries trains on rails; one whose trains are being worked out keeps its
 * last answer, held in `counted`, so no interchange comes and goes with an edit. */
export function crowdStations(w: Pick<WorldView, "save" | "lineStats">, counted: Map<LineId, boolean>): CrowdStations {
  const { stations, lines } = w.save;
  let n = 0, top = 0;
  for (const s of stations) {
    if (!s.port && !s.brt) n++;
    top = Math.max(top, s.num, s.complex ?? 0);
  }
  const column = () => new Float64Array(n);
  const out: CrowdStations = { id: column(), x: column(), y: column(), tram: column(), hub: column(), trainLines: column(), tramLines: column() };
  const hubOf = new Int32Array(top + 1).fill(-1);
  let i = 0;
  for (const s of stations) {
    if (s.port || s.brt) continue;
    out.id[i] = s.num;
    out.x[i] = s.x;
    out.y[i] = s.y;
    out.tram[i] = s.tram ? 1 : 0;
    out.hub[i++] = hubOf[s.num] = s.complex ?? s.num;
  }
  // by interchange; `seen` the last line that called, so each counts once
  const trains = new Uint16Array(top + 1), trams = new Uint16Array(top + 1), seen = new Int32Array(top + 1).fill(-1);
  lines.forEach(({ id, stops }, l) => {
    const st = w.lineStats[id];
    if (!st?.type) return;
    const on = st.status === "owed" ? counted.get(id) ?? true : st.status === "running";
    counted.set(id, on);
    if (!on) return;
    const calls = st.tram ? trams : trains;
    const call = (stop: string) => {
      const hub = hubOf[Number(stop)] ?? -1;
      if (hub < 0 || seen[hub] === l) return;
      seen[hub] = l;
      calls[hub]++;
    };
    stops.forEach(call);
    st.backStops?.forEach(call);
  });
  for (i = 0; i < n; i++) {
    out.trainLines[i] = trains[out.hub[i]];
    out.tramLines[i] = trams[out.hub[i]];
  }
  return out;
}

export function sameStations(a: CrowdStations, b: CrowdStations): boolean {
  if (a.id.length !== b.id.length) return false;
  for (const key of Object.keys(a) as (keyof CrowdStations)[]) {
    const p = a[key], q = b[key];
    for (let i = 0; i < p.length; i++) if (p[i] !== q[i]) return false;
  }
  return true;
}

interface Place { x: number; y: number }
interface Grid { cells: CellIndex; at: readonly Place[] }
const apartBy = (a: Place, b: Place) => Math.hypot(worldStep(a.x - b.x), a.y - b.y);

function* gridOf(at: readonly Place[]): Generator<void, Grid> {
  const box = new Float64Array(at.length * 4);
  at.forEach(({ x, y }, i) => box.set([x, y, x, y], i * 4));
  return { cells: yield* CellIndex.build(box, at.length, CELL), at };
}

/** The `count` places of `g` nearest to `from` within `limit` that pass `ok`, nearest first and equals in `g`'s order; of
 * places closer together than `apart`, only the first. */
function nearest(g: Grid, from: Place, count: number, limit: number, ok: (i: number, d: number) => boolean, apart = 0): { i: number; d: number }[] {
  for (let reach = limit / 8; ; reach = Math.min(limit, reach * 2)) {
    const found: { i: number; d: number }[] = [];
    const look = (x: number) => g.cells.near(x, from.y, reach, (i) => {
      const d = apartBy(g.at[i], from);
      if (d <= reach && ok(i, d)) found.push({ i, d });
    });
    look(from.x);
    // across 180 degrees
    if (Math.abs(from.x) + reach > WORLD / 2) look(from.x - Math.sign(from.x) * WORLD);
    if (found.length < count && reach < limit) continue;
    found.sort((a, b) => a.d - b.d || a.i - b.i);
    const out: typeof found = [];
    for (const f of found) {
      if (apart && out.some((o) => apartBy(g.at[o.i], g.at[f.i]) < apart)) continue;
      out.push(f);
      if (out.length === count) return out;
    }
    if (reach >= limit) return out;
  }
}

const unitsAt = (px: number) => (px * UNITS_PER_PX) / 2 ** STATIONS_ZOOM;
/** the zoom at which `d` world units are `px` on screen */
const zoomAt = (px: number, d: number) => Math.log2((px * UNITS_PER_PX) / d);
/** Rounded up, so two interchanges kept apart by `HUB_GAP_PX` stay so. */
const levelOf = (zoom: number) => Math.max(0, Math.min(DOT_LEVEL_MAX, Math.ceil((zoom - STATIONS_ZOOM) * DOT_LEVELS_PER_ZOOM)));

/** Each row's hide level (stationGeometry.ts `dotFade`): 0 never hidden by crowding. Gives way every few hundred stations. */
export function* hideLevels(s: CrowdStations): Generator<void, Uint8Array> {
  // the rows in id order, so the answer doesn't depend on the order they come in
  const row = Array.from(s.id, (_, i) => i).sort((a, b) => s.id[a] - s.id[b]), n = row.length;
  const at: Place[] = row.map((r) => ({ x: s.x[r], y: s.y[r] }));
  const kinds = [0, 1].map((k) => row.flatMap((r, i) => (s.tram[r] === k ? [i] : [])));
  const all = yield* gridOf(at);
  const same = [yield* gridOf(kinds[0].map((i) => at[i])), yield* gridOf(kinds[1].map((i) => at[i]))];

  const limit = unitsAt(CROWD_GAP_PX);
  const ROOM = STATIONS_ZOOM - 1;
  const alone = new Float64Array(n).fill(ROOM), crowd = new Float64Array(n).fill(STATIONS_ZOOM);
  for (let i = 0; i < n; i++) {
    if (i % BATCH === 0) yield;
    const near = nearest(s.tram[row[i]] ? all : same[0], at[i], NEIGHBORS, limit, (_, d) => d >= SAME_PLACE, SAME_PLACE);
    if (near.length === NEIGHBORS) alone[i] = zoomAt(CROWD_GAP_PX, near[NEIGHBORS - 1].d);
  }
  for (const k of [0, 1]) for (let a = 0; a < kinds[k].length; a++) {
    if (a % BATCH === 0) yield;
    const i = kinds[k][a];
    if (alone[i] === ROOM) continue;
    const near = nearest(same[k], at[i], NEIGHBORS, 2 * limit, (j) => j !== a);
    crowd[i] = near.reduce((sum, { i: j }) => sum + alone[kinds[k][j]], alone[i]) / (near.length + 1);
  }

  const members = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const m = members.get(s.hub[row[i]]);
    if (m) m.push(i); else members.set(s.hub[row[i]], [i]);
  }
  const level = new Uint8Array(n);
  const hubs: { at: Place; kept: number[]; first: number; trains: number; rank: number }[] = [];
  yield;
  for (const m of members.values()) {
    const mean = (rows: number[], v: (i: number) => number) => rows.reduce((sum, i) => sum + v(i), 0) / rows.length;
    const ofKind = [0, 1].map((k) => m.filter((i) => s.tram[row[i]] === k));
    for (const rows of ofKind) {
      const shared = levelOf(mean(rows, (i) => crowd[i]));
      for (const i of rows) level[i] = shared;
    }
    const trains = s.trainLines[row[m[0]]], rank = trains + s.tramLines[row[m[0]]] / 2;
    if (rank >= HUB_LINES) hubs.push({ at: { x: worldStep(at[m[0]].x + mean(m, (i) => worldStep(at[i].x - at[m[0]].x))), y: mean(m, (i) => at[i].y) }, kept: ofKind[trains ? 0 : 1], first: m[0], trains, rank });
  }
  hubs.sort((a, b) => b.rank - a.rank || b.trains - a.trains || a.first - b.first);
  const ranked = yield* gridOf(hubs.map((h) => h.at));
  for (let h = 0; h < hubs.length; h++) {
    if (h % BATCH === 0) yield;
    const [above] = nearest(ranked, hubs[h].at, 1, unitsAt(HUB_GAP_PX), (j) => j < h);
    const kept = above ? levelOf(zoomAt(HUB_GAP_PX, above.d)) : 0;
    for (const i of hubs[h].kept) level[i] = Math.min(level[i], kept);
  }

  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[row[i]] = level[i];
  return out;
}
