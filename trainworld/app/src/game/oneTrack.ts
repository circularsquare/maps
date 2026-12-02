// T-3956 (track rework stage 3e): the tracks of one place along a bundle, as the selection bar's track picture and the
// track panel show them. A piece of double track holds two: by the running side the left one looking from a to b
// carries trains b to a with right-hand running (the sim's `compile::default_way`), unless it runs ways of its own.

import type { TrackEdge, WorldView } from "./types";
import { rightHand } from "./world";
import type { OneTrack } from "../map/trackPick";
import { slotOffsets } from "../map/trackStrokes";

/** A compass word for a way along a piece: where trains running a to b (`dir` 0) or b to a head, by its ends. */
export type Bound = "east" | "west" | "north" | "south";

/** The compass word of heading `h` (rad, counter-clockwise from east), the nearest of the four. */
export function compass(h: number): Bound {
  const a = ((h % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  return a < Math.PI / 4 || a >= 7 * Math.PI / 4 ? "east" : a < 3 * Math.PI / 4 ? "north" : a < 5 * Math.PI / 4 ? "west" : "south";
}

/** One track at the place: its piece, its slot there (from the left looking a to b; null on single track), the way it
 * runs on it (null: both ways), and where it lies across. */
export interface PlaceTrack { edge: number; slot: number | null; dir: 0 | 1 | null; across: number }

/** The way track `slot` of piece `e` (two or more tracks) runs: 0 a to b, 1 b to a, null both ways. Its own where the
 * piece runs ways of its own (T-4038, `TrackEdge.ways`); else by the running side (`defaultWay`). */
export function trackDir(e: TrackEdge, slot: number): 0 | 1 | null {
  const own = e.ways?.[slot];
  const way = own || defaultWay(slot, e.tracks);
  return way === 1 ? 0 : way === 2 ? 1 : null;
}

/** T-4038, T-4024, T-5140, T-5186: the way (`TrackApi::set_tracks_way`: 1 a to b, 2 b to a, 3 both) track `slot` of a
 * piece of `n` tracks runs by the running side (the sim's `compile::default_way`): doubles side by side, 4 tracks
 * grouped by direction (`[W, W, E, E]`), and for odd `n >= 3` the middle track (`Math.floor(n / 2)`) runs both ways. */
export function defaultWay(slot: number, n = 2): 1 | 2 | 3 {
  const right: 1 | 2 = rightHand.peek() ? 1 : 2;
  const left: 1 | 2 = right === 1 ? 2 : 1;
  if (n % 2 === 1) {
    const mid = Math.floor(n / 2);
    if (slot === mid) return 3;
    const idx = slot > mid ? slot - 1 : slot;
    return idx % 2 === 0 ? left : right;
  }
  if (n === 4) return slot < 2 ? left : right;
  const s = n - 1 - slot;
  return s % 2 === 0 ? right : left;
}

/** Where trains on piece `e` running `dir` head, east or west unless the piece runs more north-south. */
export function boundOf(w: WorldView, e: TrackEdge, dir: 0 | 1): Bound {
  const a = w.nodes.get(dir === 0 ? e.a : e.b), b = w.nodes.get(dir === 0 ? e.b : e.a);
  if (!a || !b) return "east";
  const east = (b.lng - a.lng) * Math.cos((a.lat * Math.PI) / 180), north = b.lat - a.lat;
  return Math.abs(east) >= Math.abs(north) ? (east >= 0 ? "east" : "west") : north >= 0 ? "north" : "south";
}

/** The tracks of `edges` (the pieces of one place, the first the reference), ordered from the north side (west for
 * north-south track) across, each piece's tracks where they are drawn off its line (`slotOffsets`) and the pieces where
 * their middles lie. */
export function placeTracks(w: WorldView, edges: readonly number[]): PlaceTrack[] {
  const rows = edges.map((id) => w.edges.find((e) => e.id === id)).filter((e): e is TrackEdge => !!e);
  const ref = rows[0];
  if (!ref) return [];
  const mid = (e: TrackEdge) => {
    const a = w.nodes.get(e.a)!, b = w.nodes.get(e.b)!;
    return { x: ((a.lng + b.lng) / 2) * Math.cos((a.lat * Math.PI) / 180), y: (a.lat + b.lat) / 2, dx: (b.lng - a.lng) * Math.cos((a.lat * Math.PI) / 180), dy: b.lat - a.lat };
  };
  const r = mid(ref), rl = Math.hypot(r.dx, r.dy) || 1;
  // looking along the reference's a to b, the left side is north when it heads east (west when it heads north)
  const leftUp = boundOf(w, ref, 0) === "east" || boundOf(w, ref, 0) === "north";
  const out: PlaceTrack[] = [];
  for (const e of rows) {
    const m = mid(e);
    // its offset to the reference's left, metres (a degree of latitude is 111 km)
    const lateral = ((r.dx * (m.y - r.y) - r.dy * (m.x - r.x)) / rl) * 111_320;
    const same = r.dx * m.dx + r.dy * m.dy >= 0;
    if (e.tracks === 1) out.push({ edge: e.id, slot: null, dir: e.oneWay ? (e.oneWay === 1 ? 0 : 1) : null, across: lateral });
    // T-4024: any count
    else slotOffsets(e).forEach((off, s) => out.push({ edge: e.id, slot: s, dir: trackDir(e, s), across: lateral + (same ? 1 : -1) * off }));
  }
  out.sort((p, q) => (leftUp ? q.across - p.across : p.across - q.across));
  return out;
}

/** Whether `t` is a track picked: on a pick narrowed to tracks (`tracks`) one of them, else any track of a picked piece. */
export function isPicked(t: PlaceTrack, tracks: readonly OneTrack[] | null, edges: readonly number[]): boolean {
  return tracks ? tracks.some((o) => o.edge === t.edge && o.slot === t.slot) : edges.includes(t.edge);
}

/** T-4024 (the sim's `cost::tracks_share`): what a piece's `n` tracks cost against double track: single track `single`
 * (0.6); else each track half a double beside a track running the other way (a two-way track counts as the other
 * way), `single` of one otherwise. `ways` are its own ways by slot (`TrackEdge.ways`), else the running side's. */
export function tracksShare(n: number, ways: readonly number[] | undefined, single: number): number {
  if (n < 2) return single;
  const w = Array.from({ length: n }, (_, s) => ways?.[s] || defaultWay(s, n));
  const other = (a: number, b: number) => (a | b) === 3;
  let sum = 0;
  for (let s = 0; s < n; s++) sum += (s > 0 && other(w[s - 1], w[s])) || (s + 1 < n && other(w[s], w[s + 1])) ? 0.5 : single;
  return sum;
}

/** T-4085 (the sim's `Network::built_share`): `tracksShare` of the tracks not in `planned` (slots still in the
 * blueprint on constructed track). */
export function builtShare(n: number, ways: readonly number[] | undefined, planned: readonly number[] | undefined, single: number): number {
  if (!planned?.length) return tracksShare(n, ways, single);
  const w = Array.from({ length: n }, (_, s) => ways?.[s] || defaultWay(s, n)).filter((_, s) => !planned.includes(s));
  return tracksShare(w.length, w, single);
}
