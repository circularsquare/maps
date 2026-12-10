// T-3956 (track rework stage 3e): the tracks of one place along a bundle, as the selection bar's track picture and the
// track panel show them. A piece of double track holds two: by the running side the left one looking from a to b
// carries trains b to a with right-hand running (the sim's `compile::default_way`), unless it runs ways of its own.

import type { TrackEdge, WorldView } from "./types";
import { rightHand } from "./world";
import type { OneTrack } from "../map/trackPick";
import { pointAlong } from "../map/stationSnap";
import { nearestPoint, pieceDrawn } from "../map/trackStrokes";
import { defaultWayFor } from "./trackShare";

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

/** The way track `slot` of piece `e` runs: 0 a to b, 1 b to a, null both ways. Single track by its `oneWay` (T-3094);
 * more by its own ways where the piece runs ways of its own (T-4038, `TrackEdge.ways`), else by the running side
 * (`defaultWay`). */
export function trackDir(e: Partial<Pick<TrackEdge, "tracks" | "oneWay" | "ways">>, slot: number): 0 | 1 | null {
  const n = e.tracks ?? 1;
  const way = n === 1 ? e.oneWay ?? 3 : e.ways?.[slot] || defaultWay(slot, n);
  return way === 1 ? 0 : way === 2 ? 1 : null;
}

/** T-4038, T-4024, T-5140, T-5186: the way (`TrackApi::set_tracks_way`: 1 a to b, 2 b to a, 3 both) track `slot` of a
 * piece of `n` tracks runs by the running side (the sim's `compile::default_way`): doubles side by side, 4 tracks
 * grouped by direction (`[W, W, E, E]`), and for odd `n >= 3` the middle track (`Math.floor(n / 2)`) runs both ways. */
export function defaultWay(slot: number, n = 2): 1 | 2 | 3 {
  return defaultWayFor(slot, n, rightHand.peek());
}

/** Where trains on piece `e` running `dir` head, east or west unless the piece runs more north-south. */
export function boundOf(w: WorldView, e: TrackEdge, dir: 0 | 1): Bound {
  const a = w.nodes.get(dir === 0 ? e.a : e.b), b = w.nodes.get(dir === 0 ? e.b : e.a);
  if (!a || !b) return "east";
  const east = (b.lng - a.lng) * Math.cos((a.lat * Math.PI) / 180), north = b.lat - a.lat;
  return Math.abs(east) >= Math.abs(north) ? (east >= 0 ? "east" : "west") : north >= 0 ? "north" : "south";
}

/** The tracks of `edges` (the pieces of one place, the first the reference), ordered from the north side (west for
 * north-south track) across, each track where the sim draws it, measured at the first piece's middle. */
export function placeTracks(w: WorldView, edges: readonly number[]): PlaceTrack[] {
  const rows = edges.map((id) => w.edges.find((e) => e.id === id)).filter((e): e is TrackEdge => !!e);
  const ref = rows[0];
  if (!ref) return [];
  const refDrawn = pieceDrawn(ref.id);
  if (!refDrawn || refDrawn.line.length < 6) {
    if (import.meta.env.DEV) console.error(`T-6016: placeTracks missing drawn line for piece ${ref.id}`); // i18n-ignore: dev only
    return [];
  }
  const rline = refDrawn.line;
  const [rx, ry] = pointAlong(rline, 0.5);
  let k = nearestPoint(rline, rx, ry)[3];
  while (k + 5 < rline.length && rline[k] === rline[k + 3] && rline[k + 1] === rline[k + 4]) k += 3;
  if (k + 5 >= rline.length) return [];
  const dx = rline[k + 3] - rline[k], dy = rline[k + 4] - rline[k + 1], rl = Math.hypot(dx, dy);
  if (!(rl > 0)) return [];
  // left normal looking a to b in local units (y south), the side the sim lays a positive offset
  const nx = dy / rl, ny = -dx / rl;
  // looking along a piece's a to b, its left side is north when it heads east (west when it heads north)
  const leftUp = (e: TrackEdge) => { const b = boundOf(w, e, 0); return b === "east" || b === "north"; };
  const refLeftUp = leftUp(ref);
  const out: PlaceTrack[] = [];
  for (const e of rows) {
    const d = e === ref ? refDrawn : pieceDrawn(e.id);
    if (!d || d.line.length < 6) {
      if (import.meta.env.DEV) console.error(`T-6016: placeTracks missing drawn line for piece ${e.id}`); // i18n-ignore: dev only
      continue;
    }
    for (let s = 0; s < e.tracks; s++) {
      const rail = d.rails.length === e.tracks && d.rails[s].length >= 6 ? d.rails[s] : d.line;
      const [px, py] = nearestPoint(rail, rx, ry);
      const across = (px - rx) * nx + (py - ry) * ny;
      out.push({ edge: e.id, slot: e.tracks === 1 ? null : s, dir: trackDir(e, s), across });
    }
  }
  out.sort((p, q) => {
    const d = refLeftUp ? q.across - p.across : p.across - q.across;
    // break ties within one piece (busways, or a brief track-count mismatch) by slot using that piece's own heading
    if (d !== 0 || p.edge !== q.edge || p.slot === null || q.slot === null) return d;
    const e = rows.find((r) => r.id === p.edge)!;
    return leftUp(e) ? p.slot - q.slot : q.slot - p.slot;
  });
  return out;
}

/** Whether `t` is a track picked: on a pick narrowed to tracks (`tracks`) one of them, else any track of a picked piece. */
export function isPicked(t: PlaceTrack, tracks: readonly OneTrack[] | null, edges: readonly number[]): boolean {
  return tracks ? tracks.some((o) => o.edge === t.edge && o.slot === t.slot) : edges.includes(t.edge);
}
