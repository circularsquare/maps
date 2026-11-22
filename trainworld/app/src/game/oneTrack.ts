// T-3956 (track rework stage 3e): the tracks of one place along a bundle, as the selection bar's track picture and the
// track panel show them. Until tracks are records of their own (05-sim), a piece of double track holds two: the left
// one looking from a to b carries trains b to a with right-hand running (the sim's `compile::layout`).

import type { TrackEdge, WorldView } from "./types";
import { rightHand } from "./world";
import type { OneTrack } from "../map/trackPick";

/** A compass word for a way along a piece: where trains running a to b (`dir` 0) or b to a head, by its ends. */
export type Bound = "east" | "west" | "north" | "south";

/** One track at the place: its piece, the way it runs on it (null: both ways), and where it lies across. */
export interface PlaceTrack { edge: number; dir: 0 | 1 | null; across: number }

/** Where trains on piece `e` running `dir` head, east or west unless the piece runs more north-south. */
export function boundOf(w: WorldView, e: TrackEdge, dir: 0 | 1): Bound {
  const a = w.nodes.get(dir === 0 ? e.a : e.b), b = w.nodes.get(dir === 0 ? e.b : e.a);
  if (!a || !b) return "east";
  const east = (b.lng - a.lng) * Math.cos((a.lat * Math.PI) / 180), north = b.lat - a.lat;
  return Math.abs(east) >= Math.abs(north) ? (east >= 0 ? "east" : "west") : north >= 0 ? "north" : "south";
}

/** The tracks of `edges` (the pieces of one place, the first the reference), ordered from the north side (west for
 * north-south track) across, each piece's tracks 2 m either side of its line and the pieces where their middles lie. */
export function placeTracks(w: WorldView, edges: readonly number[]): PlaceTrack[] {
  const rows = edges.map((id) => w.edges.find((e) => e.id === id)).filter((e): e is TrackEdge => !!e && !e.crossover);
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
    if (e.tracks === 1) out.push({ edge: e.id, dir: e.oneWay ? (e.oneWay === 1 ? 0 : 1) : null, across: lateral });
    else {
      // the piece's own left track (+2 m looking a to b) runs b to a with right-hand running
      const leftDir: 0 | 1 = rightHand.peek() ? 1 : 0;
      out.push({ edge: e.id, dir: leftDir, across: lateral + (same ? 2 : -2) }, { edge: e.id, dir: (1 - leftDir) as 0 | 1, across: lateral + (same ? -2 : 2) });
    }
  }
  out.sort((p, q) => (leftUp ? q.across - p.across : p.across - q.across));
  return out;
}

/** Whether `t` is the track picked: the piece and, on double track, its way. */
export function isPicked(t: PlaceTrack, one: OneTrack | null, edges: readonly number[]): boolean {
  return one ? one.edge === t.edge && one.dir === t.dir : edges.includes(t.edge);
}
