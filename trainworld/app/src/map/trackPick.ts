// T-3950: the one rule every tool picks track by under the pointer (notes/T-3444-design/03-tools.md "One rule all
// tools share"). A tool names the edge under the pointer, the point, and what it asks for: "whole" is every track of
// the bundle there (4 tracks: that piece and the piece of each other slot level with it), "piece" the piece alone.
// A piece is one edge holding all its tracks, so one track is the piece and its slot (`OneTrack`, T-3956), on any count
// (T-4847).
// Main thread, from the rows' bundle and slot (T-3949) and the drawn geometry, so a hover and a click agree.

import type { TrackEdge, WorldView } from "../game/types";
import { OCTUPLE } from "../game/placeFeats";
import { TRACK_SPACING_MAX } from "../game/ui";
import { world } from "../game/world";
import { edgeOf } from "../game/worldDiff";
import { kAtY } from "./geo";
import { live } from "./live";
import { plannedRails } from "./movePlan";
import { HALF_GAP_M, nearestPoint, offsetsOf, slotLines } from "./trackStrokes";
import { runTracks } from "./runRows";
import { hidden } from "./visibility";

export type TrackAsk = "whole" | "piece";

/** Ground metres within which a piece of another slot counts as level with the pointer: the sim's `LEVEL_WITH_M`
 * (wasm.rs `piece_beside`), so the pick takes the piece the sim would call beside. */
const LEVEL_WITH_M = 15;

/** Each bundle's live pieces and the pieces in a bundle by id, kept per world state (the hover asks on every
 * pointer move). */
let members = { w: null as WorldView | null, by: new Map<number, TrackEdge[]>(), ids: new Map<number, TrackEdge>(), wide: [] as TrackEdge[] };
function bundled(w: WorldView) {
  if (members.w === w) return members;
  const by = new Map<number, TrackEdge[]>(), ids = new Map<number, TrackEdge>(), wide: TrackEdge[] = [];
  for (const e of w.edges) {
    if (!e.bundle) {
      if (e.built && e.tracks >= OCTUPLE) wide.push(e);
      continue;
    }
    ids.set(e.id, e);
    const l = by.get(e.bundle);
    l ? l.push(e) : by.set(e.bundle, [e]);
  }
  return (members = { w, by, ids, wide });
}

/** The middle of polyline `pts` by length, local units. */
function middle(pts: Float32Array): [number, number] {
  let total = 0;
  for (let k = 3; k < pts.length; k += 3) total += Math.hypot(pts[k] - pts[k - 3], pts[k + 1] - pts[k - 2]);
  let s = 0;
  for (let k = 3; k < pts.length; k += 3) {
    const d = Math.hypot(pts[k] - pts[k - 3], pts[k + 1] - pts[k - 2]);
    if (s + d >= total / 2 && d > 0) {
      const t = (total / 2 - s) / d;
      return [pts[k - 3] + (pts[k] - pts[k - 3]) * t, pts[k - 2] + (pts[k + 1] - pts[k - 2]) * t];
    }
    s += d;
  }
  return [pts[0], pts[1]];
}

function beside(pieces: TrackEdge[], pts: ReadonlyMap<number, Float32Array>, e: TrackEdge, x: number, y: number, reach: number, interior: boolean) {
  const best = new Map<number, { edge: number; distance: number; end: boolean }>();
  for (const f of pieces) {
    if (f.slot === e.slot) continue;
    const fp = pts.get(f.id);
    if (!fp || fp.length < 6) continue;
    const [px, py, distance] = nearestPoint(fp, x, y), slot = f.slot ?? 0;
    if (distance > reach || distance >= (best.get(slot)?.distance ?? Infinity)) continue;
    const end = interior && ((px === fp[0] && py === fp[1]) || (px === fp[fp.length - 3] && py === fp[fp.length - 2]));
    best.set(slot, { edge: f.id, distance, end });
  }
  const out = [e.id];
  for (const b of best.values()) if (!b.end) out.push(b.edge);
  return out;
}

export function usedAcross(w: WorldView, running: ReadonlyMap<string, unknown>, pts = live.overlay?.renderer.net?.edgePts): boolean {
  if (!pts || !running.size) return false;
  const used = (e: TrackEdge) => {
    const slots = new Set<number>();
    for (const id of e.lines) {
      if (!running.has(id)) continue;
      const tracks = runTracks(w.lineStats[id].runRows)?.get(e.id);
      if (tracks) for (const run of tracks.runs) for (let i = 0; i < run.length; i += 4) {
        if (!e.plannedSlots?.includes(run[i])) slots.add(run[i]);
      }
    }
    return slots.size;
  };
  const { wide, by } = bundled(w);
  for (const e of wide) if (used(e) >= OCTUPLE) return true;
  for (const bundle of by.values()) {
    // Cutting a corridor into shorter pieces adds no tracks across.
    const widths = new Map<number, number>();
    for (const e of bundle) {
      if (!e.built) continue;
      const slot = e.slot ?? 0;
      widths.set(slot, Math.max(widths.get(slot) ?? 0, e.tracks - (e.plannedSlots?.length ?? 0)));
    }
    const width = [...widths.values()].reduce((a, b) => a + b, 0);
    if (width < OCTUPLE) continue;
    const pieces = bundle.filter(e => e.built);
    let pitch = 2 * HALF_GAP_M;
    const counts = new Map<number, number>();
    for (const e of pieces) {
      const n = used(e);
      if (n >= OCTUPLE) return true;
      counts.set(e.id, n);
      // A single track carries no pair of offsets from which to recover the snap spacing.
      if (e.tracks === 1) pitch = TRACK_SPACING_MAX;
      else {
        const offsets = offsetsOf(e);
        let lo = Infinity, hi = -Infinity;
        for (let i = 0; i < offsets.length; i += 3) {
          lo = Math.min(lo, offsets[i]);
          hi = Math.max(hi, offsets[i]);
        }
        pitch = Math.max(pitch, (hi - lo) / (e.tracks - 1));
      }
    }
    for (const e of pieces) {
      if (!counts.get(e.id)) continue;
      const p = pts.get(e.id);
      if (!p || p.length < 6) continue;
      const [x, y] = middle(p);
      const across = beside(pieces, pts, e, x, y, width * pitch * kAtY(y), true);
      if (across.reduce((n, id) => n + counts.get(id)!, 0) >= OCTUPLE) return true;
    }
  }
  return false;
}

/** Whether piece `q` carries straight on from piece `e` where `e`'s end b (`eAtB`) meets `q`'s (`qAtB`): their drawn
 * lines leave the node opposite ways, so a train never turns back onto a branch beside its own. */
export function carriesOn(e: number, eAtB: boolean, q: number, qAtB: boolean): boolean {
  const pts = live.overlay?.renderer.net?.edgePts;
  const away = (id: number, atB: boolean): [number, number] | null => {
    const p = pts?.get(id);
    if (!p || p.length < 6) return null;
    const k = atB ? p.length - 3 : 0, j = atB ? k - 3 : 3;
    return [p[j] - p[k], p[j + 1] - p[k + 1]];
  };
  const u = away(e, eAtB), v = away(q, qAtB);
  return !!u && !!v && u[0] * v[0] + u[1] * v[1] < 0;
}

/** The pieces of track `ask` picks with the pointer on `edge` at local point `at` (its middle when absent): the edge
 * first. */
export function tracksAt(edge: number, at: [number, number] | null, ask: TrackAsk): number[] {
  const w = world.peek(), pts = live.overlay?.renderer.net?.edgePts;
  const e = w && bundled(w).ids.get(edge);
  if (ask === "piece" || !w || !e?.bundle || !pts) return [edge];
  const own = pts.get(edge);
  if (!own || own.length < 6) return [edge];
  // the place along the bundle: the point on the picked piece nearest the pointer
  const [x, y] = at ? nearestPoint(own, at[0], at[1]) : middle(own);
  const reach = LEVEL_WITH_M * kAtY(y);
  return beside(bundled(w).by.get(e.bundle) ?? [], pts, e, x, y, reach, false);
}

/** `tracksAt` for a pick: only the pieces built as `edge` is, since a pick holds one kind (T-829), so the piece
 * clicked always stays in it. */
export function pickAt(edge: number, at: [number, number] | null, ask: TrackAsk = "whole"): number[] {
  const out = tracksAt(edge, at, ask), ids = members.ids, built = ids.get(edge)?.built;
  return out.filter((f) => f === edge || ids.get(f)?.built === built);
}

/** One track of a piece of two or more tracks, by its slot from the left looking a to b (TWT7's order, T-3957): 0 the
 * left. Its way is the piece's (`game/oneTrack.ts` `trackDir`). */
export interface OneTrack { edge: number; slot: number }

/** The track of piece `edge` under the local point `at` (its middle when absent): of two or more, the one drawn nearest
 * the pointer (T-4847: one of 15 as one of 2); null for single track. */
export function trackUnder(edge: number, at: [number, number] | null): OneTrack | null {
  const w = world.peek(), e = w ? edgeOf(w, edge) : undefined, pts = live.overlay?.renderer.net?.edgePts.get(edge);
  if (!w || !e || e.tracks < 2 || !pts || pts.length < 6) return null;
  const lines = slotLines(pts, e);
  if (lines.length !== e.tracks) return null;
  const [x, y] = at ?? middle(pts);
  let best = Infinity, slot = 0;
  const consider = (l: Float32Array, s: number) => {
    const d = nearestPoint(l, x, y)[2];
    if (d < best) [best, slot] = [d, s];
  };
  lines.forEach(consider);
  const plan = e.built && !hidden.blueprints ? plannedRails(w).get(edge) : undefined;
  plan?.order.forEach((t, s) => consider(plan.tracks[t], s));
  return { edge, slot };
}

/** A pick: its pieces, and `tracks` when it is narrowed to tracks of double track pieces, one each (one track by the
 * second click or the One track scope, a traced track or a Shift+click span). */
export interface TrackPick { edges: number[]; tracks?: OneTrack[] }

/** T-3957: what a double click on `edge` at `at` traces, given the pick `before` its first click: the track under the
 * pointer, where that pick was already this place's whole or tracks narrowed to there (its first click narrows, so
 * nothing waits on a timer); else null, for the run of whole track as before (T-1680). On single track it is its one
 * track (`slot` null). */
export function traceAt(before: TrackPick, edge: number, at: [number, number] | null): OneTrack | { edge: number; slot: null } | null {
  const here = before.edges.includes(edge) && (before.tracks || sameSet(before.edges, pickAt(edge, at)));
  if (!here) return null;
  return trackUnder(edge, at) ?? { edge, slot: null };
}

/** What a plain click on `edge` at `at` picks, given the pick `current`: the whole bundle there; a click on track
 * already the whole pick narrows it to the one track under the pointer, on any count (her 11-21 call, T-3956), and a
 * click on a narrowed pick goes back to the whole. One track scope picks that track at once. */
export function clickTracks(current: TrackPick, edge: number, at: [number, number] | null, one: boolean): TrackPick {
  if (!one) {
    const whole = pickAt(edge, at);
    if (current.tracks || !sameSet(current.edges, whole)) return { edges: whole };
  }
  return onePick(edge, at);
}

/** The one track under the pointer as a pick (single track: its piece). */
export function onePick(edge: number, at: [number, number] | null): TrackPick {
  const track = trackUnder(edge, at);
  return track ? { edges: [edge], tracks: [track] } : { edges: [edge] };
}

/** Whether a click on `edge` at `at` narrows the pick `current` (the whole there, holding more than one track). */
export function narrowsAt(current: TrackPick, edge: number, at: [number, number] | null): boolean {
  if (current.tracks || !current.edges.includes(edge) || !sameSet(current.edges, pickAt(edge, at))) return false;
  return current.edges.length > 1 || trackUnder(edge, at) !== null;
}

const sameSet = (a: readonly number[], b: readonly number[]) => a.length === b.length && b.every((x) => a.includes(x));

/** T-3950: the picked pieces in a bundle with a picked piece of another slot: those the pick holds as 4 tracks. */
export function pairedIn(w: WorldView, edges: readonly number[]): Set<number> {
  const picked = new Set(edges), out = new Set<number>();
  const { by, ids } = bundled(w);
  for (const id of edges) {
    const e = ids.get(id);
    if (!e?.bundle) continue;
    if ((by.get(e.bundle) ?? []).some((f) => f.slot !== e.slot && picked.has(f.id))) out.add(id);
  }
  return out;
}
