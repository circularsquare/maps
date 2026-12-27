// T-4556 (T-4511 stage 14): moving the train picked in the schedule window's timetable, from the arrows above its column:
// an undoable service edit that buys nothing (`moveTrain`, TrackApi.move_train). Steps made while one is out add up into
// the next, as an Offset step's do (nudge.ts); a step refused at a limit knocks and keeps the reason for the arrow's hover.

import { batch, signal } from "@preact/signals";
import { edit, knock, world } from "./world";

/** A train as a move names it: its line's number, its share index (0 for the line itself, 1.. for extra shares), its run and its departure in the line's pattern (`lineTrips`' `at`). `exact` when the line is in Exact daily mode (each landed step shifts the stored departure time itself). */
export interface MoveTarget { line: number; share?: number; run: number; at: number; exact?: boolean }
export const moveKey = (m: MoveTarget) => `${m.line}:${m.share ?? 0}:${m.run}:${m.at}`;

/** A train's move as stepped and not yet in the timetable's trips: `target` the seconds the value shows meanwhile, `sent`
 * what the edits sent reach, `from` the world version holding them (Infinity while one is out). */
interface Pending { key: string; target: number; sent: number; busy: boolean; from: number; exact?: boolean; onSeen?: (sent: number) => void }
export const pendingMove = signal<Pending | null>(null);

const WHY_LIST = ["Leaves", "Arrives", "Close", "Gap", "Far", "Midnight", "NoTimetable", "NoTrain"] as const; // i18n-ignore: code id
const WHYS = new Set<string>(WHY_LIST);

/** Why a train can't move further one way (`TrackApi.move_refusal`): `dir` the way (-1 earlier, 1 later), `limit` the seconds
 * it is moved at that end, the reason and the stop (for Gap, the other line's number) and game time it names (null where it names none).
 * `version` is the world's when the step was refused: any edit since may have made room. */
export interface MoveLimit { key: string; dir: number; limit: number; why: (typeof WHY_LIST)[number]; node: number | null; at: number | null; version: number }
export const moveLimit = signal<MoveLimit | null>(null);
export type MoveWhy = Pick<MoveLimit, "why" | "node" | "at">;
/** `TrackApi.train_room`'s answer: the seconds the train can still move earlier (`lo` <= 0) and later from where it is
 * now, why no further each way, and the other lines timed with it. Null for a train without a range. */
export function roomLimits(d: Float64Array): { lo: number; hi: number; loWhy: MoveWhy; hiWhy: MoveWhy; lines: number[] } | null {
  if (!d.length) return null;
  const num = (v: number) => (Number.isNaN(v) ? null : v);
  const why = (k: number): MoveWhy => ({ why: WHY_LIST[d[k]], node: num(d[k + 1]), at: num(d[k + 2]) });
  return { lo: d[0], hi: d[1], loWhy: why(2), hiWhy: why(5), lines: Array.from(d.subarray(8)) };
}
/** A refusal's words (`TrainMove:<why>:<limit>:<node>:<at>`) for train `key` stepped way `dir`; null for another refusal. */
export function moveLimitOf(key: string, dir: number, issue: string, version: number): MoveLimit | null {
  const [kind, why, limit, node, at] = issue.split(":");
  if (kind !== "TrainMove" || !WHYS.has(why)) return null;
  const num = (s: string | undefined) => (s ? Number(s) : null);
  return { key, dir, limit: Number(limit), why: why as MoveLimit["why"], node: num(node), at: num(at), version };
}

let sending: Promise<boolean> | null = null;

/** Step train `m` from the seconds it is moved now (`now`) to `to`. Resolves false when a step was refused at a limit (the
 * knock has played), true when the steps went ahead. */
export function stepMove(m: MoveTarget, now: number, to: number, onSeen?: (sent: number) => void): Promise<boolean> {
  const key = moveKey(m), p = pendingMove.peek();
  const was = p?.key === key ? p : { key, target: now, sent: now, busy: false, from: Infinity, exact: m.exact, onSeen };
  pendingMove.value = { ...was, target: to, exact: m.exact, onSeen: onSeen ?? was.onSeen };
  if (was.busy && sending) return sending;
  return (sending = send(m, key));
}

function put(key: string, p: Partial<Pending>) {
  const was = pendingMove.peek();
  if (was?.key === key) pendingMove.value = { ...was, ...p };
}

async function send(m: MoveTarget, key: string): Promise<boolean> {
  put(key, { busy: true, from: Infinity });
  for (;;) {
    const p = pendingMove.peek();
    if (p?.key !== key) return true;
    const by = p.target - p.sent;
    if (Math.abs(by) < 0.5) break;
    // In Exact daily mode the train's identity is its stored departure time, which shifts by each landed step.
    const dep = m.exact ? m.at + p.sent : m.at;
    const a = await edit({ op: "moveTrain", line: m.line, ...(m.share ? { share: m.share } : {}), run: m.run, dep, by }, true, false);
    if (!a.ok) {
      moveLimit.value = moveLimitOf(key, Math.sign(by), a.issues[0] ?? "", world.peek()?.version ?? 0);
      knock();
      // the steps that went ahead show until the trips do
      put(key, { target: p.sent, busy: false, from: world.peek()?.version ?? 0 });
      return false;
    }
    put(key, { sent: p.sent + by });
  }
  put(key, { busy: false, from: world.peek()?.version ?? 0 });
  return true;
}

/** The timetable's trips read at world version `version`: a move they hold shows from them. */
export function movesSeen(version: number): void {
  const p = pendingMove.peek();
  if (p && !p.busy && version >= p.from) {
    batch(() => {
      if (p.exact && p.sent !== 0) p.onSeen?.(p.sent);
      pendingMove.value = null;
    });
  }
}
