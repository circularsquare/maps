// T-4556 (T-4511 stage 14): moving the train picked in the schedule window's timetable, from the arrows above its column:
// an undoable service edit (`moveTrain`, TrackApi.move_train). Steps made while one is out add up into
// the next, as an Offset step's do (nudge.ts); a step refused at a limit knocks and keeps the reason for the arrow's hover.

import { signal } from "@preact/signals";
import { edit, knock, world } from "./world";

/** A train as a move names it: its line's number, its share index (0 for the line itself, 1.. for extra shares), its run and its departure in the line's pattern (`lineTrips`' `at`). `exact` when the line is in Exact daily mode (each landed step shifts the stored departure time itself). */
export interface MoveTarget { line: number; share?: number; run: number; at: number; shift: number; exact?: boolean }
export const moveKey = (m: Omit<MoveTarget, "shift">) => `${m.line}:${m.share ?? 0}:${m.run}:${m.at}`;

type Drop = (at: number) => Promise<boolean>;

/** A train's move as stepped and not yet in the timetable's trips: `target` the seconds the value shows meanwhile, `sent`
 * what the edits sent reach, `from` the world version holding them (Infinity while one is out). */
interface Pending { m: MoveTarget; target: number; sent: number; previous?: number; sending?: Promise<boolean>; from: number; drop?: Drop }
export const pendingMoves = signal<Pending[]>([]);

// A Friday departure remains a weekday departure even when the step takes it past midnight.
function landedAt({ m, sent }: Pending): number {
  if (!m.exact) return m.at;
  const midnight = Math.floor((m.at + m.shift) / 86400) * 86400 - m.shift;
  return midnight + ((m.at - midnight + sent) % 86400 + 86400) % 86400;
}

export function pendingFor(m: Omit<MoveTarget, "shift">, moves = pendingMoves.peek()) {
  return moves.find((p) => moveKey(p.m) === moveKey(m));
}

// The rolling day can show the next midnight, and its trips can lag behind the last answer.
export function movedTrip<T extends Omit<MoveTarget, "shift">>(p: Pending, trips: readonly T[], weekend: (at: number) => boolean) {
  const { m } = p;
  const times = [landedAt(p), p.previous ?? m.at, m.at];
  let best: T | null = null, rank = times.length;
  for (const c of trips) {
    if (c.line !== m.line || c.run !== m.run || (c.share ?? 0) !== (m.share ?? 0)) continue;
    const i = times.findIndex((at) => (c.at - at) % 86400 === 0);
    if (i < 0 || i >= rank || weekend(c.at) !== weekend(m.at)) continue;
    if (i === 0) return c;
    best = c;
    rank = i;
  }
  return best;
}

export async function afterMoves(m: MoveTarget): Promise<number> {
  const p = pendingFor(m);
  if (p?.sending) await p.sending;
  return p ? landedAt(p) : m.at;
}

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

/** Steps and drops on the same train share a target until the table shows the accepted time. */
export function stepMove(m: MoveTarget, now: number, to: number, drop?: Drop): Promise<boolean> {
  const moves = pendingMoves.peek();
  const p: Pending = pendingFor(m) ?? { m, sent: now, target: to, from: Infinity };
  p.target = to;
  p.drop = drop;
  p.from = Infinity;
  pendingMoves.value = moves.includes(p) ? [...moves] : [...moves, p];
  if (p.sending) return p.sending;
  const answer = send(p);
  if (p.from === Infinity) p.sending = answer;
  return answer;
}

async function send(p: Pending) {
  const { m } = p;
  let ok = true;
  while (Math.abs(p.target - p.sent) >= 0.5) {
    const target = p.target, by = target - p.sent, dep = landedAt(p);
    if (p.drop) {
      ok = await p.drop(dep);
    } else {
      const a = await edit({ op: "moveTrain", line: m.line, ...(m.share ? { share: m.share } : {}), run: m.run, dep, by }, !m.exact, false);
      ok = a.ok;
      if (!ok) {
        moveLimit.value = moveLimitOf(moveKey(m), Math.sign(by), a.issues[0] ?? "", world.peek()?.version ?? 0);
        if (!m.exact) knock();
      }
    }
    // Undo can retire this queue and start another at the very same departure.
    if (!pendingMoves.peek().includes(p)) return ok;
    if (!ok) break;
    p.previous = dep;
    p.sent = target;
  }
  p.target = p.sent;
  p.sending = undefined;
  p.from = world.peek()?.version ?? 0;
  pendingMoves.value = [...pendingMoves.peek()];
  return ok;
}
