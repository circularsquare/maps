// T-5440: the track, station, line, pack and edit rules that must hold, checked where the data crosses a boundary (a
// network state taken on the page, a pack download, an edit's answer), each break logged once, loudly, with its ids and
// cause, so a glitch shows in the console instead of quietly degrading what is drawn. The checks are pure (unit tests:
// invariants.test.ts); the logs are `InvariantLog`'s, and only where Anita and the agents look (`invariantsOn`).
import type { ClockEdge, ClockLine, ClockNode } from "../workers/protocolState";

/** each rule's level and what it means when broken */
export const RULES = {
  "station.piece-missing": { level: "error", means: "the piece its box and picking span (`anchor` / `slotsOn`) is not in the network" },
  "station.piece-not-at-node": { level: "error", means: "its `slotsOn` piece does not end at it" },
  "station.slot-out-of-range": { level: "error", means: "a platform slot is past its piece's tracks" },
  "station.platform-no-box": { level: "error", means: "a platform's slot (`placeSlots`) has no box slot (`slots` / `plannedSlots`), so its box misses that track" },
  "line.stop-missing": { level: "error", means: "a stop names a node not in the network" },
  "line.plan-mismatch": { level: "error", means: "the stops it runs are not the part of its plan (`planStops`) at `stopStart`, so planned stops show wrong or hide" },
  "line.path-edge-missing": { level: "error", means: "its path names a piece not in the network" },
  "line.empty-run": { level: "error", means: "running or fine by the sim, but with no track to run or fewer than two stops" },
  "pack.unreachable": { level: "error", means: "a pack could not be downloaded or opened (a 404 is a pack the registry lists but the data lacks)" },
  "edit.refused-no-reason": { level: "warn", means: "an edit was refused with no reason to show the player" },
  "edit.skipped-no-reason": { level: "warn", means: "an edit left pieces out with no reason to show the player" },
} as const satisfies Record<string, { level: "warn" | "error"; means: string }>;
export type Rule = keyof typeof RULES;

export interface Violation {
  rule: Rule;
  /** what broke it, as the game names it ("station 12", "line 3", "pack nyc.market"); events are told once per rule and id */
  id: string;
  cause: string;
}

/** Dev servers and localhost (8800 serves a built bundle, where `DEV` is false); never the live site. `location` is the
 * page's or a worker's, and missing under Node. */
export const localOrDev = (dev: boolean, host: string | undefined) => dev || host === "localhost" || host === "127.0.0.1";
export const invariantsOn = localOrDev(Boolean(import.meta.env?.DEV), globalThis.location?.hostname);

/** the rows of a network state the checks read */
export type StateRows = {
  edges: readonly Pick<ClockEdge, "id" | "a" | "b" | "tracks">[];
  nodes: readonly Pick<ClockNode, "id" | "platform" | "port" | "brtStation" | "bus" | "anchor" | "slotsOn" | "placeSlots" | "slots" | "plannedSlots">[];
  lines: readonly Pick<ClockLine, "id" | "running" | "ok" | "stops" | "path" | "planStops" | "planPath" | "stopStart" | "backStops" | "bus">[];
};
type Edge = StateRows["edges"][number];
type Node = StateRows["nodes"][number];

const NONE: readonly Violation[] = Object.freeze([]);
const NO_IDS: readonly number[] = Object.freeze([]);
// reused and emptied after each check, so a sound state (every state on a big save) costs no garbage past the lookups
const edgeAt = new Map<number, Edge>(), nodeAt = new Map<number, Node>();
const uniq = (xs: number[]) => [...new Set(xs)].join(",");

/** every rule a network state breaks (the shared empty list when none) */
export function stateViolations(s: StateRows): readonly Violation[] {
  let out: Violation[] | undefined;
  const put = (v: Violation) => void (out ??= []).push(v);
  for (const e of s.edges) edgeAt.set(e.id, e);
  for (const n of s.nodes) nodeAt.set(n.id, n);
  try {
    for (const n of s.nodes) station(n, put);
    for (const l of s.lines) line(l, put);
  } finally {
    edgeAt.clear();
    nodeAt.clear();
  }
  return out ?? NONE;
}

function station(n: Node, put: (v: Violation) => void) {
  if (n.platform <= 0 || n.port || n.brtStation || n.bus) return;
  const piece = n.anchor ?? n.slotsOn;
  if (piece === undefined) return;
  const id = `station ${n.id}`, e = edgeAt.get(piece);
  if (!e) return put({ rule: "station.piece-missing", id, cause: `piece ${piece}` });
  if (n.anchor === undefined && e.a !== n.id && e.b !== n.id) put({ rule: "station.piece-not-at-node", id, cause: `piece ${piece} runs ${e.a}-${e.b}` });
  const slots = n.slots ?? NO_IDS, planned = n.plannedSlots ?? NO_IDS, place = n.placeSlots ?? NO_IDS;
  let past: number[] | undefined, unboxed: number[] | undefined;
  for (const x of slots) if (x >= e.tracks) (past ??= []).push(x);
  for (const x of planned) if (x >= e.tracks) (past ??= []).push(x);
  // placeSlots is (platform, slot) pairs
  for (let k = 1; k < place.length; k += 2) {
    const x = place[k];
    if (x >= e.tracks) (past ??= []).push(x);
    if (!slots.includes(x) && !planned.includes(x)) (unboxed ??= []).push(x);
  }
  if (past) put({ rule: "station.slot-out-of-range", id, cause: `slots ${uniq(past)} on piece ${piece} of ${e.tracks} tracks` });
  if (unboxed) put({ rule: "station.platform-no-box", id, cause: `slots ${uniq(unboxed)} on piece ${piece}; boxed ${uniq([...slots, ...planned]) || "none"}` });
}

function line(l: StateRows["lines"][number], put: (v: Violation) => void) {
  const id = `line ${l.id}`;
  let missing: number[] | undefined, gone: number[] | undefined;
  for (const x of l.planStops ?? NO_IDS) if (!nodeAt.has(x)) (missing ??= []).push(x);
  for (const x of l.stops) if (!nodeAt.has(x)) (missing ??= []).push(x);
  for (const x of l.backStops ?? NO_IDS) if (!nodeAt.has(x)) (missing ??= []).push(x);
  if (missing) put({ rule: "line.stop-missing", id, cause: `nodes ${uniq(missing)}` });
  if (l.planStops) {
    const s0 = l.stopStart ?? 0;
    let same = s0 + l.stops.length <= l.planStops.length;
    for (let k = 0; same && k < l.stops.length; k++) same = l.planStops[s0 + k] === l.stops[k];
    if (!same) put({ rule: "line.plan-mismatch", id, cause: `runs ${l.stops.join(",")} but plan ${l.planStops.join(",")} from ${s0}` });
  }
  for (const p of l.planPath ?? NO_IDS) if (!edgeAt.has(p >> 1)) (gone ??= []).push(p >> 1);
  for (const p of l.path) if (!edgeAt.has(p >> 1)) (gone ??= []).push(p >> 1);
  if (gone) put({ rule: "line.path-edge-missing", id, cause: `pieces ${uniq(gone)}` });
  if (!(l.running || l.ok) || (l.stops.length >= 2 && l.path.length) || l.bus) return;
  // (a bus or a ferry runs on no track, a BRT line on roads)
  for (const x of l.stops) {
    const n = nodeAt.get(x);
    if (n?.port || n?.brtStation || n?.bus) return;
  }
  put({ rule: "line.empty-run", id, cause: `${l.running ? "running" : "fine"} with ${l.stops.length} stops and ${l.path.length} path entries` });
}

/** The ops whose answer says why pieces were left out (clockEdits `edgesTracks`, T-3321). The others' notices give only
 * the count (`blueprintPick.setSome`, `rebuild.doneSome`): a level, kind, rebuild or legacy upgrade passing over pieces
 * already so or out of reach is normal play. */
const SKIPS_EXPLAINED: ReadonlySet<string> = new Set(["edgesTracks"]);

/** what an edit's answer breaks: refused (`r` not 0), or pieces left out by an op that says why, and no reason given */
export function editViolations(op: string, seq: number, r: number, issues: readonly string[], skipped = 0): readonly Violation[] {
  if (issues.length) return NONE;
  const id = `edit ${op}`;
  if (r !== 0) return [{ rule: "edit.refused-no-reason", id, cause: `code ${r} (edit ${seq})` }];
  return skipped > 0 && SKIPS_EXPLAINED.has(op) ? [{ rule: "edit.skipped-no-reason", id, cause: `${skipped} pieces left out (edit ${seq})` }] : NONE;
}

type Sink = Pick<Console, "warn" | "error">;
/** events told before the oldest is forgotten (and may be told again) */
export const TOLD_MAX = 512;

/** Logs breaks once each: a snapshot's (`scope`) while it stays broken, an event's (rule and id) once a session. */
export class InvariantLog {
  private open = new Map<string, Set<string>>();
  private told = new Set<string>();
  constructor(private sink: Sink = console, private on = invariantsOn) {}

  /** `found` is everything broken in `scope` now: those not broken at its last check are logged */
  snapshot(scope: string, found: readonly Violation[]): readonly Violation[] {
    if (!this.on) return NONE;
    const was = this.open.get(scope);
    if (!found.length && !was?.size) return NONE;
    const now = new Set<string>(), fresh: Violation[] = [];
    for (const v of found) {
      const k = `${v.rule}|${v.id}|${v.cause}`;
      if (now.has(k)) continue;
      now.add(k);
      if (!was?.has(k)) fresh.push(v);
    }
    this.open.set(scope, now);
    for (const v of fresh) this.log(v);
    return fresh;
  }

  event(v: Violation): boolean {
    const k = `${v.rule}|${v.id}`;
    if (!this.on || this.told.has(k)) return false;
    if (this.told.size >= TOLD_MAX) this.told.delete(this.told.values().next().value!);
    this.told.add(k);
    this.log(v);
    return true;
  }

  get toldCount() {
    return this.told.size;
  }

  private log(v: Violation) {
    const r = RULES[v.rule];
    this.sink[r.level](`[invariant] ${v.rule} ${v.id}: ${v.cause}. ${r.means}`, v); // i18n-ignore: a developer diagnostic
  }
}

/** this thread's log (the page and each worker keep their own) */
export const invariants = new InvariantLog();
