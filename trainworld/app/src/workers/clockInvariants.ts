// T-5477: the track model's runtime invariants (sim/src/track/invariants.rs), on for dev builds, the 8800 server and
// `?invariants=1`: immediate edit checks after follow-up, then I1, I2 and I5 together while quiet. I8 reads every
// pushed piece once, as a game opens.
// Changed lines go first, so a break can still be traced to the edit that caused it.

import type { InvariantBreak } from "./protocolState";
import { cs, lappedAsync, send } from "./clockState";
import { drawnJoinBreaks } from "../map/drawnJoins";
import { drawnLines, game, keptLineRails, plannedLines, stateRows } from "./clockMain";
import { followUp } from "./clockFollowUp";
import { isPanic, MODEL_RESTORED, panicState, quiet, recover } from "./clockPanic";
import { placesFinal } from "./linePlaces";
import { i5Breaks, linesById, linesDiffer } from "./railPolylines";

const TICK_MS = 200;
/** lines a tick: 5 a second idle; the sweep after a game opens goes through them all within a few seconds */
const IDLE_LINES = 1, OPEN_LINES = 50;

let on = false;
let queue = new Set<number>();
const priority = new Set<number>();
let sweptGame = -1;
let fastSweep = false;
let queued = false;
let drawnRead = -1;
/** Whether the last sweep of kept rows had their places, so checked their joins */
let joinsRead = false;

export function startInvariants() {
  on = true;
  cs.api?.set_invariants(true);
  setInterval(tick, TICK_MS);
}

function post(result: string | InvariantBreak[]) {
  if (!result) return;
  const breaks = typeof result === "string" ? JSON.parse(result) as InvariantBreak[] : result;
  if (!cs.edited) for (const b of breaks) b.opening = true;
  if (breaks.length) send({ kind: "invariants", breaks });
}

function checkDrawn(model: NonNullable<typeof cs.api>, ids: Uint32Array, kept: ReturnType<typeof keptLineRails>) {
  const fresh = model.line_polylines_of(ids);
  const breaks = i5Breaks(model, fresh, model.stop_stand_points_of(ids), cs.frame);
  if (kept) {
    const { rails, entries } = drawnLines();
    // Until their places are in, lines are drawn on their own tracks, with gaps the layout closes.
    if (joinsRead) for (const b of drawnJoinBreaks(rails, entries, ids)) breaks.push(b);
    const expected = linesById(fresh);
    for (const [id, rows] of plannedLines) expected.set(id, rows);
    for (const line of linesDiffer(kept, expected, ids)) {
      breaks.push({ inv: "I5", line, node: null, cause: "kept rows out of date", detail: "kept drawn rows differ from the sim's" }); // i18n-ignore: dev only
    }
  }
  if (breaks.length) post(breaks.map((b) => ({ ...b, name: model.line_name(b.line) })));
}

/** after an edit's follow-up: the lines it changed, and the breaks its apply noted (I3, I4) */
export function checkEditInvariants() {
  if (!on || !cs.api) return;
  fastSweep = false;
  post(cs.api.check_invariants_edit());
}

function canSweep() {
  return cs.api && !panicState.modelDown && !cs.midLoad && !followUp && quiet() ? cs.api : null;
}

function tick() {
  if (queued || !canSweep()) return;
  queued = true;
  // (in the message queue, so it never reads a model a message is part way through)
  cs.messages = cs.messages.then(() => lappedAsync("invariants sweep", sweepSome))
    .catch((err) => send({ kind: "error", message: String(err) })).finally(() => { queued = false; });
}

async function sweepSome() {
  const model = canSweep();
  if (!model) return;
  try {
    // (a model rebuilt after a panic starts its switch off again)
    model.set_invariants(true);
    const kept = keptLineRails(model);
    const changed = kept && sweptGame === game && drawnRead !== stateRows.readNumber
      ? stateRows.changedSince(drawnRead, 2) : undefined;
    if (sweptGame !== game) post(model.check_invariants_pushes());
    if (sweptGame !== game || (!queue.size && !priority.size) || changed === null) {
      fastSweep = sweptGame !== game && !cs.edited;
      sweptGame = game;
      priority.clear();
      queue = new Set(model.invariant_lines());
      if (kept) for (const id of kept.keys()) queue.add(id);
      else drawnRead = -1;
    }
    if (kept) {
      drawnRead = stateRows.readNumber;
      const placed = placesFinal(kept);
      if (placed && !joinsRead) for (const id of kept.keys()) queue.add(id);
      joinsRead = placed;
    }
    if (changed) for (const id of changed) {
      queue.delete(id);
      priority.add(id);
    }
    const ids = new Uint32Array(Math.min(fastSweep ? OPEN_LINES : IDLE_LINES, priority.size + queue.size));
    for (let i = 0; i < ids.length; i++) {
      const pending = priority.size ? priority : queue;
      ids[i] = pending.values().next().value!;
      pending.delete(ids[i]);
    }
    post(model.check_invariants_lines(ids));
    if (!ids.length) return;
    checkDrawn(model, ids, kept);
  } catch (err) {
    if (isPanic(err)) await recover(err, "the invariants sweep", MODEL_RESTORED); // i18n-ignore: diagnostics
    else send({ kind: "error", message: String(err) });
  }
}
