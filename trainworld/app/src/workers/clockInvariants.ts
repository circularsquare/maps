// T-5477: the track model's runtime invariants (sim/src/track/invariants.rs), on for dev builds, the 8800 server and
// `?invariants=1`: the lines an edit touched once its follow-up has run, and an idle sweep of every line, a few a second
// (faster once after a game opens), each break posted to the page (ui/InvariantPill.tsx).

import type { InvariantBreak } from "./protocolState";
import { cs, send } from "./clockState";
import { drawnJoinBreaks } from "../map/drawnJoins";
import { drawnLines, game, keptLineRails } from "./clockMain";
import { followUp } from "./clockFollowUp";
import { isPanic, MODEL_RESTORED, panicState, quiet, recover } from "./clockPanic";
import { i5Breaks, linesById, linesDiffer } from "./railPolylines";

const TICK_MS = 200;
/** lines a tick: 5 a second idle; the sweep after a game opens goes through them all within a few seconds */
const IDLE_LINES = 1, OPEN_LINES = 50;

let on = false;
let queue: number[] = [];
let sweptGame = -1;
let opening = false;
let editedGame = -1;
let queued = false;
let drawnDirty = false;

export function startInvariants() {
  on = true;
  cs.api?.set_invariants(true);
  setInterval(tick, TICK_MS);
}

function post(json: string) {
  if (!json) return;
  const breaks = JSON.parse(json) as InvariantBreak[];
  if (opening) for (const b of breaks) b.opening = true;
  if (breaks.length) send({ kind: "invariants", breaks });
}

/** T-5473 I5 (drawn equals routed) over every line's drawn polylines and stand points */
function checkDrawn(model: NonNullable<typeof cs.api>) {
  const fresh = model.line_polylines();
  const breaks = i5Breaks(fresh, model.stop_stand_points(), cs.frame);
  const kept = keptLineRails(model);
  if (kept) {
    const { rails, entries } = drawnLines();
    for (const b of drawnJoinBreaks(rails, entries)) breaks.push(b);
    for (const line of linesDiffer(kept, linesById(fresh))) {
      breaks.push({ inv: "I5", line, node: null, cause: "kept rows out of date", detail: "kept drawn rows differ from the sim's" }); // i18n-ignore: dev only
    }
  }
  if (breaks.length) send({ kind: "invariants", breaks: breaks.map((b) => ({ ...b, opening, name: model.line_name(b.line) })) });
}

/** after an edit's follow-up: the lines it changed, and the breaks its apply noted (I3, I4); full-map I5 waits for a quiet sweep */
export function checkEditInvariants() {
  if (!on || !cs.api) return;
  editedGame = game;
  opening = false;
  post(cs.api.check_invariants_edit());
  drawnDirty = true;
}

function tick() {
  if (queued || !cs.api || panicState.modelDown || cs.midLoad || followUp) return;
  queued = true;
  // (in the message queue, so it never reads a model a message is part way through)
  cs.messages = cs.messages.then(sweepSome).catch((err) => send({ kind: "error", message: String(err) })).finally(() => { queued = false; });
}

async function sweepSome() {
  const model = cs.api;
  if (!model || panicState.modelDown || cs.midLoad || followUp) return;
  try {
    // (a model rebuilt after a panic starts its switch off again)
    model.set_invariants(true);
    const lines = () => Array.from(model.invariant_lines()).reverse();
    // (I5 reads every line at once, so once a lap or once quiet after an edit)
    const newLap = sweptGame !== game || !queue.length;
    if (newLap) {
      opening = sweptGame !== game && editedGame !== game;
      sweptGame = game;
      queue = lines();
    }
    if (newLap || (drawnDirty && quiet())) {
      drawnDirty = false;
      checkDrawn(model);
    }
    const ids = queue.splice(Math.max(0, queue.length - (opening ? OPEN_LINES : IDLE_LINES)));
    post(model.check_invariants_lines(Uint32Array.from(ids)));
  } catch (err) {
    if (isPanic(err)) await recover(err, "the invariants sweep", MODEL_RESTORED, performance.now()); // i18n-ignore: diagnostics
    else send({ kind: "error", message: String(err) });
  }
}
