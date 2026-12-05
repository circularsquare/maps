// T-5477: the track model's runtime invariants (sim/src/track/invariants.rs), on for dev builds, the 8800 server and
// `?invariants=1`: the lines an edit touched once its follow-up has run, and an idle sweep of every line, a few a second
// (faster once after a game opens), each break posted to the page (ui/InvariantPill.tsx).

import type { InvariantBreak } from "./protocolState";
import { api, messages, midLoad, putMessages, send } from "./clockState";
import { game } from "./clockMain";
import { followUp } from "./clockFollowUp";
import { isPanic, modelDown, MODEL_RESTORED, recover } from "./clockPanic";

const TICK_MS = 200;
/** lines a tick: 5 a second idle; the sweep after a game opens goes through them all within a few seconds */
const IDLE_LINES = 1, OPEN_LINES = 50;

let on = false;
let queue: number[] = [];
let sweptGame = -1;
let opening = false;
let queued = false;

export function startInvariants() {
  on = true;
  api?.set_invariants(true);
  setInterval(tick, TICK_MS);
}

function post(json: string) {
  if (!json) return;
  const breaks = JSON.parse(json) as InvariantBreak[];
  if (breaks.length) send({ kind: "invariants", breaks });
}

/** after an edit's follow-up: the lines it changed, and the breaks its apply noted (I3, I4) */
export function checkEditInvariants() {
  if (on && api) post(api.check_invariants_edit());
}

function tick() {
  if (queued || !api || modelDown || midLoad || followUp) return;
  queued = true;
  // (in the message queue, so it never reads a model a message is part way through)
  putMessages(messages.then(sweepSome).catch((err) => send({ kind: "error", message: String(err) })).finally(() => { queued = false; }));
}

async function sweepSome() {
  const model = api;
  if (!model || modelDown || midLoad || followUp) return;
  try {
    // (a model rebuilt after a panic starts its switch off again)
    model.set_invariants(true);
    const lines = () => Array.from(model.invariant_lines()).reverse();
    if (sweptGame !== game) {
      sweptGame = game;
      queue = lines();
      opening = true;
    } else if (!queue.length) {
      queue = lines();
      opening = false;
    }
    const ids = queue.splice(Math.max(0, queue.length - (opening ? OPEN_LINES : IDLE_LINES)));
    post(model.check_invariants_lines(Uint32Array.from(ids)));
  } catch (err) {
    if (isPanic(err)) await recover(err, "the invariants sweep", MODEL_RESTORED, performance.now()); // i18n-ignore: diagnostics
    else send({ kind: "error", message: String(err) });
  }
}
