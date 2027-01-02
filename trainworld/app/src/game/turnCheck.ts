// T-8720 (docs/architecture.md "Taking turns on a shared map"): the checks of the shared map in hand, sent from the main thread,
// as a long edit blocks the clock worker. The worker says what to send and when (`TurnAsk`), and alone knows what an answer means
// (workers/turnInHand.ts). A game that isn't shared sends nothing and has no timer.

import { effect } from "@preact/signals";
import { accountState, cloudContext, session } from "./account";
import { accountList, mineOf } from "./accountGames";
import { postTurn, saveSlotsState, turnNews } from "../workers/clockClient";
import { checkTurn } from "../workers/cloud";
import { tieOf } from "../workers/versions";
import type { TurnAsk } from "../workers/protocol";

let ask: TurnAsk | null = null;
let timer: ReturnType<typeof setTimeout> | undefined;
/** a check is out; `again`: one more at once when it is back, as what it asked is no longer what the worker wants to know */
let out = false, again = false;
/** the server has all there is, so the turn can go back without a save */
let alone = false;

const contextOf = (acct: string) => {
  const ctx = cloudContext();
  return ctx?.on && ctx.acct === acct ? ctx : null;
};

async function check(): Promise<void> {
  clearTimeout(timer);
  if (!ask) return;
  if (out) { again = true; return; }
  out = true;
  again = false;
  const { map, acct, n, turn, want, done } = ask, ctx = contextOf(acct);
  const got = ctx && await checkTurn(ctx, map, { turn, ...(want ? { want } : {}), ...(done ? { done } : {}) }).catch(() => null);
  out = false;
  if (again) return check();
  if (!ask) return;
  // (until the worker, which may be busy for long, says otherwise)
  timer = setTimeout(check, ask.everyMs);
  postTurn({ kind: "turnAnswer", map, n, got });
}

/** The player asks for the turn, or stops asking. */
export const askForTurn = (on: boolean) => postTurn({ kind: "turnAct", act: on ? "ask" : "stop" });
export const handOver = () => postTurn({ kind: "turnAct", act: "give" });

let started = false;
export function startTurnChecks() {
  if (started) return;
  started = true;
  effect(() => {
    const now = turnNews.value;
    if (!now) return;
    if (now.last) {
      const { map, acct, turn } = now.last, ctx = contextOf(acct);
      if (ctx) void checkTurn(ctx, map, { turn, done: true }).catch(() => null);
    }
    if (now.alone !== undefined) alone = now.alone;
    if (now.ask === undefined) return;
    ask = now.ask;
    clearTimeout(timer);
    if (ask && ask.inMs > 0) timer = setTimeout(check, ask.inMs);
    else void check();
  });
  // with something left to save, the worker sends the save and the turn with it, if the browser gives it the time
  addEventListener("pagehide", () => {
    const ctx = ask && (alone || ask.done) && contextOf(ask.acct);
    if (ctx) void checkTurn(ctx, ask!.map, { turn: ask!.turn, done: true });
  });
  addEventListener("online", () => void check());
  document.addEventListener("visibilitychange", () => { if (!document.hidden) void check(); });
  effect(() => { void session.value; void accountState.value; void check(); });
  // the game being played was shared with friends, here or on another device
  effect(() => {
    void accountList.value;
    const { slots, active } = saveSlotsState.value, rec = slots.find((s) => s.key === active)?.cloud, tie = tieOf(rec);
    const mine = tie && contextOf(tie.acct) ? mineOf([tie.id]) : undefined;
    if (mine && rec?.shared?.map !== mine.map) postTurn({ kind: "turnShared", game: mine.game, map: mine.map });
  });
}
