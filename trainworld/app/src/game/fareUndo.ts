// T-1130: fare changes undo and redo with the game's keys and buttons while they are the player's
// last edits. Fares live in the clock worker, outside the sim's edit history (the track model's,
// in Rust), so their steps are kept here and the sim's undo takes over when none applies.
// T-4617: a sandbox's border multipliers are settings of the same kind, kept as steps beside the fares'.

import { computed, signal } from "@preact/signals";
import { perStopFare, tidyPerStop, tidyNodes, type FareNode } from "./fareCurve";
import { moneyState } from "./money";
import { noteFareEdit } from "./fareEstimate";
import { gameStamp } from "../workers/clockClient";
import { edit, editsSent, setBorder, setFarePerStop, setFares } from "./world";
import { keyIsTheirs } from "./keys";

type Ends = { perStop: number } | { fares: FareNode[] } | { pair: string; value: number | null };
interface Step { from: Ends; to: Ends }
const undos: Step[] = [], redos: Step[] = [];
/** What each undo since the last other edit took back, newest last, so redo keeps the order. */
const undone: ("setting" | "sim")[] = [];
/** `editsSent` and the game (`gameStamp`) when the steps were taken; any other edit since, or another game, drops them. */
let at = 0, atGame = 0;
const version = signal(0);

/** Each setting last sent from here and when, by `what`: the game's own copy may not have caught up yet. */
const sent = new Map<string, { ends: Ends; t: number }>();
const what = (e: Ends) => ("fares" in e ? "fares" : "perStop" in e ? "perStop" : e.pair);
/** The value of setting `key` sent in the past 3 s, if any */
const recent = (key: string): Ends | undefined => { const s = sent.get(key); return s && performance.now() - s.t < 3000 ? s.ends : undefined; };

const sameNodes = (a: FareNode[] | undefined, b: FareNode[]) => !!a && JSON.stringify(a) === JSON.stringify(b);
const borderNow = (pair: string) => moneyState.peek()?.borders?.[pair] ?? null;
/** Whether the game's setting is `e`, or is about to be (sent in the past 3 s); after a load it
 * is neither, so a step from the game before cannot apply. */
function isNow(e: Ends): boolean {
  const r = recent(what(e));
  if ("fares" in e) return sameNodes(moneyState.peek()?.fares.nodes, e.fares) || (!!r && "fares" in r && sameNodes(r.fares, e.fares));
  if ("perStop" in e) return perStopFare(moneyState.peek()?.fares) === e.perStop || (!!r && "perStop" in r && r.perStop === e.perStop);
  return borderNow(e.pair) === e.value || (!!r && "pair" in r && r.value === e.value);
}
const send = (e: Ends, silent = true) => {
  sent.set(what(e), { ends: e, t: performance.now() });
  if ("pair" in e) return setBorder(e.pair, e.value, silent);
  noteFareEdit();
  return "perStop" in e ? setFarePerStop(e.perStop, silent) : setFares(e.fares, silent);
};
const fresh = () => {
  if (editsSent.peek() === at && gameStamp.peek() === atGame) return;
  undos.length = redos.length = undone.length = 0;
  sent.clear();
  at = editsSent.peek();
  atGame = gameStamp.peek();
};
/** The step an undo of a setting would take back, if the setting is still where it left it. */
const nextUndo = () => { fresh(); const s = undos[undos.length - 1]; return s && isNow(s.to) ? s : undefined; };

/** Whether Ctrl+Z would take back a fare change now (the Fare graph's undo button); a border step next is not one. */
export const canUndoFares = computed(() => {
  void version.value; void editsSent.value; void gameStamp.value; void moneyState.value;
  const s = nextUndo();
  return !!s && !("pair" in s.to);
});

/** A setting changed by the player: sent, and kept as a step to undo. */
function change(from: Ends | undefined, to: Ends, same: boolean) {
  if (from && !same) {
    undos.push({ from, to });
    redos.length = 0;
    undone.length = 0;
    version.value++;
  }
  return send(to, same);
}

/** The player's fare change: sent, and kept as a step to undo. */
export function changeFares(nodes: FareNode[]) {
  fresh();
  const r = recent("fares");
  const was = r && "fares" in r ? r.fares : moneyState.peek()?.fares.nodes;
  const to = tidyNodes(nodes);
  return change(was && { fares: was }, { fares: to }, !!was && sameNodes(was, to));
}

export function changeFarePerStop(value: number) {
  fresh();
  const r = recent("perStop");
  const was = r && "perStop" in r ? r.perStop : perStopFare(moneyState.peek()?.fares);
  const perStop = tidyPerStop(value);
  return change({ perStop: was }, { perStop }, was === perStop);
}

/** T-4617: the player's border multiplier for `pair` ("DE|FR"), null for the pair's own: sent, and kept as a step. */
export function changeBorder(pair: string, value: number | null) {
  fresh();
  const r = recent(pair);
  const was = r && "pair" in r ? r.value : borderNow(pair);
  return change({ pair, value: was }, { pair, value }, was === value);
}

export function undo() {
  const s = nextUndo();
  if (!s) {
    undone.push("sim");
    return edit({ op: "undo" }, true);
  }
  undos.pop();
  redos.push(s);
  undone.push("setting");
  version.value++;
  return send(s.from);
}

export function redo() {
  fresh();
  const kind = undone.pop();
  const s = redos[redos.length - 1];
  if (kind !== "setting" || !s || !isNow(s.from)) return edit({ op: "redo" }, true);
  redos.pop();
  undos.push(s);
  version.value++;
  return send(s.to);
}

/** The game's undo keys (Ctrl+Z; Ctrl+Y or Ctrl+Shift+Z to redo) for a dialog that keeps keys from the game's own handler
 * (main.ts), not while typing in a box; true when it was one. */
export function undoKeys(e: KeyboardEvent): boolean {
  if (!(e.ctrlKey || e.metaKey) || e.altKey || keyIsTheirs(e)) return false;
  const k = e.key.toLowerCase();
  if (k === "z" && !e.shiftKey) { e.preventDefault(); void undo(); return true; }
  if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); void redo(); return true; }
  return false;
}
