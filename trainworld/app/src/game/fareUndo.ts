// T-1130: fare changes undo and redo with the game's keys and buttons while they are the player's
// last edits. Fares live in the clock worker, outside the sim's edit history (the track model's,
// in Rust), so their steps are kept here and the sim's undo takes over when none applies.
// T-4617: a sandbox's border multipliers are settings of the same kind, kept as steps beside the fares'.

import { computed, signal } from "@preact/signals";
import { tidyNodes, type FareNode } from "./fareCurve";
import { moneyState } from "./money";
import { noteFareEdit } from "./fareEstimate";
import { gameStamp } from "../workers/clockClient";
import { edit, editsSent, setBorder, setFares } from "./world";

/** A setting's two ends: the fare curve's nodes, or (T-4617) a border pair's multiplier, null for the pair's own. */
type Ends = { fares: FareNode[] } | { pair: string; value: number | null };
interface Step { from: Ends; to: Ends }
const undos: Step[] = [], redos: Step[] = [];
/** What each undo since the last other edit took back, newest last, so redo keeps the order. */
const undone: ("setting" | "sim")[] = [];
/** `editsSent` and the game (`gameStamp`) when the steps were taken; any other edit since, or another game, drops them. */
let at = 0, atGame = 0;
const version = signal(0);

/** The setting last sent from here and when: the game's own copy may not have caught up yet. */
let sent: { ends: Ends; t: number } | null = null;
const recent = () => !!sent && performance.now() - sent.t < 3000;

const sameNodes = (a: FareNode[] | undefined, b: FareNode[]) => !!a && JSON.stringify(a) === JSON.stringify(b);
const borderNow = (pair: string) => moneyState.peek()?.borders?.[pair] ?? null;
/** Whether the game's setting is `e`, or is about to be (sent in the past 3 s); after a load it
 * is neither, so a step from the game before cannot apply. */
function isNow(e: Ends): boolean {
  if ("fares" in e) return sameNodes(moneyState.peek()?.fares.nodes, e.fares) || (recent() && "fares" in sent!.ends && sameNodes(sent!.ends.fares, e.fares));
  return borderNow(e.pair) === e.value || (recent() && "pair" in sent!.ends && sent!.ends.pair === e.pair && sent!.ends.value === e.value);
}
const send = (e: Ends) => {
  sent = { ends: e, t: performance.now() };
  if ("pair" in e) return setBorder(e.pair, e.value);
  noteFareEdit();
  return setFares(e.fares);
};
const fresh = () => {
  if (editsSent.peek() === at && gameStamp.peek() === atGame) return;
  undos.length = redos.length = undone.length = 0;
  sent = null;
  at = editsSent.peek();
  atGame = gameStamp.peek();
};
/** The step an undo of a setting would take back, if the setting is still where it left it. */
const nextUndo = () => { fresh(); const s = undos[undos.length - 1]; return s && isNow(s.to) ? s : undefined; };

/** Whether Ctrl+Z would take back a fare change (or a border multiplier's) now (the Money tab's undo button). */
export const canUndoFares = computed(() => {
  void version.value; void editsSent.value; void gameStamp.value; void moneyState.value;
  return !!nextUndo();
});

/** A setting changed by the player: sent, and kept as a step to undo. */
function change(from: Ends | undefined, to: Ends, same: boolean) {
  if (from && !same) {
    undos.push({ from, to });
    redos.length = 0;
    undone.length = 0;
    version.value++;
  }
  return send(to);
}

/** The player's fare change: sent, and kept as a step to undo. */
export function changeFares(nodes: FareNode[]) {
  fresh();
  const was = recent() && "fares" in sent!.ends ? sent!.ends.fares : moneyState.peek()?.fares.nodes;
  const to = tidyNodes(nodes);
  return change(was && { fares: was }, { fares: to }, !!was && sameNodes(was, to));
}

/** T-4617: the player's border multiplier for `pair` ("DE|FR"), null for the pair's own: sent, and kept as a step. */
export function changeBorder(pair: string, value: number | null) {
  fresh();
  const was = recent() && "pair" in sent!.ends && sent!.ends.pair === pair ? sent!.ends.value : borderNow(pair);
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
  const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement;
  if (!(e.ctrlKey || e.metaKey) || e.altKey || typing) return false;
  const k = e.key.toLowerCase();
  if (k === "z" && !e.shiftKey) { e.preventDefault(); void undo(); return true; }
  if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); void redo(); return true; }
  return false;
}
