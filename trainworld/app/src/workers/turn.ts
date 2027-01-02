// T-8659 (docs/architecture.md "Taking turns on a shared map"): what a page does about the turn on a shared map, decided from
// facts and the server's answer alone, never from what it was doing before. No clock, storage or network here.
//
// What must hold: a page changes a shared map only while it has the turn, on the newest version, and a change that isn't on
// the server when the turn is gone becomes a game of that player's own before anything replaces it.

import { editOf, syncedEditOf } from "./versions";
import type { StoredSave, SyncRecord } from "./saveFile";

/** A save on its way or whose answer was lost: its random upload id, and the last change and save time of its bytes. */
export interface Sent { id: string; edit: number; at: number }

/** One copy of the map in this browser: the game in the page's memory, or the slot's bytes. */
export interface MapCopy {
  /** the server's version it is built on; 0 when that isn't known, or it has gone its own way */
  rev: number;
  /** the time of the last change in it, and of its last state (the clock's progress too) */
  edit: number; at: number;
  /** the same two of what the server is known to have of it */
  savedEdit: number; savedAt: number;
  sent: Sent[];
}

/** `free`: the turn if nobody has it (a map opened, or built in). `asked`: the player pressed Ask. */
export type Wanting = "no" | "free" | "asked";
export type TurnState = "free" | "yours" | "coming" | "asked" | "taken";
/** `n`: `Facts.n` when the check was sent. `used`: the turn id can't be had any more (the server's `turn-used`). */
export type TurnAnswer = { n: number; state: TurnState; rev: number; upload: string } | { n: number; state: "used" };

export interface Facts {
  /** moves on with every fact an answer under way can't know of: a save confirmed, a version loaded, a turn given back */
  n: number;
  wanting: Wanting;
  /** the turn id is over (had before, or given or taken back) or there is none. The page keeps which id it ended, never a yes or no:
   * another tab may have picked a new one since. Until a new one is picked every check carries `done`: one alone can be lost, and
   * the request would go on waiting for a page that no longer asks */
  spent: boolean;
  memory: MapCopy;
  /** the last change in memory that is another tab's to settle, as the slot had it when that tab took the slot's lock. What is
   * confirmed says nothing of this: a tab that gets the lock back settles all that is unsent */
  theirs?: number;
  /** the slot's bytes, when another tab wrote them (their write id isn't the memory's). Only for the tab with the slot's lock:
   * without it they are the other tab's to settle. */
  slot?: MapCopy;
  busy?: "save" | "load";
  /** the last answer that said whose turn it is */
  last?: { state: TurnState; rev: number; upload: string };
}

export type Side = "memory" | "slot";
/** What the page shows; `own`: it is in its own copy now. */
export type TurnShown = "mine" | "coming" | "asked" | "watching" | "unsure" | "own";
export type TurnStep =
  /** each of `sides` becomes an own copy, the first is the one played on, and the turn is given back (`done`) */
  | { do: "copy"; sides: Side[] }
  /** the turn given back: in the last save, of the slot as it is then, or alone */
  | { do: "give"; save: boolean }
  | { do: "load"; from: "slot" | "server" }
  /** `send`: there are changes to send, when the time since the last save allows */
  | { do: "build"; send: boolean }
  /** the turn asked for, now or in 5 s; `fresh`: with a new id, stored first */
  | { do: "want"; soon: boolean; fresh: boolean }
  /** `done`: the turn id is over from here (`spent`), which the server is told at once */
  | { do: "watch"; done: boolean }
  /** the same check again, at once */
  | { do: "again"; fresh: boolean }
  /** what was begun (a save, a load) goes on */
  | { do: "wait" }
  | { do: "unsure" };
export interface Decision {
  step: TurnStep;
  /** whether the map may be changed now; undefined: as before */
  build?: boolean;
  shows?: TurnShown;
  wanting: Wanting;
  /** the copies with what this answer confirmed */
  memory: MapCopy;
  slot?: MapCopy;
}

/** Whether this isn't the state the server has. Never "later than": the computer's clock can be set back. */
export const unsent = (c: MapCopy) => c.edit !== c.savedEdit;
/** Whether this page has to settle what is unsent in its memory (`theirs`: `Facts.theirs`). */
export const owed = (c: MapCopy, theirs: number | undefined) => unsent(c) && c.edit !== theirs;
const ahead = (c: MapCopy) => c.at !== c.savedAt;

/** `c` once the server is known to have version `rev`, made by upload `upload`. One of this copy's own moves it on and confirms
 * the changes in that save's bytes, no later ones. The others sent were built on the same version, so they are refused. */
export function confirmed(c: MapCopy, { rev, upload }: { rev: number; upload: string }): MapCopy {
  const own = c.sent.find((s) => s.id === upload);
  return own ? { ...c, rev, savedEdit: own.edit, savedAt: own.at, sent: [] } : c;
}

/** A slot's bytes as its record has them. Bytes without the record's write id came from a tab that knows nothing of sharing:
 * what they are built on isn't known, so they count as unsent, on no version. */
export function copyOf(stored: Pick<StoredSave, "at" | "edit" | "write">, rec: SyncRecord): MapCopy {
  const c = { edit: editOf(stored), at: stored.at };
  if (!rec.shared || stored.write !== rec.shared.write) return { ...c, rev: 0, savedEdit: 0, savedAt: 0, sent: [] };
  return { ...c, rev: rec.rev, savedEdit: syncedEditOf(rec), savedAt: rec.syncedAt, sent: rec.shared.sent };
}

/** The one rule: the first that fits `answer`, or null for no answer in 20 s (also signed out, a 404 without a code, a 503).
 * `gone`, `off` and `banned` aren't answers about the turn. */
export function decide(f: Facts, answer: TurnAnswer | null): Decision {
  const now = answer && answer.state !== "used" ? answer : f.last;
  const memory = now ? confirmed(f.memory, now) : f.memory;
  const slot = f.slot && now ? confirmed(f.slot, now) : f.slot;
  // without an answer a copy can be newer than the last one: saved or loaded since
  const same = (c: MapCopy) => c.rev > 0 && (!now || c.rev === now.rev || (!answer && c.rev > now.rev));
  const others = now?.state === "taken" || now?.state === "coming" || now?.state === "asked";
  const is = (step: TurnStep, shows?: TurnShown, build?: boolean, wanting = f.wanting): Decision => ({ step, build, shows, wanting, memory, slot });

  if (!answer) return is({ do: "unsure" }, "unsure", f.wanting !== "no" && !others && !slot && same(memory));
  if (answer.n !== f.n) return { ...is({ do: "again", fresh: false }), memory: f.memory, slot: f.slot };
  if (answer.state === "used") return is({ do: "again", fresh: true });

  const mine = owed(memory, f.theirs), slots = !!slot && unsent(slot), lost = (c: MapCopy) => !same(c) || others;
  // a change in memory has no slot to go to once another tab wrote the slot
  if ((mine && (slot || lost(memory))) || (slots && lost(slot))) {
    const sides: Side[] = [];
    if (mine) sides.push("memory");
    if (slots) sides.push("slot");
    return is({ do: "copy", sides }, "own", true, "no");
  }
  if (answer.state === "yours") {
    if (f.wanting === "no") {
      const last = slot ?? memory;
      return is(f.busy === "save" ? { do: "wait" } : { do: "give", save: same(last) && ((slot ? slots : mine) || ahead(last)) }, "watching", false);
    }
    if (slot || !same(memory)) return is(f.busy === "load" ? { do: "wait" } : { do: "load", from: slot && same(slot) ? "slot" : "server" }, "coming", false);
    return is({ do: "build", send: mine && f.busy !== "save" }, "mine", true, "free");
  }
  if (answer.state === "free" && (f.wanting !== "no" || mine || slots))
    return is({ do: "want", soon: false, fresh: f.spent }, "coming", false);
  if (others && f.wanting === "asked") return is({ do: "want", soon: true, fresh: f.spent }, answer.state === "coming" ? "coming" : "asked", false);
  // a `want` sent while the turn was free can find someone first: left waiting, an owner's would take the turn from them. No
  // answer to a plain check says that it waits, so the id is ended whatever this one is
  return is({ do: "watch", done: !f.spent }, "watching", false, "no");
}
