// How the page calls off a question the clock worker is busy with (T-8006), or an edit's train work (T-7966). No message reaches
// a worker while WASM runs, but it can read an object URL then: the message carries the address of one, and the page revokes
// it. Called off, a question is answered `skipped`, and the train work begins again after the edit that called it off.

import { TRAITS } from "./editTraits";
import { type EditOp, sameOp, type ToClock } from "./protocol";

type Question = Extract<ToClock, { kind: "query" }>["q"];

class StopSign {
  private url: string | null = null;
  /** the newest question that carries it */
  asked: Question | null = null;
  carriedBy(q: Question): string {
    this.asked = q;
    return this.address();
  }
  address(): string {
    // (Firefox writes an XML error to the console at each read of one without a type)
    return this.url ??= URL.createObjectURL(new Blob(["1"], { type: "text/plain" }));
  }
  callOff() {
    if (this.url) URL.revokeObjectURL(this.url);
    this.url = this.asked = null;
  }
}

/** What the pointer rests on. */
const pointerSign = new StopSign();
/** A right click for a loop, which goes on while the pointer moves. */
const clickSign = new StopSign();
const priceSign = new StopSign();
const rebuildSign = new StopSign();
/** The train work owed by the newest edit that carries one. */
const workSign = new StopSign();

/** The sign `q` carries; none for a question that is never called off. */
export function signFor(q: Question): string | undefined {
  switch (q.what) {
    case "blueprintQuote":
    case "constructCost": return priceSign.address();
    case "rebuildQuote":
      rebuildSign.callOff();
      return rebuildSign.address();
    case "editPath":
    case "platformReach": return pointerSign.carriedBy(q);
    case "loopTiers":
      if (!q.clicked) return pointerSign.carriedBy(q);
      // (one loop is asked for at a time, so nobody waits for the last one any more)
      clickSign.callOff();
      return clickSign.carriedBy(q);
    default: return undefined;
  }
}

/** The sign edit `op` carries for its train work, which the next such edit calls off: a stop click joins the run the work is
 * for, an undo or redo changes it, and each begins it again anyway. None for any other edit. */
export function signForEdit(op: EditOp): string | undefined {
  if (!TRAITS[op.op].lineStops && op.op !== "undo" && op.op !== "redo") return undefined;
  workSign.callOff();
  return workSign.address();
}

/** The pointer has left what its question is about. */
export const callOffPointer = () => pointerSign.callOff();

/** The click on what `q` hovers: it takes over what the hover works out, so the hover goes on. */
function clickOf(q: Question | null, op: EditOp): boolean {
  if (q?.what === "editPath") return sameOp(q.op, op);
  return q?.what === "platformReach" && op.op === "platformStop" && op.line === q.line && op.station === q.station && op.side === q.side && op.place === q.place;
}

const GOES_FIRST = new Set<ToClock["kind"]>(["edit", "leave", "saveSlot", "import", "newGame", "flush", "export", "flipSide"]);

/** Before `msg` is posted: calls off what it would wait behind. */
export function callOffFor(msg: ToClock) {
  if (!GOES_FIRST.has(msg.kind)) return;
  priceSign.callOff();
  rebuildSign.callOff();
  clickSign.callOff();
  if (msg.kind !== "edit" || !clickOf(pointerSign.asked, msg.op)) pointerSign.callOff();
}

/** Both prices share one refresh. A save is already ahead of the retry in the worker's queue.
 * An edit can change the version, so let its answer reach the page first. */
export class PriceRetry {
  // null while a new version is coming. A deferred batch can deliver the edit before the
  // skipped price's promise callback runs.
  private refresh?: (() => void) | null;

  skipped(pending: number, refresh: () => void) {
    if (this.refresh === null) return;
    this.refresh = refresh;
    this.answered(pending);
  }

  // A patched or early edit can answer before its state. That version will ask by itself.
  versionComing() {
    this.refresh = null;
  }

  versionChanged() {
    this.refresh = undefined;
  }

  answered(pending: number) {
    if (pending || !this.refresh) return;
    const refresh = this.refresh;
    this.refresh = undefined;
    refresh();
  }
}

/** Worker: whether the sign at `url` is down. */
export function isDown(url: string): boolean {
  const x = new XMLHttpRequest();
  try {
    x.open("GET", url, false);
    x.send();
    return x.status !== 200;
  } catch { return true; }
}

/** Worker: `work`, a question or the settle of owed train work, which the page may call off by its sign at `url`; and whether
 * it did. */
export function underSign<T>(api: { begin_question(): void; end_question(): boolean }, url: string, work: () => T): { out: T; off: boolean } {
  (globalThis as { twCalledOff?: () => boolean }).twCalledOff = () => isDown(url);
  api.begin_question();
  let off = false, out: T;
  try { out = work(); } finally {
    // (a panic in `work` still holds the model, and is the error to report)
    try { off = api.end_question(); } catch { /* as above */ }
  }
  return { out, off };
}

let readable: boolean | undefined;
/** Worker: whether this browser reads a sign at all. Where it doesn't, every question would seem called off. */
export function signsWork(): boolean {
  if (readable === undefined) {
    const own = URL.createObjectURL(new Blob(["1"], { type: "text/plain" }));
    readable = !isDown(own);
    URL.revokeObjectURL(own);
  }
  return readable;
}
