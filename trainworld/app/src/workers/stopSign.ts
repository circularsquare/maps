// How the page calls off a question the clock worker is busy with (T-8006). No message reaches a worker while WASM runs, but it
// can read an object URL then: the question carries the address of one, and the page revokes it. Called off, the question
// is answered `skipped`.

import type { EditOp, ToClock } from "./protocol";

type Question = Extract<ToClock, { kind: "query" }>["q"];

class StopSign {
  private url: string | null = null;
  /** the newest question that carries it */
  asked: Question | null = null;
  carriedBy(q: Question): string {
    this.asked = q;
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

/** The sign `q` carries; none for a question that is never called off. */
export function signFor(q: Question): string | undefined {
  switch (q.what) {
    case "clickPath":
    case "viaPath":
    case "platformReach": return pointerSign.carriedBy(q);
    case "loopTiers":
      if (!q.clicked) return pointerSign.carriedBy(q);
      // (one loop is asked for at a time, so nobody waits for the last one any more)
      clickSign.callOff();
      return clickSign.carriedBy(q);
    default: return undefined;
  }
}

/** The pointer has left what its question is about. */
export const callOffPointer = () => pointerSign.callOff();

/** The click on what `q` hovers: it takes over what the hover works out, so the hover goes on. */
function clickOf(q: Question | null, op: EditOp): boolean {
  if (q?.what === "clickPath") return op.op === "toggleStop" && op.line === q.line && op.station === q.station;
  if (q?.what === "viaPath") return op.op === "lineVia" && op.run === undefined && op.line === q.line && op.edge === q.edge && op.slot === q.slot && op.at === q.at;
  if (q?.what !== "platformReach" || !("line" in op) || op.line !== q.line) return false;
  return q.drop ? op.op === "dropExactStop" && op.run === q.drop[0] && op.index === q.drop[1]
    : op.op === "platformStop" && op.station === q.station && op.side === q.side && op.place === q.place;
}

const GOES_FIRST = new Set<ToClock["kind"]>(["edit", "leave", "saveSlot", "import", "newGame", "flush", "export", "flipSide"]);

/** Before `msg` is posted: calls off what it would wait behind. */
export function callOffFor(msg: ToClock) {
  if (!GOES_FIRST.has(msg.kind)) return;
  clickSign.callOff();
  if (msg.kind !== "edit" || !clickOf(pointerSign.asked, msg.op)) pointerSign.callOff();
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
