// T-4409: counts the game's failure screens on Anita's own server (shonei-server's POST /trainworld/crash, its
// docs/trainworld-api.md "Failure counts"). One place watches the signals behind every failure notice (a load or
// demand failure, lost graphics, the stopped track model, figures that stopped updating, an uncaught page error) instead
// of each screen sending its own; T-8658: a game opening again one step lighter is counted too, or a phone that recovers goes
// unseen. What is sent: the build, the first line of the error with numbers and paths stripped so equal errors
// group, and phone or computer. A died or reopened game's line also has its step (0 to 3, game/lighter.ts) and
// loading or playing, to tell which versions and steps still die. No session, no ids, nothing else from the save.
// At most one send per kind per page load. Quiet in the same places as the plays ping (game/playtime.ts); failures
// are silent.

import { effect, signal } from "@preact/signals";
import { quiet } from "./playtime";
import { BUILD } from "./buildInfo";
import { graphicsGone, graphicsLossBig, graphicsLossPlace, graphicsLost, lighterReopening, loadFailureReport, ownError, type GraphicsPlace } from "./loading";
import { stepWords } from "./lighter";
import { figuresWhy } from "./figuresStopped";
import { isMemoryFailure } from "./loadText";
import { modelRebuilt, modelStopped, STOPPED_WHILE_OPENING } from "./modelStopped";
import { mobileDevice } from "../workers/deviceMemory";

export interface CrashReport { v: string; line: string; device: "phone" | "computer" }

/** T-7173: English line from the last recovered crowding/capacity refusal in a demand worker. */
export const demandRecovered = signal("");
/** T-7606: a solve's figures have a hole in them (`why`, in words), and what came of it */
export const figuresHole = (why: string, then: string) => { demandRecovered.value = `hole in figures: ${why}, ${then}`; }; // i18n-ignore

/** T-7937: every file the workers start from came in, at least one of them after a failed try (workers/workerWarm.ts). Beside
 * the starts that failed it says how often trying again works. */
export const startFilesRetried = signal(false);

const MAX_LINE = 120;

/** An error's first line as sent: quoted text (a name a player typed could be in it), URLs and paths, long hex names and
 * numbers replaced, so one error groups. Safari quotes the source it was evaluating: that stays when it is only a chain
 * of names, which says where the error is. */
export function failureLine(raw: string): string {
  return (raw.split(/\r?\n/)[0] ?? "")
    .replace(/(\(evaluating )?("[^"]*"|'[^']*'|`[^`]*`|“[^”]*”)/g, (all, evaluating: string | undefined, quoted: string) =>
      evaluating && /^'[\w$.[\]]+'$/.test(quoted) ? all : `${evaluating ?? ""}<text>`)
    .replace(/\b[a-z][a-z0-9+.-]*:\/\/\S+/gi, "<url>")
    .replace(/(?:[A-Za-z]:)?(?:[^\s:"'()[\]]*[\\/])?([\w.-]+\.rs):\d+:\d+/g, "$1") // keep only a Rust source file's name
    .replace(/(?<![\w<])(?:[A-Za-z]:)?(?:[\\/][^\s:"'()[\]]+)+/g, "<path>")
    .replace(/\b[0-9a-f]{8,}\b/gi, "N")
    .replace(/(?<!\bstep (?=[0-3](?![.,]?\d)))\b\d[\d.,]*\b/g, "N") // a lighter step (0 to 3) is what the count is for
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, MAX_LINE);
}

/** T-8732: the failure count line from a clock worker panic detail (`clockPanic.ts`). Unreadable text falls back to the
 * plain words so raw text is never sent. */
export function modelLine(detail: string, stopped: boolean): string {
  if (stopped && detail === STOPPED_WHILE_OPENING) return `track model stopped ${STOPPED_WHILE_OPENING}`;
  const plain = stopped ? "track model stopped" : "track model rebuilt";
  const lines = detail.split(/\r?\n/);
  const first = lines[0]?.match(/^Rust panic in ([^:]+?)(?:, last edit [^:]+)?:\s*(.+)$/);
  if (!first) return plain;
  const [, call, cause] = first;
  let what = `${plain}, ${call}`, text = cause, stack = lines.slice(stopped ? 2 : 1).join("\n");
  if (stopped) {
    const second = lines[1]?.match(/^repairs attempted: \d+, not rebuilt:\s*(.+)$/);
    if (!second) return plain;
    const reason = second[1];
    const why = isMemoryFailure(reason) ? "out of memory"
      : /\btoo many panics\b/.test(reason) ? "too many panics"
      : "rebuild failed";
    what = `${plain} (${why}), ${call}`;
    if (why === "rebuild failed" || (why === "out of memory" && !isMemoryFailure(cause))) {
      text = reason;
      stack = ""; // the stack belongs to the first panic, not the rebuild's error
    }
  }
  const err = /\b[\w.-]+\.rs:\d+:\d+/.test(text) ? text
    : Object.assign(new Error(text.replace(/^Error:\s*/, "")), { stack });
  return thrownLine(what, err);
}

/** T-7628: where the graphics went, and the step the game was on (game/lighter.ts): lines on a step are saves that lost them
 * before. */
export const graphicsLine = (what: "lost" | "refused", place: GraphicsPlace, big = false) =>
  `graphics context ${what} (${place}, ${stepWords()}${big ? ", big" : ""})`;

/** The game's first uncaught error, rejection or undrawn panel, as a line (game/diagnostics.ts). */
export const pageFailed = signal("");

// a stack frame: Chrome's "at name (url:line:column)", Firefox's and Safari's "name@url:line:column"
const FRAME = /^\s*(?:at (?:async |new )?([^\s(]+)(?: \[as [^\]]*\])? \(|(?:async\*)?([^@\s]*)@)(.+?):\d+:\d+\)?\s*$/;
const NAME = /^[A-Za-z_$][\w$]*$/;
const SCRIPT = /^[A-Za-z_$][\w$]*(?:[.-][A-Za-z_$][\w$]*)*$/;

/** A thrown error as sent: where, then what. The places are the first three named functions of the game's own scripts, with
 * the script where it changes (tools/error_line.mjs reads them against the release's maps). They come first since the line
 * is cut, and have no number, path or quote. Only the message goes through `failureLine`, which would eat a name such as
 * `t$1`. */
export function thrownLine(what: string, err: unknown): string {
  const e = err instanceof Error ? err : null;
  const places: string[] = [];
  let last = "";
  for (const frame of typeof e?.stack === "string" ? e.stack.split("\n") : []) {
    const [, chrome, other, url] = FRAME.exec(frame) ?? [];
    const name = (chrome ?? other)?.split(".").pop() ?? ""; // a method's own name, without its object
    if (!url || !NAME.test(name) || !ownError({ filename: url })) continue;
    const script = url.split(/[?#]/)[0].split("/").pop()!.replace(/(-[\w-]{8})?\.m?js$/, "");
    if (!SCRIPT.test(script)) continue;
    places.push(script === last ? name : `${script} ${name}`);
    last = script;
    if (places.length === 3) break;
  }
  const message = failureLine(e ? `${e.name}: ${e.message}` : String(err || "no message"));
  return `${what}${places.length ? ` in ${places.join(" < ")}` : ""}: ${message}`.slice(0, MAX_LINE);
}

const NEXT_PAGE_ROW = "tw-crash-row";
/** A row from a page that is about to reload, which its own send would not outlive: the next page sends it. */
export function rowForNextPage(line: string) {
  try { sessionStorage.setItem(NEXT_PAGE_ROW, line); } catch { /* storage refused: it goes uncounted */ }
}

let started = false;
/** Begin counting through `send`. Idempotent; does nothing on a page that sends nothing. A failure that already
 * happened is sent at once, since each effect runs on its current value. */
export function startCrashCount(send: (r: CrashReport) => Promise<unknown>) {
  if (started || quiet()) return;
  started = true;
  const sent = new Set<string>();
  const report = (kind: string, line: string) => {
    if (sent.has(kind) || !line) return;
    sent.add(kind);
    void send({ v: BUILD, line, device: mobileDevice() ? "phone" : "computer" }).catch(() => {});
  };
  effect(() => { const why = loadFailureReport.value; if (why) report("load", failureLine(why)); });
  effect(() => {
    const what = graphicsGone.value ? "refused" : graphicsLost.value ? "lost" : null;
    if (what) report("graphics", graphicsLine(what, graphicsLossPlace(), graphicsLossBig()));
  });
  effect(() => { const detail = modelStopped.value; if (detail) report("model", modelLine(detail, true)); });
  effect(() => { const detail = modelRebuilt.value; if (detail) report("rebuilt", modelLine(detail, false)); });
  effect(() => { const why = figuresWhy.value; if (why) report("figures", why); });
  effect(() => { const line = demandRecovered.value; if (line) report("recovered", failureLine(line)); });
  effect(() => { if (startFilesRetried.value) report("files", "start files in after another try"); });
  effect(() => { const line = lighterReopening.value; if (line) report("reopened", line); });
  effect(() => { const line = pageFailed.value; if (line) report("page error", line); });
  // notes kept across a reload: page-start.js's, that the page's own files failed or ran late (on this load or the one
  // before it), and `rowForNextPage`'s
  try {
    const take = (key: string) => {
      const note = sessionStorage.getItem(key);
      sessionStorage.removeItem(key);
      return note;
    };
    const page = take("tw-page-start"), left = take(NEXT_PAGE_ROW);
    if (page) report("page", failureLine(`page files: ${page}`));
    if (left) report("left", failureLine(left));
  } catch {
    // storage refused: such a start goes uncounted
  }
}
