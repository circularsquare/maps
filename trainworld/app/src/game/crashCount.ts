// T-4409: counts the game's failure screens on Anita's own server (shonei-server's POST /trainworld/crash, its
// docs/trainworld-api.md "Failure counts"). One place watches the signals behind every failure notice (a load or
// demand failure, lost graphics, the stopped track model, figures that stopped updating) instead of each screen
// sending its own. What is sent: the build, the first line of the error with numbers and paths stripped so equal
// errors group, and phone or computer. No session, no ids, nothing from the save. At most one send per kind per
// page load. Quiet in the same places as the plays ping (game/playtime.ts); failures are silent.

import { effect, signal } from "@preact/signals";
import { quiet } from "./playtime";
import { BUILD } from "./buildInfo";
import { graphicsGone, graphicsLossBig, graphicsLossPlace, graphicsLost, loadFailureReport, type GraphicsPlace } from "./loading";
import { lighter } from "./lighter";
import { figuresWhy } from "./figuresStopped";
import { modelStopped } from "./modelStopped";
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
    .replace(/(?<![\w<])(?:[A-Za-z]:)?(?:[\\/][^\s:"'()[\]]+)+/g, "<path>")
    .replace(/\b[0-9a-f]{8,}\b/gi, "N")
    .replace(/\b\d[\d.,]*\b/g, "N")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, MAX_LINE);
}

/** T-7628: where the graphics went, and the step the game was on (game/lighter.ts): lines on a step are saves that lost them
 * before. */
export const graphicsLine = (what: "lost" | "refused", place: GraphicsPlace, big = false) =>
  `graphics context ${what} (${place}, step ${lighter().step}${big ? ", big" : ""})`;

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
  effect(() => { if (modelStopped.value) report("model", "track model stopped"); });
  effect(() => { const why = figuresWhy.value; if (why) report("figures", why); });
  effect(() => { const line = demandRecovered.value; if (line) report("recovered", failureLine(line)); });
  effect(() => { if (startFilesRetried.value) report("files", "start files in after another try"); });
  // page-start.js's note that the page's own files failed or ran late, on this load or the one before it
  try {
    const page = sessionStorage.getItem("tw-page-start");
    sessionStorage.removeItem("tw-page-start");
    if (page) report("page", failureLine(`page files: ${page}`));
  } catch {
    // storage refused: such a start goes uncounted
  }
}
