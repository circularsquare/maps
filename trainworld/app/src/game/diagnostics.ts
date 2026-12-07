// T-3313: what a feedback report carries about the game's own state, so a report of figures that stopped,
// a button that never came back or trains that vanished says where it stuck: the clock worker's oldest
// unanswered edit or read and the last hour of trips (main.ts registers its client), the demand pool's
// newest solve and downloads, and how long the page has been open. Plain English, for Anita and agents.

import { demandDiagnosis } from "../workers/demandClient";
import { loadStepNow } from "./loading";

let clockLine: () => string = () => "";
export function setClockDiagnosis(f: () => string) { clockLine = f; }

/** T-4725: the page's last uncaught error or rejection and when. One thrown in a click (the start menu's pick) stops
 * what it was starting with nothing on screen and nothing else recording it, so a report has to carry it. */
let pageError = "", pageErrorAt = 0;
export function notePageError(err: unknown, message?: string) {
  const e = err instanceof Error ? err : null;
  const where = e?.stack?.split("\n").find((l) => /:\d+:\d+\)?$/.test(l.trim()))?.trim() ?? "";
  pageError = (e ? `${e.name}: ${e.message}` : String(message || err || "no message")) + (where ? ` (${where})` : ""); // i18n-ignore: for a report
  pageErrorAt = performance.now();
}
if (typeof window !== "undefined") {
  window.addEventListener("error", (e) => notePageError(e.error, e.message));
  window.addEventListener("unhandledrejection", (e) => notePageError(e.reason));
}
const pageErrorLine = () => (pageError ? `${pageError.slice(0, 300)}, ${Math.round((performance.now() - pageErrorAt) / 1000)} s ago` : ""); // i18n-ignore

/** One block of text, at most `max` characters; never throws */
export function stateReport(max = 1500): string {
  const part = (name: string, f: () => string) => {
    try { const s = f(); return s ? `${name}: ${s}` : ""; } catch (err) { return `${name}: (${String(err).slice(0, 80)})`; }
  };
  return [
    `page open ${Math.round(performance.now() / 60000)} min`, // i18n-ignore
    // T-4072: a game load still in hand: its last step, so a load that never ends says where
    part("load", loadStepNow),
    part("page error", pageErrorLine), // i18n-ignore
    part("clock", clockLine),
    part("demand", demandDiagnosis),
  ].filter(Boolean).join("\n").slice(0, max);
}
