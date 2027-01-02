// T-3313: what a feedback report carries about the game's own state, so a report of figures that stopped,
// a button that never came back or trains that vanished says where it stuck: the clock worker's oldest
// unanswered edit or read and the last hour of trips (main.ts registers its client), the demand pool's
// newest solve and downloads, and how long the page has been open. Plain English, for Anita and agents.

import { coresRunning, demandDiagnosis } from "../workers/demandClient";
import { pageFailed, thrownLine } from "./crashCount";
import { lighter, stepWords } from "./lighter";
import { loadStepNow, ownError } from "./loading";
import { budgetGB, gbText, liveGB } from "./memoryEstimate";
import { display, marketOff, tool } from "./ui";

let clockLine: () => string = () => "";
export function setClockDiagnosis(f: () => string) { clockLine = f; }

/** T-4725: the page's last uncaught error or rejection and when. One thrown in a click (the start menu's pick) stops
 * what it was starting with nothing on screen and nothing else recording it, so a report has to carry it. */
let pageError = "", pageErrorAt = 0;
export function notePageError(err: unknown, message?: string, filename?: string) {
  const e = err instanceof Error ? err : null;
  const where = e?.stack?.split("\n").find((l) => /:\d+:\d+\)?$/.test(l.trim()))?.trim() ?? "";
  pageError = (e ? `${e.name}: ${e.message}` : String(message || err || "no message")) + (where ? ` (${where})` : ""); // i18n-ignore: for a report
  pageErrorAt = performance.now();
  // the first of the game's own is counted (crashCount.ts); an error thrown every frame builds no further line
  if (!pageFailed.peek() && ownError({ filename, error: err })) pageFailed.value = thrownLine("page error", err ?? message);
}
if (typeof window !== "undefined") {
  window.addEventListener("error", (e) => notePageError(e.error, e.message, e.filename));
  window.addEventListener("unhandledrejection", (e) => notePageError(e.reason));
}
const pageErrorLine = () => (pageError ? `${pageError.slice(0, 300)}, ${Math.round((performance.now() - pageErrorAt) / 1000)} s ago` : ""); // i18n-ignore

function openWindows(): string {
  if (typeof document === "undefined") return "none";
  const list = Array.from(document.querySelectorAll("dialog[open]"), (el) => Array.from(el.classList).join(" ") || "dialog");
  return list.length ? list.join(", ") : "none";
}

/** T-7649: what the page is running, for the line kept when its graphics are lost (loading.ts `onGraphicsLoss`); `drawn`:
 * the pixel ratio the map is drawn at. Only what app/public/privacy.html names goes in: not the screen's own ratio. */
export function runningLine(drawn: number, antialias: boolean): string {
  const gb = liveGB();
  return [
    `workers ${coresRunning() ?? "none"}, picked ${display.peek().cores ?? "auto"}`, // i18n-ignore
    `about ${gb === null ? "?" : gbText(gb)} of ${gbText(budgetGB())} GB`, // i18n-ignore
    `intercity ${marketOff() ? "off" : "on"}, ${stepWords()}`, // i18n-ignore
    `drawn at ratio ${Math.round(drawn * 100) / 100}, antialiasing ${antialias ? "on" : "off"}`, // i18n-ignore
    `tool ${tool.peek() === "select" ? "none" : tool.peek()}`, // i18n-ignore
    `window ${openWindows()}`, // i18n-ignore
  ].join("; ");
}

/** One block of text, at most `max` characters; never throws */
export function stateReport(max = 1500): string {
  const part = (name: string, f: () => string) => {
    try { const s = f(); return s ? `${name}: ${s}` : ""; } catch (err) { return `${name}: (${String(err).slice(0, 80)})`; }
  };
  return [
    `page open ${Math.round(performance.now() / 60000)} min`, // i18n-ignore
    part("clock", clockLine),
    // T-4072: a game load still in hand: its last step, so a load that never ends says where
    part("load", loadStepNow),
    part("lighter", () => (lighter().step ? stepWords() : "")),
    part("page error", pageErrorLine), // i18n-ignore
    part("demand", demandDiagnosis),
  ].filter(Boolean).join("\n").slice(0, max);
}
