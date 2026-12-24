// T-3589: what a feedback report says about the graphics ("graphics:" line), so a WebGL crash like T-3582's can
// be placed. Lost and restored contexts are counted for every canvas through one capture listener on the document
// (these events do not bubble, but capture sees every attached canvas: MapLibre's, the overlays', the schematic's).

import { BUILD } from "../game/buildInfo";

let lost = 0;
let restored = 0;
let creationError = "";
let knownRenderer = "";

if (typeof document !== "undefined") {
  document.addEventListener("webglcontextlost", () => { lost++; }, true);
  document.addEventListener("webglcontextrestored", () => { restored++; }, true);
  document.addEventListener("webglcontextcreationerror", (e) => { noteCreationError((e as WebGLContextEvent).statusMessage); }, true);
}

/** T-4073: a context of the page's is lost and not back (as far as the events have come) */
export const contextsLost = () => lost > restored;

/** T-4073: whether a fresh WebGL2 context works now: made, not lost, and answering (a browser whose GPU process went
 * down hands out contexts that are lost from the start, whose every answer is null). Let go at once. */
export function freshContextWorks(): boolean {
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    if (!gl) return false;
    const ok = !gl.isContextLost() && gl.getParameter(gl.RENDERER) != null;
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return ok;
  } catch {
    return false;
  }
}

/** The last context creation error (also fed by the start probe, whose canvas is never in the page). */
export function noteCreationError(message: string | undefined) {
  if (message) creationError = message;
}

/** T-7628: what lost graphics leave for this browser's next pages; a new build starts clean. In localStorage: closing the
 * browser, which the player is told to do, empties the tab's own storage. */
interface GraphicsRecord {
  build: string;
  /** the browser refused a page new graphics */
  refused?: boolean;
  /** the game that last lost them while its trips were being calculated ("": one in no slot); absent when none has */
  slot?: string;
  /** how many pages have lost them there since its trips were last calculated */
  calc?: number;
  /** how things stood at the last loss, for the next feedback report ("" once sent) */
  line?: string;
}
const RECORD_KEY = "tw-graphics-refused";
function graphicsRecord(): GraphicsRecord {
  try {
    const r = JSON.parse(localStorage.getItem(RECORD_KEY) || "null") as GraphicsRecord | null;
    if (r?.build === BUILD) return r;
  } catch { /* storage unavailable, or an older build's text */ }
  return { build: BUILD };
}
function keepGraphicsRecord(change: Partial<GraphicsRecord>) {
  try { localStorage.setItem(RECORD_KEY, JSON.stringify({ ...graphicsRecord(), ...change })); } catch { /* storage unavailable */ }
}
/** Read once, so a page's own loss changes nothing it runs with. */
const before = graphicsRecord();
/** This browser refused an earlier page its graphics, so this page asks for less (no logo, no antialiasing). */
export const graphicsRefusedBefore = !!before.refused;
/** An earlier page lost them while calculating trips, whichever its game: a phone's picked core count is left out
 * (`coresPicked`). */
export const lostCalculatingBefore = before.slot !== undefined;
export const noteGraphicsRefused = () => keepGraphicsRecord({ refused: true });
export function noteLostCalculating(slot: string) {
  const r = graphicsRecord();
  keepGraphicsRecord({ slot, calc: r.slot === slot ? (r.calc ?? 0) + 1 : 1 });
}
export const keepLossLine = (line: string) => keepGraphicsRecord({ line });
export const lossLine = () => graphicsRecord().line ?? "";
export function calcLosses(slot: string): number {
  const r = graphicsRecord();
  return r.slot === slot ? r.calc ?? 0 : 0;
}
export function clearCalcLosses() {
  if (graphicsRecord().calc) keepGraphicsRecord({ calc: 0 });
}
/** Whether `slot`, about to open, lost them on the last two pages that calculated its trips. Another slot's losses are
 * forgotten. */
export function lostCalculatingTwice(slot: string): boolean {
  const r = graphicsRecord();
  if (r.slot === slot) return (r.calc ?? 0) >= 2;
  clearCalcLosses();
  return false;
}
/** The player asked for `slot`'s trips after all: one more loss, not two, opens it without them again. */
export function calculateOnceMore(slot: string) {
  if (lostCalculatingTwice(slot)) keepGraphicsRecord({ calc: 1 });
}

/** The unmasked renderer and vendor where the browser gives them, else the plain RENDERER. */
function rendererOf(gl: WebGLRenderingContext | WebGL2RenderingContext): string {
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  return info
    ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) + " / " + gl.getParameter(info.UNMASKED_VENDOR_WEBGL)
    : String(gl.getParameter(gl.RENDERER));
}

/** T-7628: keep the card's name from a working context, for a report sent once the browser refuses new ones. Never
 * throws: it runs at every start. */
export function noteRenderer(gl: WebGL2RenderingContext) {
  try { if (!gl.isContextLost()) knownRenderer = rendererOf(gl); } catch { /* the report goes without the name */ }
}

/** Asked of a short-lived context of its own, so it works when the page's canvases are lost. */
function rendererText(): string {
  try {
    const gl = document.createElement("canvas").getContext("webgl2") ?? document.createElement("canvas").getContext("webgl");
    if (!gl) return "no context" + (knownRenderer && `, before: ${knownRenderer}`); // i18n-ignore: diagnostics, not shown to players
    const text = rendererOf(gl);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return text;
  } catch (e) {
    return "error " + String(e).slice(0, 80);
  }
}

/** One line: renderer / vendor, lost and restored counts, last creation error, the map canvas's buffer size. */
export function graphicsReport(): string {
  const canvas = document.querySelector<HTMLCanvasElement>("canvas.maplibregl-canvas");
  const size = canvas ? canvas.width + "x" + canvas.height : "no map canvas"; // i18n-ignore: diagnostics, not shown to players
  return `${rendererText()}; lost ${lost}, restored ${restored}; creation error: ${creationError || "none"}; buffer ${size}`.slice(0, 500);
}
