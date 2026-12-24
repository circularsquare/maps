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

const REFUSED_KEY = "tw-graphics-refused";
/** T-7628: this browser refused an earlier page of this build its graphics, so this page asks for less (no logo, no
 * antialiasing). Read once: the page's own refusal does not change it, and a new build starts clean. */
export const graphicsRefusedBefore = (() => {
  try { return localStorage.getItem(REFUSED_KEY) === BUILD; } catch { return false; }
})();
export function noteGraphicsRefused() {
  try { localStorage.setItem(REFUSED_KEY, BUILD); } catch { /* storage unavailable */ }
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
