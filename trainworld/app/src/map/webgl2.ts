// T-3307: MapLibre needs WebGL2 and throws its own English message without it. Asked before the map starts, so
// the game can say what to do instead (game/loading.ts `loadNoWebgl2`, `loadGraphicsGone`).
// T-3582: a browser that has WebGL2 can still refuse a context: Chrome blocks a site after two losses (a GPU crash or
// reset) within 2 minutes. T-7628, read in Chromium's source: a reload the player starts lifts the block and one the page
// starts does not, so the screen tells the player to reload and has no button for it. Other browsers weren't checked, so
// closing the browser stays as the second advice.

import { noteCreationError, noteRenderer } from "./graphicsInfo";

/** "ok"; "missing" when the browser has no WebGL2 at all (too old); "refused" when it has WebGL2 but gave no
 * context (blocked after a lost context, or hardware acceleration off with no software fallback), with the
 * browser's own reason when it gave one. */
export type Webgl2State = { state: "ok" } | { state: "missing" } | { state: "refused"; reason: string };

/** Whether this browser gives a WebGL2 context now. The probe context is let go at once. */
export function webgl2State(): Webgl2State {
  if (typeof WebGL2RenderingContext === "undefined") return { state: "missing" };
  let reason = "";
  try {
    const canvas = document.createElement("canvas");
    canvas.addEventListener("webglcontextcreationerror", (e) => { reason = (e as WebGLContextEvent).statusMessage || reason; noteCreationError(reason); });
    const gl = canvas.getContext("webgl2");
    if (!gl) return { state: "refused", reason };
    noteRenderer(gl);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return { state: "ok" };
  } catch (e) {
    return { state: "refused", reason: reason || String(e) };
  }
}
