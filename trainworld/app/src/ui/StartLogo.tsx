// T-1567: the start menu's logo, "trains" over "world" as a little network with trains running, drawn by the
// game's own NetworkRenderer into a canvas of its own (map/logoNetwork.ts builds the network). The
// camera is a flat one of the logo's own, as the complex map's snapshot has (overlay.ts); the whole
// drawing is scaled to the screen by drawing it at a smaller or larger pixel ratio, so lines, boxes and
// trains keep their proportions at LOGO_ZOOM. Until the browser has the renderer's programs ready (seconds, on a first
// visit) the loading page's picture of its first frame stands in its place (map/pageLogo.ts).

import { useLayoutEffect, useRef } from "preact/hooks";
import { NetworkRenderer, programsIn, type DrawOptions } from "../map/renderer";
import { LOGO_BOX_TRIM_PX, LOGO_START, LOGO_ZOOM, logoNetwork, logoWidth } from "../map/logoNetwork";

/** game seconds a second: the trains' pace in the menu */
const TIME_SCALE = 10.5;
const OPTIONS: DrawOptions = { showTrains: true, selLine: -1, selEdges: [], selStation: -1, flatMarks: false, hollowTrains: true, boxShrinkPx: LOGO_BOX_TRIM_PX };

/** what the checks read (`window.twLogo`): frames drawn, their draws' ms on the CPU, and a stop for
 * measuring the menu without the logo */
export const logoStats = { frames: 0, drawMs: 0, setupMs: 0, firstAt: 0, stop: () => {} };
(window as unknown as { twLogo: typeof logoStats }).twLogo = logoStats;

export function StartLogo() {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const box = ref.current!;
    const picture = document.querySelector("#page-status svg");
    if (picture) box.replaceChildren(picture);
    let gone = false, stop: (() => void) | undefined;
    void programsIn.then(() => { if (!gone) stop = runLogo(box); });
    return () => { gone = true; stop?.(); };
  }, []);
  return <div ref={ref} class="start-logo" role="img" aria-label="trainsworld" />;
}

/** Draw the moving logo in `box`, in place of what it holds, which stays if the graphics refuse. Returns its end. */
function runLogo(box: HTMLElement): (() => void) | undefined {
  const s0 = performance.now();
  const canvas = document.createElement("canvas");
  // no stencil: the renderer then draws no track through the station boxes, so they are plain white
  const gl = canvas.getContext("webgl2", { antialias: true, premultipliedAlpha: true, alpha: true, stencil: false });
  if (!gl) return;
  const r = new NetworkRenderer();
  try { r.init(gl); } catch { return; }
  const net = logoNetwork();
  canvas.style.width = logoWidth(net.w);
  r.setNetwork(net);
  r.setTrips(0, 1, net.trips, undefined, net.ends);
  let scale = 1, raf = 0;
  const t0 = performance.now();
  const fit = () => {
    const w = canvas.getBoundingClientRect().width;
    scale = w / net.w;
    const dpr = window.devicePixelRatio || 1;
    const h = net.h * scale;
    canvas.style.height = h + "px";
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  };
  const draw = () => {
    raf = requestAnimationFrame(draw);
    if (gl.isContextLost()) return;
    const a = performance.now();
    const dpr = (window.devicePixelRatio || 1) * scale;
    const W = canvas.width, H = canvas.height;
    // Mercator 0..1 to clip space at LOGO_ZOOM, device px at `dpr`, centred on the drawing
    const S = 512 * 2 ** LOGO_ZOOM * dpr, kx = (2 * S) / W, ky = (2 * S) / H;
    const merc = [kx, 0, 0, 0, 0, -ky, 0, 0, 0, 0, 1, 0, -net.mx * kx, net.my * ky, 0, 1];
    // the first frame starts part way through the timetable, so every line has a train out
    const time = (LOGO_START + ((a - t0) / 1000) * TIME_SCALE) % net.period;
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    r.draw({ merc, globe: null, plane: [0, 0, 0, 1], t: 0 }, time, LOGO_ZOOM, dpr, OPTIONS);
    logoStats.frames++;
    logoStats.drawMs += performance.now() - a;
  };
  box.replaceChildren(canvas);
  fit();
  logoStats.setupMs = performance.now() - s0;
  logoStats.firstAt = performance.now();
  window.addEventListener("resize", fit);
  draw();
  logoStats.stop = () => cancelAnimationFrame(raf);
  return () => {
    cancelAnimationFrame(raf);
    window.removeEventListener("resize", fit);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
  };
}
