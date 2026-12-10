// T-6066: how wide built track and the lines on it are drawn, the one owner of the rule (docs/track-rules.md R38):
// a stroke's width is decided by its kind (bare track or line, the view) and the zoom, never by how many tracks its
// piece has. STROKE_VS takes the scales from here; every CPU reader of a drawn width calls the helpers.

import { LINE_VIEW_WIDTH } from "./bandConstants";
import { interp } from "./gl";

/** A line's width on screen by zoom, CSS px, before its kind's scale. The casing and a selected line's extra width
 * follow the same steps. */
export const LINE_PX: [number, number][] = ([[9, 0.85], [12, 3.9], [15, 6.6]] as [number, number][]).map(([z, px]) => [z, px * LINE_VIEW_WIDTH]);
/** Bare track's width on screen by zoom in the Line and Traffic views, CSS px, before its kind's scale. */
export const TRACK_PX: [number, number][] = [[9, 0.4], [12, 1.8], [15, 3]];
/** Each built track as a share of its ramp (Anita 12-02: "the thinner variant"), and each Line view line as a share of
 * its (12-07: "as thick as live", live's double-track width) */
export const TRACK_K = 0.71, LINE_K = 1.24;

/** The ramp a built track's stroke is scaled from, device px: Level/Speed/Profit (`overlay`) draw track on the line's */
export const trackRampPx = (zoom: number, dpr: number, k: number, overlay: boolean) => interp(zoom, overlay ? LINE_PX : TRACK_PX) * dpr * k;
/** The ramp a line's stroke is scaled from, device px */
export const lineRampPx = (zoom: number, dpr: number, k: number) => interp(zoom, LINE_PX) * dpr * k;
/** One built rail track's width, device px, on any piece: single, each track of a double, bundle or crossover */
export const trackPx = (zoom: number, dpr: number, k: number, overlay: boolean) => TRACK_K * trackRampPx(zoom, dpr, k, overlay);
/** A Line view line's width alone on its track, device px, on any piece */
export const linePx = (zoom: number, dpr: number, k: number) => LINE_K * lineRampPx(zoom, dpr, k);
/** A piece of `n` tracks `track` wide drawn as one stroke: what its tracks cover at their true spacing `G` (same units) */
export const pieceOuterPx = (track: number, G: number, n: number) => track + (n - 1) * G;
