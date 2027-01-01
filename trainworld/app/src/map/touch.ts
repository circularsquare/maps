// Touch building (T-1260; docs/ui-building.md "Building by touch"). A finger has no hover, so on a
// touch screen the build tools take a tap as a preview and a second tap on the same spot, or the
// control bar's confirm button, as the click. This module says whether the last press was a finger
// and holds what the control bar offers; map/tools.ts fills it, ui/TouchBar.tsx draws it.

import { signal } from "@preact/signals";

/** The last press anywhere on the page was a finger (pen and mouse are not). Browsers follow a
 * tap with mouse events of their own; while this is true the map's mouse moves are those. */
export const touchInput = signal(false);

// A browser sends a finger's click after pointerup, to whatever is under it by then: the map, once a handle that acted
// on the press has hidden. It can come after a short drag or a long press too, or not at all, so the next press clears the mark.
let handled = false;

/** The press under way was acted on already: its click is no tap on the map. */
export function suppressTap() {
  handled = true;
}

export function consumeHandledTap() {
  const skip = handled;
  handled = false;
  return skip;
}

export function watchInput() {
  addEventListener("pointerdown", (e) => {
    handled = false;
    const t = e.pointerType === "touch";
    if (touchInput.peek() !== t) touchInput.value = t;
  }, true);
  // A real mouse moving again (a laptop with a touch screen) takes the hover back. Only a move to a
  // new spot counts: Firefox for Android follows a page change with a mouse move at the last mouse
  // spot, the tap's own (T-4076), which took the hover back after every tap and dropped the end
  // waiting to be placed.
  let mouse: MouseEvent | null = null;
  const still = (e: MouseEvent) => mouse && Math.abs(e.clientX - mouse.clientX) < 1 && Math.abs(e.clientY - mouse.clientY) < 1;
  addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse") return;
    if (touchInput.peek() && !still(e)) touchInput.value = false;
    mouse = e;
  }, { capture: true, passive: true });
  // the mouse events a browser makes of a tap move the mouse spot there
  for (const k of ["mousemove", "mousedown", "mouseup"] as const) addEventListener(k, (e) => {
    mouse = e;
  }, { capture: true, passive: true });
  return () => mouse;
}

/** What the control bar shows: `confirm` null for no confirm button, false greyed; `back` drops
 * the last point (a track segment being drawn, whole); `stop` ends the run (track) or drops the placement. */
export interface TouchCtl {
  confirm: boolean | null;
  confirmTip: string;
  back: boolean;
  stopTip: string;
  /** confirm places a waiting point, so a drawing tool's own finish button still says something else */
  adds?: boolean;
}

export const touchCtl = signal<TouchCtl | null>(null);

/** the bar's buttons, set by map/tools.ts */
export const touchActions = { confirm: () => {}, back: () => {}, stop: () => {} };

/** A tap within this of the point being previewed confirms it (px). */
export const SAME_TAP_PX = 24;

/** A finger's reach for a tool's handle and how far it moves before a press is a drag (px), and how long a
 * press is held to do a right click's work (ms). */
export const TOUCH_HANDLE_PX = 18, TOUCH_SLOP_PX = 8, LONG_PRESS_MS = 500;
