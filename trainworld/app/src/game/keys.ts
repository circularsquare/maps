// Which keys the focused control keeps for itself (T-183). One rule for the game's keys (main.ts:
// 1-3, Esc, Space, Ctrl+Z/Y, the line tool's Enter and Backspace) and the search box's "/",
// Ctrl+K and Ctrl+F (ui/Search.tsx, T-211), so the two never disagree:
// - a text field (a text-like <input>, a <textarea>, anything contenteditable) keeps every key;
// - another form control (a <select>, a range, checkbox, radio or colour input) keeps only the
//   keys it works with: the arrows, Home, End, Page Up and Down, Enter and Space, and in a select a
//   plain letter (it jumps to the option starting with it). Everything else reaches the game;
// - a button keeps nothing: Space is the pause key even there (main.ts stops its click on keyup).
// A select picked with the mouse also gives its focus up (releaseSelectsAfterMousePick), so the
// next Space pauses rather than opening the list again.

import { MODE_KEYS } from "./modes";
import { keepPlacing } from "./ui";
import { say } from "./world";
import { t } from "../i18n";

/** Input types that are buttons: they keep no keys, like a <button>. */
const BUTTONS = new Set(["button", "submit", "reset", "image"]);
/** Input types that take no typing: they keep only their own keys. */
const CONTROLS = new Set(["checkbox", "radio", "range", "color", "file"]);
/** The keys a non-text control works with. */
// i18n-ignore (KeyboardEvent.key values)
const CONTROL_KEYS = new Set(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown", "Enter", " "]);

/** Is `t` a field the player types in? */
function isTextField(t: EventTarget | null): boolean {
  if (t instanceof HTMLTextAreaElement) return true;
  if (t instanceof HTMLInputElement) return !BUTTONS.has(t.type) && !CONTROLS.has(t.type) && t.type !== "hidden";
  return t instanceof HTMLElement && t.isContentEditable;
}

/** Is this key part of an IME composition (picking a candidate, say), so it belongs to the IME and
 * not to the field's own Enter/Escape/arrow handling? Safari sends the keydown that ends the
 * composition with isComposing already false, but keyCode 229, so both are checked. */
export function composing(e: KeyboardEvent): boolean {
  return e.isComposing || e.keyCode === 229;
}

/** Does the element with focus use this key itself, so the game should leave it alone? */
export function keyIsTheirs(e: KeyboardEvent): boolean {
  const t = e.target;
  if (isTextField(t)) return true;
  const select = t instanceof HTMLSelectElement;
  if (!select && !(t instanceof HTMLInputElement && CONTROLS.has(t.type))) return false;
  if (CONTROL_KEYS.has(e.key)) return true;
  return select && !e.ctrlKey && !e.metaKey && !e.altKey && /^\p{L}$/u.test(e.key);
}

function inModalDialog(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false;
  try { return target.closest("dialog:modal") !== null; } catch { return target.closest("dialog[open]") !== null; }
}

/** While `blocking()`, keys go nowhere but into `root` or an open modal dialog: the map's keys and
 * the hotkeys wait, and Tab and Enter work inside it. Captured at the window before any other
 * listener. Returns the way to stop. */
export function blockKeysOutside(root: Element, blocking: () => boolean): () => void {
  const block = (e: KeyboardEvent) => {
    if (!blocking() || (e.target instanceof Node && root.contains(e.target)) || inModalDialog(e.target)) return;
    e.stopImmediatePropagation();
    e.preventDefault();
  };
  window.addEventListener("keydown", block, true);
  window.addEventListener("keyup", block, true);
  return () => {
    window.removeEventListener("keydown", block, true);
    window.removeEventListener("keyup", block, true);
  };
}

/** Selector matching form controls and editable elements where Caps Lock is for typing. */
const TYPING_TARGET = "input, textarea, select, [contenteditable]:not([contenteditable='false'])";

/** Flip keep-placing from Caps Lock or the track bar button, announcing the new state. */
export function toggleKeepPlacing() {
  const on = !keepPlacing.peek();
  keepPlacing.value = on;
  say(t("toolBar.keepPlacingNotice", { on }));
}

/** Caps Lock flips the Build tab's keep-placing switch (T-445), whatever the lock's own state: keep
 * placing is on by default (T-942), so mirroring the lock would make an unlit Caps Lock mean on. */
export function followCapsLock() {
  window.addEventListener("keydown", (e) => {
    if (e.key === "CapsLock" && !e.repeat && !(e.target instanceof Element && e.target.closest(TYPING_TARGET))) toggleKeepPlacing();
  }, true);
}

/** After a pick made with the mouse, a <select> gives up its focus, so the game's keys work at
 * once (Space pauses, not reopens the list). Picked from the keyboard it keeps focus, and its
 * arrow keys, so the player can carry on through the options. */
export function releaseSelectsAfterMousePick() {
  let pointer = false;
  window.addEventListener("pointerdown", () => { pointer = true; }, true);
  window.addEventListener("keydown", () => { pointer = false; }, true);
  window.addEventListener("change", (e) => {
    if (pointer && e.target instanceof HTMLSelectElement) e.target.blur();
  });
}

/** T-5279: Shift+= raises and Shift+- lowers the drawing elevation by 1 level (or the picked blueprint
 * track's), matched by key code so Shift+= works on US keyboards (where it types "+") without colliding
 * with plain = / - map zoom. */
export const LEVEL_UP_KEY = "Shift+="; // i18n-ignore (key name)
export const LEVEL_DOWN_KEY = "Shift+-"; // i18n-ignore (key name)
export const LEVEL_BUMP_KEYS = "Shift =, Shift -"; // i18n-ignore (key name)
export const levelBumpOfKeyCode = (code: string): 1 | -1 | null => (code === "Equal" ? 1 : code === "Minus" ? -1 : null);

/** T-1464: a new bus line, from any tab (handled by map/busDraw.ts, before main.ts's keys). U since T-1819. */
export const BUS_KEY = MODE_KEYS.bus!;
/** T-2194: a new ferry line, from any tab (map/ferryDraw.ts, as the bus key). */
export const FERRY_KEY = MODE_KEYS.ferry!;
/** T-2338: the Select tool's enable or disable of the picked blueprints (map/blueprintBox.ts). */
export const SWITCH_PICK_KEY = "e";
