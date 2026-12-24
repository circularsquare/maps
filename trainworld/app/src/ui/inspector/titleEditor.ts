// The editor under a line's or a group's title: when it closes, and the panel's scroll as it opens.
// What belongs to it carries `data-title-edit`.

import { useEffect, useRef } from "preact/hooks";
import { scrollerOf } from "../scroller";

/** A click away, or Esc outside the name box (it handles its own), closes the editor. The ref is for the title. */
export function useTitleEditor(editing: boolean, close: () => void) {
  useEffect(() => {
    if (!editing) return;
    // Closing moves the panel's buttons up, so it waits for the click: closed at the press, the button would be gone
    // from under the pointer by the release. The press decides, so a drag that starts in the editor (selecting
    // the name, picking a colour) may end outside it.
    let away = false;
    const press = (e: PointerEvent) => { away = !(e.target as Element | null)?.closest?.("[data-title-edit]"); };
    const click = () => { if (away) close(); };
    const esc = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || (e.target as Element | null)?.closest?.(".name-edit")) return;
      e.preventDefault();
      e.stopPropagation();
      close();
    };
    window.addEventListener("pointerdown", press, true);
    window.addEventListener("click", click, true);
    window.addEventListener("keydown", esc, true);
    return () => {
      window.removeEventListener("pointerdown", press, true);
      window.removeEventListener("click", click, true);
      window.removeEventListener("keydown", esc, true);
    };
  }, [editing]);
  // T-1894: the editor sits under the pinned title, so opening it scrolls the panel to its top
  const titleEl = useRef<HTMLDivElement>(null);
  useEffect(() => { if (editing) scrollerOf(titleEl.current)?.scrollTo({ top: 0 }); }, [editing]);
  return titleEl;
}
