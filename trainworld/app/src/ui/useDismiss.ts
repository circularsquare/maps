import type { RefObject } from "preact";
import { useEffect } from "preact/hooks";

/** While `open`, Escape or a press outside `box` calls `close`. Escape is taken before main.ts's, which would clear
 * the selection too, and before the dialog `box` may be in, which would close. */
export function useDismiss(box: RefObject<HTMLElement | null>, open: boolean, close: () => void) {
  useEffect(() => {
    if (!open) return;
    const key = (e: KeyboardEvent) => { if (e.key !== "Escape") return; close(); e.preventDefault(); e.stopImmediatePropagation(); };
    const away = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) close(); };
    window.addEventListener("keydown", key, true);
    window.addEventListener("pointerdown", away, true);
    return () => { window.removeEventListener("keydown", key, true); window.removeEventListener("pointerdown", away, true); };
  }, [open]);
}
