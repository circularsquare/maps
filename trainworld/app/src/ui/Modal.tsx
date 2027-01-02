// Native modal dialogs: the centred panels (saved games, account, leaderboards, schedule) and the yes
// or no question (ToolNotes.tsx).

import type { ComponentChildren, RefObject, TargetedMouseEvent, TargetedPointerEvent } from "preact";
import { useLayoutEffect, useRef } from "preact/hooks";
import { Icon } from "./widgets";
import { t } from "../i18n";
import { tipKeys } from "./tip";
import { composing } from "../game/keys";

function outsideDialog(e: { target: EventTarget | null; currentTarget: HTMLDialogElement; clientX: number; clientY: number }): boolean {
  if (e.target !== e.currentTarget) return false;
  const r = e.currentTarget.getBoundingClientRect();
  return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
}

/** Handlers for a modal `<dialog>` that closes on an outside click: both the press and the release
 * must land outside its box, so a drag starting inside never closes it. */
export function useOutsideClose(onClose: () => void) {
  const pressedOutside = useRef(false);
  return {
    onPointerDown: (e: TargetedPointerEvent<HTMLDialogElement>) => {
      pressedOutside.current = outsideDialog(e);
    },
    onClick: (e: TargetedMouseEvent<HTMLDialogElement>) => {
      const ok = pressedOutside.current;
      pressedOutside.current = false;
      if (ok && outsideDialog(e)) onClose();
    },
  };
}

/** Shows the dialog modally while `open` and gives focus back to what had it when it closes.
 * `again` changing closes and opens it afresh. */
export function useModalDialog(ref: RefObject<HTMLDialogElement | null>, open: boolean, again?: unknown) {
  useLayoutEffect(() => {
    const el = ref.current;
    if (!open || !el) return;
    const before = document.activeElement;
    if (typeof el.showModal === "function") {
      if (el.open) el.close();
      el.showModal();
    } else {
      el.setAttribute("open", "");
    }
    return () => {
      if (typeof el.close === "function") {
        if (el.open) el.close();
      } else {
        el.removeAttribute("open");
      }
      if (before instanceof HTMLElement && before.isConnected) before.focus();
    };
  }, [open, again]);
}

type ModalProps = {
  open: boolean;
  again?: unknown;
  onClose: () => void;
  cls?: string;
  head?: ComponentChildren;
  headCls?: string;
  onEscape?: () => void;
  onKey?: (e: KeyboardEvent) => void;
  done?: boolean;
  children: ComponentChildren;
} &({ title: string; label?: string } | { title: ComponentChildren; label: string });

/** A centred modal: Esc, the close button or a click outside its box closes it. Keys stop at the
 * dialog, since the map clears its selection on Esc. A box being typed in keeps its own Esc, so it
 * never gets here. `cls` adds to the panel's classes and `headCls` to the heading row's; `head` goes
 * before the close button; `label` names the dialog for screen readers where `title` is more than
 * text; `onEscape` is what Esc does in place of closing; `onKey` gets every other key; `done` words
 * the close button "Done", for a window where picking is the whole job and the way out must be plain. */
export function Modal({ open, again, onClose, title, label, cls = "", head, headCls, onEscape = onClose, onKey, done, children }: ModalProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  useModalDialog(dialog, open, again);
  const outsideClose = useOutsideClose(onClose);
  if (!open) return null;
  return <dialog class={"saves-panel " + cls} ref={dialog} tabIndex={-1} aria-label={label ?? (title as string)}
    onCancel={(e) => { e.preventDefault(); onEscape(); }}
    {...outsideClose}
    onKeyDown={(e) => {
      e.stopPropagation();
      if (e.key !== "Escape") return onKey?.(e);
      e.preventDefault();
      if (!composing(e)) onEscape();
    }}>
    <div class="saves-inner">
      <div class={"saves-head" + (headCls ? " " + headCls : "")}>
        <h2>{title}</h2>
        {head}
        {done
          ? <button class="btn text" autofocus onClick={onClose}>{t("toolNotes.done")}</button>
          : <button class="btn icon sp-close" autofocus aria-label={t("modal.close")} data-tip={tipKeys(t("modal.closeTip"))} onClick={onClose}><Icon.cross /></button>}
      </div>
      {children}
    </div>
  </dialog>;
}
