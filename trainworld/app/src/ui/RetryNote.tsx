// What the game runs without, at the bottom of the map as DeviceNote is; taps go through the words. T-3933, T-4396: a load
// that ran out of memory opened again with less (game/oomRetry.ts), said from the start of that load. T-7630: a game never
// runs without intercity trips unsaid, so those notes stay until the player closes them; the setting being off is said
// once ever in a browser, on a computer only (a phone has DeviceNote's).

import type { ComponentChildren } from "preact";
import { computed, effect, signal } from "@preact/signals";
import { t } from "../i18n";
import { choosing, demandIdle, gameReady, loadFailure, loadRetried, tripsOff, type RetryKind } from "../game/loading";
import { display, marketRun } from "../game/ui";
import { mobileDevice } from "../workers/deviceMemory";
import { Icon } from "./widgets";

type Note = RetryKind | "off";
const AFTER_READY_MS = 45_000;
const OFF_CLOSED = "anitabuilder-intercity-note";
const offClosedBefore = () => { try { return localStorage.getItem(OFF_CLOSED) === "1"; } catch { return false; } };
const closed = signal<readonly Note[]>(offClosedBefore() ? ["off"] : []);
const close = (note: Note) => { closed.value = [...closed.peek(), note]; };

const note = computed<Note | null>(() => {
  if (loadFailure.value) return null;
  const run = marketRun.value, playing = gameReady.value && !choosing.value;
  const due: (Note | null | false | undefined)[] = [
    loadRetried.value,
    run?.mark?.ranOut && !tripsOff.value && "intercity",
    run?.off && !run.mark && !display.value.intercityTrips && playing && !tripsOff.value && !mobileDevice() && "off",
  ];
  return due.find((n): n is Note => !!n && !closed.value.includes(n)) ?? null;
});

let timer = 0;
effect(() => {
  const kind = loadRetried.value;
  if (!kind || kind === "intercity" || !(gameReady.value || demandIdle.value) || timer) return;
  timer = window.setTimeout(() => close(kind), AFTER_READY_MS);
});

/** the note is on show (the other notes wait for it: they share a place) */
export const retryNoteShown = computed(() => !!note.value);

const TEXT: Record<Note, () => ComponentChildren> = {
  cores: () => t("retryNote.text"),
  intercity: () => t("retryNote.intercity"),
  detail: () => t("retryNote.detail"),
  off: () => <>{t("help.qIntercity")}<br />{t("help.aIntercity", { setting: t("settingsTab.mobileIntercity") })}</>,
};

export function RetryNote() {
  const n = note.value;
  if (!n) return null;
  const onClose = () => {
    if (n === "off") try { localStorage.setItem(OFF_CLOSED, "1"); } catch { /* this page load only */ }
    close(n);
  };
  return <div class="no-market-note" role="status">
    <span>{TEXT[n]()}</span>
    <button class="btn icon" aria-label={t("modal.close")} onClick={onClose}><Icon.cross /></button>
  </div>;
}
