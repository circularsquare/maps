// What the game runs without or short of, one note at a time at the bottom of the map; taps go through the words.
// T-3933, T-4396: a load that ran out of memory opened again with less (game/oomRetry.ts), said from the start of that
// load. T-7759: an earlier page lost the map's graphics, so the map is drawn plainly, said at every open, in a game without
// trips too. T-2839: the browser reports 4 GB or less, said once ever in a browser. T-7630, T-7733: a game never runs
// without intercity trips unsaid, so those notes stay until the player closes them; the setting being off is not said
// again in a browser once closed.

import type { ComponentChildren } from "preact";
import { computed, effect, signal } from "@preact/signals";
import { t } from "../i18n";
import { choosing, demandIdle, gameReady, loadFailure, loadRetried, tripsOff, type RetryKind } from "../game/loading";
import { useMySettings } from "../game/oomRetry";
import { display, marketRun } from "../game/ui";
import { plainDrawing } from "../map/graphicsInfo";
import { mobileDevice } from "../workers/deviceMemory";
import { Icon } from "./widgets";

type Note = RetryKind | "plain" | "memory" | "off";
/** these go by themselves, after this long in view with the game ready */
const TIMED: readonly Note[] = ["cores", "detail", "plain", "memory"];
/** these say what was lowered, and have the button that brings it back */
const LOWERED: readonly Note[] = ["cores", "intercity", "detail", "plain"];
const AFTER_READY_MS = 45_000;

/** the notes a browser remembers (localStorage keys) */
const STORE = { memory: "anitabuilder-device-note", off: "anitabuilder-intercity-note" };
type Stored = keyof typeof STORE;
const seenBefore = (n: Stored) => { try { return localStorage.getItem(STORE[n]) === "1"; } catch { return false; } };
const remember = (n: Stored) => { try { localStorage.setItem(STORE[n], "1"); } catch { /* this page load only */ } };
const closed = signal<readonly Note[]>((["memory", "off"] as const).filter(seenBefore));
const close = (n: Note) => { closed.value = [...closed.peek(), n]; };

/** never a guess: Firefox and Safari do not say */
const reportsLowMemory = () => {
  const gb = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return typeof gb === "number" && gb <= 4;
};

const note = computed<Note | null>(() => {
  if (loadFailure.value) return null;
  const run = marketRun.value, playing = gameReady.value && !choosing.value, plain = plainDrawing && !choosing.value && "plain";
  // the others are about calculating trips
  const due: (Note | null | false | undefined)[] = tripsOff.value ? [plain] : [
    loadRetried.value,
    run?.mark?.ranOut && "intercity",
    plain,
    playing && !loadRetried.value && reportsLowMemory() && "memory",
    run?.off && !run.mark && !display.value.intercityTrips && playing && "off",
  ];
  return due.find((n): n is Note => !!n && !closed.value.includes(n)) ?? null;
});

const ready = computed(() => gameReady.value || demandIdle.value);
/** a note's time starts over when the player comes back to the tab: one that ran out behind it was never read */
const visible = signal(document.visibilityState !== "hidden");
document.addEventListener("visibilitychange", () => { visible.value = document.visibilityState !== "hidden"; });
effect(() => {
  const n = note.value;
  if (!n || !TIMED.includes(n) || !ready.value || !visible.value) return;
  if (n === "memory") remember(n); // on show, so a tab that dies meanwhile doesn't say it at every load
  const timer = window.setTimeout(() => close(n), AFTER_READY_MS);
  return () => clearTimeout(timer);
});

/** the note is on show (the other notes wait for it: they share a place) */
export const retryNoteShown = computed(() => !!note.value);

const TEXT: Record<Note, () => ComponentChildren> = {
  cores: () => t("retryNote.text"),
  intercity: () => t("retryNote.intercity"),
  detail: () => t("retryNote.detail"),
  plain: () => t("retryNote.graphicsPlain"),
  memory: () => t("noMarketNote.memory"),
  off: () => mobileDevice() ? t("noMarketNote.text")
    : <>{t("help.qIntercity")}<br />{t("help.aIntercity", { setting: t("settingsTab.mobileIntercity") })}</>,
};

export function RetryNote() {
  const n = note.value;
  if (!n) return null;
  const onClose = () => {
    if (n === "off") remember(n);
    close(n);
  };
  return <div class="no-market-note" role="status">
    <span>{TEXT[n]()}</span>
    <span class="note-acts">
      {LOWERED.includes(n) && ready.value && <button class="btn text" onClick={useMySettings}>{t("retryNote.useSettings")}</button>}
      <button class="btn icon" aria-label={t("modal.close")} onClick={onClose}><Icon.cross /></button>
    </span>
  </div>;
}
