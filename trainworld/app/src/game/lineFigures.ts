// A local result releases the clock and payment holds even when intercity riders are still due.

import { batch, computed, effect, signal } from "@preact/signals";
import { fleetKind } from "./fleets";
import { clock } from "./clock";
import { gameStamp } from "../workers/clockSaves";
import { editStamp, lineStopped, quietEdits, resetEdits, wideCovered, wideEdits } from "./editCap";
import { demandBehindFrom, demandHeld, demandUpdating, demandView, finalWorld, networkWorld } from "./demand";
import { loadFailure, loadProgress, tripsOff } from "./loading";
import { openedZones } from "./openedZones";
import { nowInactiveText } from "./lineRunning";
import { say, world } from "./world";
import type { LineInput, LineStats } from "./types";
import { t } from "../i18n";

/** T-2392: "build" for a line that has just started running (its blueprint constructed, or new);
 * "change" for one already running whose stops or service changed */
export type PendingKind = "build" | "change";

/** No riders will come: trips are off, or demand could not load or stopped. Nothing waits for them, a line's figures or the clock. */
const noneComing = computed(() => tripsOff.value || loadFailure.value !== null);

/** Lines whose riders are being worked out again after an edit, and why. */
export const linesPending = signal<ReadonlyMap<string, PendingKind>>(new Map());
// A stopped or deleted line has no running row to mark pending while its old trips are still shown.
const lineGoneAt = signal(-1);
export const figuresCurrent = computed(() => !demandUpdating.value && !demandHeld.value && !linesPending.value.size && finalWorld.value >= lineGoneAt.value);
const linesOwed = signal<ReadonlyMap<string, PendingKind>>(new Map());
export const linesCalculating = computed(() => {
  const pending = linesPending.value, owed = linesOwed.value;
  let out: Map<string, PendingKind> | null = owed.size ? new Map([...pending, ...owed]) : null;
  if (!noneComing.value && (demandUpdating.value || demandHeld.value)) {
    const w = world.value, lines = demandView.value?.lines;
    if (w) for (const l of w.save.lines) {
      if (pending.has(l.id) || owed.has(l.id)) continue;
      if (w.lineStats[l.id]?.status !== "running" || !l.tphP.some((x) => x > 0)) continue;
      if (lines?.has(l.id)) continue;
      (out ??= new Map(pending)).set(l.id, "build");
    }
  }
  return out ?? pending;
});

/** The label over a pending line's riders: one word for a new line and a changed one (Anita, 2026-11-06). */
export const pendingLabel = (_k: PendingKind) => t("lineFigures.pendingNew");

/** T-2658: the world version each pending line's last change was seen at */
const since = new Map<string, number>();
/** T-5494: the world version each pending line first became pending at, kept through its later changes while it stays
 * pending: the clock worker pays a held line what it earned before then */
const first = new Map<string, number>();
export const pendingFirst = (id: string): number | undefined => first.get(id);

/** T-1733: these lines' riders have landed (a cluster's result, local or whole), solved for the world
 * as it was at version `at` (T-2658): a line changed after it stays pending */
export function linesSettled(ids: Iterable<string>, at = Infinity, owes = false) {
  const set = new Map(linesPending.peek());
  let owed: Map<string, PendingKind> | undefined;
  for (const id of ids) {
    if ((since.get(id) ?? -1) > at) continue;
    const kind = set.get(id);
    if (owes) {
      if (!kind) continue;
      (owed ??= new Map(linesOwed.peek())).set(id, kind);
    } else {
      if (linesOwed.peek().has(id)) (owed ??= new Map(linesOwed.peek())).delete(id);
      since.delete(id);
    }
    first.delete(id);
    set.delete(id);
  }
  batch(() => {
    if (set.size !== linesPending.peek().size) linesPending.value = set;
    if (owed) linesOwed.value = owed;
  });
}
const settleAll = (at = Infinity) => linesSettled(since.keys(), at);

/** Wall ms to wait for a solve to start before deciding the edit needs none (a line with no riders, or
 * demand idle), so the label never sticks. */
export const NO_SOLVE_MS = 8000;
/** Wall ms after an edit with no demand update under way, when the edits noted are forgotten */
const FORGET_EDITS_MS = 30000;

/** T-2622: whether the clock is held at DEMAND_CAP. Nothing the camera alone starts counts (a zone in
 * view refined, a pack opened on a pan, the zone in view's place in a solve's queue), so the cap is the
 * same wherever the view is. */
export const demandCapped = computed(() => {
  if (noneComing.value) return false;
  const pending = linesPending.value, updating = demandUpdating.value;
  // T-2409: a new line with no riders yet costs and earns nothing
  if (updating && [...pending.values()].includes("build")) return true;
  // a loud edit (T-1803, game/editCap.ts) until its lines' riders land, or one no line follows until the
  // whole solve's final
  if (updating && ((!quietEdits.value && pending.size > 0) || (wideEdits.value && demandBehindFrom.value !== null))) return true;
  // a load the network waits on (the game's own, a zone a station reaches), not a zone opened for the view
  const load = loadProgress.value, opened = openedZones.value;
  return !!load && (load.startup || !opened || load.cities.some((id) => opened.has(id)));
});

export function startLineFigures() {
  effect(() => clock.setCapped(demandCapped.value));
  // edits that came to nothing (refused, or no solve followed) are forgotten after a while
  effect(() => {
    const stamp = editStamp.value;
    const t = setTimeout(() => {
      // (T-3427: edits held while paused are solved once the game runs)
      if (editStamp.peek() !== stamp || demandUpdating.peek() || demandHeld.peek()) return;
      resetEdits();
      if (demandBehindFrom.peek() === null) wideCovered();
    }, FORGET_EDITS_MS);
    return () => clearTimeout(t);
  });
  let behind = demandBehindFrom.peek();
  demandBehindFrom.subscribe((m) => {
    if (behind !== null && m === null) wideCovered();
    behind = m;
  });

  /** each line's last signature and status, null before the first world */
  let prev: Map<string, { sig: string; running: boolean; l: LineInput; st: LineStats | undefined }> | null = null;
  /** the game `prev` is of */
  let seen = -1;
  let lastWorldAt = 0;
  world.subscribe((w) => {
    if (!w) { prev = null; return; }
    lastWorldAt = performance.now();
    // another game, or one numbered again: nothing to compare with and nothing pending (its world versions are its own).
    // From its first world on, what changes is the player's, a load still running or not.
    const game = gameStamp.peek();
    if (game !== seen) { seen = game; prev = null; lineGoneAt.value = -1; settleAll(); }
    const next = new Map<string, { sig: string; running: boolean; l: LineInput; st: LineStats | undefined }>();
    const changed: [string, PendingKind][] = [];
    for (const l of w.save.lines) {
      const st = w.lineStats[l.id];
      const running = st?.status === "running";
      // (T-2622: its times too, so track moved under it counts as a change; T-4150 stage 2: worked out again only for a line
      // whose row or figures are other objects)
      const was = prev?.get(l.id);
      const sig = was && was.l === l && was.st === st ? was.sig : JSON.stringify([
        l.stops, l.tph, l.tphP, st?.daily?.[0], st?.stopRuns, st?.stopOnly, st?.backRun,
        st?.status, st?.cars, st?.type, st?.bus && fleetKind(st), st?.bus?.brt, st?.roundTripByLevel.map(Math.round),
      ]);
      next.set(l.id, { sig, running, l, st });
      if (prev && was?.sig !== sig && running) changed.push([l.id, was?.running ? "change" : "build"]);
    }
    if (prev) for (const [id, was] of prev) if (was.running && !next.get(id)?.running) {
      lineGoneAt.value = w.version;
      lineStopped();
      break;
    }
    if (prev) for (const { l, st } of next.values()) {
      if (st?.status !== "inactive" || prev.get(l.id)?.st?.status === "inactive") continue;
      const text = nowInactiveText(w, l);
      if (text) say(text);
      break;
    }
    prev = next;
    if (!changed.length || noneComing.peek()) return;
    const set = new Map(linesPending.peek());
    const owed = new Map(linesOwed.peek());
    // a line still constructing stays so until its riders land
    for (const [id, k] of changed) {
      owed.delete(id);
      if (!set.has(id)) first.set(id, w.version);
      if (set.get(id) !== "build") set.set(id, k);
      since.set(id, w.version);
    }
    batch(() => {
      if (owed.size !== linesOwed.peek().size) linesOwed.value = owed;
      linesPending.value = set;
    });
    // T-2658: an edit no network came for (nothing demand reads changed) leaves the figures as they are
    const version = w.version;
    const check = () => {
      if (gameStamp.peek() !== game || networkWorld.peek() >= version || !since.size) return;
      // Even blueprint edits can postpone the clock's next network.
      if (demandUpdating.peek() || demandHeld.peek() || performance.now() - lastWorldAt < NO_SOLVE_MS) setTimeout(check, NO_SOLVE_MS);
      else settleAll(version);
    };
    setTimeout(check, NO_SOLVE_MS);
  });

  // T-2658: the whole final for the world as it is settles every line; a final of an older network (another
  // edit's, the moment before the held one is sent) only those changed before it
  finalWorld.subscribe((at) => settleAll(at));
  noneComing.subscribe((none) => { if (none) settleAll(); });

  let wasUpdating = demandUpdating.peek();
  demandUpdating.subscribe((on) => {
    if (wasUpdating && !on) resetEdits();
    wasUpdating = on;
  });
}
