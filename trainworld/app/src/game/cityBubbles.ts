// One city's demand bubbles, as asked for and drawn (T-7552; docs/demand-runtime.md "The first drawing"). The first
// drawing never waits for a solving worker. map/commuterView.ts draws.

import { computed, signal } from "@preact/signals";
import { activeCity, viewedZone, type CityId } from "./cities";
import { bubblesDone, cellModes, firstModes, legsKey, type CellModes, type DemandView } from "./demand";
import { isActive, isInactive } from "./inactiveCities";
import { loadFailure, zoneFailures } from "./loading";
import type { PurposeFilter } from "./purposes";
import type { BubbleEnd } from "./types";
import { selection, display } from "./ui";
import { cityOverview, zoomedOut } from "../map/intercityView";
import { zonesLoadForView } from "./zones";

/** A missed first drawing still retries, but other cities need not wait for the retry. */
export const focusFrame = signal<{ city: CityId; drawn: boolean } | null>(null);
export const focusMissing = computed(() => {
  const id = activeCity.value;
  return display.value.commuters && selection.value?.kind !== "commuters" && zonesLoadForView.value
    && viewedZone.value === id && isActive(id) && !loadFailure.value && !zoneFailures.value.has(id)
    && !(focusFrame.value?.city === id && focusFrame.value.drawn);
});
export const focusFirst = computed(() => focusMissing.value && focusFrame.value?.city !== activeCity.value);
/** The deactivated city at the centre of the view while trip bubbles are on and zoomed in, or null. */
export const inactiveInView = computed<CityId | null>(() => {
  const id = viewedZone.value;
  return display.value.commuters && !zoomedOut.value && !cityOverview.value && id && isInactive(id) ? id : null;
});

/** the full answer gets this long before a first drawing is made */
export const FIRST_AFTER_MS = 1000;
/** an empty answer is asked for again after this, doubling to the most */
const RETRY_MS = 1000, RETRY_MAX_MS = 8000;

/** Bubbles wanted: the result and purpose they are for. No result (null): this game has no figures yet, so only a first
 * drawing, which holds none, may be drawn. */
export interface BubbleAsk { dv: (Pick<DemandView, "version" | "day" | "final"> & Partial<Pick<DemandView, "round">>) | null; purpose: PurposeFilter }
type Answer = BubbleAsk & { modes: CellModes; src: string };

export type PurposeCells = { work: Float32Array; other: Float32Array; errands: Float32Array };
type Kept = { answer: Answer; ends: Map<BubbleEnd, { modes: CellModes; cells: PurposeCells }> };
const LAST_BYTES = 32_000_000;
const keyOf = (city: CityId, purpose: PurposeFilter) => `${city}:${purpose}`;

// Ends can show splits from different days. The eight arrays of a result share a lifetime.
function bytes({ answer, ends }: Kept) {
  const legs = new Set([answer.modes.homeRail]);
  let total = 0;
  for (const { modes, cells } of ends.values()) {
    legs.add(modes.homeRail);
    total += cells.work.byteLength + cells.other.byteLength + cells.errands.byteLength;
  }
  return total + legs.size * 8 * answer.modes.homeRail.byteLength;
}

export class LastBubbles {
  private by = new Map<string, Kept>();
  private used = 0;

  get(city: CityId, purpose: PurposeFilter) {
    const entry = this.by.get(keyOf(city, purpose))?.answer;
    // Even an abandoned Total draw can cache sums against the object it receives.
    return entry && { ...entry, modes: { ...entry.modes } };
  }
  purpose(city: CityId, purpose: PurposeFilter, end: BubbleEnd) {
    const saved = this.by.get(keyOf(city, purpose))?.ends.get(end);
    return saved && { cells: saved.cells, modes: { ...saved.modes } };
  }
  private drop(key: string) {
    const old = this.by.get(key);
    if (!old) return;
    this.used -= bytes(old);
    this.by.delete(key);
  }
  private keep(key: string, entry: Kept) {
    this.by.set(key, entry);
    this.used += bytes(entry);
    while (this.used > LAST_BYTES) this.drop(this.by.keys().next().value!);
  }
  put(city: CityId, { dv, purpose, modes, src }: Answer) {
    if (!dv?.final || modes.first) return;
    const key = keyOf(city, purpose);
    const old = this.by.get(key);
    const ends = old?.answer.modes.homeRail.length === modes.homeRail.length ? old.ends : new Map();
    this.drop(key);
    // Keep neither the view's network maps nor the Total sums keyed by the modes object.
    const { version, day, final } = dv;
    this.keep(key, { answer: { dv: { version, day, final }, purpose, modes: { ...modes }, src }, ends });
  }
  putPurpose(city: CityId, purpose: PurposeFilter, end: BubbleEnd, modes: CellModes, cells: PurposeCells) {
    const key = keyOf(city, purpose), entry = this.by.get(key);
    // A different answer (or game) may have arrived during the worker build.
    if (!entry || entry.answer.modes.homeRail !== modes.homeRail) return;
    this.drop(key);
    entry.ends.set(end, { modes: entry.answer.modes, cells });
    this.keep(key, entry);
  }
  checkCells(city: CityId, purpose: PurposeFilter, n: number) {
    const last = this.by.get(keyOf(city, purpose));
    if (last && last.answer.modes.homeRail.length !== n) this.drop(keyOf(city, purpose));
  }
  forget() {
    this.by.clear();
    this.used = 0;
  }
}

type Result = Pick<CellModes, "version" | "day">;
export const sameResult = (a: Result, b: Result) => a.version === b.version && a.day === b.day;

/** Purpose colours and the hover share one breakdown of the legs on screen. */
export async function bubblePurposes(all: CellModes, src: string, zone: CityId) {
  if (src !== legsKey(zone)) return null;
  const parts: (CellModes | null)[] = await Promise.all([cellModes("work", zone), cellModes("school", zone), cellModes("errands", zone), cellModes("social", zone)]);
  return src === legsKey(zone) && parts.every((m): m is CellModes => !!m && !m.first && sameResult(m, all)) ? parts : null;
}
/** "first": a first drawing (`CellModes.first`) */
export type Drawn = "none" | "first" | "full";
export interface BubbleHost {
  last(purpose: PurposeFilter): Answer | undefined;
  /** what the map shows of the city now */
  drawn(): Drawn;
  /** Build and show `modes`, unless `still` is false once they are built. False: they could not be built now.
   * `src`: the solve they came from (`legsKey`). */
  draw(modes: CellModes, ask: BubbleAsk & { src: string }, still: () => boolean): Promise<boolean>;
}

// The map and placement tool can need the same helper copy at the same time.
const usingCopy = new Map<CityId, Set<CityBubbles>>();

export class CityBubbles {
  /** the last question that came back empty */
  empty: "first" | "full" | null = null;
  private asked = 0;
  /** counts what makes every earlier answer unwanted: another purpose, `stop` */
  private life = 0;
  private purpose: PurposeFilter | null = null;
  private newest: BubbleAsk | null = null;
  private firstOn = false;
  private firstOut = false;
  private fullOut = 0;
  /** ends the first drawing's pause after an empty answer */
  private wake: (() => void) | null = null;

  constructor(private readonly zone: CityId, private readonly host: BubbleHost) {}

  drawn(): Drawn { return this.host.drawn(); }
  /** the questions out now, for the diagnostics */
  asking(): string | null { return [this.fullOut ? "full" : "", this.firstOut ? "first" : ""].filter(Boolean).join("+") || null; }

  /** The city's bubbles are wanted for `ask`. `have`: their full answer, when it is in hand. */
  want(ask: BubbleAsk, have: CellModes | null = null) {
    if (ask.purpose !== this.purpose || (!ask.dv && this.newest?.dv)) this.end();
    this.purpose = ask.purpose;
    this.newest = ask;
    this.asked++;
    // (the workers may still answer with the last game's)
    if (ask.dv) void this.full(this.asked, this.life, ask, have);
    // (not started over by a newer result, or results coming faster than its wait would put it off for good)
    if (have || this.host.drawn() !== "none") return;
    if (this.firstOn) this.wake?.();
    else void this.first(this.life);
  }
  /** No bubbles are wanted for the city: off the map, or the bubbles are off. */
  stop() {
    this.end();
    this.purpose = null;
    this.release();
  }
  private release() {
    const users = usingCopy.get(this.zone);
    users?.delete(this);
    if (users?.size) return;
    usingCopy.delete(this.zone);
    bubblesDone(this.zone);
  }
  private end() {
    this.life++;
    this.endFirst();
  }
  private endFirst() {
    this.firstOn = false;
    this.wake = null;
  }

  /** The full answer, asked for until it is drawn or a newer ask takes over. */
  private async full(n: number, life: number, ask: BubbleAsk, have: CellModes | null) {
    for (let tries = 0; ; tries++) {
      const src = legsKey(this.zone);
      this.fullOut++;
      const modes = have ?? await cellModes(ask.purpose, this.zone).catch(() => null);
      this.fullOut--;
      if (life !== this.life) return;
      if (modes && !(modes.first && this.host.last(ask.purpose))) {
        // an answer overtaken by a newer ask still replaces nothing or a first drawing; a first drawing (a bare copy's
        // answer) never replaces the last full bubbles
        const still = () => life === this.life && ((n === this.asked && !modes.first) || this.host.drawn() !== "full");
        if (await this.host.draw(modes, { ...ask, src }, still)) {
          if (!modes.first && life === this.life) this.release();
          // Even a full query can be answered by the bare copy while a final opens.
          if (!modes.first || !ask.dv?.final) return;
        }
        if (have && life === this.life && n === this.asked && !this.host.last(ask.purpose)) {
          have = null;
          if (!this.firstOn) void this.first(life);
        }
      } else this.empty = "full";
      await new Promise((r) => setTimeout(r, retryMs(tries)));
      if (life !== this.life || n !== this.asked) return;
    }
  }

  /** Only a city without previous colours gives the full answer a head start. */
  private async first(life: number) {
    this.firstOn = true;
    const wanted = () => life === this.life && this.host.drawn() === "none";
    if (!this.host.last(this.newest!.purpose)) await new Promise((r) => setTimeout(r, FIRST_AFTER_MS));
    for (let tries = 0; wanted(); tries++) {
      const ask = this.newest!, last = this.host.last(ask.purpose);
      this.firstOut = true;
      if (!last) {
        let users = usingCopy.get(this.zone);
        if (!users) usingCopy.set(this.zone, (users = new Set()));
        users.add(this);
      }
      const modes = last?.modes ?? await firstModes(ask.purpose, this.zone).catch(() => null);
      this.firstOut = false;
      if (!wanted() || (modes && await this.host.draw(modes, last ?? { ...ask, src: "" }, wanted))) break;
      if (wanted() && cityBubbles.get(this.zone) === this && this.zone === activeCity.peek() && focusFirst.peek()) {
        focusFrame.value = { city: this.zone, drawn: false };
      }
      if (!modes) this.empty = "first";
      await new Promise<void>((r) => { this.wake = r; setTimeout(r, retryMs(tries)); });
    }
    if (life === this.life) this.endFirst();
  }
}
const retryMs = (tries: number) => Math.min(RETRY_MAX_MS, RETRY_MS * 2 ** tries);

/** the cities whose bubbles are wanted now: the city in view and those beside it */
export const cityBubbles = new Map<CityId, CityBubbles>();
