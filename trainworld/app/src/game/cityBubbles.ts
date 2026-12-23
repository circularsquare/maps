// One city's demand bubbles, as asked for and drawn (T-7552; docs/demand-runtime.md "The first drawing"). The first
// drawing never waits for a solving worker: when the full answer is not in after FIRST_AFTER_MS, whatever the reason, the
// city's trips are drawn without their train share (`firstModes`) until it is. map/commuterView.ts draws.

import type { CityId } from "./cities";
import { bubblesDone, cellModes, firstModes, legsKey, type CellModes, type DemandView } from "./demand";
import type { PurposeFilter } from "./purposes";

/** the full answer gets this long before a first drawing is made */
export const FIRST_AFTER_MS = 1000;
/** an empty answer is asked for again after this, doubling to the most */
const RETRY_MS = 1000, RETRY_MAX_MS = 8000;

/** Bubbles wanted: the result and purpose they are for */
export interface BubbleAsk { dv: DemandView; purpose: PurposeFilter }
/** "first": a first drawing (`CellModes.first`) */
export type Drawn = "none" | "first" | "full";
export interface BubbleHost {
  /** what the map shows of the city now */
  drawn(): Drawn;
  /** Build and show `modes`, unless `still` is false once they are built. False: they could not be built now.
   * `src`: the solve they came from (`legsKey`). */
  draw(modes: CellModes, ask: BubbleAsk & { src: string }, still: () => boolean): Promise<boolean>;
}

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
    if (ask.purpose !== this.purpose) this.end();
    this.purpose = ask.purpose;
    this.newest = ask;
    void this.full(++this.asked, this.life, ask, have);
    // (not started over by a newer result, or results coming faster than its wait would put it off for good)
    if (this.firstOn) this.wake?.();
    else void this.first(this.life);
  }
  /** No bubbles are wanted for the city: off the map, or the bubbles are off. */
  stop() {
    this.end();
    this.purpose = null;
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
      if (modes) {
        // an answer overtaken by a newer ask still replaces nothing or a first drawing; a first drawing (a bare copy's
        // answer) never replaces the last full bubbles
        const still = () => life === this.life && ((n === this.asked && !modes.first) || this.host.drawn() !== "full");
        if (await this.host.draw(modes, { ...ask, src }, still)) {
          if (!modes.first && life === this.life) bubblesDone(this.zone);
          return;
        }
      } else this.empty = "full";
      await new Promise((r) => setTimeout(r, retryMs(tries)));
      if (life !== this.life || n !== this.asked) return;
    }
  }

  /** A first drawing, once the full answer's time is up: asked for until the map shows the city's bubbles. */
  private async first(life: number) {
    this.firstOn = true;
    const wanted = () => life === this.life && this.host.drawn() === "none";
    await new Promise((r) => setTimeout(r, FIRST_AFTER_MS));
    for (let tries = 0; wanted(); tries++) {
      this.firstOut = true;
      const modes = await firstModes(this.newest!.purpose, this.zone).catch(() => null);
      this.firstOut = false;
      if (!wanted() || (modes && await this.host.draw(modes, { ...this.newest!, src: "" }, wanted))) break;
      if (!modes) this.empty = "first";
      await new Promise<void>((r) => { this.wake = r; setTimeout(r, retryMs(tries)); });
    }
    if (life === this.life) this.endFirst();
  }
}
const retryMs = (tries: number) => Math.min(RETRY_MAX_MS, RETRY_MS * 2 ** tries);

/** the cities whose bubbles are wanted now: the city in view and those beside it */
export const cityBubbles = new Map<CityId, CityBubbles>();
