// With `?places=1`, Traffic's widths wait for the places laid out for them (workers/linePlaces.ts): what is drawn is always
// a set of widths and its own layout together, so a change of riders is one step on the map.
import { sameBytes } from "../same";
import type { RidersWidths } from "./demandLayers";

interface Sent { game: number; figures: number; riders: RidersWidths }

const sameWidths = (a: RidersWidths, b: RidersWidths) =>
  a.widths.size === b.widths.size && Array.from(a.widths).every(([num, own]) => sameBytes(own, b.widths.get(num)));

export class TrafficHold {
  /** oldest first: the ones drawn now, if any, and those whose layout is still to come */
  private sent: Sent[] = [];
  private figures = 0;
  /** The widths the network on screen was laid out for; null before Traffic's first layout and after a load */
  drawn: RidersWidths | null = null;
  constructor(private send: (sent: Sent) => void) {}

  /** The network now drawn was laid out for the widths numbered `figures` (`NetworkBuffers.placeFigures`). */
  network(figures: number | undefined) {
    const at = this.sent.findIndex((s) => s.figures === figures);
    this.drawn = at < 0 ? null : this.sent[at].riders;
    if (at > 0) this.sent.splice(0, at);
  }

  /** Have the lines of `game` laid out for `riders`, unless that was the last thing asked. A layout that failed is tried
   * again by the worker once a line's rows change. */
  want(game: number, riders: RidersWidths) {
    const last = this.sent.at(-1);
    if (last?.game === game && sameWidths(last.riders, riders)) return;
    if (last?.game !== game) this.sent = [];
    const sent = { game, figures: ++this.figures, riders };
    this.sent.push(sent);
    this.send(sent);
  }
}
