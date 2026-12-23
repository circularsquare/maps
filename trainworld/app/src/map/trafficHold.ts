// With `placesOn`, Traffic's widths wait for the places laid out for them (workers/linePlaces.ts): what is drawn is always
// a set of widths and its own layout together, so a change of riders is one step on the map.
import { sameBytes } from "../same";
import type { RidersWidths } from "./demandLayers";

/** A line's widths, one for each stretch between two of the stops it had when its trips were calculated */
export interface LineWidths { stops: readonly string[]; own: Float32Array }

const sameStops = (a: readonly string[], b: readonly string[]) => a === b || (a.length === b.length && a.every((s, i) => s === b[i]));

/** `was` on the stops `now`, until new trips are calculated. Between two stops the line had, a stretch takes the widest
 * of the old ones it covers, so one between the same two stops keeps its width; past those, its nearest neighbor's. Null for a
 * line that shares no stretch with `was`: a new line can have a deleted one's number. The map and the worker that lays the
 * lines out both read widths through this, so they agree. */
export function widthsOn(was: LineWidths, now: readonly string[]): Float32Array | null {
  if (sameStops(was.stops, now)) return was.own;
  const places = new Map<string, number[]>();
  was.stops.forEach((s, i) => { const at = places.get(s); if (at) at.push(i); else places.set(s, [i]); });
  const out = new Float32Array(Math.max(0, now.length - 1)).fill(-1);
  let from = -1, near = 0, taken = -1;
  now.forEach((stop, k) => {
    const ends = places.get(stop);
    if (!ends) return;
    // A stop the line passes twice: the shortest way between the two, and of those one not just taken, near the last
    let best: [number, number] | undefined, least = Infinity;
    if (from >= 0) for (const a of places.get(now[from])!) for (const b of ends) {
      const far = Math.abs(a - b) + Math.abs(a - near) / (4 * was.stops.length) + (Math.min(a, b) === taken ? 0.5 : 0);
      if (a !== b && far < least) { least = far; best = [a, b]; }
    }
    if (best) {
      taken = Math.min(...best);
      out.fill(was.own.subarray(taken, Math.max(...best)).reduce((m, v) => Math.max(m, v), 0), from, k);
      near = best[1];
    }
    from = k;
  });
  const known = Array.from(out.keys()).filter((k) => out[k] >= 0);
  if (!known.length) return null;
  let at = 0;
  for (let k = 0; k < out.length; k++) {
    while (at + 1 < known.length && Math.abs(known[at + 1] - k) < Math.abs(known[at] - k)) at++;
    if (out[k] < 0) out[k] = out[known[at]];
  }
  return out;
}

interface Sent { game: number; figures: number; riders: RidersWidths }

const sameWidths = (a: RidersWidths, b: RidersWidths) =>
  a === b || (a.widths.size === b.widths.size && Array.from(a.widths).every(([num, x]) => {
    const y = b.widths.get(num);
    return x === y || (!!y && sameStops(x.stops, y.stops) && sameBytes(x.own, y.own));
  }));

export class TrafficHold {
  /** oldest first: the ones drawn now, if any, and those whose layout is still to come */
  private sent: Sent[] = [];
  private figures = 0;
  /** The widths the network on screen was laid out for; null before Traffic's first layout and after a load */
  drawn: RidersWidths | null = null;
  constructor(private send: (sent: Sent) => void) {}

  /** The line numbers are of another game now, or were given out again (`numberedAt`). */
  forget() {
    this.sent = [];
    this.drawn = null;
  }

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
    const sent = { game, figures: ++this.figures, riders };
    this.sent.push(sent);
    this.send(sent);
  }
}
