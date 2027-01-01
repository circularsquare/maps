// The line downloads wait in: one for all the demand client's packs (docs/architecture.md "Loading, panics and memory",
// T-7989), and one for a start from real networks (ui/NewGame.tsx).
// Chrome refuses requests once a tab has some 1,700 open (ERR_INSUFFICIENT_RESOURCES), which a save reaching 300 cities did.

/** Downloads under way at once. R2 allows about 100 streams on a connection and the clock worker's masks take up to 32. */
export const FETCH_PLACES = 64;
/** A download of this rank or lower never waits for a place */
export const NEVER_WAITS = 1;

/** Runs jobs `places` at a time, the lowest rank first and equal ranks in the order asked. A job must be one try at
 * one file: one that waited for another job of the line while holding its place could stop the line for good. */
export class FetchLine {
  private busy = 0;
  private waiting: { rank: () => number; start: () => void }[] = [];
  constructor(private readonly places = FETCH_PLACES) {}

  /** `rank` is read again whenever a place frees, so a job moves up as the view moves to it */
  run<T>(rank: () => number, job: () => Promise<T>): Promise<T> {
    return new Promise<T>((ok, no) => {
      const start = () => {
        this.busy++;
        void job().then(ok, no).finally(() => { this.busy--; this.pump(); });
      };
      if (this.busy < this.places || rank() <= NEVER_WAITS) start();
      else this.waiting.push({ rank, start });
    });
  }

  /** Start what may start now: called as a place frees, and when the view changes what may not wait */
  pump() {
    while (this.waiting.length) {
      let at = 0, best = Infinity;
      this.waiting.forEach((w, i) => { const r = w.rank(); if (r < best) { best = r; at = i; } });
      if (this.busy >= this.places && best > NEVER_WAITS) return;
      this.waiting.splice(at, 1)[0].start();
    }
  }
}
