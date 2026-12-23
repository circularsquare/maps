import { POLL_LOST_MS } from "./clockClient";

/**
 * Invariant: at most one read asked by pointer movement is in the clock worker at a time, and at
 * most one waits on the page (the newest one asked). Callers record any read state (game/edit
 * stamp, "asked" mark) inside `start`, when the read is actually posted rather than when asked.
 */
export class OneRead {
  private readonly onIdle?: () => void;
  constructor(onIdle?: () => void) { this.onIdle = onIdle; }

  private running = false;
  get busy() { return this.running; }
  private gen = 0;
  private next: { start: () => Promise<unknown> | void; owner?: string } | null = null;

  ask(start: () => Promise<unknown> | void, owner?: string) {
    if (!this.busy) this.run(start);
    else this.next = { start, owner };
  }

  drop(owner?: string) {
    if (!owner || this.next?.owner === owner) this.next = null;
  }

  private run(start: (() => Promise<unknown> | void) | null) {
    let cur = start;
    while (cur) {
      this.running = true;
      let p: Promise<unknown> | void;
      try {
        p = cur();
      } catch (err) {
        this.running = false;
        cur = this.next?.start ?? null;
        this.next = null;
        if (!cur) {
          this.onIdle?.();
          throw err;
        }
        queueMicrotask(() => { throw err; });
        continue;
      }
      if (p) {
        const gen = ++this.gen;
        const timer = setTimeout(() => this.done(gen), POLL_LOST_MS);
        const finish = () => {
          clearTimeout(timer);
          this.done(gen);
        };
        void p.then(finish, finish);
        return;
      }
      this.running = false;
      cur = this.next?.start ?? null;
      this.next = null;
    }
    this.onIdle?.();
  }

  private done(gen: number) {
    if (!this.busy || gen !== this.gen) return;
    this.running = false;
    const next = this.next;
    this.next = null;
    this.run(next?.start ?? null);
  }
}

/** Shared slot for pointer-driven worker reads (`clickPath`, `viaPath`, `platformReach`). */
export const pointerRead = new OneRead();
