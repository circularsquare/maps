import { SKIPPED_QUERY } from "./clockClient";

type Job = { start: () => Promise<unknown> | void; owner?: string };

/**
 * Invariant: at most one read asked by pointer movement is in the clock worker at a time, and at
 * most one waits on the page (the newest one asked). Callers record any read state (game/edit
 * stamp, "asked" mark) inside `start`, when the read is actually posted rather than when asked.
 */
export class OneRead {
  private readonly onIdle?: () => void;
  private readonly timeout?: number;
  constructor(onIdle?: () => void, timeout?: number) { this.onIdle = onIdle; this.timeout = timeout; }

  private running: Job | null = null;
  get busy() { return this.running !== null; }
  private latest: Job | null = null;

  ask(start: () => Promise<unknown> | void, owner?: string) {
    this.latest = { start, owner };
    if (!this.busy) this.run();
  }

  drop(owner?: string) {
    if (!owner || this.latest?.owner === owner) this.latest = null;
  }

  private run() {
    while (this.latest) {
      const job: Job = this.latest;
      this.running = job;
      let p: Promise<unknown> | void;
      try {
        p = job.start();
      } catch (err) {
        this.running = null;
        if (this.latest === job) this.latest = null;
        if (!this.latest) {
          this.onIdle?.();
          throw err;
        }
        queueMicrotask(() => { throw err; });
        continue;
      }
      if (p) {
        const finish = (result?: unknown) => {
          if (this.running !== job) return;
          clearTimeout(timer);
          this.running = null;
          // A skipped read still belongs to the pointer unless it moved or left while the edit waited.
          if (result !== SKIPPED_QUERY && this.latest === job) this.latest = null;
          this.run();
        };
        const timer = this.timeout === undefined ? undefined : setTimeout(finish, this.timeout);
        void p.then(finish, () => finish());
        return;
      }
      this.running = null;
      if (this.latest === job) this.latest = null;
    }
    this.onIdle?.();
  }
}

/** Shared slot for pointer-driven worker reads (`clickPath`, `viaPath`, `platformReach`). */
export const pointerRead = new OneRead();
