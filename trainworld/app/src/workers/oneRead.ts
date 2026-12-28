import { SKIPPED_QUERY } from "./clockClient";
import { callOffPointer } from "./stopSign";

type Job = { start: () => Promise<unknown> | void; owner?: string; at?: string };

/**
 * Invariant: at most one read asked by pointer movement is in the clock worker at a time, and at
 * most one waits on the page (the newest one asked). Callers record any read state (game/edit
 * stamp, "asked" mark) inside `start`, when the read is actually posted rather than when asked.
 * `at` names what the pointer is over, asking or not. When that changes under a running read, `onMoved` is called once for it.
 */
export class OneRead {
  private readonly onIdle?: () => void;
  private readonly timeout?: number;
  private readonly onMoved?: () => void;
  constructor(onIdle?: () => void, timeout?: number, onMoved?: () => void) { this.onIdle = onIdle; this.timeout = timeout; this.onMoved = onMoved; }

  private running: Job | null = null;
  get busy() { return this.running !== null; }
  private latest: Job | null = null;
  private left: Job | null = null;
  private over: string | undefined;

  ask(start: () => Promise<unknown> | void, owner?: string, at?: string) {
    this.latest = { start, owner, at };
    if (this.busy) this.lookAgain();
    else this.run();
  }

  drop(owner?: string, at?: string) {
    this.over = at;
    if (!owner || this.latest?.owner === owner) this.latest = null;
    if (this.busy) this.lookAgain();
  }

  /** A pointer move drops its read and then asks again, often for the same thing, so look once it has done both. */
  private lookAgain() {
    if (!this.onMoved) return;
    queueMicrotask(() => {
      const job = this.running, now = this.latest, at = now ? now.at : this.over;
      if (!job || job === this.left || now === job || (at !== undefined && at === job.at)) return;
      this.left = job;
      this.onMoved!();
    });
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
export const pointerRead = new OneRead(undefined, undefined, callOffPointer);
