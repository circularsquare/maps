/** A message starts a new task even when a hidden tab throttles timers and stops animation frames. */
export async function yieldNow(): Promise<void> {
  await new Promise<void>((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => resolve();
    ch.port2.postMessage(0);
  });
}

const pendingLater = new Map<string, () => void>();

/** Run `run` in a later message task, replacing any queued work for `key`; `null` cancels it. */
export function laterTask(key: string, run: (() => void) | null): void {
  if (!run) { pendingLater.delete(key); return; }
  const queued = pendingLater.has(key);
  pendingLater.set(key, run);
  if (queued) return;
  const ch = new MessageChannel();
  ch.port1.onmessage = () => {
    const fn = pendingLater.get(key);
    if (!fn) return;
    pendingLater.delete(key);
    fn();
  };
  ch.port2.postMessage(0);
}
