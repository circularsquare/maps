/** A message starts a new task even when a hidden tab throttles timers and stops animation frames. */
export async function yieldNow(): Promise<void> {
  await new Promise<void>((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => resolve();
    ch.port2.postMessage(0);
  });
}
