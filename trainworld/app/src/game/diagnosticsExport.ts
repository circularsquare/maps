// T-5466: what `Download diagnostics` asks of the clock worker, bounded so the file always comes. A worker that panicked
// or hangs never answers its save request; the file then says why and carries the worker's own last errors instead.

/** How long the download waits for the clock worker's save, and for the recorder's log */
export const CLOCK_WAIT_MS = 1500;
const KEEP = 10;

export interface ClockTrouble { at: number; kind: string; message: string; stack?: string; stopped?: true }
const troubles: ClockTrouble[] = [];
export function clearClockTroubles() { troubles.length = 0; }
/** Freeze the bounded history at the stop. Later errors cannot explain why the model died. */
export function noteClockTrouble(kind: string, message: unknown, stack?: unknown, stopped = false) {
  if (troubles.at(-1)?.stopped) return;
  troubles.push({ ...(stopped ? { stopped: true as const } : {}), at: Date.now(), kind, message: String(message ?? "").slice(0, 4000), ...(stack ? { stack: String(stack).slice(0, 4000) } : {}) });
  if (troubles.length > KEEP) troubles.splice(0, troubles.length - KEEP);
}
export const clockTroubles = (): readonly ClockTrouble[] => troubles;

type Waited<T> = { ok: true; value: T } | { ok: false; error: string; stack?: string };
/** `run`'s answer, or why there is none: it threw, rejected, or took longer than `ms` */
export async function within<T>(run: () => Promise<T>, ms: number): Promise<Waited<T>> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<Waited<T>>((done) => { timer = setTimeout(() => done({ ok: false, error: `no answer in ${ms} ms` }), ms); });
  const answer = (async (): Promise<Waited<T>> => {
    try { return { ok: true, value: await run() }; }
    catch (err) { return { ok: false, error: err instanceof Error ? err.message : String(err), ...(err instanceof Error && err.stack ? { stack: err.stack } : {}) }; }
  })();
  try { return await Promise.race([answer, late]); } finally { clearTimeout(timer); }
}

export function toBase64(bytes: Uint8Array) {
  let out = "";
  for (let i = 0; i < bytes.length; i += 0x8000) out += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(out);
}

export interface ClockAsk {
  /** why the worker cannot answer (it failed or its model is down), null when it may */
  dead: () => string | null;
  save: () => Promise<Uint8Array | null>;
  /** the client's one-line state (`clockClient.diagnosis`) */
  diagnosis: () => string;
}
/** The report's `save` and `clock` entries; never throws, and takes at most `ms` */
export async function clockSection(ask: ClockAsk, ms = CLOCK_WAIT_MS): Promise<{ save: { bytes: number; base64: string } | null; clock: Record<string, unknown> }> {
  const clock: Record<string, unknown> = {};
  try { clock.diagnosis = ask.diagnosis(); } catch (err) { clock.diagnosis = `(${String(err)})`; }
  let dead: string | null = null;
  try { dead = ask.dead(); } catch (err) { dead = String(err); }
  let save = null;
  const got = dead ? { ok: false as const, error: dead } : await within(ask.save, ms);
  if (got.ok && got.value) save = { bytes: got.value.length, base64: toBase64(got.value) };
  else if (!got.ok) Object.assign(clock, { error: "clock worker unavailable", why: got.error }, "stack" in got && got.stack ? { stack: got.stack } : {});
  clock.troubles = clockTroubles().slice();
  return { save, clock };
}
