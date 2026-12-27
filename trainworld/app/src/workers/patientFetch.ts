// T-3313: `fetch` that gives up when the connection goes quiet. A browser can hold a request for a very long
// time on a connection that died without an error (a laptop waking on another network, a phone switching
// from Wi-Fi), and whatever waits on it waits with it: a demand pack held every solve behind it, an account
// call every sync after it. The limit is on silence, not on the whole download, so a big pack on a slow line
// still loads: the clock restarts at the response's headers and at every chunk of its body. A request given
// up rejects as any network failure does ("TimeoutError"), and its callers' retries take over.

/** No headers, or no byte of the body, for this long, ms: the request is given up */
export const STALL_MS = 45_000;
/** For the account's calls: a save going up (up to 4 MB) is sent before any header comes back, so a slow
 * upload must not count as silence */
export const CLOUD_STALL_MS = 120_000;
/** T-5641: a total cap, ms, on the clock worker's ground files (none over 0.6 MB), which edits and Construct wait on: a
 * line trickling a byte every 40 s never trips the silence limit and would hold them for ever. 10 minutes is the
 * largest, the world water, at 1 KB/s, a line too slow to play on; a slow line's download is never cut short. */
export const GROUND_CAP_MS = 600_000;
/** `patientFetch`, also given up GROUND_CAP_MS after it began */
export const groundFetch = (input: string, init: RequestInit = {}) => patientFetch(input, { ...init, signal: AbortSignal.timeout(GROUND_CAP_MS) });

/** Several downloads over one line: none of them is silent while another gets bytes. `heard` is called at each one's
 * headers and chunks, and sets `heardAt` (performance.now()). */
export interface SharedLine { heardAt: number; heard(): void }

export async function patientFetch(input: string, init: RequestInit = {}, stallMs = STALL_MS, line?: SharedLine): Promise<Response> {
  const ctl = new AbortController();
  const outer = init.signal;
  if (outer) {
    if (outer.aborted) ctl.abort(outer.reason);
    else outer.addEventListener("abort", () => ctl.abort(outer.reason), { once: true });
  }
  let timer: ReturnType<typeof setTimeout> | undefined;
  const stop = () => clearTimeout(timer);
  const silent = () => {
    const left = line ? line.heardAt + stallMs - performance.now() : 0;
    if (left > 0) timer = setTimeout(silent, left);
    // i18n-ignore: a developer diagnostic
    else ctl.abort(new DOMException(`No data for ${stallMs / 1000} s`, "TimeoutError"));
  };
  const wait = () => { stop(); timer = setTimeout(silent, stallMs); };
  const heard = () => { line?.heard(); wait(); };
  wait();
  let r: Response;
  try {
    r = await fetch(input, { ...init, signal: ctl.signal });
  } catch (err) {
    stop();
    throw err;
  }
  if (!r.body || r.status === 204 || r.status === 205 || r.status === 304) { stop(); return r; }
  heard();
  const reader = r.body.getReader();
  const body = new ReadableStream<Uint8Array>({
    async pull(c) {
      try {
        const { done, value } = await reader.read();
        if (done) { stop(); c.close(); return; }
        heard();
        c.enqueue(value);
      } catch (err) {
        stop();
        c.error(err);
      }
    },
    cancel(reason) { stop(); return reader.cancel(reason); },
  });
  const out = new Response(body, { status: r.status, statusText: r.statusText, headers: r.headers });
  // the callers name the file by it in their errors
  Object.defineProperty(out, "url", { value: r.url });
  return out;
}

/** Cache a promise by key, forgetting it on rejection (transient failure) while keeping resolved values (including null for a missing file). */
export function keepUnlessRejected<K, V>(cache: Map<K, Promise<V>>, key: K, make: () => Promise<V>): Promise<V> {
  let p = cache.get(key);
  if (!p) {
    p = make();
    cache.set(key, p);
    p.catch(() => { if (cache.get(key) === p) cache.delete(key); });
  }
  return p;
}
