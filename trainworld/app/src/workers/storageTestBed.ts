// For Node tests only: stand-ins for the browser's storage and for the server.

/** the store */
export const disk = new Map<string, unknown>();
/** `puts`: the keys put since last looked at; `refuse`: storage has no room for a key that starts so ("": it has) */
export const storage = { puts: [] as string[], refuse: "" };
/** One transaction at a time: it ends once it has nothing left to do, and aborting it puts everything back. */
let turnstile = Promise.resolve();
function transaction() {
  const before = new Map(disk);
  let pending = 0, over = false, end = () => {}, started = false;
  const waiting: (() => void)[] = [];
  const tx = {
    error: null as unknown, oncomplete: () => {}, onabort: () => {}, onerror: () => {},
    abort() { if (over) return; over = true; disk.clear(); for (const [k, v] of before) disk.set(k, v); tx.onabort(); end(); },
  };
  const settle = () => setTimeout(() => { if (!pending && !over) { over = true; tx.oncomplete(); end(); } });
  const request = (f: () => unknown) => {
    const r = { result: undefined as unknown, error: null as unknown, onsuccess: () => {}, onerror: () => {} };
    pending++;
    const go = () => queueMicrotask(() => { if (over) return; r.result = f(); r.onsuccess(); pending--; settle(); });
    if (started) go(); else waiting.push(go);
    return r;
  };
  const mine = turnstile;
  turnstile = new Promise((done) => { end = done; });
  void mine.then(() => { started = true; before.clear(); for (const [k, v] of disk) before.set(k, v); waiting.forEach((go) => go()); settle(); });
  const objectStore = () => ({
    transaction: tx,
    get: (k: string) => request(() => structuredClone(disk.get(k))),
    getKey: (k: string) => request(() => (disk.has(k) ? k : undefined)),
    getAllKeys: () => request(() => [...disk.keys()]),
    delete: (k: string) => request(() => { disk.delete(k); }),
    put: (v: unknown, k: string) => {
      if (storage.refuse && k.startsWith(storage.refuse)) throw new DOMException("no room", "QuotaExceededError");
      const copy = structuredClone(v);
      return request(() => { storage.puts.push(k); disk.set(k, copy); });
    },
  });
  return { objectStore };
}

/** the requests sent, with the facts that go beside a save's bytes */
export const sent: { url: string; method: string; body: Record<string, unknown> }[] = [];
export const server = { answer: (_body: Record<string, unknown>): Promise<Response> | Response => { throw new Error("no connection"); } };
export const json = (status: number, body: object) => new Response(JSON.stringify(body), { status });
Object.assign(globalThis, {
  indexedDB: { open: () => { const r = { result: { transaction, close() {} }, onsuccess: () => {} }; queueMicrotask(() => r.onsuccess()); return r; } },
  fetch: async (url: string, init: RequestInit) => {
    const raw = init.body instanceof FormData ? init.body.get("meta") : init.body, body = raw ? JSON.parse(String(raw)) : {};
    sent.push({ url, method: init.method!, body });
    return server.answer(body);
  },
});
