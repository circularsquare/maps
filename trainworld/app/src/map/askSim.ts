// Per-world-version cache of sim query answers, with one question in flight at a time
// through a single pump loop: hover requests are replaceable (newest next) and click waits
// are never replaced (T-7763; shared with T-7748). Leaf module with no DOM/map imports.

export interface SimStore<K, V> {
  /** Cached value for `key` at the current world version, or undefined if not yet fetched. */
  get(key: K): V | undefined;
  /** Ask for `keys` (skipping any already cached for this version). At most one question is in flight;
   * a newer `ask` replaces any queued hover request. Calls `onReady` when the answer lands on the same version. */
  ask(keys: readonly K[], onReady: () => void): void;
  /** Wait for `keys` at the current world version. Re-asks if the version moves while waiting;
   * returns false only on an empty/failed answer or no world. */
  wait(keys: readonly K[]): Promise<boolean>;
}

const MAX_ENTRIES = 500;

interface HoverReq<K> {
  keys: readonly K[];
  onReady: () => void;
}

interface WaitReq<K> {
  keys: readonly K[];
  resolve: (ok: boolean) => void;
}

export function createSimStore<K, V>(
  fetch: (keys: readonly K[]) => Promise<Map<K, V> | null>,
  getVersion: () => number | undefined,
  maxEntries = MAX_ENTRIES,
): SimStore<K, V> {
  const cache = new Map<K, V>();
  let version: number | undefined;
  let running = false;
  let pendingHover: HoverReq<K> | null = null;
  const pendingWaits: WaitReq<K>[] = [];

  function syncVersion(): number | undefined {
    const v = getVersion();
    if (v !== version) {
      cache.clear();
      version = v;
    }
    return v;
  }

  function store(v: number, entries: Map<K, V>, keepKeys: readonly K[]) {
    if (version !== v) {
      cache.clear();
      version = v;
    } else if (cache.size + entries.size > maxEntries) {
      // Never evict keys needed by the active request or any waiting click.
      const keep = new Set<K>(keepKeys);
      for (const w of pendingWaits) for (const k of w.keys) keep.add(k);
      for (const k of cache.keys()) if (!keep.has(k)) cache.delete(k);
    }
    for (const [k, val] of entries) cache.set(k, val);
  }

  function finishWait(req: WaitReq<K>, ok: boolean) {
    if (pendingWaits[0] === req) {
      pendingWaits.shift();
      req.resolve(ok);
    }
  }

  async function pump() {
    if (running) return;
    running = true;
    try {
      while (pendingWaits.length || pendingHover) {
        const waitReq = pendingWaits.length ? pendingWaits[0] : null;
        const hoverReq = waitReq ? null : pendingHover!;
        if (hoverReq) pendingHover = null;
        const keys = waitReq ? waitReq.keys : hoverReq!.keys;

        const v = syncVersion();
        if (v === undefined) {
          if (waitReq) finishWait(waitReq, false);
          continue;
        }

        const missing = keys.filter((k) => !cache.has(k));
        if (!missing.length) {
          if (waitReq) finishWait(waitReq, true);
          else if (!pendingHover && !pendingWaits.length) hoverReq!.onReady();
          continue;
        }

        let result: Map<K, V> | null = null;
        try {
          result = await fetch(missing);
        } catch {
          result = null;
        }

        const nowV = getVersion();
        if (nowV === undefined) {
          if (waitReq) finishWait(waitReq, false);
          continue;
        }

        if (nowV !== v) {
          // Stale answer: version moved while waiting, so ask again.
          if (hoverReq && !pendingHover) pendingHover = hoverReq;
          continue;
        }

        if (!result || result.size === 0) {
          if (waitReq) finishWait(waitReq, false);
          continue;
        }

        store(v, result, keys);
        if (waitReq) {
          finishWait(waitReq, keys.every((k) => cache.has(k)));
        } else if (!pendingHover && !pendingWaits.length) {
          hoverReq!.onReady();
        }
      }
    } finally {
      running = false;
    }
  }

  return {
    get(key) {
      syncVersion();
      return cache.get(key);
    },
    ask(keys, onReady) {
      const v = syncVersion();
      if (v === undefined) return;
      if (keys.every((k) => cache.has(k))) {
        onReady();
        return;
      }
      pendingHover = { keys: [...keys], onReady };
      void pump();
    },
    wait(keys) {
      const v = syncVersion();
      if (v === undefined) return Promise.resolve(false);
      if (keys.every((k) => cache.has(k))) return Promise.resolve(true);
      return new Promise<boolean>((resolve) => {
        pendingWaits.push({ keys: [...keys], resolve });
        void pump();
      });
    },
  };
}
