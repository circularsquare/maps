// T-4725: the worker scripts and WebAssembly files, downloaded by the page before the workers start. A worker's own
// script fetch cannot be watched (a slow line, a download that never ends), so a fixed total time judged it and threw
// away a half-done download. Here the limit is on silence, as for the city packs (patientFetch: no new byte for 45 s),
// and the files go into the browser's cache, from which each worker then starts. They start downloading as the start
// menu comes up, so a slow line has them by the pick.

import clockScript from "./clock.worker.ts?worker&url";
import demandScript from "./demand.worker.ts?worker&url";
import clockWasm from "../wasm/track/sim_bg.wasm?url";
import demandWasm from "../wasm/demand/sim_bg.wasm?url";
import { markAlive } from "../game/loading";
import { patientFetch } from "./patientFetch";

/** the waits before each new try of a download that failed (as wasmInit.ts's) */
const WAITS_MS = [1_000, 4_000];

async function pull(url: string): Promise<void> {
  for (let k = 0; ; k++) {
    try {
      const r = await patientFetch(url);
      if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`); // i18n-ignore: diagnostics
      const reader = r.body.getReader();
      // (each chunk is a sign of life for the loading card's watchdog)
      for (;;) {
        const { done } = await reader.read();
        if (done) return;
        markAlive();
      }
    } catch (err) {
      if (k >= WAITS_MS.length) throw err;
      await new Promise((res) => setTimeout(res, WAITS_MS[k]));
    }
  }
}

/** each file once; a download that failed is dropped, so the next ask tries it again */
const files = new Map<string, Promise<void>>();
function once(what: string, url: string): Promise<void> {
  let p = files.get(url);
  if (!p) {
    p = pull(url).catch((err) => {
      files.delete(url);
      throw new Error(`${what}: ${err instanceof Error ? err.message : err}`); // i18n-ignore: diagnostics
    });
    files.set(url, p);
  }
  return p;
}

/** Every file the workers start from is in the browser's cache: null, or why one is not (after its tries). The demand
 * pool's are left out when the game opens without trips. */
export function workerFilesIn(demand = true): Promise<string | null> {
  const all = [once("clock script", clockScript), once("clock WebAssembly", clockWasm)]; // i18n-ignore: diagnostics
  if (demand) all.push(once("demand script", demandScript), once("demand WebAssembly", demandWasm)); // i18n-ignore: diagnostics
  return Promise.all(all).then(() => null, (err: Error) => err.message);
}

/** Start the downloads (the start menu is up); their outcome is read at the pick. */
export function warmWorkerFiles(): void {
  void workerFilesIn();
}
