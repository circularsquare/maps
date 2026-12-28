// What the worker clients ask of the page's download of the worker files (workers/workerWarm.ts, set by main.ts). They can't
// import it: it names the track WASM, and a module of the demand code's graph naming that puts it in the demand cache's key.

import type { FileFailed } from "./wholeFiles";

export interface StartFiles {
  /** null once the clock worker may be made, else why it can't be */
  gate(): Promise<string | null>;
  /** Fetch a worker's script again after it did not start: null once it is in, else why not */
  again(worker: "clock" | "demand"): Promise<FileFailed | null>;
  /** how long the page's download of the clock worker's file took, ms */
  clockTookMs(file: "script" | "WebAssembly"): number;
}

export let startFiles: StartFiles = { gate: async () => null, again: async () => null, clockTookMs: () => 0 };
export const setStartFiles = (s: StartFiles) => { startFiles = s; };
