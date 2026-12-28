// T-4725: the worker scripts and WebAssembly files, downloaded by the page before the workers start. A worker's own
// script fetch cannot be watched (a slow line, a download that never ends), so a fixed total time judged it and threw
// away a half-done download. Here workers/wholeFiles.ts judges it, and the files go into the browser's cache, from which
// each worker then starts. They start downloading as the start menu comes up, so a slow line has them by the pick.

import clockScript from "./clock.worker.ts?worker&url";
import demandScript from "./demand.worker.ts?worker&url";
import clockWasm from "../wasm/track/sim_bg.wasm?url";
import demandWasm from "../wasm/demand/sim_bg.wasm?url";
import { startFilesRetried } from "../game/crashCount";
import { markAlive } from "../game/loading";
import type { StartFiles } from "./startFiles";
import { WholeFiles, type FileFailed } from "./wholeFiles";

// (the names are for the failure's reason)
const files = new WholeFiles({ "clock script": clockScript, "clock WebAssembly": clockWasm, "demand script": demandScript, "demand WebAssembly": demandWasm }, markAlive); // i18n-ignore: diagnostics

/** Ask for the files the workers start from: each pair's answer is null once it is in the browser's cache, or its first
 * file given up. The demand pool's are left out (null) when the game opens without trips. */
export function askWorkerFiles(trips = true): { clock: Promise<FileFailed | null>; trips: Promise<FileFailed | null> } {
  const clock = files.ask(["clock script", "clock WebAssembly"]); // i18n-ignore: diagnostics
  if (!trips) return { clock, trips: Promise.resolve(null) };
  const demand = files.ask(["demand script", "demand WebAssembly"]); // i18n-ignore: diagnostics
  void Promise.all([clock, demand]).then((failed) => { if (!failed.some(Boolean) && files.triedAgain) startFilesRetried.value = true; });
  return { clock, trips: demand };
}

export const scriptAgain: StartFiles["again"] = (worker) => files.again([`${worker} script`]); // i18n-ignore: diagnostics
export const clockTookMs: StartFiles["clockTookMs"] = (file) => files.tookMs(`clock ${file}`); // i18n-ignore: diagnostics
