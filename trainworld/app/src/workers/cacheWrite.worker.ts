// T-789: the demand cache's IndexedDB write (workers/saveFile.ts `writeDemandCache`), off the main
// thread: its structured clone of a whole result (the market's corridors are tens of MB) took
// longer than a frame. The result's arrays arrive transferred.

import { setBetaChannel } from "../game/trackBuild";
import { writeDemandCache } from "./saveFile";

export interface CacheWrite { id: number; slot: string; hash: string; value: unknown; beta?: boolean }

self.onmessage = async (e: MessageEvent<CacheWrite>) => {
  const { id, slot, hash, value, beta } = e.data;
  if (beta !== undefined) setBetaChannel(beta);
  const ok = await writeDemandCache(slot, hash, value);
  postMessage({ id, ok });
};
