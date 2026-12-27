// T-789: the demand cache's IndexedDB write (workers/saveFile.ts `writeDemandCache`), off the main
// thread: its structured clone of a whole result (the market's corridors are tens of MB) took
// longer than a frame. The result's arrays arrive transferred.

import { setChannel, type Channel } from "../game/trackBuild";
import { writeDemandCache } from "./saveFile";

export interface CacheWrite { id: number; slot: string; hash: string; value: unknown; channel: Channel }

self.onmessage = async (e: MessageEvent<CacheWrite>) => {
  const { id, slot, hash, value, channel } = e.data;
  setChannel(channel);
  const ok = await writeDemandCache(slot, hash, value);
  postMessage({ id, ok });
};
