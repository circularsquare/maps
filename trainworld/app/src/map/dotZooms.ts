// Works out each station dot's hide level (dotCrowding.ts) as the network changes, in slices an edit never waits for.

import type { LineId, WorldView } from "../game/types";
import { world } from "../game/world";
import { worldDiff } from "../game/worldDiff";
import { gameStamp } from "../workers/clockClient";
import { yieldNow } from "../workers/yieldNow";
import { whenIdle } from "./cellIndex";
import { crowdStations, hideLevels, sameStations, type CrowdStations } from "./dotCrowding";
import { DOT_LEVELS_MS } from "./stationGeometry";

const SLICE_MS = 4;
const idle = () => new Promise<void>((resolve) => whenIdle(resolve));

/** Calls `show` with the levels by station number (`NetworkRenderer.dotLevels`): null when a game opens, then each result,
 * none before the last one's fade is over. */
export function startDotZooms(show: (levels: Uint8Array | null) => void) {
  let visit: (w: WorldView) => void;
  // a game's stamp comes before its world, and its track may be drawn before either of them has a station
  gameStamp.subscribe((game) => {
    visit = zooms(game);
    show(null);
  });
  world.subscribe((w) => { if (w) visit(w); });

  function zooms(stamp: number) {
    const live = () => stamp === gameStamp.peek();
    let from: WorldView | null = null, changed = false, running = false, shownAt = -Infinity;
    let last: CrowdStations | null = null;
    const counted = new Map<LineId, boolean>();

    async function byNumber(s: CrowdStations, rest: () => Promise<void>): Promise<Uint8Array | null> {
      const job = hideLevels(s);
      for (let end = performance.now() + SLICE_MS; ;) {
        const step = job.next();
        if (step.done) {
          const out = new Uint8Array(s.id.reduce((top, id) => Math.max(top, id + 1), 0));
          s.id.forEach((id, i) => (out[id] = step.value[i]));
          return out;
        }
        if (performance.now() < end) continue;
        await rest();
        if (!live()) return null;
        end = performance.now() + SLICE_MS;
      }
    }

    async function run() {
      running = true;
      while (changed) {
        // (nothing is drawn until a game's first result, so it doesn't wait for idle time)
        const rest = last ? idle : yieldNow;
        await rest();
        if (!live()) return;
        changed = false;
        const s = crowdStations(world.peek()!, counted);
        if (last && sameStations(s, last)) continue;
        last = s;
        let levels: Uint8Array | null;
        try { levels = await byNumber(s, rest); } catch (e) {
          console.error("station dots:", e); // i18n-ignore
          levels = new Uint8Array(0); // every dot shows
        }
        const left = shownAt + DOT_LEVELS_MS - performance.now();
        if (left > 0) await new Promise((resolve) => setTimeout(resolve, left));
        if (!levels || !live()) return;
        shownAt = performance.now();
        show(levels);
      }
      running = false;
    }

    return (w: WorldView) => {
      const d = worldDiff(from, w);
      from = w;
      if (d && !d.stations.size && !d.lines.size) return;
      changed = true;
      if (!running) void run();
    };
  }
}
