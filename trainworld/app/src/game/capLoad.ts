// T-3165: a game that has just loaded has any hand-set train or bus count above the panel's cap
// (the whole trains the track runs plus one, `trainCap`) lowered to it. Once per load; a cap that
// falls later, from a track edit, leaves counts alone until the player edits the count.

import { effect } from "@preact/signals";
import { queryClock } from "../workers/clockClient";
import { gameReady } from "./loading";
import { capTrainCounts, linesByNum, trainCap, world } from "./world";

let seq = 0;
let done = false;

async function lowerOverCap(my: number) {
  const w = world.peek();
  if (!w) return;
  for (const l of linesByNum(w).values()) {
    if (my !== seq) return;
    const st = world.peek()?.lineStats[l.id];
    // T-3542: a line of four or five rows keeps its counts (a three-row edit would set its midday and
    // afternoon to the morning's); a headway line is capped by the sim (`auto_counts`/`trim_auto`),
    // never switched off headways by a 0 ("none") level
    if (!st || st.rows || st.autoS || st.trainsNeeded.every((n) => n <= 1)) continue;
    const d = await queryClock({ what: "lineHeld", line: l.num });
    if (!d || my !== seq) continue;
    const caps = st.trainsNeeded.map((_, lev) => {
      // T-3526: the headway the count is capped by, else (an older answer) the line's limit
      const s = d[36 + lev] > 0 ? d[36 + lev] : d[21 + 5 * lev];
      return s > 0 ? trainCap(st, st.roundTripByLevel[lev], s) : null;
    });
    await capTrainCounts(l, caps);
  }
}

effect(() => {
  if (!gameReady.value) {
    done = false;
    seq++;
    return;
  }
  if (done) return;
  done = true;
  const my = seq;
  void lowerOverCap(my);
});

