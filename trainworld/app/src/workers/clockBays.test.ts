import { profileOf } from "../map/profiles";
import { BAY_STRIDE, bayGroup, type TerminalEnd } from "../map/terminalBays";
import { baysKept } from "./clockBays";

for (const count of [1, 2]) {
  const model = {}, versions = new Uint32Array(1);
  const trips = new Float32Array(Array.from({ length: count }, (_, r) => {
    const profile = profileOf(0, r, 0);
    return [profile, 0, 100, profile, profile, 100, 200, NaN];
  }).flat());
  for (const base of [0, 3]) {
    const end = (group: number): TerminalEnd => ({ group, places: [2], own: 2, p: 120, thru: false, throat: 0, loop: true });
    const pair: [TerminalEnd, TerminalEnd | null] = [end(base), count === 2 ? end(base + 1) : null];
    const bays = baysKept(model, 0, trips, null, new Map([[0, pair]]), versions, () => {
      if (base) throw new Error("Renumbering groups should reuse cached bays");
      return () => undefined;
    });
    for (let r = 0; r < count; r++) {
      const i = 2 * r * BAY_STRIDE;
      if (bayGroup(bays[i + 2]) !== base + r || bayGroup(bays[i + BAY_STRIDE]) !== base + r) {
        throw new Error(`Lap ${r} of ${count} lost its platform group between trips`);
      }
    }
  }
  // Changing throat invalidates the cached signature and forces assignBays to rerun.
  let recomputed = false;
  const endT = (group: number, throat: number): TerminalEnd => ({ group, places: [2], own: 2, p: 120, thru: false, throat, loop: true });
  baysKept(model, 0, trips, null, new Map([[0, [endT(3, 80), count === 2 ? endT(4, 0) : null]]]), versions, () => {
    recomputed = true;
    return () => undefined;
  });
  if (!recomputed) throw new Error("Changing throat should invalidate cached bays");
}
