import { ANY_PLACE, platsFit, stationCircles, trackNumber, type CirclePlat } from "./stopCircleLayout";

const pairs = [0, 1].flatMap(across => [0, 1].map(side => ({ across, side, place: across, heading: side * Math.PI, on: false })));
const buttons = [{ ...pairs[0], place: ANY_PLACE, on: true }, ...pairs];
const layout = (ps: CirclePlat[]) => stationCircles("east", 0, ps, 200, 300, 0.8, 120, 1, 24);
const before = layout(pairs);
const after = layout(buttons);
if (JSON.stringify(before) !== JSON.stringify(after.slice(0, before.length))) throw new Error("A moved a platform");
if (after.length !== 5 || after[4].acrossPx !== after[3].acrossPx + 28) throw new Error("A needs its own step");
for (const p of pairs) {
  if (trackNumber(p, buttons) !== trackNumber(p, pairs)) throw new Error("A changed a track number");
}
if (platsFit(pairs, true, 12.4) || !platsFit(pairs, true, 12.5)) throw new Error("exact stops should show platform circles from zoom 12.5");
if (platsFit(pairs, false, 14.4) || !platsFit(pairs, false, 14.5)) throw new Error("pick platforms should keep zoom 14.5");
