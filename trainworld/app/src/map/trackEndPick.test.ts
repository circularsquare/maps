import { pickTrackEnd } from "./trackEndPick";

const single = { tracks: 1 }, double = { tracks: 2 }, quad = { tracks: 4 };
const end = (edge: typeof single, sx: number, merged = false) => ({ edge, sx, sy: 0, d: Math.abs(sx), merged });
const pick = (ends: ReturnType<typeof end>[], raw?: { sx: number; sy: number }[]) =>
  pickTrackEnd(ends, raw ? { edge: double, raw } : null, (p) => p.d);

const narrow = end(double, 0), wide = end(quad, 0.04);
for (const order of [[narrow, wide], [wide, narrow]]) {
  if (pick(order) !== wide) throw new Error("The shared rail of a 4-to-2 taper belongs to the wider piece");
}
if (pick([narrow, end(quad, 1.2)]) !== narrow) throw new Error("A distinct nearer track must win");
const joined = end(single, 0), arrow = end(double, 0.03);
if (pick([joined, arrow], [arrow]) !== arrow) throw new Error("A shared arrow must stay active through rounding");

const merged = [end(double, -0.2, true), end(double, 0.2, true)];
if (pick([joined, ...merged])) throw new Error("A single hidden in a merged double cannot be picked");
if (pick([joined, end(quad, -0.2), end(quad, 0.2), end(quad, -0.6), end(quad, 0.6)])) {
  throw new Error("Individually drawn rails closer than one pixel also hide the single");
}
const left = end(double, -9.8), right = end(double, 10.2);
if (pick([joined, left, right], merged) !== left) throw new Error("The joined single cannot compete between fanned arrows");
const separate = end(single, 1.5);
if (pick([separate, left, right], merged) !== separate) throw new Error("A visibly separate single remains selectable");
const shifted = [end(double, 2, true), end(double, 2.4, true)];
if (pick([joined, ...shifted]) !== joined) throw new Error("A nearby merged double must not mask a distinct single");
