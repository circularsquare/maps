// docs/ui-diagram.md "Buses and ferries"
import { thinLines } from "./thin";
import { STROKE_SHARE, THIN, type Drawing } from "./draw";
import type { DiagramLayout } from "./layout";

function check(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

const lane = 0.5 + (THIN.stopR + THIN.stopOutline) * STROKE_SHARE;
const street = [0, 0, 20, 0];
const bundle = [-1.5, -0.5, 0.5, 1.5].map(y => [0, y, 20, y]);

function draw(route: number[], rails = [street], ferry = false, local = false) {
  // Station anchors keep even a very short approach in the fit.
  const x = route.filter((_, i) => !(i % 2)), y = route.filter((_, i) => i % 2);
  const d = {
    pitch: 1, stroke: STROKE_SHARE, small: new Uint8Array(x.length).fill(Number(local)),
    pills: x.map((a, i) => [a, y[i], a, y[i], 0]), pillOf: x.map((_, i) => i),
    lines: rails.map(([a, b, c, e]) => ({ colour: "#000", cmds: Float64Array.of(0, a, b, 1, c, e) })),
    ribbons: rails.map(r => Float64Array.from(r)),
  } as unknown as Drawing;
  const stops = Float64Array.from(route, v => v * 100);
  const line = { id: 1, colour: "#fff", ferry, route: stops, stops, node: Int32Array.from(d.pillOf) };
  return thinLines([line], { at: (a, b) => [a / 100, b / 100] }, 1, { x, y } as unknown as DiagramLayout, d)[0];
}

const straight = draw(street);
check(straight.ribbon[1] === -lane && !straight.stops.length, "one rail line, normal pills");
check(draw(street, bundle).ribbon[1] === -1.5 - lane, "clear a four-line bundle");
check(draw([20, 0, 0, 0]).ribbon[1] === -lane, "same side in reverse");
const bend = draw([...street, 20, -20], [street, [20, 0, 20, -20]]);
check(bend.ribbon[1] === -lane && bend.ribbon.at(-2) === 20 - lane, "same side round a corner");
const approach = draw([0, 8, ...street, 20, 8]);
check(approach.cmds[8] === lane && approach.cmds[10] === lane, "side street meets the moved run on its own side");
check(approach.ribbon.every((v, i) => !(i % 2) || v > 0), "entry and exit on one side never cross rail");
const jog = draw([...street, 20, 1, 40, 1], [street, [20, 1, 40, 1]]);
check(jog.ribbon[1] === -lane && jog.ribbon.at(-1) === 1 - lane, "short unmoved jog keeps one side");
const aligned = draw([0, 0, 8, 0, 8.001, 0.001, 20, 0.001]);
check(aligned.ribbon.every((v, i) => !(i % 2) || Math.abs(v + lane) < 1e-9), "a jog closing to zero is not a fold");
check(draw(street, [[0, 0, 1, 0]]).ribbon[1] === 0, "one pitch of shared rail stays put");
check(draw([0, 2, 20, 2]).ribbon[1] === 2, "away from rail");
check(draw(street, [street], true).ribbon[1] === 0, "ferry");
check(draw(street, [street], false, true).stops[1] === -lane, "local dot");
check(draw([0, 0.5, ...street]).ribbon[3] === 0, "fold leaves the bus as it was");
check(draw(street, bundle.map(r => [0, r[1], 2, r[3]])).ribbon[1] === 0, "overlap shorter than move");
const long = [0, 0, 1000, 5e-7];
check(draw(long, [long]).ribbon[1] === -lane, "a long straight run uses the fit's angular tolerance");
const back = draw([0, 8, ...street, 0, 0, 0, -8]);
check(back.cmds[15] === 20 && back.cmds[16] === lane && back.cmds[23] === 20 && back.cmds[24] === -lane, "out and back keep separate ends at the reversal");
const loop = draw([...street, 20, 10, 0, 10, 0, 0]).ribbon;
check(loop[0] === loop.at(-2) && loop[1] === loop.at(-1) && loop[1] === lane, "loop closes at the shifted terminus");
const inset = lane - 0.25;
const corner = draw([...street, 20.5, 0.5, 20.5, 20], [[0, -inset, 20, -inset], [20.5 + inset, 0.5, 20.5 + inset, 20]]);
check(corner.cmds[7] === 20.25 && corner.cmds[8] === 0.25, "collapsed diagonal keeps the corner between the surviving runs");

const leaning = draw(street, [[0, -0.004, 20, 0.004]]);
check(leaning.ribbon[1] === -lane, "a slightly tilted tram still blocks its lane");

// Rome's fitted bus along Viale Trastevere. Rounding the little diagonal joins would change their directions.
const pitches = (points: number[]) => points.map(v => v / 102.77506151143376);
const rome = draw(pitches([
  38380.874616154, 36108.03228817746, 38271.80840127629, 35998.96607329976,
  38271.80840127629, 35904.362748212785, 38271.80840127629, 35818.04372399099,
  38283.20124127439, 35806.65088399289, 38283.20124127439, 34813.524770049364,
  38284.998673130816, 34811.72733819294, 38284.998673130816, 34355.9234438086,
  38284.92232471072, 34355.847095388504, 38284.92232471072, 33889.318012281066,
  38297.76725854273, 33876.47307844906, 38297.76725854273, 33663.426090548426,
  38278.05754528971, 33643.71637729541,
]), [
  [38328.3844624209, 35845.595500374344, 38329.44507134815, 33365.05634445242],
  [38225.5935300895, 35882.69200768499, 38226.56697267802, 33606.016416118204],
  [38225.55525773043, 35972.20293185739, 38226.56697267802, 33606.016416118204],
  [39890.46796504992, 37620.677918764064, 38277.237813299726, 36007.44776701386],
  [38122.80812503434, 36086.693622214625, 38122.80812503434, 34070.9178400356],
].map(pitches));
const [east, north, south] = pitches([38330, 35500, 34000]);
check(rome.ribbon.some((x, i, r) => i % 2 === 0 && x > east + 0.5 && x === r[i + 2] && r[i + 1] >= north && r[i + 3] <= south),
  "one straight clears both trams between the rounded turns on Viale Trastevere");
check(rome.ribbon.every((y, i, r) => i % 2 === 0 || i === 1 || y <= r[i - 2]), "no fold at a collapsed jog");
