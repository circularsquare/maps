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
check(draw([0, 0.5, ...street]).ribbon.at(-1) === -lane, "a short approach takes the other side instead of folding");
check(draw(street, bundle.map(r => [0, r[1], 2, r[3]])).ribbon[1] === 0, "overlap shorter than move");
const long = [0, 0, 1000, 5e-7];
check(draw(long, [long]).ribbon[1] === -lane, "a long straight run uses the fit's angular tolerance");
const back = draw([0, 8, ...street, 0, 0, 0, -8]);
check(back.cmds[15] === 20 && back.cmds[16] === lane && back.cmds[23] === 20 && back.cmds[24] === -lane, "out and back keep separate ends at the reversal");
const loop = draw([...street, 20, 10, 0, 10, 0, 0]).ribbon;
check(loop[0] === loop.at(-2) && loop[1] === loop.at(-1) && loop[1] === lane, "loop closes at the shifted terminus");
const triangle = draw([0, 0, 1.25, 0, 0.625, 0.625, 0, 0], [[0, 0.5, 20, 0.5]]).ribbon;
check(triangle.some((y, i) => i % 2 === 1 && y < 0), "a three-sided loop keeps its outward shift");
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

// Bus 1 leaves Hong Kong's tram on a short jog before Jackson Rd.
const tram = [157.2175370988501, 322.6329791577556, 187.04155269612792, 292.8089635604777];
const hongKong = draw([
  156.9430522084479, 322.7127244992452, 157.13779175736053, 322.7127244992452,
  184.7465103847614, 295.1040058718444, 184.7465103847614, 294.70057864115495,
  194.11061211583353, 294.70057864115495,
], [tram]);
const clearsTram = (x: number, y: number) => (x + y - tram[0] - tram[1]) / Math.SQRT2 > lane - 1e-9;
check(hongKong.ribbon.some((x, i, r) => i % 2 === 0 && x < 160 && r[i + 2] > 182 &&
  clearsTram(x, r[i + 1])),
  "Bus 1 clears the tram for the whole diagonal before Jackson Rd");
check(hongKong.ribbon.every((x, i, r) => i % 2 === 1 || x <= 160 || clearsTram(x, r[i + 1])),
  "Bus 1 stays clear of the tram as it turns away before Jackson Rd");

// On the Rudno route the two components of a tiny fitted diagonal differ by rounding.
const poland = (v: number) => v / 172.3190854395862;
const rudno = draw([
  448831.1424401646, 31041.731563228368, 448921.8888407015, 30950.985162691457,
  448921.8888528371, 30950.985174827074, 456249.46679138864, 30950.985174827074,
].map(poland), [
  [444953.5108188619, 30864.825634671608, 465018.37373144564, 30864.825634671608].map(poland),
  [445097.7746236684, 31037.14472028605, 465018.37373102794, 31037.14472028605].map(poland),
]);
check(Math.abs(rudno.ribbon.at(-1)! - poland(30950.985174827074)) > 1, "a tiny jog cannot disable the offset along the route");

// At Kraków's eight tracks the two approaches are too short for opposite sides.
const krakow = draw([
  208391.4903118678, 53393.02187371741, 208146.82219056226, 53148.35375241188,
  208146.82219056226, 50885.144492006446, 208027.31121280586, 50765.63351425004,
].map(poland), Array.from({ length: 8 }, (_, i) => {
  const x = poland(208616.9068023709) - i;
  return [x, poland(50695.34926880915), x, poland(53781.20861828345)];
}));
check(krakow.ribbon.some((x, i, r) => i % 2 === 0 && x > poland(208616.9068023709) && x === r[i + 2] && r[i + 1] - r[i + 3] > 6),
  "a direct join keeps the bus clear when both sides fold");

// Villaverde Bajo to Costillares. The offset overtakes the short westbound approach.
const madrid = draw([
  165.355, 435.131, 166.666, 433.820, 166.666, 427.421, 162.498, 423.253,
  162.498, 421.449, 161.670, 421.449, 158.776, 418.555, 158.776, 406.179,
], [
  [166.666, 428.387, 166.666, 463.607], [161.670, 314.593, 161.670, 500.302],
  [161.670, 421.449, 165.293, 425.072],
]);
check(madrid.ribbon.every((x, i, r) => i % 2 === 1 || !i || r[i + 1] > 427 || x <= r[i - 2]),
  "the two surviving runs meet without turning back east");
