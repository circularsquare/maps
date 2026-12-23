// docs/ui-demand-views.md "Line width by riders" — widths change on the map only with the places laid out for them.
import type { RidersWidths } from "./demandLayers";
import { TrafficHold, widthsOn } from "./trafficHold";

function assert(ok: unknown, label: string): asserts ok {
  if (!ok) throw new Error(label);
}

const riders = (...own: number[]): RidersWidths => ({ busiest: 1, widths: new Map([[7, { stops: ["a", "b", "c"], own: Float32Array.from(own) }]]) });
const sent: { game: number; figures: number }[] = [];
const hold = new TrafficHold(({ game, figures }) => sent.push({ game, figures }));
const count = () => sent.length, last = () => sent.at(-1)!.figures;

const first = riders(1, 2), second = riders(3, 2), third = riders(4, 2);
hold.network(undefined);
hold.want(1, first);
assert(count() === 1 && hold.drawn === null, "nothing is drawn before the first layout");
hold.want(1, riders(1, 2));
assert(count() === 1, "the same widths are sent once");
const a = last();
hold.network(a);
assert(hold.drawn === first, "a network laid out for widths draws them");

hold.want(1, second);
const b = last();
hold.network(a);
assert(hold.drawn === first, "an edit's network with the old places keeps the old widths");
hold.want(1, third);
hold.network(b);
assert(hold.drawn === second, "a layout that newer widths have overtaken is drawn with its own");
hold.want(1, second);
assert(count() === 4, "widths asked for again after others are laid out again");
hold.network(last());
assert(hold.drawn === second, "and drawn");

hold.network(undefined);
assert(hold.drawn === null, "a loaded game's network has no widths yet");
const before = last();
hold.forget();
hold.want(2, second);
assert(count() === 5 && last() > before && sent.at(-1)!.game === 2, "a loaded game is sent its widths, under a new number");
hold.network(before);
assert(hold.drawn === null, "the last game's number draws nothing");
hold.network(last());
hold.want(3, second);
assert(count() === 6, "a game rebuilt in place is sent its widths again");
hold.network(sent.at(-2)!.figures);
assert(hold.drawn === second, "and draws them meanwhile");

// Until new trips are calculated a changed line keeps the widths it had.
const line = { stops: [..."abcd"], own: Float32Array.of(1, 3, 2) };
for (const [why, now, want] of [
  ["the same stops", "abcd", "1,3,2"],
  ["a stop added between two leaves both halves as the old whole", "abxcd", "1,3,3,2"],
  ["a stop removed leaves the busier side", "acd", "3,2"],
  ["new ends take their neighbor's", "xyabcdz", "1,1,1,3,2,2"],
  ["turned around", "dcba", "2,3,1"],
  ["a branch swapped for another", "abxy", "1,1,1"],
  ["a stop served on a spur takes its neighbor's", "abxbcd", "1,1,3,3,2"],
  ["no stop it had", "xyz", undefined],
  ["one stop it had", "xay", undefined],
] as const) assert(widthsOn(line, [...now])?.join() === want, `${why}: ${widthsOn(line, [...now])?.join()}, not ${want}`);
assert(widthsOn({ stops: [..."abcb"], own: Float32Array.of(1, 3, 2) }, [..."abcbx"])?.join() === "1,3,2,2", "out and back over one stretch keeps a width each way");

console.log("trafficHold: widths and places change together, and outlive an edit; ok");
