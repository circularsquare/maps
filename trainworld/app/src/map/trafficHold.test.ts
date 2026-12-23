// docs/ui-demand-views.md "Line width by riders" — widths change on the map only with the places laid out for them.
import type { RidersWidths } from "./demandLayers";
import { TrafficHold } from "./trafficHold";

function assert(ok: unknown, label: string): asserts ok {
  if (!ok) throw new Error(label);
}

const riders = (...own: number[]): RidersWidths => ({ busiest: 1, widths: new Map([[7, Float32Array.from(own)]]) });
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
hold.want(2, second);
assert(count() === 5 && last() > before && sent.at(-1)!.game === 2, "a loaded game is sent its widths, under a new number");
hold.network(before);
assert(hold.drawn === null, "the last game's number draws nothing");

console.log("trafficHold: widths and places change together; ok");
