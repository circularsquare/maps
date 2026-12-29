// T-7791: when an edit to a line's trains is drawn, playing and paused, and that a panel reading the network drawn hears of it.
// Rules: docs/track-and-service.md "Trains on a running line", docs/ui-inspectors.md "The timetable chart"
// Run with: npm run test:ts --prefix trainworld/app src/map/rendererTrains.test.ts
import { effect, signal } from "@preact/signals";
import type { NetworkRenderer as Renderer } from "./renderer";

const g = globalThis as Record<string, unknown>;
g.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
g.location ??= { search: "", href: "http://localhost/", hash: "" };
g.document ??= { baseURI: "http://localhost/", documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
const { NetworkRenderer } = await import("./renderer");
const { releaseStaged, setTrips, stage } = await import("./rendererTrains");

const same = (got: unknown, want: unknown, msg: string) => { if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${msg}: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`); };

const make = () => {
  const rnd = Object.assign(Object.create(NetworkRenderer.prototype) as Renderer, { staged: [], tripsBy: new Map(), tripHour: { value: 0, peek: () => 0 } });
  const drawn: number[] = [];
  return { rnd, drawn, edit: (version: number, at: number) => { stage(rnd, version, at, () => drawn.push(version)); setTrips(rnd, 0, version, new Float32Array(2)); } };
};
const a = make();
a.edit(5, 100);
releaseStaged(a.rnd, 99, true);
same(a.drawn, [], "a moment before it takes effect");
releaseStaged(a.rnd, 100, true);
same(a.drawn, [5], "as it takes effect");

// paused before that moment, which the clock then never reaches; and an edit made paused after it
const b = make();
b.edit(5, 100);
releaseStaged(b.rnd, 98, false);
same(b.drawn, [5], "paused just after the edit");
b.edit(6, 98);
releaseStaged(b.rnd, 98, false);
same(b.drawn, [5, 6], "an edit made paused");
const c = make();
stage(c.rnd, 7, 98, () => c.drawn.push(7));
releaseStaged(c.rnd, 98, false);
same(c.drawn, [], "its trips still to come");

const heard: number[] = [], rnd = Object.create(NetworkRenderer.prototype) as Renderer;
Object.assign(rnd, { netShown: signal(-1) });
effect(() => { heard.push(rnd.netShown.value); });
rnd.netVersion = 8;
same([heard, rnd.netVersion], [[-1, 8], 8], "the network put in is heard of");
console.log("rendererTrains: ok");
