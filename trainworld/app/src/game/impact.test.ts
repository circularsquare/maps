// T-5417: the edit-impact rows (triple decoding, one row per line, the edited line's own rows, wording) and the dialog
// (ask before a built edit, skipped by Shift+click's `now`; Undo offer after, never skipped; waits for an open question).
// Run with: npx vite-node src/game/impact.test.ts
import type { ImpactRow, ImpactWorld } from "./impact";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
function eq<T>(got: T, want: T, msg: string) {
  assert(JSON.stringify(got) === JSON.stringify(want), `${msg}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
}

// game/ui.ts sets the page's theme and scale as it loads, and it and i18n read the page's query string
const g = globalThis as Record<string, unknown>;
g.location ??= { search: "" };
const el = { dataset: {}, style: { setProperty() {} } };
g.document ??= { documentElement: el, dispatchEvent() {}, addEventListener() {} };
g.window ??= { devicePixelRatio: 1, addEventListener() {}, matchMedia: () => ({ matches: false, addEventListener() {} }) };
g.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
g.matchMedia ??= (g.window as { matchMedia: unknown }).matchMedia;

const { Impact, impactRows, showImpact } = await import("./impact");
const { ask } = await import("./ui");

const w: ImpactWorld = {
  save: {
    lines: [1, 2, 3, 4, 5, 6, 7, 8].map((num) => ({ num, name: ["Red", "Blue", "Green", "Gold", "Teal", "Pink", "Grey", "Lime"][num - 1] })),
    stations: [{ num: 10, name: "Alpha" }, { num: 11, name: "Beta" }],
  },
};
const rows = (d: number[], edited?: number) => impactRows(d, w, edited);
const one = (d: number[], edited?: number) => rows(d, edited).map((r) => r.text);
let cases = 0;
const check = (got: unknown, want: unknown, msg: string) => { eq(got, want, msg); cases++; };

// every kind, alone
check(one([1, Impact.Broken, 0]), ["Red will stop running until you fix its route."], "Broken");
check(one([1, Impact.Rerouted, 0]), ["Red takes another way"], "Rerouted");
check(one([1, Impact.StopMoved, 10]), ["Red now stops at another platform at Alpha."], "StopMoved");
check(one([1, Impact.LostStop, 10]), ["Red will lose its stop at Alpha."], "LostStop");
check(one([1, Impact.LostVias, 2]), ["Red will lose 2 waypoints."], "LostVias");
check(one([1, Impact.LostVias, 1]), ["Red will lose a waypoint."], "one LostVias");
check(one([1, Impact.NeedsCrossover, 0]), ["Red needs this crossover to turn around."], "NeedsCrossover");
check(one([1, Impact.Mended, 0]), ["Red runs again."], "Mended");
check(one([1, Impact.Bridged, 0]), ["Red now uses your new crossover."], "Bridged");

// two kinds of one line make one row: `both`, else the strongest kind
check(rows([1, Impact.LostStop, 10, 1, Impact.Broken, 0]), [{ line: 1, text: "Red will lose its stop at Alpha and stop running until you fix its route." }], "LostStop + Broken is both");
check(one([1, Impact.Broken, 0, 1, Impact.LostStop, 10, 1, Impact.LostStop, 11, 1, Impact.LostStop, 10]),
  ["Red will lose its stops at Alpha and Beta and stop running until you fix its route."], "both, two stations, a repeat counted once");
check(one([1, Impact.LostStop, 10, 1, Impact.LostStop, 11]), ["Red will lose its stops at Alpha and Beta."], "two lost stops");
check(one([1, Impact.Rerouted, 0, 1, Impact.NeedsCrossover, 0, 1, Impact.Broken, 0]), ["Red needs this crossover to turn around."], "NeedsCrossover is strongest");
check(one([1, Impact.Rerouted, 0, 1, Impact.Bridged, 0]), ["Red now uses your new crossover."], "Bridged over Rerouted");
check(one([1, Impact.Rerouted, 0, 1, Impact.Mended, 0, 1, Impact.Bridged, 0]), ["Red runs again."], "Mended over Bridged");
check(one([1, Impact.LostVias, 1, 1, Impact.StopMoved, 11]), ["Red now stops at another platform at Beta."], "StopMoved over LostVias");
check(one([1, Impact.LostVias, 1, 1, Impact.LostVias, 2]), ["Red will lose 3 waypoints."], "LostVias counts add up");
check(one([1, Impact.Rerouted, 0, 1, Impact.LostVias, 1]), ["Red will lose a waypoint."], "LostVias over Rerouted");

// the edited line: only its breaking is said
check(rows([1, Impact.Rerouted, 0, 1, Impact.LostStop, 10, 1, Impact.Broken, 0, 2, Impact.Mended, 0], 1),
  [{ line: 1, text: "Red will stop running until you fix its route." }, { line: 2, text: "Blue runs again." }], "edited line keeps Broken only");
check(rows([1, Impact.Rerouted, 0, 1, Impact.Bridged, 0, 1, Impact.StopMoved, 10, 1, Impact.LostVias, 3, 1, Impact.NeedsCrossover, 0], 1), [], "edited line's other kinds dropped");
check(rows([2, Impact.Rerouted, 0], 1), [{ line: 2, text: "Blue takes another way" }], "other lines kept with editedLine set");

// rows: strongest first, then first seen; one per line
check(rows([3, Impact.Rerouted, 0, 2, Impact.Rerouted, 0, 1, Impact.Broken, 0, 3, Impact.Mended, 0]).map((r) => r.line), [1, 3, 2],
  "Red (Broken), then Green (its Mended, not its first-seen Rerouted), then Blue");
check(rows([2, Impact.Rerouted, 0, 1, Impact.Rerouted, 0]).map((r) => r.line), [2, 1], "equal kinds keep the order seen");
check(rows([4, Impact.LostVias, 1, 5, Impact.Bridged, 0, 6, Impact.Rerouted, 0, 7, Impact.NeedsCrossover, 0, 8, Impact.StopMoved, 10]).map((r) => r.line),
  [7, 5, 8, 4, 6], "order by NeedsCrossover > Bridged > StopMoved > LostVias > Rerouted");
const many = rows([1, 2, 3, 4, 5, 6, 7, 8].flatMap((l) => [l, Impact.Rerouted, 0, l, Impact.LostVias, 1]));
check(many.length, 8, "more than 5 lines: every line has its row (the dialog shows 5 and counts the rest)");
check(new Set(many.map((r) => r.line)).size, many.length, "one row per line");

// what can't be read yet is skipped, or named in general
check(rows([99, Impact.Broken, 0]), [], "a line not in the world");
check(rows([1, 0, 0, 1, 9, 0]), [], "unknown kinds");
check(one([1, Impact.LostStop, 77]), ["Red will lose its stop at a station."], "a station not in the world");
check(one([1, Impact.StopMoved, 10, 1, Impact.StopMoved, 11, 1, Impact.StopMoved, 10]), ["Red now stops at another platform at Alpha and Beta."], "moved stops listed once each");
check(one([1, Impact.StopMoved, 77]), ["Red now stops at another platform at a station."], "a moved stop at a station not in the world");
check(rows([1, Impact.Broken, 0, 2, Impact.Broken]), [{ line: 1, text: "Red will stop running until you fix its route." }], "a cut-off triple");
check(impactRows(undefined, w), [], "no rows");
check(impactRows(null, w), [], "null rows");
check(impactRows(new Float64Array([2, Impact.Mended, 0]), w), [{ line: 2, text: "Blue runs again." }], "typed array, as the worker sends");

// the dialog
const tick = () => new Promise<void>((r) => setTimeout(r, 0));
const red: ImpactRow[] = [{ line: 1, text: "Red runs again." }];
check(await showImpact([], "ask"), true, "nothing to ask: go ahead");
check(ask.peek(), null, "nothing to ask: no dialog");
check(await showImpact([], "undo"), false, "nothing to report: no undo");
check(ask.peek(), null, "nothing to report: no dialog");
check(await showImpact(red, "ask", true), true, "Shift+click (`now`) skips the question");
check(ask.peek(), null, "Shift+click: no dialog");

let p = showImpact(red, "ask");
let q = ask.peek();
assert(q, "the question opens");
check([q.text, q.yes, q.no, !!q.plain, !!q.safe, q.lines], ["This change will also affect other lines.", "Continue", "Cancel", false, false, red], "the question");
ask.value = null; q.run();
check(await p, true, "Continue");
p = showImpact(red, "ask");
q = ask.peek()!;
ask.value = null; q.stay!();
check(await p, false, "Cancel, Escape or a click outside");

for (const now of [false, true]) {
  p = showImpact(red, "undo", now);
  q = ask.peek();
  assert(q, `the report opens (now=${now})`);
  check([q.text, q.yes, q.no, !!q.plain, !!q.safe, q.lines], ["This change also affected other lines.", "Undo", "Keep", true, true, red], `the report (now=${now})`);
  ask.value = null; q.run();
  check(await p, true, `Undo (now=${now})`);
}
p = showImpact(red, "undo");
q = ask.peek()!;
ask.value = null; q.stay!();
check(await p, false, "Keep, Escape or a click outside");

// a report waits for an open question, and for anything that question's answer asks next
const offer = { text: "offer", yes: "y", no: "n", run() {} };
const next = { text: "next", yes: "y", no: "n", run() {} };
ask.value = offer;
p = showImpact(red, "undo");
const p2 = showImpact([{ line: 2, text: "Blue runs again." }], "undo");
check(ask.peek()?.text, "offer", "the open question stays");
ask.value = null; ask.value = next;
await tick();
check(ask.peek()?.text, "next", "the answer's own question goes first");
ask.value = null;
await tick();
q = ask.peek()!;
check(q.lines, red, "then the first report");
ask.value = null; q.stay!();
check(await p, false, "first report kept");
await tick();
q = ask.peek()!;
check(q.lines?.[0].line, 2, "then the second");
ask.value = null; q.run();
check(await p2, true, "second report undone");
await tick();
check(ask.peek(), null, "nothing left waiting");

console.log(`impact: ${cases} cases ok`);
