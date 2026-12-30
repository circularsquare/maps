// T-8224: docs/ui-map.md "Life at stations".
import "preact/compat";
import { h, render } from "preact";
import "./testLocation";
import { TRAITS } from "../workers/editTraits";

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
await import("../game/clock");
const { soundOf, soundLog, startBuildSounds } = await import("./buildSound");
const { display, displayInput, previewDisplay, setDisplay, setDisplaySound } = await import("../game/ui");

for (const op of Object.keys(TRAITS) as (keyof typeof TRAITS)[]) {
  if (soundOf[op] === undefined) throw new Error("Missing edit sound decision for " + op);
}
let ticks = 0;
setDisplaySound(() => ticks++);
const failures: string[] = [];
for (const type of ["range", "color"]) {
  const input = Object.assign(new EventTarget(), {
    localName: "input", type, attributes: [], childNodes: [], oninput: null, onchange: null, value: "",
  });
  const parent = { firstChild: input, childNodes: [input] } as unknown as HTMLElement;
  Object.assign(input, { parentNode: parent });
  const props = displayInput((el) => {
    if (type === "range") previewDisplay("soundVolume", Number(el.value));
    else previewDisplay("rampFrom", el.value);
  });
  render(h("input", { type, ...props }), parent);
  ticks = 0;
  for (const value of type === "range" ? ["0.25", "0.5"] : ["#234567", "#567890"]) {
    input.value = value;
    input.dispatchEvent(new Event("input"));
    const shown = type === "range" ? display.peek().soundVolume : display.peek().rampFrom;
    if (String(shown) !== value) throw new Error(type + " preview was not applied");
  }
  if (ticks) failures.push(type + " drag played " + ticks + " ticks before release");
  ticks = 0;
  input.dispatchEvent(new Event("change"));
  if (Number(ticks) !== 1) failures.push(type + " release should tick once");
}
if (failures.length) throw new Error(failures.join(", "));
ticks = 0;
const trains = display.peek().trains;
setDisplay("trains", trains);
setDisplay("trains", !trains);
setDisplay("trains", !trains);
if (Number(ticks) !== 1) throw new Error("Only the changed setting should tick");
const { edit, setEditSink } = await import("../game/world");
startBuildSounds();
setEditSink(async () => ({ ok: true, issues: [], charge: 0 }));
await edit({ op: "lineLimit", line: 1, kmh: 80 });
if (soundLog.join() !== "pop") throw new Error("An accepted line speed limit should pop once");
// docs/ui-windows.md, schedule window
setEditSink(async () => ({ ok: true, noop: true, issues: [], charge: 0 }));
await edit({ op: "stepDailyCount", line: 1, by: -1 });
if (soundLog.join() !== "pop") throw new Error("An unchanged daily count should be silent");
console.log("buildSound.test.ts: ok");
