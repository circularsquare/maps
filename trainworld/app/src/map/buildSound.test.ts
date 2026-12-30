// T-8224: docs/ui-map.md "Life at stations".
import "./testLocation";
import { TRAITS } from "../workers/editTraits";

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
await import("../game/clock");
const { soundOf, soundLog, startBuildSounds } = await import("./buildSound");

for (const op of Object.keys(TRAITS) as (keyof typeof TRAITS)[]) {
  if (soundOf[op] === undefined) throw new Error("Missing edit sound decision for " + op);
}
const { edit, setEditSink } = await import("../game/world");
startBuildSounds();
setEditSink(async () => ({ ok: true, issues: [], charge: 0 }));
await edit({ op: "lineLimit", line: 1, kmh: 80 });
if (soundLog.join() !== "pop") throw new Error("An accepted line speed limit should pop once");
// docs/ui-windows.md, schedule window
setEditSink(async () => ({ ok: true, noop: true, issues: [], charge: 0 }));
await edit({ op: "stepDailyCount", line: 1, run: 0, by: -1 });
if (soundLog.join() !== "pop") throw new Error("An unchanged daily count should be silent");
console.log("buildSound.test.ts: ok");
