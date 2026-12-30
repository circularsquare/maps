// T-8330: docs/ui-map.md "Life at stations" covers every mode sharing the same arrival path.
import "./testLocation";
import { chime, dryMarimba, harborBell, mutedString } from "./buildVoices";

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
await import("../game/clock");
const { arrivalVoice } = await import("./stationSound");

for (const mode of Object.keys(arrivalVoice) as (keyof typeof arrivalVoice)[]) {
  const expected = mode === "bus" ? dryMarimba : mode === "cable" ? mutedString : mode === "ferry" ? harborBell : chime;
  if (arrivalVoice[mode] !== expected) throw new Error("Wrong arrival voice for " + mode);
}
console.log("stationSound.test.ts: ok");
