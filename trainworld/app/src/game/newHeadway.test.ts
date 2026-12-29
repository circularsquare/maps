// docs/track-and-service.md "Trains and lines": defaults for new lines belong to the mode.
import { cleanNewHeadways, NEW_HEADWAY_KINDS } from "../workers/saveFile";
import { applyModeDefault, headwaysFor } from "./newLine";
import { HEADWAY_KEYS, headwayKind } from "./trainTypes";

function assert(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

const keys = Object.values(HEADWAY_KEYS);
assert(new Set(keys).size === keys.length, "each transit mode needs a separate key");
const h = [15, 30, 180];
const old = { rail: h, tram: h, fast: h, bus: h, ferry: h };
const saved = cleanNewHeadways(old);
assert(Object.keys(saved).length === 5 && Object.keys(old).every(k => String(saved[k as keyof typeof old]) === String(h)), "old defaults");
assert(headwayKind("metro") === "rail" && headwayKind("intercity") === "rail" && headwayKind("highSpeed") === "fast", "train picks and high speed");
for (const key of NEW_HEADWAY_KINDS) {
  const set = cleanNewHeadways({ [key]: h });
  assert(String(headwaysFor(key, set)) === String(h), key);
}
for (const [from, to] of [["cabin", "train"], ["train", "cabin"]] as const) {
  const set = { [headwayKind(from)]: h };
  assert(headwaysFor(headwayKind(to), set) === null, from + " leaked into " + to);
}

const defaults = { rail: [300, 600, 900], fast: [600, 900, 1200], cable: h };
function change(was: keyof typeof defaults | null, now: keyof typeof defaults | "tram", had: number[], counts = [0, 0, 0]) {
  const calls: string[] = [];
  applyModeDefault({
    line_row_trains: () => Uint32Array.from(counts),
    set_line_row_headways_with_edit: (_, values) => { calls.push("with edit " + values); return 0; },
    join_edit: on => calls.push("join " + on),
    set_line_row_trains: (_, values) => { calls.push("counts " + values); return 0; },
  }, 1, defaults, 3, was, now, Uint32Array.from(had));
  return calls.join("/");
}

assert(change(null, "rail", h) === "with edit 300,600,900", "deleted last cable station, train first");
assert(change(null, "cable", defaults.rail) === "with edit 15,30,180", "empty copy or older save");
assert(change(null, "cable", [0, 0, 0]) === "with edit 15,30,180", "empty copy on zero headways");
assert(change(null, "tram", [0, 0, 0]) === "", "keep Headway at the first stop without a default");
assert(change(null, "tram", h) === "join true/counts 0,0,0", "first stop without a default");
assert(change(null, "rail", [60, 90, 180]) === "" && change(null, "rail", [], [1, 0, 0]) === "", "manual schedule");
assert(change("rail", "fast", []) === "", "a stopped train line stays stopped");
assert(change("rail", "fast", defaults.rail) === "with edit 600,900,1200", "preserve the crossover offer");
console.log("newHeadway.test: ok");
