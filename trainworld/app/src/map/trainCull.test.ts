// docs/architecture.md "App, map and basemap" - drawing and picking share boxes across network edits.
import { lineBlocks } from "./trainCull";

const geometry = {
  samples: Float32Array.of(0, 0, 10, 0),
  lineTable: Float32Array.of(0, 2, 10, 10, 0, 0, 0, 0),
  sampleBend: Float32Array.of(1, 0),
  bends: Float32Array.of(0, 4, 0),
};
for (const [key, index, value] of [
  ["samples", 0, -5], ["lineTable", 1, 1], ["sampleBend", 0, 0], ["bends", 1, 8],
] as const) {
  const before = lineBlocks(geometry);
  if (lineBlocks({ ...geometry }) !== before) throw new Error("unchanged geometry rebuilt");
  const changed = { ...geometry, [key]: geometry[key].slice() };
  changed[key][index] = value;
  const after = lineBlocks(changed);
  const fresh = lineBlocks({ ...changed, samples: changed.samples.slice() });
  if (after === before || JSON.stringify(after) !== JSON.stringify(fresh)) throw new Error("stale blocks after replacing " + key);
}
