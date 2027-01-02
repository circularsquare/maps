// docs/demand-rules.md "Service and waits" M211: the extra stop seconds a line's stops are packed with.
// Run with: npm run test:ts --prefix trainworld/app src/workers/demandPack.test.ts
import "../game/testBrowser";
import type { Service } from "./demandClientCores";

const { packService } = await import("./demandPack");
const { PERIODS } = await import("../game/periods");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const rows = (row: number[]) => PERIODS.map(() => row);
/** A-B-C-D with its stops' seconds out and back (each in travel order) */
const pack = (out: number[], back: number[], normalDwellS: number | undefined, oneWay = false) => {
  const hop = rows([100, 100, 100]), km = [3, 3, 3];
  const line = { id: "1", stops: ["A", "B", "C", "D"], tph: PERIODS.map(() => 6), runCost: [], cars: 4, normalDwellS };
  return packService({
    fare: { base: 1, perKm: 0.1 }, stations: ["A", "B", "C", "D"].map((id, k) => ({ id, x: 3000 * k, y: 0 })),
    lines: [oneWay
      ? { ...line, hopS: [hop, []], dwellS: [rows(out), []], hopKm: [km, []], backRun: { stops: ["D", "C", "B", "A"], hopS: hop, dwellS: rows(back), hopKm: km } }
      : { ...line, hopS: [hop, hop], dwellS: [rows(out), rows(back)], hopKm: [km, km] }],
  } as unknown as Service).net;
};
const same = (a: ArrayLike<number> | undefined, row: number[], msg: string) => assert(JSON.stringify(Array.from(a ?? [])) === JSON.stringify(rows(row).flat()), msg);

// a 60 s type stopping 70 s at B on the way out, and 70.5 s at C on the way back
const out = [0, 70, 60, 0], back = [0, 70.5, 60, 0];
same(pack(out, back, 60).stayS, [0, 10, 0, 0, 0, 10.5, 0, 0], "each way's own stop, in travel order");
same(pack(out, back, 60, true).stayS, [0, 10, 0, 0, 0, 0, 0, 0, 0, 10.5, 0, 0, 0, 0, 0, 0], "a line whose way back has its own stops");
assert(!pack([0, 60, 30, 0], [0, 60 + 1e-9, 60, 0], 60).stayS, "normal and shorter stops, and float noise, send nothing");
assert(!pack(out, back, undefined).stayS, "nor do lines with no normal stop (buses, boats, cable cars)");
