// T-7953: a double click on track picks past crossovers to the next junction (docs/ui-building.md "The Select tool").
// Run with: npx vite-node src/game/blueprintPick.test.ts
import "./bubbleTestEnv";
import "./clock"; // before world: the game modules import each other in a loop
import { world } from "./world";
import { runOf, typeFits } from "./blueprintPick";
import type { TrackEdge, WorldView } from "./types";

function same(got: number[], want: number[], msg: string) {
  const a = JSON.stringify([...got].sort((x, y) => x - y)), b = JSON.stringify(want);
  if (a !== b) throw new Error(`${msg}: got ${a}, want ${b}`);
}

const edge = (id: number, a: number, b: number, crossover = false): TrackEdge =>
  ({ id, a, b, tracks: crossover ? 1 : 2, built: true, crossover }) as TrackEdge;

// a top row (pieces 1-5) and a bottom row (11-13): a crossover between them (20), a scissors (21, 22)
// and a branch (9) off the top row
world.value = {
  nodes: new Map(),
  edges: [
    edge(1, 1, 2), edge(2, 2, 3), edge(3, 3, 4), edge(4, 4, 5), edge(5, 5, 6), edge(9, 5, 7),
    edge(11, 11, 12), edge(12, 12, 13), edge(13, 13, 14),
    edge(20, 2, 12, true), edge(21, 3, 13, true), edge(22, 12, 4, true),
  ],
} as unknown as WorldView;

same(runOf(1), [1, 2, 3, 4], "past a crossover and a scissors, stopping at the branch");
same(runOf(4), [1, 2, 3, 4], "the same from the branch end");
same(runOf(5), [5], "a branch still ends a run");
same(runOf(12), [11, 12, 13], "the other row");
same(runOf(21), [21], "a crossover is picked alone");

// T-8494, T-8607: some of a piece's tracks change to what the piece can hold beside the rest, or to what joins none of it
const some = (kind: "regular" | "hsr" | "tram" | "monorail") => ({ partly: true, kinds: new Set([kind]) });
if (!typeFits("hsr", some("regular"))) throw new Error("some ordinary tracks to high speed");
if (typeFits("tram", some("regular"))) throw new Error("some tracks to tram");
if (typeFits("hsr", some("tram"))) throw new Error("some tram tracks to high speed");
if (!typeFits("monorail", some("regular")) || !typeFits("maglev", some("tram")) || !typeFits("regular", some("monorail"))) throw new Error("some tracks to a type that joins none of the rest");
console.log("blueprintPick: ok");
