// docs/ui-panels.md "Save update card": which lines the card of a save without `running` lists as stopped (no WASM).
// Run with: npm run test:ts --prefix trainworld/app src/workers/ranAtSave.test.ts

import { LINE_COL, LINE_INFO_STRIDE } from "./infoRows";
import { ranAtSave } from "./ranAtSave";

type Line = "running" | "broken" | "waiting"; // waiting: on blueprint track, so neither running nor broken
type Days = [day: number, fares: number, running: number][];

function check(version: "v0.4" | "v0.5", what: string, lines: Line[], days: Record<number, Days>, want: number[]) {
  const info = new Float64Array(lines.length * LINE_INFO_STRIDE);
  lines.forEach((l, id) => {
    const at = id * LINE_INFO_STRIDE;
    info[at + LINE_COL.id] = id;
    info[at + LINE_COL.built] = l === "running" ? 1 : 0;
    info[at + LINE_COL.broken] = l === "broken" ? 1 : 0;
  });
  // `load_changes` lists as stopped the lines that ran and don't run now
  const got = ranAtSave(info, new Map(Object.entries(days).map(([id, d]) => [Number(id), d])), version === "v0.4").filter((id) => lines[id] !== "running");
  if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${version}, ${what}: expected ${JSON.stringify(want)}, got ${JSON.stringify(got)}`);
}

// Line 0 runs throughout and sets the record's newest day (a Friday, 26).
const today: Days = [[26, 1, 1]];

check("v0.4", "a line that ran yesterday and is broken", ["running", "broken"], { 0: today, 1: [[25, 1, 1]] }, [1]);
check("v0.4", "a running line", ["running"], { 0: today }, []);
check("v0.4", "a line that never ran", ["running", "broken"], { 0: today }, []);
check("v0.4", "last ran 8 days before the newest day", ["running", "broken"], { 0: today, 1: [[18, 1, 1]] }, []);
check("v0.4", "weekend only, saved on a Friday", ["running", "broken"], { 0: today, 1: [[20, 1, 1], [21, 1, 1]] }, [1]);
check("v0.4", "running cost and no fares", ["running", "broken"], { 0: today, 1: [[26, 0, 1]] }, [1]);
check("v0.4", "waiting on blueprint track", ["running", "waiting"], { 0: today, 1: [[26, 1, 1]] }, [1]);
check("v0.4", "a line id past the last line", ["running", "broken", "waiting", "broken"], { 0: today, 2: today, 4: today }, [1, 3]);
check("v0.4", "an empty record", ["running", "broken", "waiting"], {}, [1]);

check("v0.5", "the newest day and the day before", ["running", "broken", "broken"], { 0: today, 1: [[26, 1, 1]], 2: [[25, 1, 1]] }, [1, 2]);
check("v0.5", "the third day back", ["running", "broken"], { 0: today, 1: [[24, 1, 1]] }, []);
check("v0.5", "a line id past the last line", ["running", "broken"], { 0: today, 1: today, 4: today }, []);
check("v0.5", "an empty record", ["running", "broken", "waiting"], {}, []);

console.log("ranAtSave.test.ts: all assertions passed");
