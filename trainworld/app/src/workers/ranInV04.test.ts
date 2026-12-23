// docs/ui-panels.md "Save update card": which lines a v0.4 save's card lists as stopped (no WASM).
// Run with: npm run test:ts --prefix trainworld/app src/workers/ranInV04.test.ts

import { LINE_COL, LINE_INFO_STRIDE } from "./infoRows";
import { ranInV04 } from "./ranInV04";

type Line = "running" | "broken" | "waiting"; // waiting: on blueprint track, so neither running nor broken
type Days = [day: number, fares: number, running: number][];

function check(what: string, lines: Line[], days: Record<number, Days>, want: number[]) {
  const info = new Float64Array(lines.length * LINE_INFO_STRIDE);
  lines.forEach((l, id) => {
    const at = id * LINE_INFO_STRIDE;
    info[at + LINE_COL.id] = id;
    info[at + LINE_COL.running] = l === "running" ? 1 : 0;
    info[at + LINE_COL.broken] = l === "broken" ? 1 : 0;
  });
  // `load_changes` lists as stopped the lines that ran and don't run now
  const got = ranInV04(info, new Map(Object.entries(days).map(([id, d]) => [Number(id), d]))).filter((id) => lines[id] !== "running");
  if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${what}: expected ${JSON.stringify(want)}, got ${JSON.stringify(got)}`);
}

// Line 0 runs throughout and sets the record's newest day (a Friday, 26).
const today: Days = [[26, 1, 1]];

check("a line that ran yesterday and is broken", ["running", "broken"], { 0: today, 1: [[25, 1, 1]] }, [1]);
check("a running line", ["running"], { 0: today }, []);
check("a line that never ran", ["running", "broken"], { 0: today }, []);
check("last ran 8 days before the newest day", ["running", "broken"], { 0: today, 1: [[18, 1, 1]] }, []);
check("weekend only, saved on a Friday", ["running", "broken"], { 0: today, 1: [[20, 1, 1], [21, 1, 1]] }, [1]);
check("running cost and no fares", ["running", "broken"], { 0: today, 1: [[26, 0, 1]] }, [1]);
check("waiting on blueprint track", ["running", "waiting"], { 0: today, 1: [[26, 1, 1]] }, [1]);
check("a line id past the last line", ["running", "broken", "waiting", "broken"], { 0: today, 2: today, 4: today }, [1, 3]);
check("an empty record", ["running", "broken", "waiting"], {}, [1]);

console.log("ranInV04.test.ts: all assertions passed");
