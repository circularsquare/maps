// The Lines tab's Type filter is kept by the kind's name; 0.5 kept its place (docs/ui-inspectors.md "The Lines tab").
// Run with: npx vite-node src/game/linesView.test.ts

export {}; // a module, for the awaits

// before any game module: linesView.ts reads the browser's choice as it loads
const kept = new Map([["trainworld-lines-view", JSON.stringify({ modes: [3, 4, "monorail", 7, "x"] })]]);
(globalThis as { localStorage?: unknown }).localStorage = { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v), removeItem() {} };
await import("./bubbleTestEnv");
await import("./clock"); // before world: the game modules import each other in a loop
const { linesView, typesOff } = await import("./linesView");

function same(got: unknown, want: unknown, msg: string) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) throw new Error(`${msg}: got ${a}, want ${b}`);
}

same(linesView.peek().types, ["bus", "ferry", "monorail"], "places read as kinds, unknown ones dropped");
const written = JSON.parse(kept.get("trainworld-lines-view")!);
same([written.types, written.modes], [["bus", "ferry", "monorail"], undefined], "kept by name, under types alone");
for (const train of ["train", 0]) same(typesOff({ modes: [train] }), ["metro", "train", "intercity"], `an older ${train} hid every train type`);
same(typesOff({ types: ["train", "x"] }), ["train"], "train alone stays train alone");
console.log("linesView: ok");
