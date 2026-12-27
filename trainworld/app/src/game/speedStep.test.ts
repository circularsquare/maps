// docs/ui-building.md "The track and station bars": the target speed's steps past the list (T-8048).
// Run with: npx vite-node src/game/speedStep.test.ts
export {}; // a module, for the awaits

await import("./testBrowser"); // before ui.ts, which reads the saved settings as it loads
const { DESIGN_GUARD, FLYOVER_MAX, nextSpeed } = await import("./ui");

function same(got: unknown, want: unknown, msg: string) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) throw new Error(`${msg}: got ${a}, want ${b}`);
}

const walk = (from: number, dir: number, n: number) => {
  const out: number[] = [];
  for (let v = from; out.length < n;) out.push((v = nextSpeed(v, dir, DESIGN_GUARD)!));
  return out;
};
const both = (v: number) => [nextSpeed(v, 1, DESIGN_GUARD), nextSpeed(v, -1, DESIGN_GUARD)];

same(walk(250, 1, 5), [320, 400, 500, 600, 700], "up");
same(walk(600, -1, 5), [500, 400, 320, 250, 200], "down");
same([both(350), both(450)], [[400, 320], [500, 400]], "from a typed speed");
same([nextSpeed(FLYOVER_MAX, 1, FLYOVER_MAX) ?? null, nextSpeed(FLYOVER_MAX, -1, FLYOVER_MAX)], [null, 250], "the flyover's end");
