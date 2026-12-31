// T-7980: a station kind is a row of STATION_KINDS on one kind of track (docs/ui-building.md "Placing stations").
// Run with: npx vite-node src/game/stationKinds.test.ts

export {}; // a module, for the awaits

// before any game module: ui.ts reads the saved lengths as it loads
let saved: Record<string, unknown> = { v: 16, build: { platform: 240, tramPlatform: 60, monorailPlatform: 200 } };
const stored: { build?: Record<string, unknown> } = {};
(globalThis as { localStorage?: unknown }).localStorage = {
  getItem: (k: string) => (k === "trainworld-ui" ? JSON.stringify(saved) : null),
  setItem: (k: string, v: string) => { if (k === "trainworld-ui") Object.assign(stored, JSON.parse(v)); },
  removeItem() {},
};
await import("./bubbleTestEnv");
await import("./clock"); // before world: the game modules import each other in a loop
const { STATION_KINDS, stationKindShown, setModeChecked } = await import("./modes");
const { stepPlatform } = await import("./boarding");
const { autoKind, buildPlatforms, platformRange, STATION_KIND_IDS, stationChoice, stationLength, stationPlatform, TRACK_STATION_KINDS } = await import("./ui");

function same(got: unknown, want: unknown, msg: string) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) throw new Error(`${msg}: got ${a}, want ${b}`);
}

same(TRACK_STATION_KINDS.map((k) => buildPlatforms[k].peek()), [240, 60, 80, 120, 200, 20], "saved lengths, out of range back to the start");
same(buildPlatforms.auto.peek(), 240, "with no saved Auto length, Auto starts at the train length");

const ranges = () => TRACK_STATION_KINDS.map((k) => {
  const track = STATION_KINDS[k].track!;
  return [stepPlatform(track, track.platform[0], -1), stepPlatform(track, track.platform[1], 1)];
});
same(STATION_KIND_IDS.filter(stationKindShown), ["rail", "tram", "bus", "port"], "kinds as the boxes start");
same(ranges(), [[60, 400], [20, 80], [40, 120], [40, 200], [40, 320], [20, 20]], "ranges");
setModeChecked("monorail", true);
same(STATION_KIND_IDS.filter(stationKindShown), ["rail", "tram", "monorail", "bus", "port"], "kinds with Monorail ticked");
setModeChecked("rubberTyred", true);
same(STATION_KIND_IDS.filter(stationKindShown), ["rail", "tram", "monorail", "rubberTyred", "bus", "port"], "kinds with Rubber-tired metro ticked too");
setModeChecked("maglev", true);
same(STATION_KIND_IDS.filter(stationKindShown), ["rail", "tram", "monorail", "rubberTyred", "maglev", "bus", "port"], "kinds with Maglev ticked too");

setModeChecked("cable", true);
same(STATION_KIND_IDS.filter(stationKindShown), ["rail", "tram", "monorail", "rubberTyred", "maglev", "cable", "bus", "port"], "kinds with Cable car ticked too");

// T-8164: Auto's length holds for every kind, clamped to each kind's range; picked kinds keep their own
stationChoice.value = "auto";
same(platformRange.peek().platform, [20, 400], "Auto stepper spans all kinds");
stationPlatform.peek().value = 300;
const autoAt = (len: number) => {
  stationPlatform.peek().value = len;
  return TRACK_STATION_KINDS.map((k) => {
    autoKind.value = k;
    return [stationLength.peek(), stationPlatform.peek().peek()];
  });
};
same(autoAt(300), [[300, 300], [80, 300], [120, 300], [200, 300], [300, 300], [20, 300]], "300 m on Auto clamps per kind while the setting stays 300");
same(autoAt(20), [[60, 20], [20, 20], [40, 20], [40, 20], [40, 20], [20, 20]], "20 m on Auto clamps to each kind's shortest");
for (const kind of [null, "bus", "port"] as const) {
  autoKind.value = kind;
  same(stationLength.peek(), 20, "Auto off track keeps one car even below the train minimum");
}
stationPlatform.peek().value = 300;

stationChoice.value = "tram";
same(platformRange.peek().platform, [20, 80], "picked kind stepper uses its own range");
same([stationPlatform.peek().peek(), stationLength.peek()], [60, 60], "picking tram restores its own length");
stationPlatform.peek().value = stepPlatform(platformRange.peek(), stationPlatform.peek().peek(), 1);
same([buildPlatforms.tram.peek(), buildPlatforms.auto.peek()], [80, 300], "stepping a picked kind leaves Auto's length alone");

same(
  {
    autoPlatform: stored.build?.autoPlatform,
    platform: stored.build?.platform,
    tramPlatform: stored.build?.tramPlatform,
    monorailPlatform: stored.build?.monorailPlatform,
    rubberPlatform: stored.build?.rubberPlatform,
    maglevPlatform: stored.build?.maglevPlatform,
    cablePlatform: stored.build?.cablePlatform,
  },
  { autoPlatform: 300, platform: 240, tramPlatform: 80, monorailPlatform: 80, rubberPlatform: 120, maglevPlatform: 200, cablePlatform: 20 },
  "stored settings hold autoPlatform and each kind's own length",
);

const reloadUi = async (tag: string, build: Record<string, unknown>) => {
  saved = { v: 16, build };
  const path = new URL(`./ui.ts?${tag}`, import.meta.url).href;
  return (await import(/* @vite-ignore */ path)) as typeof import("./ui");
};
const withAuto = await reloadUi("auto-good", { platform: 240, autoPlatform: 300 });
same(withAuto.buildPlatforms.auto.peek(), 300, "saved autoPlatform 300 is read back");
const withBadStep = await reloadUi("auto-bad-step", { platform: 240, autoPlatform: 310 });
same(withBadStep.buildPlatforms.auto.peek(), 240, "off-step autoPlatform 310 falls back to train length");
const withBadType = await reloadUi("auto-bad-type", { platform: 240, autoPlatform: "300" });
same(withBadType.buildPlatforms.auto.peek(), 240, "non-number autoPlatform falls back to train length");
console.log("stationKinds: ok");
