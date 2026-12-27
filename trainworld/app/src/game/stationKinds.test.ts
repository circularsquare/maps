// T-7980: a station kind is a row of STATION_KINDS on one kind of track (docs/ui-building.md "Placing stations").
// Run with: npx vite-node src/game/stationKinds.test.ts

export {}; // a module, for the awaits

// before any game module: ui.ts reads the saved lengths as it loads
const saved = { v: 16, build: { platform: 1000, tramPlatform: 60, monorailPlatform: 200 } };
(globalThis as { localStorage?: unknown }).localStorage = { getItem: (k: string) => (k === "trainworld-ui" ? JSON.stringify(saved) : null), setItem() {}, removeItem() {} };
await import("./bubbleTestEnv");
await import("./clock"); // before world: the game modules import each other in a loop
const { STATION_KINDS, stationKindShown, setModeChecked } = await import("./modes");
const { setChannel } = await import("./trackBuild");
const { stepPlatform } = await import("./boarding");
const { buildPlatforms, STATION_KIND_IDS, TRACK_STATION_KINDS } = await import("./ui");

function same(got: unknown, want: unknown, msg: string) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) throw new Error(`${msg}: got ${a}, want ${b}`);
}

same(TRACK_STATION_KINDS.map((k) => buildPlatforms[k].peek()), [200, 60, 80, 120], "saved lengths, out of range back to the start");

const ranges = () => TRACK_STATION_KINDS.map((k) => {
  const track = STATION_KINDS[k].track!;
  return [stepPlatform(track, track.platform[0], -1), stepPlatform(track, track.platform[1], 1)];
});
same(STATION_KIND_IDS.filter(stationKindShown), ["rail", "tram", "bus", "port"], "kinds in published play");
same(ranges(), [[60, 400], [20, 80], [40, 120], [40, 200]], "ranges in published play");

setChannel("next");
same(STATION_KIND_IDS.filter(stationKindShown), ["rail", "tram", "bus", "port"], "kinds under the next rules");
setModeChecked("monorail", true);
same(STATION_KIND_IDS.filter(stationKindShown), ["rail", "tram", "monorail", "bus", "port"], "kinds with Monorail ticked");
setModeChecked("rubberTyred", true);
same(STATION_KIND_IDS.filter(stationKindShown), ["rail", "tram", "monorail", "rubberTyred", "bus", "port"], "kinds with Rubber-tired metro ticked too");
same(ranges(), [[60, 400], [20, 80], [40, 120], [40, 200]], "ranges under the next rules");
console.log("stationKinds: ok");
