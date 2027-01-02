// T-7979: the track bar's types are rows of TRACK_TYPES (docs/ui-building.md "The track and station bars").
// Run with: npx vite-node src/game/trackKinds.test.ts
import "./bubbleTestEnv";
import "./clock"; // before world: the game modules import each other in a loop
import { setModeChecked, trackTypeShown } from "./modes";
import { modeTrack, runsOn, TRACK_SPECS, TRACK_TYPES } from "./trackKinds";
import { LINE_TYPE_OF, modeOfLineType } from "./trainTypes";
import { buildLevel, setTrackType } from "./ui";

function same(got: unknown, want: unknown, msg: string) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) throw new Error(`${msg}: got ${a}, want ${b}`);
}

const rows = Object.values(TRACK_TYPES);
same(rows.filter((r) => !Object.values(TRACK_SPECS).includes(r.kind)).map((r) => r.type), [], "rows with no kind in the simulation");
same(rows.map((r) => r.type).filter(trackTypeShown), [2, "hsr", "tram", "busway"], "types as the boxes start");
setModeChecked("monorail", true);
same(rows.map((r) => r.type).filter(trackTypeShown), [2, "hsr", "tram", "monorail", "busway"], "types with Monorail ticked");
setModeChecked("rubberTyred", true);
same(rows.map((r) => r.type).filter(trackTypeShown), [2, "hsr", "tram", "monorail", "rubberTyred", "busway"], "types with Rubber-tired metro ticked too");

setModeChecked("maglev", true);
same(rows.map((r) => r.type).filter(trackTypeShown), [2, "hsr", "tram", "monorail", "rubberTyred", "maglev", "busway"], "types with Maglev ticked too");

setModeChecked("cable", true);
same(rows.map((r) => r.type).filter(trackTypeShown), [2, "hsr", "tram", "monorail", "rubberTyred", "maglev", "cable", "busway"], "types with Cable car ticked too");

// the level a type moves is put back by the next type
buildLevel.value = -2;
const levels = [buildLevel.peek()];
for (const type of ["monorail", "tram", "monorail", 2] as const) {
  setTrackType(type);
  levels.push(buildLevel.peek());
}
same(levels, [-2, -2, 0, -2, -2], "-2, Monorail, Tram, Monorail, Regular");
setTrackType("cable");
same(buildLevel.peek(), 3, "cable starts at +3");
setTrackType(2);
same(buildLevel.peek(), -2, "regular level after cable");

// T-8495: docs/ui-building.md "Markers and clicks" and "Waypoints", track rules R109 and R26.
const rail = ["regular", "highSpeed"];
const expected = {
  train: rail, metro: rail, intercity: rail, highSpeed: rail,
  tram: [...rail, "streetTram", "tram"],
  monorail: ["monorail"], rubberTyred: ["rubberTyred"], maglev: ["maglev"], cabin: ["cable"],
};
for (const [type, allowed] of Object.entries(expected)) {
  const own = modeTrack(modeOfLineType(LINE_TYPE_OF[type as keyof typeof expected]));
  if (!own) throw new Error(`Missing track for ${type}`);
  same(Object.values(TRACK_SPECS).filter(at => runsOn(own, at)).map(at => at.name), allowed, type);
}
same(modeTrack("ferry"), undefined, "Ferries have no track");
console.log("trackKinds: ok");
