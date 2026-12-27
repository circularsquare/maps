// T-7981: which modes the build controls offer (docs/ui-building.md "The Build tab").
// Run with: npx vite-node src/game/modes.test.ts
import "./bubbleTestEnv";
import "./clock"; // before world: the game modules import each other in a loop
import { MODES, modeShown, modesHeld, setModeChecked } from "./modes";
import { noteModesHeld } from "./modesHeld";
import { setChannel } from "./trackBuild";
import type { WorldView } from "./types";
import { setTrackType, trackType } from "./ui";
import { setEditSink, undo, world } from "./world";

function same(got: unknown, want: unknown, msg: string) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) throw new Error(`${msg}: got ${a}, want ${b}`);
}
const shown = () => MODES.map((m) => m.id).filter(modeShown);

setModeChecked("tram", false);
setModeChecked("ferry", false);
same(shown(), ["train", "hsr", "tram", "bus", "ferry"], "published play ignores the boxes");

setChannel("next");
same(shown(), ["train", "hsr", "bus"], "an unticked mode hides");
modesHeld.value = new Set(["tram"]);
same(shown(), ["train", "hsr", "tram", "bus"], "shown again when the game has some");
setModeChecked("monorail", true);
same(modeShown("monorail"), true, "Monorail ticked");
setModeChecked("monorail", false);
modesHeld.value = new Set(["tram", "monorail"]);
same(modeShown("monorail"), true, "Monorail shown while the game has some");
modesHeld.value = new Set(["tram"]);

setTrackType(2);
setModeChecked("hsr", false);
same(trackType.value, 2, "High speed off with Regular picked");
setModeChecked("hsr", true);
setTrackType("hsr");
setModeChecked("hsr", false);
same(trackType.value, 2, "High speed off with High speed picked");
const game = (trams: number) => ({ edges: [], lineStats: { "1": { tram: true, type: "tram" } }, save: { stations: [], lines: trams ? [{ id: "1", stops: [] }] : [] } }) as unknown as WorldView;
world.value = game(0);
noteModesHeld(); // the Modes window opening after the last tram is deleted
setModeChecked("tram", false);
same(modeShown("tram"), false, "unticked after the last tram is deleted");
setEditSink(async () => {
  world.value = game(1);
  return { ok: true, issues: [], charge: 0 };
});
await undo();
same(modeShown("tram"), true, "offered again once an undo brings the tram back");
console.log("modes: ok");
