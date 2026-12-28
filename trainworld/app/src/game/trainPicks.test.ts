// T-7984: the train types the line panel offers and names. Rule: docs/ui-inspectors.md "Schedule and trains".
// Run with: npx vite-node src/game/trainPicks.test.ts
import "./bubbleTestEnv";
import "./clock"; // before world: the game modules import each other in a loop
import en from "../i18n/messages/en.json";
import { setModeChecked } from "./modes";
import { setChannel } from "./trackBuild";
import { TRAIN_TYPES } from "./trackSpecs";
import { carsAs, picksFor, TRAIN_PICKS } from "./trainPicks";
import { pickable, type TrainType } from "./trainTypes";

function same(got: unknown, want: unknown, msg: string) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) throw new Error(`${msg}: got ${a}, want ${b}`);
}

const types = Object.keys(TRAIN_TYPES) as TrainType[];
same(Object.keys(TRAIN_PICKS).sort(), types.filter(pickable).sort(), "the buttons are the types a player can pick");

same(picksFor("train"), ["train", "highSpeed"], "published play");
setChannel("next");
same(picksFor("train"), ["metro", "train", "intercity", "highSpeed"], "the next rules");
setModeChecked("hsr", false);
same(picksFor("train"), ["metro", "train", "intercity"], "High speed unticked in the Modes window");
same(picksFor("highSpeed"), ["metro", "train", "intercity", "highSpeed"], "a line that is high speed already");

const metro = (carsSet: number, cars: number) => ({ type: "metro" as const, carsSet, cars });
same(carsAs(metro(0, 12), "highSpeed", 20), 20, "the most that fits, as High speed");
same(carsAs(metro(16, 12), "highSpeed", 20), 16, "16 cars asked for, as High speed");
same(carsAs(metro(0, 12), "metro", 20), 12, "the line itself");
same(carsAs(metro(0, 8), "highSpeed", 20), 8, "a shorter platform than its stations' own");

// a boat's row has no train line to name, and no player can have a cable line yet (T-7883), so it has no words
for (const type of types.filter((k) => k !== "train" && k !== "cabin" && !k.endsWith("Boat"))) {
  for (const key of ["lineInspector.sub", "lineInspector.brokenSub"] as const) same(en[key].includes(` ${type} {`), true, `${key} names ${type}`);
}
console.log("train picks: ok");
