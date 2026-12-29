// T-7984: the train types the line panel offers and names. Rule: docs/ui-inspectors.md "Schedule and trains".
// Run with: npx vite-node src/game/trainPicks.test.ts
import "./bubbleTestEnv";
import "./clock"; // before world: the game modules import each other in a loop
import IntlMessageFormat from "intl-messageformat";
import en from "../i18n/messages/en.json";
import { setModeChecked } from "./modes";
import { TRAIN_TYPES } from "./trackSpecs";
import { carsAs, picksFor, TRAIN_PICKS } from "./trainPicks";
import { pickable, type TrainType } from "./trainTypes";

function same(got: unknown, want: unknown, msg: string) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) throw new Error(`${msg}: got ${a}, want ${b}`);
}

const types = Object.keys(TRAIN_TYPES) as TrainType[];
same(Object.keys(TRAIN_PICKS).sort(), types.filter(pickable).sort(), "the buttons are the types a player can pick");

same(picksFor("train"), ["metro", "train", "intercity", "highSpeed"], "with every mode as it starts");
setModeChecked("hsr", false);
same(picksFor("train"), ["metro", "train", "intercity"], "High speed unticked in the Modes window");
same(picksFor("highSpeed"), ["metro", "train", "intercity", "highSpeed"], "a line that is high speed already");

const metro = (carsSet: number, cars: number) => ({ type: "metro" as const, carsSet, cars });
same(carsAs(metro(0, 12), "highSpeed", 20), 20, "the most that fits, as High speed");
same(carsAs(metro(16, 12), "highSpeed", 20), 16, "16 cars asked for, as High speed");
same(carsAs(metro(0, 12), "metro", 20), 12, "the line itself");
same(carsAs(metro(0, 8), "highSpeed", 20), 8, "a shorter platform than its stations' own");

// a boat's row has no train line to name, and no player can have a cable line yet (T-7883), so it has no words
for (const type of types.filter((k) => k !== "train" && !k.endsWith("Boat"))) {
  for (const key of ["lineInspector.sub", "lineInspector.brokenSub"] as const) same(en[key].includes(` ${type} {`), true, `${key} names ${type}`);
}
for (const vehicle of ["train", "tram"]) {
  const plural = vehicle + "s";
  const capital = vehicle === "tram" ? "Trams" : "Trains";
  const check = (key: keyof typeof en, expected: string, count = 2) =>
    same(new IntlMessageFormat(en[key], "en").format({ vehicle, count, wait: "2.5 min", station: "Park", time: "8:15", lines: count === 1 ? "Red" : "Red and Blue" }), expected, `${key} for ${vehicle}`);
  check("exactStops.anyTip", `${capital} use any platform here`);
  check("schedulePanel.exactTip", `Move, add and remove single ${plural}`);
  check("schedulePanel.dailyTrains", `Daily ${plural}`);
  check("schedulePanel.dailyTrainsTip", `${capital} each way per day`);
  check("schedulePanel.dailyFleet", `No ${plural} needed`, 0);
  check("schedulePanel.dailyFleet", `1 ${vehicle} needed`, 1);
  check("schedulePanel.dailyFleet", `2 ${plural} needed`);
  check("schedulePanel.addTrain", `Add ${vehicle}`);
  check("schedulePanel.removeTrain", `Remove ${vehicle}`);
  check("schedulePanel.leaveExactAsk", `Your moved, added and removed ${plural} will be lost.`);
  check("schedulePanel.dropTrainChanges", `Drop ${vehicle} changes`);
  check("schedulePanel.waitEven", `2.5 min if the ${plural} were evenly spaced`);
  check("endWhy.noTerminal", `${capital} turn on one platform. Build a terminal to use both.`);
  check("endWhy.noRoom", `No room to fit a crossover, so ${plural} turn back on one platform.`);
  check("endWhy.set", `${capital} turn on one platform. Click A in Edit stops to use both.`);
  check("upgrades.terminalMissingCrossover", `A crossover is missing, so ${plural} turn back on one platform.`);
  check("trainMove.autoSpace", `Space ${plural} evenly with other lines`);
  check("trainMove.autoSpaceTip", `Moves this line's ${plural} to minimize the longest rider wait time. Manually adjusted ${plural} don't move.`);
  check("trainMove.autoSpaceAllFixed", `All ${plural} on this line were manually adjusted, so none were moved.`);
  check("trainMove.autoSpaceEven", `${capital} on this line are already spaced as evenly as they can be.`);
  check("trainMove.autoSpaceNoTrains", `This line has no ${plural} running.`);
  check("trainMove.autoSpacePacked", `${capital} on this line are too close together to move.`);
  check("trainMove.reset", `Reset 1 moved ${vehicle}`, 1);
  check("trainMove.reset", `Reset 2 moved ${plural}`);
  check("trainMove.arrives", `Its ${vehicle} only gets to Park at 8:15, so it can't leave earlier`);
  check("trainMove.leaves", `Its ${vehicle} has to leave Park again at 8:15`);
  check("trainMove.circle", `${capital} on a circle never stand at an end, so one can't move alone`);
  check("trainMove.timed", `Red is timed with this ${vehicle} and moves with it`, 1);
  check("trainMove.timed", `Red and Blue are timed with this ${vehicle} and move with it`);
}
console.log("train picks: ok");
