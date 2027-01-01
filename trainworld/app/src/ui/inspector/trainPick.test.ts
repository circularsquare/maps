// docs/ui-windows.md "Departures, timetable and chart": which departure a picked train is.
// Run with: npx vite-node src/ui/inspector/trainPick.test.ts
import { pickedOf, type TrainAt } from "./trainPick";

const H = 3600, DAY = 86400, GAP = 13 * 60;
/** A circle line's night trains, both ways at the same times, `moved` seconds off their places in the pattern. */
const night = (from: number, moved = 0): Required<Omit<TrainAt, "share">>[] =>
  Array.from({ length: 8 }, (_, i) => from + i * GAP).flatMap((at) => [0, 1].map((run) => ({ line: 43, run, at, dep: at + moved })));

function picks(what: string, p: TrainAt, trains: readonly TrainAt[], want: TrainAt | null) {
  const got = pickedOf(p, trains);
  if (got !== want) throw new Error(`${what}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
}

const trains = night(3 * H), own = trains.find((t) => t.run === 1 && t.at === 3 * H + 4 * GAP)!;
// the map's departures are single precision from the hour's start, so a little off the timetable's
const onMap = { line: 43, run: 1, dep: own.dep + 0.00004 };
picks("picked on the map", { ...onMap, at: own.at }, trains, own);
picks("before the pattern departure is known", onMap, trains, own);
picks("picked in a station's timetable", { line: 43, run: 1, dep: own.dep, at: own.at }, trains, own);

const late = night(3 * H, 400), lateOwn = late.find((t) => t.run === 1 && t.at === own.at)!;
picks("moved over half the gap since it left", { ...onMap, at: own.at }, late, lateOwn);

const past = night(DAY - 2 * GAP), after = past.find((t) => t.run === 0 && t.at === DAY + GAP)!;
picks("after midnight", { line: 43, run: 0, dep: after.dep, at: after.at }, past, after);

picks("another line's train", { line: 7, run: 1, dep: own.dep, at: own.at }, trains, null);
picks("a train out of the table", { line: 43, run: 1, dep: own.dep - DAY, at: own.at - DAY }, trains, null);
console.log("trainPick.test.ts: ok");
