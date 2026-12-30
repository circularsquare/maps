// docs/ui-windows.md "Departures, timetable and chart", docs/track-and-service.md "Exact daily trains".
import "./bubbleTestEnv";
import "./clock";
import { afterMoves, movedTrip, pendingFor, pendingMoves, stepMove } from "./trainMove";
import { redo, setEditSink, undo } from "./world";

const shift = 13 * 3600;
const friday = 5 * 86400 - shift;
const train = { line: 5, run: 0, shift, at: friday + 86340, exact: true };
const departures: number[] = [];
setEditSink(async (op) => {
  if (op.op === "undo" || op.op === "redo") return { ok: true, issues: [], charge: 0 };
  if (op.op !== "moveTrain") throw new Error(op.op);
  departures.push(op.dep);
  return { ok: true, issues: [], charge: 0 };
});

const first = stepMove(train, 0, 60);
const second = stepMove(train, 60, 120);
const removeAt = afterMoves(train);
if (!await first || !await second || await removeAt !== friday + 60) throw new Error("Remove must wait for both steps on Friday");
if (departures.join() !== [train.at, friday].join()) throw new Error("A second step must move Friday midnight");

pendingMoves.value = [];
const drag = (to: number) => stepMove(train, 0, to, async (at) => {
  departures.push(at);
  return true;
});
const drop = drag(-15);
const again = drag(-30);
if (!await drop || !await again || departures.at(-1) !== train.at - 15) throw new Error("Second drag used a stale departure");
if (await afterMoves(train) !== train.at - 30) throw new Error("Remove must use the last drag before redraw");

pendingMoves.value = [];
const midnight = { ...train, at: friday + 86400 };
for (const [from, to, by] of [[train, midnight, 60], [midnight, train, -60]] as const) {
  await stepMove(from, 0, by);
  const p = pendingFor(from)!;
  if (movedTrip(p, [to], () => false) !== to) throw new Error("Lost the pick across midnight");
  if (movedTrip(p, [to], (at) => at >= midnight.at)) throw new Error("Picked a different day's list");
  pendingMoves.value = [];
}

const eight = { ...train, at: friday + 8 * 3600 };
const one = { ...eight, at: eight.at + 60 }, two = { ...eight, at: eight.at + 120 };
const redraw = (...trips: typeof eight[]) => movedTrip(pendingFor(eight)!, trips, () => false);
await stepMove(eight, 0, 60);
const next = stepMove(eight, 60, 120);
if (redraw(eight) !== eight || redraw(one) !== one) throw new Error("Lost the pick on the first redraw while the second step was out");
await next;
if (redraw(eight, one) !== one) throw new Error("Lost the first step before the second redraw");
if (redraw(two) !== two || redraw(eight, one, two) !== two) throw new Error("Missed the newest time on the second redraw");
pendingMoves.value = [];

await stepMove(train, 0, 60);
await undo();
if (await afterMoves(train) !== train.at) throw new Error("Remove used the undone time");
await stepMove(train, 0, 60);
if (departures.at(-1) !== train.at) throw new Error("Next step used the undone time");
await redo();
if (pendingFor(train)) throw new Error("Redo kept an old step");

const other = { ...train, at: friday + 3600 };
await Promise.all([stepMove(train, 0, 60), stepMove(train, 60, 120), stepMove(other, 0, 60)]);
if (await afterMoves(train) !== friday + 60 || await afterMoves(other) !== other.at + 60) throw new Error("A different train took over the queue");
console.log("trainMove.test.ts: ok");
