// docs/ui-panels.md "Status and busy tags" (T-8327).
// Run with: npm run test:ts --prefix trainworld/app src/game/tripsWait.test.ts
import { addTrips, stepTrips, type TripsWait } from "./tripsWait";

function assert(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

// 12-29 recording, ms since opening. The second solve started before the first final
// was drawn and outlasted the recording. Give both the first one's duration.
const pans = [
  119501, 122572, 126322, 184031, 190287, 193760, 195763, 204011, 208510, 209516, 210250, 213759,
  216988, 241092, 248736, 251607, 259142, 269494, 277061, 308347, 314309, 331165, 336057, 337273,
  337753, 339101, 399498, 400253, 401022, 410288, 425116, 430506, 437923, 475083, 477250, 487230,
  499940, 501006, 502050, 504514, 528253, 528975, 530522, 531232, 532225, 533484, 534738, 535248,
  537481, 539765, 540225, 543726, 546977, 547254, 547980, 548481, 549793, 566434, 575501, 576241,
  585150, 606225, 608773, 620464, 626315, 635249, 639534, 643378, 656496, 724161, 727751, 730289,
  733109, 735261, 737493, 738604, 740761, 743782, 762362, 770745, 779039, 784510, 785841, 791344,
  800052, 822670, 826274, 831732, 832011, 834256, 836990, 839244, 846902, 877927, 885550, 935999,
  940749, 941761, 942235, 945006, 961559, 974748, 975989, 978772,
];
const edits = [350100, 361500, 410300, 481100, 497800, 955700];
const start = 171600, next = 623300, final = 625500;
function replay(events: number[]) {
  let wait: TripsWait | null = null;
  const drops: number[] = [];
  const samples: number[] = [];
  const clock = new Set([start, next, final, ...edits]);
  for (let now = start; now <= 982200; now += 250) clock.add(now);
  for (const now of [...new Set([...clock, ...events])].sort((a, b) => a - b)) {
    if (now < start) continue;
    const first = now < next;
    const sentAt = first ? start : next;
    const queued = now >= (first ? edits[0] : edits[5]);
    const measured = now >= sentAt + 30000;
    const left = final - start - (now - sentAt);
    if (edits.includes(now)) addTrips(wait);
    const result: ReturnType<typeof stepTrips> = stepTrips(wait, {
      now, sentAt, left, followOn: queued ? final - start : 0, measured, data: 0,
    });
    const { shown, leftMs } = result.progress;
    const expected = left + (queued ? final - start : 0);
    assert(leftMs === expected, "count one queued solve at " + now);
    const share = (now - start) / (now - start + expected);
    const prev = wait?.best ?? 0;
    if (shown < prev) drops.push(now);
    assert(shown === Math.max(queued && !wait?.queued ? 0 : prev, Math.min(measured && !queued ? 0.99 : 0.5, share)), "fill at " + now);
    if (clock.has(now)) samples.push(shown);
    wait = result.wait;
  }
  assert(drops.join() === "350100,955700", "drops only when a new wait joins");
  return samples.join();
}
assert(replay(pans) === replay([]), "moving the map does not change progress");

const tick = { now: 9000, sentAt: 0, left: 1000, measured: true, followOn: 0, data: 0 };
const running = stepTrips(null, tick);
assert(stepTrips(running.wait, { ...tick, sentAt: tick.now, left: 22000 }).progress.shown === 0.9, "an unexpected follow-on keeps the fill");
const full = stepTrips(null, { ...tick, now: 100000, left: 500 });
const late = stepTrips(full.wait, { ...tick, now: 100500, sentAt: 100400, left: 22000, measured: false });
assert(late.progress.shown === full.progress.shown && late.progress.leftMs === 22000, "a follow-on first seen after dispatch holds the top and shows its time");
const longer = stepTrips(late.wait, { ...tick, now: 101000, sentAt: 100400, left: 40000 });
assert(longer.progress.shown === late.progress.shown, "a revised estimate cannot step back");
assert(stepTrips(null, { ...tick, sentAt: tick.now }).progress.shown === 0, "a calculation after idle starts empty");
addTrips(running.wait);
const unknown = stepTrips(running.wait, { ...tick, followOn: 10000, left: null });
assert(unknown.progress.shown === 0.9, "keep the fill until the estimate arrives");
const known = stepTrips(unknown.wait, { ...tick, followOn: 10000, data: 1000 });
assert(known.progress.shown === 9000 / 21000, "reposition once including city data");
assert(stepTrips(null, { ...tick, measured: false }).progress.shown === 0.5, "a guess stops at half");
