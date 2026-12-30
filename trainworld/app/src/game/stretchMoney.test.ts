// docs/ui-map.md "Track display" (T-8338). Profit can wait for a burst of results, never for another save or day.
// Run with: npm run test:ts --prefix trainworld/app src/game/stretchMoney.test.ts
import "./testBrowser";
import type { DemandView } from "./demand";
const { DEMAND_DAYS } = await import("./days");
const { demandByDay } = await import("./demand");
const { profitDemand } = await import("./stretchMoney");

let now = 0, id = 0;
const timers = new Map<number, { at: number; run: () => void }>();
globalThis.setTimeout = (run: TimerHandler, delay = 0) => {
  timers.set(++id, { at: now + delay, run: run as () => void });
  return id;
};
globalThis.clearTimeout = key => { if (key !== undefined) timers.delete(key); };
function tick(ms: number) {
  now += ms;
  for (const [key, timer] of timers) if (timer.at <= now) {
    timers.delete(key);
    timer.run();
  }
}

let updates = 0;
profitDemand.subscribe(() => updates++);
function send(view: DemandView | null) {
  demandByDay.value = DEMAND_DAYS.map(() => ({ view, cities: new Map(), intercity: null }));
  return view;
}
function check(view: DemandView | null, count: number) {
  if (profitDemand.peek() !== view || updates !== count) throw new Error(`At ${now} ms expected update ${count}, got ${updates}`);
}
const weekday = () => ({ day: 0 } as DemandView);
updates = 0;
const first = send(weekday());
check(first, 1);
let latest = first;
for (let i = 0; i < 20; i++) {
  latest = send(weekday());
  tick(100);
}
tick(399);
check(first, 1);
tick(1);
check(latest, 2);

for (let i = 0; i < 30; i++) {
  latest = send(weekday());
  tick(100);
}
check(latest, 3);
const last = send(weekday());
tick(500);
check(last, 4);

send(weekday());
check(send(null), 5);
check(send(weekday()), 6);
send(weekday());
const saturday = send({ day: 1 } as DemandView);
check(saturday, 7);
tick(3000);
check(saturday, 7);
