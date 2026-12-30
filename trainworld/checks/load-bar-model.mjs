// The loading bars' model (app/src/game/loadBarCore.ts) and a whole solve's time left (game/loadLeft.ts, T-7916). T-6202:
// every wait's time left is worked out fresh each tick; T-4264 (Anita, 11-25): a bar on a guess never shows past half; on
// a measured share it runs from its place to the top, never back.
//   node --experimental-strip-types trainworld/checks/load-bar-model.mjs
import { barPlace, GUESS_TOP, BAR_TOP, leftOf, tickWait } from '../app/src/game/loadBarCore.ts';
import { dealt, leftAt, loadLeft, newTally, notePiece, notePlan, noteRests, partsOf, planOf, rememberSpeed, startSpeed } from '../app/src/game/loadLeft.ts';
import { editLeftOf } from '../app/src/game/editLeft.ts';

const results = [];
const report = (name, ok, detail = '') => { results.push(ok); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`); };

// T-4264: a measured share (the workers' units' time left, honest here) runs the bar from where the guess left it to the
// top in step with the clock; a measure that lapses (a unit past its expected time) holds the bar, never back
{
  const place = { best: 0 };
  for (let t = 0; t < 30; t++) barPlace(place, t / 40, false);
  const from = place.best, T = 300;
  let back = false, prev = from;
  for (let t = 30; t < T; t++) {
    const lapsed = t >= 150 && t < 170;
    const b = barPlace(place, lapsed ? 0.95 : t / T, !lapsed);
    if (b < prev - 1e-9) back = true;
    prev = b;
  }
  report('a measured bar: from the guess\'s place to near the top', from <= GUESS_TOP && prev >= 0.95 && prev <= BAR_TOP, `from ${(100 * from).toFixed(0)}% to ${(100 * prev).toFixed(1)}%`);
  report('a measured bar: never back, through a lapse', !back);
  // T-6202: the bar is the time gone over time gone plus left: once measured, with a guess that never ran ahead of it, it
  // shows exactly that on every tick, through a lapse (no figure for 20 s: the bar keeps its place)
  const w = { since: 0, best: 0 };
  for (let t = 1; t < 30; t++) tickWait(w, { now: t, left: T - t, measured: false });
  let off = 0;
  for (let t = 30; t < T; t++) {
    const lapsed = t >= 150 && t < 170;
    const r = tickWait(w, { now: t, left: lapsed ? null : T - t, measured: !lapsed });
    if (!lapsed) off = Math.max(off, Math.abs(r.shown - Math.min(BAR_TOP, t / T)));
  }
  report('a measured bar: gone / (gone + left) on every tick', off < 1e-9, `worst ${off.toExponential(1)}`);
}

// T-4264: the workers' units bound a solve's time left only at this solve's own pace: not on the passes' prior alone,
// not past a unit's expected time, not once only the stretch after the last unit is left
{
  const prior = { pace: [0.2, 1], tailMs: 5000, gapMs: 9000 };
  const part = (o) => ({ stage: 1, busy: true, done: [0, 0], of: [0, 10], unitMs: [0, 0], at: 0, left: [0, 90_000], blind: [0, 0], cur: 10_000, curSize: 0, sizeMs: [0, 0], ran: [0, 0], ranExp: [0, 0], ranN: [0, 0], viewLeft: [0, 0], viewBlind: [0, 0], curView: false, leftQ: [], ranQ: [], expQ: [], nQ: [], curQ: -1, ...o });
  const ran = { done: [0, 2], ran: [0, 24_000], ranExp: [0, 20_000], ranN: [0, 2] };
  const cases = [
    ['the prior alone', part({}), 2000, false],
    ['two units ended here', part(ran), 2000, true],
    ['the unit in hand past its time', part(ran), 30_000, false],
    ['only the stretch after the last unit', part({ ...ran, busy: false, cur: null, left: [0, 0], done: [0, 10] }), 2000, false],
  ];
  for (const [name, p, now, want] of cases) {
    const got = editLeftOf([p], now, prior);
    report(`units bound the time left: ${name} -> ${want}`, got !== null && got.bounded === want, JSON.stringify(got));
  }
}

{
  report('leftOf: the whole less the time gone', leftOf(100_000, 30_000) === 70_000);
  report('leftOf: spent, a fifth of the time gone', leftOf(100_000, 150_000) === 30_000);
}

// T-6202: `tickWait`: no figure keeps the bar where it is with no time; a guess fills to half at most; a measured share runs
// to the top, never back
{
  const w = { since: 0, best: 0 };
  const none = tickWait(w, { now: 1000, left: null, measured: false });
  report('no figure: the bar where it is, no time', none.shown === 0 && none.leftMs === null, JSON.stringify(none));
  const guess = tickWait(w, { now: 60_000, left: 40_000, measured: false });
  report('a guess: a share of 0.6 shows 0.5', guess.shown === GUESS_TOP && guess.leftMs === 40_000, JSON.stringify(guess));
  const kept = tickWait(w, { now: 61_000, left: null, measured: false });
  report('no figure after one: the bar keeps its place', kept.shown === GUESS_TOP && kept.leftMs === null);
  let back = false, prev = w.best, top = 0;
  for (let t = 62_000; t < 120_000; t += 1000) {
    // (the time left goes up by 20 s once, at 80 s: the bar keeps its place and spreads the rest)
    const r = tickWait(w, { now: t, left: (t < 80_000 ? 100_000 : 120_000) - t, measured: true });
    if (r.shown < prev - 1e-9) back = true;
    prev = r.shown; top = Math.max(top, r.shown);
  }
  report('measured: past half to near the top, never back through a rise', !back && top > 0.95 && top <= BAR_TOP, `top ${(100 * top).toFixed(1)}%`);
}

// T-7916: a whole solve's time left (game/loadLeft.ts) on two cities and their trips to each other, one period of the work
// on one worker: pieces of 6.9, 3.1, 13.8, 6.2 and 10 s at speed 1
{
  const sizes = { cities: new Map([['a', 10_000], ['b', 20_000]]), groups: [{ ms: 10_000, cities: ['a', 'b'] }], share: [1], zones: 2, stops: 10 };
  const near = (a, b) => Math.abs(a - b) < 1e-6, GAP = 500, guess = dealt(sizes, 1, () => 0);
  const ids = guess[0].pieces.map(({ c, id, ev, q }) => ({ c, id, ev, q })), size = [6900, 3100, 13_800, 6200, 10_000];
  const left = (t, now = 0, start = 1, to = 0, at = []) => loadLeft(sizes, t.plans[0] ? t.plans : guess, t, start, to, now, { at });
  report('time left: at the start, the guess', near(left(newTally()), 40_000 + GAP), String(left(newTally())));
  report('time left: the start speed scales it', near(left(newTally(), 0, 2), 80_000 + GAP));

  const sent = () => { const t = newTally(); notePlan(t, 0, planOf(ids, new Map([[0, 10_000]])), 0); return t; };
  const t = sent();
  report("time left: the piece in hand's time comes off", near(left(t, 2000), 38_000 + GAP));
  // (6.9 s guessed took 13.8: the 23.1 s of cities left at (13.8 + 0.2 x 30) / (6.9 + 0.2 x 30))
  notePiece(t, 0, ids[0], 0, 13_800, 13_800);
  report('time left: a finished piece moves the speed of its kind alone', near(left(t, 13_800), 23_100 * 19_800 / 12_900 + 10_000 + GAP), String(left(t, 13_800)));

  const less = newTally();
  notePlan(less, 0, planOf(ids.slice(0, 2), new Map()), 0);
  report("time left: a worker's plan replaces the guess", near(left(less), 10_000 + GAP), String(left(less)));

  const done = sent();
  let now = 0;
  ids.forEach((p, i) => notePiece(done, 0, p, 0, size[i], (now += size[i])));
  report('time left: the last piece done and its pass in, nothing', left(done, now, 1, 0, [now]) === 0);
  const next = left(done, now, 1, 1, [now]);
  noteRests(done, 0, 0, 0, [ids[2]]);
  const rests = left(done, now, 1, 1, [now]);
  // (known rests: the others run at their own time, no share of it guessed to rest)
  report('time left: a resting piece is zero', near(next, 40_000 * 0.77 + GAP) && near(rests, 26_200 + GAP), `${next} ${rests}`);
  const kept = sent();
  noteRests(kept, 0, 0, -1, ids.slice(0, 4));
  report('time left: pieces kept from an earlier solve never run', near(left(kept), 10_000 + GAP));

  const two = newTally();
  notePlan(two, 0, planOf([{ c: 0, id: 'a', ev: false, q: 0 }, { c: 1, id: 'b', ev: false, q: 0 }], new Map(), 0), 0);
  const part = (o) => loadLeft(sizes, two.plans, two, 1, 0, 0, o);
  report('time left: only the group ahead is waited for', near(part({ only: true }), 10_000 + GAP), String(part({ only: true })));
  report('time left: else its every pass, then the others', near(part({}), 10_000 * (1 + 0.77 + 0.57 + 0.46) + 4 * GAP + 20_000 + GAP), String(part({})));

  const store = new Map();
  globalThis.localStorage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) };
  report('speed: 1 with no load timed', startSpeed() === 1);
  const kinds = [];
  for (const x of [1.5, 0.1, 40]) {
    const r = sent();
    ids.forEach((p, i) => notePiece(r, 0, p, 0, x * size[i], 0));
    rememberSpeed(sizes, r);
    kinds.push(startSpeed());
  }
  report('speed: the last long load\'s, within 0.5 to 5', near(kinds[0], 1.5) && kinds[1] === 0.5 && kinds[2] === 5, kinds.join(' '));
}

// docs/ui-panels.md "Time left and bars" (T-8380)
{
  let seed = 8380;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const sizes = { cities: new Map([['a', 12000], ['b', 20000]]), groups: [{ ms: 5000, cities: ['a'] }, { ms: 7000, cities: ['b'] }], share: [0.6, 0.4] };
  let same = true;
  for (let i = 0; i < 32; i++) {
    const t = newTally(), pass = i % 4, to = Math.max(pass, Math.floor(random() * 4));
    const passes = { at: Array.from({ length: pass }, (_, k) => k * 1000), ahead: [500], only: random() < 0.5 };
    dealt(sizes, 3, () => Math.floor(random() * 3)).forEach(({ pieces, groups }, w) => {
      notePlan(t, w, planOf(pieces, groups, i % 2 ? 0 : null), 0);
      for (const p of pieces) {
        if (random() < 0.2) noteRests(t, p.c, p.q, pass - 1, [p]);
        else if (random() < 0.5) notePiece(t, w, p, pass, random() * 3000, random() * 3000);
      }
    });
    const parts = partsOf(sizes, t.plans, t, 1, to, passes);
    for (const now of [3000, 3100, 3499, 30000])
      same &&= leftAt(parts, now) === loadLeft(sizes, t.plans, t, 1, to, now, passes);
  }
  report('kept worker totals give the exact time left at later ticks', same);
}

console.log(results.every(Boolean) ? 'load-bar-model PASSED' : 'load-bar-model FAILED');
process.exit(results.every(Boolean) ? 0 : 1);
