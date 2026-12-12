// The loading bars' model (app/src/game/loadBarCore.ts). T-6202: every wait's time left is worked out fresh each tick, by
// a solve's passes once the first is in, else a guess; T-4264 (Anita, 11-25): a bar on a guess never shows past half; on
// a measured share it runs from its place to the top, never back.
//   node --experimental-strip-types trainworld/checks/load-bar-model.mjs
import { barPlace, GUESS_TOP, BAR_TOP, leftOf, passesLeft, loadPace, rememberPace, FIRST_PACE, LATER_GUESS, tickWait } from '../app/src/game/loadBarCore.ts';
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
  // T-4211: with a prior lateRate, a dear first late unit does not spike the remaining late work (both hand and rest blend with prior),
  // and a slightly high lateRate does not pile its excess into the last round
  const lateBase = { left: [0, 0], cur: null, curLate: true, curSize: 5, sizeMs: [0, 1000], blind: [0, 60], blindLate: [0, 60], sizedLate: [0, 6], sizeMsLate: [0, 2200] };
  const lateEarly = editLeftOf([part(lateBase)], 0, { ...prior, tailMs: 1500, lateRate: 1.1 });
  report('late blend: dear first late unit stays near prior', lateEarly !== null && lateEarly.ms < 75_000 && lateEarly.ms > 65_000, JSON.stringify(lateEarly));
  const lateEnd = editLeftOf([part({ ...lateBase, curSize: 3, blind: [0, 16], blindLate: [0, 16], sizedLate: [0, 51], sizeMsLate: [0, 950] })], 0, { ...prior, tailMs: 1500, lateRate: 1.1 });
  report('late blend: last round follows measured late rate, not leftover budget', lateEnd !== null && lateEnd.ms < 19_000 && lateEnd.ms > 15_000, JSON.stringify(lateEnd));
}

// T-6202: `leftOf` and `passesLeft`, on the T-6191 run's card (sent at 19 s, passes in at 76, 119 and 154 s; the card goes
// at the third, round 2; a browser with no load timed)
{
  report('leftOf: the whole less the time gone', leftOf(100_000, 30_000) === 70_000);
  report('leftOf: spent, a fifth of the time gone', leftOf(100_000, 150_000) === 30_000);
  const run = (published, roundAt) => ({ start: 19_000, roundAt, published });
  const at = [76_000, 119_000, 154_000];
  report('passes: none before the first', passesLeft(run(-1, undefined), 2, LATER_GUESS, 50_000) === null);
  const first = passesLeft(run(0, at.slice(0, 1)), 2, LATER_GUESS, 76_000);
  report('passes: the first in, two to go at its time x later', Math.abs(first - 68_400) < 1e-6, String(first));
  const second = passesLeft(run(1, at.slice(0, 2)), 2, LATER_GUESS, 119_000);
  report('passes: the second in, one to go at its own time', second === 43_000, String(second));
  const spent = passesLeft(run(1, at.slice(0, 2)), 2, LATER_GUESS, 179_000);
  report('passes: one running over, a fifth of the time since the last', spent === 12_000, String(spent));
  report('passes: the round waited for in, nothing left', passesLeft(run(2, at), 2, LATER_GUESS, 160_000) === 0);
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

// T-6202: her New York card with the T-6191 run's timings, ticked every 0.1 s as the game does (pick 0, network 9 s, packs
// open over 10 s, solve sent at 19 s, passes at 76, 119, 154 s; no load timed here: pace FIRST_PACE, later LATER_GUESS;
// the model 78.5 s at pace 1). From the network to the card, the time left rises only in the tick a pass lands, and the
// bar passes half only after the first.
{
  const model = 78_500 * FIRST_PACE, at = [76_000, 119_000, 154_000], w = { since: 0, best: 0 };
  let prevLeft = null, prevShown = 0, badRise = null, earlyHalf = null, back = false, at76 = null, at119 = null;
  for (let t = 9000; t < 154_000; t += 100) {
    const published = at.filter((x) => x <= t).length - 1;
    const data = Math.max(0, 19_000 - t);
    const passes = t >= 19_000 ? passesLeft({ start: 19_000, roundAt: at.slice(0, published + 1), published }, 2, LATER_GUESS, t) : null;
    const left = data + (passes ?? (t >= 19_000 ? leftOf(model, t - 19_000) : model));
    const r = tickWait(w, { now: t, left, measured: passes !== null });
    const landed = at.some((x) => x > t - 100 && x <= t);
    if (prevLeft !== null && r.leftMs > prevLeft + 1e-6 && !landed) badRise ??= t;
    if (r.shown > GUESS_TOP + 1e-9 && passes === null) earlyHalf ??= t;
    if (r.shown < prevShown - 1e-9) back = true;
    if (t === 76_000) at76 = r; if (t === 119_000) at119 = r;
    prevLeft = r.leftMs; prevShown = r.shown;
  }
  report('NY card: the time left rises only as a pass lands', badRise === null, badRise === null ? '' : `rose at ${badRise} ms`);
  report('NY card: past half only once the first pass is in', earlyHalf === null, earlyHalf === null ? '' : `at ${earlyHalf} ms`);
  report('NY card: never back', !back);
  report('NY card: at the first pass, 68 s left, end 144 s', Math.round(at76.leftMs / 1000) === 68, `${(at76.leftMs / 1000).toFixed(1)} s, ${(100 * at76.shown).toFixed(0)}%`);
  report('NY card: at the second, 43 s left', at119.leftMs === 43_000, `${(at119.leftMs / 1000).toFixed(1)} s, ${(100 * at119.shown).toFixed(0)}%`);
}

// the pace (T-6184): none timed reads FIRST_PACE and LATER_GUESS, and the old key's pace (a solve of 1 from a short load) is not read
{
  const store = new Map([['anitabuilder-load-pace', JSON.stringify({ data: 1, game: 1, solve: 1 })]]);
  globalThis.localStorage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) };
  report('no pace timed: FIRST_PACE and LATER_GUESS, the old key ignored', loadPace().solve === FIRST_PACE && FIRST_PACE === 1.6 && loadPace().later === 0.6, JSON.stringify(loadPace()));
  rememberPace({ solve: 1.2, later: 0.5, lateRate: 0 });
  report('a timed pace is read back from the -v2 key', loadPace().solve === 1.2 && loadPace().later === 0.5 && store.has('anitabuilder-load-pace-v2'));
}

console.log(results.every(Boolean) ? 'load-bar-model PASSED' : 'load-bar-model FAILED');
process.exit(results.every(Boolean) ? 0 : 1);
