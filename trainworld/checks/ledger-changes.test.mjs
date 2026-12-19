// Run from maps: node trainworld/checks/ledger-changes.test.mjs
// Keyed money ledger changes (T-7129): over 3 game years of writes, folds, the 48-hour cap, a charge moved to an
// earlier day and hour, a reload, an unsettle trim, and optional MoneyBody keys coming and going, the page's ledgers
// rebuilt from each post's changes equal the store's (values and key order), and each non-reload post carries only
// the entries its writes touched.
import assert from 'node:assert/strict';
import { loadApp } from './lib.mjs';

const {
  DAYS_KEPT,
  HISTORY_COLS,
  LEDGER_HOURS,
  applyLedgerChanges,
  clearLedgers,
  dayEntry,
  entryIn,
  foldLedger,
  hourEntry,
  ledgerDays,
  ledgerHours,
  ledgerRegions,
  loadLedgers,
  monthIndex,
  regionEntries,
  replaceLedgers,
  snapshotLedgers,
  takeLedgerChanges,
  weekdayOf,
  weeksSpanned,
  withLedgers,
  diffValue,
  applyPatch,
} = await loadApp(`
  export {
    LEDGER_HOURS, applyLedgerChanges, clearLedgers, dayEntry, entryIn, hourEntry,
    ledgerDays, ledgerHours, ledgerRegions, loadLedgers, regionEntries, replaceLedgers,
    snapshotLedgers, takeLedgerChanges, withLedgers,
  } from '@app/src/workers/ledgerStore.ts';
  export { DAYS_KEPT, HISTORY_COLS, foldLedger, monthIndex, weeksSpanned } from '@app/src/workers/ledgerFold.ts';
  export { weekdayOf } from '@app/src/game/days.ts';
  export { diffValue, applyPatch } from '@app/src/workers/valuePatch.ts';
`);

const day = (d, fares) => ({ day: d, fares, running: 1, trains: 0, build: 0, rides: 10 });
const hour = (h, fares) => ({ hour: h, fares, running: 0, trains: 0, build: 0 });

function assertSame(page, label) {
  const snap = snapshotLedgers();
  assert.deepEqual(page, snap, `${label}: deepEqual`);
  assert.equal(JSON.stringify(page), JSON.stringify(snap), `${label}: JSON key order`);
}

// 1. Fresh game + first post drains marks whole
clearLedgers();
let ch = takeLedgerChanges(true);
assert.ok(ch && 'whole' in ch, 'first post is whole');
let page = structuredClone(ch.whole);
assertSame(page, 'initial');
assert.equal(takeLedgerChanges(false), null, 'no writes -> null changes');
page = applyLedgerChanges(page, null);
assertSame(page, 'null changes');

// 2. Over 3 game years (1,100 days) of writes to several regions, with folds and 48-hour cap
let lastHour = 0;
let foldsSeen = 0;
let capDropsSeen = 0;
let steadyFoldSteps = 0;

for (let d = 1; d <= 1100; d++) {
  // Write 2 hours every day (and 6 hours on day 1-15 so the 48-hour cap triggers early and often)
  const hoursThisDay = d <= 15 ? 6 : 2;
  for (let s = 0; s < hoursThisDay; s++) {
    const h = (d - 1) * 24 + s * 4;
    lastHour = h;
    const touched = new Set(['nyc']);
    const nd = dayEntry(d);
    const nh = hourEntry(h);
    nd.fares += 1.25;
    nd.running += 0.5;
    nh.fares += 1.25;
    nh.running += 0.5;

    for (const r of regionEntries('nyc', d, h)) { r.fares += 1; r.running += 0.4; }
    if (d % 2 === 0) {
      touched.add('bos');
      for (const r of regionEntries('bos', d, h)) { r.fares += 0.2; r.running += 0.08; }
    }
    if (d % 5 === 0 && s === 0) {
      touched.add('phl');
      for (const r of regionEntries('phl', d, h)) { r.fares += 0.05; r.running += 0.02; }
    }
    if (d % 30 === 0 && s === 0) {
      touched.add('');
      for (const r of regionEntries('', d, h)) { r.build += 10; }
    }

    ch = takeLedgerChanges(false);
    assert.ok(ch && !('whole' in ch), `day ${d} h ${h}: incremental post`);
    const sentRegions = Object.keys(ch.regions ?? {});
    for (const z of sentRegions) assert.ok(touched.has(z), `day ${d}: unexpected region ${z}`);
    assert.equal(sentRegions.length, touched.size, `day ${d}: every touched region sent`);

    // Hour list: at most 1 written hour and 1 cap-dropped hour
    assert.ok((ch.hours?.put?.length ?? 0) <= 1, `day ${d}: at most 1 net hour put`);
    assert.ok((ch.hours?.drop?.length ?? 0) <= 1, `day ${d}: at most 1 net hour drop`);
    if (ch.hours?.drop?.length) capDropsSeen++;

    // Day list: on steady-state days (week-folding 125..625 or month-folding >640), at most today + 1 grown bucket and 1 removed day
    const steady = (d > 125 && d < 625) || d > 640;
    if (ch.days?.drop?.length) {
      foldsSeen++;
      if (steady) {
        if (d > 640) steadyFoldSteps++;
        assert.ok((ch.days.put?.length ?? 0) <= 2, `day ${d}: steady fold puts <= 2`);
        assert.ok(ch.days.drop.length <= 1, `day ${d}: steady fold drops <= 1`);
      }
    } else if (steady) {
      assert.ok((ch.days?.put?.length ?? 0) <= 1, `day ${d}: non-fold puts <= 1`);
    }

    page = applyLedgerChanges(page, structuredClone(ch));
    // Check every step around week-fold onset, month-fold onset, cap onset, and periodically across all 3 years
    if (d <= 20 || (d >= 120 && d <= 140) || (d >= 625 && d <= 650) || d % 50 === 0 || d === 1100) {
      assertSame(page, `day ${d} h ${h}`);
    }
  }
}
assert.ok(foldsSeen > 400, `expected >400 daily folds over 3 years, got ${foldsSeen}`);
assert.ok(steadyFoldSteps > 400, `expected >400 steady fold steps, got ${steadyFoldSteps}`);
assert.ok(capDropsSeen > 1000, `expected >1000 hour cap drops, got ${capDropsSeen}`);
assert.equal(ledgerHours().length, LEDGER_HOURS, 'net hours capped at LEDGER_HOURS');
assert.equal(ledgerRegions().get('nyc').hours.length, LEDGER_HOURS, 'region hours capped at LEDGER_HOURS');

// 3. Charge moved to an earlier day and hour (like chargeShares), plus an hour older than the 48-hour cap
const earlierDay = 1090, earlierHour = lastHour - 12, ancientHour = lastHour - 200;
for (const x of regionEntries('', earlierDay, earlierHour)) x.build -= 5;
for (const x of regionEntries('nyc', earlierDay, earlierHour)) x.build += 3;
for (const x of regionEntries('bos', earlierDay, ancientHour)) x.build += 2;
ch = takeLedgerChanges(false);
assert.ok(ch && !('whole' in ch), 'chargeShares move is incremental');
assert.deepEqual(Object.keys(ch.regions ?? {}).sort(), ['', 'bos', 'nyc']);
assert.equal(ch.days, undefined, 'chargeShares touched no net days');
assert.equal(ch.hours, undefined, 'chargeShares touched no net hours');
page = applyLedgerChanges(page, structuredClone(ch));
assertSame(page, 'after chargeShares move');

// 4. Reload (loadLedgers with duplicate days and old days that fold on load)
const saved = {
  ledger: [
    ...Array.from({ length: 700 }, (_, i) => day(i + 1, 10 + (i % 5))),
    day(700, 3), // duplicate day, merged by loadLedgers
  ],
  hours: Array.from({ length: 48 }, (_, i) => hour(700 * 24 - 47 + i, 1)),
  regions: {
    nyc: { ledger: Array.from({ length: 700 }, (_, i) => day(i + 1, 6)), hours: [hour(700 * 24, 0.5)] },
    '': { ledger: [day(700, 2)], hours: [] },
  },
};
loadLedgers(saved, 700);
ch = takeLedgerChanges(false);
assert.ok(ch && 'whole' in ch, 'loadLedgers sends whole');
page = applyLedgerChanges(page, structuredClone(ch));
assertSame(page, 'after loadLedgers');

// Incremental write right after reload
dayEntry(701).fares += 4;
ch = takeLedgerChanges(false);
assert.ok(ch && !('whole' in ch), 'post after load is incremental');
page = applyLedgerChanges(page, structuredClone(ch));
assertSame(page, 'incremental after load');

// 5. Unsettle trim (unmarked entryIn on local lists + replaceLedgers)
const trimDay = 699, trimHour = 699 * 24;
const keepDays = ledgerDays().filter((d) => d.day <= trimDay).map((d) => ({ ...d }));
const keepHours = ledgerHours().filter((h) => h.hour <= trimHour).map((h) => ({ ...h }));
entryIn(keepDays, (d) => d.day, trimDay, () => day(trimDay, 0)).build += 7;
entryIn(keepHours, (h) => h.hour, trimHour, () => hour(trimHour, 0), LEDGER_HOURS).build += 7;
const nextRegions = new Map();
for (const [k, r] of ledgerRegions()) {
  nextRegions.set(k, {
    days: r.days.filter((d) => d.day <= trimDay).map((d) => ({ ...d })),
    hours: r.hours.filter((h) => h.hour <= trimHour).map((h) => ({ ...h })),
  });
}
replaceLedgers(keepDays, keepHours, nextRegions);
ch = takeLedgerChanges(false);
assert.ok(ch && 'whole' in ch, 'replaceLedgers sends whole');
page = applyLedgerChanges(page, structuredClone(ch));
assertSame(page, 'after replaceLedgers');

// 6. withLedgers + applyPatch when optional MoneyBody keys appear and disappear (p.keys path)
const body1 = { cash: 100, dayShift: 0, mode: 'normal', game: 1 };
let heldBody = structuredClone(body1);
let clientMoney = withLedgers(body1, page);

const body2 = { cash: 101, dayShift: 0, mode: 'normal', guide: { done: 1 }, game: 1 };
dayEntry(699).fares += 1;
let patch = diffValue(heldBody, body2);
heldBody = structuredClone(body2);
ch = takeLedgerChanges(false);
let rebuilt = withLedgers(patch ? applyPatch(clientMoney, patch) : clientMoney, applyLedgerChanges(clientMoney, structuredClone(ch)));
let checkMoney = withLedgers(body2, snapshotLedgers());
assert.equal(JSON.stringify(rebuilt), JSON.stringify(checkMoney), 'optional key added matches checkMoney');
clientMoney = rebuilt;

const body3 = { cash: 102, dayShift: 0, mode: 'normal', game: 1 };
patch = diffValue(heldBody, body3);
heldBody = structuredClone(body3);
ch = takeLedgerChanges(false);
rebuilt = withLedgers(patch ? applyPatch(clientMoney, patch) : clientMoney, applyLedgerChanges(clientMoney, structuredClone(ch)));
checkMoney = withLedgers(body3, snapshotLedgers());
assert.equal(JSON.stringify(rebuilt), JSON.stringify(checkMoney), 'optional key removed matches checkMoney');

// 7. Week-and-month folding invariants (T-7136): every folded entry lies in one Monday week and one month while
// spanning <= HISTORY_COLS weeks (and one month after), and per-week / per-month sums equal the unfolded days.
const FIELDS = ['fares', 'running', 'upkeep', 'loan', 'trains', 'build', 'rides', 'points'];
const weekStart = (d) => d - weekdayOf(d);
function sumBy(list, keyOf) {
  const out = new Map();
  for (const e of list) {
    const k = keyOf(e.day);
    let acc = out.get(k);
    if (!acc) out.set(k, (acc = Object.fromEntries(FIELDS.map((f) => [f, 0]))));
    for (const f of FIELDS) acc[f] += e[f] ?? 0;
  }
  return out;
}
function assertMapsClose(a, b, label) {
  assert.deepEqual([...a.keys()].sort((x, y) => x - y), [...b.keys()].sort((x, y) => x - y), `${label}: keys`);
  for (const [k, av] of a) {
    const bv = b.get(k);
    for (const f of FIELDS) assert.ok(Math.abs(av[f] - bv[f]) < 1e-9, `${label} key ${k} ${f}: ${av[f]} vs ${bv[f]}`);
  }
}

function assertListsClose(a, b, label) {
  assert.equal(a.length, b.length, `${label}: length`);
  for (let i = 0; i < a.length; i++) {
    assert.equal(a[i].day, b[i].day, `${label}[${i}]: day`);
    for (const f of FIELDS) assert.ok(Math.abs((a[i][f] ?? 0) - (b[i][f] ?? 0)) < 1e-9, `${label}[${i}] ${f}: ${a[i][f]} vs ${b[i][f]}`);
  }
}

const fullDays = [];
const incFolded = [];
const checkpoints = new Set([120, 150, 365, 629, 630, 631, 730, 1100]);
for (let d = 1; d <= 1100; d++) {
  const e = {
    day: d,
    fares: 10 + (d % 17) * 0.13,
    running: 4 + (d % 11) * 0.07,
    upkeep: 1.3,
    loan: d % 7 === 0 ? 3.1 : 0,
    trains: d % 40 === 0 ? 12.2 : 0,
    build: d % 23 === 0 ? 5.7 : 0,
    rides: 100 + (d % 29) * 0.3,
    points: 20 + (d % 13) * 0.1,
  };
  fullDays.push(e);
  incFolded.push({ ...e });
  foldLedger(incFolded, d);

  if (!checkpoints.has(d)) continue;
  const oneShot = fullDays.map((x) => ({ ...x }));
  foldLedger(oneShot, d);
  assertListsClose(incFolded, oneShot, `day ${d}: incremental fold matches one-shot fold`);

  const cut = d - DAYS_KEPT;
  const recent = incFolded.filter((x) => x.day >= cut);
  assert.ok(recent.length <= DAYS_KEPT + 1, `day ${d}: at most DAYS_KEPT+1 single days (${recent.length})`);
  const folded = incFolded.filter((x) => x.day < cut);
  const byMonth = weeksSpanned(incFolded[0].day, incFolded[incFolded.length - 1].day) > HISTORY_COLS;

  if (!byMonth) {
    // Every folded entry covers a contiguous run of days within one Monday week and one calendar month
    for (let i = 0; i < folded.length; i++) {
      const start = folded[i].day;
      const end = (i + 1 < folded.length ? folded[i + 1].day : cut) - 1;
      for (let x = start; x <= end; x++) {
        assert.equal(weekStart(x), weekStart(start), `day ${d}: folded entry ${start}..${end} spans weeks at ${x}`);
        assert.equal(monthIndex(x), monthIndex(start), `day ${d}: folded entry ${start}..${end} spans months at ${x}`);
      }
      if (i > 0) {
        const prev = folded[i - 1].day;
        assert.ok(
          weekStart(prev) !== weekStart(start) || monthIndex(prev) !== monthIndex(start),
          `day ${d}: adjacent folded entries ${prev}, ${start} share a (week, month) bucket`,
        );
      }
    }
    assertMapsClose(sumBy(incFolded, weekStart), sumBy(fullDays, weekStart), `day ${d} week sums`);
  } else {
    for (let i = 1; i < folded.length; i++) {
      assert.notEqual(monthIndex(folded[i - 1].day), monthIndex(folded[i].day), `day ${d}: adjacent folded months`);
    }
  }
  assertMapsClose(sumBy(incFolded, monthIndex), sumBy(fullDays, monthIndex), `day ${d} month sums`);
}
// Quiet region (days 1..10, folded at day 365): last entry stays, week & month sums match
const quietRaw = fullDays.slice(0, 10).map((x) => ({ ...x }));
const quietFolded = quietRaw.map((x) => ({ ...x }));
foldLedger(quietFolded, 365);
assert.equal(quietFolded[quietFolded.length - 1].day, 10, 'quiet region keeps its last day');
assertMapsClose(sumBy(quietFolded, weekStart), sumBy(quietRaw, weekStart), 'quiet region week sums');
assertMapsClose(sumBy(quietFolded, monthIndex), sumBy(quietRaw, monthIndex), 'quiet region month sums');

console.log(`ledger-changes: PASS (1100 days, ${foldsSeen} folds, ${capDropsSeen} cap drops, chargeShares, reload, unsettle, p.keys, week/month fold)`);
