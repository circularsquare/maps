// T-5495 Slice 1: exhaustive Node unit test for the typed clock-worker message class table
// (`app/src/workers/clockFollowUpOrder.ts`), checking protocol coverage, class invariants,
// runtime bypass guards, `goesAheadRule` over every `EditOp`, and the split-out `stationName` cap.
//   node trainworld/checks/t5495-clock-msg-table.mjs

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { loadApp } from './lib.mjs';

const {
  CLOCK_MSG_CLASS,
  EPOCH_OVERDUE_S,
  clockMsgClass,
  dropSupersededKept,
  goesAheadRule,
  holdCapped,
  holdLimitMs,
  isPreview,
  jumpsAhead,
  passesFollowUp,
  waitsFollowUp,
  waitsGroundBeforeQueue,
  TRAITS,
} = await loadApp(`
  export {
    CLOCK_MSG_CLASS,
    EPOCH_OVERDUE_S,
    clockMsgClass,
    dropSupersededKept,
    goesAheadRule,
    holdCapped,
    holdLimitMs,
    isPreview,
    jumpsAhead,
    passesFollowUp,
    waitsFollowUp,
    waitsGroundBeforeQueue,
  } from '@app/src/workers/clockFollowUpOrder.ts';
  export { TRAITS } from '@app/src/workers/editTraits.ts';
`);

const VALID_CLASSES = new Set(['preQueue', 'pass', 'preview', 'edit', 'wait', 'flush']);

// Parse every ToClock["kind"] and query q.what directly from the protocol sources (no hand-kept second list).
const protoEdits = readFileSync(new URL('../app/src/workers/protocolEdits.ts', import.meta.url), 'utf8');
const protoWorked = readFileSync(new URL('../app/src/workers/protocolWorked.ts', import.meta.url), 'utf8');
const workerSrc = readFileSync(new URL('../app/src/workers/clock.worker.ts', import.meta.url), 'utf8');

const toClockIdx = protoEdits.indexOf('export type ToClock =');
assert.ok(toClockIdx >= 0, 'ToClock union not found in protocolEdits.ts');
const toClockSrc = protoEdits.slice(toClockIdx);

const protocolKinds = new Set();
for (const m of toClockSrc.matchAll(/\bkind:\s*"([^"]+)"/g)) {
  // Ignore the `kind: 0 | 1 | 2 | 3` field inside `rebuildQuote` (not a string literal anyway)
  protocolKinds.add(m[1]);
}
if (/\|\s*DemandFeed\b/.test(toClockSrc)) {
  const dfMatch = protoWorked.match(/export interface DemandFeed\s*\{[\s\S]*?\bkind:\s*"([^"]+)"/);
  assert.ok(dfMatch, 'DemandFeed kind not found in protocolWorked.ts');
  protocolKinds.add(dfMatch[1]);
}

const queryStart = toClockSrc.indexOf('kind: "query"');
assert.ok(queryStart >= 0, 'query variant not found in ToClock');
const queryWhats = [...new Set([...toClockSrc.slice(queryStart).matchAll(/\bwhat:\s*"([^"]+)"/g)].map((m) => m[1]))];
assert.ok(queryWhats.length > 20, `expected >20 query variants, found ${queryWhats.length}`);

// 1. Exact 1-to-1 coverage of ToClock["kind"] in CLOCK_MSG_CLASS (and T-5494 removed kinds absent).
const tableKinds = new Set(Object.keys(CLOCK_MSG_CLASS));
assert.deepEqual([...tableKinds].sort(), [...protocolKinds].sort(), 'CLOCK_MSG_CLASS keys must match ToClock["kind"] 1-to-1');
for (const removed of ['income', 'regionShares', 'points', 'star']) {
  assert.ok(!tableKinds.has(removed), `T-5494 removed kind "${removed}" must not be in CLOCK_MSG_CLASS`);
}

// Helper to build a representative message for any kind (and optional query `what` / edit `op`).
const sampleMsg = (kind, extra = {}) => {
  if (kind === 'query') return { kind: 'query', seq: 1, q: { what: extra.what ?? 'today' } };
  if (kind === 'edit') return { kind: 'edit', seq: 1, op: { op: extra.op ?? 'addTrack' }, ...('game' in extra ? { game: extra.game } : {}) };
  if (kind === 'stationName') return { kind: 'stationName', ticket: 1, name: 'Central', game: extra.game ?? 7 };
  if (kind === 'epoch') return { kind: 'epoch', epoch: extra.epoch ?? 36000 };
  return { kind };
};

// 2. Every ToClock kind and every query.q.what satisfies the class and mutual-exclusivity invariants.
const checkInvariants = (msg, label) => {
  const cls = clockMsgClass(msg);
  assert.ok(VALID_CLASSES.has(cls), `${label}: invalid class ${cls}`);
  const jump = jumpsAhead(msg);
  const pass = passesFollowUp(msg);
  const wait = waitsFollowUp(msg);
  const edit = cls === 'edit';

  assert.equal(jump, cls === 'preview', `${label}: jumpsAhead === (class === "preview")`);
  assert.equal(pass, cls === 'pass', `${label}: passesFollowUp === (class === "pass")`);
  assert.equal(wait, cls === 'wait', `${label}: waitsFollowUp === (class === "wait")`);

  const active = [jump, pass, wait, edit].filter(Boolean).length;
  assert.ok(active <= 1, `${label}: at most one admission predicate may be true (got ${active})`);

  if (isPreview(msg)) {
    assert.equal(cls, 'preview', `${label}: preview messages must have class "preview"`);
    assert.equal(wait, false, `${label}: preview messages never wait`);
    assert.equal(pass, false, `${label}: preview messages never pass`);
  }
  if (cls === 'preQueue') {
    assert.equal(jump || pass || wait || edit, false, `${label}: preQueue never matches queued predicates`);
    assert.equal(holdCapped(msg), false, `${label}: preQueue is never hold-capped`);
  }
};

for (const kind of protocolKinds) {
  if (kind === 'query') {
    for (const what of queryWhats) {
      const msg = sampleMsg('query', { what });
      checkInvariants(msg, `query:${what}`);
      const isRemoval = what === 'removal' || what === 'removalSpans';
      assert.equal(clockMsgClass(msg), isRemoval ? 'preview' : 'wait', `query:${what} class`);
      assert.equal(
        waitsGroundBeforeQueue(msg),
        what === 'blueprintQuote' || what === 'lineCost',
        `query:${what} waitsGroundBeforeQueue`,
      );
    }
  } else {
    const msg = sampleMsg(kind);
    checkInvariants(msg, kind);
    assert.equal(waitsGroundBeforeQueue(msg), false, `${kind}: only blueprintQuote/lineCost wait for ground`);
  }
}

// 3. Runtime queue-bypass guards (`epoch`, `leave`) and `+7200` (`EPOCH_OVERDUE_S`) flushing.
assert.equal(EPOCH_OVERDUE_S, 7200);
const baseEpoch = 36000;
const epochNext = sampleMsg('epoch', { epoch: baseEpoch + 3600 });
const epochAlmost = sampleMsg('epoch', { epoch: baseEpoch + 7199 });
const epochOverdue = sampleMsg('epoch', { epoch: baseEpoch + 7200 });
const epochFar = sampleMsg('epoch', { epoch: baseEpoch + 10800 });
const epochRewind = sampleMsg('epoch', { epoch: baseEpoch - 3600 });

assert.equal(clockMsgClass(epochNext), 'wait');
assert.equal(clockMsgClass(epochNext, { parked: false }), 'wait');
assert.equal(clockMsgClass(epochNext, { epoch: Number.NaN }), 'wait');
assert.equal(clockMsgClass(epochNext, { epoch: baseEpoch }), 'wait');
assert.equal(clockMsgClass(epochAlmost, { epoch: baseEpoch }), 'wait');
assert.equal(clockMsgClass(epochRewind, { epoch: baseEpoch }), 'wait');
assert.equal(clockMsgClass(epochOverdue, { epoch: baseEpoch }), 'flush');
assert.equal(clockMsgClass(epochFar, { epoch: baseEpoch }), 'flush');
assert.equal(clockMsgClass(epochNext, { parked: true, epoch: baseEpoch }), 'preQueue');
assert.equal(clockMsgClass(epochOverdue, { parked: true, epoch: baseEpoch }), 'preQueue');
assert.equal(waitsFollowUp(epochNext, { epoch: baseEpoch }), true);
assert.equal(waitsFollowUp(epochAlmost, { epoch: baseEpoch }), true);
assert.equal(waitsFollowUp(epochRewind, { epoch: baseEpoch }), true);
assert.equal(waitsFollowUp(epochOverdue, { epoch: baseEpoch }), false);
assert.equal(waitsFollowUp(epochFar, { epoch: baseEpoch }), false);

// 3a. Kept `E+3600` followed by overdue flush `E+7200` drops `E+3600` so replay never rewinds `cs.epoch`.
{
  let csEpoch = baseEpoch;
  let kept = [];
  const ridersMsg = sampleMsg('riders');
  const queryMsg = sampleMsg('query', { what: 'today' });

  // Follow-up waiting: riders, E+3600, and query are all kept in order.
  assert.equal(waitsFollowUp(ridersMsg, { epoch: csEpoch }), true);
  kept.push({ m: ridersMsg, game: 1 });
  assert.equal(waitsFollowUp(epochNext, { epoch: csEpoch }), true);
  kept.push({ m: epochNext, game: 1 });
  assert.equal(waitsFollowUp(queryMsg, { epoch: csEpoch }), true);
  kept.push({ m: queryMsg, game: 1 });

  // Non-epoch flush leaves kept `epoch` intact.
  assert.deepEqual(
    dropSupersededKept(kept, sampleMsg('flush')).map((k) => k.m.kind),
    ['riders', 'epoch', 'query'],
  );

  // Overdue E+7200 flushes: drops kept E+3600 while preserving riders and query in order.
  assert.equal(waitsFollowUp(epochOverdue, { epoch: csEpoch }), false);
  assert.equal(clockMsgClass(epochOverdue, { epoch: csEpoch }), 'flush');
  kept = dropSupersededKept(kept, epochOverdue);
  assert.deepEqual(kept.map((k) => k.m.kind), ['riders', 'query']);

  // E+7200 runs and advances csEpoch; replaying remaining kept messages never rewinds csEpoch.
  csEpoch = epochOverdue.epoch;
  for (const k of kept) {
    if (k.m.kind === 'epoch' && k.m.epoch !== csEpoch) csEpoch = k.m.epoch;
  }
  assert.equal(csEpoch, baseEpoch + 7200, 'kept E+3600 must not replay and rewind cs.epoch');
}

// 3b. `holdLimitMs` bounds follow-up hold by half a game hour (>= 250 ms) at high clock rates.
assert.equal(holdLimitMs(0, 5000), 5000, 'paused uses maxMs');
assert.equal(holdLimitMs(-1, 5000), 5000, 'negative rate uses maxMs');
assert.equal(holdLimitMs(Number.NaN, 5000), 5000, 'NaN rate uses maxMs');
assert.equal(holdLimitMs(60, 5000), 5000, '1x (60 game s/s) capped at maxMs');
assert.equal(holdLimitMs(240, 5000), 5000, '4x (240 game s/s) capped at maxMs');
assert.equal(holdLimitMs(960, 5000), 1875, '16x (960 game s/s) bounded to half a game hour');
assert.equal(holdLimitMs(6000, 5000), 300, '100x slider (6000 game s/s) bounded to 300 ms');
assert.equal(holdLimitMs(100000, 5000), 250, 'extreme rate floored at 250 ms');
assert.equal(holdLimitMs(960, 1000), 1000, 'respects smaller maxMs');
assert.equal(holdLimitMs(100000, 100), 100, 'never exceeds maxMs even below 250 ms');

const leaveMsg = sampleMsg('leave');
assert.equal(clockMsgClass(leaveMsg), 'flush');
assert.equal(clockMsgClass(leaveMsg, { parked: false, initWaitingLeave: false }), 'flush');
assert.equal(clockMsgClass(leaveMsg, { parked: true }), 'preQueue');
assert.equal(clockMsgClass(leaveMsg, { initWaitingLeave: true }), 'preQueue');

// 4. Split-out `stationName` cap (`holdCapped`): true ONLY for `edit`, false for `stationName` and all others.
for (const kind of protocolKinds) {
  assert.equal(holdCapped(sampleMsg(kind)), kind === 'edit', `${kind}: holdCapped`);
}
assert.equal(clockMsgClass(sampleMsg('edit')), 'edit');
assert.equal(clockMsgClass(sampleMsg('stationName')), 'edit');
assert.equal(holdCapped(sampleMsg('edit')), true, 'edit is capped by HOLD_MS');
assert.equal(holdCapped(sampleMsg('stationName')), false, 'stationName is intentionally uncapped by HOLD_MS');

// 5. `goesAheadRule` across every EditOp in TRAITS, stationName, and every other ToClock kind.
const baseEnv = { net: true, hasPostedNet: true, hasShift: false, game: 7, isService: () => false };

// stationName
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 7 }), baseEnv), true);
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 7 }), { ...baseEnv, isService: () => true }), true);
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 8 }), baseEnv), false);
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 7 }), { ...baseEnv, net: false }), false);
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 7 }), { ...baseEnv, hasPostedNet: false }), false);
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 7 }), { ...baseEnv, hasShift: true }), false);

// Every EditOp in TRAITS
const opNames = Object.keys(TRAITS);
assert.ok(opNames.length > 30, `expected >30 EditOp entries in TRAITS, found ${opNames.length}`);
for (const op of opNames) {
  const ownState = !!TRAITS[op].ownState;
  const msgSame = sampleMsg('edit', { op, game: 7 });
  const msgUndef = sampleMsg('edit', { op });
  const msgWrong = sampleMsg('edit', { op, game: 8 });

  assert.equal(goesAheadRule(msgSame, baseEnv), !ownState, `edit:${op} (same game, non-service)`);
  assert.equal(goesAheadRule(msgUndef, baseEnv), !ownState, `edit:${op} (no game stamp, non-service)`);
  assert.equal(goesAheadRule(msgWrong, baseEnv), false, `edit:${op} (wrong game)`);
  assert.equal(goesAheadRule(msgSame, { ...baseEnv, isService: () => true }), false, `edit:${op} (service)`);
  assert.equal(goesAheadRule(msgSame, { ...baseEnv, net: false }), false, `edit:${op} (!net)`);
  assert.equal(goesAheadRule(msgSame, { ...baseEnv, hasPostedNet: false }), false, `edit:${op} (!hasPostedNet)`);
  assert.equal(goesAheadRule(msgSame, { ...baseEnv, hasShift: true }), false, `edit:${op} (hasShift)`);
}

// Non-edit, non-stationName kinds never go ahead
for (const kind of protocolKinds) {
  if (kind === 'edit' || kind === 'stationName') continue;
  assert.equal(goesAheadRule(sampleMsg(kind), baseEnv), false, `${kind}: non-edit never goesAhead`);
}

// 6. Verify clock.worker.ts wires `holdCapped`, `holdLimitMs`, `epoch`, `dropKeptSuperseded`, and `waitsGroundBeforeQueue` directly.
assert.match(workerSrc, /\bconst due\s*=\s*!!followUp\s*&&\s*holdCapped\(msg\)\s*&&\s*performance\.now\(\)\s*-\s*followUp\.ask\.at\s*>=\s*holdLimitMs\(cs\.clk\.rate,\s*HOLD_MS\);/);
assert.match(workerSrc, /\bwaitsFollowUp\(msg,\s*\{\s*epoch:\s*cs\.epoch\s*\}\)/);
assert.match(workerSrc, /\bdropKeptSuperseded\(msg\);/);
assert.match(workerSrc, /\bif\s*\(waitsGroundBeforeQueue\(msg\)\s*&&\s*cs\.api\)/);

console.log(
  `t5495-clock-msg-table ok: ${protocolKinds.size} ToClock kinds, ${queryWhats.length} query variants, ${opNames.length} edit ops verified`,
);
