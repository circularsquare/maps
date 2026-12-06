// T-5495 Slice 1: exhaustive Node unit test for the typed clock-worker message class table
// (`app/src/workers/clockFollowUpOrder.ts`), checking protocol coverage, class invariants,
// runtime bypass guards, `goesAheadRule` over every `EditOp`, and the split-out `stationName` cap.
//   node trainworld/checks/t5495-clock-msg-table.mjs

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { loadApp } from './lib.mjs';

const {
  CLOCK_MSG_CLASS,
  clockMsgClass,
  goesAheadRule,
  holdCapped,
  isPreview,
  jumpsAhead,
  passesFollowUp,
  waitsFollowUp,
  waitsGroundBeforeQueue,
  TRAITS,
} = await loadApp(`
  export {
    CLOCK_MSG_CLASS,
    clockMsgClass,
    goesAheadRule,
    holdCapped,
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

// 3. Runtime queue-bypass guards (`epoch`, `leave`).
const epochMsg = sampleMsg('epoch');
assert.equal(clockMsgClass(epochMsg), 'wait');
assert.equal(clockMsgClass(epochMsg, { parked: false }), 'wait');
assert.equal(clockMsgClass(epochMsg, { parked: true }), 'preQueue');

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

// 6. Verify clock.worker.ts wires `holdCapped` and `waitsGroundBeforeQueue` directly.
assert.match(workerSrc, /\bconst due\s*=\s*!!followUp\s*&&\s*holdCapped\(msg\)\s*&&\s*performance\.now\(\)\s*-\s*followUp\.ask\.at\s*>=\s*HOLD_MS;/);
assert.match(workerSrc, /\bif\s*\(waitsGroundBeforeQueue\(msg\)\s*&&\s*cs\.api\)/);

console.log(
  `t5495-clock-msg-table ok: ${protocolKinds.size} ToClock kinds, ${queryWhats.length} query variants, ${opNames.length} edit ops verified`,
);
