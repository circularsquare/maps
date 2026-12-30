// T-5495 Slice 1: exhaustive Node unit test for the typed clock-worker message class table
// (`app/src/workers/clockFollowUpOrder.ts`), checking protocol coverage, class invariants,
// runtime bypass guards, `goesAheadRule` over every `EditOp`, and the split-out `stationName` cap.
//   node trainworld/checks/t5495-clock-msg-table.mjs

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseSync } from '../app/node_modules/vite/dist/node/index.js';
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
  TRAITS,
  answerAt,
} = await loadApp(`
  export {
    answerAt,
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
  } from '@app/src/workers/clockFollowUpOrder.ts';
  export { TRAITS } from '@app/src/workers/editTraits.ts';
`);

const VALID_CLASSES = new Set(['preQueue', 'pass', 'preview', 'edit', 'wait', 'flush']);

const workerSrc = readFileSync(new URL('../app/src/workers/clock.worker.ts', import.meta.url), 'utf8');

// Payloads such as constructCost.target have their own kind. Only the union's direct property identifies a message.
const declarations = new Map();
for (const file of ['protocolEdits.ts', 'protocolWorked.ts']) {
  const source = readFileSync(new URL(`../app/src/workers/${file}`, import.meta.url), 'utf8');
  const { program, errors } = parseSync(file, source);
  assert.deepEqual(errors, []);
  for (const { declaration } of program.body) {
    if (declaration?.id) declarations.set(declaration.id.name, declaration);
  }
}
function members(type) {
  if (type.type === 'TSTypeReference') return members(declarations.get(type.typeName.name));
  if (type.type === 'TSInterfaceDeclaration') return type.body.body;
  if (type.type === 'TSParenthesizedType') return members(type.typeAnnotation);
  if (type.type === 'TSIntersectionType') return type.types.flatMap(members);
  return type.members;
}
function field(type, name) {
  const property = members(type).find((p) => p.key?.name === name);
  assert.ok(property, `missing protocol property ${name}`);
  return property.typeAnnotation.typeAnnotation;
}
function variants(union, name) {
  return new Map(union.types.map((type) => {
    const value = field(type, name).literal?.value;
    assert.equal(typeof value, 'string', `expected a string literal for ${name}`);
    return [value, type];
  }));
}
const messages = variants(declarations.get('ToClock').typeAnnotation, 'kind');
const protocolKinds = new Set(messages.keys());
const queryWhats = [...variants(field(messages.get('query'), 'q'), 'what').keys()];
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
  if (kind === 'busStopNames') return { kind, names: [[1, 'Central']], game: extra.game ?? 7 };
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
      const isPreviewQuery = what === 'removal' || what === 'deleteStretches' || what === 'busStopTry';
      assert.equal(clockMsgClass(msg), isPreviewQuery ? 'preview' : 'wait', `query:${what} class`);
    }
  } else {
    const msg = sampleMsg(kind);
    checkInvariants(msg, kind);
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

// 3b. `holdLimitMs` bounds follow-up hold by half a game hour (>= 250 ms), a clock paused or slower than 1x counted as 1x.
assert.equal(holdLimitMs(0), 30000, 'paused counts as 1x');
assert.equal(holdLimitMs(-1), 30000, 'negative rate counts as 1x');
assert.equal(holdLimitMs(Number.NaN), 30000, 'NaN rate counts as 1x');
assert.equal(holdLimitMs(1), 30000, 'real time (1 game s/s) counts as 1x');
assert.equal(holdLimitMs(60), 30000, '1x (60 game s/s) is half a game hour');
assert.equal(holdLimitMs(240), 7500, '4x (240 game s/s) is half a game hour');
assert.equal(holdLimitMs(960), 1875, '16x (960 game s/s) is half a game hour');
assert.equal(holdLimitMs(6000), 300, '100x slider (6000 game s/s) is half a game hour');
assert.equal(holdLimitMs(100000), 250, 'extreme rate floored at 250 ms');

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
assert.equal(holdCapped(sampleMsg('edit')), true, 'edit is capped by the hold limit');
assert.equal(holdCapped(sampleMsg('stationName')), false, 'stationName is intentionally uncapped by the hold limit');

// 5. `goesAheadRule` across every EditOp in TRAITS, stationName, and every other ToClock kind.
const baseEnv = { net: true, hasPostedNet: true, game: 7, isService: () => false };

// stationName
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 7 }), baseEnv), true);
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 7 }), { ...baseEnv, isService: () => true }), true);
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 8 }), baseEnv), false);
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 7 }), { ...baseEnv, net: false }), false);
assert.equal(goesAheadRule(sampleMsg('stationName', { game: 7 }), { ...baseEnv, hasPostedNet: false }), false);

// Every EditOp in TRAITS
const opNames = Object.keys(TRAITS);
assert.ok(opNames.length > 30, `expected >30 EditOp entries in TRAITS, found ${opNames.length}`);
for (const op of opNames) {
  const { ownState, tidyUp } = TRAITS[op];
  assert.equal(!!tidyUp, op === 'finalizeLineCrossovers', `edit:${op} tidyUp`);
  const ahead = !ownState && !tidyUp;
  const msgSame = sampleMsg('edit', { op, game: 7 });
  const msgUndef = sampleMsg('edit', { op });
  const msgWrong = sampleMsg('edit', { op, game: 8 });

  assert.equal(goesAheadRule(msgSame, baseEnv), ahead, `edit:${op} (same game, non-service)`);
  assert.equal(goesAheadRule(msgUndef, baseEnv), ahead, `edit:${op} (no game stamp, non-service)`);
  assert.equal(goesAheadRule(msgWrong, baseEnv), false, `edit:${op} (wrong game)`);
  assert.equal(goesAheadRule(msgSame, { ...baseEnv, isService: () => true }), false, `edit:${op} (service)`);
  assert.equal(goesAheadRule(msgSame, { ...baseEnv, net: false }), false, `edit:${op} (!net)`);
  assert.equal(goesAheadRule(msgSame, { ...baseEnv, hasPostedNet: false }), false, `edit:${op} (!hasPostedNet)`);
}

assert.equal(clockMsgClass(sampleMsg('busStopNames')), 'edit');
assert.equal(goesAheadRule(sampleMsg('busStopNames'), baseEnv), true);
assert.equal(goesAheadRule(sampleMsg('busStopNames', { game: 8 }), baseEnv), false);
for (const kind of protocolKinds) {
  if (kind === 'edit' || kind === 'stationName' || kind === 'busStopNames') continue;
  assert.equal(goesAheadRule(sampleMsg(kind), baseEnv), false, `${kind}: non-edit never goesAhead`);
}

// 6. Verify clock.worker.ts wires `holdCapped`, `holdLimitMs`, `epoch`, and `dropKeptSuperseded` directly.
assert.match(workerSrc, /\bconst due\s*=\s*!!followUp\s*&&\s*holdCapped\(msg\)\s*&&\s*performance\.now\(\)\s*-\s*followUp\.ask\.at\s*>=\s*holdLimitMs\(cs\.clk\.rate\);/);
assert.match(workerSrc, /\bwaitsFollowUp\(msg,\s*\{\s*epoch:\s*cs\.epoch\s*\}\)/);
assert.match(workerSrc, /\bdropKeptSuperseded\(msg\);/);

// 7. When an accepted edit is answered (`answerAt`, T-8360): docs/architecture.md "Order of answers".
const answered = (op, more = {}) => answerAt({ op, early: false, rows: false, click: false, service: false, named: false, trips: false, charge: 0, patched: undefined, rowsCanGo: true, ...more });
const noNetwork = { rowsCanGo: false };
for (const [op, more, want, what] of [
  ['route', { early: true }, 'early', "the track tool's segment"],
  ['route', { early: true, ...noNetwork }, 'early', "the track tool's first segment"],
  ['route', { early: true, charge: 5, patched: 3 }, 'early', 'one that pays for a junction'],
  ['route', { early: true, trips: true, patched: 3 }, 'state', 'one that changes the trips'],
  ['toggleStop', { rows: true, trips: true }, 'stopRows', 'a stop click'],
  ['toggleStops', { rows: true, trips: true }, 'stopRows', 'stop clicks taken together'],
  ['toggleStop', { rows: true, ...noNetwork }, 'state', 'a stop click before any network'],
  ['stationProps', { named: true }, 'rows', 'a rename'],
  ['stationProps', { named: true, ...noNetwork }, 'state', 'a rename before any network'],
  ['stationProps', { patched: 1 }, 'state', "a station's other settings"],
  ['stopPick', { trips: true }, 'stateRows', 'a stop edit from a panel'],
  ['stopPick', noNetwork, 'stateRows', 'the same before any network'],
  ['lineOneWay', {}, 'stateRows', 'a stop edit whose rows could go first'],
  ['removeEdge', { click: true, patched: 0 }, 'patch', 'a free map click with an empty patch'],
  ['construct', { click: true, charge: 5, patched: 2 }, 'patch', 'a paid map click with rails in its patch'],
  ['construct', { click: true, charge: 5, patched: 0 }, 'state', 'a paid map click with none'],
  ['construct', { click: true, charge: 5 }, 'state', 'a map click without a patch'],
  ['construct', { charge: 5, patched: 2 }, 'state', 'a Construct from a panel'],
  ['setTrainCount', { service: true, trips: true }, 'state', 'a train count'],
  ['setPeriods', { service: true, trips: true }, 'state', 'a change of periods'],
  ['undo', { patched: 2, trips: true }, 'state', 'an undo'],
  ['redo', { patched: 0 }, 'state', 'a redo'],
  ['undo', { service: true, trips: true }, 'state', "an undo of a train count"],
]) {
  assert.ok(TRAITS[op], `no edit ${op}`);
  assert.equal(answered(op, more), want, `${what} (${op})`);
}
for (const op of opNames) {
  const { rowsFirst, lineStops, patchFirst, nameOnly, service } = TRAITS[op];
  // `noNet` in handleEdit counts on it: a rename is answered by its rows
  assert.ok(!nameOnly || (!service && !lineStops), `edit:${op} is a rename and a service or stop edit`);
  if (rowsFirst && !lineStops) {
    assert.equal(answered(op, { trips: true, patched: 1 }), 'rows', `edit:${op} (its rows first)`);
    assert.equal(answered(op, { trips: true, patched: 1, ...noNetwork }), 'state', `edit:${op} (its rows first, no network)`);
  }
  if (patchFirst) {
    assert.equal(answered(op, { trips: true, patched: 0 }), 'patch', `edit:${op} (its patch first)`);
    assert.equal(answered(op, { trips: true }), 'state', `edit:${op} (its patch first, none made)`);
  }
}

console.log(
  `t5495-clock-msg-table ok: ${protocolKinds.size} ToClock kinds, ${queryWhats.length} query variants, ${opNames.length} edit ops verified`,
);
