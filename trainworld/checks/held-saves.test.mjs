// Save loading changes trigger the held-save check, including edits inside shared Rust helpers.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { acceptedRoutes, addCommand, approveFailures, checkPinSource, compare, compareDetours, fillPeakRates, LANDING, loadSaveLayout, parseApproval, parseHeldArgs, parseLines, preparePins, saveLoadReason, verdict } from './held-saves.mjs';

test('detours match the same directed hop on the same line and save, preserving repeat visits', () => {
  const hop = (from, to, extraKm) => ({ from, to, extraKm });
  const save = detours => ({ sha1: 'a', lines: { 1: { name: 'A', detours }, 2: { name: 'B', detours: [] } } });
  const a = save([hop(1, 2, 3), hop(1, 2, 5), hop(2, 3, 6), hop(3, 4, 7)]);
  const b = save([hop(1, 2, 4), hop(1, 2, 3), hop(2, 3, 8), hop(4, 3, 7)]);
  const diff = compareDetours({ x: a, y: a }, { x: b, y: { ...b, sha1: 'b' } });
  assert.deepEqual(diff.unpaired, ['y']);
  assert.equal(diff.unchanged, 1);
  assert.deepEqual(diff.changes.map(d => [d.kind, d.before?.extraKm, d.after?.extraKm]), [
    ['shorter', 5, 4], ['longer', 6, 8], ['new', undefined, 7], ['gone', 7, undefined],
  ]);
});

test('detours are separate from landing and pinning', () => {
  assert.equal(parseHeldArgs(['--detours', '--against', 'old.json']).args.against, 'old.json');
  assert.throws(() => parseHeldArgs(['--against', 'old.json']), /require --detours/);
  assert.throws(() => parseHeldArgs(['--detours', '--landing']), /all saves/);
  assert.throws(() => parseHeldArgs(['pin', '--detours']), /without pinning/);
});

test('pin --tph fills only missing rates on existing reference lines', () => {
  const args = ['pin', '--wasm', 'main', '--why', 'initial rates', '--tph'];
  assert.equal(parseHeldArgs(args).args.tph, true);
  assert.throws(() => parseHeldArgs([...args, '--all']), /Expected/);
  const lines = { 1: { stops: 3 }, 2: { tph: 20 } };
  fillPeakRates('A', lines, { 1: { stops: 4, tph: 10 }, 2: { tph: 15 }, 3: { tph: 5 } });
  assert.deepEqual(lines, { 1: { stops: 3, tph: 10 }, 2: { tph: 20 } });
  assert.throws(() => fillPeakRates('A', { 1: {} }, {}), /L1 stopped/);
});

test('25 peak trains an hour may fall to 24.5 but not 15', () => {
  const line = { stops: 3, length: 700, runs: [[], []], tph: 25 };
  const check = tph => compare({ lines: { 5: line } }, { 5: { ...line, tph } });
  assert.deepEqual(check(24.5), []);
  assert.deepEqual(check(15).map(f => f.reasons), [['trains an hour 25 -> 15']]);
});

test('typical L48 lost peak service without changing route', () => {
  const save = 'player-typical.save', line = { name: 'A', stops: 3, length: 700, runs: [[], []] };
  assert.ok(LANDING.includes(save));
  const old = { lines: { 48: { ...line, tph: 24.6 } } };
  const check = (tph, extra) => compare(old, { 48: { ...line, tph, ...extra } }).map(f => ({ save, ...f }));
  for (const rate of [0.98, 0.99, 1.1]) assert.deepEqual(check(24.6 * rate), []);
  assert.deepEqual(compare({ lines: { 48: line } }, { 48: { ...line, tph: 15 } }), []);
  assert.deepEqual(check(15)[0].reasons, ['trains an hour 24.6 -> 15']);
  const args = ['--fewer-trains', save, '48', '--why', 'approved service change'];
  const pin = parseApproval(...args);
  assert.deepEqual(parseHeldArgs(['pin', '--wasm', 'main', ...args]).reviews, [pin]);
  assert.throws(() => parseApproval(...args.slice(0, 3)), /--why/);
  assert.throws(() => parseApproval('--fewer-trains', save, '48,49', '--why', 'both'), /one line/);
  const review = (failures, pins) => {
    const saves = { [save]: structuredClone(old) };
    approveFailures(saves, failures, pins, ['tree']);
    return saves[save].lines[48];
  };
  assert.throws(() => review(check(15), []), /--fewer-trains 'player-typical.save' 48 --why/);
  assert.deepEqual(review(check(15), [pin]), { ...line, tph: 15 });
  const both = check(15, { length: 800 }), route = parseLines(save + ':48');
  assert.throws(() => review(both, [route]), /--fewer-trains/);
  assert.throws(() => review(both, [pin]), /--pin/);
  assert.deepEqual(review(both, [pin, route]), { ...line, length: 800, tph: 15 });
  const mixed = parseHeldArgs(['pin', '--wasm', 'main', ...args, '--stop-count', save + ':48', '--why', 'new stop']);
  assert.deepEqual(review(check(15, { stops: 4 }), mixed.reviews), { ...line, stops: 4, tph: 15 });
});

test('Polska day 15922 lost passing track without changing running routes', () => {
  const lines = { 12: { stops: 3, length: 700, runs: [[], []] } };
  const old = { lines, railMetres: 6550615.3 };
  assert.deepEqual(compare(old, lines, 6549372.6), [{ railMetres: 6549372.6, reasons: ['lost 1242.7 m of rail'] }]);
  assert.deepEqual(compare(old, lines, old.railMetres - 1), []);
  assert.deepEqual(compare(old, lines, old.railMetres + 2), []);
  assert.deepEqual(compare({ lines }, lines, 6549372.6), []);
  const diag = compare(old, lines, old.railMetres, { count: 3, nodes: [542, 623] });
  assert.deepEqual(diag, [{ reasons: ['3 diagonal links at nodes 542, 623'] }]);
  assert.throws(() => approveFailures({ 'H.save': structuredClone(old) }, diag.map(f => ({ save: 'H.save', ...f })), []), /Only rail losses/);
  const unjoined = compare(old, lines, old.railMetres, undefined, { count: 2, nodes: [626, 700] });
  assert.deepEqual(unjoined, [{ reasons: ['2 unjoined meets at nodes 626, 700'] }]);
  assert.throws(() => approveFailures({ 'H.save': structuredClone(old) }, unjoined.map(f => ({ save: 'H.save', ...f })), []), /Only rail losses/);
});

test('rail approvals match each save and reason and leave other failures blocking', () => {
  const a = 'Polska day 15922.save', b = 'Korea.save';
  const lines = { 93: { stops: 3, length: 700, runs: [[], []] } };
  const saves = { [a]: { lines, railMetres: 6550615.3 }, [b]: { lines, railMetres: 890 } };
  const losses = Object.entries(saves).flatMap(([save, old]) =>
    compare(old, lines, old.railMetres - 12.345).map(failure => ({ save, ...failure })));
  const first = ['--rail-loss', a, '--why', 'removed retry'];
  const second = ['--rail-loss', b, '--why', 'approved crossover loss'];
  const standalone = (...args) => parseHeldArgs(['pin', '--wasm', 'main', ...args]).reviews;
  const pins = standalone(...first, ...second);
  assert.deepEqual(pins, [parseApproval(...first), parseApproval(...second)]);
  assert.deepEqual(pins.map(p => p.why), [first[3], second[3]]);
  assert.throws(() => standalone('--rail-loss', a, ...second), /--why/);
  assert.throws(() => standalone('--rail', ...first), /Expected/);
  assert.throws(() => parseApproval('--rail-loss', a, '--why', '  '), /--why/);
  const review = (approved, extra = []) => approveFailures(structuredClone(saves), [...losses, ...extra], approved, ['t6668']);
  assert.throws(() => review([]), /--rail-loss 'Polska day 15922.save' --why/);
  assert.throws(() => review([pins[0]]), /--rail-loss 'Korea.save' --why/);
  assert.throws(() => review([...pins, pins[0]]), /No matching failure/);
  assert.throws(() => review(pins, [{ save: a, reasons: ['save no longer loads'] }]), /Only rail losses/);
  assert.throws(() => approveFailures(structuredClone(saves), losses, [pins[0]]), /remain unapproved/);
  const stopped = { save: a, id: '93', reasons: ['stopped'] };
  assert.throws(() => review(pins, [stopped]), /--stopped/);
  review([...pins, parseLines(a + ':93', '--stopped')], [stopped]);
  approveFailures(saves, losses, pins);
  for (const { save, railMetres } of losses) assert.deepEqual(saves[save], { lines, railMetres });
});

test('standalone pins reject tree WASM and allow main and archived builds', t => {
  const root = mkdtempSync(join(tmpdir(), 'held-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  function build(path) {
    const dir = join(root, path);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'sim_bg.wasm'), '');
    return dir;
  }
  assert.throws(() => checkPinSource(build('.tw-trees/t6544/trainworld/app/src/wasm/track')), /finish .*--pin/);
  checkPinSource(build('trainworld/app/src/wasm/track'));
  const archive = build('artifacts/trainworld/held-saves/wasm-old');
  const link = join(root, '.tw-trees/t6544/archive');
  symlinkSync(archive, link, 'junction');
  try { checkPinSource(link); } finally { unlinkSync(link); }
});

test('preparing a pin leaves the reference alone until publication under the lock', t => {
  const root = mkdtempSync(join(tmpdir(), 'held-'));
  const previous = process.env.TW_TEST_ROOT;
  process.env.TW_TEST_ROOT = root;
  t.after(() => {
    if (previous === undefined) delete process.env.TW_TEST_ROOT;
    else process.env.TW_TEST_ROOT = previous;
    rmSync(root, { recursive: true, force: true });
  });
  const held = join(root, 'artifacts/trainworld/held-saves'), tree = join(root, '.tw-trees/t6544');
  const check = join(tree, 'trainworld/checks/held-saves.mjs'), wasm = join(tree, 'trainworld/app/src/wasm/track');
  for (const path of [join(held, 'verdicts'), join(tree, 'trainworld/checks'), wasm]) mkdirSync(path, { recursive: true });
  writeFileSync(check, '');
  mkdirSync(join(tree, 'trainworld/app/src/workers'), { recursive: true });
  writeFileSync(join(tree, 'trainworld/app/src/workers/railPolylines.ts'), '');
  const rows = join(tree, 'trainworld/app/src/workers/infoRows.ts');
  writeFileSync(rows, '');
  writeFileSync(join(wasm, 'sim_bg.wasm'), 'build');
  const save = 'Korea.save', file = join(held, 'reference.json');
  const bytes = JSON.stringify({ pins: [], saves: { [save]: { railMetres: 900, lines: { 93: { stops: 3 } } } } });
  writeFileSync(file, bytes);
  const memo = verdict(held, createHash('sha1').update('build').digest('hex'), bytes, check);
  writeFileSync(memo, JSON.stringify([{ save, id: '93', route: { stops: 3, length: 700, runs: [[], []] } }]));
  let locked = false;
  const pin = { ...parseLines(save + ':93'), why: 'approved reroute' };
  const landing = verdict(held, createHash('sha1').update('build').digest('hex'), bytes, check, 'landing');
  assert.notEqual(landing, memo);
  writeFileSync(rows, 'a wider row');
  assert.notEqual(verdict(held, createHash('sha1').update('build').digest('hex'), bytes, check), memo);
  writeFileSync(rows, '');
  writeFileSync(landing, readFileSync(memo));
  const review = output => preparePins(tree, [pin], ['t6544'], output, () => {}, 'landing');
  assert.throws(() => review(memo), /No matching/);
  assert.equal(typeof review(landing), 'function');
  const publish = preparePins(tree, [pin], ['t6544'], memo, () => assert.ok(locked, 'no lock'));
  assert.throws(publish, /no lock/);
  assert.equal(readFileSync(file, 'utf8'), bytes);
  locked = true;
  publish();
  const ref = JSON.parse(readFileSync(file));
  assert.equal(ref.saves[save].lines[93].length, 700);
  assert.equal(ref.pins[0].why, pin.why);
  const stopped = { ...parseLines(save + ':93', '--stopped'), why: 'approved stop' };
  const next = verdict(held, ref.pins[0].wasm, readFileSync(file), check);
  writeFileSync(next, JSON.stringify([{ save, id: '93', reasons: ['stopped'] }]));
  const remove = preparePins(tree, [stopped], ['t6544'], next, () => assert.ok(locked));
  assert.deepEqual(JSON.parse(readFileSync(file)), ref);
  remove();
  const updated = JSON.parse(readFileSync(file));
  assert.deepEqual(updated.saves[save].lines, {});
  assert.deepEqual(updated.pins[1].stopped, ['93']);
  assert.equal(updated.pins[1].why, stopped.why);
  const rail = parseApproval('--rail-loss', save, '--why', 'approved retry removal');
  const last = verdict(held, ref.pins[0].wasm, readFileSync(file), check);
  writeFileSync(last, JSON.stringify(compare(updated.saves[save], {}, 890.123).map(f => ({ save, ...f }))));
  assert.throws(() => preparePins(tree, [], ['t6668'], last, () => {}), /--rail-loss/);
  const acceptLoss = preparePins(tree, [rail], ['t6668'], last, () => assert.ok(locked));
  assert.deepEqual(JSON.parse(readFileSync(file)), updated);
  acceptLoss();
  const accepted = JSON.parse(readFileSync(file));
  assert.equal(accepted.saves[save].railMetres, 890.123);
  assert.deepEqual(accepted.pins[2].saves, [save]);
  assert.equal(accepted.pins[2].railLoss, true);
  assert.equal(accepted.pins[2].why, rail.why);
});

test('finish needs every affected save approved and cannot approve a load or stop failure', () => {
  const save = 'Korea.save', route = { stops: 3, length: 700, runs: [[], []] };
  const saves = { [save]: { lines: { 93: { stops: 3 } } }, 'B.save': { lines: { 1: { stops: 3 } } } };
  const failures = [{ save, id: '93', route }, { save: 'B.save', id: '1', route }];
  const args = ['t6544', "Anita's change", '--no-task'];
  const pins = [parseLines('Korea.save:93'), parseLines('B.save:1')];
  const review = (approved, extra = []) => approveFailures(structuredClone(saves), [...failures, ...extra], approved, args);
  assert.throws(() => review([]), /finish t6544 'Anita''s change' --no-task --pin 'Korea.save:93' --why .*--pin 'B.save:1'/);
  assert.throws(() => review(pins.slice(0, 1)), /--pin 'B.save:1'/);
  assert.throws(() => review(pins, [{ save: 'C.save' }]), /Only rail losses/);
  assert.throws(() => review(pins, [{ save, id: '94' }]), /Only rail losses/);
  approveFailures(saves, failures, pins, args);
  assert.equal(saves[save].lines[93].length, 700);
  assert.equal(saves['B.save'].lines[1].length, 700);
});

test('only an explicit stopped approval removes the named lines from the running reference', () => {
  const save = 'korea-1737', args = ['t6668'];
  const ids = ['125', '151', '152'];
  const failures = ids.map(id => ({ save, id, reasons: ['stopped'] }));
  const saves = { [save]: { lines: Object.fromEntries(['93', ...ids].map(id => [id, { stops: 3 }])) } };
  const stopped = parseLines(save + ':' + ids.join(','), '--stopped');
  const review = (pins, verdict = failures) => approveFailures(structuredClone(saves), verdict, pins, args);
  assert.throws(() => review([]), /--stopped 'korea-1737:125,151,152' --why/);
  assert.throws(() => review([parseLines(save + ':125', '--stopped')]), /--stopped 'korea-1737:151,152'/);
  assert.throws(() => review([parseLines(save + ':125')]), /No matching failure/);
  assert.throws(() => review([stopped, stopped]), /No matching failure/);
  assert.throws(() => review([stopped], [{ save, id: '125', reasons: ['stopped', 'other'] }]), /Only rail losses/);
  const moved = { save, id: '93', route: { stops: 3, length: 700, runs: [[], []] } };
  assert.throws(() => review([parseLines(save + ':93', '--stopped')], [moved]), /No matching failure/);
  const mixed = structuredClone(saves);
  approveFailures(mixed, [...failures, moved], [stopped, parseLines(save + ':93')], args);
  assert.deepEqual(mixed[save].lines, { 93: moved.route });
  approveFailures(saves, failures, [stopped]);
  assert.deepEqual(saves[save].lines, { 93: { stops: 3 } });
});

test('a changed stop count is accepted only for the one line named as one', () => {
  const save = 'Polska.save', line = { name: 'A', stops: 19, length: 500, runs: [[], []] };
  const saves = { [save]: { lines: { 1: line, 24: line } } };
  const failures = ['1', '24'].flatMap(id => compare({ lines: { [id]: line } }, { [id]: { ...line, stops: 22 } })
    .map(f => ({ save, ...f })));
  const count = id => parseApproval('--stop-count', save + ':' + id, '--why', 'approved');
  assert.throws(() => parseLines(save + ':1,24', '--stop-count'), /one line/);
  assert.throws(() => approveFailures(structuredClone(saves), failures, [count(24)], ['t']), /--stop-count 'Polska.save:1' --why/);
  assert.throws(() => approveFailures(structuredClone(saves), failures, [parseLines(save + ':24')], ['t']), /No matching failure/);
  approveFailures(saves, failures.slice(1), [count(24)]);
  assert.deepEqual(saves[save].lines, { 1: line, 24: { ...line, stops: 22 } });
});

test('a route approval keeps the other lines and cannot approve changed stops or stopped lines', () => {
  const original = { name: 'A', stops: 3, length: 500, runs: [[[0, 0]], []] };
  const moved = { ...original, name: 'B', length: 700, runs: [[[5, 8]], []] };
  const before = { 0: original, 1: original };
  assert.deepEqual(acceptedRoutes(before, { 0: moved, 1: moved }, ['0']), {
    0: { ...original, length: moved.length, runs: moved.runs }, 1: original,
  });
  assert.throws(() => acceptedRoutes(before, {}, ['0']), /must run/);
  assert.throws(() => acceptedRoutes(before, { 0: { ...moved, stops: 4 } }, ['0']), /Stop count/);
});

test('a running line without an entry fails until one command or a landing approval adds it', () => {
  const line = { name: 'A', stops: 3, length: 700, runs: [[], []], tph: 5 };
  const saves = { 'A b.save': { lines: {} }, 'B.save': { lines: { 1: line } } };
  const failures = [['A b.save', { 29: line, 30: line }], ['B.save', { 1: line, 2: line }]]
    .flatMap(([save, lines]) => compare(saves[save], lines).map(f => ({ save, ...f })));
  assert.deepEqual(failures.map(f => [f.id, ...f.reasons]),
    ['29', '30', '2'].map(id => [id, 'runs but is not in the reference']));
  assert.match(addCommand(saves, failures), /--lines 'A b\.save:29,30' --lines 'B\.save:2'$/);
  const byHand = parseHeldArgs(['pin', '--wasm', 'main', '--why', 'unwatched', '--lines', 'A b.save:29,30', '--lines', 'B.save:2']);
  assert.deepEqual(byHand.routes.map(r => [...r.saves, ...r.lines, r.why]),
    [['A b.save', '29', '30', 'unwatched'], ['B.save', '2', 'unwatched']]);
  assert.throws(() => parseHeldArgs(['pin', '--wasm', 'main', '--why', 'x', '--lines', 'B.save:1', '--lines', 'B.save:2']), /per save/);
  assert.throws(() => approveFailures(structuredClone(saves), failures, [], ['t']), /--pin 'A b\.save:29,30'.*--pin 'B\.save:2'/);
  approveFailures(saves, failures, byHand.routes);
  assert.deepEqual(saves, { 'A b.save': { lines: { 29: line, 30: line } }, 'B.save': { lines: { 1: line, 2: line } } });
  assert.equal(addCommand(saves, []), null);
});

test('the app frame and row layouts load in Node without a browser', async () => {
  const { isMercTrack, MERC_FRAME_KIND, ...layout } = await loadSaveLayout();
  assert.equal(typeof isMercTrack, 'function');
  assert.ok(Number.isInteger(MERC_FRAME_KIND));
  assert.ok(structuredClone(layout).LINE_INFO_STRIDE > layout.LINE_COL.length);
  assert.equal(typeof (await import(layout.appUrl)).i5Breaks, 'function');
});

const dir = fileURLToPath(new URL('../..', import.meta.url));
for (const [head, expected] of [
  ['a4458a453', /save-levels/],
  ['3fd43c4c4', /wasm\/mend\.rs/],
  ['0d3c0c090', 'init_legacy_spreads'],
  ['575a7abd6', null],
  ['14b401939', null],
  ['726d0dd72', null],
]) test(head, () => {
  const reason = saveLoadReason(dir, head + '^', head);
  if (expected instanceof RegExp) assert.match(reason, expected);
  else assert.equal(reason, expected);
});

test('landing selection is read-only', () => {
  assert.equal(parseHeldArgs(['--landing']).args.landing, true);
  assert.throws(() => parseHeldArgs(['pin', '--wasm', 'main', '--all', '--why', 'approved', '--landing']), /--landing/);
});
