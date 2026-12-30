// node --test trainworld/checks/gates.test.mjs
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { rawNavigations, rawShapeOps, rawSwaps, rawTrackWrites, sourceGates, windowRisks } from './gates.mjs';

const edge = 'Op::Edge { id, data: Some(d) }';

test('sim tests lay pieces through the helper or mark an old save', () => {
  assert.equal(rawTrackWrites(edge), 1);
  assert.equal(rawTrackWrites('recs.push(crate::track::tracks::TrackRec {\n key, ..old });'), 1);
  assert.equal(rawTrackWrites('Tracks::from_recs(recs)'), 1);
  assert.equal(rawTrackWrites('Tracks :: from_recs(vec![TrackRec { ..old }])'), 2);
  assert.equal(rawTrackWrites('// TrackRec {\n"Tracks::from_recs("'), 0);
  assert.equal(rawTrackWrites('f(matches!(x, A), ' + edge + ')'), 1);
  assert.equal(rawTrackWrites('vec![Op::Edge {\n id: e, data: Some(EdgeData { a, ..d }),\n}, ' + edge + ']'), 2);
  assert.equal(rawTrackWrites('a.w.net.set_edge(e, Some(d)); a.w.net.edge_recs[e] = r;'), 2);
  assert.equal(rawTrackWrites('w.net.edge_recs[ids[0]] = r; w.net.edge_recs[e].recs_mut()[0] = r;'), 1);
  assert.equal(rawTrackWrites("fn f<'a>() { " + edge + "; let x: &'static str = \"\"; }"), 1);
  for (const pattern of ['if let ' + edge + ' = x', 'matches!(x, ' + edge + ')', edge + ' => x', edge + ' if ok => x',
    edge + ' | other => x', 'Op::Edge { data: Some(_), .. }', 'Op::Edge { data: Some(ref d), .. }']) {
    assert.equal(rawTrackWrites(pattern), 0, pattern);
  }
  assert.equal(rawTrackWrites('Op::Edge { id, data: None }; lay_piece(&net, id, d); from_old_save(id, d); net.set_edge(0, Some(d))'), 0);
  assert.equal(rawTrackWrites('// ' + edge + '\n/* ' + edge + ' */ "' + edge + '" r#" " ' + edge + ' "#'), 0);
});

test('a process start without windowsHide, or DETACHED_PROCESS, is a window risk; prose and regex exec are not', () => {
  const js = (code) => windowRisks('trainworld/tools/x.mjs', code);
  assert.equal(js("spawn(process.execPath, [join(a, 'b')], { stdio: 'ignore' });"), 1);
  assert.equal(js('execSync(cmd); fork(m);'), 2);
  assert.equal(js("spawnSync('git', [f(x)], { windowsHide: true });"), 0);
  assert.equal(js("/a(b)/.exec(s); // spawn(x)\nconst t = 'exec(y)';"), 0);
  const py = (code) => windowRisks('trainworld/tools/x.py', code);
  assert.equal(py('flags = subprocess.DETACHED_PROCESS'), 1);
  assert.equal(py('"""never DETACHED_PROCESS"""\nf = CREATE_NO_WINDOW  # not DETACHED_PROCESS'), 0);
});

test('the gates refuse what a change adds to docs and process starts, not what master already had', (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gates-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const put = (rel, text) => {
    const p = path.join(dir, 'trainworld', rel);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, text);
  };
  const git = (...a) => execFileSync('git', ['-C', dir, '-c', 'user.name=t', '-c', 'user.email=t@t', ...a], { windowsHide: true, stdio: 'pipe' });
  const long = `# Spec\n## Old\n${'x\n'.repeat(200)}`;
  put('checks/doc_lint.py', fs.readFileSync(fileURLToPath(new URL('doc_lint.py', import.meta.url)), 'utf8'));
  for (const rel of ['TASKS.md', 'app/src/ui/toolKeys.ts', 'app/src/diagram/view.ts', 'docs/a.md']) put(rel, '');
  put('SPEC.md', long);
  const fixture = 'sim/src/foo_tests.rs';
  put(fixture, edge);
  const save = 'sim/src/track/save.rs';
  const oldLevel = 'pub const OLD_LEVEL: u32 = 90;';
  put(save, oldLevel + '\nconst OTHER_LEVEL: u32 = 91;');
  put('tools/x.mjs', 'spawn(a);\n');
  git('init', '-q', '-b', 'master');
  git('add', '.');
  git('commit', '-qm', 'base');
  const gates = (...files) => sourceGates(dir, files.map((f) => `trainworld/${f}`), 'master', null);
  put('docs/track-rules.md', '| R1 | x | rule | | none yet |');
  put(save, 'const OTHER_LEVEL: u32 = 91;\n' + oldLevel);
  assert.doesNotThrow(() => gates(save));
  put(save, oldLevel + '\n// const REMOVED_LEVEL: u32 = 92;');
  assert.doesNotThrow(() => gates(save));
  put('sim/save-levels/BASE', '100\n');
  put('sim/save-levels/a.level', '');
  put('sim/save-levels/b.level', '');
  put(save, 'pub const BODY_LEVEL: u32 = 20;\nconst KIND_BODY_LEVEL: u32 = 20;');
  assert.doesNotThrow(() => gates(save));
  put(save, oldLevel + '\nconst NEW_LEVEL: u32 = 102;');
  assert.doesNotThrow(() => gates(save));
  put(save, oldLevel + '\nconst NEW_LEVEL: u32 = 101;');
  assert.throws(() => gates(save), /NEW_LEVEL.*101.*102.*saves made at level 101 would skip this conversion/);
  put(save, 'pub const OLD_LEVEL: u32 = 103;');
  assert.throws(() => gates(save), /OLD_LEVEL.*103.*102.*repeat this conversion/);
  put('tools/large.py', 'x\n'.repeat(2001));
  assert.throws(() => gates('tools/large.py'), /2000-line source limit/);
  put('notes/change.md', '## Deletes\nnet lines: <= 0');
  put('tools/extra.py', 'x\n');
  assert.throws(() => sourceGates(dir, ['trainworld/tools/extra.py'], 'master',
    { deletes: 'trainworld/notes/change.md' }), /net non-test source lines are 1/);
  const css = 'app/src/ui/panel.css';
  for (const selector of ['.sub:has(.alert-mark) > :first-child', '.a:has(.b)>*', '.a:not(:has(.b)) li:last-child']) {
    put(css, selector + ' {}');
    assert.throws(() => gates(css), /broad selector.*Put a class/);
  }
  put(css, '.sub:has(.alert-mark) > .summary, .other span {}');
  assert.doesNotThrow(() => gates(css));
  const track = 'sim/src/track/x_tests.rs';
  put(track, '#[test] fn keeps_rails() {}');
  assert.throws(() => gates(track), /no rule row names went from 0 to 1[\s\S]*keeps_rails\.\n/);
  put('docs/track-rules.md', '| R1 | x | rule | | `x_tests.rs` `keeps_rails` |');
  assert.doesNotThrow(() => gates(track, 'docs/track-rules.md'));
  put(track, '');
  assert.throws(() => gates(track), /symbol keeps_rails not in x_tests.rs/);
  put(track, '#[test] fn keeps_rails() {}');
  const demand = 'sim/src/demand/x.rs';
  const added = '#[test] fn checks_fares() {}';
  put(demand, added);
  assert.throws(() => gates(demand), /New tests with no rule pointer: trainworld\/sim\/src\/demand\/x.rs checks_fares/);
  put('docs/a.md', '## New\n');
  put(demand, '/// docs/a.md "New"\n' + added);
  assert.doesNotThrow(() => gates(demand));
  assert.match(gates('app/src/ui/toolKeys.ts'), /track rules ok \(11 words\)/);

  put('SPEC.md', `${long}one more line\n`);
  put('tools/x.mjs', 'spawn(a); // edited\n');
  assert.match(gates('SPEC.md', 'tools/x.mjs'), /no new windows, no raw shape ops, no raw swaps, no raw track writes, docs ok/);
  put(fixture, edge + ' // kept\n');
  assert.match(gates(fixture), /no raw track writes/);
  put(fixture, edge + ';\n' + edge);
  assert.throws(() => gates(fixture), /foo_tests\.rs.*lay_piece/);

  put('docs/a.md', `## New\nUpdate: changed.\n${'y\n'.repeat(160)}`);
  assert.throws(() => gates('docs/a.md'), (e) => /\[update\]/.test(e.message) && /\[long-section\] \d+ lines under "New"/.test(e.message) && !/Old/.test(e.message));
  put('tools/x.mjs', 'spawn(a);\nspawn(b);\n');
  assert.throws(() => gates('tools/x.mjs'), /window[\s\S]*trainworld\/tools\/x\.mjs/);

  put('pipeline/x.py', 'g = a.difference(b)\n');
  put('pipeline/test_x.py', 'g = a.difference(b)\n');
  assert.throws(() => gates('pipeline/x.py'), /raw shapely set operation[\s\S]*trainworld\/pipeline\/x\.py[\s\S]*geom\.py/);
  assert.match(gates('pipeline/test_x.py'), /no raw shape ops/);

  put('checks/y.py', 'os.replace(a, b)\n');
  git('add', '.');
  git('commit', '-qm', 'an old swap');
  put('checks/y.py', 'os.replace(a, b)  # kept\nx = 1\n');
  assert.match(gates('checks/y.py'), /no raw swaps/);
  put('checks/y.py', 'os.replace(a, b)\np.replace(q)\n');
  assert.throws(() => gates('checks/y.py'), /raw file swap[\s\S]*trainworld\/checks\/y\.py[\s\S]*shared_lock\.py/);
  put('pipeline/shared_lock.py', 'os.replace(a, b)\n');
  assert.match(gates('pipeline/shared_lock.py'), /no raw swaps/);

  put('app/src/ui/old.tsx', 'location.assign(other);\n');
  git('add', '.');
  git('commit', '-qm', 'an old navigation');
  put('app/src/ui/old.tsx', 'location.assign(other); // kept\nconst x = 1;\n');
  assert.doesNotThrow(() => gates('app/src/ui/old.tsx'));
  put('app/src/ui/bad.tsx', 'location.reload();\n');
  assert.throws(() => gates('app/src/ui/bad.tsx'), /raw navigation[\s\S]*trainworld\/app\/src\/ui\/bad\.tsx[\s\S]*reloadIntoGame/);
  put('app/src/workers/clockSaves.ts', 'location.reload();\n');
  assert.doesNotThrow(() => gates('app/src/workers/clockSaves.ts'));
});

test('a raw navigation counts; strings, comments and href reads do not', () => {
  assert.equal(rawNavigations('location.reload(); location.replace(u); location.assign(u); location.href = u;'), 4);
  assert.equal(rawNavigations('window.location.reload(); if (to === location.href) return;'), 1);
  assert.equal(rawNavigations('// location.reload()\n/* location.replace(u) */ "location.assign(u)" `location.href = u`'), 0);
});

test('a raw swap counts; the shared_lock helpers, str.replace, keyword renames, prose and strings do not', () => {
  assert.equal(rawSwaps('os.replace(a, b); os.rename(a, b); shutil.move(a, b)'), 3);
  assert.equal(rawSwaps('tmp.replace(path); p.rename(q / name); part.replace(Path(d) / "x")'), 3);
  assert.equal(rawSwaps('shared_lock.replace_atomic(a, b); s.replace("a", "b"); df.rename(columns={"a": "b"})'), 0);
  assert.equal(rawSwaps('df.replace(to_replace=x); df.rename(mapper=m)'), 0);
  assert.equal(rawSwaps('# os.replace(a, b)\nt = "p.rename(q)"'), 0);
});

test('a raw shapely set operation counts; geom.py calls, set() methods, prose and strings do not', () => {
  assert.equal(rawShapeOps('a.intersection(b); shapely.union_all(gs); unary_union(x); shapely.clip_by_rect(g, *b)'), 4);
  assert.equal(rawShapeOps('f(x).union(y); shapely.difference(a, b)'), 2);
  assert.equal(rawShapeOps('shapely.ops.unary_union(gs); sh.union_all(gs); gdf.union_all(); shapely.coverage_union(a, b)'), 4);
  assert.equal(rawShapeOps('from shapely import difference\nfrom shapely.ops import unary_union, nearest_points'), 2);
  assert.equal(rawShapeOps('overlay(a, "union", b); unite(gs); set().union(*xs); set(a).union(*xs); frozenset.union(a, b)'), 0);
  assert.equal(rawShapeOps('from shapely import make_valid, Polygon'), 0);
  assert.equal(rawShapeOps('# a.union(b)\ns = "x.difference(y)"'), 0);
});
