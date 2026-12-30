// T-5701: the source gates of a landing (2,000-line limit, no window on her screen, no raw shapely set operation in
// pipeline/, no raw file swap in pipeline/, tools/ or checks/ Python, no raw track writes in sim tests,
// doc state when SPEC.md or docs/ change, test rules when sim/app/rules change, ## Deletes when given),
// one copy for agent-tree.mjs and for a worker's run in its own tree before it reports.
// Reads only. --change only labels the landing's ledger row.
// Run: node trainworld/checks/gates.mjs [--into <ref>] [--change fix|feature|delete|refactor|docs|tooling] [--deletes <file with ## Deletes>]

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { changedFiles, gated, isTest, lineLimitPairs, lineLimitMessage, sourcePairs } from './line-limit.mjs';
import { deletesIn } from './deletes.mjs';
import { checkDoc, checksTrackRules, MAX_TESTS, parseDoc, pointerFile, RUST_QUOTED, trackFile, TRACK_RULES, unnamedTrackTests, unpointedNewTests, wordCount } from './track-rules.mjs';
import { pythonExe } from './cores.mjs';
import { saveLevel } from './lib/save-level.mjs';

export const CHANGES = ['fix', 'feature', 'delete', 'refactor', 'docs', 'tooling'];
export const GATE_FLAGS = { '--change': 'change', '--deletes': 'deletes' };

// -> why the gate options are unusable, or ''
export function gateProblem(gate) {
  return !gate.change || CHANGES.includes(gate.change) ? '' : `--change takes ${CHANGES.join('|')} (got "${gate.change}")`;
}

// comments and strings, blanked before a search so prose and quoted code don't count
const PY_QUOTED = /#.*|("""|''')[\s\S]*?\1|(["'])(?:\\.|(?!\2)[^\\\n])*\2/g;
const JS_QUOTED = /\/\/.*|\/\*[\s\S]*?\*\/|(["'])(?:\\.|(?!\1)[^\\\n])*\1|`(?:\\.|[^`\\])*`/g;
// not after a dot: /re/.exec( starts no process
const STARTS = /(?<![.\w$])(?:(?:spawn|exec|execFile)(?:Sync)?|fork)\(/g;
const windowFile = (f) => f.endsWith('.py') || /^trainworld\/(tools|checks)\/.*\.m?js$/.test(f);

// -> how many places in the file could open a window: DETACHED_PROCESS (.py), a process start without windowsHide (JS)
export function windowRisks(file, text) {
  if (file.endsWith('.py')) return (text.replace(PY_QUOTED, "''").match(/\bDETACHED_PROCESS\b/g) ?? []).length;
  const code = text.replace(JS_QUOTED, "''");
  return [...code.matchAll(STARTS)].filter((m) => {
    let end = m.index + m[0].length;
    for (let depth = 1; depth && end < code.length; end++) depth += code[end] === '(' ? 1 : code[end] === ')' ? -1 : 0;
    return !code.slice(m.index, end).includes('windowsHide');
  }).length;
}

// only what the change adds: an older call without the flag doesn't block a landing that edits its file
function windowGate(pairs) {
  const bad = pairs(windowFile).filter((p) => windowRisks(p.file, p.after) > windowRisks(p.file, p.before));
  if (bad.length) {
    throw new Error(`nothing may open a window on Anita's screen, so nothing was landed or changed:\n${bad.map((p) => `  ${p.file}`).join('\n')}\n`
      + 'Give each new spawn/exec call windowsHide: true in the call itself; in Python use creationflags=subprocess.CREATE_NO_WINDOW, never DETACHED_PROCESS.');
  }
}

// T-5795: pipeline/geom.py owns every set operation on shapes, which keeps a rebuild from stopping on a GEOS refusal
const SHAPE_SET_OPS = 'intersection|difference|union|symmetric_difference';
const SHAPE_BULK_OPS = 'union_all|unary_union|coverage_union_all|coverage_union|intersection_all|symmetric_difference_all|clip_by_rect';
const RAW_SHAPE_OP = new RegExp([
  // any module or object's bulk union or clip: shapely.ops.unary_union, an alias's union_all, a GeoSeries' union_all
  String.raw`(?<!\w)(?:${SHAPE_BULK_OPS})\(`,
  // a two-shape method or module call; a Python set's own (set(..).union, frozenset.union) is let through
  String.raw`(?<!\b(?:frozen)?set(?:\([^()]*\))?)\.(?:${SHAPE_SET_OPS})\(`,
  // an import that would let a bare name run one: from shapely import difference
  String.raw`\bfrom shapely(?:\.\w+)* import [^\n]*\b(?:${SHAPE_SET_OPS}|${SHAPE_BULK_OPS})\b`,
].join('|'), 'g');
const shapeOpFile = (f) => /^trainworld\/pipeline\/.*\.py$/.test(f) && !/(^|\/)(geom|test_[^/]*)\.py$/.test(f);

// -> how many raw shapely set operations (or Python set methods, which read the same) the Python source holds
export function rawShapeOps(text) {
  return (text.replace(PY_QUOTED, "''").match(RAW_SHAPE_OP) ?? []).length;
}

// only what the change adds, as windowGate
function shapeOpGate(pairs) {
  const bad = pairs(shapeOpFile).filter((p) => rawShapeOps(p.after) > rawShapeOps(p.before));
  if (bad.length) {
    throw new Error(`a raw shapely set operation in pipeline/, so nothing was landed or changed:\n${bad.map((p) => `  ${p.file}`).join('\n')}\n`
      + 'Cut, join and clip shapes through pipeline/geom.py (overlay(a, op, b), unite(shapes), clip(g, *box), holds(a, pred, b));\n'
      + 'it retries what GEOS refuses and keeps an area polygons only. A Python set uses | & - , or set(xs).union(*more).');
  }
}

// T-6185: pipeline/shared_lock.py owns every swap of a file into place, the one rename a reader holding the file can't refuse
const RAW_SWAP = new RegExp([
  String.raw`\bos\.(?:replace|rename)\(`,
  String.raw`\bshutil\.move\(`,
  // a Path's replace or rename: one positional argument (str.replace always takes two; df.rename(columns=...) is let through)
  String.raw`\.(?:replace|rename)\(\s*[^,()=\s][^,()=]*(?:\([^()]*\)[^,()=]*)*\)`,
].join('|'), 'g');
const swapFile = (f) => /^trainworld\/(pipeline|tools|checks)\/.*\.py$/.test(f) && !/(^|\/)(shared_lock|test_[^/]*)\.py$/.test(f);

// -> how many raw swaps (os.replace, os.rename, shutil.move, Path.replace/rename) the Python source holds
export function rawSwaps(text) {
  return (text.replace(PY_QUOTED, "''").match(RAW_SWAP) ?? []).length;
}

// only what the change adds, as windowGate
function swapGate(pairs) {
  const bad = pairs(swapFile).filter((p) => rawSwaps(p.after) > rawSwaps(p.before));
  if (bad.length) {
    throw new Error(`a raw file swap, so nothing was landed or changed:\n${bad.map((p) => `  ${p.file}`).join('\n')}\n`
      + 'Swap a finished file into place with pipeline/shared_lock.py: write_atomic(path, data), staged(path) or replace_atomic(part, path),\n'
      + 'which a reader holding the old file (a dev server, a game check) can\'t refuse; a new folder goes to a fresh name with publish_dir(part, dest).\n'
      + 'A pandas .replace(x) or .rename(x) is no file swap: pass its argument by keyword (to_replace=x, mapper=x).');
  }
}

// T-7121: workers/clockSaves.ts owns page navigations (reloadIntoGame, toStartMenu, switchGame)
const RAW_NAVIGATION = /\blocation\.(?:(?:reload|replace|assign)\s*\(|href\s*=(?!=))/g;
const navigationFile = (f) => /^trainworld\/app\/src\/.*\.[cm]?[jt]sx?$/.test(f)
  && f !== 'trainworld/app/src/workers/clockSaves.ts';

export function rawNavigations(text) {
  return (text.replace(JS_QUOTED, "''").match(RAW_NAVIGATION) ?? []).length;
}

// only what the change adds, as shapeOpGate
function navigationGate(pairs) {
  const bad = pairs(navigationFile).filter((p) => rawNavigations(p.after) > rawNavigations(p.before));
  if (bad.length) {
    throw new Error(`a raw navigation in app/src/, so nothing was landed or changed:\n${bad.map((p) => `  ${p.file}`).join('\n')}\n`
      + "the page's game lives in reloadTarget(): go through reloadIntoGame, toStartMenu or switchGame (workers/clockSaves.ts)");
  }
}

export function rawTrackWrites(text) {
  const code = text.replace(RUST_QUOTED, ' ');
  let count = code.match(/\bTrackRec\s*\{|\bTracks\s*::\s*from_recs\s*\(/g)?.length ?? 0;
  for (const m of code.matchAll(/\bOp\s*::\s*Edge\s*\{|\.\s*net\s*\.\s*(?:set_edge\s*\(|edge_recs\s*\[)/g)) {
    const start = m.index + m[0].length;
    const open = m[0].at(-1);
    const close = { '{': '}', '[': ']', '(': ')' }[open];
    let end = start;
    for (let depth = 1; depth && end < code.length; end++) depth += code[end] === open ? 1 : code[end] === close ? -1 : 0;
    const body = code.slice(start, end - 1);
    if (open === '[') {
      if (/^\s*=(?!=|>)/.test(code.slice(end))) count++;
      continue;
    }
    if (open === '(') {
      if (/,\s*Some\s*\(/.test(body)) count++;
      continue;
    }
    if (!/\bdata\s*:\s*Some\s*\(/.test(body) || /\bSome\s*\(\s*_\s*\)|\bref\b/.test(body)) continue;
    if (/(?:\blet|\bmatches!\s*\([^;)]*,)\s*$/.test(code.slice(0, m.index))) continue;
    if (/^\s*(?:=(?!=)|if\b|\|)/.test(code.slice(end))) continue;
    count++;
  }
  return count;
}

const trackWriteFile = (f) => /^trainworld\/sim\/src\/.*\.rs$/.test(f) && isTest(f) && f !== 'trainworld/sim/src/track/wasm/tests/util.rs';
function trackWriteGate(pairs) {
  const bad = pairs(trackWriteFile).filter((p) => rawTrackWrites(p.after) > rawTrackWrites(p.before));
  if (bad.length) {
    throw new Error('New raw track write in ' + bad.map((p) => p.file).join(', ')
      + '. Lay track with test_util::lay_piece(&net, id, data) or the player tools (add_route, set_tracks_way, add_track).'
      + ' For an older save shape use test_util::from_old_save(id, data).');
  }
}

function conversionLevels(text) {
  const code = text.replace(RUST_QUOTED, ' ');
  const levels = new Map();
  for (const [, name, value] of code.matchAll(/\bconst\s+(\w+_LEVEL)\s*:\s*u32\s*=\s*(\d[\d_]*)(?:u32)?\s*;/g)) {
    // TWT7 versions its body independently of the save.
    if (/(?:^|_)BODY_LEVEL$/.test(name)) continue;
    levels.set(name, Number(value.replaceAll('_', '')));
  }
  return levels;
}

function saveLevelGate(dir, sources) {
  const save = sources.find(p => p.file === 'trainworld/sim/src/track/save.rs');
  if (!save) return;
  const old = conversionLevels(save.before);
  let level;
  for (const [name, value] of conversionLevels(save.after)) {
    if (old.get(name) === value) continue;
    level ??= saveLevel(dir);
    if (value === level) continue;
    const risk = value < level ? `saves made at level ${value} would skip this conversion`
      : `saves made at level ${level} would repeat this conversion`;
    throw new Error(`${save.file}: ${name} is ${value}, expected ${level}. With this value, ${risk}.`);
  }
}

// -> whether SPEC.md or docs/ changed (and passed)
const stateDoc = f => /^trainworld\/(SPEC\.md|docs\/[^/]*\.md)$/.test(f);
function docGate(dir, docs) {
  if (!docs.length) return false;
  if (!fs.existsSync(path.join(dir, 'trainworld/SPEC.md'))) throw Error('SPEC.md missing');
  const r = spawnSync(pythonExe(), [path.join(dir, 'trainworld', 'checks', 'doc_lint.py'), '--pairs'],
    { input: JSON.stringify(docs), encoding: 'utf8', windowsHide: true });
  if (r.status !== 0) {
    throw new Error(`the doc check failed, so nothing was landed or changed:\n${(r.stdout || r.stderr || String(r.error)).trim()}\n`
      + 'The docs say what is true now: rewrite the section instead of adding an Update paragraph, and give a section over 150 lines subheadings.');
  }
  return true;
}

function trackRulesGate(dir, files, pairs) {
  if (!checksTrackRules(files)) return false;
  const root = path.join(dir, 'trainworld');
  const docFile = path.join(dir, TRACK_RULES);
  const text = fs.existsSync(docFile) ? fs.readFileSync(docFile, 'utf8') : null;
  const bad = text === null ? ['docs/track-rules.md missing'] : checkDoc(text, root);
  if (bad.length) {
    throw new Error(`the track rules check failed, so nothing was landed or changed:\n${bad.map((m) => `  ${m}`).join('\n')}\n`
      + 'A row is one sentence of at most 30 words with at most one condition, and its Code and Check name files and symbols that exist.');
  }
  const rows = parseDoc(text);
  if (files.some(f => f === TRACK_RULES || trackFile(f))) {
    const [doc] = pairs(f => f === TRACK_RULES);
    const { before, after } = unnamedTrackTests(dir, pairs(trackFile), doc ? parseDoc(doc.before) : rows, rows);
    if (after.length > before.length) {
      const old = new Set(before);
      throw new Error(`Track tests that no rule row names went from ${before.length} to ${after.length}, and that number may only go down. `
        + `New or taken off their row: ${after.filter(name => !old.has(name)).join(', ')}.\n`
        + 'Add each one\'s case to a test already there, or delete a test it replaces. Or name it in the Check cell of the docs/track-rules.md row it proves: '
        + `a row names at most ${MAX_TESTS}, so for one more, merge one of them into another or delete it. Taking a test off its row doesn't help, `
        + 'and service, capacity, boarding and bus tests count too.');
    }
  }
  if (files.some(pointerFile)) {
    const missing = unpointedNewTests(pairs(pointerFile), rows, root);
    if (missing.length) throw new Error(`New tests with no rule pointer: ${missing.map(t => t.file === t.name ? t.file : t.file + ' ' + t.name).join(', ')}. `
      + 'In the comment directly above each test (the top comment for an app test file), name the section whose rule it checks '
      + 'as docs/<file>.md "<Heading>" or SPEC.md "<Heading>". Track tests go in a docs/track-rules.md row’s Check cell instead.');
  }
  return wordCount(text);
}

// Broad targets after :has() can make a tool-tag insertion restyle every station label.
const cssFile = f => f.endsWith('.css');
function cssGate(pairs) {
  for (const { file, after } of pairs(cssFile)) {
    const css = after.replace(/\/\*[\s\S]*?\*\//g, '');
    for (const match of css.matchAll(/:has\(/gi)) {
      let end = match.index + match[0].length;
      for (let depth = 1; depth && end < css.length; end++) {
        if (css[end] === '(') depth++;
        if (css[end] === ')') depth--;
      }
      const tail = css.slice(end).split(/[,{}]/, 1)[0];
      if (/(?:\s|[>+~])(?:\*|:first-child|[a-z][\w-]*)(?=[:\s>+~]|$)/i.test(tail)) {
        throw new Error(file + ': broad selector after :has() in ' + css.slice(match.index, end) + tail.trimEnd()
          + '. Put a class on the target and select it directly to avoid page-wide restyles.');
      }
    }
  }
}

// -> the summary line; throws on a failed gate. gate: GATE_FLAGS' options, or null (no ## Deletes check).
export function sourceGates(dir, files, into, gate) {
  const checks = [gated, windowFile, cssFile, shapeOpFile, swapFile, navigationFile, trackWriteFile, stateDoc, trackFile, pointerFile];
  const sources = sourcePairs(dir, files, into, f => checks.some(keep => keep(f)));
  const pairs = keep => sources.filter(p => keep(p.file));
  const limited = pairs(gated);
  const long = lineLimitPairs(limited);
  if (long.length) throw new Error(lineLimitMessage(long));
  windowGate(pairs);
  cssGate(pairs);
  shapeOpGate(pairs);
  swapGate(pairs);
  navigationGate(pairs);
  trackWriteGate(pairs);
  saveLevelGate(dir, sources);
  const docs = docGate(dir, pairs(stateDoc));
  const trackRules = trackRulesGate(dir, files, pairs);
  if (gate?.deletes) {
    const file = [path.resolve(dir, gate.deletes), path.resolve(gate.deletes)].find((f) => fs.existsSync(f));
    if (!file) throw new Error(`--deletes ${gate.deletes}: no such file`);
    const dbad = deletesIn(dir, limited, fs.readFileSync(file, 'utf8'));
    if (dbad.length) throw new Error(`the deletes check failed, so nothing was landed or changed:\n${dbad.map((b) => `  ${b}`).join('\n')}`);
  }
  return `line limit ok, no new windows, no raw shape ops, no raw swaps, no raw track writes${docs ? ', docs ok' : ''}${trackRules ? `, track rules ok (${trackRules} words)` : ''}${gate?.deletes ? ', deletes ok' : ''}`;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const gate = { into: 'master' };
  const flags = { ...GATE_FLAGS, '--into': 'into' };
  const usage = (m) => { console.error(m); process.exit(2); };
  for (let i = 0; i < args.length; i += 2) {
    if (!flags[args[i]] || args[i + 1] === undefined) usage(`usage: gates.mjs [--into <ref>] [--change <kind>] [--deletes <file>] (at "${args[i]}")`);
    gate[flags[args[i]]] = args[i + 1];
  }
  const problem = gateProblem(gate);
  if (problem) usage(problem);
  const dir = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
  try {
    console.log(`gates ok: ${sourceGates(dir, changedFiles(dir, gate.into), gate.into, gate)}`);
  } catch (e) {
    console.error(`${e.message}\nFix it before you report; if it can't be fixed, say why in your report (only the orchestrator overrides a gate).`);
    process.exit(1);
  }
}
