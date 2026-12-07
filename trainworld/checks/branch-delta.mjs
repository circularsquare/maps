// T-5471: the branch-count gate. Net decisions (if/while/match arms/&&/||...), flag parameters and T-<id> case-log comments
// a landing adds to non-test source, from the merge base to the working tree (the file selection, rename pairing and test
// exemptions are line-limit.mjs's), after comments and string literals are stripped. Counting && / || / arms closes the dodge
// of folding an `if` into an expression. Known hole: conditions hidden in closures or lookup tables are not counted.
// agent-tree.mjs finish prints the summary line always and requires --change (T-5502); deltaVerdict says what warns or refuses.
// Run: node trainworld/checks/branch-delta.mjs [<ref>] [--change fix|feature|delete|refactor|docs|tooling] [--max-branches N]
//   with neither option it only reports.
//      node trainworld/checks/branch-delta.mjs --totals [<commit>]   absolute totals per board section as one JSON line
//      node trainworld/checks/branch-delta.mjs --gross <from> [<to>]   gross decisions and lines added/removed between two commits
//   (board/linecounts.py stores both for the twboard plots).

import { execFileSync, spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { gated, sourcePairs } from './line-limit.mjs';

export const SLACK = 3;
// refactor may shrink decisions (at most +SLACK); docs adds no logic; tooling may grow, but only outside the game (sim/, app/).
export const CHANGES = ['fix', 'feature', 'delete', 'refactor', 'docs', 'tooling'];
const GAME = /^trainworld\/(sim|app)\//;

const lang = (file) => (/\.rs$/.test(file) ? 'rust' : /\.py$/.test(file) ? 'py' : /\.(tsx?|mjs|js)$/.test(file) ? 'ts' : 'none');

// Splits source into code (comments removed, string contents blanked, newlines kept) and the comment text.
export function strip(text, file) {
  const l = lang(file);
  if (l === 'none') return { code: text, comments: '' };
  let code = '', comments = '';
  const n = text.length;
  for (let i = 0; i < n;) {
    const c = text[i];
    const two = text.slice(i, i + 2);
    if (l === 'py' ? c === '#' : two === '//') {
      let j = text.indexOf('\n', i); if (j < 0) j = n;
      comments += `${text.slice(i, j)}\n`; i = j; continue;
    }
    if (l !== 'py' && two === '/*') {
      let j = text.indexOf('*/', i + 2); j = j < 0 ? n : j + 2;
      comments += `${text.slice(i, j)}\n`; code += ' '; i = j; continue;
    }
    let close = null, from = i + 1, esc = true;
    if (l === 'py' && (text.startsWith('"""', i) || text.startsWith("'''", i))) { close = text.slice(i, i + 3); from = i + 3; }
    else if (c === '"' || (c === '`' && l === 'ts') || (c === "'" && l !== 'rust')) close = c;
    else if (l === 'rust' && c === "'") {
      // 'a' / '\n' is a char literal, 'a (a lifetime) is not
      const m = /^'(?:\\.[^']*|[^'\\])'/.exec(text.slice(i, i + 12));
      if (m) { code += "''"; i += m[0].length; continue; }
    } else if (l === 'rust' && c === 'r' && !/\w/.test(text[i - 1] ?? ' ')) {
      const m = /^r(#*)"/.exec(text.slice(i, i + 40));
      if (m) { close = `"${m[1]}`; from = i + m[0].length; esc = false; }
    }
    if (close === null) { code += c; i++; continue; }
    let j = from;
    while (j < n && !text.startsWith(close, j)) j += esc && text[j] === '\\' ? 2 : 1;
    const end = Math.min(n, j + close.length);
    code += `${close[0]}${text.slice(i, end).replace(/[^\n]/g, '')}${close[0]}`;
    i = end;
  }
  return { code, comments };
}

const count = (s, re) => (s.match(re) ?? []).length;
const flagLists = {
  rust: /\bfn\s+\w+\s*(?:<[^>]*>)?\s*\(([^)]*)\)/g,
  py: /\bdef\s+\w+\s*\(([^)]*)\)/g,
  ts: /(?:\w+|=)?\s*\(([^()]*)\)\s*(?::[^={;]*)?(?:=>|\{)/g,
};
const FLAG_PARAM = {
  rust: /:\s*bool\b/g,
  py: /:\s*bool\b|=\s*(?:True|False)\b/g,
  ts: /:\s*boolean\b|=\s*(?:true|false)\b/g,
};
const NOT_FN = /^(?:if|while|for|switch|catch)$/;

export function metrics(text, file) {
  const l = lang(file);
  if (l === 'none') return { decisions: 0, flags: 0, cases: 0 };
  const { code, comments } = strip(text, file);
  const both = count(code, /&&|\|\|/g);
  let decisions = both, flags = 0;
  if (l === 'rust') {
    decisions += count(code, /\bif\b|\bwhile\b|=>/g);
  } else if (l === 'ts') {
    decisions += count(code, /\bif\b|\bcase\b/g) + count(code, /(?<!\?)\?(?![.?:,)=])/g);
  } else {
    decisions = count(code, /\b(?:if|elif|while|and|or)\b/g);
  }
  for (const m of code.matchAll(flagLists[l] ?? /$^/g)) {
    if (NOT_FN.test(m[0].match(/\w+(?=\s*\()/)?.[0] ?? '')) continue;
    flags += count(m[1] ?? '', FLAG_PARAM[l]);
  }
  return { decisions, flags, cases: count(comments, /T-\d+/g) };
}

// pairs: [{ file, before, after }] as sourcePairs returns them. Net per metric across all of them.
export function deltaOf(pairs) {
  const d = { decisions: 0, flags: 0, cases: 0 };
  for (const p of pairs) {
    const a = metrics(p.after, p.file), b = metrics(p.before, p.file);
    for (const k of Object.keys(d)) d[k] += a[k] - b[k];
  }
  return d;
}

// Gross decisions: what files gained and what files lost, each file by its own net (a decision moved within one file is 0).
export function grossOf(pairs) {
  const g = { added: 0, removed: 0 };
  for (const p of pairs) {
    const n = metrics(p.after, p.file).decisions - metrics(p.before, p.file).decisions;
    g[n > 0 ? 'added' : 'removed'] += Math.abs(n);
  }
  return g;
}

export function branchDeltaIn(dir, files, into = 'master') {
  const pairs = sourcePairs(dir, files, into);
  return { ...deltaOf(pairs), gross: grossOf(pairs) };
}
const sign = (n) => (n > 0 ? `+${n}` : String(n));
export const deltaLine = (d) => `branch delta: decisions ${sign(d.decisions)}${d.gross ? ` (gross +${d.gross.added}/-${d.gross.removed})` : ''}, flags ${sign(d.flags)}, case-comments ${sign(d.cases)}`;

// Section slugs as board/linecounts.py groups them (first matching prefix wins).
const SECTION_PREFIX = [['trainworld/sim/src/track/', 'sim/track'], ['trainworld/sim/', 'sim/demand'], ['trainworld/app/src/map/', 'app/map'],
  ['trainworld/app/src/ui/', 'app/ui'], ['trainworld/app/', 'app/game'], ['trainworld/pipeline/', 'tools'], ['trainworld/tools/', 'tools'],
  ['trainworld/checks/', 'tools'], ['trainworld/board/', 'tools']];
export const SECTIONS = ['sim/track', 'sim/demand', 'app/map', 'app/ui', 'app/game', 'tools'];

// Absolute metrics of the gated source at a commit, per section: one ls-tree and one cat-file --batch for the whole tree.
export function totalsAt(dir, commit = 'HEAD') {
  const run = (args, input) => {
    const r = spawnSync('git', ['-C', dir, ...args], { input, maxBuffer: 1 << 30, windowsHide: true });
    if (r.status !== 0) throw new Error(`git ${args[0]} failed: ${String(r.stderr)}`);
    return r.stdout;
  };
  const wanted = [];
  for (const line of run(['ls-tree', '-r', '-z', commit, '--', 'trainworld/']).toString('utf8').split('\0')) {
    const tab = line.indexOf('\t');
    const file = line.slice(tab + 1);
    const sec = tab > 0 && gated(file) ? SECTION_PREFIX.find(([p]) => file.startsWith(p))?.[1] : undefined;
    if (sec) wanted.push({ file, sec, sha: line.slice(0, tab).split(' ')[2] });
  }
  const out = run(['cat-file', '--batch'], `${wanted.map((w) => w.sha).join('\n')}\n`);
  const sec = Object.fromEntries(SECTIONS.map((s) => [s, { decisions: 0, flags: 0, cases: 0 }]));
  const total = { decisions: 0, flags: 0, cases: 0 };
  let at = 0;
  for (const w of wanted) {
    const nl = out.indexOf('\n', at);
    const size = Number(out.toString('latin1', at, nl).split(' ')[2]);
    const m = metrics(out.toString('utf8', nl + 1, nl + 1 + size), w.file);
    at = nl + 1 + size + 1;
    for (const k of Object.keys(total)) { sec[w.sec][k] += m[k]; total[k] += m[k]; }
  }
  return { sec, total };
}

// Gated files changed between two commits: gross lines from one numstat, gross decisions from one cat-file --batch.
export function grossBetween(dir, from, to = 'HEAD') {
  const run = (args, input) => {
    const r = spawnSync('git', ['-C', dir, ...args], { input, maxBuffer: 1 << 30, windowsHide: true });
    if (r.status !== 0) throw new Error(`git ${args[0]} failed: ${String(r.stderr)}`);
    return r.stdout;
  };
  // -z numstat: "add\tdel\tpath\0", or "add\tdel\t\0old\0new\0" for a rename
  const parts = run(['diff', '--numstat', '-z', '-M', from, to, '--', 'trainworld/']).toString('utf8').split('\0');
  const files = [];
  for (let i = 0; i < parts.length; i++) {
    const m = /^(\d+|-)\t(\d+|-)\t(.*)$/s.exec(parts[i]);
    if (!m) continue;
    const [old, file] = m[3] ? [m[3], m[3]] : [parts[++i], parts[++i]];
    if (gated(file)) files.push({ file, old, add: Number(m[1]) || 0, del: Number(m[2]) || 0 });
  }
  const lines = { added: 0, removed: 0 };
  for (const f of files) { lines.added += f.add; lines.removed += f.del; }
  const specs = files.flatMap((f) => [`${from}:${f.old}`, `${to}:${f.file}`]);
  const out = specs.length ? run(['cat-file', '--batch'], `${specs.join('\n')}\n`) : Buffer.alloc(0);
  const texts = [];
  for (let at = 0; texts.length < specs.length;) {
    const nl = out.indexOf('\n', at);
    const head = out.toString('latin1', at, nl);
    if (head.endsWith(' missing')) { texts.push(''); at = nl + 1; continue; }
    const size = Number(head.split(' ')[2]);
    texts.push(out.toString('utf8', nl + 1, nl + 1 + size));
    at = nl + 1 + size + 1;
  }
  const decisions = grossOf(files.map((f, i) => ({ file: f.file, before: texts[2 * i], after: texts[2 * i + 1] })));
  return { decisions, lines };
}

// A broken count rule only warns until the net decisions pass WARN_UP_TO. Game source under tooling is a wrong label, not a
// count, so it refuses at any size.
export const WARN_UP_TO = 10;

// -> { refuse, warnings }: why a delta breaks the rule for the change kind (neither when change is unset and no budget is
// given). files: the changed paths, which only tooling reads.
export function deltaVerdict(d, { change, maxBranches, files = [] } = {}) {
  const kind = change ?? (maxBranches == null ? null : 'feature');
  const out = [], refuse = [], warnings = [];
  if (kind === 'fix') {
    if (d.decisions > SLACK) out.push(`a fix may add at most ${SLACK} decisions, this adds ${d.decisions}`);
    if (d.flags > 0) out.push(`a fix may not add flag parameters, this adds ${d.flags}`);
    if (d.cases > 0) out.push(`a fix may not add T-<id> case-log comments, this adds ${d.cases}`);
  } else if (kind === 'delete') {
    if (d.decisions >= 0) out.push(`a delete must remove decisions, net ${sign(d.decisions)}`);
  } else if (kind === 'refactor') {
    if (d.decisions > SLACK) out.push(`a refactor may add at most ${SLACK} decisions, this adds ${d.decisions}`);
  } else if (kind === 'docs') {
    if (d.decisions > SLACK) out.push(`a docs change may add at most ${SLACK} decisions, this adds ${d.decisions}`);
    if (d.flags > 0) out.push(`a docs change may not add flag parameters, this adds ${d.flags}`);
  } else if (kind === 'tooling') {
    const game = files.filter((f) => GAME.test(f) && gated(f));   // source only: a tree carries the main tree's game json copies
    if (game.length) refuse.push(`tooling may not change sim/ or app/ (${game.slice(0, 3).join(', ')}${game.length > 3 ? ', ...' : ''}): use fix, feature, refactor or delete`);
  } else if (kind === 'feature') {
    if (maxBranches == null) out.push(`this feature has no --max-branches, net ${sign(d.decisions)} decisions`);
    else if (d.decisions > maxBranches + SLACK) out.push(`this feature is granted ${maxBranches} decisions (+${SLACK} slack), it adds ${d.decisions}`);
  }
  (d.decisions > WARN_UP_TO ? refuse : warnings).push(...out);
  return { refuse, warnings };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const opt = (name) => { const i = args.indexOf(name); return i < 0 ? undefined : args.splice(i, 2)[1]; };
  const ti = args.indexOf('--totals');
  if (ti >= 0) {
    console.log(JSON.stringify(totalsAt(path.resolve(fileURLToPath(new URL('../..', import.meta.url))), args[ti + 1] ?? 'HEAD')));
    process.exit(0);
  }
  const gi = args.indexOf('--gross');
  if (gi >= 0) {
    console.log(JSON.stringify(grossBetween(path.resolve(fileURLToPath(new URL('../..', import.meta.url))), args[gi + 1], args[gi + 2] ?? 'HEAD')));
    process.exit(0);
  }
  const change = opt('--change');
  const mb = opt('--max-branches');
  const into = args[0] ?? 'master';
  if (change && !CHANGES.includes(change)) { console.error(`--change must be one of ${CHANGES.join('|')}`); process.exit(2); }
  const dir = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
  const git = (...a) => execFileSync('git', ['-C', dir, ...a], { encoding: 'utf8', windowsHide: true }).split('\n').filter(Boolean);
  const base = git('merge-base', into, 'HEAD')[0];
  const files = [...new Set([...git('diff', '--name-only', base), ...git('ls-files', '--others', '--exclude-standard')])];
  const d = branchDeltaIn(dir, files, into);
  console.log(deltaLine(d));
  const { refuse, warnings } = deltaVerdict(d, { change, maxBranches: mb == null ? undefined : Number(mb), files });
  for (const w of warnings) console.error(`warning: ${w}`);
  if (refuse.length) { console.error(refuse.join('\n')); process.exit(1); }
}
