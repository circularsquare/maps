// Who holds which trainworld file (T-5761, T-6061): each open tree (a board agent with a tree) holds the files it changed (committed,
// uncommitted or untracked, against its merge base with master, unless its text is master's now) and, until its agent reports the
// code written, the files declared for it at launch; the main tree holds its uncommitted and untracked files. Two owners may hold one code file (.rs, .ts/.tsx/.mjs/.js) only when no named part (function,
// item, `use`, or `top`) is held by both: declare `path#fn1#fn2` (`#use` for use/import lines, `#top` for what stands above the first item) or `path#*` for a whole file (bare code files
// and folders are refused at launch; an unknown name or stored bare path counts as the whole file). The flat message files
// (l10n-write.mjs isKeyed) clash by key: `path#key`, the file alone holding only the keys the tree has changed, `path#*` all.
//   node trainworld/checks/overlap.mjs startable                      stdin [{tree, entries}]: each plan's launch blocks, and the
//                                                                     earlier items it would be refused after (tasks.py Up next)
//   node trainworld/checks/overlap.mjs [--json]                       the clashes now (board/watch.py prints them as "clash:")
//   node trainworld/checks/overlap.mjs launch <tree> [--files a,b#f]  why a new tree may not start (tasks.py launch); exit 1 when refused
//   node trainworld/checks/overlap.mjs declare --files a,b#f          a plan's file list as --files takes it, as JSON (brief.py)
//   node trainworld/checks/overlap.mjs unplanned                      non-doc, non-test files/parts each declared board tree changed outside its --files, as JSON
//   node trainworld/checks/overlap.mjs work <tree>...                 the named trees with work a landing would take, as JSON
// agent-tree.mjs finish and land refuse up front when the main tree's dirty files meet the landing (mainBlockers).
// The owners and their parts are read from git on every call, never stored, so they can't go stale; only the declaration sits on the board row.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { changedKeys, isKeyed } from './l10n-write.mjs';
import { blobs, changedFiles, isTest } from './line-limit.mjs';
import { maps as twMaps } from './twpaths.mjs';

// Files trees change without planning to (the save format, the worker allowlist): a launch that declares no
// files is refused while another owner holds one of these.
export const HOTSPOTS = [
  'trainworld/sim/src/track/save.rs', 'trainworld/sim/src/track/save/encode.rs', 'trainworld/sim/src/track/save/decode.rs',
  'trainworld/sim/src/track/save/blocks.rs', 'trainworld/sim/src/track/save/blocks/early.rs',
  'trainworld/sim/src/track/save/blocks/mid.rs', 'trainworld/sim/src/track/save/blocks/late.rs',
  'trainworld/sim/src/track/net.rs', 'trainworld/tools/worker_allowlist.py',
];
export const CHANGELOG = 'trainworld/changelog/next.json';
export const MAIN = 'the main tree';

const git = (cwd, ...args) => execFileSync('git', ['-C', cwd, ...args], { encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });

// The main tree's uncommitted game json, copied into a new tree (agent-tree.mjs copyGameJson). The record lives in the tree's git
// dir (never committed): the files copied and a hash of each copy, so a copy is told from the agent's own edit. agent-tree.mjs new
// writes it last and nothing removes it, so it also says the tree is made.
export const copiedFile = (dir) => path.join(git(dir, 'rev-parse', '--absolute-git-dir').trim(), 'tw-copied-game-json.json');
export const sha = (p) => createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const copiedRecord = (dir) => { try { return JSON.parse(fs.readFileSync(copiedFile(dir), 'utf8')); } catch { return {}; } };
export function copiedUnedited(dir) {
  return Object.entries(copiedRecord(dir)).filter(([rel, hash]) => fs.existsSync(path.join(dir, rel)) && sha(path.join(dir, rel)) === hash).map(([rel]) => rel);
}
// T-5841: the copies whose bytes are the main tree's file now, so removing the tree loses nothing of them (an unedited copy the
// main tree has changed since is not one).
export function copiedAsMain(dir, root = twMaps()) {
  const same = (a, b) => { try { return fs.readFileSync(a).equals(fs.readFileSync(b)); } catch { return false; } };
  return Object.keys(copiedRecord(dir)).filter((rel) => same(path.join(dir, rel), path.join(root, rel)));
}
// The files among `files` whose text in the tree is not master's, line ends aside (absent on both sides is the same too).
// latin1 keeps every byte, so binary files compare exactly.
function unlikeMaster(dir, files) {
  const lf = (text) => text && text.replaceAll('\r\n', '\n');   // null (absent) and undefined (unreadable) pass through
  const now = (rel) => { try { return fs.readFileSync(path.join(dir, rel), 'latin1'); } catch (e) { return e.code === 'ENOENT' ? null : undefined; } };
  const master = blobs(dir, 'master', files, 'latin1');
  return files.filter((f, i) => lf(now(f)) !== lf(master[i]));
}
// A tree's own work under trainworld/: unedited copies, copies of master's file and the changelog (moved item by item at
// landing) are not it.
export function treeFiles(dir) {
  const drop = new Set(copiedUnedited(dir));
  return unlikeMaster(dir, changedFiles(dir).filter((f) => f.startsWith('trainworld/') && !drop.has(f) && f !== CHANGELOG));
}
// The main tree's uncommitted and untracked files under trainworld/ (each file of an untracked folder, both names of a rename).
export function mainDirty(root = twMaps()) {
  if (!fs.existsSync(path.join(root, '.git'))) return [];
  const parts = git(root, 'status', '--porcelain', '-z', '--untracked-files=all', '--', 'trainworld').split('\0');
  const out = [];
  for (let i = 0; i < parts.length; i++) {
    const e = parts[i];
    if (e.length < 4) continue;
    out.push(e.slice(3));
    if (/^[RC]/.test(e)) out.push(parts[++i]);
  }
  return out.filter((f) => f && f !== CHANGELOG);
}

// A declared path names a file (for code files: #fn1#fn2 or #* for the whole file; no folders), written from trainworld/ or from the maps root.
export const normPath = (p) => { const s = p.trim().replace(/\\/g, '/').replace(/^\.\//, ''); return s.startsWith('trainworld/') ? s : `trainworld/${s}`; };
export function declEntry(entry) {
  const [raw, ...rest] = String(entry).split('#');
  const fns = rest.map((s) => s.trim()).filter(Boolean);
  const file = normPath(raw);
  return { file, fns: fns.includes('*') ? null : fns.length || isKeyed(file) ? [...new Set(fns)] : null };
}
const isDirOnDisk = (p) => { try { return fs.statSync(p).isDirectory(); } catch { return false; } };
export function declProblems(declared, root = twMaps()) {
  const out = [];
  for (const entry of declared) {
    const [raw, ...rest] = String(entry).split('#');
    const file = normPath(raw);
    if (isDoc(file)) continue;
    const p = file.replace(/^trainworld\//, '');
    if (file.endsWith('/') || isDirOnDisk(path.join(root, file))) {
      const dir = p.endsWith('/') ? p : `${p}/`;
      out.push(`${p} is a folder: name its files (code files as ${dir}x.rs#fn1#fn2, or #* for a whole file)`);
      continue;
    }
    const parts = rest.map((s) => s.trim()).filter(Boolean);
    if (supportsParts(file) && !parts.length) {
      out.push(`${p} is a code file: declare the functions it edits as ${p}#fn1#fn2, or ${p}#* to hold the whole file`);
    }
  }
  return out;
}
// Docs and markdown files never count as overlap between trees (T-6049; landings still check mainBlockers).
export const isDoc = (f) => { const p = declEntry(f).file.toLowerCase(); return p.endsWith('.md') || p.startsWith('trainworld/docs/') || p.startsWith('trainworld/wiki/'); };
// Docs, and the changelog (landing moves it item by item), never make two owners clash.
const neverClashes = (f) => isDoc(f) || declEntry(f).file === CHANGELOG;

const RS_MOD = '(?:pub(?:\\([^)]*\\))?\\s+)?(?:(?:async|const|unsafe|extern(?:\\s+"[^"]*")?)\\s+)*';
const RS_ITEM = new RegExp(`^( {0,4})${RS_MOD}(?:fn|struct|enum|union|trait|mod|macro_rules!)\\s+([A-Za-z_]\\w*)`);
const RS_VALUE = /^( {0,4})(?:pub(?:\([^)]*\))?\s+)?(?:static\s+(?:mut\s+)?|const\s+)([A-Za-z_]\w*)\s*:/;
// Parts with no name of their own: the import lines, and whatever stands above the file's first item.
const UNNAMED = ['use', 'top'];
const RS_BLOCK =/^(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:impl|trait|mod)\b/;
const RS_COL0_FN = new RegExp(`^${RS_MOD}fn\\s+[A-Za-z_]\\w*`);
const RS_USE = /^(?:(?:pub(?:\([^)]*\))?\s+)?use\b|(?:pub(?:\([^)]*\))?\s+)?mod\s+[A-Za-z_]\w*\s*;)/;
const JS_ITEM = /^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?|class|const|let|var|interface|type|enum)\s+([A-Za-z_$][\w$]*)/;
const JS_USE = /^import\b/;

const stripComment = (line) => line.replace(/\/\/.*$/, '').trimEnd();
const isRs = (file) => /\.rs$/i.test(file);
const isJs = (file) => /\.(?:tsx?|m?js)$/i.test(file);
const supportsParts = (file) => isRs(file) || isJs(file);
const isUseLine = (line, file) => (isRs(file) ? RS_USE.test(line) : isJs(file) ? JS_USE.test(line) : false);
const isAttrOrComment = (line) => {
  const s = line.trim();
  return !s || s.startsWith('//') || s.startsWith('/*') || s.startsWith('*') || s.startsWith('*/') || s.startsWith('#[') || s.startsWith('@');
};

export function itemName(line, file) {
  if (isRs(file)) {
    const value = RS_VALUE.exec(line);
    if (value) return value[2];
    const m = RS_ITEM.exec(line);
    return m && !stripComment(line).endsWith(';') ? m[2] : null;
  }
  if (isJs(file)) {
    const m = JS_ITEM.exec(line);
    return m ? m[1] : null;
  }
  return null;
}

// Per-line item names, applying the .rs 4-space rule: indented items count only inside a col-0 impl/trait/mod, not inside a col-0 fn.
function lineItems(lines, file) {
  const rs = isRs(file);
  let inBlock = false;
  return lines.map((line) => {
    if (rs && !line.startsWith(' ')) {
      const clean = stripComment(line);
      if (RS_BLOCK.test(line) && !clean.endsWith(';')) inBlock = true;
      else if (RS_COL0_FN.test(line) || clean === '}') inBlock = false;
    }
    const name = itemName(line, file);
    if (!name || (rs && line.startsWith(' ') && !inBlock)) return null;
    return name;
  });
}

export function fileItems(text, file) {
  if (!supportsParts(file)) return new Set();
  const out = new Set();
  for (const name of lineItems(text.split(/\r?\n/), file)) if (name) out.add(name);
  return out;
}

// Named parts of `file` changed in `dir` against its merge base with master, or null for the whole file.
export function partsOf(dir, file) {
  if (!dir || !(supportsParts(file) || isKeyed(file))) return null;
  const full = path.join(dir, file);
  if (!fs.existsSync(full)) return null;
  if (isKeyed(file)) {
    try {
      const base = git(dir, 'merge-base', 'master', 'HEAD').trim();
      const before = git(dir, 'ls-tree', base, '--', file) ? git(dir, 'show', `${base}:${file}`) : '{}';
      const keys = changedKeys(before, fs.readFileSync(full, 'utf8'));
      return keys.size ? keys : null;
    } catch { return null; }
  }
  let diff;
  try {
    const base = git(dir, 'merge-base', 'master', 'HEAD').trim();
    diff = git(dir, 'diff', '-U0', base, '--', file);
  } catch { return null; }
  if (!diff || /^(?:new file mode|deleted file mode|rename from|Binary files) /m.test(diff)) return null;
  const lines = fs.readFileSync(full, 'utf8').split(/\r?\n/);
  const items = lineItems(lines, file);
  const parts = new Set();
  const hunks = [];
  let cur = null;
  for (const raw of diff.split(/\r?\n/)) {
    const hm = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@/.exec(raw);
    if (hm) {
      cur = { newStart: Number(hm[1]), newCount: hm[2] === undefined ? 1 : Number(hm[2]), nextIdx: Number(hm[1]) - 1, added: [], deleted: [] };
      hunks.push(cur);
    } else if (cur) {
      if (raw.startsWith('+') && !raw.startsWith('+++')) cur.added.push({ text: raw.slice(1), idx: cur.nextIdx++ });
      else if (raw.startsWith('-') && !raw.startsWith('---')) cur.deleted.push(raw.slice(1));
    }
  }
  if (!hunks.length) return null;
  for (const h of hunks) {
    let sawUse = false;
    const otherAdded = [];
    const otherDeleted = [];
    for (const a of h.added) (isUseLine(a.text, file) ? (sawUse = true) : otherAdded.push(a));
    for (const d of h.deleted) (isUseLine(d, file) ? (sawUse = true) : otherDeleted.push(d));
    if (sawUse) parts.add('use');
    if (!otherAdded.length && !otherDeleted.length) continue;
    for (const a of otherAdded) if (items[a.idx]) parts.add(items[a.idx]);
    for (const d of otherDeleted) { const nm = itemName(d, file); if (nm) parts.add(nm); }
    const firstCode = otherAdded.find((a) => !isAttrOrComment(a.text));
    const startIdx = firstCode ? firstCode.idx : otherAdded.length ? otherAdded[0].idx : h.newStart - 1;
    let above = null;
    for (let i = Math.min(startIdx, lines.length - 1); i >= 0; i--) if (items[i]) { above = items[i]; break; }
    const lastNonBlank = (arr) => { for (let i = arr.length - 1; i >= 0; i--) if (arr[i].trim()) return arr[i]; return ''; };
    const lastChanged = lastNonBlank(otherAdded.map((a) => a.text)) || lastNonBlank(otherDeleted);
    let below = null;
    if (lastChanged && isAttrOrComment(lastChanged)) {
      const endIdx = h.newCount > 0 ? h.newStart - 1 + h.newCount : h.newStart;
      for (let i = Math.max(0, endIdx); i < lines.length; i++) {
        if (items[i]) { below = items[i]; break; }
        if (!isAttrOrComment(lines[i])) break;
      }
    }
    if (above) parts.add(above);
    if (below) parts.add(below);
    const onlyMeta = otherAdded.every((a) => isAttrOrComment(a.text)) && otherDeleted.every(isAttrOrComment);
    if (!above && !(below && onlyMeta)) {
      if (!items.some(Boolean)) return null;   // no parts to stand apart from
      parts.add('top');
    }
  }
  return parts.size ? parts : null;
}

const unionParts = (a, b) => (a === null || b === null ? null : new Set([...a, ...b]));
// What two holders of one file both hold: [] for nothing, null when a whole file is involved. An empty set (a message file
// only named) holds nothing.
function sharedParts(a, b) {
  if (a?.size === 0 || b?.size === 0) return [];
  return a === null || b === null ? null : [...a].filter((p) => b.has(p)).sort();
}

const masterText = (root, file) => { try { return git(root, 'show', `master:${file}`); } catch { return null; } };

function masterItems(root, file, cache) {
  if (cache.has(file)) return cache.get(file);
  if (!supportsParts(file)) { cache.set(file, null); return null; }
  const text = masterText(root, file);
  const res = text === null ? null : fileItems(text, file);
  cache.set(file, res);
  return res;
}

function resolveDecl(fns, file, root, cache) {
  if (!fns) return { parts: null, unknown: [] };
  if (isKeyed(file)) return { parts: new Set(fns), unknown: [] };   // a key may be new
  const known = masterItems(root, file, cache);
  if (!known) return { parts: null, unknown: [] };
  const unknown = fns.filter((n) => !UNNAMED.includes(n) && !known.has(n));
  return unknown.length ? { parts: null, unknown } : { parts: new Set(fns), unknown: [] };
}

// Resolve against the same master snapshot used for function ownership, including files absent from the working tree.
function masterListing(root) {
  const tracked = new Set(), folders = new Set();
  for (const row of git(root, 'ls-tree', '-rtz', 'master', '--', 'trainworld').split('\0')) {
    if (!row) continue;
    const [metadata, file] = row.split('\t');
    (metadata.includes(' tree ') ? folders : tracked).add(file);
  }
  return { tracked, folders };
}

export function declarable(entries, root = twMaps(), { tracked, folders } = masterListing(root)) {
  const byFile = new Map();
  const refused = [], bare = [], added = [], left = [], tests = [], files = [], docs = [];
  for (const entry of entries) {
    let { file, fns } = declEntry(entry);
    if (neverClashes(file)) { docs.push(file); continue; }
    const short = file.slice('trainworld/'.length);
    if (!short.includes('/') && !tracked.has(file) && !folders.has(file)) {
      bare.push(entry);
      continue;
    }
    if (folders.has(file) || !path.posix.extname(file) || /(^|\/)\.\.?(\/|$)|\/\/|:|\/$/.test(file)) {
      refused.push(entry);
      continue;
    }
    if (!tracked.has(file) && !folders.has(path.posix.dirname(file))) {
      const matches = [...tracked].filter((p) => p.endsWith('/' + short));
      if (matches.length !== 1) {
        refused.push(entry);
        continue;
      }
      file = matches[0];
    }
    // A bare repeat in prose adds nothing to an explicit declaration, including #*.
    const prior = byFile.get(file);
    if (entry.includes('#')) {
      const parts = fns && new Set(fns);
      byFile.set(file, prior === undefined ? parts : unionParts(prior, parts));
    } else if (!byFile.has(file)) byFile.set(file, undefined);
  }
  for (const entry of bare) {
    const name = path.posix.basename(declEntry(entry).file);
    if (![...byFile.keys()].some((p) => path.posix.basename(p) === name)) refused.push(entry);
  }
  for (const [file, parts] of byFile) {
    if (isTest(file)) tests.push(file);
    if (!tracked.has(file)) added.push(file);
    if (isKeyed(file)) {
      files.push(parts === undefined ? file : [file, ...(parts ?? ['*'])].join('#'));
      continue;
    }
    if (tracked.has(file) && parts) {
      const fns = [...parts];
      const text = masterText(root, file);
      if (text === null) throw new Error('Cannot read master:' + file);
      const words = new Set(text.match(/[\w$]+/g));
      const known = fns.filter((n) => UNNAMED.includes(n) || words.has(n));
      if (known.length) {
        for (const n of fns) if (!known.includes(n)) left.push(file + '#' + n);
        files.push([file, ...known].join('#'));
        continue;
      }
    }
    files.push(supportsParts(file) ? file + '#*' : file);
  }
  // Docs never clash, so they are dropped beside other files; alone they stay, or the tree reads as declaring nothing.
  if (!byFile.size && !refused.length) files.push(...new Set(docs));
  return { files, left, refused, added, tests };
}

function ownerPartsFor(o, file, root, cache) {
  if (o.name === MAIN) return null;
  let held = false;
  let parts = new Set();
  for (const raw of o.holds ?? o.declared ?? []) {
    const d = declEntry(raw);
    if (isDoc(d.file) || d.file !== file) continue;
    held = true;
    if (!d.fns) { parts = null; break; }
    parts = unionParts(parts, resolveDecl(d.fns, file, root, cache).parts);
  }
  if (o.changed.includes(file)) {
    held = true;
    parts = unionParts(parts, partsOf(o.dir, file));
  }
  return held ? parts : undefined;
}

// Non-doc, non-test files in `o.changed` not covered by `o.declared`: [{ file, fns? }]. Main tree and undeclared trees give [].
export function unplanned(o) {
  if (o.name === MAIN || !o.declared?.length) return [];
  const declByFile = new Map();
  for (const raw of o.declared) {
    const d = declEntry(raw);
    if (isDoc(d.file)) continue;
    const prev = declByFile.get(d.file);
    const next = d.fns ? new Set(d.fns) : null;
    declByFile.set(d.file, prev === undefined ? next : unionParts(prev, next));
  }
  const out = [];
  for (const file of [...new Set(o.changed)].sort()) {
    if (isDoc(file) || isTest(file)) continue;
    const declared = declByFile.has(file);
    const decl = declByFile.get(file);
    if (declared && (decl === null || isKeyed(file))) continue;   // a named message file is planned, whatever its keys
    const parts = isKeyed(file) ? null : partsOf(o.dir, file);
    if (!parts) { out.push({ file }); continue; }
    const fns = [...parts].filter((p) => !UNNAMED.includes(p) && !(declared && decl.has(p))).sort();
    if (fns.length) out.push({ file, fns });
    else if (!declared) out.push({ file });
  }
  return out;
}

// A report's line without its markdown, lower case (tasks.py bare).
const bare = (line) => line.replace(/[*`]/g, '').replace(/^[#\->\s]+/, '').trim().toLowerCase();
const saysWritten = (text) => {
  const lines = String(text ?? '').split('\n').map(bare).filter(Boolean);
  return !!lines.length && (lines[0].startsWith('code written') || lines.includes('fate: done'));
};
// The board rows whose agent has reported its code written (or done) since the row was started.
function writtenRows(root, rows) {
  const found = new Set();
  const since = rows.map((a) => Date.parse(a.started)).filter((t) => !Number.isNaN(t));
  if (!since.length) return found;
  const box = path.join(root, 'trainworld', 'notes', 'agent-reports');
  for (const dir of [box, path.join(box, 'read')]) {
    for (const f of fs.existsSync(dir) ? fs.readdirSync(dir) : []) {
      if (!/^r-.*\.json$/.test(f)) continue;
      try {
        const file = path.join(dir, f);
        if (fs.statSync(file).mtimeMs < Math.min(...since)) continue;   // the read/ folder only grows
        const rec = JSON.parse(fs.readFileSync(file, 'utf8'));
        const hit = rows.filter((a) => a.name === rec.name && Date.parse(rec.at) >= Date.parse(a.started));
        if (hit.length && saysWritten(rec.text)) for (const a of hit) found.add(a);
      } catch { /* a report being moved to read/ */ }
    }
  }
  return found;
}

// Each tree's declaration, and what of it still holds: nothing of an agent's once its code is written.
function boardTrees(root) {
  try {
    const b = JSON.parse(fs.readFileSync(path.join(root, 'trainworld', 'notes', 'board-live.json'), 'utf8'));
    const rows = (b.agents ?? []).filter((a) => a.tree);
    const written = writtenRows(root, rows.filter((a) => a.files?.length));
    const byTree = new Map();
    for (const a of rows) {
      const t = path.basename(String(a.tree).replace(/[/\\]+$/, ''));
      const files = (a.files ?? []).filter((s) => String(s).trim()).map(normPath);
      const was = byTree.get(t) ?? { declared: [], holds: [] };
      byTree.set(t, { declared: [...was.declared, ...files], holds: [...was.holds, ...(written.has(a) ? [] : files)] });
    }
    return byTree;
  } catch { return new Map(); }
}

// [{ name, dir, changed, declared, holds }] for each open tree and the main tree.
export function owners(root = twMaps()) {
  const out = [{ name: MAIN, changed: mainDirty(root), declared: [], holds: [] }];
  const dirTrees = path.join(root, '.tw-trees');
  for (const [name, decl] of boardTrees(root)) {
    const dir = path.join(dirTrees, name);
    // a tree still being checked out reads as deleting most of master
    const made = fs.existsSync(path.join(dir, '.git')) && fs.existsSync(copiedFile(dir));
    out.push({ name, dir, changed: made ? treeFiles(dir) : [], ...decl });
  }
  return out;
}

// Files two or more owners changed with overlapping parts: [{ file, owners, fns? }] (fns omitted on whole-file clashes).
export function clashes(list, root = twMaps()) {
  const by = new Map();
  for (const o of list) for (const f of new Set(o.changed)) if (!isDoc(f)) by.set(f, [...(by.get(f) ?? []), o]);
  const cache = new Map();
  const out = [];
  for (const [file, holders] of by) {
    if (holders.length < 2) continue;
    const hp = holders.map((o) => ({ name: o.name, parts: ownerPartsFor(o, file, root, cache) }));
    const hitOwners = new Set();
    const shared = new Set();
    let whole = false;
    for (let i = 0; i < hp.length; i++) {
      for (let j = i + 1; j < hp.length; j++) {
        const a = hp[i], b = hp[j];
        const both = sharedParts(a.parts, b.parts);
        if (both && !both.length) continue;
        hitOwners.add(a.name); hitOwners.add(b.name);
        if (!both) whole = true;
        else for (const p of both) shared.add(p);
      }
    }
    if (!hitOwners.size) continue;
    const names = holders.map((o) => o.name).filter((n) => hitOwners.has(n));
    out.push(whole ? { file, owners: names } : { file, owners: names, fns: [...shared].sort() });
  }
  return out.sort((a, b) => a.file.localeCompare(b.file));
}
export const clashLine = (c) => `${c.file.replace(/^trainworld\//, '')}${c.fns?.length ? ` (${c.fns.join(', ')})` : ''} changed by ${c.owners.join(' and ')}`;

// Why a tree named `name` declaring `declared` may not start, [] lets it start: { line } each, and where another owner
// holds the files { owner, what } too.
export function launchBlocks(name, declared, list, hotspots = HOTSPOTS, root = twMaps()) {
  const problems = declProblems(declared, root);
  if (problems.length) return problems.map((line) => ({ line }));
  const mineByFile = new Map();
  for (const raw of declared) {
    const d = declEntry(raw);
    if (neverClashes(d.file)) continue;
    const prev = mineByFile.get(d.file);
    mineByFile.set(d.file, prev === undefined ? (d.fns ? new Set(d.fns) : null) : unionParts(prev, d.fns ? new Set(d.fns) : null));
  }
  const cache = new Map();
  const out = [];
  const unknownLines = new Set();
  for (const o of list) {
    if (o.name === name) continue;
    const held = o.holds ?? o.declared ?? [];
    const heldFiles = [...new Set([...o.changed, ...held.map((d) => declEntry(d).file)])].filter((f) => !neverClashes(f));
    const hits = [];
    for (const f of heldFiles) {
      if (!mineByFile.has(f)) continue;
      const myFns = mineByFile.get(f);
      if (o.name === MAIN) { hits.push({ file: f, fns: null }); continue; }
      const op = ownerPartsFor(o, f, root, cache);
      const mine = resolveDecl(myFns ? [...myFns] : null, f, root, cache);
      for (const u of mine.unknown) unknownLines.add(`${f.replace(/^trainworld\//, '')}#${u}: no such function in master's file, so the whole file counts`);
      const shared = sharedParts(mine.parts, op);
      if (!shared || shared.length) hits.push({ file: f, fns: shared });
    }
    if (hits.length) {
      const fmt = (h) => `${h.file.replace(/^trainworld\//, '')}${h.fns ? ` (${h.fns.join(', ')})` : ''}`;
      const what = hits.slice(0, 6).map(fmt).join(', ') + (hits.length > 6 ? ` and ${hits.length - 6} more` : '');
      const fnOnly = hits.every((h) => h.fns);
      const line = o.name === MAIN ? `the main tree has ${what} uncommitted: commit it first, so the tree starts with it`
        : fnOnly ? `${o.name} already holds ${what}: wait for it to land, or declare other ${hits.every((h) => isKeyed(h.file)) ? 'keys' : 'functions'}`
          : `${o.name} already holds ${what} (changed or declared): wait for it to land, or declare other files`;
      out.push({ owner: o.name, what, line });
    }
    const hot = declared.length ? [] : hotspots.filter((h) => heldFiles.includes(h));
    if (hot.length) {
      const what = hot.map((f) => f.replace(/^trainworld\//, '')).join(', ');
      out.push({ owner: o.name, what, line: `${o.name} holds the shared file(s) ${what}: declare this tree's files with --files (they must not include them), or wait for it to land` });
    }
  }
  return [...out, ...[...unknownLines].map((line) => ({ line }))];
}
export const launchRefusals = (...args) => launchBlocks(...args).map((b) => b.line);

// Each plan's Production-file entries resolved and checked as a launch would, the owners read once for all of them.
function startable(items, root) {
  const list = owners(root), listing = masterListing(root);
  const earlier = [];
  return items.map(({ tree, entries }) => {
    const { files, refused } = declarable(entries, root, listing);
    // meets: the earlier items whose files would refuse this one once they have started.
    const meets = earlier.filter((o) => launchBlocks(tree, files, [o], HOTSPOTS, root).some((b) => b.owner)).map((o) => o.name);
    earlier.push({ name: tree, dir: path.join(root, '.tw-trees', tree), changed: [], declared: files, holds: files });
    return { files, refused, blocks: launchBlocks(tree, files, list, HOTSPOTS, root), meets };
  });
}

// The landing's files the main tree has uncommitted or untracked copies of: git refuses the fast-forward over them.
export function mainBlockers(files, root = twMaps()) {
  const want = new Set(files);
  return mainDirty(root).filter((f) => want.has(f));
}
export const blockerMessage = (blockers, root = twMaps()) =>
  `the main tree has uncommitted or untracked ${blockers.join(', ')}, which the landing also changes, so git would refuse the fast-forward; nothing was landed or changed.\n` +
  `Commit them from ${root} with node trainworld/checks/agent-tree.mjs commit -m "<message>" -- <paths> or, when the tree has the same text, delete the main tree's copy; then land again`;

function main() {
  const args = process.argv.slice(2);
  const opt = (flag) => { const i = args.indexOf(flag); if (i < 0) return null; const v = args[i + 1] ?? ''; args.splice(i, 2); return v; };
  const files = opt('--files');
  const root = path.resolve(opt('--maps') ?? twMaps());   // tasks.py passes its own --root's maps folder
  const json = args.includes('--json');
  const [cmd, name] = args.filter((a) => a !== '--json');
  if (cmd === 'launch') {
    if (!name) { console.error('overlap.mjs launch <tree> [--files a,b#f] [--maps <dir>]'); process.exit(2); }
    const why = launchRefusals(name, (files ?? '').split(',').filter((s) => s.trim()), owners(root), HOTSPOTS, root);
    for (const w of why) console.log(`launch refused: ${w}`);
    process.exit(why.length ? 1 : 0);
  }
  if (cmd === 'startable') {
    console.log(JSON.stringify(startable(JSON.parse(fs.readFileSync(0, 'utf8')), root)));
    return;
  }
  if (cmd === 'declare') {
    console.log(JSON.stringify(declarable((files ?? '').split(',').filter((s) => s.trim()), root)));
    return;
  }
  if (cmd === 'unplanned') {
    const found = owners(root).flatMap((o) => unplanned(o).map((u) => ({ tree: o.name, ...u })));
    console.log(JSON.stringify(found));
    return;
  }
  if (cmd === 'work') {
    // T-5841: board/watch.py offers to land only trees a landing would take something from
    const names = args.filter((a) => a !== '--json').slice(1);
    const has = (n) => { const dir = path.join(root, '.tw-trees', n); try { return treeFiles(dir).length > 0; } catch { return false; } };
    console.log(JSON.stringify(names.filter(has)));
    return;
  }
  if (cmd) { console.error(`unknown command ${cmd}`); process.exit(2); }
  const found = clashes(owners(root), root);
  if (json) console.log(JSON.stringify(found));
  else for (const c of found) console.log(`clash: ${clashLine(c)}`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
