import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

export const gitRaw = (cwd, ...args) => execFileSync('git', ['-C', cwd, ...args], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true, maxBuffer: 64 << 20 });
export const git = (...args) => gitRaw(...args).trim();
export const isLink = (p) => { try { return fs.lstatSync(p).isSymbolicLink(); } catch { return false; } };
const UNMERGED = /^(AA|UU|DD|AU|UA|DU|UD) /;
const DIFF_LINES = 80;
const shellArg = (p) => (/[^\w./:@=-]/.test(p) ? JSON.stringify(p) : p);
export const rebasing = (dir) => ['rebase-merge', 'rebase-apply'].some((n) => fs.existsSync(path.resolve(dir, git(dir, 'rev-parse', '--git-path', n))));
export const unmergedIn = (dir) => gitRaw(dir, 'status', '--porcelain', '-z', '--no-renames', '-uno').split('\0').filter((l) => UNMERGED.test(l)).map((l) => [l.slice(0, 2), l.slice(3)]);

export function checkTreePaths(dir, rels, verb = 'restore') {
  const files = rels.map(rel => rel.replaceAll('\\', '/'));
  if (!files.length) throw new Error(`${verb} needs at least one file`);
  for (const rel of files) {
    const parts = rel.split('/');
    if (!rel.startsWith('trainworld/') || parts.some(p => !p || p === '.' || p === '..' || p.includes(':'))) {
      throw new Error(`${verb} needs a relative file under trainworld/: ${rel}`);
    }
    let target = dir;
    for (const part of parts) {
      target = path.join(target, part);
      if (isLink(target)) throw new Error(`cannot ${verb} through a link: ${rel}`);
    }
  }
  return files;
}

export function checkoutFiles(dir, rels) {
  const files = checkTreePaths(dir, rels);
  // A directory or wildcard could restore unchecked descendants and leave their copy records stale.
  const entries = gitRaw(dir, '--literal-pathspecs', 'ls-tree', '-z', 'HEAD', '--', ...files).split('\0');
  const tracked = new Set(entries.filter(e => e.startsWith('100')).map(e => e.slice(e.indexOf('\t') + 1)));
  for (const rel of files) if (!tracked.has(rel)) throw new Error('not a tracked file at HEAD: ' + rel);
  git(dir, '--literal-pathspecs', 'checkout', 'HEAD', '--', ...files);
  return files;
}

export function deleteAdded(dir, rels, copied) {
  const files = [...new Set(checkTreePaths(dir, rels, 'delete'))];
  const listed = (...args) => new Set(gitRaw(dir, '--literal-pathspecs', ...args, '--', ...files).split('\0'));
  const added = listed('ls-files', '-z', '--others', '--exclude-standard');
  // A staged removal followed by a rewrite also appears in --others.
  const committed = listed('ls-tree', '-z', '--name-only', 'HEAD');
  for (const rel of files) {
    if (Object.hasOwn(copied, rel)) throw new Error('copied from the main tree: ' + rel);
    if (!added.has(rel) || committed.has(rel)) {
      if (unmergedIn(dir).some(([state, file]) => state === 'DU' && file === rel)) {
        throw new Error(deletedReport(dir, [rel]));
      }
      if (committed.has(rel) && fs.lstatSync(path.join(dir, rel)).isFile()) throw new Error(`tracked file: use git rm ${shellArg(rel)}`);
      throw new Error('not an untracked, non-ignored file: ' + rel);
    }
    if (!fs.lstatSync(path.join(dir, rel)).isFile()) throw new Error('not a regular file: ' + rel);
  }
  for (const rel of files) {
    fs.unlinkSync(path.join(dir, rel));
    console.log('deleted ' + rel);
  }
}

export function parseTakeDeleted(rest) {
  const files = [];
  for (let i = 0; i < rest.length; i++) {
    if (rest[i] !== '--take-deleted' || i + 1 >= rest.length || rest[i + 1].startsWith('-')) return null;
    files.push(rest[++i]);
  }
  return files;
}

function rebaseHeadShort(dir) {
  try { return git(dir, 'rev-parse', '--short', 'REBASE_HEAD'); }
  catch { return ''; }
}

function handEditDiff(dir, rel) {
  if (!fs.existsSync(path.join(dir, rel))) return '';
  if (git(dir, 'rev-parse', `:3:${rel}`) === git(dir, 'hash-object', '--path', rel, '--', rel)) return '';
  const base = execFileSync('git', ['-C', dir, 'show', `:3:${rel}`], { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true, maxBuffer: 64 << 20 });
  const r = spawnSync('git', ['-C', dir, 'diff', '--no-ext-diff', '--no-textconv', '--no-color', '--no-index', '--', '-', rel],
    { input: base, encoding: 'utf8', windowsHide: true, maxBuffer: 64 << 20 });
  if (r.error || (r.status !== 0 && r.status !== 1)) {
    throw new Error(`could not diff working-tree edits in ${rel}: ${r.error?.message || r.stderr?.trim() || r.status}`);
  }
  const text = (r.stdout ?? '').trimEnd();
  if (!text) return '';
  const lines = text.split('\n');
  const shown = lines.length <= DIFF_LINES ? text : `${lines.slice(0, DIFF_LINES).join('\n')}\n... (${lines.length - DIFF_LINES} more lines omitted)`;
  return `\nworking-tree edits since the rebase stopped:\n${shown}`;
}

export function deletedDiff(dir, rel, afterRm = false) {
  const text = gitRaw(dir, 'diff', '--no-ext-diff', '--no-textconv', '--no-color', `:1:${rel}`, `:3:${rel}`).trimEnd();
  if (!text) return "(no content diff from base; if this file was renamed, taking the deletion removes the tree's only copy)";
  const lines = text.split('\n');
  if (lines.length <= DIFF_LINES) return text;
  const sha = afterRm ? rebaseHeadShort(dir) : '';
  const more = afterRm
    ? (sha ? ` omitted; run \`git show ${sha} -- ${shellArg(rel)}\` to see all` : ' omitted')
    : `; run \`git diff ${shellArg(':1:' + rel)} ${shellArg(':3:' + rel)}\` in ${dir} to see all`;
  return `${lines.slice(0, DIFF_LINES).join('\n')}\n... (${lines.length - DIFF_LINES} more lines${more})`;
}

export function deletedReport(dir, deleted) {
  if (!deleted.length) return '';
  const name = path.basename(dir);
  const diffs = deleted.map((rel) => {
    let body;
    try { body = deletedDiff(dir, rel); }
    catch (e) { body = `(could not diff ${rel}: ${e.message.split('\n')[0]})`; }
    return `--- ${rel} ---\n${body}`;
  }).join('\n');
  const takeable = deleted.filter((rel) => rel.startsWith('trainworld/'));
  const cmd = takeable.length
    ? `\nTo take master's deletion, run: \`node trainworld/checks/agent-tree.mjs continue ${name} ${takeable.map((f) => `--take-deleted ${shellArg(f)}`).join(' ')}\` (port any needed change after the rebase ends; ask the orchestrator if refused).`
    : '';
  return `\nDeleted on master (this tree's change would be dropped):\n${diffs}${cmd}\nPlain \`continue ${name}\` brings back ${deleted.length === 1 ? 'the file' : 'the files'} master deleted.`;
}

export function dropDeleted(dir, unmerged, takeDeleted, onDrop) {
  if (!takeDeleted.length) return new Set();
  const wanted = [...new Set(checkTreePaths(dir, takeDeleted, 'take-deleted'))];
  const byFile = new Map(unmerged.map(([st, rel]) => [rel, st]));
  for (const rel of wanted) {
    if (byFile.get(rel) !== 'DU') throw new Error(`not a deleted-on-master conflict (DU): ${rel}`);
  }
  const msgs = wanted.map((rel) => `took master's deletion of ${rel} (dropped change):\n${deletedDiff(dir, rel, true)}${handEditDiff(dir, rel)}`);
  for (const msg of msgs) onDrop(msg);
  git(dir, '--literal-pathspecs', 'rm', '-f', '-q', '--', ...wanted);
  return new Set(wanted);
}
