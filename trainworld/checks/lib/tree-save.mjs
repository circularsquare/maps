import { isDeepStrictEqual } from 'node:util';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { copiedAsMain, sha } from '../overlap.mjs';
import { git, gitRaw, rebasing, unmergedIn } from './tree-files.mjs';
import { landingHold } from './landing-mark.mjs';

const pendingName = 'tw-pending-changelog.json';
export const pendingFile = dir => path.join(git(dir, 'rev-parse', '--absolute-git-dir'), pendingName);
export const branchTip = (root, branch) => git(root, 'branch', '--list', '--format=%(objectname)', branch);

function pendingItems(admin) {
  const file = path.join(admin, pendingName);
  const items = fs.statSync(file, { throwIfNoEntry: false }) && fs.readFileSync(file, 'utf8');
  return items && items.trim() !== '[]' ? items : null;
}

// Git may suffix the admin directory name. Its gitdir file points back to the actual checkout.
export function pruneMissing(root, dir, branch) {
  const entries = path.join(git(root, 'rev-parse', '--absolute-git-dir'), 'worktrees');
  if (!fs.existsSync(entries)) return;
  for (const entry of fs.readdirSync(entries, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const admin = path.join(entries, entry.name);
    const gitdir = path.join(admin, 'gitdir');
    if (!fs.existsSync(gitdir)) continue; // a damaged entry of another tree
    const link = path.resolve(admin, fs.readFileSync(gitdir, 'utf8').trim());
    if (path.relative(link, path.join(dir, '.git'))) continue;

    const read = (...args) => git(root, '--git-dir=' + admin, '--work-tree=' + root, ...args);
    const tip = branchTip(root, branch);
    if (read('rev-list', '-1', 'HEAD', '--not', 'master', ...(tip ? [tip] : [])))
      throw new Error(`${admin} still holds HEAD outside master and ${branch}`);
    if (read('diff-index', '--cached', '--name-only', '-z', 'HEAD'))
      throw new Error(`${admin} still holds staged changes`);
    if (pendingItems(admin)) throw new Error(`${admin} still holds pending changelog items`);
    // Global prune would discard other missing checkouts without checking their work.
    git(root, 'worktree', 'remove', dir);
    return;
  }
}

function destination(root, name, now) {
  const pad = n => String(n).padStart(2, '0');
  const day = [now.getFullYear(), pad(now.getMonth() + 1), pad(now.getDate())].join('-');
  const parent = path.join(root, 'artifacts/trainworld/tree-patches', day);
  fs.mkdirSync(parent, { recursive: true });
  const stem = path.join(parent, name + '-' + pad(now.getHours()) + pad(now.getMinutes()));
  for (let i = 0; ; ++i) {
    const out = i ? stem + '-' + i : stem;
    try { fs.mkdirSync(out); return out; }
    catch (e) { if (e.code !== 'EEXIST') throw e; }
  }
}

// Keep patch bytes out of UTF-8 decoding and the subprocess buffer limit.
function patch(dir, file, ...args) {
  const fd = fs.openSync(file, 'wx');
  try {
    execFileSync('git', args, { cwd: dir, stdio: ['ignore', fd, 'pipe'], windowsHide: true });
  } finally { fs.closeSync(fd); }
}

function snapshot(root, dir, branch) {
  const tip = branchTip(root, branch);
  const link = fs.lstatSync(path.join(dir, '.git'), { throwIfNoEntry: false });
  if (!link) return { tip };
  if (!link.isFile()) throw new Error('expected a linked worktree');
  const admin = git(dir, 'rev-parse', '--absolute-git-dir');
  const hold = landingHold(dir);
  if (hold) throw new Error(hold);
  if (rebasing(dir)) throw new Error('rebase in progress');
  if (fs.existsSync(path.join(admin, 'MERGE_HEAD')) || unmergedIn(dir).length) throw new Error('merge in progress');

  const head = git(dir, 'rev-parse', 'HEAD');
  const status = gitRaw(dir, 'status', '--porcelain', '--no-renames', '--untracked-files=all', '-z').split('\0').filter(Boolean);
  const copies = new Set(copiedAsMain(dir, root));
  // The staged version can differ from both HEAD and the working file.
  const staged = status.filter(s => s[0] !== ' ' && s[0] !== '?').map(s => s.slice(3));
  for (const file of staged) copies.delete(file);
  const paths = ['--', ...[...copies].map(f => ':(exclude,literal)' + f)];
  const index = gitRaw(dir, 'ls-files', '--stage', '-z');
  const dirty = [], files = [];
  const contents = status.map(entry => {
    const file = entry.slice(3);
    const untracked = entry.startsWith('??');
    if (!copies.has(file)) {
      if (untracked) files.push(file);
      else if (entry[1] !== ' ') dirty.push(file);
    }
    const p = path.join(dir, file);
    const stat = fs.lstatSync(p, { throwIfNoEntry: false });
    if (!stat) return [file, null];
    if (!stat.isFile()) throw new Error('cannot save link or directory ' + file);
    if (untracked && stat.size > 20e6) throw new Error('untracked file over 20 MB: ' + file);
    return [file, stat.mode, sha(p)];
  });
  return { tip, head, admin, index, staged, paths, files, contents, dirty, items: pendingItems(admin) };
}

export function saveTree(root, dir, branch, now = new Date()) {
  const ref = 'refs/heads/' + branch;
  const before = snapshot(root, dir, branch);
  const verify = () => {
    if (!isDeepStrictEqual(before, snapshot(root, dir, branch))) throw new Error(dir + ' changed after saving, review it again');
  };
  const { head, tip, files = [], items, staged = [], dirty = [], paths } = before;
  const repo = head ? dir : root;
  const unique = head ? ['HEAD'] : [];
  if (tip && tip !== head) unique.push(ref);
  const ahead = unique.filter(r => git(repo, 'rev-list', '-1', 'master..' + r));
  const ignored = head ? gitRaw(dir, 'ls-files', '--others', '--ignored', '--exclude-standard', '--directory', '-z').split('\0').filter(Boolean) : [];
  const names = ['Ignored by git (names only)', ...ignored].join('\n');
  if (!ahead.length && !files.length && !items && !staged.length && !dirty.length) {
    if (ignored.length) console.log(names);
    return { out: null, verify };
  }

  const out = destination(root, path.basename(dir), now);
  const output = file => path.join(out, file);
  if (ahead.length) {
    const bundle = output('commits.bundle');
    git(repo, 'bundle', 'create', '-q', bundle, '^master', ...ahead);
    git(root, 'bundle', 'verify', '-q', bundle);
    for (const r of ahead) {
      patch(repo, output(r === 'HEAD' ? 'commits.patch' : 'branch.patch'), 'format-patch', '--stdout', '--binary', 'master..' + r);
    }
  }
  const diff = ['diff', '--binary', '--no-ext-diff', '--no-textconv'];
  if (staged.length) patch(dir, output('staged.patch'), ...diff, '--cached');
  if (dirty.length) patch(dir, output('uncommitted.patch'), ...diff, ...paths);
  for (const file of files) {
    const dest = output('files/' + file);
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.copyFileSync(path.join(dir, file), dest, fs.constants.COPYFILE_EXCL);
  }
  if (items) fs.writeFileSync(output(pendingName), items);
  fs.writeFileSync(output('README.txt'), [
    'HEAD ' + (head || '(absent)'), branch + ' ' + (tip || '(absent)'), 'master ' + git(root, 'rev-parse', 'master'),
    'At HEAD apply staged.patch with git apply --index, then uncommitted.patch, when present. Restore files/ last.',
    names, '',
  ].join('\n'));
  return { out, verify };
}
