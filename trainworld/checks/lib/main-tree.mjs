import fs from 'node:fs';
import path from 'node:path';
import { git, gitRaw } from './tree-files.mjs';

const changed = (root, ...args) => gitRaw(root, 'diff', '--name-only', '--no-renames', '-z', ...args, '--').split('\0').filter(Boolean);
export const stagedFiles = root => new Set(changed(root, '--cached'));
const present = (root, file) => fs.lstatSync(path.join(root, file), { throwIfNoEntry: false });

function workingEdits(root, ...comparison) {
  const edits = new Set(changed(root));
  // A file recreated after a deletion is untracked and invisible to diff.
  for (const file of changed(root, '--diff-filter=D', ...comparison)) if (present(root, file)) edits.add(file);
  return edits;
}

export function commitPaths(root, args, hold, release) {
  const usage = 'commit [--wait-seconds <0-600>] [--staged] -m <message> [-m <trailer>] -- <paths>';
  const messages = [];
  let staged = false, i = 0, waitSeconds;
  while (i < args.length && args[i] !== '--') {
    const option = args[i++];
    if (option === '--staged' && !staged) staged = true;
    else if (option === '--wait-seconds' && waitSeconds === undefined && /^\d+$/.test(args[i]) && Number(args[i]) <= 600)
      waitSeconds = Number(args[i++]);
    else if (option === '-m' && args[i]?.trim()) messages.push('-m', args[i++]);
    else throw new Error(usage);
  }
  const files = new Set(args.slice(i + 1).map(file => file.replaceAll('\\', '/').replace(/^\.\//, '')));
  if (!messages.length || !files.size) throw new Error(usage);
  hold([], undefined, (waitSeconds ?? 600) / 60);
  try { return commitFiles(root, files, staged, messages); }
  finally { release(); }
}

function commitFiles(root, files, staged, messages) {
  for (const file of files) {
    if (file.split('/').some(p => !p || p === '.' || p === '..' || p.includes(':')) || present(root, file)?.isDirectory())
      throw new Error('expected a relative file path: ' + file);
  }
  if (git(root, 'branch', '--show-current') !== 'master') throw new Error('main tree is not on master');
  const index = stagedFiles(root);
  const outside = [...index].filter(file => !files.has(file));
  if (outside.length) throw new Error('also staged: ' + outside.join(', '));
  if (staged) {
    const missing = [...files].filter(file => !index.has(file));
    if (missing.length) throw new Error('not staged: ' + missing.join(', '));
    // A pathspec would substitute the working copy for the selected hunks.
    return git(root, 'commit', ...messages);
  }
  const partial = index.size ? [...workingEdits(root, '--cached')].filter(file => index.has(file)) : [];
  if (partial.length) throw new Error('partially staged: ' + partial.join(', ') + '. Use --staged for the index version.');
  const paths = ['--', ...files];
  const added = gitRaw(root, '--literal-pathspecs', 'ls-files', '--others', '--exclude-standard', '-z', ...paths).split('\0').filter(Boolean);
  if (added.length) git(root, '--literal-pathspecs', 'add', '--', ...added);
  try {
    return git(root, '--literal-pathspecs', 'commit', ...messages, ...paths);
  } catch (error) {
    if (added.length) git(root, '--literal-pathspecs', 'restore', '--staged', '--', ...added);
    throw error;
  }
}

export function restoreMerge(root, base, target, current, stagedBefore, tell) {
  const dirty = workingEdits(root, base, target);
  for (const file of changed(root, '--cached', target)) dirty.add(file);
  const needed = new Set(changed(root, current, target));
  const restore = [], keep = [];
  for (const file of changed(root, base, target)) {
    if (stagedBefore.has(file) || dirty.has(file)) keep.push(file);
    else if (needed.has(file)) restore.push(file);
  }
  if (restore.length)
    git(root, '--literal-pathspecs', 'restore', '--source=' + current, '--staged', '--worktree', '--', ...restore);
  tell?.(`master moved during merge, restored ${restore.length} paths` + (keep.length ? ', left changed: ' + keep.join(', ') : ''));
}
