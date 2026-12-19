// tools/twpaths.py's maps() for node (T-5715): the main checkout's maps root, also from a worktree or .tw-snap, asked at
// each use. TW_TEST_ROOT (testroot.make() sets it, or a check for its child) stands in for it, as in twpaths.py.
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const TREE = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));

function realMaps() {
  try {   // a worktree's .git is a file: "gitdir: <maps>/.git/worktrees/<name>"
    const line = readFileSync(path.join(TREE, '.git'), 'utf8').split(/\r?\n/).find((l) => l.startsWith('gitdir:'));
    if (line) return path.resolve(line.slice(7).trim(), '..', '..', '..');
  } catch { /* the main checkout: .git is a folder */ }
  return TREE;
}

export const maps = () => (process.env.TW_TEST_ROOT ? path.resolve(process.env.TW_TEST_ROOT) : realMaps());

// Same head pattern as HEAD in tools/tasks.py; P4 is someday and does not count as open.
const TASK_HEAD = /^- (T-\d+) \[(P\d)\] (.*)$/;

export function openTask(id) {
  if (typeof id !== 'string' || !/^T-\d+$/.test(id)) return false;
  let text;
  try {
    text = readFileSync(path.join(maps(), 'trainworld', 'TASKS.md'), 'utf8');
  } catch {
    return false;
  }
  for (const line of text.split(/\r?\n/)) {
    const m = TASK_HEAD.exec(line);
    if (m && m[1] === id) return m[2] === 'P1' || m[2] === 'P2' || m[2] === 'P3';
  }
  return false;
}
