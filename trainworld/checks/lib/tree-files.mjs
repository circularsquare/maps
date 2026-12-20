import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

export const gitRaw = (cwd, ...args) => execFileSync('git', ['-C', cwd, ...args], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true, maxBuffer: 64 << 20 });
export const git = (...args) => gitRaw(...args).trim();
export const isLink = (p) => { try { return fs.lstatSync(p).isSymbolicLink(); } catch { return false; } };

export function checkoutFiles(dir, rels) {
  const files = rels.map(rel => rel.replaceAll('\\', '/'));
  if (!files.length) throw new Error('restore needs at least one file');
  for (const rel of files) {
    const parts = rel.split('/');
    if (!rel.startsWith('trainworld/') || parts.some(p => !p || p === '.' || p === '..' || p.includes(':'))) {
      throw new Error('restore needs a relative file under trainworld/: ' + rel);
    }
    let target = dir;
    for (const part of parts) {
      target = path.join(target, part);
      if (isLink(target)) throw new Error('cannot restore through a link: ' + rel);
    }
  }
  // A directory or wildcard could restore unchecked descendants and leave their copy records stale.
  const entries = gitRaw(dir, '--literal-pathspecs', 'ls-tree', '-z', 'HEAD', '--', ...files).split('\0');
  const tracked = new Set(entries.filter(e => e.startsWith('100')).map(e => e.slice(e.indexOf('\t') + 1)));
  for (const rel of files) if (!tracked.has(rel)) throw new Error('not a tracked file at HEAD: ' + rel);
  git(dir, '--literal-pathspecs', 'checkout', 'HEAD', '--', ...files);
  return files;
}
