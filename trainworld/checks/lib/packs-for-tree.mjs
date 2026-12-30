import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pythonExe } from '../cores.mjs';
import { maps } from '../twpaths.mjs';

const files = ['registry.json', 'market-rows.json'];
const folder = (path) => statSync(path, { throwIfNoEntry: false })?.isDirectory();

function writers(main) {
  // The lock files survive their owners. Ask the pipeline about the OS locks.
  const probe = spawnSync(pythonExe(), ['-B', '-c', `
import sys
from freeze import live_runs, shared_lock
root = sys.argv[1]
print(", ".join(live_runs(root) + [name for name in ("packs", "registry") if shared_lock.is_held(name, root)]))
`, main], { cwd: join(maps(), 'trainworld/pipeline'), windowsHide: true, encoding: 'utf8' });
  if (probe.status !== 0) return 'cannot check world-run locks: ' + (probe.error ?? probe.stderr.trim());
  return probe.stdout.trim();
}

export function packsForTree(app, env = process.env, main = join(maps(), 'trainworld'), busy = writers) {
  const choice = (path, why) => {
    console.log(`City packs: ${path} (${why})`);
    return path;
  };
  if (env.TW_PACKS) return choice(resolve(env.TW_PACKS), 'TW_PACKS');
  if (env.TW_APP_DIR) return choice(resolve(env.TW_APP_DIR, '../data/packs'), 'TW_APP_DIR');

  const frozen = join(main, 'data/frozen');
  const stamps = folder(frozen) ? readdirSync(frozen, { withFileTypes: true })
    .filter((d) => d.isDirectory() && !d.name.endsWith('.part')).map((d) => d.name).sort().reverse() : [];
  const game = join(app, 'src/game');
  const fail = (why) => {
    throw new Error(`Cannot match ${files.join(' and ')} in ${game} to city packs. ${why}. ` +
      `Newest freeze: ${stamps[0] ?? 'none'}. Rebase the tree or set TW_PACKS to a chosen freeze's packs folder.`);
  };
  const tree = files.map((name) => {
    const path = join(game, name);
    if (!existsSync(path)) fail(`Missing ${name}`);
    return readFileSync(path);
  });
  const matches = (dir) => files.every((name, i) => {
    const path = join(dir, name);
    return statSync(path, { throwIfNoEntry: false })?.size === tree[i].length && readFileSync(path).equals(tree[i]);
  });
  for (const stamp of stamps) {
    const dir = join(frozen, stamp);
    if (folder(join(dir, 'packs')) && matches(join(dir, 'game'))) {
      return choice(join(dir, 'packs'), 'both files match this freeze');
    }
  }
  const packs = join(main, 'data/packs');
  if (!folder(packs) || !matches(join(main, 'app/src/game'))) fail('No matching freeze or main working copy');
  const active = busy(main);
  if (active) fail(`No matching freeze and data/packs unavailable (${active})`);
  return choice(packs, 'both files match the idle main working copy');
}
