import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

export function saveLevel(root) {
  const dir = join(root, 'trainworld/sim/save-levels');
  return Number(readFileSync(join(dir, 'BASE'), 'utf8').trim()) + readdirSync(dir).filter(f => f.endsWith('.level')).length;
}
