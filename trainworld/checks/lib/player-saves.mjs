// The two players' saves that speed, memory, edits and trip figures are measured on (T-7590; why these: notes/T-7590.md).
// player-saves.json names them, for this and for tools/agent_cargo.py. Each is kept in perfbench/saves/.
import { spawnSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { maps } from '../twpaths.mjs';

const artifacts = join(maps(), 'artifacts', 'trainworld');
const table = JSON.parse(readFileSync(new URL('../player-saves.json', import.meta.url), 'utf8'));

/** typical, big: { file, from, url?, what, timeoutS? }, with whole paths */
export const PLAYER_SAVES = Object.fromEntries(Object.entries(table).map(([name, s]) =>
  [name, { ...s, file: join(artifacts, 'perfbench', 'saves', s.file), from: join(artifacts, s.from) }]));

/** The path of `s.file`, first copied from `s.from` or downloaded from `s.url` when it isn't there. */
export function keptSave(name, s) {
  if (existsSync(s.file)) return s.file;
  mkdirSync(dirname(s.file), { recursive: true });
  if (s.from && existsSync(s.from)) { cpSync(s.from, s.file); return s.file; }
  if (s.url && spawnSync('curl', ['-s', '-f', '-m', '120', '-o', s.file, s.url], { windowsHide: true }).status === 0) return s.file;
  throw new Error('the ' + name + ' save is missing: ' + s.file);
}

/** The path of the `typical` or `big` save; undefined for any other name. */
export const playerSave = (name) => (Object.hasOwn(PLAYER_SAVES, name) ? keptSave(name, PLAYER_SAVES[name]) : undefined);
