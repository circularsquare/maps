// T-5478, tier 0: look at a saved game in a browser in seconds. Opens the page with `?nodemand=1&notiles=1` (no demand
// pool, no basemap tiles), loads the fixture, runs optional steps, takes the shots and prints one JSON summary: console
// and page error counts, the track and line counts, the shot files. Chrome and the static server end in `finally`.
//
//   node trainworld/checks/look.mjs --fixture <.save> [--steps <json|file.json|file.mjs>] [--shots <dir>] [--url <url>] [--dist <dir>] [--port <p>]
//
// --steps: a JSON array (inline or a file) of { camera: [lng, lat, zoom?] } | { shot: 'name' } | { click: 'button name' } |
//   { sleep: ms }, or an .mjs whose default export is async (g) => {} with g from lib/play.mjs. No steps: one shot, 'look'.
// --url: an already served build (its query gets the flags); else --dist, else 8800's last build (.tw-snap), else app/dist.
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { serveStatic } from './static-serve.mjs';

const TREE = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const MAPS = TREE.replace(/[\\/]\.tw-trees[\\/][^\\/]+$/, '');
export const FAST = { nodemand: 1, notiles: 1 };

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i < 0 ? d : args[i + 1]; };

/** the map has drawn what it was asked to (a moving or loading map is not a shot) */
const settle = async (g) => { for (let k = 0; k < 40 && !(await g.state.mapIdle()); k++) await g.page.waitForTimeout(250); };

async function runSteps(g, steps, shotsDir, shots) {
  const take = async (name) => { await settle(g); shots.push(await g.shot(join(shotsDir, name.replace(/\.png$/, '') + '.png'))); };
  for (const s of steps) {
    if (s.camera) await g.act.camera([s.camera[0], s.camera[1]], s.camera[2]);
    else if (s.click) await g.act.click(s.click);
    else if (s.sleep) await g.page.waitForTimeout(s.sleep);
    if (s.shot) await take(s.shot);
  }
}

/** one fixture opened and looked at; `url` serves a build */
export async function look({ url, fixture, steps = [], shotsDir, launchGames }) {
  mkdirSync(shotsDir, { recursive: true });
  const games = await launchGames({ prefix: 'tw-look-' });
  const shots = [];
  try {
    const g = await games.open({ url, save: fixture, paused: true, query: FAST });
    if (typeof steps === 'function') await steps(g);
    else await runSteps(g, steps.length ? steps : [{ shot: 'look' }], shotsDir, shots);
    const [counts, lines] = await Promise.all([g.state.counts(), g.state.lines()]);
    const errors = g.pageErrors();
    return { counts, lines: lines.map((l) => ({ num: l.num, name: l.name, stops: l.stops.length, status: l.status })), errors: errors.length, errorSample: errors.slice(0, 5), shots };
  } finally { await games.close().catch(() => {}); }
}

export function stepsOf(spec) {
  if (!spec) return Promise.resolve([]);
  if (/\.mjs$/.test(spec)) return import(pathToFileURL(resolve(spec)).href).then((m) => m.default);
  return Promise.resolve(JSON.parse(existsSync(spec) ? readFileSync(spec, 'utf8') : spec));
}

if (process.argv[1] && resolve(process.argv[1]).toLowerCase() === fileURLToPath(import.meta.url).toLowerCase()) {
  const fixture = opt('fixture');
  if (!fixture) { console.log(readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').filter((l) => l.startsWith('//')).join('\n')); process.exit(2); }
  const t = Date.now();
  let srv = null, code = 0;
  try {
    const { launchGames } = await import('./lib/play.mjs');
    let url = opt('url');
    if (!url) {
      const dist = [opt('dist'), join(MAPS, '.tw-snap', 'trainworld', 'app', 'dist'), join(TREE, 'trainworld', 'app', 'dist')].find((d) => d && existsSync(join(d, 'index.html')));
      if (!dist) throw new Error('no build to serve: pass --url or --dist');
      srv = await serveStatic(dist, { port: Number(opt('port', 0)) });
      url = srv.url;
    }
    const dir = opt('shots', join(MAPS, 'artifacts', 'trainworld', 'look'));
    const r = await look({ url, fixture: resolve(fixture), steps: await stepsOf(opt('steps')), shotsDir: isAbsolute(dir) ? dir : resolve(dir), launchGames });
    console.log(JSON.stringify({ ...r, seconds: Math.round((Date.now() - t) / 100) / 10 }, null, 1));
    code = r.errors ? 1 : 0;
  } catch (e) { console.error(e); code = 2; } finally { srv?.close(); }
  process.exit(code);
}
