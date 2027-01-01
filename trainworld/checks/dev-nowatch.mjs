// The app's Vite dev server on its own port with file watching and HMR off, so other agents' edits
// do not reload the page mid-check. POST /__fresh calls moduleGraph.invalidateAll() on each Vite
// environment so the next page load (play.mjs start or reload) reads the tree's present files (workers
// included); it returns 409 while a play.mjs game is open on this port unless the request carries
// that game's x-play-token (sent by play.mjs reload after closing the page), so a live page cannot mix
// old modules with newer lazy imports or workers. Changes read only at server startup (vite.config.ts,
// e.g. adding a sim/save-levels/*.level file, tsconfig.json, registry.json or market-rows.json) still need a restart.
// City packs come from a matching freeze or an idle matching main copy. TW_PACKS overrides that choice.
// Browsers opened without play.mjs are not tracked in tw-play; do not call /__fresh while one is open.
//   node trainworld/checks/dev-nowatch.mjs <port>      (pick a port 6100-6199 nobody else uses)
// TW_APP_DIR serves a copy of app/ instead (the world run's gate freezes one, T-2298); the copy needs node_modules,
// a sibling `data` folder, and `sim/save-levels`, since vite.config.ts reads ../data/* and ../sim/save-levels.
import { createHash } from 'node:crypto';
import { createServer as httpServer } from 'node:http';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { PLAY_DIR, playStates } from './lib/play-state.mjs';
import { packsForTree } from './lib/packs-for-tree.mjs';

const ME = fileURLToPath(import.meta.url);
export const TREE = resolve(fileURLToPath(new URL('../../', import.meta.url)));

export async function restartHosted(server, port, token, states = playStates(PLAY_DIR), selectPacks) {
  const game = states.game(port);
  if (port === 8800 || !token || game?.token !== token || game.tree !== TREE) {
    throw new Error('only this tree’s hosted game can restart Vite');
  }
  const before = server.httpServer;
  selectPacks?.();
  await server.restart();
  // Vite can log a configuration error and return with the old server still running.
  if (server.httpServer === before || !server.httpServer?.listening) throw new Error('Vite restart failed, see vite.log');
}

export function freshMiddleware(server, port, states = playStates(PLAY_DIR), host = undefined) {
  const send = (res, status, body) => {
    res.writeHead(status, { 'content-type': 'application/json', 'cache-control': 'no-store' });
    res.end(JSON.stringify(body));
  };
  return (req, res, next) => {
    const pathname = (req.url ?? '').split('?')[0];
    if ((pathname && pathname !== '/') || req.method !== 'POST') return next();
    const running = states.game(port);
    const token = req.headers?.['x-play-token'];
    if (running && !(running.token && token === running.token)) {
      return send(res, 409, { ok: false, error: `a game is open on :${port} (${running.what ?? running.phase}); stop it before refreshing` });
    }
    try {
      for (const env of Object.values(server.environments)) env.moduleGraph.invalidateAll();
      send(res, 200, { ok: true, host });
    } catch (e) {
      send(res, 500, { ok: false, error: String(e?.message ?? e) });
    }
  };
}

if (process.argv[1] && resolve(process.argv[1]).toLowerCase() === ME.toLowerCase()) {
  const root = (process.env.TW_APP_DIR ?? fileURLToPath(new URL('../app', import.meta.url))).replace(/\\/g, '/');
  const port = Number(process.argv[2] ?? process.env.PORT);
  if (!port) { console.error('usage: node checks/dev-nowatch.mjs <port>'); process.exit(2); }
  // A hosted restart must not mistake the last automatic choice for a manual override.
  const overrides = { TW_PACKS: process.env.TW_PACKS, TW_APP_DIR: process.env.TW_APP_DIR };
  const selectPacks = () => { process.env.TW_PACKS = packsForTree(root, overrides); };
  if (port !== 8800) selectPacks();
  const require = createRequire(root + '/package.json');
  const { createServer } = await import(pathToFileURL(require.resolve('vite')).href);
  // T-5133: app/node_modules is a junction shared across worktrees, so Vite's default node_modules/.vite cache
  // is invalidated and raced on every time another tree starts Vite. Give each app root its own cacheDir in temp.
  const cacheDir = join(tmpdir(), 'tw-vite-cache', createHash('sha1').update(root.toLowerCase()).digest('hex').slice(0, 12));
  // Vite closes its own HTTP connections during restart, including any request to /__fresh.
  let host;
  if (process.argv.includes('--hosted') && port !== 8800) {
    const control = httpServer(async (req, res) => {
      res.setHeader('content-type', 'application/json');
      try {
        if (req.method !== 'POST') throw new Error('expected POST');
        await restartHosted(server, port, req.headers['x-play-token'], undefined, selectPacks);
        res.end(JSON.stringify({ ok: true }));
      } catch (e) {
        res.statusCode = 500;
        res.end(JSON.stringify({ ok: false, error: e.message }));
      }
    });
    await new Promise((done) => control.listen(0, '127.0.0.1', done));
    host = { pid: process.pid, port: control.address().port };
  }
  const freshPlugin = { name: 'tw-fresh', configureServer(server) { server.middlewares.use('/__fresh', freshMiddleware(server, port, undefined, host)); } };
  const server = await createServer({ root, configFile: root + '/vite.config.ts', cacheDir, plugins: [freshPlugin], server: { port, strictPort: true, watch: null, hmr: false } });
  await server.listen();
  server.printUrls();
}
