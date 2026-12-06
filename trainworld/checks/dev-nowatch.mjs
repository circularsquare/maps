// The app's Vite dev server on its own port with file watching and HMR off, so other agents' edits
// do not reload the page mid-check. Modules are read once, when first asked for: restart it after
// editing the app.
//   node trainworld/checks/dev-nowatch.mjs <port>      (pick a port 6100-6199 nobody else uses)
// TW_APP_DIR serves a copy of app/ instead (the world run's gate freezes one, T-2298); the copy needs node_modules,
// a sibling `data` folder, and `sim/save-levels`, since vite.config.ts reads ../data/* and ../sim/save-levels.
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
const root = (process.env.TW_APP_DIR ?? fileURLToPath(new URL('../app', import.meta.url))).replace(/\\/g, '/');
const port = Number(process.argv[2] ?? process.env.PORT);
if (!port) { console.error('usage: node checks/dev-nowatch.mjs <port>'); process.exit(2); }
const require = createRequire(root + '/package.json');
const { createServer } = await import(pathToFileURL(require.resolve('vite')).href);
// T-5133: app/node_modules is a junction shared across worktrees, so Vite's default node_modules/.vite cache
// is invalidated and raced on every time another tree starts Vite. Give each app root its own cacheDir in temp.
const cacheDir = join(tmpdir(), 'tw-vite-cache', createHash('sha1').update(root.toLowerCase()).digest('hex').slice(0, 12));
const server = await createServer({ root, configFile: root + '/vite.config.ts', cacheDir, server: { port, strictPort: true, watch: null, hmr: false } });
await server.listen();
server.printUrls();
