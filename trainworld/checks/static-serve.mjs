// Static server with HTTP Range, as the site serves a production build: /assets/ cached for 4 h (T-4768: the preload's
// copy of a worker script or WASM is the one the workers start from), everything else no-store. Used by
// tools/perf_bench.mjs and checks/load-invariants.mjs, and alone for startup timing of a scratch production build
// (checks/startup-timing.mjs): node trainworld/checks/static-serve.mjs <dir> <port>
// REQLOG=<file>: each request's status and path appended to it (tools/aws/bench.py lists the packs a machine lacked).
import { createServer } from 'node:http';
import { appendFileSync, createReadStream, existsSync, statSync } from 'node:fs';
import { pipeline } from 'node:stream';
import { join, resolve, extname } from 'node:path';
import { fileURLToPath } from 'node:url';

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.geojson': 'application/geo+json', '.wasm': 'application/wasm', '.png': 'image/png', '.svg': 'image/svg+xml', '.pbf': 'application/x-protobuf', '.woff2': 'font/woff2', '.ttf': 'font/ttf', '.webmanifest': 'application/manifest+json' };

/** Serve `dir` on 127.0.0.1:`port` (0: any free port). `onRequest({ path, range, status, bytes }, res)` is called as each
 * request arrives, before anything is sent (`bytes` the body's length, 0 for a 404 or HEAD). Resolves to
 * `{ url, close }`. */
export function serveStatic(dir, { port = 0, onRequest = null, reqlog = process.env.REQLOG } = {}) {
  const root = resolve(dir);
  const server = createServer((req, res) => {
    let p = decodeURIComponent((req.url ?? '/').split('?')[0]);
    if (p.endsWith('/')) p += 'index.html';
    if (reqlog) res.on('finish', () => { try { appendFileSync(reqlog, res.statusCode + ' ' + p + '\n'); } catch { /* best effort */ } });
    const file = join(root, p);
    const range = req.headers.range ?? null;
    if (!file.startsWith(root) || !existsSync(file) || statSync(file).isDirectory()) {
      onRequest?.({ path: p, range, status: 404, bytes: 0 }, res);
      res.statusCode = 404;
      return res.end();
    }
    const size = statSync(file).size;
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Cache-Control', p.startsWith('/assets/') ? 'public, max-age=14400' : 'no-store');
    res.setHeader('Content-Type', TYPES[extname(file)] ?? 'application/octet-stream');
    const m = /bytes=(\d+)-(\d*)/.exec(range ?? '');
    let a = 0, b = size - 1;
    if (m) { a = Number(m[1]); b = m[2] ? Math.min(Number(m[2]), size - 1) : size - 1; res.statusCode = 206; res.setHeader('Content-Range', `bytes ${a}-${b}/${size}`); }
    res.setHeader('Content-Length', b - a + 1);
    onRequest?.({ path: p, range, status: res.statusCode, bytes: req.method === 'HEAD' ? 0 : b - a + 1 }, res);
    if (req.method === 'HEAD') return res.end();
    pipeline(createReadStream(file, { start: a, end: b }), res, () => {});
  });
  return new Promise((r) => server.listen(port, '127.0.0.1', () => r({ url: 'http://127.0.0.1:' + server.address().port + '/', close: () => server.close() })));
}

const samePath = (a, b) => resolve(a).toLowerCase() === resolve(b).toLowerCase();  // Windows: the drive letter's case varies
if (process.argv[1] && samePath(process.argv[1], fileURLToPath(import.meta.url))) {
  const port = Number(process.argv[3] ?? 6101);
  serveStatic(process.argv[2], { port }).then(() => console.log(`serving ${resolve(process.argv[2])} on ${port}`));
}
