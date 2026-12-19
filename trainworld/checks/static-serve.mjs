// Static server with HTTP Range, as the site serves a production build: /assets/ cached for 4 h (T-4768: the preload's
// copy of a worker script or WASM is the one the workers start from), everything else no-store. Used by
// tools/perf_bench.mjs and checks/load-invariants.mjs, and alone for startup timing of a scratch production build
// (checks/startup-timing.mjs): node trainworld/checks/static-serve.mjs <dir> <port>
// REQLOG=<file>: each request's status and path appended to it (tools/aws/bench.py lists the packs a machine lacked).
import { createServer } from 'node:http';
import { createServer as createNetServer } from 'node:net';
import { appendFileSync, createReadStream, existsSync, statSync } from 'node:fs';
import { pipeline } from 'node:stream';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.geojson': 'application/geo+json', '.wasm': 'application/wasm', '.png': 'image/png', '.svg': 'image/svg+xml', '.pbf': 'application/x-protobuf', '.woff2': 'font/woff2', '.ttf': 'font/ttf', '.webmanifest': 'application/manifest+json' };

/** Resolve `rel` strictly inside `root` (blocking `..` and sibling-prefix dirs like `dist2`); null if outside or not a file. */
export function safePath(root, rel) {
  const absRoot = resolve(root);
  const prefix = absRoot.endsWith(sep) ? absRoot : absRoot + sep;
  const target = resolve(absRoot, String(rel).replace(/^[/\\]+/, ''));
  if (target !== absRoot && !target.startsWith(prefix)) return null;
  if (!existsSync(target) || statSync(target).isDirectory()) return null;
  return target;
}

function probeHost(port, host) {
  return new Promise((ok, fail) => {
    const s = createNetServer();
    s.unref();
    s.once('error', (err) => {
      if (err.code === 'EADDRNOTAVAIL' || err.code === 'EAFNOSUPPORT') return ok();
      if (err.code === 'EADDRINUSE') return fail(new Error(`port ${port} is already in use on ${host}`));
      fail(err);
    });
    s.listen({ port, host, exclusive: true }, () => s.close(() => ok()));
  });
}

/** Backstop for fixed-port callers: fail fast if `port` is already bound on 127.0.0.1 or ::1. */
export async function assertPortFree(port) {
  if (!port) return;
  await probeHost(port, '127.0.0.1');
  await probeHost(port, '::1');
}

/** Serve `dir` on 127.0.0.1:`port` (0: any free port), optionally falling back to `fallbackDir`.
 * `onRequest({ path, range, status, bytes }, res)` is called as each request arrives, before anything is sent
 * (`bytes` the body's length, 0 for a 404 or HEAD). Resolves to `{ url, port, close }`. */
export async function serveStatic(dir, { port = 0, onRequest = null, reqlog = process.env.REQLOG, fallbackDir = null } = {}) {
  const root = resolve(dir);
  const fallbackRoot = fallbackDir ? resolve(fallbackDir) : null;
  if (port) await assertPortFree(port);
  const server = createServer((req, res) => {
    let p;
    try { p = decodeURIComponent((req.url ?? '/').split('?')[0]); }
    catch { res.statusCode = 400; return res.end(); }
    if (p.endsWith('/')) p += 'index.html';
    if (reqlog) res.on('finish', () => { try { appendFileSync(reqlog, res.statusCode + ' ' + p + '\n'); } catch { /* best effort */ } });
    const file = safePath(root, p) ?? (fallbackRoot ? safePath(fallbackRoot, p) : null);
    const range = req.headers.range ?? null;
    if (!file) {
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
  return new Promise((ok, fail) => {
    server.once('error', fail);
    server.listen({ port, host: '127.0.0.1', exclusive: true }, () => {
      const boundPort = server.address().port;
      ok({
        url: `http://127.0.0.1:${boundPort}/`,
        port: boundPort,
        close: () => new Promise((r) => server.close(() => r())),
      });
    });
  });
}

const samePath = (a, b) => resolve(a).toLowerCase() === resolve(b).toLowerCase();  // Windows: the drive letter's case varies
if (process.argv[1] && samePath(process.argv[1], fileURLToPath(import.meta.url))) {
  const port = Number(process.argv[3] ?? 6101);
  serveStatic(process.argv[2], { port }).then(
    ({ url }) => console.log(`serving ${resolve(process.argv[2])} at ${url}`),
    (err) => { console.error(err.message ?? err); process.exit(1); },
  );
}
