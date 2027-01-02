// What the downloadable game's window may ask for, and where each answer comes from. The game's own page and files come
// from its built folder. A file of the web is asked for as app://trainsworld/net/<host>/<path> and gives the same bytes,
// from disk (`files/<host>/<path>`) if it is there, else from the web.
'use strict';
const fs = require('node:fs/promises');
const path = require('node:path');

/** Players' saves are kept under this address: changing it hides every one of them. */
const PAGE = 'app://trainsworld/';
const DESKTOP = 'https://anita.garden/trainsworld/desktop.json';
const INNER = PAGE + 'net/';
/** The web addresses the game's files come from. The hills' bucket is named, since anyone can have one on that host. */
const WEB_FILES = [
  'https://tiles.openfreemap.org/',
  'https://s3.amazonaws.com/elevation-tiles-prod/',
  'https://data.anita.garden/',
  'https://tiles.maps.eox.at/',
  'https://cyberjapandata.gsi.go.jp/',
  'https://basemap.nationalmap.gov/',
];
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.txt': 'text/plain; charset=utf-8',
  '.json': 'application/json', '.geojson': 'application/geo+json', '.webmanifest': 'application/manifest+json', '.wasm': 'application/wasm',
  '.pbf': 'application/x-protobuf', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp',
  '.woff2': 'font/woff2', '.ttf': 'font/ttf', '.wav': 'audio/wav',
};
const CHUNK = 1 << 20;

const parsed = (address) => { try { return new URL(address); } catch { return null; } };
const isWebFile = (url) => WEB_FILES.some((start) => url.href.startsWith(start));

/** Whether the page may ask for `address` at all. */
function mayAsk(address) {
  const url = parsed(address);
  return !!url && (address === DESKTOP || url.protocol === 'blob:' || url.protocol === 'data:' || url.href.startsWith(PAGE) || isWebFile(url));
}
/** Whether the window may go to `address`: only the game's own page, never a file fetched for it. */
function isPage(address) {
  const url = parsed(address);
  return !!url && url.href.startsWith(PAGE) && !url.href.startsWith(INNER);
}
/** Whether a link may be handed to the player's browser. */
function opensOutside(address) {
  return ['https:', 'http:'].includes(parsed(address)?.protocol);
}

/** The path of `rel` (as an address has it) inside `root`, or null if it climbs out or can't be read as a path. */
function inside(root, rel) {
  let name;
  try { name = decodeURIComponent(rel); } catch { return null; }
  if (name.includes('\0')) return null;
  const at = path.resolve(root, './' + name);
  return at.startsWith(path.resolve(root) + path.sep) ? at : null;
}

/** The first and last byte `range` asks of a file of `size` bytes, null for the whole file, false if it has none of them. */
function bytesOf(range, size) {
  const m = /^bytes=(\d*)-(\d*)$/.exec(range ?? '');
  if (!m || (!m[1] && !m[2])) return null;
  const from = m[1] ? Number(m[1]) : Math.max(0, size - Number(m[2]));
  const to = m[1] && m[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
  return from <= to ? [from, to] : false;
}

/** Bytes `from` to `to` of an open file, read as they are taken. */
function bodyOf(file, from, to) {
  let at = from;
  return new ReadableStream({
    async pull(out) {
      try {
        const { bytesRead, buffer } = await file.read({ buffer: new Uint8Array(Math.min(CHUNK, to + 1 - at)), position: at });
        if (!bytesRead) throw new Error('the file got shorter while it was read');
        out.enqueue(buffer.subarray(0, bytesRead));
        at += bytesRead;
      } catch (err) { await file.close(); throw err; }
      if (at > to) { await file.close(); out.close(); }
    },
    cancel: () => file.close(),
  }, { highWaterMark: 0 });
}

/** The answer from `file` on disk, or null if there is no such file. */
async function fromDisk(file, req) {
  const info = file && await fs.stat(file).catch(() => null);
  if (!info?.isFile()) return null;
  const headers = { 'content-type': TYPES[path.extname(file).toLowerCase()] ?? 'application/octet-stream', 'accept-ranges': 'bytes' };
  const part = bytesOf(req.headers.get('range'), info.size);
  if (part === false) return new Response(null, { status: 416, headers: { ...headers, 'content-range': `bytes */${info.size}` } });
  const [from, to] = part ?? [0, info.size - 1];
  headers['content-length'] = String(to + 1 - from);
  if (part) headers['content-range'] = `bytes ${from}-${to}/${info.size}`;
  const body = req.method === 'HEAD' || to < from ? null : bodyOf(await fs.open(file), from, to);
  return new Response(body, { status: part ? 206 : 200, headers });
}

/** The answer from the web at `url`. A redirect fails, as it could lead to any other host. */
async function fromWeb(url, req, fetchWeb) {
  const range = req.headers.get('range');
  const got = await fetchWeb(url.href, { method: req.method, redirect: 'error', credentials: 'omit', ...(range ? { headers: { range } } : {}) });
  const headers = new Headers(got.headers);
  // the body arrives unpacked, so these two no longer describe it
  headers.delete('content-encoding');
  headers.delete('content-length');
  return new Response(got.body, { status: got.status, headers });
}

/** The built page, told where the app answers for the web's files. */
async function page(dist) {
  const html = await fs.readFile(path.join(dist, 'index.html'), 'utf8');
  // text ahead of it, as in the website's copy (its first lines are for GitHub Pages), would switch the page's content policy off
  if (!/^<!doctype html>\s*<html[^>]*>\s*<head>/i.test(html)) throw new Error('index.html does not start with its <head>');
  return new Response(html.replace('<head>', `<head>\n    <meta name="tw-files" content="${INNER}">`), { headers: { 'content-type': TYPES['.html'] } });
}

/** What answers every app:// request: `dist` the built game, `files` the folder of files kept on disk, `fetchWeb` fetch. */
function answers({ dist, files, fetchWeb }) {
  const missing = () => new Response(null, { status: 404 });
  return async (req) => {
    try {
      const url = parsed(req.url);
      if (!url?.href.startsWith(PAGE) || !['GET', 'HEAD'].includes(req.method)) return missing();
      if (!url.href.startsWith(INNER)) {
        const rel = url.pathname.slice(1);
        if (rel === '' || rel === 'index.html') return await page(dist);
        return await fromDisk(inside(dist, rel), req) ?? missing();
      }
      const web = parsed('https://' + url.href.slice(INNER.length));
      if (!web || !isWebFile(web)) return missing();
      const kept = inside(path.join(files, web.host), web.pathname.slice(1));
      if (!kept) return missing();
      return await fromDisk(kept, req) ?? await fromWeb(web, req, fetchWeb);
    } catch {
      return Response.error(); // as a failed connection, which the game tries again
    }
  };
}

const parts = (s) => typeof s === 'string' && /^\d+(\.\d+)+$/.test(s) && s.split('.').map(Number);
function isNewer(version, current) {
  const a = parts(version), b = parts(current);
  if (!a || !b) return false;
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const d = (a[i] ?? 0) - (b[i] ?? 0);
    if (d) return d > 0;
  }
  return false;
}

function latest(manifest) {
  const valid = (d) => parts(d?.version) && typeof d.dataVersion === 'string'
    && /^(?:v\d+(?:\.\d+)+|\d{4}-\d\d-\d\d[a-z]?)$/.test(d.dataVersion)
    && Array.isArray(d.files) && d.files.length && d.files.every((f) =>
      typeof f?.url === 'string' && /^https:\/\/[^/\s]+\/\S+$/.test(f.url) && Number.isSafeInteger(f.size)
      && f.size > 0 && typeof f.sha256 === 'string' && /^[a-f0-9]{64}$/.test(f.sha256));
  const list = manifest?.downloads;
  return Array.isArray(list) && list.every(valid) ? list[0]?.version : undefined;
}

module.exports = { DESKTOP, isNewer, latest, PAGE, INNER, mayAsk, isPage, opensOutside, answers };
