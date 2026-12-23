// What perf_bench, edit_bench, and fps_bench share: paths, core claims, NOISY stamp, dist serving/verification, and source-map decoding.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { safePath, serveStatic } from '../checks/static-serve.mjs';

export const HERE = fileURLToPath(new URL('.', import.meta.url));
export const TREE = resolve(HERE, '../..');
export const MAPS = TREE.replace(/[\\/]\.tw-trees[\\/][^\\/]+$/, '');
export const TREE_NAME = TREE === MAPS ? null : basename(TREE);
export const NOISY_OTHERS = 4;

/** `asked` (--baseline, published) sets the stored numbers every tree's run is judged against: the main tree's only */
export function refuseReferenceInTree(asked) {
  if (!TREE_NAME || !asked) return;
  console.error('REFUSED in tree ' + TREE_NAME + ': ' + asked + ' is the orchestrator\'s, on master');
  process.exit(2);
}

/** `--no-core-ledger`: every core counts as free and none is claimed, on a computer without cores.py (ops/laptop_bench.mjs) */
export const CORE_LEDGER = !process.argv.includes('--no-core-ledger');
if (!CORE_LEDGER && existsSync(join(MAPS, 'cores.py'))) throw new Error('--no-core-ledger is for a computer without cores.py: this one shares its cores through it');

/** cores.py total: false when the ledger is over the cap now, or was at any point since `since` (epoch s) */
export const withinCap = (since) => !CORE_LEDGER || spawnSync('python', [join(MAPS, 'cores.py'), 'total', ...(since ? ['--since', String(since)] : [])], { stdio: 'ignore', windowsHide: true, cwd: MAPS }).status === 0;

/** cores claimed by anyone, from the ledger (cores.py list's last line); null when unreadable */
export function claimedNow() {
  if (!CORE_LEDGER) return null;
  const r = spawnSync('python', [join(MAPS, 'cores.py'), 'list'], { encoding: 'utf8', windowsHide: true, cwd: MAPS });
  const m = /claimed (\d+) of cap (\d+)/.exec(r.stdout ?? '');
  return m ? Number(m[1]) : null;
}

/** Cores claimed beyond the run's own, tracked at the start and the end: sample() at each, then stamp() */
export function noiseWatch(own) {
  const seen = [];
  return {
    sample() { const c = claimedNow(); if (c != null) seen.push(Math.max(0, c - own)); },
    /** the most others seen when it was over the limit, else null */
    stamp() { if (process.env.TW_CORE_HOLD) return null; /* cores held (bench_hold.ps1): other claims no longer share them */ const m = Math.max(0, ...seen); return m > NOISY_OTHERS ? m : null; },
  };
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const r1 = (x, d = 1) => (typeof x === 'number' ? Math.round(x * 10 ** d) / 10 ** d : x);
export const median = (a) => {
  const s = a.filter((x) => typeof x === 'number' && !Number.isNaN(x)).sort((x, y) => x - y);
  if (!s.length) return null;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/** Claim cores from the root ledger (cores.py); TW_CORE_HOLD bypasses when bench_hold.ps1 already claimed them. */
export function claim(want, name, what, min = want) {
  if (process.env.TW_CORE_HOLD) return Number(process.env.TW_CORE_HOLD);
  if (!CORE_LEDGER) return want;
  const r = spawnSync('python', [join(MAPS, 'cores.py'), 'claim', String(want), name, '--pid', String(process.pid), '--min', String(min), '--timeout', '1800', what], { encoding: 'utf8', windowsHide: true, cwd: MAPS, stdio: ['ignore', 'pipe', 'inherit'] });
  const n = Number((r.stdout ?? '').trim().split('\n').at(-1));
  return r.status === 0 && n >= 1 ? n : null;
}

/** gives back what `claim` took: under a hold it took nothing, and the name may be another run's */
export const release = (name) => CORE_LEDGER && !process.env.TW_CORE_HOLD && spawnSync('python', [join(MAPS, 'cores.py'), 'release', name], { stdio: 'ignore', windowsHide: true, cwd: MAPS });

// ---------------------------------------------------------------------------------------------- the internet

/** Chrome's flag for a page that reaches this computer and `hosts`, nothing else. A name covers itself only, not its subdomains. */
export const onlyHosts = (hosts = []) => '--host-resolver-rules=' + ['MAP * ~NOTFOUND', ...['127.0.0.1', ...hosts].map((h) => 'EXCLUDE ' + h)].join(', ');
/** where the live game and its map get their files, all of them only read */
export const FILE_HOSTS = ['anita.garden', 'data.anita.garden', 'tiles.openfreemap.org', 's3.amazonaws.com'];
/** what a test must never reach, or it counts as a player: play counts, statistics, sign-in, leaderboards, saves; Google's sign-in; visitor counts */
const KEPT_OUT = ['market.anita.garden', 'accounts.google.com', 'static.cloudflareinsights.com'];

/** Lets `page` read from `hosts` and send nothing (call it before the page opens, in a Chrome with `onlyHosts(hosts)`). Returns two
 * sets that fill as it runs: `blocked`, what was kept out, and `missing`, files it asked for and didn't get. A tile's numbers are *.
 * It covers this page and its workers, not a popup, a shared worker, a WebSocket or an address given as a number: the game uses none. */
export async function readOnly(page, hosts = FILE_HOSTS) {
  const blocked = new Set(), missing = new Set();
  const note = (r, why) => {
    const u = new URL(r.url());
    if (!/^https?:$/.test(u.protocol) || u.hostname === '127.0.0.1') return;
    const name = u.origin + u.pathname.replace(/\/\d+(?=[/.]|$)/g, '/*');
    if (r.method() !== 'GET' || KEPT_OUT.includes(u.hostname)) blocked.add(r.method() + ' ' + name);
    else missing.add(name + ' (' + why + ')');
  };
  // (a tile no longer in view is given up by the page itself)
  page.on('requestfailed', (r) => { if (r.failure()?.errorText !== 'net::ERR_ABORTED') note(r, r.failure()?.errorText); });
  page.on('response', (r) => { if (r.status() >= 400) note(r.request(), r.status()); });
  // Playwright's own route() would turn the browser's cache off for the whole page, which players have
  const cdp = await page.context().newCDPSession(page);
  cdp.on('Fetch.requestPaused', ({ requestId, request }) => {
    (request.method === 'GET' ? cdp.send('Fetch.continueRequest', { requestId }) : cdp.send('Fetch.failRequest', { requestId, errorReason: 'BlockedByClient' })).catch(() => { /* the page closed */ });
  });
  await cdp.send('Fetch.enable', { patterns: hosts.map((h) => ({ urlPattern: '*://' + h + '*' })) });
  return { blocked, missing };
}

/** How much of the window the map and the lines really fill, 0 to 1, from the screen's pixels: each one's canvas shown by itself over
 * a colour neither has. Leaves a picture of the game in `picture`. */
export async function readDrawn(page, picture) {
  mkdirSync(dirname(picture), { recursive: true });
  await page.screenshot({ path: picture });
  const share = async (canvas) => {
    const alone = await page.addStyleTag({ content: `html, body { background: #f0f !important } body * { visibility: hidden !important } ${canvas} { visibility: visible !important }` });
    const png = (await page.screenshot()).toString('base64');
    await alone.evaluate((e) => e.remove());
    return page.evaluate(async (png) => {
      const im = await createImageBitmap(new Blob([Uint8Array.from(atob(png), (c) => c.charCodeAt(0))]));
      const c = new OffscreenCanvas(im.width, im.height).getContext('2d');
      c.drawImage(im, 0, 0);
      const d = c.getImageData(0, 0, im.width, im.height).data;
      let n = 0;
      for (let i = 0; i < d.length; i += 4) if (255 - d[i] + d[i + 1] + 255 - d[i + 2] > 12) n++;
      return Math.round((1e4 * n) / (d.length / 4)) / 1e4;
    }, png);
  };
  return { map: await share('#map .maplibregl-canvas'), lines: await share('#map canvas.overlay') };
}

// ---------------------------------------------------------------------------------------------- dist identity & verification

const ENTRY_SCRIPT_RE = /<script\b[^>]*\bsrc=["'](?:[^"']*\/)?(index-[^"'/?#]+\.js)(?:[?#][^"']*)?["']/i;
const ENTRY_URL_RE = /(?:^|\/)(index-[^/?#]+\.js)(?:[?#]|$)/;
const DEV_SCRIPT_RE = /\/(?:@vite\/client|src\/main\.ts)(?:[?#]|$)/;

function readOptionalJson(path) {
  return existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : {};
}

/** Single reader of a built dist's identity: entry bundle from `index.html` (required) and optional `build.json` / `perf-build.json` / `frozen.json` (pipeline/freeze.py build). */
export function readDistIdentity(dist) {
  const absDist = resolve(dist);
  const indexPath = join(absDist, 'index.html');
  if (!existsSync(indexPath)) throw new Error(`dist missing index.html: ${absDist}`);
  const html = readFileSync(indexPath, 'utf8');
  const m = ENTRY_SCRIPT_RE.exec(html);
  if (!m) throw new Error(`dist index.html has no built entry bundle (assets/index-*.js): ${absDist}`);
  const b = readOptionalJson(join(absDist, 'build.json'));
  const p = readOptionalJson(join(absDist, 'perf-build.json'));
  const f = readOptionalJson(join(absDist, 'frozen.json'));
  return {
    dist: absDist,
    bundle: m[1],
    build: b.build ?? null,
    version: b.version ?? null,
    label: p.label ?? null,
    commit: p.commit ?? f.commit ?? null,
    wasm: p.wasm ?? null,
    freeze: f.stamp ?? null,
  };
}

/** Verify the live page loaded the expected built bundle and not a Vite dev server (DOM scripts only; zero network fetches). */
export async function verifyBenchPage(page, expected) {
  const scripts = await page.evaluate(() =>
    Array.from(document.scripts, (s) => s.getAttribute('src') || s.src || '').filter(Boolean),
  );
  const devHit = scripts.find((s) => DEV_SCRIPT_RE.test(s));
  if (devHit) {
    throw new Error(`refusing Vite dev server on page (found ${devHit}); expected built bundle ${expected.bundle}`);
  }
  const found = [];
  for (const s of scripts) {
    const m = ENTRY_URL_RE.exec(s);
    if (m) found.push(m[1]);
  }
  if (!found.length) {
    throw new Error(`page is missing built entry bundle ${expected.bundle} (scripts: ${scripts.join(', ') || 'none'})`);
  }
  if (!found.includes(expected.bundle)) {
    throw new Error(`page loaded bundle ${found.join(', ')} instead of expected ${expected.bundle}`);
  }
  return {
    bundle: expected.bundle,
    build: expected.build,
    version: expected.version,
    label: expected.label,
    commit: expected.commit,
  };
}

/** Read dist identity, serve it on 127.0.0.1 (port 0 by default), and return `{ url, port, close, dist, expected, verifyPage }`. */
export async function serveBenchDist(dist, opts = {}) {
  const expected = readDistIdentity(dist);
  const srv = await serveStatic(expected.dist, opts);
  return {
    ...srv,
    dist: expected.dist,
    expected,
    verifyPage: (page) => verifyBenchPage(page, expected),
  };
}

// ---------------------------------------------------------------------------------------------- hidden source maps (Source Map v3 VLQ)

const VLQ_CHAR = new Int8Array(128).fill(-1);
for (let i = 0; i < 64; i++) {
  VLQ_CHAR['ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.charCodeAt(i)] = i;
}

function decodeMappings(mappings) {
  const lines = [];
  let line = [];
  let srcIdx = 0, srcLine = 0, srcCol = 0, nameIdx = 0;
  let genCol = 0;
  const len = mappings.length;
  let i = 0;

  const nextVlq = () => {
    let res = 0, shift = 0;
    while (i < len) {
      const code = mappings.charCodeAt(i++);
      const digit = code < 128 ? VLQ_CHAR[code] : -1;
      if (digit < 0) throw new Error('invalid VLQ character in source map');
      res += (digit & 31) << shift;
      shift += 5;
      if ((digit & 32) === 0) return (res & 1) ? -(res >> 1) : (res >> 1);
    }
    throw new Error('truncated VLQ in source map');
  };

  while (i < len) {
    const ch = mappings.charCodeAt(i);
    if (ch === 59) { // ';'
      lines.push(line);
      line = [];
      genCol = 0;
      i++;
      continue;
    }
    if (ch === 44) { // ','
      i++;
      continue;
    }
    genCol += nextVlq();
    let sIdx = -1, sLine = -1, sCol = -1, nIdx = -1;
    if (i < len && mappings.charCodeAt(i) !== 44 && mappings.charCodeAt(i) !== 59) {
      srcIdx += nextVlq();
      srcLine += nextVlq();
      srcCol += nextVlq();
      sIdx = srcIdx;
      sLine = srcLine;
      sCol = srcCol;
      if (i < len && mappings.charCodeAt(i) !== 44 && mappings.charCodeAt(i) !== 59) {
        nameIdx += nextVlq();
        nIdx = nameIdx;
      }
    }
    line.push({ genCol, srcIdx: sIdx, srcLine: sLine, srcCol: sCol, nameIdx: nIdx });
  }
  lines.push(line);
  return lines;
}

function cleanSource(raw, sourceRoot = '') {
  const full = sourceRoot ? (sourceRoot.endsWith('/') ? sourceRoot + raw : sourceRoot + '/' + raw) : raw;
  const norm = full.replace(/\\/g, '/').replace(/^(\.\.\/)+/, '').replace(/^\.\//, '');
  const idx = norm.indexOf('src/');
  return idx >= 0 ? norm.slice(idx) : norm;
}

function toRelPath(urlOrFile) {
  if (!urlOrFile || typeof urlOrFile !== 'string') return null;
  let p = urlOrFile;
  try {
    if (/^https?:\/\//i.test(p)) p = new URL(p).pathname;
  } catch { /* treat as path */ }
  p = p.split(/[?#]/)[0].replace(/^\/+/, '');
  return p || null;
}

/** Lazy-loading Source Map v3 resolver for a built dist (`.js` + hidden `.js.map`). Degrades cleanly when no `.map` exists. */
export function createSourceMapper(distDir) {
  const absDist = resolve(distDir);
  const mapCache = new Map();
  const lineStartsCache = new Map();

  function loadMap(rel) {
    if (mapCache.has(rel)) return mapCache.get(rel);
    const mapFile = safePath(absDist, rel + '.map');
    if (!mapFile) {
      mapCache.set(rel, null);
      return null;
    }
    try {
      const raw = JSON.parse(readFileSync(mapFile, 'utf8'));
      const sourceRoot = raw.sourceRoot ?? '';
      const parsed = {
        sources: (raw.sources ?? []).map((s) => cleanSource(s, sourceRoot)),
        names: raw.names ?? [],
        lines: decodeMappings(raw.mappings ?? ''),
      };
      mapCache.set(rel, parsed);
      return parsed;
    } catch {
      mapCache.set(rel, null);
      return null;
    }
  }

  function loadLineStarts(rel) {
    if (lineStartsCache.has(rel)) return lineStartsCache.get(rel);
    const jsFile = safePath(absDist, rel);
    if (!jsFile) {
      lineStartsCache.set(rel, null);
      return null;
    }
    const text = readFileSync(jsFile, 'utf8');
    const starts = [0];
    for (let i = 0; i < text.length; i++) {
      if (text.charCodeAt(i) === 10) starts.push(i + 1);
    }
    lineStartsCache.set(rel, starts);
    return starts;
  }

  function resolvePos(urlOrFile, line1, col1) {
    const rel = toRelPath(urlOrFile);
    if (!rel || !Number.isFinite(line1) || !Number.isFinite(col1) || line1 < 1 || col1 < 1) return null;
    const map = loadMap(rel);
    if (!map) return null;
    const segs = map.lines[line1 - 1];
    if (!segs || !segs.length) return null;
    const col0 = col1 - 1;
    let lo = 0, hi = segs.length - 1, best = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (segs[mid].genCol <= col0) { best = mid; lo = mid + 1; }
      else hi = mid - 1;
    }
    if (best < 0) return null;
    const seg = segs[best];
    if (seg.srcIdx < 0) return null;
    const source = map.sources[seg.srcIdx] ?? null;
    if (!source) return null;
    const line = seg.srcLine + 1;
    const col = seg.srcCol + 1;
    const name = seg.nameIdx >= 0 ? (map.names[seg.nameIdx] ?? null) : null;
    return { source, line, col, name, formatted: `${source}:${line}:${col}${name ? ` (${name})` : ''}` };
  }

  function resolveOffset(urlOrFile, charOffset) {
    const rel = toRelPath(urlOrFile);
    if (!rel || !Number.isFinite(charOffset) || charOffset < 0) return null;
    const starts = loadLineStarts(rel);
    if (!starts) return null;
    let lo = 0, hi = starts.length - 1, line0 = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (starts[mid] <= charOffset) { line0 = mid; lo = mid + 1; }
      else hi = mid - 1;
    }
    return resolvePos(rel, line0 + 1, charOffset - starts[line0] + 1);
  }

  function resolveLoaf(entries) {
    if (!Array.isArray(entries)) return [];
    return entries.map((e) => ({
      ...e,
      scripts: (e.scripts ?? []).map((s) => {
        const loc = s.sourceURL && typeof s.sourceCharPosition === 'number' && s.sourceCharPosition >= 0
          ? resolveOffset(s.sourceURL, s.sourceCharPosition)
          : null;
        return loc
          ? { ...s, source: loc.source, line: loc.line, col: loc.col, name: loc.name, formatted: loc.formatted }
          : { ...s, formatted: null };
      }),
    }));
  }

  return { resolvePos, resolveOffset, resolveLoaf };
}
