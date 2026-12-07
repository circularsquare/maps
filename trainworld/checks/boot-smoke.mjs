// T-5133: fast (~10-15 s) headless WebGL boot smoke check. Verifies page load, WebGL2 context and every
// NetworkRenderer shader program link, initial frames rendered, and 0 console/page errors.
//   node trainworld/checks/boot-smoke.mjs [url | --port <port>] [--city nyc] [--timeout 45] [--json]
// Without a URL or --port, starts its own dev-nowatch.mjs on a free port in 6100-6199 and stops it on exit.
// Exit 1: the app failed to boot. Exit MACHINE_EXIT: no cores, browser or dev server, or a timeout with no app error.
import { createServer } from 'node:net';
import { MACHINE_EXIT } from './cores.mjs';
import { collectErrors, launchChrome, startVite } from './lib.mjs';
import { STATE } from './lib/reads.mjs';

function parseArgs(argv) {
  const opt = { url: null, port: null, city: 'nyc', timeout: 45, json: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--port') opt.port = Number(argv[++i]);
    else if (a === '--city') opt.city = argv[++i];
    else if (a === '--timeout') opt.timeout = Number(argv[++i]);
    else if (a === '--json') opt.json = true;
    else if (/^https?:\/\//.test(a)) opt.url = a;
    else if (/^\d+$/.test(a)) opt.port = Number(a);
  }
  return opt;
}

function portFree(port) {
  return new Promise((resolve) => {
    const s = createServer();
    s.once('error', () => resolve(false));
    s.once('listening', () => s.close(() => resolve(true)));
    s.listen(port, '127.0.0.1');
  });
}

async function pickFreePort() {
  const start = Math.floor(Math.random() * 100);
  for (let i = 0; i < 100; i++) {
    const p = 6100 + ((start + i) % 100);
    if (await portFree(p)) return p;
  }
  throw new Error('no free port in 6100-6199');
}

const opt = parseArgs(process.argv.slice(2));
const timeoutMs = Math.max(5000, (opt.timeout || 45) * 1000);
process.env.TW_CORES_WANT ??= '1';
process.env.TW_CORES_MIN ??= '1';

const t0 = Date.now();
let vite = null;
let chrome = null;
const errors = [];

try {
  let baseUrl = opt.url ?? (opt.port ? `http://localhost:${opt.port}/` : null);
  if (!baseUrl) {
    const p = await pickFreePort();
    vite = await startVite(p);
    baseUrl = vite.url;
  }
  chrome = await launchChrome({ prefix: 'tw-boot-smoke-', size: [1280, 800] });
  const page = await chrome.ctx.newPage();
  collectErrors(page, errors);

  let failBoot = null;
  let errTimer = null;
  const bootFail = new Promise((_, rej) => { failBoot = rej; });
  page.on('crash', () => failBoot(new Error('page crashed during boot')));
  page.on('pageerror', (e) => { errTimer ??= setTimeout(() => failBoot(new Error(`pageerror: ${e.message}`)), 300); });
  page.on('console', (m) => {
    if (m.type() === 'error' && /^load failed:/i.test(m.text())) failBoot(new Error(m.text().split('\n')[0]));
  });

  const sep = baseUrl.includes('?') ? '&' : '?';
  const url = `${baseUrl}${sep}debug=1&lang=en&paused=1&new=1&city=${encodeURIComponent(opt.city)}&demandWorkers=1&v=${Date.now()}`;
  await Promise.race([
    (async () => {
      await page.goto(url, { timeout: timeoutMs });
      await page.waitForFunction(STATE.ready, undefined, { timeout: timeoutMs });
    })(),
    bootFail,
  ]);
  if (errTimer) clearTimeout(errTimer);

  // Wait two animation frames so MapLibre and NetworkRenderer execute at least one draw pass.
  const glCheck = await page.evaluate(() => new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(() => {
      const tw = window.tw;
      const canvas = tw?.map?.getCanvas?.();
      const r = tw?.renderer;
      const gl = r?.gl ?? canvas?.getContext?.('webgl2') ?? null;
      if (!canvas || !gl) {
        resolve({ ok: false, reason: 'missing WebGL2 canvas/context' });
        return;
      }
      const lost = gl.isContextLost();
      const programs = [];
      const unlinked = [];
      if (r && typeof WebGLProgram !== 'undefined') {
        for (const [k, v] of Object.entries(r)) {
          if (v instanceof WebGLProgram) {
            programs.push(k);
            if (!gl.getProgramParameter(v, gl.LINK_STATUS)) unlinked.push(k);
          }
        }
      }
      const glError = gl.getError();
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      const gpu = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
      resolve({
        ok: !lost && canvas.width > 0 && canvas.height > 0 && programs.length > 0 && unlinked.length === 0 && glError === 0,
        lost,
        width: canvas.width,
        height: canvas.height,
        programs: programs.length,
        unlinked,
        glError,
        gpu: String(gpu ?? ''),
      });
    }));
  }));

  const elapsedS = Math.round((Date.now() - t0) / 100) / 10;
  const ok = glCheck.ok && errors.length === 0;
  const result = { ok, city: opt.city, elapsedS, ...glCheck, errors };
  if (opt.json) console.log(JSON.stringify(result));
  else if (ok) {
    console.log(`PASS boot-smoke: ${opt.city} loaded in ${elapsedS} s, WebGL2 ok (${glCheck.programs} shaders linked, ${glCheck.width}x${glCheck.height}), 0 errors`);
  } else {
    const why = [];
    if (!glCheck.ok) why.push(`webgl=${JSON.stringify({ lost: glCheck.lost, programs: glCheck.programs, unlinked: glCheck.unlinked, glError: glCheck.glError, reason: glCheck.reason })}`);
    if (errors.length) why.push(`errors(${errors.length}): ${errors.slice(0, 3).join(' | ')}`);
    console.log(`FAIL boot-smoke (${elapsedS} s): ${why.join('; ')}`);
  }
  process.exitCode = ok ? 0 : 1;
} catch (e) {
  const elapsedS = Math.round((Date.now() - t0) / 100) / 10;
  const msg = String(e?.message ?? e).split('\n')[0];
  if (opt.json) console.log(JSON.stringify({ ok: false, city: opt.city, elapsedS, error: msg, errors }));
  else console.log(`FAIL boot-smoke (${elapsedS} s): ${msg}${errors.length ? ` | errors: ${errors.slice(0, 3).join(' | ')}` : ''}`);
  const machine = !errors.length && (!chrome || e?.name === 'TimeoutError' || /net::ERR_CONNECTION/.test(msg));
  process.exitCode = machine ? MACHINE_EXIT : 1;
} finally {
  if (chrome) await chrome.close().catch(() => {});
  if (vite?.child) try { vite.child.kill(); } catch {}
}
