// T-5133: pointer-sweep hover-latency probe (20 moves across a track bundle and station -> p50/p95 ms),
// usable by T-5124 (station ghost lag on track bundles) and future track/hover checks.
//   node trainworld/checks/hover-probe.mjs [url | --port <port>] [--city nyc | --save <file.save>]
//        [--tool station|select|track] [--moves 20] [--zoom 16] [--p95-max <ms>] [--settle-p95-max <ms>] [--json]
// Without a URL or --port, starts its own dev-nowatch.mjs on a free port in 6100-6199 and stops it on exit.
import { createServer } from 'node:net';
import { resolve } from 'node:path';
import { startVite } from './lib.mjs';
import { openGame } from './lib/play.mjs';

function parseArgs(argv) {
  const opt = {
    url: null, port: null, city: 'nyc', save: null, tool: 'station',
    moves: 20, zoom: 16, p95Max: null, settleP95Max: null, json: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--port') opt.port = Number(argv[++i]);
    else if (a === '--city') opt.city = argv[++i];
    else if (a === '--save') opt.save = resolve(argv[++i]);
    else if (a === '--tool') opt.tool = argv[++i];
    else if (a === '--moves') opt.moves = Math.max(1, Number(argv[++i]));
    else if (a === '--zoom') opt.zoom = Number(argv[++i]);
    else if (a === '--p95-max') opt.p95Max = Number(argv[++i]);
    else if (a === '--settle-p95-max') opt.settleP95Max = Number(argv[++i]);
    else if (a === '--json') opt.json = true;
    else if (/^https?:\/\//.test(a)) opt.url = a;
    else if (/^\d+$/.test(a)) opt.port = Number(a);
  }
  return opt;
}

function portFree(port) {
  return new Promise((resolvePort) => {
    const s = createServer();
    s.once('error', () => resolvePort(false));
    s.once('listening', () => s.close(() => resolvePort(true)));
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

function stats(vals) {
  if (!vals.length) return { n: 0, p50: 0, p95: 0, max: 0, mean: 0 };
  const s = [...vals].sort((a, b) => a - b);
  const r = (x) => Math.round(x * 10) / 10;
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  return {
    n: s.length,
    p50: r(q(0.5)),
    p95: r(q(0.95)),
    max: r(s[s.length - 1]),
    mean: r(s.reduce((a, b) => a + b, 0) / s.length),
  };
}

/** Build a 6-track bundle (quad + adjacent double) with a station on a fresh city and return sweep endpoints [lng, lat]. */
async function buildBundleFixture(page) {
  return page.evaluate(async () => {
    const tw = window.tw;
    const c = tw.client;
    const center = tw.map.getCenter();
    const lat = center.lat;
    const lng = center.lng;
    const mLng = 1 / (111320 * Math.cos((lat * Math.PI) / 180));
    const mLat = 1 / 111320;
    const free = (lo, la, level = -1) => {
      const p = tw.lngLatToPack(lo, la);
      return { kind: 'free', x: p.x, y: p.y, level };
    };
    const send = async (op) => {
      const w0 = tw.world.value;
      const t = performance.now();
      const ans = await c.edit(op);
      while (tw.world.value === w0 && performance.now() - t < 4000) await new Promise((r) => setTimeout(r, 25));
      return ans;
    };
    // 4-track main corridor + parallel 2-track corridor 18 m north = 6-track bundle, ~1.2 km long
    const x0 = lng - 600 * mLng;
    const x1 = lng + 600 * mLng;
    const y0 = lat;
    const y1 = lat + 18 * mLat;
    await send({ op: 'route', from: free(x0, y0), to: free(x1, y0), pis: [], tracks: 4 });
    await send({ op: 'route', from: free(x0, y1), to: free(x1, y1), pis: [], tracks: 2 });
    // Place a station on the west third of the quad corridor so the sweep crosses both station and open bundle.
    const stX = lng - 220 * mLng;
    const stP = tw.lngLatToPack(stX, y0);
    const quadEdge = tw.world.value.edges.find((e) => e.tracks === 4) ?? tw.world.value.edges[0];
    if (quadEdge) {
      await send({ op: 'addStation', at: { kind: 'edge', edge: quadEdge.id, x: stP.x, y: stP.y }, platform: 200, name: 'Bundle Probe' });
    }
    await send({ op: 'constructAll' });
    return {
      center: [lng, lat + 9 * mLat],
      from: [lng - 260 * mLng, lat - 14 * mLat],
      to: [lng + 260 * mLng, lat + 32 * mLat],
    };
  });
}

/** Find a dense multi-track corridor (preferring >=4 tracks near a station) in an existing save. */
async function findBundleInSave(page) {
  return page.evaluate(() => {
    const w = window.tw.world.value;
    const edges = [...w.edges].filter((e) => e.lengthM >= 150);
    edges.sort((a, b) => (b.tracks - a.tracks) || (b.lengthM - a.lengthM));
    const e = edges[0];
    if (!e) {
      const c = window.tw.map.getCenter();
      return { center: [c.lng, c.lat], from: [c.lng - 0.002, c.lat - 0.0003], to: [c.lng + 0.002, c.lat + 0.0003] };
    }
    const na = w.nodes.get(e.a);
    const nb = w.nodes.get(e.b);
    const mx = (na.lng + nb.lng) / 2;
    const my = (na.lat + nb.lat) / 2;
    const dx = nb.lng - na.lng;
    const dy = nb.lat - na.lat;
    const len = Math.hypot(dx, dy) || 1e-4;
    const ux = dx / len;
    const uy = dy / len;
    // Diagonal sweep along and across the corridor
    const along = Math.min(0.003, len * 0.4);
    const across = 0.00025;
    return {
      center: [mx, my],
      from: [mx - ux * along - uy * across, my - uy * along + ux * across],
      to: [mx + ux * along + uy * across, my + uy * along - ux * across],
    };
  });
}

const opt = parseArgs(process.argv.slice(2));
process.env.TW_CORES_WANT ??= '1';
process.env.TW_CORES_MIN ??= '1';

const t0 = Date.now();
let vite = null;
let g = null;

try {
  let baseUrl = opt.url ?? (opt.port ? `http://localhost:${opt.port}/` : null);
  if (!baseUrl) {
    const p = await pickFreePort();
    vite = await startVite(p);
    baseUrl = vite.url;
  }
  g = await openGame({
    url: baseUrl,
    city: opt.save ? null : opt.city,
    save: opt.save,
    saveVia: 'post',
    mode: opt.save ? null : 'sandbox',
    paused: true,
    prefix: 'tw-hover-probe-',
  });

  const target = opt.save ? await findBundleInSave(g.page) : await buildBundleFixture(g.page);
  await g.act.camera(target.center, opt.zoom);
  await g.until(() => g.state.mapIdle(), Boolean, { timeout: 15000, what: 'map idle' }).catch(() => {});

  if (opt.tool === 'station') await g.act.tool('station');
  else if (opt.tool === 'track') await g.act.tool('track');
  else if (opt.tool === 'select') await g.act.tool('select');

  // Build sweep points in screen space, keeping only points that reach the map canvas.
  const rawPts = [];
  for (let i = 0; i < opt.moves; i++) {
    const f = opt.moves === 1 ? 0.5 : i / (opt.moves - 1);
    rawPts.push([
      target.from[0] + (target.to[0] - target.from[0]) * f,
      target.from[1] + (target.to[1] - target.from[1]) * f,
    ]);
  }
  const projected = await g.toScreen(rawPts);
  const pts = projected.filter((p) => p.onMap).map((p) => [Math.round(p.x), Math.round(p.y)]);
  if (pts.length < Math.min(5, opt.moves)) {
    throw new Error(`only ${pts.length}/${opt.moves} sweep points visible on map (covered by UI?)`);
  }

  // Warm up 2 moves so one-time lazy setup does not skew the sweep.
  for (const [x, y] of pts.slice(0, 2)) {
    await g.page.mouse.move(x, y);
    await g.page.evaluate(() => new Promise((r) => requestAnimationFrame(() => r())));
  }

  const moveMs = [];
  const settleMs = [];
  let ghostHits = 0;
  let settled = 0;

  for (const [x, y] of pts) {
    const m0 = performance.now();
    await g.page.mouse.move(x, y);
    const frameDone = await g.page.evaluate(() => new Promise((r) => requestAnimationFrame(() => {
      const tk = window.tw?.tools;
      const hover = tk?.hover;
      r({
        onTrack: !!hover && hover.kind !== 'free',
        guessKey: tk?.guess?.key ?? null,
        answerKey: tk?.answer?.key ?? null,
      });
    })));
    const dtMove = performance.now() - m0;
    moveMs.push(dtMove);
    if (frameDone.onTrack) ghostHits++;

    if (opt.tool === 'station' && frameDone.guessKey) {
      let okSettle = frameDone.answerKey === frameDone.guessKey;
      if (!okSettle) {
        okSettle = await g.page.evaluate((wantKey) => new Promise((resolveSettle) => {
          const deadline = performance.now() + 2000;
          const step = () => {
            const tk = window.tw?.tools;
            if (!tk?.guess || tk.guess.key !== wantKey || tk.answer?.key === wantKey) {
              resolveSettle(tk?.answer?.key === wantKey);
              return;
            }
            if (performance.now() >= deadline) { resolveSettle(false); return; }
            requestAnimationFrame(step);
          };
          requestAnimationFrame(step);
        }), frameDone.guessKey);
      }
      if (okSettle) settled++;
      settleMs.push(performance.now() - m0);
    }
  }

  const errors = g.pageErrors();
  const move = stats(moveMs);
  const settle = stats(settleMs);
  const elapsedS = Math.round((Date.now() - t0) / 100) / 10;
  const failReasons = [];
  if (errors.length) failReasons.push(`${errors.length} console/page errors: ${errors.slice(0, 2).join(' | ')}`);
  if (opt.p95Max !== null && move.p95 > opt.p95Max) failReasons.push(`move p95 ${move.p95} ms > ${opt.p95Max} ms`);
  if (opt.settleP95Max !== null && settle.n > 0 && settle.p95 > opt.settleP95Max) {
    failReasons.push(`settle p95 ${settle.p95} ms > ${opt.settleP95Max} ms`);
  }
  const ok = failReasons.length === 0;
  const out = {
    ok, tool: opt.tool, moves: pts.length, ghostHits, settled,
    move, settle: settle.n ? settle : null, elapsedS, errors, failReasons,
  };
  if (opt.json) console.log(JSON.stringify(out));
  else {
    const settleStr = settle.n ? ` | settle p50=${settle.p50}ms p95=${settle.p95}ms max=${settle.max}ms (${settled}/${settle.n})` : '';
    console.log(`${ok ? 'PASS' : 'FAIL'} hover-probe (${opt.tool}, ${pts.length} moves, ${ghostHits} on track): move p50=${move.p50}ms p95=${move.p95}ms max=${move.max}ms${settleStr} [${elapsedS}s]`);
    if (failReasons.length) console.log(`  reasons: ${failReasons.join('; ')}`);
  }
  process.exitCode = ok ? 0 : 1;
} catch (e) {
  const elapsedS = Math.round((Date.now() - t0) / 100) / 10;
  const msg = String(e?.message ?? e).split('\n')[0];
  if (opt.json) console.log(JSON.stringify({ ok: false, error: msg, elapsedS }));
  else console.log(`FAIL hover-probe (${elapsedS}s): ${msg}`);
  process.exitCode = 1;
} finally {
  if (g) await g.close().catch(() => {});
  if (vite?.child) try { vite.child.kill(); } catch {}
}
