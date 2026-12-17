// T-5270: deterministic pan/zoom frame rate benchmark for comparing built dists on big saves.
//
// Usage:
//   node trainworld/tools/fps_bench.mjs <distDir> --save <path|name> [--label <name>]
//        [--wait-playable] [--workers <n>] [--tool station|track] [--timeout <sec>]
// --workers 0 selects Auto. --tool adds a mouse drag before the sweep and keeps the tool armed.
//
// Serves <distDir> (falling back to trainworld/data/ for packs/terrain/water) on an ephemeral
// 127.0.0.1 port, launches a fresh headless Chrome pinned via checks/cores.mjs (honouring
// TW_CORE_HOLD / TW_CORE_MASK from bench_hold.ps1), imports the save, waits for first map render
// and track draw (or full playable demand solve with --wait-playable), then runs a deterministic
// multi-zoom pan & zoom sweep while recording requestAnimationFrame deltas and MapLibre renders.

import { createServer } from 'node:http';
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs';
import { pipeline } from 'node:stream';
import { basename, extname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { GAME_NAVIGATION, collectErrors, GL, launchChrome } from '../checks/lib.mjs';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const TREE = resolve(HERE, '../..');
const MAPS = TREE.replace(/[\\/]\.tw-trees[\\/][^\\/]+$/, '');
const DATA_DIR = join(MAPS, 'trainworld', 'data');
const PERFBENCH_SAVES = join(MAPS, 'artifacts', 'trainworld', 'perfbench', 'saves');

const NAMED_SAVES = {
  nyc: join(TREE, 'trainworld', 'T-007-real-nyc.save'),
  tokyo: join(PERFBENCH_SAVES, 't3939-standin-13zones.save'),
  belgrade: join(PERFBENCH_SAVES, 'belgrade-df9whrkk-r1.save'),
};

const TYPES = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.css': 'text/css',
  '.json': 'application/json',
  '.geojson': 'application/geo+json',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.pbf': 'application/x-protobuf',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.webmanifest': 'application/manifest+json',
};

const r1 = (x) => (typeof x === 'number' && Number.isFinite(x) ? Math.round(x * 10) / 10 : null);

function usage() {
  console.log(
    'Usage: node trainworld/tools/fps_bench.mjs <distDir> --save <path|name> [--label <name>] [--wait-playable] [--workers <n> (0 for Auto)] [--tool station|track] [--timeout <sec>]'
  );
}

function parseArgs(argv) {
  let distDir = null;
  let save = null;
  let label = null;
  let waitPlayable = false;
  let workers = 3;
  let tool = null;
  let timeoutS = null;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--help' || a === '-h') {
      usage();
      process.exit(0);
    } else if (a === '--save') {
      save = argv[++i];
      if (!save) throw new Error('--save requires a path or name');
    } else if (a === '--label') {
      label = argv[++i];
      if (!label) throw new Error('--label requires a value');
    } else if (a === '--wait-playable') {
      waitPlayable = true;
    } else if (a === '--workers') {
      workers = Number(argv[++i]);
      if (!Number.isInteger(workers) || workers < 0) throw new Error('--workers requires a nonnegative integer');
    } else if (a === '--tool') {
      tool = argv[++i];
      if (!['station', 'track'].includes(tool)) throw new Error('--tool requires station or track');
    } else if (a === '--timeout') {
      timeoutS = Math.max(10, Number(argv[++i]) || 600);
    } else if (a.startsWith('-')) {
      throw new Error(`unknown option: ${a}`);
    } else if (!distDir) {
      distDir = a;
    } else {
      throw new Error(`unexpected argument: ${a}`);
    }
  }
  if (!distDir || !save) {
    usage();
    throw new Error('<distDir> and --save <path|name> are required');
  }
  const absDist = resolve(distDir);
  if (!existsSync(join(absDist, 'index.html'))) {
    throw new Error(`distDir missing index.html: ${absDist}`);
  }
  const savePath = resolveSave(save);
  return {
    distDir: absDist,
    savePath,
    saveName: basename(savePath),
    label: label ?? basename(absDist),
    waitPlayable,
    workers,
    tool,
    timeoutMs: (timeoutS ?? (waitPlayable ? 1800 : 300)) * 1000,
  };
}

function resolveSave(spec) {
  const direct = resolve(spec);
  if (existsSync(direct) && statSync(direct).isFile()) return direct;
  if (NAMED_SAVES[spec] && existsSync(NAMED_SAVES[spec])) return NAMED_SAVES[spec];
  const inSaves = join(PERFBENCH_SAVES, spec.endsWith('.save') ? spec : `${spec}.save`);
  if (existsSync(inSaves) && statSync(inSaves).isFile()) return inSaves;
  throw new Error(`save not found: ${spec}`);
}

function safePath(root, rel) {
  const absRoot = resolve(root);
  const target = resolve(absRoot, rel.replace(/^\/+/, ''));
  if (target !== absRoot && !target.startsWith(absRoot + sep)) return null;
  if (!existsSync(target) || statSync(target).isDirectory()) return null;
  return target;
}

/** Static server for <distDir> with fallback to trainworld/data/ for packs, terrain, and water. */
function serveDist(distDir) {
  const server = createServer((req, res) => {
    let p = decodeURIComponent((req.url ?? '/').split('?')[0]);
    if (p.endsWith('/')) p += 'index.html';
    const f = safePath(distDir, p) ?? safePath(DATA_DIR, p);
    if (!f) {
      res.statusCode = 404;
      return res.end();
    }
    const size = statSync(f).size;
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Cache-Control', p.startsWith('/assets/') ? 'public, max-age=14400' : 'no-store');
    res.setHeader('Content-Type', TYPES[extname(f)] ?? 'application/octet-stream');
    const m = /bytes=(\d+)-(\d*)/.exec(req.headers.range ?? '');
    let a = 0;
    let b = size - 1;
    if (m) {
      a = Number(m[1]);
      b = m[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
      res.statusCode = 206;
      res.setHeader('Content-Range', `bytes ${a}-${b}/${size}`);
    }
    res.setHeader('Content-Length', b - a + 1);
    if (req.method === 'HEAD') return res.end();
    pipeline(createReadStream(f, { start: a, end: b }), res, () => {});
  });
  return new Promise((done) =>
    server.listen(0, '127.0.0.1', () =>
      done({
        url: `http://127.0.0.1:${server.address().port}/`,
        close: () => server.close(),
      })
    )
  );
}

function summarizeDeltas(deltas, renders) {
  const n = deltas.length;
  if (!n) {
    return {
      frames: 0,
      renders,
      p50Ms: null,
      p95Ms: null,
      p99Ms: null,
      maxMs: null,
      fpsMean: null,
      fpsP95: null,
      jank50ms: 0,
      jank50msPct: 0,
    };
  }
  const sorted = deltas.slice().sort((a, b) => a - b);
  const pct = (q) => sorted[Math.min(n - 1, Math.floor((n - 1) * q))];
  const sum = deltas.reduce((acc, d) => acc + d, 0);
  const meanMs = sum / n;
  const p50 = pct(0.5);
  const p95 = pct(0.95);
  const p99 = pct(0.99);
  const max = sorted[n - 1];
  const jank50ms = deltas.filter((d) => d > 50).length;
  return {
    frames: n,
    renders,
    p50Ms: r1(p50),
    p95Ms: r1(p95),
    p99Ms: r1(p99),
    maxMs: r1(max),
    fpsMean: meanMs > 0 ? r1(1000 / meanMs) : null,
    fpsP95: p95 > 0 ? r1(1000 / p95) : null,
    jank50ms,
    jank50msPct: r1((100 * jank50ms) / n),
  };
}

/** Deterministic multi-zoom pan & zoom sweep executed inside the page. */
async function runSweepInPage(page, tool) {
  if (tool) {
    await page.exposeFunction('aimTool', async (x, y) => {
      await page.mouse.move(x, y);
      if (tool === 'track') {
        await page.mouse.click(x, y);
        x += 150;
        await page.mouse.move(x, y);
      }
      return { x, y };
    });
    await page.exposeFunction('dragPan', async ({ x, y }) => {
      await page.mouse.down();
      for (let i = 1; i <= 150; i++) {
        const a = 2 * Math.PI * i / 150;
        await page.mouse.move(x + 150 * Math.sin(a), y + 75 * Math.sin(2 * a));
        await page.waitForTimeout(16);
      }
      await page.mouse.up();
    });
  }
  return page.evaluate(async (tool) => {
    const map = window.tw.map;
    const stations = window.tw.world.value?.save?.stations ?? [];

    // Densest 0.1-deg cell avoids landing in water on multi-city saves (e.g. Asia).
    const buckets = new Map();
    for (const s of stations) {
      if (!Number.isFinite(s.lng) || !Number.isFinite(s.lat)) continue;
      const key = `${Math.floor(s.lng * 10)},${Math.floor(s.lat * 10)}`;
      let b = buckets.get(key);
      if (!b) {
        b = [];
        buckets.set(key, b);
      }
      b.push([s.lng, s.lat]);
    }
    let bestKey = null;
    let best = null;
    for (const [key, pts] of buckets) {
      if (!best || pts.length > best.length || (pts.length === best.length && key < bestKey)) {
        best = pts;
        bestKey = key;
      }
    }
    let center;
    if (best && best.length) {
      const lngs = best.map((p) => p[0]).sort((a, b) => a - b);
      const lats = best.map((p) => p[1]).sort((a, b) => a - b);
      center = [lngs[lngs.length >> 1], lats[lats.length >> 1]];
    } else {
      const c = map.getCenter();
      center = [c.lng, c.lat];
    }

    const [cLng, cLat] = center;
    const phases = [
      {
        name: 'street_pan',
        durationMs: 2500,
        pose: (f) => ({
          center: [cLng + 0.015 * Math.sin(2 * Math.PI * f), cLat + 0.010 * Math.sin(4 * Math.PI * f)],
          zoom: 15.0,
        }),
      },
      {
        name: 'city_pan',
        durationMs: 2500,
        pose: (f) => ({
          center: [cLng + 0.08 * Math.sin(2 * Math.PI * f), cLat + 0.05 * Math.sin(4 * Math.PI * f)],
          zoom: 12.0,
        }),
      },
      {
        name: 'zoom_sweep',
        durationMs: 2500,
        pose: (f) => ({
          center: [cLng + 0.01 * Math.sin(2 * Math.PI * f), cLat + 0.006 * Math.cos(2 * Math.PI * f)],
          zoom: 13.5 - 2.5 * Math.cos(2 * Math.PI * f),
        }),
      },
    ];

    const raf = () => new Promise((go) => requestAnimationFrame(go));
    const phaseResults = [];
    if (tool) phases.unshift({ name: 'drag_pan', pose: phases[0].pose });

    for (const phase of phases) {
      const startPose = phase.pose(0);
      map.jumpTo({ center: startPose.center, zoom: startPose.zoom, bearing: 0, pitch: 0 });
      map.triggerRepaint();
      await raf();
      await raf();
      await raf();

      let dragFrom;
      if (phase.name === 'drag_pan') {
        window.tw.tool.value = tool;
        const distance = (s) => Math.hypot(s.lng - cLng, s.lat - cLat);
        const nearest = stations.reduce((a, b) => distance(a) < distance(b) ? a : b);
        const p = map.project(nearest);
        const rect = map.getContainer().getBoundingClientRect();
        dragFrom = await window.aimTool(rect.left + p.x, rect.top + p.y);
        await raf();
        const tk = window.tw.tools;
        if (!tk.hover || (tool === 'track' && !tk.start)) throw new Error(`Could not arm ${tool} hover`);
      }
      const drawMs = window.tw.overlay.drawMs;
      drawMs.clear();
      let renders = 0;
      const onRender = () => { renders++; };
      map.on('render', onRender);

      const deltas = await new Promise((done, reject) => {
        const times = [];
        let t0 = null;
        let dragging = !!dragFrom;
        if (dragFrom) window.dragPan(dragFrom).then(() => { dragging = false; }, reject);
        const step = (now) => {
          if (t0 === null) t0 = now;
          times.push(now);
          const f = dragFrom ? 1 : Math.min(1, (now - t0) / phase.durationMs);
          if (!dragFrom) map.jumpTo({ ...phase.pose(f), bearing: 0, pitch: 0 });
          if (dragging || f < 1) {
            requestAnimationFrame(step);
          } else {
            const ds = [];
            for (let i = 1; i < times.length; i++) ds.push(times[i] - times[i - 1]);
            done(ds);
          }
        };
        requestAnimationFrame(step);
      });

      map.off('render', onRender);
      phaseResults.push({ name: phase.name, deltas, renders, overlayDrawMs: drawMs.avg() });
    }

    return {
      center: [Math.round(cLng * 10000) / 10000, Math.round(cLat * 10000) / 10000],
      lines: window.tw.world.value?.save?.lines?.length ?? 0,
      stations: stations.length,
      playable:
        window.twDemand?.view?.()?.final === true &&
        !window.twDemand?.client?.waiting &&
        window.tw?.clock?.held?.peek?.() === false,
      phaseResults,
    };
  }, tool);
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  // Honour bench_hold.ps1's TW_CORE_HOLD so checks/cores.mjs pins Chrome without re-claiming.
  if (process.env.TW_CORE_HOLD && !process.env.TW_CORES) {
    process.env.TW_CORES = process.env.TW_CORE_HOLD;
  }

  const srv = await serveDist(cfg.distDir);
  let chrome = null;
  const errors = [];

  try {
    chrome = await launchChrome({
      prefix: 'tw-fps-',
      size: [1400, 900],
      args: [...GL, '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'],
    });
    const page = await chrome.ctx.newPage();
    collectErrors(page, errors, /favicon|openfreemap|AJAXError|ERR_NAME_NOT_RESOLVED|Failed to load resource/);

    await page.goto(`${srv.url}?debug=1&new=1&demandWorkers=${cfg.workers}&v=${Date.now()}`, GAME_NAVIGATION);
    await page.waitForFunction(
      () => {
        const d = window.twDemand;
        const v = d?.view?.();
        return !!(window.tw?.world?.value && window.tw?.map && window.tw?.client && (!d || (v?.final && !d.client?.waiting)));
      },
      undefined,
      { timeout: 180000, polling: 100 }
    );

    const bytes = readFileSync(cfg.savePath);
    const loadStart = Date.now();
    const t0 = await page.evaluate((data) => {
      const b = Uint8Array.from(data).buffer;
      const t = performance.now();
      window.tw.client.post({ kind: 'import', bytes: b }, [b]);
      return t;
    }, Array.from(bytes));

    await page.waitForFunction(
      () => {
        const s = window.tw?.world?.value?.save;
        return !!s && ((s.lines?.length ?? 0) > 0 || (s.stations?.length ?? 0) > 0);
      },
      undefined,
      { timeout: cfg.timeoutMs, polling: 100 }
    );

    if (cfg.waitPlayable) {
      await page.waitForFunction(
        (importT0) => {
          const d = window.twDemand;
          const v = d?.view?.();
          const s = d?.log?.findLast?.((x) => !d.client?.fversions?.has(x.version));
          return (
            !!s &&
            s.arrivedAt >= importT0 &&
            v?.version === s.version &&
            v.final &&
            !d.client?.waiting &&
            window.tw?.clock?.held?.peek?.() === false &&
            !window.tw?.clock?.capped?.peek?.()
          );
        },
        t0,
        { timeout: cfg.timeoutMs, polling: 250 }
      );
    }

    // Ensure MapLibre has painted the loaded network at least twice before starting the sweep.
    await page.evaluate(
      () =>
        new Promise((done) => {
          window.tw.map.triggerRepaint();
          requestAnimationFrame(() => requestAnimationFrame(done));
        })
    );
    await page.waitForTimeout(500);

    const loadMs = Date.now() - loadStart;
    const raw = await runSweepInPage(page, cfg.tool);

    const allDeltas = [];
    let totalRenders = 0;
    const phases = {};
    for (const pr of raw.phaseResults) {
      allDeltas.push(...pr.deltas);
      totalRenders += pr.renders;
      phases[pr.name] = { ...summarizeDeltas(pr.deltas, pr.renders), overlayDrawMs: pr.overlayDrawMs };
    }
    const overall = summarizeDeltas(allDeltas, totalRenders);
    const out = {
      label: cfg.label,
      save: cfg.saveName,
      dist: cfg.distDir,
      waitPlayable: cfg.waitPlayable,
      playable: raw.playable,
      loadMs,
      lines: raw.lines,
      stations: raw.stations,
      center: raw.center,
      p50Ms: overall.p50Ms,
      p95Ms: overall.p95Ms,
      p99Ms: overall.p99Ms,
      maxMs: overall.maxMs,
      fpsMean: overall.fpsMean,
      fpsP95: overall.fpsP95,
      jank50ms: overall.jank50ms,
      jank50msPct: overall.jank50msPct,
      frames: overall.frames,
      renders: overall.renders,
      errors: errors.length,
      ...(errors.length ? { errorList: errors.slice(0, 10) } : {}),
      phases,
    };

    console.log(
      `[fps] ${out.label} | ${out.save} | p50 ${out.p50Ms}ms  p95 ${out.p95Ms}ms  p99 ${out.p99Ms}ms | ` +
        `fps ${out.fpsMean} (p95 ${out.fpsP95}) | jank>50ms ${out.jank50msPct}% | ` +
        `${out.frames} frames | ${out.renders} renders | ${out.errors} errors`
    );
    console.log(JSON.stringify(out, null, 2));
  } finally {
    await chrome?.close().catch(() => {});
    srv.close();
  }
}

main().then(
  () => process.exit(0),
  (err) => {
    console.error(err);
    process.exit(1);
  }
);
