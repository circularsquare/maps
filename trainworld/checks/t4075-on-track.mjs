// Run on the Tallinn day-121, Amsterdam and NYC saves. The reference is the simulation's
// live rail rows, before strokes are merged. Each car is measured at both ends and its middle.
// node trainworld/checks/t4075-on-track.mjs [dev url]   (SAVE selects one file)
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { homedir } from 'node:os';
import { ARTIFACTS, pickFreePort, startVite } from './lib.mjs';
import { openGame } from './lib/play.mjs';

export async function nearNetwork({ page, act }) {
  const station = await page.evaluate(() => {
    const stations = window.tw.world.value.save.stations;
    const stop = stations.find(s => s.name === 'Suurekivi põik') ?? stations[0];
    return [stop.lng, stop.lat];
  });
  await act.camera(station, 20);
  // Float32 positions lose sub-metre precision when the draw anchor is still on another continent.
  await page.waitForFunction(([lng, lat]) => {
    const { renderer, clock, toLocal } = window.tw, a = renderer.net?.anchor;
    const hour = Math.floor(clock.now() / 3600) * 3600;
    return a && Math.hypot(...toLocal(lng, lat, a)) * Math.cos(lat * Math.PI / 180) < 100000
      && renderer.net.sampleBend && renderer.tripsBy.has(hour) && renderer.tripsBy.has(hour + 3600);
  }, station, { timeout: 120000 });
}

export async function onTrack(g, minutes = 10, previous) {
  if (!previous) await nearNetwork(g);
  const { page } = g;
  // Keep the rail arrays in the browser. Sending NYC's points as JSON via Playwright is expensive.
  await page.evaluate(() => {
    const channel = new BroadcastChannel('on-track');
    window.railRows = new Promise(resolve => {
      channel.onmessage = e => { channel.close(); resolve(e.data); };
    });
  });
  const worker = page.workers().find(w => w.url().includes('/clock.worker.ts'));
  await worker.evaluate(async () => {
    const { worldToLocal } = await import('/src/map/geo.ts');
    const { drawnLines } = await import('/src/workers/clockMain.ts');
    const { LINE_FADED, LINE_TERMINAL, LINE_ALT } = await import('/src/workers/railPolylines.ts');
    const { rails } = drawnLines();
    const paths = new Map();
    for (const [id, line] of rails) {
      // 0: run 0, 1: run 1, 2: alt, 3: run 0 terminal, 4: run 1 terminal
      const runs = [[], [], [], [], []];
      for (const q of line.rows) {
        if (q.flags & LINE_FADED) continue;
        if (q.flags & LINE_TERMINAL) runs[3 + q.run].push(worldToLocal(q.pts));
        else runs[q.flags & LINE_ALT ? 2 : q.run].push(worldToLocal(q.pts));
      }
      paths.set(id, runs);
    }
    const channel = new BroadcastChannel('on-track');
    channel.postMessage(paths);
    channel.close();
  });
  return page.evaluate(async ({ minutes, previous }) => {
    const { trainCarAt } = await import('/src/map/networkEval.ts');
    const { kAtY } = await import('/src/map/geo.ts');
    const tw = window.tw, rnd = tw.renderer, n = rnd.net, world = tw.world.value;
    const paths = await window.railRows;
    delete window.railRows;
    const roads = new Map();
    for (const l of world.save.lines) {
      const bus = world.lineStats[l.id]?.bus;
      if (!bus?.routeLL?.length || bus.ferry) continue;
      const ll = bus.routeLL, p = [];
      for (let i = 0; i < ll.length; i += 2) p.push(...tw.toLocal(ll[i], ll[i + 1], n.anchor), 0);
      roads.set(+l.id, [p]);
    }

    // Bounding boxes prune whole rows, without joining the end of one to the start of another.
    const boxes = new Map();
    function off(rows, x, y) {
      let best = Infinity;
      for (const p of rows) {
        if (!boxes.has(p)) {
          let l = Infinity, r = -Infinity, t = Infinity, b = -Infinity;
          for (let j = 0; j < p.length; j += 3) {
            l = Math.min(l, p[j]); r = Math.max(r, p[j]);
            t = Math.min(t, p[j + 1]); b = Math.max(b, p[j + 1]);
          }
          boxes.set(p, { l, r, t, b });
        }
        const { l, r, t, b } = boxes.get(p);
        if (Math.max(0, l - x, x - r, t - y, y - b) ** 2 > best) continue;
        for (let j = 3; j < p.length; j += 3) {
          const a = p[j - 3], b = p[j - 2], u = p[j] - a, v = p[j + 1] - b;
          const f = Math.max(0, Math.min(1, ((x - a) * u + (y - b) * v) / (u * u + v * v || 1)));
          best = Math.min(best, (a + u * f - x) ** 2 + (b + v * f - y) ** 2);
        }
      }
      return Math.sqrt(best) / kAtY(y, n.anchor);
    }

    const group = () => ({ n: 0, max: 0 });
    const result = previous ?? { rail: group(), alt: group(), past: group(), bus: group(), until: tw.clock.now() };
    const t0 = result.until;
    result.until += minutes * 60;
    for (let t = t0; t < result.until; t += 5) {
      const e = Math.floor(t / 3600) * 3600, src = rnd.tripsBy.get(e);
      if (!src) throw Error('Missing trips for hour ' + e);
      for (let i = 0; i < src.data.length / 2; i++) {
        const at = tw.tripAt(n, src.data[i * 2], src.data[i * 2 + 1] + e, t, src.ends ? src.ends[i] + e : -Infinity,
          0, undefined, 0, 0, src.bays, 4 * i);
        if (!at || n.lineCars[at.line] < 0) continue;
        const road = roads.get(at.line), lineRuns = paths.get(at.line), rows = road ?? lineRuns?.[at.run];
        if (!rows?.length) throw Error('No path for line ' + at.line + ' run ' + at.run);
        const altRows = !road && lineRuns ? [...lineRuns[0], ...lineRuns[1], ...lineRuns[2]] : rows;
        const pastRows = !road && lineRuns ? [...lineRuns[3], ...lineRuns[4], ...lineRuns[2], ...lineRuns[1 - at.run]] : rows;
        const len = n.lineTable[at.geo * 4 + 2];
        for (let car = 0; car < at.count; car++) {
          const { x, y, back, front, carD, half, way, backWay, frontWay } = trainCarAt(n, at, car);
          for (const [px, py, d, onWay] of [[x, y, carD, way], [...back, carD - half, backWay], [...front, carD + half, frontWay]]) {
            const past = d < 0 || d > len;
            const g = past ? result.past : road ? result.bus : result.rail;
            const v = off(past ? pastRows : onWay ? altRows : rows, px, py);
            if (!Number.isFinite(v)) throw Error('Non-finite distance on line ' + at.line);
            g.n++;
            if (v > g.max) Object.assign(g, { max: v, line: at.line, run: at.run, car, d, t });
            if (onWay && g === result.rail) {
              result.alt.n++;
              if (v > result.alt.max) Object.assign(result.alt, { max: v, line: at.line, run: at.run, car, d, t });
            }
          }
        }
      }
    }
    result.gpu ??= tw.checkPrecision({ t: t0, frames: 20, dt: 13 });
    return result;
  }, { minutes, previous });
}

export function verify(r, amsterdam) {
  if (!(r.rail.n > 50 && r.rail.max <= 0.5)) throw Error('Cars must be within 0.5 m of their own rail');
  if (r.past.n > 0 && !(r.past.max <= 0.5)) throw Error('Past-end cars must be within 0.5 m of track rails');
  if ((amsterdam && r.bus.n <= 20) || r.bus.max >= 1) throw Error('Buses must follow their road within 1 m');
  const { n, maxSideM, shortMaxM, longCount, longMaxM, longResidualM } = r.gpu;
  if (longCount) console.log(`T-6538 worst long-trip error ${longMaxM} m across ${longCount} samples`);
  if (!(n > longCount)) throw Error('No short trips sampled');
  if (!(maxSideM < 0.05 && shortMaxM < 0.05 && (!longCount || longResidualM < 0.05))) throw Error('GPU and CPU must agree within 0.05 m after clock rounding');
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2);
  let givenUrl = null, saveArg = null, shotArg = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--save') saveArg = args[++i];
    else if (args[i] === '--shot') shotArg = args[++i];
    else if (!args[i].startsWith('-')) givenUrl = args[i];
  }
  const vite = givenUrl ? null : await startVite(await pickFreePort());
  const url = givenUrl ?? vite.url;
  const saves = saveArg || process.env.SAVE ? [saveArg || process.env.SAVE] : [
    join(ARTIFACTS, 'scratch/t6473/fetched/trainsworld-helsinki-day-121.save'),
    join(ARTIFACTS, 't3099-anita-amsterdam.save'), join(homedir(), 'Downloads', 'trainsworld-new-york-boblovespi-day-511.save'),
  ];
  try {
    for (const save of saves) {
      const g = await openGame({ url, save, saveVia: 'post', prefix: 'tw-t4075-' });
      try {
        await g.waitDemand();
        let result;
        for (let minute = 0; minute < 10; minute += 2) result = await onTrack(g, 2, result);
        if (shotArg) await g.page.screenshot({ path: shotArg });
        console.log(save, JSON.stringify(result));
        verify(result, /amsterdam/i.test(save));
        if (g.errors.length) throw Error(g.errors.join('\n'));
      } finally { await g.close(); }
    }
  } finally { vite?.child.kill(); }
}
