// T-7650: track and lines vanished on some computers, likely because the simplified copies and the gathered buffer
// (`pickStrokes`) came out empty there. A new NYC game with three lines, on this computer, with what is written to
// those buffers lost on purpose for the track or for the lines. At a copy's zoom and at a gathered one a line is
// selected and let go, and the painted pixels are counted:
//   1 as players have it: a small game makes no second buffers, so nothing can be lost
//   2 with the second buffers forced (`wholeMax` 0) and nothing lost: the repair never fires, also with every line
//     hidden and away from the network, and a still view is not drawn again
//   3 forced, the track's lost, then the lines' lost: the picture comes back whole in the first view, only the lost set
//     from the whole buffers, and again in the second, after which the page keeps to those and holds no second buffers
//   4 no WebGL error, and a report has both counts
// From the tree root, on a Vite of your own:   node trainworld/checks/t7650-lost-strokes.mjs [dev url]   (about 1 minute)
import { openGame } from './lib/play.mjs';
import { buildLine } from './lib/build-line.mjs';

const BASE = process.argv.slice(2).find((a) => /^https?:/.test(a)) ?? 'http://localhost:6150/';
let fail = 0;
const check = (ok, what, detail = '') => { console.log(`${ok ? 'PASS' : 'FAIL'} ${what}${detail ? `  (${detail})` : ''}`); if (!ok) fail++; };

const LINES = [
  [[-73.99, 40.66], [-73.96, 40.65], [-73.93, 40.66], [-73.90, 40.67]],
  [[-73.93, 40.82], [-73.90, 40.84], [-73.87, 40.86], [-73.85, 40.88], [-73.83, 40.89]],
  [[-73.88, 40.74], [-73.86, 40.745]],
];
const COPY = { at: [-73.91, 40.77], zoom: 10.6, from: 'copy' }, GATHERED = { at: [-73.96, 40.652], zoom: 14.3, from: 'gathered' };

const g = await openGame({ url: BASE, city: 'nyc', mode: 'sandbox', ui: { shade: 'light', v: 2 }, prefix: 'tw-t7650-' });
const page = g.page;
try {
  const built = [];
  for (const [i, pts] of LINES.entries()) built.push(await buildLine(page, pts, `L${i}`, [4, 3, 2]));
  check(built.every((b) => b.line !== null && !b.bad.length), 'three lines built', built.flatMap((b) => b.bad).join(' | '));
  // (trips that arrive redraw the map and move the lines' places)
  await g.waitDemand();

  await page.evaluate(() => {
    const r = window.tw.renderer, gl = window.tw.overlay.gl, lod = r.lodOf, gathers = r.gathers;
    const forget = () => {
      for (const st of lod.values()) for (const b of st.bands.values()) for (const x of b.res) x.del();
      for (const s of gathers.values()) s.dispose();
      lod.clear();
      gathers.clear();
    };
    /** what was written to these buffers is lost, their size kept */
    const wipe = (bufs) => {
      for (const b of bufs) {
        gl.bindBuffer(gl.COPY_WRITE_BUFFER, b);
        gl.bufferData(gl.COPY_WRITE_BUFFER, gl.getBufferParameter(gl.COPY_WRITE_BUFFER, gl.BUFFER_SIZE), gl.STATIC_DRAW);
      }
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
      p.wiped++;
    };
    const set = Map.prototype.set;
    const p = window.__p = {
      lost: null, wiped: 0, repairs: 0,
      /** the second buffers made anew from here, those of set `lost` ('track', 'lines', null) losing what is written */
      start(lost, wholeMax) {
        forget();
        Object.assign(p, { lost, wiped: 0, repairs: 0 });
        Object.assign(r.strokeCheck, { wholeOnly: false, failed: null });
        r.wholeMax = wholeMax;
        r.uploads++;
      },
    };
    lod.set = (s, st) => {
      if (p.lost && s === r[p.lost]) st.bands.set = (bz, b) => { wipe([...b.vao.attribs.map((a) => a.buf), b.vao.wmulBuf, b.vao.fullBuf]); return set.call(st.bands, bz, b); };
      return set.call(lod, s, st);
    };
    gathers.set = (s, q) => {
      if (p.lost && s === r[p.lost]) { const fill = q.fill; q.fill = (...a) => { fill.apply(q, a); wipe(q.bufs); }; }
      return set.call(gathers, s, q);
    };
    const ask = r.strokeCheck.ask;
    r.strokeCheck.ask = function (sets, whole, ...a) { if (whole) p.repairs++; return ask.call(this, sets, whole, ...a); };
  });

  /** wait until the view's second buffers are made and drawn (unless given up), and nothing is asked or drawn any more */
  let settles = 0;
  const settle = (from) => page.waitForFunction(([from, id]) => {
    const now = performance.now(), w = window.__w?.id === id ? window.__w : (window.__w = { id, n: -1, at: now }), r = window.tw.renderer;
    const is = (set) => r.mapStrokesFrom[set] === from || (set === window.__p.lost && window.__p.repairs > 0 && r.mapStrokesFrom[set] === 'whole');
    const there = !from || r.strokeCheck.wholeOnly || (is('track') && is('lines'));
    // (nothing redraws when a copy is ready: the next redraw takes it)
    if (!there) { if (now - (w.poke ?? 0) > 200) { w.poke = now; r.uploads++; window.tw.overlay.invalidate(); } w.at = now; return false; }
    if (r.mainCache.redraws !== w.n || r.strokeCheck.waiting) { w.n = r.mainCache.redraws; w.at = now; return false; }
    return now - w.at > 400;
  }, [from, ++settles], { timeout: 20000 });
  const read = () => page.evaluate(() => {
    const r = window.tw.renderer;
    return { painted: +r.mainCache.coloured(), from: { ...r.mapStrokesFrom }, wholeOnly: r.strokeCheck.wholeOnly, repairs: window.__p.repairs, wiped: window.__p.wiped, redraws: r.mainCache.redraws, second: [...r.lodOf.values()].filter((st) => st.sig || st.trackFull || st.bands.size).length + r.gathers.size };
  });
  /** the view, a line selected, then let go: what is painted at the end */
  const visit = async (v, from) => {
    await g.act.camera(v.at, v.zoom);
    await settle(from);
    await page.evaluate((line) => window.tw.select({ kind: 'line', line }), built[0].line);
    await settle(from);
    await page.evaluate(() => window.tw.select(null));
    await settle(from);
    return read();
  };
  const start = (lost, wholeMax) => page.evaluate(([lost, wholeMax]) => window.__p.start(lost, wholeMax), [lost, wholeMax]);
  const near = (a, b) => Math.abs(a - b) <= 0.02 * b;
  const say = (x) => JSON.stringify(x);

  const want = {};
  const wholeMax = await page.evaluate(() => window.tw.renderer.wholeMax);
  await start('track', wholeMax);
  for (const v of [COPY, GATHERED]) {
    const x = await visit(v, 'whole');
    want[v.from] = x.painted;
    check(x.painted > 500 && !x.second && !x.wiped && !x.repairs, `a small game at zoom ${v.zoom}: whole buffers only`, say(x));
  }

  await start(null, 0);
  for (const v of [COPY, GATHERED]) {
    const x = await visit(v, v.from);
    check(!x.wholeOnly && !x.repairs && near(x.painted, want[v.from]), `nothing lost, ${v.from}: painted, no repair`, say(x));
  }
  const hide = (on) => page.evaluate(async ([ids, on]) => (await import('/src/game/lineVisibility.ts')).setLinesHidden(ids, on), [built.map((b) => b.line), on]);
  await hide(true);
  await settle(null);
  const hidden = await read();
  check(!hidden.wholeOnly && !hidden.repairs, 'nothing lost, every line hidden: the second buffers are kept, no repair', say(hidden));
  await hide(false);
  await g.act.camera([-74.6, 41.2], 14.3);
  await settle(null);
  const away = await read();
  await page.waitForTimeout(1500);
  const later = await read();
  check(!later.wholeOnly && !later.repairs && later.redraws === away.redraws, 'away from the network: kept, and the still view is not drawn again', `${say(later)}, redraws before ${away.redraws}`);

  // (counted right after as well, since the lines' places move a little once trips are calculated)
  const whole = () => page.evaluate(() => {
    const o = window.tw.overlay, c = window.tw.renderer.mainCache;
    c.clear();
    o.drawMain(o.cam, { ...o.lastOpt, recount: true });
    const n = +c.coloured();
    c.clear();
    o.draw();
    return n;
  });
  for (const lost of ['track', 'lines']) {
    const other = lost === 'track' ? 'lines' : 'track';
    await start(lost, 0);
    const x = await visit(COPY, COPY.from), all = await whole();
    check(x.wiped > 0 && x.repairs === 1 && !x.wholeOnly && x.from[lost] === 'whole' && x.from[other] === 'copy' && near(x.painted, all),
      `the ${lost} lost, first view: one repair for three redraws, only the ${lost} from the whole buffers`, `${say(x)}, whole ${all}`);
    const y = await visit(GATHERED, GATHERED.from), all2 = await whole();
    check(y.repairs === 2 && y.wholeOnly && !y.second && y.painted === all2, `the ${lost} lost, second view: repaired too, whole from then on, no second buffers held`, `${say(y)}, whole ${all2}`);
  }

  await start(null, 0);
  await visit(GATHERED, 'gathered');
  const before = await read();
  const report = await page.evaluate(() => window.tw.overlay.report());
  await settle('gathered');
  const after = await read();
  check(/strokes \d+ from gathered \(track\), gathered \(lines\); picture \d+x, coloured pixels \d+, whole \d+; WebGL errors none$/.test(report), 'the report has the sources and both counts', report);
  check(after.painted === before.painted && !after.repairs && !after.wholeOnly, 'the report leaves the picture and the check as they were', say(after));
  check(await page.evaluate(() => window.tw.overlay.gl.getError()) === 0 && g.pageErrors().length === 0, 'no WebGL or console error', g.pageErrors().slice(0, 3).join(' | '));
} finally {
  await g.close();
}
process.exit(fail ? 1 : 0);
