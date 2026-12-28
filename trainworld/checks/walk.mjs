// Compare camera shots and count drawing banners by cause on saved games. Run in ONE headless Chrome and ONE
// static server, the saves opened side by side with `?nodemand=1&notiles=1` (no demand pool, no basemap tiles) inside one
// core claim. Each camera's PNG is compared with the previous walk's; only new or changed shots, and the pages' errors,
// are listed (changed.json, sheet.html). Never blocks 8800: `due` starts the walk hidden.
//
//   node trainworld/checks/walk.mjs due <commit>     after an 8800 build (snap8800.py calls it): starts a hidden walk when
//        track, map, workers or UI changed since the last walked commit and the last walk began 1 h ago or more
//   node trainworld/checks/walk.mjs run [--dist <dir>] [--saves tallinn,nyc,tokyo] [--out <dir>] [--record]
//        one walk now on a hard-linked copy of the dist (default 8800's), so a rebuild mid-walk changes nothing;
//        --record keeps shots and counts for comparison and messages main about increases and load failures
//   node trainworld/checks/walk.mjs status
//
// Output: artifacts/trainworld/walk/ of the main tree: state.json, last/ (the newest shots), prev/ (those before),
// changed.json, sheet.html (contact sheet of the changed shots, new beside previous), last.log (the hidden walk's).
import { spawnSync } from 'node:child_process';
import { startHidden } from './lib/hidden.mjs';
import { copyFileSync, existsSync, linkSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { serveRelease } from './static-serve.mjs';
import { SEE, STATE } from './lib/reads.mjs';
import { progress } from './lib/progress.mjs';

const TREE = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const MAPS = TREE.replace(/[\\/]\.tw-trees[\\/][^\\/]+$/, '');
const SNAP = join(MAPS, '.tw-snap');
const SAVES_DIR = join(MAPS, 'artifacts', 'trainworld');
const SAVES = {
  tallinn: 'tallinn-repro.save', nyc: 'perfbench/saves/T-007-real-nyc-converted.save', tokyo: 'perfbench/saves/t3939-standin-13zones-converted.save',
  'helsinki-day-121': 'held-saves/saves/trainsworld-helsinki-day-121.save',
  'boblovespi-489': 'held-saves/saves/trainsworld-new-york-boblovespi-day-489.save',
  'sao-paulo-925': 'held-saves/saves/trainsworld-sao-paulo-day-925.save',
};
const WATCH = ['trainworld/sim/src/track', 'trainworld/sim/src/shared', 'trainworld/app/src/map', 'trainworld/app/src/ui', 'trainworld/app/src/workers'];
const EVERY_MS = 3600e3;
/** a shot differs when more than this share of its pixels moved by more than 24 in a channel */
const CHANGED_SHARE = 0.001;

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i < 0 ? d : (args[i + 1] === undefined || args[i + 1].startsWith('--') ? true : args[i + 1]); };
const HOME = resolve(opt('out', join(SAVES_DIR, 'walk')));
const stateFile = join(HOME, 'state.json');
const git = (dir, ...a) => spawnSync('git', ['-C', dir, ...a], { encoding: 'utf8', windowsHide: true });
const readState = () => { try { return JSON.parse(readFileSync(stateFile, 'utf8')); } catch { return {}; } };
const writeState = (s) => { mkdirSync(HOME, { recursive: true }); writeFileSync(stateFile, JSON.stringify(s, null, 1) + '\n'); };
const short = (c) => (c ? c.slice(0, 9) : 'none');
const firstLine = (e) => String(e?.message ?? e).split('\n')[0].slice(0, 300);
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } };

function changedSince(base, head) {
  if (!base) return ['(no walk yet)'];
  const r = git(MAPS, 'diff', '--name-only', base + '..' + head, '--', ...WATCH);
  return r.status === 0 ? r.stdout.split('\n').filter(Boolean) : ['(git diff failed)'];
}

function due(commit) {
  if (!commit) throw new Error('due <commit>');
  const say = (s) => console.log('walk: ' + s);
  const st = readState();
  const changed = changedSince(st.checked, commit);
  if (!changed.length) return say('no watched change since ' + short(st.checked));
  const wait = st.at ? Date.parse(st.at) + EVERY_MS - Date.now() : 0;
  if (wait > 0) return say(changed.length + ' files changed; next walk due after ' + new Date(Date.now() + wait).toISOString().slice(0, 16) + 'Z');
  writeState({ ...st, at: new Date().toISOString(), started: commit });
  const cmd = join(HOME, 'run.cmd');
  writeFileSync(cmd, `@echo off\r\ncd /d "${MAPS}"\r\n"${process.execPath}" "${join(MAPS, 'trainworld', 'checks', 'walk.mjs')}" run --record > "${join(HOME, 'last.log')}" 2>&1\r\n`);
  say('started (' + changed.length + ' files changed): ' + startHidden(cmd) + ', log ' + join(HOME, 'last.log'));
}

function linkTree(src, dst) {
  mkdirSync(dst, { recursive: true });
  for (const name of readdirSync(src)) {
    const a = join(src, name), b = join(dst, name);
    if (statSync(a).isDirectory()) linkTree(a, b);
    else try { linkSync(a, b); } catch { copyFileSync(a, b); }
  }
}

/** the share of pixels that moved, by decoding both PNGs in a page (no image library needed); 1 when the sizes differ */
const share = (page, a, b) => page.evaluate(async ([a, b]) => {
  const px = async (u) => { const im = new Image(); im.src = u; await im.decode(); const c = new OffscreenCanvas(im.width, im.height), x = c.getContext('2d'); x.drawImage(im, 0, 0); return { w: im.width, h: im.height, d: x.getImageData(0, 0, im.width, im.height).data }; };
  const p = await px(a), q = await px(b);
  if (p.w !== q.w || p.h !== q.h) return 1;
  let n = 0;
  for (let i = 0; i < p.d.length; i += 4) if (Math.abs(p.d[i] - q.d[i]) > 24 || Math.abs(p.d[i + 1] - q.d[i + 1]) > 24 || Math.abs(p.d[i + 2] - q.d[i + 2]) > 24) n++;
  return n / (p.w * p.h);
}, [a, b]);

const b64 = (f) => 'data:image/png;base64,' + readFileSync(f).toString('base64');

/** one save opened and each of its cameras shot into `dir` */
async function walkSave(games, url, name, cameras, dir) {
  const g = await games.open({ url, save: join(SAVES_DIR, SAVES[name]), paused: true, failOnInvariant: false, query: { nodemand: 1, notiles: 1, invariants: 1 } });
  try {
    const shots = [];
    for (const c of cameras) {
      await g.act.camera(c.at, c.zoom);
      shots.push(await g.shot(join(dir, name + '-' + c.name + '.png')));
    }
    // No sweep completion signal. Allow five seconds for layout, then one idle sweep at five lines per second.
    const { lines } = await g.page.evaluate(STATE.counts);
    await g.page.waitForTimeout(5000 + lines * 200);
    const banners = (await g.page.evaluate(SEE.invariants)).filter(b => b.inv === 'I5');
    return { shots, errors: g.pageErrors(), banners };
  } finally { await g.close().catch(() => {}); }
}

async function check(ran) {
  const src = resolve(opt('dist', join(SNAP, 'trainworld', 'app', 'dist')));
  if (!existsSync(join(src, 'index.html'))) throw new Error('no build at ' + src);
  ran.commit = opt('dist', null) ? null : git(SNAP, 'rev-parse', 'HEAD').stdout.trim() || null;
  mkdirSync(HOME, { recursive: true });
  for (const d of readdirSync(HOME)) { const pid = Number(/^(?:dist|cur)-(\d+)$/.exec(d)?.[1]); if (pid && !alive(pid)) rmSync(join(HOME, d), { recursive: true, force: true }); }
  const dist = join(HOME, 'dist-' + process.pid), cur = join(HOME, 'cur-' + process.pid);
  const cams = JSON.parse(readFileSync(join(TREE, 'trainworld', 'checks', 'walk-cameras.json'), 'utf8'));
  mkdirSync(cur, { recursive: true });
  ran.cur = cur;
  let srv = null, games = null;
  try {
    linkTree(src, dist);
    srv = await serveRelease(dist);
    const { launchGames } = await import('./lib/play.mjs');
    process.env.TW_CORES_WANT = '2';
    games = await launchGames({ prefix: 'tw-walk-' });
    const log = progress('walk', { total: ran.names.length });
    const done = await Promise.all(ran.names.map(async n => {
      const r = await walkSave(games, srv.url, n, cams[n] ?? [], cur).catch(e => ({ failed: firstLine(e) }));
      log.step(n);
      return [n, r];
    }));
    log.done();
    for (const [n, r] of done) ran.saves[n] = r;
    // compare against the previous walk, in the same Chrome
    const page = await games.chrome.ctx.newPage();
    try {
      for (const [n, r] of done) {
        for (const f of r.shots ?? []) {
          const file = f.slice(cur.length + 1), old = join(HOME, 'last', file);
          const s = existsSync(old) ? await share(page, b64(f), b64(old)) : 1;
          if (s > CHANGED_SHARE) ran.changed.push({ save: n, file, isNew: !existsSync(old), share: Math.round(s * 1e4) / 1e4 });
        }
      }
    } finally { await page.close(); }
  } finally { srv?.close(); await games?.close().catch(() => {}); rmSync(dist, { recursive: true, force: true }); }
}

function sheet(changed, errors) {
  const rows = changed.map((c) => `<figure><figcaption>${c.file} (${c.isNew ? 'new' : Math.round(c.share * 1e4) / 100 + '% moved'})</figcaption><img src="last/${c.file}">${c.isNew ? '' : `<img src="prev/${c.file}">`}</figure>`).join('\n');
  return `<!doctype html><meta charset="utf-8"><title>walk</title><style>body{font:13px sans-serif}figure{margin:8px 0}img{width:48%;margin-right:1%}</style>\n<h3>${changed.length} changed or new</h3><pre>${errors.join('\n')}</pre>\n${rows}\n`;
}

async function run() {
  const record = !!opt('record', false);
  const names = String(opt('saves', Object.keys(SAVES))).split(',');
  for (const n of names) if (!SAVES[n]) throw new Error('no save ' + n + ' (' + Object.keys(SAVES).join(', ') + ')');
  const ran = { names, commit: null, saves: {}, changed: [], cur: null };
  let crash = null;
  try { await check(ran); } catch (e) { if (!record) throw e; console.error(e); crash = firstLine(e); }
  const errors = [], alerts = crash ? ['walk: ' + crash] : [];
  const st = readState(), counts = st.counts ?? {};
  for (const [n, r] of Object.entries(ran.saves)) {
    if (r.failed) { alerts.push(n + ': could not load: ' + r.failed); continue; }
    for (const e of r.errors) errors.push(n + ': ' + String(e).split('\n')[0].slice(0, 200));
    const next = {};
    for (const { cause, count } of r.banners) next[cause] = (next[cause] ?? 0) + count;
    console.log(n + ' drawing banners: ' + JSON.stringify(next));
    if (counts[n]) for (const [cause, count] of Object.entries(next)) {
      const old = counts[n][cause] ?? 0;
      if (count <= old) continue;
      const { line, detail } = r.banners.find(b => b.cause === cause).worst;
      alerts.push(`${n} ${cause} ${old} -> ${count}, line ${line} ${detail}`);
    }
    counts[n] = next;
  }
  errors.unshift(...alerts);
  const shots = Object.values(ran.saves).reduce((a, r) => a + (r.shots?.length ?? 0), 0);
  mkdirSync(HOME, { recursive: true });
  const result = { commit: ran.commit, at: new Date().toISOString(), shots, changed: ran.changed, errors };
  writeFileSync(join(HOME, 'changed.json'), JSON.stringify(result, null, 1) + '\n');
  if (ran.cur && existsSync(ran.cur) && shots && !crash) {
    // the contact sheet reads last/ (this walk) and prev/ (the one before), so they are in place before it is written
    if (record) {
      rmSync(join(HOME, 'prev'), { recursive: true, force: true });
      if (existsSync(join(HOME, 'last'))) renameSync(join(HOME, 'last'), join(HOME, 'prev'));
      renameSync(ran.cur, join(HOME, 'last'));
    }
    writeFileSync(join(HOME, 'sheet.html'), sheet(ran.changed, errors));
  }
  if (ran.cur) rmSync(ran.cur, { recursive: true, force: true });
  console.log(shots + ' shots, ' + ran.changed.length + ' changed or new, ' + errors.length + ' errors' + (record ? '' : ' (not recorded: no --record)') + '; ' + join(HOME, 'sheet.html'));
  for (const e of errors.slice(0, 10)) console.log('  ' + e);
  const failed = crash || Object.values(ran.saves).some(r => r.failed);
  if (record) {
    if (alerts.length) {
      const msg = `[walk, automatic] 8800 build ${short(ran.commit)}: ${alerts.join('; ')} | log ${join(HOME, 'last.log')}`;
      const sent = spawnSync(join(MAPS, 'venv/Scripts/python.exe'), [join(MAPS, 'trainworld/tools/inbox.py'), 'send', '--role', 'main', msg], { cwd: MAPS, windowsHide: true, stdio: 'inherit' });
      if (sent.status !== 0) throw sent.error ?? new Error('walk inbox send failed');
    }
    writeState({ ...st, counts, ...(failed ? {} : { checked: ran.commit }), result: { at: result.at, shots, changed: ran.changed.length, errors: errors.length } });
  }
  return failed ? 2 : errors.length ? 1 : 0;
}

function status() {
  const st = readState();
  if (!st.started) return console.log('no walk yet');
  console.log('last started on ' + short(st.started) + (st.at ? ' at ' + st.at : '') + '; last result ' + (st.result ? JSON.stringify(st.result) : 'none yet') + '; last walked ' + short(st.checked));
  const head = git(MAPS, 'rev-parse', 'master').stdout.trim();
  console.log(changedSince(st.checked, head).length + ' watched files changed since, up to master ' + head.slice(0, 9));
}

const cmd = args[0];
if (cmd === 'due') due(args[1]);
else if (cmd === 'status') status();
else if (cmd === 'run') run().then((c) => process.exit(c), (e) => { console.error(e); process.exit(2); });
else console.log(readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').filter((l) => l.startsWith('//')).join('\n'));
